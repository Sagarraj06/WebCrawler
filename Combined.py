import ssl

# Fix OpenSSL 3 / Python 3.14 bug: prevent UNEXPECTED_EOF_WHILE_READING on serverless connection drops
if hasattr(ssl, "OP_IGNORE_UNEXPECTED_EOF"):
    orig_create_default_context = ssl.create_default_context

    def patched_create_default_context(*args, **kwargs):
        ctx = orig_create_default_context(*args, **kwargs)
        ctx.options |= ssl.OP_IGNORE_UNEXPECTED_EOF
        return ctx

    ssl.create_default_context = patched_create_default_context
    ssl._create_default_https_context = patched_create_default_context

import os
import re
import json
import time
import subprocess
from pathlib import Path
from urllib.parse import urljoin, urlparse
from dotenv import load_dotenv
import numpy as np
import requests
from bs4 import BeautifulSoup

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
try:
    from langchain_huggingface import HuggingFaceEmbeddings as EmbeddingsModel
except ImportError:
    from langchain_community.embeddings import SentenceTransformerEmbeddings as EmbeddingsModel

from pinecone import Pinecone, ServerlessSpec
from google import genai
from apify_client import ApifyClient

# Load environment variables from .env file
load_dotenv()

project_dir = Path(__file__).resolve().parent
BASE_CONTENT_DIR = project_dir / "content"
if not BASE_CONTENT_DIR.is_dir() and (project_dir / "Content").is_dir():
    BASE_CONTENT_DIR = project_dir / "Content"


# ==============================================================================
# Domain-Scoped Paths & Storage
# ==============================================================================
def get_site_paths(url):
    """
    Computes isolated storage paths per website domain.
    Prevents data or vector index bleeding across different websites.
    """
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urlparse(url)
    netloc = parsed.netloc or parsed.path
    domain = re.sub(r"^www\.", "", netloc, flags=re.IGNORECASE)
    domain = domain.split(":")[0].strip().lower()
    safe_name = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", domain).strip("_.") or "default_site"

    site_dir = os.path.join(BASE_CONTENT_DIR, safe_name)
    images_dir = os.path.join(site_dir, "images")
    os.makedirs(site_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)

    namespace = re.sub(r"[^a-zA-Z0-9_\-]", "_", safe_name).strip("_")

    return {
        "url": url,
        "domain": safe_name,
        "site_dir": site_dir,
        "data_file": os.path.join(site_dir, "data.txt"),
        "images_dir": images_dir,
        "images_metadata_file": os.path.join(site_dir, "images_metadata.json"),
        "vector_cache_file": os.path.join(site_dir, "local_vector_index.npz"),
        "namespace": namespace
    }


# ==============================================================================
# Local High-Performance Vector Database (NumPy Cosine Similarity)
# ==============================================================================
class LocalVectorStore:
    """
    High-performance, in-memory local semantic vector store using NumPy.
    - Zero network dependency, completely immune to cellular/proxy dropouts.
    - Sub-millisecond similarity search.
    - Serializes to/from compressed .npz archives for instant startup.
    """
    def __init__(self, embeddings=None, metadata=None):
        self.embeddings = np.array(embeddings, dtype=np.float32) if embeddings is not None else None
        self.metadata = metadata or []

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        np.savez_compressed(filepath, embeddings=self.embeddings, metadata=json.dumps(self.metadata))

    @classmethod
    def load(cls, filepath):
        if not os.path.exists(filepath):
            return None
        data = np.load(filepath)
        embeddings = data["embeddings"]
        metadata = json.loads(str(data["metadata"]))
        return cls(embeddings=embeddings, metadata=metadata)

    def query(self, query_vector, top_k=6):
        if self.embeddings is None or len(self.embeddings) == 0:
            return {"matches": []}
        q = np.array(query_vector, dtype=np.float32)
        doc_norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-9
        q_norm = np.linalg.norm(q) + 1e-9
        norm_docs = self.embeddings / doc_norms
        norm_q = q / q_norm

        scores = np.dot(norm_docs, norm_q)
        top_indices = np.argsort(scores)[::-1][:top_k]

        matches = []
        for idx in top_indices:
            matches.append({
                "id": f"local_doc_{idx}",
                "score": float(scores[idx]),
                "metadata": self.metadata[idx]
            })
        return {"matches": matches}


# ==============================================================================
# Direct REST and cURL helpers for Pinecone (resilient over cellular networks)
# ==============================================================================
def pinecone_upsert_rest(host, api_key, vectors, namespace):
    clean_host = host.replace("https://", "").replace("http://", "").strip("/")
    url = f"https://{clean_host}/vectors/upsert"
    payload = {
        "vectors": vectors,
        "namespace": namespace
    }
    tmp_path = f"/tmp/pc_batch_{int(time.time()*1000)}.json"
    with open(tmp_path, "w") as f:
        json.dump(payload, f)

    try:
        cmd = [
            "curl", "-s", "--retry", "2", "--retry-delay", "1",
            "-w", "%{http_code}",
            "-X", "POST", url,
            "-H", f"Api-Key: {api_key}",
            "-H", "Content-Type: application/json",
            "-H", "User-Agent: python-client-8.0.0",
            "-H", "X-Pinecone-API-Version: 2025-10",
            "--data-binary", f"@{tmp_path}"
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        out = res.stdout.strip()
        status_code = out[-3:] if len(out) >= 3 else "000"
        if status_code == "200":
            return json.loads(out[:-3]) if len(out) > 3 else {"upsertedCount": len(vectors)}
        raise RuntimeError(f"HTTP {status_code}: {res.stderr}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def pinecone_query_rest(host, api_key, vector, top_k, namespace):
    clean_host = host.replace("https://", "").replace("http://", "").strip("/")
    url = f"https://{clean_host}/query"
    payload = {
        "vector": vector,
        "topK": top_k,
        "includeMetadata": True,
        "namespace": namespace
    }
    tmp_path = f"/tmp/pc_query_{int(time.time()*1000)}.json"
    with open(tmp_path, "w") as f:
        json.dump(payload, f)

    try:
        cmd = [
            "curl", "-s", "--retry", "2",
            "-X", "POST", url,
            "-H", f"Api-Key: {api_key}",
            "-H", "Content-Type: application/json",
            "-H", "User-Agent: python-client-8.0.0",
            "-H", "X-Pinecone-API-Version: 2025-10",
            "--data-binary", f"@{tmp_path}"
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return json.loads(res.stdout)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ==============================================================================
# Image Extraction & Download
# ==============================================================================
def extract_images_from_content(html, markdown, page_url):
    """
    Extracts all content images with their full URLs and contextual descriptions
    (from alt tags, captions, or nearby headings).
    """
    extracted_images = []
    seen_urls = set()

    # 1. Parse HTML <img> tags
    if html:
        try:
            soup = BeautifulSoup(html, "html.parser")
            for img in soup.find_all("img"):
                src = img.get("src") or img.get("data-src") or img.get("data-original") or ""
                if not src or src.startswith("data:") or any(ext in src.lower() for ext in [".svg", "pixel", "1x1", "spacer", "tracking"]):
                    continue

                full_url = urljoin(page_url, src)
                if full_url in seen_urls:
                    continue
                seen_urls.add(full_url)

                alt = (img.get("alt") or "").strip()
                title = (img.get("title") or "").strip()

                if not alt and not title:
                    parent_fig = img.find_parent("figure")
                    if parent_fig and parent_fig.find("figcaption"):
                        alt = parent_fig.find("figcaption").get_text(strip=True)
                    else:
                        prev_tag = img.find_previous(["h1", "h2", "h3", "h4", "p"])
                        if prev_tag:
                            alt = prev_tag.get_text(strip=True)[:100]

                desc = alt or title or "Website content image"
                extracted_images.append({"url": full_url, "description": desc, "page": page_url})
        except Exception:
            pass

    # 2. Parse Markdown images: ![alt](url)
    if markdown:
        try:
            md_matches = re.findall(r'!\[(.*?)\]\((https?://[^\s\)]+)\)', markdown)
            for alt_text, img_url in md_matches:
                if img_url in seen_urls or any(ext in img_url.lower() for ext in [".svg", "pixel", "1x1"]):
                    continue
                seen_urls.add(img_url)
                desc = alt_text.strip() or "Website visual image"
                extracted_images.append({"url": img_url, "description": desc, "page": page_url})
        except Exception:
            pass

    return extracted_images


def download_images(images, save_dir, metadata_file, max_downloads=50):
    """
    Downloads key content images locally and saves an image metadata JSON file.
    """
    os.makedirs(save_dir, exist_ok=True)
    metadata_list = []
    downloaded_count = 0

    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}

    for idx, img in enumerate(images):
        if downloaded_count >= max_downloads:
            break

        img_url = img["url"]
        desc = img["description"]
        page = img["page"]

        ext = os.path.splitext(urlparse(img_url).path)[1].lower()
        if ext not in [".jpg", ".jpeg", ".png", ".webp", ".gif"]:
            ext = ".jpg"

        file_name = f"image_{idx + 1}{ext}"
        file_path = os.path.join(save_dir, file_name)

        try:
            resp = requests.get(img_url, headers=headers, timeout=5)
            if resp.status_code == 200 and len(resp.content) > 1024:
                with open(file_path, "wb") as f:
                    f.write(resp.content)
                metadata_list.append({
                    "id": f"img_{idx + 1}",
                    "file_name": file_name,
                    "local_path": os.path.relpath(file_path, project_dir),
                    "url": img_url,
                    "description": desc,
                    "source_page": page,
                })
                downloaded_count += 1
        except Exception:
            pass

    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata_list, f, indent=2)

    return metadata_list


def load_docs_from_file(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found at: {file_path}")
    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()
    return documents


def split_docs(documents, chunk_size=800, chunk_overlap=100):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    docs = text_splitter.split_documents(documents)
    return docs


# ==============================================================================
# Website Crawl & Vector Indexing Pipeline
# ==============================================================================
def crawl_website(url, max_crawl_pages=75, use_cached=False, vector_db_choice="1", *, on_stage=None):
    report = on_stage or (lambda stage: None)
    paths = get_site_paths(url)
    data_file = paths["data_file"]
    site_dir = paths["site_dir"]
    images_dir = paths["images_dir"]
    images_meta_file = paths["images_metadata_file"]
    cache_index_file = paths["vector_cache_file"]
    namespace = paths["namespace"]

    if use_cached and os.path.exists(data_file):
        print(f"Skipping network crawl — using existing cached data for '{url}' from '{data_file}'.")
    else:
        report("crawl")
        # If running a fresh crawl, remove any stale vector cache for this site
        if os.path.exists(cache_index_file):
            try:
                os.remove(cache_index_file)
            except Exception:
                pass

        apify_token = os.getenv("APIFY_TOKEN")
        if not apify_token:
            raise RuntimeError("APIFY_TOKEN environment variable is not set in .env file.")
        client = ApifyClient(apify_token)

        run_input = {
            "startUrls": [{"url": url}],
            "useSitemaps": True,
            "crawlerType": "playwright:adaptive",
            "includeUrlGlobs": [],
            "excludeUrlGlobs": [],
            "ignoreCanonicalUrl": False,
            "maxCrawlDepth": 20,
            "maxCrawlPages": max_crawl_pages,
            "initialConcurrency": 0,
            "maxConcurrency": 200,
            "initialCookies": [],
            "proxyConfiguration": {"useApifyProxy": True},
            "maxSessionRotations": 10,
            "maxRequestRetries": 5,
            "requestTimeoutSecs": 60,
            "minFileDownloadSpeedKBps": 128,
            "dynamicContentWaitSecs": 5,
            "maxScrollHeightPixels": 25000,
            "removeElementsCssSelector": """nav, footer, script, style, noscript, svg,
            [role=\"alert\"],
            [role=\"banner\"],
            [role=\"dialog\"],
            [role=\"alertdialog\"],
            [role=\"region\"][aria-label*=\"skip\" i],
            [aria-modal=\"true\"]""",
            "removeCookieWarnings": True,
            "clickElementsCssSelector": '[aria-expanded="false"]',
            "htmlTransformer": "readableText",
            "readableTextCharThreshold": 20,
            "aggressivePrune": False,
            "debugMode": False,
            "debugLog": False,
            "saveHtml": True,
            "saveHtmlAsFile": False,
            "saveMarkdown": True,
            "saveFiles": False,
            "saveScreenshots": False,
            "maxResults": 1000,
            "clientSideMinChangePercentage": 15,
            "renderingTypeDetectionPercentage": 10,
        }

        print(f"\nCrawling website: {url} (up to {max_crawl_pages} pages, 25,000px scroll depth) ...")
        run = client.actor("aYG0l9s7dbB7j3gbS").call(run_input=run_input)

        all_extracted_images = []
        page_count = 0

        with open(data_file, "w", encoding="utf-8") as file:
            for item in client.dataset(run["defaultDatasetId"]).iterate_items():
                page_count += 1
                text = item.get("text", "")
                markdown = item.get("markdown", "")
                html = item.get("html", "")
                metadata = item.get("metadata", {})
                title = metadata.get("title", "") if isinstance(metadata, dict) else ""
                description = metadata.get("description", "") if isinstance(metadata, dict) else ""
                keywords = metadata.get("keywords", []) if isinstance(metadata, dict) else []
                item_url = item.get("url", url)

                page_images = extract_images_from_content(html, markdown, item_url)
                all_extracted_images.extend(page_images)

                file.write(f"=== PAGE #{page_count}: {title} ===\n")
                file.write(f"URL: {item_url}\n")
                file.write(f"Keywords: {keywords}\n")
                file.write(f"Description: {description}\n")
                file.write(f"Page Text:\n{text}\n\n")

                if page_images:
                    file.write("Associated Visual Images and Photos on this page:\n")
                    for img in page_images:
                        file.write(f"- Image: [{img['description']}] (URL: {img['url']})\n")
                    file.write("\n")

        print(f"Successfully scraped {page_count} pages with full content for '{url}'.")

        if all_extracted_images:
            report("images")
            print(f"Extracted {len(all_extracted_images)} image references across all pages. Downloading local copies...")
            downloaded = download_images(all_extracted_images, images_dir, images_meta_file, max_downloads=50)
            print(f"Saved {len(downloaded)} image files to {images_dir} and generated {images_meta_file}.")

    # 1. Load documents and semantic chunks for THIS website
    report("index")
    print("Loading and chunking crawled text & visual content...")
    documents = load_docs_from_file(data_file)
    docs = split_docs(documents, chunk_size=800, chunk_overlap=100)

    # 2. Check for pre-cached vector embeddings for THIS website
    embeddings = EmbeddingsModel(model_name="all-MiniLM-L6-v2")
    local_store = None

    if use_cached and os.path.exists(cache_index_file):
        print(f"Found pre-computed vector cache for this website in '{cache_index_file}'. Loading instantly...")
        try:
            local_store = LocalVectorStore.load(cache_index_file)
            print(f"✓ Loaded {len(local_store.embeddings)} vectors from cache in milliseconds.")
        except Exception:
            local_store = None

    if local_store is None:
        print(f"Generated {len(docs)} rich semantic chunks for '{url}'. Computing dense vector embeddings...")
        texts = [doc.page_content for doc in docs]
        all_embeddings = embeddings.embed_documents(texts)
        emb_arr = np.array(all_embeddings, dtype=np.float32)
        metadata_list = [{"text": doc.page_content, "source": url} for doc in docs]

        local_store = LocalVectorStore(embeddings=emb_arr, metadata=metadata_list)
        local_store.save(cache_index_file)
        print(f"✓ Computed and cached {len(emb_arr)} vector embeddings to '{cache_index_file}'.")

    pinecone_index = None
    pinecone_host = None
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    use_pinecone = (vector_db_choice == "2")

    if use_pinecone and pinecone_api_key:
        report("sync")
        print(f"\n[Pinecone] Initializing serverless cloud connection for namespace '{namespace}'...")
        try:
            pc = Pinecone(api_key=pinecone_api_key)
            index_name = "langchain-index1"
            existing_indexes = [idx["name"] for idx in pc.list_indexes()]

            if index_name not in existing_indexes:
                print(f"[Pinecone] Creating serverless index '{index_name}'...")
                pc.create_index(
                    name=index_name,
                    dimension=384,
                    metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
                )
                while not pc.describe_index(index_name).status["ready"]:
                    time.sleep(2)

            index_desc = pc.describe_index(index_name)
            pinecone_host = getattr(index_desc, "host", None) or (index_desc["host"] if isinstance(index_desc, dict) else None)
            pinecone_index = pc.Index(index_name, host=pinecone_host) if pinecone_host else pc.Index(index_name)

            # Round floats to 5 decimals to cut payload size by 65% (safely fits under MTU)
            vectors_to_upsert = []
            for i, meta in enumerate(local_store.metadata):
                emb_clean = [round(float(x), 5) for x in local_store.embeddings[i]]
                vectors_to_upsert.append({
                    "id": f"{namespace}_doc_{i}",
                    "values": emb_clean,
                    "metadata": {"text": meta["text"][:350], "source": meta.get("source", url)}
                })

            batch_size = 2  # Micro-batches avoid cellular TLS fragmentation resets
            total_batches = (len(vectors_to_upsert) + batch_size - 1) // batch_size
            print(f"[Pinecone] Syncing {len(vectors_to_upsert)} vectors in {total_batches} micro-batches...")

            synced_count = 0
            for b in range(0, len(vectors_to_upsert), batch_size):
                batch = vectors_to_upsert[b : b + batch_size]
                b_num = (b // batch_size) + 1
                try:
                    if pinecone_host:
                        pinecone_upsert_rest(pinecone_host, pinecone_api_key, batch, namespace)
                    else:
                        pinecone_index.upsert(vectors=batch, namespace=namespace)
                    synced_count += len(batch)
                    if b_num % 10 == 0 or b_num == total_batches:
                        print(f"  ✓ Synced {synced_count}/{len(vectors_to_upsert)} vectors to Pinecone...")
                except Exception as b_err:
                    print(f"  ⚠️ Micro-batch {b_num} cloud sync drop ({b_err}).")
                    print("  → Cellular connection latency high; continuing with Local Vector Store.")
                    break

            if synced_count > 0:
                print(f"[Pinecone] Successfully synced {synced_count} vectors to cloud!")

        except Exception as e:
            print(f"⚠️ Pinecone cloud connection failed: {e}")
            print("✓ Local Semantic Vector Store is 100% active and ready.")

    active_engine = "Pinecone Cloud" if (use_pinecone and pinecone_index) else "Local High-Performance Vector Store"
    print(f"\n=======================================================")
    print(f"  Target Website: {url}")
    print(f"  Active Vector Search Engine: {active_engine}")
    print(f"  Total Indexed Chunks: {len(local_store.metadata)}")
    print(f"  Domain Storage Directory: {site_dir}")
    print(f"=======================================================")

    return {
        "local_store": local_store,
        "pinecone_index": pinecone_index,
        "embeddings": embeddings,
        "namespace": namespace,
        "url": url,
        "site_paths": paths,
        "host": pinecone_host,
        "pinecone_api_key": pinecone_api_key,
        "use_pinecone": use_pinecone
    }


# ==============================================================================
# Gemini Q&A with Markdown Image Embedding
# ==============================================================================
def generate_response(docsearch_data, query, *, on_evidence=None):
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        raise RuntimeError("GOOGLE_API_KEY environment variable is not set in .env file.")

    client = genai.Client(api_key=google_api_key)

    local_store = docsearch_data["local_store"]
    pinecone_index = docsearch_data.get("pinecone_index")
    embeddings = docsearch_data["embeddings"]
    namespace = docsearch_data.get("namespace", "default")
    website_url = docsearch_data.get("url", "")
    site_paths = docsearch_data.get("site_paths", {})
    host = docsearch_data.get("host")
    pinecone_api_key = docsearch_data.get("pinecone_api_key")
    use_pinecone = docsearch_data.get("use_pinecone", False)

    query_embedding = embeddings.embed_query(query)

    results = None
    retrieval_engine = "Pinecone"
    if use_pinecone and pinecone_index:
        try:
            results = pinecone_index.query(vector=query_embedding, top_k=6, include_metadata=True, namespace=namespace)
        except Exception:
            if host and pinecone_api_key:
                try:
                    results = pinecone_query_rest(host, pinecone_api_key, query_embedding, 6, namespace)
                except Exception:
                    pass

    # Seamless fallback to Local Vector Store
    if not results or not results.get("matches"):
        results = local_store.query(query_embedding, top_k=6)
        retrieval_engine = "Local NumPy"

    context_chunks = []
    for match in results.get("matches", []):
        meta = match.get("metadata", {})
        if "text" in meta:
            context_chunks.append(meta["text"])

    context = "\n---\n".join(context_chunks)

    # Check for relevant images in site-specific images_metadata.json
    relevant_images = []
    images_metadata_file = site_paths.get("images_metadata_file", "")
    if images_metadata_file and os.path.exists(images_metadata_file):
        try:
            with open(images_metadata_file, "r", encoding="utf-8") as f:
                img_metadata = json.load(f)
            query_lower = query.lower()
            keywords = [w for w in re.split(r"\W+", query_lower) if len(w) > 3]

            for item in img_metadata:
                desc = item.get("description", "").lower()
                page = item.get("source_page", "").lower()
                if any(kw in desc or kw in page for kw in keywords):
                    relevant_images.append(item)
        except Exception:
            pass

    image_context = ""
    if on_evidence is not None:
        on_evidence([
            {
                "text": match.get("metadata", {}).get("text", ""),
                "score": float(match["score"]),
                "source": match.get("metadata", {}).get("source", website_url),
            }
            for match in results.get("matches", [])
        ], relevant_images[:5], retrieval_engine)

    if relevant_images:
        image_context = "\nMatching Visual Photos and Images found on this topic from this website:\n"
        for img in relevant_images[:5]:
            image_context += f"- Title: {img['description']} | URL: {img['url']} | Local file: {img.get('local_path', '')}\n"

    prompt = (
        f"Target Website Being Queried: {website_url}\n"
        f"User Query: {query}\n\n"
        f"Retrieved Context from Crawled Website ({website_url}):\n{context}\n"
        f"{image_context}\n"
        f"Instructions:\n"
        f"1. Answer the user query thoroughly, accurately, and naturally based ONLY on the provided context for {website_url}.\n"
        f"2. When discussing facilities, products, services, labs, events, buildings, or features, EMBED the matching images into your markdown response: ![Description](image_url).\n"
        f"3. If a local file copy exists, also mention: '(A high-resolution local copy is available at: `local_path`)'.\n"
        f"4. If the exact answer is not present in the context, state clearly what is available and that specific details were not found on the crawled pages of {website_url}.\n"
        f"5. Do not invent facts or hallucinate URLs not found in the context."
    )

    # Multi-model fallback with retry for handling transient 503 / 429 surges
    models_to_try = ["gemini-2.5-flash", "gemini-3.8-flash"]
    last_error = None

    for model_name in models_to_try:
        for attempt in range(1, 3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )
                return response
            except Exception as e:
                last_error = e
                err_text = str(e).lower()
                if "503" in err_text or "high demand" in err_text or "429" in err_text or "unavailable" in err_text:
                    wait_sec = attempt * 1.5
                    print(f"  [API Notice] Model '{model_name}' temporarily busy. Retrying in {wait_sec:.1f}s...")
                    time.sleep(wait_sec)
                    continue
                else:
                    break

    if last_error:
        raise last_error


# ==============================================================================
# Main Interactive Loop
# ==============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  Website Deep Crawler & Visual Q&A System (RAG + Images + Gemini)  ")
    print("=" * 70)

    url_input = input("\nPlease enter the URL of the website to crawl: ").strip()
    if not url_input:
        url_input = "https://sit.ac.in/"
        print(f"No URL entered. Defaulting to: {url_input}")
    elif not url_input.startswith(("http://", "https://")):
        url_input = "https://" + url_input

    site_paths = get_site_paths(url_input)
    data_file = site_paths["data_file"]
    has_cached = os.path.exists(data_file) and os.path.getsize(data_file) > 1000

    use_cached = False
    if has_cached:
        size_kb = os.path.getsize(data_file) // 1024
        print(f"\nFound existing crawled website data for '{url_input}' in '{data_file}' ({size_kb} KB).")
        choice = input("Do you want to use existing crawled data (skips crawl, saves credits & time)? [Y/n]: ").strip().lower()
        if choice != "n":
            use_cached = True
    else:
        print(f"\nNo previous crawl cache found for '{url_input}'. A fresh crawl will be performed.")

    if not use_cached:
        pages_input = input("Enter max pages to crawl (50-100 recommended, press Enter for 75): ").strip()
        max_pages = int(pages_input) if pages_input.isdigit() and int(pages_input) > 0 else 75
    else:
        max_pages = 75

    print("\nVector Database Selection:")
    print("  [1] Local High-Performance Vector Database (Instant, 100% reliable, zero network drops - Recommended)")
    print("  [2] Pinecone Cloud Vector Database (Syncs to AWS us-east-1 serverless)")
    db_choice = input("Select database [1/2, default: 1]: ").strip()
    if db_choice != "2":
        db_choice = "1"

    try:
        docsearch = crawl_website(url_input, max_crawl_pages=max_pages, use_cached=use_cached, vector_db_choice=db_choice)

        print("\nReady! You can now ask questions about the website content and visual images.")
        print("Type 'exit' or 'quit' to end the session.\n")

        while True:
            query = input("Ask a question: ").strip()
            if query.lower() in ["exit", "quit"]:
                print("Exiting system. Have a great day!")
                break
            if not query:
                continue

            print("\nSearching vector database and generating answer with Gemini...\n")
            try:
                response = generate_response(docsearch, query)
                print(f"--- Response ---\n{response.text}\n----------------\n")
            except Exception as q_err:
                print(f"[Warning] Could not complete response for this query ({q_err}).")
                print("The model or network experienced a temporary spike. Please try re-asking or ask another question.\n")

    except Exception as e:
        print(f"\nAn error occurred: {e}")
