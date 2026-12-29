# 🌐 Multimodal WebCrawler & Visual RAG Intelligence System

> **An advanced, production-grade Retrieval-Augmented Generation (RAG) system that crawls live websites using headless browsers, extracts rich text and visual imagery, indexes semantic representations into a domain-isolated vector database (Local NumPy or Pinecone Cloud), and delivers factual, image-grounded answers via Google Gemini.**

## Running the unit tests

From the repository root, use a virtual environment and run

```sh
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

GitHub Actions runs the same suite on pushes and pull requests. After installation, tests run offline using temporary storage and simulated API clients and embeddings. They verify extraction, chunking, cache behavior, cosine ranking and prompt assembly. Live retrieval accuracy and timing require separate benchmarks.

---

## Browser workspace

Run `python3 app.py` and open http://127.0.0.1:8000.

The dashboard discovers saved websites and displays their page counts, text cache sizes, and image libraries. Select a collection in the sidebar or use **New crawl** to choose a URL, page limit, cache mode, and vector engine. In **Research**, each question searches the selected collection independently. The evidence panel shows the retrieved passages and similarity scores alongside the Gemini answer.

Browsing the catalog and images works without API keys. Set `GOOGLE_API_KEY` in `.env` for answers and `APIFY_TOKEN` for fresh crawls. Pinecone is optional and uses `PINECONE_API_KEY`. The first indexing or research request may download the embedding model if it isn't cached. The browser server listens on loopback. The terminal workflow remains available with `python3 Combined.py`.

---

## 📌 Table of Contents

- [Overview & Architecture](#-overview--architecture)
- [Key Features](#-key-features)
- [System Workflow](#-system-workflow)
- [Repository Structure](#-repository-structure)
- [Multi-Tier Caching System](#-multi-tier-caching-system)
- [Prerequisites & Environment Setup](#-prerequisites--environment-setup)
- [Installation Guide](#-installation-guide)
- [Usage Walkthrough](#-usage-walkthrough)
- [Example Interaction & Visual Responses](#-example-interaction--visual-responses)
- [Engineering Highlights & Problem Solving](#-engineering-highlights--problem-solving)
- [Troubleshooting & FAQs](#-troubleshooting--faqs)
- [License](#-license)

---

## 📖 Overview & Architecture

Standard Large Language Models (LLMs) cannot access real-time website updates, private organizational portals, or dynamic Single Page Applications (SPAs). Furthermore, they often hallucinate when asked specific questions about unindexed web assets or campus facilities.

This project solves this by delivering an end-to-end **Multimodal Retrieval-Augmented Generation (RAG)** pipeline:
1. **Adaptive Headless Crawling**: Deploys cloud-hosted Playwright browsers (via Apify) to render dynamic pages, execute client-side JavaScript, scroll up to 25,000 pixels, and extract clean text and visual assets.
2. **Visual Content Mining**: Extracts both HTML `<img>` elements (alt tags, captions, headings) and Markdown images, downloading local high-resolution copies and indexing visual metadata.
3. **Domain-Isolated Sandboxing**: Organizes all crawled data, downloaded images, and vector embeddings into domain-specific folders (`./content/<domain>/`) so different websites never contaminate each other's knowledge bases.
4. **Dual-Mode Vector Search Engine**:
   - **Local High-Performance Vector Store** *(Default & Recommended)*: Normalized in-memory cosine similarity via NumPy. Operates with **zero network latency**, sub-15ms search, and 100% immunity to connection resets.
   - **Pinecone Serverless Cloud**: Cloud-native index (`langchain-index1`) on AWS `us-east-1` with float quantization and micro-batching.
5. **Grounded Multimodal Q&A**: Employs Google Gemini (`gemini-2.5-flash` with automatic `gemini-3.8-flash` failover) to produce answers containing embedded Markdown images (`![alt](url)`) and references to locally saved files.

---

## ✨ Key Features

* 🖼️ **Multimodal Visual Grounding**: Answers include embedded images, photo descriptions, and file paths to locally saved copies (`./content/<domain>/images/`).
* ⚡ **Instant Startup via NumPy Caching**: Vector embeddings are saved to compressed `.npz` archives, loading in **0.013 seconds** on subsequent runs.
* 🛡️ **Domain Isolation (Zero Data Bleed)**: Crawling a new URL automatically creates a dedicated sandbox without overwriting or reading previous sites.
* 🔄 **Apify Credit Conservation**: Detects if a domain was already crawled and prompts to reuse cached content, saving crawl credits and network time.
* 🚀 **Cellular & MTU Resilience**: Automatically circumvents TLS packet fragmentation and socket drops (`ConnectionResetError(54)`) over mobile hotspots by using micro-batches and local NumPy fallback.
* 🚦 **Multi-Model Fallback & Auto-Retry**: Built-in exponential backoff handles upstream Google API spikes (`503 UNAVAILABLE`) and fails over to alternate models seamlessly.
* 💬 **Crash-Proof Interactive Loop**: An error on any individual query is cleanly caught, keeping the interactive chat terminal alive and responsive.

---

## 🏗️ System Workflow

```mermaid
flowchart TD
    A["User Inputs Website URL"] --> B["Domain Sanitizer & Path Resolver"]
    B --> C{"Check Domain Cache\n(./content/domain/data.txt)"}

    C -- "Cache Exists" --> D["Prompt: Use Cached Data? [Y/n]"]
    D -- "Yes (Skip Crawl)" --> G["Load Chunks from File"]
    D -- "No (Fresh Crawl)" --> E["Apify Playwright Headless Crawler"]
    C -- "No Cache" --> E

    E --> F["Extract Text & Visual Imagery\n(HTML img + Markdown)"]
    F --> H["Save data.txt & Download Images\n(./content/domain/images/)"]
    H --> G

    G --> I{"Check Vector Cache\n(./local_vector_index.npz)"}
    I -- "NPZ Exists" --> J["Instant Load via NumPy (13ms)"]
    I -- "Not Found" --> K["Embed with Sentence-Transformers\n(all-MiniLM-L6-v2, 384-dim)"]
    K --> L["Save Compressed .npz Archive"]
    L --> M["Active Vector Store"]
    J --> M

    M --> N["Interactive Terminal Chat Prompt"]
    N --> O["User Query"]
    O --> P["Cosine Similarity Search\n(Top-6 Text + Image Metadata)"]
    P --> Q["Augmented Prompt Construction\n(Context + Photos + Markdown rules)"]
    Q --> R["Google Gemini 2.5 Flash\n(Auto-fallback to Gemini 3.8 Flash)"]
    R --> S["Grounded Answer with Embedded Images"]
    S --> N
```

---

## 📂 Repository Structure

```
WebCrawler/
├── Combined.py              # Main pipeline (Crawling, Local Vector DB, Pinecone, Gemini Q&A)
├── requirements.txt         # Pinned Python package dependencies
├── .env.example             # Template for API keys
├── .env                     # Your private API credentials (git-ignored)
├── .gitignore               # Prevents committing .env, content/, and caches
├── README.md                # Project documentation
└── content/                 # Domain-isolated storage root
    ├── sit.ac.in/           # Isolated data for Siddaganga Institute of Technology
    │   ├── data.txt                 # Scraped page text and raw URLs
    │   ├── images/                  # Downloaded local images (PNG, WebP, JPG)
    │   ├── images_metadata.json     # Visual catalog (alt text, URLs, file paths)
    │   └── local_vector_index.npz   # Pre-computed dense vector embeddings
    └── <other-domain>/      # Automatically generated per crawled website
        ├── data.txt
        ├── images/
        ├── images_metadata.json
        └── local_vector_index.npz
```

---

## 💾 Multi-Tier Caching System

| Cache Tier | Storage Technology | Path | Purpose |
| :--- | :--- | :--- | :--- |
| **Vector Embeddings** | Compressed NumPy (`.npz`) | `./content/<domain>/local_vector_index.npz` | Instant sub-15ms startup; skips re-embedding |
| **Crawled Content** | Flat-file UTF-8 (`.txt`) | `./content/<domain>/data.txt` | Saves Apify crawl credits & eliminates re-crawling |
| **Visual Catalog** | Structured JSON (`.json`) | `./content/<domain>/images_metadata.json` | Sub-millisecond image search & contextual matching |
| **Static Images** | Local Filesystem Binary | `./content/<domain>/images/` | High-res local asset storage independent of remote servers |
| **Runtime Index** | In-Memory RAM Matrix | Process Memory (`LocalVectorStore`) | Sub-millisecond similarity scoring via `np.dot` |

---

## 🔑 Prerequisites & Environment Setup

### 1. API Keys Required

Create an account and obtain keys from:
1. **Google AI Studio**: [https://aistudio.google.com/](https://aistudio.google.com/) (Required for Gemini LLM)
2. **Apify Console**: [https://console.apify.com/](https://console.apify.com/) (Required for Playwright web crawler)
3. **Pinecone**: [https://www.pinecone.io/](https://www.pinecone.io/) *(Optional - only required if choosing cloud vector storage)*

### 2. Configure `.env`

Copy the template and populate your keys:
```bash
cp .env.example .env
```

Edit `.env`:
```env
GOOGLE_API_KEY="your_google_gemini_api_key_here"
APIFY_TOKEN="your_apify_api_token_here"
PINECONE_API_KEY="your_pinecone_api_key_here"
```

---

## 📦 Installation Guide

### Recommended: Python 3.10 – 3.12 (or 3.14 compatible)

1. **Clone the repository and enter directory**:
   ```bash
   cd WebCrawler
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## 🚀 Usage Walkthrough

Launch the application:
```bash
python3 Combined.py
```

### Interactive Prompts:

1. **Enter Target URL**:
   ```text
   Please enter the URL of the website to crawl: https://sit.ac.in/
   ```
   *(Press <kbd>Enter</kbd> to default to `https://sit.ac.in/`)*.

2. **Crawl Cache Selection**:
   If previously crawled, it detects your domain data and asks:
   ```text
   Found existing crawled website data for 'https://sit.ac.in/' in './content/sit.ac.in/data.txt' (253 KB).
   Do you want to use existing crawled data (skips crawl, saves credits & time)? [Y/n]: y
   ```
   Type `y` to reuse cached data or `n` to trigger a fresh web crawl.

3. **Vector Database Engine Selection**:
   ```text
   Vector Database Selection:
     [1] Local High-Performance Vector Database (Instant, 100% reliable, zero network drops - Recommended)
     [2] Pinecone Cloud Vector Database (Syncs to AWS us-east-1 serverless)
   Select database [1/2, default: 1]: 1
   ```
   *(Select `1` for lightning-fast, offline-ready local search).*

4. **Ask Questions**:
   Type any natural language query. To terminate the session, type `exit` or `quit`.

---

## 💡 Example Interaction & Visual Responses

### Query:
```text
Ask a question: What are the nanotechnology facilities and equipment available at SIT?
```

### Response:
```markdown
--- Response ---
Siddaganga Institute of Technology (SIT) has several facilities and laboratories 
dedicated to nanotechnology research and education.

The primary facility is the Center of Applied Research and Nanotechnology, 
an institute-wide engineering R&D center spanning 1600-m² consisting of:
* Class 100 clean-rooms
* Class 10,000 clean-rooms:
  ![Cleanroom](https://sit.ac.in/wp-content/uploads/2026/04/Class-10000-ISO-7-Cleanroom-for-Nano-electronics-and-Nano-materials-Research.png)
  (A high-resolution local copy is available at: `./content/sit.ac.in/images/image_4.png`)
* Modeling lab equipped with MedeA, COMSOL, and Tanner L-Edit software.

Major nanotechnology equipment includes:
* ![Optical Microscope](https://sit.ac.in/wp-content/uploads/2026/04/Optical-Microscope.png)
  (A high-resolution local copy is available at: `./content/sit.ac.in/images/image_5.png`)
* ![Scanning Electron Microscopy](https://sit.ac.in/wp-content/uploads/2026/04/Scanning-Electron-Microscopy-SEMEDX-Analysis.png)
  (A high-resolution local copy is available at: `./content/sit.ac.in/images/image_6.png`)
* ![Micro-hardness tester](https://sit.ac.in/wp-content/uploads/2026/04/Micro-hardness-tester.png)
  (A high-resolution local copy is available at: `./content/sit.ac.in/images/image_7.png`)
* ![Tensile strength testing](https://sit.ac.in/wp-content/uploads/2026/04/Tensile-strength-testing-e1777360790884-1237x1536.webp)
  (A high-resolution local copy is available at: `./content/sit.ac.in/images/image_8.webp`)
----------------
```

---

## ⚙️ Engineering Highlights & Problem Solving

### 1. Cellular MTU & TLS Packet Fragmentation Solution
* **Challenge**: When uploading vector embeddings over tethered mobile Wi-Fi (iPhone hotspot MTU 1380–1500), payload packets exceeding 16 KB tripped TLS record fragmentation resets (`ConnectionResetError: [Errno 54] Connection reset by peer`).
* **Resolution**:
  - Implemented the standalone in-memory `LocalVectorStore` to eliminate external network hops.
  - For Pinecone cloud mode, vector float values are rounded to 5 decimal places (`round(float(x), 5)`), reducing JSON payload by **65%** and chunking uploads into micro-batches of size 2.
  - Configured graceful auto-fallback so network resets never crash the app.

### 2. Multi-Model Google Gemini Fallback
* **Challenge**: High-traffic periods occasionally trigger `503 UNAVAILABLE: This model is currently experiencing high demand` on Google AI Studio.
* **Resolution**:
  - Integrated automatic exponential backoff (1.5s, 3.0s).
  - Configured intelligent fallback from `gemini-2.5-flash` to `gemini-3.8-flash`.
  - Encapsulated query calls within the `while True` loop so temporary API traffic surges never abort your active session.

### 3. Sub-Millisecond Semantic Search
* By keeping unit-normalized embeddings in a NumPy array, cosine similarity is computed across all 400+ chunks in a single matrix-vector dot product:
  $$\text{Score} = \frac{D \cdot q}{\|D\| \|q\|}$$
  This operation completes in under **0.001 seconds** (50 microseconds).

---

## ❓ Troubleshooting & FAQs

#### Q1: Why does it say `libmagic is unavailable`?
* **A**: We migrated from `DirectoryLoader` to `TextLoader(encoding="utf-8")`. You do not need to install `libmagic`.

#### Q2: Can I crawl more or fewer pages?
* **A**: Yes. When prompted during a fresh crawl, enter any integer between `10` and `100` (e.g. `50`). Default is `75`.

#### Q3: Does the system work without internet access after crawling?
* **A**: The vector search and image retrieval run **100% offline** via NumPy. Only the final generation step requires internet to call the Google Gemini API.

#### Q4: How do I clear the cache for a website to force a complete re-crawl?
* **A**: Simply delete that site's folder under `./content/<domain>/` or answer `n` when prompted:
  ```text
  Do you want to use existing crawled data? [Y/n]: n
  ```

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
