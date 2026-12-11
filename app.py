"""Local browser workspace for the WebCrawler pipeline."""
import json
import logging
import mimetypes
import os
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import quote, unquote, urlsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
CONTENT = ROOT / "content"
if not CONTENT.is_dir() and (ROOT / "Content").is_dir():
    CONTENT = ROOT / "Content"

DOMAIN = re.compile(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?")
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
executor = ThreadPoolExecutor(max_workers=1)
lock = Lock()
jobs = {}
indexes = {}


def site_url(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 2048:
        raise ValueError("Enter a website URL.")
    value = value.strip()
    parsed = urlsplit(value if "://" in value else "https://" + value)
    host = parsed.hostname or ""
    if (parsed.scheme not in {"http", "https"} or not DOMAIN.fullmatch(host)
            or "." not in host or parsed.username is not None or parsed.port is not None
            or any(char.isspace() for char in value)):
        raise ValueError("Enter an HTTP or HTTPS website URL without credentials or a custom port.")
    return parsed.geturl(), host.removeprefix("www.")


def image_info(domain, item):
    name = item.get("file_name", "")
    if (not isinstance(name, str) or not name or Path(name).name != name
            or Path(name).suffix.lower() not in IMAGE_TYPES
            or not (CONTENT / domain / "images" / name).is_file()):
        return None

    return {
        "src": f"/media/{quote(domain)}/{quote(name)}",
        "description": item.get("description") or "Website image",
        "source": item.get("source_page", ""),
        "original": item.get("url", ""),
    }


@lru_cache(maxsize=64)
def read_catalog(domain, data_version, image_version, index_version):
    folder = CONTENT / domain
    data = folder / "data.txt"
    with data.open(encoding="utf-8", errors="replace") as file:
        pages = sum(line.startswith("=== PAGE #") for line in file)
    images = []
    if image_version:
        try:
            metadata = json.loads((folder / "images_metadata.json").read_text())
            images = [asset for item in metadata if (asset := image_info(domain, item))]
        except (OSError, ValueError, TypeError, AttributeError):
            logging.warning("Could not read image catalog for %s", domain)
    return {
        "domain": domain, "pages": pages, "bytes": data.stat().st_size,
        "indexed": bool(index_version), "images": images,
    }


def catalog():
    sites = []
    if not CONTENT.exists():
        return sites
    for folder in sorted(CONTENT.iterdir()):
        if not DOMAIN.fullmatch(folder.name) or not (folder / "data.txt").is_file():
            continue
        try:
            versions = tuple(path.stat().st_mtime_ns if path.is_file() else 0 for path in (
                folder / "data.txt", folder / "images_metadata.json", folder / "local_vector_index.npz"
            ))
            sites.append(read_catalog(folder.name, *versions))
        except OSError:
            continue
    return sites


def update(job_id, **fields):
    with lock:
        jobs[job_id].update(fields)


def run_job(job_id, values):
    update(job_id, status="running", stage="load")
    try:
        from Combined import crawl_website, generate_response

        domain = values["domain"]
        if values["kind"] == "crawl":
            if values["cached"] and not (CONTENT / domain / "data.txt").is_file():
                raise ValueError("This site has no cached content. Select Fresh crawl to collect it.")
            if not values["cached"] and not os.getenv("APIFY_TOKEN"):
                raise ValueError("Add APIFY_TOKEN to .env to run a fresh crawl.")
            data = crawl_website(
                values["url"], max_crawl_pages=values["pages"], use_cached=values["cached"],
                vector_db_choice="2" if values["cloud"] else "1",
                on_stage=lambda stage: update(job_id, stage=stage),
            )
            with lock:
                indexes[domain] = data
                if len(indexes) > 4:
                    oldest = next(key for key in indexes if key != domain)
                    del indexes[oldest]
            result = {"domain": domain, "chunks": len(data["local_store"].metadata),
                      "engine": "Pinecone + local fallback" if data["pinecone_index"] is not None else "Local NumPy"}
        else:
            if not os.getenv("GOOGLE_API_KEY"):
                raise ValueError("Add GOOGLE_API_KEY to .env to generate answers.")
            data = indexes.get(domain)
            if data is None:
                if not (CONTENT / domain / "data.txt").is_file():
                    raise ValueError("Crawl or load this site before asking a question.")
                update(job_id, stage="index")
                data = crawl_website(values["url"], use_cached=True)
                if len(indexes) >= 4:
                    del indexes[next(iter(indexes))]
                indexes[domain] = data
            update(job_id, stage="retrieve")
            result = {}

            def evidence(matches, images, engine):
                result.update(matches=matches, engine=engine, images=[
                    asset for item in images if (asset := image_info(domain, item))
                ])
                update(job_id, stage="answer")

            answer = generate_response(data, values["question"], on_evidence=evidence)
            result["answer"] = answer.text or "Gemini returned an empty answer."
        update(job_id, status="done", stage="done", result=result)
    except ValueError as error:
        logging.exception("Pipeline request failed")
        message = str(error) if type(error) is ValueError and str(error).startswith(
            ("This site", "Add ", "Crawl or")
        ) else "The pipeline could not process this request. Check the server log for details."
        update(job_id, status="error", error=message)
    except Exception:
        logging.exception("Pipeline request failed")
        update(job_id, status="error",
               error="The pipeline could not complete this request. Check the server log and try again.")


def parse_job(path, payload):
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")
    url, domain = site_url(payload.get("url"))
    values = {"kind": path.removeprefix("/api/"), "url": url, "domain": domain}
    if path == "/api/crawl":
        pages = payload.get("pages", 75)
        if type(pages) is not int or not 1 <= pages <= 100:
            raise ValueError("Choose a page limit from 1 to 100.")
        values.update(pages=pages, cached=payload.get("cached") is True, cloud=payload.get("cloud") is True)
    else:
        question = payload.get("question")
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 2000:
            raise ValueError("Enter a question of up to 2,000 characters.")
        values["question"] = question.strip()
    return values


class Handler(BaseHTTPRequestHandler):
    def send_data(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, body):
        self.send_data(status, json.dumps(body).encode(), "application/json")

    def trusted_host(self):
        return self.headers.get("Host") in {
            f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"
        }

    def do_GET(self):
        if not self.trusted_host():
            return self.send_json(403, {"error": "Open the workspace from localhost."})
        path = unquote(urlsplit(self.path).path)
        static = {"/": "index.html", "/style.css": "style.css", "/app.js": "app.js"}
        if path in static:
            target = ROOT / "ui" / static[path]
        elif path == "/api/sites":
            return self.send_json(200, {"sites": catalog()})
        elif path.startswith("/api/jobs/"):
            with lock:
                state = jobs.get(path.rsplit("/", 1)[-1])
                state = dict(state) if state else None
            return self.send_json(200, state) if state else self.send_json(404, {"error": "Job not found."})
        elif match := re.fullmatch(r"/media/([a-z0-9][a-z0-9.-]*)/([^/]+)", path):
            domain, name = match.groups()
            target = CONTENT / domain / "images" / name
            if target.suffix.lower() not in IMAGE_TYPES or not target.resolve().is_relative_to(CONTENT.resolve()):
                return self.send_json(404, {"error": "Image not found."})
        else:
            return self.send_json(404, {"error": "Not found."})

        if not target.is_file():
            return self.send_json(404, {"error": "File not found."})
        self.send_data(200, target.read_bytes(), mimetypes.guess_type(target)[0] or "application/octet-stream")

    def do_POST(self):
        if not self.trusted_host():
            return self.send_json(403, {"error": "Open the workspace from localhost."})
        if self.path not in {"/api/crawl", "/api/ask"}:
            return self.send_json(404, {"error": "Not found."})
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers['Host']}":
            return self.send_json(403, {"error": "Open the workspace from localhost."})
        if self.headers.get_content_type() != "application/json":
            return self.send_json(415, {"error": "Send application/json."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                raise ValueError("Request body must be between 1 and 8,192 bytes.")
            payload = json.loads(self.rfile.read(size))
            values = parse_job(self.path, payload)
        except (ValueError, UnicodeError) as error:
            return self.send_json(400, {"error": str(error)})
        with lock:
            if any(job["status"] in {"queued", "running"} for job in jobs.values()):
                return self.send_json(409, {"error": "A pipeline job is already running. Check its progress and try again."})
            while len(jobs) >= 32:
                del jobs[next(iter(jobs))]
            job_id = uuid4().hex
            jobs[job_id] = {"status": "queued", "stage": "load"}
        executor.submit(run_job, job_id, values)
        self.send_json(202, {"id": job_id})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    port = int(os.environ.get("WEBCRAWLER_PORT", 8000))
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"WebCrawler workspace: http://127.0.0.1:{port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
