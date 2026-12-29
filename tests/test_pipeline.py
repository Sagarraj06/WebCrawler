"""Offline CrawlLens tests. Keep SDK substitutes private to the test module."""
import importlib.util
import os
from pathlib import Path
import ssl
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document
import langchain_text_splitters
# Import before patch.dict restores sys.modules so NumPy's native modules stay loaded.
import numpy as np


def load_pipeline():
    spec = importlib.util.find_spec("Combined")
    module = importlib.util.module_from_spec(spec)
    adapters = {name: Mock() for name in (
        "langchain_community.document_loaders", "langchain_huggingface",
        "pinecone", "google", "apify_client",
    )}
    # Restore the application's process-wide SSL overrides after import.
    with patch.dict(sys.modules, adapters), patch("dotenv.load_dotenv"), \
            patch.object(ssl, "create_default_context", ssl.create_default_context), \
            patch.object(ssl, "_create_default_https_context", ssl._create_default_https_context):
        spec.loader.exec_module(module)
    return module


pipeline = load_pipeline()
URL = "https://example.org"


class PipelineTests(unittest.TestCase):
    def test_pipeline_keeps_numpy_registered(self):
        self.assertIs(sys.modules.get("numpy"), np)
        self.assertIs(pipeline.np, np)

    def substitute(self, replacement):
        value = replacement.start()
        self.addCleanup(replacement.stop)
        return value

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.substitute(patch.object(pipeline, "BASE_CONTENT_DIR", Path(folder.name)))
        self.substitute(patch.dict(os.environ, {
            "APIFY_TOKEN": "test", "GOOGLE_API_KEY": "test",
        }, clear=True))
        self.substitute(patch("builtins.print"))
        self.actor = self.substitute(patch.object(pipeline, "ApifyClient")).return_value
        self.embed = self.substitute(patch.object(pipeline, "EmbeddingsModel")).return_value
        self.embed.embed_documents.return_value = [[1, 0]]
        self.embed.embed_query.return_value = [1, 0]
        self.generate = self.substitute(patch.object(pipeline.genai, "Client")).return_value.models.generate_content
        loader = self.substitute(patch.object(pipeline, "TextLoader"))
        loader.side_effect = lambda path, encoding: Mock(
            load=lambda: [Document(page_content=Path(path).read_text(encoding=encoding))]
        )

    def test_domain_cache_isolation(self):
        paths = pipeline.get_site_paths(URL)
        alias = pipeline.get_site_paths("www.EXAMPLE.org:443/docs")
        other = pipeline.get_site_paths("other.org")
        self.assertEqual(paths["vector_cache_file"], alias["vector_cache_file"])
        self.assertNotEqual(paths["vector_cache_file"], other["vector_cache_file"])

    def test_images_resolve_lazy_urls_and_deduplicate_markdown(self):
        html = ('<figure><img data-src="/lab.jpg"><figcaption>Lab</figcaption></figure>'
                '<img src="pixel.gif"><img src="data:image/png;base64,abc">')
        markdown = f"![Duplicate]({URL}/lab.jpg) ![Map]({URL}/map.png)"
        self.assertEqual(pipeline.extract_images_from_content(html, markdown, URL), [
            dict(url=URL + "/lab.jpg", description="Lab", page=URL),
            dict(url=URL + "/map.png", description="Map", page=URL),
        ])

    def test_chunk_overlap(self):
        chunks = pipeline.split_docs([Document(page_content="abcdefghij")], 6, 2)
        self.assertEqual([doc.page_content for doc in chunks], ["abcdef", "efghij"])

    def test_cosine_ranking_and_limit(self):
        store = pipeline.LocalVectorStore([[100, 100], [1, 0], [-1, 0]], [{}, {}, {}])
        hits = store.query([2, 0], top_k=2)["matches"]
        self.assertEqual([hit["id"] for hit in hits], ["local_doc_1", "local_doc_0"])
        self.assertAlmostEqual(hits[1]["score"], 2 ** -0.5, places=6)

    def test_empty_index(self):
        self.assertEqual(pipeline.LocalVectorStore().query([1, 0]), {"matches": []})

    def test_zero_vector_has_finite_score(self):
        store = pipeline.LocalVectorStore([[0, 0]], [{}])
        self.assertEqual(store.query([1, 0])["matches"][0]["score"], 0)

    def test_crawl_to_index(self):
        self.actor.dataset.return_value.iterate_items.return_value = [{
            "url": URL + "/labs", "metadata": {"title": "Research"},
            "text": "Open weekdays", "html": '<img src="/lab.jpg" alt="Lab">',
        }]
        with patch.object(pipeline, "download_images", return_value=[]) as download:
            result = pipeline.crawl_website(URL, max_crawl_pages=3)
        options = self.actor.actor.return_value.call.call_args.kwargs["run_input"]
        self.assertEqual(options["maxCrawlPages"], 3)
        self.assertEqual(options["crawlerType"], "playwright:adaptive")
        download.assert_called_once()
        text = result["local_store"].metadata[0]["text"]
        for expected in ("Research", "Open weekdays", URL + "/labs", URL + "/lab.jpg"):
            self.assertIn(expected, text)

    def test_cached_index_skips_crawl_and_embedding(self):
        paths = pipeline.get_site_paths(URL)
        Path(paths["data_file"]).write_text("Example")
        pipeline.LocalVectorStore([[1, 0]], [{"text": "Example"}]).save(paths["vector_cache_file"])
        store = pipeline.crawl_website(URL, use_cached=True)["local_store"]
        self.actor.actor.assert_not_called()
        self.embed.embed_documents.assert_not_called()
        self.assertEqual(store.query([1, 0])["matches"][0]["metadata"]["text"], "Example")

    def test_corrupt_cache_rebuilds_from_saved_text(self):
        paths = pipeline.get_site_paths(URL)
        Path(paths["data_file"]).write_text("Example")
        Path(paths["vector_cache_file"]).write_bytes(b"broken")
        pipeline.crawl_website(URL, use_cached=True)
        self.embed.embed_documents.assert_called_once_with(["Example"])
        self.assertIsNotNone(pipeline.LocalVectorStore.load(paths["vector_cache_file"]))

    def test_cloud_failure_uses_top_six_local_passages(self):
        index = Mock()
        index.query.side_effect = TimeoutError()
        store = pipeline.LocalVectorStore(
            [[1, i] for i in range(7)], [{"text": f"doc-{i}"} for i in range(7)]
        )
        evidence = Mock()
        data = dict(local_store=store, embeddings=self.embed, use_pinecone=True,
                    pinecone_index=index, namespace="example_org", url=URL)
        pipeline.generate_response(data, "Opening hours?", on_evidence=evidence)
        index.query.assert_called_once_with(vector=[1, 0], top_k=6,
                                            include_metadata=True, namespace="example_org")
        hits, images, engine = evidence.call_args.args
        self.assertEqual(engine, "Local NumPy")
        self.assertEqual([hit["text"] for hit in hits], [f"doc-{i}" for i in range(6)])
        prompt = self.generate.call_args.kwargs["contents"]
        self.assertIn("Opening hours?", prompt)
        for hit in hits:
            self.assertIn(hit["text"], prompt)
        self.assertNotIn("doc-6", prompt)
