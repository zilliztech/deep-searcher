import unittest
import os
from unittest.mock import patch, MagicMock

import requests
from langchain_core.documents import Document

from deepsearcher.loader.web_crawler import SpecStreamCrawler


def _mock_response(results=None, status_code=200, body=None):
    """Build a mock response of the SpecStream Extract API."""
    mock_response = MagicMock()
    mock_response.status_code = status_code
    mock_response.ok = status_code < 400
    mock_response.json.return_value = (
        body if body is not None else {"ok": True, "data": {"results": results or []}}
    )
    if status_code >= 400:
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            f"{status_code} Client Error"
        )
    return mock_response


def _ok_result(url, text="# Title\nSome content."):
    return {
        "url": url,
        "status": "ok",
        "title": "Example Page",
        "text": text,
        "published": "2026-01-15",
        "read_from": "live",
    }


class TestSpecStreamCrawler(unittest.TestCase):
    """Tests for the SpecStreamCrawler class."""

    @patch.dict(os.environ, {"SPECSTREAM_API_KEY": "fake-key"})
    def test_init_with_key(self):
        """Test initialization with API key in environment."""
        crawler = SpecStreamCrawler()
        self.assertEqual(crawler.api_key, "fake-key")
        self.assertEqual(crawler.format, "markdown")
        self.assertEqual(crawler.timeout, 60)

    @patch.dict(os.environ, {"SPECSTREAM_API_KEY": "fake-key"})
    def test_init_with_options(self):
        """Test initialization with custom format and timeout."""
        crawler = SpecStreamCrawler(format="text", timeout=30)
        self.assertEqual(crawler.format, "text")
        self.assertEqual(crawler.timeout, 30)

    @patch.dict(os.environ, {}, clear=True)
    def test_init_without_key(self):
        """Test initialization without API key raises ValueError."""
        with self.assertRaises(ValueError):
            SpecStreamCrawler()

    @patch.dict(os.environ, {"SPECSTREAM_API_KEY": "fake-key"})
    @patch("requests.post")
    def test_crawl_url(self, mock_post):
        """Test crawling a URL."""
        url = "https://example.com"
        mock_post.return_value = _mock_response([_ok_result(url)])

        crawler = SpecStreamCrawler()
        documents = crawler.crawl_url(url)

        # Check that requests.post was called correctly
        mock_post.assert_called_once_with(
            "https://api.specstream.ai/v1/extract",
            headers={
                "Authorization": "Bearer fake-key",
                "Content-Type": "application/json",
            },
            json={"urls": [url], "format": "markdown"},
            timeout=60,
        )

        # Check the results
        self.assertEqual(len(documents), 1)
        document = documents[0]
        self.assertIsInstance(document, Document)
        self.assertEqual(document.page_content, "# Title\nSome content.")
        self.assertEqual(document.metadata["reference"], url)
        self.assertEqual(document.metadata["title"], "Example Page")
        self.assertEqual(document.metadata["published"], "2026-01-15")
        self.assertEqual(document.metadata["read_from"], "live")

    @patch.dict(os.environ, {"SPECSTREAM_API_KEY": "fake-key"})
    @patch("requests.post")
    def test_crawl_url_without_optional_fields(self, mock_post):
        """Test that missing optional fields are left out of the metadata."""
        url = "https://example.com"
        mock_post.return_value = _mock_response(
            [{"url": url, "status": "ok", "title": None, "text": "Plain text", "published": None}]
        )

        crawler = SpecStreamCrawler()
        documents = crawler.crawl_url(url)

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].metadata, {"reference": url})

    @patch.dict(os.environ, {"SPECSTREAM_API_KEY": "fake-key"})
    @patch("requests.post")
    def test_crawl_url_skips_unread_pages(self, mock_post):
        """Test that pages with a status other than ok are skipped."""
        mock_post.return_value = _mock_response(
            [
                _ok_result("https://example.com"),
                {
                    "url": "https://example.org/missing",
                    "status": "not_found",
                    "title": None,
                    "text": "404 page text",
                    "published": None,
                    "reason": "The page does not exist on the site.",
                },
            ]
        )

        crawler = SpecStreamCrawler()
        documents = crawler.crawl_urls(["https://example.com", "https://example.org/missing"])

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].metadata["reference"], "https://example.com")

    @patch.dict(os.environ, {"SPECSTREAM_API_KEY": "fake-key"})
    @patch("requests.post")
    def test_crawl_urls_batches(self, mock_post):
        """Test that URLs are sent in batches of at most 20, without duplicates."""
        urls = [f"https://example.com/page{i}" for i in range(25)]

        def respond(*args, **kwargs):
            return _mock_response([_ok_result(url) for url in kwargs["json"]["urls"]])

        mock_post.side_effect = respond

        crawler = SpecStreamCrawler()
        documents = crawler.crawl_urls(urls + [urls[0]])

        # Check that requests.post was called twice, with 20 and 5 URLs
        self.assertEqual(mock_post.call_count, 2)
        self.assertEqual(mock_post.call_args_list[0].kwargs["json"]["urls"], urls[:20])
        self.assertEqual(mock_post.call_args_list[1].kwargs["json"]["urls"], urls[20:])

        # Check that each document has the correct reference
        self.assertEqual(len(documents), 25)
        references = [doc.metadata["reference"] for doc in documents]
        self.assertEqual(references, urls)

    @patch.dict(os.environ, {"SPECSTREAM_API_KEY": "fake-key"})
    @patch("requests.post")
    def test_crawl_url_api_error(self, mock_post):
        """Test that an API error is raised with its message."""
        mock_post.return_value = _mock_response(
            status_code=402,
            body={"error": {"code": "insufficient_balance", "message": "Add balance to continue."}},
        )

        crawler = SpecStreamCrawler()
        with self.assertRaises(requests.exceptions.HTTPError) as context:
            crawler.crawl_url("https://example.com")
        self.assertIn("402", str(context.exception))
        self.assertIn("Add balance to continue.", str(context.exception))

    @patch.dict(os.environ, {"SPECSTREAM_API_KEY": "fake-key"})
    @patch("requests.post")
    def test_crawl_url_http_error(self, mock_post):
        """Test that an HTTP error without an error body is propagated."""
        mock_response = _mock_response(status_code=500)
        mock_response.json.side_effect = ValueError("No JSON")
        mock_post.return_value = mock_response

        crawler = SpecStreamCrawler()
        with self.assertRaises(requests.exceptions.HTTPError):
            crawler.crawl_url("https://example.com")


if __name__ == "__main__":
    unittest.main()
