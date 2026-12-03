import os
from typing import List

import requests
from langchain_core.documents import Document

from deepsearcher.loader.web_crawler.base import BaseCrawler
from deepsearcher.utils import log

SPECSTREAM_EXTRACT_URL = "https://api.specstream.ai/v1/extract"
# The Extract API reads up to 20 URLs in one call.
MAX_URLS_PER_REQUEST = 20


class SpecStreamCrawler(BaseCrawler):
    """
    Web crawler using the SpecStream Extract API.

    This crawler sends URLs to the SpecStream Extract API, which returns the main text
    of each page (or PDF, Word and Excel document) in markdown format for further processing.
    """

    def __init__(self, **kwargs):
        """
        Initialize the SpecStreamCrawler.

        Args:
            **kwargs: Optional keyword arguments.
                format (str): Format of the returned text: "markdown" (default), "text" or "html".
                timeout (float): Request timeout in seconds (default: 60).

        Raises:
            ValueError: If the SPECSTREAM_API_KEY environment variable is not set.
        """
        super().__init__(**kwargs)
        self.api_key = os.getenv("SPECSTREAM_API_KEY")
        if not self.api_key:
            raise ValueError("Missing SPECSTREAM_API_KEY environment variable")
        self.format = kwargs.get("format", "markdown")
        self.timeout = kwargs.get("timeout", 60)

    def crawl_url(self, url: str, **crawl_kwargs) -> List[Document]:
        """
        Crawl a single URL using the SpecStream Extract API.

        Args:
            url: The URL to crawl.
            **crawl_kwargs: Optional keyword arguments (unused).

        Returns:
            A list containing a single Document object with the page content and metadata,
            or an empty list if the page could not be read.

        Raises:
            HTTPError: If the request to the SpecStream Extract API fails.
        """
        return self.crawl_urls([url], **crawl_kwargs)

    def crawl_urls(self, urls: List[str], **crawl_kwargs) -> List[Document]:
        """
        Crawl multiple URLs using the SpecStream Extract API, up to 20 URLs per request.

        Pages that could not be read (blocked, not found, empty, failed) are skipped
        with a warning.

        Args:
            urls: A list of URLs to crawl.
            **crawl_kwargs: Optional keyword arguments (unused).

        Returns:
            A list of Document objects with the page content and metadata.

        Raises:
            HTTPError: If a request to the SpecStream Extract API fails.
        """
        unique_urls = list(dict.fromkeys(urls))
        documents: List[Document] = []
        for start in range(0, len(unique_urls), MAX_URLS_PER_REQUEST):
            batch = unique_urls[start : start + MAX_URLS_PER_REQUEST]
            documents.extend(self._extract(batch))
        return documents

    def _extract(self, urls: List[str]) -> List[Document]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"urls": urls, "format": self.format}

        response = requests.post(
            SPECSTREAM_EXTRACT_URL, headers=headers, json=payload, timeout=self.timeout
        )
        if not response.ok:
            message = ""
            try:
                message = (response.json().get("error") or {}).get("message", "")
            except ValueError:
                pass
            if message:
                raise requests.exceptions.HTTPError(
                    f"{response.status_code} Error from SpecStream: {message}", response=response
                )
            response.raise_for_status()

        results = response.json().get("data", {}).get("results", [])
        documents: List[Document] = []
        for result in results:
            url = result.get("url")
            if result.get("status") != "ok":
                log.warning(
                    f"SpecStream could not read {url}: {result.get('status')} {result.get('reason', '')}".strip()
                )
                continue
            metadata = {"reference": url}
            for key in ("title", "published", "read_from"):
                if result.get(key) is not None:
                    metadata[key] = result[key]
            documents.append(Document(page_content=result.get("text") or "", metadata=metadata))
        return documents
