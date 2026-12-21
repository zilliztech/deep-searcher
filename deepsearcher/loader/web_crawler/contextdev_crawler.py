"""Import a public web page as Markdown using Context.dev."""

import ipaddress
import json
import os
import re
import socket
from contextlib import closing
from http.client import HTTPException, HTTPSConnection
from urllib.parse import urlsplit

from langchain_core.documents import Document

from deepsearcher.loader.web_crawler.base import BaseCrawler

_MAX_BYTES = 2_000_000


def _api_key() -> str:
    key = os.getenv("CONTEXT_API_KEY", "")
    if not re.fullmatch(r"[!-~]+", key):
        raise ValueError("Set CONTEXT_API_KEY to a valid Context.dev API key")
    return key


def _check_public_url(url: str) -> None:
    # Context.dev receives the complete URL. Exclude credentials and signed query strings.
    if not url.isprintable() or len(url.encode()) > 2048 or any(c in url for c in " ?#\\"):
        raise ValueError("Expected a public HTTPS URL without a query or fragment")
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        port = parsed.port
    except ValueError:
        raise ValueError("Invalid page URL") from None
    if (
        parsed.scheme != "https"
        or parsed.username is not None
        or port not in (None, 443)
        or not re.fullmatch(r"(?:[a-z0-9-]+\.)+[a-z]{2,63}", host)
        or host.endswith((".localhost", ".internal", ".local", ".onion"))
    ):
        raise ValueError("Expected a public HTTPS URL")
    addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    if not addresses:
        raise ValueError("Could not resolve the page host")
    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])
        if not ip.is_global or ip.is_multicast:
            raise ValueError("Expected a public page host")


def _check_result(result: dict) -> None:
    if (
        not isinstance(result, dict)
        or result.get("error")
        or result.get("success", True) is not True
    ):
        raise ValueError("Context.dev scrape failed")


def _scrape(url: str, key: str) -> str:
    # Only connect to the API. Never forward the bearer token to the page or a redirect.
    with closing(HTTPSConnection("api.context.dev", timeout=30)) as connection:
        connection.request(
            "POST",
            "/v1/web/scrape",
            body=json.dumps({"url": url, "formats": {"markdown": True}}),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Accept-Encoding": "identity",
            },
        )
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Context.dev returned HTTP {response.status}")
            if response.getheader("Content-Encoding", "identity") != "identity":
                raise ValueError("Unexpected Context.dev response encoding")
            raw = response.read(_MAX_BYTES + 1)
            if len(raw) > _MAX_BYTES:
                raise ValueError("Context.dev response exceeds size limit")

    try:
        payload = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("Invalid Context.dev response") from None
    _check_result(payload)
    data = payload.get("data", payload)
    if data is not payload:
        _check_result(data)
    markdown = data.get("markdown")
    if isinstance(markdown, dict):
        _check_result(markdown)
        markdown = markdown.get("data")
    if (
        not isinstance(markdown, str)
        or not markdown.strip()
        or key in markdown
        or "\x00" in markdown
        or re.search(r"[\ud800-\udfff]", markdown)
    ):
        raise ValueError("Missing or invalid Context.dev Markdown")
    return markdown


class ContextDevCrawler(BaseCrawler):
    """Scrape one public HTTPS page per URL, without following links."""

    def __init__(self):
        super().__init__()
        _api_key()

    def crawl_url(self, url: str, **crawl_kwargs) -> list[Document]:
        """Return Markdown with the requested URL as its DeepSearcher reference."""
        if crawl_kwargs:
            raise ValueError("ContextDevCrawler only accepts page URLs")
        key = _api_key()
        if key in url:
            raise ValueError("Do not include the API key in a URL")
        try:
            _check_public_url(url)
            if _api_key() != key:
                raise RuntimeError("Context.dev credentials changed during DNS lookup")
            markdown = _scrape(url, key)
        except TimeoutError:
            raise TimeoutError("Context.dev request timed out") from None
        except (OSError, HTTPException):
            raise RuntimeError("Context.dev request failed") from None
        if _api_key() != key:
            raise RuntimeError("Context.dev credentials changed during the request")
        return [Document(page_content=markdown, metadata={"reference": url})]
