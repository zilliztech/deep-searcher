import json
import socket
from http.client import HTTPException
from unittest.mock import patch

import pytest

from deepsearcher.configuration import Configuration, ModuleFactory
from deepsearcher.loader.splitter import split_docs_to_chunks
from deepsearcher.loader.web_crawler import ContextDevCrawler

URL = "https://www.example.org/guide"
KEY = "test-credential"
MODULE = "deepsearcher.loader.web_crawler.contextdev_crawler"


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setenv("CONTEXT_API_KEY", KEY)
    with patch(f"{MODULE}.HTTPSConnection") as connect, patch.object(socket, "getaddrinfo") as dns:
        dns.return_value = [(None, None, None, None, ("93.184.216.34", 443))]
        response = connect.return_value.getresponse.return_value.__enter__.return_value
        response.status = 200
        response.getheader.return_value = "identity"
        response.read.return_value = json.dumps({"markdown": {"data": "# Résumé"}}).encode()
        yield connect, response, dns


def test_factory_and_ingestion(service):
    connect, response, _ = service
    config = Configuration()
    config.set_provider_config("web_crawler", "ContextDevCrawler", {})
    crawler = ModuleFactory(config).create_web_crawler()
    documents = crawler.crawl_urls([URL, URL + "/two"])
    connect.assert_called_with("api.context.dev", timeout=30)
    assert connect.call_count == 2
    call = connect.return_value.request.call_args_list[0]
    assert call.args == ("POST", "/v1/web/scrape")
    assert call.kwargs["headers"]["Authorization"] == f"Bearer {KEY}"
    assert json.loads(call.kwargs["body"]) == {"url": URL, "formats": {"markdown": True}}
    assert [doc.metadata for doc in documents] == [{"reference": URL}, {"reference": URL + "/two"}]
    chunks = split_docs_to_chunks(documents)
    assert [chunk.reference for chunk in chunks] == [URL, URL + "/two"]
    assert chunks[0].text == "# Résumé"


@pytest.mark.parametrize("key", ["", " ", "test\nother", "foo bar"])
def test_missing_or_invalid_key(service, monkeypatch, key):
    connect, _, dns = service
    monkeypatch.setenv("CONTEXT_API_KEY", key)
    with pytest.raises(ValueError, match="CONTEXT_API_KEY"):
        ContextDevCrawler()
    dns.assert_not_called()
    connect.assert_not_called()


def test_removed_and_rotated_credentials(service, monkeypatch):
    connect, response, _ = service
    crawler = ContextDevCrawler()
    crawler.crawl_url(URL)
    monkeypatch.delenv("CONTEXT_API_KEY")
    with pytest.raises(ValueError, match="CONTEXT_API_KEY"):
        crawler.crawl_url(URL)
    assert connect.call_count == 1
    monkeypatch.setenv("CONTEXT_API_KEY", "replacement")

    def rotate_key(size):
        monkeypatch.setenv("CONTEXT_API_KEY", "another")
        return b'{"data":{"markdown":"discard"}}'

    response.read.side_effect = rotate_key
    with pytest.raises(RuntimeError, match="changed"):
        crawler.crawl_url(URL)
    assert (
        connect.return_value.request.call_args.kwargs["headers"]["Authorization"]
        == "Bearer replacement"
    )


@pytest.mark.parametrize(
    "url",
    [
        "http://example.org",
        "file:///etc/hosts",
        "https://127.1",
        "https://10.1",
        "https://[::1]",
        "https://localhost",
        "https://internal.local",
        "https://2130706433",
        "https://127.0.0.1",
        "https://a:secret@example.org",
        "https://example.org:8443",
        URL + "?token=secret",
        URL + "#fragment",
        URL + "/" + KEY,
        URL + "\n",
        URL + "x" * 2048,
    ],
)
def test_non_public_or_sensitive_url(service, url):
    connect, _, dns = service
    with pytest.raises(ValueError):
        ContextDevCrawler().crawl_url(url)
    dns.assert_not_called()
    connect.assert_not_called()


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.1", "::1", "fe80::1", "fc00::1"])
def test_mixed_public_and_local_addresses(service, ip):
    connect, _, dns = service
    dns.return_value.append((None, None, None, None, (ip, 443)))
    with pytest.raises(ValueError, match="public"):
        ContextDevCrawler().crawl_url(URL)
    connect.assert_not_called()


@pytest.mark.parametrize("status", [301, 307, 401, 402, 403, 429, 500, 503])
def test_no_redirect_or_retry(service, status):
    connect, response, _ = service
    response.status = status
    with pytest.raises(RuntimeError, match=str(status)):
        ContextDevCrawler().crawl_url(URL)
    connect.assert_called_once()
    response.read.assert_not_called()
    connect.return_value.close.assert_called_once()


@pytest.mark.parametrize("error", [TimeoutError, OSError, HTTPException, KeyboardInterrupt])
@pytest.mark.parametrize("stage", ["request", "read"])
def test_transport_errors_and_cancellation(service, error, stage):
    connect, response, _ = service
    operation = connect.return_value.request if stage == "request" else response.read
    operation.side_effect = error(KEY)
    expected = error if error in (TimeoutError, KeyboardInterrupt) else RuntimeError
    with pytest.raises(expected) as caught:
        ContextDevCrawler().crawl_url(URL)
    if error is not KeyboardInterrupt:
        assert KEY not in str(caught.value)
    connect.return_value.close.assert_called_once()


@pytest.mark.parametrize(
    "body",
    [
        b"oops",
        b'{"error":"failed","markdown":"partial"}',
        b'{"data":{"markdown":{"data":"partial","error":"failed"}}}',
        b"[]",
        b"{}",
        b'{"markdown":"  "}',
        b'{"markdown":null}',
        b'{"markdown":{"success":false,"data":"partial"}}',
        b'{"success":false,"markdown":"x"}',
        b'{"markdown":"test-credential"}',
        b'{"markdown":42}',
        pytest.param(b"x" * 2_000_001, id="oversized"),
    ],
)
def test_invalid_or_unsafe_content(service, body):
    _, response, _ = service
    response.read.return_value = body
    with pytest.raises(ValueError) as caught:
        ContextDevCrawler().crawl_url(URL)
    assert KEY not in str(caught.value)
    response.read.assert_called_once_with(2_000_001)


def test_reject_compressed_response(service):
    _, response, _ = service
    response.getheader.return_value = "gzip"
    with pytest.raises(ValueError, match="encoding"):
        ContextDevCrawler().crawl_url(URL)
    response.read.assert_not_called()


def test_revocation_during_dns(service, monkeypatch):
    connect, _, dns = service

    def revoke(*args, **kwargs):
        monkeypatch.delenv("CONTEXT_API_KEY")
        return dns.return_value

    dns.side_effect = revoke
    with pytest.raises(ValueError, match="CONTEXT_API_KEY"):
        ContextDevCrawler().crawl_url(URL)
    connect.assert_not_called()


def test_never_reflect_a_malformed_port(service):
    with pytest.raises(ValueError) as caught:
        ContextDevCrawler().crawl_url("https://example.org:private")
    assert "private" not in str(caught.value)


def test_reject_recursive_crawl_options(service):
    connect, _, _ = service
    with pytest.raises(ValueError, match="only accepts"):
        ContextDevCrawler().crawl_urls([URL], max_depth=2)
    connect.assert_not_called()


def test_wrapped_response_and_secret_free_reference(service):
    _, response, _ = service
    response.read.return_value = json.dumps(
        {"data": {"markdown": "Sample", "metadata": {"token": KEY}}}
    ).encode()
    (document,) = ContextDevCrawler().crawl_url(URL)
    assert document.page_content == "Sample"
    assert document.metadata == {"reference": URL}
