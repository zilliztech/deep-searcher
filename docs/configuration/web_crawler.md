# Web Crawler Configuration

DeepSearcher supports various web crawlers to collect data from websites for processing and indexing.

## 📝 Basic Configuration

```python
config.set_provider_config("web_crawler", "(WebCrawlerName)", "(Arguments dict)")
```

## 📋 Available Web Crawlers

| Crawler | Description | Key Feature |
|---------|-------------|-------------|
| **FireCrawlCrawler** | Cloud-based web crawling service | Simple API, managed service |
| **Crawl4AICrawler** | Browser automation crawler | Full JavaScript support |
| **ContextDevCrawler** | Public HTTPS pages | Markdown with a source reference |
| **JinaCrawler** | Content extraction service | High accuracy parsing |
| **DoclingCrawler** | Doc processing with crawling | Multiple format support |

## 🔍 Web Crawler Options

### FireCrawl

[FireCrawl](https://docs.firecrawl.dev/introduction) is a cloud-based web crawling service designed for AI applications.

**Key features:**
- Simple API
- Managed Service
- Advanced Parsing

```python
config.set_provider_config("web_crawler", "FireCrawlCrawler", {})
```

??? tip "Setup Instructions"

    1. Sign up for FireCrawl and get an API key
    2. Set the API key as an environment variable:
       ```bash
       export FIRECRAWL_API_KEY="your_api_key"
       ```
    3. For more information, see the [FireCrawl documentation](https://docs.firecrawl.dev/introduction)

### Context.dev

Use [Context.dev](https://docs.context.dev/api-reference/web-scraping/scrape) to
import individual documentation pages without running a local browser. Each
URL is sent to Context.dev and may consume credits. Only use trusted public HTTPS
pages. Keep secrets out of paths. The crawler rejects credentials in URLs,
query strings, fragments, custom ports and hosts resolving to non-public addresses.

Set `CONTEXT_API_KEY` in your environment using your own
[API key](https://www.context.dev/dashboard/api-keys). From the checkout, run
`uv sync --frozen` and then the following with `uv run --frozen python`.
This checks extraction and chunk references without an LLM or vector database.

```python
from deepsearcher.configuration import Configuration, ModuleFactory
from deepsearcher.loader.splitter import split_docs_to_chunks

config = Configuration()
config.set_provider_config("web_crawler", "ContextDevCrawler", {})
crawler = ModuleFactory(config).create_web_crawler()
url = "https://docs.python.org/3/library/textwrap.html"
documents = crawler.crawl_urls([url])
chunks = split_docs_to_chunks(documents)
assert chunks and all(chunk.reference == url for chunk in chunks)
print(len(chunks), chunks[0].reference)
```

To index pages, select the same provider before calling `init_config(config)`
and use `load_from_website(urls=[url])` with your configured embedding model
and vector database. Each URL produces one document with its original URL in
`metadata["reference"]`. Treat the extracted Markdown as untrusted text.

The crawler does not follow links or accept recursive crawl options. A missing
key, a failed scrape or an API response larger than 2,000,000 bytes stops the
import. Removing the key prevents future requests and leaves indexed data intact.
Select your previous crawler to switch back.

### Crawl4AI

[Crawl4AI](https://docs.crawl4ai.com/) is a Python package for web crawling with browser automation capabilities.

```python
config.set_provider_config("web_crawler", "Crawl4AICrawler", {"browser_config": {"headless": True, "verbose": True}})
```

??? tip "Setup Instructions"

    1. Install Crawl4AI:
       ```bash
       pip install crawl4ai
       ```
    2. Run the setup command:
       ```bash
       crawl4ai-setup
       ```
    3. For more information, see the [Crawl4AI documentation](https://docs.crawl4ai.com/)

### Jina Reader

[Jina Reader](https://jina.ai/reader/) is a service for extracting content from web pages with high accuracy.

```python
config.set_provider_config("web_crawler", "JinaCrawler", {})
```

??? tip "Setup Instructions"

    1. Get a Jina API key
    2. Set the API key as an environment variable:
       ```bash
       export JINA_API_TOKEN="your_api_key"
       # or
       export JINAAI_API_KEY="your_api_key"
       ```
    3. For more information, see the [Jina Reader documentation](https://jina.ai/reader/)

### Docling Crawler

[Docling](https://docling-project.github.io/docling/) provides web crawling capabilities alongside its document processing features.

```python
config.set_provider_config("web_crawler", "DoclingCrawler", {})
```

??? tip "Setup Instructions"

    1. Install Docling:
       ```bash
       pip install docling
       ```
    2. For information on supported formats, see the [Docling documentation](https://docling-project.github.io/docling/usage/supported_formats/#supported-output-formats) 