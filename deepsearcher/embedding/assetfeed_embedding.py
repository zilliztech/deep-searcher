import os
from typing import List

import requests

from deepsearcher.embedding.base import BaseEmbedding

ASSETFEED_EMBEDDING_API = "https://api.assetfeed.com/api/v1/models/embeddings"
ASSETFEED_MAX_BATCH = 64  # the endpoint accepts at most 64 inputs per request


class AssetFeedEmbedding(BaseEmbedding):
    """
    AssetFeed embedding model implementation.

    Uses the OpenAI-format embeddings endpoint of AssetFeed. Queries are sent with
    input_type "query" and documents with input_type "document". The vectors have
    1024 dimensions.

    For more information, see: https://assetfeed.com/models/embeddings
    """

    def __init__(self, model="assetfeed/assetfeed-embed-v1", batch_size=64, **kwargs):
        """
        Initialize the AssetFeed embedding model.

        Args:
            model (str): The model identifier. Default is "assetfeed/assetfeed-embed-v1".
            batch_size (int): Maximum number of texts per request, capped at 64.
            **kwargs: Additional keyword arguments.
                - api_key (str, optional): The AssetFeed API key. If not provided,
                  it will be read from the ASSETFEED_API_KEY environment variable.

        Raises:
            RuntimeError: If no API key is provided or found in environment variables.
        """
        self.model = model
        api_key = kwargs.pop("api_key", None) or os.getenv("ASSETFEED_API_KEY")
        if not api_key:
            raise RuntimeError("api_key is required for AssetFeedEmbedding")
        self.api_key = api_key
        self.batch_size = max(1, min(batch_size, ASSETFEED_MAX_BATCH))

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query text."""
        return self._embed_input([text], "query")[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed document texts in requests of at most `batch_size` inputs."""
        embeddings: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            embeddings.extend(self._embed_input(texts[i : i + self.batch_size], "document"))
        return embeddings

    def _embed_input(self, input: List[str], input_type: str) -> List[List[float]]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            # Cloudflare in front of the API rejects the default python-requests agent.
            "User-Agent": "deepsearcher-assetfeed-embedding",
        }
        payload = {"model": self.model, "input": input, "input_type": input_type}
        response = requests.post(ASSETFEED_EMBEDDING_API, json=payload, headers=headers, timeout=60)
        if not response.ok:
            # 401 invalid key, 402 out of credits, 429 rate limited.
            raise RuntimeError(
                f"AssetFeed embedding failed ({response.status_code}): {response.text}"
            )
        result = sorted(response.json()["data"], key=lambda x: x["index"])
        if len(result) != len(input):
            raise RuntimeError(f"AssetFeed returned {len(result)} vectors for {len(input)} inputs")
        return [res["embedding"] for res in result]

    @property
    def dimension(self) -> int:
        """The number of dimensions in the embedding vectors (1024)."""
        return 1024
