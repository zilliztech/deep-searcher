import unittest
from unittest.mock import MagicMock, patch

from deepsearcher.embedding import AssetFeedEmbedding


class TestAssetFeedEmbedding(unittest.TestCase):
    def _post(self, payloads):
        def fake(url, json, headers, timeout):
            payloads.append((url, json, headers))
            resp = MagicMock()
            resp.ok = True
            resp.json.return_value = {
                "data": [
                    {"index": i, "embedding": [float(t)] * 1024}
                    for i, t in reversed(list(enumerate(json["input"])))
                ]
            }
            return resp

        return fake

    @patch.dict("os.environ", {}, clear=True)
    def test_requires_api_key(self):
        with self.assertRaises(RuntimeError):
            AssetFeedEmbedding()

    @patch.dict("os.environ", {"ASSETFEED_API_KEY": "k"}, clear=True)
    def test_query_and_document_input_types(self):
        payloads = []
        emb = AssetFeedEmbedding()
        with patch("requests.post", side_effect=self._post(payloads)):
            self.assertEqual(len(emb.embed_query("1")), 1024)
            emb.embed_documents(["2"])
        self.assertEqual(payloads[0][1]["input_type"], "query")
        self.assertEqual(payloads[1][1]["input_type"], "document")
        self.assertEqual(payloads[0][0], "https://api.assetfeed.com/api/v1/models/embeddings")
        self.assertEqual(payloads[0][2]["Authorization"], "Bearer k")
        self.assertNotIn("python", payloads[0][2]["User-Agent"].lower())
        self.assertEqual(emb.dimension, 1024)

    @patch.dict("os.environ", {"ASSETFEED_API_KEY": "k"}, clear=True)
    def test_batches_are_capped_at_64_and_keep_order(self):
        payloads = []
        emb = AssetFeedEmbedding(batch_size=500)
        texts = [str(i) for i in range(150)]
        with patch("requests.post", side_effect=self._post(payloads)):
            out = emb.embed_documents(texts)
        self.assertEqual([len(p[1]["input"]) for p in payloads], [64, 64, 22])
        self.assertEqual([v[0] for v in out], [float(i) for i in range(150)])

    @patch.dict("os.environ", {"ASSETFEED_API_KEY": "k"}, clear=True)
    def test_http_error_is_raised_with_status(self):
        resp = MagicMock(ok=False, status_code=402, text="no credits")
        with patch("requests.post", return_value=resp):
            with self.assertRaisesRegex(RuntimeError, "402"):
                AssetFeedEmbedding().embed_query("x")


if __name__ == "__main__":
    unittest.main()
