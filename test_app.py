"""Tests for the Flask interface in app.py."""
import base64
import io
import unittest

import app as huff_app
import huff


class FlaskAppTests(unittest.TestCase):
    def setUp(self):
        huff_app.app.config["TESTING"] = True
        self.client = huff_app.app.test_client()

    def test_index_page(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Huffman Compression Tool", res.data)

    def test_api_compress_and_decompress_roundtrip_file(self):
        payload = "Héllo Huffman! \x00\xff ".encode("utf-8") * 100
        res = self.client.post(
            "/api/compress",
            data={"file": (io.BytesIO(payload), "sample.txt"), "verify": "true"},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["source_name"], "sample.txt")
        self.assertEqual(body["download_name"], "sample.txt.huf")
        self.assertEqual(body["original_bytes"], len(payload))
        self.assertTrue(body["verified"])
        self.assertGreater(len(body["codes"]), 0)

        compressed = base64.b64decode(body["file_b64"])
        self.assertEqual(huff.decompress_bytes(compressed), payload)

        dres = self.client.post(
            "/api/decompress",
            data={"file": (io.BytesIO(compressed), "sample.txt.huf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(dres.status_code, 200)
        dbody = dres.get_json()
        self.assertEqual(dbody["download_name"], "sample.txt")
        self.assertEqual(base64.b64decode(dbody["file_b64"]), payload)

    def test_api_compress_text_input(self):
        res = self.client.post(
            "/api/compress",
            data={"text": "aaaaabbbcc", "filename": "notes.txt"},
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["download_name"], "notes.txt.huf")
        self.assertEqual(body["original_bytes"], 10)
        self.assertEqual(body["unique_bytes"], 3)
        compressed = base64.b64decode(body["file_b64"])
        self.assertEqual(huff.decompress_bytes(compressed), b"aaaaabbbcc")

    def test_api_compress_empty_file(self):
        res = self.client.post(
            "/api/compress",
            data={"file": (io.BytesIO(b""), "empty.bin")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["original_bytes"], 0)
        self.assertIsNone(body["ratio"])
        self.assertTrue(body["verified"])

    def test_api_errors(self):
        res = self.client.post("/api/compress", data={})
        self.assertEqual(res.status_code, 400)
        self.assertIn("error", res.get_json())

        res2 = self.client.post(
            "/api/decompress",
            data={"file": (io.BytesIO(b"not a huf file"), "bad.huf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res2.status_code, 400)
        self.assertIn("error", res2.get_json())

    def test_direct_download_endpoints(self):
        original = b"abracadabra " * 50
        cres = self.client.post(
            "/compress",
            data={"file": (io.BytesIO(original), "abra.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(cres.status_code, 200)
        self.assertIn("abra.txt.huf", cres.headers.get("Content-Disposition", ""))
        self.assertEqual(cres.headers.get("X-Original-Bytes"), str(len(original)))

        dres = self.client.post(
            "/decompress",
            data={"file": (io.BytesIO(cres.data), "abra.txt.huf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(dres.status_code, 200)
        self.assertEqual(dres.data, original)


if __name__ == "__main__":
    unittest.main()
