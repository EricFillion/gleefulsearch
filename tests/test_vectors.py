"""Regression checks for immutable vector indexes and the stdio adapter."""
import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from gleeful_search import GleefulSearch


class GleefulSearchTests(unittest.TestCase):
    def test_build_and_reopen_text_index(self):
        documents = ["The library opens at 9 AM.", "Return books by the door."]
        encoder = Mock()
        encoder.prompts = {"query": "Represent this sentence for searching relevant passages: "}
        encoder.encode.side_effect = [np.eye(2, dtype=np.float32), np.array([1.0, 0.0])]
        with TemporaryDirectory() as temp, patch(
            "sentence_transformers.SentenceTransformer", return_value=encoder
        ) as load:
            path = Path(temp) / "text-index"
            GleefulSearch().build(texts=documents, out_dir=path)
            encoder.encode.assert_called_once_with(documents, normalize_embeddings=True)
            for artifact in path.rglob("*"):
                if artifact.is_file():
                    self.assertNotIn(documents[0].encode(), artifact.read_bytes())

            vector_only = GleefulSearch(data_name=path, model_name=None)
            self.assertEqual(vector_only([1.0, 0.0]), [(0, 1.0)])
            with self.assertRaisesRegex(ValueError, "model_name=None disables text encoding"):
                vector_only("When does the library open?")
            load.assert_called_once()

            reopened = GleefulSearch(data_name=path)
            self.assertEqual(reopened([1.0, 0.0]), [(0, 1.0)])
            load.assert_called_once()
            self.assertEqual(reopened("When does the library open?"), [(0, 1.0)])
            encoder.encode.assert_called_with(
                "When does the library open?", prompt_name="query", normalize_embeddings=True
            )
            self.assertEqual(load.call_count, 2)

    def test_custom_model_persists_and_can_be_overridden_on_reopen(self):
        model_id = "sentence-transformers/all-MiniLM-L6-v2"
        encoder = Mock(prompts={})
        encoder.encode.side_effect = [np.eye(2), np.array([1., 0.]), np.array([0., 1.])]
        with TemporaryDirectory() as temp, patch(
            "sentence_transformers.SentenceTransformer", return_value=encoder
        ) as load:
            path = Path(temp) / "index"
            GleefulSearch(model_name=model_id).build(texts=["first", "second"], out_dir=path)
            metadata = path / "text-encoder.json"
            saved = metadata.read_bytes()
            self.assertEqual(json.loads(saved)["model_name"], model_id)
            self.assertEqual(GleefulSearch(data_name=path)("first"), [(0, 1.0)])
            encoder.encode.assert_called_with("first", prompt_name=None, normalize_embeddings=True)
            local_copy = Path(temp) / "model"
            local_copy.mkdir()
            self.assertEqual(GleefulSearch(path, model_name=local_copy)("second"), [(1, 1.0)])
            self.assertEqual([call.args[0] for call in load.call_args_list],
                             [model_id, model_id, str(local_copy.resolve())])
            self.assertTrue(all(call.kwargs["revision"] is None for call in load.call_args_list))
            self.assertEqual(metadata.read_bytes(), saved)

    @patch.dict(sys.modules, {"sentence_transformers": None})
    def test_build_call_and_reopen(self):
        search = GleefulSearch()
        with self.assertRaisesRegex(ValueError, "build an index"):
            search([1.0, 0.0])

        with TemporaryDirectory() as temp:
            path = Path(temp) / "index"
            vector_only = GleefulSearch(model_name=None)
            with self.assertRaisesRegex(ValueError, "model_name=None disables text encoding"):
                vector_only.build(texts=["first"], out_dir=path)
            self.assertFalse(path.exists())
            vector_only.build(vectors=[[0.0, 1.0]], out_dir=Path(temp) / "external")
            self.assertEqual(vector_only([0.0, 1.0]), [(0, 1.0)])
            search.build(
                [[1.0, 0.0], [0.0, 1.0]],
                out_dir=path,
                leaf_size=1,
            )
            self.assertEqual(search([1.0, 0.0]), [(0, 1.0)])
            reopened = GleefulSearch(data_name=path)
            with self.assertRaisesRegex(ValueError, "text queries require"):
                reopened("a text query")
            self.assertEqual(reopened([0.0, 1.0], limit=2, leaf_count=None), [(1, 1.0), (0, 0.0)])

    def test_reopen_external_ids_and_rank(self):
        vectors = np.eye(8, dtype="float32")
        ids = [2**64 - 1, 41, 23, 12, 87, 43, 71, 62]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "index"
            built = GleefulSearch()
            built.build(vectors, ids, out_dir=path, leaf_size=2)
            reopened = GleefulSearch(path)
            self.assertGreater(built.leaf_count, 1)
            self.assertFalse(list(path.rglob("data.jsonl")))
            for vector, point in zip(vectors, ids):
                self.assertEqual(reopened.search(vector, 1, leaf_count=None), [(point, 1.0)])
                self.assertEqual(reopened(vector, leaf_count=0), [])
                self.assertEqual(built.search(vector, 1), [(point, 1.0)])
            self.assertEqual(built.search(vectors[0], 0), [])
            for invalid in ([0.], [float("nan")] * 8):
                with self.assertRaises(ValueError):
                    built.search(invalid)
            with self.assertRaises(FileExistsError):
                built.build(vectors, ids, out_dir=path)

    def test_build_reads_offset_mmap_and_preserves_original_vectors(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(513)
            source = rng.standard_normal((103, 11)).astype(np.float32)
            np.save(root / "base.npy", source)
            view = np.load(root / "base.npy", mmap_mode="r")[3:]
            ids = np.arange(100, dtype=np.uint64) + np.uint64(2**63)
            built = GleefulSearch(model_name=None)
            built.build(view, ids, out_dir=root / "index", leaf_size=4)
            query = source[31]
            expected = np.argsort(-(source[3:] @ query))[:10]
            actual = built.search(query, 10, leaf_count=None)
            self.assertEqual([doc for doc, _ in actual], ids[expected].tolist())
            np.testing.assert_allclose([score for _, score in actual], source[3:][expected] @ query,
                                       rtol=1e-5, atol=1e-5)

    def test_strided_inputs_duplicates_and_empty_leaves(self):
        with TemporaryDirectory() as tmp, patch("gleeful_search._build_vectors._COPY_BYTES", 32):
            root = Path(tmp)
            x = np.tile(np.array([[7., 0., 3., 0.]]), (25, 1))[:, ::2]
            x[0] = [2., 1.]
            built = GleefulSearch(model_name=None)
            built.build(x, out_dir=root / "index", leaf_size=2)
            self.assertEqual(built([0., 1.], limit=25, leaf_count=None)[-1], (0, 1.))
            self.assertEqual(built([0., 1.], limit=1, leaf_count=None)[0][1], 3.)
            bad = x.copy()
            bad[-1, -1] = np.inf
            with self.assertRaisesRegex(ValueError, "finite"):
                built.build(bad, out_dir=root / "retry")
            self.assertFalse((root / "retry").exists())

    def test_failed_build_can_retry(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "index"
            search = GleefulSearch()
            for bad in ([1, 1], [-1, 2], [1], [2**64, 1]):
                with self.assertRaises(ValueError):
                    search.build([[1.0], [0.0]], bad, out_dir=path)
                self.assertFalse(path.exists())
            search.build([[1.0]], [99], out_dir=path)
            self.assertEqual(search.search([1.0]), [(99, 1.0)])

    def test_mcp_stdio_tools_and_search(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async def check(path):
            parameters = StdioServerParameters(command=sys.executable, args=["-m", "gleeful_search.mcp", str(path)])
            async with stdio_client(parameters) as (reader, writer), ClientSession(reader, writer) as session:
                await session.initialize()
                self.assertEqual({t.name for t in (await session.list_tools()).tools}, {
                    "build_index", "inspect_index", "search",
                    "push_to_hugging_face", "pull_from_hugging_face",
                })
                hit = await session.call_tool("search", {"vector": [1., 0.], "k": 1})
                self.assertFalse(hit.isError)
                self.assertEqual(hit.structuredContent["result"], [{"id": str(2**64 - 1), "score": 1.0}])

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "index"
            search = GleefulSearch()
            search.build([[1., 0.], [0., 1.]], [2**64 - 1, 7], out_dir=path)
            asyncio.run(check(path))
