"""Exercise the installed adapter over stdio. A private live Hub round trip is opt-in."""

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from local_hub import LocalHub
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def serve_with_local_hub(root):
    """Replace only the Hub network boundary. Keep the engine, bundling and stdio real."""
    from gleeful_search.mcp import create_server

    with patch("gleeful_search._hub.HfApi", return_value=LocalHub(root)):
        create_server().run(transport="stdio")


@asynccontextmanager
async def session_for(*, local_hub=None):
    if local_hub is not None:
        command = sys.executable
        args = [str(Path(__file__).resolve()), str(local_hub)]
    else:
        command = str(Path(sys.executable).with_name("gleeful-search-mcp"))
        args = []
    # MCP forwards a small environment by default. Preserve SDK and model-cache
    # settings so the real subprocess uses the same credentials as the test.
    env = {k: v for k, v in os.environ.items() if k.startswith(("HF_", "TOKENIZERS_", "OMP_"))}
    params = StdioServerParameters(command=command, args=args, env=env)
    async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as session:
        await session.initialize()
        yield session


class IndexMCPTests(unittest.IsolatedAsyncioTestCase):
    async def call(self, session, tool, **args):
        response = await session.call_tool(tool, args)
        self.assertFalse(response.isError, response.content)
        return response.structuredContent

    async def test_local_round_trip_and_failures(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            matrix = root / "vectors.npy"
            np.save(matrix, np.eye(4, dtype=np.float32))
            async with session_for(local_hub=root) as session:
                invalid = await session.call_tool("inspect_index", {})
                self.assertTrue(invalid.isError)
                out = str(root / "original")
                result = await self.call(session, "build_index", out_dir=out, input_path=str(matrix),
                                         ids=[str(2**64 - 1), 2, 3, 4], leaf_size=1)
                path = result["index_path"]
                details = await self.call(session, "inspect_index", index_path=path)
                self.assertEqual(details["dimension"], 4)
                self.assertGreater(details["leaf_count"], 1)
                self.assertIs(details["accepts_text"], False)
                self.assertIsNone(details["encoder"])
                query = {"vector": [1, 0, 0, 0], "k": 1}
                expected = {"result": [{"id": str(2**64 - 1), "score": 1.0}]}
                self.assertEqual(await self.call(session, "search", index_path=path, leaf_count=None, **query), expected)
                self.assertEqual(await self.call(session, "search", index_path=path, leaf_count=0, **query),
                                 {"result": []})
                for args in ({"text": "a question"}, {"vector": [1], "text": "both"}, {"vector": [1]}):
                    self.assertTrue((await session.call_tool("search", {"index_path": path, **args})).isError)
                self.assertTrue((await session.call_tool("build_index", {"vectors": [[1]], "out_dir": out})).isError)

                repo = "local/test-index"
                def push_args(index_path):
                    return {"repo_id": repo, "index_path": index_path}

                (Path(path) / "notes.txt").write_text("application-owned source material")
                first = await self.call(session, "push_to_hugging_face", **push_args(path))
                second = await self.call(session, "build_index", out_dir=str(root / "other"), vectors=[[0.5]])
                await self.call(session, "push_to_hugging_face", **push_args(second["index_path"]))
                download = await self.call(session, "pull_from_hugging_face", repo_id=repo, revision=first["revision"],
                                           out_dir=str(root / "download"))
                self.assertEqual(download["revision"], first["revision"])
                self.assertFalse((Path(download["index_path"]) / "notes.txt").exists())
                self.assertEqual(await self.call(session, "search", index_path=download["index_path"], **query), expected)
                head = await self.call(session, "pull_from_hugging_face", repo_id=repo, out_dir=str(root / "head-index"))
                self.assertNotEqual(head["revision"], first["revision"])
                self.assertEqual((await self.call(session, "inspect_index", index_path=head["index_path"]))["dimension"], 1)
                self.assertTrue((await session.call_tool("pull_from_hugging_face", {
                    "repo_id": repo, "out_dir": download["index_path"],
                })).isError)
                self.assertTrue((await session.call_tool("push_to_hugging_face", {
                    **push_args(path), "private": False,
                })).isError)
                broken = root / "snapshots" / "broken"
                broken.mkdir()
                with ZipFile(broken / "gleeful-index.zip", "w") as bundle:
                    bundle.writestr("incomplete", "bad index")
                dest = root / "retry"
                self.assertTrue((await session.call_tool("pull_from_hugging_face", {
                    "repo_id": repo, "revision": "broken", "out_dir": str(dest),
                })).isError)
                self.assertFalse(dest.exists())
                await self.call(session, "pull_from_hugging_face", repo_id=repo, out_dir=str(dest))

    @unittest.skipUnless(os.getenv("GLEEFUL_TEST_HUB_REPO"), "set GLEEFUL_TEST_HUB_REPO for a live private upload")
    async def test_live_text_index_round_trip(self):
        from huggingface_hub import HfApi
        repo = os.environ["GLEEFUL_TEST_HUB_REPO"]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            corpus = root / "documents.txt"
            corpus.write_text("Mars is called the Red Planet.\nA violin has four strings.\n", encoding="utf-8")
            async with session_for() as session:
                original = await self.call(session, "build_index", input_path=str(corpus), ids=["91", "92"],
                                           out_dir=str(root / "original"))
                query = {"text": "Which planet is called the Red Planet?", "k": 2, "leaf_count": None}
                hits = await self.call(session, "search", **original, **query)
                self.assertEqual(hits["result"][0]["id"], "91")
                details = await self.call(session, "inspect_index", **original)
                self.assertTrue(details["accepts_text"])
                self.assertEqual(details["encoder"]["model_name"], "Snowflake/snowflake-arctic-embed-xs")
                uploaded = await self.call(session, "push_to_hugging_face", **original, repo_id=repo, private=True)
            # Restart the installed server to exclude any dependence on its reader cache.
            async with session_for() as session:
                restored = await self.call(session, "pull_from_hugging_face", **uploaded, out_dir=str(root / "restored"))
                self.assertEqual(restored["revision"], uploaded["revision"])
                result = await self.call(session, "search", index_path=restored["index_path"],
                                         model_name=details["encoder"]["model_name"], **query)
                self.assertEqual(result, hits)
                original_files = sorted(p.relative_to(root / "original") for p in (root / "original").rglob("*") if p.is_file())
                for name in original_files:
                    self.assertEqual((root / "original" / name).read_bytes(), (root / "restored" / name).read_bytes())
                info = HfApi().repo_info(repo, repo_type="dataset", revision=restored["revision"])
                self.assertTrue(info.private)
                self.assertEqual(info.sha, uploaded["revision"])
                print(f"Verified private dataset {repo} at {info.sha}; top ID {result['result'][0]['id']}")


if __name__ == "__main__":
    serve_with_local_hub(Path(sys.argv[1]))
