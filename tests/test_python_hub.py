"""Python publishing and reopening across local paths and Hub revisions."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir
from functools import partial
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import unittest
from unittest.mock import patch

from gleeful_search import GleefulSearch, _hub
from local_hub import LocalHub


class PythonHubTests(unittest.TestCase):
    def test_push_and_open_by_name_and_revision(self):
        repo = "owner/notices"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = LocalHub(root)
            assets = partial(_hub.cached_assets_path, assets_dir=root / "cache")
            with patch.object(_hub, "HfApi", return_value=hub), patch.object(_hub, "cached_assets_path", assets), \
                    patch.object(_hub, "_restore", wraps=_hub._restore) as unpack:
                first = GleefulSearch(model_name=None)
                with chdir(root):
                    first.build(vectors=[[1, 0]], ids=[17], out_dir="source")
                self.assertIsNone(first.push(repo, part_size=2048))
                first_revision = hub.head.read_text()
                manifest = json.loads((hub.snapshots / first_revision / "gleeful-release.json").read_text())
                names = [part["path"] for part in manifest["parts"]]
                self.assertGreater(len(names), 1)
                self.assertEqual(names[-1], f"search/000001-{len(names):06}/{len(names):06}.part")

                second = GleefulSearch()
                second.build(vectors=[[0, 1]], ids=[23], out_dir=root / "second")
                GleefulSearch(root / "second").push(repo)

                def pinned_query(_):
                    index = GleefulSearch(data_name=repo, revision=first_revision, model_name=None)
                    return index([1, 0])

                with ThreadPoolExecutor(max_workers=2) as workers:
                    self.assertEqual(list(workers.map(pinned_query, range(2))), [[(17, 1.0)]] * 2)
                self.assertEqual(unpack.call_count, 1)
                self.assertEqual(GleefulSearch(data_name=repo)([0, 1]), [(23, 1.0)])
                self.assertEqual(unpack.call_count, 2)

    def test_numbered_parts_validation_and_zip_migration(self):
        repo = "owner/migration"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = LocalHub(root)
            base = hub.head.read_text()
            original = hub.snapshots / base
            source = root / "source"
            index = GleefulSearch()
            index.build([[0, 1]], ids=[11], out_dir=source)
            with ZipFile(original / "gleeful-index.zip", "w") as archive:
                for f in source.rglob("*"):
                    if f.is_file():
                        archive.write(f, f.relative_to(source))
            (original / "README.md").write_text("# Original card")
            with patch.object(_hub, "HfApi", return_value=hub):
                _hub.pull(repo, base, root / "legacy")
                self.assertEqual(GleefulSearch(root / "legacy")([0, 1]), [(11, 1.0)])
                index.push(repo)
                current = hub.snapshots / hub.head.read_text()
                self.assertFalse((current / "gleeful-index.zip").exists())
                self.assertTrue((current / "README.md").read_text().startswith("# Original card"))
                manifest = json.loads((current / "gleeful-release.json").read_text())
                part = manifest["parts"][0]
                self.assertEqual(part["path"], "search/000001-000001/000001.part")
                self.assertEqual((current / part["path"]).read_bytes(), (current / "gleeful-index.tar").read_bytes())
                payload = hub.snapshots / manifest["parts_revision"] / part["path"]
                original_bytes = payload.read_bytes()
                payload.write_bytes(original_bytes[:-1] + bytes([original_bytes[-1] ^ 1]))
                with self.assertRaisesRegex(ValueError, "checksum"):
                    _hub.pull(repo, "main", root / "bad")
                self.assertFalse((root / "bad").exists())

    def test_interrupted_push_keeps_previous_release_and_reuses_staged_parts(self):
        repo = "owner/retry"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = LocalHub(root)
            with patch.object(_hub, "HfApi", return_value=hub):
                first = GleefulSearch()
                first.build([[1, 0]], ids=[17], out_dir=root / "first")
                first.push(repo)
                second = GleefulSearch()
                second.build([[0, 1]], ids=[23], out_dir=root / "second")
                commit = hub.create_commit

                def interrupt(*args, **kwargs):
                    if kwargs["commit_message"].startswith("Stage Gleeful index part 2/"):
                        raise OSError("interrupted")
                    return commit(*args, **kwargs)

                with patch.object(hub, "create_commit", side_effect=interrupt):
                    with self.assertRaisesRegex(OSError, "interrupted"):
                        second.push(repo, part_size=1536)
                _hub.pull(repo, "main", root / "before")
                self.assertEqual(GleefulSearch(root / "before")([1, 0]), [(17, 1.0)])
                with patch.object(hub, "create_commit", wraps=commit) as retry:
                    second.push(repo, part_size=1536)
                messages = [call.kwargs["commit_message"] for call in retry.call_args_list]
                self.assertFalse(any(message.startswith("Stage Gleeful index part 1/") for message in messages))
                _hub.pull(repo, "main", root / "after")
                self.assertEqual(GleefulSearch(root / "after")([0, 1]), [(23, 1.0)])

    def test_part_directory_boundaries(self):
        from gleeful_search._release import part_path

        self.assertEqual(part_path(5, 5), "search/000001-000005/000005.part")
        self.assertEqual(part_path(1000, 1020), "search/000001-001000/001000.part")
        self.assertEqual(part_path(1001, 1020), "search/001001-001020/001001.part")

    def test_append_pull_and_query_across_revisions(self):
        repo = "owner/with-updates"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = LocalHub(root)
            with patch.object(_hub, "HfApi", return_value=hub):
                base = GleefulSearch(model_name=None)
                base.build([[1, 0]], ids=[10], out_dir=root / "base")
                base.push(repo)
                original = hub.head.read_text()
                first = GleefulSearch(model_name=None)
                first.build([[0, 1]], ids=[20], out_dir=root / "first")
                updated = base.push_update(first)
                self.assertEqual(base.push_update(first), updated)
                self.assertEqual(hub.head.read_text(), updated)
                self.assertEqual(base([0, 1]), [(10, 0.0)])
                pulled = GleefulSearch.pull(repo, root / "download", revision=updated)
                self.assertEqual(pulled([0.5, 1], limit=2), [(20, 1.0), (10, 0.5)])
                self.assertEqual(GleefulSearch(root / "download")([1, 0]), [(10, 1.0)])
                self.assertEqual(pulled([1, 0], leaf_count=0), [])
                second = GleefulSearch()
                second.build([[-1, 0]], ids=[30], out_dir=root / "second")
                latest = pulled.push_update(second, part_size=3000)
                manifest = json.loads((hub.snapshots / latest / "gleeful-release.json").read_text())
                count = sum(len(s["parts"]) for s in manifest["segments"])
                self.assertGreater(count, 2)
                self.assertEqual(manifest["segments"][0]["parts"][0]["path"],
                                 f"updates/000001-{count:06}/000001.part")
                self.assertEqual(GleefulSearch.pull(repo, root / "latest")([-1, 0]), [(30, 1.0)])
                self.assertEqual(GleefulSearch.pull(repo, root / "first-pin", revision=updated)([-1, 0]), [(20, 0.0)])
                self.assertEqual(GleefulSearch.pull(repo, root / "old-pin", revision=original)([0, 1]), [(10, 0.0)])
                collision = GleefulSearch()
                collision.build([[1, 1]], ids=[20], out_dir=root / "overlap")
                with self.assertRaisesRegex(ValueError, "disjoint"):
                    pulled.push_update(collision)
                with self.assertRaisesRegex(ValueError, "appended segments"):
                    base.push(repo)
                self.assertEqual(hub.head.read_text(), latest)

    def test_local_path_precedence_and_unbuilt_push(self):
        with TemporaryDirectory() as tmp, chdir(tmp), patch.object(_hub, "HfApi") as api:
            GleefulSearch().build([[1]], out_dir="owner/dataset")
            self.assertEqual(GleefulSearch(data_name="owner/dataset")([1]), [(0, 1.0)])
            with self.assertRaisesRegex(ValueError, "revision"):
                GleefulSearch(data_name="owner/dataset", revision="main")
            with self.assertRaises((ValueError, OSError, RuntimeError)):
                GleefulSearch(data_name=Path("other/missing"))
            with self.assertRaisesRegex(ValueError, "build an index"):
                GleefulSearch().push("owner/dataset")
            api.assert_not_called()
