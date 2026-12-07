"""On-disk, revisioned Hub test double shared by Python and stdio tests."""

from hashlib import sha1, sha256
from pathlib import Path
import shutil
from types import SimpleNamespace

from huggingface_hub import CommitOperationCopy, CommitOperationDelete
from huggingface_hub.errors import EntryNotFoundError


class LocalHub:
    def __init__(self, root):
        self.root = Path(root)
        self.snapshots = self.root / "snapshots"
        self.snapshots.mkdir(exist_ok=True)
        self.head = self.root / "local-head"
        if not self.head.exists():
            self.head.write_text("0" * 40)
            (self.snapshots / ("0" * 40)).mkdir()

    def create_repo(self, repo_id, *, repo_type, private, exist_ok):
        assert repo_type == "dataset" and exist_ok
        return SimpleNamespace(repo_id=repo_id)

    def repo_info(self, repo_id, *, repo_type, revision="main"):
        assert repo_type == "dataset"
        sha = self.head.read_text() if revision == "main" else revision
        root = self.snapshots / sha
        siblings = [SimpleNamespace(rfilename=p.relative_to(root).as_posix()) for p in root.rglob("*") if p.is_file()]
        return SimpleNamespace(sha=sha, private=True, siblings=siblings)

    def create_commit(self, repo_id, *, operations, repo_type, parent_commit, commit_message):
        assert repo_type == "dataset" and parent_commit == self.head.read_text()
        revision = sha256((parent_commit + commit_message).encode()).hexdigest()[:40]
        dest = self.snapshots / revision
        shutil.copytree(self.snapshots / parent_commit, dest)
        for op in operations:
            path = dest / op.path_in_repo
            if isinstance(op, CommitOperationDelete):
                path.unlink()
            elif isinstance(op, CommitOperationCopy):
                path.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(self.snapshots / op.src_revision / op.src_path_in_repo, path)
            else:
                path.parent.mkdir(exist_ok=True, parents=True)
                with op.as_file() as source, path.open("wb") as out:
                    shutil.copyfileobj(source, out)
        self.head.write_text(revision)
        return SimpleNamespace(oid=revision)

    def hf_hub_download(self, repo_id, filename, *, revision, repo_type):
        rev = self.head.read_text() if revision in (None, "main") else revision
        path = self.snapshots / rev / filename
        if not path.is_file():
            raise EntryNotFoundError(filename)
        return str(path)

    def get_paths_info(self, repo_id, paths, *, revision, repo_type):
        entries = []
        for name in paths:
            path = self.snapshots / revision / name
            if path.is_file():
                data = path.read_bytes()
                blob = sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                entries.append(SimpleNamespace(size=len(data), lfs=None, blob_id=blob))
        return entries
