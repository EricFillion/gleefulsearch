"""Numbered tar parts for the Gleeful v4 base-index release format."""

from hashlib import file_digest, sha1, sha256
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tarfile
from tempfile import TemporaryDirectory

from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete

from ._segments import RECEIPT, SEGMENT_VERSION, base_key, check_append, index_schema, segment_path
from ._text_encoder import ENCODER_FILE, read_encoder_config

MANIFEST = "gleeful-release.json"
ARTIFACT = "gleeful-index.tar"
PART_SIZE = 4 * 1024**3
FORMAT_VERSION = 4
_ROOT_FILES = {
    "centroids.safetensors", "document_ids.bin", "index-generation", ENCODER_FILE,
    "packed_int8.bin", "packed_int8_scales.safetensors", "packed_u8_1024.bin", "packed_rows.bin",
    "tombstones.bin", "document_dates.bin", "gleeful_details.json", "build-report.json",
    "vector_scales.safetensors", "projection-policy.json", "soar-postings.bin", "ivf-graph-fp32.bin",
}
_LEAF_PATH = re.compile(r"ivf/[0-9]+/[0-9]+/(?:embeddings\.safetensors|packed_int8\.safetensors|data\.jsonl|data\.offsets)")


def _index_entry(name, is_dir):
    if is_dir:
        return re.fullmatch(r"ivf(?:/[0-9]+){0,2}", name) is not None
    return (name in _ROOT_FILES or _LEAF_PATH.fullmatch(name) is not None
            or re.fullmatch(r"projection-[0-9a-fA-F]{32}\.bin", name) is not None)


def part_path(number, total, folder="search"):
    if not 1 <= number <= total:
        raise ValueError("part number exceeds release size")
    first = (number - 1) // 1000 * 1000 + 1
    last = min(first + 999, total)
    return f"{folder}/{first:06d}-{last:06d}/{number:06d}.part"


def index_entries(path):
    def raise_walk_error(error):
        raise error

    for root, dirs, files in os.walk(path, onerror=raise_walk_error):
        relative = Path(root).relative_to(path)
        dirs[:] = sorted(name for name in dirs if _index_entry((relative / name).as_posix(), True))
        artifacts = sorted(name for name in files if _index_entry((relative / name).as_posix(), False))
        for name in [*dirs, *artifacts]:
            entry = Path(root) / name
            if entry.is_symlink() or not (entry.is_dir() or entry.is_file()):
                raise ValueError(f"Index bundles require regular files and directories: {entry}")
            yield entry


def archive_header(relative, directory, size):
    header = tarfile.TarInfo(relative)
    header.size = size
    header.type = tarfile.DIRTYPE if directory else tarfile.REGTYPE
    header.mode = 0o755 if directory else 0o644
    return header.tobuf(format=tarfile.PAX_FORMAT)


def index_identity(root):
    """Fingerprint the source and measure its exact tar length in the same walk."""
    digest = sha256()
    total = 1024  # Two terminal tar blocks.
    for path in index_entries(root):
        st = path.stat()
        relative = path.relative_to(root).as_posix()
        digest.update(repr((relative, st.st_mode, st.st_dev, st.st_ino,
                            st.st_size, st.st_mtime_ns, st.st_ctime_ns)).encode() + b"\0")
        directory = stat.S_ISDIR(st.st_mode)
        size = 0 if directory else st.st_size
        total += len(archive_header(relative, directory, size)) + size + (-size % 512)
    return digest.hexdigest(), total


def archive_blocks(root):
    """Stream the deterministic POSIX tar recorded in a v4 release."""
    for path in index_entries(root):
        directory = path.is_dir()
        size = 0 if directory else path.stat().st_size
        yield archive_header(path.relative_to(root).as_posix(), directory, size)
        if size:
            with path.open("rb") as source:
                yield from iter(lambda: source.read(1024**2), b"")
            yield bytes(-size % 512)
    yield bytes(1024)


def stage(blocks, path, limit):
    """Yield after closing each piece. Reuse its path after the caller verifies it."""
    size = 0
    digest = sha256()
    handle = None
    try:
        for block in blocks:
            view = memoryview(block)
            while view:
                if handle is None:
                    handle = path.open("wb")
                piece = view[:limit - size]
                handle.write(piece)
                digest.update(piece)
                size += len(piece)
                view = view[len(piece):]
                if size == limit:
                    handle.close()
                    handle = None
                    yield {"sha256": digest.hexdigest(), "size": size}
                    digest, size = sha256(), 0
        if handle is not None:
            handle.close()
            yield {"sha256": digest.hexdigest(), "size": size}
    finally:
        if handle is not None:
            handle.close()


class PartStream(io.RawIOBase):
    def __init__(self, blocks):
        self.blocks = blocks
        self.pending = memoryview(b"")

    def readable(self):
        return True

    def readinto(self, buffer):
        if not self.pending:
            self.pending = memoryview(next(self.blocks, b""))
        count = min(len(self.pending), len(buffer))
        buffer[:count] = self.pending[:count]
        self.pending = self.pending[count:]
        return count


def validate_parts(parts, start, total, folder):
    if not isinstance(parts, list) or not parts:
        raise ValueError("empty Gleeful release parts")
    for n, part in enumerate(parts, start):
        if (part["path"] != part_path(n, total, folder) or type(part["size"]) is not int
                or part["size"] <= 0 or not re.fullmatch(r"[a-f0-9]{64}", part["sha256"])):
            raise ValueError("invalid numbered release part")


def read_manifest(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") not in (FORMAT_VERSION, SEGMENT_VERSION) or data.get("artifact") != ARTIFACT:
        raise ValueError("expected a Gleeful index release")
    if not re.fullmatch(r"[a-f0-9]{40}", data.get("parts_revision", "")):
        raise ValueError("expected a pinned parts revision")
    validate_parts(data["parts"], 1, len(data["parts"]), "search")
    segments = data.get("segments", [])
    if bool(segments) != (data["version"] == SEGMENT_VERSION):
        raise ValueError("release version differs from the segment list")
    if segments:
        total = sum(len(s["parts"]) for s in segments)
        schemas = [data["base_schema"]]
        seen = set()
        start = 1
        for segment in segments:
            key = segment["id"]
            if not re.fullmatch("[a-f0-9]{64}", key) or key in seen:
                raise ValueError("invalid or duplicate segment ID")
            seen.add(key)
            validate_parts(segment["parts"], start, total, "updates")
            start += len(segment["parts"])
            check_append(schemas, segment["schema"])
            schemas.append(segment["schema"])
    return data


def dataset_card(repo, previous):
    start = "<!-- gleeful-index:start -->"
    end = "<!-- gleeful-index:end -->"
    section = f"""{start}
```python
from gleeful_search import GleefulSearch

index = GleefulSearch(data_name="{repo}")
query = [1.0] + [0.0] * (index.dimension - 1)
print(index(query, limit=1))
```

[Gleeful Search on GitHub](https://github.com/EricFillion/gleefulsearch)
{end}"""
    if previous is None:
        previous = "---\ntags: [gleeful-search, vector-search]\n---\n"
    if start not in previous and end not in previous:
        return previous.rstrip() + "\n\n" + section + "\n"
    if previous.count(start) != 1 or previous.count(end) != 1 or previous.index(start) > previous.index(end):
        raise ValueError("invalid Gleeful section in the dataset card")
    return previous[:previous.index(start)] + section + previous[previous.index(end) + len(end):]


def remote_matches(api, repo, head, name, part, staged):
    entries = api.get_paths_info(repo, [name], revision=head, repo_type="dataset")
    if not entries or entries[0].size != part["size"]:
        return False
    entry = entries[0]
    if entry.lfs:
        return entry.lfs.sha256 == part["sha256"]
    # Small Hub files can be plain Git blobs instead of LFS objects.
    with staged.open("rb") as source:
        git = sha1(f"blob {part['size']}\0".encode())
        return file_digest(source, lambda: git).hexdigest() == entry.blob_id


def publish(api, repo, info, index_path, part_size, legacy_zip):
    if type(part_size) is not int or not 1 <= part_size <= 200_000_000_000:
        raise ValueError("part_size must be an integer from 1 byte through 200 GB")
    head = info.sha
    existing = {entry.rfilename for entry in info.siblings}
    old_parts = set()
    if MANIFEST in existing:
        current = api.hf_hub_download(repo, MANIFEST, repo_type="dataset", revision=head)
        previous_manifest = read_manifest(current)
        if previous_manifest.get("segments"):
            raise ValueError("this release has appended segments; use push_update to add vectors")
        old_parts = {p["path"] for p in previous_manifest["parts"]}
    previous = None
    if "README.md" in existing:
        previous = Path(api.hf_hub_download(repo, "README.md", repo_type="dataset", revision=head)).read_text("utf-8")
    card = dataset_card(repo, previous)
    fingerprint, size = index_identity(index_path)
    total = (size + part_size - 1) // part_size
    parts = []
    with TemporaryDirectory() as scratch:
        staged = Path(scratch) / "part"
        for n, part in enumerate(stage(archive_blocks(index_path), staged, part_size), 1):
            name = part_path(n, total)
            if name not in existing or not remote_matches(api, repo, head, name, part, staged):
                commit = api.create_commit(
                    repo, repo_type="dataset", parent_commit=head,
                    operations=[CommitOperationAdd(name, staged)], commit_message=f"Stage Gleeful index part {n}/{total}",
                )
                head = commit.oid
                if not remote_matches(api, repo, head, name, part, staged):
                    raise ValueError(f"Hub checksum differs for {name}")
            parts.append({"path": name, **part})
        if len(parts) != total or index_identity(index_path) != (fingerprint, size):
            raise ValueError("index changed during publication")
        # Older manifests continue to point at their complete tree during staging.
        manifest = {"version": FORMAT_VERSION, "artifact": ARTIFACT, "parts_revision": head, "parts": parts}
        operations = [
            CommitOperationAdd(MANIFEST, (json.dumps(manifest, indent=2) + "\n").encode()),
            CommitOperationAdd("README.md", card.encode()),
        ]
        obsolete = old_parts - {part["path"] for part in parts}
        if total == 1:
            operations.append(CommitOperationAdd(ARTIFACT, staged))
        else:
            obsolete.add(ARTIFACT)
        obsolete.add(legacy_zip)
        operations.extend(CommitOperationDelete(name) for name in sorted(obsolete & existing))
        return api.create_commit(repo, repo_type="dataset", parent_commit=head, operations=operations,
                                 commit_message="Publish verified Gleeful index release")


def extract_parts(api, repo, revision, parts, output, expected_id=None):
    segment_hash = sha256() if expected_id else None

    def verified_blocks():
        for part in parts:
            name = part["path"]
            filename = api.hf_hub_download(repo, name, revision=revision, repo_type="dataset")
            measured = sha256()
            with open(filename, "rb") as source:
                for block in iter(lambda: source.read(1024**2), b""):
                    measured.update(block)
                    if segment_hash is not None:
                        segment_hash.update(block)
                    yield block
                if source.tell() != part["size"] or measured.hexdigest() != part["sha256"]:
                    raise ValueError(f"checksum mismatch for {name}")

    with io.BufferedReader(PartStream(verified_blocks())) as stream:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            for item in archive:
                if not _index_entry(item.name, item.isdir()) or not (item.isdir() or item.isreg()):
                    raise ValueError("invalid member in the Gleeful index archive")
                target = output / item.name
                if item.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as writer:
                        shutil.copyfileobj(archive.extractfile(item), writer)
        # Consume tar padding and finish verification of the last part.
        while stream.read(1024**2):
            pass
    if segment_hash is not None and segment_hash.hexdigest() != expected_id:
        raise ValueError("segment ID differs from the downloaded archive")


def saved_encoder(path):
    config = path / ENCODER_FILE
    return read_encoder_config(config) if config.is_file() else None


def restore_parts(api, repo, manifest_path, output):
    manifest = read_manifest(manifest_path)
    extract_parts(api, repo, manifest["parts_revision"], manifest["parts"], output)
    segments = manifest.get("segments", [])
    if not segments:
        return
    revision = manifest_path.parent.name
    base = index_schema(output, materialize_ids=True)
    if base != manifest["base_schema"]:
        raise ValueError("base index differs from its published schema")
    encoder = saved_encoder(output)
    for segment in segments:
        target = segment_path(output, segment["id"])
        target.mkdir(parents=True)
        extract_parts(api, repo, revision, segment["parts"], target, segment["id"])
        schema = index_schema(target, first_implicit_id=segment["schema"]["first_id"], materialize_ids=True)
        if schema != segment["schema"] or saved_encoder(target) != encoder:
            raise ValueError("segment contents differ from their published schema or base encoder")
    receipt = {"repository": repo, "revision": revision, "base": base_key(manifest["parts"]),
               "base_schema": base, "segments": [s["id"] for s in segments]}
    (output / RECEIPT).write_text(json.dumps(receipt), encoding="utf-8")


def publish_update(api, repo, head, manifest, path, base_path, part_size):
    if type(part_size) is not int or not 1 <= part_size <= 200_000_000_000:
        raise ValueError("part_size must be an integer from 1 byte through 200 GB")
    if saved_encoder(path) != saved_encoder(base_path):
        raise ValueError("the segment must use the base index's saved text encoder")
    segments = manifest.get("segments", [])
    if "base_schema" not in manifest:
        manifest["base_schema"] = index_schema(base_path)
    fingerprint, size = index_identity(path)
    old_count = sum(len(segment["parts"]) for segment in segments)
    total = old_count + (size + part_size - 1) // part_size
    schema = index_schema(path)
    digest = sha256()

    def blocks():
        for block in archive_blocks(path):
            digest.update(block)
            yield block

    with TemporaryDirectory() as scratch:
        staged = Path(scratch) / "part"
        operations = []
        parts = []
        for n, part in enumerate(stage(blocks(), staged, part_size), old_count + 1):
            name = part_path(n, total, "updates")
            saved = staged.rename(staged.with_name(f"{n}.part"))
            operations.append(CommitOperationAdd(name, saved))
            parts.append({"path": name, **part})
        if index_identity(path) != (fingerprint, size) or old_count + len(parts) != total:
            raise ValueError("segment changed during publication")
        key = digest.hexdigest()
        if any(s["id"] == key for s in segments):
            return head
        check_append([manifest["base_schema"], *(s["schema"] for s in segments)], schema)
        n = 0
        for segment in segments:
            for part in segment["parts"]:
                n += 1
                old = part["path"]
                new = part_path(n, total, "updates")
                if old != new:
                    operations.append(CommitOperationCopy(src_path_in_repo=old, src_revision=head, path_in_repo=new))
                    operations.append(CommitOperationDelete(old))
                    part["path"] = new
        segments.append({"id": key, "schema": schema, "parts": parts})
        manifest.update(version=SEGMENT_VERSION, segments=segments)
        readme = Path(api.hf_hub_download(repo, "README.md", repo_type="dataset", revision=head)).read_text("utf-8")
        card = dataset_card(repo, readme)
        operations.extend([CommitOperationAdd(MANIFEST, (json.dumps(manifest, indent=2) + "\n").encode()),
                           CommitOperationAdd("README.md", card.encode())])
        return api.create_commit(repo, repo_type="dataset", parent_commit=head, operations=operations,
                                 commit_message="Append immutable Gleeful index segment").oid
