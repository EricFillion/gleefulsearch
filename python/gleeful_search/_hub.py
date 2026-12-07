"""Publish and open versioned Gleeful Search indexes on the Hugging Face Hub."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from huggingface_hub import HfApi, cached_assets_path
from huggingface_hub.errors import EntryNotFoundError
from huggingface_hub.utils import HFValidationError, WeakFileLock, validate_repo_id
from safetensors import safe_open

from . import GleefulSearch
from . import _release
from ._segments import RECEIPT, segment_path

LEGACY_ZIP = "gleeful-index.zip"


def _check_index(path):
    index = GleefulSearch(path)
    _check_leaves(path)
    receipt = path / RECEIPT
    if receipt.is_file():
        for key in json.loads(receipt.read_text()).get("segments", []):
            _check_leaves(segment_path(path, key))
    return index


def _check_leaves(path):
    # The reader opens ordinary leaf files lazily. Check their presence before
    # publishing a download or uploading an incomplete local build.
    if (path / "packed_int8.bin").is_file() or (path / "packed_u8_1024.bin").is_file():
        return
    with safe_open(path / "centroids.safetensors", framework="numpy") as tensors:
        parents, children, _ = tensors.get_slice("ivf1").get_shape()
    for parent in range(parents):
        for child in range(children):
            leaf = path / "ivf" / str(parent) / str(child) / "embeddings.safetensors"
            if not leaf.is_file():
                raise ValueError(f"Missing index leaf: {leaf}")


def _unpack(archive, path):
    with ZipFile(archive) as bundle:
        for member in bundle.infolist():
            name = member.filename.removesuffix("/")
            if not _release._index_entry(name, member.is_dir()):
                raise ValueError("Invalid path in the Gleeful index bundle.")
            target = path / name
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as source, target.open("xb") as destination:
                    shutil.copyfileobj(source, destination, length=1024 * 1024)


def push(path, repo_id, private, *, part_size=_release.PART_SIZE):
    index = _check_index(path)
    if index._additional_readers:
        raise ValueError("push one prepared index; use push_update to add a segment")
    api = HfApi()
    repo = api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    info = api.repo_info(repo.repo_id, repo_type="dataset")
    if info.private != private:
        raise ValueError("Dataset visibility differs from the requested private setting.")
    commit = _release.publish(api, repo.repo_id, info, path, part_size, LEGACY_ZIP)
    return {"repo_id": repo.repo_id, "revision": commit.oid}


def _descriptor(api, repo, revision):
    try:
        return Path(api.hf_hub_download(repo, _release.MANIFEST, repo_type="dataset", revision=revision))
    except EntryNotFoundError:
        return Path(api.hf_hub_download(repo, LEGACY_ZIP, repo_type="dataset", revision=revision))


def _restore(api, repo, descriptor, out_dir):
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent, prefix=".gleeful-pull-") as temp:
        staged = Path(temp) / "index"
        staged.mkdir()
        if descriptor.name == LEGACY_ZIP:
            _unpack(descriptor, staged)
        else:
            _release.restore_parts(api, repo, descriptor, staged)
        _check_index(staged)
        staged.rename(out_dir)


def resolve_data_name(data_name, revision):
    path = Path(data_name).expanduser()
    # Path objects and explicit local paths stay local, including missing ones.
    if isinstance(data_name, str) and data_name.count("/") == 1 and not path.exists():
        try:
            validate_repo_id(data_name)
        except HFValidationError:
            pass
        else:
            api = HfApi()
            descriptor = _descriptor(api, data_name, revision)
            # The Hub returns snapshots/<resolved commit>/<filename>, including for cached downloads.
            cache = cached_assets_path(library_name="gleefulsearch", namespace=data_name, subfolder=descriptor.parent.name)
            index = cache / "index"
            with WeakFileLock(cache / "extract.lock"):
                if not index.is_dir():
                    _restore(api, data_name, descriptor, index)
            return index, data_name, descriptor.parent.name
    if revision is not None:
        raise ValueError("revision applies only to a Hugging Face dataset ID")
    return path, None, None


def pull(repo_id, revision, out_dir):
    if out_dir.is_symlink() or out_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {out_dir}")
    api = HfApi()
    info = api.repo_info(repo_id, repo_type="dataset", revision=revision)
    if not info.sha:
        raise ValueError(f"The dataset revision has no commit: {revision}")
    descriptor = _descriptor(api, repo_id, info.sha)
    _restore(api, repo_id, descriptor, out_dir)
    return {"index_path": str(out_dir.resolve()), "repo_id": repo_id, "revision": info.sha}


def append(repo, path, part_size, *, base_path=None, base_revision=None, private=None):
    addition = _check_index(path)
    if addition._additional_readers:
        raise ValueError("supply a single prepared update segment")
    api = HfApi()
    info = api.repo_info(repo, repo_type="dataset")
    if private is not None and info.private != private:
        raise ValueError("Dataset visibility differs from the requested private setting.")

    def manifest_at(revision):
        descriptor = api.hf_hub_download(repo, _release.MANIFEST, repo_type="dataset", revision=revision)
        return _release.read_manifest(descriptor)

    manifest = manifest_at(info.sha)
    if base_revision and base_revision != info.sha and manifest_at(base_revision)["parts"] != manifest["parts"]:
        raise ValueError("the published base changed; reopen the dataset before appending")
    if base_path is None:
        base_path, _, _ = resolve_data_name(repo, info.sha)
    revision = _release.publish_update(api, repo, info.sha, manifest, path, base_path, part_size)
    return {"repo_id": repo, "revision": revision}
