"""Immutable disk-backed vector indexes using the native IVF2 reader."""

import json
from operator import index, itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import EllipsisType
from uuid import uuid4

from ._native import VectorReader
from ._release import PART_SIZE
from ._segments import RECEIPT, segment_path
from ._text_encoder import ENCODER_FILE, encoder_config, load_encoder, read_encoder_config


class GleefulSearch:
    """Keep the index directory immutable while any reader has it open."""

    def __init__(self, path=None, *, data_name=None, model_name: str | Path | None | EllipsisType = ...,
                 revision: str | None = None):
        """Use the saved text model on reopen or Snowflake Arctic Embed XS for a new index.

        Pass a model ID or directory to choose the encoder, or None for vector-only use.
        data_name also accepts a Hugging Face dataset ID, optionally pinned with revision.
        """
        self._hub_repo = self._hub_revision = None
        self._additional_readers = ()
        if path is not None and data_name is not None:
            raise TypeError("specify either path or data_name")
        if data_name is not None:
            from ._hub import resolve_data_name
            path, self._hub_repo, self._hub_revision = resolve_data_name(data_name, revision)
        elif revision is not None:
            raise ValueError("revision requires a Hugging Face dataset ID in data_name")
        self._index_path = None
        self._reader = None
        self._is_text_index = False
        self._encoder = None
        self._encoder_config = encoder_config(model_name)
        if path is None:
            return

        path = Path(path).resolve()
        receipt = path / RECEIPT
        if receipt.is_file():
            state = json.loads(receipt.read_text())
            keys = state.get("segments", [])
            if len(keys) != len(set(keys)):
                raise ValueError("duplicate index segment in receipt")
            self._additional_readers = tuple(VectorReader(segment_path(path, key)) for key in keys)
            if self._hub_repo is None:
                self._hub_repo = state.get("repository")
                self._hub_revision = state.get("revision")
        encoder_file = path / ENCODER_FILE
        self._is_text_index = encoder_file.is_file()
        if self._is_text_index and model_name is ...:
            self._encoder_config = read_encoder_config(encoder_file)
        self._reader = VectorReader(path)
        self._index_path = path

    def build(
        self,
        vectors=None,
        ids=None,
        *,
        out_dir: str | Path,
        leaf_size: int | None = None,
        texts=None,
    ) -> None:
        """Build an FP32 inner-product index and open it on this instance.

        Supply a nonempty vector matrix or an iterable of text strings. IDs default to the zero-based input row
        numbers, or you can supply one unique unsigned 64-bit ID per row.
        Unit-normalized corpus and query vectors give cosine similarity. Keep read-only
        memory-mapped source files unchanged until the build returns.
        """
        from ._build_vectors import write_index

        if (vectors is None) == (texts is None):
            raise ValueError("supply either vectors or texts")
        path = Path(out_dir)
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        encoder = None
        if texts is not None:
            if isinstance(texts, (str, bytes)):
                raise TypeError("texts must be an iterable of strings")
            documents = list(texts)
            if not documents or any(not isinstance(doc, str) or not doc.strip() for doc in documents):
                raise ValueError("texts must contain at least one string and no blank entries")
            encoder = load_encoder(self._encoder_config)
            vectors = encoder.encode(documents, normalize_embeddings=True)

        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent, prefix=".gleeful-build-") as temp:
            staged = Path(temp) / "index"
            staged.mkdir()
            write_index(staged, vectors, ids, leaf_size)
            if encoder is not None:
                (staged / ENCODER_FILE).write_text(json.dumps(self._encoder_config) + "\n", encoding="utf-8")
            (staged / "index-generation").write_text(uuid4().hex + "\n", encoding="ascii")
            # Validate the finished files before publishing the directory.
            VectorReader(staged)
            staged.rename(path)
        self._reader = VectorReader(path)
        self._index_path = path.resolve()
        self._additional_readers = ()
        self._hub_repo = self._hub_revision = None
        self._is_text_index = encoder is not None
        self._encoder = encoder

    def push(self, repo_id: str, *, private: bool = True, part_size: int = PART_SIZE) -> None:
        """Publish this index in numbered parts of at most part_size bytes."""
        from ._hub import push

        self._require_reader()
        published = push(self._index_path, repo_id, private, part_size=part_size)
        self._hub_repo, self._hub_revision = published["repo_id"], published["revision"]

    def push_update(self, segment: "GleefulSearch", *, part_size: int = PART_SIZE) -> str:
        """Append a prepared segment with disjoint IDs. Return the new Hub commit SHA."""
        from ._hub import append

        if self._hub_repo is None or self._hub_revision is None:
            raise ValueError("push or pull the base index before appending")
        segment._require_reader()
        result = append(self._hub_repo, segment._index_path, part_size,
                        base_path=self._index_path, base_revision=self._hub_revision)
        return result["revision"]

    @classmethod
    def pull(cls, repo_id: str, local_dir: str | Path | None = None, *, revision: str | None = None,
             model_name: str | Path | None | EllipsisType = ...):
        """Open a Hub snapshot in the cache or download it to a new local directory."""
        if local_dir is None:
            return cls(data_name=repo_id, revision=revision, model_name=model_name)
        from ._hub import pull

        download = pull(repo_id, revision or "main", Path(local_dir).expanduser())
        result = cls(download["index_path"], model_name=model_name)
        result._hub_repo, result._hub_revision = repo_id, download["revision"]
        return result

    def __call__(self, vector, *, limit: int = 1, leaf_count: int | None = 32):
        """Search for the nearest IDs to a query vector or text string."""
        return self.search(vector, k=limit, leaf_count=leaf_count)

    def _require_reader(self):
        if self._reader is None:
            raise ValueError("build an index or open an existing one first")
        return self._reader

    @property
    def dimension(self):
        return self._require_reader().dimension

    @property
    def leaf_count(self):
        return self._require_reader().leaf_count + sum(r.leaf_count for r in self._additional_readers)

    def search(self, vector, k=10, *, leaf_count=32):
        """Return (ID, score) pairs, highest first. leaf_count=None scans every row."""
        reader = self._require_reader()
        if isinstance(vector, str):
            if not self._is_text_index:
                raise ValueError("text queries require an index built with texts")
            if not vector.strip():
                raise ValueError("query text must not be blank")
            if self._encoder is None:
                self._encoder = load_encoder(self._encoder_config)
            prompt = "query" if "query" in self._encoder.prompts else None
            vector = self._encoder.encode(vector, prompt_name=prompt, normalize_embeddings=True).tolist()
        count = index(k)
        probes = None if leaf_count is None else index(leaf_count)
        hits = reader.search(vector, count, probes)
        if self._additional_readers:
            for additional in self._additional_readers:
                hits.extend(additional.search(vector, count, probes))
            # Stable sorting keeps the base, then earlier additions, first on ties.
            hits.sort(key=itemgetter(1), reverse=True)
            return hits[:count]
        return hits
