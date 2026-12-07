"""Build, inspect, search, and share immutable Gleeful indexes over stdio."""

import argparse
from functools import lru_cache
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import NonNegativeInt, PositiveInt, StrictInt, StrictStr
from typing_extensions import TypedDict

from . import GleefulSearch
from . import _hub
from ._release import PART_SIZE
from ._text_encoder import DEFAULT_MODEL_NAME, ENCODER_FILE, read_encoder_config


class IndexLocation(TypedDict):
    index_path: str


class IndexInfo(IndexLocation):
    dimension: int
    leaf_count: int
    accepts_text: bool
    encoder: dict[str, str] | None


class SearchHit(TypedDict):
    id: str
    score: float


class HubRevision(TypedDict):
    repo_id: str
    revision: str


class DownloadedIndex(IndexLocation, HubRevision):
    pass


def create_server(default_path: Path | None = None) -> FastMCP:
    # Reuse the native reader and text encoder across queries on an immutable path.
    open_index = lru_cache(maxsize=4)(GleefulSearch)
    if default_path is not None:
        default_path = default_path.expanduser().resolve()
        open_index(default_path)

    def selected_path(index_path):
        if index_path is not None:
            return Path(index_path).expanduser().resolve()
        if default_path is None:
            raise ValueError("Provide index_path or start the adapter with a default index.")
        return default_path

    server = FastMCP("Gleeful Search", instructions=(
        "Use a local immutable index path returned by build_index or pull_from_hugging_face. "
        "If a default index was supplied at startup, index_path may be omitted."
    ))
    read_only = ToolAnnotations(readOnlyHint=True, openWorldHint=False)

    @server.tool(annotations=ToolAnnotations(destructiveHint=False, openWorldHint=True))
    def build_index(out_dir: str, vectors: list[list[float]] | None = None,
                    texts: list[str] | None = None, input_path: str | None = None,
                    ids: list[StrictInt | StrictStr] | None = None,
                    leaf_size: PositiveInt | None = None, model_name: str | None = DEFAULT_MODEL_NAME) -> IndexLocation:
        """Build in a new directory from vectors, texts, or a .npy matrix / UTF-8 .txt file (one text per line).

        Supply exactly one input. For text input, model_name selects the embedding model.
        Optional unique uint64 IDs may be decimal strings.
        """
        if sum(value is not None for value in (vectors, texts, input_path)) != 1:
            raise ValueError("Supply exactly one of vectors, texts, or input_path.")
        if input_path is not None:
            source = Path(input_path).expanduser()
            if source.suffix.lower() == ".npy":
                import numpy as np
                vectors = np.load(source, mmap_mode="r", allow_pickle=False)
            elif source.suffix.lower() == ".txt":
                texts = source.read_text(encoding="utf-8").splitlines()
            else:
                raise ValueError("input_path must be a .npy matrix or a UTF-8 .txt file.")
        if ids is not None:
            converted = []
            for value in ids:
                if isinstance(value, str):
                    if not value.isascii() or not value.isdecimal():
                        raise ValueError("String IDs must contain unsigned decimal digits.")
                    value = int(value)
                converted.append(value)
            ids = converted
        path = Path(out_dir).expanduser()
        GleefulSearch(model_name=model_name).build(vectors, ids, out_dir=path, texts=texts, leaf_size=leaf_size)
        return {"index_path": str(path.resolve())}

    @server.tool(annotations=read_only)
    def inspect_index(index_path: str | None = None) -> IndexInfo:
        """Report vector dimension, leaf count, text-query support, and the saved encoder."""
        path = selected_path(index_path)
        index = open_index(path)
        encoder_file = path / ENCODER_FILE
        encoder = read_encoder_config(encoder_file) if encoder_file.is_file() else None
        return {"index_path": str(path), "dimension": index.dimension, "leaf_count": index.leaf_count,
                "accepts_text": encoder is not None, "encoder": encoder}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True))
    def search(vector: list[float] | None = None, k: NonNegativeInt = 10,
               index_path: str | None = None, text: str | None = None,
               leaf_count: NonNegativeInt | None = 32, model_name: str | None = None) -> list[SearchHit]:
        """Search with exactly one vector or text query. Set leaf_count to null for exhaustive search.

        Returns up to k hits, highest score first, with decimal-string IDs.
        """
        if (vector is None) == (text is None):
            raise ValueError("Supply exactly one of vector or text.")
        if model_name is not None and text is None:
            raise ValueError("model_name requires a text query.")
        path = selected_path(index_path)
        index = open_index(path) if model_name is None else open_index(path, model_name=model_name)
        hits = index.search(text if text is not None else vector, k, leaf_count=leaf_count)
        return [{"id": str(point), "score": score} for point, score in hits]

    @server.tool()
    def push_to_hugging_face(repo_id: str, index_path: str | None = None, private: bool = True,
                             part_size: PositiveInt = PART_SIZE, append: bool = False) -> HubRevision:
        """Publish the files of a dedicated index directory to a dataset repo. Return its commit revision.

        Set append=true to add a segment under updates/. part_size is the maximum bytes per numbered part. New repos default to private.
        For an existing repo, private must match its visibility.
        """
        if append:
            return _hub.append(repo_id, selected_path(index_path), part_size, private=private)
        return _hub.push(selected_path(index_path), repo_id, private, part_size=part_size)

    @server.tool(annotations=ToolAnnotations(destructiveHint=False, openWorldHint=True))
    def pull_from_hugging_face(repo_id: str, out_dir: str, revision: str = "main") -> DownloadedIndex:
        """Download a Gleeful index at a commit, tag, or branch into a new local directory."""
        return _hub.pull(repo_id, revision, Path(out_dir).expanduser())

    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", nargs="?", type=Path, help="optional default immutable index directory")
    create_server(parser.parse_args().index).run(transport="stdio")


if __name__ == "__main__":
    main()
