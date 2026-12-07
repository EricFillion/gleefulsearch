# Python

## Quickstart

Install Python 3.11+ and [Rust 1.88+ with Cargo](https://rust-lang.org/tools/install/).

```sh
git clone https://github.com/EricFillion/gleefulsearch.git
cd gleefulsearch
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -c "from gleeful_search import GleefulSearch"
```

pip installs Maturin in an isolated build environment, compiles the Rust extension into a wheel, and installs that wheel and the package's Python dependencies.

If your application generates embeddings, pass its document vectors to `build(vectors=...)` and its query vector to the index. Both operations use your vectors directly. Set `model_name=None` for vector-only use. With the default settings, the encoder loads only for a text build or a string query.

```python
from gleeful_search import GleefulSearch

gleeful_search = GleefulSearch(model_name=None)
gleeful_search.build(
    vectors=[[1.0, 0.0], [0.0, 1.0]],
    out_dir="product-index",
)

# Reopen the saved index, including from another process.
gleeful_search = GleefulSearch(data_name="product-index")
hits = gleeful_search([1.0, 0.0], limit=2, leaf_count=32)
print(hits)  # [(0, 1.0), (1, 0.0)]
```

The Rust CPU builder trains the two levels of centroids, groups the vectors and writes the index. Set `GLEEFUL_BUILD_THREADS` to a positive integer to limit build workers. With no override it uses `OMP_NUM_THREADS` if set to a positive integer, then the available CPU parallelism. A contiguous FP32 array opened with `np.load(path, mmap_mode="r")` can be indexed directly from its backing file.

To index documents, pass `texts=` to the same `build` method and call the index with a query string. [Text search example](#build-and-search-from-text)

## Build and open

| API | Behavior |
| --- | --- |
| `GleefulSearch()` | Creates an instance ready to build an index. |
| `GleefulSearch(model_name=...)` | Selects the embedding model for a text build. Accepts a Hugging Face model ID or a local Sentence Transformers directory. |
| `GleefulSearch(model_name=None)` | Disables text encoding on this instance. Build and query with vectors from your own embedding system. Use the same option when reopening a text index for vector-only access. |
| `gleeful_search.build(vectors=None, ids=None, *, out_dir, leaf_size=None, texts=None)` | Writes a new FP32 inner-product index and opens it on this instance. Supply either vectors or texts. Returns `None`. |
| `gleeful_search.push(repo_id, *, private=True, part_size=4 * 1024**3)` | Publishes the built or opened index to a Hugging Face dataset. Returns `None`. |
| `GleefulSearch(data_name=repo_id, revision=None)` | Opens the published index directly. Defaults to the dataset’s main branch. Pass a commit SHA to pin it. The downloaded index is cached by revision. |
| `GleefulSearch(data_name=path)` | Opens a local index and restores its saved text model. Pass `model_name=` to use another copy of the same encoder. |
| `GleefulSearch(path)` | Opens an existing local IVF2 index with numeric IDs. |
| `gleeful_search.dimension` | Number of coordinates required in a query vector. |
| `gleeful_search.leaf_count` | Number of leaves available to search. |

Use a string or `pathlib.Path` for `path`. For a vector build, supply a nonempty two-dimensional array or nested sequence of finite coordinates. If you omit `ids` or pass `None`, results use the original zero-based positions of the input vectors or texts. For custom IDs, supply one unique integer from 0 through `2**64 - 1` per input.

Keep the index files immutable while any reader has them open. Reopen previously prepared numeric-ID indexes with their original query preprocessing. Opening a segmented release searches its base and all appended segments. The leaf count limit applies per segment.

### Build parameters

Pass these keyword-only parameters directly to `gleeful_search.build()` for text and vector builds.

| Argument | Default | What it controls |
| --- | --- | --- |
| `out_dir` | Required | Directory where the index is saved. Accepts a string or `pathlib.Path`. Relative paths are resolved from the current working directory. Gleeful creates missing parent directories. Choose a new output path for each build. An existing path raises `FileExistsError`. Reopen the saved index with `GleefulSearch(data_name=out_dir)`. |
| `leaf_size` | `None` | Target number of vectors in each leaf, the group of nearby vectors searched together. `None` targets 256 KiB of FP32 vector data per leaf. A 384-dimensional Snowflake vector uses 1,536 bytes, giving a default target of 170 vectors per leaf. A positive integer overrides the target in rows. Actual leaf sizes vary with clustering. |

For example, `gleeful_search.build(texts=notices, out_dir="indexes/library", leaf_size=128)` saves the index under `indexes/library` and targets 128 vectors per leaf. Smaller targets generally create more leaves. Compare recall and latency at your chosen query `leaf_count` when tuning the layout.

## Search

`gleeful_search(vector, *, limit=1, leaf_count=32)` searches the open index. Pass `limit` for the maximum number of hits and `leaf_count` for the maximum number of leaves to search.

`gleeful_search.search(vector, k=10, *, leaf_count=32)` returns a list of up to `k` pairs `(id, score)` in descending score order. The ID is a Python integer and the score is a float. Pass a one-dimensional vector of finite coordinates with exactly `gleeful_search.dimension` elements.

- `k` is the maximum number of results. A value of zero returns an empty list.
- The `leaf_count` keyword caps how many leaves this query searches. Increasing it can improve recall. The `gleeful_search.leaf_count` property gives the total number of leaves in the index. Values above that total are capped and zero returns an empty list.
- `leaf_count=None` scores every indexed row.

New indexes score by inner product. For cosine similarity with your own vectors, normalize each nonzero corpus vector before building and each nonzero query vector before searching.

## Build and search from text

```python
from gleeful_search import GleefulSearch

notices = ["The library opens at 9 AM.", "Return books in the drop box by the door."]
gleeful_search = GleefulSearch()
gleeful_search.build(texts=notices, out_dir="notices-index")

gleeful_search = GleefulSearch(data_name="notices-index")
hits = gleeful_search("What time does the library open?", limit=1)
print(notices[hits[0][0]])
```

Pass an iterable of nonblank strings as `texts`. The index saves the vectors, IDs, and encoder configuration. Your application supplies the original text when displaying a hit. Text indexes accept either a query string or a vector from the same embedding space.

### Embedding model

Set `model_name` on `GleefulSearch(...)` before building a text index. It accepts a Hugging Face model ID or a local Sentence Transformers directory. If you omit it, Gleeful uses a pinned revision of `Snowflake/snowflake-arctic-embed-xs`, released under the Apache License 2.0. [Snowflake model card and license](https://huggingface.co/Snowflake/snowflake-arctic-embed-xs/blob/d8c86521100d3556476a063fc2342036d45c106f/README.md#license)

```python
from gleeful_search import GleefulSearch

index = GleefulSearch(model_name="sentence-transformers/all-MiniLM-L6-v2")
index.build(texts=["The library opens at 9 AM."], out_dir="library-index")

index = GleefulSearch(data_name="library-index")
hits = index("When does the library open?")
```

Gleeful records the model in `text-encoder.json`. When you reopen the index, the first text query loads the saved encoder. If you move the model, pass its new location as `model_name` when reopening. Use the same trained weights so query and document vectors remain comparable. To switch embedding models, build a new index from the original texts.

The first text build or query can download the model from Hugging Face. Gleeful normalizes document and query embeddings and uses the model's `query` prompt when available.

### Publish and reopen a dataset

Authenticate with `hf auth login` before publishing or opening a private dataset. This example uses the vector index from the [quickstart](#quickstart). Replace `{HUGGING FACE ID}` with your account or organization ID and `{REPO NAME}` with your dataset repository name.

```python
gleeful_search.push("{HUGGING FACE ID}/{REPO NAME}")
restored = GleefulSearch(data_name="{HUGGING FACE ID}/{REPO NAME}")
print(restored([1.0, 0.0]))
```

Each push streams the prepared index into numbered tar parts. For example, five parts occupy `search/000001-000005/000001.part` through `000005.part`. Folders hold up to 1,000 parts. Pass `part_size` in bytes to change the 4 GiB default. A single-part release also exposes `gleeful-index.tar`. The release manifest pins the parts to a Hub commit and records the SHA-256 checksum of each one. Older ZIP revisions can still be opened.

An existing local path takes precedence over a dataset ID of the same name. Pass a `pathlib.Path` to explicitly select a local path. Reopening a Hub index restores its saved encoder settings and reuses its built vectors. [MCP hub tools](mcp.md)

### Append vectors and pull the release

Call `base.push_update(addition)` with a built index whose document ID range is disjoint from the base and earlier additions. Use the same dimension, score format, and text encoder. The method returns the exact commit SHA. Appending the same saved segment twice reuses its first publication. The existing reader keeps its pinned snapshot.

```python
base = GleefulSearch.pull(repo_id)
addition = GleefulSearch(model_name=None)
addition.build(vectors=new_vectors, ids=new_ids, out_dir="new-segment")
revision = base.push_update(addition)
updated = GleefulSearch.pull(repo_id, "restored-index", revision=revision)
print(updated(query_vector, limit=5))
```

The publisher adds the segment to the release manifest and writes its numbered parts under `updates/` in one commit. A fresh pull verifies the base and update files and opens them as a single searchable index. Supply a new directory for each explicit local pull, or omit the directory to use the revision cache.


