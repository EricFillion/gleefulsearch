<h1 align="center">
  Gleeful Search
</h1>

<p align="center">
  <a href="https://opensource.org/licenses/Apache-2.0">
    <img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache-2.0" height="20">
  </a>

</p>

<p align="center">
  <strong><a href="https://ericfillion.github.io/gleefulsearch/">https://ericfillion.github.io/gleefulsearch/</a></strong>
</p>


Gleeful Search is a single-node vector search library with a Python API.

- Build and query two-level IVF indexes with a Rust backend.
- Use your AI assistant to build, inspect, and search indexes through the built-in MCP server.
- Push indexes to a Hugging Face dataset repository and pull them for reuse.


## Benchmark



<img width="1512" height="952" alt="wiki-benchmark" src="https://github.com/user-attachments/assets/91b1684a-5dd8-4132-9ea7-c25be398dca0" />

The benchmark tested **Gleeful Search 0.0.1** on an **AMD EPYC 9575F 64-Core Processor** with **16 vCPUs and 32 GB RAM** allocated to the pod. [Interactive chart](https://ericfillion.github.io/gleefulsearch/benchmark/) · [Benchmark protocol](benchmarks/wiki/README.md)

## Install from PyPI
Installing Gleeful Search from PyPI requires Rust 1.88 or newer and Cargo.

```sh
pip install "gleefulsearch"
```


## Install from GitHub

Install Python 3.11+ and [Rust 1.88+ with Cargo](https://rust-lang.org/tools/install/).

```sh
git clone https://github.com/EricFillion/gleefulsearch.git
cd gleefulsearch
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -c "from gleeful_search import GleefulSearch"
```



pip installs Maturin as a build dependency and uses it to compile the Rust extension.


## Install with an AI Assistant

Copy and paste the following prompt into your AI assistant:

```text
Install and configure the Gleeful Search MCP server by following
the instructions at https://github.com/EricFillion/gleefulsearch
```

## Python

### Search with plain text

Pass a list of strings to `build`, then ask a question as a string. Gleeful encodes both locally with Snowflake Arctic Embed XS by default. Set `GleefulSearch(model_name=...)` to select a Hugging Face model or a local encoder directory. Text indexes remember that choice when reopened. By default, each result ID is the position of the matching text in the list. [Python API](docs/docs/python.md#embedding-model)

```python
from gleeful_search import GleefulSearch

notices = [
    "The library opens at 9 AM.",
    "Return books in the drop box by the door.",
]
index = GleefulSearch()
index.build(texts=notices, out_dir="notices-index")

for notice_id, score in index("What time does the library open?"):
    print(notices[notice_id])  # The library opens at 9 AM.
```

### Search with vectors

If you already generate embeddings, use `model_name=None` for vector-only access. Vector builds and queries use your arrays directly.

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

New indexes score by inner product. For cosine similarity, normalize corpus and query vectors to unit length. Use `leaf_count=None` for an exhaustive search. Keep the index directory immutable while a reader is open.

## MCP

After installing, add the `gleeful-search-mcp` command as a stdio server in your MCP client. Replace the example command with the absolute path to the entry point in your virtual environment. The server lets agents build, inspect, and search local indexes, or push and pull them through Hugging Face. [MCP tools and examples](docs/docs/mcp.md)

```json
{
  "mcpServers": {
    "gleeful-search": {
      "command": "/absolute/path/to/.venv/bin/gleeful-search-mcp",
      "args": []
    }
  }
}
```

### MCP Example prompts

```text
Use Gleeful Search to build a local index from the [BillSum dataset on Hugging Face](https://huggingface.co/datasets/FiscalNote/billsum).
```

```text
Use Gleeful Search to search my BillSum index for bills about trains and show me the five most relevant results.
```


```text
Use Gleeful Search to push my BillSum index to Hugging Face under a private repo called {YOUR USERNAME}/{REPO NAME}
```


### Push to Hugging Face and reopen in Python

After building the notices index above, sign in with `hf auth login` and replace `{YOUR USERNAME}` with your Hugging Face namespace. New dataset repositories are private by default.

```python
index.push("{YOUR USERNAME}/{REPO NAME}")
```

In another Python process, pass the dataset ID directly to `GleefulSearch`. The first open downloads the built index. Later opens of the same revision reuse the local cache. To pin a version, pass the dataset commit SHA as `revision`.

```python
from gleeful_search import GleefulSearch

gleeful_search = GleefulSearch(data_name="{YOUR USERNAME}/{REPO NAME}")
hits = gleeful_search("What time does the library open?")
print(hits[0][0])  # 0, the position of "The library opens at 9 AM."
```


To append a built index with new IDs, call `revision = gleeful_search.push_update(addition)`. Gleeful publishes the added vectors under `updates/`. Open the combined index with `GleefulSearch.pull(repo_id, revision=revision)`. [Append and pull example](docs/docs/python.md#append-vectors-and-pull-the-release)

