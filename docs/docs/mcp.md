# Gleeful Search over MCP

Follow the [source install instructions](python.md#quickstart). Run `gleeful-search-mcp --help` in the virtual environment to verify the entry point. In your MCP client, use the absolute path to `.venv/bin/gleeful-search-mcp` or, on Windows, `.venv\Scripts\gleeful-search-mcp.exe`.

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

To use an existing index by default, set `args` to `["/absolute/path/to/product-index"]`. Calls can select any other local index with `index_path`. Build and pull return absolute paths and leave the startup default in effect. Paths refer to files on the machine running the adapter.

To try it with an agent, ask it to build a vector index from `[[1, 0], [0, 1]]` in a new local directory and search for `[1, 0]` using the returned `index_path`.

| Tool | Arguments and behavior |
|---|---|
| `build_index` | Supply a new `out_dir` and exactly one of `vectors`, `texts`, or `input_path`. A file can be a NumPy `.npy` matrix or a UTF-8 `.txt` file with one document per line. Optional `ids` are unique unsigned 64-bit integers or decimal strings. They default to row numbers starting at zero. Optional `leaf_size` sets the target rows per leaf. For text input, `model_name` selects a Hugging Face model ID or local encoder directory. It defaults to Snowflake Arctic Embed XS. Set it to JSON `null` for vector-only builds. Returns `index_path`. |
| `inspect_index` | Pass `index_path` or use the startup default. Returns the dimension, total leaf count, whether the index accepts text queries, and the saved model name and its revision when recorded for a text index. |
| `search` | Pass one `vector` or one `text` query, optionally with `index_path`. Text queries require an index built from text. They use the saved encoder by default. Set `model_name` to use a local copy of the same encoder. `k` defaults to 10 and `leaf_count` defaults to 32. Set `leaf_count` to JSON `null` to scan every row. Hits are in descending score order and preserve 64-bit IDs as decimal strings. |
| `push_to_hugging_face` | Supply a dataset `repo_id` and optionally `index_path`. Returns `repo_id` and the exact commit `revision`. The tool creates a private repository by default. Set `private` to `false` for a public destination. The requested visibility must match an existing repository. Set `append: true` to publish a prepared segment with disjoint IDs under `updates/`. |
| `pull_from_hugging_face` | Supply `repo_id`, a new local `out_dir`, and optionally a `revision` (commit, tag, or branch, default `main`). The tool resolves the revision to a commit, downloads its index, opens it for validation, and returns `index_path`, `repo_id`, and the resolved `revision`. |

## Build, search, and share

Each line shows a tool call and its JSON arguments. Substitute your paths and dataset repository. Use the commit returned by the push for a reproducible pull.

```text
build_index          {"out_dir":"/data/notices","texts":["The library opens at 9 AM.","Return books by the door."],"ids":["101","102"]}
inspect_index        {"index_path":"/data/notices"}
search               {"index_path":"/data/notices","text":"When does the library open?","k":1,"leaf_count":null}
push_to_hugging_face {"index_path":"/data/notices","repo_id":"owner/notices-index"}
pull_from_hugging_face {"repo_id":"owner/notices-index","revision":"<commit returned by push>","out_dir":"/data/restored"}
search               {"index_path":"/data/restored","text":"When does the library open?","k":1}
```

Hub calls use the Hugging Face credentials available to the adapter process, such as an `hf auth login` session or `HF_TOKEN`. A push stages the engine’s index files in numbered tar parts under `search/`. The `part_size` parameter sets the maximum bytes per part and defaults to 4 GiB. The final commit publishes the dataset card and `gleeful-release.json` with the sizes, SHA-256 checksums, and pinned revision of the parts. Pull verifies the base and any update parts before opening the combined index. Readers also support older ZIP releases. Unrelated files in the index directory stay local. New text builds store embeddings, IDs, and the selected encoder configuration. Your application holds the original documents.
