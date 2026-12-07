# Working on Gleeful Search

The root Rust crate implements the single-node engine. Maturin packages it as `gleeful_search._native`. Keep the package at version 0.0.1 unless a version change is requested.

For installation, follow the [GitHub source install](README.md#install-from-github). For agent use, register the installed [MCP server over stdio](docs/docs/mcp.md).

Build a fresh wheel after changing the engine. Install it in a Python 3.11+ environment. Run `cargo test --locked --no-default-features` and `python -m unittest discover -s tests`.

Use the [Wikipedia benchmark](benchmarks/wiki/README.md) for the four-tier single-node comparison. Run benchmarks only when requested.
