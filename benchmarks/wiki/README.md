# Single-node Cohere Wikipedia benchmark

The suite uses the same pinned English Wikipedia passage embeddings, normalized FP32 cosine workload, exact top-ten labels, and query splits as the original comparison. Each of the 10K, 100K, 1M, and 10M tiers has 128 warmup queries, 512 development queries and 4,096 held-out queries. The default recall target is 95% at 10. [Pinned corpus revision](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3/tree/ade45fb52bd549f5e8c065636fe4160a43c2af36/en)

| Profile | Construction and storage | Search efforts |
| --- | --- | --- |
| Gleeful IVF2 | Public `GleefulSearch.build` with the default FP32 layout | Per-query `leaf_count` |
| Faiss FlatIP | Exact FP32 inner product | Full scan |
| Faiss HNSWFlat M16 and M32 | Two separate graphs, efConstruction 128 | efSearch 10, 16, 24, 32, 48, 64, 96, 128, 256 |
| Faiss IVFFlat | Resident inverted lists | nprobe 1, 4, 8, 16, 32, 64, 128, 256, 512, capped at the list count |
| Faiss IVFFlat mmap | The same IVF settings with memory-mapped inverted lists | Same nprobe sweep |

IVF uses 64, 256, 512 and 2,048 lists at the four tiers, respectively. Each IVF build derives its training sample from indexed rows using seed 317. CPU search uses one thread per Faiss request. In GPU mode, Faiss FlatIP and resident IVFFlat search on the GPU. Gleeful, HNSW and mapped IVF search on the CPU. Each result records its search device.

At 10M the default comparison is Gleeful IVF2 versus disk-backed Faiss IVFFlat. Faiss builds shards on local SSD using the original passage IDs, merges them into memory-mapped inverted lists and opens them read-only for search. Allow about 82 GB of temporary SSD space for the shards and merged lists in addition to the dataset and other indexes.

Both engines use a benchmark-only loopback JSON adapter. The pinned vector-db-benchmark harness times JSON encoding, the local request, vector search and response decoding with 100 client processes and three held-out rounds. The adapter is part of the measured path. The development sweep selects the first effort to reach the target, falling back to the best development recall. The full sweep continues through 99% development recall or the end of the grid. The report records achieved held-out recall for every timed setting.

## Run when ready

Use local scratch and a fresh environment. Install the engine, plotting tools, and the existing pinned client harness dependencies.

```sh
python -m pip install .
python -m pip install faiss-cpu plotly pyarrow huggingface_hub h5py tqdm jsons qdrant-client
export GLEEFUL_BENCH_DIR="$HOME/.cache/gleefulsearch/wiki"
mkdir -p "$GLEEFUL_BENCH_DIR"
git clone https://github.com/qdrant/vector-db-benchmark.git "$GLEEFUL_BENCH_DIR/vector-db-benchmark"
git -C "$GLEEFUL_BENCH_DIR/vector-db-benchmark" checkout --detach a7d5d68e4e953f53f5c65be4240e100ef60af54e
```

The Qdrant client dependency is used by the measurement harness. On a GPU host, install GPU-enabled Faiss for the GPU profiles. Pass `--device gpu` for a local GPU or `--runpod gpu` on a GPU pod. GPU Flat and resident IVF require enough VRAM for the selected tier. Their benchmark adapter serializes calls to the shared Faiss GPU resource.

```sh
python benchmarks/wiki/compare.py
```

The default covers all four sizes. Point `--source` at the cached pinned Parquet shards on a benchmark pod. Use `--sizes` for selected tiers, `--engines` for profiles, or pass a prepared dataset directory for a single tier. `--output` must point to a new local results directory. Each run saves its command, per-profile build configuration, raw rounds, achieved recall, build and search devices, and index size. Open `benchmark.html` for the full sweep and `benchmark-selected.html` for the settings chosen on development queries. The size slider covers the requested tiers.
