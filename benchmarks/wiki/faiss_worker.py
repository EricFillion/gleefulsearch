"""Single-node benchmark fixture. Both libraries receive the same loopback JSON requests."""

import argparse
import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import platform
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlsplit

import numpy as np

STYLES = {
    "gleeful": ("Gleeful IVF2", "#ba3045", "circle"),
    "faiss-flat": ("Faiss FlatIP", "#334155", "diamond"),
    "faiss-hnsw16": ("Faiss HNSWFlat M16", "#23824a", "square"),
    "faiss-hnsw32": ("Faiss HNSWFlat M32", "#6443a0", "cross"),
    "faiss-ivf": ("Faiss IVFFlat", "#2958a2", "triangle-up"),
    "faiss-ivf-mmap": ("Faiss IVFFlat mmap", "#906216", "triangle-down"),
}


def faiss_config(name, rows):
    if name == "faiss-flat":
        return {"index": "FlatIP", "effort_name": "exact", "efforts": [1]}
    if name in ("faiss-hnsw16", "faiss-hnsw32"):
        return {"index": "HNSWFlat", "M": int(name[-2:]), "efConstruction": 128,
                "effort_name": "efSearch", "efforts": [10, 16, 24, 32, 48, 64, 96, 128, 256]}
    if name not in ("faiss-ivf", "faiss-ivf-mmap"):
        raise ValueError(f"unknown Faiss profile {name}")
    nlist = 2 ** math.floor(math.log2(math.sqrt(rows)))
    return {"index": "IVFFlat", "nlist": nlist, "mmap": name.endswith("-mmap"),
            "effort_name": "nprobe", "efforts": [p for p in (1, 4, 8, 16, 32, 64, 128, 256, 512) if p <= nlist]}


def build_disk_ivf(index, rows, destination, shard_rows):
    import faiss
    from faiss.contrib.ondisk import merge_ondisk

    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        work = Path(scratch)
        product = work / "index"
        product.mkdir()
        shards = []
        for start in range(0, len(rows), shard_rows):
            stop = min(start + shard_rows, len(rows))
            shard = faiss.clone_index(index)
            shard.add_with_ids(rows[start:stop], np.arange(start, stop, dtype=np.int64))
            path = work / f"shard-{start}.faiss"
            faiss.write_index(shard, str(path))
            shards.append(str(path))
            del shard
        merge_ondisk(index, shards, str(product / "lists.ivfdata"))
        if index.ntotal != len(rows):
            raise ValueError(f"Faiss merged {index.ntotal} of {len(rows)} vectors")
        faiss.write_index(index, str(product / "index.faiss"))
        product.rename(destination)


def build(args):
    rows = np.load(args.dataset / "base.npy", mmap_mode="r")
    started = time.perf_counter()
    if args.engine == "gleeful":
        from importlib.metadata import version

        from gleeful_search import GleefulSearch

        os.environ["GLEEFUL_BUILD_THREADS"] = str(args.build_threads)
        engine = GleefulSearch(model_name=None)
        engine.build(vectors=rows, out_dir=args.index)
        library = version("gleefulsearch")
        config = {"index": "IVF2", "builder": "GleefulSearch.build", "leaf_size": None,
                  "seed": 317, "leaves": engine.leaf_count, "effort_name": "leaf_count"}
    else:
        import faiss
        library = faiss.__version__
        faiss.omp_set_num_threads(args.build_threads)
        config = faiss_config(args.engine, len(rows))
        dim = rows.shape[1]
        if config["index"] == "FlatIP":
            engine = faiss.IndexFlatIP(dim)
        elif config["index"] == "HNSWFlat":
            engine = faiss.IndexHNSWFlat(dim, config["M"], faiss.METRIC_INNER_PRODUCT)
            engine.hnsw.efConstruction = config["efConstruction"]
        else:
            engine = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, config["nlist"], faiss.METRIC_INNER_PRODUCT)
            rng = np.random.default_rng(317)
            count = min(len(rows), 64 * config["nlist"])
            sample = np.sort(rng.choice(len(rows), count, replace=False))
            engine.cp.seed = 317
            engine.train(rows[sample])
            config.update(train_rows=count, train_seed=317)
        if config.get("mmap") and rows.nbytes > 512 * 1024**2:
            shard_rows = max(1, (512 * 1024**2) // (dim * rows.dtype.itemsize))
            build_disk_ivf(engine, rows, args.index, shard_rows)
            config.update(storage="OnDiskInvertedLists", shard_rows=shard_rows)
        else:
            for start in range(0, len(rows), 8192):
                engine.add(rows[start:start + 8192])
            faiss.write_index(engine, str(args.index))
    result = {"engine": args.engine, "version": library, "build_config": config, "build_device": "cpu",
              "build_threads": args.build_threads, "host": platform.node(),
              "import_and_build_seconds": time.perf_counter() - started}
    args.report.write_text(json.dumps(result, indent=2))


def open_search(args):
    if args.engine == "gleeful":
        if args.device != "cpu":
            raise ValueError("Gleeful vector search requires --device cpu")
        from gleeful_search import GleefulSearch
        engine = GleefulSearch(args.index, model_name=None)
        def search(query, k, effort):
            return engine(query, limit=k, leaf_count=effort)
        return search, {"leaf_count": engine.leaf_count}
    import faiss
    cfg = json.loads(args.report.read_text())["build_config"]
    flags = faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY if cfg.get("mmap") else 0
    if cfg.get("storage") == "OnDiskInvertedLists":
        flags = faiss.IO_FLAG_READ_ONLY | faiss.IO_FLAG_ONDISK_SAME_DIR
        engine = faiss.read_index(str(args.index / "index.faiss"), flags)
    else:
        engine = faiss.read_index(str(args.index), flags)
    if cfg.get("mmap") and not isinstance(faiss.downcast_InvertedLists(engine.invlists), faiss.OnDiskInvertedLists):
        raise ValueError("Expected disk-backed Faiss inverted lists")
    if args.device == "gpu":
        resources = faiss.StandardGpuResources()
        engine = faiss.index_cpu_to_gpu(resources, 0, engine)
        # One StandardGpuResources instance needs serialized access across client threads.
        parameters = faiss.GpuParameterSpace()
        engine.gleeful_benchmark_resources = resources
        lock = threading.Lock()

    def search(query, k, effort):
        vector = np.asarray(query, dtype="<f4").reshape(1, -1)
        if args.device == "gpu":
            with lock:
                if cfg["index"] == "IVFFlat":
                    parameters.set_index_parameter(engine, "nprobe", effort)
                scores, ids = engine.search(vector, k)
        else:
            faiss.omp_set_num_threads(1)
            if cfg["index"] == "IVFFlat":
                params = faiss.SearchParametersIVF()
                params.nprobe = effort
            elif cfg["index"] == "HNSWFlat":
                params = faiss.SearchParametersHNSW()
                params.efSearch = effort
            else:
                params = None
            scores, ids = engine.search(vector, k, params=params)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    return search, {}


def serve(args):
    search, info = open_search(args)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def send_json(self, value):
            body = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/search-info":
                self.send_json(info)
            else:
                self.send_error(404)

        def do_POST(self):
            parsed = urlsplit(self.path)
            if parsed.path != "/search":
                self.send_error(404)
                return
            try:
                params = parse_qs(parsed.query)
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 256 * 1024:
                    raise ValueError("invalid request size")
                query = json.loads(self.rfile.read(size))
                self.send_json(search(query, int(params["k"][0]), int(params["leaf_count"][0])))
            except (KeyError, ValueError, TypeError, RuntimeError) as error:
                self.send_error(400, str(error))

        def log_message(self, *args):
            pass

    class Server(ThreadingHTTPServer):
        request_queue_size = 128

    with Server(("127.0.0.1", args.port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "serve"))
    parser.add_argument("engine", choices=STYLES)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--build-threads", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    (build if args.action == "build" else serve)(args)
