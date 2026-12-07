"""Validate the comparison configuration and chart without loading a corpus or timing a query."""
import importlib.util
from pathlib import Path
import sys
import unittest

here = Path(__file__).resolve()
root = next(p for p in here.parents if (p / "benchmarks/wiki/faiss_worker.py").is_file())
folder = root / "benchmarks/wiki"
sys.path.insert(0, str(folder))
spec = importlib.util.spec_from_file_location("wiki_matrix", folder / "compare.py")
wiki = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wiki)
from faiss_worker import faiss_config


class WikiConfigurationTests(unittest.TestCase):
    def test_default_matrix_and_efforts(self):
        self.assertEqual(wiki.RUNPOD_SIZES, (10000, 100000, 1000000, 10000000))
        all_profiles = tuple(wiki.STYLES)
        self.assertEqual(len(all_profiles), 6)
        self.assertEqual(wiki.benchmark_profiles(wiki.RUNPOD_SIZES), {
            10_000: all_profiles,
            100_000: all_profiles,
            1_000_000: all_profiles,
            10_000_000: ("gleeful", "faiss-ivf-mmap"),
        })
        for rows in wiki.RUNPOD_SIZES:
            self.assertEqual(faiss_config("faiss-hnsw32", rows)["M"], 32)
            self.assertEqual(faiss_config("faiss-hnsw16", rows)["M"], 16)
            self.assertEqual(faiss_config("faiss-flat", rows)["efforts"], [1])
            ivf = faiss_config("faiss-ivf", rows)
            self.assertTrue(all(0 < probes <= ivf["nlist"] for probes in ivf["efforts"]))
            self.assertEqual(faiss_config("faiss-ivf-mmap", rows), {**ivf, "mmap": True})

    def test_size_slider_and_profile_labels(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        reports = []
        row = {"qps": 1.0, "p50_us": 1.0, "p95_us": 1.0, "p99_us": 1.0, "recall": 0.96}
        for size in wiki.RUNPOD_SIZES:
            for name in wiki.STYLES:
                reports.append({"engine": name, "vectors": size, "k": 10, "selected_effort": 1,
                    "query_vector_encoding": "json-number-array", "target_recall": .95,
                    "test_queries": 4096, "dataset": {"source": {"repo": wiki.COHERE_REPO}},
                    "calibration": [{"effort": 1, "recall": .96}],
                    "results": [{"effort": 1, "concurrency": 100, "median": row, "rounds": [row]}]})
        try:
            from plotly import graph_objects
        except ImportError:
            self.skipTest("install plotly to validate the rendered chart")
        with TemporaryDirectory() as temp:
            chart = Path(temp) / "fixture.html"
            figures = []
            def record_layout(figure, *args, **kwargs):
                figures.append(figure)
                return write_html(figure, *args, **kwargs)
            write_html = graph_objects.Figure.write_html
            # Capture the same figure that the runner writes, using synthetic reports only.
            with patch.object(graph_objects.Figure, "write_html", record_layout):
                self.assertTrue(wiki.write_chart(chart, reports, graph_objects))
            if figures:
                meta = figures[0].layout.meta
                self.assertEqual([t["vectors"] for t in meta["tiers"]], list(wiki.RUNPOD_SIZES))
            html = chart.read_text()
            self.assertIn("dataset-size", html)
            for size in wiki.RUNPOD_SIZES:
                self.assertIn(f'"vectors":{size}', html.replace(" ", ""))
            for label, _, _ in wiki.STYLES.values():
                self.assertIn(label, html)
