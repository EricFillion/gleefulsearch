#!/usr/bin/env python3
"""Compare single-node Gleeful and Faiss on fixed Cohere Wikipedia splits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import file_digest
import http.client
from html import escape
import json
import math
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit

import numpy as np
from faiss_worker import STYLES


DEFAULT_K = 10
SWEEP_RECALL_STOP = 0.99
GLEEFUL_SWEEP_REFERENCE_LEAVES = 80
SEARCH_SWEEPS = {
    "gleeful": (8, 16, 32, 64),
}
COHERE_QUERIES = 4_736
COHERE_MAX_ROWS = 10_000_000
MIN_ROWS = 10_000
RUNPOD_SIZES = (MIN_ROWS, 100_000, 1_000_000, COHERE_MAX_ROWS)
DEFAULT_TIER_ENGINES = {COHERE_MAX_ROWS: ("gleeful", "faiss-ivf-mmap")}
TIER_SEARCH_SWEEPS = {
    100_000: {"gleeful": (32, 64, 128, 256)},
    1_000_000: {
        "gleeful": (192, 256, 384, 512, 768),
        },
    10_000_000: {
        "gleeful": (768, 1024, 1536, 2048, 3072),
        },
}
QDRANT_HARNESS_REVISION = "a7d5d68e4e953f53f5c65be4240e100ef60af54e"
QDRANT_SEARCH_SHA256 = "695c27d060aec4e32193ad2a52f64800231580bf3823fd31786ddf13f15ee37c"


class HttpError(RuntimeError):
    def __init__(self, method, path, status, payload):
        super().__init__(f"{method} {path} returned HTTP {status}: {payload[:500]!r}")


def encode_json(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


class Client:
    def __init__(self, url):
        self.url = urlsplit(url)

    @contextmanager
    def connect(self):
        kind = {
            "http": http.client.HTTPConnection,
            "https": http.client.HTTPSConnection,
        }[self.url.scheme]
        connection = kind(self.url.hostname, self.url.port, timeout=60)
        try:
            connection.connect()
            connection.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            yield connection
        finally:
            connection.close()

    def request(self, connection, method, path, body=None):
        headers = {"Content-Type": "application/json"} if body is not None else {}
        connection.request(method, self.url.path.rstrip("/") + path, body=body, headers=headers)
        response = connection.getresponse()
        payload = response.read()
        if not 200 <= response.status < 300:
            raise HttpError(method, path, response.status, payload)
        return payload

    def json(self, connection, method, path, value=None):
        return json.loads(self.request(
            connection, method, path, None if value is None else encode_json(value)
        ))


class JsonSearch:
    def __init__(self, url, k):
        self.client = Client(url)
        self.k = k

    def prepare(self, vector, effort):
        return effort, encode_json(vector.tolist())

    def search(self, connection, request):
        effort, vector = request
        payload = self.client.request(
            connection, "POST", f"/search?k={self.k}&leaf_count={effort}", vector
        )
        return [point_id for point_id, _ in json.loads(payload)]


class ServerMemory:
    """Sample service processes and their descendants independently of the benchmark client."""

    pss_fields = {
        "Pss": "pss", "Pss_Anon": "pss_anon", "Pss_File": "pss_file", "Pss_Shmem": "pss_shmem",
    }

    def __init__(self, pids):
        self.pids = pids
        self.samples = []

    def sample(self):
        if not self.pids:
            return
        pending = list(self.pids)
        visited = set()
        rss = processes = 0
        pss = {field: [] for field in self.pss_fields}
        while pending:
            pid = pending.pop()
            if pid in visited:
                continue
            visited.add(pid)
            proc = Path(f"/proc/{pid}")
            try:
                status = (proc / "status").read_text()
            except (FileNotFoundError, ProcessLookupError):
                continue
            match = re.search(r"^VmRSS:\s+(\d+)", status, re.MULTILINE)
            if match:
                processes += 1
                rss += int(match[1]) * 1024
                try:
                    rollup = (proc / "smaps_rollup").read_text()
                    for name, value in re.findall(
                        r"^(Pss(?:_Anon|_File|_Shmem)?):\s+(\d+)", rollup, re.MULTILINE
                    ):
                        pss[name].append(int(value) * 1024)
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    pass
            for task in (proc / "task").glob("*"):
                try:
                    pending.extend(int(pid) for pid in (task / "children").read_text().split())
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    pass
        if processes:
            sample = {"rss": rss, "processes": processes}
            sample.update({
                self.pss_fields[name]: sum(values)
                for name, values in pss.items() if len(values) == processes
            })
            self.samples.append(sample)

    @contextmanager
    def track(self):
        if not self.pids:
            yield self
            return
        self.sample()
        finished = threading.Event()

        def poll():
            while not finished.wait(2):
                self.sample()

        sampler = threading.Thread(target=poll, daemon=True)
        sampler.start()
        try:
            yield self
        finally:
            finished.set()
            sampler.join()
            self.sample()

    def summary(self):
        def peak(field):
            return max((sample[field] for sample in self.samples if field in sample), default=None)

        return {
            "samples": len(self.samples),
            "complete_pss_samples": sum("pss" in sample for sample in self.samples),
            "peak_processes": peak("processes") or 0,
            "peak_rss_bytes": peak("rss"),
            **{f"peak_{field}_bytes": peak(field) for field in self.pss_fields.values()},
        }


def storage_usage(paths):
    def size(path, *flags):
        result = subprocess.run(
            ["du", "--summarize", "--block-size=1", *flags, "--", str(path.resolve(strict=True))],
            text=True, capture_output=True, check=True,
        )
        return int(result.stdout.split()[0])

    return [{
        "path": str(path), "allocated_bytes": size(path),
        "apparent_bytes": size(path, "--apparent-size"),
    } for path in paths]


@contextmanager
def report_file(path):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary_path = Path(handle.name)
        try:
            yield handle
            handle.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def write_result(path, result):
    with report_file(path) as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")


def load_chart_library():
    try:
        from plotly import graph_objects
    except ImportError as error:
        raise SystemExit(f"Install Plotly for interactive charts with 'python -m pip install plotly' ({error})")
    return graph_objects


CHART_CONTROLS = """
const graph = document.getElementById('{plot_id}');
const meta = graph.layout.meta;
const controls = document.createElement('section');
controls.className = 'recall-controls';
controls.innerHTML = `
    <style>
        .recall-controls {
            margin: 0 clamp(16px, 3vw, 36px) 36px clamp(16px, 6vw, 80px);
            font: 14px system-ui, sans-serif;
            color: #182739;
        }
        .recall-controls label { display: flex; justify-content: space-between; font-weight: 600; }
        .recall-controls [hidden] { display: none !important; }
        .recall-controls .environment { display: inline-flex; align-items: center; gap: 8px; margin-bottom: 14px; }
        .recall-controls input[type="range"] { width: 100%; margin: 10px 0 16px; accent-color: #334c66; }
        .recall-controls .recall-range { display: inline-flex; align-items: center; gap: 6px; margin-bottom: 14px; }
        .recall-controls .engine-filters { display: flex; flex-wrap: wrap; gap: 8px 16px; margin-bottom: 14px; }
        .recall-controls .engine-filter { align-items: center; gap: 5px; font-weight: normal; }
        .recall-controls .engine-filter[hidden] { display: none; }
        .recall-controls .engine-filter input { accent-color: var(--engine-color); }
        .recall-controls .sliders { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 20px; }
        @media (max-width: 620px) {
            .recall-controls .sliders { grid-template-columns: 1fr; gap: 0; }
        }
        .recall-controls table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
        .recall-controls caption { text-align: left; font-weight: 600; padding-bottom: 6px; }
        .recall-controls th, .recall-controls td { padding: 8px 6px; border-bottom: 1px solid #e2e8f0; }
        .recall-controls th { text-align: left; }
        .recall-controls .value { text-align: right; }
        .recall-controls p { margin: 8px 0; }
    </style>
    <label class="environment" for="environment" hidden>Benchmark environment <select id="environment"></select></label>
    <div class="engine-filters" role="group" aria-label="Visible indexes"></div>
    <div class="sliders">
        <div>
            <label for="recall-cutoff"><span></span><output for="recall-cutoff"></output></label>
            <input id="recall-cutoff" type="range" step="0.01">
        </div>
        <div>
            <label for="dataset-size">Dataset size <output for="dataset-size"></output></label>
            <input id="dataset-size" type="range" min="0" step="1">
        </div>
    </div>
    <label class="recall-range"><input id="show-all-recalls" type="checkbox" checked> Show all measured recalls</label>
    <table>
        <caption>Best measured settings at the selected recall cutoff</caption>
        <thead><tr><th>Engine</th><th>Search setting</th><th class="value">Held-out recall</th>
            <th class="value selected-metric"></th></tr></thead>
        <tbody></tbody>
    </table>
    <p class="no-results" hidden></p>`;
graph.after(controls);
controls.querySelector('[for="recall-cutoff"] span').textContent = `Minimum recall@${meta.k}`;
const slider = controls.querySelector('#recall-cutoff');
const sizeSlider = controls.querySelector('#dataset-size');
const environment = controls.querySelector('#environment');
const showAll = controls.querySelector('#show-all-recalls');
const cutoffLabel = controls.querySelector('output[for="recall-cutoff"]');
const sizeLabel = controls.querySelector('output[for="dataset-size"]');
let tiers = meta.tiers;
sizeSlider.max = tiers.length - 1;
sizeSlider.value = 0;
sizeSlider.disabled = tiers.length === 1;
sizeSlider.parentElement.hidden = sizeSlider.disabled;
slider.max = meta.max_recall;
slider.min = tiers[0].cutoff_min;
slider.value = meta.tiers[0].cutoff_initial;
const table = controls.querySelector('table');
const rows = table.querySelector('tbody');
const noResults = controls.querySelector('.no-results');
const metric = table.querySelector('.selected-metric');
const number = new Intl.NumberFormat('en-US', {maximumFractionDigits: 0});
const cutoffPercent = new Intl.NumberFormat('en-US', {style: 'percent', minimumFractionDigits: 2});
const recallPercent = new Intl.NumberFormat('en-US', {style: 'percent', minimumFractionDigits: 3});
sizeLabel.value = `${number.format(tiers[0].vectors)} vectors`;
for (const [index, run] of meta.environments.entries()) {
    environment.add(new Option(run.label, index));
}
environment.parentElement.hidden = meta.environments.length === 1;
const engineFilters = controls.querySelector('.engine-filters');
const engineInputs = graph.data.map((trace, index) => {
    const label = document.createElement('label');
    label.className = 'engine-filter';
    label.style.setProperty('--engine-color', trace.line.color);
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.addEventListener('change', () => {
        Plotly.restyle(graph, {visible: input.checked ? true : 'legendonly'}, [index]);
    });
    label.append(input, document.createTextNode(trace.name));
    engineFilters.append(label);
    return input;
});

function syncEngineFilters() {
    engineInputs.forEach((input, index) => {
        const trace = graph.data[index];
        input.checked = trace.visible !== false && trace.visible !== 'legendonly';
        input.disabled = trace.showlegend === false;
        input.parentElement.hidden = input.disabled;
    });
}

function recallRange(tier) {
    const start = showAll.checked ? tier.cutoff_min : tier.comparison_min;
    slider.min = start;
    slider.value = Math.max(Number(slider.value), start);
    return [start / 100, tier.comparison_max];
}

function updateSize() {
    const tier = tiers[Number(sizeSlider.value)];
    const menu = graph.layout.updatemenus[0];
    let active = tier.buttons.findIndex(button => button.label === menu.buttons[menu.active ?? 0].label);
    if (active < 0) {
        active = tier.buttons.findIndex(button =>
            button.args[1]['yaxis.title.text'] === graph.layout.yaxis.title.text);
    }
    active = Math.max(0, active);
    const buttons = showAll.checked ? tier.buttons : tier.focused_buttons;
    const [data, layout] = buttons[active].args;
    sizeLabel.value = `${number.format(tier.vectors)} vectors`;
    sizeSlider.setAttribute('aria-valuetext', sizeLabel.value);
    Plotly.update(graph, data, {
        ...layout,
        'updatemenus[0].buttons': buttons,
        'updatemenus[0].active': active,
        'title.text': tier.title,
        'xaxis.range': recallRange(tier),
    }).then(updateCutoff);
}

function bestSweepPoint(recalls, values, cutoff, throughput) {
    let best = -1;
    recalls.forEach((recall, i) => {
        if (recall + 1e-12 >= cutoff && Number.isFinite(values[i]) &&
            (best === -1 || (throughput ? values[i] > values[best] : values[i] < values[best]))) {
            best = i;
        }
    });
    return best;
}

function updateCutoff() {
    const cutoff = Number(slider.value) / 100;
    cutoffLabel.value = cutoffPercent.format(cutoff);
    slider.setAttribute('aria-valuetext', cutoffLabel.value);
    metric.textContent = graph.layout.yaxis.title.text;
    const throughput = metric.textContent === 'Queries per second';
    const tier = tiers[Number(sizeSlider.value)];
    const active = graph.layout.updatemenus[0].active ?? 0;
    const [measurements] = tier.buttons[active].args;
    const matches = [];
    const sizes = graph.data.map((trace, index) => {
        const recalls = measurements.x[index];
        const values = measurements.y[index];
        const point = bestSweepPoint(recalls, values, cutoff, throughput);
        if (trace.visible !== false && trace.visible !== 'legendonly' && Number.isFinite(values[point])) {
            const detail = measurements.customdata[index][point];
            matches.push({engine: trace.name, setting: detail[4],
                recall: recalls[point], value: values[point]});
        }
        return trace.x.map((_, i) => i === point ? 15 : 10);
    });
    matches.sort((a, b) => throughput ? b.value - a.value : a.value - b.value);
    rows.replaceChildren(...matches.map(({engine, setting, recall, value}) => {
        const row = document.createElement('tr');
        [engine, setting, recallPercent.format(recall),
            throughput ? number.format(value) : value.toFixed(2)].forEach((text, i) => {
            const cell = row.insertCell();
            if (i >= 2) cell.className = 'value';
            cell.textContent = text;
        });
        return row;
    }));
    table.hidden = !matches.length;
    const hasMeasurements = measurements.y.some((series, index) =>
        graph.data[index].visible !== false && graph.data[index].visible !== 'legendonly' &&
        series.some(Number.isFinite));
    noResults.textContent = hasMeasurements ? 'No visible engine reached this recall cutoff.' :
        'No measurements are available for the visible engines and selected metric.';
    noResults.hidden = Boolean(matches.length);
    Plotly.restyle(graph, {'marker.size': sizes});
    Plotly.relayout(graph, {'shapes[0].x0': cutoff, 'shapes[0].x1': cutoff});
}

slider.addEventListener('input', updateCutoff);
sizeSlider.addEventListener('input', updateSize);
environment.addEventListener('change', () => {
    const size = tiers[Number(sizeSlider.value)].vectors;
    tiers = meta.environments[Number(environment.value)].tiers;
    const match = tiers.findIndex(tier => tier.vectors >= size);
    sizeSlider.max = tiers.length - 1;
    sizeSlider.value = match < 0 ? tiers.length - 1 : match;
    sizeSlider.disabled = tiers.length === 1;
    sizeSlider.parentElement.hidden = sizeSlider.disabled;
    updateSize();
});
showAll.addEventListener('change', updateSize);
sizeSlider.setAttribute('aria-valuetext', sizeLabel.value);
graph.on('plotly_update', () => requestAnimationFrame(() => {
    syncEngineFilters();
    updateCutoff();
}));
graph.on('plotly_restyle', ([changes]) => {
    if ('visible' in changes) requestAnimationFrame(() => {
        syncEngineFilters();
        Plotly.relayout(graph, {'yaxis.autorange': true}).then(updateCutoff);
    });
});
syncEngineFilters();
updateCutoff();
"""


def chart_environment(report):
    return report.get("benchmark_environment", "Local CPU")


def chart_tier(reports, engines, show_client_counts):
    first = reports[0]
    encodings = {report.get("query_vector_encoding") for report in reports}
    if len(encodings) != 1:
        raise ValueError("Use the same query-vector encoding protocol within a comparison")
    encoding_note = " · JSON query vectors" if first.get("query_vector_encoding") == "json-number-array" else " · Legacy client formats"
    memory_scale, memory_unit = (2**20, "MiB") if first["vectors"] < 1_000_000 else (2**30, "GiB")
    metrics = (
        ("QPS", "qps", "Queries per second", 1),
        ("Median latency", "p50_us", "Median latency (ms)", 1000),
        ("p95 latency", "p95_us", "p95 latency (ms)", 1000),
        ("p99 latency", "p99_us", "p99 latency (ms)", 1000),
        ("Fresh build time", "build_time_s", "Fresh import and index build time (s)", 1),
        ("RAM Usage", "peak_pss_bytes", f"Peak search RAM (PSS, {memory_unit})", memory_scale),
        ("Disk Usage", "disk_bytes", f"Index file size ({memory_unit})", memory_scale),
    )
    engine_runs = {}
    engine_devices = {}
    effort_names = {}
    disk_labels = {}
    round_counts = set()
    for report in reports:
        engine = report["engine"]
        engine_devices[engine] = report.get("execution_devices", "")
        effort_names[engine] = report.get("effort_name", "ef")
        disk_labels[engine] = "Disk file size (rebuild)" if report.get("disk_rebuild") else "Disk file size"
        storage_by_effort = report.get("storage_by_effort", {})
        timing = report.get("index_build") or recorded_build_times(report).get("index_build", {})
        points = []
        for run in report["results"]:
            # Older single-setting reports stored the effort only at the top level.
            effort = run.get("effort", report["selected_effort"])
            round_counts.add(len(run["rounds"]))
            effort_seconds = report.get("build_time_by_effort", {}).get(str(effort))
            elapsed = effort_seconds if effort_seconds is not None else timing.get("seconds")
            scope = "fresh" if effort_seconds is not None else timing.get("scope")
            build_time = elapsed if scope == "fresh" else None
            build_label = f"{elapsed:,.3f} s · {BUILD_SCOPES[scope]}" if elapsed is not None else "Unrecorded"
            storage = storage_by_effort.get(str(effort), report.get("storage"))
            disk_bytes = (sum(directory["apparent_bytes"] for directory in storage)
                          if storage else report.get("index_bytes"))
            points.append((run["concurrency"], {
                **run["median"], "build_time_s": build_time, "build_label": build_label,
                "peak_pss_bytes": (run.get("server_memory") or {}).get("peak_pss_bytes"),
                "disk_bytes": disk_bytes,
            }, effort))
        if not points:
            raise ValueError(f"{engine} has no held-out measurements")
        engine_runs[engine] = sorted(points, key=lambda point: (point[1]["recall"], point[2]))
    all_points = [point for points in engine_runs.values() for point in points]
    engine_minima = sorted(min(median["recall"] for _, median, _ in points) for points in engine_runs.values())
    target = first.get("target_recall", engine_minima[0])
    max_recall_percent = 100
    target_percent = min(round(target * 100, 2), max_recall_percent)
    cutoff_min = math.floor(min(target_percent, engine_minima[0] * 100))
    comparison_min = max(target_percent, math.floor(engine_minima[1] * 100)) if len(engine_minima) > 1 else cutoff_min
    comparison_min = min(comparison_min, max_recall_percent - 1)
    cutoff_min = min(cutoff_min, comparison_min)
    highest_recall = max(median["recall"] for _, median, _ in all_points)
    comparison_max = max(SWEEP_RECALL_STOP, highest_recall + 0.002)
    worker_counts = sorted({count for count, _, _ in all_points}, reverse=True)
    worker_labels = {count: f"{count} {'client' if count == 1 else 'clients'}" for count in worker_counts}
    buttons = []
    focused_buttons = []
    for count in worker_counts:
        medians = []
        details = []
        for engine in engines:
            series = []
            series_details = []
            for workers, median, effort in engine_runs.get(engine, ()):
                if workers != count:
                    continue
                series.append(median)
                setting = f"{effort} leaves" if engine == "gleeful" else f"{effort_names[engine]}={effort}"
                resources = "".join(
                    f"<br>{label} {median[key] / memory_scale:,.2f} {memory_unit}"
                    for label, key in (("Peak search RAM (PSS)", "peak_pss_bytes"), (disk_labels[engine], "disk_bytes"))
                    if median[key] is not None
                )
                series_details.append([
                    median["qps"], median["p50_us"] / 1000, median["p95_us"] / 1000,
                    median["p99_us"] / 1000, setting,
                    median["build_label"],
                    f"<br>{engine_devices[engine]}" if engine_devices[engine] else "",
                    resources,
                ])
            medians.append(series)
            details.append(series_details)
        recalls = [[median["recall"] for median in series] for series in medians]
        in_range = [[comparison_min / 100 <= recall <= comparison_max for recall in series] for series in recalls]
        focused_recalls = [
            [recall if visible else None for recall, visible in zip(series, mask, strict=True)]
            for series, mask in zip(recalls, in_range, strict=True)
        ]
        for label, key, axis_title, scale in metrics:
            values = [[median[key] / scale if median[key] is not None else None for median in series]
                      for series in medians]
            show_legend = [any(value is not None for value in series) for series in values]
            if not any(show_legend):
                continue
            button = {
                "label": f"{label} · {worker_labels[count]}" if show_client_counts else label,
                "method": "update",
                "args": [
                    {"x": recalls, "y": values, "customdata": details, "showlegend": show_legend},
                    {"yaxis.title.text": axis_title, "yaxis.autorange": True},
                ],
            }
            buttons.append(button)
            focused_values = [
                [value if visible else None for value, visible in zip(series, mask, strict=True)]
                for series, mask in zip(values, in_range, strict=True)
            ]
            data, layout = button["args"]
            focused_buttons.append({**button, "args": [{**data, "x": focused_recalls, "y": focused_values}, layout]})
    round_note = "1 timed round per setting" if round_counts == {1} else "Median across rounds"
    if len(round_counts) > 1:
        counts = " or ".join(str(count) for count in sorted(round_counts))
        round_note = f"{counts} timed rounds per setting"
    worker_note = f" · {worker_labels[worker_counts[0]]}" if len(worker_counts) == 1 else ""
    memory_limits = {report.get("server_memory_limit_bytes") for report in reports}
    memory_note = ""
    if len(memory_limits) == 1 and None not in memory_limits:
        limit, = memory_limits
        memory_note = f" · {limit / 2**30:g} GiB RAM cap per index"
    else:
        pod_limits = {report.get("pod_memory_limit_bytes") for report in reports}
        if len(pod_limits) == 1 and None not in pod_limits:
            limit, = pod_limits
            memory_note = f" · {limit / 10**9:g} GB pod RAM limit"
    environment_note = f" · {chart_environment(first)}" if first.get("benchmark_environment") else ""
    gpus = (first.get("runpod") or {}).get("gpus_name_and_mib", [])
    if gpus:
        devices = ", ".join(gpu.rsplit(",", 1)[0] for gpu in gpus)
        environment_note += f" ({devices})"
    chart_scope = first.get("chart_scope", "Full search-effort sweep")
    dataset_name = "Cohere Wikipedia" if first.get("dataset", {}).get("source", {}).get("repo") == COHERE_REPO else "Wikidata"
    title = f"{dataset_name} · {first['vectors']:,} vectors · {chart_scope}"
    if dataset_name.startswith("Cohere Wikipedia") and chart_scope == "Full search-effort sweep":
        title = "Wikipedia Search Sweep"
    return {
        "vectors": first["vectors"],
        "buttons": buttons,
        "focused_buttons": focused_buttons,
        "cutoff_min": cutoff_min,
        "comparison_min": comparison_min,
        "cutoff_initial": max(target_percent, comparison_min),
        "comparison_max": comparison_max,
        "title": (
            f"{title}<br><sup>{first['test_queries']:,} held-out queries{worker_note}{encoding_note}{memory_note}{environment_note} · {round_note}</sup>"
        ),
    }


def benchmark_profiles(sizes, engines=None):
    return {size: engines or DEFAULT_TIER_ENGINES.get(size, tuple(STYLES)) for size in sizes}


def runpod_host(mode):
    pod_id = os.getenv("RUNPOD_POD_ID", "")
    if not sys.platform.startswith("linux") or not re.fullmatch(r"[a-zA-Z0-9-]+", pod_id):
        raise ValueError("--runpod must run inside a Linux Runpod Pod with RUNPOD_POD_ID set")
    try:
        devices = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        gpus = devices.stdout.splitlines() if devices.returncode == 0 else []
    except FileNotFoundError:
        gpus = []
    if (mode == "gpu" and not gpus) or (mode == "cpu" and (gpus or any(Path("/dev").glob("nvidia[0-9]*")))):
        raise ValueError(f"Runpod {mode.upper()} mode requires a pod with the matching GPU availability")
    cpu = re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), re.MULTILINE)
    memory = None
    for path in (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")):
        if path.is_file():
            value = path.read_text().strip()
            if value.isdecimal() and int(value) < 2**60:
                memory = int(value)
            break
    return {"mode": mode, "pod_id": pod_id, "cpu_model": cpu[1] if cpu else None,
            "client_cpu_affinity": sorted(os.sched_getaffinity(0)), "gpus_name_and_mib": gpus,
            "memory_limit_bytes": memory}


def recorded_build_times(build, *, host=None):
    """Preserve the timed interval and its origin, including partial imports."""
    resumed = build.get("resumed") or "resume_and_build_seconds" in build
    seconds = build.get("resume_and_build_seconds", build.get("import_and_build_seconds"))
    result = {}
    if "build_time_by_effort" in build:
        result["build_time_by_effort"] = build["build_time_by_effort"]
    if seconds is None:
        return result
    scope = "resumed" if resumed else "fresh"
    timing = {"seconds": seconds, "scope": scope}
    source = build.get("runpod") or {}
    host = host or {}
    pod_id = build.get("runpod_pod_id") or source.get("pod_id")
    if not pod_id:
        pod_id = host.get("pod_id")
    if pod_id:
        timing["pod_id"] = pod_id
        for candidate in (source, host):
            if candidate.get("pod_id") == pod_id and candidate.get("memory_limit_bytes") is not None:
                timing["memory_limit_bytes"] = candidate["memory_limit_bytes"]
                break
    result["index_build"] = timing
    if scope == "fresh":
        result["import_and_build_seconds"] = seconds
    return result


BUILD_SCOPES = {
    "fresh": "Fresh import and index build",
    "resumed": "From checkpoint to ready",
    "reused": "Original build of reused index",
    "reused_resumed": "From checkpoint to ready for reused index",
}


def write_chart(path, reports, graph_objects):
    reports = [
        report for report in reports
        if report["engine"] in STYLES
    ]
    if not reports:
        return False
    engine_styles = STYLES
    by_environment = {}
    for report in reports:
        by_size = by_environment.setdefault(chart_environment(report), {})
        by_size.setdefault(report["vectors"], []).append(report)
    engines = list(dict.fromkeys(report["engine"] for report in reports))
    worker_counts = {run["concurrency"] for report in reports for run in report["results"]}
    environments = [
        {"label": label, "tiers": [chart_tier(by_size[size], engines, len(worker_counts) > 1)
                                     for size in sorted(by_size)]}
        for label, by_size in by_environment.items()
    ]
    tiers = environments[0]["tiers"]
    first = tiers[0]
    initial_data, initial_layout = first["buttons"][0]["args"]
    k = reports[0]["k"]
    figure = graph_objects.Figure()
    for index, engine in enumerate(engines):
        name, color, symbol = engine_styles[engine]
        figure.add_scatter(
            name=name, mode="lines+markers",
            x=initial_data["x"][index], y=initial_data["y"][index],
            customdata=initial_data["customdata"][index],
            showlegend=initial_data["showlegend"][index],
            line={"color": color, "width": 2.3},
            marker={"size": 10, "color": color, "symbol": symbol, "line": {"color": "white", "width": 1}},
            hovertemplate=(
                f"<b>{name}</b><br>Held-out recall@{k} %{{x:.3%}}<br>"
                "QPS %{customdata[0]:,.0f}<br>Median %{customdata[1]:.2f} ms<br>"
                "p95 %{customdata[2]:.2f} ms<br>p99 %{customdata[3]:.2f} ms<br>"
                "Build time %{customdata[5]}<br>"
                "%{customdata[4]}%{customdata[6]}%{customdata[7]}<extra></extra>"
            ),
        )
    figure.update_layout(
        template="plotly_white",
        title={"text": first["title"], "x": 0.03},
        xaxis={
            "title": f"Held-out recall@{k}", "tickformat": ".1%", "automargin": True,
            "range": [first["cutoff_min"] / 100, first["comparison_max"]],
        },
        yaxis={"title": initial_layout["yaxis.title.text"], "rangemode": "tozero", "automargin": True},
        updatemenus=[{"buttons": first["buttons"], "active": 0, "x": 0, "y": 1.12, "xanchor": "left"}],
        showlegend=False,
        margin={"t": 143, "b": 72, "l": 80, "r": 36},
        font={"family": "system-ui, sans-serif", "size": 14, "color": "#182739"},
        height=535,
        meta={"k": k, "tiers": tiers, "environments": environments, "max_recall": 100,
              "full_sweep": True},
    )
    figure.add_vline(x=first["cutoff_initial"] / 100, line={"color": "#526b86", "width": 1.5, "dash": "dash"})
    versions = {r["version"] for r in reports if r["engine"] == "gleeful" and r.get("version")}
    cpus = {(r.get("runpod") or {}).get("cpu_model") for r in reports}
    chart_info = []
    if len(versions) == 1:
        version, = versions
        chart_info.append(f"Gleeful Search {version}")
    if len(cpus) == 1 and None not in cpus:
        cpu, = cpus
        chart_info.append(cpu)
    with report_file(path) as handle:
        handle.write('<!doctype html><html lang="en"><head><meta charset="utf-8">'
                     '<meta name="viewport" content="width=device-width, initial-scale=1">'
                     '<title>Wikipedia benchmark</title></head><body>')
        details = [escape(detail) for detail in chart_info]
        if any(r.get("dataset", {}).get("source", {}).get("repo") == COHERE_REPO for r in reports):
            dataset_url = f"https://huggingface.co/datasets/{COHERE_REPO}/tree/{COHERE_REVISION}/en"
            details.append(f'<a href="{dataset_url}" target="_blank" rel="noopener noreferrer">Cohere Wikipedia dataset</a>')
        if details:
            handle.write('<p style="font:14px system-ui,sans-serif;color:#182739">' +
                         " · ".join(details) + "</p>")
        figure.write_html(handle, full_html=False, include_plotlyjs=True, post_script=CHART_CONTROLS,
                          config={"displaylogo": False})
        handle.write("</body></html>")
    return True


def read_chart_report(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    disk_path = path.with_name(f"{path.stem}-disk.json")
    if disk_path.is_file():
        disk = json.loads(disk_path.read_text(encoding="utf-8"))
        if disk.get("search_report_sha256") != file_sha256(path):
            raise ValueError(f"disk measurements do not match the search report: {path}")
        for key in ("storage", "storage_by_effort", "disk_rebuild"):
            if key in disk:
                report[key] = disk[key]
    if "index_build" not in report and report["engine"] != "gleeful":
        build_path = path.with_name(f"{report['engine']}-build.json")
        if build_path.is_file():
            build = json.loads(build_path.read_text(encoding="utf-8"))
            if (report.get("collection") and report.get("dataset")
                    and all(build.get(key) == report.get(key) for key in ("engine", "vectors", "collection", "dataset"))):
                report.update(recorded_build_times(build, host=report.get("runpod")))
    if report["engine"] == "gleeful" and "index_bytes" not in report and not report.get("storage"):
        build_path = path.with_name("gleeful-build.json")
        if build_path.is_file():
            build = json.loads(build_path.read_text(encoding="utf-8"))
            pod_id = (report.get("runpod") or {}).get("pod_id")
            if (pod_id and build.get("runpod_pod_id") == pod_id
                    and build.get("config", {}).get("rows") == report["vectors"]
                    and build.get("import_and_build_seconds") == report.get("import_and_build_seconds")
                    and "index_bytes" in build):
                report["index_bytes"] = build["index_bytes"]
    return report


def chart_from_reports(argv):
    parser = argparse.ArgumentParser(description="Generate an interactive chart from completed JSON reports.")
    parser.add_argument("reports", type=Path, nargs="+",
                        help="completed single-node Wiki profile reports")
    parser.add_argument("--output", type=Path, help="HTML destination (default: benchmark.html beside the first report)")
    args = parser.parse_args(argv)
    sources = args.reports
    output = args.output or sources[0].parent / "benchmark.html"
    if output.suffix.lower() != ".html" or any(output.resolve() == source.resolve() for source in sources):
        parser.error("choose an HTML destination distinct from the input reports")
    try:
        reports = [read_chart_report(source) for source in sources]
        reports = [report for report in reports if report["vectors"] >= MIN_ROWS]
        if not reports:
            raise ValueError(f"charts require at least {MIN_ROWS:,} indexed vectors")
        if any(report["status"] != "complete" or not report.get("results") for report in reports):
            raise ValueError("each input must be a completed search report")
        if len({(report["vectors"], report["engine"], chart_environment(report)) for report in reports}) != len(reports):
            raise ValueError("supply only one report per engine, dataset size, and environment")
        if len({(report["k"], report["metric"]) for report in reports}) != 1:
            raise ValueError("reports must use the same distance metric and top-k")
        datasets = {(report["dataset"]["source"].get("repo"),
                     report["dataset"]["source"].get("revision")) for report in reports}
        if len(datasets) != 1:
            raise ValueError("reports must use the same dataset and revision")
        query_sets = {
            (report["test_queries"], report["dataset"]["sha256"]["queries.npy"],
             report["dataset"]["sha256"]["test_ids.npy"])
            for report in reports
        }
        if len(query_sets) != 1:
            raise ValueError("reports must use the same held-out queries")
        by_size = {}
        for report in reports:
            key = (report["dataset"], report["test_queries"])
            if by_size.setdefault(report["vectors"], key) != key:
                raise ValueError("reports at the same size must use the same dataset and query count")
        if not write_chart(output, reports, load_chart_library()):
            raise ValueError("no completed search reports for the selected engines and dataset sizes")
    except (OSError, TypeError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Interactive chart: {output}")


def search_round(engine, requests, truth, concurrency):
    started = None

    def start():
        nonlocal started
        started = time.perf_counter_ns()

    barrier = threading.Barrier(concurrency + 1, action=start)

    def worker(slot):
        try:
            with engine.client.connect() as connection:
                barrier.wait()
                durations = []
                matches = 0
                for index in range(slot, len(requests), concurrency):
                    started = time.perf_counter_ns()
                    hits = engine.search(connection, requests[index])
                    finished = time.perf_counter_ns()
                    durations.append(finished - started)
                    if len(hits) > engine.k or len(set(hits)) != len(hits):
                        raise RuntimeError(f"expected up to {engine.k} unique search results, received {hits}")
                    if truth is not None:
                        matches += len(truth[index].intersection(hits))
        except BaseException:
            barrier.abort()
            raise
        return durations, matches

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(worker, slot) for slot in range(concurrency)]
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            for future in futures:
                try:
                    future.result()
                except threading.BrokenBarrierError:
                    continue
            raise
        samples = []
        matches = 0
        for future in futures:
            durations, hits = future.result()
            samples.extend(durations)
            matches += hits
        elapsed = time.perf_counter_ns() - started
    samples.sort()
    result = {"qps": len(samples) * 1e9 / elapsed}
    for percentile in (50, 95, 99):
        index = math.ceil(len(samples) * percentile / 100) - 1
        result[f"p{percentile}_us"] = samples[index] / 1000
    if truth is not None:
        result["recall"] = matches / (engine.k * len(samples))
        if engine.k == 10:
            result["recall_at_10"] = result["recall"]
    return result


def load_qdrant_harness(path):
    source = path.resolve() / "engine/base_client/search.py"
    if not source.is_file() or file_sha256(source) != QDRANT_SEARCH_SHA256:
        raise ValueError(
            f"Expected Qdrant vector-db-benchmark revision {QDRANT_HARNESS_REVISION} at {path}"
        )
    sys.path.insert(0, str(path.resolve()))
    from engine.base_client import search

    if Path(search.__file__).resolve() != source:
        raise ValueError(f"Python loaded the Qdrant benchmark search module from {search.__file__}")
    return search


class BenchmarkSearcher:
    """Supply engine-specific requests to Qdrant's shared search loop."""

    connection_context = None

    def __init__(self, args, engine, effort, concurrency):
        self.host = args.url
        self.connection_params = {}
        self.search_params = {
            "parallel": concurrency, "top": engine.k, "effort": effort, "parent_pid": os.getpid(),
        }

    @classmethod
    def init_client(cls, host, distance, connection_params, search_params):
        if search_params["parallel"] > 1 and os.getpid() == search_params["parent_pid"]:
            return
        cls.effort = search_params["effort"]
        cls.connection_error = None
        try:
            cls.engine = JsonSearch(host, search_params["top"])
            cls.connection_context = cls.engine.client.connect()
            cls.connection = cls.connection_context.__enter__()
        except Exception as error:
            cls.connection_context = None
            # Let the pool report connection failures as query errors.
            cls.connection_error = error

    @classmethod
    def delete_client(cls):
        if cls.connection_context is not None:
            cls.connection_context.__exit__(None, None, None)
            cls.connection_context = None

    def setup_search(self):
        pass

    def get_mp_start_method(self):
        return None

    @classmethod
    def _search_one(cls, query, top):
        from engine.base_client.search import BaseSearcher

        return BaseSearcher._search_one.__func__(cls, query, top)

    @classmethod
    def search_one(cls, query, top):
        if cls.connection_error is not None:
            raise cls.connection_error
        hits = cls.engine.search(cls.connection, cls.engine.prepare(query.vector, cls.effort))
        if len(hits) > top or len(set(hits)) != len(hits):
            raise RuntimeError(f"expected up to {top} unique search results, received {hits}")
        return [(point_id, 0.0) for point_id in hits]


def qdrant_framework_round(harness, args, engine, effort, concurrency, vectors, truth):
    searcher = BenchmarkSearcher(args, engine, effort, concurrency)
    queries = (
        harness.Query(vector=vector, sparse_vector=None, meta_conditions=None, expected_result=list(ids))
        for vector, ids in zip(vectors, truth, strict=True)
    )
    try:
        result = harness.BaseSearcher.search_all(searcher, "cosine", queries)
    finally:
        searcher.delete_client()
    return {
        "recall": float(result["mean_precisions"]),
        "qps": float(result["rps"]),
        "p50_us": float(np.percentile(result["latencies"], 50)) * 1e6,
        "p95_us": float(result["p95_time"]) * 1e6,
        "p99_us": float(result["p99_time"]) * 1e6,
    }


def dataset(args):
    def load(filename):
        return np.load(args.dataset / filename, allow_pickle=False, mmap_mode="r")

    manifest = cohere_manifest(args.dataset)
    rows = load("base.npy")
    vectors = load("queries.npy")
    truth = load("truth.npy")
    warmup_ids = load("warmup_ids.npy")
    dev_ids = load("dev_ids.npy")
    test_ids = load("test_ids.npy")
    count, dimension = manifest["rows"], COHERE_DIMENSION
    metric, k = "cosine", DEFAULT_K
    if rows.shape != (count, dimension) or rows.dtype != np.float32:
        raise ValueError("base.npy does not match the FP32 Cohere Wikipedia sample")
    if vectors.shape != (COHERE_QUERIES, dimension) or vectors.dtype != np.float32:
        raise ValueError("queries.npy does not match the FP32 Cohere Wikipedia query set")
    query_count = len(vectors)
    if (truth.shape != (query_count, k) or truth.dtype.kind not in "iu"
            or truth.min() < 0 or truth.max() >= count):
        raise ValueError(f"expected exact top-{k} labels as zero-based row IDs")
    splits = (warmup_ids, dev_ids, test_ids)
    for ids in splits:
        if (ids.ndim != 1 or len(ids) == 0 or ids.dtype.kind not in "iu"
                or ids.min() < 0 or ids.max() >= query_count):
            raise ValueError("query split must contain valid integer query row IDs")
    if len(np.unique(np.concatenate(splits))) != sum(map(len, splits)):
        raise ValueError("query splits must be disjoint and contain unique IDs")

    metadata = {
        "tier": manifest.get("tier", args.dataset.name),
        "base_dtype": rows.dtype.name,
        "dimensions": dimension, "metric": metric, "k": k,
    }
    for key, actual in (
        ("rows", count), ("base_dtype", rows.dtype.name), ("dimensions", dimension),
        ("query_count", query_count),
        ("warmup_count", len(warmup_ids)), ("development_count", len(dev_ids)),
        ("test_count", len(test_ids)),
    ):
        if manifest.get(key, actual) != actual:
            raise ValueError(f"prepared dataset does not match manifest field {key}")
    for key, digest in manifest["sha256"].items():
        if file_sha256(args.dataset / key) != digest:
            raise ValueError(f"{key} does not match the prepared Cohere Wikipedia sample checksum")
    metadata.update(source=manifest["source"], sha256=manifest["sha256"])
    dev_ids = dev_ids[:args.dev_limit]
    test_ids = test_ids[:args.test_limit]
    return (
        metadata, rows, vectors[warmup_ids], vectors[dev_ids], vectors[test_ids],
        [set(row.tolist()) for row in truth[dev_ids]],
        [set(row.tolist()) for row in truth[test_ids]],
    )


COHERE_REPO = "CohereLabs/wikipedia-2023-11-embed-multilingual-v3"
COHERE_REVISION = "ade45fb52bd549f5e8c065636fe4160a43c2af36"
COHERE_DIMENSION = 1024
COHERE_ENGLISH_SHARDS = 415
COHERE_FIRST_SHARD_SHA256 = "2c6abfffa7dd336113251b3e6f3fe4ee16688ead7c67b99593cbadc5589e28b3"
COHERE_SEED = 317
DATA_DIRECTORY = Path(os.environ.get("GLEEFUL_BENCH_DIR", Path.home() / ".cache" / "gleefulsearch" / "wiki")).expanduser()
DEFAULT_ROWS = MIN_ROWS
COHERE_FILES = (
    "base.npy", "queries.npy", "truth.npy", "warmup_ids.npy", "dev_ids.npy", "test_ids.npy", "passages.txt",
)


def file_sha256(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def normalize_vectors(vectors):
    vectors = np.asarray(vectors, dtype="<f4")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Cosine benchmark vectors must be finite and nonzero")
    return vectors / norms


def exact_cosine_neighbors(base, queries, k, *, query_batch=128, base_batch=32_768):
    """Score all unit-vector pairs with bounded scratch space and break ties by row ID."""
    best_scores = np.full((len(queries), k), -np.inf, dtype=np.float32)
    best_ids = np.full((len(queries), k), np.iinfo(np.int32).max, dtype="<i4")
    for offset in range(0, len(base), base_batch):
        vectors = base[offset:offset + base_batch]
        for start in range(0, len(queries), query_batch):
            window = slice(start, start + query_batch)
            scores = queries[window] @ vectors.T
            keep = min(k, scores.shape[1])
            positions = np.argpartition(scores, scores.shape[1] - keep, axis=1)[:, -keep:].copy()
            selected_scores = np.take_along_axis(scores, positions, axis=1)
            cutoff = selected_scores.min(axis=1, keepdims=True)
            tied = (scores == cutoff).sum(axis=1) > (selected_scores == cutoff).sum(axis=1)
            for row in np.flatnonzero(tied):
                above = np.flatnonzero(scores[row] > cutoff[row, 0])
                tied_ids = np.flatnonzero(scores[row] == cutoff[row, 0])
                positions[row] = np.concatenate((above, tied_ids[:keep - len(above)]))
                selected_scores[row] = scores[row, positions[row]]
            candidates = np.concatenate((best_scores[window], selected_scores), axis=1)
            ids = np.concatenate((best_ids[window], positions.astype(np.int32) + offset), axis=1)
            order = np.lexsort((ids, -candidates), axis=1)[:, :k]
            best_scores[window] = np.take_along_axis(candidates, order, axis=1)
            best_ids[window] = np.take_along_axis(ids, order, axis=1)
        done = offset + len(vectors)
        if done == len(base) or done // 100_000 != offset // 100_000:
            print(f"Scored {done:,}/{len(base):,} vectors against the exact query set", file=sys.stderr, flush=True)
    return best_ids


def cohere_shards(source):
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as parquet
    except ModuleNotFoundError as error:
        raise ValueError("Install pyarrow and huggingface_hub to prepare Cohere Wikipedia") from error

    cached = Path("/workspace-global/datasets/cohere-wikipedia-2023-11-en") / COHERE_REVISION
    for number in range(COHERE_ENGLISH_SHARDS):
        name = f"{number:04d}.parquet"
        relative = f"en/{name}"
        path = (source or cached) / name
        if source is None and not path.is_file():
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(COHERE_REPO, filename=relative,
                                        revision=COHERE_REVISION, repo_type="dataset"))
        digest = file_sha256(path)
        if number == 0 and digest != COHERE_FIRST_SHARD_SHA256:
            raise ValueError("The first English shard does not match the pinned Cohere Wikipedia revision")
        table = parquet.read_table(path, columns=["_id", "emb"])
        embedding = table["emb"].combine_chunks()
        if (not pa.types.is_floating(embedding.type.value_type) or embedding.null_count
                or not np.all(pc.list_value_length(embedding).to_numpy() == COHERE_DIMENSION)):
            raise ValueError(f"Expected {COHERE_DIMENSION}-dimensional float vectors in {relative}")
        flat = embedding.flatten()
        if flat.null_count:
            raise ValueError(f"Unexpected null embedding values in {relative}")
        vectors = flat.to_numpy(zero_copy_only=False).reshape(-1, COHERE_DIMENSION)
        order = np.random.default_rng(COHERE_SEED + number).permutation(len(table))
        yield table["_id"], vectors, order, {"path": relative, "sha256": digest}


def write_cohere(rows, source, output):
    base = np.lib.format.open_memmap(output / "base.npy", mode="w+", dtype="<f4",
                                     shape=(rows, COHERE_DIMENSION))
    queries = np.empty((COHERE_QUERIES, COHERE_DIMENSION), dtype="<f4")
    limit = rows + len(queries)
    filled = 0
    shards = []
    with (output / "passages.txt").open("w", encoding="utf-8") as passages:
        for ids, vectors, order, provenance in cohere_shards(source):
            shards.append(provenance)
            order = order[:limit - filled]
            identifiers = ids.take(order).to_pylist()
            if len(set(identifiers)) != len(identifiers) or not all(identifiers):
                raise ValueError(f"Expected unique passage IDs in {provenance['path']}")
            passages.writelines(identifier + "\n" for identifier in identifiers)
            query_count = min(len(order), max(0, len(queries) - filled))
            queries[filled:filled + query_count] = vectors[order[:query_count]]
            base_start = max(0, filled - len(queries))
            base_count = len(order) - query_count
            base[base_start:base_start + base_count] = vectors[order[query_count:]]
            filled += len(order)
            if filled == limit:
                break
            if rows >= 1_000_000:
                print(f"Prepared {filled:,}/{limit:,} Wikipedia passages", file=sys.stderr, flush=True)
    if filled != limit:
        raise ValueError(f"Need {limit:,} English Wikipedia passages; found {filled:,}")

    for start in range(0, len(base), 4096):
        base[start:start + 4096] = normalize_vectors(base[start:start + 4096])
    base.flush()
    queries = normalize_vectors(queries)
    truth = exact_cosine_neighbors(base, queries, DEFAULT_K)
    order = np.arange(len(queries), dtype="<i8")
    splits = {"warmup": order[:128], "dev": order[128:640], "test": order[640:]}
    arrays = {"queries": queries, "truth": truth}
    arrays.update({f"{split}_ids": values for split, values in splits.items()})
    for filename, values in arrays.items():
        np.save(output / f"{filename}.npy", values, allow_pickle=False)
    manifest = {
        "tier": f"cohere-wikipedia-{rows}", "rows": rows, "dimensions": COHERE_DIMENSION,
        "base_dtype": "float32", "metric": "cosine", "unit_normalized": True,
        "k": DEFAULT_K, "query_count": len(queries), "query_split_seed": COHERE_SEED,
        "warmup_count": len(splits["warmup"]), "development_count": len(splits["dev"]),
        "test_count": len(splits["test"]),
        "source": {"repo": COHERE_REPO, "revision": COHERE_REVISION, "subset": "en", "query_source": "Held-out passage embeddings",
                   "shards": shards, "ground_truth": "Exhaustive FP32 cosine search"},
        "sha256": {filename: file_sha256(output / filename) for filename in COHERE_FILES},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def cohere_manifest(path):
    manifest = json.loads((path / "manifest.json").read_text())
    source = manifest.get("source", {})
    rows = manifest.get("rows")
    if (source.get("repo") != COHERE_REPO or source.get("revision") != COHERE_REVISION
            or source.get("subset") != "en"
            or type(rows) is not int or not MIN_ROWS <= rows <= COHERE_MAX_ROWS
            or manifest.get("tier") != f"cohere-wikipedia-{rows}" or manifest.get("metric") != "cosine"
            or manifest.get("unit_normalized") is not True or manifest.get("dimensions") != COHERE_DIMENSION
            or manifest.get("k") != DEFAULT_K or manifest.get("query_count") != COHERE_QUERIES
            or set(manifest.get("sha256", {})) != set(COHERE_FILES)):
        raise ValueError(f"Expected a prepared English Wikipedia passage embeddings sample: {path}")
    return manifest


def prepare_cohere(argv):
    parser = argparse.ArgumentParser(description="Prepare a shared sample from pinned Cohere English Wikipedia passage embeddings.")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS,
                        help=f"indexed passages (default: {DEFAULT_ROWS:,}, maximum: {COHERE_MAX_ROWS:,})")
    parser.add_argument("--output", type=Path, help="destination (default: cohere-wikipedia-<rows> under the benchmark cache)")
    parser.add_argument("--source", type=Path, help="local directory containing pinned English 0000.parquet, 0001.parquet, and later shards")
    args = parser.parse_args(argv)
    if not MIN_ROWS <= args.rows <= COHERE_MAX_ROWS:
        parser.error(f"--rows must be between {MIN_ROWS:,} and {COHERE_MAX_ROWS:,}")
    output = (args.output or DATA_DIRECTORY / f"cohere-wikipedia-{args.rows}").resolve()
    try:
        if output.is_relative_to(Path("/workspace-global")):
            raise ValueError("Write prepared data to local scratch outside the shared cache")
        if output.exists():
            if cohere_manifest(output)["rows"] != args.rows:
                raise ValueError(f"{output} contains a different Cohere Wikipedia sample size")
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".prepare-cohere-wikipedia-", dir=output.parent) as scratch:
                work = Path(scratch) / "prepared"
                work.mkdir()
                write_cohere(args.rows, args.source, work)
                work.rename(output)
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.error(str(error))
    print(output)


def selected_calibration(calibration, target):
    return next((row for row in calibration if row["recall"] >= target),
                max(calibration, key=lambda row: row["recall"]))


def measure(args, engine, data, efforts, build, host, device, search_device, path):
    metadata, rows, warmup, dev, test, dev_truth, test_truth = data
    harness = load_qdrant_harness(args.qdrant_harness)
    storage = [path] if path.is_dir() else []
    output = {
        **build, "engine": args.engine, "collection": args.collection, "dataset": metadata,
        "vectors": len(rows), "k": metadata["k"], "metric": metadata["metric"],
        "warmup_queries": len(warmup), "dev_queries": len(dev), "test_queries": len(test),
        "target_recall": args.target, "target_recall_at_10": args.target, "vector_precision": "fp32",
        "index_build_device": "cpu", "search_device": search_device, "effort_name": build["build_config"]["effort_name"],
        "execution_devices": f"CPU build / {search_device.upper()} search",
        "benchmark_environment": ("Runpod " if host else "Local ") + device.upper(),
        "runpod": host, "cache_state": "per-effort warmup", "index_bytes": path.stat().st_size if path.is_file() else None,
        "query_vector_encoding": "json-number-array", "client_protocol": "HTTP/1.1 loopback",
        "timer": "client JSON encoding, loopback request, vector lookup and response decoding",
        "search_harness": {"project": "qdrant/vector-db-benchmark", "revision": QDRANT_HARNESS_REVISION},
    }
    output.update(recorded_build_times(build, host=host))
    output["candidate_efforts"] = sorted(set(efforts))
    calibration = []
    for effort in output["candidate_efforts"]:
        search_round(engine, [engine.prepare(vector, effort) for vector in warmup], None, 1)
        result = search_round(engine, [engine.prepare(vector, effort) for vector in dev], dev_truth, 1)
        calibration.append({"effort": effort, **result})
        print(f"effort={effort} development recall={result['recall']:.4%}", file=sys.stderr)
        if result["recall"] >= SWEEP_RECALL_STOP:
            break

    selected = selected_calibration(calibration, args.target)
    output.update(
        selected_effort=selected["effort"], calibration=calibration,
        dev_target_met=selected["recall"] >= args.target,
    )
    write_result(args.output, {**output, "status": "calibration_complete"})
    runs = []
    for row in calibration:
        effort = row["effort"]
        warmup_requests = [engine.prepare(vector, effort) for vector in warmup]
        for concurrency in args.concurrency:
            search_round(engine, warmup_requests, None, concurrency)
            rounds = []
            memory = ServerMemory(args.server_pid)
            with memory.track():
                for run in range(args.repeats):
                    result = qdrant_framework_round(
                        harness, args, engine, effort, concurrency, test, test_truth
                    )
                    rounds.append(result)
                    print(f"effort={effort} clients={concurrency} run={run + 1} {result}",
                          file=sys.stderr, flush=True)
            median = {key: statistics.median(r[key] for r in rounds) for key in rounds[0]}
            summary = {"effort": effort, "concurrency": concurrency, "rounds": rounds, "median": median}
            if args.server_pid:
                summary["server_memory"] = memory.summary()
            runs.append(summary)
            write_result(args.output, {
                **output, "status": "query_measurements_in_progress", "results": runs,
            })
    if storage:
        output["storage"] = storage_usage(storage)
    return {**output, "results": runs}


def new_run_directory(output, default_parent):
    if (output or default_parent).resolve().is_relative_to("/workspace-global"):
        raise ValueError("Choose local scratch for benchmark results")
    if output is not None:
        output = output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        return output
    default_parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="run-", dir=default_parent))


@contextmanager
def benchmark_service(command, log_path, port, health):
    """Own the process and wait for its loopback endpoint before taking measurements."""
    # Fail before launch if a stale service already owns this endpoint.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
    with log_path.open("w") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 600
            while proc.poll() is None and time.monotonic() < deadline:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                try:
                    conn.request("GET", health)
                    if conn.getresponse().status == 200 and proc.poll() is None:
                        break
                except (OSError, http.client.HTTPException):
                    pass
                finally:
                    conn.close()
                time.sleep(0.2)
            else:
                raise RuntimeError(f"Service failed to become ready on port {port}. See {log_path}")
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def compare(argv):
    parser = argparse.ArgumentParser(description="Compare Gleeful and Faiss on the pinned Cohere Wikipedia sample.")
    parser.add_argument("dataset", nargs="?", type=Path, help="an already prepared Wiki tier")
    parser.add_argument("--sizes", nargs="+", type=int, choices=RUNPOD_SIZES)
    parser.add_argument("--source", type=Path, help="local pinned English Parquet shards")
    parser.add_argument("--engines", nargs="+", choices=STYLES)
    parser.add_argument("--runpod", choices=("cpu", "gpu"))
    parser.add_argument("--device", choices=("cpu", "gpu"), help="search device for GPU-capable profiles")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--target", type=float, default=0.95)
    parser.add_argument("--build-threads", type=int, default=8)
    parser.add_argument("--qdrant-harness", type=Path, default=DATA_DIRECTORY / "vector-db-benchmark")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.build_threads < 1 or not 0 < args.target <= 1:
        parser.error("repeats and build threads must be positive and the recall target in (0, 1]")
    if args.dataset and (args.sizes or args.source):
        parser.error("use a prepared dataset or select matrix tiers")
    if args.runpod and args.device and args.device != args.runpod:
        parser.error("device must match the requested pod mode")
    sizes = [cohere_manifest(args.dataset)["rows"]] if args.dataset else (args.sizes or RUNPOD_SIZES)
    if len(set(sizes)) != len(sizes) or (args.engines and len(set(args.engines)) != len(args.engines)):
        parser.error("select each tier and profile once")
    profiles = benchmark_profiles(sizes, args.engines)
    host = runpod_host(args.runpod) if args.runpod else {}
    device = args.device or args.runpod or "cpu"
    load_qdrant_harness(args.qdrant_harness)
    figures = load_chart_library()
    output = new_run_directory(args.output, DATA_DIRECTORY / "results")
    print(f"Wiki matrix results: {output}", flush=True)
    write_result(output / "command.json", {"argv": sys.argv, "cwd": os.getcwd(), "hostname": socket.gethostname(),
                 "python": sys.version, "sizes": sizes, "engines": args.engines, "device": device,
                 "engines_by_size": profiles, "runpod": host, "target": args.target, "repeats": args.repeats})
    reports = []
    for count in sizes:
        tier = f"cohere-wikipedia-{count}"
        folder = args.dataset or DATA_DIRECTORY / tier
        if not args.dataset:
            prepare_cohere(["--rows", str(count), "--output", str(folder),
                            *(["--source", str(args.source)] if args.source else [])])
        args_for_data = argparse.Namespace(dataset=folder, dev_limit=None, test_limit=None)
        data = dataset(args_for_data)
        dest = output / tier
        dest.mkdir()
        for name in profiles[count]:
            search_device = device if name in ("faiss-flat", "faiss-ivf") else "cpu"
            config = dest / f"{name}-build.json"
            index_path = dest / (name + "-index")
            worker = Path(__file__).with_name("faiss_worker.py")
            common = [name, str(folder), str(index_path), str(config)]
            subprocess.run([sys.executable, str(worker), "build", *common, "--build-threads", str(args.build_threads)], check=True)
            build = json.loads(config.read_text())
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            command = [sys.executable, str(worker), "serve", *common, "--port", str(port), "--device", search_device]
            with benchmark_service(command, dest / f"{name}.log", port, "/search-info") as process:
                params = argparse.Namespace(engine=name, url=f"http://127.0.0.1:{port}", collection=tier,
                    concurrency=[100], repeats=args.repeats, target=args.target, output=dest/f"{name}.json",
                    server_pid=process.pid if sys.platform.startswith("linux") else None,
                    qdrant_harness=args.qdrant_harness)
                engine = JsonSearch(params.url, DEFAULT_K)
                if name == "gleeful":
                    with engine.client.connect() as connection:
                        leaf_count = engine.client.json(connection, "GET", "/search-info")["leaf_count"]
                    scale = min(1.0, leaf_count / GLEEFUL_SWEEP_REFERENCE_LEAVES)
                    grid = TIER_SEARCH_SWEEPS.get(count, {}).get("gleeful", SEARCH_SWEEPS["gleeful"])
                    efforts = [math.ceil(p * scale) for p in grid if math.ceil(p * scale) < leaf_count] or [1]
                else:
                    efforts = build["build_config"]["efforts"]
                report = measure(params, engine, data, efforts, build, host, device, search_device, index_path)
            write_result(params.output, {**report, "status": "complete"})
            reports.append(report)
    expected = {(size, engine) for size, names in profiles.items() for engine in names}
    if {(r["vectors"], r["engine"]) for r in reports} != expected:
        raise RuntimeError("incomplete Wiki matrix")
    write_chart(output / "benchmark.html", reports, figures)
    selected = [{**r, "chart_scope": "Development-selected settings", "results": [row for row in r["results"] if row["effort"] == r["selected_effort"]]} for r in reports]
    write_chart(output / "benchmark-selected.html", selected, figures)


if __name__ == "__main__":
    if sys.argv[1:2] == ["prepare"]:
        prepare_cohere(sys.argv[2:])
    elif sys.argv[1:2] == ["chart"]:
        chart_from_reports(sys.argv[2:])
    else:
        compare(sys.argv[1:])
