# Wikipedia search benchmark

Gleeful Search **0.0.1** and Faiss searched [Cohere English Wikipedia](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3/) on an **AMD EPYC 9575F 64-Core Processor** with 16 vCPUs and a 32 GB RAM limit. The chart shows 93 search settings across four dataset sizes. Each setting was timed over three rounds of 4,096 held-out queries at 100 concurrent clients.

[Open the chart in its own page](assets/wiki-benchmark.html)

<iframe src="../assets/wiki-benchmark.html" title="Interactive Wikipedia benchmark with dataset size and recall controls" loading="lazy" style="width: 100%; height: 64rem; border: 0"></iframe>
