# LLM Inference Server Survey: Spec-Sheet Comparison Across Four, Benchmarked on Ollama

Comparative evaluation of vLLM, Text Generation Inference (TGI), Ollama and SGLang, covering inference architecture, model compatibility, batching strategies, KV-cache management, quantization and GPU performance.

The evaluation combines official documentation, published NVIDIA L4 and A100 benchmarks, and two firsthand Ollama experiments on an NVIDIA Tesla T4 GPU (9 and 11 December 2026).

vLLM, TGI and SGLang are evaluated through official documentation and published benchmarks. Only Ollama is benchmarked firsthand.

SGLang remains research-only due to the hardware and backend validation requirements of the available Tesla T4 GPU (15,360 MiB VRAM, compute capability 7.5). The [official SGLang installation guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/get-started/install.mdx) documents potential FlashInfer-related issues on SM75 devices and recommends alternative backends when necessary. These configurations were not independently tested, so firsthand benchmarking was limited to Ollama.

**Primary deliverable:** [Technical Report](REPORT.md).

## Inference Server Comparison

| Feature | vLLM | TGI | Ollama | SGLang |
|---|---|---|---|---|
| Architecture | API, scheduler, GPU workers | Router, launcher, model shards | API, model scheduler, runner | API, tokenizer, scheduler, execution |
| Model families | Llama, Qwen, Mistral, Gemma | Llama, Qwen 2, Mistral, Gemma | Llama, Qwen, Gemma | Llama, Qwen, DeepSeek |
| Batching | Continuous batching | Continuous batching | Configurable parallelism | Continuous batching |
| KV-cache management | PagedAttention, prefix caching | Paged attention on supported paths | Runner-managed KV cache | Paged KV, RadixAttention |
| Quantization examples | AWQ, GPTQ, FP8 | AWQ, GPTQ, FP8, bitsandbytes | GGUF Q4/Q8 | AWQ, GPTQ, FP8 |
| Operational fit | Shared GPU serving | Existing HF deployments | Local and small-scale inference | High-throughput and prefix-heavy workloads |

Capabilities depend on model architecture, hardware, runtime version and configuration. TGI is currently in maintenance mode.

## Benchmark Architecture

```mermaid
flowchart TD
    subgraph COLAB["Google Colab - GPU Environment"]
        A["Python Benchmark Client<br/>Concurrency 1 and 4"]
        B["Ollama REST API<br/>127.0.0.1:11434"]
        C["Model Scheduler<br/>Parallelism: 4"]
        D["llama.cpp Inference Runner"]
        E["NVIDIA Tesla T4<br/>CUDA Backend"]
        F["Llama 3.2 1B Instruct<br/>Q8_0"]
        G["nvidia-smi<br/>GPU Monitoring"]

        A --> B --> C --> D --> E
        F --> D
        E -.-> G
    end

    A --> H["Request Metrics"]
    G --> I["GPU Monitoring Samples"]
    H --> J["Recorded Benchmark Evidence"]
    I --> J

    subgraph WSL["WSL - Offline Validation"]
        K["Results Validator"]
        L["Metric Calculation Tests"]
        M["Technical Report"]

        K --> M
        L --> M
    end

    J --> K

    style COLAB fill:#e8f1fc,stroke:#2563eb,color:#111827
    style WSL fill:#e8f5e9,stroke:#15803d,color:#111827
    style E fill:#dcfce7,stroke:#15803d,color:#111827
    style J fill:#fef3c7,stroke:#d97706,color:#111827
```

The diagram represents the executed Ollama benchmark architecture, including GPU inference, resource monitoring, evidence collection and offline validation.

## Benchmark Configuration

| Component | Configuration |
|---|---|
| Environment | Google Colab |
| GPU | NVIDIA Tesla T4 |
| GPU memory | 15,360 MiB |
| NVIDIA driver | 580.82.07 |
| Inference server | Ollama 0.40.21 |
| Model | Llama 3.2 1B Instruct |
| Quantization | Q8_0 |
| Backend | CUDA / llama.cpp |
| Configured context | 1,024 tokens |
| Maximum output | 96 tokens |
| Temperature / seed | 0 / 42 |
| Client concurrency | 1 and 4 |
| Repetitions | 3 per configuration |
| Measured requests | 120 original; 360 prompt-length extension |

## Version Pinning and Model Identity

### Firsthand Benchmark Environment

| Component | Recorded Configuration |
|---|---|
| Ollama | 0.40.21 |
| Python | 3.13.18 |
| Model repository | `registry.ollama.ai/library/llama3.2` |
| Model tag | `1b-instruct-q8_0` |
| Model SHA-256 | `baf6a787fdffd633537aa2eb51cfd54cb93ff08e28040095462bb63daf552878` |
| Model format / quantization | GGUF / Q8_0 |
| GPU | NVIDIA Tesla T4, SM75 |
| NVIDIA driver | 580.82.07 |
| CUDA driver compatibility | 13.0 |
| Ollama CUDA backend | `cuda_v13` (original run) |
| CUDA toolkit (`nvcc`) | 13.0, V13.0.88 (11 December run) |

The SHA-256 identifies the tested Ollama artifact, not an upstream Git commit. Both experiments recorded the same model digest, Ollama version, GPU class and driver. The exact CUDA toolkit version was not recorded in the original experiment; `nvcc` V13.0.88 was recorded in the prompt-length extension.

### Published Benchmark Versions

| Source | GPU | Server Versions | Driver | CUDA |
|---|---|---|---|---|
| Inference Bench [5][5] | L4 24 GB | vLLM 0.8.5; SGLang 0.4.6 | Not reported | 12.4.1 |
| Red Hat [6][6] | A100 40 GB | vLLM 0.9.1; Ollama 0.9.2 | 550.144.03 | 12.4 |
| Comparative preprint [7][7] | A100 80 GB | vLLM 0.6.1; TGI 2.3.0 | Not reported | 12.1 |

These versions identify the cited experiments.
Only Ollama 0.40.21 was executed firsthand.
External model revision SHAs are not independently verified.

## Published GPU Benchmarks

| GPU | Comparison | Published Results |
|---|---|---|
| NVIDIA L4 | vLLM vs SGLang | 831 vs 914 tokens/s |
| NVIDIA L4 | vLLM vs SGLang | P50 TTFT: 582 vs 314 ms |
| NVIDIA A100 40 GB | vLLM vs Ollama | Peak output throughput: 793 vs 41 tokens/s |
| NVIDIA A100 80 GB | vLLM vs TGI | P95 end-to-end latency: 9.34 vs 14.28 s |

Sources: [Inference Bench][5], [Red Hat Developer][6] and [Comparative Research Preprint][7].

The studies use different models, runtime versions and workload configurations. Their results do not establish a universal performance ranking.

## Firsthand GPU Benchmark Results

### Original concurrency experiment

Executed on 9 December 2026 using Ollama and Llama 3.2 1B Instruct on NVIDIA Tesla T4.

| Metric | Concurrency 1 | Concurrency 4 |
|---|---:|---:|
| Successful requests | 60/60 | 60/60 |
| Failed requests | 0 | 0 |
| Aggregate throughput (tokens/s) | 135.87 | 346.74 |
| Requests/s | 1.42 | 3.61 |
| P50 first-text latency (ms) | 17.15 | 30.71 |
| P95 first-text latency (ms) | 28.36 | 46.67 |
| P50 end-to-end latency (ms) | 703.74 | 1,095.01 |
| P95 end-to-end latency (ms) | 735.18 | 1,166.61 |
| P50 decode throughput (tokens/s) | 140.02 | 90.45 |
| Prompt-cache reuse | 81.41% | 97.78% |

All 120 measured requests completed successfully, generating 11,520 output tokens.

Concurrency four achieved 2.55× the aggregate throughput of concurrency one, with increased request latency and greater prompt-cache reuse.

### Original GPU Resource Utilization

| Metric | Observed Result |
|---|---:|
| GPU monitoring samples | 360 |
| Mean sampled GPU utilization | 81.87% |
| Maximum sampled GPU utilization | 94% |
| Maximum sampled VRAM | 1,569 MiB |
| Model placement | 100% GPU |
| Model layers offloaded | 17/17 |

Monitoring statistics include warm-up and idle intervals.

## Prompt-Length Benchmark Extension

Executed on 11 December 2026 with `run_benchmark_suite.py` using the same model artifact, server version and GPU class. Three calibrated synthetic prompt buckets produced 45, 277 and 599 server-reported input tokens per measured request. Each bucket was tested at concurrency one and four, with 20 requests per repetition and three repetitions per configuration. Four warm-up requests per repetition were excluded from measured totals; prompt preflight and initial model loading were also excluded. All 360 measured requests succeeded and generated 34,560 output tokens (96 each).

| Prompt bucket | Input tokens | Concurrency | Output tok/s | First-text P50 / P95 (ms) | End-to-end P50 / P95 (ms) | Cached prompt tokens |
|---|---:|---:|---:|---:|---:|---:|
| Short | 45 | 1 | 132.55 | 22.16 / 30.39 | 718.00 / 752.95 | 81.41% |
| Short | 45 | 4 | 313.34 | 48.85 / 81.77 | 1208.67 / 1303.71 | 97.78% |
| Medium | 277 | 1 | 115.39 | 31.17 / 73.57 | 830.52 / 863.69 | 71.12% |
| Medium | 277 | 4 | 263.66 | 63.38 / 93.94 | 1430.65 / 1515.87 | 99.64% |
| Long | 599 | 1 | 118.01 | 36.67 / 120.40 | 802.39 / 886.90 | 81.64% |
| Long | 599 | 4 | 281.39 | 76.56 / 121.49 | 1349.07 / 1425.11 | 99.83% |

Each row pools 60 measured requests. Across the three prompt lengths, concurrency four increased aggregate output throughput and request latency. First-text P95 increased with prompt length at both concurrency levels; throughput and end-to-end latency were not monotonic. Cache reuse varied from 71.12% to 99.83%, so the measurements do not isolate the effects of input length or concurrency. The three fixed input lengths characterize this warm synthetic workload, not arbitrary prompt distributions or long-context capacity.

The extension recorded 1,200 GPU samples (mean utilization 83.80%, maximum 94%, maximum sampled VRAM 1,625 MiB). Sampling includes warm-up and idle intervals. The offline validator passed all 18 repetitions and 360 measured requests, including prompt counts, GPU placement, and summary consistency. See [summary](results/tesla-t4-prompt-lengths/suite-summary.json), [environment](results/tesla-t4-prompt-lengths/environment.json) and [raw evidence](results/tesla-t4-prompt-lengths/).

## Reproduce the Prompt-Length Benchmark

On a Linux runtime with an NVIDIA Tesla T4 GPU and Python 3, NVIDIA drivers (`nvidia-smi`) and Ollama 0.40.21 installed, run from the repository root. Port 11434 must be free and the output directory must not already exist. The runner starts its own server, pulls the pinned model tag, checks its artifact digest, checks the prompt lengths, executes warm-up and measured requests, records GPU placement and samples, and validates the results.

```bash
python3 run_benchmark_suite.py --out results/tesla-t4-prompt-lengths-rerun
```

The executed environment was Google Colab with a Tesla T4. A separate output directory preserves the committed evidence. Model availability, matching artifact digest and compatible GPU runtime are required; exact timings may vary.

## Experimental Evidence

### 1. GPU Inference and CUDA Validation

Original 9 December Google Colab runtime output showing NVIDIA Tesla T4 detection, CUDA-backed execution and 100% GPU model placement. Runtime logs confirm that all 17 model layers were offloaded to the GPU, with GPU memory allocated to the llama.cpp inference process.

![GPU Inference and CUDA Validation](evidence/01-gpu-inference-validation.png)

### 2. GPU Throughput and Latency Benchmark

Performance metrics recalculated from recorded inference requests across concurrency levels one and four. The results demonstrate the observed throughput–latency trade-off, request success rates, prompt-cache reuse and sampled GPU utilization.

![GPU Performance Benchmark](evidence/02-gpu-performance-benchmark.png)

### 3. Automated Testing and Offline Evidence Validation

Four metric-calculation unit tests, Python syntax validation and offline verification of six benchmark repetitions. The validator checks 120 measured requests, 24 recorded warm-up requests, 13 GPU placement snapshots and 360 GPU monitoring samples.

![Benchmark Evidence Validation](evidence/03-benchmark-evidence-validation.png)

The 11 December extension is documented separately in `results/tesla-t4-prompt-lengths/`, including the preflight, raw requests, warm-ups, placement snapshots, per-run summaries, GPU samples and pooled summary. The original screenshots above relate only to the 9 December experiment. The transferred extension archive was verified by SHA-256 before extraction in WSL and all 18 repetitions passed offline validation.

## Repository Structure

```text
.
├── README.md
├── REPORT.md
├── benchmark.py
├── test_benchmark.py
├── validate_results.py
├── run_benchmark_suite.py
├── evidence/
├── results/
│   ├── tesla-t4/
│   └── tesla-t4-prompt-lengths/
└── .gitignore
```

## Offline Validation

```bash
python3 -m unittest -v test_benchmark.py
python3 -m py_compile benchmark.py test_benchmark.py validate_results.py run_benchmark_suite.py
python3 validate_results.py results/tesla-t4
python3 run_benchmark_suite.py --out results/tesla-t4-prompt-lengths --validate-only
```

Offline validation requires Python and does not require GPU access.

## Scope and Limitations

- Only Ollama was benchmarked firsthand.
- vLLM, TGI and SGLang were evaluated using documentation and published benchmarks.
- Results are specific to the tested GPU, model, quantization and workload.
- Fixed execution order and different prompt-cache reuse rates confound isolated comparisons of concurrency and prompt length.
- Three synthetic input lengths (45, 277 and 599 tokens) were tested at a configured 1,024-token context; neither cold-cache performance nor maximum-context capacity was measured.
- First-text latency is a client-observed proxy for time to first token.
- Offline validation verifies arithmetic and evidence consistency, not independent hardware provenance.
- The observed success rate does not establish production-grade reliability.

## References

1. [vLLM Documentation][1]
2. [Hugging Face TGI Documentation][2]
3. [Ollama Documentation][3]
4. [SGLang Documentation][4]
5. [Inference Bench][5]
6. [Red Hat - Ollama vs vLLM Performance Benchmarking][6]
7. [Comparative LLM Inference Performance Research][7]

[1]: https://docs.vllm.ai/en/latest/
[2]: https://huggingface.co/docs/text-generation-inference/en/index
[3]: https://docs.ollama.com/
[4]: https://docs.sglang.io/
[5]: https://github.com/ree2raz/inference-bench
[6]: https://developers.redhat.com/articles/2025/08/08/ollama-vs-vllm-deep-dive-performance-benchmarking
[7]: https://arxiv.org/html/2511.17593v1

## Technical Report and Results
- [Complete Technical Report](REPORT.md)
- [Benchmark Implementation](benchmark.py)
- [Offline Results Validator](validate_results.py)
- [Original Tesla T4 benchmark evidence](results/tesla-t4/)
- [Prompt-length benchmark runner](run_benchmark_suite.py)
- [Prompt-length benchmark evidence](results/tesla-t4-prompt-lengths/)

## Decision-Ready Workload Recommendation Matrix

Targets are illustrative aggregate output tokens per second, not service guarantees or measured requirements. Choose the candidate matching the stated workload and hardware, then validate real prompts, latency and sustained load. The T4 rows use firsthand 11 December results; other rows use published results, not local execution. A target of 300 tok/s was met only by the short-prompt configuration among the extension's three concurrency-four cases.

| Workload | Target (tok/s) | GPU | Model / Configuration | Recommended Server | Supporting Evidence |
|---|---:|---|---|---|---|
| Local interactive inference | 100 | Tesla T4 | Llama 3.2 1B Q8_0, 45 input tokens, concurrency 1 | Ollama | 132.55 tok/s; P95 end-to-end 752.95 ms (measured) |
| Small concurrent short-prompt service | 300 | Tesla T4 | Llama 3.2 1B Q8_0, 45 input tokens, concurrency 4 | Ollama | 313.34 tok/s; P95 end-to-end 1,303.71 ms (measured) |
| Small concurrent service with longer tested prompts | 250 | Tesla T4 | Llama 3.2 1B Q8_0, 277 or 599 input tokens, concurrency 4 | Ollama | 263.66 and 281.39 tok/s; P95 end-to-end 1,515.87 and 1,425.11 ms (measured) |
| High-concurrency FP16 batch inference | 850 | L4 24 GB | Qwen2.5-7B-Instruct FP16, concurrency 64 | SGLang | 914 tok/s published [5][5] |
| Shared high-throughput API | 700 | A100 40 GB | Llama 3.1 8B Instruct, uncompressed | vLLM | 793 tok/s published peak [6][6] |
| Existing Hugging Face inference service | 1,000 | A100 80 GB | Llama 2 7B FP16 | TGI (existing deployment only) | 4,156 tok/s reported in preprint [7][7]; validate target load and maintenance requirements |
