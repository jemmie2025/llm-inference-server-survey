# LLM Inference Server Survey: Spec-Sheet Comparison Across Four, Benchmarked on Ollama

**Research and experiment date:** 9 December 2026

## 1. Objective and Scope

vLLM, TGI and SGLang are evaluated through official documentation and published benchmarks. Only Ollama is benchmarked firsthand.

SGLang remains research-only due to the hardware and backend validation requirements of the available Tesla T4 GPU (15,360 MiB VRAM, compute capability 7.5). The [official SGLang installation guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/get-started/install.mdx) documents potential FlashInfer-related issues on SM75 devices and recommends alternative backends when necessary. These configurations were not independently tested, so firsthand benchmarking was limited to Ollama.

This survey evaluates four open-source LLM serving projects against architecture, model compatibility, batching, attention-cache management, quantization and workload suitability. Evidence consists of official documentation, published GPU measurements and a first-hand Ollama benchmark on an NVIDIA Tesla T4. Published studies and locally measured results are deliberately separated. The experiment establishes performance for one small quantized model and two concurrency settings, not an equivalent four-engine comparison or a production capacity guarantee.

The engineering decision is to select an inference runtime that meets the workload's throughput, latency, memory and operational requirements. A high-throughput shared service and a developer's local assistant have different needs. Training, fine-tuning, answer-quality benchmarking and distributed reliability testing are outside scope.

## 2. Architecture and Serving Fundamentals

Autoregressive generation consists of prefill and decoding. Prefill processes input tokens and creates attention state. Decoding generates successive output tokens, reusing previously computed attention keys and values. This key-value (KV) cache grows with sequence length, concurrent requests and model architecture. Weight precision and KV precision are separate settings. Long prompts can increase prefill latency and memory pressure even if output length remains unchanged.

Continuous batching updates the set of scheduled sequences as requests arrive or finish, rather than waiting for a complete fixed batch. It improves opportunities to share execution resources across requests. PagedAttention manages KV storage in blocks, reducing the need to reserve contiguous space for an entire sequence. These mechanisms address different problems: scheduling and memory allocation. Chunked prefill can interleave portions of a long prompt with ongoing decoding, reducing interference when supported and configured appropriately.

Prefix caching reuses attention state for matching token prefixes. It is not semantic caching or reuse of a completed answer. Cache benefit depends on tokenized prompt overlap, available memory, eviction and runtime policy. Repeated system instructions can benefit, whereas unrelated prompts may not. Warm-up and prompt reuse therefore need to be documented when reporting latency.

The following logical request paths summarize documented components [1–6]. They are conceptual, not four deployed architectures:

```text
vLLM:    HTTP API -> engine scheduler -> GPU execution workers / paged KV

TGI:     HTTP router -> gRPC -> model server shard(s) / KV cache

Ollama:  HTTP API -> model lifecycle scheduler -> model runner / KV cache

SGLang:  HTTP API -> tokenizer and scheduler -> model execution / radix KV reuse
```

## 3. Runtime Evaluation

### vLLM

vLLM separates API handling, scheduling and model execution. Its paged KV allocation and continuous batching support variable-length sequences and dynamic request admission. Chunked prefill and automatic prefix caching provide additional scheduling and reuse opportunities [1,2]. These capabilities make it a strong candidate for multi-user GPU endpoints where aggregate output throughput and tail latency matter.

Representative compatible model families include Llama, Qwen, Mistral and Gemma. Reduced-precision paths include AWQ, GPTQ and FP8; exact support depends on accelerator, model and kernel. Tensor parallelism can distribute weights across devices when necessary, but incurs communication overhead. Operators should pin versions and control context limits, scheduled sequence capacity and GPU memory utilization. A supported model family does not guarantee every checkpoint or quantization combination will work.

### Hugging Face TGI

Text Generation Inference (TGI) uses a launcher, Rust HTTP router and model server communicating through gRPC. Model execution can be sharded for tensor parallelism. Continuous batching and optimized attention, including paged attention on supported architectures, improve serving efficiency. Streaming and integrated observability are relevant to existing Hugging Face deployments [3,4].

Supported families include Llama, Mistral, Gemma and Qwen 2. Quantized execution includes GPTQ, AWQ, bitsandbytes and FP8 on compatible paths. Hugging Face now describes TGI as being in maintenance mode and directs new users towards alternative engines [3]. Existing installations may remain appropriate when the checkpoint and dependencies are supported, but new deployments should assess migration and future model compatibility. Maintenance mode is not proof of poor performance.

### Ollama

Ollama combines an HTTP API with model download, lifecycle management and execution runners. It simplifies starting a local service and managing model variants. It supports CPU and GPU placement and configurable parallel request processing; additional requests may queue when capacity is exhausted [5]. Runner-specific batching and KV behavior should not be assumed equivalent to vLLM's scheduler. The tested runner was llama.cpp.

Its model library includes Llama, Qwen and Gemma, with quantized GGUF variants such as Q4 and Q8 and higher-precision artifacts. Operators should record the exact model tag and digest, check GPU residency and set context size explicitly. The model used here is Llama 3.2 1B Instruct, Q8_0 [7]. Ollama is useful for local experimentation and smaller internal services; its suitability for shared serving should be measured rather than presumed.

### SGLang

SGLang combines a serving runtime with continuous batching, paged KV management and prefix-aware scheduling. RadixAttention organizes reusable token-prefix state using a radix-tree approach. Chunked prefill and structured generation support workloads with repeated context or constrained outputs [6]. Supported model families include Llama, Qwen and DeepSeek; quantized execution options include AWQ, GPTQ and FP8 on compatible backends.

SGLang is a useful candidate for RAG, multi-turn agents and high-concurrency services. Prefix reuse can reduce repeated prompt computation, but benefit depends on actual cache behavior. Comparing SGLang with vLLM requires matched hardware, model, precision, request distribution and software configuration. Neither architecture alone determines the winner.

## 4. Feature Comparison

| Dimension | vLLM | TGI | Ollama | SGLang |
|---|---|---|---|---|
| Architecture | API, scheduler, workers | Router, launcher, model shards | API, lifecycle scheduler, runner | API, tokenizer, scheduler, execution |
| Model examples | Llama, Qwen, Mistral, Gemma | Llama, Qwen 2, Mistral, Gemma | Llama, Qwen, Gemma | Llama, Qwen, DeepSeek |
| Batching | Continuous; chunked prefill | Continuous | Configurable parallelism; runner-dependent batching | Continuous; chunked prefill |
| KV management | PagedAttention; prefix caching | Paged attention on supported paths | Runner-managed KV cache | Paged KV; RadixAttention |
| Quantization examples | AWQ, GPTQ, FP8, INT4/INT8 | AWQ, GPTQ, bitsandbytes, FP8 | GGUF Q4/Q8; FP16 variants | AWQ, GPTQ, FP8, INT4 |
| Operational fit | Shared GPU service | Existing HF infrastructure | Local or low-volume inference | Prefix-heavy or shared GPU service |
| Lifecycle | Pin compatible releases | Maintenance mode | Verify runner and artifact | Verify backend and release |

Quantization can reduce weight memory and bandwidth requirements. Its performance impact depends on optimized kernels and hardware; lower precision is not universally faster. Quantization formats are not automatically interchangeable, and model quality must be evaluated separately. The table records documented capabilities, not local validation of each feature.

## 5. Published GPU Benchmarks

### A. vLLM and SGLang on NVIDIA L4

The Inference Bench repository [8] reports Qwen2.5-7B-Instruct FP16 on a single L4 24 GB, with vLLM 0.8.5 and SGLang 0.4.6. Its short workload allows up to 256 input tokens and 128 generated tokens, with three repetitions per configuration. At concurrency 64 the reported results are:

| Engine | Throughput (tokens/s) | TTFT P50 (ms) | End-to-end P95 (ms) |
|---|---:|---:|---:|
| vLLM | 831 | 582 | 10,222 |
| SGLang | 914 | 314 | 9,123 |

SGLang leads the selected L4 FP16 case. A supplementary A100 comparison using an unpinned SGLang image is excluded from the quantitative recommendations. The L4 results are community evidence and were not independently reproduced.

### B. vLLM and Ollama on NVIDIA A100

Red Hat's August 2025 engineering study [9] used an A100 PCIe 40 GB, Llama 3.1 8B Instruct without compression, vLLM 0.9.1 and Ollama 0.9.2. It used GuideLLM 0.2.1, fixed-concurrency load and 300-second runs. Published peak output throughput was approximately 793 tokens/s for vLLM and 41 for Ollama. These peaks need not occur at identical concurrency. The publisher has a commercial interest in vLLM serving, and the study reflects older versions and its own settings. It supports testing vLLM for high-volume workloads, not predicting the performance of our newer Ollama installation.

### C. vLLM and TGI on NVIDIA A100

A November 2025 preprint [10] compares vLLM 0.6.1 and TGI 2.3.0 using FP16 Llama 2 models. For its single A100 80 GB, 7B case at concurrency 25, reported median TTFT is 0.24 s for vLLM and 0.18 s for TGI. End-to-end P95 is 9.34 s and 14.28 s respectively. Faster initial response does not necessarily mean faster completion. These are author-reported preprint results, not independently reproduced measurements.

The three studies collectively cover all four engines but are not one controlled experiment. Models, precision, software versions, workloads and metric definitions differ. Their figures should not be combined into a cross-study league table.

## 6. First-Hand Tesla T4 Benchmark

### Environment and Protocol

The experiment ran in Google Colab using one NVIDIA Tesla T4 with 15,360 MiB reported by nvidia-smi, NVIDIA driver 580.82.07, CUDA driver compatibility 13.0, Python 3.13.18 and Ollama 0.40.21.

The tested model was `llama3.2:1b-instruct-q8_0` (1.2B parameters, GGUF Q8_0), digest `baf6a787fdffd633537aa2eb51cfd54cb93ff08e28040095462bb63daf552878`.

Model repository: `registry.ollama.ai/library/llama3.2`. The recorded SHA-256 identifies the Ollama artifact, not an upstream Git revision. The runtime reported `cuda_v13`; the exact CUDA toolkit version was not captured. Published version details are consolidated in [README.md](README.md).

The local API used port 11434; server parallelism was four, maximum loaded models one and Flash Attention disabled as recorded in the original log.

`benchmark.py` sends streaming HTTP requests using a standard-library thread pool. Twenty synthetic technical prompts repeat at client concurrency one and four, in that order, three repetitions each. The context setting is 1,024 tokens, generation cap 96, temperature zero and seed 42. Four warm-up requests precede each repetition; one additional initial warm-up loads the model. All warm-ups are excluded from measured totals. Requests are closed-loop rather than a fixed external arrival-rate simulation. Actual output tokens, failed requests and timing are preserved.

Aggregate output throughput equals successful generated tokens divided by measured batch wall time. Pooled throughput divides total output tokens by summed repetition durations. First-text latency is elapsed client time to the first nonempty streamed text, a TTFT proxy rather than exact tokenizer-level timing. End-to-end latency measures complete response duration. Decode throughput uses the server-reported token count divided by evaluation duration [11]. P50 and P95 use linear interpolation over successful requests.

### Results and Validation

| Metric | Concurrency 1 | Concurrency 4 |
|---|---:|---:|
| Successful / attempted | 60/60 | 60/60 |
| Output tokens | 5,760 | 5,760 |
| Measured wall time (s) | 42.392 | 16.612 |
| Aggregate output tokens/s | 135.87 | 346.74 |
| Requests/s | 1.415 | 3.612 |
| First-text P50 / P95 (ms) | 17.15 / 28.36 | 30.71 / 46.67 |
| End-to-end P50 / P95 (ms) | 703.74 / 735.18 | 1,095.01 / 1,166.61 |
| Decode throughput P50 (tokens/s) | 140.02 | 90.45 |
| Cached prompt-token fraction | 81.41% | 97.78% |

All 120 measured requests succeeded and produced 11,520 tokens. Across individual repetitions, aggregate throughput ranged from 133.77 to 137.18 tokens/s at concurrency one and 334.61 to 356.38 at concurrency four. The pooled throughput ratio was 2.55x, while median end-to-end latency increased approximately 56%. Per-request decoding became slower. Higher concurrency improved aggregate serving capacity under these conditions, at the cost of responsiveness.

GPU placement was checked initially and before and after each repetition, yielding 13 snapshots with 100% GPU placement and consistent model digest [12]. Server logs confirm 17/17 layers offloaded. Session monitoring collected 360 samples at a configured 200 ms interval, including warm-up and non-measured intervals. Mean utilization was 81.87%, maximum sampled utilization 94%, and maximum sampled memory 1,569 MiB. The sampled power maximum of 88.22 W exceeds an earlier reported 70 W cap; the discrepancy remains unexplained and no energy-efficiency conclusion is drawn.

Four synthetic metric unit tests passed. `validate_results.py` independently recalculates the six summaries, pooled statistics and cache fractions from recorded request records, and checks the placement and GPU samples. Wall-clock batch durations remain recorded inputs; offline arithmetic checks cannot authenticate hardware provenance or reproduce the original run. Evidence is in `results/tesla-t4/`; identifiers were redacted and selected runtime log lines retained. The unchanged source archive is preserved separately.

### Limitations

The concurrency-four test reused 2,640 of 2,700 prompt tokens versus 2,198 of 2,700 at concurrency one. Fixed execution order and different cache reuse confound a pure concurrency comparison. Results describe the observed warm workload, not uncached inference. Only one small model, one GPU and 60 measured requests per concurrency were evaluated. The short loopback workload excludes external network delays and sustained production traffic; tail estimates have limited statistical coverage. The experiment measures successful text generation, not answer accuracy, long-context performance or availability guarantees. No first-hand measurements were collected for vLLM, TGI or SGLang.

## 7. Workload Recommendation Matrix

| Workload | Preferred Candidate | Alternative | Validation Gate |
|---|---|---|---|
| Shared interactive GPU API | vLLM | SGLang | First-text and end-to-end tail latency under expected concurrency |
| High-volume batch generation | vLLM or SGLang | Existing TGI | Aggregate throughput and failure rate at target load |
| RAG with repeated document prefixes | SGLang | vLLM | Measured cache reuse and latency with real prompts |
| Structured-output agents | SGLang | vLLM | Schema conformance and tool-call correctness |
| Local development / small internal service | Ollama | vLLM | Placement, responsiveness and resource budget |
| Existing TGI deployment | TGI conditionally | vLLM or SGLang | Compatibility, maintenance and migration readiness |

Start with vLLM for a new shared GPU API, evaluate SGLang where repeated context or structured generation matters, and use Ollama for convenient local serving. Retain TGI conditionally for supported existing workloads. These are workload-specific engineering candidates, not experimentally established universal winners. The T4 experiment demonstrates why throughput and latency must be evaluated together when selecting concurrency.

## References

1. vLLM documentation: https://docs.vllm.ai/en/latest/ ; quantization: https://docs.vllm.ai/en/latest/features/quantization/

2. vLLM architecture: https://docs.vllm.ai/en/latest/design/arch_overview/

3. Hugging Face TGI documentation and maintenance notice: https://huggingface.co/docs/text-generation-inference/en/index

4. TGI architecture and model support: https://huggingface.co/docs/text-generation-inference/architecture ; https://huggingface.co/docs/text-generation-inference/en/supported_models

5. Ollama FAQ: https://docs.ollama.com/faq

6. SGLang documentation: https://docs.sglang.io/ ; Hugging Face integration: https://huggingface.co/docs/inference-endpoints/main/en/engines/sglang

7. Ollama model tags: https://ollama.com/library/llama3.2/tags

8. Inference Bench, community benchmark: https://github.com/ree2raz/inference-bench

9. H. Umesh, Red Hat Developer, 8 August 2025: https://developers.redhat.com/articles/2025/08/08/ollama-vs-vllm-deep-dive-performance-benchmarking

10. S. Kolluru, arXiv:2511.17593v1, 17 November 2025: https://arxiv.org/html/2511.17593v1

11. Ollama generation API: https://docs.ollama.com/api/generate

12. Ollama running-model API: https://docs.ollama.com/api/ps