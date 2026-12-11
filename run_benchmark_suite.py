#!/usr/bin/env python3
"""Run and validate the Ollama prompt-length benchmark suite."""

import argparse
import csv
from statistics import mean
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from benchmark import (
    MODEL, OPTIONS, TOPICS, BASE,
    batch, command, get_json, api,
    placement, summarize, percentile, write
)

from validate_results import (
    validate_request, validate_placement, same
)

VERSION = "0.40.21"
DIGEST = (
    "baf6a787fdffd633537aa2eb51cfd54cb"
    "93ff08e28040095462bb63daf552878"
)

BUCKETS = {
    "short": (1, 128, 0),
    "medium": (129, 512, 10),
    "long": (513, 896, 24),
}

CONCURRENCY = (1, 4)
REPEATS = (1, 2, 3)
WARM_TOPICS = ("files", "processes", "sockets", "threads")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load(path):
    return json.loads(path.read_text())


def prompt(topic, bucket, warm=False):
    if warm:
        instruction = f"Describe a warmup topic: {topic}."
    else:
        instruction = (
            f"Explain {topic} in practical terms. "
            "Give an example and a short explanation "
            "for a junior engineer."
        )

    _, _, sections = BUCKETS[bucket]

    context = "\n".join(
        f"Case {i + 1}: {topic} must be checked against "
        "service logs, request outcomes, configuration "
        "changes, and recovery steps."
        for i in range(sections)
    )

    if context:
        return instruction + "\nBackground:\n" + context

    return instruction


def check_preflight(records):
    expected = [
        (bucket, kind, topic)
        for bucket in BUCKETS
        for kind, topics in (
            ("measured", TOPICS),
            ("warmup", WARM_TOPICS)
        )
        for topic in topics
    ]

    actual = [
        (r["bucket"], r["kind"], r["topic"])
        for r in records
    ]

    require(
        actual == expected,
        "Prompt preflight corpus differs"
    )

    for row in records:
        low, high, _ = BUCKETS[row["bucket"]]
        count = row["prompt_tokens"]

        require(
            isinstance(count, int)
            and low <= count <= high,
            f"Preflight token range failure: {row}"
        )

        require(
            count + OPTIONS["num_predict"]
            <= OPTIONS["num_ctx"],
            "Insufficient context for output budget"
        )


def preflight(root):
    records = []

    for bucket in BUCKETS:
        for kind, topics in (
            ("measured", TOPICS),
            ("warmup", WARM_TOPICS)
        ):
            for topic in topics:
                text = prompt(
                    topic, bucket,
                    warm=(kind == "warmup")
                )

                payload = {
                    "model": MODEL,
                    "prompt": text,
                    "stream": False,
                    "keep_alive": "30m",
                    "options": dict(
                        OPTIONS, num_predict=1
                    )
                }

                with api("/api/generate", payload) as response:
                    result = json.load(response)

                require(
                    result.get("done") is True,
                    "Incomplete calibration request"
                )

                records.append({
                    "bucket": bucket,
                    "kind": kind,
                    "topic": topic,
                    "prompt_tokens":
                        result["prompt_eval_count"]
                })

    write(root / "prompt-preflight.json", records)

    check_preflight(records)

    for bucket in BUCKETS:
        counts = [
            r["prompt_tokens"]
            for r in records
            if r["bucket"] == bucket
        ]

        print(
            f"Preflight {bucket}: "
            f"{min(counts)}-{max(counts)} tokens",
            flush=True
        )

    with api("/api/generate", {
        "model": MODEL,
        "prompt": "",
        "keep_alive": 0,
        "stream": False
    }) as response:
        json.load(response)

    for _ in range(30):
        if not get_json("/api/ps")["models"]:
            break
        time.sleep(1)
    else:
        raise RuntimeError("Model unload timeout")

    print("PASS: Prompt preflight and model unload")


def gpu_statistics(samples):
    result = {}

    for key, limit in (
        ("memory.used [MiB]", 15360),
        ("utilization.gpu [%]", 100)
    ):
        values = [
            float(row[key].strip().split()[0])
            for row in samples
        ]

        require(
            values and all(
                0 <= value <= limit
                for value in values
            ),
            f"Invalid GPU samples: {key}"
        )

        result[key] = {
            "min": min(values),
            "mean": mean(values),
            "max": max(values)
        }

    require(
        result["utilization.gpu [%]"]["max"] > 0,
        "No GPU activity recorded"
    )

    return result


def redact(snapshot):
    text = json.dumps(snapshot)
    text = re.sub(
        r"GPU-[0-9a-fA-F-]{36}",
        "GPU-REDACTED",
        text
    )
    return json.loads(text)


def verify_placement():
    snapshot = redact(placement())
    validate_placement(snapshot, DIGEST)
    return snapshot


def metrics(rows, wall, bucket, concurrency):
    low, high, _ = BUCKETS[bucket]

    for row in rows:
        validate_request(row, bucket)

    counts = [
        r["server_final"]["prompt_eval_count"]
        for r in rows
    ]

    cached = sum(
        r["server_final"]["prompt_eval_cached_count"]
        for r in rows
    )

    require(
        all(low <= n <= high for n in counts),
        f"{bucket}: prompt token counts outside range "
        f"{low}-{high}: {min(counts)}-{max(counts)}"
    )

    return dict(
        summarize(rows, wall),
        bucket=bucket,
        concurrency=concurrency,
        prompt_tokens_min=min(counts),
        prompt_tokens_p50=percentile(counts, 0.5),
        prompt_tokens_max=max(counts),
        prompt_tokens_total=sum(counts),
        cached_prompt_tokens=cached,
        prompt_cache_fraction=cached / sum(counts)
    )


def audit(root):
    env = load(root / "environment.json")

    check_preflight(
        load(root / "prompt-preflight.json")
    )

    require(env["ollama_version"] == VERSION,
            "Unexpected Ollama version")
    require(env["model_digest"] == DIGEST,
            "Unexpected model digest")
    require(env["options"] == OPTIONS,
            "Benchmark options differ")

    validate_placement(
        load(root / "initial-placement.json"),
        DIGEST
    )

    pooled = []

    for bucket in BUCKETS:
        for concurrency in CONCURRENCY:
            all_rows = []
            total_wall = 0.0

            for repeat in REPEATS:
                label = f"{bucket}-c{concurrency}-r{repeat}"

                rows = load(root / f"{label}-requests.json")
                warm = load(root / f"{label}-warmup.json")
                saved = load(root / f"{label}-summary.json")

                require(
                    [r["prompt"] for r in rows] ==
                    [prompt(t, bucket) for t in TOPICS],
                    f"{label}: measured corpus differs"
                )

                require(
                    [r["prompt"] for r in warm] ==
                    [prompt(t, bucket, True)
                     for t in WARM_TOPICS],
                    f"{label}: warmup corpus differs"
                )

                for row in warm:
                    validate_request(row, label)

                snapshots = load(
                    root / f"{label}-placement.json"
                )

                for phase in ("before", "after"):
                    validate_placement(
                        snapshots[phase], DIGEST
                    )

                recalculated = dict(
                    metrics(
                        rows, saved["wall_s"],
                        bucket, concurrency
                    ),
                    repeat=repeat
                )

                same(saved, recalculated, label)

                all_rows.extend(rows)
                total_wall += saved["wall_s"]

                print(f"{label}: PASS")

            pooled.append(
                metrics(
                    all_rows, total_wall,
                    bucket, concurrency
                )
            )

    with (root / "gpu-samples.csv").open(newline="") as f:
        gpu_samples = list(
            csv.DictReader(f, skipinitialspace=True)
        )

    require(
        gpu_samples and all(
            r["name"] == "Tesla T4"
            for r in gpu_samples
        ),
        "Missing or unexpected GPU monitoring evidence"
    )

    total = sum(r["attempted"] for r in pooled)
    succeeded = sum(r["succeeded"] for r in pooled)

    require(
        total == succeeded == 360,
        "Expected 360 successful measured requests"
    )

    result = {
        "pooled_results": pooled,
        "measured_requests": total,
        "successful_requests": succeeded,
        "gpu_samples": len(gpu_samples),
        "gpu_statistics": gpu_statistics(gpu_samples)
    }

    summary_path = root / "suite-summary.json"

    if summary_path.exists():
        require(
            load(summary_path) == result,
            "Saved suite summary differs"
        )
    else:
        write(summary_path, result)

    print(json.dumps(result, indent=2))
    print("PASS: All 18 benchmark repetitions validated")
    print("PASS: All 360 measured requests validated")


def stop(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run(root):
    require(shutil.which("nvidia-smi"),
            "NVIDIA GPU environment required")
    require(shutil.which("ollama"),
            "Install Ollama 0.40.21 first")

    gpu = command(
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits"
    )

    require(
        len(gpu.splitlines()) == 1 and
        gpu.split(",")[0].strip() == "Tesla T4",
        "Exactly one visible Tesla T4 GPU is required"
    )

    driver = gpu.split(",")[-1].strip()

    print(f"NVIDIA driver: {driver}")

    if driver != "580.82.07":
        print(
            "NOTE: Driver differs from the original "
            "benchmark. Record as a new environment."
        )

    with socket.socket() as sock:
        sock.settimeout(1)
        require(
            sock.connect_ex(("127.0.0.1", 11434)) != 0,
            "Port 11434 is occupied; stop the existing "
            "Ollama server before running this suite"
        )

    root.mkdir(parents=True, exist_ok=False)

    settings = {
        "OLLAMA_HOST": "127.0.0.1:11434",
        "OLLAMA_NUM_PARALLEL": "4",
        "OLLAMA_MAX_LOADED_MODELS": "1",
        "OLLAMA_FLASH_ATTENTION": "false"
    }

    os.environ.update(settings)

    server = None
    monitor = None

    with tempfile.TemporaryFile() as log:
        with (root / "gpu-samples.csv").open("w") as gpu_log:

            try:
                server = subprocess.Popen(
                    ["ollama", "serve"],
                    stdout=log,
                    stderr=subprocess.STDOUT
                )

                for _ in range(60):
                    require(
                        server.poll() is None,
                        "Ollama server exited during startup"
                    )
                    try:
                        version = get_json("/api/version")
                        break
                    except Exception:
                        time.sleep(1)
                else:
                    raise RuntimeError("Ollama startup timeout")

                require(
                    version["version"] == VERSION,
                    f"Required Ollama {VERSION}; found {version}"
                )

                subprocess.run(
                    ["ollama", "pull", MODEL],
                    check=True
                )

                models = get_json("/api/tags")["models"]

                matches = [
                    m for m in models
                    if m.get("name") == MODEL
                    or m.get("model") == MODEL
                ]

                require(
                    len(matches) == 1 and
                    matches[0]["digest"] == DIGEST,
                    "Model SHA-256 does not match original artifact"
                )

                nvcc = (
                    command("nvcc", "--version")
                    if shutil.which("nvcc")
                    else "CUDA toolkit compiler not available"
                )

                env = {
                    "ollama_version": VERSION,
                    "model": MODEL,
                    "model_digest": DIGEST,
                    "model_repository":
                        "registry.ollama.ai/library/llama3.2",
                    "gpu": gpu,
                    "driver_version": driver,
                    "original_driver_version": "580.82.07",
                    "nvidia_smi": command("nvidia-smi"),
                    "cuda_toolkit": nvcc,
                    "python": platform.python_version(),
                    "options": OPTIONS,
                    "server_settings": settings,
                    "prompt_buckets": BUCKETS,
                    "concurrency": CONCURRENCY,
                    "repetitions": len(REPEATS),
                    "requests_per_repeat": len(TOPICS)
                }

                write(root / "environment.json", env)

                preflight(root)

                monitor = subprocess.Popen(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,driver_version,"
                        "memory.used,utilization.gpu",
                        "--format=csv",
                        "-lms", "200"
                    ],
                    stdout=gpu_log,
                    stderr=subprocess.STDOUT
                )

                warm, _ = batch(
                    ["Explain an operating system "
                     "in two sentences."], 1
                )

                require(
                    all(r["ok"] for r in warm),
                    "Initial warmup failed"
                )

                write(
                    root / "initial-placement.json",
                    verify_placement()
                )

                for bucket in BUCKETS:
                    for concurrency in CONCURRENCY:
                        for repeat in REPEATS:

                            label = (
                                f"{bucket}-c{concurrency}"
                                f"-r{repeat}"
                            )

                            warm, _ = batch(
                                [prompt(t, bucket, True)
                                 for t in WARM_TOPICS],
                                concurrency
                            )

                            write(
                                root / f"{label}-warmup.json",
                                warm
                            )

                            require(
                                all(r["ok"] for r in warm),
                                f"{label}: warmup failed"
                            )

                            before = verify_placement()

                            rows, wall = batch(
                                [prompt(t, bucket)
                                 for t in TOPICS],
                                concurrency
                            )

                            write(
                                root / f"{label}-requests.json",
                                rows
                            )

                            after = verify_placement()

                            write(
                                root / f"{label}-placement.json",
                                {
                                    "before": before,
                                    "after": after
                                }
                            )

                            result = dict(
                                metrics(
                                    rows, wall,
                                    bucket, concurrency
                                ),
                                repeat=repeat
                            )

                            write(
                                root / f"{label}-summary.json",
                                result
                            )

                            print(
                                f"{label}: "
                                f"{result['succeeded']} successful; "
                                f"{result['aggregate_output_tok_s']:.2f} "
                                "output tok/s",
                                flush=True
                            )

            finally:
                stop(monitor)
                stop(server)

                log.seek(0)

                lines = log.read().decode(
                    errors="replace"
                ).splitlines()

                selected = [
                    line for line in lines
                    if any(
                        term in line for term in (
                            "inference compute",
                            "offloaded",
                            "CUDA0",
                            "Listening on"
                        )
                    )
                ]

                evidence = "\n".join(selected)

                evidence = re.sub(
                    r"GPU-[0-9a-fA-F-]{36}",
                    "GPU-REDACTED",
                    evidence
                )

                (root / "gpu-runtime-evidence.txt").write_text(
                    evidence + "\n"
                )

    audit(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--out", type=Path, required=True
    )

    parser.add_argument(
        "--validate-only", action="store_true"
    )

    args = parser.parse_args()

    if args.validate_only:
        audit(args.out)
    else:
        run(args.out)
