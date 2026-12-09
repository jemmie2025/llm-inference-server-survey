#!/usr/bin/env python3
"""Offline audit of the recorded Tesla T4 benchmark; no GPU or server required."""
import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import mean

from benchmark import MODEL, OPTIONS, TOPICS, percentile, summarize


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def same(actual, expected, label):
    require(actual.keys() == expected.keys(), f'{label}: metric keys differ')
    for key, value in expected.items():
        other = actual[key]
        if isinstance(value, float):
            require(isinstance(other, (int, float)) and math.isclose(other, value, rel_tol=1e-9, abs_tol=1e-12), f'{label}: {key} differs')
        else:
            require(other == value, f'{label}: {key} differs')


def validate_request(row, label):
    require(row['ok'] is True and bool(row['output'].strip()), f'{label}: unsuccessful request')
    final = row['server_final']
    require(final['done'] is True and final['model'] == MODEL, f'{label}: incomplete or wrong model')
    n, ns = final['eval_count'], final['eval_duration']
    require(isinstance(n, int) and 0 < n <= OPTIONS['num_predict'] and ns > 0, f'{label}: invalid token metrics')
    require(row['output_tokens'] == n, f'{label}: output token mismatch')
    require(math.isclose(row['decode_tok_s'], n * 1e9 / ns, rel_tol=1e-9), f'{label}: decode throughput mismatch')
    require(0 < row['first_text_s'] <= row['e2e_s'] < math.inf, f'{label}: invalid latency')
    require(0 <= final['prompt_eval_cached_count'] <= final['prompt_eval_count'], f'{label}: invalid cached token count')


def validate_placement(snapshot, digest):
    require(snapshot['digest'] == digest, 'Model digest changed')
    matches = [m for m in snapshot['api']['models'] if m['name'] == MODEL]
    require(len(matches) == 1, 'Expected exactly one matching model')
    m = matches[0]
    require(m['digest'] == digest and m['context_length'] == OPTIONS['num_ctx'], 'Model digest/context mismatch')
    require(m['details']['quantization_level'] == 'Q8_0', 'Unexpected quantization')
    require(m['size_vram'] == m['size'] > 0, 'Model not fully allocated to VRAM')
    require(any(line.split() and line.split()[0] == MODEL and '100% GPU' in line for line in snapshot['cli'].splitlines()), 'Full GPU placement not reported')
    require('Tesla T4' in snapshot['gpu'], 'Unexpected GPU')


def audit(root):
    env = load(root / 'environment.json')
    require(env['model'] == MODEL and env['options'] == OPTIONS, 'Model/options differ')
    require(env['server_version']['version'] == '0.40.21', 'Unexpected server version')
    require(env['concurrency'] == [1, 4] and env['repeats'] == 3 and env['requests_per_repeat'] == 20 and env['warmups_per_repeat'] == 4, 'Protocol differs')
    require(env['server_parallelism_expected'] == 4 and 'OLLAMA_NUM_PARALLEL=4' in (root / 'server-parallelism.txt').read_text(), 'Parallelism evidence missing')
    require('Tesla T4' in env['gpu_before'] and 'Tesla T4' in env['gpu_after'], 'GPU metadata mismatch')
    require('offloaded 17/17 layers to GPU' in (root / 'gpu-runtime-evidence.txt').read_text(), 'GPU offload evidence missing')
    initial = load(root / 'gpu-placement-initial.json')
    digest = initial['digest']
    validate_placement(initial, digest)
    summaries = load(root / 'summary.json')
    require(len(summaries) == 6, 'Expected six summaries')
    prompts = [f'Explain {t} in practical terms. Give an example and a short explanation for a junior engineer.' for t in TOPICS]
    warm_prompts = [f'Describe a warmup topic: {t}.' for t in ('files', 'processes', 'sockets', 'threads')]
    pooled = []
    for c in (1, 4):
        all_rows, duration = [], 0.0
        for r in (1, 2, 3):
            label = f'c{c}-r{r}'
            rows = load(root / f'{label}-requests.json')
            warm = load(root / f'{label}-warmup.json')
            require([x['prompt'] for x in rows] == prompts, f'{label}: measured prompts differ')
            require([x['prompt'] for x in warm] == warm_prompts, f'{label}: warmup prompts differ')
            for row in rows + warm:
                validate_request(row, label)
            saved = load(root / f'{label}-summary.json')
            require(math.isfinite(saved['wall_s']) and saved['wall_s'] > 0, f'{label}: invalid wall time')
            recalculated = dict(summarize(rows, saved['wall_s']), concurrency=c, repeat=r)
            same(saved, recalculated, label)
            matches = [s for s in summaries if (s['concurrency'], s['repeat']) == (c, r)]
            require(len(matches) == 1, f'{label}: missing/duplicate consolidated summary')
            same(matches[0], recalculated, label + ' consolidated')
            placement = load(root / f'{label}-placement.json')
            for phase in ('before', 'after'):
                validate_placement(placement[phase], digest)
            all_rows.extend(rows)
            duration += saved['wall_s']
            print(f'{label}: PASS ({len(rows)} measured, {len(warm)} warmup)')
        result = dict(summarize(all_rows, duration), concurrency=c)
        result['cached_prompt_tokens'] = sum(x['server_final']['prompt_eval_cached_count'] for x in all_rows)
        result['prompt_tokens'] = sum(x['server_final']['prompt_eval_count'] for x in all_rows)
        result['prompt_cache_fraction'] = result['cached_prompt_tokens'] / result['prompt_tokens']
        pooled.append(result)
    with (root / 'gpu-samples.csv').open(newline='') as f:
        samples = list(csv.DictReader(f, skipinitialspace=True))
    require(len(samples) == 360 and all(s['name'] == 'Tesla T4' for s in samples), 'Unexpected GPU sample count/device')
    gpu = {}
    for key in ('memory.used [MiB]', 'utilization.gpu [%]', 'temperature.gpu', 'power.draw [W]'):
        vals = [float(re.match(r'\s*(\d+(?:\.\d+)?)', s[key]).group(1)) for s in samples]
        if key == 'utilization.gpu [%]':
            require(all(0 <= v <= 100 for v in vals) and max(vals) > 0, 'Invalid GPU utilization')
        if key == 'memory.used [MiB]':
            require(all(0 <= v <= 15360 for v in vals), 'Invalid VRAM reading')
        gpu[key] = {'min': min(vals), 'mean': mean(vals), 'max': max(vals)}
    print(json.dumps({'pooled_results': pooled, 'gpu_samples': len(samples), 'gpu_statistics': gpu}, indent=2, allow_nan=False))
    print('PASS: 120 measured requests, 24 recorded warmups, 13 placement snapshots, 360 GPU samples')
    print('Note: wall times are recorded inputs; offline checks verify arithmetic and consistency, not hardware provenance.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, nargs='?', default=Path('results/tesla-t4'))
    audit(parser.parse_args().results)
