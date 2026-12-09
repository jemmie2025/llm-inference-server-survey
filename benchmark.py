#!/usr/bin/env python3
"""Warm, local HTTP streaming benchmark. Requires an already-running Ollama GPU server."""
import argparse
import concurrent.futures
import datetime as dt
import json
import math
import pathlib
import platform
import subprocess
import time
import urllib.request

MODEL = 'llama3.2:1b-instruct-q8_0'
BASE = 'http://127.0.0.1:11434'
TOPICS = ('DNS resolution', 'TCP handshake', 'HTTP caching', 'Linux permissions',
          'container isolation', 'readiness probes', 'rolling updates', 'TLS certificates',
          'database indexes', 'message queues', 'load balancing', 'rate limiting',
          'log rotation', 'backup restoration', 'virtual memory', 'network routing',
          'secret rotation', 'CI pipelines', 'object storage', 'health checks')
OPTIONS = {'temperature': 0, 'seed': 42, 'num_ctx': 1024, 'num_predict': 96}


def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def api(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    return urllib.request.urlopen(urllib.request.Request(BASE + path, data=data,
                                  headers={'Content-Type': 'application/json'}), timeout=180)


def get_json(path):
    with api(path) as r:
        return json.load(r)


def request(prompt):
    start = time.perf_counter()
    first = None
    output = []
    final = None
    try:
        with api('/api/generate', {'model': MODEL, 'prompt': prompt, 'stream': True,
                                  'keep_alive': '30m', 'options': OPTIONS}) as response:
            for line in response:
                if not line.strip():
                    continue
                item = json.loads(line)
                if item.get('error'):
                    raise RuntimeError(item['error'])
                text = item.get('response', '')
                if text:
                    if first is None:
                        first = time.perf_counter()
                    output.append(text)
                if item.get('done') is True:
                    final = item
                    break
        end = time.perf_counter()
        if final is None or first is None or not ''.join(output).strip():
            raise ValueError('Incomplete or empty generation')
        tokens = final['eval_count']
        duration = final['eval_duration']
        if not isinstance(tokens, int) or tokens <= 0 or duration <= 0:
            raise ValueError('Invalid server token metrics')
        return {'ok': True, 'prompt': prompt, 'output': ''.join(output),
                'first_text_s': first-start, 'e2e_s': end-start,
                'output_tokens': tokens, 'decode_tok_s': tokens*1e9/duration,
                'server_final': {k:v for k,v in final.items() if k not in ('context','response')}}
    except Exception as exc:
        return {'ok': False, 'prompt': prompt, 'partial_output': ''.join(output),
                'e2e_s': time.perf_counter()-start, 'error': repr(exc)}


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered)-1)*q
    low, high = math.floor(pos), math.ceil(pos)
    return ordered[low] + (ordered[high]-ordered[low])*(pos-low)


def summarize(rows, wall_s):
    if not rows or wall_s <= 0:
        raise ValueError('Invalid sample or elapsed time')
    good = [r for r in rows if r['ok']]
    result = {'attempted': len(rows), 'succeeded': len(good), 'failed': len(rows)-len(good),
              'wall_s': wall_s, 'success_rate': len(good)/len(rows),
              'requests_s': len(good)/wall_s,
              'output_tokens': sum(r['output_tokens'] for r in good)}
    result['aggregate_output_tok_s'] = result['output_tokens']/wall_s
    for key in ('first_text_s', 'e2e_s', 'decode_tok_s', 'output_tokens'):
        vals = [r[key] for r in good]
        result[key+'_p50'] = percentile(vals, .5)
        result[key+'_p95'] = percentile(vals, .95)
    return result


def gpu_snapshot():
    return command('nvidia-smi', '--query-gpu=index,name,uuid,memory.total,memory.used,driver_version,utilization.gpu', '--format=csv')


def placement():
    state = get_json('/api/ps')
    rows = [r for r in state['models'] if r.get('name') == MODEL or r.get('model') == MODEL]
    cli = command('ollama', 'ps')
    matching = [line for line in cli.splitlines() if line.split() and line.split()[0] == MODEL]
    if len(rows) != 1 or len(matching) != 1 or '100% GPU' not in matching[0] or rows[0].get('size_vram', 0) <= 0:
        raise RuntimeError('Full GPU placement not verified: '+cli)
    if not rows[0].get('digest'):
        raise RuntimeError('Missing model digest')
    return {'api': state, 'cli': cli, 'digest': rows[0]['digest'], 'gpu': gpu_snapshot()}


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def batch(prompts, concurrency):
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        start = time.perf_counter()
        rows = list(pool.map(request, prompts))
        wall = time.perf_counter()-start
    return rows, wall


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=pathlib.Path, required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    # A GPU name alone does not establish that inference ran on it.
    gpu = gpu_snapshot()
    if len(gpu.splitlines()) != 2:
        raise RuntimeError('This protocol requires exactly one visible NVIDIA GPU')
    env = {'started_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
           'platform': platform.platform(), 'python': platform.python_version(),
           'gpu_before': gpu, 'server_version': get_json('/api/version'),
           'model': MODEL, 'options': OPTIONS, 'endpoint': BASE,
           'server_parallelism_expected': 4, 'concurrency': [1,4], 'repeats': 3,
           'requests_per_repeat': len(TOPICS), 'warmups_per_repeat': 4}
    write(out/'environment.json', env)
    warm, _ = batch(['Explain an operating system in two sentences.'], 1)
    if not all(r['ok'] for r in warm):
        write(out/'initial-warmup.json', warm)
        raise RuntimeError('Initial model warmup failed')
    initial = placement()
    write(out/'gpu-placement-initial.json', initial)
    summaries = []
    for c in (1,4):
        for repeat in (1,2,3):
            label = f'c{c}-r{repeat}'
            warm, _ = batch([f'Describe a warmup topic: {t}.' for t in ('files','processes','sockets','threads')], c)
            write(out/f'{label}-warmup.json', warm)
            if not all(r['ok'] for r in warm):
                raise RuntimeError('Warmup failed: '+label)
            before = placement()
            if before['digest'] != initial['digest']:
                raise RuntimeError('Model digest changed')
            prompts = [f'Explain {topic} in practical terms. Give an example and a short explanation for a junior engineer.' for topic in TOPICS]
            rows, wall = batch(prompts, c)
            write(out/f'{label}-requests.json', rows)
            summary = dict(summarize(rows, wall), concurrency=c, repeat=repeat)
            write(out/f'{label}-summary.json', summary)
            after = placement()
            write(out/f'{label}-placement.json', {'before': before, 'after': after})
            if after['digest'] != initial['digest']:
                raise RuntimeError('Model digest changed')
            summaries.append(summary)
            print(json.dumps(summary), flush=True)
    write(out/'summary.json', summaries)
    env['finished_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    env['gpu_after'] = gpu_snapshot()
    write(out/'environment.json', env)
    if any(s['failed'] for s in summaries):
        raise SystemExit('Some measured requests failed; inspect the preserved results before acceptance')


if __name__ == '__main__':
    main()
