"""Final paired A800 timing and bitwise validation on additional episodes."""
from contextlib import contextmanager, nullcontext
from functools import wraps
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .timing import gpu_snapshot, stats
from .benchmark_io import parser, predict, prepare
from .weights import use_shared_oft
from .inference import accelerated, CONFIG
from .observations import read_frame


@contextmanager
def wrap(obj, name, before=None, after=None):
    original = getattr(obj, name)
    previous = vars(obj).get(name)
    existed = name in vars(obj)

    @wraps(original)
    def wrapped(*args, **kwargs):
        if before:
            before(*args, **kwargs)
        value = original(*args, **kwargs)
        if after:
            after(value)
        return value

    setattr(obj, name, wrapped)
    try:
        yield
    finally:
        if existed:
            setattr(obj, name, previous)
        else:
            delattr(obj, name)


@torch.inference_mode()
def run(a):
    policy, coeff, updates, rows, frames, selected, before = prepare(a)
    rt, cfg = policy.rt, policy.cfg
    resize = rt.get_image_resize_size(cfg)
    raw_frames = [read_frame(row) for row in rows]
    final = accelerated(policy.core, coeff, updates)
    candidates = {'fused': final}
    modes = ('dense', 'original', 'fused')

    def use(mode, trace=None):
        if mode == 'original':
            return use_shared_oft(policy.model, coeff, updates, trace=trace)
        if mode == 'dense':
            return nullcontext()
        return candidates[mode].install(policy.model, trace=trace)

    def read(pair, staged=False):
        f = pair
        if not staged:
            label, o = pair
            f = (label, dict(full_image=rt.resize_image_for_policy(o['full_image'], resize),
                             wrist_image=rt.resize_image_for_policy(o['wrist_image'], resize),
                             state=o['state']))
        return predict(policy, f, post=True)

    def audit(mode, frame):
        info = {}
        def trace(support, *_):
            info['support'] = support.detach().cpu().tolist() if torch.is_tensor(support) else list(support)
        def slots(s):
            info['slots'] = s.detach().clone()
        with use(mode, trace), wrap(policy.head, 'predict_action', before=slots):
            arr = read(frame, staged=True)
        info['actions'] = arr
        return info

    snapshots = [before, gpu_snapshot(a.gpu, loaded=True)]
    original = [audit('original', f) for f in frames]
    cold = {}
    for mode in tuple(candidates):
        start = perf_counter_ns()
        for i, frame in enumerate(frames):
            got = audit(mode, frame)
            ref = original[i]
            if got['support'] != ref['support'] or not torch.equal(got['slots'].view(torch.int16), ref['slots'].view(torch.int16)):
                raise RuntimeError(f'non-equivalent path {mode} frame {i}')
            np.testing.assert_array_equal(got['actions'], ref['actions'])
        torch.cuda.synchronize()
        cold[mode] = (perf_counter_ns() - start) / 1e6
        print('PARITY selected ids, raw action slots, and processed actions', mode, len(frames), flush=True)

    # Test up to four changing observations from each other development
    # trajectories. They do not contribute latency measurements.
    locked_ep = set()
    locked_paths = {row['frame'] for row in rows}
    manifest = json.loads(a.manifest.read_text())
    by_episode = manifest['partitions']['dev']
    for e in by_episode:
        if any(r['frame'] in locked_paths for r in e['observations']):
            locked_ep.add(e['id'])
    assert len(locked_ep) == len(rows)
    extras = [e for e in by_episode if e['id'] not in locked_ep]
    extras.sort(key=lambda e: hashlib.sha256(e['id'].encode()).hexdigest())
    # There are 43 dev episodes including the 20 locked ones.
    assert len(extras) >= 20
    extra_rows = []
    for e in extras:
        n = len(e['observations'])
        assert n >= 3
        take = min(n, 4)
        extra_rows.extend(e['observations'][k*(n-1)//(take-1)] for k in range(take))
    graph = final.suffix
    for row in extra_rows:
        label, o = read_frame(row)
        frame = (label, dict(full_image=rt.resize_image_for_policy(o['full_image'], resize),
                             wrist_image=rt.resize_image_for_policy(o['wrist_image'], resize),
                             state=o['state']))
        expected = audit('original', frame)
        got = audit('fused', frame)
        assert expected['support'] == got['support']
        assert torch.equal(expected['slots'].view(torch.int16),got['slots'].view(torch.int16))
        assert expected['actions'].tobytes()==got['actions'].tobytes()
    print('PARITY additional frames',len(extra_rows),'episodes',len(extras),flush=True)
    assert len(graph.buckets) < graph.max_buckets
    print('GRAPH', len(graph.buckets), 'shapes; allocated and reserved',
          torch.cuda.memory_allocated(), torch.cuda.memory_reserved(), flush=True)

    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    def measure(mode, index, scope):
        with use(mode):
            if scope == 'trunk':
                def start(*_, **_kwargs):
                    torch.cuda.synchronize()
                    events[0].record()
                def end(*_):
                    events[1].record()
                    events[1].synchronize()
                if mode == 'dense':
                    with wrap(policy.core, 'forward', before=start, after=end):
                        _ = read(frames[index], staged=True)
                else:
                    with wrap(policy.model, '_build_multimodal_attention', after=start), \
                         wrap(policy.head, 'predict_action', before=end):
                        _ = read(frames[index], staged=True)
                return events[0].elapsed_time(events[1])
            torch.cuda.synchronize()
            start_ns = perf_counter_ns()
            _ = read(raw_frames[index])
            torch.cuda.synchronize()
            return (perf_counter_ns() - start_ns) / 1e6

    samples = {}
    for scope in ('trunk', 'end_to_end'):
        for mode in modes:
            for ix in range(len(frames)):
                measure(mode, ix, scope)
        records = []
        for j in range(6):
            order = modes[j%3:] + modes[:j%3]
            if j >= 3:
                order = order[::-1]
            for ix in range(len(frames)):
                records.append(dict(round=j, frame=ix,
                                    ms={m:measure(m, ix, scope) for m in order}))
            snapshots.append(gpu_snapshot(a.gpu, loaded=True))
            print(scope, j+1, '/ 6', flush=True)
        samples[scope] = records

    summary = {scope:{m:stats([s['ms'][m] for s in trace]) for m in modes}
               for scope, trace in samples.items()}
    for scope, tr in samples.items():
        for m in modes:
            summary[scope][m]['paired_speedup'] = float(np.median([
                s['ms']['original']/s['ms'][m] for s in tr
            ]))
    report = dict(suite=a.suite, frames=rows, gpu_snapshots=snapshots,
                  verified_action_chunks_per_arm=dict(fused=len(extra_rows)+len(rows)), extra_rows=extra_rows, extra_episode_ids=[e['id'] for e in extras], config=CONFIG,
                  bitwise_same=['selected_original_ids', '56 action hidden states', 'processed 8x7 actions'],
                  mode_graph_buckets=len(graph.buckets),
                  shapes=[int(copied[0].shape[1]) for _,copied,_ in graph.buckets.values()],
                  gpu_bytes=dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved()),
                  first_20_validation_queries_wall_ms=cold,
                  model=selected, summary=summary, samples=samples)
    with (a.output/'report.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    if a.release_check and (len(extra_rows) + len(rows) != 89
                            or summary['trunk']['fused']['median_ms'] > 26.0):
        raise RuntimeError('Release requires 89 exact observations and trunk P50 <= 26 ms')
    if final.suffix.fallbacks or final.prefix_run.graph.fallbacks:
        raise RuntimeError('Graph fallback during release check')
    (a.output/'COMPLETE').touch(exist_ok=False)
    print('COMPLETE', summary, flush=True)


if __name__ == '__main__':
    p=parser()
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--release-check', action='store_true')
    a = p.parse_args()
    for name, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, name, value.resolve())
    run(a)
