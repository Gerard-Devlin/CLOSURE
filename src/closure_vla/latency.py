"""Measure the four policies on an isolated GPU using the same observations."""
import argparse
from contextlib import nullcontext
import json
from multiprocessing import get_context
import os
from pathlib import Path
from time import perf_counter_ns
import traceback

import numpy as np

from .benchmark import wrap
from .evaluate import load_release_weights
from .observations import read_frame, SUITES
from .timing import choose, gpu_snapshot, stats

MODES = ('dense', 'closure', 'acl_k32', 'acl_k64')


def init(a, acl):
    import torch
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.55)
    a.output = a.output/('acl' if acl else 'oft')
    a.output.mkdir()
    backend = None
    if acl:
        from .acl import make_policy
        policy = make_policy(a, timing=True)
    else:
        from .policy import Policy
        from .inference import accelerated
        policy = Policy(a)
        selected = json.loads(a.weights.read_text())['selected']
        coeff, updates = load_release_weights(policy.core, selected)
        backend = accelerated(policy.core, coeff, updates)
    return policy, backend


def worker(a, acl, pipe, rows):
    try:
        import torch
        policy, backend = init(a, acl)
        rt, cfg = policy.rt, policy.cfg
        resize = rt.get_image_resize_size(cfg)
        frames = [read_frame(r) for r in rows]

        def prepare(obs):
            return {**obs, **{key: rt.resize_image_for_policy(obs[key], resize)
                             for key in ('full_image','wrist_image')}}
        preprocessed = [(s, prepare(o)) for s, o in frames]
        process_action = rt.process_action if acl else rt._process_action
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        pipe.send(('ready', os.getpid()))

        @torch.inference_mode()
        def measure(mode, ix, scope):
            model = policy.model
            kwargs = {}
            if acl:
                cfg.patch_scorer.prune_topk = int(mode[5:])
                kwargs['patch_scorer'] = policy.scorers[mode]
            def predict(text, obs):
                chunks = rt.get_action(cfg, model, dict(obs, state=obs['state'].copy()), text,
                    processor=policy.processor, action_head=policy.head, proprio_projector=policy.proprio,
                    noisy_action_projector=policy.noise, use_film=False, **kwargs)
                return np.stack([process_action(x.copy(), cfg.model_family) for x in chunks])
            closure = mode == 'closure'
            graphs = (backend.prefix_run.graph, backend.suffix) if closure else ()
            before = sum(g.fallbacks for g in graphs), sum(len(g.buckets) for g in graphs)
            torch.cuda.synchronize()
            with backend.install(model) if closure else nullcontext():
                if scope == 'trunk':
                    # Begin immediately after the visual projector; include selector and
                    # proprio embedding. End at decoder output before vocabulary/action heads.
                    def start(*_):
                        events[0].record()
                    def end(*_):
                        events[1].record()
                    obj, name = (policy.head, 'predict_action') if closure else (policy.core, 'forward')
                    with wrap(model, '_project_vision_features', after=start), wrap(
                            obj, name, before=end if closure else None, after=None if closure else end):
                        action = predict(*preprocessed[ix])
                    events[1].synchronize()
                    ms = events[0].elapsed_time(events[1])
                else:
                    start = perf_counter_ns()
                    text, obs = frames[ix]
                    action = predict(text, prepare(obs))
                    torch.cuda.synchronize()
                    ms = (perf_counter_ns()-start)/1e6
            if action.shape != (8, 7) or not np.isfinite(action).all():
                raise RuntimeError('invalid action chunk')
            after = sum(g.fallbacks for g in graphs), sum(len(g.buckets) for g in graphs)
            sample = dict(ms=ms, fallback=after[0]!=before[0], captured=after[1]!=before[1])
            if acl:
                sample['official_llm_ms'] = model._llm_times[-1]
            return sample

        while (request := pipe.recv()) is not None:
            pipe.send(('sample', measure(*request)))
    except Exception:
        pipe.send(('error', traceback.format_exc()))
    finally:
        pipe.close()


def received(pipe, expected):
    if not pipe.poll(180):
        raise TimeoutError('latency worker did not respond')
    kind, value = pipe.recv()
    if kind != expected:
        raise RuntimeError(str(value))
    return value


def run(a):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(a.gpu) or os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID':
        raise ValueError('set CUDA_VISIBLE_DEVICES to the requested physical GPU')
    snapshots = [gpu_snapshot(a.gpu, loaded=False)]
    a.output.mkdir(parents=True, exist_ok=False)
    rows = (json.loads(a.reference.read_text())['frames'] if a.reference
            else choose(a.manifest, a.suite))
    if len(rows) != 20:
        raise ValueError('latency protocol requires exactly 20 observations')
    ctx = get_context('spawn')
    processes, connections, pids = [], [], []
    try:
        for acl in (False, True):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(a, acl, child, rows))
            proc.start()
            connections.append(parent)
            processes.append(proc)
            child.close()
            pids.append(received(parent, 'ready'))
        snapshots.append(gpu_snapshot(a.gpu, loaded=True, allowed=set(pids)))

        def measure(mode, ix, scope):
            conn = connections[mode.startswith('acl')]
            conn.send((mode, ix, scope))
            return received(conn, 'sample')

        cold = []
        for ix in range(20):
            cold.append(dict(frame=ix, **{m: measure(m, ix, 'end_to_end') for m in MODES}))
        samples = {}
        for scope in ('trunk', 'end_to_end'):
            for ix in range(20):
                for mode in MODES:
                    measure(mode, ix, scope)
            samples[scope] = records = []
            for r in range(6):
                for ix in range(20):
                    j = (r + ix) % len(MODES)
                    order = MODES[j:] + MODES[:j]
                    if r >= 3:
                        order = order[::-1]
                    records.append(dict(frame=ix, round=r, values={
                        m: measure(m, ix, scope) for m in order}))
                snapshots.append(gpu_snapshot(a.gpu, loaded=True, allowed=set(pids)))
                print(a.suite, scope, f'{r+1}/6', flush=True)
        summary = {}
        for scope, records in samples.items():
            summary[scope] = {}
            for m in MODES:
                values = [r['values'][m] for r in records]
                good = [v['ms'] for v in values if not v['fallback'] and not v['captured']]
                summary[scope][m] = dict(stats(good) if good else dict(n=0),
                    fallback_samples=sum(v['fallback'] for v in values),
                    capture_samples=sum(v['captured'] for v in values))
        summary['official_acl_llm'] = {
            m: stats([r['values'][m]['official_llm_ms'] for r in samples['end_to_end']])
            for m in MODES if m.startswith('acl')}
        (a.output/'report.json').write_text(json.dumps(dict(suite=a.suite, summary=summary,
            frames=rows, cold_queries=cold, samples=samples, gpu_snapshots=snapshots), indent=2))
        if any(summary[scope][m]['n'] != 120 for scope in samples for m in MODES):
            raise RuntimeError('incomplete warm latency protocol; inspect fallback counts')
        (a.output/'COMPLETE').touch(exist_ok=False)
    finally:
        for pipe, proc in zip(connections, processes):
            if proc.is_alive():
                try:
                    pipe.send(None)
                except (BrokenPipeError, EOFError):
                    pass
            pipe.close()
        for proc in processes:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
                proc.join()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('runtime','libero','checkpoint','weights','acl-root','acl-weights','manifest','output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--reference', type=Path)
    p.add_argument('--suite', choices=SUITES, required=True)
    p.add_argument('--gpu', type=int, required=True)
    a = p.parse_args()
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.resolve())
    run(a)
