"""Evaluate native OFT or CLOSURE on an explicit LIBERO episode plan."""
import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .observations import SUITES
from .runtime import sha256


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read_episode_plan(path, suite, full):
    if path:
        plan = json.loads(path.read_text())
        if plan['suite'] != suite or plan['seed'] != 7:
            raise ValueError('episode plan requires the selected suite and seed 7')
        pairs = [(int(row['task']), int(row['state'])) for row in plan['episodes']]
    else:
        plan = {}
        pairs = [(t, s) for t in range(10) for s in range(50)]
    canonical = [(t, s) for t in range(10) for s in range(50)]
    if not pairs or len(set(pairs)) != len(pairs) or any(x not in canonical for x in pairs):
        raise ValueError('invalid or duplicate LIBERO episode')
    if full and pairs != canonical:
        raise ValueError('full evaluation requires all 500 official states in order')
    return plan, pairs


def load_release_weights(core, selected):
    from .weights import load_trained
    for key in ('coefficients', 'updates', 'report'):
        if sha256(selected[key]) != selected[key + '_sha256']:
            raise ValueError(f'selected {key} failed SHA-256 verification')
    return load_trained(core, *(selected[k] for k in ('coefficients', 'updates', 'report')),
                        selected.get('arm', 'read_action'))


def _run(a, plan, pairs):
    import torch
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.55)

    if a.method.startswith('acl'):
        from .acl import make_policy
        policy = make_policy(a)
        backend = None
        use = lambda: nullcontext()
        eager = use
    else:
        from .policy import Policy
        from .weights import use_shared_oft
        policy = Policy(a)
        backend = None
        if a.method == 'closure':
            selected = json.loads(a.weights.read_text()) if a.weights else plan['selected']
            if 'selected' in selected:
                if selected.get('suite', a.suite) != a.suite:
                    raise ValueError('weight manifest suite mismatch')
                selected = selected['selected']
            coeff, updates = load_release_weights(policy.core, selected)
            eager = lambda: use_shared_oft(policy.model, coeff, updates)
            if a.backend == 'accelerated':
                from .inference import accelerated
                backend = accelerated(policy.core, coeff, updates)
            use = (lambda: backend.install(policy.model)) if backend else eager
        else:
            use = lambda: nullcontext()
            eager = use

    from libero.libero import benchmark
    rt, cfg = policy.rt, policy.cfg
    suite = benchmark.get_benchmark_dict()[a.suite]()
    resize = rt.get_image_resize_size(cfg)
    official_get_action = rt.get_action
    if a.record_inputs:
        (a.output/'observations').mkdir()
    query_log, episode_log = a.output/'queries.jsonl', a.output/'episodes.jsonl'
    with episode_log.open('x', buffering=1) as ep_out, query_log.open('x', buffering=1) as q_out:
        env = None
        prior_task = None
        try:
            for task, state in pairs:
                if task != prior_task:
                    if env is not None:
                        env.close()
                        env = None
                    states = suite.get_task_init_states(task)
                    env, language = rt.get_libero_env(suite.get_task(task), cfg.model_family,
                                                        resolution=cfg.env_img_res)
                    prior_task = task
                initial_state = states[state]
                init_hash = array_hash(np.asarray(initial_state))
                count = 0
                start = time.monotonic()

                def audited(c, model, obs, text, **kwargs):
                    nonlocal count
                    keys = ('full_image', 'wrist_image', 'state')
                    tensor_hashes = {k: array_hash(obs[k]) for k in keys}
                    def call():
                        return official_get_action(c, model, {k: v.copy() if k in keys else v
                                                               for k, v in obs.items()}, text, **kwargs)
                    with use():
                        output = call()
                    actions = np.stack(output)
                    if actions.shape != (8, 7) or not np.isfinite(actions).all():
                        raise RuntimeError('policy did not emit one finite eight-step action chunk')
                    record = dict(task=task, state=state, initial_sha256=init_hash, query=count,
                                  inputs=tensor_hashes, prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                  action_sha256=array_hash(actions))
                    if a.shadow:
                        with eager():
                            shadow = np.stack(call())
                        record['shadow_sha256'] = array_hash(shadow)
                        if (actions.dtype, actions.tobytes()) != (shadow.dtype, shadow.tobytes()):
                            np.savez_compressed(a.output/'first_disagreement.npz',
                                                **{k: obs[k] for k in keys}, instruction=text,
                                                fast=actions, eager=shadow)
                            (a.output/'first_disagreement.json').write_text(json.dumps(record, indent=2))
                            raise RuntimeError(f'same-observation action mismatch: {task}/{state}/{count}')
                    if a.record_inputs:
                        path = a.output/'observations'/f'{task:02d}-{state:02d}-{count:04d}.npz'
                        np.savez_compressed(path, **{k: obs[k] for k in keys},
                                            instruction=text, actions=actions)
                        record['observation'] = str(path.relative_to(a.output))
                    q_out.write(json.dumps(record) + '\n')
                    count += 1
                    return output

                rt.get_action = audited
                try:
                    with torch.inference_mode():
                        if a.method.startswith('acl'):
                            from .acl import run_episode
                            success = run_episode(policy, env, language, resize, initial_state)
                        else:
                            success = rt._run_one_episode(cfg, env, language, policy.model,
                                resize, policy.processor, policy.head, policy.proprio, policy.noise,
                                initial_state, None)
                finally:
                    rt.get_action = official_get_action
                if not count:
                    raise RuntimeError('episode returned without a policy query')
                elapsed = time.monotonic()-start
                ep_out.write(json.dumps(dict(task=task, state=state, success=bool(success),
                    initial_sha256=init_hash, query_count=count, seconds=elapsed))+'\n')
                print('EPISODE', a.method, a.backend, a.suite, task, state, int(success), count,
                      f'{elapsed:.2f}s', flush=True)
        finally:
            if env is not None:
                env.close()
    if backend:
        (a.output/'graph.json').write_text(json.dumps(dict(
            prefix_fallbacks=backend.prefix_run.graph.fallbacks, suffix_fallbacks=backend.suffix.fallbacks)))
    (a.output/'COMPLETE').touch(exist_ok=False)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('runtime', 'libero', 'checkpoint', 'output'):
        p.add_argument('--'+name, required=True, type=Path)
    for name in ('plan', 'weights', 'acl-root', 'acl-weights'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--suite', choices=SUITES, default='libero_spatial')
    p.add_argument('--method', choices=('closure','dense','acl_k32','acl_k64'), default='closure')
    p.add_argument('--backend', choices=('accelerated','eager'), default='accelerated')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--shadow', action='store_true')
    p.add_argument('--record-inputs', action='store_true', help='Keep query observations for paired diagnosis')
    return p


def main():
    p = parser()
    a = p.parse_args()
    for name, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, name, value.resolve())
    if a.shadow and (a.method, a.backend) != ('closure','accelerated'):
        p.error('shadow comparison requires accelerated CLOSURE')
    plan, pairs = read_episode_plan(a.plan, a.suite, not a.plan and not a.smoke)
    if a.smoke:
        pairs = pairs[:1]
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output/'protocol.json').write_text(json.dumps(dict(method=a.method, backend=a.backend,
        suite=a.suite, seed=7, shadow=a.shadow, planned=len(pairs))))
    _run(a, plan, pairs)


if __name__ == '__main__':
    main()
