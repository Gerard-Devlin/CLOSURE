"""Adapter for the unmodified author's VLA-ACL policy.

An ACL worker imports a distinct upstream checkout. It must not import OFT's
experiments or prismatic packages from a different checkout in the same process.
"""
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import json
import os
import subprocess
import sys

from .runtime import configure_libero, make_checkpoint_view, sha256, runtime_environment


def make_policy(a, *, timing=False):
    if a.acl_root is None or a.acl_weights is None:
        raise ValueError('official ACL evaluation requires --acl-root and --acl-weights')
    root = a.acl_root
    lock = json.loads(Path(__file__).with_name('checkpoints.lock.json').read_text())['acl']
    revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                                       text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain',
                                     '--untracked-files=no'], text=True).strip()
    if revision != lock['source_revision'] or dirty:
        raise RuntimeError('use the pinned, unmodified official ACL checkout')
    source = root/'src/openvla-oft'
    runtime_environment(a.output)
    configure_libero(a.libero, a.output)
    checkpoint = make_checkpoint_view(a.checkpoint, a.output)
    sys.path[:0] = [str(source), str(a.libero)]
    os.chdir(source)
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    import torch
    from experiments.robot.libero import run_libero_eval as official
    if not Path(official.__file__).resolve().is_relative_to(source):
        raise RuntimeError('unexpected ACL runtime import')

    k = 0 if timing else int(a.method[5:])
    cfg = official.GenerateConfig(pretrained_checkpoint=str(checkpoint),
                                  task_suite_name=a.suite, seed=7)

    def scorer_file(k):
        name = f'scorer-{a.suite.replace("_", "-")}-k{k}.pt'
        weight = a.acl_weights/name
        if sha256(weight) != lock['sha256'][name]:
            raise ValueError(f'official ACL weight failed SHA-256 verification: {name}')
        return str(weight)

    if k:
        cfg.patch_scorer.enabled = True
        cfg.patch_scorer.prune_topk = k
        cfg.patch_scorer.checkpoint = scorer_file(k)
    official.validate_config(cfg)
    official.set_seed_everywhere(cfg.seed)
    model, head, proprio, noise, scorer, processor = official.initialize_model(cfg)
    official.check_unnorm_key(cfg, model)
    if {p.dtype for p in model.parameters()} != {torch.bfloat16}:
        raise RuntimeError('official ACL comparison requires BF16')
    scorers = {}
    if timing:
        for kk in (32, 64):
            cfg.patch_scorer.prune_topk = kk
            cfg.patch_scorer.checkpoint = scorer_file(kk)
            scorers[f'acl_k{kk}'] = official.get_patch_scorer(cfg, model)
    return SimpleNamespace(rt=official, cfg=cfg, model=model, core=model.language_model.model,
                           head=head, proprio=proprio, noise=noise, processor=processor,
                           scorer=scorer, scorers=scorers)


def run_episode(policy, env, instruction, resize, initial):
    """Official observation, action and reset functions without video or swallowed errors."""
    rt, cfg = policy.rt, policy.cfg
    env.reset()
    obs = env.set_init_state(initial)
    queued = deque(maxlen=cfg.num_open_loop_steps)
    for step in range(rt.TASK_MAX_STEPS[cfg.task_suite_name]+cfg.num_steps_wait):
        if step < cfg.num_steps_wait:
            obs, _, _, _ = env.step(rt.get_libero_dummy_action(cfg.model_family))
            continue
        observation, _ = rt.prepare_observation(obs, resize)
        if not queued:
            queued.extend(rt.get_action(cfg, policy.model, observation, instruction,
                processor=policy.processor, action_head=policy.head, proprio_projector=policy.proprio,
                noisy_action_projector=policy.noise, use_film=cfg.use_film, patch_scorer=policy.scorer))
        action = rt.process_action(queued.popleft(), cfg.model_family)
        obs, _, done, _ = env.step(action.tolist())
        if done:
            return True
    return False
