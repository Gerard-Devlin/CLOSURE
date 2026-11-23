import argparse
import os
import json
from pathlib import Path
import torch
import numpy as np
from .timing import gpu_snapshot
from .weights import load_trained
from .runtime import sha256
from .observations import read_frame
from .policy import Policy

def prepare(a):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(a.gpu)
    assert os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID'
    before = gpu_snapshot(a.gpu, loaded=False)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(.55)
    plan = json.loads(a.plan.read_text())
    selected = plan['selected']
    assert plan['suite'] == a.suite and plan['protocol']['full_evaluation']
    for k in ('coefficients', 'updates', 'report'):
        assert sha256(Path(selected[k])) == selected[k + '_sha256']
    rows = json.loads(a.reference.read_text())['frames']
    assert len(rows) == 20
    a.output.mkdir(parents=True, exist_ok=False)
    policy = Policy(a)
    rt, cfg = policy.rt, policy.cfg
    coeff, updates = load_trained(policy.core, selected['coefficients'], selected['updates'],
                                  selected['report'], selected['arm'])
    resize = rt.get_image_resize_size(cfg)
    frames = []
    for row in rows:
        label, o = read_frame(row)
        frames.append((label, dict(full_image=rt.resize_image_for_policy(o['full_image'], resize),
                                   wrist_image=rt.resize_image_for_policy(o['wrist_image'], resize),
                                   state=o['state'])))
    return policy, coeff, updates, rows, frames, selected, before


def predict(policy, frame, post=False):
    label, obs = frame
    rt, cfg = policy.rt, policy.cfg
    out = rt.get_action(cfg, policy.model, dict(obs, state=obs['state'].copy()), label,
                        processor=policy.processor, action_head=policy.head,
                        proprio_projector=policy.proprio, noisy_action_projector=policy.noise,
                        use_film=False)
    if post:
        return np.stack([rt._process_action(np.array(u, copy=True), cfg.model_family) for u in out])
    return np.stack(out)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('runtime','libero','checkpoint','plan','output','reference'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--suite', default='libero_spatial')
    return p

