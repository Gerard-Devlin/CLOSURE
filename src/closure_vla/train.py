"""Two-rank training per OFT checkpoint with shared native teacher caches."""
import argparse
from collections import defaultdict
from datetime import timedelta
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .latent import affine
from .training_batches import batches, enter, inference, objective
from .runtime import sha256
from .observations import SUITES
from .ridge import RidgeStats
from .pca import fit_pca
from .readout import NarrowResidual
from .policy import Policy, average


def read_caches(manifest, paths):
    plan = json.loads(manifest.read_text())
    identity = {(part, e['id'], row['step']): row['input_sha256']
                for part, episodes in plan['partitions'].items()
                for e in episodes for row in e['observations']}
    result = {'train': [], 'dev': []}
    for path in paths:
        info = json.loads((path/'report.json').read_text())
        if (not (path/'COMPLETE').is_file() or info['smoke'] or info['manifest_sha256'] != sha256(manifest)
            or info['suite'] != plan['suite']):
            raise ValueError('cache provenance mismatch')
        rows = [json.loads(line) for line in (path/'samples.jsonl').open()]
        if len(rows) != info['samples']:
            raise ValueError('cache count mismatch')
        for row in rows:
            key = row['split'], row['episode'], row['step']
            if identity.pop(key, None) != row['input_sha256'] or Path(row['teacher_path']).stat().st_size != row['bytes']:
                raise ValueError(f'cache identity or byte count mismatch: {key}')
            result[key[0]].append(row)
    if identity:
        raise ValueError('cache does not cover full locked dataset')
    return plan, result


def groups(rows):
    outcome = defaultdict(list)
    for row in rows:
        outcome[row['sequence']].append(row)
    return [outcome[i] for i in sorted(outcome)]


def make_schedule(rows, local, ranks, rank, seed, window, layers=32):
    rng = np.random.default_rng(seed)
    chunks = []
    width = local * ranks
    for group in groups(rows):
        for offset in range(0, len(group), width):
            if offset == 0:
                order = rng.permutation(len(group))
            chunks.append([group[int(i)] for i in order[offset:offset+width]])
    for index in rng.permutation(len(chunks)):
        global_rows = chunks[index]
        picked = global_rows[rank::ranks]
        first = int(rng.integers(1, layers-window))
        # A padded rank must enter the same collective but contribute zero gradient.
        yield (picked or global_rows[:1], (first, first+window), first,
               ranks*len(picked)/len(global_rows), len(global_rows))


def local_batches(rows, bs, *, teacher=False):
    for group in groups(rows):
        for j in range(0, len(group), bs):
            yield group[j:j+bs], (0, 31) if teacher else None


@torch.no_grad()
def evaluate(policy, rows, bs, coeff, updates):
    metrics = []
    for _, batch in batches(local_batches(rows, bs)):
        preds = inference(policy, batch, coeff, updates)
        metrics.extend(policy.measure(p, a) for p, a in zip(preds, batch.action.cpu().numpy()))
    return average(metrics)


@torch.no_grad()
def fit(policy, rows, bs, rank, world, log):
    core = policy.core
    layer = core.layers[1]
    device = next(core.parameters()).device
    coeff = dict(encoder=(torch.empty(core.config.hidden_size, 128, device=device),
                          torch.empty(128, device=device)))
    if rank == 0:
        by_lang = defaultdict(list)
        seen = set()
        for r in sorted(rows, key=lambda r: hashlib.sha256(
                f'{r["episode"]}/{r["step"]}'.encode()).digest()):
            if r['episode'] not in seen:
                by_lang[r['language']].append(r)
                seen.add(r['episode'])
        sample = [r for j in range(4) for g in by_lang.values() for r in g[j:j+1]][:40]
        frames = []
        for row in sample:
            p = torch.load(row['teacher_path'], map_location='cpu', weights_only=True, mmap=True)
            frames.append(SimpleNamespace(teacher=p['prefix'][None].to(device),
                                          ids=SimpleNamespace(narrow=p['omitted'].to(device))))
        enc, b, *_ = fit_pca(layer, frames, (128,))
        z = torch.cat([affine(layer.input_layernorm(
                f.teacher.index_select(1, f.ids.narrow)).float(), (enc, b)) for f in frames], dim=1)
        scale = z.flatten(0, 1).std(0, unbiased=False).clamp_min(1e-4)
        coeff['encoder'][0].copy_(enc/scale)
        coeff['encoder'][1].copy_(b/scale)
        log(dict(stage='encoder', episodes=len(sample)))
    for x in coeff['encoder']:
        dist.broadcast(x, 0)
    gen = torch.Generator().manual_seed(91736)
    coeff['observation'] = (torch.randn(core.config.hidden_size, 128, generator=gen)
                            / core.config.hidden_size**.5).to(device=device, dtype=torch.bfloat16)
    widths = lambda l: [getattr(l.self_attn, f'{p}_proj') for p in ('q', 'k', 'v')]
    stats = [RidgeStats(128, sum(x.out_features for x in widths(layer)), device) for layer in core.layers[1:]]
    local = rows[rank::world]
    for i, (_, batch) in enumerate(batches(local_batches(local, bs, teacher=True)), 1):
        _, z = enter(core, batch, coeff)
        for j, layer in enumerate(core.layers[1:]):
            x = layer.input_layernorm(batch.target[:, j])
            stats[j].add(z, torch.cat([p(x) for p in widths(layer)], -1))
        if i % 20 == 0:
            log(dict(stage='refit', local_batches=i, rank=rank))
    coeff['layers'] = []
    for s in stats:
        n = torch.tensor(s.n, device=device, dtype=torch.int64)
        dist.all_reduce(n)
        s.n = int(n)
        if s.n != len(rows)*448:
            raise ValueError('refit did not use exactly all training observations')
        for attr in ('x', 'y', 'xx', 'xy'):
            dist.all_reduce(getattr(s, attr))
        coeff['layers'].append(dict(static=s.solve(.03, torch.bfloat16)))
    return coeff


class Student(nn.Module):
    def __init__(self, policy, coeff):
        super().__init__()
        self.policy, self.coeff = policy, coeff
        self.updates = nn.ModuleList([NarrowResidual(128) for _ in range(len(policy.core.layers)-2)])

    def forward(self, batch, first, window, action):
        return objective(self.policy, batch, self.coeff, self.updates, first, window, action)


def save(path, value):
    with path.open('xb') as f:
        torch.save(value, f)


def state_cpu(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def train(a, rank, world):
    if world != 2:
        raise ValueError('the full run expects two independent GPUs per suite')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.40)
    plan, cases = read_caches(a.manifest, a.cache)
    if plan['suite'] != a.suite:
        raise ValueError('checkpoint suite does not match manifest')
    if a.smoke:
        cases = {'train': max(groups(cases['train']), key=len)[:8], 'dev': cases['dev'][:4]}
    a.output.mkdir(parents=True, exist_ok=True)
    output, a.output = a.output, a.output / f'rank-{rank}'
    a.output.mkdir(exist_ok=False)
    policy = Policy(a)
    torch.manual_seed(700)
    started = time.monotonic()
    with (output/f'train-rank{rank}.jsonl').open('x') as f:
        def log(row):
            entry = dict(row, seconds=time.monotonic()-started)
            f.write(json.dumps(entry, allow_nan=False)+'\n')
            f.flush()
            print(json.dumps(entry, allow_nan=False), flush=True)

        coeff = fit(policy, cases['train'], a.batch, rank, world, log)
        static_path = output/'static_coefficients.pt'
        if rank == 0:
            save(static_path, coeff)
            initial = evaluate(policy, cases['dev'], a.batch, coeff, None)
            log(dict(stage='static', dev=initial))
        student = Student(policy, coeff).cuda()
        ddp = DistributedDataParallel(student, device_ids=[0], find_unused_parameters=True,
                                       broadcast_buffers=False, gradient_as_bucket_view=True)
        opt = torch.optim.AdamW(student.parameters(), lr=.0004, fused=True)
        selected = None
        for stage, window in enumerate((1, 4, 8, 30, 30)):
            action = stage == 4
            if action:
                opt = torch.optim.AdamW(student.parameters(), lr=.0002, fused=True)
                if rank == 0:
                    best = evaluate(policy, cases['dev'], a.batch, coeff, student.updates)
                    selected = dict(metrics=best, epoch=0, state=state_cpu(student.updates))
            for epoch in range(1, a.epochs+1):
                epoch_start = time.monotonic()
                n, count = 0, 0
                losses = torch.zeros(2, device='cuda')
                schedule = make_schedule(cases['train'], a.batch, world, rank, 9000+100*stage+epoch,
                                         window)
                for spec, batch in batches(schedule):
                    count += 1
                    _, _, first, weight, real = spec
                    n += real
                    opt.zero_grad(set_to_none=True)
                    loss, read = ddp(batch, first, window, action)
                    (loss*weight).backward()
                    grad = torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
                    opt.step()
                    losses += torch.stack((loss.detach(), read))*weight*real
                    if count % 40 == 0:
                        log(dict(stage=stage, window=window, epoch=epoch, steps=count, samples=n,
                            grad=float(grad), peak_gib=torch.cuda.max_memory_allocated()/2**30))
                if n != len(cases['train']):
                    raise ValueError('distributed epoch did not cover all observations')
                dist.all_reduce(losses)
                samples_per_sec = n/(time.monotonic()-epoch_start)
                if rank == 0:
                    dev = evaluate(policy, cases['dev'], a.batch, coeff, student.updates)
                    log(dict(stage=stage, action=action, window=window, epoch=epoch, steps=count,
                             effective_samples=n, examples_per_second=samples_per_sec,
                             loss=float(losses[0]/(n*world)), read=float(losses[1]/(n*world)), dev=dev))
                    if action and dev['mae'] < selected['metrics']['mae']:
                        selected = dict(metrics=dev, epoch=epoch, state=state_cpu(student.updates))
                dist.barrier()
        if rank == 0:
            updates_path = output/'residual_updates.pt'
            save(updates_path, {'read_action': selected.pop('state')})
            with (output/'report.json').open('x') as g:
                json.dump(dict(phase='train', suite=a.suite, world=world, batch_per_gpu=a.batch,
                    epochs=a.epochs, train_frames=len(cases['train']), counts=plan['counts'], smoke=a.smoke,
                    manifest_sha256=sha256(a.manifest), frozen_backbone=True,
                    rank=128, wide_visual_tokens=64, total_visual_attention_positions=512,
                    coefficients=str(static_path), source_coefficients_sha256=sha256(static_path),
                    updates=str(updates_path), updates_sha256=sha256(updates_path), static_dev=initial,
                    selection={'read_action': dict(best_dev_mae=selected['metrics']['mae'],
                                                   **selected)}), g, indent=2, allow_nan=False)
    dist.barrier()
    (a.output/'COMPLETE').touch(exist_ok=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('runtime', 'libero', 'checkpoint', 'output', 'manifest'):
        p.add_argument('--'+name, required=True, type=Path)
    p.add_argument('--cache', nargs=2, type=Path, required=True)
    p.add_argument('--suite', choices=SUITES, required=True)
    p.add_argument('--batch', type=int, choices=(1, 2, 4, 8, 12, 16), required=True)
    p.add_argument('--epochs', type=int, required=True)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    for name, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, name, value.resolve())
    a.cache = [path.resolve() for path in a.cache]
    if a.epochs <= 0:
        p.error('positive number of epochs required')
    dist.init_process_group(backend='nccl', timeout=timedelta(minutes=12))
    try:
        train(a, dist.get_rank(), dist.get_world_size())
    finally:
        dist.destroy_process_group()

