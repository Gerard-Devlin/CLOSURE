"""Fit the per-layer rank-128 projections from a demonstration split."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from .prefix import RANK, WIDE, WIDE_COUNTS, positioned, qkv, representatives
from .records import observations, to_input, write_json
from .runtime import add_runtime_arguments, setup

def ridge(x, y, regularization=0.001):
    xm, ym = x.mean(dim=0), y.mean(dim=0)
    x = x - xm
    gram = x.T @ x / x.shape[0]
    regularization = regularization * gram.diagonal().mean().clamp_min(1e-8)
    gram.diagonal().add_(regularization)
    matrix = torch.linalg.solve(gram, x.T @ (y - ym) / x.shape[0])
    return matrix.T.contiguous(), ym - xm @ matrix


@torch.no_grad()
def fit(net, policy, split, episodes, frames_per_episode, output):
    manifest = json.loads(split.read_text())
    train = manifest['partitions']['train']
    # Stratified by task language, round-robin until reaching the episode count.
    buckets = {}
    for episode in train:
        buckets.setdefault(episode['language'], []).append(episode)
    randomized = random.Random(7)
    for bucket in buckets.values():
        randomized.shuffle(bucket)
    series = sorted(buckets.values(), key=lambda bucket: bucket[0]['language'])
    stratified = []
    for index in range(max(map(len, series))):
        stratified.extend(bucket[index] for bucket in series if index < len(bucket))
    chosen = stratified[:episodes]
    traces = [[] for _ in net.blocks]
    readouts = [[] for _ in net.blocks]
    sampled = []
    for episode in chosen:
        frames = episode['observations']
        selected = np.linspace(0, len(frames)-1, frames_per_episode, dtype=int)
        assert len(set(selected)) == frames_per_episode
        for index in selected:
            item = frames[index]
            inputs, obs = to_input(policy, observations(item['frame'], item['language']))
            hidden, valid, pos, _ = net.inputs(obs)
            capture = []
            net.prefill(hidden, valid, pos, 'dense_manual', capture)
            layer = net.core.layers[1]
            h = capture[1][0]
            _, k, v = positioned(layer.self_attn, qkv(layer, h), net.core.rotary_emb(h, pos[:, :512]))
            _, narrow = representatives(k, v, net.wide_count)
            for i, (h, o) in enumerate(capture[1:]):
                traces[i].append(h[0, narrow].cpu())
                if i + 1 < len(net.blocks):
                    readouts[i].append(o[0, narrow].cpu())
            sampled.append(dict(episode=episode['id'], step=item['step'], path=item['frame']))
            if len(sampled) % 8 == 0:
                print(f'TEACHER {len(sampled)}/{len(chosen)*frames_per_episode}', flush=True)
    write_json(output / 'fit-inputs.json', sampled)
    torch.set_float32_matmul_precision('high')
    bases = []
    latents = []
    variances = []
    for i, trace in enumerate(traces):
        h = torch.cat(trace).cuda()
        mean = h.mean(dim=0)
        centered = h - mean
        cov = centered.T @ centered / h.shape[0]
        eigenvalues, axes = torch.linalg.eigh(cov)
        basis = axes[:, -RANK:].contiguous()
        z = centered @ basis
        bases.append((mean, basis))
        latents.append(z)
        variances.append(float(eigenvalues[-RANK:].sum() / eigenvalues.sum()))
        layer = net.core.layers[i + 1]
        target = torch.cat([torch.cat(qkv(layer, part[None]), dim=-1)[0] for part in h.split(4096)])
        w, b = ridge(z, target)
        net.blocks[i].qkv.weight.copy_(w)
        net.blocks[i].qkv.bias.copy_(b)
        if i == 0:
            net.encoder.weight.copy_(basis.T)
            net.encoder.bias.copy_(-mean @ basis)
        print(f'FIT READOUT {i+1}/{len(traces)} explained={variances[-1]:.4f}', flush=True)
    for i, block in enumerate(net.blocks[:-1]):
        layer = net.core.layers[i + 1]
        projection = layer.self_attn.o_proj.weight.T @ bases[i + 1][1]
        block.attention_projection.copy_(projection)
        attention = torch.cat(readouts[i]).cuda() @ projection
        features = torch.cat((latents[i], attention), dim=-1)
        w, b = ridge(features, latents[i+1] - latents[i], 0.003)
        block.advance.weight.copy_(w)
        block.advance.bias.copy_(b)
    torch.set_float32_matmul_precision('highest')
    torch.save({
        'weights': net.state_dict(),
        'wide_count': net.wide_count,
        'bases': [(m.cpu(), b.cpu()) for m, b in bases],
        'fit_episodes': len(chosen), 'fit_observations': len(sampled),
        'explained_variance': variances
    }, output / 'closure.pt')
    print('FIT COMPLETE', len(chosen), len(sampled), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_arguments(parser)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--wide-count", type=int, choices=WIDE_COUNTS, default=WIDE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    net, policy, _ = setup(args.backbone, args.base_checkpoint, wide_count=args.wide_count)
    fit(net, policy, args.split, args.episodes, args.frames, args.output)


if __name__ == "__main__":
    main()
