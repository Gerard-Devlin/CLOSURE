"""Batched training operators; preserve per-sample positions and native OFT math."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from .latent import affine
from .model import attention, from_heads, to_heads, wide_tail


def gather(h, ids):
    shape = (len(ids),) + (1,) * (h.ndim - 3) + (ids.shape[1], 1)
    return h.gather(-2, ids.reshape(shape).expand(*h.shape[:-2], ids.shape[1], h.shape[-1]))


def merge(wide, narrow, ids):
    shape = (*wide.shape[:-2], ids.wide.shape[1]+ids.omitted.shape[1], wide.shape[-1])
    result = wide.new_empty(shape)
    for idx, value in ((ids.wide, wide), (ids.omitted, narrow)):
        result.scatter_(-2, idx[:, None, :, None].expand_as(value), value)
    return result


def project(layer, h, pos, readout=None, *, kv_only=False):
    a = layer.self_attn
    if readout is None:
        x = layer.input_layernorm(h)
        k, v = a.k_proj(x), a.v_proj(x)
        q = k if kv_only else a.q_proj(x)
    else:
        q, k, v = affine(h, readout).split((a.q_proj.out_features, a.k_proj.out_features,
                                             a.v_proj.out_features), -1)
    q = to_heads(q, a.num_key_value_heads if kv_only else a.num_heads, a.head_dim)
    k, v = (to_heads(x, a.num_key_value_heads, a.head_dim) for x in (k, v))
    q, k = apply_rotary_pos_emb(q, k, *a.rotary_emb(v, pos))
    return q, k, v


def enter(core, batch, coeff):
    x = core.layers[1].input_layernorm(gather(batch.prefix, batch.omitted))
    return gather(batch.prefix, batch.wide), affine(x.float(), coeff['encoder'])


def block(layer, h, z, batch, coeff, update, i, *, supervise=False, advance=True):
    wide = project(layer, h, batch.wide)
    narrow = project(layer, z, batch.omitted, coeff['layers'][i-1]['static'])
    q, k, v = [merge(w, n, batch) for w, n in zip(wide, narrow)]
    out = attention(layer, q, k, v, batch.bias)
    read = gather(out, batch.wide)
    loss = None
    if supervise:
        with torch.no_grad():
            target = batch.target[:, i-1-batch.target_start]
            _, tk, tv = project(layer, target, batch.omitted, kv_only=True)
            teacher = gather(attention(layer, q, merge(wide[1], tk, batch),
                                       merge(wide[2], tv, batch), batch.bias), batch.wide).float()
        loss = ((read.float()-teacher).square().sum((1, 2, 3))
                / teacher.square().sum((1, 2, 3)).clamp_min(1e-8)).mean()
    h = wide_tail(layer, h, read)
    if advance and update is not None:
        observation = (from_heads(gather(out, batch.omitted)).to(coeff['observation'].dtype)
                       @ coeff['observation']).float()
        z = update(z, observation)
    return h, z, loss


def normalized_actions(policy, h):
    return policy.head.predict_action(policy.core.norm(h)[:, -57:-1]).float()


@torch.no_grad()
def inference(policy, batch, coeff, updates):
    h, z = enter(policy.core, batch, coeff)
    for i, layer in enumerate(policy.core.layers[1:], 1):
        update = updates[i-1] if updates is not None and i <= len(updates) else None
        h, z, _ = block(layer, h, z, batch, coeff, update, i)
    normalized = normalized_actions(policy, h).cpu().numpy()
    return [policy.model._unnormalize_actions(row, policy.cfg.unnorm_key) for row in normalized]


def objective(policy, batch, coeff, updates, first, window, action):
    core = policy.core
    with torch.no_grad():
        h, z = enter(core, batch, coeff)
        for i in range(1, first):
            h, z, _ = block(core.layers[i], h, z, batch, coeff, updates[i-1], i)
    losses = []
    last = first+window
    for i in range(first, last+1):
        h, z, read = block(core.layers[i], h, z, batch, coeff, updates[i-1] if i < last else None, i,
                           supervise=i > first, advance=i < last)
        if read is not None:
            losses.append(read)
    read = torch.stack(losses).mean()
    if not action:
        return read, read.detach()
    pred = normalized_actions(policy, h)
    pred = torch.where(policy.action_mask, .5*(pred+1)*policy.span+policy.low, pred)
    error = pred-batch.action
    mae = error.abs().mean()
    prefix = error[..., :3].cumsum(1).abs().mean()
    sign = torch.where(batch.action[..., 6] >= .5, 1., -1.)
    grip = F.relu(.05-sign*(pred[..., 6]-.5)).mean()
    return read + mae + .25*prefix + .05*grip, read.detach()


def load_rows(rows, target_slice, *, pinned=True):
    items = [torch.load(r['teacher_path'], map_location='cpu', weights_only=True, mmap=True) for r in rows]
    batch = {}
    for kind in ('prefix', 'wide', 'omitted', 'last_mask', 'target', 'action'):
        if kind == 'target':
            if target_slice is None:
                continue
            a, b = target_slice
            values = [value[kind][a:b] for value in items]
        else:
            values = [value[kind] for value in items]
            if all(v is None for v in values):
                continue
            if any(v is None for v in values):
                raise ValueError('different native attention formats inside batch')
        shape = (len(values), *values[0].shape)
        batch[kind] = torch.stack(values, out=torch.empty(shape, dtype=values[0].dtype, pin_memory=pinned))
    return batch


def transfer(cpu, target_slice, *, stream=None):
    def send():
        data = {name: value.to('cuda', non_blocking=True) for name, value in cpu.items()}
        mask = data.pop('last_mask', None)
        n = data['prefix'].shape[1]
        if mask is not None:
            mask = F.pad(mask, (0, (-n) % 8))[:, :n]
            mask = mask[:, None, None, :].expand(-1, 1, n, -1)
        return SimpleNamespace(**data, bias=mask, target_start=0 if target_slice is None else target_slice[0])
    if stream is None:
        return send()
    with torch.cuda.stream(stream):
        return send()


def batches(schedule):
    """Prefetch and copy the next batch on a separate stream from model work."""
    schedule = iter(schedule)
    stream = torch.cuda.Stream()
    with ThreadPoolExecutor(max_workers=1) as pool:
        def pending():
            spec = next(schedule, None)
            return None if spec is None else (spec, pool.submit(load_rows, spec[0], spec[1]))
        def move(item):
            spec, cpu = item
            return spec, transfer(cpu.result(), spec[1], stream=stream)
        item = pending()
        if item is None:
            return
        current = move(item)
        future = pending()
        main = torch.cuda.current_stream()
        while True:
            main.wait_stream(stream)
            spec, device = current
            for t in vars(device).values():
                if isinstance(t, torch.Tensor):
                    t.record_stream(main)
            yield spec, device
            if future is None:
                break
            current = move(future)
            future = pending()

