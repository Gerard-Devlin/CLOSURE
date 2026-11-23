"""Inference-only candidate: preserve token identity, state, and numerical kernels."""
from contextlib import contextmanager
from types import MethodType

import torch
from transformers.models.llama.modeling_llama import rotate_half

from .latent import narrow_qkv, read_context
from .model import (Positions, attention, merge_rows, native_attention_mask, native_qkv,
                     query_mask, to_heads, wide_tail)
from .selector import online_support, visual_representatives
from .readout import entrance_state, shared_suffix


def gpu_support(layer, prefix, pos):
    a = layer.self_attn
    x = layer.input_layernorm(prefix)
    # Same full-shape K and V projections and RoPE formula. Q from the probe
    # never enters the selector or the layer update.
    k = to_heads(a.k_proj(x), a.num_key_value_heads, a.head_dim)
    v = to_heads(a.v_proj(x), a.num_key_value_heads, a.head_dim)
    cos, sin = a.rotary_emb(v, pos[None])
    k = (k * cos.unsqueeze(1)) + (rotate_half(k) * sin.unsqueeze(1))
    flat = lambda t: t[0, :, 1:513, :].transpose(0, 1).flatten(1)
    return visual_representatives(flat(k), flat(v), 64)


def gpu_positions(pos, support):
    # Selector guarantees sorted unique original entries. Fixed sizes avoid
    # dynamic compaction and the device-to-host conversion after FP32 eigh.
    assert pos.numel() >= 571 and support.shape == (64,)
    wide = torch.cat((pos[:1], support, pos[513:]))
    visual = pos[1:513]
    missing = torch.ones_like(visual, dtype=torch.bool)
    missing.scatter_(0, support-1, False)
    narrow = torch.where(missing, visual, pos.numel()).sort().values[:448]
    return Positions(pos, wide, narrow)


def layout_suffix(core, prefix, ids, mask, coeff, updates):
    h, z = entrance_state(core, prefix, ids, coeff)
    # Every layer uses the same last-row visibility in this fixed OFT path.
    bias = query_mask(mask, ids.native, ids.native, len(ids.native))
    for i in range(1, len(core.layers)):
        layer = core.layers[i]
        wide = native_qkv(layer, h, ids.wide)
        narrow = narrow_qkv(layer, z, ids, coeff['layers'][i-1]['static'], wide[0].dtype)
        q, k, v = (merge_rows(w, n, ids) for w, n in zip(wide, narrow))
        out = attention(layer, q, k, v, bias)
        h = wide_tail(layer, h, out.index_select(-2, ids.wide))
        if i <= len(updates):
            z = updates[i-1](z, read_context(out, ids, coeff['observation']))
    return h


class GraphSuffix:
    """Capture the GPU suffix only; the original selector stays outside the graph."""
    def __init__(self, forward, max_buckets=12):
        self.forward = forward
        self.buckets = {}
        self.max_buckets = max_buckets
        self.fallbacks = 0

    def __call__(self, prefix, ids, mask):
        tensors = (prefix, ids.native, ids.wide, ids.narrow) + (() if mask is None else (mask,))
        key = tuple((t.shape, t.stride(), t.dtype, t.device) for t in tensors)
        if key not in self.buckets:
            if len(self.buckets) >= self.max_buckets:
                self.fallbacks += 1
                return self.forward(prefix, ids, mask)
            # Separate static copies avoid retaining views of past observations.
            copied = tuple(t.clone(memory_format=torch.preserve_format) for t in tensors)
            p, n, w, r, *m = copied
            static_ids = Positions(n, w, r)
            static_mask = m[0] if m else None
            current = torch.cuda.current_stream()
            side = torch.cuda.Stream()
            side.wait_stream(current)
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.forward(p, static_ids, static_mask)
            current.wait_stream(side)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                out = self.forward(p, static_ids, static_mask)
            self.buckets[key] = graph, copied, out
        graph, copied, out = self.buckets[key]
        for dst, src in zip(copied, tensors):
            dst.copy_(src)
        graph.replay()
        return out


class Candidate:
    def __init__(self, core, coeff, updates, *, layout, graph):
        self.layout = layout
        self.prefix_run = None
        self.joint_backend = None
        self.core = core
        suffix = layout_suffix if layout else shared_suffix

        def forward(prefix, ids, mask):
            return core.norm(suffix(core, prefix, ids, mask, coeff, updates))[:, -57:-1]
        self.suffix = GraphSuffix(forward) if graph else forward

    @contextmanager
    def install(self, model, trace=None):
        name = '_regression_or_discrete_prediction'
        assert name not in vars(model)
        core = self.core

        def regression(this, input_embeddings, all_actions_mask, projected_patch_embeddings,
                       attention_mask, labels, NUM_PATCHES, NUM_PROMPT_TOKENS, action_head=None):
            assert action_head is not None and input_embeddings.shape[0]==1 and NUM_PATCHES==513
            emb, am = this._build_multimodal_attention(
                input_embeddings * ~all_actions_mask.unsqueeze(-1), projected_patch_embeddings, attention_mask)
            n = emb.shape[1]
            assert 1 + NUM_PATCHES + NUM_PROMPT_TOKENS == n - 57
            pos = torch.arange(n, device=emb.device)
            mask = native_attention_mask(core, emb, am, pos)
            if self.joint_backend is not None:
                slots,support = self.joint_backend(emb,pos,mask)
            else:
                if self.prefix_run is not None:
                    assert self.layout
                    prefix, support = self.prefix_run(emb, pos, mask)
                else:
                    prefix = core.layers[0](emb, attention_mask=mask, position_ids=pos[None],
                                           use_cache=False, cache_position=pos)[0]
                    support = gpu_support(core.layers[1], prefix, pos) if self.layout else None
                if self.layout:
                    ids = gpu_positions(pos, support)
                else:
                    support = online_support(core.layers[1], prefix, pos, 64).tolist()
                    ids = Positions.fixed(n, support, emb.device)
                slots = self.suffix(prefix, ids, mask)
            if trace is not None:
                trace(support, slots)
            return action_head.predict_action(slots).reshape(8, 7).float().cpu().numpy(), slots

        setattr(model, name, MethodType(regression, model))
        try:
            yield
        finally:
            delattr(model, name)

