"""PaliGemma prefix with full-width representatives and autonomous narrow visual rows."""

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.models.gemma import modeling_gemma as gemma

VISUAL = 512
WIDE = 64
RANK = 128
WIDE_TILES = {32: (4, 8), 128: (2, 4)}
WIDE_COUNTS = (32, WIDE, 128)


def tile_support(keys, values, wide_count):
    """Return the two K/V PCA extremes per tile for K32 and K128."""
    height, width = WIDE_TILES[wide_count]
    size = height * width
    groups = torch.arange(VISUAL, device=keys.device).reshape(2, 16 // height, height, 16 // width, width)
    groups = groups.permute(0, 1, 3, 2, 4).reshape(-1, size)

    def normalized(x):
        x = x[:, :, :VISUAL].transpose(1, 2).flatten(2).float()
        return x / x.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)

    features = torch.cat((normalized(keys)[:, groups], normalized(values)[:, groups]), dim=-1)
    centered = features - features.mean(dim=-2, keepdim=True)
    _, axes = torch.linalg.eigh(centered @ centered.transpose(-2, -1))
    axis = axes[..., -1]
    low, high = axis.argmin(-1), axis.argmax(-1)
    high = torch.where(low == high, (low + size // 2) % size, high)
    return groups.expand(keys.shape[0], -1, -1).gather(2, torch.stack((low, high), -1)).flatten(1).sort().values


def representatives(keys, values, wide_count=WIDE):
    """Select two K/V PCA extremes per camera tile."""
    if wide_count == WIDE:
        # Keep the original single-observation K64 arithmetic.
        groups = torch.arange(VISUAL, device=keys.device).reshape(2, 4, 4, 4, 4)
        groups = groups.permute(0, 1, 3, 2, 4).reshape(32, 16)
        k, v = (x[0, :, :VISUAL].transpose(0, 1).flatten(1).float() for x in (keys, values))
        features = torch.cat((k[groups] / k.square().mean().sqrt().clamp_min(1e-8),
                              v[groups] / v.square().mean().sqrt().clamp_min(1e-8)), dim=-1)
        centered = features - features.mean(dim=-2, keepdim=True)
        _, axes = torch.linalg.eigh(centered @ centered.transpose(-2, -1))
        axis = axes[..., -1]
        low, high = axis.argmin(-1), axis.argmax(-1)
        high = torch.where(high == low, (low + 8) % 16, high)
        selected = groups.gather(1, torch.stack((low, high), dim=-1)).flatten().sort().values
    else:
        selected = tile_support(keys, values, wide_count)[0]
    keep_mask = torch.ones(VISUAL, dtype=torch.bool, device=keys.device)
    keep_mask[selected] = False
    return selected, keep_mask.nonzero().flatten()


def qkv(layer, hidden):
    x, gate = layer.input_layernorm(hidden, None)
    assert gate is None, 'original π0 prefix has no adaptive RMSNorm gate'
    attention = layer.self_attn
    return tuple(proj(x) for proj in (attention.q_proj, attention.k_proj, attention.v_proj))


def positioned(attention, projections, rope):
    shape = (*projections[0].shape[:-1], -1, attention.head_dim)
    q, k, v = (x.view(shape).transpose(1, 2) for x in projections)
    q, k = gemma.apply_rotary_pos_emb(q, k, *rope)
    return q, k, v


def read(layer, query, key, value, mask):
    attention = layer.self_attn
    output, _ = gemma.eager_attention_forward(
        attention, query, key, value, mask, scaling=attention.scaling
    )
    return output.flatten(2)


def wide_update(layer, hidden, attended):
    hidden = hidden + layer.self_attn.o_proj(attended)
    normed, gate = layer.post_attention_layernorm(hidden, None)
    assert gate is None
    return hidden + layer.mlp(normed)


class NarrowLayer(nn.Module):
    def __init__(self, layer, attention_size, last):
        super().__init__()
        attention = layer.self_attn
        self.sizes = tuple(proj.out_features for proj in (attention.q_proj, attention.k_proj, attention.v_proj))
        self.qkv = nn.Linear(RANK, sum(self.sizes))
        self.advance = None if last else nn.Linear(RANK * 2, RANK)
        if not last:
            self.register_buffer('attention_projection', torch.zeros(attention_size, RANK))

    def advance_state(self, z, attended):
        features = torch.cat((z, attended @ self.attention_projection), dim=-1)
        return z + self.advance(features)


class PrefixClosure(nn.Module):
    def __init__(self, model, wide_count=WIDE):
        super().__init__()
        if wide_count not in WIDE_COUNTS:
            raise ValueError(f"Unsupported wide budget: {wide_count}")
        self.wide_count = wide_count
        # The large pretrained policy is owned by the caller and frozen.
        object.__setattr__(self, 'model', model)
        core = self.core
        self.encoder = nn.Linear(core.config.hidden_size, RANK)
        self.blocks = nn.ModuleList(
            NarrowLayer(layer, layer.self_attn.q_proj.out_features, i == len(core.layers) - 1)
            for i, layer in enumerate(core.layers) if i
        )

    @property
    def core(self):
        return self.model.paligemma_with_expert.paligemma.language_model

    def inputs(self, observation):
        images, image_masks, language, language_mask, state = self.model._preprocess_observation(
            observation, train=False
        )
        hidden, valid, _ = self.model.embed_prefix(images, image_masks, language, language_mask)
        assert hidden.shape[0] == 1 and len(images) == 3 and hidden.shape[1] == 768 + language.shape[1]
        assert bool(image_masks[0][0] & image_masks[1][0] & ~image_masks[2][0])
        slots = torch.cat((torch.arange(VISUAL, device=hidden.device),
                           torch.arange(768, hidden.shape[1], device=hidden.device)))
        hidden, valid = hidden[:, slots], valid[:, slots]
        positions = valid.long().cumsum(-1) - 1
        return hidden, valid, positions, state

    def prefill(self, hidden, valid, positions, mode, capture=None):
        """Build prefix KV at native positions. Capture records original Dense states."""
        if mode not in ('dense_manual', 'hard', 'closure', 'refresh'):
            raise ValueError(mode)
        original_valid, original_pos = valid, positions
        cache = DynamicCache()
        rows = narrow = z = None
        for i, layer in enumerate(self.core.layers):
            attention = layer.self_attn
            raw = qkv(layer, hidden)
            rope = self.core.rotary_emb(hidden, positions)
            q, k, v = positioned(attention, raw, rope)
            if i == 1 and mode != 'dense_manual':
                selected, narrow = representatives(k, v, self.wide_count)
                rows = torch.cat((selected, torch.arange(VISUAL, valid.shape[1], device=valid.device)))
                if mode in ('closure', 'refresh'):
                    z = self.encoder(hidden[:, narrow])
                if mode == 'hard':
                    first_key, first_value = cache[0]
                    cache = DynamicCache()
                    cache.update(first_key[:, :, rows], first_value[:, :, rows], 0)
                if mode != 'refresh':
                    hidden, positions, valid = hidden[:, rows], positions[:, rows], valid[:, rows]
                    q, k, v = (x[:, :, rows] for x in (q, k, v))
            if i and mode in ('closure', 'refresh'):
                block = self.blocks[i - 1]
                if mode == 'refresh':
                    mean, basis = capture[i]
                    z = (hidden[:, narrow] - mean) @ basis
                    rows = None
                skinny = block.qkv(z).split(block.sizes, dim=-1)
                skinny_rope = self.core.rotary_emb(z, original_pos[:, narrow])
                nq, nk, nv = positioned(attention, skinny, skinny_rope)
                if mode == 'closure':
                    # The reordered queries are restored when needed. Cache uses original order.
                    k_full = k.new_zeros((1, k.shape[1], original_valid.shape[1], k.shape[-1]))
                    v_full = torch.zeros_like(k_full)
                    k = k_full.index_copy(2, rows, k).index_copy(2, narrow, nk)
                    v = v_full.index_copy(2, rows, v).index_copy(2, narrow, nv)
                    q = torch.cat((q, nq), dim=2) if block.advance is not None else q
                    queries_valid = (torch.cat((valid, original_valid[:, narrow]), dim=1)
                                     if block.advance is not None else valid)
                else:
                    k = k.index_copy(2, narrow, nk)
                    v = v.index_copy(2, narrow, nv)
                    queries_valid = valid
                key_valid = original_valid
            else:
                key_valid = queries_valid = valid
            mask = self.model._prepare_attention_masks_4d(queries_valid[:, :, None] & key_valid[:, None, :])
            attended = read(layer, q, k, v, mask)
            cache.update(k, v, i)
            if mode == 'dense_manual' and capture is not None:
                capture.append((hidden[:, :VISUAL], attended[:, :VISUAL]))
            if mode == 'closure' and i:
                if block.advance is not None:
                    wide, thin = attended.split((hidden.shape[1], narrow.numel()), dim=1)
                    z = block.advance_state(z, thin)
                else:
                    wide = attended
                if i < len(self.core.layers) - 1:
                    hidden = wide_update(layer, hidden, wide)
            elif i < len(self.core.layers) - 1:
                hidden = wide_update(layer, hidden, attended)
        return cache, original_valid if mode in ('closure', 'refresh') else valid

    def action(self, cache, valid, offset, state, noise, steps=10):
        """Native π0 expert and Euler update, with precompression RoPE offset."""
        model = self.model
        expert = model.paligemma_with_expert
        expert.gemma_expert.model.config._attn_implementation = 'eager'
        x = noise
        dt = torch.tensor(-1.0 / steps, device=state.device)
        time = torch.ones(1, device=state.device)
        for _ in range(steps):
            hidden, padded, blocks, cond = model.embed_suffix(state, x, time)
            prefix_allowed = valid[:, None, :].expand(1, padded.shape[1], -1)
            group = blocks.cumsum(-1)
            suffix_allowed = (group[:, None, :] <= group[:, :, None]) & padded[:, None, :] & padded[:, :, None]
            mask = model._prepare_attention_masks_4d(torch.cat((prefix_allowed, suffix_allowed), dim=2))
            positions = offset + padded.cumsum(-1) - 1
            outputs, _ = expert(
                attention_mask=mask, position_ids=positions, past_key_values=cache,
                inputs_embeds=[None, hidden], use_cache=False, adarms_cond=[None, cond]
            )
            velocity = model.action_out_proj(outputs[1][:, -model.config.action_horizon:].float())
            x = x + dt * velocity
            time = time + dt
        return x

    def sample(self, observation, noise, mode):
        inputs = self.inputs(observation)
        hidden, valid, positions, state = inputs
        cache, key_valid = self.prefill(hidden, valid, positions, mode)
        return self.action(cache, key_valid, valid.sum(dim=1, keepdim=True), state, noise)
