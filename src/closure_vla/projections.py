import torch
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from .model import to_heads

def prepare_packed(core):
    cache = {}
    for layer in core.layers[1:]:
        a, m = layer.self_attn, layer.mlp
        assert a.config.pretraining_tp == m.config.pretraining_tp == 1
        maps = (a.q_proj, a.k_proj, a.v_proj, m.gate_proj, m.up_proj)
        assert all(x.bias is None for x in maps)
        cache[id(layer)] = (torch.cat([x.weight for x in maps[:3]]),
                            torch.cat([x.weight for x in maps[3:]]))
    return cache


def packed_qkv(layer, x, ids, w, pos=None):
    a = layer.self_attn
    widths = [j.out_features for j in (a.q_proj, a.k_proj, a.v_proj)]
    q,k,v = F.linear(layer.input_layernorm(x), w).split(widths,-1)
    q = to_heads(q,a.num_heads,a.head_dim)
    k,v = (to_heads(i,a.num_key_value_heads,a.head_dim) for i in (k,v))
    q,k = apply_rotary_pos_emb(q,k,*(a.rotary_emb(v,ids[None]) if pos is None else pos))
    return q,k,v


def packed_ffn(layer, x, w):
    m = layer.mlp
    gate, up = F.linear(x, w).chunk(2, -1)
    return m.down_proj(m.act_fn(gate)*up)

