"""Position-preserving mixed-width decoder blocks for frozen OpenVLA-OFT."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv


@dataclass(frozen=True)
class Positions:
    native: torch.Tensor
    wide: torch.Tensor
    narrow: torch.Tensor

    @classmethod
    def fixed(cls, length, visual, device):
        selected = tuple(visual)
        if len(selected) not in (64,128) or selected != tuple(sorted(set(selected))):
            raise ValueError('expected exactly K=64 or K=128 sorted original visual positions')
        if not (length >= 571 and selected[0] > 0 and selected[-1] <= 512):
            raise ValueError('unexpected two-camera OFT layout')
        ids = torch.arange(length,device=device)
        keep = (ids == 0) | (ids > 512)
        keep[torch.tensor(selected,device=device)] = True
        return cls(ids,ids[keep],ids[~keep])


def to_heads(x, heads, head_dim):
    return x.unflatten(-1,(heads,head_dim)).transpose(1,2)


def from_heads(x):
    return x.transpose(1,2).contiguous().flatten(-2)


def native_qkv(layer, h, ids):
    a = layer.self_attn
    x = layer.input_layernorm(h)
    q = to_heads(a.q_proj(x),a.num_heads,a.head_dim)
    k = to_heads(a.k_proj(x),a.num_key_value_heads,a.head_dim)
    v = to_heads(a.v_proj(x),a.num_key_value_heads,a.head_dim)
    q,k = apply_rotary_pos_emb(q,k,*a.rotary_emb(v,ids[None]))
    return q,k,v


def native_attention_mask(core, embed, attention_mask, ids):
    if attention_mask is not None and (attention_mask.ndim != 2 or not bool((attention_mask == 1).all())):
        raise ValueError('the initial runtime only supports unpadded batch-one OFT')
    mask = core._update_causal_mask(attention_mask,embed,ids,0)
    return None if mask is None else mask[...,:len(ids),:len(ids)]


def query_mask(mask, rows, cols, length):
    if mask is None:
        # The pinned OFT SDPA fork explicitly uses is_causal=False. Its
        # unpadded attention is bidirectional even when the mask is None.
        return None
    # The pinned OFT attention copies the last valid query's visibility to all rows.
    return mask[..., -1:, :length].index_select(-1,cols).expand(*mask.shape[:-2],len(rows),len(cols))


def merge_rows(wide, narrow, ids):
    target = wide.new_empty((*wide.shape[:-2],len(ids.native),wide.shape[-1]))
    return target.index_copy_(-2,ids.wide,wide).index_copy_(-2,ids.narrow,narrow)


def attention(layer,q,k,v,mask):
    groups = layer.self_attn.num_key_value_groups
    k,v=repeat_kv(k,groups),repeat_kv(v,groups)
    if mask is not None and q.device.type=='cuda':
        q,k,v=q.contiguous(),k.contiguous(),v.contiguous()
    return F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.,is_causal=False)


def wide_tail(layer,h,update):
    h = h + layer.self_attn.o_proj(from_heads(update))
    return h + layer.mlp(layer.post_attention_layernorm(h))


def wide_update(layer,h,ids,mask,removed_k,removed_v,*,full_attention=True):
    """Exact or projected removed K/V are in native position and head order."""
    q,k,v = native_qkv(layer,h,ids.wide)
    if full_attention:
        # Match the shared full-position attention kernel used by the dynamic
        # block. Dummy removed queries cannot affect retained attention rows.
        q = merge_rows(q,q.new_zeros((*q.shape[:-2],len(ids.narrow),q.shape[-1])),ids)
    rows = ids.native if full_attention else ids.wide
    out = attention(layer,q,merge_rows(k,removed_k,ids),merge_rows(v,removed_v,ids),
                    query_mask(mask,rows,ids.native,len(ids.native)))
    if full_attention:
        out = out.index_select(-2,ids.wide)
    return wide_tail(layer,h,out)


class NarrowBlock(nn.Module):
    """Only the attention interface uses native head width; the residual stays narrow."""
    def __init__(self, layer, rank):
        super().__init__()
        a = layer.self_attn
        self.rank = rank
        self.widths = a.q_proj.out_features,a.k_proj.out_features,a.v_proj.out_features
        self.pre = nn.LayerNorm(rank)
        self.qkv = nn.Linear(rank,sum(self.widths),bias=False)
        self.readout = nn.Linear(self.widths[0],rank,bias=False)
        self.post = nn.LayerNorm(rank)
        self.gate = nn.Linear(rank,4*rank,bias=False)
        self.up = nn.Linear(rank,4*rank,bias=False)
        self.down = nn.Linear(4*rank,rank,bias=False)

    def forward(self,layer,h,z,ids,mask):
        if z.shape[-2:] != (len(ids.narrow),self.rank):
            raise ValueError('narrow residual lost its position or channel dimension')
        qr,kr,vr = native_qkv(layer,h,ids.wide)
        dtype = qr.dtype
        a = layer.self_attn
        q,k,v = self.qkv(self.pre(z)).to(dtype).split(self.widths,-1)
        q = to_heads(q,a.num_heads,a.head_dim)
        k = to_heads(k,a.num_key_value_heads,a.head_dim)
        v = to_heads(v,a.num_key_value_heads,a.head_dim)
        q,k = apply_rotary_pos_emb(q,k,*a.rotary_emb(v,ids.narrow[None]))
        mask = query_mask(mask,ids.native,ids.native,len(ids.native))
        out = attention(layer,merge_rows(qr,q,ids),merge_rows(kr,k,ids),merge_rows(vr,v,ids),mask)
        h = wide_tail(layer,h,out.index_select(-2,ids.wide))
        z = z + self.readout(from_heads(out.index_select(-2,ids.narrow)).to(z.dtype))
        y = self.post(z)
        return h,z + self.down(F.silu(self.gate(y))*self.up(y))

