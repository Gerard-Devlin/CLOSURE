import torch
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from .model import attention, from_heads, merge_rows, query_mask, to_heads

def affine(x, weights):
    w,b=weights
    return x.to(w.dtype)@w+b


def compress(layer, hidden, ids, encoder):
    # This is the only projection from omitted full-width residuals at deploy.
    return affine(layer.input_layernorm(hidden.index_select(1,ids.narrow)).float(),encoder)


def narrow_qkv(layer, z, ids, readout, dtype):
    a=layer.self_attn
    widths=(a.q_proj.out_features,a.k_proj.out_features,a.v_proj.out_features)
    q,k,v=affine(z,readout).to(dtype).split(widths,-1)
    q=to_heads(q,a.num_heads,a.head_dim)
    k,v=(to_heads(x,a.num_key_value_heads,a.head_dim) for x in (k,v))
    q,k=apply_rotary_pos_emb(q,k,*a.rotary_emb(v,ids.narrow[None]))
    return q,k,v


def mixed_attention(layer, wide_qkv, z, ids, mask, readout):
    narrow=narrow_qkv(layer,z,ids,readout,wide_qkv[0].dtype)
    qkv=[merge_rows(w,n,ids) for w,n in zip(wide_qkv,narrow)]
    return attention(layer,*qkv,query_mask(mask,ids.native,ids.native,len(ids.native)))


def read_context(out, ids, projection):
    return (from_heads(out.index_select(-2,ids.narrow)).to(projection.dtype)@projection).float()


def update_latent(z, observation, transition):
    x=z if observation is None else torch.cat((z,observation),-1)
    return affine(x,transition)

