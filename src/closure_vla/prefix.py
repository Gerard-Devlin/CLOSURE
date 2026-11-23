"""Replay CLOSURE Block 0 and the exact selector preparation before eigh."""
import torch
from transformers.models.llama.modeling_llama import rotate_half

from .model import Positions, to_heads
from .graph import GraphSuffix

class PrefixGraph:
    def __init__(self, core):
        self.groups=torch.arange(512,device=next(core.parameters()).device).view(2,4,4,4,4).permute(0,1,3,2,4).reshape(32,16)
        self.graph=GraphSuffix(self.body)
        self.core=core

    def body(self, emb, ids, mask):
        pos=ids.native
        prefix=self.core.layers[0](emb,attention_mask=mask,position_ids=pos[None],use_cache=False,cache_position=pos)[0]
        layer=self.core.layers[1]
        a=layer.self_attn
        x=layer.input_layernorm(prefix)
        k=to_heads(a.k_proj(x),a.num_key_value_heads,a.head_dim)
        v=to_heads(a.v_proj(x),a.num_key_value_heads,a.head_dim)
        cos,sin=a.rotary_emb(v,pos[None])
        k=(k*cos.unsqueeze(1))+(rotate_half(k)*sin.unsqueeze(1))
        flat=lambda t:t[0,:,1:513,:].transpose(0,1).flatten(1).float()
        k,v=flat(k),flat(v)
        scale=lambda x:x.square().mean().sqrt().clamp_min(1e-8)
        g=self.groups
        z=torch.cat((k[g]/scale(k),v[g]/scale(v)),dim=-1)
        z=(z-z.mean(dim=-2,keepdim=True))/(16**.5)
        return prefix,z@z.transpose(-1,-2)

    def project(self, emb, pos, mask):
        prefix,gram=self.graph(emb,Positions(pos,pos,pos),mask)
        _,vec=torch.linalg.eigh(gram)
        return prefix,vec[...,-1]

    def choose(self,a):
        a=a-a.mean(dim=-1,keepdim=True)
        eps=torch.finfo(a.dtype).eps
        n=a.norm(dim=-1,keepdim=True)
        fallback=torch.zeros_like(a)
        fallback[...,0],fallback[...,-1]=2**-.5,-(2**-.5)
        a=torch.where(n>eps,a/n.clamp_min(eps),fallback)
        lo,hi=a.argmin(-1),a.argmax(-1)
        hi=torch.where(lo==hi,(lo+8)%16,hi)
        supported=(self.groups.gather(1,torch.stack((lo,hi),dim=-1)).flatten()+1).sort().values
        return supported

    def __call__(self, emb, pos, mask):
        prefix,a=self.project(emb,pos,mask)
        return prefix,self.choose(a)


