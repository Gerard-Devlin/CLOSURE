"""Components for the matched static/residual and counterfactual read probe."""
import torch
from torch import nn

from .latent import compress, narrow_qkv, read_context
from .model import attention, merge_rows, native_qkv, query_mask, wide_tail


class NarrowResidual(nn.Module):
    """Use the same coordinates as the fitted static encoder at every depth."""
    def __init__(self, rank):
        super().__init__()
        self.in_proj=nn.Linear(2*rank,rank)
        self.out_proj=nn.Linear(rank,rank)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self,z,observation):
        # FP32 residual, frozen native projection dtypes unchanged.
        features=torch.cat((z,observation),-1).to(self.in_proj.weight.dtype)
        return z+self.out_proj(torch.nn.functional.silu(self.in_proj(features))).to(z.dtype)


def read_pair(layer,h,z,ids,mask,static_readout):
    wide=native_qkv(layer,h,ids.wide)
    narrow=narrow_qkv(layer,z,ids,static_readout,wide[0].dtype)
    q,k,v=(merge_rows(w,n,ids) for w,n in zip(wide,narrow))
    bias=query_mask(mask,ids.native,ids.native,len(ids.native))
    return attention(layer,q,k,v,bias), q, wide[1:], bias


@torch.no_grad()
def counterfactual_read(layer,teacher_input,student_q,student_wide_kv,ids,bias):
    """Keep student Q/K/V fixed except for the omitted visual positions' K/V."""
    _,k,v=native_qkv(layer,teacher_input.index_select(1,ids.narrow),ids.narrow)
    k,v=(merge_rows(w,n,ids) for w,n in zip(student_wide_kv,(k,v)))
    out=attention(layer,student_q,k,v,bias)
    return out.index_select(-2,ids.wide)


def relative_read_loss(student, teacher):
    if student.shape!=teacher.shape:
        raise ValueError('student and target must describe matching retained queries')
    teacher=teacher.detach().float()
    error=(student.float()-teacher).square().sum(dim=(1,2,3))
    denom=teacher.square().sum(dim=(1,2,3)).clamp_min(1e-8)
    return (error/denom).mean()


def shared_suffix(core,prefix,ids,mask,checkpoint,updates=None,*,observe=None):
    """Identity control and residual dynamics share an encoder and every readout.

    Deployment passes no observer. A training observer can attach supervision
    without making a teacher tensor part of the evolving state.
    """
    h,z=entrance_state(core,prefix,ids,checkpoint)
    h,_=shared_segment(core,h,z,ids,mask,checkpoint,updates,1,len(core.layers)-1,
                       observe=observe)
    return h


def entrance_state(core,prefix,ids,checkpoint):
    return (prefix.index_select(1,ids.wide),
            compress(core.layers[1],prefix,ids,checkpoint['encoder']))


def shared_segment(core,h,z,ids,mask,checkpoint,updates,first,last,*,observe=None):
    """Inclusive block indices; allows a detached student roll-in for training."""
    layers=checkpoint['layers']
    if len(layers)!=len(core.layers)-1 or (updates is not None and len(updates)!=len(layers)-1):
        raise ValueError('wrong number of decoder blocks or residual updates')
    if not 1<=first<=last<len(core.layers):
        raise ValueError('invalid decoder segment')
    for i in range(first,last+1):
        layer,plan=core.layers[i],layers[i-1]
        out,q,kv,bias=read_pair(layer,h,z,ids,mask,plan['static'])
        retained=out.index_select(-2,ids.wide)
        if observe is not None:
            observe(i,h,z,retained,q,kv,bias)
        h=wide_tail(layer,h,retained)
        if updates is not None and i<=len(updates):
            z=updates[i-1](z,read_context(out,ids,checkpoint['observation']))
    return h,z

