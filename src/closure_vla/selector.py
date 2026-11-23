import torch
from .model import native_qkv

def visual_representatives(keys, values, budget=64):
    """Archived original-token rule, using positioned keys and unrotated values."""
    if keys.ndim!=2 or values.ndim!=2 or keys.shape[0]!=512 or values.shape[0]!=512:
        raise ValueError('expected two flattened 16x16 camera grids')
    if budget not in (64,128):
        raise ValueError('expected K64 or K128')
    height=4 if budget==64 else 2
    size=height*4
    grid=torch.arange(512,device=keys.device).view(2,16//height,height,4,4)
    groups=grid.permute(0,1,3,2,4).reshape(budget//2,size)
    k,v=keys.float(),values.float()
    scale=lambda x:x.square().mean().sqrt().clamp_min(1e-8)
    z=torch.cat((k[groups]/scale(k),v[groups]/scale(v)),dim=-1)
    z=(z-z.mean(dim=-2,keepdim=True))/(size**.5)
    _,vec=torch.linalg.eigh(z@z.transpose(-1,-2))
    a=vec[...,-1]
    a=a-a.mean(dim=-1,keepdim=True)
    eps=torch.finfo(a.dtype).eps
    n=a.norm(dim=-1,keepdim=True)
    fallback=torch.zeros_like(a)
    fallback[...,0],fallback[...,-1]=2**-.5,-(2**-.5)
    a=torch.where(n>eps,a/n.clamp_min(eps),fallback)
    lo,hi=a.argmin(-1),a.argmax(-1)
    hi=torch.where(lo==hi,(lo+size//2)%size,hi)
    return (groups.gather(1,torch.stack((lo,hi),dim=-1)).flatten()+1).sort().values


def online_support(layer, block0, positions, budget=64):
    # Keep the original full probe for numerical parity with archived supports.
    _,k,v=native_qkv(layer,block0,positions)
    flatten=lambda x:x[0,:,1:513,:].transpose(0,1).flatten(1)
    return visual_representatives(flatten(k),flatten(v),budget)

