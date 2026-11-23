"""Pinned-port ADP ranking for two active views."""
import math
import torch

def adp_rank(q,k,prompt,visual,K,cameras):
    """Official raw QK mean (no RoPE, no softmax), with native GQA mapping."""
    hq,hkv=q.shape[1],k.shape[1]
    assert hq%hkv==0
    kv=torch.arange(hq,device=q.device)//(hq//hkv)
    scores=(q[:,:,prompt]@k.index_select(1,kv)[:,:,visual].transpose(-1,-2))*(1/math.sqrt(q.shape[-1]))
    # Author's ranker reduces in native dtype, transfers scores to CPU, and
    # chooses top-k there. Preserve rounding and CPU tie/order behavior.
    importance=scores.mean((0,1,2)).detach().cpu()
    if cameras==1:return importance.topk(K,sorted=True).indices.to(q.device)
    # Same rounding and spatial-order restoration as released ADP.
    k0=int(round(K*.4));k1=K-k0
    return torch.cat([importance[:256].topk(k0,sorted=False).indices,importance[256:].topk(k1,sorted=False).indices+256]).sort().values.to(q.device)
