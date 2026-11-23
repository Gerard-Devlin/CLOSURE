import torch

def target_kv(layer,x):
    att=layer.self_attn
    return att.k_proj(x).float(),att.v_proj(x).float()


def fit_pca(layer,rows,ranks):
    # Suffices to fit once for all requested ranks. Work in scaled unrotated
    # KV coordinates so K and V have equal global RMS contribution.
    x=torch.cat([layer.input_layernorm(f.teacher.index_select(1,f.ids.narrow)) for f in rows],dim=1)[0]
    k,v=target_kv(layer,x)
    ks,vs=(t.square().mean().sqrt().clamp_min(1e-6) for t in (k,v))
    dims=(k.shape[-1],v.shape[-1])
    y=torch.cat((k/ks,v/vs),dim=-1)
    center=y.mean(0)
    y=y-center
    _,_,basis=torch.pca_lowrank(y,q=max(ranks)+16,center=False,niter=2)
    basis=basis[:,:max(ranks)].contiguous()
    # Fold the two native linear projections into the one narrow encoder.
    # In the probe only, x is the teacher input. No teacher access at deploy.
    att=layer.self_attn
    bk,bv=basis.split(dims,dim=0)
    encoder=(att.k_proj.weight.float().T@bk)/ks+(att.v_proj.weight.float().T@bv)/vs
    b=-(center@basis)
    if att.k_proj.bias is not None:
        b=b+(att.k_proj.bias.float()@bk)/ks
    if att.v_proj.bias is not None:
        b=b+(att.v_proj.bias.float()@bv)/vs
    stats={rank:float(1-(y@basis[:,:rank]).square().sum()/y.square().sum()) for rank in ranks}
    return encoder,b,basis,center,(ks,vs),dims,stats

