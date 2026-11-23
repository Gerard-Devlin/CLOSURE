"""Fuse only data preparation for a numerically unchanged attention/FFN path."""
import torch
import triton
import triton.language as tl

from .latent import read_context
from .model import attention, native_qkv, query_mask
from .projections import packed_ffn, packed_qkv
from .readout import entrance_state


@triton.jit
def _scatter_field(
    RAW, BIAS, WIDE, INV, COS, SIN, OUT,
    RW:tl.constexpr, OFF:tl.constexpr, NH:tl.constexpr, DH:tl.constexpr, LENGTH:tl.constexpr,
    WH:tl.constexpr, WR:tl.constexpr, WC:tl.constexpr,
    ROT:tl.constexpr, B:tl.constexpr,
):
    row = tl.program_id(0)
    off = tl.program_id(1)*B + tl.arange(0,B)
    head, ch = off//DH, off%DH
    ix = tl.load(INV+row)
    if ix >= 0:
        x = tl.load(WIDE + head*WH + ix*WR + ch*WC, off < NH*DH, other=0)
    else:
        r = -ix-1
        x0 = tl.load(RAW+r*RW+OFF+off, off < NH*DH, other=0)
        bias = tl.load(BIAS+OFF+off, off < NH*DH, other=0)
        x = (x0.to(tl.float32)+bias.to(tl.float32)).to(tl.bfloat16)
        if ROT:
            other_off = tl.where(ch < DH//2, off+DH//2, off-DH//2)
            p = tl.load(RAW+r*RW+OFF+other_off, off < NH*DH, other=0)
            pb = tl.load(BIAS+OFF+other_off, off < NH*DH, other=0)
            partner = (p.to(tl.float32)+pb.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            partner = tl.where(ch < DH//2, -partner, partner)
            cs = tl.load(COS+r*DH+ch)
            sn = tl.load(SIN+r*DH+ch)
            p0 = (x.to(tl.float32)*cs.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            p1 = (partner*sn.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            x = (p0+p1).to(tl.bfloat16)
    tl.store(OUT + (head*LENGTH+row)*DH+ch, x, off < NH*DH)


@triton.jit
def _tiled_scatter(
    RAW, BIAS, WIDE, INV, COS, SIN, WCOS, WSIN, OUT,
    RW:tl.constexpr, OFF:tl.constexpr, NH:tl.constexpr, DH:tl.constexpr, LENGTH:tl.constexpr,
    WH:tl.constexpr, WR:tl.constexpr, WC:tl.constexpr,
    ROT:tl.constexpr, WROT:tl.constexpr, M:tl.constexpr, B:tl.constexpr,
):
    row = tl.program_id(0)*M+tl.arange(0,M)
    off = tl.program_id(1)*B+tl.arange(0,B)
    head, ch = off//DH, off%DH
    ix = tl.load(INV+row, row<LENGTH, other=0)
    live = (row[:,None]<LENGTH)&(off[None,:]<NH*DH)
    wm = live & (ix[:,None]>=0)
    rm = live & (ix[:,None]<0)
    w = tl.load(WIDE+head[None,:]*WH+ix[:,None]*WR+ch[None,:]*WC, wm, other=0)
    if ROT and WROT:
        j=tl.where(ch<DH//2,ch+DH//2,ch-DH//2)
        p=tl.load(WIDE+head[None,:]*WH+ix[:,None]*WR+j[None,:]*WC,wm,other=0).to(tl.float32)
        p=tl.where(ch[None,:]<DH//2,-p,p)
        c=tl.load(WCOS+ix[:,None]*DH+ch[None,:],wm,other=0).to(tl.float32)
        t=tl.load(WSIN+ix[:,None]*DH+ch[None,:],wm,other=0).to(tl.float32)
        wl=(w.to(tl.float32)*c).to(tl.bfloat16).to(tl.float32)
        wr=(p*t).to(tl.bfloat16).to(tl.float32)
        w=(wl+wr).to(tl.bfloat16)
    r = -ix-1
    t = tl.load(RAW+r[:,None]*RW+OFF+off[None,:],rm,other=0).to(tl.float32)
    b = tl.load(BIAS+OFF+off,off<NH*DH,other=0).to(tl.float32)
    x = (t+b[None,:]).to(tl.bfloat16)
    if ROT:
        partner=tl.where(ch<DH//2,off+DH//2,off-DH//2)
        y=tl.load(RAW+r[:,None]*RW+OFF+partner[None,:],rm,other=0).to(tl.float32)
        pb=tl.load(BIAS+OFF+partner,off<NH*DH,other=0).to(tl.float32)
        y=(y+pb[None,:]).to(tl.bfloat16).to(tl.float32)
        y=tl.where(ch[None,:]<DH//2,-y,y)
        cs=tl.load(COS+r[:,None]*DH+ch[None,:],rm,other=0).to(tl.float32)
        sn=tl.load(SIN+r[:,None]*DH+ch[None,:],rm,other=0).to(tl.float32)
        a=(x.to(tl.float32)*cs).to(tl.bfloat16).to(tl.float32)
        v=(y*sn).to(tl.bfloat16).to(tl.float32)
        x=(a+v).to(tl.bfloat16)
    x=tl.where(ix[:,None]>=0,w,x)
    tl.store(OUT+(head[None,:]*LENGTH+row[:,None])*DH+ch[None,:],x,live)


@triton.jit
def _tiled_gather(X, IDX, Y,
                  NH:tl.constexpr, DH:tl.constexpr, XH:tl.constexpr,
                  XR:tl.constexpr, XC:tl.constexpr, H:tl.constexpr, M:tl.constexpr, B:tl.constexpr):
    row=tl.program_id(0)*M+tl.arange(0,M)
    col=tl.program_id(1)*B+tl.arange(0,B)
    h,c=col//DH,col%DH
    idx=tl.load(IDX+row,row<H,other=0)
    mask=(row[:,None]<H)&(col[None,:]<NH*DH)
    x=tl.load(X+h[None,:]*XH+idx[:,None]*XR+c[None,:]*XC,mask,other=0)
    tl.store(Y+row[:,None]*NH*DH+col[None,:],x,mask)


@triton.jit
def _gather_heads(X, IDX, Y,
                  NH:tl.constexpr, DH:tl.constexpr, XH:tl.constexpr,
                  XR:tl.constexpr, XC:tl.constexpr, B:tl.constexpr):
    row=tl.program_id(0)
    col=tl.program_id(1)*B+tl.arange(0,B)
    h,c=col//DH,col%DH
    idx=tl.load(IDX+row)
    x=tl.load(X+h*XH+idx*XR+c*XC,col<NH*DH,other=0)
    tl.store(Y+row*NH*DH+col,x,col<NH*DH)


def gather_heads(out, idx, dtype, tile=0):
    assert out.shape[0] == 1
    nh,dh=out.shape[1],out.shape[3]
    result=torch.empty((1,idx.numel(),nh*dh), dtype=dtype,device=out.device)
    b=256
    if tile:
        _tiled_gather[(triton.cdiv(idx.numel(),tile),triton.cdiv(nh*dh,b))](
            out,idx,result,nh,dh,*out.stride()[1:],idx.numel(),tile,b,num_warps=4)
    else:
        _gather_heads[(idx.numel(),triton.cdiv(nh*dh,b))](out,idx,result,nh,dh,*out.stride()[1:],b)
    return result


def inverse_ids(ids):
    inverse=torch.empty_like(ids.native,dtype=torch.int32)
    inverse.scatter_(0,ids.wide,torch.arange(ids.wide.numel(),device=inverse.device,dtype=torch.int32))
    inverse.scatter_(0,ids.narrow,-1-torch.arange(ids.narrow.numel(),device=inverse.device,dtype=torch.int32))
    return inverse


def fused_qkv(wide, z, readout, layer, ids, inverse, rope, tile=0, wide_rope=None):
    w,b=readout
    assert w.dtype in (torch.bfloat16, torch.float32) and b.dtype==w.dtype and b.is_contiguous()
    raw=z.to(w.dtype)@w
    assert raw.is_contiguous() and raw.shape[0]==1
    assert all(t.dtype==torch.bfloat16 for t in wide)
    cos,sin=rope
    wc,ws=wide_rope or rope
    length=ids.native.numel()
    qkv=[]
    off=0
    for i,t in enumerate(wide):
        nh,dh=t.shape[1],t.shape[-1]
        out=torch.empty((1,nh,length,dh),dtype=t.dtype,device=t.device)
        block=256
        if tile:
            _tiled_scatter[(triton.cdiv(length,tile),triton.cdiv(nh*dh,block))](
                raw,b,t,inverse,cos,sin,wc,ws,out,raw.shape[-1],off,nh,dh,length,*t.stride()[1:],
                i!=2,wide_rope is not None,tile,block,
                enable_fp_fusion=False,num_warps=4)
        else:
            _scatter_field[(length,triton.cdiv(nh*dh,block))](
                raw,b,t,inverse,cos,sin,out,raw.shape[-1],off,nh,dh,length,*t.stride()[1:],i!=2,block,
                enable_fp_fusion=False)
        off+=nh*dh
        qkv.append(out)
    assert off==raw.shape[-1]
    return qkv


def make_fused(core, coeff, updates, *, fused, gather, rope_cache=False, packed=None, pack_ffn=False, tile=0, end_only=False, wide_scatter=False):
    assert not wide_scatter or (tile and rope_cache and fused and packed is None)
    if rope_cache:
        a=core.layers[1].self_attn.rotary_emb
        for m in core.layers[2:]:
            b=m.self_attn.rotary_emb
            assert type(a)==type(b) and a.__dict__.get('scaling_factor')==b.__dict__.get('scaling_factor')
            assert torch.equal(a.inv_freq,b.inv_freq)
    from .latent import narrow_qkv
    from .model import from_heads, merge_rows
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    def suffix(prefix,ids,mask):
        h,z=entrance_state(core,prefix,ids,coeff)
        bias=query_mask(mask,ids.native,ids.native,len(ids.native))
        inverse=inverse_ids(ids) if fused else None
        a=core.layers[1].self_attn
        narrow_rope=a.rotary_emb(prefix,ids.narrow[None]) if rope_cache and fused else None
        wide_rope=a.rotary_emb(prefix,ids.wide[None]) if rope_cache else None
        for i in range(1,len(core.layers)):
            layer=core.layers[i]
            a=layer.self_attn
            if packed is not None:
                wq,wf=packed[id(layer)]
                wide=packed_qkv(layer,h,ids.wide,wq,wide_rope)
            elif wide_rope is not None:
                from .model import to_heads
                x=layer.input_layernorm(h)
                q=to_heads(a.q_proj(x),a.num_heads,a.head_dim)
                k=to_heads(a.k_proj(x),a.num_key_value_heads,a.head_dim)
                v=to_heads(a.v_proj(x),a.num_key_value_heads,a.head_dim)
                if not wide_scatter:
                    q,k=apply_rotary_pos_emb(q,k,*wide_rope)
                wide=(q,k,v)
            else:
                wide=native_qkv(layer,h,ids.wide)
            r=coeff['layers'][i-1]['static']
            if fused:
                rope=narrow_rope if narrow_rope is not None else a.rotary_emb(wide[2],ids.narrow[None])
                q,k,v=fused_qkv(wide,z,r,layer,ids,inverse,rope,tile,wide_rope if wide_scatter else None)
            else:
                small=narrow_qkv(layer,z,ids,r,wide[0].dtype)
                q,k,v=(merge_rows(w,r,ids) for w,r in zip(wide,small))
            out=attention(layer,q,k,v,bias)
            last = end_only and i == len(core.layers)-1
            active = ids.wide[-57:-1] if last else ids.wide
            if last:
                h=h[:, -57:-1]
            update=gather_heads(out,active,h.dtype,tile) if gather else from_heads(out.index_select(-2,active))
            h=h+a.o_proj(update)
            x=layer.post_attention_layernorm(h)
            h=h+(packed_ffn(layer,x,wf) if pack_ffn else layer.mlp(x))
            if i<=len(updates):
                p=coeff['observation']
                obs=(gather_heads(out,ids.narrow,p.dtype,tile)@p).float() if gather else read_context(out,ids,p)
                z=updates[i-1](z,obs)
        return core.norm(h) if end_only else core.norm(h)[:,-57:-1]
    return suffix

