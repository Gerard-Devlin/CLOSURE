"""Audited OpenPI pruning over immutable prefix K/V and ten Euler steps."""
import torch
from torch.nn.functional import normalize
from transformers.models.gemma import modeling_gemma as gemma
from .selection import adp_rank
from .specprune import attention_prob

def suffix_mask(pad,block):
    c=block.cumsum(-1)
    return (c[:,None,:]<=c[:,:,None]) & pad[:,None,:] & pad[:,:,None]

class PruningPolicy:
    def __init__(self,model,method,K):
        if method not in ('adp','fastv','divprune','specprune') or K not in (64,128):
            raise ValueError('Expected a pruning method and K64 or K128')
        self.model=model;self.method=method;self.K=K;self.pruned=False;self.audit=[]
        self.models=[model.paligemma_with_expert.paligemma.language_model,model.paligemma_with_expert.gemma_expert.model]
        assert len(self.models[0].layers)==len(self.models[1].layers)
    def project(self,which,i,h,pos,cond=None):
        core=self.models[which];layer=core.layers[i]
        x,gate=layer.input_layernorm(h,cond=cond)
        shape=(1,h.shape[1],-1,layer.self_attn.head_dim)
        raw=tuple(getattr(layer.self_attn,n+'_proj')(x).view(shape).transpose(1,2) for n in ('q','k','v'))
        cos,sin=core.rotary_emb(h,pos)
        q,k=gemma.apply_rotary_pos_emb(raw[0],raw[1],cos,sin,unsqueeze_dim=1)
        return (q,k,raw[2]),raw,gate

    def finish(self,which,i,h,qkv,keys,values,allowed,key_mass,gate,cond=None):
        layer=self.models[which].layers[i]
        mask=torch.where(allowed[None,None],0.,-2.3819763e38)
        # Keep the mask FP32 as in the official _prepare_attention_masks_4d.
        mask=mask+key_mass.log()[None,None,None,:]
        out,_=gemma.eager_attention_forward(layer.self_attn,qkv[0],keys,values,mask,layer.self_attn.scaling)
        out=out.reshape(1,h.shape[1],-1).contiguous()
        out=layer.self_attn.o_proj(out.to(layer.self_attn.o_proj.weight.dtype))
        h=gemma._gated_residual(h,out,gate)
        x,gate=layer.post_attention_layernorm(h,cond=cond)
        x=x.to(layer.mlp.up_proj.weight.dtype)
        return gemma._gated_residual(h,layer.mlp(x),gate)

    def embed_suffix(self,state,x,t):
        h,pad,block,cond=self.model.embed_suffix(state,x,t)
        assert (cond is not None) == self.model.pi05
        assert h.shape[1] == self.model.config.action_horizon + (not self.model.pi05)
        return h.to(self.models[1].layers[0].self_attn.q_proj.weight.dtype),pad,block,cond

    @torch.no_grad()
    def sample(self,device,observation,noise=None,num_steps=10,spec=None):
        assert num_steps==10 and observation.state.shape[0]==1
        model=self.model;n=512
        if noise is None:raise ValueError('Explicit cohort-keyed noise required')
        images,imgm,lang,langm,state=model._preprocess_observation(observation,train=False)
        hp,pm,pb=model.embed_prefix(images,imgm,lang,langm)
        # Keep image-encoder behavior, remove only nonexistent decoder camera.
        assert len(images)==3 and bool(imgm[0][0]) and bool(imgm[1][0]) and not bool(imgm[2][0])
        assert hp.shape[1]==768+lang.shape[1]
        valid_slots=torch.cat([torch.arange(n,device=hp.device),torch.arange(768,hp.shape[1],device=hp.device)])
        hp=hp[:,valid_slots];pm=pm[:,valid_slots];pb=pb[:,valid_slots]
        hp=hp.to(self.models[0].layers[0].self_attn.q_proj.weight.dtype)
        pp=pm.cumsum(-1)-1
        original_prefix_offset=pm.sum(-1)[:,None]
        P=hp.shape[1];visual=torch.arange(n,device=hp.device)
        prompt=torch.arange(n,P,device=hp.device)[pm[0,n:]]
        rows=torch.arange(P,device=hp.device)
        mass=torch.ones(P,device=hp.device,dtype=torch.float32)
        target=self.K if (self.method in ('fastv','divprune','specprune') or
                          self.method=='adp' and self.pruned) else n
        selected=None
        if self.method=='specprune':
            if spec is None:
                raise ValueError('SpecPrune requires per-episode visual and motion history')
            stable=spec.start_query()
        if self.method=='adp' and target<n:
            layer=self.models[0].layers[0]
            text,_=layer.input_layernorm(hp[:,prompt],None);vis,_=layer.input_layernorm(hp[:,visual],None)
            rawq=layer.self_attn.q_proj(text).view(1,len(prompt),-1,layer.self_attn.head_dim).transpose(1,2)
            rawk=layer.self_attn.k_proj(vis).view(1,n,-1,layer.self_attn.head_dim).transpose(1,2)
            selected=adp_rank(rawq,rawk,torch.arange(len(prompt),device=hp.device),visual,target,2)
            rows=torch.cat([selected,torch.arange(n,P,device=hp.device)])
            hp=hp[:,rows];pm=pm[:,rows];pb=pb[:,rows]
            pp=pm.cumsum(-1)-1
            original_prefix_offset=pm.sum(-1)[:,None]
            mass=mass[rows]
        elif self.method=='divprune':
            selected=divprune(hp[0,:n],target)
            rows=torch.cat([selected,torch.arange(n,P,device=hp.device)])
            hp,pm,pb,pp=hp[:,rows],pm[:,rows],pb[:,rows],pp[:,rows]
            mass=mass[rows]
        hs,sm,sb,cond=self.embed_suffix(state,noise,torch.ones(1,device=hp.device))
        sp=original_prefix_offset+sm.cumsum(-1)-1
        self.audit=[];cache=[]
        kept=n if self.method in ('fastv','specprune') else target
        for i in range(len(self.models[0].layers)):
            if spec is not None and i>1:
                chosen=spec.shrink(i,kept,int(pm[0,kept:].sum()))
                if chosen is not None and len(chosen)<kept:
                    gather=torch.cat([chosen,torch.arange(kept,len(rows),device=hp.device)])
                    rows,hp,pm,pp,mass=rows[gather],hp[:,gather],pm[:,gather],pp[:,gather],mass[gather]
                    kept=len(chosen)
            qp,_,gp=self.project(0,i,hp,pp)
            qs,_,gs=self.project(1,i,hs,sp,cond)
            if i==0:
                if self.method=='fastv':
                    selected=fastv(qp[0],qp[1],pm[0],prompt[-1],n,target)
                elif spec is not None:
                    scores=attention_prob(qp[0][:,:,prompt],qp[1],pm[0][None])[...,:n].mean(0)
                    selected=spec.early(scores,stable,target)
            if i==1 and self.method in ('fastv','specprune'):
                weights=mass.new_ones(target)
                assert selected.numel()==target and selected.unique().numel()==target
                rows=torch.cat([selected,torch.arange(n,P,device=hp.device)])
                hp=hp[:,rows];pm=pm[:,rows];pb=pb[:,rows];pp=pp[:,rows]
                qp=tuple(x[:,:,rows] for x in qp)
                mass=torch.ones(len(rows),device=hp.device);mass[:target]=weights
                kept=target
            prefix_allowed=pm[0][None,:]&pm[0][:,None]
            hp=self.finish(0,i,hp,qp,qp[1],qp[2],prefix_allowed,mass,gp)
            fullk=torch.cat([qp[1],qs[1]],2);fullv=torch.cat([qp[2],qs[2]],2)
            allowed=torch.cat([pm[:,None,:].expand(1,hs.shape[1],-1),suffix_mask(sm,sb)],-1)[0]
            if spec is not None and (i + 1 in spec.prune_layers or i == len(self.models[0].layers)-1):
                mass_action=attention_prob(qs[0],fullk,allowed)[:,:kept]
                spec.refine(i,mass_action)
                if i == len(self.models[0].layers)-1:
                    spec.remember(rows[:kept],mass_action.mean(0))
            hs=self.finish(1,i,hs,qs,fullk,fullv,allowed,torch.cat([mass,torch.ones(hs.shape[1],device=hs.device)]),gs,cond)
            actual=int((rows<n).sum())
            expected=kept
            assert actual==expected and qp[1].shape[2]==len(rows)
            cache.append((qp[1],qp[2],pm[0].clone(),mass.clone(),actual))
        # Prefix cache is never passed to an updating cache object.
        shapes=[(k.shape,v.shape) for k,v,*_ in cache]
        hs,_=self.models[1].norm(hs,cond=cond)
        velocity=model.action_out_proj(hs[:,-model.config.action_horizon:].float())
        dt=torch.tensor(-.1,dtype=torch.float32,device=hp.device)
        x=noise+dt*velocity
        time=torch.tensor(1.,dtype=torch.float32,device=hp.device)+dt
        self.audit.append({'flow_step':0,'visual_kv':[c[4] for c in cache],'prefix_cache_lengths':[c[0].shape[2] for c in cache],'suffix_cache_writes':0})
        for step in range(1,10):
            hs,sm,sb,cond=self.embed_suffix(state,x,time.expand(1))
            sp=original_prefix_offset+sm.cumsum(-1)-1
            for i,(k,v,pmask,weights,actual) in enumerate(cache):
                qs,_,gate=self.project(1,i,hs,sp,cond)
                keys=torch.cat([k,qs[1]],2);values=torch.cat([v,qs[2]],2)
                allowed=torch.cat([pmask[None].expand(hs.shape[1],-1),suffix_mask(sm,sb)[0]],-1)
                hs=self.finish(1,i,hs,qs,keys,values,allowed,torch.cat([weights,torch.ones(hs.shape[1],device=hs.device)]),gate,cond)
                assert (k.shape,v.shape)==shapes[i]
            hs,_=self.models[1].norm(hs,cond=cond)
            velocity=model.action_out_proj(hs[:,-model.config.action_horizon:].float())
            x=x+dt*velocity;time=time+dt
            self.audit.append({'flow_step':step,'visual_kv':[c[4] for c in cache],'prefix_cache_lengths':[c[0].shape[2] for c in cache],'suffix_cache_writes':0})
        self.selected = rows[rows<n]
        return x


def fastv(q, k, valid, last_prompt, n, budget):
    """FastV's preceding-layer attention from the last real prefix query."""
    kv = torch.arange(q.shape[1], device=q.device) // (q.shape[1] // k.shape[1])
    logits = q[0, :, last_prompt:last_prompt + 1].float() @ k[0, kv].float().transpose(-1, -2)
    weights = (logits * q.shape[-1]**-.5).masked_fill(~valid[None, None], -torch.inf).softmax(-1)
    return weights[:, 0, :n].mean(0).topk(budget).indices.sort().values


def divprune(features, budget):
    """Max-min cosine distance on the projected visual embeddings."""
    unit = normalize(features.float(), dim=-1)
    distances = 1 - unit @ unit.T
    nearest_other = distances.topk(2, dim=0, largest=False).values[1]
    selected = [nearest_other.argmax().view(1)]
    minimum = distances.index_select(0, selected[0])[0].clone()
    for _ in range(1, budget):
        minimum.index_fill_(0, selected[-1], -torch.inf)
        index = minimum.argmax().view(1)
        selected.append(index)
        minimum = torch.minimum(minimum, distances.index_select(0, index)[0])
    return torch.cat(selected).sort().values
