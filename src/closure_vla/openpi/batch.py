"""Batch the existing π₀ training operators with per-image representative indices."""
import numpy as np
import torch
import jax
from transformers.cache_utils import DynamicCache

from .prefix import VISUAL, WIDE, PrefixClosure, positioned, qkv, read, tile_support, wide_update
from openpi.models.model import Observation


def input_batch(policy, rows):
    transformed = [policy._input_transform(row) for row in rows]
    tensors = jax.tree.map(lambda *xs: torch.as_tensor(np.stack(xs), device='cuda'), *transformed)
    return Observation.from_dict(tensors)


def batched_support(keys, values, wide_count=WIDE):
    batch = keys.shape[0]
    if wide_count != WIDE:
        wide = tile_support(keys, values, wide_count)
        positions = torch.arange(VISUAL, device=keys.device).expand(batch, -1)
        narrow = positions.scatter(1, wide, VISUAL).sort().values[:, :VISUAL - wide_count]
        return wide, narrow
    groups = torch.arange(VISUAL,device=keys.device).view(2,4,4,4,4)
    groups = groups.permute(0,1,3,2,4).reshape(32,16)
    k,v=(x[:,:,:VISUAL].transpose(1,2).flatten(2).float() for x in (keys,values))
    def scale(x):
        return x.square().mean(dim=(1,2),keepdim=True).sqrt().clamp_min(1e-8)
    features=torch.cat(((k/scale(k))[:,groups],(v/scale(v))[:,groups]),dim=-1)
    center=features-features.mean(dim=-2,keepdim=True)
    _, axes=torch.linalg.eigh(center @ center.transpose(-2,-1))
    axis=axes[...,-1]
    lower,upper=axis.argmin(-1),axis.argmax(-1)
    upper=torch.where(lower==upper,(lower+8)%16,upper)
    two=torch.stack((lower,upper),dim=-1)
    wide=groups.unsqueeze(0).expand(batch,-1,-1).gather(2,two).flatten(1).sort().values
    positions=torch.arange(VISUAL,device=keys.device).expand(batch,-1).clone()
    narrow=positions.scatter(1,wide,VISUAL).sort().values[:,:448]
    return wide,narrow


def row3(data, index):
    return data.gather(1,index.unsqueeze(-1).expand(-1,-1,data.shape[-1]))


def row4(data,index):
    return data.gather(2,index[:,None,:,None].expand(-1,data.shape[1],-1,data.shape[-1]))


def cache_scatter(wide,thin,rows,narrow,size):
    dst=wide.new_zeros((wide.shape[0],wide.shape[1],size,wide.shape[-1]))
    dst=dst.scatter(2,rows[:,None,:,None].expand_as(wide),wide)
    return dst.scatter(2,narrow[:,None,:,None].expand_as(thin),thin)


class BatchedClosure(PrefixClosure):
    def inputs(self, observation):
        images, masks, language, language_mask, state=self.model._preprocess_observation(observation,train=False)
        hidden,valid,_=self.model.embed_prefix(images,masks,language,language_mask)
        assert len(images)==3 and hidden.shape[1]==768+language.shape[1]
        assert bool((masks[0]&masks[1]&~masks[2]).all())
        hidden=torch.cat((hidden[:,:VISUAL],hidden[:,768:]),dim=1)
        valid=torch.cat((valid[:,:VISUAL],valid[:,768:]),dim=1)
        return hidden,valid,valid.long().cumsum(dim=1)-1,state

    def prefill(self, hidden, valid, positions, mode):
        if mode not in ('dense_manual','closure'):
            raise ValueError(mode)
        original_valid, original_positions=valid,positions
        cache=DynamicCache()
        rows=narrow=z=None
        for i,layer in enumerate(self.core.layers):
            attn=layer.self_attn
            q,k,v=positioned(attn,qkv(layer,hidden),self.core.rotary_emb(hidden,positions))
            if mode=='closure' and i==1:
                with torch.no_grad():
                    wide,narrow=batched_support(k,v,self.wide_count)
                text=torch.arange(VISUAL,valid.shape[1],device=wide.device).expand(wide.shape[0],-1)
                rows=torch.cat((wide,text),dim=1)
                z=self.encoder(row3(hidden,narrow))
                hidden=row3(hidden,rows)
                positions=positions.gather(1,rows)
                valid=valid.gather(1,rows)
                q,k,v=(row4(part,rows) for part in (q,k,v))
            if mode=='closure' and i:
                block=self.blocks[i-1]
                thin=block.qkv(z).split(block.sizes,dim=-1)
                rope=self.core.rotary_emb(z,original_positions.gather(1,narrow))
                nq,nk,nv=positioned(attn,thin,rope)
                k=cache_scatter(k,nk,rows,narrow,original_valid.shape[1])
                v=cache_scatter(v,nv,rows,narrow,original_valid.shape[1])
                if block.advance is None:
                    query_valid=valid
                else:
                    q=torch.cat((q,nq),dim=2)
                    query_valid=torch.cat((valid,original_valid.gather(1,narrow)),dim=1)
                key_valid=original_valid
            else:
                query_valid=key_valid=valid
            mask=self.model._prepare_attention_masks_4d(query_valid[:,:,None]&key_valid[:,None,:])
            attended=read(layer,q,k,v,mask)
            cache.update(k,v,i)
            if mode=='closure' and i and block.advance is not None:
                wide_output,thin_output=attended.split((hidden.shape[1],narrow.shape[1]),dim=1)
                z=block.advance_state(z,thin_output)
            else:
                wide_output=attended
            if i<len(self.core.layers)-1:
                hidden=wide_update(layer,hidden,wide_output)
        return cache,original_valid

    def action(self, cache, valid, offset, state, noise, steps=10):
        model=self.model
        expert=model.paligemma_with_expert
        expert.gemma_expert.model.config._attn_implementation='eager'
        x=noise
        batch=state.shape[0]
        dt=torch.tensor(-1.0/steps,device=state.device)
        time=torch.ones(batch,device=state.device)
        for _ in range(steps):
            hidden,padded,blocks,cond=model.embed_suffix(state,x,time)
            prefix_allowed=valid[:,None,:].expand(batch,padded.shape[1],-1)
            group=blocks.cumsum(-1)
            suffix_allowed=(group[:,None,:]<=group[:,:,None])&padded[:,None,:]&padded[:,:,None]
            mask=model._prepare_attention_masks_4d(torch.cat((prefix_allowed,suffix_allowed),dim=2))
            positions=offset+padded.cumsum(1)-1
            outputs,_=expert(attention_mask=mask,position_ids=positions,past_key_values=cache,
                             inputs_embeds=[None,hidden],use_cache=False,adarms_cond=[None,cond])
            velocity=model.action_out_proj(outputs[1][:,-model.config.action_horizon:].float())
            x=x+dt*velocity
            time=time+dt
        return x
