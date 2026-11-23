"""Retain the native FP32 policy while batching independent simulation queries."""
import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from .batch import BatchedClosure, batched_support, input_batch, row3, row4
from .prefix import VISUAL, positioned, qkv, read, wide_update
from .runtime import setup


def support128(k,v):
    groups=torch.arange(VISUAL,device=k.device).reshape(2,8,2,4,4)
    groups=groups.permute(0,1,3,2,4).reshape(64,8)
    def normalized(x):
        x=x[:,:,:VISUAL].transpose(1,2).flatten(2).float()
        return x/x.square().mean(dim=(1,2),keepdim=True).sqrt().clamp_min(1e-8)
    z=torch.cat((normalized(k)[:,groups],normalized(v)[:,groups]),dim=-1)
    z=z-z.mean(dim=-2,keepdim=True)
    _,vectors=torch.linalg.eigh(z @ z.transpose(-2,-1))
    axis=vectors[...,-1]
    lo,hi=axis.argmin(-1),axis.argmax(-1)
    hi=torch.where(lo==hi,(lo+4)%8,hi)
    return groups.expand(k.shape[0],-1,-1).gather(2,torch.stack((lo,hi),-1)).flatten(1).sort().values


class EvaluationModel(BatchedClosure):
    def prefill(self, hidden, valid, positions, mode):
        if mode not in ('hard','hard128'):
            return super().prefill(hidden,valid,positions,mode)
        cache=DynamicCache()
        for i,layer in enumerate(self.core.layers):
            q,k,v=positioned(layer.self_attn,qkv(layer,hidden),self.core.rotary_emb(hidden,positions))
            if i==1:
                selected=(batched_support(k,v)[0] if mode=='hard' else support128(k,v))
                text=torch.arange(VISUAL,valid.shape[1],device=k.device).expand(k.shape[0],-1)
                rows=torch.cat((selected,text),dim=1)
                hidden=row3(hidden,rows)
                valid=valid.gather(1,rows)
                positions=positions.gather(1,rows)
                first_key,first_value=cache[0]
                cache=DynamicCache()
                cache.update(row4(first_key,rows),row4(first_value,rows),0)
                q,k,v=tuple(row4(x,rows) for x in (q,k,v))
            mask=self.model._prepare_attention_masks_4d(valid[:,:,None]&valid[:,None,:])
            output=read(layer,q,k,v,mask)
            cache.update(k,v,i)
            if i<len(self.core.layers)-1:
                hidden=wide_update(layer,hidden,output)
        return cache,valid


class Engine:
    def __init__(self, backbone, base_checkpoint, checkpoint=None):
        self.reference,self.policy,self.native=setup(backbone, base_checkpoint)
        config = self.reference.model.config
        self.noise_shape = (config.action_horizon, config.action_dim)
        self.net=EvaluationModel(self.reference.model).cuda().eval()
        if checkpoint:
            state=torch.load(checkpoint,map_location='cpu',weights_only=True)
            self.net.load_state_dict(state['weights'])
            self.reference.load_state_dict(state['weights'])
        torch.set_float32_matmul_precision('highest')

    @torch.no_grad()
    def predict(self, data, noise, mode):
        obs=input_batch(self.policy,data)
        noise=torch.as_tensor(np.stack(noise),device='cuda')
        if mode=='dense':
            action=self.native('cuda',obs,noise=noise,num_steps=10)
        else:
            action=self.net.sample(obs,noise,mode)
        state=obs.state.cpu().numpy()
        commands=action.cpu().numpy()
        out=np.stack([self.policy._output_transform(dict(state=s,actions=a))['actions']
                      for s,a in zip(state,commands)])
        assert out.shape==(len(data),self.noise_shape[0],7) and np.isfinite(out).all(),out.shape
        return out
