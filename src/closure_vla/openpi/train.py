"""Train frozen-backbone CLOSURE on all demonstration frames in a single full pass."""
import argparse
import hashlib
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import distributed as dist, nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Dataset, DataLoader, DistributedSampler

from .batch import BatchedClosure, input_batch
from .memory import MemoryClosure
from .prefix import WIDE
from .validation import evaluate
from .records import write_json
from .runtime import add_runtime_arguments, setup


class Frames(Dataset):
    def __init__(self, episodes):
        self.episodes=episodes
        self.samples=[(idx,step) for idx,ep in enumerate(episodes) for step in range(ep['length'])]

    @lru_cache(maxsize=16)
    def mapped(self, index):
        path=Path(self.episodes[index]['directory'])
        return tuple(np.load(path/name,mmap_mode='r',allow_pickle=False)
                     for name in ('rgb.npy','wrist.npy','state.npy'))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        episode,step=self.samples[index]
        ep=self.episodes[episode]
        rgb,wrist,state=self.mapped(episode)
        seed=f"{ep['id']}/{step}/full-endpoint".encode()
        seed=int.from_bytes(hashlib.sha256(seed).digest()[:8],'little')
        datum={'observation/image':rgb[step].copy(),'observation/wrist_image':wrist[step].copy(),
               'observation/state':state[step].copy(),'prompt':ep['language']}
        return datum,seed


def collate(rows):
    return list(zip(*rows))


def noise_batch(net,seeds,device='cuda'):
    shape=(net.model.config.action_horizon,net.model.config.action_dim)
    return torch.stack([torch.randn(shape,generator=torch.Generator(device=device).manual_seed(seed),device=device)
                        for seed in seeds])


class Objective(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net=net

    def forward(self, obs, noise):
        net=self.net
        with torch.no_grad():
            prefix,valid,pos,state=net.inputs(obs)
            dense,_=net.prefill(prefix,valid,pos,'dense_manual')
            offset=valid.sum(1,keepdim=True)
            reference=net.action(dense,valid,offset,state,noise)
        sparse,_=net.prefill(prefix,valid,pos,'closure')
        estimate=net.action(sparse,valid,offset,state,noise)
        error=estimate-reference
        executed=F.smooth_l1_loss(estimate[:,:5,:7],reference[:,:5,:7],beta=.08)
        accumulated=error[:,:5,:3].cumsum(1)/5
        xyz=F.smooth_l1_loss(accumulated,torch.zeros_like(accumulated),beta=.08)
        horizon=F.smooth_l1_loss(estimate,reference,beta=.10)
        grip=F.smooth_l1_loss(estimate[:,:5,6],reference[:,:5,6],beta=.08)
        terms,weights=[],[]
        for layer in range(1,len(dense)):
            for field,(value,teacher) in enumerate(zip(sparse[layer],dense[layer])):
                weight=(3. if field==1 else 2.) if layer>=13 else 1.
                weights.append(weight)
                ref=teacher[:,:,:512]
                error=(value[:,:,:512]-ref).square().mean((1,2,3))
                scale=ref.square().mean((1,2,3)).clamp_min(1e-6)
                terms.append(weight*(error/scale).mean())
        kv=torch.stack(terms).sum()/sum(weights)
        loss=executed+.35*xyz+.12*horizon+.12*grip+.06*kv
        return loss,torch.stack((executed.detach(),xyz.detach(),horizon.detach(),kv.detach()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--initial',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--precision',choices=('highest','high'),default='high')
    p.add_argument('--lr',type=float,default=9e-6)
    p.add_argument('--memory-fraction',type=float,default=1.0)
    add_runtime_arguments(p)
    a=p.parse_args()
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    if a.memory_fraction<1.0:
        torch.cuda.set_per_process_memory_fraction(a.memory_fraction,local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local))
    rank,world=dist.get_rank(),dist.get_world_size()
    if rank==0:
        a.output.mkdir(parents=True,exist_ok=False)
    dist.barrier()
    assert (a.data/'COMPLETE').exists()
    doc=json.loads((a.data/'manifest.json').read_text())
    expected={'libero_spatial':(389,43),'libero_object':(411,43),'libero_goal':(384,44),'libero_10':(341,38)}[doc['suite']]
    assert (len(doc['train']),len(doc['dev']))==expected
    assert not {r['id'] for r in doc['train']}&{r['id'] for r in doc['dev']}
    train=Frames(doc['train'])
    assert len(train)==doc['train_frames']
    dev=[row for ep in doc['dev'] for row in ep['observations']]
    initial=torch.load(a.initial,map_location='cpu',weights_only=True)
    wide_count = initial.get('wide_count', WIDE)
    exact,policy,_=setup(a.backbone, a.base_checkpoint, wide_count=wide_count)
    executor = MemoryClosure if a.backbone == 'pi05' or wide_count in (32, 128) else BatchedClosure
    batched=executor(exact.model, wide_count=wide_count).cuda()
    batched.load_state_dict(initial['weights'])
    module=DistributedDataParallel(Objective(batched),device_ids=[local],broadcast_buffers=False)
    opt=torch.optim.AdamW(batched.parameters(),lr=a.lr,weight_decay=0.)
    sampler=DistributedSampler(train,num_replicas=world,rank=rank,shuffle=True,seed=7)
    loader=DataLoader(train,batch_size=a.batch,sampler=sampler,collate_fn=collate)
    keys=dict(batched.named_parameters())
    ema={k:p.detach().clone() for k,p in keys.items()}
    total=len(loader)
    logs=[]

    def validate(label,weights,step):
        torch.set_float32_matmul_precision('highest')
        exact.load_state_dict(weights)
        stats=evaluate(exact,policy,dev,rank,world)
        torch.set_float32_matmul_precision(a.precision)
        if rank==0:
            logs.append(dict(checkpoint=label,step=step,fraction=step/total,**stats))
            write_json(a.output/'dev.json',logs)
            print('DEV',label,step,total,json.dumps(stats),flush=True)
        return stats

    if rank==0:
        print('RUN',len(train),'frames',world,'ranks',a.batch,'batch per rank',total,'steps',
              a.precision,flush=True)
    validate('initial',batched.state_dict(),0)
    start=time.monotonic()
    losses=torch.zeros(4,device='cuda')
    for step,(data,seeds) in enumerate(loader,1):
        obs=input_batch(policy,data)
        noise=noise_batch(batched,seeds)
        lr=a.lr*min(1.,step/30.)*(.30+.70*(1+math.cos(math.pi*step/total))*.5)
        for group in opt.param_groups:
            group['lr']=lr
        opt.zero_grad(set_to_none=True)
        loss,terms=module(obs,noise)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(batched.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for k,param in keys.items():
                ema[k].lerp_(param,.012)
        losses+=terms
        if step%10==0 or step==total:
            dist.all_reduce(losses)
            if rank==0:
                avg=(losses/(world*(10 if step%10==0 else step%10))).tolist()
                print('TRAIN',step,total,'frames_seen',min(step*a.batch*world,len(train)),
                      'loss',avg,'grad',round(norm.item(),3),'seconds',round(time.monotonic()-start,2),
                      'peak_gib',round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
            losses.zero_()
        if step in {total//4,total//2,3*total//4}:
            validate('progress',batched.state_dict(),step)
    weights=batched.state_dict()
    last=validate('last',weights,total)
    ema_weights={**weights,**ema}
    averaged=validate('ema',ema_weights,total)
    if rank==0:
        label,selected,stats=('ema',ema_weights,averaged) if averaged['action_mae']<last['action_mae'] else (
            'last',weights,last)
        torch.save(dict(weights=selected,wide_count=wide_count,
                        fit_episodes=len(doc['train']),fit_observations=len(train),
                        selected_fraction=1.0,selected_epoch=1,selected_variant=label,dev=stats,
                        batch_per_rank=a.batch,training_precision=a.precision),
                   a.output/'weight.tmp')
        (a.output/'weight.tmp').replace(a.output/'closure.pt')
        write_json(a.output/'selection.json',dict(variant=label,steps=total,frames=len(train),dev=stats))
        print('FIT COMPLETE',len(train),'steps',total,'selected',label,flush=True)
        (a.output/'COMPLETE').touch()
    dist.destroy_process_group()


if __name__=='__main__':
    main()
