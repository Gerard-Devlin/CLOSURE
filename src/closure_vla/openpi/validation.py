"""Development scoring with trajectory-keyed action noise."""
import hashlib

import torch
from torch import distributed as dist

from .records import observations, to_input

def demo_seed(row, epoch):
    key = f"{row['episode']}/{row['step']}/{epoch}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'little')


@torch.no_grad()
def evaluate(net, policy, examples, rank, world):
    result = torch.zeros(4, device='cuda',dtype=torch.float64)
    for example in examples[rank::world]:
        _, obs = to_input(policy, observations(example['frame'], example['language']))
        hidden, valid, pos, state = net.inputs(obs)
        teacher, _ = net.prefill(hidden,valid,pos,'dense_manual')
        student, _ = net.prefill(hidden,valid,pos,'closure')
        generator=torch.Generator(device='cuda').manual_seed(demo_seed(example,0))
        noise=torch.randn((1,net.model.config.action_horizon,net.model.config.action_dim),
                          generator=generator,device='cuda')
        offset=valid.sum(dim=1,keepdim=True)
        reference=net.action(teacher,valid,offset,state,noise)
        candidate=net.action(student,valid,offset,state,noise)
        error=(candidate-reference)[:,:5,:7]
        result[0]+=error.abs().mean()
        result[1]+=error[:,:,:3].cumsum(1).norm(dim=-1).max()
        result[2]+=torch.count_nonzero((candidate[:,:5,6]>0)!=(reference[:,:5,6]>0))
        result[3]+=1
    dist.all_reduce(result)
    mae, prefix, gripper, count=result.tolist()
    return dict(action_mae=mae/count, prefix_xyz=prefix/count, gripper_sign_errors=gripper/count,
                observations=int(count))
