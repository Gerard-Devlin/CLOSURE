"""Recompute each frozen denoising step during backward to reduce training memory."""
import torch
from torch.utils.checkpoint import checkpoint

from .batch import BatchedClosure


class MemoryClosure(BatchedClosure):
    def action(self, cache, valid, offset, state, noise, steps=10):
        model=self.model

        def velocity(x,t):
            return model.denoise_step(state,valid,cache,x,t)

        x=noise
        dt=torch.tensor(-1.0/steps,device=state.device)
        time=torch.ones(state.shape[0],device=state.device)
        for _ in range(steps):
            update=(checkpoint(velocity,x,time,use_reentrant=False,preserve_rng_state=False)
                    if torch.is_grad_enabled() else velocity(x,time))
            x=x+dt*update
            time=time+dt
        return x
