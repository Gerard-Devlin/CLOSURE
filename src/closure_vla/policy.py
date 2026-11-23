import torch
from pathlib import Path
from statistics import mean
from .runtime import load_runtime, make_checkpoint_view
from .observations import actions, metrics

class Policy:
    def __init__(self,a):
        rt=load_runtime(a.runtime,a.libero,a.output,Path(__file__).resolve().with_name('sources.lock.json'))
        cfg=rt.PruneV2GenerateConfig(pretrained_checkpoint=str(make_checkpoint_view(a.checkpoint,a.output)),
            task_suite_name=a.suite,num_trials_per_task=1,seed=7,use_wandb=False,local_log_dir=str(a.output/'logs'),
            qk_config_json=None,qk_keep_enabled=False,use_dynamic_visual_strategy=False)
        rt.validate_config(cfg)
        rt.set_seed_everywhere(7)
        model,head,proprio,noise,processor=rt._initialize_components(cfg)
        rt.check_unnorm_key(cfg,model)
        for m in (model,head,proprio):
            m.eval().requires_grad_(False)
        self.rt,self.cfg,self.model,self.head,self.proprio,self.noise,self.processor=(rt,cfg,model,head,proprio,noise,processor)
        self.core=model.language_model.model
        self.core.config.use_cache=False
        stats=model.get_action_stats(cfg.unnorm_key)
        self.low=torch.as_tensor(stats['q01'],device='cuda',dtype=torch.float32)
        self.span=torch.as_tensor(stats['q99'],device='cuda',dtype=torch.float32)-self.low+1e-8
        self.action_mask=torch.as_tensor(stats.get('mask',[True]*7),device='cuda',dtype=torch.bool)

    def train_action(self,h):
        normal=self.head.predict_action(self.core.norm(h)[:,-57:-1]).reshape(8,7).float()
        return torch.where(self.action_mask,.5*(normal+1)*self.span+self.low,normal)

    def native_action(self,h):
        slots=torch.arange(h.shape[1]-57,h.shape[1]-1,device=h.device)
        return actions(self.core,self.model,self.head,h,slots,self.cfg.unnorm_key)

    def measure(self,pred,ref):
        return metrics(self.rt,self.cfg,pred,ref)


def average(rows):
    return {k:mean(r[k] for r in rows) for k in rows[0]}

