"""Run the author's OFT forward, adding a hard support cap at each mask edit."""
import ast,hashlib,sys,types
from pathlib import Path
import numpy as np
import torch
from skimage.util import view_as_blocks
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.cache_utils import StaticCache,DynamicCache
from .budget import BudgetAdapter
from .author_ops import function
from .sources import verified_source

class SpecAdapter(BudgetAdapter):
 def __init__(self,model,k,method,suite,sources):
  super().__init__(model,k,method,suite,sources)
  constants=types.ModuleType('experiments.robot.spec_prune_constants')
  exec(compile(verified_source(sources, 'spec_constants.py'),'spec_constants.py','exec'),constants.__dict__)
  # Correct the missing score update before the first dynamic pruning.
  assert constants.DYNAMIC_IMPORTANCE_UPDATE_LAYERS==(14,19,24)
  assert constants.DYNAMIC_PRUNE_LAYERS==(10,15,20,25)
  constants.DYNAMIC_IMPORTANCE_UPDATE_LAYERS=(9,14,19,24)
  sys.modules[constants.__name__]=constants;self.constants=constants
  helpers={};exec(compile(verified_source(sources, 'spec_helpers.py'),'spec_helpers.py','exec'),helpers)
  self.helpers=helpers
  source=verified_source(sources, 'spec_llama.py');code=function(source,'forward','LlamaModel')
  old='causal_mask = self._update_causal_mask(attention_mask, inputs_embeds, cache_position, past_seen_tokens)'
  assert code.count(old)==1
  code=code.replace(old,'causal_mask = None  # OFT native bidirectional mask; no padding in batch1')
  # Author attention accepts pruning metadata; the common OFT attention does
  # not. Keep metadata in the author controller and pass only native layer args.
  assert code.count('                    **kwargs,')==1
  code=code.replace('                    **kwargs,','')
  needle='nonlocal cache_position, position_ids, causal_mask, hidden_states'
  code=code.replace(needle,needle+'\n            sequence_mask = self._fixed_cap(sequence_mask, cache_position, layer_attention, NUM_PROMPT_TOKENS)')
  needle='hidden_states = self.norm(hidden_states)'
  code=code.replace(needle,needle+'\n        self._budget_output_ids = cache_position')
  g=dict(torch=torch,np=np,BaseModelOutputWithPast=BaseModelOutputWithPast,StaticCache=StaticCache,DynamicCache=DynamicCache,Optional=__import__('typing').Optional,List=list,Tuple=tuple,Union=__import__('typing').Union)
  self.ops.execute('SpecPrune-forward-fixed-cap',code,g);self.author_forward=types.MethodType(g['forward'],self.core)
  for name in ['_as_token_tensor','task_relevant_set','high_attn_score']:
   src=function(source,name,'LlamaModel');self.ops.execute('SpecPrune-'+name,src,g)
   setattr(self.core,name,g[name] if name=='_as_token_tensor' else types.MethodType(g[name],self.core))
  self.core._fixed_cap=self.cap
  for li,layer in enumerate(self.core.layers):
   layer.layer_idx=li
   self.handles.append(layer.register_forward_pre_hook(self.layer_pre(li),with_kwargs=True))
   self.handles.append(layer.self_attn.register_forward_hook(self.attn_post(li),with_kwargs=True))
  self.reset()

 def reset(self):
  super().reset();self.previous_indices=None;self.previous_images=None;self.images_history=[];self.precise=False;self.ledger=[];self.before={};self.action_sum=np.zeros(7,dtype=np.float64)
  if hasattr(self,'core'):
   self.core.dynamic_importance_confidence={};self.core.dynamic_importance_episode_key=None;self.core.dynamic_importance_last_infer_step=None

 def layer_pre(self,li):
  def hook(module,args,kw):
   self.current_layer=li
   ids=kw['position_ids'][0];self.before[li]=ids.detach().clone();n=int(((ids>=1)&(ids<=512)).sum())
   self.ledger.append(dict(layer=li,q_visual=n,k_visual=n,v_visual=n,mlp_visual=n,cache_visual=0,visual_union=n,q_length=len(ids),k_length=len(ids),v_length=len(ids),logical_ids=ids[(ids>=1)&(ids<=512)].cpu().tolist()))
  return hook

 def attn_post(self,li):
  def hook(module,args,kw,out):
   p=out[1];ids=self.before[li]
   assert p is not None and p.shape[-2:]==(len(ids),len(ids)),('Actual attention extent',li,p.shape,len(ids))
  return hook

 def cap(self,mask,ids,attention,num_prompt):
  # Only the first post-block0 union may be completed. Later masks retain the
  # author's additional pruning (<=K). Every nonvisual role is protected.
  vis=(ids>=1)&(ids<=512);candidate=mask&vis
  if self.current_layer in self.constants.DYNAMIC_PRUNE_LAYERS:
   score=self.core.token_importance_scores[vis]
   event=dict(layer=self.current_layer,visual_before=int(vis.sum()),native_visual_after=int(candidate.sum()),nonzero_scores=int((score!=0).sum()),finite=bool(torch.isfinite(score).all()))
   assert event['finite'],'Nonfinite visual importance'
   if event['native_visual_after']<event['visual_before']:assert event['nonzero_scores']>0,'Refuse all-zero-score pruning'
   self.importance_events.append(event)
  target=self.k if len(ids)==self.full_length else min(self.k,int(candidate.sum()))
  if int(candidate.sum())>target or len(ids)==self.full_length:
   ts=(ids>=513+10)&(ids<513+num_prompt)
   assert bool(ts.any()),'Empty native SpecPrune text reference'
   score=attention.float().mean(1)[0][ts].mean(0)
   order=torch.argsort(score,descending=True,stable=True);order=order[vis[order]]
   ranked=torch.cat([order[candidate[order]],order[~candidate[order]]])
   mask=~vis;mask[ranked[:target]]=True
  else:mask=mask|~vis
  assert int((mask&vis).sum())<=self.k
  return mask

 def observe_action(self,action):
  a=np.asarray(action);c=self.constants;v=np.linalg.norm(a[:3]);xy=np.linalg.norm(a[:2]);rot=np.linalg.norm(a[3:6]);z=a[2]
  self.action_sum+=a
  if self.precise:self.precise=not (z>c.PRECISE_EXIT_Z_THRES or rot>c.PRECISE_EXIT_ROT_THRES)
  else:self.precise=bool(v<c.VELOCITY_THRES or xy<c.XY_THRES and z<c.Z_THRES and rot<c.ROT_THRES)

 def observe_observation(self,obs):
  # The native OFT loop already prepares an observation on EVERY control step,
  # including steps served from its action queue. No extra image is requested.
  self.images_history.append([np.asarray(obs[x]).copy() for x in ['full_image','wrist_image']])
  self.images_history=self.images_history[-6:]

 def prepare(self,images):
  super().prepare(images)
  lag=min(int((-16/3*np.linalg.norm(self.action_sum[:3])/6+22/3))+3,6)
  if self.calls and len(self.images_history)>=lag:
   from experiments.robot.openvla_utils import resize_image_for_policy,center_crop_image
   from PIL import Image
   self.previous_images=[np.asarray(center_crop_image(Image.fromarray(resize_image_for_policy(x,224)))) for x in self.images_history[-lag]]
  else:self.previous_images=[np.asarray(x).copy() for x in images]
  self.action_sum[:]=0

 @torch.no_grad()
 def decode(self,**kw):
  assert not kw.get('use_cache') and self.frame is not None
  h=kw['inputs_embeds'];self.full_length=h.shape[1];self.ledger=[];self.before={};self.importance_events=[]
  c=self.constants;static=[]
  for camera in range(2):
   if self.previous_images is None:idx=np.array([],dtype=int)
   else:idx=self.helpers['get_similarity_indices'](self.images[camera],self.previous_images[camera],
    top_k=(c.PRIMARY_TOPK_PRECISE if self.precise else c.PRIMARY_TOPK) if camera==0 else (c.WRIST_TOPK_PRECISE if self.precise else c.WRIST_TOPK),
    sim_threshold=c.PRIMARY_SIM_THRESHOLD if camera==0 else c.WRIST_SIM_THRESHOLD,view='primary' if camera==0 else 'wrist')
   static.append(idx)
  cfg=types.SimpleNamespace(token_prune=self.k<512,dynamic_prune=self.k<512)
  kwargs=dict(kw);kwargs.update(output_attentions=True,precise_mode=self.precise,num_prompt=self.frame[0]-514,
   skip_layer_list=[],high_similarity_indices=static[0],high_similarity_indices_wrist=static[1],prev_attn_indices=self.previous_indices,
   infer_step=self.calls+1,episode_id='current',action_token_count=56)
  out=self.author_forward(cfg=cfg,**kwargs);self.output_ids=self.core._budget_output_ids
  if self.k<512:
   p=c.ATTN_TOPK_PRECISE if self.precise else c.ATTN_TOPK;w=c.ATTN_TOPK_PRECISE_WRIST if self.precise else c.ATTN_TOPK_WRIST
   self.previous_indices=torch.cat([self.helpers['get_layer_attn_indices'](out.attentions,p//2,True,[14,30]),self.helpers['get_layer_attn_indices'](out.attentions,w//2,False,[14,30])]).to(h.device)
  self.previous_images=[x.copy() for x in self.images] if self.images is not None else None
  kept=int(((self.output_ids>=1)&(self.output_ids<=512)).sum())
  assert self.ledger[0]['visual_union']==512
  assert all(x['visual_union']<=self.k for x in self.ledger[1:])
  self.last=dict(method=self.method,budget=self.k,kept_visual=kept,layers=self.ledger,full_prefix_blocks=1,probe_qkv_full=False,
   first_post_prefix_visual=self.ledger[1]['visual_union'],decoder_traversals=1,extra_dense_forwards=0,
   exact_k=False,budget_policy='K after block0 cap; native further pruning retained',precise_mode=self.precise,
   cache_visual=0,visual_qkv_token_layers=sum(r['q_visual'] for r in self.ledger),visual_attention_token_layers=sum(r['k_visual'] for r in self.ledger),visual_mlp_token_layers=sum(r['mlp_visual'] for r in self.ledger))
  self.last.update(importance_update_layers=list(c.DYNAMIC_IMPORTANCE_UPDATE_LAYERS),importance_events=self.importance_events,schedule_correction='missing-before-first-prune update at block9')
  self.calls+=1
  # Attention maps are used above for the original static-history update only.
  return BaseModelOutputWithPast(last_hidden_state=out.last_hidden_state,hidden_states=out.hidden_states,past_key_values=None,attentions=None)
