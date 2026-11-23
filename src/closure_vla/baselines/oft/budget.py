"""OFT transport for pinned author selections, with physical token accounting."""
import types
import torch
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb,repeat_kv
from .author_ops import AuthorOps

class BudgetAdapter:
 def __init__(self,model,k,method,suite,sources):
  assert method in ('fastv','divprune','specprune') and 1<=k<=512
  self.model=model;self.lm=model.language_model;self.core=self.lm.model
  self.k=k;self.method=method;self.suite=suite;self.ops=AuthorOps(sources,method)
  self.saved_regress=model._regression_or_discrete_prediction;self.saved_core=self.core.forward
  self.saved_predict=model.predict_action;self.handles=[];self.reset()
  def regress(_,*args,**kw):return self.regress(*args,**kw)
  def decode(_, *args,**kw):
   if args:raise RuntimeError('Unexpected positional decoder input')
   return self.decode(**kw)
  model._regression_or_discrete_prediction=types.MethodType(regress,model)
  self.core.forward=types.MethodType(decode,self.core)

 def reset(self):
  self.last={};self.frame=None;self.images=None;self.z=0.;self.vision_q=[];self.vision_k=[];self.calls=0

 def prepare(self,images):
  self.images=images;self.vision_q=[];self.vision_k=[]

 def close(self):
  self.model._regression_or_discrete_prediction=self.saved_regress;self.core.forward=self.saved_core
  for h in self.handles:h.remove()

 def regress(self,input_embeddings,all_actions_mask,projected_patch_embeddings,attention_mask,labels,NUM_PATCHES,NUM_PROMPT_TOKENS,action_head=None):
  assert action_head is not None and projected_patch_embeddings.shape[1] in (512,513)
  h,mask=self.model._build_multimodal_attention(input_embeddings*~all_actions_mask.unsqueeze(-1),projected_patch_embeddings,attention_mask)
  start=1+NUM_PATCHES+NUM_PROMPT_TOKENS;count=56
  assert start+count==h.shape[1]-1 and h.shape[0]==1 and self.frame is None
  self.frame=(start,count,1+NUM_PATCHES)
  try:
   out=self.lm(inputs_embeds=h,attention_mask=mask,use_cache=False,output_attentions=False,output_hidden_states=True,return_dict=True)
  finally:self.frame=None
  full_ids=torch.arange(h.shape[1],device=h.device)
  nonvisual=full_ids[(full_ids==0)|(full_ids>512)]
  actual_nonvisual=self.output_ids[(self.output_ids==0)|(self.output_ids>512)]
  assert torch.equal(nonvisual,actual_nonvisual),'Nonvisual token role was dropped/reordered'
  action_ids=torch.arange(start,start+count,device=h.device)
  ix=torch.searchsorted(self.output_ids,action_ids)
  assert torch.equal(self.output_ids[ix],action_ids)
  ah=out.hidden_states[-1][:,ix]
  actions=action_head.predict_action(ah).reshape(8,7).float().cpu().detach().numpy()
  self.z=float(abs(actions[-1,2]));return actions,ah

 @staticmethod
 def qkv(layer,h,ids):
  a=layer.self_attn;x=layer.input_layernorm(h);b,l=x.shape[:2]
  q=a.q_proj(x).view(b,l,a.num_heads,a.head_dim).transpose(1,2)
  k=a.k_proj(x).view(b,l,a.num_key_value_heads,a.head_dim).transpose(1,2)
  v=a.v_proj(x).view(b,l,a.num_key_value_heads,a.head_dim).transpose(1,2)
  cos,sin=a.rotary_emb(v,ids[None]);q,k=apply_rotary_pos_emb(q,k,cos,sin)
  return q,k,v

 @staticmethod
 def finish(layer,h,q,k,v):
  a=layer.self_attn;k=repeat_kv(k,a.num_key_value_groups);v=repeat_kv(v,a.num_key_value_groups)
  y=F.scaled_dot_product_attention(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False)
  h=h+a.o_proj(y.transpose(1,2).contiguous().reshape_as(h))
  return h+layer.mlp(layer.post_attention_layernorm(h))

 @torch.no_grad()
 def decode(self,input_ids=None,attention_mask=None,position_ids=None,past_key_values=None,inputs_embeds=None,use_cache=None,output_attentions=None,output_hidden_states=None,return_dict=None,cache_position=None):
  assert inputs_embeds is not None and input_ids is None and past_key_values is None and not use_cache and not output_attentions and return_dict and output_hidden_states
  assert self.frame is not None and position_ids is None and cache_position is None
  h=inputs_embeds;ids=torch.arange(h.shape[1],device=h.device);initial_len=len(ids)
  if attention_mask is not None:assert bool(attention_mask.all()),'Padding needs an explicit mask adapter'
  selection=None;detail=[];ledger=[];all_h=()
  if self.k<512:
   if self.method=='divprune':selection=self.ops.div_indices(h[0,1:513],self.k)+1
  for li,layer in enumerate(self.core.layers):
   if selection is not None and (li==0 and self.method!='fastv' or li==1 and self.method=='fastv'):
    keep=torch.isin(ids,selection)|(ids==0)|(ids>512);h=h[:,keep];ids=ids[keep]
   all_h+=(h,)
   q,k,v=self.qkv(layer,h,ids)
   # Audit the real projection outputs and actual tensors supplied to SDPA.
   n=int(((ids>=1)&(ids<=512)).sum())
   assert q.shape[-2]==k.shape[-2]==v.shape[-2]==len(ids)
   row=dict(layer=li,q_visual=n,k_visual=n,v_visual=n,mlp_visual=n,cache_visual=0,visual_union=n,
    q_length=q.shape[-2],k_length=k.shape[-2],v_length=v.shape[-2],logical_ids=ids[(ids>=1)&(ids<=512)].cpu().tolist())
   h=self.finish(layer,h,q,k,v)
   if self.method=='fastv' and li==0 and self.k<512:
    a=layer.self_attn
    p=torch.matmul(q,repeat_kv(k,a.num_key_value_groups).transpose(-2,-1))/(a.head_dim**.5)
    p=torch.softmax(p,dim=-1,dtype=torch.float32).to(q.dtype)
    selection=self.ops.fast_indices(p,self.k)+1
    row['extra_score_qk']=True
   ledger.append(row)
  h=self.core.norm(h);all_h+=(h,);self.output_ids=ids
  kept=int(((ids>=1)&(ids<=512)).sum());assert kept==self.k
  for row in ledger:
   allowed=512 if self.method=='fastv' and row['layer']==0 else self.k
   assert row['visual_union']==allowed and len(set(row['logical_ids']))==allowed
  visual=ids[(ids>=1)&(ids<=512)]
  self.last=dict(method=self.method,budget=self.k,kept_visual=kept,camera_counts=[int((visual<=256).sum()),int((visual>256).sum())],
   layers=ledger,full_prefix_blocks=1 if self.method=='fastv' else 0,probe_qkv_full=False,
   input_length=initial_len,output_length=len(ids),source_selection_details=detail,decoder_traversals=1,
   visual_qkv_token_layers=sum(r['q_visual'] for r in ledger),visual_attention_token_layers=sum(r['k_visual'] for r in ledger),
   visual_mlp_token_layers=sum(r['mlp_visual'] for r in ledger),extra_dense_forwards=0)
  self.calls+=1
  return BaseModelOutputWithPast(last_hidden_state=h,past_key_values=None,hidden_states=all_h,attentions=None)
