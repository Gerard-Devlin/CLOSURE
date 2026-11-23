"""Run selections extracted from the pinned upstream implementations."""
import ast, hashlib, math, textwrap, types
import numpy as np
import torch
from .sources import verified_source

def function(source, name, cls=None):
 tree=ast.parse(source)
 nodes=tree.body if cls is None else next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls).body
 node=next(n for n in nodes if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name)
 return textwrap.dedent(ast.get_source_segment(source,node))

class AuthorOps:
 def __init__(self, root, method):
  self.extracted = {}
  g = dict(torch=torch, np=np, math=math)
  if method == 'divprune':
   div=verified_source(root, 'div_arch.py')
   code='\n\n'.join(function(div,n,'LlavaMetaForCausalLM') for n in ['pairwise_cosine_similarity','DivPrune'])
   self.execute('DivPrune',code,g)
   self.div=types.SimpleNamespace()
   self.div.pairwise_cosine_similarity=types.MethodType(g['pairwise_cosine_similarity'],self.div)
   self.div.DivPrune=types.MethodType(g['DivPrune'],self.div)
  if method == 'fastv':
   fast=verified_source(root, 'fast_llama.py')
   start=fast.index('last_layer_attention = layer_outputs[1]',fast.index('def fastv_forward('))
   start=fast.rfind('\n',0,start)+1
   end=fast.index('# update seq length',start)
   code=textwrap.dedent(fast[start:end]).rstrip()
   code='def select_fastv(layer_outputs, device, seq_length_with_past, FASTV_r):\n'+textwrap.indent('FASTV_image_token_start_index = 1\nFASTV_image_token_length = 512\n'+code+'\nreturn keep_indexs','    ')
   self.execute('FastV',code,g);self.fast=g['select_fastv']

 def execute(self,name,code,g):
  self.extracted[name]=dict(sha256=hashlib.sha256(code.encode()).hexdigest(),source=code)
  exec(compile(code,'<official:'+name+'>','exec'),g)

 def div_indices(self,x,k):
  idx,_=self.div.DivPrune(x.float(),x.shape[0],threshold_ratio=k/x.shape[0])
  return idx.sort().values

 def fast_indices(self,attention,k):
  all_ids=self.fast((None,attention),attention.device,attention.shape[-1],1-k/512)
  return all_ids[(all_ids>=1)&(all_ids<=512)]-1
