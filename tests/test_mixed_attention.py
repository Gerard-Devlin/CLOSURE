"""Check that the mixed attention wire preserves values and learning paths."""
import unittest

import torch
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

from closure_vla.model import NarrowBlock, Positions, native_qkv, wide_update


class MixedBlockTest(unittest.TestCase):
    def test_grouped_heads_and_narrow_gradient(self):
        cfg=LlamaConfig(hidden_size=32,intermediate_size=64,num_attention_heads=4,
                        num_key_value_heads=2,num_hidden_layers=1)
        cfg._attn_implementation='sdpa'
        torch.manual_seed(9)
        layer=LlamaDecoderLayer(cfg,0).eval().requires_grad_(False)
        ids=Positions.fixed(580,range(1,65),'cpu')
        h=torch.randn(1,580,32)
        _,k,v=native_qkv(layer,h,ids.native)
        w=h.index_select(1,ids.wide)
        exact=wide_update(layer,w,ids,None,k.index_select(-2,ids.narrow),v.index_select(-2,ids.narrow))
        dense=layer(h,position_ids=ids.native[None],use_cache=False,cache_position=ids.native)[0]
        torch.testing.assert_close(exact,dense.index_select(1,ids.wide),rtol=1e-5,atol=1e-6)
        student=NarrowBlock(layer,8)
        z=torch.randn(1,448,8,requires_grad=True)
        newh,newz=student(layer,w,z,ids,None)
        self.assertEqual(newz.shape,z.shape)
        self.assertEqual(newh.shape,w.shape)
        newh.square().mean().backward()
        self.assertGreater(float(z.grad.abs().max()),0)
        self.assertGreater(float(student.qkv.weight.grad.abs().max()),0)
        self.assertTrue(all(p.grad is None for p in layer.parameters()))


if __name__=='__main__':
    unittest.main()
