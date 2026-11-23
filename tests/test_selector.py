import unittest

import torch

from closure_vla.graph import gpu_positions
from closure_vla.model import Positions
from closure_vla.selector import visual_representatives


class VisualLayoutTest(unittest.TestCase):
    def test_keeps_two_per_region_and_all_nonvisual_rows(self):
        gen = torch.Generator().manual_seed(7)
        k, v = [torch.randn(512, 8, generator=gen) for _ in range(2)]
        support = visual_representatives(k,v)
        self.assertEqual(support.numel(),64)
        self.assertEqual(support.unique().numel(),64)
        patch = support - 1
        regions = (patch//256)*16 + ((patch%256)//64)*4 + (patch%16)//4
        torch.testing.assert_close(regions.bincount(minlength=32), torch.full((32,),2))
        ids = Positions.fixed(600,support.tolist(),'cpu')
        fast = gpu_positions(torch.arange(600),support)
        torch.testing.assert_close(fast.wide,ids.wide)
        torch.testing.assert_close(fast.narrow,ids.narrow)
