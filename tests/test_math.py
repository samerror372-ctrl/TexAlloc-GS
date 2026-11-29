"""Mechanism tests for the single retained method; no training data are needed."""
from pathlib import Path
import json
import unittest
import torch
from texalloc.config import load_config
from texalloc.geometry import mixed_children,ranked_selection
from texalloc.rgb_weight import rgb_weights
from texalloc.schedule import Schedule
from texalloc.texture_evidence import deficit_tensor,choose_axes


class MathTests(unittest.TestCase):
    def setUp(self):self.cfg=load_config()

    def test_matching_and_missing_texture(self):
        g=torch.tensor([[[.7,0.,.1]]],device='cuda');a=torch.ones(1,1,device='cuda')*.01
        d,valid,_=deficit_tensor(g,g,a,self.cfg['texture'])
        self.assertTrue(bool(valid.all()));self.assertTrue(torch.equal(d,torch.zeros_like(d)))
        d,valid,_=deficit_tensor(g,torch.zeros_like(g),a,self.cfg['texture'])
        self.assertTrue(bool(valid.all()));self.assertGreater(float(d[...,0].sum()),0)

    def test_orientation_conflict_is_excluded(self):
        g=torch.tensor([[[.7,0.,.1]]],device='cuda');r=torch.tensor([[[.1,0.,.7]]],device='cuda')
        d,valid,conflict=deficit_tensor(g,r,torch.ones(1,1,device='cuda')*.01,self.cfg['texture'])
        self.assertTrue(bool(conflict.all()));self.assertFalse(bool(valid.any()))
        self.assertTrue(torch.equal(d,torch.zeros_like(d)))

    def test_axis_fallback(self):
        scores=torch.tensor([[1.,4.,2.],[0.,0.,0.]],device='cuda')
        axes,routed,_,_=choose_axes(scores,torch.tensor([1.,0.],device='cuda'),
            torch.tensor([.3,0.],device='cuda'),torch.tensor([.8,0.],device='cuda'),
            torch.tensor([2,0],device='cuda'),self.cfg['texture'])
        self.assertEqual(axes.tolist(),[1,0]);self.assertEqual(routed.tolist(),[True,False])

    def test_mixture_moments_for_two_and_four_children(self):
        xyz=torch.tensor([[1.,2.,3.]],device='cuda');scales=torch.tensor([[2.,3.,4.]],device='cuda')
        quaternion=torch.tensor([[1.,0.,0.,0.]],device='cuda');axis=torch.tensor([2],device='cuda')
        for extra in [False,True]:
            centers,widths,parent=mixed_children(xyz,scales,quaternion,axis,torch.tensor([extra],device='cuda'))
            self.assertEqual(len(centers),4 if extra else 2)
            mean=centers.mean(0);d=centers-mean
            covariance=torch.diag_embed(widths.square()).mean(0)+d.T@d/len(d)
            self.assertTrue(torch.allclose(mean,xyz[0],atol=1e-6))
            self.assertTrue(torch.allclose(covariance,torch.diag(scales[0].square()),atol=2e-6))
            self.assertTrue(bool((parent==0).all()))

    def test_quota_gate_and_zero_scores(self):
        values=torch.tensor([0.,2.,1.,4.],device='cuda');valid=torch.tensor([True,True,False,True],device='cuda')
        for quota in [0,1,2,20]:
            selected=ranked_selection(values,valid,quota,torch.Generator(device='cuda').manual_seed(19))
            self.assertEqual(int(selected.sum()),min(quota,int(valid.sum())))
            self.assertFalse(bool((selected&~valid).any()))
        selected=ranked_selection(torch.zeros_like(values),valid,3,torch.Generator(device='cuda').manual_seed(19))
        self.assertEqual(int(selected.sum()),3)

    def test_discrete_rgb_window(self):
        s=Schedule(self.cfg['schedule'])
        self.assertEqual(len(s.capacity_events),28)
        self.assertEqual(s.intervention(1000),0.);self.assertEqual(s.intervention(1001),1.)
        self.assertEqual(s.intervention(1002),0.);self.assertGreater(s.intervention(1010),0.)
        self.assertEqual(s.intervention(1401),0.);self.assertEqual(s.intervention(1500),0.)
        self.assertEqual(s.intervention(1501),1.)
        self.assertTrue(all(s.intervention(t)==0. for t in range(15000,30001)))

    def test_normalized_detached_rgb_weights(self):
        target=torch.zeros(3,8,8,device='cuda');image=target.clone();image[:,:4]=.1;image.requires_grad_(True)
        tensor=torch.zeros(1,3,8,8,device='cuda');amp=torch.zeros(8,8,device='cuda')
        weights=rgb_weights(target,image,tensor,tensor,amp,amp,1.,self.cfg['rgb_weight'])
        self.assertFalse(weights.requires_grad);self.assertAlmostEqual(float(weights.mean()),1.,places=6)
        self.assertGreater(float(weights[:4].mean()),float(weights[4:].mean()))


if __name__=='__main__':unittest.main(verbosity=2)
