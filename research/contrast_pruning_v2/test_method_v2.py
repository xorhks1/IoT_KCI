"""Meaningful numerical checks for the new spatial objective and safeguards."""
import numpy as np
import torch
from torchvision.transforms import GaussianBlur
from torch.nn import functional as F
from method_v2 import spatial_operator, sample_postprocessed, contrast_weights, choose_candidate

torch.set_num_threads(2)
torch.manual_seed(19)
r=spatial_operator()
h=torch.randn(7,64,64)
ys=torch.tensor([0,1,7,42,127,250,255]); xs=torch.tensor([255,0,128,11,240,0,255])
blur=GaussianBlur(25,4)
direct=blur(F.interpolate(h[None],size=(256,256),mode='bilinear',align_corners=False))[0]
torch.testing.assert_close(sample_postprocessed(h,r,ys,xs),direct[:,ys,xs].T,atol=1e-6,rtol=1e-5)
w=torch.randn(7)
torch.testing.assert_close(sample_postprocessed(h,r,ys,xs)@w,(direct*w[:,None,None]).sum(0)[ys,xs],atol=2e-6,rtol=1e-5)
for side in [2,4,8]:
    cy,cx=25,36
    yy,xx=torch.meshgrid(torch.arange(cy-side//2,cy+side//2),torch.arange(cx-side//2,cx+side//2),indexing='ij')
    yy,xx=yy.flatten(),xx.flatten()
    delta=torch.zeros(7,64,64); delta[:,yy,xx]=torch.randn(7,len(yy))
    pp=blur(F.interpolate(delta[None],size=(256,256),mode='bilinear',align_corners=False))[0]
    d=4*(side//2+2); y,x=4*cy+2,4*cx+2
    ring=torch.stack([pp[:,y+dy*d,x+dx*d] for dy,dx in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]]).mean(0)
    measured=contrast_weights(r,cy,cx,side,yy,xx)@delta[:,yy,xx].T
    torch.testing.assert_close(measured,pp[:,y,x]-ring,atol=1e-6,rtol=1e-5)
baseline={k:{'nmse':.1} for k in ['raw','post','tail']}; baseline['contrast_mean']=.2
bad={k:{'nmse':.1} for k in ['raw','post','tail']}; bad['tail']['nmse']=.11; bad['contrast_mean']=.05
assert choose_candidate([dict(name='bad',validation=bad,**{'lambda':1})],baseline) is None
good={k:{'nmse':.1} for k in ['raw','post','tail']}; good['contrast_mean']=.15
assert choose_candidate([dict(name='good',validation=good,**{'lambda':.1})],baseline)['name']=='good'
print('PASS: exact postprocessing operator, linear readout commutation, localized contrast, normal-fidelity fallback')
