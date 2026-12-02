"""Numerical/contract checks before starting the registered comparison."""
from types import SimpleNamespace
from pathlib import Path
import tempfile
import numpy as np
import torch
from torch import nn
from texture_metrics import threshold_at_recall,component_statistics
from fit_models import admissible,write_head
from core import fused_segmentation,PROTOCOL

torch.set_num_threads(2);torch.manual_seed(11)
pos=np.arange(37,dtype=np.float32)
t=threshold_at_recall(pos,.95)
assert np.mean(pos>=t)>=.95 and np.mean(pos>t)<.95
assert threshold_at_recall(np.array([0.]*10+[1.]*10),.95)==0.
truth=np.zeros((1,20,20),bool);truth[0,2,2]=True;truth[0,3,3]=True;truth[0,10:15,10:15]=True
alarm=truth.copy();alarm[0,3,3]=False
stats=component_statistics(alarm,truth)
assert stats['total_regions']==2 and stats['small_regions']==1
assert stats['small_region_mean_coverage']==.5 and stats['small_region_hit_rate']==1.
losses={k:{'nmse':.01} for k in ['raw','post','tail','contrast_2_1']};losses['contrast_mean']=.01
assert admissible(losses)
losses['contrast_2_1']['nmse']=.08
assert admissible(losses,False) and not admissible(losses,True)
assert isinstance(admissible(losses,True),bool)
a=nn.Conv2d(5,7,1);s=nn.Sequential(nn.Conv2d(7,1024,1),nn.BatchNorm2d(1024),nn.LeakyReLU(.2),nn.Conv2d(1024,1,1,bias=False)).eval()
teacher=SimpleNamespace(feature_adaptor=SimpleNamespace(projection=a),discriminator=SimpleNamespace(seg=s))
x=torch.randn(2,5,8,8)
with torch.inference_mode():torch.testing.assert_close(fused_segmentation(teacher)(x),s(a(x)),atol=2e-6,rtol=2e-5)
with tempfile.TemporaryDirectory(prefix='texture_budget_test_') as folder:
    for budget in [512,256]:
        row=dict(indices=list(range(budget)),readout=[.001]*budget,bias=0.)
        path=Path(folder)/f'{budget}.pt';write_head(teacher,path,row,budget)
        state=torch.load(path,weights_only=True);assert state['0.weight'].shape[0]==budget and state['3.weight'].shape[1]==budget
    try:write_head(teacher,Path(folder)/'bad.pt',dict(indices=list(range(512)),readout=[.001]*512,bias=0.),256)
    except RuntimeError:pass
    else:raise AssertionError('A256 model must never fall back to512 channels')
assert PROTOCOL['calibration_batch']==PROTOCOL['inference_batch']==PROTOCOL['profile_batch']==32
print('PASS: exact common recall with ties; 8-connected small-region coverage; ablation guards; fusion; physical256/512 budgets; no larger-budget fallback; batch32')
