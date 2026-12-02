"""Test VJP correctness, exact structured slicing, and synthetic-only scoring."""
import copy
import json
import sys
from pathlib import Path
import torch
from torch import nn
from torchvision.models import wide_resnet50_2
from torchvision.models.feature_extraction import create_feature_extractor
sys.path.insert(0,(__import__('os').environ['IOT_KCI_ROOT'] + '/research/backbone_kd75_v1'))
from model_kd import slim_backbone
sys.path.insert(0,str(Path(__file__).resolve().parent))
from selection import *
torch.set_num_threads(2);torch.manual_seed(42)


class ToyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,8,1,bias=False);self.bn1=nn.BatchNorm2d(8)
        self.conv2=nn.Conv2d(8,8,3,padding=1,bias=False);self.bn2=nn.BatchNorm2d(8)
        self.conv3=nn.Conv2d(8,3,1,bias=False)
    def forward(self,x):
        return self.conv3(torch.relu(self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x)))))))


class Toy(nn.Module):
    def __init__(self):
        super().__init__();self.extractor=nn.Sequential(ToyBlock());self.head=nn.Conv2d(3,1,1)
        self.map_generator=nn.Identity();self.requires_grad_(False)
    def detail(self,x):
        f=self.extractor(x);return self.head(f),[f]


def main():
    result={}
    base=create_feature_extractor(wide_resnet50_2(weights=None),return_nodes=['layer2','layer3']).eval().requires_grad_(False)
    scores=magnitude_scores(base)
    choice=indices_from_scores(base,scores,.75)
    small=physical_prune(base,choice);oldsmall,oldchoice=slim_backbone(base,.75)
    assert choice==oldchoice
    assert all(torch.equal(v,oldsmall.state_dict()[k]) for k,v in small.state_dict().items())
    allchoice=indices_from_scores(base,scores,1.)
    full=physical_prune(base,allchoice)
    x=torch.randn(2,3,32,32)
    with torch.no_grad():a=base(x);b=full(x);c=small(x)
    assert all(torch.equal(a[k],b[k]) for k in a)
    gates=SelectionGates(base,batch=2)
    with torch.no_grad():gated=base(x)
    assert all(torch.equal(a[k],gated[k]) for k in a)
    with torch.no_grad():
        for name,row in choice.items():
            for conv in ['conv1','conv2']:
                gate=gates.parameters[name+'.'+conv];gate.zero_();gate[:,row[conv]]=1
        masked=base(x)
    error=max(float((masked[k]-c[k]).abs().max()) for k in c)
    for key in c:torch.testing.assert_close(masked[key],c[key],rtol=3e-4,atol=3e-5)
    gates.close()
    assert not any('selection_gate' in k for k in base.state_dict())
    result['physical_pruning']=dict(old_L1_exact_match=True,full_width_exact=True,zero_gate_equivalence_error=error,
        residual_output_shape_preserved=all(a[k].shape==c[k].shape for k in a),parameters=sum(p.numel() for p in small.parameters()))
    del base,small,oldsmall,full

    model=Toy().eval();gates=SelectionGates(model.extractor)
    x=torch.randn(32,3,12,12);d=x.clone();d[:,:,3:5,4:9]+=.8
    mask=torch.zeros(32,1,12,12);mask[:,:,3:5,4:9]=1
    benign=x*.98+.03
    replay,loss=score_batch(model,gates,x,d,benign,mask,.25)
    raw=[model.detail(v)[0] for v in [x,d,benign]]
    obj=objectives(*raw,mask,model.map_generator,.25)
    assert bool((obj['defect_nuisance']>=obj['defect']-1e-6).all())
    maximum=0.
    for method,objective in obj.items():
        grads=torch.autograd.grad(objective.sum(),tuple(gates.parameters.values()),retain_graph=True)
        for (name,gate),grad in zip(gates.parameters.items(),grads):
            ref=(grad.abs() if method=='taylor' else -grad).sum(0).double()
            torch.testing.assert_close(replay[method][name],ref,rtol=1e-4,atol=1e-5)
            maximum=max(maximum,float((replay[method][name]-ref).abs().max()))
    result['branch_replay']=dict(matches_joint_graph=True,maximum_error=maximum,batch=32)

    # A finite-difference directional derivative checks gradient sign and units.
    objective=objectives(*raw,mask,model.map_generator,.25)['defect'].sum()
    target=list(gates.parameters.values())[0]
    derivative=torch.autograd.grad(objective,target)[0]
    eps=1e-3;row,col=0,2
    def scalar():
        with torch.no_grad():
            rr=[model.detail(v)[0] for v in [x,d,benign]]
            return float(objectives(*rr,mask,model.map_generator,.25)['defect'].sum())
    with torch.no_grad():target[row,col]=1+eps
    plus=scalar()
    with torch.no_grad():target[row,col]=1-eps
    minus=scalar()
    with torch.no_grad():target[row,col]=1
    numerical=(plus-minus)/(2*eps);analytical=float(derivative[row,col])
    assert abs(numerical-analytical)<.004,(numerical,analytical)
    result['finite_difference']=dict(numerical=numerical,analytical=analytical)
    gates.close()
    assert all(not p.requires_grad for p in model.parameters())
    n=nuisance(torch.zeros(32,3,12,12),0)
    assert torch.equal(n,nuisance(torch.zeros_like(n),0))
    assert not torch.equal(n,nuisance(torch.zeros_like(n),1))
    result['nuisance']=dict(deterministic=True,round_reverses_gamma=True)
    print(json.dumps(dict(passed=True,results=result),indent=2))


if __name__=='__main__':main()
