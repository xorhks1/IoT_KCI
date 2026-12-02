"""Meaningful invariance, physical-pruning and exact paired-gradient checks."""
import copy
import json
import torch
from torch import nn
from torchvision.models import wide_resnet50_2
from torchvision.models.feature_extraction import create_feature_extractor
from model_kd import slim_backbone,augment,feature_loss,output_loss,response_loss,paired_step

torch.set_num_threads(2)
torch.manual_seed(42)

class Toy(nn.Module):
    def __init__(self):
        super().__init__();self.conv=nn.Conv2d(3,4,3,padding=1);self.bn=nn.BatchNorm2d(4)
        self.head=nn.Conv2d(4,1,1)
    def detail(self,x):
        f=torch.relu(self.bn(self.conv(x)))
        return self.head(f),[f,f[:,:,::2,::2]]

def main():
    results={}
    base=create_feature_extractor(wide_resnet50_2(weights=None),return_nodes=['layer2','layer3']).eval()
    full,_=slim_backbone(base,1.0);small,indices=slim_backbone(base,.75)
    x=torch.randn(1,3,64,64)
    with torch.no_grad():a=base(x);b=full(x);c=small(x)
    err=max(float((a[k]-b[k]).abs().max()) for k in a)
    assert err==0
    assert [v.shape for v in a.values()]==[v.shape for v in c.values()]
    assert sum(p.numel() for p in small.parameters())==15643072
    assert all(v['kept']==v['original']*.75 for v in indices.values())
    results['physical_pruning']=dict(full_width_max_abs_error=err,output_dimensions_preserved=True,parameters=15643072)
    del base,full,small
    x=torch.randn(32,3,64,64)
    d,m=augment(x,123);d2,m2=augment(x,123)
    assert torch.equal(d,d2) and torch.equal(m,m2)
    assert bool((m.flatten(1).sum(1)>0).all())
    results['augmentation']=dict(deterministic=True,one_mask_per_image=True,batch=32)
    x=torch.randn(32,3,12,12);d=x+.1*torch.randn_like(x)
    m=torch.zeros(32,1,12,12);m[:,:,3:6,4:8]=1
    for method in ['ordinary','response']:
        teacher=Toy().eval().requires_grad_(False);student=Toy().eval();joint=copy.deepcopy(student)
        scales={'feature_energy':[1.2,1.5],'map_scale':.5}
        aopt=torch.optim.SGD(student.parameters(),lr=.01)
        bopt=torch.optim.SGD(joint.parameters(),lr=.01)
        log=paired_step(student,teacher,x,d,m,aopt,scales,method,clip=1e9)
        with torch.no_grad():tn,fn=teacher.detail(x);td,fd=teacher.detail(d)
        sn,fsn=joint.detail(x);sd,fsd=joint.detail(d)
        loss=.5*(feature_loss(fsn,fn,scales['feature_energy'])+output_loss(sn,tn,.5)+
                  feature_loss(fsd,fd,scales['feature_energy'])+output_loss(sd,td,.5))
        if method=='response':loss=loss+response_loss(sn,sd,tn,td,m,.5)
        loss.backward();bopt.step()
        error=max(float((a-b).abs().max()) for a,b in zip(student.parameters(),joint.parameters()))
        assert error<1e-6,error
        results[method+'_gradient_equivalence']=dict(max_parameter_difference=error,batch=32)
    # Region-normalization prevents a larger mask from multiplying a constant per-pixel penalty.
    z=torch.zeros(32,1,12,12);o=torch.ones_like(z)
    small=m;large=torch.zeros_like(m);large[:,:,1:10,1:10]=1
    assert torch.allclose(response_loss(z,o,z,z,small,1),response_loss(z,o,z,z,large,1))
    assert float(response_loss(z,z,z,z,m,1))==0
    results['response_loss']=dict(zero_on_identical_response=True,constant_error_independent_of_mask_area=True)
    print(json.dumps(dict(passed=True,results=results),indent=2))

if __name__=='__main__':main()
