"""Compare sequential gradients with the intended joint/stop-gradient objectives."""
from pathlib import Path
import sys,copy,json
sys.path.insert(0,(__import__('os').environ['IOT_KCI_ROOT'] + '/research/backbone_kd75_v1'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch import nn
from model_kd import feature_loss,output_loss,response_loss
from loss_v2 import peak_loss,paired_step

class Toy(nn.Module):
 def __init__(self):
  super().__init__();self.conv=nn.Conv2d(3,4,3,padding=1);self.head=nn.Conv2d(4,1,1);self.map_generator=nn.Identity()
 def detail(self,x):
  f=torch.relu(self.conv(x));return self.head(f),[f,f[:,:,::2,::2]]

def main():
 torch.set_num_threads(2);torch.manual_seed(42)
 x=torch.randn(32,3,12,12);xd=x+.1*torch.randn_like(x)
 mask=torch.zeros(32,1,12,12);mask[:,:,3:6,4:8]=1
 rows={}
 flags_list=([dict(response=False,detach_normal=False,peak=False)]+
  [dict(response=True,detach_normal=d,peak=p) for d,p in [(False,False),(True,False),(False,True),(True,True)]])
 for i,flags in enumerate(flags_list):
  t=Toy().eval().requires_grad_(False);s=Toy().eval();joint=copy.deepcopy(s)
  scales=dict(feature_energy=[1.2,1.5],map_scale=.5)
  opt=torch.optim.SGD(s.parameters(),lr=.01);opt2=torch.optim.SGD(joint.parameters(),lr=.01)
  paired_step(s,t,x,xd,mask,opt,scales,flags,clip=1e9)
  with torch.no_grad():tn,fn=t.detail(x);td,fd=t.detail(xd)
  sn,fsn=joint.detail(x);sd,fsd=joint.detail(xd)
  loss=.5*(feature_loss(fsn,fn,scales['feature_energy'])+output_loss(sn,tn,.5)+feature_loss(fsd,fd,scales['feature_energy'])+output_loss(sd,td,.5))
  if flags['peak']:loss=loss+.25*(peak_loss(sn,tn,.5)+peak_loss(sd,td,.5))
  if flags['response']:loss=loss+response_loss(sn.detach() if flags['detach_normal'] else sn,sd,tn,td,mask,.5)
  loss.backward();opt2.step()
  error=max(float((a-b).abs().max()) for a,b in zip(s.parameters(),joint.parameters()))
  assert error<1e-6,error
  rows[str(i)]=dict(flags=flags,max_parameter_difference=error)
 z=torch.zeros(32,1,16,16);o=z.clone();o[:,:,5,5]=2
 assert float(peak_loss(z,z,1))==0
 assert float(peak_loss(o,z,1))>float(output_loss(o,z,1))
 assert float(peak_loss(z,o,1))>float(output_loss(z,o,1))
 print(json.dumps(dict(passed=True,batch=32,gradient_tests=rows,peak_tests=True),indent=2))

if __name__=='__main__':main()
