"""Clean-reference gradient separation and deployed-score fidelity losses."""
import math
import torch
from torch.nn import functional as F
from model_kd import feature_loss,output_loss,response_loss

def peak_loss(student_map,teacher_map,scale,fraction=.01):
 s=student_map.flatten(1);t=teacher_map.flatten(1)
 error=F.smooth_l1_loss((s-t)/float(scale),torch.zeros_like(s),reduction='none')
 k=max(1,math.ceil(s.shape[1]*fraction))
 si=s.detach().topk(k,dim=1).indices;ti=t.detach().topk(k,dim=1).indices
 support=.5*(error.gather(1,si).mean()+error.gather(1,ti).mean())
 extrema=F.smooth_l1_loss((s.max(1).values-t.max(1).values)/float(scale),torch.zeros(s.shape[0],device=s.device))
 return .5*(support+extrema)

def paired_step(student,teacher,x,xd,mask,optimizer,scales,flags,peak_weight=.5,clip=1.):
 if len(x)!=32 or len(xd)!=32:raise ValueError('Batch32 is mandatory')
 optimizer.zero_grad(set_to_none=True)
 with torch.no_grad():
  tn,fn=teacher.detail(x);td,fd=teacher.detail(xd)
  sd_probe,_=student.detail(xd)
  if flags['peak']:
   tn_post=teacher.map_generator(tn);td_post=teacher.map_generator(td)
 sn,fsn=student.detail(x)
 nf=feature_loss(fsn,fn,scales['feature_energy']);no=output_loss(sn,tn,scales['map_scale'])
 ln=.5*(nf+no)
 if flags['peak']:
  np=peak_loss(student.map_generator(sn),tn_post,scales['map_scale'])
  ln=ln+.5*peak_weight*np
 else:np=sn.new_zeros(())
 # A non-detached loss is retained for identical diagnostic values; only its normal
 # derivative is deliberately omitted in the detached-reference variants.
 delta=response_loss(sn,sd_probe,tn,td,mask,scales['map_scale'])
 loss=ln+delta if flags['response'] and not flags['detach_normal'] else ln
 if not torch.isfinite(loss):raise RuntimeError('Nonfinite normal loss')
 normal_ref=sn.detach()
 loss.backward()
 log=dict(normal_feature=float(nf.detach()),normal_output=float(no.detach()),normal_peak=float(np.detach()),response=float(delta.detach()))
 del sn,fsn,fn,nf,no,np,ln,delta,loss
 sd,fsd=student.detail(xd)
 replay=float((sd.detach()-sd_probe).abs().max())
 if replay>1e-5:raise RuntimeError('Unexpected stochastic branch replay')
 df=feature_loss(fsd,fd,scales['feature_energy']);do=output_loss(sd,td,scales['map_scale'])
 ld=.5*(df+do)
 if flags['peak']:
  dp=peak_loss(student.map_generator(sd),td_post,scales['map_scale'])
  ld=ld+.5*peak_weight*dp
 else:dp=sd.new_zeros(())
 delta=response_loss(normal_ref,sd,tn,td,mask,scales['map_scale'])
 loss=ld+delta if flags['response'] else ld
 if not torch.isfinite(loss):raise RuntimeError('Nonfinite synthetic loss')
 loss.backward()
 norm=torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad],clip,error_if_nonfinite=True)
 optimizer.step()
 log.update(synthetic_feature=float(df.detach()),synthetic_output=float(do.detach()),synthetic_peak=float(dp.detach()),gradient_norm=float(norm),replay_error=replay)
 log['objective']=.5*(log['normal_feature']+log['normal_output']+log['synthetic_feature']+log['synthetic_output'])
 if flags['peak']:log['objective']+=.5*peak_weight*(log['normal_peak']+log['synthetic_peak'])
 if flags['response']:log['objective']+=log['response']
 return log
