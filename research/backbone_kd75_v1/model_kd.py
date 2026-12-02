"""Physical bottleneck thinning and paired-response KD. No teacher at inference."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def slim_backbone(extractor, keep=.75):
    model=copy.deepcopy(extractor)
    selections={}
    for name,block in model.named_modules():
        if not all(hasattr(block,k) for k in ('conv1','conv2','conv3','bn1','bn2')):
            continue
        width=block.conv1.out_channels
        k=int(width*keep)
        if k%8 or not 0<k<=width: raise ValueError('Use valid aligned bottleneck widths')
        i=torch.argsort(block.conv1.weight.detach().abs().flatten(1).sum(1),descending=True,stable=True)[:k].sort().values
        j=torch.argsort(block.conv2.weight.detach().abs().flatten(1).sum(1),descending=True,stable=True)[:k].sort().values
        def new_conv(old,ic,oc):
            if old.groups!=1 or old.bias is not None: raise ValueError('Unexpected backbone convolution')
            return nn.Conv2d(ic,oc,old.kernel_size,old.stride,old.padding,old.dilation,bias=False)
        old=block.conv1; new=new_conv(old,old.in_channels,k)
        new.weight.data.copy_(old.weight[i]); block.conv1=new
        old=block.conv2; new=new_conv(old,k,k)
        new.weight.data.copy_(old.weight[j][:,i]); block.conv2=new
        old=block.conv3; new=new_conv(old,k,old.out_channels)
        new.weight.data.copy_(old.weight[:,j]); block.conv3=new
        for key,index in [('bn1',i),('bn2',j)]:
            old=getattr(block,key); new=nn.BatchNorm2d(k,eps=old.eps,momentum=old.momentum)
            for v in ('weight','bias','running_mean','running_var'):
                getattr(new,v).data.copy_(getattr(old,v)[index])
            new.num_batches_tracked.copy_(old.num_batches_tracked)
            setattr(block,key,new)
        selections[name]=dict(original=width,kept=k,conv1=i.tolist(),conv2=j.tolist())
    if len(selections)!=13: raise RuntimeError('Unexpected number of executed bottlenecks')
    return model.eval(),selections


class MapModel(nn.Module):
    def __init__(self,extractor,head,map_generator,train_backbone=False,checkpoint_backbone=True):
        super().__init__()
        self.extractor=extractor
        self.head=copy.deepcopy(head)
        self.map_generator=copy.deepcopy(map_generator)
        self.pool=nn.AvgPool2d(3,stride=1,padding=1)
        self.checkpoint_backbone=checkpoint_backbone
        self.requires_grad_(False)
        if train_backbone:
            for m in self.extractor.modules():
                if isinstance(m,nn.Conv2d): m.requires_grad_(True)
        self.eval()

    def detail(self,x):
        if torch.is_grad_enabled() and self.checkpoint_backbone and any(p.requires_grad for p in self.extractor.parameters()):
            features=checkpoint(self.extractor,x,use_reentrant=False)
        else:
            features=self.extractor(x)
        values=list(features.values()); h,w=values[0].shape[-2:]
        fused=self.pool(torch.cat([F.interpolate(v,size=(2*h,2*w),mode='bilinear',align_corners=True) for v in values],dim=1))
        raw=self.head(fused)
        return raw,values

    def forward(self,x):
        raw,_=self.detail(x)
        amap=self.map_generator(raw)
        return amap,amap.flatten(1).max(1).values


def augment(images, seed):
    """One input-space defect per image; local CPU RNG, no test data or external textures."""
    generator=torch.Generator(device='cpu').manual_seed(int(seed))
    b,_,h,w=images.shape
    mean=images.new_tensor([.485,.456,.406])[None,:,None,None]
    std=images.new_tensor([.229,.224,.225])[None,:,None,None]
    rgb=(images*std+mean).clamp(0,1)
    out=rgb.clone(); mask=images.new_zeros((b,1,h,w))
    def integer(lo,hi): return int(torch.randint(lo,hi,(1,),generator=generator))
    for n in range(b):
        if integer(0,2):
            rh,rw=integer(2,6),integer(24,65)
            if integer(0,2): rh,rw=rw,rh
        else: rh,rw=integer(8,33),integer(8,33)
        y,z=integer(0,h-rh+1),integer(0,w-rw+1)
        alpha=.3+.5*float(torch.rand((),generator=generator))
        if integer(0,2):
            sy,sz=integer(0,h-rh+1),integer(0,w-rw+1)
            patch=rgb[n,:,sy:sy+rh,sz:sz+rw]
        else:
            patch=torch.rand((3,1,1),generator=generator).to(images.device)
        out[n,:,y:y+rh,z:z+rw]=(1-alpha)*rgb[n,:,y:y+rh,z:z+rw]+alpha*patch
        mask[n,:,y:y+rh,z:z+rw]=1
    return (out-mean)/std,mask


def feature_loss(student,teacher,scales):
    return sum((a-b).square().mean()/float(s) for a,b,s in zip(student,teacher,scales))/len(scales)


def output_loss(s,t,scale):
    return F.smooth_l1_loss((s-t)/float(scale),torch.zeros_like(s))


def response_loss(sn,sd,tn,td,mask,scale,balanced=True):
    loss=F.smooth_l1_loss(((sd-sn)-(td-tn))/float(scale),torch.zeros_like(sn),reduction='none')
    m=F.interpolate(mask,size=loss.shape[-2:],mode='area')
    if not balanced: return loss.mean()
    pos=(loss*m).sum((1,2,3))/m.sum((1,2,3)).clamp_min(1e-8)
    neg=(loss*(1-m)).sum((1,2,3))/(1-m).sum((1,2,3)).clamp_min(1e-8)
    return (pos+.25*neg).mean()


def paired_step(student,teacher,images,synthetic,mask,optimizer,scales,method,clip=1.):
    """Exact two-branch gradient with frozen BN; no batch subdivision."""
    if len(images)!=32 or len(synthetic)!=32: raise ValueError('Training must use batch32 views')
    if method not in ('ordinary','response'): raise ValueError(method)
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        tn,fn=teacher.detail(images)
        td,fd=teacher.detail(synthetic)
        sd_probe,_=student.detail(synthetic)
    sn,fsn=student.detail(images)
    n_feature=feature_loss(fsn,fn,scales['feature_energy'])
    n_output=output_loss(sn,tn,scales['map_scale'])
    normal=.5*(n_feature+n_output)
    delta=response_loss(sn,sd_probe,tn,td,mask,scales['map_scale'])
    loss=normal+(delta if method=='response' else 0)
    if not torch.isfinite(loss): raise RuntimeError('Nonfinite normal/response loss')
    sn_detached=sn.detach()
    normal.backward() if method=='ordinary' else loss.backward()
    log=dict(normal_feature=float(n_feature.detach()),normal_output=float(n_output.detach()),response=float(delta.detach()))
    del sn,fsn,fn,normal,n_feature,n_output,loss,delta
    sd,fsd=student.detail(synthetic)
    replay_error=(sd.detach()-sd_probe).abs().max()
    if float(replay_error)>1e-5: raise RuntimeError(f'Stochastic branch replay: {float(replay_error)}')
    d_feature=feature_loss(fsd,fd,scales['feature_energy'])
    d_output=output_loss(sd,td,scales['map_scale'])
    defect=.5*(d_feature+d_output)
    delta=response_loss(sn_detached,sd,tn,td,mask,scales['map_scale'])
    loss=defect+(delta if method=='response' else 0)
    if not torch.isfinite(loss): raise RuntimeError('Nonfinite synthetic/response loss')
    loss.backward()
    grad_norm=torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad],clip,error_if_nonfinite=True)
    optimizer.step()
    log.update(synthetic_feature=float(d_feature.detach()),synthetic_output=float(d_output.detach()),gradient_norm=float(grad_norm),replay_error=float(replay_error))
    log['objective']=.5*(log['normal_feature']+log['normal_output']+log['synthetic_feature']+log['synthetic_output'])+(log['response'] if method=='response' else 0)
    return log
