"""Train-only channel scoring and physical bottleneck pruning.

Gates are per-image so Taylor derivatives are aggregated after, not before,
taking absolute values. Gates exist only during selection, never deployment.
"""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F


def blocks(extractor):
    return {n: m for n, m in extractor.named_modules()
            if all(hasattr(m, a) for a in ('conv1','conv2','conv3','bn1','bn2'))}


class SelectionGates:
    def __init__(self, extractor, batch=32):
        self.parameters = {}
        self.handles = []
        self.modules = []
        for name, block in blocks(extractor).items():
            for index in (1, 2):
                bn = getattr(block, 'bn'+str(index))
                gate = nn.Parameter(torch.ones(batch, bn.num_features,
                    device=bn.weight.device, dtype=bn.weight.dtype))
                bn.register_parameter('_selection_gate', gate)
                self.parameters[name+'.conv'+str(index)] = gate
                self.modules.append(bn)
                self.handles.append(bn.register_forward_hook(self.hook))

    @staticmethod
    def hook(module, inputs, output):
        gate = module._selection_gate
        if len(output) != len(gate):
            raise RuntimeError('Selection forward must retain full batch32')
        return output * gate[:, :, None, None]

    def close(self):
        for handle in self.handles:
            handle.remove()
        for module in self.modules:
            delattr(module, '_selection_gate')


def nuisance(images, round_index):
    """Only weak global gamma, not arbitrary color/texture invariance."""
    mean = images.new_tensor([.485,.456,.406])[None,:,None,None]
    std = images.new_tensor([.229,.224,.225])[None,:,None,None]
    rgb = (images*std+mean).clamp(0,1)
    parity = (torch.arange(len(images), device=images.device)+round_index)%2
    gamma = torch.where(parity==0, 0.97, 1.03).to(images.dtype)[:,None,None,None]
    return (rgb.clamp_min(1e-6).pow(gamma)-mean)/std


def tail_mean(maps, allowed=None, fraction=.01):
    values = maps.flatten(1)
    k = max(1, math.ceil(fraction*values.shape[1]))
    if allowed is not None:
        ok = allowed.flatten(1).bool()
        if bool((ok.sum(1)<k).any()):
            raise RuntimeError('Insufficient outside-defect pixels')
        values = values.masked_fill(~ok, -torch.inf)
    return values.topk(k,dim=1).values.mean(1)


def objectives(normal, defect, benign, mask, generator, scale):
    """Return per-image objectives; lower is better for all three.

Taylor baseline: ordinary unbalanced synthetic-mask BCE on RAW maps.
Defect criterion: negative localized defect-versus-normal/background margin.
Full criterion: replace clean normal tail by worse of clean and mild gamma.
No teacher output matching here; known synthetic masks define the region.
"""
    target = F.interpolate(mask, size=defect.shape[-2:], mode='area')
    taylor = .5*(F.binary_cross_entropy_with_logits(normal,torch.zeros_like(normal),reduction='none').flatten(1).mean(1)
                +F.binary_cross_entropy_with_logits(defect,target,reduction='none').flatten(1).mean(1))
    n, d, b = (generator(v) for v in (normal,defect,benign))
    if d.shape != mask.shape:
        raise ValueError('Synthetic mask must align with postprocessed maps')
    support = mask.sum((1,2,3))
    if bool((support<=0).any()):
        raise ValueError('Every image needs a nonempty synthetic region')
    local = (d*mask).sum((1,2,3))/support
    clean_tail = tail_mean(n)
    benign_tail = tail_mean(b)
    outside_tail = tail_mean(d, mask==0)
    defect_only = (.5*clean_tail+.5*outside_tail-local)/float(scale)
    full = (.5*torch.maximum(clean_tail,benign_tail)+.5*outside_tail-local)/float(scale)
    return {'taylor':taylor,'defect':defect_only,'defect_nuisance':full}


def output_derivatives(raw, mask, generator, scale):
    leaves = [r.detach().requires_grad_(True) for r in raw]
    losses = objectives(*leaves,mask,generator,scale)
    gradients = {}
    for method, loss in losses.items():
        # Sum, not mean: each row's gate derivative remains per-image.
        gradients[method] = tuple(g.detach() if g is not None else torch.zeros_like(r)
            for r,g in zip(leaves,torch.autograd.grad(loss.sum(),leaves,retain_graph=True,allow_unused=True)))
    return gradients,{m:float(v.detach().mean()) for m,v in losses.items()}


def score_batch(model, gates, images, synthetic, benign, mask, scale):
    """Exact VJP via batch32 branch replay; at most one feature graph lives."""
    inputs = [images,synthetic,benign]
    with torch.no_grad():
        raw = [model.detail(x)[0] for x in inputs]
    output_grads, losses = output_derivatives(raw,mask,model.map_generator,scale)
    totals = {m:{n:torch.zeros_like(g) for n,g in gates.parameters.items()} for m in output_grads}
    for branch,x in enumerate(inputs):
        active = [m for m in output_grads if bool(output_grads[m][branch].abs().sum()>0)]
        if not active:
            continue
        prediction,_ = model.detail(x)
        torch.testing.assert_close(prediction.detach(),raw[branch],rtol=2e-5,atol=2e-5)
        for i,method in enumerate(active):
            grads = torch.autograd.grad(prediction,tuple(gates.parameters.values()),
                grad_outputs=output_grads[method][branch],retain_graph=i<len(active)-1)
            for (name,gate), grad in zip(gates.parameters.items(),grads):
                totals[method][name] += (gate.detach()*grad.detach())
        del prediction
    scores = {}
    for method, row in totals.items():
        # Standard Taylor uses absolute loss sensitivity. Proposed criteria use
        # signed loss INCREASE on removal (gate delta=-1); larger is protected.
        scores[method] = {name:(g.abs() if method=='taylor' else -g).sum(0).cpu().double()
                          for name,g in row.items()}
    return scores,losses


def indices_from_scores(extractor, scores, keep=.75):
    choices = {}
    for name, block in blocks(extractor).items():
        width = block.conv1.out_channels
        k = int(width*keep)
        if k%8 or k!=width*keep:
            raise ValueError('Exact aligned width required')
        choice = {'original':width,'kept':k}
        for j in (1,2):
            score = scores[name+'.conv'+str(j)]
            if score.numel()!=width or not bool(torch.isfinite(score).all()):
                raise ValueError('Invalid channel score')
            selected = torch.argsort(score,descending=True,stable=True)[:k].sort().values
            choice['conv'+str(j)] = selected.tolist()
        choices[name] = choice
    return choices


def magnitude_scores(extractor):
    return {name+'.conv'+str(j):getattr(b,'conv'+str(j)).weight.detach().abs().flatten(1).sum(1).cpu().double()
            for name,b in blocks(extractor).items() for j in (1,2)}


def physical_prune(extractor, choices):
    model = copy.deepcopy(extractor)
    group = blocks(model)
    if set(group)!=set(choices):
        raise ValueError('Missing bottleneck selection')
    for name, block in group.items():
        row = choices[name];width=block.conv1.out_channels;k=row['kept']
        i,j = (torch.tensor(row['conv'+str(a)],device=block.conv1.weight.device) for a in (1,2))
        if any(len(v)!=k or len(v.unique())!=k or int(v.min())<0 or int(v.max())>=width for v in (i,j)):
            raise ValueError('Invalid retained channel indices')
        for conv,ins,outs in [('conv1',None,i),('conv2',i,j),('conv3',j,None)]:
            old = getattr(block,conv)
            if old.groups!=1 or old.bias is not None:
                raise ValueError('Unsupported convolution')
            weight = old.weight
            if outs is not None:weight=weight[outs]
            if ins is not None:weight=weight[:,ins]
            new = nn.Conv2d(weight.shape[1],weight.shape[0],old.kernel_size,old.stride,
                          old.padding,old.dilation,bias=False,device=weight.device,dtype=weight.dtype)
            new.weight.data.copy_(weight)
            setattr(block,conv,new)
        for key,index in [('bn1',i),('bn2',j)]:
            old=getattr(block,key)
            new=nn.BatchNorm2d(k,eps=old.eps,momentum=old.momentum,device=old.weight.device,dtype=old.weight.dtype)
            for field in ('weight','bias','running_mean','running_var'):
                getattr(new,field).data.copy_(getattr(old,field)[index])
            new.num_batches_tracked.copy_(old.num_batches_tracked)
            setattr(block,key,new)
    return model.eval()
