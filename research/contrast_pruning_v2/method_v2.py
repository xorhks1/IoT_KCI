"""Exploratory spatial-contrast compression; no claim of established novelty.

Only normal training data and feature probes may enter calibration. Channel
selection/least squares/fusion are established tools. The candidate contribution
is preserving postprocessed local contrast subject to normal-output constraints.
"""
import numpy as np
import torch
from torch.nn import functional as F


def spatial_operator(low=64, high=256, sigma=4., radius=12):
    """Exact separable matrix of upstream bilinear resize + Gaussian blur.

    Row y of R acts along one dimension. The coefficient for a low-resolution
    pixel (i,j) at output (y,x) is R[y,i]*R[x,j]. Reflection padding matches
    torchvision GaussianBlur. No C x high x high feature tensor is materialized.
    """
    basis = torch.eye(low).reshape(1, low, 1, low)
    up = F.interpolate(basis, size=(1, high), mode='bilinear', align_corners=False)
    grid = torch.arange(-radius, radius+1, dtype=torch.float32)
    kernel = torch.exp(-grid.square()/(2*sigma*sigma)); kernel /= kernel.sum()
    blurred = F.conv1d(F.pad(up.squeeze(2), (radius, radius), mode='reflect'),
                       kernel.view(1,1,-1).repeat(low,1,1), groups=low)
    return blurred.squeeze(0).T.contiguous()


def weights_at(operator, ys, xs):
    return (operator[ys,:,None]*operator[xs,None,:]).flatten(1)


def sample_postprocessed(hidden, operator, ys, xs):
    # Hidden: C,H,W; returns Q,C. All channels use the same sampling operator.
    return weights_at(operator, ys, xs) @ hidden.flatten(1).T


def contrast_weights(operator, cy, cx, side, mask_y, mask_x):
    """Center minus eight surrounding points, restricted to injected support.

    Outside the injected support the paired hidden response is exactly zero.
    Thus this is the exact contrast of the postprocessed paired-response map.
    """
    center_y, center_x = 4*cy+2, 4*cx+2
    distance = 4*(side//2+2)
    offsets = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    yr = torch.tensor([center_y+dy*distance for dy,dx in offsets])
    xr = torch.tensor([center_x+dx*distance for dy,dx in offsets])
    if yr.min()<0 or xr.min()<0 or yr.max()>=len(operator) or xr.max()>=len(operator):
        raise ValueError('Contrast support would leave the output image')
    k = weights_at(operator, torch.tensor([center_y]), torch.tensor([center_x]))[0]
    k -= weights_at(operator, yr, xr).mean(0)
    return k[mask_y*operator.shape[1]+mask_x]


def gram_group(x, w, mean=None):
    x = np.asarray(x, dtype=np.float64)
    if mean is not None: x = x-mean
    g = x.T@x/len(x)
    energy = float(w@g@w)
    if energy <= 1e-12: raise ValueError('Degenerate response group')
    return g/energy, energy


def evaluate_readout(groups, w, mean, indices, readout, bias):
    """Teacher-relative losses; real defect labels are deliberately absent."""
    result = {}
    for key, value in groups.items():
        x = np.asarray(value, dtype=np.float64)
        paired = key.startswith('contrast_') or key.startswith('iid_')
        target = x@w
        prediction = x[:,indices]@readout + (0. if paired else bias)
        centered = target if paired else target-float(mean@w)
        energy = max(float(np.mean(centered**2)), 1e-12)
        result[key] = dict(nmse=float(np.mean((prediction-target)**2)/energy),
                          mse=float(np.mean((prediction-target)**2)),
                          positive_bias=float(np.mean(np.maximum(prediction-target,0))),
                          teacher_energy=energy, samples=len(x))
    result['contrast_mean'] = float(np.mean([v['nmse'] for k,v in result.items()
                                            if k.startswith('contrast_')]))
    return result


def normal_safe(candidate, baseline, slack=1.05):
    return all(candidate[key]['nmse'] <= slack*baseline[key]['nmse']+1e-8
               for key in ['raw', 'post', 'tail'])


def choose_candidate(candidates, baseline, slack=1.05):
    """Fixed normal-only validation rule, including a genuine baseline fallback."""
    eligible = [c for c in candidates if normal_safe(c['validation'], baseline, slack)
                and c['validation']['contrast_mean'] < baseline['contrast_mean']]
    if not eligible: return None
    return min(eligible, key=lambda c:(c['validation']['contrast_mean'], c['lambda'], c['name']))
