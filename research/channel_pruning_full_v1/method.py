"""Normal/perturbation-response balanced channel selection, experimental.

This is normal-only, post-training compression. Fusion and greedy least
squares are established tools, NOT claimed novel. Candidate contribution:
normal-output AND strength-balanced defect-response reconstruction criterion.
"""
import copy
import numpy as np
import torch
from torch import nn


def make_objective(normal, responses, readout, response_weight=1.0):
    """Use calibration activations only; no real defect labels or test scores.

    Center normal activations to permit a refitted output intercept. Each
    perturbation strength gets equal mass after teacher-response RMS scaling.
    """
    normal = np.asarray(normal, dtype=np.float64)
    w = np.asarray(readout, dtype=np.float64).reshape(-1)
    if normal.ndim != 2 or normal.shape[1] != len(w):
        raise ValueError('Expected [normal pixels, channels] and matching readout')
    mean = normal.mean(axis=0)
    groups = [normal - mean]
    if response_weight:
        groups += [np.asarray(x, dtype=np.float64) for x in responses]
    gram = np.zeros((len(w), len(w)), dtype=np.float64)
    energies = []
    for i, x in enumerate(groups):
        if x.ndim != 2 or x.shape[1] != len(w) or not len(x):
            raise ValueError('Malformed calibration response group')
        g = x.T @ x / len(x)
        energy = float(w @ g @ w)
        energies.append(energy)
        if energy <= 1e-12:
            continue
        weight = 1.0 if i == 0 else response_weight / len(responses)
        gram += weight * g / energy
    if not np.isfinite(gram).all() or not np.any(gram):
        raise ValueError('Degenerate or non-finite calibration objective')
    return gram, gram @ w, mean, energies


def select_channels(gram, cross, budget):
    """Forward orthogonal least-squares selection with residualized columns.

    Uses a Gram matrix; never uses a dense evaluation/test feature matrix.
    Selection is a known greedy solver, not a novel optimization primitive.
    """
    if not 1 <= budget <= len(cross):
        raise ValueError('Invalid channel budget')
    residual = gram.copy()
    correlations = cross.copy()
    selected, available = [], np.ones(len(cross), dtype=bool)
    floor = max(float(np.diag(gram).max()) * 1e-12, 1e-15)
    for _ in range(budget):
        diag = np.diag(residual).copy()
        eligible = available & (diag > floor)
        if not eligible.any():
            break
        score = np.full(len(cross), -np.inf)
        score[eligible] = correlations[eligible]**2 / diag[eligible]
        j = int(score.argmax())
        selected.append(j); available[j] = False
        col = residual[:, j].copy()
        correlations -= col * (correlations[j] / diag[j])
        residual -= np.outer(col, col) / diag[j]
    # Fill a rank-degenerate objective deterministically to retain the exact
    # registered deployment budget; the least-squares refit regularizes it.
    if len(selected) < budget:
        selected += np.flatnonzero(available)[:budget-len(selected)].tolist()
    return np.asarray(selected, dtype=np.int64)


def refit(gram, cross, selected, mean, original_readout):
    sub = gram[np.ix_(selected, selected)]
    ridge = max(float(np.trace(sub)) / len(selected) * 1e-8, 1e-12)
    weight = np.linalg.solve(sub + ridge*np.eye(len(selected)), cross[selected])
    bias = float(mean @ original_readout - mean[selected] @ weight)
    return weight, bias


def fused_segmentation(teacher, selected=None, readout=None, readout_bias=0.0):
    """Compose two affine 1x1 convolutions, then physically slice channels.

    BN + LeakyReLU are preserved. With all channels and original readout,
    the anomaly-map function is algebraically unchanged (roundoff aside).
    Classification-head removal affects image score, not anomaly-map output.
    """
    a = teacher.feature_adaptor.projection
    s = teacher.discriminator.seg
    if a.kernel_size != (1,1) or s[0].kernel_size != (1,1):
        raise ValueError('Only consecutive affine pointwise layers may be fused')
    wa, ws = a.weight.detach().double()[:,:,0,0], s[0].weight.detach().double()[:,:,0,0]
    ba, bs = a.bias.detach().double(), s[0].bias.detach().double()
    idx = torch.arange(ws.shape[0], device=ws.device) if selected is None else torch.as_tensor(selected,device=ws.device)
    composed = ws @ wa
    bias = ws @ ba + bs
    conv = nn.Conv2d(wa.shape[1], len(idx), 1, bias=True).to(a.weight)
    with torch.no_grad():
        conv.weight.copy_(composed[idx,:,None,None]); conv.bias.copy_(bias[idx])
    bn = nn.BatchNorm2d(len(idx), eps=s[1].eps, momentum=s[1].momentum).to(a.weight)
    with torch.no_grad():
        for name in ['weight','bias','running_mean','running_var']:
            getattr(bn,name).copy_(getattr(s[1],name)[idx])
        bn.num_batches_tracked.copy_(s[1].num_batches_tracked)
    out = nn.Conv2d(len(idx),1,1,bias=True).to(a.weight)
    with torch.no_grad():
        weights = s[3].weight.detach().flatten()[idx] if readout is None else torch.as_tensor(readout,device=a.weight.device,dtype=a.weight.dtype)
        out.weight.copy_(weights[None,:,None,None]); out.bias.fill_(readout_bias)
    return nn.Sequential(conv,bn,copy.deepcopy(s[2]),out).eval()


class DeploymentModel(nn.Module):
    def __init__(self, teacher, seg):
        super().__init__()
        self.feature_extractor = copy.deepcopy(teacher.feature_extractor)
        self.seg = seg
        self.anomaly_map_generator = copy.deepcopy(teacher.anomaly_map_generator)

    def forward(self, images):
        amap = self.anomaly_map_generator(self.seg(self.feature_extractor(images)))
        return amap, amap.flatten(1).amax(1)
