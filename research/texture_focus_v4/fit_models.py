"""Budget-matched normal anchors and component ablations; no defect labels."""
import json
import numpy as np
import torch
from core import *


def admissible(losses,local_guard=True):
    if any(losses[k]['nmse']>PROTOCOL['normal_trust_nmse'] for k in ['raw','post','tail']):return False
    vals=[v['nmse'] for k,v in losses.items() if k.startswith('contrast_') and isinstance(v,dict)]
    return bool((not local_guard) or (np.mean(vals)<=PROTOCOL['contrast_mean_trust_nmse'] and max(vals)<=PROTOCOL['contrast_max_trust_nmse']))


def nuisance_risk(groups,w,idx,beta):
    values=[]
    for k,x in groups.items():
        if not k.startswith('gamma_'):continue
        x=x.astype(np.float64)
        values.append(float(np.mean((x[:,idx]@beta)**2)/max(np.mean((x@w)**2),1e-12)))
    return float(np.mean(values))


def ordinary_fit(x,w,budget):
    g,c,mean,energies=make_objective(x,[],w,response_weight=0)
    idx=select_channels(g,c,budget);beta,bias=refit(g,c,idx,mean,w)
    return dict(indices=idx.tolist(),readout=beta.tolist(),bias=bias,fit_energy=energies,fallback=False)


def write_head(teacher,path,row,budget):
    if len(row['indices'])!=budget or len(set(row['indices']))!=budget:raise RuntimeError('Wrong physical channel budget')
    head=fused_segmentation(teacher,row['indices'],row['readout'],row['bias'])
    if head[0].out_channels!=budget or head[3].in_channels!=budget:raise RuntimeError('Channels were not physically pruned')
    old.atomic_torch(torch,path,head.state_dict())


def fit(dataset,category):
    dest,base,record,config,dm=setup(dataset,category)
    data=dict(np.load(dest/'fit_features.npz'));valid=dict(np.load(dest/'validation_features.npz'))
    nf=dict(np.load(dest/'nuisance/fit_nuisance.npz'));nv=dict(np.load(dest/'nuisance/validation_nuisance.npz'))
    teacher=old.teacher(config,base)
    original_w=teacher.discriminator.seg[3].weight.detach().numpy().reshape(-1).astype(np.float64)
    previous=json.loads((old.OUT/dataset/category/'frozen_selections_before_test.json').read_text())['normal_reconstruction_512']
    for budget in BUDGETS:
        output=dest/f'c{budget}';output.mkdir(exist_ok=True)
        if (output/'calibration_complete.json').exists():continue
        if budget==512:
            anchor=dict(previous,fallback=False,source='Frozen v1 normal128 anchor; identical fit image/point recipe')
        else:anchor=ordinary_fit(data['raw'],original_w,budget)
        normal192=ordinary_fit(np.concatenate([data['raw'],valid['raw']]),original_w,budget)
        # Ordinary output reconstruction with the exact same gamma pairs used by
        # the proposal. This controls access to augmented normal information.
        augmented=np.concatenate([nf['clean_post']]+[nf['clean_post']+nf[k] for k in nf if k.startswith('gamma_')])
        normal_aug=ordinary_fit(augmented,original_w,budget)
        frozen={'normal_128':anchor,'normal_192':normal192,'normal_augmented_128':normal_aug}
        idx0=np.array(anchor['indices']);beta0=np.array(anchor['readout']);bias0=float(anchor['bias'])
        w=np.zeros(1024,dtype=np.float64);w[idx0]=beta0
        mean=data['raw'].astype(np.float64).mean(0)
        gn=sum(gram_group(data[k],w,mean)[0] for k in ['raw','post','tail'])/3
        keys=[k for k in data if k.startswith('contrast_')]
        gc_=sum(gram_group(data[k],w)[0] for k in keys)/len(keys)
        keys=[k for k in nf if k.startswith('gamma_')]
        gu=sum(gram_group(nf[k],w)[0] for k in keys)/len(keys)
        audit=[]
        for method in METHODS[3:]:
            has_local=method not in ['without_local_loss','without_local_component']
            has_nuisance=method!='without_nuisance'
            local_guard=method!='without_local_component'
            preservation=gn+(gc_ if has_local else 0.)
            target_cross=preservation@w # Zero-target nuisance must not enter target_cross.
            mus=PROTOCOL['nuisance_weights'] if has_nuisance else [0.]
            options=[]
            for mu in mus:
                g=preservation+mu*gu
                idx=idx0 if method=='fixed_channels' else select_channels(g,target_cross,budget)
                beta,bias=refit(g,target_cross,idx,mean,w);bias+=bias0
                losses=evaluate_readout(valid,w,mean,idx,beta,bias-bias0)
                risk=nuisance_risk(nv,w,idx,beta)
                row=dict(method=method,mu=mu,indices=idx.tolist(),readout=beta.tolist(),bias=bias,
                    validation=losses,nuisance_energy_ratio=risk,admissible=admissible(losses,local_guard),fallback=False)
                audit.append(row)
                if row['admissible'] and (not has_nuisance or risk<=1-PROTOCOL['minimum_nuisance_gain']):options.append(row)
                progress(output,'normal_only_selection',method=method,mu=mu,budget=budget,
                         admissible=row['admissible'],nuisance_energy_ratio=risk)
            if options:
                chosen=min(options,key=lambda x:(x['nuisance_energy_ratio'],x['mu'])) if has_nuisance else options[0]
            else:
                chosen=dict(anchor,method=method,mu=0.,fallback=True,nuisance_energy_ratio=1.,
                            fallback_reason='No normal-only candidate satisfies registered constraints at this budget')
            frozen[method]=chosen
        for method,row in frozen.items():write_head(teacher,output/f'heads/{method}.pt',row,budget)
        old.save(output/'candidates_before_test.json',dict(candidates=audit,budget=budget))
        old.save(output/'frozen_selections_before_test.json',frozen)
        old.save(output/'calibration_complete.json',dict(completed_utc=old.now(),budget=budget,batch=32,
            checkpoint_sha256=old.digest(base/'checkpoint/weights.pt'),test_labels_used=False,
            selected={m:{k:row.get(k) for k in ['mu','fallback','nuisance_energy_ratio','fallback_reason']} for m,row in frozen.items()},
            head_sha256={m:old.digest(output/f'heads/{m}.pt') for m in METHODS}))


def deploy(config,base,dest,budget,method):
    original=old.teacher(config,base)
    if method=='original':return original
    if method=='fused_1024':return DeploymentModel(original,fused_segmentation(original)).eval()
    receipt=json.loads((dest/f'c{budget}/calibration_complete.json').read_text())
    path=dest/f'c{budget}/heads/{method}.pt'
    if old.digest(path)!=receipt['head_sha256'][method] or old.digest(base/'checkpoint/weights.pt')!=receipt['checkpoint_sha256']:
        raise RuntimeError('Frozen model changed')
    head=fused_segmentation(original,list(range(budget)))
    head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    return DeploymentModel(original,head).eval()
