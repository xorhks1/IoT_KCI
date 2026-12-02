"""Normal-only diagnostic/calibration and explicitly exploratory four-case pilot.

CPU-only, two threads, batch32 throughout. This does not interrupt the frozen v1
full comparison. Pilot test categories were examined during method development:
they are NOT an untouched confirmatory evaluation.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path((__import__('os').environ['IOT_KCI_ROOT'] + ''))
HERE=Path(__file__).resolve().parent
V1=ROOT/'research/channel_pruning_full_v1'
sys.path.insert(0,str(V1))
import benchmark as old
from method import select_channels, refit, fused_segmentation
from method_v2 import (spatial_operator,sample_postprocessed,contrast_weights,
                       gram_group,evaluate_readout,normal_safe,choose_candidate)
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

OUT=ROOT/'reports/contrast_pruning_v2'
CASES=[('mvtec','tile'),('mvtec','wood'),('mvtec','carpet'),('visa','pcb1')]
PROTOCOL=dict(version='contrast_pruning_v2',cases=CASES,channel_budget=512,
              fit_images=128,validation_images=64,batch=32,cpu_threads=2,
              spatial_uniform_queries=32,normal_tail_queries=16,tail_fraction=.05,
              raw_queries=32,probe_sides=[2,4,8],probe_strengths=[.5,1.,2.],
              lambdas=[0.,.01,.03,.1,.3,1.],normal_mse_slack=1.05,
              seed=20261111,checkpoint_seed=42,checkpoint_training_batch=32,
              device='cpu',precision='FP32',no_sgd=True,
              stage='Exploratory pilot, not confirmation or evidence of KCI acceptance',
              fit_data='Same 128 normal training images as v1',
              validation_data='64 additional normal training images excluded from compression fitting; teacher may have trained on them',
              selection='Normal-only validation: minimum contrast NMSE among candidates satisfying raw/post/tail normal NMSE <= 1.05 x baseline; baseline fallback',
              methods=['normal_reconstruction_512','response_balanced_512',
                       'spatial_normal_512','contrast_unconstrained_512','contrast_constrained_512'],
              controls='Existing normal and iid-response baselines plus spatial-normal-only and unconstrained spatial-contrast controls',
              no_test_tuning=True,performance_gate='No claim of improved AP until real held-out defects are evaluated',
              caveat='Known hard and gain cases selected after v1 tests; same benchmark is development evidence, not untouched validation')


def progress(dest,stage,**data):
    old.save(dest/'progress.json',dict(stage=stage,updated_utc=old.now(),pid=os.getpid(),**data))
    print(json.dumps(dict(stage=stage,**data)),flush=True)


def register():
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/'experiment.json'
    source={f:old.digest(HERE/f) for f in ['method_v2.py','experiment_v2.py','test_method_v2.py','run_pilot.py']}
    value=dict(protocol=PROTOCOL,source_sha256=source)
    if p.exists():
        prior=json.loads(p.read_text())
        # JSON serializes tuple cases as lists.
        if prior['protocol']!=json.loads(json.dumps(PROTOCOL)) or prior['source_sha256']!=source:
            raise RuntimeError('Registered v2 recipe/source changed')
    else:old.save(p,dict(**value,registered_utc=old.now()))


def setup(dataset,category):
    register()
    torch,np,upstream=old.environment(cuda=False)
    if torch.cuda.is_initialized():raise RuntimeError('This pilot must not acquire GPU memory')
    base,record,config=old.load_case(dataset,category)
    dm=old.datamodule(upstream,dataset,category,record)
    dest=OUT/dataset/category;dest.mkdir(parents=True,exist_ok=True)
    return dest,base,record,config,dm


def collect(dataset,category):
    dest,base,record,config,dm=setup(dataset,category)
    if (dest/'collection_complete.json').exists():return
    teacher=old.teacher(config,base)
    fused=fused_segmentation(teacher)
    r=spatial_operator()
    fit_paths=json.loads((old.OUT/dataset/category/'calibration_complete.json').read_text())['paths']
    normal,abnormal=dm.train_data.samples
    if len(abnormal):raise RuntimeError('Only normal train images allowed')
    index={str(path):i for i,path in enumerate(normal.image_path.tolist())}
    remaining=sorted(set(index)-set(fit_paths))
    rng=np.random.default_rng(PROTOCOL['seed']);rng.shuffle(remaining)
    validation_paths=remaining[:64]
    if len(fit_paths)!=128 or len(validation_paths)!=64:raise RuntimeError('Need disjoint 128+64 normal images')
    if set(fit_paths)&set(validation_paths):raise RuntimeError('Compression split leakage')
    old.save(dest/'splits_before_collection.json',dict(fit=fit_paths,validation=validation_paths,
        checkpoint_sha256=old.digest(base/'checkpoint/weights.pt'),note=PROTOCOL['validation_data']))
    generator=torch.Generator().manual_seed(PROTOCOL['seed'])
    started=time.monotonic()
    for split,paths in [('fit',fit_paths),('validation',validation_paths)]:
        output=dest/f'{split}_features.npz'
        if output.exists():raise RuntimeError('Partial feature collection exists; inspect before rerunning')
        # Replaying v1's random point and iid probe stream on identical fit images.
        oldgen=torch.Generator().manual_seed(20261110 if split=='fit' else 20261112)
        loader=DataLoader(Subset(dm.train_data,[index[p] for p in paths]),batch_size=32,shuffle=False,num_workers=0)
        groups={key:[] for key in ['raw','post','tail']+[f'iid_{a:g}' for a in [.5,1.,2.]]+
                [f'contrast_{side}_{a:g}' for side in [2,4,8] for a in [.5,1.,2.]]}
        seen=[]
        with torch.inference_mode():
            for bi,batch in enumerate(loader):
                if bool(batch['label'].any()) or bool(batch['mask'].any()):raise RuntimeError('Non-normal calibration input')
                images=batch['image'];n=len(images)
                if n!=32:raise RuntimeError('Calibration batches must remain full 32')
                f=teacher.feature_extractor(images)
                positions=torch.stack([torch.randperm(4096,generator=oldgen)[:32] for _ in range(n)])
                sampled=f.flatten(2).gather(2,positions[:,None,:].expand(-1,1536,-1)).unsqueeze(-1)
                adapted=teacher.feature_adaptor(sampled);hidden=teacher.discriminator.seg[:3](adapted)
                groups['raw'].append(hidden.squeeze(-1).permute(0,2,1).reshape(-1,1024).numpy().copy())
                noise=torch.randn(adapted.shape,generator=oldgen)*config['noise_std']
                for a in [.5,1.,2.]:
                    delta=teacher.discriminator.seg[:3](adapted+a*noise)-hidden
                    groups[f'iid_{a:g}'].append(delta.squeeze(-1).permute(0,2,1).reshape(-1,1024).numpy().copy())
                del sampled,adapted,hidden,noise,delta
                full_hidden=fused[:3](f)
                full_map=teacher.anomaly_map_generator(fused[3](full_hidden))[:,0]
                for i in range(n):
                    q=torch.randperm(256*256,generator=generator)[:32]
                    groups['post'].append(sample_postprocessed(full_hidden[i],r,q//256,q%256).numpy().copy())
                    top=full_map[i].flatten().topk(int(256*256*.05)).indices
                    q=top[torch.randperm(len(top),generator=generator)[:16]]
                    groups['tail'].append(sample_postprocessed(full_hidden[i],r,q//256,q%256).numpy().copy())
                # Local support probes: exactly 3 sizes x 3 amplitudes per image.
                # Background paired response is zero, so the sparse contrast is exact.
                for side in [2,4,8]:
                    all_y=[];all_x=[];ks=[]
                    for i in range(n):
                        cy,cx=torch.randint(9,55,(2,),generator=generator).tolist()
                        yy,xx=torch.meshgrid(torch.arange(cy-side//2,cy+side//2),torch.arange(cx-side//2,cx+side//2),indexing='ij')
                        yy,xx=yy.flatten(),xx.flatten();all_y.append(yy);all_x.append(xx)
                        ks.append(contrast_weights(r,cy,cx,side,yy,xx))
                    locations=torch.stack([yy*64+xx for yy,xx in zip(all_y,all_x)])
                    patch=f.flatten(2).gather(2,locations[:,None,:].expand(-1,1536,-1)).unsqueeze(-1)
                    a0=teacher.feature_adaptor(patch);h0=teacher.discriminator.seg[:3](a0)
                    epsilon=torch.randn(a0.shape,generator=generator)*config['noise_std']
                    k=torch.stack(ks)[:,None,:,None]
                    for a in [.5,1.,2.]:
                        delta=teacher.discriminator.seg[:3](a0+a*epsilon)-h0
                        value=(delta*k).sum((2,3))
                        groups[f'contrast_{side}_{a:g}'].append(value.numpy().copy())
                    del patch,a0,h0,epsilon,k,delta,value
                seen.extend([str(p) for p in batch['image_path']])
                del images,f,full_hidden,full_map
                gc.collect()
                progress(dest,'collecting_normal_features',split=split,images=len(seen),configured_batch=32,
                         elapsed_seconds=time.monotonic()-started,gpu_used=False)
        if seen!=paths:raise RuntimeError('Calibration path order mismatch')
        arrays={key:np.concatenate(value) for key,value in groups.items()}
        if not all(np.isfinite(value).all() for value in arrays.values()):raise RuntimeError('Nonfinite features')
        np.savez(output,**arrays)
        del arrays,groups
    old.save(dest/'collection_complete.json',dict(completed_utc=old.now(),seconds=time.monotonic()-started,
        fit_images=128,validation_images=64,batch=32,device='cpu',protocol=PROTOCOL,
        hashes={s:old.digest(dest/f'{s}_features.npz') for s in ['fit','validation']}))


def solve(dataset,category):
    dest,base,record,config,dm=setup(dataset,category)
    if (dest/'calibration_complete.json').exists():return
    fit=dict(np.load(dest/'fit_features.npz'));valid=dict(np.load(dest/'validation_features.npz'))
    teacher=old.teacher(config,base)
    w=teacher.discriminator.seg[3].weight.detach().numpy().reshape(-1).astype(np.float64)
    mean=fit['raw'].astype(np.float64).mean(0)
    baselines=json.loads((old.OUT/dataset/category/'frozen_selections_before_test.json').read_text())
    diagnostics={}
    for name in ['normal_reconstruction_512','response_balanced_512']:
        row=baselines[name]
        diagnostics[name]={s:evaluate_readout(g,w,mean,row['indices'],np.array(row['readout']),row['bias'])
                           for s,g in [('fit',fit),('validation',valid)]}
    old.save(dest/'normal_only_diagnosis.json',dict(results=diagnostics,scope=PROTOCOL['validation_data']))
    gn=sum(gram_group(fit[k],w,mean)[0] for k in ['raw','post','tail'])/3
    contrast_keys=[k for k in fit if k.startswith('contrast_')]
    gc_=sum(gram_group(fit[k],w)[0] for k in contrast_keys)/len(contrast_keys)
    candidates=[];baseline=diagnostics['normal_reconstruction_512']['validation']
    idx0=np.array(baselines['normal_reconstruction_512']['indices'])
    for lam in PROTOCOL['lambdas']:
        g=gn+lam*gc_;c=g@w
        for strategy in ['reselect','fixed_normal_channels']:
            idx=select_channels(g,c,512) if strategy=='reselect' else idx0
            beta,bias=refit(g,c,idx,mean,w)
            row=dict(name=f'{strategy}_lambda_{lam:g}',strategy=strategy,indices=idx.tolist(),
                     readout=beta.tolist(),bias=bias,validation=evaluate_readout(valid,w,mean,idx,beta,bias),
                     **{'lambda':lam})
            row['normal_safe']=normal_safe(row['validation'],baseline,PROTOCOL['normal_mse_slack'])
            candidates.append(row)
            progress(dest,'normal_only_candidate_selection',candidate=row['name'],
                     normal_safe=row['normal_safe'],contrast_nmse=row['validation']['contrast_mean'])
    chosen=choose_candidate(candidates,baseline,PROTOCOL['normal_mse_slack'])
    frozen={
        'spatial_normal_512':next(c for c in candidates if c['strategy']=='reselect' and c['lambda']==0),
        'contrast_unconstrained_512':next(c for c in candidates if c['strategy']=='reselect' and c['lambda']==1),
        'contrast_constrained_512': chosen if chosen is not None else dict(
            **baselines['normal_reconstruction_512'],name='baseline_fallback',validation=baseline,
            strategy='baseline_fallback',**{'lambda':None})}
    for name,row in frozen.items():
        head=fused_segmentation(teacher,row['indices'],row['readout'],row['bias'])
        old.atomic_torch(torch,dest/f'heads/{name}.pt',head.state_dict())
    old.save(dest/'all_candidates_before_test.json',dict(candidates=candidates,baseline_validation=baseline))
    old.save(dest/'frozen_selections_before_test.json',frozen)
    old.save(dest/'calibration_complete.json',dict(completed_utc=old.now(),protocol=PROTOCOL,
        selected=chosen['name'] if chosen else 'baseline_fallback',checkpoint_sha256=old.digest(base/'checkpoint/weights.pt'),
        heads={name:old.digest(dest/f'heads/{name}.pt') for name in frozen},test_labels_used=False))
    progress(dest,'calibration_complete',selected=chosen['name'] if chosen else 'baseline_fallback')


def infer(dataset,category):
    dest,base,record,config,dm=setup(dataset,category)
    if (dest/'inference_complete.json').exists():return
    receipt=json.loads((dest/'calibration_complete.json').read_text())
    if old.digest(base/'checkpoint/weights.pt')!=receipt['checkpoint_sha256']:raise RuntimeError('Checkpoint changed')
    teacher=old.teacher(config,base)
    heads={}
    for name,expected in receipt['heads'].items():
        path=dest/f'heads/{name}.pt'
        if old.digest(path)!=expected:raise RuntimeError('Frozen head changed')
        h=fused_segmentation(teacher,list(range(512)))
        h.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));heads[name]=h.eval()
    # CPU caching of the common frozen backbone is only a pilot acceleration.
    # This must NOT be used to measure per-method deployment speed or memory.
    maps={name:[] for name in heads};paths=[];sizes=[]
    started=time.monotonic()
    with torch.inference_mode():
        for bi,batch in enumerate(dm.test_dataloader()):
            f=teacher.feature_extractor(batch['image'])
            for name,h in heads.items():
                amap=teacher.anomaly_map_generator(h(f))
                if not torch.isfinite(amap).all():raise RuntimeError('Nonfinite prediction')
                maps[name].append(amap.clone())
            paths.extend([str(p) for p in batch['image_path']]);sizes.append(len(batch['image']))
            del f,amap;gc.collect()
            progress(dest,'exploratory_test_inference_cpu',images=len(paths),configured_batch=32,gpu_used=False)
    metadata=torch.load(old.OUT/dataset/category/'predictions/metadata.pt',map_location='cpu',weights_only=False)
    if metadata['paths']!=paths or len(paths)!=record['original_counts']['test']:raise RuntimeError('Official test order mismatch')
    for name,value in maps.items():
        m=torch.cat(value)
        old.atomic_torch(torch,dest/f'predictions/{name}.pt',dict(maps=m,scores=m.flatten(1).amax(1),batch_sizes=sizes))
    old.save(dest/'inference_complete.json',dict(completed_utc=old.now(),seconds=time.monotonic()-started,
        batch=32,images=len(paths),device='cpu',no_latency_claim=True))


def metrics(dataset,category):
    from sklearn.metrics import average_precision_score,roc_auc_score
    dest,base,record,config,dm=setup(dataset,category)
    if (dest/'quick_metrics.json').exists():return
    meta=torch.load(old.OUT/dataset/category/'predictions/metadata.pt',map_location='cpu',weights_only=False)
    labels=meta['labels'].numpy().reshape(-1);truth=meta['masks'].numpy().reshape(-1)>0
    results={}
    for name in PROTOCOL['methods']+['original','map_only_fused_1024']:
        origin=old.OUT/dataset/category if name not in ['spatial_normal_512','contrast_unconstrained_512','contrast_constrained_512'] else dest
        p=torch.load(origin/f'predictions/{name}.pt',map_location='cpu',weights_only=False)
        values=p['maps'].numpy().reshape(-1);scores=p['scores'].numpy().reshape(-1)
        results[name]={'I-AUROC':100*roc_auc_score(labels,scores),'AP-det':100*average_precision_score(labels,scores),
                       'P-AUROC':100*roc_auc_score(truth,values),'AP-loc':100*average_precision_score(truth,values)}
        progress(dest,'exploratory_metrics',method=name,metrics=results[name])
        del p,values,scores;gc.collect()
    old.save(dest/'quick_metrics.json',dict(results=results,unit='percent',completed_utc=old.now(),
        AUPRO='Not computed in screening stage; full metrics required before a final claim',
        scope=PROTOCOL['caveat'],batch=32,parameter_and_mac_budget='All 512-channel variants identical structure; no timing from shared-backbone pilot'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['collect','solve','infer','metrics'])
    parser.add_argument('--dataset',required=True);parser.add_argument('--category',required=True)
    args=parser.parse_args();globals()[args.stage](args.dataset,args.category)
