"""Frozen copies of validated normal-only feature collectors.

Feature recipe is identical to v2. Gamma collector also retains the paired
clean features for an augmentation-matched ordinary reconstruction control.
These functions write only this experiment's output directory.
"""
import json, time, gc
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from core import setup, nuisance_setup, old, progress, fused_segmentation
from core import spatial_operator, sample_postprocessed, contrast_weights
PROTOCOL={'seed':20261111,'validation_data':'Normal64 excluded from fitting; teacher may have trained on it','recipe':'v2 normal feature collection, batch32'}
NUISANCE_PROTOCOL={'seed':20261113,'gammas':[.9,1.1]}

def collect_features(dataset,category):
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



def collect_nuisance(dataset,category):
    dest,source,base,record,config,dm=nuisance_setup(dataset,category)
    if (dest/'collection_complete.json').exists():return
    split=json.loads((source/'splits_before_collection.json').read_text())
    train,_=dm.train_data.samples
    lookup={str(p):i for i,p in enumerate(train.image_path.tolist())}
    teacher=old.teacher(config,base);head=fused_segmentation(teacher)
    operator=spatial_operator();gen=torch.Generator().manual_seed(NUISANCE_PROTOCOL['seed'])
    mean=torch.tensor([.485,.456,.406])[None,:,None,None]
    std=torch.tensor([.229,.224,.225])[None,:,None,None]
    started=time.monotonic()
    for name in ['fit','validation']:
        output=dest/f'{name}_nuisance.npz'
        if output.exists():raise RuntimeError('Partial cache exists; inspect before retry')
        loader=DataLoader(Subset(dm.train_data,[lookup[p] for p in split[name]]),batch_size=32,shuffle=False,num_workers=0)
        groups={'clean_post':[]};groups.update({f'gamma_{g:g}':[] for g in NUISANCE_PROTOCOL['gammas']});seen=[]
        with torch.inference_mode():
            for batch in loader:
                if len(batch['image'])!=32 or bool(batch['label'].any()) or bool(batch['mask'].any()):raise RuntimeError('Require normal batch32')
                x=batch['image'];queries=[torch.randperm(256*256,generator=gen)[:32] for _ in range(32)]
                f=teacher.feature_extractor(x);h=head[:3](f)
                clean=torch.stack([sample_postprocessed(h[i],operator,q//256,q%256) for i,q in enumerate(queries)])
                groups['clean_post'].append(clean.reshape(-1,1024).numpy().copy())
                del f,h
                rgb=(x*std+mean).clamp(0,1)
                for gamma in NUISANCE_PROTOCOL['gammas']:
                    altered=(rgb.pow(gamma)-mean)/std
                    f=teacher.feature_extractor(altered);h=head[:3](f)
                    changed=torch.stack([sample_postprocessed(h[i],operator,q//256,q%256) for i,q in enumerate(queries)])
                    groups[f'gamma_{gamma:g}'].append((changed-clean).reshape(-1,1024).numpy().copy())
                    del altered,f,h,changed
                seen.extend([str(p) for p in batch['image_path']])
                del x,rgb,clean;gc.collect()
                progress(dest,'collecting_normal_gamma_pairs',split=name,images=len(seen),batch=32,gpu=False,seconds=time.monotonic()-started)
        if seen!=split[name]:raise RuntimeError('Normal split mismatch')
        np.savez(output,**{k:np.concatenate(v) for k,v in groups.items()})
    old.save(dest/'collection_complete.json',dict(completed_utc=old.now(),seconds=time.monotonic()-started,
        fit_images=128,validation_images=64,batch=32,gpu_used=False))
