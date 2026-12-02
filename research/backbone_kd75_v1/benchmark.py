"""Prepare, train matched student backbones, evaluate, and independently profile."""
import argparse
import gc
import json
import math
import statistics
import time
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from experiment_config import *
from model_kd import MapModel,slim_backbone,augment,paired_step
from texture_metrics import evaluate


def normal_loader(dm,paths,epoch=None):
    frame,_=dm.train_data.samples
    lookup={str(p):i for i,p in enumerate(frame.image_path.tolist())}
    indices=[lookup[p] for p in paths]
    if epoch is not None:
        rng=np.random.default_rng(PROTOCOL['seed']+int(epoch))
        indices=[indices[i] for i in rng.permutation(len(indices))]
    return DataLoader(Subset(dm.train_data,indices),batch_size=32,shuffle=False,num_workers=0)


def split_for(source):
    s=json.loads((source/'split_manifest.json').read_text())
    fit=s['fit']+s['selection'];threshold=s['threshold']
    if len(fit)!=192 or len(set(fit))!=192 or len(threshold)!=32 or set(fit)&set(threshold):
        raise RuntimeError('Invalid normal-only split')
    return dict(fit=fit,threshold=threshold,source_sha256=old.digest(source/'split_manifest.json'))


def anchor_head(original,source):
    folder=source/'c512'
    path=folder/'heads/normal_192.pt'
    receipt=json.loads((folder/'calibration_complete.json').read_text())
    if old.digest(path)!=receipt['head_sha256']['normal_192']:raise RuntimeError('Anchor modified')
    selection=json.loads((folder/'frozen_selections_before_test.json').read_text())['normal_192']
    head=fused_segmentation(original,selection['indices'],selection['readout'],selection['bias'])
    head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    return head.eval(),path


def make_models(config,base,source):
    original=old.teacher(config,base).eval()
    head,path=anchor_head(original,source)
    backbone=original.feature_extractor.feature_extractor
    import copy
    teacher=MapModel(copy.deepcopy(backbone),head,original.anomaly_map_generator)
    small,selection=slim_backbone(backbone,PROTOCOL['width_keep'])
    student=MapModel(small,head,original.anomaly_map_generator,train_backbone=True)
    return original,teacher,student,selection,path


def normal_batch(batch):
    if len(batch['image'])!=32 or bool(batch['label'].any()) or bool(batch['mask'].any()):
        raise RuntimeError('Full batch32 of normal TRAIN images required')


def scales_from_outputs(raw,features):
    return dict(feature_energy=[max(float(v.square().mean()),1e-8) for v in features],
                map_scale=max(float(raw.std(unbiased=False)),.25))


def prepare(category):
    dest,source,base,record,config,dm=setup(category,cuda=True)
    if (dest/'prepared.json').exists():verify_prepared(dest,source,base);return
    split=split_for(source)
    original,teacher,student,selection,head_path=make_models(config,base,source)
    old.atomic_torch(torch,dest/'initial_student.pt',student.state_dict())
    old.save(dest/'channel_indices.json',selection)
    old.save(dest/'split_manifest.json',split)
    teacher=teacher.cuda().eval()
    energies=[0.,0.];counts=[0,0];raw_sum=0.;raw_sq=0.;raw_count=0;response_probe={}
    with torch.no_grad():
        for i,b in enumerate(normal_loader(dm,split['fit'])):
            start=time.monotonic();normal_batch(b);x=b['image'].cuda()
            raw,features=teacher.detail(x)
            for j,f in enumerate(features):
                energies[j]+=float(f.square().sum(dtype=torch.float64));counts[j]+=f.numel()
            raw_sum+=float(raw.sum(dtype=torch.float64));raw_sq+=float(raw.square().sum(dtype=torch.float64));raw_count+=raw.numel()
            if i==0:
                d,mask=augment(x,PROTOCOL['augmentation_seed'])
                rd,_=teacher.detail(d)
                m=torch.nn.functional.interpolate(mask,size=raw.shape[-2:],mode='area')
                delta=rd-raw
                response_probe=dict(mean_signed_defect_response=float((delta*m).sum()/m.sum()),
                    mean_abs_defect_response=float((delta.abs()*m).sum()/m.sum()),
                    mean_abs_background_response=float((delta.abs()*(1-m)).sum()/(1-m).sum()),
                    note='Normal training synthetic diagnostic only, not real-defect accuracy')
                del d,mask,rd,m,delta
            del x,raw,features
            old.shared_sleep(torch,start)
            progress(dest,'prepare',images=(i+1)*32)
    scales=dict(feature_energy=[max(a/n,1e-8) for a,n in zip(energies,counts)],
                map_scale=max(math.sqrt(max(raw_sq/raw_count-(raw_sum/raw_count)**2,0)),.25))
    receipt=dict(completed_utc=old.now(),batch=32,fit_images=192,scales=scales,response_probe=response_probe,
        teacher_sha256=old.digest(base/'checkpoint/weights.pt'),head_sha256=old.digest(head_path),
        initial_student_sha256=old.digest(dest/'initial_student.pt'),
        split_sha256=old.digest(dest/'split_manifest.json'),selection_sha256=old.digest(dest/'channel_indices.json'),
        student_parameters=sum(p.numel() for p in student.parameters()),
        trainable_parameters=sum(p.numel() for p in student.parameters() if p.requires_grad),test_used=False)
    old.save(dest/'prepared.json',receipt)


def verify_prepared(dest,source,base):
    r=json.loads((dest/'prepared.json').read_text())
    for name,key in [('initial_student.pt','initial_student_sha256'),('split_manifest.json','split_sha256'),('channel_indices.json','selection_sha256')]:
        if old.digest(dest/name)!=r[key]:raise RuntimeError('Prepared artifact changed: '+name)
    if old.digest(base/'checkpoint/weights.pt')!=r['teacher_sha256']:raise RuntimeError('Teacher changed')
    if old.digest(source/'c512/heads/normal_192.pt')!=r['head_sha256']:raise RuntimeError('Head changed')
    return r


def preflight(category):
    dest,source,base,record,config,dm=setup(category,cuda=True)
    split=split_for(source)
    original,teacher,student,selection,_=make_models(config,base,source)
    b=next(iter(normal_loader(dm,split['fit'])));normal_batch(b)
    initial={k:v.clone() for k,v in student.state_dict().items()}
    frozen={k:v.clone() for k,v in student.state_dict().items() if not k.endswith('weight') or 'head.' in k or '.bn' in k}
    teacher=teacher.cuda();student=student.cuda();x=b['image'].cuda()
    with torch.no_grad():
        tr,tf=teacher.detail(x);scales=scales_from_outputs(tr,tf)
    del tr,tf
    d,mask=augment(x,PROTOCOL['augmentation_seed'])
    rows=[]
    for method in METHODS:
        student.load_state_dict(initial,strict=True)
        optimizer=torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-4)
        torch.cuda.reset_peak_memory_stats()
        logs=[];elapsed=[]
        for step in range(2):
            started=time.monotonic()
            logs.append(paired_step(student,teacher,x,d,mask,optimizer,scales,method))
            torch.cuda.synchronize();elapsed.append(time.monotonic()-started)
            old.shared_sleep(torch,started)
        for k,v in frozen.items():
            if not torch.equal(student.state_dict()[k].cpu(),v):raise RuntimeError('Frozen head/BN changed: '+k)
        changed=any(not torch.equal(v.cpu(),initial[k]) for k,v in student.state_dict().items() if k not in frozen)
        if not changed:raise RuntimeError('Backbone weights did not update')
        rows.append(dict(method=method,batch=32,logs=logs,compute_seconds=elapsed,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            frozen_head_and_bn_preserved=True,backbone_updated=True))
        progress(dest,'preflight',method=method,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        del optimizer;gc.collect();torch.cuda.empty_cache()
    old.save(OUT/'gpu_preflight.json',dict(state='passed',completed_utc=old.now(),batch=32,rows=rows,
        policy=PROTOCOL['gpu_policy'],note='Two real optimization steps per arm on normal TRAIN data; these weights discarded. No test data.'))


def train(category,method):
    if method not in METHODS:raise ValueError(method)
    dest,source,base,record,config,dm=setup(category,cuda=True)
    receipt=verify_prepared(dest,source,base)
    folder=dest/method;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    split=json.loads((dest/'split_manifest.json').read_text())
    original,teacher,student,selection,_=make_models(config,base,source)
    init=torch.load(dest/'initial_student.pt',map_location='cpu',weights_only=True)
    student.load_state_dict(init,strict=True)
    teacher=teacher.cuda().eval();student=student.cuda().eval()
    optimizer=torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],
        lr=PROTOCOL['learning_rate'],betas=tuple(PROTOCOL['betas']),weight_decay=PROTOCOL['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=PROTOCOL['training_epochs'],eta_min=PROTOCOL['minimum_lr'])
    start_epoch=0
    if (folder/'last.pt').exists():
        ck=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
        if ck['initial_sha256']!=receipt['initial_student_sha256'] or ck['method']!=method:raise RuntimeError('Checkpoint provenance mismatch')
        student.load_state_dict(ck['model'],strict=True);optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler'])
        start_epoch=ck['epoch'];del ck
    for epoch in range(start_epoch,PROTOCOL['training_epochs']):
        epoch_start=time.monotonic();logs=[];paths=[]
        for j,b in enumerate(normal_loader(dm,split['fit'],epoch)):
            begin=time.monotonic();normal_batch(b)
            x=b['image'].cuda();d,mask=augment(x,PROTOCOL['augmentation_seed']+epoch*1000+j)
            log=paired_step(student,teacher,x,d,mask,optimizer,receipt['scales'],method,PROTOCOL['gradient_clip_norm'])
            logs.append(log);paths.extend(str(p) for p in b['image_path'])
            del x,d,mask
            old.shared_sleep(torch,begin)
            progress(folder,'training',method=method,epoch=epoch+1,total_epochs=PROTOCOL['training_epochs'],
                step=j+1,steps_per_epoch=6,optimizer_updates=epoch*6+j+1,objective=log['objective'],
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        if len(logs)!=6 or set(paths)!=set(split['fit']):raise RuntimeError('Unexpected epoch coverage')
        scheduler.step()
        row=dict(epoch=epoch+1,completed_utc=old.now(),seconds=time.monotonic()-epoch_start,
                 mean={k:statistics.mean(v[k] for v in logs) for k in logs[0]},next_lr=optimizer.param_groups[0]['lr'])
        old.atomic_torch(torch,folder/'last.pt',dict(model=student.state_dict(),optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),epoch=epoch+1,method=method,initial_sha256=receipt['initial_student_sha256']))
        old.save(folder/'epochs'/f'{epoch+1:03d}.json',row)
    final={k:v.detach().cpu() for k,v in student.state_dict().items()}
    for k,v in final.items():
        if k.startswith('head.') or k.endswith(('running_mean','running_var','num_batches_tracked')) or '.bn' in k:
            if not torch.equal(v,init[k]):raise RuntimeError('Frozen state changed: '+k)
    old.atomic_torch(torch,folder/'model.pt',final)
    old.save(folder/'complete.json',dict(completed_utc=old.now(),method=method,epochs=100,updates=600,batch=32,
        checkpoint_sha256=old.digest(folder/'model.pt'),initial_sha256=receipt['initial_student_sha256'],
        teacher_sha256=receipt['teacher_sha256'],head_sha256=receipt['head_sha256'],frozen_head_bn_preserved=True,
        peak_training_allocated_bytes=torch.cuda.max_memory_allocated(),test_used=False))
    progress(folder,'training_complete',method=method,epochs=100)


def train_ordinary(category):train(category,'ordinary')
def train_response(category):train(category,'response')


def inference_model(category,name,source,base,config,dest):
    original,teacher,student,selection,_=make_models(config,base,source)
    if name=='original':return original
    if name=='anchor':return teacher
    path=dest/'initial_student.pt' if name=='pruned_untrained' else dest/name/'model.pt'
    if name in METHODS:
        receipt=json.loads((dest/name/'complete.json').read_text())
        if old.digest(path)!=receipt['checkpoint_sha256']:raise RuntimeError('Trained model changed')
    student.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    student.requires_grad_(False)
    return student.eval()


def infer(category):
    for cat in CATEGORIES:
        for method in METHODS:
            if not (OUT/'mvtec'/cat/method/'complete.json').exists():raise RuntimeError('Freeze all models before test inference')
    dest,source,base,record,config,dm=setup(category,cuda=True)
    verify_prepared(dest,source,base)
    split=json.loads((dest/'split_manifest.json').read_text())
    meta=torch.load(old.OUT/'mvtec'/category/'predictions/metadata.pt',map_location='cpu',weights_only=False)
    for name in ALL_MODELS:
        folder=dest/'predictions'/name
        if (folder/'complete.json').exists():continue
        model=inference_model(category,name,source,base,config,dest).cuda().eval()
        for phase,loader in [('normal_threshold',normal_loader(dm,split['threshold'])),('test',dm.test_dataloader())]:
            maps=[];scores=[];paths=[];sizes=[]
            with torch.inference_mode():
                for b in loader:
                    start=time.monotonic()
                    if phase=='normal_threshold':normal_batch(b)
                    x=b['image'].cuda();amap,score=model(x)
                    if not torch.isfinite(amap).all():raise RuntimeError('Nonfinite prediction')
                    maps.append(amap.cpu());scores.append(score.cpu().flatten());paths.extend(str(p) for p in b['image_path']);sizes.append(len(x))
                    del x,amap,score
                    old.shared_sleep(torch,start)
                    progress(dest,'infer',model=name,phase=phase,images=len(paths))
            expected=split['threshold'] if phase=='normal_threshold' else meta['paths']
            if paths!=expected:raise RuntimeError('Prediction order mismatch')
            old.atomic_torch(torch,folder/f'{phase}.pt',dict(maps=torch.cat(maps),scores=torch.cat(scores),paths=paths,batch_sizes=sizes))
        old.save(folder/'complete.json',dict(completed_utc=old.now(),model=name,batch=32))
        del model;gc.collect();torch.cuda.empty_cache()
    old.save(dest/'inference_complete.json',dict(completed_utc=old.now(),batch=32))


def metrics(category):
    from sklearn.metrics import roc_auc_score,average_precision_score
    dest,source,base,record,config,dm=setup(category)
    meta=torch.load(old.OUT/'mvtec'/category/'predictions/metadata.pt',map_location='cpu',weights_only=False)
    for name in ALL_MODELS:
        path=dest/'metrics'/f'{name}.json'
        if path.exists():continue
        folder=dest/'predictions'/name
        t=torch.load(folder/'test.pt',map_location='cpu',weights_only=False)
        n=torch.load(folder/'normal_threshold.pt',map_location='cpu',weights_only=False)
        r=evaluate(t['maps'].numpy(),meta['masks'].numpy(),meta['labels'].numpy(),n['maps'].numpy())
        r['metrics_percent']['I-AUROC']=100*roc_auc_score(meta['labels'].numpy(),t['scores'].numpy())
        r['metrics_percent']['AP-det']=100*average_precision_score(meta['labels'].numpy(),t['scores'].numpy())
        r.update(completed_utc=old.now(),category=category,model=name,
            image_score_source='original classifier' if name=='original' else 'max postprocessed anomaly map')
        old.save(path,r);progress(dest,'metrics',model=name,AP_loc=r['metrics_percent']['AP-loc'],FPR95_percent=100*r['primary']['background_pixel_FPR'])
        del t,n;gc.collect()
    old.save(dest/'accuracy_complete.json',dict(completed_utc=old.now(),batch=32))
    summarize()


def profile(category):
    dest,source,base,record,config,dm=setup(category,cuda=True)
    verify_prepared(dest,source,base)
    split=json.loads((dest/'split_manifest.json').read_text())
    b=next(iter(normal_loader(dm,split['fit'])));normal_batch(b)
    images=b['image'];blocks=[]
    for i,name in enumerate(ALL_MODELS+ALL_MODELS[::-1]):
        path=dest/'profiles'/f'{i:02d}_{name}.json'
        if path.exists():blocks.append(json.loads(path.read_text()));continue
        gc.collect();torch.cuda.empty_cache()
        before=old.gpu_processes()
        model=inference_model(category,name,source,base,config,dest).cuda().eval();x=images.cuda()
        observations=[]
        with torch.inference_mode():
            macs=old.conv_linear_macs(model,x)['total']//32
            for _ in range(PROTOCOL['profile_warmup']):
                start=time.monotonic();v=model(x);del v;old.shared_sleep(torch,start)
            torch.cuda.reset_peak_memory_stats();times=[]
            for _ in range(PROTOCOL['profile_iterations']):
                start=time.monotonic();a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
                a.record();v=model(x);b.record();torch.cuda.synchronize();times.append(a.elapsed_time(b));del v
                observations.append(old.gpu_processes())
                old.shared_sleep(torch,start)
        row=dict(model=name,block=i,batch=32,parameters=sum(p.numel() for p in model.parameters()),MACs_per_image=macs,
            batch_ms=times,median_batch_ms=statistics.median(times),throughput_images_per_s=32000/statistics.median(times),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            other_processes_before=before,other_processes_during=observations,contended=bool(before or any(observations)),
            completed_utc=old.now())
        old.save(path,row);blocks.append(row);progress(dest,'profile',model=name,block=i,median_batch_ms=row['median_batch_ms'])
        del model,x;gc.collect();torch.cuda.empty_cache()
    old.save(dest/'profile_complete.json',dict(completed_utc=old.now(),batch=32,blocks=blocks,
        scope='Full-model forward on shared A6000; excludes I/O, transfer and deliberate sleep. Contended timings are provisional, not edge measurements.'))
    summarize()


def summarize():
    completed=[c for c in CATEGORIES if (OUT/'mvtec'/c/'accuracy_complete.json').exists()]
    results={}
    for name in ALL_MODELS:
        rows=[]
        for category in completed:
            r=json.loads((OUT/'mvtec'/category/'metrics'/f'{name}.json').read_text())
            p=r['primary'];small=p['component_metrics']['small_region_hit_rate']
            rows.append(dict(category=category,AP_loc=r['metrics_percent']['AP-loc'],I_AUROC=r['metrics_percent']['I-AUROC'],
                FPR95_percent=100*p['background_pixel_FPR'],normal_image_pixel_FPR95_percent=100*p['normal_image_pixel_FPR'],
                small_region_hit_percent=100*small if small is not None else None))
        results[name]=dict(rows=rows,macro_mean={k:statistics.mean(r[k] for r in rows if r[k] is not None)
            for k in ['AP_loc','I_AUROC','FPR95_percent','normal_image_pixel_FPR95_percent','small_region_hit_percent']} if rows else {})
    profile_path=OUT/'mvtec'/PROTOCOL['profile_category']/'profile_complete.json'
    efficiency={}
    if profile_path.exists():
        blocks=json.loads(profile_path.read_text())['blocks']
        for name in ALL_MODELS:
            rows=[r for r in blocks if r['model']==name]
            efficiency[name]={k:statistics.median(r[k] for r in rows) for k in ['parameters','MACs_per_image','median_batch_ms','peak_allocated_bytes']}
            efficiency[name]['contended']=any(r['contended'] for r in rows)
    old.save(OUT/'results_summary.json',dict(updated_utc=old.now(),completed_categories=completed,
        results=results,efficiency=efficiency,note='Single-seed exploratory texture pilot; original and unchanged-head anchor both reported.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['preflight','prepare','train_ordinary','train_response','infer','metrics','profile','summarize'])
    p.add_argument('--dataset',default='mvtec');p.add_argument('--category',default='carpet');args=p.parse_args()
    if args.dataset!='mvtec':raise ValueError('Only registered texture pilot')
    if args.stage=='summarize':summarize()
    else:globals()[args.stage](args.category)
