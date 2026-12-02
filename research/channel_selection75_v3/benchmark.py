"""Four channel-selection arms with matched ordinary-KD recovery."""
import argparse
import copy
import gc
import json
import statistics
import time
import torch
from protocol import *
from model_kd import MapModel,augment,paired_step
from selection import SelectionGates,nuisance,score_batch,magnitude_scores,indices_from_scores,physical_prune


def make_anchor(config,base,source):
    original=old.teacher(config,base).eval()
    head,path=legacy.anchor_head(original,source)
    teacher=MapModel(copy.deepcopy(original.feature_extractor.feature_extractor),head,original.anomaly_map_generator)
    return original,teacher,path


def build_student(teacher,choices):
    return MapModel(physical_prune(teacher.extractor,choices),teacher.head,
                    teacher.map_generator,train_backbone=True)


def verify_prepared(dest,source,base):
    r=json.loads((dest/'prepared.json').read_text())
    for relative,expected in r['artifact_sha256'].items():
        if old.digest(dest/relative)!=expected:raise RuntimeError('Prepared artifact changed: '+relative)
    if old.digest(base/'checkpoint/weights.pt')!=r['teacher_sha256']:raise RuntimeError('Original changed')
    if old.digest(source/'c512/heads/normal_192.pt')!=r['head_sha256']:raise RuntimeError('Head changed')
    return r


def preflight(category):
    dest,source,base,record,config,dm=setup(category,cuda=True)
    split=legacy.split_for(source)
    original,teacher,_=make_anchor(config,base,source)
    del original
    teacher=teacher.cuda();teacher.checkpoint_backbone=True
    batch=next(iter(legacy.normal_loader(dm,split['fit'])));legacy.normal_batch(batch)
    x=batch['image'].cuda();d,mask=augment(x,PROTOCOL['selection_seed']);b=nuisance(x,0)
    receipt=json.loads((parent.OUT/'mvtec'/category/'prepared.json').read_text())
    gates=SelectionGates(teacher.extractor)
    started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    scores,loss=score_batch(teacher,gates,x,d,b,mask,receipt['scales']['map_scale'])
    selection_peak=torch.cuda.max_memory_allocated();old.shared_sleep(torch,started)
    gates.close()
    for method,rows in scores.items():
        for name,values in rows.items():
            if not bool(torch.isfinite(values).all()) or float(values.abs().sum())==0:
                raise RuntimeError('Nonfinite or zero importance '+method+' '+name)
    choices=indices_from_scores(teacher.extractor,scores['defect_nuisance'])
    student=build_student(teacher.cpu(),choices).cuda();teacher=teacher.cuda()
    initial={k:v.detach().cpu().clone() for k,v in student.state_dict().items()}
    opt=torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-4)
    logs=[];torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        started=time.monotonic()
        logs.append(paired_step(student,teacher,x,d,mask,opt,receipt['scales'],'ordinary'))
        old.shared_sleep(torch,started)
    assert_frozen(student,initial)
    changed=any(not torch.equal(v.cpu(),initial[k]) for k,v in student.state_dict().items())
    if not changed:raise RuntimeError('Student did not update')
    old.save(OUT/'gpu_preflight.json',dict(state='passed',completed_utc=old.now(),batch=32,
        scoring_peak_allocated_bytes=selection_peak,training_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        losses=loss,training_logs=logs,policy=PROTOCOL['gpu_policy'],
        note='One train-only scoring batch for3 criteria and two ordinary-KD updates; discarded weights, no test data.'))


def prepare(category):
    dest,source,base,record,config,dm=setup(category,cuda=True)
    if (dest/'prepared.json').exists():verify_prepared(dest,source,base);return
    split=legacy.split_for(source)
    parent_receipt=json.loads((parent.OUT/'mvtec'/category/'prepared.json').read_text())
    scales=parent_receipt['scales']
    original,teacher,head_path=make_anchor(config,base,source);del original
    scores={'magnitude':magnitude_scores(teacher.extractor)}
    teacher=teacher.cuda();gates=SelectionGates(teacher.extractor)
    totals={};observations=[];samples=0
    try:
        for round_index in range(PROTOCOL['selection_rounds']):
            for j,batch in enumerate(legacy.normal_loader(dm,split['fit'])):
                started=time.monotonic();legacy.normal_batch(batch)
                x=batch['image'].cuda();d,mask=augment(x,PROTOCOL['selection_seed']+round_index*1000+j)
                benign=nuisance(x,round_index)
                row,loss=score_batch(teacher,gates,x,d,benign,mask,scales['map_scale'])
                for method,values in row.items():
                    if method not in totals:totals[method]={n:torch.zeros_like(v) for n,v in values.items()}
                    for n,v in values.items():totals[method][n]+=v
                samples+=len(x)
                observations.append(dict(round=round_index+1,batch=j+1,losses=loss,paths=[str(v) for v in batch['image_path']]))
                del x,d,mask,benign
                old.shared_sleep(torch,started)
                progress(dest,'channel_scoring',round=round_index+1,step=j+1,total_batches=12,images_with_repeats=samples)
    finally:gates.close()
    if samples!=384:raise RuntimeError('Unexpected selection coverage')
    scores.update({m:{n:v/samples for n,v in row.items()} for m,row in totals.items()})
    teacher=teacher.cpu();gc.collect();torch.cuda.empty_cache()
    artifacts={};selection_stats={};choices_by_method={}
    for method in METHODS:
        choices=indices_from_scores(teacher.extractor,scores[method],PROTOCOL['width_keep'])
        choices_by_method[method]=choices
        student=build_student(teacher,choices)
        initial=student.state_dict()
        if method=='magnitude':
            previous=torch.load(parent.OUT/'mvtec'/category/'initial_student.pt',map_location='cpu',weights_only=True)
            if set(initial)!=set(previous) or any(not torch.equal(v,previous[k]) for k,v in initial.items()):
                raise RuntimeError('Magnitude baseline differs from original v1 slicing')
            del previous
        folder=dest/method
        old.save(folder/'channel_indices.json',choices)
        old.atomic_torch(torch,folder/'initial_student.pt',initial)
        old.atomic_torch(torch,folder/'channel_scores.pt',scores[method])
        for filename in ['channel_indices.json','initial_student.pt','channel_scores.pt']:
            artifacts[str((folder/filename).relative_to(dest))]=old.digest(folder/filename)
        selection_stats[method]=dict(parameters=sum(p.numel() for p in student.parameters()),
            trainable=sum(p.numel() for p in student.parameters() if p.requires_grad),
            negative_scores=sum(int((v<0).sum()) for v in scores[method].values()),
            zero_scores=sum(int((v==0).sum()) for v in scores[method].values()))
        del student,initial
    if len({r['parameters'] for r in selection_stats.values()})!=1:raise RuntimeError('Unequal model sizes')
    overlap={}
    for a in METHODS:
        for b in METHODS:
            common=kept=0
            for name in choices_by_method[a]:
                for conv in ['conv1','conv2']:
                    left=set(choices_by_method[a][name][conv]);right=set(choices_by_method[b][name][conv])
                    common+=len(left&right);kept+=len(left)
            overlap[a+'/'+b]=common/kept
    old.save(dest/'split_manifest.json',split)
    artifacts['split_manifest.json']=old.digest(dest/'split_manifest.json')
    old.save(dest/'selection_diagnostics.json',dict(observations=observations,selection_stats=selection_stats,retained_overlap=overlap,
        test_used=False,selection_images=192,repeated_views=384,mask_source='synthetic training augmentation only'))
    artifacts['selection_diagnostics.json']=old.digest(dest/'selection_diagnostics.json')
    old.save(dest/'prepared.json',dict(completed_utc=old.now(),batch=32,fit_images=192,scales=scales,
        teacher_sha256=old.digest(base/'checkpoint/weights.pt'),head_sha256=old.digest(head_path),
        artifact_sha256=artifacts,selection_stats=selection_stats,test_used=False))
    progress(dest,'selection_complete',retained_overlap=overlap)


def assert_frozen(student,initial):
    for k,v in student.state_dict().items():
        if k.startswith('head.') or k.endswith(('running_mean','running_var','num_batches_tracked')) or '.bn' in k:
            if not torch.equal(v.cpu(),initial[k]):raise RuntimeError('Frozen state changed: '+k)


def train(category,method):
    if method not in METHODS:raise ValueError(method)
    dest,source,base,record,config,dm=setup(category,cuda=True)
    receipt=verify_prepared(dest,source,base);folder=dest/method
    if (folder/'complete.json').exists():return
    split=json.loads((dest/'split_manifest.json').read_text())
    choices=json.loads((folder/'channel_indices.json').read_text())
    original,teacher,_=make_anchor(config,base,source);del original
    student=build_student(teacher,choices)
    initial=torch.load(folder/'initial_student.pt',map_location='cpu',weights_only=True)
    student.load_state_dict(initial,strict=True)
    initial_hash=old.digest(folder/'initial_student.pt')
    teacher=teacher.cuda();student=student.cuda()
    optimizer=torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],
        lr=PROTOCOL['learning_rate'],betas=tuple(PROTOCOL['betas']),weight_decay=PROTOCOL['weight_decay'])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=PROTOCOL['training_epochs'],eta_min=PROTOCOL['minimum_lr'])
    start_epoch=0
    if (folder/'last.pt').exists():
        ck=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
        if ck['initial_sha256']!=initial_hash or ck['method']!=method:raise RuntimeError('Invalid resume provenance')
        student.load_state_dict(ck['model'],strict=True);optimizer.load_state_dict(ck['optimizer']);schedule.load_state_dict(ck['scheduler'])
        start_epoch=ck['epoch'];del ck
    for epoch in range(start_epoch,PROTOCOL['training_epochs']):
        epoch_start=time.monotonic();logs=[];paths=[]
        for j,batch in enumerate(legacy.normal_loader(dm,split['fit'],epoch)):
            started=time.monotonic();legacy.normal_batch(batch)
            x=batch['image'].cuda();d,mask=augment(x,PROTOCOL['augmentation_seed']+epoch*1000+j)
            log=paired_step(student,teacher,x,d,mask,optimizer,receipt['scales'],'ordinary',PROTOCOL['gradient_clip_norm'])
            logs.append(log);paths.extend(str(p) for p in batch['image_path']);del x,d,mask
            old.shared_sleep(torch,started)
            progress(folder,'training',method=method,epoch=epoch+1,total_epochs=PROTOCOL['training_epochs'],step=j+1,
                     steps_per_epoch=6,optimizer_updates=epoch*6+j+1,objective=log['objective'],
                     peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        if len(logs)!=6 or set(paths)!=set(split['fit']):raise RuntimeError('Unexpected epoch coverage')
        schedule.step()
        old.atomic_torch(torch,folder/'last.pt',dict(model=student.state_dict(),optimizer=optimizer.state_dict(),
            scheduler=schedule.state_dict(),epoch=epoch+1,method=method,initial_sha256=initial_hash))
        old.save(folder/'epochs'/f'{epoch+1:03d}.json',dict(epoch=epoch+1,completed_utc=old.now(),seconds=time.monotonic()-epoch_start,
            mean={k:statistics.mean(v[k] for v in logs) for k in logs[0]},next_lr=optimizer.param_groups[0]['lr']))
    assert_frozen(student,initial)
    old.atomic_torch(torch,folder/'model.pt',{k:v.detach().cpu() for k,v in student.state_dict().items()})
    old.save(folder/'complete.json',dict(completed_utc=old.now(),method=method,epochs=100,updates=600,batch=32,
        checkpoint_sha256=old.digest(folder/'model.pt'),initial_sha256=initial_hash,teacher_sha256=receipt['teacher_sha256'],
        head_sha256=receipt['head_sha256'],frozen_head_bn_preserved=True,recovery='ordinary KD only',test_used=False,
        peak_training_allocated_bytes=torch.cuda.max_memory_allocated()))
    progress(folder,'training_complete',method=method)


def inference_model(category,name,source,base,config,dest):
    original,teacher,_=make_anchor(config,base,source)
    if name=='original':return original
    if name=='anchor':return teacher
    choices=json.loads((dest/name/'channel_indices.json').read_text())
    student=build_student(teacher,choices)
    receipt=json.loads((dest/name/'complete.json').read_text())
    path=dest/name/'model.pt'
    if old.digest(path)!=receipt['checkpoint_sha256']:raise RuntimeError('Trained model changed')
    student.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    return student.requires_grad_(False).eval()


def configure_evaluation():
    # Reuse the audited metrics/profile code, not its old protocol or model builder.
    legacy.OUT=OUT;legacy.CATEGORIES=CATEGORIES;legacy.METHODS=METHODS;legacy.ALL_MODELS=ALL_MODELS
    legacy.PROTOCOL=PROTOCOL;legacy.setup=setup;legacy.progress=progress
    legacy.verify_prepared=verify_prepared;legacy.inference_model=inference_model


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage');parser.add_argument('--dataset',default='mvtec')
    parser.add_argument('--category',default='carpet');args=parser.parse_args()
    if args.dataset!='mvtec':raise ValueError('Only frozen MVTec texture pilot')
    if args.stage in ('preflight','prepare'):globals()[args.stage](args.category)
    elif args.stage.startswith('train_'):train(args.category,args.stage[6:])
    elif args.stage in ('infer','metrics','profile','summarize'):
        configure_evaluation()
        if args.stage=='summarize':legacy.summarize()
        else:getattr(legacy,args.stage)(args.category)
    else:raise ValueError(args.stage)
