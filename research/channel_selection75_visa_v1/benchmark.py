"""Four channel-selection arms with matched ordinary-KD recovery."""
import argparse
import copy
import gc
import json
import statistics
import math
import time
import torch
from visa_config import *
from texture_metrics import evaluate
from model_kd import MapModel,augment,paired_step,slim_backbone
from selection import SelectionGates,nuisance,score_batch,magnitude_scores,indices_from_scores,physical_prune
normal_loader=legacy.normal_loader
normal_batch=legacy.normal_batch


def visa_anchor_head(original,source):
    from method import fused_segmentation
    path=source/'heads/normal_reconstruction_512.pt'
    receipt=json.loads((source/'calibration_complete.json').read_text())
    if old.digest(path)!=receipt['head_sha256']['normal_reconstruction_512']:
        raise RuntimeError('Frozen VisA anchor changed')
    head=fused_segmentation(original,list(range(512)))
    head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    return head.eval(),path


def calibrate(category):
    dest,source,base,record,config,dm=setup(category,cuda=True)
    split=split_for(dest,dm,source,category)
    provenance=dict(split_sha256=old.digest(dest/'split_manifest.json'),
        teacher_sha256=old.digest(base/'checkpoint/weights.pt'),
        head_sha256=old.digest(source/'heads/normal_reconstruction_512.pt'))
    if (dest/'scales.json').exists():
        cached=json.loads((dest/'scales.json').read_text())
        if cached['provenance']!=provenance:raise RuntimeError('Scale provenance changed')
        return
    original,teacher,_=make_anchor(config,base,source);del original
    teacher=teacher.cuda();energies=[0.,0.];counts=[0,0];raw_sum=raw_sq=0.;raw_count=0
    seen=[]
    with torch.no_grad():
        for j,batch in enumerate(normal_loader(dm,split['fit'])):
            started=time.monotonic();normal_batch(batch);x=batch['image'].cuda()
            raw,features=teacher.detail(x)
            for i,f in enumerate(features):
                energies[i]+=float(f.square().sum(dtype=torch.float64));counts[i]+=f.numel()
            raw_sum+=float(raw.sum(dtype=torch.float64));raw_sq+=float(raw.square().sum(dtype=torch.float64));raw_count+=raw.numel()
            seen.extend(str(p) for p in batch['image_path']);del x,raw,features
            old.shared_sleep(torch,started);progress(dest,'normal_scale_calibration',images=len(seen))
    if seen!=split['fit']:raise RuntimeError('Incorrect normal scale fitting order')
    scales=dict(feature_energy=[max(a/n,1e-8) for a,n in zip(energies,counts)],
                map_scale=max(math.sqrt(max(raw_sq/raw_count-(raw_sum/raw_count)**2,0)),.25))
    old.save(dest/'scales.json',dict(completed_utc=old.now(),scales=scales,provenance=provenance,
        images=192,batch=32,test_used=False))


def make_anchor(config,base,source):
    original=old.teacher(config,base).eval()
    head,path=visa_anchor_head(original,source)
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
    if old.digest(source/'heads/normal_reconstruction_512.pt')!=r['head_sha256']:raise RuntimeError('Head changed')
    return r


def preflight(category):
    dest,source,base,record,config,dm=setup(category,cuda=True)
    split=split_for(dest,dm,source,category)
    original,teacher,_=make_anchor(config,base,source)
    del original
    teacher=teacher.cuda();teacher.checkpoint_backbone=True
    batch=next(iter(legacy.normal_loader(dm,split['fit'])));legacy.normal_batch(batch)
    x=batch['image'].cuda();d,mask=augment(x,PROTOCOL['selection_seed']);b=nuisance(x,0)
    receipt=json.loads((dest/'scales.json').read_text())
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
    split=split_for(dest,dm,source,category)
    parent_receipt=json.loads((dest/'scales.json').read_text())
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
            previous_backbone,_=slim_backbone(teacher.extractor,PROTOCOL['width_keep'])
            previous=MapModel(previous_backbone,teacher.head,teacher.map_generator,train_backbone=True).state_dict()
            if set(initial)!=set(previous) or any(not torch.equal(v,previous[k]) for k,v in initial.items()):
                raise RuntimeError('Magnitude baseline differs from audited L1 slicing')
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
    artifacts['scales.json']=old.digest(dest/'scales.json')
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



def infer(category):
    for cat in CATEGORIES:
        for method in METHODS:
            if not (OUT/'visa'/cat/method/'complete.json').exists():raise RuntimeError('Freeze all models before test inference')
    dest,source,base,record,config,dm=setup(category,cuda=True)
    verify_prepared(dest,source,base)
    split=json.loads((dest/'split_manifest.json').read_text())
    meta=torch.load(old.OUT/'visa'/category/'predictions/metadata.pt',map_location='cpu',weights_only=False)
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
    meta=torch.load(old.OUT/'visa'/category/'predictions/metadata.pt',map_location='cpu',weights_only=False)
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
    completed=[c for c in CATEGORIES if (OUT/'visa'/c/'accuracy_complete.json').exists()]
    results={}
    for name in ALL_MODELS:
        rows=[]
        for category in completed:
            r=json.loads((OUT/'visa'/category/'metrics'/f'{name}.json').read_text())
            p=r['primary'];small=p['component_metrics']['small_region_hit_rate']
            rows.append(dict(category=category,AP_loc=r['metrics_percent']['AP-loc'],I_AUROC=r['metrics_percent']['I-AUROC'],
                FPR95_percent=100*p['background_pixel_FPR'],normal_image_pixel_FPR95_percent=100*p['normal_image_pixel_FPR'],
                small_region_hit_percent=100*small if small is not None else None))
        results[name]=dict(rows=rows,macro_mean={k:statistics.mean(r[k] for r in rows if r[k] is not None)
            for k in ['AP_loc','I_AUROC','FPR95_percent','normal_image_pixel_FPR95_percent','small_region_hit_percent']} if rows else {})
    profile_path=OUT/'visa'/PROTOCOL['profile_category']/'profile_complete.json'
    efficiency={}
    if profile_path.exists():
        blocks=json.loads(profile_path.read_text())['blocks']
        for name in ALL_MODELS:
            rows=[r for r in blocks if r['model']==name]
            efficiency[name]={k:statistics.median(r[k] for r in rows) for k in ['parameters','MACs_per_image','median_batch_ms','peak_allocated_bytes']}
            efficiency[name]['contended']=any(r['contended'] for r in rows)
    old.save(OUT/'results_summary.json',dict(updated_utc=old.now(),dataset='visa',completed_categories=completed,
        results=results,efficiency=efficiency,note='Fixed-recipe VisA transfer study, single seed; existing normal128-calibrated c512 anchor; all12 categories reported.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage');parser.add_argument('--dataset',default='visa')
    parser.add_argument('--category',default='pcb1');args=parser.parse_args()
    if args.dataset!='visa':raise ValueError('Only the registered VisA study')
    if args.stage.startswith('train_'):train(args.category,args.stage[6:])
    elif args.stage=='summarize':summarize()
    elif args.stage in ('calibrate','prepare','preflight','infer','metrics','profile'):globals()[args.stage](args.category)
    else:raise ValueError(args.stage)
