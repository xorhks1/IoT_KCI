"""Texture screening: normal-only fitting, frozen evaluation, independent profiles."""
import argparse,gc,json,os,shutil,statistics,time
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from core import *
from fit_models import fit,deploy


def prepare(dataset,category):
    from collectors import collect_features,collect_nuisance
    dest,base,record,config,dm=setup(dataset,category)
    if (dest/'preparation_complete.json').exists():return
    previous=ROOT/'reports/contrast_pruning_v2'/dataset/category
    if not (dest/'collection_complete.json').exists() and (previous/'collection_complete.json').exists():
        receipt=json.loads((previous/'collection_complete.json').read_text())
        split=json.loads((previous/'splits_before_collection.json').read_text())
        expected=json.loads((old.OUT/dataset/category/'calibration_complete.json').read_text())['paths']
        if split['fit']!=expected or split['checkpoint_sha256']!=old.digest(base/'checkpoint/weights.pt'):
            raise RuntimeError('Previous normal feature cache has a different provenance')
        for name in ['fit','validation']:
            if old.digest(previous/f'{name}_features.npz')!=receipt['hashes'][name]:raise RuntimeError('Cached features changed')
        for name in ['fit_features.npz','validation_features.npz','splits_before_collection.json','collection_complete.json']:
            shutil.copy2(previous/name,dest/name)
        old.save(dest/'reused_cache_provenance.json',dict(source=str(previous),reused_utc=old.now(),
            note='Exact same128fit/64selection images and feature probe recipe; no test predictions used'))
    collect_features(dataset,category)
    split=json.loads((dest/'splits_before_collection.json').read_text())
    normal,anomalous=dm.train_data.samples
    if len(anomalous):raise RuntimeError('Normal train data only')
    allpaths=[str(p) for p in normal.image_path.tolist()]
    used=set(split['fit'])|set(split['validation'])
    rest=sorted(set(allpaths)-used)
    gen=np.random.default_rng(PROTOCOL['threshold_seed']);gen.shuffle(rest)
    threshold_paths=rest[:32]
    if len(threshold_paths)!=32 or len(used)!=192 or used&set(threshold_paths):raise RuntimeError('Need disjoint128+64+32 normal images')
    old.save(dest/'split_manifest.json',dict(fit=split['fit'],selection=split['validation'],threshold=threshold_paths,
        original_train_count=len(allpaths),teacher_training_note='These are all from the original train split, possibly seen by the teacher',
        checkpoint_sha256=old.digest(base/'checkpoint/weights.pt')))
    collect_nuisance(dataset,category)
    paths=['fit_features.npz','validation_features.npz','nuisance/fit_nuisance.npz','nuisance/validation_nuisance.npz']
    old.save(dest/'preparation_complete.json',dict(completed_utc=old.now(),batch=32,
        files={p:old.digest(dest/p) for p in paths},split_sha256=old.digest(dest/'split_manifest.json')))


def check_prepared(dest):
    r=json.loads((dest/'preparation_complete.json').read_text())
    for name,sha in r['files'].items():
        if old.digest(dest/name)!=sha:raise RuntimeError('Normal data cache changed')
    if old.digest(dest/'split_manifest.json')!=r['split_sha256']:raise RuntimeError('Normal splits changed')


def calibrate(dataset,category):
    dest,*_=setup(dataset,category);check_prepared(dest);fit(dataset,category)


def infer(dataset,category):
    dest,base,record,config,dm=setup(dataset,category);check_prepared(dest)
    if (dest/'inference_complete.json').exists():return
    teacher=old.teacher(config,base);heads={}
    for budget in BUDGETS:
        receipt=json.loads((dest/f'c{budget}/calibration_complete.json').read_text())
        if receipt['checkpoint_sha256']!=old.digest(base/'checkpoint/weights.pt'):raise RuntimeError('Teacher changed')
        for method in METHODS:
            path=dest/f'c{budget}/heads/{method}.pt'
            if old.digest(path)!=receipt['head_sha256'][method]:raise RuntimeError('Frozen head changed')
            head=fused_segmentation(teacher,list(range(budget)))
            head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
            heads[(budget,method)]=head.eval()
    split=json.loads((dest/'split_manifest.json').read_text())
    normal,_=dm.train_data.samples;index={str(p):i for i,p in enumerate(normal.image_path.tolist())}
    calibration_loader=DataLoader(Subset(dm.train_data,[index[p] for p in split['threshold']]),batch_size=32,shuffle=False,num_workers=0)
    started=time.monotonic()
    for phase,loader in [('normal_threshold',calibration_loader),('test',dm.test_dataloader())]:
        maps={key:[] for key in heads};paths=[];sizes=[]
        with torch.inference_mode():
            for batch in loader:
                if phase=='normal_threshold' and (bool(batch['label'].any()) or bool(batch['mask'].any()) or len(batch['image'])!=32):
                    raise RuntimeError('Operating threshold must use a separate full normal batch32')
                features=teacher.feature_extractor(batch['image'])
                for key,head in heads.items():
                    amap=teacher.anomaly_map_generator(head(features))
                    if not torch.isfinite(amap).all():raise RuntimeError('Nonfinite inference')
                    maps[key].append(amap)
                paths.extend([str(p) for p in batch['image_path']]);sizes.append(len(batch['image']))
                del features,amap;gc.collect()
                progress(dest,'inference_cpu',phase=phase,images=len(paths),batch=32,gpu=False)
        if phase=='normal_threshold':
            if paths!=split['threshold']:raise RuntimeError('Threshold calibration split/order changed')
        else:
            meta=torch.load(old.OUT/dataset/category/'predictions/metadata.pt',map_location='cpu',weights_only=False)
            if paths!=meta['paths'] or len(paths)!=record['original_counts']['test']:raise RuntimeError('Official test split/order changed')
        for (budget,method),parts in maps.items():
            values=torch.cat(parts)
            old.atomic_torch(torch,dest/f'c{budget}/predictions/{phase}_{method}.pt',dict(maps=values,
                scores=values.flatten(1).amax(1),paths=paths,batch_sizes=sizes))
        del maps;gc.collect()
    old.save(dest/'inference_complete.json',dict(completed_utc=old.now(),seconds=time.monotonic()-started,
        batch=32,test_images=record['original_counts']['test'],threshold_images=32,gpu_used=False,
        caveat='Common frozen backbone reused solely for numerical accuracy screening; never reported as model latency/memory'))


def metrics(dataset,category):
    from texture_metrics import evaluate
    dest,base,record,config,dm=setup(dataset,category)
    meta=torch.load(old.OUT/dataset/category/'predictions/metadata.pt',map_location='cpu',weights_only=False)
    all_results={}
    for budget in BUDGETS:
        all_results[str(budget)]={}
        for method in METHODS:
            output=dest/f'c{budget}/metrics/{method}.json'
            if output.exists():all_results[str(budget)][method]=json.loads(output.read_text());continue
            test=torch.load(dest/f'c{budget}/predictions/test_{method}.pt',map_location='cpu',weights_only=False)
            normal=torch.load(dest/f'c{budget}/predictions/normal_threshold_{method}.pt',map_location='cpu',weights_only=False)
            value=evaluate(test['maps'].numpy(),meta['masks'].numpy(),meta['labels'].numpy(),normal['maps'].numpy(),PROTOCOL['primary_recall'])
            receipt=json.loads((dest/f'c{budget}/calibration_complete.json').read_text())
            value.update(method=method,budget=budget,completed_utc=old.now(),selection=receipt['selected'][method])
            old.save(output,value);all_results[str(budget)][method]=value
            progress(dest,'scored',budget=budget,method=method,
                FPR95_percent=100*value['primary']['background_pixel_FPR'],
                actual_pixel_recall=value['primary']['defect_pixel_recall'],AP_loc=value['metrics_percent']['AP-loc'])
            del test,normal;gc.collect()
    old.save(dest/'accuracy_complete.json',dict(results=all_results,completed_utc=old.now(),protocol=PROTOCOL))
    summarize()


def summarize():
    completed=[c for c in CATEGORIES if (OUT/'mvtec'/c/'accuracy_complete.json').exists()]
    summary={}
    for budget in BUDGETS:
        summary[str(budget)]={}
        for method in METHODS:
            rows=[]
            for cat in completed:
                x=json.loads((OUT/'mvtec'/cat/f'c{budget}/metrics/{method}.json').read_text())
                component=x['primary']['component_metrics']
                rows.append(dict(category=cat,FPR95_percent=100*x['primary']['background_pixel_FPR'],
                    recall_percent=100*x['primary']['defect_pixel_recall'],normal_only_FPR95_percent=100*x['primary']['normal_image_pixel_FPR'],
                    AP_loc=x['metrics_percent']['AP-loc'],P_AUROC=x['metrics_percent']['P-AUROC'],
                    small_region_coverage=component['small_region_mean_coverage'],small_region_hit_rate=component['small_region_hit_rate'],
                    small_region_count=component['small_regions'],fallback=x['selection'].get('fallback',False)))
            means={k:statistics.mean(row[k] for row in rows) for k in ['FPR95_percent','recall_percent','normal_only_FPR95_percent','AP_loc','P_AUROC']} if rows else {}
            summary[str(budget)][method]=dict(rows=rows,macro_mean=means,fallback_count=sum(row['fallback'] for row in rows))
    old.save(OUT/'results_summary.json',dict(updated_utc=old.now(),completed_categories=completed,total_categories=5,
        results=summary,scope=PROTOCOL['scope'],primary_threshold_caveat=PROTOCOL['primary_threshold']))


def profile(dataset,category):
    old.environment(cuda=True)
    dest,base,record,config,dm=setup(dataset,category)
    images=next(iter(dm.train_dataloader()))['image']
    if len(images)!=32:raise RuntimeError('No profile batch reduction allowed')
    configs=[(1024,'original'),(1024,'fused_1024')]+[(b,m) for b in BUDGETS for m in ['normal_128','proposed']]
    rows=[]
    for block,(budget,method) in enumerate(configs+list(reversed(configs))):
        path=dest/f'profiles/{block:02d}_{budget}_{method}.json'
        if path.exists():rows.append(json.loads(path.read_text()));continue
        gc.collect();torch.cuda.empty_cache();others_before=old.gpu_processes()
        model=deploy(config,base,dest,budget,method).to('cuda');x=images.to('cuda')
        with torch.inference_mode():
            costs=old.conv_linear_macs(model,x)['total']//32
            for _ in range(5):
                start=time.monotonic();output=model(x);del output;old.shared_sleep(torch,start)
            torch.cuda.reset_peak_memory_stats();times=[]
            for _ in range(20):
                a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
                started=time.monotonic();a.record();output=model(x);b.record();torch.cuda.synchronize()
                elapsed=time.monotonic()-started;times.append(a.elapsed_time(b));del output
                time.sleep(elapsed*(1/PROTOCOL['gpu_policy']['duty_cycle']-1))
        others_after=old.gpu_processes()
        row=dict(method=method,budget=budget,batch=32,block=block,raw_batch_ms=times,
            median_batch_ms=statistics.median(times),parameters=sum(p.numel() for p in model.parameters()),
            conv_linear_macs_per_image=costs,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),other_processes_before=others_before,other_processes_after=others_after,
            contended=bool(others_before or others_after),device=torch.cuda.get_device_name(),completed_utc=old.now(),
            timing_scope='Independent FP32 end-to-end model forward including map postprocess, excludes sharing sleep/transfer/decoding; contention is reported')
        old.save(path,row);rows.append(row);progress(dest,'profile_gpu',method=method,budget=budget,batch=32,contended=row['contended'])
        del model,x;gc.collect();torch.cuda.empty_cache()
    old.save(dest/'profile_complete.json',dict(blocks=rows,completed_utc=old.now(),batch=32))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','calibrate','infer','metrics','profile','summarize'])
    parser.add_argument('--dataset',default='mvtec');parser.add_argument('--category',default='carpet')
    args=parser.parse_args()
    if args.stage=='summarize':register();summarize()
    else:globals()[args.stage](args.dataset,args.category)
