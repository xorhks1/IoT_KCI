"""Fixed full-benchmark evaluation of post-training channel compression.

Calibration: normal train only, CPU, batch 32; no SGD or test selection.
Inference: all official test images, FP32, batch 32, one model resident.
Metrics: pinned upstream metrics on CPU, releasing the GPU between stages.
Profiles: batch 32 primary; batch 1 separately reports single-image latency.
"""
import argparse
import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path((__import__('os').environ['IOT_KCI_ROOT'] + ''))
HERE = Path(__file__).resolve().parent
OUT = ROOT/'reports/channel_pruning_full_v1'
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(HERE))
os.environ.setdefault('TORCH_HOME', str(ROOT/'cache/torch'))
from head_variants import build_model, load_checkpoint, COMMIT, REPO, conv_linear_macs
from queue_reproduction import MVT, VISA

METHODS = ['original', 'map_only_fused_1024', 'filter_l1_512',
           'normal_reconstruction_512', 'response_balanced_512']
PROTOCOL = {
    'version': 'channel_pruning_full_v1', 'checkpoint_seed': 42,
    'original_training_batch': 32, 'original_training_epochs': 300,
    'calibration_seed': 42, 'probe_seed': 20261110,
    'calibration_batch': 32, 'evaluation_batch': 32,
    'calibration_max_images': 128, 'positions_per_image': 32,
    'budget': 512, 'strength_multipliers': [.5, 1., 2.], 'response_weight': 1.,
    'image_size': [256, 256], 'methods': METHODS,
    'profile_batches': [32, 1], 'profile_warmup': 5, 'profile_iterations': 20,
    'profile_blocks': 'forward order followed by reverse order',
    'precision': 'FP32, matmul and cuDNN TF32 disabled',
    'no_sgd': True, 'test_selection': False,
    'metric_device': 'CPU', 'cpu_threads': 2,
    'scope': 'Single checkpoint seed and single calibration sample seed; not multi-seed evidence',
}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8'); tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def progress(dest, stage, **data):
    value = dict(stage=stage, updated_utc=now(), **data)
    save(dest/'progress.json', value)
    print(json.dumps(value), flush=True)


def policy():
    value = json.loads((ROOT/'reports/resource_policy.json').read_text())
    return {k:value[k] for k in ['gpu_index','allocator_limit_gib','process_limit_mib',
                                 'minimum_free_mib_to_start','training_duty_cycle']}


def environment(cuda=False):
    import numpy as np
    import torch
    import train as upstream
    torch.set_num_threads(2)
    upstream.seed_everything(42, workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if cuda:
        from resource_sharing import apply_memory_limit
        apply_memory_limit(torch, policy()['allocator_limit_gib'])
    return torch, np, upstream


def source_check():
    actual = subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git','-C',str(REPO),'diff','--name-only'], text=True).strip()
    if actual != COMMIT or dirty:
        raise RuntimeError('Pinned upstream implementation changed')


def load_case(dataset, category):
    source_check()
    manifest_path = OUT/'experiment.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['protocol'] != PROTOCOL:
            raise RuntimeError('Registered experiment protocol changed')
        for name, expected in manifest['source_sha256'].items():
            if digest(HERE/name) != expected:
                raise RuntimeError(f'Registered experiment source changed: {name}')
    base = ROOT/'runs/icpr2024_seed42'/dataset/category
    record = json.loads((base/'config.json').read_text())
    receipt = json.loads((base/'complete.json').read_text())
    config = record['config']
    if config['batch'] != 32 or config['epochs'] != 300:
        raise RuntimeError('Original batch 32 / 300 epochs required')
    if tuple(config['image_size']) != (256, 256):
        raise RuntimeError('Unexpected original input resolution')
    if receipt.get('smoke_only') or not receipt.get('comparison_eligible'):
        raise RuntimeError('Original reproduction not eligible')
    return base, record, config


def datamodule(upstream, dataset, category, record):
    cls = upstream.MVTec if dataset == 'mvtec' else upstream.Visa
    dm = cls(root=ROOT/'datasets'/dataset, category=category,
             image_size=(256,256), train_batch_size=32, eval_batch_size=32,
             num_workers=0, seed=42)
    dm.setup()
    counts = {'train': len(dm.train_data), 'test': len(dm.test_data)}
    if counts != record['original_counts']:
        raise RuntimeError(f'Data counts differ: {counts} != {record["original_counts"]}')
    if dm.train_dataloader().batch_size != 32 or dm.test_dataloader().batch_size != 32:
        raise RuntimeError('Batch must remain 32')
    return dm


def teacher(config, base):
    m = build_model(config, 'original').eval()
    load_checkpoint(m, base/'checkpoint/weights.pt')
    return m


def atomic_torch(torch, path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); torch.save(value, tmp); tmp.replace(path)


def shared_sleep(torch, started):
    torch.cuda.synchronize()
    elapsed = time.monotonic()-started
    time.sleep(elapsed*(1/policy()['training_duty_cycle']-1))


def calibrate(dataset, category):
    torch, np, upstream = environment()
    from method import make_objective, select_channels, refit, fused_segmentation
    dest = OUT/dataset/category
    base, record, config = load_case(dataset, category)
    if (dest/'calibration_complete.json').exists():
        check_calibration(dest, base); return
    save(dest/'protocol.json', PROTOCOL)
    model = teacher(config, base)
    dm = datamodule(upstream, dataset, category, record)
    generator = torch.Generator().manual_seed(PROTOCOL['probe_seed'])
    normal = []; responses = [[], [], []]; paths = []; count = 0
    started = time.monotonic()
    with torch.inference_mode():
        for batch in dm.train_dataloader():
            remaining = 128-count
            if remaining <= 0: break
            if bool(batch['label'].any()) or bool(batch['mask'].any()):
                raise RuntimeError('Calibration must use normal train images only')
            images = batch['image'][:remaining]; n = len(images)
            f = model.feature_extractor(images).flatten(2)
            positions = torch.stack([torch.randperm(f.shape[-1], generator=generator)[:32] for _ in range(n)])
            sampled = f.gather(2, positions[:,None,:].expand(-1,f.shape[1],-1)).unsqueeze(-1)
            adapted = model.feature_adaptor(sampled)
            hidden = model.discriminator.seg[:3](adapted)
            normal.append(hidden.squeeze(-1).permute(0,2,1).reshape(-1,1024).numpy().copy())
            noise = torch.randn(adapted.shape, generator=generator)*config['noise_std']
            for j, strength in enumerate(PROTOCOL['strength_multipliers']):
                delta = model.discriminator.seg[:3](adapted+strength*noise)-hidden
                responses[j].append(delta.squeeze(-1).permute(0,2,1).reshape(-1,1024).numpy().copy())
            count += n; paths.extend([str(p) for p in batch['image_path'][:n]])
            progress(dest, 'calibrating_cpu', images=count, batch_size=32, seconds=time.monotonic()-started)
            del images, f, sampled, adapted, hidden, noise, delta
    normal = np.concatenate(normal); responses = [np.concatenate(x) for x in responses]
    w = model.discriminator.seg[3].weight.detach().numpy().reshape(-1).astype(np.float64)
    gn, cn, mean, en = make_objective(normal, responses, w, response_weight=0)
    gr, cr, _, er = make_objective(normal, responses, w, response_weight=1)
    fused = fused_segmentation(model)
    selections = {
        'filter_l1_512': np.argsort(-fused[0].weight.detach().abs().sum((1,2,3)).numpy())[:512],
        'normal_reconstruction_512': select_channels(gn, cn, 512),
        'response_balanced_512': select_channels(gr, cr, 512),
    }
    frozen = {}
    atomic_torch(torch, dest/'heads/map_only_fused_1024.pt', fused.state_dict())
    for name, idx in selections.items():
        g,c = (gr,cr) if name == 'response_balanced_512' else (gn,cn)
        weights,bias = refit(g,c,idx,mean,w)
        head = fused_segmentation(model,idx,weights,bias)
        atomic_torch(torch,dest/f'heads/{name}.pt',head.state_dict())
        frozen[name] = dict(indices=idx.tolist(), readout=weights.tolist(), bias=bias)
    save(dest/'frozen_selections_before_test.json', frozen)
    save(dest/'calibration_complete.json', dict(
        protocol=PROTOCOL, checkpoint_sha256=digest(base/'checkpoint/weights.pt'),
        images=count, paths=paths, normal_energy=en, response_energy=er,
        elapsed_seconds=time.monotonic()-started, completed_utc=now(),
        head_sha256={m:digest(dest/f'heads/{m}.pt') for m in METHODS if m!='original'},
        data_usage='Normal train only. No test images, labels or metrics used.'))
    progress(dest,'calibration_complete',images=count,seconds=time.monotonic()-started)


def check_calibration(dest, base):
    d = json.loads((dest/'calibration_complete.json').read_text())
    if d['protocol'] != PROTOCOL or d['checkpoint_sha256'] != digest(base/'checkpoint/weights.pt'):
        raise RuntimeError('Calibration recipe/checkpoint mismatch')
    for m,h in d['head_sha256'].items():
        if digest(dest/f'heads/{m}.pt') != h: raise RuntimeError('Frozen head changed')


def deploy(torch, config, base, dest, name):
    from method import fused_segmentation, DeploymentModel
    original = teacher(config,base)
    if name == 'original': return original
    idx = None if name == 'map_only_fused_1024' else list(range(512))
    head = fused_segmentation(original,idx)
    head.load_state_dict(torch.load(dest/f'heads/{name}.pt',map_location='cpu',weights_only=True),strict=True)
    result = DeploymentModel(original,head).eval()
    del original
    return result


def gpu_processes():
    rows = subprocess.check_output(['nvidia-smi','-i',os.environ.get('IOT_GPU_INDEX', '2'),'--query-compute-apps=pid,used_memory',
                                  '--format=csv,noheader,nounits'],text=True).splitlines()
    return [r for r in rows if r.strip() and r.split(',')[0].strip()!=str(os.getpid())]


def preflight(dataset, category):
    torch, np, upstream = environment(cuda=True)
    dest = OUT/dataset/category
    base,record,config = load_case(dataset,category); check_calibration(dest,base)
    dm = datamodule(upstream,dataset,category,record)
    images = next(iter(dm.train_dataloader()))['image']
    if len(images)!=32: raise RuntimeError('Preflight requires a complete batch of 32')
    results=[]; reference=None
    for name in METHODS:
        gc.collect();torch.cuda.empty_cache()
        model = deploy(torch,config,base,dest,name).to('cuda')
        x=images.to('cuda');torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        with torch.inference_mode():
            amap,score=model(x)
            if not torch.isfinite(amap).all() or not torch.isfinite(score).all():
                raise RuntimeError('Nonfinite preflight output')
            if name=='original':reference=amap.cpu()
            if name=='map_only_fused_1024':
                torch.testing.assert_close(amap.cpu(),reference,atol=2e-4,rtol=2e-4)
        results.append(dict(method=name,batch=32,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        shared_sleep(torch,start)
        del model,x,amap,score;gc.collect();torch.cuda.empty_cache()
    save(OUT/'gpu_preflight.json',dict(state='passed',batch=32,results=results,completed_utc=now(),policy=policy()))
    print('PREFLIGHT_PASSED',flush=True)


def infer(dataset,category):
    torch,np,upstream=environment(cuda=True)
    dest=OUT/dataset/category;base,record,config=load_case(dataset,category)
    check_calibration(dest,base)
    dm=datamodule(upstream,dataset,category,record)
    metadata_path=dest/'predictions/metadata.pt'
    started=time.monotonic()
    for name in METHODS:
        prediction_path=dest/f'predictions/{name}.pt'
        if prediction_path.exists():continue
        gc.collect();torch.cuda.empty_cache()
        model=deploy(torch,config,base,dest,name).eval().to('cuda')
        maps=[];scores=[];map_scores=[];labels=[];masks=[];paths=[];sizes=[]
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for i,batch in enumerate(dm.test_dataloader()):
                start=time.monotonic();images=batch['image'].to('cuda')
                amap,score=model(images)
                if not torch.isfinite(amap).all() or not torch.isfinite(score).all():
                    raise RuntimeError('Nonfinite inference output')
                maps.append(amap.cpu());map_scores.append(amap.flatten(1).amax(1).cpu())
                scores.append((torch.sigmoid(score) if name=='original' else score).cpu())
                labels.append(batch['label']);masks.append(batch['mask'])
                paths.extend([str(p) for p in batch['image_path']]);sizes.append(len(images))
                del images,amap,score
                shared_sleep(torch,start)
                if i%10==0:progress(dest,'inference_gpu',method=name,batch=i,configured_batch=32)
        metadata=dict(labels=torch.cat(labels),masks=torch.cat(masks).float(),paths=paths)
        if len(paths)!=record['original_counts']['test']:raise RuntimeError('Incomplete official test split')
        if metadata_path.exists():
            previous=torch.load(metadata_path,weights_only=False)
            if previous['paths']!=paths or not torch.equal(previous['masks'],metadata['masks']) or not torch.equal(previous['labels'],metadata['labels']):
                raise RuntimeError('Evaluation samples/order differ across models')
        else:atomic_torch(torch,metadata_path,metadata)
        atomic_torch(torch,prediction_path,dict(maps=torch.cat(maps),scores=torch.cat(scores).reshape(-1),
            map_scores=torch.cat(map_scores).reshape(-1),batch_sizes=sizes,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        progress(dest,'model_predictions_saved',method=name,images=len(paths))
        del model,maps,scores,map_scores,metadata,labels,masks;gc.collect();torch.cuda.empty_cache()
    save(dest/'inference_complete.json',dict(methods=METHODS,batch=32,images=record['original_counts']['test'],
        completed_utc=now(),elapsed_seconds=time.monotonic()-started,precision=PROTOCOL['precision']))


def metric_stage(dataset,category):
    torch,np,upstream=environment()
    dest=OUT/dataset/category
    base,record,config=load_case(dataset,category);check_calibration(dest,base)
    metadata=torch.load(dest/'predictions/metadata.pt',map_location='cpu',weights_only=False)
    labels=metadata['labels'];masks=metadata['masks']
    def normalized(x):return (x-x.min())/(x.max()-x.min()).clamp_min(1e-12)
    results={}
    for name in METHODS:
        metric_path=dest/f'metrics/{name}.json'
        if metric_path.exists():results[name]=json.loads(metric_path.read_text());continue
        data=torch.load(dest/f'predictions/{name}.pt',map_location='cpu',weights_only=False)
        amap=normalized(data['maps']);scores=normalized(data['scores']);mscores=normalized(data['map_scores'])
        metrics={};started=time.monotonic()
        specs=[('I-AUROC',upstream.AUROC(),scores,labels),
               ('AP-det',upstream.AveragePrecision(num_classes=1),scores,labels),
               ('P-AUROC',upstream.AUROC(),amap,masks),
               ('AP-loc',upstream.AveragePrecision(num_classes=1),amap,masks),
               ('AUPRO',upstream.AUPRO(),amap,masks)]
        if name=='original':
            specs += [('seg-I-AUROC',upstream.AUROC(),mscores,labels),
                      ('seg-AP-det',upstream.AveragePrecision(num_classes=1),mscores,labels)]
        for key,metric,pred,target in specs:
            progress(dest,'computing_cpu_metric',method=name,metric=key)
            with torch.inference_mode():metric.update(pred,target);value=float(metric.compute())
            if not np.isfinite(value):raise RuntimeError(f'Nonfinite metric {name}/{key}')
            metrics[key]=value;metric.reset()
        result=dict(method=name,metrics=metrics,images=len(labels),elapsed_seconds=time.monotonic()-started,
                    metric_device='cpu',completed_utc=now())
        save(metric_path,result);results[name]=result
        del data,amap,scores,mscores,specs,metric;gc.collect()
    save(dest/'accuracy_complete.json',dict(results=results,completed_utc=now(),protocol=PROTOCOL))
    finalize(dataset,category)


def profile(dataset,category):
    torch,np,upstream=environment(cuda=True)
    dest=OUT/dataset/category;base,record,config=load_case(dataset,category)
    check_calibration(dest,base)
    dm=datamodule(upstream,dataset,category,record)
    images=next(iter(dm.train_dataloader()))['image']
    blocks=[]
    for batch_size in PROTOCOL['profile_batches']:
        for block,name in enumerate(METHODS+list(reversed(METHODS))):
            path=dest/f'profiles/b{batch_size}_{block:02d}_{name}.json'
            if path.exists():blocks.append(json.loads(path.read_text()));continue
            gc.collect();torch.cuda.empty_cache()
            others_before=gpu_processes()
            model=deploy(torch,config,base,dest,name).eval().to('cuda')
            x=images[:batch_size].to('cuda')
            with torch.inference_mode():
                costs=conv_linear_macs(model,x)['total']//batch_size
                for _ in range(PROTOCOL['profile_warmup']):
                    start=time.monotonic();output=model(x);del output;shared_sleep(torch,start)
                torch.cuda.reset_peak_memory_stats();times=[];walls=[]
                for _ in range(PROTOCOL['profile_iterations']):
                    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
                    start=time.monotonic();a.record();output=model(x);b.record();torch.cuda.synchronize()
                    wall=time.monotonic()-start;times.append(a.elapsed_time(b));walls.append(1000*wall)
                    del output
                    time.sleep(wall*(1/policy()['training_duty_cycle']-1))
            others_after=gpu_processes()
            row=dict(method=name,batch_size=batch_size,block=block,
                median_batch_ms=statistics.median(times),p95_batch_ms=float(np.percentile(times,95)),
                synchronized_wall_ms=statistics.median(walls),
                theoretical_images_per_second=batch_size*1000/statistics.median(times),
                throughput_note='Forward-only rate, excludes deliberate sharing sleep, decoding and transfer',
                parameters=sum(p.numel() for p in model.parameters()),conv_linear_macs_per_image=costs,
                full_state_tensor_bytes=sum(v.numel()*v.element_size() for v in model.state_dict().values()),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                other_processes_before=others_before,other_processes_after=others_after,
                contended=bool(others_before or others_after),raw_batch_ms=times,
                completed_utc=now(),device=torch.cuda.get_device_name(),precision=PROTOCOL['precision'])
            save(path,row);blocks.append(row);progress(dest,'profiling_gpu',method=name,batch_size=batch_size,
                median_batch_ms=row['median_batch_ms'],contended=row['contended'])
            del model,x;gc.collect();torch.cuda.empty_cache()
    summary={}
    for b in PROTOCOL['profile_batches']:
        summary[str(b)]={}
        for m in METHODS:
            chosen=[r for r in blocks if r['method']==m and r['batch_size']==b]
            timings=[v for r in chosen for v in r['raw_batch_ms']]
            summary[str(b)][m]=dict(median_batch_ms=statistics.median(timings),
                p95_batch_ms=float(np.percentile(timings,95)),parameters=chosen[0]['parameters'],
                conv_linear_macs_per_image=chosen[0]['conv_linear_macs_per_image'],
                peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in chosen),
                peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in chosen),
                full_state_tensor_bytes=chosen[0]['full_state_tensor_bytes'],
                all_blocks_uncontended=not any(r['contended'] for r in chosen))
    save(dest/'profile_complete.json',dict(summary=summary,blocks=blocks,completed_utc=now(),
        scope='Independent end-to-end model forward including map postprocessing; one model resident at a time',
        shared_gpu_caveat='Contended timings are provisional and excluded from uncontended efficiency claims',
        batch32_primary=True,batch1_purpose='Additional single-image latency, not a training batch change'))
    finalize(dataset,category)


def finalize(dataset,category):
    dest=OUT/dataset/category
    if not all((dest/n).exists() for n in ['accuracy_complete.json','profile_complete.json']):return
    save(dest/'complete.json',dict(dataset=dataset,category=category,protocol=PROTOCOL,completed_utc=now(),
        accuracy=json.loads((dest/'accuracy_complete.json').read_text())['results'],
        efficiency=json.loads((dest/'profile_complete.json').read_text())['summary']))
    summarize()


def summarize():
    report=[]
    for dataset,categories in [('mvtec',MVT),('visa',VISA)]:
        rows=[]
        for category in categories:
            p=OUT/dataset/category/'complete.json'
            if p.exists():rows.append(json.loads(p.read_text()))
        item=dict(dataset=dataset,completed=len(rows),required=len(categories),
                  full_dataset_complete=len(rows)==len(categories),categories=[r['category'] for r in rows])
        if rows:
            means={m:{k:100*statistics.mean(r['accuracy'][m]['metrics'][k] for r in rows)
                      for k in ['I-AUROC','AP-det','P-AUROC','AP-loc','AUPRO']} for m in METHODS}
            item['mean_percent_same_categories']=means
            item['proposal_minus_original_pp']={k:means['response_balanced_512'][k]-means['original'][k] for k in means['original']}
            item['proposal_minus_normal_pruning_pp']={k:means['response_balanced_512'][k]-means['normal_reconstruction_512'][k] for k in means['original']}
            item['efficiency']={}
            for b in ['32','1']:
                paired=[];uncontended=[]
                for r in rows:
                    a=r['efficiency'][b]['original'];p=r['efficiency'][b]['response_balanced_512']
                    delta=100*(1-p['median_batch_ms']/a['median_batch_ms']);paired.append(delta)
                    if a['all_blocks_uncontended'] and p['all_blocks_uncontended']:uncontended.append(delta)
                item['efficiency'][b]=dict(shared_server_paired_latency_reduction_percent=statistics.median(paired),
                    uncontended_comparisons=len(uncontended),
                    uncontended_latency_reduction_percent=statistics.median(uncontended) if uncontended else None,
                    caveat='Concurrent research can distort shared-server timings; no uncontended claim without uncontended pairs')
        report.append(item)
    save(OUT/'results_summary.json',dict(updated_utc=now(),datasets=report,protocol=PROTOCOL))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['calibrate','preflight','infer','metrics','profile','summarize'])
    parser.add_argument('--dataset',choices=['mvtec','visa'],default='mvtec')
    parser.add_argument('--category',default='screw')
    args=parser.parse_args()
    if args.stage=='summarize':summarize()
    else:globals()[{'calibrate':'calibrate','preflight':'preflight','infer':'infer',
                    'metrics':'metric_stage','profile':'profile'}[args.stage]](args.dataset,args.category)


if __name__=='__main__':main()
