"""Matched recovery experiments; infer only after all fixed-final checkpoints exist."""
import argparse,json,gc,statistics,time
import torch
from protocol_v2 import *
from model_kd import augment,feature_loss,output_loss,response_loss
from loss_v2 import paired_step
from texture_metrics import evaluate

def models(source,base,config,parent_dest):
 original,teacher,student,selection,_=legacy.make_models(config,base,source)
 student.load_state_dict(torch.load(parent_dest/'response/model.pt',map_location='cpu',weights_only=True),strict=True)
 return original,teacher,student

def frozen_state(model):
 trainable={k for k,p in model.named_parameters() if p.requires_grad}
 return {k:v.detach().cpu().clone() for k,v in model.state_dict().items() if k not in trainable}

def assert_frozen(model,reference):
 for k,v in reference.items():
  if not torch.equal(model.state_dict()[k].detach().cpu(),v):raise RuntimeError('Frozen parameter/buffer changed: '+k)

def gradient_probe(category):
 """Train-only gradient evidence. Never updates weights or opens test data."""
 dest,parent,source,base,config,dm,receipt,completed=setup(category,cuda=True)
 split=json.loads((parent/'split_manifest.json').read_text())
 original,teacher,student=models(source,base,config,parent)
 teacher=teacher.cuda().eval();student=student.cuda().eval()
 params=[p for p in student.parameters() if p.requires_grad];rows=[]
 def gradient(loss,retain=False):
  g=torch.autograd.grad(loss,params,retain_graph=retain)
  return torch.cat([x.detach().flatten().cpu() for x in g])
 def norm(x):return float(torch.linalg.vector_norm(x))
 def cosine(a,b):return float(torch.dot(a,b)/(torch.linalg.vector_norm(a)*torch.linalg.vector_norm(b)).clamp_min(1e-20))
 for j,b in enumerate(legacy.normal_loader(dm,split['fit'])):
  if j==3:break
  start=time.monotonic();legacy.normal_batch(b);x=b['image'].cuda()
  d,mask=augment(x,parent_config.PROTOCOL['augmentation_seed']+100000+j)
  with torch.no_grad():tn,fn=teacher.detail(x);td,fd=teacher.detail(d);sd_probe,_=student.detail(d)
  sn,fsn=student.detail(x)
  normal=.5*(feature_loss(fsn,fn,receipt['scales']['feature_energy'])+output_loss(sn,tn,receipt['scales']['map_scale']))
  delta=response_loss(sn,sd_probe,tn,td,mask,receipt['scales']['map_scale'])
  gbn=gradient(normal,retain=True);grn=gradient(delta);normal_ref=sn.detach()
  del sn,fsn,fn,normal,delta
  sd,fsd=student.detail(d)
  defect=.5*(feature_loss(fsd,fd,receipt['scales']['feature_energy'])+output_loss(sd,td,receipt['scales']['map_scale']))
  delta=response_loss(normal_ref,sd,tn,td,mask,receipt['scales']['map_scale'])
  gbd=gradient(defect,retain=True);grd=gradient(delta)
  gb=gbn+gbd;gr=grn+grd
  rows.append(dict(batch_index=j,batch=32,base_norm=norm(gb),response_norm=norm(gr),
    response_to_base_norm_ratio=norm(gr)/max(norm(gb),1e-20),base_response_cosine=cosine(gb,gr),
    clean_base_clean_response_cosine=cosine(gbn,grn),base_detached_response_cosine=cosine(gb,grd),
    response_branch_cancellation_ratio=norm(gr)/max(norm(grn)+norm(grd),1e-20)))
  del x,d,mask,sd,fsd,fd,tn,td,normal_ref,sd_probe,defect,delta,gbn,gbd,grn,grd,gb,gr
  gc.collect();old.shared_sleep(torch,start)
  progress(dest,'gradient_probe',batch_index=j,result=rows[-1])
 old.save(dest/'gradient_probe.json',dict(completed_utc=old.now(),rows=rows,test_used=False,weights_updated=False,
    note='Three normal TRAIN batches with synthetic pairs from v1 response checkpoint. Gradient evidence is local, not a causal generalization proof.'))

def preflight(category):
 dest,parent,source,base,config,dm,receipt,completed=setup(category,cuda=True)
 split=json.loads((parent/'split_manifest.json').read_text())
 b=next(iter(legacy.normal_loader(dm,split['fit'])));legacy.normal_batch(b)
 original,teacher,student=models(source,base,config,parent)
 initial={k:v.clone() for k,v in student.state_dict().items()};frozen=frozen_state(student)
 teacher=teacher.cuda().eval();student=student.cuda().eval();x=b['image'].cuda()
 d,mask=augment(x,parent_config.PROTOCOL['augmentation_seed']+100000)
 rows=[]
 for method,flags in METHODS.items():
  student.load_state_dict(initial,strict=True)
  opt=torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],lr=PROTOCOL['learning_rate'],weight_decay=PROTOCOL['weight_decay'])
  torch.cuda.reset_peak_memory_stats();logs=[];times=[]
  for _ in range(2):
   start=time.monotonic()
   logs.append(paired_step(student,teacher,x,d,mask,opt,receipt['scales'],flags,PROTOCOL['peak_weight']))
   torch.cuda.synchronize();times.append(time.monotonic()-start);old.shared_sleep(torch,start)
  assert_frozen(student,frozen)
  if not any(not torch.equal(v.cpu(),initial[k]) for k,v in student.state_dict().items() if k not in frozen):raise RuntimeError('No backbone update')
  rows.append(dict(method=method,batch=32,logs=logs,compute_seconds=times,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),frozen_state_preserved=True))
  progress(dest,'preflight',method=method,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
  del opt;gc.collect();torch.cuda.empty_cache()
 old.save(OUT/'gpu_preflight.json',dict(state='passed',completed_utc=old.now(),batch=32,rows=rows,test_used=False,weights_discarded=True))

def train(category,method):
 flags=METHODS[method]
 dest,parent,source,base,config,dm,receipt,completed=setup(category,cuda=True)
 folder=dest/method;folder.mkdir(parents=True,exist_ok=True)
 if (folder/'complete.json').exists():return
 split=json.loads((parent/'split_manifest.json').read_text())
 original,teacher,student=models(source,base,config,parent)
 frozen=frozen_state(student)
 teacher=teacher.cuda().eval();student=student.cuda().eval()
 opt=torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],lr=PROTOCOL['learning_rate'],betas=tuple(PROTOCOL['betas']),weight_decay=PROTOCOL['weight_decay'])
 sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=PROTOCOL['epochs'],eta_min=PROTOCOL['minimum_lr'])
 first=0
 if (folder/'last.pt').exists():
  ck=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
  if ck['source_sha256']!=completed['checkpoint_sha256'] or ck['method']!=method:raise RuntimeError('Resume provenance mismatch')
  student.load_state_dict(ck['model'],strict=True);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);first=ck['epoch'];del ck
 for epoch in range(first,PROTOCOL['epochs']):
  start_epoch=time.monotonic();logs=[];paths=[]
  for j,b in enumerate(legacy.normal_loader(dm,split['fit'],100+epoch)):
   start=time.monotonic();legacy.normal_batch(b);x=b['image'].cuda()
   d,mask=augment(x,parent_config.PROTOCOL['augmentation_seed']+(100+epoch)*1000+j)
   row=paired_step(student,teacher,x,d,mask,opt,receipt['scales'],flags,PROTOCOL['peak_weight'],PROTOCOL['gradient_clip_norm'])
   logs.append(row);paths.extend(str(p) for p in b['image_path']);del x,d,mask
   old.shared_sleep(torch,start)
   progress(folder,'training',method=method,epoch=epoch+1,total_epochs=PROTOCOL['epochs'],step=j+1,steps_per_epoch=6,
      optimizer_updates=epoch*6+j+1,objective=row['objective'],normal_output=row['normal_output'],peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
  if len(logs)!=6 or set(paths)!=set(split['fit']):raise RuntimeError('Epoch coverage mismatch')
  sched.step()
  old.atomic_torch(torch,folder/'last.pt',dict(model=student.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),epoch=epoch+1,method=method,source_sha256=completed['checkpoint_sha256']))
  old.save(folder/'epochs'/f'{epoch+1:03d}.json',dict(epoch=epoch+1,completed_utc=old.now(),seconds=time.monotonic()-start_epoch,
     mean={k:statistics.mean(v[k] for v in logs) for k in logs[0]},next_lr=opt.param_groups[0]['lr']))
 assert_frozen(student,frozen)
 old.atomic_torch(torch,folder/'model.pt',{k:v.detach().cpu() for k,v in student.state_dict().items()})
 old.save(folder/'complete.json',dict(completed_utc=old.now(),method=method,epochs=PROTOCOL['epochs'],updates=PROTOCOL['epochs']*6,
    source_prior_epochs=100,batch=32,checkpoint_sha256=old.digest(folder/'model.pt'),source_sha256=completed['checkpoint_sha256'],
    teacher_sha256=receipt['teacher_sha256'],head_sha256=receipt['head_sha256'],frozen_head_bn_preserved=True,
    parameters=sum(p.numel() for p in student.parameters()),peak_training_allocated_bytes=torch.cuda.max_memory_allocated(),test_used=False))
 progress(folder,'training_complete',method=method,epochs=PROTOCOL['epochs'])

def load_model(name,category,dest,parent,source,base,config):
 if name in BASELINES:return legacy.inference_model(category,BASELINES[name],source,base,config,parent)
 original,teacher,student=models(source,base,config,parent)
 p=dest/name/'model.pt';r=json.loads((dest/name/'complete.json').read_text())
 if old.digest(p)!=r['checkpoint_sha256']:raise RuntimeError('Frozen checkpoint changed')
 student.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True)
 return student.eval().requires_grad_(False)

def infer(category):
 for cat in CATEGORIES:
  for method in METHODS:
   if not (OUT/'mvtec'/cat/method/'complete.json').exists():raise RuntimeError('Complete all fixed fits before any new test inference')
 dest,parent,source,base,config,dm,receipt,completed=setup(category,cuda=True)
 split=json.loads((parent/'split_manifest.json').read_text())
 meta=torch.load(old.OUT/'mvtec'/category/'predictions/metadata.pt',map_location='cpu',weights_only=False)
 for name in METHODS:
  folder=dest/'predictions'/name
  if (folder/'complete.json').exists():continue
  model=load_model(name,category,dest,parent,source,base,config).cuda().eval()
  for phase,loader in [('normal_threshold',legacy.normal_loader(dm,split['threshold'])),('test',dm.test_dataloader())]:
   maps=[];scores=[];paths=[];sizes=[]
   with torch.inference_mode():
    for b in loader:
     start=time.monotonic()
     if phase=='normal_threshold':legacy.normal_batch(b)
     x=b['image'].cuda();amap,score=model(x)
     if not torch.isfinite(amap).all():raise RuntimeError('Nonfinite prediction')
     maps.append(amap.cpu());scores.append(score.cpu().flatten());paths.extend(str(p) for p in b['image_path']);sizes.append(len(x))
     del x,amap,score;old.shared_sleep(torch,start)
     progress(dest,'infer',method=name,phase=phase,images=len(paths))
   expected=split['threshold'] if phase=='normal_threshold' else meta['paths']
   if paths!=expected:raise RuntimeError('Prediction alignment mismatch')
   old.atomic_torch(torch,folder/f'{phase}.pt',dict(maps=torch.cat(maps),scores=torch.cat(scores),paths=paths,batch_sizes=sizes))
  old.save(folder/'complete.json',dict(completed_utc=old.now(),method=name,batch=32))
  del model;gc.collect();torch.cuda.empty_cache()
 old.save(dest/'inference_complete.json',dict(completed_utc=old.now(),batch=32))

def metrics(category):
 from sklearn.metrics import roc_auc_score,average_precision_score
 dest,parent,source,base,config,dm,receipt,completed=setup(category)
 meta=torch.load(old.OUT/'mvtec'/category/'predictions/metadata.pt',map_location='cpu',weights_only=False)
 for name in ALL_MODELS:
  path=dest/'metrics'/f'{name}.json'
  if path.exists():continue
  if name in BASELINES:
   result=json.loads((parent/'metrics'/f'{BASELINES[name]}.json').read_text())
   result['reused_parent_metric_sha256']=old.digest(parent/'metrics'/f'{BASELINES[name]}.json')
  else:
   folder=dest/'predictions'/name
   t=torch.load(folder/'test.pt',map_location='cpu',weights_only=False);n=torch.load(folder/'normal_threshold.pt',map_location='cpu',weights_only=False)
   result=evaluate(t['maps'].numpy(),meta['masks'].numpy(),meta['labels'].numpy(),n['maps'].numpy())
   result['metrics_percent']['I-AUROC']=100*roc_auc_score(meta['labels'].numpy(),t['scores'].numpy())
   result['metrics_percent']['AP-det']=100*average_precision_score(meta['labels'].numpy(),t['scores'].numpy());del t,n;gc.collect()
  result.update(model=name,category=category,completed_utc=old.now())
  old.save(path,result)
  progress(dest,'metrics',model=name,AP_loc=result['metrics_percent']['AP-loc'],I_AUROC=result['metrics_percent']['I-AUROC'],FPR95_percent=100*result['primary']['background_pixel_FPR'])
 old.save(dest/'accuracy_complete.json',dict(completed_utc=old.now(),batch=32));summarize()

def profile(category):
 dest,parent,source,base,config,dm,receipt,completed=setup(category,cuda=True)
 split=json.loads((parent/'split_manifest.json').read_text())
 b=next(iter(legacy.normal_loader(dm,split['fit'])));legacy.normal_batch(b);images=b['image'];blocks=[]
 for i,name in enumerate(ALL_MODELS+ALL_MODELS[::-1]):
  path=dest/'profiles'/f'{i:02d}_{name}.json'
  if path.exists():blocks.append(json.loads(path.read_text()));continue
  gc.collect();torch.cuda.empty_cache();before=old.gpu_processes()
  model=load_model(name,category,dest,parent,source,base,config).cuda().eval();x=images.cuda();observations=[]
  with torch.inference_mode():
   macs=old.conv_linear_macs(model,x)['total']//32
   for _ in range(PROTOCOL['profile_warmup']):
    start=time.monotonic();v=model(x);del v;old.shared_sleep(torch,start)
   torch.cuda.reset_peak_memory_stats();times=[]
   for _ in range(PROTOCOL['profile_iterations']):
    start=time.monotonic();a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
    a.record();v=model(x);b.record();torch.cuda.synchronize();times.append(a.elapsed_time(b));del v
    observations.append(old.gpu_processes());old.shared_sleep(torch,start)
  row=dict(model=name,block=i,batch=32,parameters=sum(p.numel() for p in model.parameters()),MACs_per_image=macs,
   batch_ms=times,median_batch_ms=statistics.median(times),throughput_images_per_s=32000/statistics.median(times),
   peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
   other_processes_before=before,other_processes_during=observations,contended=bool(before or any(observations)),completed_utc=old.now())
  old.save(path,row);blocks.append(row);progress(dest,'profile',model=name,block=i,median_batch_ms=row['median_batch_ms'])
  del model,x;gc.collect();torch.cuda.empty_cache()
 old.save(dest/'profile_complete.json',dict(completed_utc=old.now(),batch=32,blocks=blocks,scope=PROTOCOL['profile_scope']));summarize()

def summarize():
 completed=[c for c in CATEGORIES if (OUT/'mvtec'/c/'accuracy_complete.json').exists()]
 results={}
 for name in ALL_MODELS:
  rows=[]
  for cat in completed:
   r=json.loads((OUT/'mvtec'/cat/'metrics'/f'{name}.json').read_text());p=r['primary'];small=p['component_metrics']['small_region_hit_rate']
   rows.append(dict(category=cat,AP_loc=r['metrics_percent']['AP-loc'],I_AUROC=r['metrics_percent']['I-AUROC'],FPR95_percent=100*p['background_pixel_FPR'],
      normal_image_pixel_FPR95_percent=100*p['normal_image_pixel_FPR'],small_region_hit_percent=100*small if small is not None else None))
  results[name]=dict(rows=rows,macro_mean={k:statistics.mean(r[k] for r in rows if r[k] is not None)
    for k in ['AP_loc','I_AUROC','FPR95_percent','normal_image_pixel_FPR95_percent','small_region_hit_percent']} if rows else {})
 efficiency={};p=OUT/'mvtec'/PROTOCOL['profile_category']/'profile_complete.json'
 if p.exists():
  blocks=json.loads(p.read_text())['blocks']
  for name in ALL_MODELS:
   rows=[r for r in blocks if r['model']==name]
   efficiency[name]={k:statistics.median(r[k] for r in rows) for k in ['parameters','MACs_per_image','median_batch_ms','peak_allocated_bytes']}
   efficiency[name]['contended']=any(r['contended'] for r in rows)
 old.save(OUT/'results_summary.json',dict(updated_utc=old.now(),completed_categories=completed,results=results,efficiency=efficiency,
   note='Exploratory matched40epoch continuation from v1 response. All5 categories and all controls reported, no test selection.'))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['gradient_probe','preflight','infer','metrics','profile','summarize']+['train_'+m for m in METHODS]);p.add_argument('--dataset',default='mvtec');p.add_argument('--category',default='carpet');a=p.parse_args()
 if a.dataset!='mvtec':raise ValueError('Only registered MVTec texture pilot')
 if a.stage.startswith('train_'):train(a.category,a.stage[6:])
 elif a.stage=='summarize':summarize()
 else:globals()[a.stage](a.category)
