"""Resource-bounded sequential queue, retaining batch32 throughout."""
import fcntl,importlib.util,json,os,signal,sys,time
from protocol_v2 import ROOT,HERE,OUT,CATEGORIES,METHODS,PROTOCOL,register,old
spec=importlib.util.spec_from_file_location('bounded_scheduler_stable75',ROOT/'research/channel_pruning_full_v1/queue_full.py')
scheduler=importlib.util.module_from_spec(spec);spec.loader.exec_module(scheduler)
scheduler.OUT=OUT/'worker_queue';scheduler.HERE=HERE
def policy():return dict(PROTOCOL['gpu_policy'],calibration_batch=32,evaluation_batch=32,profile_batches=[32],cpu_threads=2)
scheduler.policy=policy
scheduler.completed_count=lambda:len(list((OUT/'mvtec').glob('*/accuracy_complete.json')))
def status(state,**kwargs):
 old.save(OUT/'queue_status.json',dict(state=state,pid=os.getpid(),updated_utc=old.now(),batch=32,
   trained_models=len(list((OUT/'mvtec').glob('*/*/complete.json'))),total_training_models=len(METHODS)*len(CATEGORIES),
   accuracy_completed=len(list((OUT/'mvtec').glob('*/accuracy_complete.json'))),resource_policy=policy(),**kwargs))
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 own=(OUT/'controller.lock').open('a');fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
 (OUT/'queue.pid').write_text(str(os.getpid()));os.nice(10)
 def interrupted(sig,frame):raise KeyboardInterrupt('Owned stable75 queue interrupted')
 signal.signal(signal.SIGTERM,interrupted)
 lock=(ROOT/'reports/queue.lock').open('a')
 try:
  while True:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
   except BlockingIOError:status('waiting_for_global_queue_lock',gpu_used=False);time.sleep(20)
  tests=json.loads((OUT/'cpu_tests.json').read_text())
  if not tests['passed']:raise RuntimeError('CPU correctness tests required')
  for name,h in tests['source_sha256'].items():
   if old.digest(HERE/name)!=h:raise RuntimeError('CPU test source hash changed')
  for cat in ['carpet','wood']:
   if not (OUT/'mvtec'/cat/'gradient_probe.json').exists():
    status('gradient_probe',category=cat,gpu_used=True);scheduler.run('gradient_probe','mvtec',cat,cuda=True)
  if not (OUT/'gpu_preflight.json').exists():
   status('preflight',category='carpet',gpu_used=True);scheduler.run('preflight','mvtec','carpet',cuda=True)
  if json.loads((OUT/'gpu_preflight.json').read_text())['state']!='passed':raise RuntimeError('Batch32 preflight failed')
  register()
  for cat in CATEGORIES:
   for method in METHODS:
    if (OUT/'mvtec'/cat/method/'complete.json').exists():continue
    status('training',category=cat,method=method,gpu_used=True)
    scheduler.run('train_'+method,'mvtec',cat,cuda=True)
  for cat in CATEGORIES:
   for stage,marker,cuda in [('infer','inference_complete.json',True),('metrics','accuracy_complete.json',False)]:
    if (OUT/'mvtec'/cat/marker).exists():continue
    status(stage,category=cat,gpu_used=cuda);scheduler.run(stage,'mvtec',cat,cuda=cuda)
  cat=PROTOCOL['profile_category']
  if not (OUT/'mvtec'/cat/'profile_complete.json').exists():
   status('profile',category=cat,gpu_used=True);scheduler.run('profile','mvtec',cat,cuda=True)
  status('complete',gpu_used=False)
 except KeyboardInterrupt:status('interrupted',gpu_used=False);return 130
 except Exception as e:status('held',reason=str(e),gpu_used=False);return 1
 finally:lock.close()
 return 0
if __name__=='__main__':sys.exit(main())
