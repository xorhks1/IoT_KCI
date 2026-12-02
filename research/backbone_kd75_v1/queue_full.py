"""Sequential shared-GPU experiment queue; never signals another research job."""
import fcntl
import importlib.util
import json
import os
import signal
import sys
import time
from experiment_config import ROOT,HERE,OUT,CATEGORIES,METHODS,PROTOCOL,register,old

spec=importlib.util.spec_from_file_location('bounded_scheduler_bkd75',ROOT/'research/channel_pruning_full_v1/queue_full.py')
scheduler=importlib.util.module_from_spec(spec);spec.loader.exec_module(scheduler)
scheduler.OUT=OUT/'worker_queue';scheduler.HERE=HERE

def policy():
    return dict(PROTOCOL['gpu_policy'],calibration_batch=32,evaluation_batch=32,profile_batches=[32],cpu_threads=2)
scheduler.policy=policy
scheduler.completed_count=lambda:len(list((OUT/'mvtec').glob('*/accuracy_complete.json')))

def status(state,**kwargs):
    old.save(OUT/'queue_status.json',dict(state=state,pid=os.getpid(),updated_utc=old.now(),batch=32,
        trained_models=len(list((OUT/'mvtec').glob('*/*/complete.json'))),total_training_models=10,
        accuracy_completed=len(list((OUT/'mvtec').glob('*/accuracy_complete.json'))),
        resource_policy=policy(),**kwargs))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    own=(OUT/'controller.lock').open('a');fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (OUT/'queue.pid').write_text(str(os.getpid()));os.nice(10)
    def interrupted(sig,frame):raise KeyboardInterrupt('Owned backbone queue interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    lock=(ROOT/'reports/queue.lock').open('a')
    try:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:status('waiting_for_global_queue_lock',gpu_used=False);time.sleep(20)
        if not (OUT/'cpu_tests.json').exists():raise RuntimeError('CPU implementation tests required')
        if not json.loads((OUT/'cpu_tests.json').read_text())['passed']:raise RuntimeError('CPU tests failed')
        if not (OUT/'gpu_preflight.json').exists():
            status('preflight',category='carpet',gpu_used=True)
            scheduler.run('preflight','mvtec','carpet',cuda=True)
        if json.loads((OUT/'gpu_preflight.json').read_text())['state']!='passed':raise RuntimeError('Batch32 preflight failed')
        register()
        for category in CATEGORIES:
            dest=OUT/'mvtec'/category
            if not (dest/'prepared.json').exists():
                status('prepare',category=category,gpu_used=True)
                scheduler.run('prepare','mvtec',category,cuda=True)
            for method in METHODS:
                if (dest/method/'complete.json').exists():continue
                status('training',category=category,method=method,gpu_used=True)
                scheduler.run('train_'+method,'mvtec',category,cuda=True)
        for category in CATEGORIES:
            dest=OUT/'mvtec'/category
            for stage,marker,cuda in [('infer','inference_complete.json',True),('metrics','accuracy_complete.json',False)]:
                if (dest/marker).exists():continue
                status(stage,category=category,gpu_used=cuda)
                scheduler.run(stage,'mvtec',category,cuda=cuda)
        category=PROTOCOL['profile_category']
        if not (OUT/'mvtec'/category/'profile_complete.json').exists():
            status('profile',category=category,gpu_used=True)
            scheduler.run('profile','mvtec',category,cuda=True)
        status('complete',gpu_used=False)
    except KeyboardInterrupt:status('interrupted',gpu_used=False);return 130
    except Exception as error:status('held',reason=str(error),gpu_used=False);return 1
    finally:lock.close()
    return 0

if __name__=='__main__':sys.exit(main())
