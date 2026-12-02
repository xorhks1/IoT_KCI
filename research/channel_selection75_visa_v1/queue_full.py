"""Start only AFTER successful MVTec completion; same shared GPU policy."""
import fcntl
import importlib.util
import json
import os
import signal
import sys
import time
from visa_config import *

spec=importlib.util.spec_from_file_location('shared_scheduler_selection75_visa',ROOT/'research/channel_pruning_full_v1/queue_full.py')
scheduler=importlib.util.module_from_spec(spec);spec.loader.exec_module(scheduler)
scheduler.OUT=OUT/'worker_queue';scheduler.HERE=HERE


def policy():
    return dict(PROTOCOL['gpu_policy'],calibration_batch=32,evaluation_batch=32,profile_batches=[32],cpu_threads=2)
scheduler.policy=policy
scheduler.completed_count=lambda:len(list((OUT/'visa').glob('*/accuracy_complete.json')))


def status(state,**kwargs):
    old.save(OUT/'queue_status.json',dict(state=state,pid=os.getpid(),updated_utc=old.now(),dataset='visa',batch=32,
        trained_models=len(list((OUT/'visa').glob('*/*/complete.json'))),total_training_models=48,
        accuracy_completed=len(list((OUT/'visa').glob('*/accuracy_complete.json'))),
        resource_policy=policy(),predecessor=str(MVT_OUT),**kwargs))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    own=(OUT/'controller.lock').open('a');fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (OUT/'queue.pid').write_text(str(os.getpid()));os.nice(10)
    def interrupted(sig,frame):raise KeyboardInterrupt('Owned VisA queue interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    lock=None
    try:
        audit=json.loads((OUT/'cpu_tests.json').read_text())
        if not audit['passed'] or len(audit['categories'])!=12:raise RuntimeError('VisA CPU validation required')
        register()
        while True:
            ready,reason=predecessor_ready()
            if ready:break
            status('waiting_for_mvtec_completion',gpu_used=False,reason=reason)
            time.sleep(20)
        lock=(ROOT/'reports/queue.lock').open('a')
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:status('waiting_for_global_queue_lock',gpu_used=False);time.sleep(20)
        if not predecessor_ready()[0]:raise RuntimeError('MVTec completion changed before GPU acquisition')
        old.save(OUT/'predecessor_verified.json',dict(verified_utc=old.now(),
            status_sha256=old.digest(MVT_OUT/'queue_status.json'),summary_sha256=old.digest(MVT_OUT/'results_summary.json'),
            protocol_sha256=old.digest(MVT_OUT/'experiment.json')))
        probe=PROTOCOL['profile_category']
        if not (OUT/'visa'/probe/'scales.json').exists():
            status('normal_scale_calibration',category=probe,gpu_used=True)
            scheduler.run('calibrate','visa',probe,cuda=True)
        if not (OUT/'gpu_preflight.json').exists():
            status('preflight',category=probe,gpu_used=True)
            scheduler.run('preflight','visa',probe,cuda=True)
        if json.loads((OUT/'gpu_preflight.json').read_text())['state']!='passed':raise RuntimeError('Full batch32 preflight failed')
        for category in CATEGORIES:
            dest=OUT/'visa'/category
            if not (dest/'scales.json').exists():
                status('normal_scale_calibration',category=category,gpu_used=True)
                scheduler.run('calibrate','visa',category,cuda=True)
            if not (dest/'prepared.json').exists():
                status('channel_scoring',category=category,gpu_used=True)
                scheduler.run('prepare','visa',category,cuda=True)
            for method in METHODS:
                if (dest/method/'complete.json').exists():continue
                status('training',category=category,method=method,gpu_used=True)
                scheduler.run('train_'+method,'visa',category,cuda=True)
        for category in CATEGORIES:
            dest=OUT/'visa'/category
            for stage,marker,cuda in [('infer','inference_complete.json',True),('metrics','accuracy_complete.json',False)]:
                if (dest/marker).exists():continue
                status(stage,category=category,gpu_used=cuda)
                scheduler.run(stage,'visa',category,cuda=cuda)
        if not (OUT/'visa'/probe/'profile_complete.json').exists():
            status('profile',category=probe,gpu_used=True)
            scheduler.run('profile','visa',probe,cuda=True)
        status('complete',gpu_used=False)
    except KeyboardInterrupt:status('interrupted',gpu_used=False);return 130
    except Exception as error:status('held',reason=str(error),gpu_used=False);return 1
    finally:
        if lock:lock.close()
    return 0


if __name__=='__main__':sys.exit(main())
