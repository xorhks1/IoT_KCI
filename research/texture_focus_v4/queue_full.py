"""CPU accuracy first; scheduled shared-GPU profiling without disturbing others."""
import argparse,fcntl,importlib.util,json,os,signal,subprocess,sys,time
from pathlib import Path
from core import ROOT,HERE,OUT,CATEGORIES,BUDGETS,PROTOCOL,register,old

spec=importlib.util.spec_from_file_location('validated_scheduler_handoff',ROOT/'research/channel_pruning_full_v1/queue_full.py')
scheduler=importlib.util.module_from_spec(spec);spec.loader.exec_module(scheduler)
scheduler.OUT=OUT/'gpu_profile_queue';scheduler.HERE=HERE


def policy():
    p=PROTOCOL['gpu_policy']
    return dict(gpu_index=p['gpu_index'],allocator_limit_gib=p['allocator_limit_gib'],
        process_limit_mib=p['process_limit_mib'],minimum_free_mib_to_start=p['minimum_free_mib_to_start'],
        training_duty_cycle=p['duty_cycle'],calibration_batch=32,evaluation_batch=32,profile_batches=[32],cpu_threads=2)


scheduler.policy=policy
scheduler.completed_count=lambda:len(list((OUT/'mvtec').glob('*/profile_complete.json')))


def status(state,**kwargs):
    old.save(OUT/'queue_status.json',dict(state=state,pid=os.getpid(),updated_utc=old.now(),
        accuracy_completed=len(list((OUT/'mvtec').glob('*/accuracy_complete.json'))),
        profiles_completed=len(list((OUT/'mvtec').glob('*/profile_complete.json'))),
        total_categories=5,budgets=BUDGETS,batch=32,**kwargs))


def cpu_run(stage,category):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='2',PYTHONUNBUFFERED='1',MPLBACKEND='Agg')
    path=OUT/'logs'/f'{category}_{stage}.log';path.parent.mkdir(exist_ok=True)
    command=[sys.executable,str(HERE/'benchmark.py'),stage,'--dataset','mvtec','--category',category]
    with path.open('a') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL,start_new_session=True)
        status(stage,category=category,worker_pid=child.pid,gpu_used=False,log=str(path))
        try:code=child.wait()
        finally:scheduler.stop_worker(child)
    if code:raise RuntimeError(f'{category}/{stage} failed: {path}; batch and protocol will not be changed automatically')


def wait_previous_lease():
    previous=ROOT/'reports/channel_pruning_full_v1'
    while True:
        p=previous/'queue_status.json';lease=previous/'legacy_lease.json'
        state=json.loads(p.read_text()) if p.exists() else {}
        released=json.loads(lease.read_text()).get('released',False) if lease.exists() else True
        if state.get('state') in ['complete','held','paused'] and released:return
        if not p.exists() and not lease.exists():return
        status('waiting_for_existing_gpu_lease',gpu_used=False,previous_state=state.get('state'),
               note='Focused accuracy is complete; independent GPU profiles wait for the existing queue handoff')
        time.sleep(20)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    register();(OUT/'queue.pid').write_text(str(os.getpid()));os.nice(10)
    def interrupted(signum,frame):raise KeyboardInterrupt('Texture comparison interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    lease=None;global_lock=None
    try:
        for category in CATEGORIES:
            dest=OUT/'mvtec'/category
            if not (dest/'preparation_complete.json').exists():cpu_run('prepare',category)
            if not all((dest/f'c{b}/calibration_complete.json').exists() for b in BUDGETS):cpu_run('calibrate',category)
            if not (dest/'inference_complete.json').exists():cpu_run('infer',category)
            if not (dest/'accuracy_complete.json').exists():cpu_run('metrics',category)
        status('accuracy_complete',gpu_used=False)
        wait_previous_lease()
        scheduler.OUT.mkdir(parents=True,exist_ok=True)
        lease=scheduler.borrow_legacy()
        scheduler.wait_drain(lease)
        if lease is None:
            global_lock=(ROOT/'reports/queue.lock').open('a')
            while True:
                try:fcntl.flock(global_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:
                    status('waiting_for_global_gpu_queue',gpu_used=False);time.sleep(20)
        for category in CATEGORIES:
            if (OUT/'mvtec'/category/'profile_complete.json').exists():continue
            status('profiling_gpu',category=category,gpu_used=True,resource_policy=policy())
            scheduler.run('profile','mvtec',category,cuda=True)
        status('complete',gpu_used=False,note='5 textures x2 budgets; complete accuracy matrix and independent shared-GPU profiles. Single-seed exploratory evidence.')
    except KeyboardInterrupt:
        status('interrupted',gpu_used=False);return 130
    except Exception as e:
        status('held',reason=str(e),gpu_used=False);return 1
    finally:
        if lease:scheduler.release_legacy(lease,'Focused texture comparison exited; restore the exact previous IoT scheduler')
        if global_lock:global_lock.close()
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--guard',action='store_true');args=parser.parse_args()
    if args.guard:scheduler.guard()
    else:sys.exit(main())
