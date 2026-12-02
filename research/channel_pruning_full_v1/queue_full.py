"""Bounded full comparison, with reversible scheduling handoff.

Only the existing IoT queue *scheduler* is suspended. Its active worker is
allowed to finish normally. The scheduler retains queue.lock, preventing
other IoT queues from starting while this controller borrows its lease.
No new CUDA process starts until that worker has exited successfully.
A separate guard resumes that exact scheduler if this controller dies.
Other researchers' processes are never signalled.
"""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path((__import__('os').environ['IOT_KCI_ROOT'] + ''))
HERE=Path(__file__).resolve().parent
OUT=ROOT/'reports/channel_pruning_full_v1'
sys.path.insert(0,str(ROOT/'scripts'))
from queue_reproduction import MVT,VISA


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def process(pid):
    p=Path(f'/proc/{pid}')
    try:
        parts=(p/'stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,state=parts[0],start_ticks=parts[19],
                    argv=(p/'cmdline').read_bytes().decode().strip('\x00').split('\x00'))
    except FileNotFoundError:return None


def same(identity):
    p=process(identity['pid'])
    return p if p and p['start_ticks']==identity['start_ticks'] else None


def status(state,**data):
    save(OUT/'queue_status.json',dict(state=state,pid=os.getpid(),updated_utc=now(),**data))


def policy():
    value=json.loads((ROOT/'reports/resource_policy.json').read_text())
    result={k:value[k] for k in ['gpu_index','allocator_limit_gib','process_limit_mib',
                                'minimum_free_mib_to_start','training_duty_cycle']}
    result.update(calibration_batch=32,evaluation_batch=32,profile_batches=[32,1],cpu_threads=2,
                  note='No SGD retraining; no batch reduction; batch1 only for additional latency measurement')
    return result


def release_legacy(lease,reason):
    ident=lease.get('scheduler')
    p=same(ident) if ident else None
    if p and p['state'] in ('T','t'):
        expected=str(ROOT/'scripts/queue_head_followup.py')
        if expected not in p['argv']:raise RuntimeError('Refusing to resume an unexpected process')
        os.kill(p['pid'],signal.SIGCONT)
    lease.update(released=True,released_utc=now(),release_reason=reason)
    save(OUT/'legacy_lease.json',lease)


def guard():
    while True:
        path=OUT/'legacy_lease.json'
        if not path.exists():time.sleep(2);continue
        lease=json.loads(path.read_text())
        if lease.get('released'):return
        p=same(lease['controller'])
        if not p or p['state']=='Z':
            release_legacy(lease,'Controller exited; automatic scheduler restoration')
            save(OUT/'guard_restoration.json',dict(time_utc=now(),scheduler=lease.get('scheduler')))
            return
        time.sleep(5)


def borrow_legacy():
    pid_file=ROOT/'reports/head_followup/queue.pid'
    if not pid_file.exists():return None
    ident=process(int(pid_file.read_text().strip()))
    if not ident or ident['state']=='Z':return None
    if str(ROOT/'scripts/queue_head_followup.py') not in ident['argv']:
        raise RuntimeError('Legacy queue PID identity mismatch')
    if ident['state'] in ('T','t'):
        raise RuntimeError('Legacy scheduler was already suspended; refusing to take ownership')
    lease=dict(controller=process(os.getpid()),scheduler=ident,created_utc=now(),released=False,
               note='Only scheduler paused; existing worker completes unchanged; holds global queue.lock')
    save(OUT/'legacy_lease.json',lease)
    guard_log=(OUT/'guard.log').open('a')
    guardian=subprocess.Popen([sys.executable,str(HERE/'queue_full.py'),'--guard'],
                             stdout=guard_log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                             start_new_session=True)
    guard_log.close();lease['guard_pid']=guardian.pid
    try:
        os.kill(ident['pid'],signal.SIGSTOP)
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            state=same(ident)
            if state and state['state'] in ('T','t'):break
            time.sleep(.1)
        else:raise RuntimeError('Could not suspend scheduler safely')
        children_path=Path(f'/proc/{ident["pid"]}/task/{ident["pid"]}/children')
        children=[]
        for value in children_path.read_text().split():
            child=process(int(value))
            if not child or child['state']=='Z':continue
            allowed=[str(ROOT/'scripts/run_head_ablation.py'),str(ROOT/'scripts/profile_head_ablation.py')]
            if not any(p in child['argv'] for p in allowed):
                raise RuntimeError(f'Unexpected legacy child {child["pid"]}; cannot borrow lease')
            argv=child['argv']
            def arg(name):return argv[argv.index(name)+1]
            dataset,category,variant=arg('--dataset'),arg('--category'),arg('--variant')
            if str(ROOT/'scripts/run_head_ablation.py') in argv:
                receipt=ROOT/'runs'/f'{variant}_seed42'/dataset/category/'complete.json'
            else:receipt=ROOT/'reports/head_followup'/variant/f'profile_{dataset}_{category}.json'
            child['completion_receipt']=str(receipt);children.append(child)
        lease['workers_to_drain']=children
        save(OUT/'legacy_lease.json',lease)
        return lease
    except BaseException:
        release_legacy(lease,'Handoff setup failed')
        raise


def wait_drain(lease):
    if lease is None:return
    while True:
        scheduler=same(lease['scheduler'])
        if not scheduler or scheduler['state'] not in ('T','t'):
            raise RuntimeError('Borrowed global lease no longer protected by suspended scheduler')
        alive=[]
        for worker in lease['workers_to_drain']:
            p=same(worker)
            if p and p['state']!='Z':alive.append(p['pid'])
            elif not Path(worker['completion_receipt']).exists():
                raise RuntimeError('Previous worker did not complete successfully; restore original queue')
        if not alive:return
        status('waiting_for_existing_job_to_finish',old_worker_pids=alive,
               note='No GPU used by this queue; original batch32 training continues')
        time.sleep(20)


def gpu_rows():
    rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory',
                                 '--format=csv,noheader,nounits'],text=True).splitlines()
    result={}
    for row in rows:
        fields=[x.strip() for x in row.split(',')]
        if len(fields)==2 and fields[0].isdigit() and fields[1].isdigit():result[int(fields[0])]=int(fields[1])
    return result


def wait_gpu_capacity():
    while True:
        own_iot=[]
        for pid in gpu_rows():
            p=process(pid)
            if p and any(str(ROOT) in a for a in p['argv']):own_iot.append(pid)
        free=int(subprocess.check_output(['nvidia-smi','-i','2','--query-gpu=memory.free',
                                         '--format=csv,noheader,nounits'],text=True).strip())
        if not own_iot and free>=policy()['minimum_free_mib_to_start']:return
        status('waiting_for_shared_gpu',free_mib=free,other_iot_gpu_pids=own_iot)
        time.sleep(20)


def stop_worker(proc):
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL);proc.wait()


def run(stage,dataset,category,cuda=False):
    if cuda:wait_gpu_capacity()
    env=os.environ.copy()
    uuid=subprocess.check_output(['nvidia-smi','-i','2','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    env.update(CUDA_VISIBLE_DEVICES=uuid if cuda else '',TORCH_HOME=str(ROOT/'cache/torch'),
               MPLBACKEND='Agg',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
               PYTHONUNBUFFERED='1')
    log=OUT/'logs'/f'{dataset}_{category}_{stage}.log';log.parent.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,str(HERE/'benchmark.py'),stage,'--dataset',dataset,'--category',category]
    with log.open('a') as stream:
        proc=subprocess.Popen(command,env=env,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL,start_new_session=True)
        peak=0
        try:
            while proc.poll() is None:
                used=gpu_rows().get(proc.pid,0) if cuda else 0;peak=max(peak,used)
                if used>policy()['process_limit_mib']:
                    raise RuntimeError(f'Worker memory exceeded cap: {used} MiB; batch will not be reduced')
                status(stage,dataset=dataset,category=category,child_pid=proc.pid,log=str(log),
                       gpu_used=cuda,measured_process_mib=used,peak_process_mib=peak,batch_size=32,
                       completed_categories=completed_count(),resource_policy=policy())
                try:proc.wait(timeout=5)
                except subprocess.TimeoutExpired:pass
        finally:stop_worker(proc)
    if proc.returncode:
        raise RuntimeError(f'{stage} failed for {dataset}/{category}, returncode={proc.returncode}; {log}')


def completed_count():return len(list(OUT.glob('*/*/complete.json')))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    own=(OUT/'controller.lock').open('a');fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (OUT/'queue.pid').write_text(str(os.getpid()))
    def stopped(signum,frame):raise KeyboardInterrupt('Comparison queue interrupted')
    signal.signal(signal.SIGTERM,stopped)
    lease=None;global_lock=None
    try:
        lease=borrow_legacy()
        jobs=[(d,c) for d,cats in [('mvtec',MVT),('visa',VISA)] for c in cats]
        # CPU calibration overlaps only the already-running legacy job.
        for dataset,category in jobs:
            if not (OUT/dataset/category/'calibration_complete.json').exists():run('calibrate',dataset,category)
        wait_drain(lease)
        if lease is None:
            global_lock=(ROOT/'reports/queue.lock').open('a')
            while True:
                try:fcntl.flock(global_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:
                    status('waiting_for_global_queue_lock');time.sleep(20)
        if not (OUT/'gpu_preflight.json').exists():run('preflight','mvtec','screw',cuda=True)
        if json.loads((OUT/'gpu_preflight.json').read_text()).get('state')!='passed':
            raise RuntimeError('Full batch32 GPU preflight did not pass')
        for dataset,category in jobs:
            dest=OUT/dataset/category
            if (dest/'complete.json').exists():continue
            if not (dest/'inference_complete.json').exists():run('infer',dataset,category,cuda=True)
            if not (dest/'profile_complete.json').exists():run('profile',dataset,category,cuda=True)
            if not (dest/'accuracy_complete.json').exists():run('metrics',dataset,category)
            if not (dest/'complete.json').exists():raise RuntimeError('Missing completed comparison receipt')
        run('summarize','mvtec','screw')
        status('complete',completed_categories=27,
               note='All 15 MVTec +12 VisA, five methods, one checkpoint/calibration seed; shared timing caveats apply')
        return 0
    except KeyboardInterrupt:
        status('paused',completed_categories=completed_count());return 130
    except Exception as error:
        status('held',reason=str(error),completed_categories=completed_count(),
               note='No automatic batch reduction or method retuning');return 1
    finally:
        if lease:release_legacy(lease,'Comparison queue exited; resume prior experiments')
        if global_lock:global_lock.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--guard',action='store_true')
    args=parser.parse_args()
    if args.guard:guard()
    else:sys.exit(main())
