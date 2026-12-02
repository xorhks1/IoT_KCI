"""Sequential GPU-2 reproduction with bounded, cooperative GPU sharing."""
import datetime
from collections import deque
import fcntl
import json
import os
import signal
import shutil
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path((__import__('os').environ['IOT_KCI_ROOT'] + ''))
GPU=2
MVT=('screw pill capsule carpet grid tile wood zipper cable toothbrush transistor metal_nut bottle hazelnut leather').split()
VISA=('candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum').split()


def status(**kw):
    kw['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    p=ROOT/'reports/queue_status.json'
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(kw,indent=2));tmp.replace(p)


def load_policy():
    return json.loads((ROOT/'reports/resource_policy.json').read_text())


def gpu_has_capacity():
    free_mib=int(subprocess.check_output(['nvidia-smi','-i',str(GPU),
        '--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    return free_mib >= load_policy()['minimum_free_mib_to_start'], {'free_mib':free_mib}


def own_process_memory_mib(pid):
    rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory',
        '--format=csv,noheader,nounits'],text=True).splitlines()
    for row in rows:
        parts=[v.strip() for v in row.split(',')]
        if len(parts)==2 and parts[0]==str(pid):
            return int(parts[1])
    return 0


def stop_own_group(proc):
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try: proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()


def main():
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Queue stopped by signal')
    signal.signal(signal.SIGTERM, interrupted)
    lock=(ROOT/'reports/queue.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env=os.environ.copy()
    uuid=subprocess.check_output(['nvidia-smi','-i',str(GPU),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    env.update(CUDA_VISIBLE_DEVICES=uuid,TORCH_HOME=str(ROOT/'cache/torch'),
               MPLBACKEND='Agg',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    # One complete seed first. Five-seed statistical reproduction is a separate next stage.
    jobs=deque([('mvtec',c,42) for c in MVT]+[('visa',c,42) for c in VISA]+[('ksdd2','ksdd2',456654)])
    oom_retries={}
    completed=[]
    audited=set()
    while True:
        preflight=ROOT/'reports/preflight.json'
        check=json.loads(preflight.read_text()) if preflight.exists() else {}
        if check.get('state')=='passed': break
        if check.get('state')=='failed':
            status(state='preflight_failed',details=check);return 5
        status(state='waiting_for_preflight',details=check)
        time.sleep(30)
    while jobs:
        dataset,category,seed=jobs.popleft()
        job=dict(dataset=dataset,category=category,seed=seed)
        dest=ROOT/'runs'/f'icpr2024_seed{seed}'/dataset/category
        if (dest/'complete.json').exists():
            completed.append(job);continue
        reason=load_policy().get('blocked_datasets',{}).get(dataset)
        if reason:
            status(state='blocked_by_user',job=job,reason=reason,completed=completed)
            return 7
        while True:
            receipt=ROOT/'reports'/f'data_{dataset}.json'
            record=json.loads(receipt.read_text()) if receipt.exists() else {}
            ready=record.get('ready')
            if not ready:
                if record.get('ready') is False and record.get('returncode') not in [None,0]:
                    status(state='dataset_failed',job=job,completed=completed);return 2
                status(state='waiting_for_dataset',job=job,completed=completed)
                time.sleep(30);continue
            if dataset not in audited:
                audit_log=ROOT/'logs'/f'audit_{dataset}.log'
                with audit_log.open('w') as f:
                    result=subprocess.run([sys.executable,str(ROOT/'scripts/audit_dataset.py'),dataset],
                        env=env,stdout=f,stderr=subprocess.STDOUT)
                if result.returncode:
                    status(state='dataset_audit_failed',job=job,log=str(audit_log),completed=completed);return 4
                audited.add(dataset)
            available,active=gpu_has_capacity()
            if available:
                time.sleep(5)
                if gpu_has_capacity()[0]: break
            status(state='waiting_for_gpu_memory',gpu=GPU,capacity=active,job=job,completed=completed)
            time.sleep(30)
        log=ROOT/'logs'/f'{dataset}_{category}_seed{seed}.log'
        if log.exists():
            stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            archive=ROOT/'reports/retry_history'/f'{dataset}_{category}_seed{seed}'/stamp
            archive.mkdir(parents=True)
            for previous in (log,dest/'config.json',dest/'progress.json'):
                if previous.exists():
                    shutil.copy2(previous,archive/previous.name)
        with log.open('w') as f:
            proc=subprocess.Popen([sys.executable,str(ROOT/'scripts/run_one.py'),'--dataset',dataset,
                '--category',category,'--seed',str(seed)],env=env,stdout=f,stderr=subprocess.STDOUT,
                start_new_session=True)
            peak_mib=0
            policy=load_policy()
            status(state='training',gpu=GPU,pid=proc.pid,job=job,log=str(log),
                completed=completed,resource_policy=policy)
            try:
                last_report=0
                while proc.poll() is None:
                    used_mib=own_process_memory_mib(proc.pid)
                    peak_mib=max(peak_mib,used_mib)
                    if used_mib > policy['process_limit_mib']:
                        stop_own_group(proc)
                        status(state='resource_limit_exceeded',job=job,used_mib=used_mib,
                            resource_policy=policy,completed=completed)
                        return 6
                    if time.monotonic()-last_report >= 30:
                        status(state='training',gpu=GPU,pid=proc.pid,job=job,log=str(log),
                            completed=completed,resource_policy=policy,
                            measured_process_mib=used_mib,peak_process_mib=peak_mib)
                        last_report=time.monotonic()
                    try: proc.wait(timeout=5)
                    except subprocess.TimeoutExpired: pass
                code=proc.returncode
            finally:
                stop_own_group(proc)
        if code!=0 or not (dest/'complete.json').exists():
            tail=log.read_text(errors='replace')[-16384:]
            key=(dataset,category,seed)
            retry_count=oom_retries.get(key,0)
            if code!=0 and 'torch.cuda.OutOfMemoryError: CUDA out of memory' in tail and retry_count<3:
                oom_retries[key]=retry_count+1
                status(state='waiting_for_oom_retry',job=job,returncode=code,log=str(log),
                    completed=completed,retry_number=retry_count+1,max_retries=3,
                    note='Retry the same training recipe after cooldown and GPU capacity checks.')
                jobs.appendleft(key)
                time.sleep(60)
                continue
            status(state='training_failed',job=job,returncode=code,log=str(log),completed=completed);return 3
        completed.append(job)
        subprocess.run([sys.executable,str(ROOT/'scripts/summarize_results.py')],check=True)
    status(state='first_pass_complete',completed=completed,
           resource_policy=load_policy(),
           note='Single seed only; KSDD2 with resource batch override is a separate variant. Not the paper five-run mean/std. SensumSODF not included.')
    return 0


if __name__=='__main__':
    sys.exit(main())
