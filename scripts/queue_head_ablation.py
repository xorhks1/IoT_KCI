"""Sequential full MVTec / VisA head experiment with user GPU-sharing limits."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from head_variants import ROOT, VARIANT
from queue_reproduction import MVT, VISA, gpu_has_capacity, own_process_memory_mib, stop_own_group, load_policy
from run_one import write_json

REPORTS = ROOT/'reports/head_ablation'


def status(**value):
    value['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    value['variant'] = VARIANT
    write_json(REPORTS/'queue_status.json', value)


def summarize():
    results = []
    for dataset, categories in [('mvtec', MVT), ('visa', VISA)]:
        rows = []
        for category in categories:
            path = ROOT/'runs'/f'{VARIANT}_seed42'/dataset/category/'complete.json'
            if path.exists():
                light = json.loads(path.read_text())
                original = json.loads((ROOT/'runs/icpr2024_seed42'/dataset/category/'complete.json').read_text())
                rows.append({'category': category, 'original': original['metrics'], 'light': light['metrics']})
        item = {'dataset': dataset, 'completed': len(rows), 'required': len(categories),
                'full_dataset_complete': len(rows)==len(categories), 'categories': rows}
        if rows:
            means = {name: {metric:100*sum(row[name][metric] for row in rows)/len(rows)
                     for metric in rows[0][name]} for name in ['original', 'light']}
            item.update(mean_percent_same_completed_categories=means,
                        delta_percentage_points={k:means['light'][k]-means['original'][k] for k in means['light']})
        results.append(item)
    write_json(REPORTS/'results_summary.json', results)


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    # Same lock as original reproduction: never run both queues concurrently.
    lock=(ROOT/'reports/queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def interrupted(signum, frame):
        raise KeyboardInterrupt('User stopped experiment queue')
    signal.signal(signal.SIGTERM, interrupted)
    env=os.environ.copy()
    uuid=subprocess.check_output(['nvidia-smi','-i','2','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    env.update(CUDA_VISIBLE_DEVICES=uuid,TORCH_HOME=str(ROOT/'cache/torch'),
               MPLBACKEND='Agg',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    completed=[]
    jobs=[('mvtec',c) for c in MVT]+[('visa',c) for c in VISA]
    for dataset,category in jobs:
        job={'dataset':dataset,'category':category,'seed':42,'train_batch':32,'epochs':300}
        dest=ROOT/'runs'/f'{VARIANT}_seed42'/dataset/category
        if load_policy().get('blocked_datasets',{}).get(dataset):
            status(state='blocked_by_user',job=job,completed=completed);return 7
        if not (dest/'complete.json').exists():
            retry=0
            while True:
                while not gpu_has_capacity()[0]:
                    status(state='waiting_for_gpu_memory',job=job,capacity=gpu_has_capacity()[1],completed=completed)
                    time.sleep(30)
                time.sleep(5)
                if not gpu_has_capacity()[0]:
                    continue
                stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                log=ROOT/'logs'/f'{VARIANT}_{dataset}_{category}_{stamp}.log'
                with log.open('w') as stream:
                    proc=subprocess.Popen([sys.executable,str(ROOT/'scripts/run_head_ablation.py'),
                        '--dataset',dataset,'--category',category,'--seed','42'],
                        env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    peak=0
                    try:
                        while proc.poll() is None:
                            used=own_process_memory_mib(proc.pid)
                            peak=max(peak,used)
                            if used>load_policy()['process_limit_mib']:
                                stop_own_group(proc)
                                status(state='resource_limit_exceeded',job=job,used_mib=used,completed=completed)
                                return 6
                            status(state='training',job=job,pid=proc.pid,log=str(log),
                                completed=completed,measured_process_mib=used,peak_process_mib=peak,
                                resource_policy=load_policy())
                            try:proc.wait(timeout=20)
                            except subprocess.TimeoutExpired:pass
                    finally:
                        stop_own_group(proc)
                if proc.returncode==0 and (dest/'complete.json').exists():
                    break
                tail=log.read_text(errors='replace')[-20000:]
                if 'torch.cuda.OutOfMemoryError' in tail and retry<3:
                    retry+=1
                    status(state='waiting_for_oom_retry',job=job,retry=retry,log=str(log),completed=completed)
                    time.sleep(60)
                    continue
                status(state='training_failed',job=job,returncode=proc.returncode,log=str(log),completed=completed)
                return 3
        completed.append(job)
        summarize()
        profile=REPORTS/f'profile_{dataset}_{category}.json'
        if not profile.exists():
            while not gpu_has_capacity()[0]:
                status(state='waiting_for_profile_memory',job=job,completed=completed)
                time.sleep(30)
            status(state='profiling',job=job,completed=completed)
            log=ROOT/'logs'/f'{VARIANT}_profile_{dataset}_{category}.log'
            with log.open('w') as stream:
                proc=subprocess.Popen([sys.executable,str(ROOT/'scripts/profile_head_ablation.py'),
                    '--dataset',dataset,'--category',category],env=env,
                    stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    while proc.poll() is None:
                        used=own_process_memory_mib(proc.pid)
                        if used>load_policy()['process_limit_mib']:
                            stop_own_group(proc)
                            status(state='profile_resource_limit_exceeded',job=job,used_mib=used,completed=completed)
                            return 6
                        try:proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:pass
                finally:
                    stop_own_group(proc)
            if proc.returncode:
                status(state='profile_failed',job=job,log=str(log),completed=completed)
                return 4
    summarize()
    status(state='complete',completed=completed,note='Single seed, full MVTec and VisA. KSDD2 intentionally excluded.')
    return 0


if __name__=='__main__':
    sys.exit(main())
