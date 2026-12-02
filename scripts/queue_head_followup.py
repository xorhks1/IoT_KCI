"""One GPU-shared queue for medium-head and distillation comparisons."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from head_variants import ROOT, VARIANT, FOLLOWUP_VARIANTS
from queue_reproduction import MVT, VISA, gpu_has_capacity, own_process_memory_mib, stop_own_group, load_policy
from run_one import write_json

REPORTS = ROOT/'reports/head_followup'


def status(**value):
    value['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    write_json(REPORTS/'queue_status.json', value)


def summarize():
    summaries = []
    for variant in FOLLOWUP_VARIANTS:
        for dataset, categories in [('mvtec', MVT), ('visa', VISA)]:
            rows = []
            for category in categories:
                path = ROOT/'runs'/f'{variant}_seed42'/dataset/category/'complete.json'
                if not path.exists():
                    continue
                row = {'category': category, 'candidate': json.loads(path.read_text())['metrics']}
                for label, setup in [('original','icpr2024_seed42'),('previous_light',f'{VARIANT}_seed42')]:
                    row[label] = json.loads((ROOT/'runs'/setup/dataset/category/'complete.json').read_text())['metrics']
                rows.append(row)
            item = {'variant': variant, 'dataset': dataset, 'completed':len(rows),
                    'required':len(categories), 'full_dataset_complete':len(rows)==len(categories), 'categories':rows}
            if rows:
                means = {label:{m:100*sum(row[label][m] for row in rows)/len(rows)
                                for m in rows[0][label]} for label in ['original','previous_light','candidate']}
                item['mean_percent_same_completed_categories'] = means
                item['delta_vs_original_pp'] = {m:means['candidate'][m]-means['original'][m] for m in means['candidate']}
                item['delta_vs_previous_light_pp'] = {m:means['candidate'][m]-means['previous_light'][m] for m in means['candidate']}
            summaries.append(item)
    write_json(REPORTS/'results_summary.json', summaries)


def run_monitored(command, env, log, job, completed, stage):
    peak = 0
    with log.open('w') as stream:
        proc = subprocess.Popen(command, env=env, cwd=ROOT, stdout=stream,
            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            while proc.poll() is None:
                used = own_process_memory_mib(proc.pid)
                peak = max(peak, used)
                if used > load_policy()['process_limit_mib']:
                    stop_own_group(proc)
                    status(state='resource_limit_exceeded',job=job,used_mib=used,completed=completed)
                    return 6
                status(state=stage,job=job,pid=proc.pid,log=str(log),completed=completed,
                    measured_process_mib=used,peak_process_mib=peak,resource_policy=load_policy())
                try:proc.wait(timeout=20)
                except subprocess.TimeoutExpired:pass
        finally:
            stop_own_group(proc)
    return proc.returncode


def wait_capacity(job, completed):
    while True:
        available, capacity = gpu_has_capacity()
        if available:
            time.sleep(5)
            if gpu_has_capacity()[0]:
                return
        status(state='waiting_for_gpu_memory',job=job,capacity=capacity,completed=completed)
        time.sleep(30)


def main():
    REPORTS.mkdir(exist_ok=True,parents=True)
    lock=(ROOT/'reports/queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for variant in FOLLOWUP_VARIANTS:
        preflight=json.loads((REPORTS/variant/'preflight.json').read_text())
        if preflight.get('state')!='passed' or preflight.get('train_batch')!=32:
            raise RuntimeError(f'Preflight failed or missing for {variant}')
    def interrupted(signum,frame):
        raise KeyboardInterrupt('Queue stopped by user')
    signal.signal(signal.SIGTERM,interrupted)
    env=os.environ.copy()
    uuid=subprocess.check_output(['nvidia-smi','-i','2','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    env.update(CUDA_VISIBLE_DEVICES=uuid,TORCH_HOME=str(ROOT/'cache/torch'),MPLBACKEND='Agg',
               OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    completed=[]
    summarize()
    # Fixed full-benchmark order; run both candidates for each category.
    jobs=[(v,d,c) for d,cats in [('mvtec',MVT),('visa',VISA)] for c in cats for v in FOLLOWUP_VARIANTS]
    for variant,dataset,category in jobs:
        job={'variant':variant,'dataset':dataset,'category':category,'seed':42,'train_batch':32,'epochs':300}
        if load_policy().get('blocked_datasets',{}).get(dataset):
            status(state='blocked_by_user',job=job,completed=completed);return 7
        dest=ROOT/'runs'/f'{variant}_seed42'/dataset/category
        if not (dest/'complete.json').exists():
            for attempt in range(4):
                wait_capacity(job,completed)
                stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                log=ROOT/'logs'/f'{variant}_{dataset}_{category}_{stamp}.log'
                code=run_monitored([sys.executable,str(ROOT/'scripts/run_head_ablation.py'),
                    '--variant',variant,'--dataset',dataset,'--category',category,'--seed','42'],
                    env,log,job,completed,'training')
                if code==0 and (dest/'complete.json').exists():
                    break
                if code==6:
                    return 6
                if 'torch.cuda.OutOfMemoryError' in log.read_text(errors='replace')[-20000:] and attempt<3:
                    status(state='waiting_for_oom_retry',job=job,retry=attempt+1,log=str(log),completed=completed)
                    time.sleep(60)
                    continue
                status(state='training_failed',job=job,returncode=code,log=str(log),completed=completed);return 3
        completed.append(job)
        summarize()
        profile=REPORTS/variant/f'profile_{dataset}_{category}.json'
        if not profile.exists():
            wait_capacity(job,completed)
            log=ROOT/'logs'/f'{variant}_profile_{dataset}_{category}.log'
            code=run_monitored([sys.executable,str(ROOT/'scripts/profile_head_ablation.py'),
                '--variant',variant,'--dataset',dataset,'--category',category],
                env,log,job,completed,'profiling')
            if code:
                status(state='profile_failed',job=job,returncode=code,log=str(log),completed=completed);return 4
    status(state='complete',completed=completed,
        note='Two candidates, all 15 MVTec and 12 VisA categories, one seed, train batch 32, epoch 300; KSDD2 excluded.')
    return 0


if __name__=='__main__':
    sys.exit(main())
