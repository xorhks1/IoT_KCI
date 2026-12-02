"""Low-priority CPU-only pilot. Never acquires or interrupts a GPU process."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=Path((__import__('os').environ['IOT_KCI_ROOT'] + ''))
OUT=ROOT/'reports/contrast_pruning_v2'
CASES=[('mvtec','tile'),('mvtec','wood'),('mvtec','carpet'),('visa','pcb1')]

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (OUT/'queue.pid').write_text(str(os.getpid()))
    os.nice(10)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                                    OPENBLAS_NUM_THREADS='2',PYTHONUNBUFFERED='1',MPLBACKEND='Agg')
    try:
        # Diagnose/fit each case and immediately get its exploratory evaluation.
        for dataset,category in CASES:
            for stage in ['collect','solve','infer','metrics']:
                log=OUT/'logs'/f'{dataset}_{category}_{stage}.log';log.parent.mkdir(exist_ok=True)
                cmd=[sys.executable,str(HERE/'experiment_v2.py'),stage,'--dataset',dataset,'--category',category]
                with log.open('a') as out:
                    child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                    (OUT/'queue_status.json').write_text(json.dumps(dict(state=stage,dataset=dataset,category=category,
                        pid=os.getpid(),worker_pid=child.pid,gpu_used=False,batch_size=32,cpu_threads=2,log=str(log)),indent=2))
                    code=child.wait()
                if code:raise RuntimeError(f'{dataset}/{category}/{stage} exited {code}; inspect {log}')
        (OUT/'queue_status.json').write_text(json.dumps(dict(state='complete',cases=CASES,gpu_used=False,batch_size=32)))
    except Exception as e:
        (OUT/'queue_status.json').write_text(json.dumps(dict(state='held',reason=str(e),gpu_used=False,batch_size=32)))
        raise

if __name__=='__main__':main()
