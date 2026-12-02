"""Small CPU-only real-data checks, clearly separated from paper reproduction."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path((__import__('os').environ['IOT_KCI_ROOT'] + ''))


def report(**kw):
    path=ROOT/'reports/preflight.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(kw,indent=2));tmp.replace(path)


def main():
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='',TORCH_HOME=str(ROOT/'cache/torch'),
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',MPLBACKEND='Agg',PYTHONUNBUFFERED='1')
    completed=[]
    for dataset,category,seed in [('ksdd2','ksdd2',456654),('visa','candle',42)]:
        receipt=ROOT/'reports'/f'data_{dataset}.json'
        while not receipt.exists():
            report(state='waiting_for_dataset',dataset=dataset,completed=completed);time.sleep(15)
        if not json.loads(receipt.read_text()).get('ready'):
            report(state='failed',stage='dataset',dataset=dataset,completed=completed);return 1
        for stage,cmd in [('audit',[sys.executable,str(ROOT/'scripts/audit_dataset.py'),dataset]),
                          ('smoke',[sys.executable,str(ROOT/'scripts/run_one.py'),'--dataset',dataset,
                            '--category',category,'--seed',str(seed),'--device','cpu','--smoke'])]:
            log=ROOT/'logs'/f'preflight_{dataset}_{stage}.log'
            report(state=stage,dataset=dataset,completed=completed,log=str(log))
            with log.open('w') as f:
                result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
            if result.returncode:
                report(state='failed',stage=stage,dataset=dataset,log=str(log),completed=completed);return result.returncode
        completed.append(dict(dataset=dataset,category=category,
            note='Only two training images and four test images, one epoch. Execution check, not reproduction metrics.'))
    report(state='passed',completed=completed,comparison_eligible=False)
    return 0


if __name__=='__main__': sys.exit(main())
