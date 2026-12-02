"""Stronger normal-only control using all 192 available normal images.

The proposal uses 128 fitting +64 normal validation images. This comparator fits
the ordinary normal-output objective on all192, to audit a data-access advantage.
It runs only after the CPU pilot queue exits; no GPU or timing claims.
"""
import fcntl
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import experiment_v2 as exp
from method import make_objective,select_channels,refit,fused_segmentation
import numpy as np
import torch

NAME='normal_reconstruction_192_512'


def run(dataset,category):
    from sklearn.metrics import average_precision_score,roc_auc_score
    dest,base,record,config,dm=exp.setup(dataset,category)
    output=dest/'equal_data_control'
    if (output/'metrics.json').exists():return
    output.mkdir(exist_ok=True)
    teacher=exp.old.teacher(config,base)
    if not (output/'calibration_complete.json').exists():
        fit=dict(np.load(dest/'fit_features.npz'));valid=dict(np.load(dest/'validation_features.npz'))
        normal=np.concatenate([fit['raw'],valid['raw']])
        w=teacher.discriminator.seg[3].weight.detach().numpy().reshape(-1).astype(np.float64)
        g,c,mean,energies=make_objective(normal,[],w,response_weight=0)
        idx=select_channels(g,c,512);beta,bias=refit(g,c,idx,mean,w)
        head=fused_segmentation(teacher,idx,beta,bias)
        exp.old.atomic_torch(torch,output/'head.pt',head.state_dict())
        exp.old.save(output/'calibration_complete.json',dict(method=NAME,fit_images=192,
            indices=idx.tolist(),readout=beta.tolist(),bias=bias,energy=energies,
            completed_utc=exp.old.now(),head_sha256=exp.old.digest(output/'head.pt'),
            data_usage='Normal training only, no test labels; combines128fit+64validation from proposal'))
        del fit,valid,normal,g,c
    else:
        head=fused_segmentation(teacher,list(range(512)))
        head.load_state_dict(torch.load(output/'head.pt',map_location='cpu',weights_only=True))
    head.eval();maps=[];paths=[];sizes=[]
    with torch.inference_mode():
        for batch in dm.test_dataloader():
            amap=teacher.anomaly_map_generator(head(teacher.feature_extractor(batch['image'])))
            maps.append(amap);sizes.append(len(batch['image']));paths.extend([str(p) for p in batch['image_path']])
    meta=torch.load(exp.old.OUT/dataset/category/'predictions/metadata.pt',map_location='cpu',weights_only=False)
    if paths!=meta['paths']:raise RuntimeError('Test order mismatch')
    maps=torch.cat(maps);scores=maps.flatten(1).amax(1)
    exp.old.atomic_torch(torch,output/'prediction.pt',dict(maps=maps,scores=scores,batch_sizes=sizes))
    labels=meta['labels'].numpy().reshape(-1);truth=meta['masks'].numpy().reshape(-1)>0
    vals=maps.numpy().reshape(-1);sc=scores.numpy().reshape(-1)
    result={'I-AUROC':100*roc_auc_score(labels,sc),'AP-det':100*average_precision_score(labels,sc),
            'P-AUROC':100*roc_auc_score(truth,vals),'AP-loc':100*average_precision_score(truth,vals)}
    exp.old.save(output/'metrics.json',dict(method=NAME,metrics=result,completed_utc=exp.old.now(),
        batch=32,gpu_used=False,scope='Exploratory matched-data control; AUPRO and deployment timing not measured here'))


def main():
    out=exp.OUT;out.mkdir(parents=True,exist_ok=True)
    own=(out/'equal_data_control.lock').open('a');fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.nice(10)
    protocol=out/'equal_data_control_protocol.json'
    recipe=dict(method=NAME,cases=exp.CASES,fit_images=192,budget=512,batch=32,
                cpu_threads=2,gpu_used=False,source_sha256=exp.old.digest(Path(__file__)),
                rationale='All normal images available to the proposal are also available to the reconstruction-only control')
    if protocol.exists():
        existing=json.loads(protocol.read_text())
        if existing['recipe']!=json.loads(json.dumps(recipe)):raise RuntimeError('Control recipe changed')
    else:exp.old.save(protocol,dict(recipe=recipe,registered_utc=exp.old.now()))
    # Wait without taking any GPU/global scheduler lock or touching another task.
    while True:
        p=out/'queue_status.json'
        status=json.loads(p.read_text()) if p.exists() else {}
        state=status.get('state')
        if state=='complete':break
        if state=='held':raise RuntimeError('Main pilot held; do not continue blindly')
        exp.old.save(out/'equal_data_control_status.json',dict(state='waiting_for_main_cpu_pilot',pid=os.getpid(),gpu_used=False))
        time.sleep(15)
    for dataset,category in exp.CASES:
        exp.old.save(out/'equal_data_control_status.json',dict(state='running',dataset=dataset,category=category,pid=os.getpid(),gpu_used=False))
        run(dataset,category)
    exp.old.save(out/'equal_data_control_status.json',dict(state='complete',pid=os.getpid(),gpu_used=False))

if __name__=='__main__':main()
