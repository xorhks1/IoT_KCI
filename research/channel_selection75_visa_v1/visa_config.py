"""VisA follow-up: frozen MVTec selection/recovery code, separate artifacts."""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import os
import sys
import numpy as np

ROOT=Path((__import__('os').environ['IOT_KCI_ROOT'] + ''))
HERE=Path(__file__).resolve().parent
MVT_CODE=ROOT/'research/channel_selection75_v3'
MVT_OUT=ROOT/'reports/channel_selection75_v3'
sys.path.insert(0,str(MVT_CODE))
import protocol as mvtec_config
spec=importlib.util.spec_from_file_location('frozen_selection75_mvtec_worker',MVT_CODE/'benchmark.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
sys.path.insert(0,str(HERE))
old=mvtec_config.old
legacy=worker.legacy
OUT=ROOT/'reports/channel_selection75_visa_v1'
CATEGORIES=['candle','capsules','cashew','chewinggum','fryum','macaroni1','macaroni2',
            'pcb1','pcb2','pcb3','pcb4','pipe_fryum']
METHODS=list(mvtec_config.METHODS)
ALL_MODELS=['original','anchor']+METHODS
PROTOCOL=copy.deepcopy(mvtec_config.PROTOCOL)
PROTOCOL.update(version='channel_selection75_visa_v1',dataset='visa',categories=CATEGORIES,
    methods=METHODS,profile_category='pcb1',split_seed=20261117,
    all_category_freeze='All48 students finish before first new VisA test inference. Report all12 categories; no per-category winner selection.',
    starting_condition='Wait for MVTec v3 training, accuracy and profiling completion; then acquire global queue.lock. A failed or interrupted predecessor does not count as completion.',
    head_source='Existing frozen normal_reconstruction_512 head per VisA category from channel_pruning_full_v1; normal-only128-image calibration. Same head in all4 arms and full-backbone anchor. MVTec head was calibrated on192, so report dataset-specific anchor provenance.',
    split_rule='Include the128 existing head-calibration normal training images; add64 normal train images chosen deterministically from the remainder. Select a separate32-image threshold subset from remaining normal train. No test images in selection/recovery/threshold fit.',
    teacher_caveat='The original teacher was trained on all original normal training data, including the threshold subset. Threshold split is held out from student fitting and head calibration, not from original teacher pretraining.',
    transfer='Same selection objectives, gamma values, keep ratio, recovery LR/schedule/epochs, augmentations and seed as MVTec. Frozen before MVTec final results; no VisA test tuning.',
    limitations='Single-seed benchmark transfer of a fixed method; VisA itself has been inspected in earlier reproduction. Not a new dataset, multi-seed confirmation or publication guarantee.',
    followup='Requested after MVTec;12categories x4methods=48 new recovery models.')


def register():
    mvtec_config.register()
    manifest=dict(protocol=PROTOCOL,
        source_sha256={p.name:old.digest(p) for p in sorted(HERE.glob('*.py'))},
        mvtec_source_sha256={p.name:old.digest(p) for p in sorted(MVT_CODE.glob('*.py'))},
        mvtec_manifest_sha256=old.digest(MVT_OUT/'experiment.json'))
    path=OUT/'experiment.json'
    if path.exists():
        if json.loads(path.read_text())['manifest']!=json.loads(json.dumps(manifest)):
            raise RuntimeError('Frozen VisA recipe or dependencies changed')
    else:old.save(path,dict(registered_utc=old.now(),manifest=manifest))


def setup(category,cuda=False):
    if category not in CATEGORIES:raise ValueError(category)
    if (OUT/'experiment.json').exists():register()
    old.policy=lambda:dict(PROTOCOL['gpu_policy'])
    torch,np,upstream=old.environment(cuda=cuda)
    base,record,config=old.load_case('visa',category)
    source=old.OUT/'visa'/category
    old.check_calibration(source,base)
    dm=old.datamodule(upstream,'visa',category,record)
    dest=OUT/'visa'/category;dest.mkdir(parents=True,exist_ok=True)
    return dest,source,base,record,config,dm


def normal_split(category,dm,source):
    frame,_=dm.train_data.samples
    paths=sorted(str(p) for p in frame.image_path.tolist())
    if len(set(paths))!=len(paths):raise RuntimeError('Duplicate training paths')
    receipt=json.loads((source/'calibration_complete.json').read_text())
    head_fit=list(receipt['paths'])
    if len(head_fit)!=128 or len(set(head_fit))!=128 or not set(head_fit)<=set(paths):
        raise RuntimeError('Invalid head training provenance')
    remaining=[p for p in paths if p not in set(head_fit)]
    salt=int(hashlib.sha256(category.encode()).hexdigest()[:8],16)
    rng=np.random.default_rng(PROTOCOL['split_seed']+salt)
    ordered=[remaining[i] for i in rng.permutation(len(remaining))]
    if len(ordered)<96:raise RuntimeError('Insufficient independent normal train samples')
    fit=head_fit+ordered[:64];threshold=ordered[64:96]
    test_frame,_=dm.test_data.samples
    test=set(str(p) for p in test_frame.image_path.tolist())
    if set(fit)&set(threshold) or (set(fit)|set(threshold))&test:raise RuntimeError('Split leakage')
    return dict(fit=fit,threshold=threshold,head_fit=head_fit,source_sha256=old.digest(source/'calibration_complete.json'),
                split_seed=PROTOCOL['split_seed'],category_salt=salt,all_normal_train_count=len(paths),test_used=False)


def split_for(dest,dm,source,category):
    expected=normal_split(category,dm,source)
    path=dest/'split_manifest.json'
    if path.exists():
        if json.loads(path.read_text())!=expected:raise RuntimeError('VisA split changed')
    else:old.save(path,expected)
    return expected


def progress(dest,stage,**kwargs):
    row=dict(stage=stage,pid=os.getpid(),updated_utc=old.now(),dataset='visa',batch=32,**kwargs)
    old.save(dest/'progress.json',row);print(json.dumps(row),flush=True)


def predecessor_ready(root=MVT_OUT):
    state=root/'queue_status.json'
    if not state.exists():return False,'MVTec status not available'
    status=json.loads(state.read_text())
    if status.get('state')!='complete':return False,'MVTec state: '+str(status.get('state'))
    for category in mvtec_config.CATEGORIES:
        for method in METHODS:
            p=root/'mvtec'/category/method/'complete.json'
            if not p.exists():return False,'Missing MVTec training receipt'
            record=json.loads(p.read_text())
            if record.get('epochs')!=100 or record.get('batch')!=32 or record.get('updates')!=600:
                return False,'Unexpected MVTec training receipt'
        if not (root/'mvtec'/category/'accuracy_complete.json').exists():return False,'Missing MVTec accuracy'
    if not (root/'mvtec/carpet/profile_complete.json').exists():return False,'Missing MVTec profiling'
    summary=root/'results_summary.json'
    if not summary.exists() or set(json.loads(summary.read_text()).get('completed_categories',[]))!=set(mvtec_config.CATEGORIES):
        return False,'MVTec summary incomplete'
    return True,'MVTec training, accuracy and profile complete'
