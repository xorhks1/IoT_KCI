"""Registered texture-only experiment. Does not modify earlier experiments."""
from pathlib import Path
import json,sys

ROOT=Path((__import__('os').environ['IOT_KCI_ROOT'] + ''))
HERE=Path(__file__).resolve().parent
OUT=ROOT/'reports/texture_focus_v4'
V1=ROOT/'research/channel_pruning_full_v1'
V2=ROOT/'research/contrast_pruning_v2'
sys.path.insert(0,str(V1));sys.path.insert(0,str(V2))
# The new worker is executed as __main__; load the immutable legacy module with
# an explicit path to avoid resolving this experiment's benchmark.py by accident.
import importlib.util
spec=importlib.util.spec_from_file_location('immutable_v1_benchmark',V1/'benchmark.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
from method import make_objective,select_channels,refit,fused_segmentation,DeploymentModel
from method_v2 import gram_group,evaluate_readout,spatial_operator,sample_postprocessed,contrast_weights

CATEGORIES=['carpet','grid','leather','tile','wood']
BUDGETS=[512,256]
METHODS=['normal_128','normal_192','normal_augmented_128','proposed',
         'without_nuisance','without_local_loss','without_local_component','fixed_channels']
PROTOCOL=dict(version='texture_focus_v4',dataset='mvtec',categories=CATEGORIES,budgets=BUDGETS,
    methods=METHODS,checkpoint_seed=42,checkpoint_epochs=300,original_batch=32,
    calibration_batch=32,inference_batch=32,profile_batch=32,image_size=[256,256],
    cpu_threads=2,feature_seed=20261111,nuisance_seed=20261113,threshold_seed=20261114,
    fit_images=128,selection_images=64,threshold_calibration_images=32,
    nuisance_gammas=[.9,1.1],nuisance_weights=[.01,.03,.1,.3,1.],
    normal_trust_nmse=.02,contrast_mean_trust_nmse=.02,contrast_max_trust_nmse=.05,
    minimum_nuisance_gain=.05,primary_recall=.95,normal_pixel_calibration_quantile=.99,
    small_region_max_area_fraction=.01,region_detected_coverage=.5,component_connectivity=8,
    primary='Background pixel FPR at >=95% defect-pixel recall; lower is better',
    primary_threshold='Largest empirical test-score threshold achieving >=95% defect-pixel recall, including ties. ROC diagnostic ONLY; never used for model selection or deployment.',
    secondary=['AP-loc','P-AUROC','I-AUROC','AP-det','normal-image pixel FPR','small-region coverage and hit rate',
               'independent normal-calibrated operating point','parameters','MACs','batch32 latency and peak GPU allocation'],
    component_metric='8-connected GT regions <=1% image area; hit requires >=50% of region pixels predicted. Pixel recall is NOT region or product recall.',
    ablations=dict(without_nuisance='Remove nuisance objective; preserve local objective and fidelity guards; no nuisance-gain gate',
      without_local_loss='Remove local-response objective ONLY; retain the same local fidelity guard',
      without_local_component='Remove both local-response objective and its validation guard',
      fixed_channels='Keep normal-anchor channel indices; retain all proposed objectives and guards'),
    fallback='Use the normal_128 anchor at the SAME requested budget, never a larger model',
    scope='Exploratory, single checkpoint/calibration seed. carpet/tile/wood already inspected; grid/leather newly evaluated for these proposals, not globally unseen benchmarks.',
    augmentation_control='normal_augmented_128 fits teacher output on paired clean/gamma postprocessed features from the same128 images',
    selection_data='Only normal train split; fit128, choose64, and disjoint32 for operating threshold calibration',
    no_sgd=True,no_test_tuning=True,precision='FP32; TF32 disabled',
    performance_policy='Report all5 categories, both budgets, all controls including fallbacks; no selection of a winning category/model from test results',
    efficiency_policy='CPU common-backbone reuse for accuracy only. Independent GPU models for profiling. Shared GPU timings are provisional.',
    gpu_policy=dict(gpu_index=2,allocator_limit_gib=12,process_limit_mib=14336,minimum_free_mib_to_start=15360,duty_cycle=.5),
    aupro='Deferred in this focused screening; no AUPRO or full-benchmark superiority claim')


def register():
    OUT.mkdir(parents=True,exist_ok=True)
    sources={p.name:old.digest(p) for p in sorted(HERE.glob('*.py'))}
    dependencies={str(p):old.digest(p) for p in [V1/'benchmark.py',V1/'method.py',V1/'queue_full.py',V2/'method_v2.py']}
    manifest=dict(protocol=PROTOCOL,source_sha256=sources,dependency_sha256=dependencies)
    p=OUT/'experiment.json'
    if p.exists():
        if json.loads(p.read_text())['manifest']!=json.loads(json.dumps(manifest)):
            raise RuntimeError('Registered experiment sources/recipe changed')
    else:old.save(p,dict(manifest=manifest,registered_utc=old.now()))


def setup(dataset,category):
    if dataset!='mvtec' or category not in CATEGORIES:raise ValueError('Only the five registered texture categories')
    register();torch,np,upstream=old.environment(cuda=False)
    base,record,config=old.load_case(dataset,category)
    dm=old.datamodule(upstream,dataset,category,record)
    dest=OUT/dataset/category;dest.mkdir(parents=True,exist_ok=True)
    return dest,base,record,config,dm


def progress(dest,stage,**kwargs):
    import os
    value=dict(stage=stage,pid=os.getpid(),updated_utc=old.now(),**kwargs)
    old.save(dest/'progress.json',value);print(json.dumps(value),flush=True)


def nuisance_setup(dataset,category):
    dest,base,record,config,dm=setup(dataset,category)
    (dest/'nuisance').mkdir(parents=True,exist_ok=True)
    return dest/'nuisance',dest,base,record,config,dm
