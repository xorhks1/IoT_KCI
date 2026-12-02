"""Matched backbone compression pilot; all choices fixed before test inference."""
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path((__import__('os').environ['IOT_KCI_ROOT'] + ''))
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'reports/backbone_kd75_v1'
V4 = ROOT / 'research/texture_focus_v4'
spec = importlib.util.spec_from_file_location('immutable_texture_core_bkd75', V4/'core.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
old = prior.old
from method import fused_segmentation
sys.path.insert(0, str(V4))
sys.path.insert(0, str(HERE))

CATEGORIES = ['carpet', 'grid', 'leather', 'tile', 'wood']
METHODS = ['ordinary', 'response']
ALL_MODELS = ['original', 'anchor', 'pruned_untrained'] + METHODS
PROTOCOL = dict(
    version='backbone_kd75_v1', categories=CATEGORIES, methods=METHODS,
    baseline_models=ALL_MODELS[:3], original_seed=42, original_epochs=300,
    batch=32, image_size=[256,256], width_keep=.75, head_width=512,
    training_epochs=100, updates_per_epoch=6, fit_images=192, threshold_images=32,
    optimizer='AdamW', learning_rate=1e-4, minimum_lr=1e-6, weight_decay=1e-4,
    betas=[.9,.999], gradient_clip_norm=1., seed=42, augmentation_seed=20261115,
    channel_selection='Independent filter L1 ranking for conv1 and conv2 outputs in each of 13 bottlenecks; stable ranking, sorted retained indices, identical selection for both arms.',
    pruning='Physically shrink conv1/BN1, conv2/BN2 and conv3 input; preserve residual output and layer2/layer3 spatial dimensions.',
    trainable='Backbone convolution weights only; all BN running statistics and affine parameters frozen, head frozen. No upstream changes.',
    teacher='Frozen original backbone + existing normal192 c512 fused head; no v5/v6/v7 corrections.',
    feature_loss='Mean of per-layer MSE normalized by teacher normal-fit feature mean-square, on raw layer2 and layer3 outputs; average normal and synthetic views.',
    ordinary_loss='feature_loss + mean smooth-L1 of (student-teacher raw map)/normal-fit map scale on both views.',
    response_loss='ordinary_loss + region-balanced smooth-L1 of ((S_def-S_normal)-(T_def-T_normal))/map_scale. Per-image defect-region mean plus 0.25 outside-region mean; equal weight per image.',
    response_weight=1., outside_weight=.25,
    map_scale='Normal-fit raw-map standard deviation, minimum 0.25; common to all arms.',
    synthesis='Exactly one connected rectangle/streak per normal RGB training image. 50% same-image shifted texture patch, 50% color patch. Alpha uniform 0.3..0.8. Streak width2..5 length24..64 or rectangle side8..32. Same deterministic pairs and sample order per epoch across arms.',
    pairing='32 distinct normal images per optimizer update, paired with 32 synthetic views. Each forward remains batch32. This is not microbatching.',
    gradient_execution='Normal branch backward with detached synthetic output; then recompute synthetic branch and backward with detached normal output BEFORE one optimizer step. Exact sum of gradients of paired objective with frozen BN and no dropout; verified against joint graph.',
    checkpointing='Non-reentrant activation checkpointing of student backbone for both gradient-bearing forwards; no batch reduction.',
    recovery_schedule='Fixed final epoch, no test-selected checkpoint or early stopping; both methods start from identical pruned weights and share optimizer budget.',
    precision='FP32, TF32 off', inference='Student backbone and same frozen c512 head only; teacher absent; max postprocessed map is image score. Original baseline retains its original classifier.',
    metrics=['AP-loc','P-AUROC','I-AUROC','AP-det','background pixel FPR at >=95% defect-pixel recall','small-region hit rate','normal-only calibrated operating point'],
    efficiency=['Whole-model parameter count','Conv/Linear MAC/image','batch32 latency','throughput','GPU peak allocated and reserved bytes'],
    profile_category='carpet', profile_warmup=5, profile_iterations=20,
    profile_blocks='forward and reverse model order, other GPU processes logged throughout; shared-device latency is provisional',
    all_category_freeze='Finish BOTH methods in ALL five categories before first test evaluation.',
    limitations='Exploratory reused MVTec texture set; single pretrained teacher and training seed; synthetic defects may not transfer to real anomalies; no KCI novelty or performance guarantee.',
    batch_history='Original code default and source five MVTec completed training records are 32. Older global resource_policy eval8 and blocked KSDD2 batch8 are NOT applied.',
    gpu_policy=dict(gpu_index=2, allocator_limit_gib=12, process_limit_mib=14336,
                    minimum_free_mib_to_start=15360, training_duty_cycle=.5),
    cpu_threads=2)

def register():
    prior.register()
    sources={p.name:old.digest(p) for p in sorted(HERE.glob('*.py'))}
    dependencies={str(p):old.digest(p) for p in [V4/'texture_metrics.py', V4/'core.py',
        ROOT/'research/channel_pruning_full_v1/queue_full.py']}
    manifest=dict(protocol=PROTOCOL, source_sha256=sources, dependency_sha256=dependencies,
                  prior_manifest_sha256=old.digest(prior.OUT/'experiment.json'))
    path=OUT/'experiment.json'
    if path.exists():
        if json.loads(path.read_text())['manifest'] != json.loads(json.dumps(manifest)):
            raise RuntimeError('Frozen backbone KD recipe/source changed')
    else:
        old.save(path, dict(registered_utc=old.now(), manifest=manifest))

def setup(category, cuda=False):
    if category not in CATEGORIES: raise ValueError(category)
    if (OUT/'experiment.json').exists(): register()
    old.policy=lambda:dict(PROTOCOL['gpu_policy'])
    torch,np,upstream=old.environment(cuda=cuda)
    base,record,config=old.load_case('mvtec',category)
    dm=old.datamodule(upstream,'mvtec',category,record)
    dest=OUT/'mvtec'/category
    dest.mkdir(parents=True,exist_ok=True)
    source=prior.OUT/'mvtec'/category
    receipt=json.loads((source/'preparation_complete.json').read_text())
    if old.digest(source/'split_manifest.json') != receipt['split_sha256']:
        raise RuntimeError('Normal split changed')
    return dest,source,base,record,config,dm

def progress(dest, stage, **kwargs):
    row=dict(stage=stage,pid=os.getpid(),updated_utc=old.now(),batch=32,**kwargs)
    old.save(dest/'progress.json',row)
    print(json.dumps(row),flush=True)
