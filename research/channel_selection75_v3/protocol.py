"""Frozen four-arm selection study; downstream recovery is identical."""
from pathlib import Path
import importlib.util
import json
import os
import sys

ROOT=Path((__import__('os').environ['IOT_KCI_ROOT'] + ''))
HERE=Path(__file__).resolve().parent
PARENT=ROOT/'research/backbone_kd75_v1'
sys.path.insert(0,str(PARENT))
import experiment_config as parent
spec=importlib.util.spec_from_file_location('immutable_bkd75_selection_parent',PARENT/'benchmark.py')
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
sys.path.insert(0,str(HERE))
old=parent.old
OUT=ROOT/'reports/channel_selection75_v3'
CATEGORIES=['carpet','grid','leather','tile','wood']
METHODS=['magnitude','taylor','defect','defect_nuisance']
ALL_MODELS=['original','anchor']+METHODS
PROTOCOL=dict(version='channel_selection75_v3',categories=CATEGORIES,methods=METHODS,
 batch=32,width_keep=.75,head_width=512,seed=42,image_size=[256,256],
 training_epochs=100,updates_per_epoch=6,fit_images=192,threshold_images=32,
 learning_rate=1e-4,minimum_lr=1e-6,weight_decay=1e-4,betas=[.9,.999],gradient_clip_norm=1.,
 augmentation_seed=20261115,selection_seed=20261117,selection_rounds=2,
 selection_images=192,selection_views_per_image=2,tail_fraction=.01,
 selection_data='Only the same192 normal training images used for recovery. No test images, labels or masks; threshold32 remains excluded from student fit and selection.',
 magnitude='Original independent filter L1 per conv1/conv2 output; expected to match v1 exactly.',
 taylor='First-order gate Taylor baseline: mean over images of abs(dL_BCE/dg) at g=1. L_BCE = .5*(all-pixel clean BCE target0 + synthetic BCE with area-resized synthetic mask). No class/region balancing. Per-image gradients summed across views before absolute value.',
 defect='Signed first-order removal risk for negative anomaly margin: L_D=(.5*T(clean)+.5*T(defect outside injected mask)-mean(defect map inside mask))/scale. Score=mean_images(-dL_D/dg). T is top1% mean of postprocessed map. Preserve high scores; no absolute value or clipping.',
 defect_nuisance='Same criterion, replacing T(clean) by max(T(clean),T(mild-gamma clean)). This measures worst observed normal-tail response, not a proof of invariance. Everything else identical to defect-only.',
 nuisance='Global gamma0.97 or1.03; alternate sign per image and swap for round2. No geometric warp, color-channel swap, external data, JPEG, or defect-altering strong blur. Weak lighting hypothesis must be validated on real imagery.',
 synthesis='Exactly unchanged v1 input-space augmentation; same deterministic selection synthetic images for all score methods and same deterministic recovery pairs/order in all four arms.',
 gradients='Per-image BxC gates after bn1/bn2 before ReLU. Branch-replayed vector-Jacobian products, every forward batch32; activation checkpointing. No optimizer update during scoring.',
 pruning='Exactly75% of BOTH internal widths in each of13 WRN bottlenecks. Physically remove channels; retain residual outputs. Stable descending score ranking within each layer, sorted retained indices. Same parameters and MACs across four arms.',
 recovery='Fresh original weights sliced by selected indices, not v1/v2 recovery checkpoints. All four use identical ordinary feature/output KD only,100epochs600updates. No response loss, nuisance loss, or new readout during recovery.',
 trainable='Backbone Conv weights only. Head and all BN affine/statistics frozen; train/eval batch32. Sequential 32-normal and32-synthetic branches before each optimizer step, not microbatches.',
 precision='FP32, TF32 disabled',optimizer='AdamW; cosine schedule; fixed final checkpoint, no test-selected epoch',
 inference='Teacher/gates absent. Same c512 head and max postprocessed map score for all four arms and anchor. Original has original classifier and is context, not sole backbone control.',
 all_category_freeze='All20 students finish before first new test evaluation. All five categories reported, no winning subset selection.',
 primary=['AP-loc','I-AUROC','background pixel FPR at >=95% defect-pixel recall'],
 secondary=['normal-image pixel FPR95','small-region hit','normal-calibrated operating point'],
 profile_category='carpet',profile_warmup=5,profile_iterations=20,
 profile_scope='batch32 forward; two reversed orders; log shared GPU contention. Same-width arms should have same theoretical cost. Not edge or batch1 latency.',
 limitations='Single-seed exploratory study on previously inspected MVTec textures. Synthetic selection may not transfer; Taylor baseline is task-gradient pruning, not a claim to reproduce a particular pruning paper. Novelty and KCI acceptance unproven.',
 followup='VisA12 has existing original reproduction and data; prospective transfer-validation candidate. Not silently included in this20-model queue, not an unseen dataset overall.',
 gpu_policy=dict(parent.PROTOCOL['gpu_policy']),cpu_threads=2)


def register():
    parent.register()
    manifest=dict(protocol=PROTOCOL,source_sha256={p.name:old.digest(p) for p in sorted(HERE.glob('*.py'))},
                  parent_manifest_sha256=old.digest(parent.OUT/'experiment.json'))
    path=OUT/'experiment.json'
    if path.exists():
        if json.loads(path.read_text())['manifest']!=json.loads(json.dumps(manifest)):
            raise RuntimeError('Registered selection protocol/source changed')
    else:
        old.save(path,dict(registered_utc=old.now(),manifest=manifest))


def setup(category,cuda=False):
    if category not in CATEGORIES:raise ValueError(category)
    if (OUT/'experiment.json').exists():register()
    parent_dest,source,base,record,config,dm=parent.setup(category,cuda=cuda)
    legacy.verify_prepared_parent(parent_dest,source,base)
    dest=OUT/'mvtec'/category;dest.mkdir(parents=True,exist_ok=True)
    return dest,source,base,record,config,dm


def progress(dest,stage,**kwargs):
    row=dict(stage=stage,pid=os.getpid(),updated_utc=old.now(),batch=32,**kwargs)
    old.save(dest/'progress.json',row);print(json.dumps(row),flush=True)


# Save the unmodified parent verifier before evaluation helpers are rebound.
legacy.verify_prepared_parent=legacy.verify_prepared
