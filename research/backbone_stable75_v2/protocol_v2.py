"""Registered matched continuation; task-specific hypotheses, not proven novelty."""
from pathlib import Path
import importlib.util,json,sys,os

ROOT=Path((__import__('os').environ['IOT_KCI_ROOT'] + ''))
HERE=Path(__file__).resolve().parent
PARENT=ROOT/'research/backbone_kd75_v1'
sys.path.insert(0,str(PARENT))
import experiment_config as parent_config
spec=importlib.util.spec_from_file_location('immutable_backbone75_benchmark',PARENT/'benchmark.py')
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
sys.path.insert(0,str(HERE))
old=parent_config.old
OUT=ROOT/'reports/backbone_stable75_v2'
CATEGORIES=list(parent_config.CATEGORIES)
METHODS={
 'ordinary_continue':dict(response=False,detach_normal=False,peak=False),
 'response_continue':dict(response=True,detach_normal=False,peak=False),
 'detach_reference':dict(response=True,detach_normal=True,peak=False),
 'peak_anchor':dict(response=True,detach_normal=False,peak=True),
 'detach_peak':dict(response=True,detach_normal=True,peak=True)}
BASELINES={'original':'original','anchor':'anchor','ordinary_v1':'ordinary','response_v1':'response'}
ALL_MODELS=list(BASELINES)+list(METHODS)
PROTOCOL=dict(version='backbone_stable75_v2',categories=CATEGORIES,methods=METHODS,
 batch=32,width_keep=.75,head_width=512,seed=42,epochs=40,updates_per_epoch=6,
 starting_point='Same immutable v1 response final checkpoint for ALL five continuation arms; 100 prior epochs + 40 matched recovery epochs. Ordinary-v1 and response-v1 are context, not equal-budget continuation controls.',
 optimizer='fresh AdamW in every arm',learning_rate=1e-5,minimum_lr=1e-6,weight_decay=1e-4,
 betas=[.9,.999],gradient_clip_norm=1.,peak_weight=.5,top_fraction=.01,
 normal_branch_hypothesis='Delta-map loss is invariant to paired common offsets and sends a negative gradient into the clean reference. Detaching ONLY that reference may limit normal representation drift; shared weights mean no guarantee of invariance.',
 peak_hypothesis='All-pixel raw-map matching underweights extrema used by deployed max-map image scoring. Match teacher/student top1% supports and image maxima AFTER the unchanged interpolation+Gaussian postprocessing, on BOTH normal and synthetic views.',
 peak_loss='0.5 * (average smooth-L1 error over teacher and student top1% spatial supports) + 0.5 * smooth-L1 of max student vs max teacher. Normalize scores by the same v1 normal-fit raw-map scale. Add peak_weight * average over the two views.',
 detach_definition='Synthetic response target uses stopped student normal raw map; ordinary clean feature/output losses remain differentiable. Only response clean-branch gradient removed.',
 factorial='response_continue, detach_reference, peak_anchor, detach_peak form 2x2 controlled ablation. ordinary_continue tests whether removing response loss alone suffices. Same data, augmentation, LR reset, steps, source weights and architecture.',
 synthesis='Unchanged v1 augmentation. Epoch indices100..139 yield new deterministic pairs, equal across all arms; 32 normal images +32 paired synthetic views per update, each forward batch32.',
 precision='FP32 TF32 off',trainable='Only backbone convolution weights; existing head, all BN parameters/stats frozen; activation checkpointing unchanged.',
 inference='Exactly the v1 75%-width model. No extra head, aggregation rule, correction, teacher or postprocessing at deployment.',
 diagnosis='Motivated by post-hoc v1 test inspection and TRAIN loss drift. All five categories included; no special rule for wood/test filenames. This is explicitly exploratory, not an untouched confirmation test.',
 freeze='Fixed final epoch; all25 models complete before first new test inference; no test-selected checkpoint/hyperparameters.',
 primary=['image AUROC','AP-loc','pixel FPR95'],secondary=['normal-image pixel FPR95','small-region hit','normal-calibrated operating point'],
 success_interpretation='Report tradeoffs against response_continue and ordinary_continue, plus v1 and original. No publication/novelty guarantee. No winning-category selection.',
 novelty='Stop-gradient, knowledge distillation and tail/high-response matching are existing ingredients. Candidate contribution is deployment-score-consistent, clean-reference-separated recovery for backbone compression, contingent on ablations and independent validation.',
 profile_category='carpet',profile_warmup=5,profile_iterations=20,
 profile_scope='Batch32 A6000 full forward, two order-reversed blocks; record other GPU processes, exclude I/O/transfer/cooperative sleep.',
 gpu_policy=dict(parent_config.PROTOCOL['gpu_policy']),cpu_threads=2)

def register():
 parent_config.register()
 manifest=dict(protocol=PROTOCOL,source_sha256={p.name:old.digest(p) for p in sorted(HERE.glob('*.py'))},
   parent_manifest_sha256=old.digest(parent_config.OUT/'experiment.json'))
 p=OUT/'experiment.json'
 if p.exists():
  if json.loads(p.read_text())['manifest']!=json.loads(json.dumps(manifest)):raise RuntimeError('Frozen v2 protocol/source changed')
 else:old.save(p,dict(registered_utc=old.now(),manifest=manifest))

def setup(category,cuda=False):
 if category not in CATEGORIES:raise ValueError(category)
 if (OUT/'experiment.json').exists():register()
 parent_dest,source,base,record,config,dm=parent_config.setup(category,cuda=cuda)
 receipt=legacy.verify_prepared(parent_dest,source,base)
 completed=json.loads((parent_dest/'response/complete.json').read_text())
 checkpoint=parent_dest/'response/model.pt'
 if old.digest(checkpoint)!=completed['checkpoint_sha256']:raise RuntimeError('Warmstart checkpoint changed')
 dest=OUT/'mvtec'/category;dest.mkdir(parents=True,exist_ok=True)
 return dest,parent_dest,source,base,config,dm,receipt,completed

def progress(dest,stage,**kwargs):
 r=dict(stage=stage,pid=os.getpid(),updated_utc=old.now(),batch=32,**kwargs)
 old.save(dest/'progress.json',r);print(json.dumps(r),flush=True)
