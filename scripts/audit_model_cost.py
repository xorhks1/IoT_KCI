"""Bounded CPU-only structural audit, without modifying or training the model."""
import collections
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path((__import__('os').environ['IOT_KCI_ROOT'] + ''))
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TORCH_HOME'] = str(ROOT / 'cache/torch')
os.environ['MPLBACKEND'] = 'Agg'
sys.path.insert(0, str(ROOT / 'upstream/SuperSimpleNet'))
import torch
from model.supersimplenet import SuperSimpleNet

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
run = ROOT / 'runs/icpr2024_seed42/mvtec/screw'
config = json.loads((run / 'config.json').read_text())['config']
model = SuperSimpleNet(image_size=tuple(config['image_size']), config=config).eval()
weights = torch.load(run / 'checkpoint/weights.pt', map_location='cpu')
check = model.load_state_dict(weights, strict=False)
assert not check.unexpected_keys
assert all(k.startswith('feature_extractor.') for k in check.missing_keys)
del weights
x = torch.zeros(1, 3, *config['image_size'])

def group(name):
    if name.startswith('feature_extractor'): return 'backbone'
    if name.startswith('feature_adaptor'): return 'adaptor'
    if name.startswith('discriminator.seg'): return 'segmentation'
    if name.startswith('discriminator'): return 'classification'
    return name.split('.')[0]

params = collections.Counter()
for name, param in model.named_parameters(): params[group(name)] += param.numel()
macs = collections.Counter()
layers = []
hooks = []
def count(name):
    def hook(module, inputs, output):
        if isinstance(module, torch.nn.Conv2d):
            n = output.numel() * (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]
        else:
            n = output.numel() * module.in_features
        macs[group(name)] += n
        layers.append(dict(name=name, output_shape=list(output.shape), macs=n))
    return hook
for name, module in model.named_modules():
    if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
        hooks.append(module.register_forward_hook(count(name)))
with torch.inference_mode(): model(x)
for handle in hooks: handle.remove()

modules = {
    'feature_extractor_with_resize_pool': model.feature_extractor,
    'backbone_only': model.feature_extractor.feature_extractor,
    'adaptor': model.feature_adaptor,
    'segmentation': model.discriminator.seg,
    'classification_conv': model.discriminator.dec_head,
    'classification_linear': model.discriminator.fc_score,
    'discriminator_total': model.discriminator,
    'anomaly_map_postprocess': model.anomaly_map_generator,
}
timings = collections.defaultdict(list)
starts = {}
outputs = {}
recording = [False]
def pre(name):
    def fn(mod, args): starts[name] = time.perf_counter()
    return fn
def post(name):
    def fn(mod, args, output):
        elapsed = (time.perf_counter() - starts[name]) * 1000
        if recording[0]: timings[name].append(elapsed)
        if isinstance(output, torch.Tensor):
            outputs[name] = dict(shape=list(output.shape), bytes=output.numel()*output.element_size())
    return fn
hooks = []
for name, module in modules.items():
    hooks += [module.register_forward_pre_hook(pre(name)), module.register_forward_hook(post(name))]
with torch.inference_mode():
    for _ in range(3): model(x)
    recording[0] = True
    for _ in range(12):
        start = time.perf_counter()
        model(x)
        timings['model_total'].append((time.perf_counter()-start)*1000)
for handle in hooks: handle.remove()

spatial = 64*64
# Cost-only candidate. Not a trained model or a measured accuracy/speed claim.
candidate_params = (1537*128+128) + 2*128 + (128*25+128) + 2*128 + (128*128+128) + 2*128 + 259
candidate_macs = spatial * (1537*128 + 128*25 + 128*128) + 258
result = dict(
    source_commit='61e41b96fb7b80166fd58bb394bbf4d80eedff01',
    device='CPU', cpu_threads=2, input_shape=list(x.shape), dtype='float32',
    parameters_by_module=dict(params), total_parameters=sum(params.values()),
    conv_linear_macs_by_module=dict(macs), total_conv_linear_macs=sum(macs.values()),
    mac_convention='One multiply-accumulate = one MAC. Conv/Linear only; excludes interpolation, pooling, normalization, activation and blur.',
    output_tensor_storage=outputs,
    cpu_ms={k:dict(median=statistics.median(v),mean=statistics.mean(v),min=min(v),max=max(v),n=len(v)) for k,v in timings.items()},
    timing_limits='CPU 2 threads on shared server; hook-instrumented model forward. Not A6000 latency, not target-edge latency, no I/O. Nested module times overlap; do not sum them.',
    classification_candidate=dict(description='1x1 1537->128, depthwise 5x5, pointwise 1x1 128->128, existing pooling and score layer',
        parameters=candidate_params, conv_linear_macs=candidate_macs,
        hypothetical_total_params=sum(params.values())-params['classification']+candidate_params,
        hypothetical_total_conv_linear_macs=sum(macs.values())-macs['classification']+candidate_macs,
        status='Analytical cost estimate only. No training or latency validation.'),
    largest_conv_linear_layers=sorted(layers,key=lambda q:q['macs'],reverse=True)[:10],
)
out = ROOT / 'reports/architecture_audit_20261103.json'
out.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2),flush=True)
