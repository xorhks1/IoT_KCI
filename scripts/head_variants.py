"""External classification-head ablations for the pinned ICPR 2024 model."""
from pathlib import Path
import sys

ROOT = Path((__import__('os').environ['IOT_KCI_ROOT'] + ''))
REPO = ROOT / 'upstream/SuperSimpleNet'
COMMIT = '61e41b96fb7b80166fd58bb394bbf4d80eedff01'
VARIANT = 'head_dw128_v1'
MEDIUM_VARIANT = 'head_bottleneck512_v1'
KD_VARIANT = 'head_dw128_kd_v1'
FOLLOWUP_VARIANTS = [MEDIUM_VARIANT, KD_VARIANT]
ALL_VARIANTS = [VARIANT, *FOLLOWUP_VARIANTS]
sys.path.insert(0, str(REPO))


def replace_classification_head(model, variant=VARIANT):
    import torch
    from torch import nn
    from model.supersimplenet import init_weights

    old = model.discriminator.dec_head
    in_channels = old[0].in_channels
    width = old[0].out_channels
    assert in_channels == 1537 and width == 128
    assert old[0].kernel_size == (5, 5)
    # Do not shift the data / synthetic-anomaly RNG stream when initializing
    # the replacement. The original adaptor, segmentation and score layer
    # retain their original initialization.
    with torch.random.fork_rng(devices=[]):
        if variant in [VARIANT, KD_VARIANT]:
            head = nn.Sequential(
                nn.Conv2d(in_channels, width, kernel_size=1, bias=True),
                nn.Conv2d(width, width, kernel_size=5, padding=2,
                          groups=width, bias=False),
                nn.Conv2d(width, width, kernel_size=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
            )
        elif variant == MEDIUM_VARIANT:
            head = nn.Sequential(
                nn.Conv2d(in_channels, 512, kernel_size=1, bias=True),
                nn.Conv2d(512, width, kernel_size=5, padding=2, bias=True),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
            )
        else:
            raise ValueError(variant)
        head.apply(init_weights)
    model.discriminator.dec_head = head
    return model


def build_model(config, variant='original'):
    from model.supersimplenet import SuperSimpleNet
    model = SuperSimpleNet(image_size=tuple(config['image_size']), config=config)
    if variant in ALL_VARIANTS:
        replace_classification_head(model, variant)
    elif variant != 'original':
        raise ValueError(variant)
    return model


def variant_description(variant):
    if variant == MEDIUM_VARIANT:
        return '1x1 1537->512; dense 5x5 512->128; BN+ReLU; original pooling and score layer'
    if variant in [VARIANT, KD_VARIANT]:
        return '1x1 1537->128; depthwise 5x5; pointwise 1x1; BN+ReLU; original pooling and score layer'
    raise ValueError(variant)


def load_checkpoint(model, path):
    import torch
    state = torch.load(path, map_location='cpu', weights_only=False)
    load_trainable_state(model, state)


def load_trainable_state(model, state):
    current = model.state_dict()
    expected = {k for k in current if not k.startswith('feature_extractor')}
    if set(state) != expected:
        raise RuntimeError(f'Checkpoint key mismatch: missing={expected-set(state)}, extra={set(state)-expected}')
    # Merge with the unchanged pretrained extractor before strict loading.
    # BatchNorm's compatibility loader otherwise hides missing batch counters.
    current.update(state)
    model.load_state_dict(current, strict=True)


def parameter_counts(model):
    return {
        'total': sum(p.numel() for p in model.parameters()),
        'backbone': sum(p.numel() for p in model.feature_extractor.parameters()),
        'adaptor': sum(p.numel() for p in model.feature_adaptor.parameters()),
        'segmentation': sum(p.numel() for p in model.discriminator.seg.parameters()),
        'classification': sum(p.numel() for module in
            [model.discriminator.dec_head, model.discriminator.fc_score]
            for p in module.parameters()),
    }


def conv_linear_macs(model, image):
    from torch import nn
    counts = {}
    handles = []
    def hook(name):
        def observe(module, inputs, output):
            if isinstance(module, nn.Conv2d):
                operations = (module.in_channels // module.groups
                              * module.kernel_size[0] * module.kernel_size[1])
            else:
                operations = module.in_features
            counts[name] = output.numel() * operations
        return observe
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            handles.append(module.register_forward_hook(hook(name)))
    try:
        model(image)
    finally:
        for handle in handles:
            handle.remove()
    return {'total': sum(counts.values()),
            'classification': sum(v for k, v in counts.items()
                if k.startswith(('discriminator.dec_head', 'discriminator.fc_score'))),
            'convention': 'One MAC = one multiply-accumulate; Conv/Linear only.'}
