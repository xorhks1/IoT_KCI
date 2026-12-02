"""Frozen original teacher on matched feature perturbations; training only.

The ImageNet extractor is identical and frozen in both models. Its output is
shared, while the teacher uses its OWN trained adaptor and discriminator.
The student's synthetic feature perturbation is transferred to the teacher
in no-grad chunks. These chunks are teacher inference, not student training
microbatches: the original 32-image / 64-augmented-feature update is retained.
"""
from pathlib import Path
import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from model.supersimplenet import FeatureAdaptor, Discriminator

TEMPERATURE = 2.0
LOSS_WEIGHT = 0.5
TEACHER_INFERENCE_CHUNK = 4


def bernoulli_kl(student_logits, teacher_logits, temperature=TEMPERATURE):
    """KL(Bernoulli(teacher/T) || Bernoulli(student/T)), mean over batch."""
    if student_logits.shape != teacher_logits.shape:
        raise RuntimeError('Teacher/student score shapes differ')
    t = teacher_logits.detach() / temperature
    s = student_logits / temperature
    p = torch.sigmoid(t)
    value = p * (F.logsigmoid(t) - F.logsigmoid(s))
    value = value + (1-p) * (F.logsigmoid(-t) - F.logsigmoid(-s))
    return value.mean() * temperature**2


class OriginalTeacher:
    def __init__(self, student, checkpoint: Path, chunk=TEACHER_INFERENCE_CHUNK):
        self.student = student
        self.chunk = chunk
        self.features = None
        self.adapted = None
        self.last_logits = None
        self.last_target_labels = None
        self.epoch_values = []
        self.target_agreement = []
        self.checkpoint = str(checkpoint)
        self.checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        # Teacher initialization must not alter student initialization or the
        # random stream used for sample order / synthetic anomaly generation.
        with torch.random.fork_rng(devices=[]):
            self.parts = nn.ModuleDict({
                'adaptor': FeatureAdaptor(1536),
                'discriminator': Discriminator(1536, 1024, student.fw, student.fh, student.config),
            })
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        adaptor_state = {k.removeprefix('feature_adaptor.'):v for k,v in state.items()
                         if k.startswith('feature_adaptor.')}
        disc_state = {k.removeprefix('discriminator.'):v for k,v in state.items()
                      if k.startswith('discriminator.')}
        self.parts['adaptor'].load_state_dict(adaptor_state, strict=True)
        self.parts['discriminator'].load_state_dict(disc_state, strict=True)
        self.parts.requires_grad_(False).eval()
        self.handles = []

    def to(self, device):
        self.parts.to(device)
        return self

    def attach(self):
        self.handles = [
            self.student.feature_extractor.register_forward_hook(self._features),
            self.student.feature_adaptor.register_forward_hook(self._adapted),
            self.student.anomaly_generator.register_forward_hook(self._labels),
            self.student.discriminator.register_forward_pre_hook(self._targets),
        ]
        return self

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.features = self.adapted = self.last_logits = self.last_target_labels = None

    def _features(self, module, inputs, output):
        if self.student.training:
            self.features = output.detach()

    def _adapted(self, module, inputs, output):
        if self.student.training:
            self.adapted = output.detach()

    def _labels(self, module, inputs, output):
        if self.student.training:
            self.last_target_labels = output[2].detach()

    @torch.no_grad()
    def targets(self, features, adapted, perturbed):
        batch = features.shape[0]
        if perturbed.shape[0] != 2*batch:
            raise RuntimeError('Expected original feature-space batch duplication')
        self.parts.eval()
        scores = []
        for start in range(0, perturbed.shape[0], self.chunk):
            end = min(start+self.chunk, perturbed.shape[0])
            indices = torch.arange(start, end, device=features.device) % batch
            # Same sampled perturbation, reconstructed from student features.
            delta = perturbed[start:end].detach() - adapted.index_select(0, indices)
            teacher_adapted = self.parts['adaptor'](features.index_select(0, indices))
            teacher_input = teacher_adapted + delta
            _, score = self.parts['discriminator'](teacher_input)
            scores.append(score.detach())
            del delta, teacher_adapted, teacher_input, score
        return torch.cat(scores)

    def _targets(self, module, inputs):
        if not self.student.training:
            return
        if self.features is None or self.adapted is None:
            raise RuntimeError('Missing shared frozen backbone output')
        self.last_logits = self.targets(self.features, self.adapted, inputs[0])
        self.features = self.adapted = None

    def loss(self, student_logits):
        if self.last_logits is None:
            raise RuntimeError('Teacher did not produce targets')
        teacher_logits = self.last_logits
        value = LOSS_WEIGHT * bernoulli_kl(student_logits, teacher_logits)
        self.epoch_values.append(float(value.detach()))
        if self.last_target_labels is not None:
            agreement = ((teacher_logits >= 0) == (self.last_target_labels > 0)).float().mean()
            self.target_agreement.append(float(agreement))
        self.last_logits = self.last_target_labels = None
        return value

    def epoch_report(self):
        result = {
            'weighted_kd_loss_mean': sum(self.epoch_values)/len(self.epoch_values) if self.epoch_values else None,
            'teacher_synthetic_label_agreement': sum(self.target_agreement)/len(self.target_agreement) if self.target_agreement else None,
        }
        self.epoch_values.clear()
        self.target_agreement.clear()
        return result

    def metadata(self):
        return {'enabled':True,'teacher_checkpoint':self.checkpoint,
                'teacher_checkpoint_sha256':self.checkpoint_sha256,
                'loss':'T^2 * Bernoulli KL(teacher/T || student/T)',
                'weight':LOSS_WEIGHT,'temperature':TEMPERATURE,
                'teacher_inference_chunk':self.chunk,'student_train_batch':32,
                'targets':'Teacher own trained adaptor and discriminator; shared identical frozen ImageNet extractor; matched synthetic perturbations',
                'inference':'Teacher discarded, architecture identical to head_dw128_v1',
                'selection':'Fixed hyperparameters before any new test evaluation'}
