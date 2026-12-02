"""Portable entry point; never trains unless an experiment script is requested."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
COMMIT = '61e41b96fb7b80166fd58bb394bbf4d80eedff01'


def check():
    repo = ROOT / 'upstream/SuperSimpleNet'
    head = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(repo), 'diff', '--name-only'], text=True).strip()
    if head != COMMIT or dirty:
        raise RuntimeError('Pinned upstream differs. Use a clean, separate checkout.')
    versions = {name: importlib.metadata.version(name) for name in
                ['torch', 'torchvision', 'numpy', 'anomalib', 'torchmetrics', 'pytorch-lightning']}
    print(json.dumps({'upstream_commit': head, 'versions': versions, 'training_started': False}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    p.add_argument('--cpu', action='store_true', help='Hide GPUs for CPU metrics/tests.')
    p.add_argument('--gpu-index', type=int, default=int(os.environ.get('IOT_GPU_INDEX', '2')))
    p.add_argument('script', nargs='?')
    p.add_argument('arguments', nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.check:
        check()
        return 0
    if not a.script:
        p.error('Specify an experiment script, or use --check.')
    script = (ROOT / a.script).resolve()
    if not script.is_relative_to(ROOT) or script.suffix != '.py' or not script.is_file():
        p.error('Script must be an existing Python file inside this repository.')
    if not sys.platform.startswith('linux'):
        p.error('Experiment workers require Linux; documentation checks work on Windows.')
    policy_path = ROOT / 'reports/resource_policy.json'
    if not policy_path.is_file():
        p.error('First run python tools/setup_project.py.')
    policy = json.loads(policy_path.read_text())
    if policy.get('train_batch_overrides') or policy.get('eval_batch') != 32:
        p.error('This portfolio uses batch 32 without training batch overrides.')
    env = os.environ.copy()
    env.update(IOT_KCI_ROOT=str(ROOT), IOT_GPU_INDEX=str(a.gpu_index),
               TORCH_HOME=str(ROOT / 'cache/torch'), MPLBACKEND='Agg',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    if a.cpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    else:
        free = int(subprocess.check_output([
            'nvidia-smi', '-i', str(a.gpu_index), '--query-gpu=memory.free',
            '--format=csv,noheader,nounits'], text=True).strip())
        required = int(policy['minimum_free_mib_to_start'])
        if free < required:
            p.error(f'GPU {a.gpu_index}: {free} MiB free, need {required}. Retry later; batch is not reduced.')
        env['CUDA_VISIBLE_DEVICES'] = str(a.gpu_index)
    return subprocess.call([sys.executable, str(script), *a.arguments], cwd=ROOT, env=env)


if __name__ == '__main__':
    raise SystemExit(main())
