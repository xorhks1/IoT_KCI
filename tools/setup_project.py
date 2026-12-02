"""Prepare directories and the pinned original implementation, without training."""
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
COMMIT = '61e41b96fb7b80166fd58bb394bbf4d80eedff01'
REPO = ROOT / 'upstream/SuperSimpleNet'


def main():
    for name in ['upstream', 'datasets', 'runs', 'reports', 'logs', 'cache/torch']:
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    if not REPO.exists():
        subprocess.run(['git', 'clone', 'https://github.com/blaz-r/SuperSimpleNet.git', str(REPO)], check=True)
        subprocess.run(['git', '-C', str(REPO), 'checkout', '--detach', COMMIT], check=True)
    actual = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(REPO), 'diff', '--name-only'], text=True).strip()
    if actual != COMMIT or dirty:
        raise RuntimeError('Existing upstream checkout differs; it was not overwritten.')
    policy = ROOT / 'reports/resource_policy.json'
    if not policy.exists():
        shutil.copyfile(ROOT / 'config/resource_policy.json', policy)
    print(json.dumps({'upstream_commit': actual, 'training_started': False, 'data_downloaded': False}, indent=2))


if __name__ == '__main__':
    main()
