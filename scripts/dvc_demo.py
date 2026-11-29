"""Safe DVC dataset versioning and restoration verification in an isolated temp folder."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from student_perf.config import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/student_performance.csv')
    parser.add_argument('--output', default='models/ci/dvc_demo.json')
    args = parser.parse_args()

    src = ROOT / args.data
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / 'repo'
        store = Path(tmp) / 'store'
        work.mkdir()
        store.mkdir()
        (work / 'data').mkdir()
        target = work / 'data/student_performance.csv'
        shutil.copy2(src, target)
        original_bytes = target.read_bytes()

        dvc_bin = str(Path(sys.executable).parent / ('dvc.exe' if sys.platform == 'win32' else 'dvc'))
        for cmd in [
            ['git', 'init'],
            [dvc_bin, 'init'],
            [dvc_bin, 'remote', 'add', '-d', 'localstore', str(store)],
            [dvc_bin, 'add', 'data/student_performance.csv'],
            [dvc_bin, 'push'],
        ]:
            subprocess.run(cmd, cwd=work, check=True)

        target.write_text('corrupted,header\n1,2\n', encoding='utf-8')
        subprocess.run([dvc_bin, 'checkout', '--force'], cwd=work, check=True)
        restored = target.read_bytes() == original_bytes

    report = {'dvc_restored_exact_bytes': restored}
    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    assert restored, 'DVC restore did not match original bytes!'
    print('DVC verification passed.')


if __name__ == '__main__':
    main()
