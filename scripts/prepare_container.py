"""Stage a checked model release into .container/ for Docker build."""
import argparse
import shutil

from student_perf.config import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', default='models/deployed')
    parser.add_argument('--data', default='data/student_performance.csv')
    args = parser.parse_args()

    stage = ROOT / '.container'
    if stage.exists():
        shutil.rmtree(stage)
    (stage / 'models/deployed').mkdir(parents=True, exist_ok=True)
    (stage / 'data').mkdir(parents=True, exist_ok=True)

    src_dir = ROOT / args.directory
    for item in src_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, stage / 'models/deployed' / item.name)
    shutil.copy2(ROOT / args.data, stage / 'data/student_performance.csv')
    print(f'Staged {src_dir} into {stage}')


if __name__ == '__main__':
    main()
