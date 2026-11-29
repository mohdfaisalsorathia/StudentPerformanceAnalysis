"""Deploy a candidate model after quality gate verification, or rollback."""
import argparse
import json

from student_perf.deployment import deploy, rollback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', default=None)
    parser.add_argument('--baseline', default=None)
    parser.add_argument('--data', default=None)
    parser.add_argument('--directory', default=None)
    parser.add_argument('--rollback', action='store_true')
    args = parser.parse_args()

    if args.rollback:
        manifest = rollback(args.directory)
    else:
        manifest = deploy(
            candidate_path=args.candidate,
            data_path=args.data,
            directory=args.directory,
            baseline_path=args.baseline,
        )
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
