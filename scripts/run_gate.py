"""Run the quality gate comparing candidate against champion/baseline."""
import argparse
import json
import joblib
import pandas as pd

from student_perf.cleaning import clean_data, stratified_split
from student_perf.config import ROOT, load_config
from student_perf.features import add_features
from student_perf.gate import check_gate, evaluate_bundle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', default='models/candidate.joblib')
    parser.add_argument('--champion', default='models/baseline.joblib')
    parser.add_argument('--data', default='data/student_performance.csv')
    parser.add_argument('--output', default='models/metrics_summary.json')
    args = parser.parse_args()

    config = load_config()
    raw = pd.read_csv(ROOT / args.data)
    frame = add_features(clean_data(raw), config)
    _, validation, _ = stratified_split(frame, config)

    candidate = joblib.load(ROOT / args.candidate)
    champion = joblib.load(ROOT / args.champion)
    cand_scores = evaluate_bundle(candidate, validation, config)
    champ_scores = evaluate_bundle(champion, validation, config)
    passed, reasons = check_gate(cand_scores, champ_scores, config)

    report = {
        'passed': passed,
        'reasons': reasons,
        'candidate': cand_scores,
        'champion': champ_scores,
    }
    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
