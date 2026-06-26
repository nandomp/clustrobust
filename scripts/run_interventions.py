#!/usr/bin/env python3
"""Run the Experiment 4 intervention experiment.

    python scripts/run_interventions.py --config config/interventions.yaml
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clustrobust import interventions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-jobs", type=int, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.out:
        cfg["out_dir"] = args.out
    if args.n_jobs is not None:
        cfg["n_jobs"] = args.n_jobs
    interventions.run_interventions(cfg)


if __name__ == "__main__":
    main()
