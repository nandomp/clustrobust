#!/usr/bin/env python3
"""(Re)compute dataset meta-features without rerunning the robustness battery.

Because robustness results do not depend on meta-features, you can upgrade the
dataset description and re-train the predictor without repeating the expensive
run. Rebuild the same datasets a config defines, compute features, write a parquet.

    python scripts/metafeatures.py --config config/medium.yaml --out results_medium/metafeatures_plus.parquet --extended --probes
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clustrobust import metafeatures as mf  # noqa: E402
from clustrobust.datasets import build_datasets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, help="output parquet path")
    ap.add_argument("--extended", action="store_true", help="extended feature set")
    ap.add_argument("--probes", action="store_true", help="add cheap perturbation probes")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    datasets = build_datasets(cfg.get("datasets", {}))
    level = "extended" if args.extended else "basic"
    rows = []
    for i, ds in enumerate(datasets, 1):
        try:
            row = {"dataset": ds.name, "source": ds.source}
            row.update(mf.extract(ds.X, ds.y, level=level, probes=args.probes))
            rows.append(row)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] {ds.name}: {e}")
        if i % 10 == 0:
            print(f"  {i}/{len(datasets)} datasets")
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out)
    print(f"[done] {len(df)} rows, {df.shape[1]-2} features -> {args.out}")


if __name__ == "__main__":
    main()
