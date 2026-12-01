"""Benchmark: how well do PCA, TCL and the interventional contrastive learner recover
the latent causal variables, and what happens when the assumptions break?

Usage:  python scripts/run_benchmark.py --seeds 3            (about 30-40 min on a laptop CPU)
        python scripts/run_benchmark.py --seeds 1 --quick    (smoke test, ~1 min)
Writes results/benchmark.csv and results/summary.md.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ccp.data import SCMConfig, generate  # noqa: E402
from ccp.metrics import intervention_target_accuracy, mcc, r2_linear  # noqa: E402
from ccp.models import MODELS  # noqa: E402

SETTINGS = {
    "default (assumptions hold)": {},
    "two targets per intervention": {"targets_per_intervention": 2},
    "one latent never intervened": {"skip_nodes": 1},
    "nonlinear causal mechanisms": {"nonlinear_scm": True},
    "soft interventions": {"intervention": "soft"},
    "autocorrelated noise (AR 0.9)": {"ar_coef": 0.9},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="few training steps, for smoke tests")
    ap.add_argument("--settings", nargs="*", default=None, help="subset of setting names")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    steps = 300 if args.quick else None
    names = args.settings or list(SETTINGS)
    rows = []
    for name in names:
        for seed in range(args.seeds):
            cfg = SCMConfig(seed=seed, **SETTINGS[name])
            data = generate(cfg)
            for model_name, cls in MODELS.items():
                kw = {"seed": seed}
                if steps and model_name != "pca":
                    kw["steps"] = steps
                t0 = time.time()
                h = cls(cfg.d, **kw).fit(data["x"], data["env"]).transform(data["x"])
                row = {
                    "setting": name, "seed": seed, "model": model_name,
                    "mcc": mcc(data["z"], h)[0], "r2": r2_linear(data["z"], h),
                    "target_acc": intervention_target_accuracy(data["z"], h, data["env"], data["targets"]),
                    "seconds": time.time() - t0,
                }
                rows.append(row)
                print(f"{name:32s} seed={seed} {model_name:15s} MCC={row['mcc']:.3f} "
                      f"R2={row['r2']:.3f} target={row['target_acc']:.2f} ({row['seconds']:.0f}s)", flush=True)
    with open(os.path.join(args.out, "benchmark.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| Setting | Model | MCC | R² | Target accuracy |", "|---|---|---|---|---|"]
    for name in names:
        for model_name in MODELS:
            r = [x for x in rows if x["setting"] == name and x["model"] == model_name]
            f = lambda k: f"{np.mean([x[k] for x in r]):.2f} ± {np.std([x[k] for x in r]):.2f}"
            lines.append(f"| {name} | {model_name} | {f('mcc')} | {f('r2')} | {f('target_acc')} |")
    summary = "\n".join(lines) + f"\n\nMean ± std over {args.seeds} seed(s).\n"
    open(os.path.join(args.out, "summary.md"), "w").write(summary)
    print("\n" + summary)


if __name__ == "__main__":
    main()
