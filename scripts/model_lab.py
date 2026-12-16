"""Model Lab: compare ML models, ensembles, rule baselines and signal families.

    python scripts/model_lab.py run ridge        # one walk-forward per model (cached in data/lab/)
    python scripts/model_lab.py build            # ensembles, simulations, stats -> site/data/lab.json

Every model uses the same features, labels, refit cadence, pricing step and costs, so differences
come from the model alone. Design choices are made on the research period; holdout numbers are
reported for information only.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings

import pandas as pd

from quantlab.config import ROOT, load_config
from quantlab.model.walkforward import run_walkforward
from quantlab.pipeline import load_inputs

LAB = ROOT / "data" / "lab"
MODELS = ["ridge", "logistic", "rf", "lgbm", "mlp"]


def cmd_run(model: str, refresh: bool) -> None:
    warnings.filterwarnings("ignore")
    cfg = load_config()
    cfg["model"]["kind"] = model
    panel, fs, y = load_inputs(cfg, refresh=refresh)
    sessions = panel.index
    start = sessions[max(0, sessions.searchsorted(pd.Timestamp(cfg["evaluation"]["research_start"])) - 260)]
    t0 = time.time()
    wf = run_walkforward(fs, y, cfg, start=str(start.date()), verbose=True)
    LAB.mkdir(parents=True, exist_ok=True)
    out = wf.family_preds.copy()
    out["combined"] = wf.combined
    out["conviction"] = wf.conviction
    out.to_parquet(LAB / f"{model}.parquet")
    wf.weights_history.to_parquet(LAB / f"{model}_family_weights.parquet")
    print(f"{model}: {len(wf.combined)} rows in {time.time() - t0:.0f}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("model", choices=MODELS)
    r.add_argument("--refresh", action="store_true")
    sub.add_parser("build")
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args.model, args.refresh)
    else:
        from quantlab.lab.build import build_lab

        build_lab()
    return 0


if __name__ == "__main__":
    sys.exit(main())
