"""Model Lab: compare ML models, ensembles, rule baselines and signal families.

    python scripts/model_lab.py run ridge        # one walk-forward per model (cached in data/lab/)
    python scripts/model_lab.py build            # ensembles, simulations, stats -> site/data/lab.json
    python scripts/model_lab.py run lgbm --horizon 21   # other horizons: 1 and 21 sessions (data/lab/h21/)
    python scripts/model_lab.py build --horizon 21      # -> site/data/lab_h21.json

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

from quantlab.config import load_config
from quantlab.lab.build import HORIZONS, horizon_cfg, lab_dir
from quantlab.model.walkforward import run_walkforward
from quantlab.pipeline import load_inputs

MODELS = ["ridge", "logistic", "rf", "lgbm", "mlp"]


def cmd_run(model: str, refresh: bool, h: int = 5) -> None:
    warnings.filterwarnings("ignore")
    cfg = horizon_cfg(load_config(), h)
    LAB = lab_dir(h)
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
    print(f"{model} h={h}: {len(wf.combined)} rows in {time.time() - t0:.0f}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("model", choices=MODELS)
    r.add_argument("--refresh", action="store_true")
    r.add_argument("--horizon", type=int, default=5, choices=HORIZONS)
    bp = sub.add_parser("build")
    bp.add_argument("--horizon", type=int, default=5, choices=HORIZONS)
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args.model, args.refresh, args.horizon)
    else:
        from quantlab.lab.build import build_lab

        build_lab(args.horizon)
    return 0


if __name__ == "__main__":
    sys.exit(main())
