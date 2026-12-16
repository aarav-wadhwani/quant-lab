"""Daily after-close run. Scheduled by .github/workflows/daily.yml.

    python scripts/daily_run.py            # paper orders if ALPACA_* keys are set, else dry run
    python scripts/daily_run.py --dry-run  # never place orders
"""

from __future__ import annotations

import argparse
import json
import sys

from quantlab.config import load_config
from quantlab.data.calendar import is_trading_day
from quantlab.live.runner import run_daily


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="run even if today is not a trading day (no orders)")
    ap.add_argument("--config")
    args = ap.parse_args()
    if not is_trading_day() and not args.force:
        print("Market closed today: nothing to do.")
        return 0
    cfg = load_config(args.config)
    latest = run_daily(cfg, dry_run=args.dry_run or args.force, require_today=not args.force)
    print(json.dumps({k: latest[k] for k in ["date", "mode", "regime", "targets", "family_weights"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
