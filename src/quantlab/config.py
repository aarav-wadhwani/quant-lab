"""Config loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_CONFIG) as f:
        return yaml.safe_load(f)


def universe(cfg: dict[str, Any]) -> list[str]:
    u = cfg["universe"]
    tickers = [u["benchmark"], *u["equity_index"], *u["sectors"], *u["bonds"], *u["commodities"]]
    return list(dict.fromkeys(tickers))


def asset_class(cfg: dict[str, Any]) -> dict[str, str]:
    u = cfg["universe"]
    out = {u["benchmark"]: "equity"}
    for key, cls in [("equity_index", "equity"), ("sectors", "equity"), ("bonds", "bond"), ("commodities", "commodity")]:
        for t in u[key]:
            out[t] = cls
    return out


def sleeve_universe(cfg: dict[str, Any]) -> list[str]:
    core = cfg["universe"]["core"]
    return [t for t in universe(cfg) if t != core]
