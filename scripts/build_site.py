"""Builds the static GitHub Pages dashboard in site/ from live/ and reports/.

The live (forward-only) record and the backtests are separate sections and are never joined into
one curve.
"""

from __future__ import annotations

import html
import json
import shutil
from datetime import UTC, datetime

import pandas as pd

from quantlab.config import ROOT

SITE = ROOT / "site"
LIVE = ROOT / "live"
REPORTS = ROOT / "reports"

PCT = {"Total return", "CAGR", "Volatility", "Max drawdown", "Alpha vs SPY", "Tracking error",
       "Excess CAGR vs SPY", "Turnover (annual, one-way)", "Cost drag (annual)"}


def fmt(metric: str, v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    return f"{v:.1%}" if metric in PCT else f"{v:.2f}"


def live_series() -> tuple[str, list[dict]]:
    acct = LIVE / "account_nav.csv"
    if acct.exists():
        a = pd.read_csv(acct)
        if len(a) >= 2:
            return "Alpaca paper account", [
                {"date": d, "strategy": 100 * e / a["equity"].iloc[0], "spy": 100 * s / a["spy_close"].iloc[0]}
                for d, e, s in zip(a["date"], a["equity"], a["spy_close"], strict=True)
            ]
    sh = LIVE / "shadow_nav.csv"
    if sh.exists():
        s = pd.read_csv(sh)
        if len(s):
            return "Shadow book (logged targets, backtest fill rules)", [
                {"date": d, "strategy": a, "spy": b}
                for d, a, b in zip(s["date"], s["strategy_index"], s["spy_index"], strict=True)
            ]
    return "", []


def v2_section() -> str:
    """Forward paper track of the frozen research v2 130/30 strategy (live/v2)."""
    d = LIVE / "v2"
    if not (d / "latest.json").exists():
        return ("<p class='muted'>Starts with the first scheduled run of the <code>v2-paper</code> workflow. "
                "Shadow book first; a separate whole-share Alpaca paper account once its keys are set.</p>")
    lt = json.loads((d / "latest.json").read_text())
    parts = [f"<p class='muted'>Frozen config <code>{html.escape(lt['frozen_trial'])}</code> "
             f"(research only: 130/30, beta held at 1). Mode: <b>{html.escape(lt['mode'])}</b>. As of {lt['date']}; "
             f"next rebalance in {lt['next_rebalance_in']} session(s). Long {lt['gross_long']:.0%}, short "
             f"{lt['gross_short']:.0%}, beta {lt['beta']:.2f}.</p>"]
    for fname, label in [("nav.csv", "Paper account"), ("shadow_nav.csv", "Shadow book (logged targets, backtest fill rules)")]:
        p = d / fname
        if not p.exists():
            continue
        s = pd.read_csv(p)
        if fname == "nav.csv":
            if len(s) < 2:
                continue
            strat, spy = s["equity"].iloc[-1] / s["equity"].iloc[0] - 1, s["spy_close"].iloc[-1] / s["spy_close"].iloc[0] - 1
        else:
            if not len(s):
                continue
            strat, spy = s["strategy_index"].iloc[-1] / 100 - 1, s["spy_index"].iloc[-1] / 100 - 1
        parts.append(f"<p>{label}: <b>{strat:+.2%}</b> vs SPY {spy:+.2%} over {len(s)} sessions since {s['date'].iloc[0]}.</p>")
    st = lt.get("stop_rules") or {}
    if st.get("stop"):
        parts.append("<p><span class='badge fail'>STOP RULE HIT</span> The pre-registered stop rule has triggered; the track should be halted and reviewed.</p>")
    rows = "".join(f"<tr><td>{k}</td><td>{v:+.1%}</td></tr>" for k, v in lt["targets"].items())
    parts.append(f"<div class='scroll'><table><thead><tr><th>ETF</th><th>Target weight</th></tr></thead><tbody>{rows}</tbody></table></div>")
    parts.append("<p class='note'>Forward-only record, never back-filled. One year of data cannot confirm an edge this size; "
                 "see the forward-test rules in docs/research/preregistration.md.</p>")
    return "".join(parts)


def backtest_section(name: str) -> str:
    p = REPORTS / name / "summary.json"
    if not p.exists():
        return f"<p class='muted'>No {name} backtest yet.</p>"
    s = json.loads(p.read_text())
    cols = list(s["stats"])
    metrics = list(s["stats"][cols[0]])
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = "".join(
        f"<tr><td>{html.escape(m)}</td>" + "".join(f"<td>{fmt(m, s['stats'][c].get(m))}</td>" for c in cols) + "</tr>"
        for m in metrics
    )
    gates = "".join(
        f"<li><span class='badge {'pass' if ok else 'fail'}'>{'PASS' if ok else 'FAIL'}</span> {html.escape(g)}</li>"
        for g, ok in s["gates"].items()
    )
    img_dir = SITE / "img" / name
    imgs = ""
    for png in ["equity.png", "excess_vs_spy.png"]:
        src = REPORTS / name / png
        if src.exists():
            img_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, img_dir / png)
            imgs += f"<img src='img/{name}/{png}' alt='{name} {png[:-4]} chart' loading='lazy'>"
    return (f"<p class='muted'>{s['start']} to {s['end']}. Backtest, after costs.</p>"
            f"<div class='scroll'><table><thead><tr><th>Metric</th>{head}</tr></thead><tbody>{body}</tbody></table></div>"
            f"<ul class='gates'>{gates}</ul>{imgs}")


def main() -> None:
    SITE.mkdir(exist_ok=True)
    latest = json.loads((LIVE / "latest.json").read_text()) if (LIVE / "latest.json").exists() else {}
    source, series = live_series()
    targets = latest.get("targets", {})
    score = latest.get("scorecard", [])
    tgt_rows = "".join(f"<tr><td>{k}</td><td>{v:.1%}</td></tr>" for k, v in targets.items())
    sc_rows = "".join(
        f"<tr><td>{r['ticker']}</td><td>{r['conviction']:.0f}</td><td>{r['mu_bps']:.1f}</td>"
        f"<td>{r['hurdle_bps']:.1f}</td><td>{r['score']:.3f}</td><td>{r['weight']:.1%}</td></tr>"
        for r in score
    )
    fam = " · ".join(f"{k} {v:.2f}" for k, v in latest.get("family_weights", {}).items())
    if len(series) >= 2:
        last = series[-1]
        live_note = (f"{source}. {len(series)} sessions since {series[0]['date']}. "
                     f"Strategy {last['strategy'] - 100:+.1f}% vs SPY {last['spy'] - 100:+.1f}%.")
    else:
        live_note = ("The forward record starts with the first logged targets and gets its first point "
                     "once those positions have been held for a session.")
    page = TEMPLATE.format(
        updated=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        asof=latest.get("date", "n/a"),
        mode=html.escape(latest.get("mode", "n/a")),
        regime=latest.get("regime", "n/a"),
        live_note=html.escape(live_note),
        series=json.dumps(series),
        tgt_rows=tgt_rows or "<tr><td colspan=2>No run yet</td></tr>",
        sc_rows=sc_rows or "<tr><td colspan=6>No run yet</td></tr>",
        fam=html.escape(fam),
        research=backtest_section("research"),
        v2=v2_section(),
        holdout=backtest_section("holdout"),
    )
    (SITE / "index.html").write_text(page)
    (SITE / ".nojekyll").write_text("")
    print(f"wrote {SITE / 'index.html'}")


TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>quant-lab: daily walk-forward ETF strategy vs SPY</title>
<style>
:root {{ color-scheme: light; --bg:#ffffff; --ink:#191919; --ink2:#666666; --rule:#e6e6e6; --panel:#f7f7f7;
  --s1:#257de0; --s2:#f47230; --good:#0aac23; --bad:#dc3c3d; }}
@media (prefers-color-scheme: dark) {{ :root {{ color-scheme: dark; --bg:#191919; --ink:#efefef; --ink2:#9c9c9c;
  --rule:#333333; --panel:#222222; --s1:#338ced; --s2:#e76624; }} }}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; }}
main {{ max-width: 980px; margin: 0 auto; padding: 40px 20px 80px; }}
h1 {{ font-size: 30px; margin: 0 0 6px; letter-spacing: -0.01em; }}
h2 {{ font-size: 19px; margin: 44px 0 10px; padding-top: 18px; border-top: 1px solid var(--rule); }}
.muted, .note {{ color: var(--ink2); }}
.note {{ font-size: 13px; }}
.chips span {{ display:inline-block; margin: 6px 8px 0 0; padding: 3px 10px; border-radius: 999px; background: var(--panel); font-size: 13px; }}
table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 14px; }}
th, td {{ text-align: right; padding: 6px 10px; border-bottom: 1px solid var(--rule); white-space: nowrap; }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ color: var(--ink2); font-weight: 600; }}
.scroll {{ overflow-x: auto; }}
.grid {{ display:grid; grid-template-columns: 1fr 2fr; gap: 28px; }}
@media (max-width: 760px) {{ .grid {{ grid-template-columns: 1fr; }} }}
img {{ width: 100%; margin-top: 16px; border: 1px solid var(--rule); border-radius: 6px; background:#fff; }}
.gates {{ list-style: none; padding: 0; }}
.badge {{ display:inline-block; min-width: 44px; text-align:center; font-size: 12px; font-weight: 700; border-radius: 4px; padding: 1px 6px; margin-right: 6px; color:#fff; }}
.badge.pass {{ background: var(--good); }} .badge.fail {{ background: var(--bad); }}
#chart {{ position: relative; }}
#chart svg {{ width: 100%; height: 300px; display:block; }}
#tip {{ position:absolute; pointer-events:none; background: var(--bg); border:1px solid var(--rule); border-radius:6px; padding:6px 10px; font-size:13px; display:none; box-shadow: 0 2px 8px rgba(0,0,0,.08); }}
.legend span {{ margin-right: 16px; font-size: 13px; }}
.cta {{ margin: 14px 0 4px; }} .cta a {{ display:inline-block; background: var(--s1); color:#fff; text-decoration:none; padding: 7px 14px; border-radius: 8px; font-weight: 600; margin-right: 10px; }}
.legend i {{ display:inline-block; width: 14px; height: 2px; vertical-align: middle; margin-right: 6px; }}
</style>
</head>
<body>
<main>
<h1>quant-lab</h1>
<p class="muted">A daily walk-forward model on 23 liquid ETFs. 65% SPY core, 35% tactical sleeve, retrained every evening, paper traded at the next open. The question it answers honestly: does the sleeve beat just holding SPY?</p>
<p class="cta"><a href="lab.html">Open the Model Lab →</a> <span class="muted">Compare models, ensembles, rules and signal families at 1, 5 and 21-day horizons; build your own blend with sliders.</span></p>
<p class="cta"><a href="methods.html">Read the methods →</a> <span class="muted">The math behind every model, weight, cost and metric.</span></p>
<p class="cta"><a href="insights.html">See the insights →</a> <span class="muted">Thirteen things the research found that cut against intuition.</span></p>
<div class="chips"><span>As of {asof}</span><span>Mode: {mode}</span><span>Regime: {regime}</span><span>Updated {updated}</span></div>

<h2>Live record (forward only)</h2>
<p class="muted">{live_note}</p>
<div class="legend"><span><i style="background:var(--s1)"></i>Strategy</span><span><i style="background:var(--s2)"></i>SPY</span></div>
<div id="chart"><svg role="img" aria-label="Live strategy vs SPY, indexed to 100"></svg><div id="tip"></div></div>
<p class="note">Never stitched to backtest results. Indexed to 100 at the first logged session.</p>

<h2>Tomorrow's portfolio</h2>
<div class="grid">
<div><table><thead><tr><th>ETF</th><th>Target</th></tr></thead><tbody>{tgt_rows}</tbody></table></div>
<div class="scroll"><table><thead><tr><th>Sleeve candidate</th><th>Conviction</th><th>Exp. bps/day</th><th>Hurdle bps</th><th>Edge / risk</th><th>Weight</th></tr></thead><tbody>{sc_rows}</tbody></table></div>
</div>
<p class="note">Family weights: {fam}. Conviction 50 means no view. A sleeve position needs expected return above its hurdle (trading cost plus a charge for risk that overlaps the SPY core).</p>

<h2>Research track: v2 130/30 (separate paper book)</h2>
{v2}

<h2>Backtest: research period</h2>
<p class="note">The only period used for design decisions.</p>
{research}

<h2>Backtest: holdout</h2>
<p class="note">Evaluated once, with pass/fail gates fixed beforehand.</p>
{holdout}

<h2>Method</h2>
<p class="muted">Six signal families (momentum, volatility, volume, cross-asset, macro, curve) each get their own ridge model, refit daily on a rolling 504-session window with VIF pruning. Family weights are reset every 10 sessions from trailing out-of-sample rank IC, and the blend becomes a 0 to 100 conviction score. Expected returns are then priced against risk: a name must clear trading cost plus a charge for correlation with the core, and positions are sized inverse-volatility with a 10% cap. Source and tests: <a href="https://github.com/aarav-wadhwani/quant-lab">github.com/aarav-wadhwani/quant-lab</a>.</p>
<p class="note">Research project, not investment advice. Paper trading only.</p>
</main>
<script>
(function() {{
  const data = {series};
  const svg = document.querySelector('#chart svg'), tip = document.getElementById('tip');
  if (data.length < 2) {{ svg.style.height = '60px'; svg.innerHTML = '<text x="0" y="30" fill="currentColor" opacity=".6" font-size="13">Waiting for the first full session of forward data.</text>'; return; }}
  const W = svg.clientWidth || 900, H = 300, L = 44, R = 12, T = 10, B = 26;
  svg.setAttribute('viewBox', `0 0 ${{W}} ${{H}}`);
  const vals = data.flatMap(d => [d.strategy, d.spy]);
  let lo = Math.min(...vals), hi = Math.max(...vals); const pad = (hi - lo) * 0.1 || 1; lo -= pad; hi += pad;
  const x = i => L + (W - L - R) * i / (data.length - 1), y = v => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
  const css = getComputedStyle(document.documentElement);
  let g = '';
  for (let k = 0; k <= 4; k++) {{ const v = lo + (hi - lo) * k / 4; g += `<line x1="${{L}}" x2="${{W-R}}" y1="${{y(v)}}" y2="${{y(v)}}" stroke="var(--rule)"/><text x="${{L-6}}" y="${{y(v)+4}}" text-anchor="end" font-size="11" fill="var(--ink2)">${{v.toFixed(1)}}</text>`; }}
  g += `<text x="${{L}}" y="${{H-6}}" font-size="11" fill="var(--ink2)">${{data[0].date}}</text><text x="${{W-R}}" y="${{H-6}}" text-anchor="end" font-size="11" fill="var(--ink2)">${{data[data.length-1].date}}</text>`;
  const path = key => 'M' + data.map((d, i) => `${{x(i).toFixed(1)}},${{y(d[key]).toFixed(1)}}`).join('L');
  g += `<path d="${{path('spy')}}" fill="none" stroke="var(--s2)" stroke-width="2"/><path d="${{path('strategy')}}" fill="none" stroke="var(--s1)" stroke-width="2"/>`;
  g += `<line id="cross" y1="${{T}}" y2="${{H-B}}" stroke="var(--ink2)" stroke-dasharray="3 3" visibility="hidden"/><rect x="${{L}}" y="0" width="${{W-L-R}}" height="${{H}}" fill="transparent" id="hit"/>`;
  svg.innerHTML = g;
  const cross = svg.querySelector('#cross');
  svg.querySelector('#hit').addEventListener('mousemove', e => {{
    const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * W / r.width;
    const i = Math.max(0, Math.min(data.length - 1, Math.round((px - L) / (W - L - R) * (data.length - 1))));
    const d = data[i]; cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
    tip.innerHTML = `<b>${{d.date}}</b><br>Strategy ${{d.strategy.toFixed(2)}}<br>SPY ${{d.spy.toFixed(2)}}`;
    tip.style.display = 'block'; tip.style.left = Math.min(r.width - 150, x(i) * r.width / W + 12) + 'px'; tip.style.top = '12px';
  }});
  svg.querySelector('#hit').addEventListener('mouseleave', () => {{ tip.style.display = 'none'; cross.setAttribute('visibility', 'hidden'); }});
}})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
