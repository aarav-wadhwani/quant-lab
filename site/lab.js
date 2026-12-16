/* quant-lab Model Lab. Vanilla JS, no dependencies. Data: data/lab.json (built by scripts/model_lab.py). */
(async function () {
  "use strict";
  const A = 252;
  const H = ["1", "21"].includes(new URLSearchParams(location.search).get("h")) ? new URLSearchParams(location.search).get("h") : "5";
  const D = await (await fetch(H === "5" ? "data/lab.json" : `data/lab_h${H}.json`)).json();
  const HZ = await fetch("data/lab_horizons.json").then(r => (r.ok ? r.json() : null)).catch(() => null);
  const dates = D.dates, N = dates.length;
  const S = D.strategies;
  const keys = Object.keys(S);
  const sleeveKeys = keys.filter(k => S[k].group !== "standalone");
  const SLIDER_GROUPS = [
    ["Models", keys.filter(k => S[k].group === "model")],
    ["Prebuilt ensembles", keys.filter(k => S[k].group === "ensemble")],
    ["Rules (no learning)", keys.filter(k => S[k].group === "rule")],
    ["Signal families (LightGBM)", keys.filter(k => S[k].group === "family")],
    ["Firm-style (research v2)", keys.filter(k => S[k].group === "firm")],
    ["Baseline", ["naive"]],
  ];
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const pct = (v, d = 1) => (v == null || !isFinite(v)) ? "" : (v * 100).toFixed(d) + "%";
  const pp = (v, d = 1) => (v == null || !isFinite(v)) ? "" : (v >= 0 ? "+" : "") + (v * 100).toFixed(d) + "%";
  const num = (v, d = 2) => (v == null || !isFinite(v)) ? "" : v.toFixed(d);
  const $ = id => document.getElementById(id);

  // ---------------------------------------------------------------- state
  const st = {
    period: "research", core: D.core_weight, slip: D.base_slippage_bps,
    w: Object.fromEntries(sleeveKeys.map(k => [k, k === D.production ? 100 : 0])),
    selected: "spy", sortKey: "sharpe", sortAsc: false, scX: "vol",
  };
  const periodIdx = p => {
    if (p === "full") return [0, N];
    const [a, b] = D.periods[p];
    let i = 0; while (i < N && dates[i] < a) i++;
    let j = i; while (j < N && dates[j] <= b) j++;
    return [i, j];
  };
  const spyNet = Float64Array.from(S.spy.gross);

  // net returns of every strategy at the current slippage
  let NET = {};
  function computeNet() {
    const k = st.slip / D.base_slippage_bps;
    for (const key of keys) {
      const s = S[key], out = new Float64Array(N);
      for (let i = 0; i < N; i++) out[i] = s.gross[i] - (isFinite(k) ? s.slip[i] * k : 0) - s.half[i];
      NET[key] = out;
    }
  }
  function totalOf(key, c = st.core) {
    const n = NET[key];
    if (S[key].group === "standalone") return n;
    const out = new Float64Array(N);
    for (let i = 0; i < N; i++) out[i] = c * spyNet[i] + (1 - c) * n[i];
    return out;
  }
  function blendSleeve(w) {
    const ks = Object.keys(w).filter(k => w[k] > 0);
    const tot = ks.reduce((a, k) => a + w[k], 0);
    const out = new Float64Array(N);
    if (!tot) { out.set(NET.naive); return out; }
    for (const k of ks) { const n = NET[k], f = w[k] / tot; for (let i = 0; i < N; i++) out[i] += f * n[i]; }
    return out;
  }
  function blendTotal(w = st.w, c = st.core) {
    const sl = blendSleeve(w), out = new Float64Array(N);
    for (let i = 0; i < N; i++) out[i] = c * spyNet[i] + (1 - c) * sl[i];
    return out;
  }
  function blendCost(w = st.w, c = st.core) {   // daily cost and traded weight for the blend
    const ks = Object.keys(w).filter(k => w[k] > 0); const tot = ks.reduce((a, k) => a + w[k], 0) || 1;
    const k = st.slip / D.base_slippage_bps, cost = new Float64Array(N), traded = new Float64Array(N);
    for (const key of ks) { const s = S[key], f = (1 - c) * w[key] / tot;
      for (let i = 0; i < N; i++) { cost[i] += f * (s.slip[i] * k + s.half[i]); traded[i] += f * s.slip[i] / (D.base_slippage_bps / 1e4); } }
    return { cost, traded };
  }

  // ---------------------------------------------------------------- metrics
  function moments(x) {
    const n = x.length; let m = 0; for (const v of x) m += v; m /= n;
    let s2 = 0, s3 = 0, s4 = 0; for (const v of x) { const d = v - m; s2 += d * d; s3 += d * d * d; s4 += d * d * d * d; }
    const sd = Math.sqrt(s2 / (n - 1));
    return { m, sd, skew: (s3 / n) / Math.pow(s2 / n, 1.5), kurt: (s4 / n) / Math.pow(s2 / n, 2) };
  }
  function metrics(r, b, i0, i1) {
    const x = r.subarray(i0, i1), y = b.subarray(i0, i1), n = x.length;
    if (n < 30) return null;
    let eq = 1, peak = 1, mdd = 0, eqb = 1, up = 0, dn2 = 0, mean = 0;
    for (let i = 0; i < n; i++) { eq *= 1 + x[i]; eqb *= 1 + y[i]; peak = Math.max(peak, eq); mdd = Math.min(mdd, eq / peak - 1);
      if (x[i] > 0) up++; dn2 += Math.min(x[i], 0) ** 2; mean += x[i]; }
    mean /= n;
    const yrs = n / A, cagr = Math.pow(eq, 1 / yrs) - 1, cagrB = Math.pow(eqb, 1 / yrs) - 1;
    const mx = moments(x), my = moments(y);
    let cov = 0; for (let i = 0; i < n; i++) cov += (x[i] - mx.m) * (y[i] - my.m); cov /= (n - 1);
    const beta = my.sd > 0 ? cov / (my.sd * my.sd) : NaN;
    const ex = new Float64Array(n); for (let i = 0; i < n; i++) ex[i] = x[i] - y[i];
    const me = moments(ex);
    // months beating SPY
    let mWin = 0, mTot = 0, cm = null, ra = 1, rb = 1;   // months that differ from SPY by > 0.01%
    for (let i = i0; i <= i1; i++) {
      const mo = i < i1 ? dates[i].slice(0, 7) : null;
      if (mo !== cm) { if (cm !== null && Math.abs(ra - rb) > 1e-4) { mTot++; if (ra > rb) mWin++; } cm = mo; ra = 1; rb = 1; }
      if (i < i1) { ra *= 1 + r[i]; rb *= 1 + b[i]; }
    }
    return {
      total: eq - 1, cagr, excess: cagr - cagrB, vol: mx.sd * Math.sqrt(A),
      sharpe: mx.sd > 0 ? mx.m / mx.sd * Math.sqrt(A) : NaN,
      sortino: dn2 > 0 ? mean / Math.sqrt(dn2 / n) * Math.sqrt(A) : NaN,
      mdd, calmar: mdd < 0 ? cagr / -mdd : NaN, beta,
      alpha: (mx.m - beta * my.m) * A, te: me.sd * Math.sqrt(A),
      ir: me.sd > 1e-12 ? me.m / me.sd * Math.sqrt(A) : NaN,
      dayWin: up / n, monthBeat: mTot ? mWin / mTot : NaN,
      exMoments: me, n, ...(() => { const fa = factorAlpha(r, i0, i1); return { fAlpha: fa.alpha, fT: fa.t, fR2: fa.r2, fMonths: fa.months }; })(),
    };
  }
  // Six-factor alpha: monthly excess returns on Mkt-RF, SMB, HML, MOM, TERM, CMDTY; Newey-West (3 lags) t-stat
  const FAC = ["mkt", "smb", "hml", "mom", "term", "cmdty"];
  function invert(A) {
    const n = A.length, M = A.map((row, i) => [...row, ...row.map((_, j) => (i === j ? 1 : 0))]);
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]]; const d = M[c][c]; if (Math.abs(d) < 1e-14) return null;
      for (let j = 0; j < 2 * n; j++) M[c][j] /= d;
      for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c]; if (f) for (let j = 0; j < 2 * n; j++) M[r][j] -= f * M[c][j]; }
    }
    return M.map(row => row.slice(n));
  }
  function factorAlpha(r, i0, i1, lags = 3) {
    if (!D.factors) return { alpha: NaN, t: NaN, r2: NaN, months: 0 };
    const nm = D.factor_months.length, prod = new Float64Array(nm).fill(1), cnt = new Int32Array(nm);
    for (let i = i0; i < i1; i++) { const m = D.rmonth[i]; prod[m] *= 1 + r[i]; cnt[m]++; }
    const ys = [], X = [];
    for (let m = 0; m < nm; m++) {
      if (cnt[m] < 15) continue;
      const f = FAC.map(k => D.factors[k][m]), rf = D.factors.rf[m];
      if (rf == null || f.some(v => v == null)) continue;
      ys.push(prod[m] - 1 - rf); X.push([1, ...f]);
    }
    const n = ys.length, k = FAC.length + 1;
    if (n < k + 6) return { alpha: NaN, t: NaN, r2: NaN, months: n };
    const xtx = Array.from({ length: k }, (_, a) => Array.from({ length: k }, (_, b) => X.reduce((s, x) => s + x[a] * x[b], 0)));
    const inv = invert(xtx); if (!inv) return { alpha: NaN, t: NaN, r2: NaN, months: n };
    const xty = Array.from({ length: k }, (_, a) => X.reduce((s, x, i) => s + x[a] * ys[i], 0));
    const b = inv.map(row => row.reduce((s, v, j) => s + v * xty[j], 0));
    const e = ys.map((y, i) => y - X[i].reduce((s, v, j) => s + v * b[j], 0));
    const xe = X.map((x, i) => x.map(v => v * e[i]));
    const S = Array.from({ length: k }, (_, a) => Array.from({ length: k }, (_, c) => xe.reduce((s, z) => s + z[a] * z[c], 0)));
    for (let l = 1; l <= lags; l++) { const w = 1 - l / (lags + 1);
      for (let t = l; t < n; t++) for (let a = 0; a < k; a++) for (let c = 0; c < k; c++) S[a][c] += w * (xe[t][a] * xe[t - l][c] + xe[t - l][a] * xe[t][c]); }
    let v00 = 0; for (let a = 0; a < k; a++) for (let c = 0; c < k; c++) v00 += inv[0][a] * S[a][c] * inv[c][0];
    const ym = ys.reduce((s, v) => s + v, 0) / n, sst = ys.reduce((s, v) => s + (v - ym) ** 2, 0), sse = e.reduce((s, v) => s + v * v, 0);
    return { alpha: b[0] * 12, t: v00 > 0 ? b[0] / Math.sqrt(v00) : NaN, r2: 1 - sse / sst, months: n };
  }

  // Deflated Sharpe ratio (Bailey and Lopez de Prado), on daily excess returns, per-period units
  function erfinv(x) { const a = 0.147, ln = Math.log(1 - x * x), t = 2 / (Math.PI * a) + ln / 2;
    return Math.sign(x) * Math.sqrt(Math.sqrt(t * t - ln / a) - t); }
  const ppf = p => Math.SQRT2 * erfinv(2 * p - 1);
  function cdf(z) { const t = 1 / (1 + 0.2316419 * Math.abs(z)), d = 0.3989423 * Math.exp(-z * z / 2);
    const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return z > 0 ? 1 - p : p; }
  function dsr(m, srVar, nTrials) {
    if (!m || !(m.exMoments.sd > 1e-12)) return NaN;
    const sr = m.exMoments.m / m.exMoments.sd, g = 0.5772156649, T = m.n;
    const sr0 = Math.sqrt(srVar) * ((1 - g) * ppf(1 - 1 / nTrials) + g * ppf(1 - 1 / (nTrials * Math.E)));
    const den = Math.sqrt(Math.max(1e-12, 1 - m.exMoments.skew * sr + (m.exMoments.kurt - 1) / 4 * sr * sr));
    return cdf((sr - sr0) * Math.sqrt(T - 1) / den);
  }

  // ---------------------------------------------------------------- charts (SVG)
  const NS = "http://www.w3.org/2000/svg";
  function svgEl(host, h) {
    host.innerHTML = ""; const svg = document.createElementNS(NS, "svg"); const W = host.clientWidth || 900;
    svg.setAttribute("viewBox", `0 0 ${W} ${h}`); svg.style.height = h + "px"; host.appendChild(svg);
    const tip = document.createElement("div"); tip.className = "tip"; host.appendChild(tip); return { svg, W, H: h, tip };
  }
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  function niceTicks(lo, hi, n = 5) {
    const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map(s => s * mag).find(s => span / s <= n) || mag * 10;
    const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toFixed(10)); return out;
  }
  // series: [{name, values(Float64Array/Array), color, width, tip(bool)}]; i0..i1 index range into dates
  function lineChart(host, series, i0, i1, opt = {}) {
    const { svg, W, H, tip } = svgEl(host, opt.h || 320); const L = 54, R = 14, T = 10, B = 26;
    const n = i1 - i0, step = Math.max(1, Math.floor(n / 1400));
    const tf = opt.log ? Math.log : (v => v);
    let lo = Infinity, hi = -Infinity;
    for (const s of series) for (let i = 0; i < n; i += step) { const v = s.values[i]; if (isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }
    if (opt.zero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    const pad = (tf(hi) - tf(lo)) * 0.06 || 1;
    const ylo = tf(lo) - pad, yhi = tf(hi) + pad;
    const x = i => L + (W - L - R) * i / Math.max(1, n - 1), y = v => T + (H - T - B) * (1 - (tf(v) - ylo) / (yhi - ylo));
    let g = "";
    const ticks = opt.log ? niceTicks(lo, hi, 5).filter(v => v > 0) : niceTicks(lo, hi, 5);
    for (const v of ticks) g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--rule)"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end" font-size="11" fill="var(--ink2)">${opt.yfmt ? opt.yfmt(v) : v}</text>`;
    if (opt.zero) g += `<line x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}" stroke="var(--ink3)"/>`;
    // year ticks
    let lastY = null; const yrs = [];
    for (let i = 0; i < n; i++) { const yy = dates[i0 + i].slice(0, 4); if (yy !== lastY) { yrs.push([i, yy]); lastY = yy; } }
    const every = Math.ceil(yrs.length / 9);
    yrs.forEach(([i, yy], k) => { if (k % every === 0) g += `<text x="${x(i)}" y="${H - 6}" text-anchor="middle" font-size="11" fill="var(--ink2)">${yy}</text>`; });
    for (const s of series) {
      let d = "", pen = false;
      for (let i = 0; i < n; i += step) { const v = s.values[i]; if (!isFinite(v)) { pen = false; continue; } d += (pen ? "L" : "M") + x(i).toFixed(1) + "," + y(v).toFixed(1); pen = true; }
      g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" stroke-linejoin="round" ${s.opacity ? `opacity="${s.opacity}"` : ""}/>`;
    }
    g += `<line class="x" y1="${T}" y2="${H - B}" stroke="var(--ink2)" stroke-dasharray="3 3" visibility="hidden"/><rect x="${L}" y="0" width="${W - L - R}" height="${H}" fill="transparent" class="hit"/>`;
    svg.innerHTML = g;
    const cross = svg.querySelector(".x"), hit = svg.querySelector(".hit");
    hit.addEventListener("mousemove", e => {
      const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * W / r.width;
      const i = Math.max(0, Math.min(n - 1, Math.round((px - L) / (W - L - R) * (n - 1))));
      cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
      tip.innerHTML = `<b>${dates[i0 + i]}</b>` + series.filter(s => s.tip !== false).map(s =>
        `<br><span class="sw" style="background:${s.color}"></span>${esc(s.name)} ${opt.tfmt ? opt.tfmt(s.values[i]) : num(s.values[i])}`).join("");
      tip.style.display = "block";
      const left = x(i) * r.width / W; tip.style.left = (left > r.width - 220 ? left - 210 : left + 12) + "px"; tip.style.top = "8px";
    });
    hit.addEventListener("mouseleave", () => { tip.style.display = "none"; cross.setAttribute("visibility", "hidden"); });
  }
  function barChart(host, labels, values, opt = {}) {
    const { svg, W, H, tip } = svgEl(host, opt.h || 220); const L = 46, R = 10, T = 10, B = 24;
    const vals = values.map(v => (v == null || !isFinite(v)) ? 0 : v);
    let lo = Math.min(0, ...vals), hi = Math.max(0, ...vals); const pad = (hi - lo) * 0.08 || 1; lo -= pad * (lo < 0); hi += pad;
    const y = v => T + (H - T - B) * (1 - (v - lo) / (hi - lo)), bw = (W - L - R) / vals.length;
    let g = "";
    for (const v of niceTicks(lo, hi, 4)) g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--rule)"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end" font-size="11" fill="var(--ink2)">${opt.yfmt ? opt.yfmt(v) : v}</text>`;
    vals.forEach((v, i) => {
      const x0 = L + i * bw + 2, w = Math.max(2, bw - 4), y0 = y(Math.max(v, 0)), h = Math.abs(y(v) - y(0));
      const col = opt.colorFn ? opt.colorFn(v, i) : "var(--s1)";
      g += `<rect x="${x0}" y="${y0}" width="${w}" height="${Math.max(h, 0.5)}" rx="${Math.min(4, w / 3)}" fill="${col}"/>`;
      g += `<rect x="${L + i * bw}" y="${T}" width="${bw}" height="${H - T - B}" fill="transparent" data-i="${i}" class="hb"/>`;
      if (opt.every == null || i % opt.every === 0) g += `<text x="${L + i * bw + bw / 2}" y="${H - 6}" text-anchor="middle" font-size="11" fill="var(--ink2)">${labels[i]}</text>`;
    });
    if (opt.vline != null) { const xv = L + (opt.vline) * bw; g += `<line x1="${xv}" x2="${xv}" y1="${T}" y2="${H - B}" stroke="var(--ink)" stroke-dasharray="4 3"/>`; }
    g += `<line x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}" stroke="var(--ink3)"/>`;
    svg.innerHTML = g;
    svg.querySelectorAll(".hb").forEach(el => {
      el.addEventListener("mousemove", e => { const i = +el.dataset.i, r = svg.getBoundingClientRect();
        tip.innerHTML = `<b>${opt.tipLabel ? opt.tipLabel(i) : labels[i]}</b><br>${opt.tfmt ? opt.tfmt(values[i]) : num(values[i])}`;
        tip.style.display = "block"; tip.style.left = (e.clientX - r.left + 12) + "px"; tip.style.top = "8px"; });
      el.addEventListener("mouseleave", () => tip.style.display = "none");
    });
  }

  // ---------------------------------------------------------------- builder UI
  const sliderHost = $("sliders");
  for (const [title, ks] of SLIDER_GROUPS) {
    if (!ks.length) continue;
    const h = document.createElement("h3"); h.textContent = title; sliderHost.appendChild(h);
    for (const k of ks) {
      const row = document.createElement("div"); row.className = "srow"; row.title = S[k].desc;
      row.innerHTML = `<label for="w_${k}">${esc(S[k].label.replace(/^(Family|Rule|Ensemble): /, ""))}</label><input type="range" id="w_${k}" min="0" max="100" step="5" value="${st.w[k]}"><output id="o_${k}"></output>`;
      sliderHost.appendChild(row);
      row.querySelector("input").addEventListener("input", e => { st.w[k] = +e.target.value; markPreset(null); renderAll(); });
    }
  }
  function syncSliders() {
    const tot = Object.values(st.w).reduce((a, b) => a + b, 0);
    for (const k of sleeveKeys) { const el = $("w_" + k); if (!el) continue; el.value = st.w[k];
      $("o_" + k).textContent = tot ? Math.round(100 * st.w[k] / tot) + "%" : "0%"; el.parentElement.classList.toggle("on", st.w[k] > 0); }
  }
  function markPreset(name) { document.querySelectorAll("#presets button").forEach(b => b.classList.toggle("primary", b.dataset.preset === name)); }
  function setPreset(name) {
    markPreset(name); if (name !== "opt") $("meterNote").textContent = "";
    for (const k of sleeveKeys) st.w[k] = 0;
    const by = g => keys.filter(k => S[k].group === g);
    if (name === "prod") st.w[D.production] = 100;
    if (name === "equal") by("model").forEach(k => st.w[k] = 50);
    if (name === "trees") ["rf", "lgbm"].forEach(k => st.w[k] = 50);
    if (name === "linear") ["ridge", "logistic"].forEach(k => st.w[k] = 50);
    if (name === "rules") by("rule").forEach(k => st.w[k] = 50);
    if (name === "families") by("family").forEach(k => st.w[k] = 50);
    if (name === "naive") st.w.naive = 100;
    if (name === "opt") return optimize();
    renderAll();
  }
  $("presets").addEventListener("click", e => { const b = e.target.closest("button"); if (b) setPreset(b.dataset.preset); });

  // Random search plus hill climbing on research-period Sharpe of the total portfolio.
  function optimize() {
    const btn = document.querySelector('[data-preset="opt"]'); btn.classList.add("spin"); btn.textContent = "Optimizing...";
    setTimeout(() => {
      const cand = sleeveKeys.filter(k => S[k].group !== "ensemble");
      const [i0, i1] = periodIdx("research"), c = st.core;
      const seg = cand.map(k => NET[k].subarray(i0, i1)), spy = spyNet.subarray(i0, i1), n = i1 - i0;
      const score = w => { const tot = w.reduce((a, b) => a + b, 0); let m = 0, s2 = 0; const xs = new Float64Array(n);
        for (let i = 0; i < n; i++) { let v = c * spy[i]; for (let j = 0; j < w.length; j++) if (w[j]) v += (1 - c) * w[j] / tot * seg[j][i]; xs[i] = v; m += v; }
        m /= n; for (let i = 0; i < n; i++) s2 += (xs[i] - m) ** 2; return m / Math.sqrt(s2 / (n - 1)); };
      let best = null, bestS = -Infinity, rng = 12345;
      const rand = () => (rng = (rng * 1103515245 + 12345) % 2147483648) / 2147483648;
      for (let t = 0; t < 1500; t++) { const w = cand.map(() => rand() < 0.35 ? -Math.log(rand() + 1e-9) : 0); if (!w.some(Boolean)) continue;
        const s = score(w); if (s > bestS) { bestS = s; best = w; } }
      for (let t = 0; t < 1500; t++) { const w = best.slice(), j = Math.floor(rand() * w.length); w[j] = Math.max(0, w[j] + (rand() - 0.4) * 0.6);
        if (!w.some(Boolean)) continue; const s = score(w); if (s > bestS) { bestS = s; best = w; } }
      const tot = best.reduce((a, b) => a + b, 0);
      for (const k of sleeveKeys) st.w[k] = 0;
      cand.forEach((k, j) => st.w[k] = Math.round(20 * best[j] / tot) * 5);
      if (!Object.values(st.w).some(Boolean)) st.w[cand[best.indexOf(Math.max(...best))]] = 100;
      btn.classList.remove("spin"); btn.textContent = "Optimize on research";
      renderAll();
      $("meterNote").innerHTML = "Weights were fit to maximize <b>research</b> Sharpe. Judge them by the rows relative to SPY in the holdout column: an edge that shrinks or flips there was fit to noise.";
    }, 30);
  }

  // ---------------------------------------------------------------- render
  const COLORS = () => ({ blend: css("--s1"), spy: css("--s2"), sel: css("--s3"), ctx: css("--ctx") });
  let pending = false;
  function renderAll() { if (pending) return; pending = true; requestAnimationFrame(() => { pending = false; renderNow(); }); }
  function renderNow() {
    renderHorizons();
    syncSliders();
    $("coreOut").textContent = Math.round(st.core * 100) + "%";
    $("slipOut").textContent = st.slip + " bps";
    const [i0, i1] = periodIdx(st.period);
    const blend = blendTotal();
    const mB = metrics(blend, spyNet, i0, i1);
    const totals = Object.fromEntries(keys.map(k => [k, totalOf(k)]));
    const mAll = Object.fromEntries(keys.map(k => [k, metrics(totals[k], spyNet, i0, i1)]));
    const srs = sleeveKeys.map(k => mAll[k] && mAll[k].exMoments.sd > 0 ? mAll[k].exMoments.m / mAll[k].exMoments.sd : 0);
    const mu = srs.reduce((a, b) => a + b, 0) / srs.length, srVar = srs.reduce((a, b) => a + (b - mu) ** 2, 0) / (srs.length - 1);
    const nTrials = sleeveKeys.length;
    renderTiles(mB, blend, i0, i1, srVar, nTrials);
    renderMeter();
    renderWhatIf();
    renderBoard(mAll, mB, srVar, nTrials, blend, i0, i1);
    renderCharts(blend, totals, i0, i1);
    renderScatter(mAll, mB);
    renderYears(totals, blend, i0, i1);
    renderSelected();
    renderCorr(i0, i1);
    renderBoot(blend, i0, i1);
    renderRegime(blend, i0, i1);
  }
  function renderTiles(m, blend, i0, i1, srVar, nTrials) {
    const { cost, traded } = blendCost(); let c = 0, t = 0; for (let i = i0; i < i1; i++) { c += cost[i]; t += traded[i]; }
    const yrs = (i1 - i0) / A, mS = metrics(spyNet, spyNet, i0, i1);
    const tiles = [
      ["Sharpe", num(m.sharpe), `SPY ${num(mS.sharpe)}`],
      ["CAGR", pct(m.cagr), `SPY ${pct(mS.cagr)}`],
      ["Excess vs SPY", pp(m.excess), `IR ${num(m.ir)}`],
      ["6-factor alpha", pp(m.fAlpha), `t = ${num(m.fT, 1)}${Math.abs(m.fT) < 2 ? " (n.s.)" : ""} · R² ${num(m.fR2)}`],
      ["Max drawdown", pct(m.mdd), `SPY ${pct(mS.mdd)}`],
      ["Months beating SPY", pct(m.monthBeat, 0), `day win rate ${pct(m.dayWin, 0)}`],
      ["Cost drag / yr", pct(c / yrs, 2), `turnover ${pct(t / 2 / yrs, 0)} / yr`],
      ["Beta to SPY", num(m.beta), `tracking error ${pct(m.te)}`],
    ];
    $("tiles").innerHTML = tiles.map(([k, v, d]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="d">${d}</div></div>`).join("");
  }
  function renderMeter() {
    const blend = blendTotal();
    const pr = periodIdx("research"), ph = periodIdx("holdout");
    const r = metrics(blend, spyNet, ...pr), h = metrics(blend, spyNet, ...ph), rs = metrics(spyNet, spyNet, ...pr), hs = metrics(spyNet, spyNet, ...ph);
    const sgn = (v, f) => `<span style="color:${v >= 0 ? "var(--good)" : "var(--bad)"}">${f(v)}</span>`;
    const sn = v => (v >= 0 ? "+" : "") + num(v);
    const rows = [
      ["Sharpe", num(r.sharpe), num(h.sharpe), ""],
      ["SPY Sharpe", num(rs.sharpe), num(hs.sharpe), ""],
      ["Sharpe minus SPY", sgn(r.sharpe - rs.sharpe, sn), sgn(h.sharpe - hs.sharpe, sn), sgn((h.sharpe - hs.sharpe) - (r.sharpe - rs.sharpe), sn)],
      ["Excess CAGR vs SPY", sgn(r.excess, pp), sgn(h.excess, pp), sgn(h.excess - r.excess, pp)],
      ["Information ratio", sgn(r.ir, sn), sgn(h.ir, sn), sgn(h.ir - r.ir, sn)],
      ["6-factor alpha (t)", `${sgn(r.fAlpha, pp)} (${num(r.fT, 1)})`, `${sgn(h.fAlpha, pp)} (${num(h.fT, 1)})`, sgn(h.fAlpha - r.fAlpha, pp)],
      ["Max DD minus SPY's", sgn(r.mdd - rs.mdd, pp), sgn(h.mdd - hs.mdd, pp), ""],
    ];
    $("meter").innerHTML = `<thead><tr><th></th><th>Research</th><th>Holdout</th><th>Change</th></tr></thead><tbody>` +
      rows.map(c => `<tr><td>${c[0]}</td><td>${c[1]}</td><td>${c[2]}</td><td>${c[3]}</td></tr>`).join("") + "</tbody>";
  }
  const COLS = [
    ["label", "Strategy", null], ["cagr", "CAGR", pct], ["excess", "vs SPY", pp], ["vol", "Vol", pct], ["sharpe", "Sharpe", num],
    ["sortino", "Sortino", num], ["mdd", "Max DD", pct], ["calmar", "Calmar", num], ["beta", "Beta", num], ["ir", "IR", num], ["fAlpha", "6F alpha", pp], ["fT", "α t-stat", v => num(v, 1)],
    ["te", "TE", pct], ["dayWin", "Day win", v => pct(v, 0)], ["monthBeat", "Months > SPY", v => pct(v, 0)], ["sleeve_used", "Sleeve used", v => pct(v, 0)],
    ["win_rate", "Trade win", v => pct(v, 0)], ["beat_spy_rate", "Trade > SPY", v => pct(v, 0)], ["avg_hold_days", "Hold days", v => num(v, 1)],
    ["trades_per_year", "Trades / yr", v => num(v, 0)], ["profit_factor", "Profit factor", num], ["ic", "Rank IC", v => num(v, 3)],
    ["hit_rate", "Hit rate", v => pct(v, 1)], ["dsr", "DSR", v => pct(v, 0)],
  ];
  function renderBoard(mAll, mB, srVar, nTrials) {
    const sp = st.period === "holdout" ? "holdout" : "research";
    const row = (k, m, label, group, color) => {
      const s = k ? (S[k].static || {})[sp] || {} : {};
      return { key: k || "blend", label, group, color, ...m, ...s, dsr: dsr(m, srVar, nTrials) };
    };
    const rows = keys.map(k => row(k, mAll[k], S[k].label, S[k].group));
    rows.sort((a, b) => { const x = a[st.sortKey], y = b[st.sortKey];
      if (st.sortKey === "label") return st.sortAsc ? String(x).localeCompare(y) : String(y).localeCompare(x);
      const fx = (x == null || !isFinite(x)) ? -Infinity : x, fy = (y == null || !isFinite(y)) ? -Infinity : y; return st.sortAsc ? fx - fy : fy - fx; });
    const blendRow = row(null, mB, "Your blend", "blend");
    const C = COLORS();
    const head = "<thead><tr>" + COLS.map(([k, l]) => `<th data-k="${k}" class="${st.sortKey === k ? "sorted" + (st.sortAsc ? " asc" : "") : ""}">${l}</th>`).join("") + "</tr></thead>";
    const tr = (r, cls) => `<tr data-key="${r.key}" class="${cls}">` + COLS.map(([k, , f]) => {
      if (k === "label") { const col = r.key === "blend" ? C.blend : r.key === "spy" ? C.spy : r.key === st.selected ? C.sel : "transparent";
        return `<td title="${esc(r.key !== "blend" ? S[r.key].desc : "The mix set by the sliders.")}"><span class="sw" style="background:${col}"></span>${esc(r.label)}<span class="grp">${r.group}</span></td>`; }
      return `<td>${f(r[k])}</td>`; }).join("") + "</tr>";
    $("board").innerHTML = head + "<tbody>" + tr(blendRow, "blend") + rows.map(r => tr(r, r.key === st.selected ? "sel" : "")).join("") + "</tbody>";
  }
  $("board").addEventListener("click", e => {
    const th = e.target.closest("th"); if (th) { const k = th.dataset.k; if (st.sortKey === k) st.sortAsc = !st.sortAsc; else { st.sortKey = k; st.sortAsc = k === "label"; } renderAll(); return; }
    const tr = e.target.closest("tr[data-key]"); if (tr && tr.dataset.key !== "blend") { st.selected = tr.dataset.key; renderAll(); }
  });
  function cum(r, i0, i1) { const out = new Float64Array(i1 - i0); let e = 100; for (let i = i0; i < i1; i++) { e *= 1 + r[i]; out[i - i0] = e; } return out; }
  function ddOf(r, i0, i1) { const out = new Float64Array(i1 - i0); let e = 1, p = 1; for (let i = i0; i < i1; i++) { e *= 1 + r[i]; p = Math.max(p, e); out[i - i0] = e / p - 1; } return out; }
  function rollSharpe(r, i0, i1, w = A) { const out = new Float64Array(i1 - i0).fill(NaN); let s = 0, s2 = 0;
    for (let i = i0; i < i1; i++) { s += r[i]; s2 += r[i] * r[i]; if (i - i0 >= w) { s -= r[i - w]; s2 -= r[i - w] ** 2; }
      if (i - i0 >= w - 1) { const m = s / w, v = (s2 - w * m * m) / (w - 1); out[i - i0] = v > 0 ? m / Math.sqrt(v) * Math.sqrt(A) : NaN; } } return out; }
  function renderCharts(blend, totals, i0, i1) {
    const C = COLORS(), sel = st.selected;
    const ctx = keys.filter(k => k !== "spy" && k !== sel).map(k => ({ name: S[k].label, values: cum(totals[k], i0, i1), color: C.ctx, width: 1, tip: false }));
    const main = [
      ...(sel !== "spy" ? [{ name: S[sel].label, values: cum(totals[sel], i0, i1), color: C.sel, width: 2 }] : []),
      { name: "SPY", values: cum(spyNet, i0, i1), color: C.spy, width: 2 },
      { name: "Your blend", values: cum(blend, i0, i1), color: C.blend, width: 2.5 },
    ];
    $("eqLegend").innerHTML = main.slice().reverse().map(s => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("") + `<span><i style="background:${C.ctx}"></i>every other strategy</span>`;
    lineChart($("equity"), [...ctx, ...main], i0, i1, { log: true, h: 360, yfmt: v => v.toFixed(0), tfmt: v => v.toFixed(1) });
    const two = [...(sel !== "spy" ? [{ name: S[sel].label, color: C.sel }] : []), { name: "SPY", color: C.spy }, { name: "Your blend", color: C.blend }];
    const src = { "Your blend": blend, SPY: spyNet }; if (sel !== "spy") src[S[sel].label] = totals[sel];
    lineChart($("dd"), two.map(s => ({ ...s, values: ddOf(src[s.name], i0, i1), width: 1.6 })), i0, i1, { h: 240, zero: true, yfmt: v => (v * 100).toFixed(0) + "%", tfmt: v => pct(v) });
    lineChart($("rsharpe"), two.map(s => ({ ...s, values: rollSharpe(src[s.name], i0, i1), width: 1.6 })), i0, i1, { h: 240, zero: true, yfmt: v => v.toFixed(1), tfmt: v => num(v) });
  }
  document.getElementById("scX").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; st.scX = b.dataset.x;
    document.querySelectorAll("#scX button").forEach(x => x.setAttribute("aria-pressed", x === b)); renderAll(); });
  function renderScatter(mAll, mB) {
    const C = COLORS(), xKey = { vol: "vol", dd: "mdd", te: "te" }[st.scX];
    const pts = keys.map(k => ({ k, label: S[k].label, m: mAll[k] })).concat([{ k: "blend", label: "Your blend", m: mB }]).filter(p => p.m);
    const xv = p => st.scX === "dd" ? -p.m.mdd : p.m[xKey];
    const { svg, W, H, tip } = svgEl($("scatter"), 380); const L = 54, R = 20, T = 14, B = 34;
    const xs = pts.map(xv), ys = pts.map(p => p.m.cagr);
    const xlo = Math.min(...xs), xhi = Math.max(...xs), ylo = Math.min(...ys), yhi = Math.max(...ys);
    const px = (xhi - xlo) * 0.08 || 0.01, py = (yhi - ylo) * 0.1 || 0.01;
    const x = v => L + (W - L - R) * (v - (xlo - px)) / (xhi - xlo + 2 * px), y = v => T + (H - T - B) * (1 - (v - (ylo - py)) / (yhi - ylo + 2 * py));
    let g = "";
    for (const v of niceTicks(ylo - py, yhi + py, 5)) g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--rule)"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end" font-size="11" fill="var(--ink2)">${(v * 100).toFixed(0)}%</text>`;
    for (const v of niceTicks(xlo - px, xhi + px, 6)) g += `<text x="${x(v)}" y="${H - 14}" text-anchor="middle" font-size="11" fill="var(--ink2)">${(v * 100).toFixed(0)}%</text>`;
    g += `<text x="${(L + W - R) / 2}" y="${H - 1}" text-anchor="middle" font-size="11" fill="var(--ink2)">${{ vol: "Volatility", dd: "Max drawdown (absolute)", te: "Tracking error vs SPY" }[st.scX]}  ·  y axis: CAGR</text>`;
    const order = pts.slice().sort((a, b) => (a.k === "blend") - (b.k === "blend") || (a.k === st.selected) - (b.k === st.selected));
    const hlOf = p => p.k === "blend" ? C.blend : p.k === "spy" ? C.spy : p.k === st.selected ? C.sel : null;
    for (const p of order) {
      const hl = hlOf(p), r = hl ? 7 : 5;
      g += `<circle cx="${x(xv(p))}" cy="${y(p.m.cagr)}" r="${r}" fill="${hl || C.ctx}" stroke="var(--bg)" stroke-width="2" data-k="${p.k}" class="pt"/>`;
    }
    // labels: highlighted points first, then a few landmarks; skip any label that would collide
    const placed = [], want = [...order].reverse().filter(p => hlOf(p) || ["sixty_forty", D.production].includes(p.k));
    for (const p of want) {
      const w = p.label.length * 6.2 + 4, h = 14, cx = x(xv(p)), cy = y(p.m.cagr);
      const spots = [[cx + 10, cy - 7], [cx - 10 - w, cy - 7], [cx - w / 2, cy - 22], [cx - w / 2, cy + 9]];
      if (!hlOf(p) && pts.some(q => q !== p && hlOf(q) && Math.hypot(x(xv(q)) - cx, y(q.m.cagr) - cy) < 6)) continue;  // same spot as a highlighted point
      const free = ([sx, sy]) => sx > L && sx + w < W && sy > 0 && !placed.some(b => sx < b[0] + b[2] && sx + w > b[0] && sy < b[1] + b[3] && sy + h > b[1]);
      const clear = ([sx, sy]) => !pts.some(q => q !== p && x(xv(q)) > sx - 6 && x(xv(q)) < sx + w + 6 && y(q.m.cagr) > sy - 6 && y(q.m.cagr) < sy + h + 6);
      const spot = spots.find(sp => free(sp) && clear(sp)) || spots.find(free);
      if (!spot) continue;
      placed.push([spot[0], spot[1], w, h]);
      g += `<text x="${spot[0]}" y="${spot[1] + 11}" font-size="11" fill="var(--ink)">${esc(p.label)}</text>`;
    }
    svg.innerHTML = g;
    svg.querySelectorAll(".pt").forEach(el => {
      const p = pts.find(q => q.k === el.dataset.k);
      el.style.cursor = "pointer";
      el.addEventListener("mousemove", e => { const r = svg.getBoundingClientRect();
        tip.innerHTML = `<b>${esc(p.label)}</b><br>CAGR ${pct(p.m.cagr)} · Sharpe ${num(p.m.sharpe)}<br>Vol ${pct(p.m.vol)} · Max DD ${pct(p.m.mdd)} · TE ${pct(p.m.te)}`;
        tip.style.display = "block"; tip.style.left = Math.min(r.width - 230, e.clientX - r.left + 12) + "px"; tip.style.top = (e.clientY - r.top + 12) + "px"; });
      el.addEventListener("mouseleave", () => tip.style.display = "none");
      el.addEventListener("click", () => { if (p.k !== "blend") { st.selected = p.k; renderAll(); } });
    });
  }
  function mix(c1, c2, t) { const h = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16)); const a = h(c1), b = h(c2);
    return "#" + a.map((v, i) => Math.round(v + (b[i] - v) * t).toString(16).padStart(2, "0")).join(""); }
  const divColor = (v, lim) => { const t = Math.max(-1, Math.min(1, v / lim)); return t >= 0 ? mix(css("--mid"), css("--pos"), t) : mix(css("--mid"), css("--neg"), -t); };
  function renderYears(totals, blend, i0, i1) {
    const years = [...new Set(dates.slice(i0, i1).map(d => d.slice(0, 4)))];
    const yr = (r, y) => { let a = 1, b = 1; for (let i = i0; i < i1; i++) if (dates[i].startsWith(y)) { a *= 1 + r[i]; b *= 1 + spyNet[i]; } return a - b; };
    const list = [["Your blend", blend], ...keys.filter(k => k !== "spy").map(k => [S[k].label, totals[k]])];
    const host = $("years"); host.style.gridTemplateColumns = `190px repeat(${years.length}, minmax(46px, 1fr))`;
    let h = `<div class="rh"></div>` + years.map(y => `<div class="ch">${y}</div>`).join("");
    for (const [lbl, r] of list) { h += `<div class="rh" title="${esc(lbl)}">${esc(lbl)}</div>`;
      for (const y of years) { const v = yr(r, y); h += `<div style="background:${divColor(v, 0.08)}" title="${esc(lbl)} ${y}: ${pp(v)} vs SPY">${(v * 100).toFixed(1)}</div>`; } }
    host.innerHTML = h;
  }
  function renderSelected() {
    const k = st.selected, s = S[k], sp = st.period === "holdout" ? "holdout" : "research";
    if (s.calibration && s.calibration[sp]) barChart($("calib"), [...Array(10).keys()].map(i => i + 1), s.calibration[sp],
      { h: 230, yfmt: v => v.toFixed(0), tfmt: v => num(v, 1) + " bps (5-day)", tipLabel: i => `${s.label}, decile ${i + 1}`, colorFn: v => v >= 0 ? "var(--pos)" : "var(--neg)" });
    else $("calib").innerHTML = `<p class="note">${esc(s.label)} has no signal to bucket. Pick a model, ensemble, rule or family in the leaderboard.</p>`;
    if (s.ic_by_year) { const ys = Object.keys(s.ic_by_year); barChart($("icyear"), ys.map(y => "'" + y.slice(2)), ys.map(y => s.ic_by_year[y]),
      { h: 230, yfmt: v => v.toFixed(2), tfmt: v => num(v, 3), tipLabel: i => `${s.label}, ${ys[i]}`, colorFn: v => v >= 0 ? "var(--pos)" : "var(--neg)" }); }
    else $("icyear").innerHTML = `<p class="note">No signal for ${esc(s.label)}.</p>`;
  }
  function renderCorr(i0, i1) {
    const ks = sleeveKeys.filter(k => S[k].group !== "family");
    const act = ks.map(k => { const n = NET[k], out = new Float64Array(i1 - i0); for (let i = i0; i < i1; i++) out[i - i0] = n[i] - spyNet[i]; return out; });
    const mo = act.map(moments);
    const host = $("corr"); host.style.gridTemplateColumns = `190px repeat(${ks.length}, minmax(40px, 1fr))`;
    let h = `<div class="rh"></div>` + ks.map(k => `<div class="ch" title="${esc(S[k].label)}">${esc(abbr(k))}</div>`).join("");
    ks.forEach((a, i) => { h += `<div class="rh">${esc(S[a].label)}</div>`;
      ks.forEach((b, j) => { let c = 0; const x = act[i], y = act[j]; for (let t = 0; t < x.length; t++) c += (x[t] - mo[i].m) * (y[t] - mo[j].m);
        c /= (x.length - 1) * mo[i].sd * mo[j].sd; h += `<div style="background:${divColor(c, 1)}" title="${esc(S[a].label)} vs ${esc(S[b].label)}: ${num(c)}">${num(c, 2)}</div>`; }); });
    host.innerHTML = h;
  }
  function abbr(k) { return ({ ridge: "Ridge", logistic: "Logit", rf: "RF", lgbm: "LGBM", mlp: "MLP", ens_mean: "E-mean", ens_rank: "E-rank", ens_ic: "E-IC",
    ens_trees: "E-tree", rule_momentum: "Mom", rule_lowvol: "LowVol", rule_trend: "Trend", naive: "Naive" })[k] || k; }
  function xyChart(host, xs, series, opt = {}) {
    const { svg, W, H, tip } = svgEl(host, opt.h || 230); const L = 46, R = 12, T = 10, B = 30;
    const all = series.flatMap(s => s.values).filter(isFinite).concat([0]);
    let lo = Math.min(...all), hi = Math.max(...all); const pad = (hi - lo) * 0.1 || 0.1; lo -= pad; hi += pad;
    const x = i => L + (W - L - R) * i / (xs.length - 1), y = v => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
    let g = "";
    for (const v of niceTicks(lo, hi, 4)) g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--rule)"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end" font-size="11" fill="var(--ink2)">${opt.yfmt(v)}</text>`;
    g += `<line x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}" stroke="var(--ink3)"/>`;
    xs.forEach((v, i) => { if (i % (opt.every || 1) === 0) g += `<text x="${x(i)}" y="${H - 12}" text-anchor="middle" font-size="11" fill="var(--ink2)">${opt.xfmt(v)}</text>`; });
    g += `<text x="${(L + W - R) / 2}" y="${H}" text-anchor="middle" font-size="11" fill="var(--ink2)">${opt.xlabel}</text>`;
    if (opt.marker != null) g += `<line x1="${x(opt.marker)}" x2="${x(opt.marker)}" y1="${T}" y2="${H - B}" stroke="var(--ink)" stroke-dasharray="4 3"/>`;
    for (const s of series) {
      g += `<path d="${s.values.map((v, i) => (i ? "L" : "M") + x(i).toFixed(1) + "," + y(v).toFixed(1)).join("")}" fill="none" stroke="${s.color}" stroke-width="2"/>`;
      s.values.forEach((v, i) => g += `<circle cx="${x(i)}" cy="${y(v)}" r="3" fill="${s.color}"/>`);
    }
    g += `<line class="x" y1="${T}" y2="${H - B}" stroke="var(--ink2)" stroke-dasharray="3 3" visibility="hidden"/><rect class="hit" x="${L}" y="0" width="${W - L - R}" height="${H - B}" fill="transparent"/>`;
    svg.innerHTML = g;
    const cross = svg.querySelector(".x");
    svg.querySelector(".hit").addEventListener("mousemove", e => { const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * W / r.width;
      const i = Math.max(0, Math.min(xs.length - 1, Math.round((px - L) / (W - L - R) * (xs.length - 1))));
      cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
      tip.innerHTML = `<b>${opt.xlabel.split(" (")[0]}: ${opt.xfmt(xs[i])}</b>` + series.map(s => `<br><span class="sw" style="background:${s.color}"></span>${esc(s.name)} ${opt.yfmt(s.values[i])}`).join("");
      tip.style.display = "block"; const left = x(i) * r.width / W; tip.style.left = (left > r.width - 200 ? left - 190 : left + 12) + "px"; tip.style.top = "8px"; });
    svg.querySelector(".hit").addEventListener("mouseleave", () => { tip.style.display = "none"; cross.setAttribute("visibility", "hidden"); });
  }
  function renderWhatIf() {
    const C = COLORS(), pr = periodIdx("research"), ph = periodIdx("holdout");
    const rs = metrics(spyNet, spyNet, ...pr).sharpe, hs = metrics(spyNet, spyNet, ...ph).sharpe;
    const cores = [...Array(21).keys()].map(i => i * 0.05);
    const sh = cores.map(c => { const t = blendTotal(st.w, c); return [metrics(t, spyNet, ...pr).sharpe - rs, metrics(t, spyNet, ...ph).sharpe - hs]; });
    xyChart($("wiCore"), cores, [{ name: "Research", color: C.blend, values: sh.map(v => v[0]) }, { name: "Holdout", color: C.sel, values: sh.map(v => v[1]) }],
      { xfmt: v => Math.round(v * 100) + "%", yfmt: v => (v >= 0 ? "+" : "") + v.toFixed(2), xlabel: "SPY core weight (sleeve gets the rest)", every: 4, marker: Math.round(st.core / 0.05) });
    // slippage sweep for the blend at the current core weight
    const ks = Object.keys(st.w).filter(k => st.w[k] > 0), tot = ks.reduce((a, k) => a + st.w[k], 0);
    const g = new Float64Array(N), sl = new Float64Array(N), hf = new Float64Array(N);
    if (tot) for (const k of ks) { const s = S[k], f = st.w[k] / tot; for (let i = 0; i < N; i++) { g[i] += f * s.gross[i]; sl[i] += f * s.slip[i]; hf[i] += f * s.half[i]; } }
    else { const s = S.naive; g.set(s.gross); sl.set(s.slip); hf.set(s.half); }
    const bps = [...Array(26).keys()], c = st.core;
    const ex = bps.map(b => { const t = new Float64Array(N); for (let i = 0; i < N; i++) t[i] = c * spyNet[i] + (1 - c) * (g[i] - sl[i] * b / D.base_slippage_bps - hf[i]);
      return [metrics(t, spyNet, ...pr).excess, metrics(t, spyNet, ...ph).excess]; });
    xyChart($("wiSlip"), bps, [{ name: "Research", color: C.blend, values: ex.map(v => v[0]) }, { name: "Holdout", color: C.sel, values: ex.map(v => v[1]) }],
      { xfmt: v => v + "", yfmt: v => pp(v), xlabel: "Slippage per trade (bps)", every: 5, marker: st.slip });
    const be = p => { const i = ex.findIndex(v => v[p] < 0); return i === 0 ? "never: it trails SPY even with free trading" : i < 0 ? "above 25 bps" : `about ${i - 1} to ${i} bps`; };
    $("wiNote").innerHTML = `Break-even slippage (excess return reaches zero): research <b>${be(0)}</b>; holdout <b>${be(1)}</b>.`;
  }
  function renderBoot(blend, i0, i1) {
    const n = i1 - i0, ex = new Float64Array(n); for (let i = 0; i < n; i++) ex[i] = blend[i0 + i] - spyNet[i0 + i];
    let seed = 7; const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const R = 1000, block = 21, res = new Float64Array(R);
    for (let r = 0; r < R; r++) { let s = 0, i = Math.floor(rand() * n);
      for (let t = 0; t < n; t++) { if (rand() < 1 / block) i = Math.floor(rand() * n); s += ex[i]; i = (i + 1) % n; } res[r] = s / n * A; }
    const sorted = Array.from(res).sort((a, b) => a - b), q = p => sorted[Math.floor(p * (R - 1))];
    const lo = sorted[0], hi = sorted[R - 1], bins = 30, w = (hi - lo) / bins || 1e-6, counts = new Array(bins).fill(0);
    for (const v of res) counts[Math.min(bins - 1, Math.floor((v - lo) / w))]++;
    const labels = counts.map((_, i) => pct(lo + (i + 0.5) * w, 1)), zeroBin = (0 - lo) / w;
    barChart($("boot"), labels, counts, { h: 230, every: 6, yfmt: v => v.toFixed(0), tfmt: v => v + " of 1,000 resamples",
      vline: zeroBin >= 0 && zeroBin <= bins ? zeroBin : null, colorFn: (v, i) => (lo + (i + 0.5) * w) >= 0 ? "var(--pos)" : "var(--neg)" });
    const pWin = res.filter(v => v > 0).length / R;
    $("bootNote").innerHTML = `Probability the blend's true excess return over SPY is positive: <b>${pct(pWin, 0)}</b>. 90% interval: ${pp(q(0.05))} to ${pp(q(0.95))} a year (arithmetic). Dashed line marks zero.`;
  }
  function renderRegime(blend, i0, i1) {
    const part = (r, sign) => { const xs = []; for (let i = i0; i < i1; i++) if (D.regime[i] === sign) xs.push(r[i]); if (xs.length < 20) return null;
      const m = moments(Float64Array.from(xs)); return { days: xs.length, ret: m.m * A, sharpe: m.m / m.sd * Math.sqrt(A) }; };
    const rows = [["Risk-on", 1], ["Risk-off", -1]].map(([lbl, s]) => { const b = part(blend, s), p = part(spyNet, s);
      return b ? `<tr><td>${lbl}</td><td>${b.days}</td><td>${pct(b.ret)}</td><td>${pct(p.ret)}</td><td>${num(b.sharpe)}</td><td>${num(p.sharpe)}</td></tr>` : `<tr><td>${lbl}</td><td colspan="5">too few days</td></tr>`; });
    $("regime").innerHTML = `<thead><tr><th>Regime</th><th>Days</th><th>Blend ann. return</th><th>SPY</th><th>Blend Sharpe</th><th>SPY</th></tr></thead><tbody>${rows.join("")}</tbody>`;
  }

  // ---------------------------------------------------------------- controls
  document.querySelectorAll("#horizon button").forEach(b => b.setAttribute("aria-pressed", b.dataset.h === H));
  $("horizon").addEventListener("click", e => { const b = e.target.closest("button"); if (!b || b.dataset.h === H) return;
    location.search = b.dataset.h === "5" ? "" : `?h=${b.dataset.h}`; });
  let hzMetric = "sharpe";
  function renderHorizons() {
    if (!HZ) { $("hzSection").style.display = "none"; return; }
    const p = st.period, hs = ["1", "5", "21"], f = { sharpe: num, excess: pp, ir: num, cost: v => pct(v, 2), turnover: v => pct(v, 0) }[hzMetric];
    const lowBetter = hzMetric === "cost" || hzMetric === "turnover";
    let t = `<thead><tr><th>Strategy</th>${hs.map(h => `<th class="${h === H ? "cur" : ""}">${h} day${h === "1" ? "" : "s"}</th>`).join("")}</tr></thead><tbody>`;
    for (const row of HZ.rows) {
      const v = hs.map(h => row[h] && row[h][p] ? row[h][p][hzMetric] : null);
      const ok = v.filter(x => x != null && isFinite(x));
      const best = ok.length > 1 ? (lowBetter ? Math.min(...ok) : Math.max(...ok)) : null;
      t += `<tr><td>${esc(row.label)}</td>${v.map((x, i) => `<td class="${hs[i] === H ? "cur" : ""}">${x === best && row.key !== "spy" ? "<b>" + f(x) + "</b>" : f(x)}</td>`).join("")}</tr>`;
    }
    $("hzTable").innerHTML = t + "</tbody>";
  }
  $("hzMetric").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; hzMetric = b.dataset.m;
    document.querySelectorAll("#hzMetric button").forEach(x => x.setAttribute("aria-pressed", x === b)); renderHorizons(); });
  $("period").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; st.period = b.dataset.p;
    document.querySelectorAll("#period button").forEach(x => x.setAttribute("aria-pressed", x === b)); renderAll(); });
  $("core").addEventListener("input", e => { st.core = +e.target.value / 100; renderAll(); });
  $("slip").addEventListener("input", e => { st.slip = +e.target.value; computeNet(); renderAll(); });
  let rt; window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(renderAll, 150); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", renderAll);
  $("gen").textContent = `Data built ${D.generated}. Research ${D.periods.research[0]} to ${D.periods.research[1]}; holdout ${D.periods.holdout[0]} to ${D.periods.holdout[1]}. Not investment advice.`;
  st.selected = "ens_mean";
  computeNet();
  renderAll();
})();
