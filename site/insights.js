/* quant-lab Insights. Vanilla JS, no dependencies. Data: data/insights.json (built by scripts/insights.py). */
(async function () {
  "use strict";
  const D = await (await fetch("data/insights.json")).json();
  const $ = id => document.getElementById(id);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const FMT = {
    pct: v => (v >= 0 ? "+" : "") + (v * 100).toFixed(1) + "%",
    pct0: v => (v * 100).toFixed(0) + "%",
    rate: v => (v * 100).toFixed(1) + "%",
    num: v => v.toFixed(2),
    num3: v => v.toFixed(3),
  };
  const NS = "http://www.w3.org/2000/svg";
  const SER = ["--s1", "--s2", "--s3"];

  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  }
  function host(container, h) {
    const wrap = document.createElement("div"); wrap.className = "chart"; container.appendChild(wrap);
    const W = wrap.clientWidth || 800;
    const svg = el("svg", { viewBox: `0 0 ${W} ${h}`, role: "img" }); svg.style.height = h + "px"; wrap.appendChild(svg);
    const tip = document.createElement("div"); tip.className = "tip"; wrap.appendChild(tip);
    const show = (e, html) => { const r = wrap.getBoundingClientRect(); tip.innerHTML = html; tip.style.display = "block";
      tip.style.left = Math.min(e.clientX - r.left + 12, W - 200) + "px"; tip.style.top = (e.clientY - r.top + 12) + "px"; };
    const hide = () => { tip.style.display = "none"; };
    return { svg, W, show, hide };
  }
  const span = (vals, ref) => {
    let lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
    if (ref != null) { lo = Math.min(lo, ref); hi = Math.max(hi, ref); }
    const pad = (hi - lo) * 0.04 || 0.01; return [lo < 0 ? lo - pad : 0, hi > 0 ? hi + pad : 0];
  };

  // Horizontal bars (one series, or several grouped per row). Values in text ink, identity in the bar.
  function bars(container, ch) {
    const series = ch.type === "grouped" ? ch.series : [["v", null]];
    const f = FMT[ch.unit] || FMT.num, rows = ch.rows;
    const bh = 14, gap = 3, rowH = series.length * (bh + gap) + 12;
    const labW = Math.min(250, Math.max(...rows.map(r => r.label.length)) * 6.6 + 10);
    const vals = rows.flatMap(r => series.map(([k]) => r[k]));
    const [lo, hi] = span(vals, ch.ref);
    if (series.length > 1) container.insertAdjacentHTML("beforeend", `<div class="legend">${series.map(([, n], i) => `<span><i style="background:var(${SER[i]})"></i>${esc(n)}</span>`).join("")}</div>`);
    const H = rows.length * rowH + 26;
    const { svg, W, show, hide } = host(container, H);
    const x0 = labW, x1 = W - 64, X = v => x0 + (v - lo) / (hi - lo) * (x1 - x0);
    el("line", { x1: X(0), x2: X(0), y1: 0, y2: H - 20, stroke: css("--ink3"), "stroke-width": 1 }, svg);
    rows.forEach((r, i) => {
      const y = i * rowH + 6;
      const t = el("text", { x: 0, y: y + (series.length * (bh + gap)) / 2 + 4, class: "lbl" }, svg); t.textContent = r.label;
      series.forEach(([k, name], j) => {
        const v = r[k]; if (v == null || !isFinite(v)) return;
        const yy = y + j * (bh + gap), a = X(Math.min(0, v)), b = X(Math.max(0, v));
        const color = ch.diverging ? css(v >= 0 ? "--pos" : "--neg") : css(SER[j]);
        const rect = el("rect", { x: a, y: yy, width: Math.max(1, b - a), height: bh, rx: 3, fill: color }, svg);
        const vt = el("text", { x: v >= 0 ? b + 5 : a - 5, y: yy + bh - 3, "text-anchor": v >= 0 ? "start" : "end" }, svg); vt.textContent = f(v);
        const hit = el("rect", { x: x0, y: yy - 1, width: x1 - x0, height: bh + 2, fill: "transparent" }, svg);
        const html = `<b>${esc(r.label)}</b><br>${name ? esc(name) + ": " : ""}${f(v)}`;
        for (const n of [rect, hit]) { n.addEventListener("mousemove", e => show(e, html)); n.addEventListener("mouseleave", hide); }
      });
    });
    if (ch.ref != null) {
      el("line", { x1: X(ch.ref), x2: X(ch.ref), y1: 0, y2: H - 20, stroke: css("--ink2"), "stroke-width": 1, "stroke-dasharray": "4 3" }, svg);
      const t = el("text", { x: X(ch.ref) + 4, y: H - 6 }, svg); t.textContent = ch.refLabel || "";
    }
    if (ch.yLabel) { const t = el("text", { x: x1, y: H - 6, "text-anchor": "end" }, svg); t.textContent = ch.yLabel; }
    table(container, ["", ...series.map(([, n]) => n || "Value")], rows.map(r => [r.label, ...series.map(([k]) => r[k] == null ? "" : f(r[k]))]));
  }

  function scatter(container, ch) {
    const f = FMT[ch.unit] || FMT.num, P = ch.points, H = 340;
    const { svg, W, show, hide } = host(container, H);
    const L = 56, R = W - 16, T = 10, B = H - 40;
    const [xl, xh] = span(P.map(p => p.x)), [yl, yh] = span(P.map(p => p.y));
    const X = v => L + (v - xl) / (xh - xl) * (R - L), Y = v => B - (v - yl) / (yh - yl) * (B - T);
    el("line", { x1: L, x2: R, y1: Y(0), y2: Y(0), stroke: css("--ink3") }, svg);
    el("line", { x1: X(0), x2: X(0), y1: T, y2: B, stroke: css("--ink3") }, svg);
    const dlo = Math.max(xl, yl), dhi = Math.min(xh, yh);
    if (dhi > dlo) el("line", { x1: X(dlo), y1: Y(dlo), x2: X(dhi), y2: Y(dhi), stroke: css("--ink2"), "stroke-dasharray": "4 3" }, svg);
    for (const v of [xl, 0, xh]) { const t = el("text", { x: X(v), y: B + 16, "text-anchor": "middle" }, svg); t.textContent = f(v); }
    for (const v of [yl, 0, yh]) { const t = el("text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end" }, svg); t.textContent = f(v); }
    const xt = el("text", { x: (L + R) / 2, y: H - 4, "text-anchor": "middle" }, svg); xt.textContent = ch.xLabel;
    const yt = el("text", { x: 12, y: (T + B) / 2, transform: `rotate(-90 12 ${(T + B) / 2})`, "text-anchor": "middle" }, svg); yt.textContent = ch.yLabel;
    for (const p of P) {
      const c = el("circle", { cx: X(p.x), cy: Y(p.y), r: 5, fill: css("--s1"), stroke: css("--bg"), "stroke-width": 2 }, svg);
      const hit = el("circle", { cx: X(p.x), cy: Y(p.y), r: 11, fill: "transparent" }, svg);
      const html = `<b>${esc(p.label)}</b><br>Research ${f(p.x)} · Holdout ${f(p.y)}`;
      for (const n of [c, hit]) { n.addEventListener("mousemove", e => show(e, html)); n.addEventListener("mouseleave", hide); }
    }
    container.insertAdjacentHTML("beforeend", `<p class="note">Dashed line: holdout equals research. Hover a point for its name.</p>`);
    table(container, ["Strategy", "Research", "Holdout"], P.map(p => [p.label, f(p.x), f(p.y)]));
  }

  function table(container, head, rows) {
    container.insertAdjacentHTML("beforeend", `<details class="data"><summary>Show as a table</summary><div class="scroll"><table>
      <thead><tr>${head.map((h, i) => `<th class="${i ? "num" : ""}">${esc(h)}</th>`).join("")}</tr></thead>
      <tbody>${rows.map(r => `<tr>${r.map((c, i) => `<td class="${i ? "num" : ""}">${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div></details>`);
  }

  // ---------------------------------------------------------------- render
  $("forward").innerHTML = D.live_rows > 0
    ? `<b>Forward record (as of ${esc(D.generated)}).</b> The paper tracks have logged ${D.live_rows} target rows so far. Findings below still come from backtests; live results appear on the <a href="./">dashboard</a>.`
    : `<b>No live trades yet (as of ${esc(D.generated)}).</b> Both paper tracks write forward-only logs, and neither has logged a scheduled trade yet. Every finding below therefore comes from backtests and research runs. The live record will appear on the <a href="./">dashboard</a> as it builds; this page is regenerated from committed results.`;
  const words = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen", "Sixteen"];
  $("count").textContent = words[D.insights.length] || String(D.insights.length);
  $("toc").innerHTML = D.insights.map((x, i) => `<li><a href="#${x.id}">${esc(x.title)}</a></li>`).join("");
  const list = $("list");
  D.insights.forEach((x, i) => {
    const sec = document.createElement("section"); sec.className = "ins"; sec.id = x.id;
    sec.innerHTML = `<div class="num">${String(i + 1).padStart(2, "0")}</div><h2>${esc(x.title)}</h2><p class="claim">${esc(x.claim)}</p>`;
    list.appendChild(sec);
    if (x.chart) (x.chart.type === "scatter" ? scatter : bars)(sec, x.chart);
    sec.insertAdjacentHTML("beforeend", `<p>${esc(x.body)}</p><p class="meta">Period: ${esc(x.period)}. Source: <code>${esc(x.source)}</code></p>`);
  });
  $("gen").textContent = `Generated ${D.generated} by scripts/insights.py from committed results.`;
})();
