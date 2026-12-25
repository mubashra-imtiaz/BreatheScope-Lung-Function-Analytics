"""Overview hero and scroll story. Display only: it never changes the data."""
import json

import streamlit as st

GROUPS = ["Never smoker", "Former smoker", "Current smoker"]

HERO = """
<div style="background:#0E3A47;border-radius:20px;padding:3rem 2rem;color:#fff">
<div style="font:600 clamp(2rem,4.5vw,3.4rem)/1.1 Lexend,sans-serif">
One breath. One second.<br>What can it tell us?</div>
<p style="max-width:34rem;margin:1rem 0 0;color:#CFE7E5">BreatheScope explores
how lung function varies with age, body size and smoking history in
{count:,} NHANES participants.</p>
</div>
"""

PAGE = """
<style>
body{margin:0;font-family:Lexend,system-ui,sans-serif;color:#0E3A47}
#box{height:520px;overflow-y:auto;border-radius:20px}
#track{height:2400px}
#stage{position:sticky;top:0;height:520px;box-sizing:border-box;padding:22px;
  display:flex;flex-direction:column;gap:8px;overflow:hidden}
#top{display:flex;justify-content:space-between;align-items:center}
h2{margin:0;font-size:clamp(20px,4vw,32px)} p{margin:6px 0 0;font-size:14px}
#lungs{width:110px;flex:none;animation:breathe 4s ease-in-out infinite}
@keyframes breathe{50%{transform:scale(1.14)}}
@media (prefers-reduced-motion:reduce){#lungs{animation:none}}
svg.chart{flex:1;min-height:0;background:#ffffffb3;border-radius:14px}
#chips{display:flex;flex-wrap:wrap;gap:8px}
.chip{background:#fff;border-radius:99px;padding:6px 14px;font-size:13px;
  border-left:8px solid}
</style>
<div id="box"><div id="track"><div id="stage">
  <div id="top"><div><h2 id="head"></h2><p id="sub"></p></div>
    <svg id="lungs" viewBox="0 0 100 100" aria-hidden="true">
      <path d="M50 8V45M50 45L38 55M50 45L62 55" stroke="#0E3A47"
        stroke-width="5" fill="none" stroke-linecap="round"/>
      <path id="l" d="M42 30C20 32 8 62 10 86C12 96 32 90 42 80Z"/>
      <path id="r" d="M58 30C80 32 92 62 90 86C88 96 68 90 58 80Z"/>
    </svg></div>
  <svg class="chart" id="chart" viewBox="0 0 600 300"></svg>
  <div id="chips"></div>
  <p>Group averages from survey data. They do not show cause.</p>
</div></div></div>
<script>
const data = __DATA__;
const colors = ["#0B7A75", "#E3A32F", "#C8475D"];
const el = id => document.getElementById(id);
const all = data.series.flatMap(s => s.values).filter(v => v !== null);
const lo = Math.min(...all) - 200, hi = Math.max(...all) + 200;
const x = i => 55 + i * 525 / (data.ages.length - 1);
const y = v => 260 - (v - lo) / (hi - lo) * 235;
let art = "";
for (let k = 0; k < 4; k++) {
  const v = lo + (hi - lo) * k / 3;
  art += `<line x1="55" x2="580" y1="${y(v)}" y2="${y(v)}" stroke="#d5e5e6"/>
    <text x="8" y="${y(v) + 4}" font-size="12">${Math.round(v)}</text>`;
}
data.ages.forEach((a, i) => {
  if (i % 2 === 0) art += `<text x="${x(i) - 8}" y="285" font-size="12">${a}</text>`;
});
art += `<text x="8" y="14" font-size="12">mL</text>
  <clipPath id="cut"><rect id="reveal" x="0" y="0" height="300"/></clipPath>
  <g clip-path="url(#cut)">`;
data.series.forEach(s => {
  const pts = s.values.map((v, i) => v === null ? null : `${x(i)},${y(v)}`)
    .filter(Boolean);
  art += `<polyline points="${pts.join(" ")}" fill="none" stroke-width="4"
    stroke="${colors[s.color]}" stroke-linejoin="round"/>`;
});
el("chart").innerHTML = art + "</g>";

function draw() {
  const box = el("box");
  const p = box.scrollTop / (box.scrollHeight - box.clientHeight);
  const i = Math.round(p * (data.ages.length - 1));
  el("reveal").setAttribute("width", x(i) + 4);
  el("head").textContent = "Around age " + data.ages[i];
  el("sub").textContent = p < 0.02 ? "Scroll inside this box to grow older."
    : "Average air blown out in the first second (FEV1).";
  el("chips").innerHTML = data.series.map(s => {
    const v = s.values[i];
    return `<span class="chip" style="border-color:${colors[s.color]}">${s.name}:
      ${v === null ? "too few people" : v + " mL"}</span>`;
  }).join("");
  const sky = `hsl(${180 + p * 40} 55% ${92 - p * 12}%)`;
  el("stage").style.background = sky;
  el("l").style.fill = el("r").style.fill = `hsl(${350 - p * 25} 55% ${72 - p * 14}%)`;
}
el("box").addEventListener("scroll", draw);
draw();
</script>
"""


def age_series(data):
    """Mean FEV1 per five-year age band and smoking group (5+ people only)."""
    band = ((data["age"] - 20) // 5 * 5 + 20).astype(int)
    bands = sorted(band.unique())
    series = []
    for color, name in enumerate(GROUPS):
        rows = data["smoking_group"] == name
        stats = data[rows].groupby(band[rows])["fev1"].agg(["mean", "count"])
        values = [round(stats.at[b, "mean"])
                  if b in stats.index and stats.at[b, "count"] >= 5 else None
                  for b in bands]
        if any(v is not None for v in values):
            series.append({"name": name, "color": color, "values": values})
    return {"ages": [int(b) for b in bands], "series": series}


def render_hero(data):
    st.markdown(HERO.format(count=len(data)), unsafe_allow_html=True)


def render_story(data):
    content = age_series(data)
    if len(content["ages"]) < 2 or not content["series"]:
        return
    st.subheader("A lifetime of breathing")
    html = PAGE.replace("__DATA__", json.dumps(content))
    if hasattr(st, "iframe"):
        st.iframe(html, height=540)
    else:
        import streamlit.components.v1 as components
        components.html(html, height=540)
