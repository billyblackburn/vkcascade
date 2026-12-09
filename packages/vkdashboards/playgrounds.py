"""vkdashboards.playgrounds: Self-contained interactive HTML5 Canvas ML playgrounds.

Works identically inside JupyterLab notebooks (via ``_repr_html_()``) and in
static exported HTML book pages (zero external JS dependencies).
"""

from __future__ import annotations

import json
import uuid
from typing import Any

__all__ = [
    "AttentionPlayground",
    "Conv2DPlayground",
    "MLPPlayground",
    "PerceptronPlayground",
    "interact_attention",
    "interact_conv2d",
    "interact_mlp",
    "interact_perceptron",
]


class _BasePlayground:
    """Base class for self-contained HTML5 Canvas widgets."""

    def _repr_html_(self) -> str:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} title={getattr(self, 'title', '')!r}>"


# ---------------------------------------------------------------------------
# 1. Interactive Perceptron Decision-Boundary Playground (Foundations Part A)
# ---------------------------------------------------------------------------
class PerceptronPlayground(_BasePlayground):
    """Interactive 2D single-neuron decision boundary playground (AND / OR / NAND / XOR)."""

    def __init__(
        self,
        dataset: str = "AND",
        width: int = 620,
        height: int = 330,
        title: str = "Interactive Perceptron Decision-Boundary Playground",
    ) -> None:
        self.dataset = dataset.upper() if dataset.upper() in ("AND", "OR", "NAND", "XOR") else "AND"
        self.width = int(width)
        self.height = int(height)
        self.title = str(title)

    def _repr_html_(self) -> str:
        uid = "vkp_perc_" + uuid.uuid4().hex[:8]
        return f"""
<div id="{uid}" style="background:#141c33;border:1px solid rgba(148,177,255,0.22);border-top:2px solid #38bdf8;border-radius:10px;padding:14px 16px;max-width:{self.width + 36}px;font-family:'DM Sans',-apple-system,sans-serif;color:#edf2ff;user-select:none;">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
    <span style="font-weight:700;font-size:15.5px;color:#ffffff;">{self.title}</span>
    <span style="font-size:12px;color:#9eb0d1;">Slide w&#8321;, w&#8322;, b or click Auto-Train &middot; Try XOR!</span>
  </div>
  <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;align-items:center;">
    <span style="font-size:12.5px;color:#9eb0d1;font-weight:600;margin-right:2px;">Gate:</span>
    <button type="button" data-ds="AND" style="background:#1a2442;color:#38bdf8;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:4px 10px;font-size:12.5px;font-weight:700;cursor:pointer;">AND</button>
    <button type="button" data-ds="OR" style="background:#1a2442;color:#34d399;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:4px 10px;font-size:12.5px;font-weight:700;cursor:pointer;">OR</button>
    <button type="button" data-ds="NAND" style="background:#1a2442;color:#c084fc;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:4px 10px;font-size:12.5px;font-weight:700;cursor:pointer;">NAND</button>
    <button type="button" data-ds="XOR" style="background:#1a2442;color:#fb923c;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:4px 10px;font-size:12.5px;font-weight:700;cursor:pointer;">XOR (Impossible!)</button>
    <span style="flex:1;"></span>
    <button type="button" data-act="train" style="background:#1f3a60;color:#ffffff;border:1px solid #38bdf8;border-radius:6px;padding:4px 12px;font-size:12.5px;font-weight:700;cursor:pointer;">&#9654; Auto-Train</button>
    <button type="button" data-act="reset" style="background:#1a2442;color:#c6d4f0;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:4px 10px;font-size:12.5px;font-weight:600;cursor:pointer;">Reset</button>
  </div>
  <canvas id="{uid}_cvs" width="{self.width}" height="{self.height}" style="width:100%;max-width:{self.width}px;height:auto;background:#0d1326;border:1px solid rgba(148,177,255,0.18);border-radius:8px;display:block;"></canvas>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-top:10px;">
    <label style="font-size:12.5px;color:#c6d4f0;display:flex;flex-direction:column;gap:3px;">
      <span>Weight <code>w&#8321;</code>: <strong id="{uid}_w1v" style="color:#38bdf8;">1.00</strong></span>
      <input id="{uid}_w1" type="range" min="-5" max="5" step="0.05" value="1.0" style="accent-color:#38bdf8;cursor:pointer;">
    </label>
    <label style="font-size:12.5px;color:#c6d4f0;display:flex;flex-direction:column;gap:3px;">
      <span>Weight <code>w&#8322;</code>: <strong id="{uid}_w2v" style="color:#34d399;">1.00</strong></span>
      <input id="{uid}_w2" type="range" min="-5" max="5" step="0.05" value="1.0" style="accent-color:#34d399;cursor:pointer;">
    </label>
    <label style="font-size:12.5px;color:#c6d4f0;display:flex;flex-direction:column;gap:3px;">
      <span>Bias <code>b</code>: <strong id="{uid}_bv" style="color:#fbbf24;">-1.50</strong></span>
      <input id="{uid}_b" type="range" min="-5" max="5" step="0.05" value="-1.5" style="accent-color:#fbbf24;cursor:pointer;">
    </label>
  </div>
  <div style="margin-top:10px;background:#0d1326;border:1px solid rgba(148,177,255,0.18);border-radius:8px;padding:8px 12px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;font-size:12.5px;">
    <span id="{uid}_eq" style="font-family:'JetBrains Mono',monospace;color:#c6d4f0;">z = 1.00&middot;x&#8321; + 1.00&middot;x&#8322; - 1.50</span>
    <span id="{uid}_acc" style="font-weight:700;color:#34d399;">Accuracy: 4/4 (100%)</span>
  </div>
  <div id="{uid}_note" style="margin-top:6px;font-size:12px;color:#9eb0d1;min-height:16px;"></div>
  <div style="margin-top:6px;font-size:11.5px;color:#9eb0d1;line-height:1.45;">
    <strong style="color:#c6d4f0;">Browser JS playground:</strong> Runs a lightweight 4-point logic-gate demo locally in JavaScript for interactive intuition (separate from the real Vulkan GPU training cells above).
  </div>
</div>
<script>
(function() {{
  const root = document.getElementById("{uid}");
  if (!root) return;
  const cvs = document.getElementById("{uid}_cvs");
  const ctx = cvs.getContext("2d");
  const w1In = document.getElementById("{uid}_w1");
  const w2In = document.getElementById("{uid}_w2");
  const bIn = document.getElementById("{uid}_b");
  const w1V = document.getElementById("{uid}_w1v");
  const w2V = document.getElementById("{uid}_w2v");
  const bV = document.getElementById("{uid}_bv");
  const eqEl = document.getElementById("{uid}_eq");
  const accEl = document.getElementById("{uid}_acc");
  const noteEl = document.getElementById("{uid}_note");

  const DATASETS = {{
    AND:  [[0,0,0],[0,1,0],[1,0,0],[1,1,1]],
    OR:   [[0,0,0],[0,1,1],[1,0,1],[1,1,1]],
    NAND: [[0,0,1],[0,1,1],[1,0,1],[1,1,0]],
    XOR:  [[0,0,0],[0,1,1],[1,0,1],[1,1,0]]
  }};
  let dsName = {json.dumps(self.dataset)};
  let w1 = 2.0, w2 = 2.0, b = -3.0;
  let animId = null;

  function sigmoid(z) {{ return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z)))); }}

  function highlightDsBtn() {{
    root.querySelectorAll("button[data-ds]").forEach(btn => {{
      const active = btn.getAttribute("data-ds") === dsName;
      btn.style.borderColor = active ? "#38bdf8" : "rgba(148,177,255,0.24)";
      btn.style.background = active ? "#222d40" : "#1a2442";
    }});
  }}

  function syncInputs() {{
    w1In.value = w1.toFixed(2);
    w2In.value = w2.toFixed(2);
    bIn.value = b.toFixed(2);
    w1V.textContent = (w1 >= 0 ? "+" : "") + w1.toFixed(2);
    w2V.textContent = (w2 >= 0 ? "+" : "") + w2.toFixed(2);
    bV.textContent = (b >= 0 ? "+" : "") + b.toFixed(2);
    const s2 = w2 >= 0 ? "+ " + w2.toFixed(2) : "- " + Math.abs(w2).toFixed(2);
    const sb = b >= 0 ? "+ " + b.toFixed(2) : "- " + Math.abs(b).toFixed(2);
    eqEl.textContent = "z = " + w1.toFixed(2) + "*x1 " + s2 + "*x2 " + sb;
  }}

  function draw() {{
    const W = cvs.width, H = cvs.height;
    const padL = 56, padR = 210, padT = 24, padB = 40;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const xMin = -0.35, xMax = 1.35, yMin = -0.35, yMax = 1.35;
    const toPx = (x, y) => [
      padL + ((x - xMin) / (xMax - xMin)) * plotW,
      padT + (1 - (y - yMin) / (yMax - yMin)) * plotH
    ];

    ctx.fillStyle = "#0d1326";
    ctx.fillRect(0, 0, W, H);

    // 2D probability heatmap inside plot area
    const step = 4;
    for (let py = 0; py < plotH; py += step) {{
      const y = yMax - (py / plotH) * (yMax - yMin);
      for (let px = 0; px < plotW; px += step) {{
        const x = xMin + (px / plotW) * (xMax - xMin);
        const p = sigmoid(w1 * x + w2 * y + b);
        const r = Math.round(28 * (1 - p) + 22 * p);
        const g = Math.round(45 * (1 - p) + 112 * p);
        const bl = Math.round(88 * (1 - p) + 84 * p);
        ctx.fillStyle = "rgb(" + r + "," + g + "," + bl + ")";
        ctx.fillRect(padL + px, padT + py, step, step);
      }}
    }}

    // Grid lines at 0 and 1
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    ctx.lineWidth = 1;
    [0, 1].forEach(v => {{
      const [gx0, gy0] = toPx(v, yMin), [gx1, gy1] = toPx(v, yMax);
      ctx.beginPath(); ctx.moveTo(gx0, gy0); ctx.lineTo(gx1, gy1); ctx.stroke();
      const [hx0, hy0] = toPx(xMin, v), [hx1, hy1] = toPx(xMax, v);
      ctx.beginPath(); ctx.moveTo(hx0, hy0); ctx.lineTo(hx1, hy1); ctx.stroke();
    }});

    // Plot border
    ctx.strokeStyle = "rgba(148,177,255,0.24)";
    ctx.strokeRect(padL, padT, plotW, plotH);

    // Decision boundary line w1*x + w2*y + b = 0
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();
    if (Math.hypot(w1, w2) > 1e-4) {{
      let pA, pB;
      if (Math.abs(w2) >= Math.abs(w1)) {{
        pA = toPx(xMin, -(w1 * xMin + b) / w2);
        pB = toPx(xMax, -(w1 * xMax + b) / w2);
      }} else {{
        pA = toPx(-(w2 * yMin + b) / w1, yMin);
        pB = toPx(-(w2 * yMax + b) / w1, yMax);
      }}
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 2.5;
      ctx.setLineDash([7, 5]);
      ctx.beginPath();
      ctx.moveTo(pA[0], pA[1]);
      ctx.lineTo(pB[0], pB[1]);
      ctx.stroke();
      ctx.setLineDash([]);
    }}
    ctx.restore();

    // Axis ticks & labels
    ctx.fillStyle = "#9eb0d1";
    ctx.font = "11.5px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    [0, 1].forEach(v => {{
      const [px] = toPx(v, yMin);
      ctx.fillText(String(v), px, padT + plotH + 16);
      const [, py] = toPx(xMin, v);
      ctx.textAlign = "right";
      ctx.fillText(String(v), padL - 10, py + 4);
      ctx.textAlign = "center";
    }});
    ctx.fillStyle = "#c6d4f0";
    ctx.font = "600 12px 'DM Sans', -apple-system, sans-serif";
    ctx.fillText("Input x1", padL + plotW / 2, H - 8);
    ctx.save();
    ctx.translate(16, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Input x2", 0, 0);
    ctx.restore();

    // Draw 4 truth-table points + right-side live table
    const pts = DATASETS[dsName];
    let correct = 0;
    const rx = padL + plotW + 18;
    ctx.textAlign = "left";
    ctx.fillStyle = "#ffffff";
    ctx.font = "700 13px 'DM Sans', -apple-system, sans-serif";
    ctx.fillText(dsName + " Truth Table", rx, padT + 14);
    ctx.fillStyle = "#9eb0d1";
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.fillText("(x1,x2)  y   P(1)  OK", rx, padT + 34);

    pts.forEach((pt, idx) => {{
      const [x1, x2, y] = pt;
      const p = sigmoid(w1 * x1 + w2 * x2 + b);
      const pred = p >= 0.5 ? 1 : 0;
      const ok = pred === y;
      if (ok) correct++;
      const [px, py] = toPx(x1, x2);

      // Outer ring for target class
      ctx.beginPath();
      ctx.arc(px, py, 12, 0, Math.PI * 2);
      ctx.fillStyle = y === 1 ? "#34d399" : "#38bdf8";
      ctx.fill();
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = ok ? "#ffffff" : "#fb7185";
      ctx.stroke();

      ctx.fillStyle = "#0d1326";
      ctx.font = "700 12px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(String(y), px, py + 4);

      // Table row
      const ry = padT + 58 + idx * 28;
      ctx.textAlign = "left";
      ctx.fillStyle = "#edf2ff";
      ctx.font = "12px 'JetBrains Mono', monospace";
      ctx.fillText("(" + x1 + "," + x2 + ")   " + y + "  " + p.toFixed(2), rx, ry);
      ctx.fillStyle = ok ? "#34d399" : "#fb7185";
      ctx.font = "700 12px 'DM Sans', -apple-system, sans-serif";
      ctx.fillText(ok ? "✓" : "✗", rx + 142, ry);
    }});

    // Legend
    const ly = padT + 188;
    ctx.textAlign = "left";
    ctx.fillStyle = "#38bdf8";
    ctx.beginPath(); ctx.arc(rx + 6, ly, 5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#c6d4f0"; ctx.font = "11.5px 'DM Sans', -apple-system, sans-serif";
    ctx.fillText("Class 0 (No)", rx + 18, ly + 4);

    ctx.fillStyle = "#34d399";
    ctx.beginPath(); ctx.arc(rx + 6, ly + 22, 5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#c6d4f0";
    ctx.fillText("Class 1 (Yes)", rx + 18, ly + 26);

    ctx.strokeStyle = "#fbbf24"; ctx.lineWidth = 2; ctx.setLineDash([5, 3]);
    ctx.beginPath(); ctx.moveTo(rx, ly + 44); ctx.lineTo(rx + 16, ly + 44); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#fbbf24";
    ctx.fillText("Decision Line (z=0)", rx + 22, ly + 48);

    const pct = Math.round((correct / pts.length) * 100);
    accEl.textContent = "Accuracy: " + correct + "/" + pts.length + " (" + pct + "%)";
    accEl.style.color = pct === 100 ? "#34d399" : "#fb923c";
    if (dsName === "XOR") {{
      noteEl.textContent = "Notice: No single straight yellow line can put (0,1) & (1,0) on one side and (0,0) & (1,1) on the other — max accuracy is 75%!";
      noteEl.style.color = "#fb923c";
    }} else if (pct === 100) {{
      noteEl.textContent = "Linearly separable! One straight decision line cleanly separates Class 0 and Class 1.";
      noteEl.style.color = "#34d399";
    }} else {{
      noteEl.textContent = "Drag the sliders or click Auto-Train to find weights that separate all 4 corners.";
      noteEl.style.color = "#9eb0d1";
    }}
  }}

  function autoTrain() {{
    if (animId) cancelAnimationFrame(animId);
    let step = 0;
    const pts = DATASETS[dsName];
    function tick() {{
      const lr = 0.35;
      for (let k = 0; k < 4; k++) {{
        let gw1 = 0, gw2 = 0, gb = 0;
        for (const [x1, x2, y] of pts) {{
          const p = sigmoid(w1 * x1 + w2 * x2 + b);
          const err = p - y;
          gw1 += err * x1; gw2 += err * x2; gb += err;
        }}
        w1 = Math.max(-5, Math.min(5, w1 - lr * gw1));
        w2 = Math.max(-5, Math.min(5, w2 - lr * gw2));
        b  = Math.max(-5, Math.min(5, b  - lr * gb));
      }}
      syncInputs();
      draw();
      step++;
      if (step < 45) animId = requestAnimationFrame(tick);
      else animId = null;
    }}
    tick();
  }}

  root.querySelectorAll("button[data-ds]").forEach(btn => {{
    btn.addEventListener("click", () => {{
      if (animId) {{ cancelAnimationFrame(animId); animId = null; }}
      dsName = btn.getAttribute("data-ds");
      w1 = 0.4; w2 = -0.3; b = 0.0;
      highlightDsBtn();
      syncInputs();
      draw();
    }});
  }});
  root.querySelector("button[data-act='train']").addEventListener("click", autoTrain);
  root.querySelector("button[data-act='reset']").addEventListener("click", () => {{
    if (animId) {{ cancelAnimationFrame(animId); animId = null; }}
    w1 = 0.2; w2 = 0.2; b = -0.1;
    syncInputs();
    draw();
  }});
  [w1In, w2In, bIn].forEach(el => el.addEventListener("input", () => {{
    if (animId) {{ cancelAnimationFrame(animId); animId = null; }}
    w1 = parseFloat(w1In.value);
    w2 = parseFloat(w2In.value);
    b = parseFloat(bIn.value);
    syncInputs();
    draw();
  }}));

  highlightDsBtn();
  syncInputs();
  draw();
}})();
</script>
"""


def interact_perceptron(
    dataset: str = "AND",
    width: int = 620,
    height: int = 330,
    title: str = "Interactive Perceptron Decision-Boundary Playground",
) -> PerceptronPlayground:
    """Create an interactive 2D single-neuron decision boundary widget."""
    return PerceptronPlayground(dataset=dataset, width=width, height=height, title=title)


# ---------------------------------------------------------------------------
# 2. Interactive MLP Decision-Boundary Playground (Foundations Part B)
# ---------------------------------------------------------------------------
class MLPPlayground(_BasePlayground):
    """Interactive 2-layer MLP backpropagation playground (XOR / Circle / Spiral)."""

    def __init__(
        self,
        dataset: str = "XOR",
        hidden: int = 6,
        activation: str = "tanh",
        width: int = 620,
        height: int = 340,
        title: str = "Interactive MLP Playground: Watch Backprop Bend Space",
    ) -> None:
        self.dataset = dataset if dataset in ("XOR", "Circle", "Spiral") else "XOR"
        self.hidden = int(max(2, min(16, hidden)))
        self.activation = activation if activation in ("tanh", "relu", "sigmoid") else "tanh"
        self.width = int(width)
        self.height = int(height)
        self.title = str(title)

    def _repr_html_(self) -> str:
        uid = "vkp_mlp_" + uuid.uuid4().hex[:8]
        return f"""
<div id="{uid}" style="background:#141c33;border:1px solid rgba(148,177,255,0.22);border-top:2px solid #34d399;border-radius:10px;padding:14px 16px;max-width:{self.width + 36}px;font-family:'DM Sans',-apple-system,sans-serif;color:#edf2ff;user-select:none;">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
    <span style="font-weight:700;font-size:15.5px;color:#ffffff;">{self.title}</span>
    <span style="font-size:12px;color:#9eb0d1;">Live 2 &rarr; H &rarr; 1 neural net trained in your browser</span>
  </div>
  <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;align-items:center;">
    <button type="button" data-act="toggle" style="background:#134d3d;color:#34d399;border:1px solid #10b981;border-radius:6px;padding:5px 12px;font-size:12.5px;font-weight:700;cursor:pointer;">&#9654; Train</button>
    <button type="button" data-act="step" style="background:#1a2442;color:#38bdf8;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:5px 10px;font-size:12.5px;font-weight:600;cursor:pointer;">+25 Epochs</button>
    <button type="button" data-act="reset" style="background:#1a2442;color:#c6d4f0;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:5px 10px;font-size:12.5px;font-weight:600;cursor:pointer;">Reset</button>
    <span style="width:6px;"></span>
    <label style="font-size:12px;color:#c6d4f0;">Dataset:
      <select id="{uid}_ds" style="background:#1a2442;color:#edf2ff;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:3px 6px;font-size:12px;">
        <option value="XOR">XOR Clusters</option>
        <option value="Circle">Concentric Circle</option>
        <option value="Spiral">2-Arm Spiral</option>
      </select>
    </label>
    <label style="font-size:12px;color:#c6d4f0;">Hidden:
      <select id="{uid}_hid" style="background:#1a2442;color:#edf2ff;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:3px 6px;font-size:12px;">
        <option value="2">2 neurons</option>
        <option value="4">4 neurons</option>
        <option value="6">6 neurons</option>
        <option value="12">12 neurons</option>
      </select>
    </label>
    <label style="font-size:12px;color:#c6d4f0;">Activation:
      <select id="{uid}_act" style="background:#1a2442;color:#edf2ff;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:3px 6px;font-size:12px;">
        <option value="tanh">Tanh</option>
        <option value="relu">ReLU</option>
        <option value="sigmoid">Sigmoid</option>
      </select>
    </label>
  </div>
  <canvas id="{uid}_cvs" width="{self.width}" height="{self.height}" style="width:100%;max-width:{self.width}px;height:auto;background:#0d1326;border:1px solid rgba(148,177,255,0.18);border-radius:8px;display:block;"></canvas>
  <div style="margin-top:10px;background:#0d1326;border:1px solid rgba(148,177,255,0.18);border-radius:8px;padding:8px 12px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;font-size:12.5px;font-family:'JetBrains Mono',monospace;">
    <span style="color:#38bdf8;">Epoch: <strong id="{uid}_ep">0</strong></span>
    <span style="color:#fbbf24;">BCE Loss: <strong id="{uid}_loss">0.693</strong></span>
    <span style="color:#34d399;">Accuracy: <strong id="{uid}_acc">50.0%</strong></span>
  </div>
  <div style="margin-top:8px;font-size:11.5px;color:#9eb0d1;line-height:1.45;">
    <strong style="color:#c6d4f0;">Browser JS playground:</strong> Trains a tiny synthetic 2D toy dataset locally in JavaScript so you can experiment live on static pages (separate from the real Vulkan GPU <code>vktensors</code> cells above).
  </div>
</div>
<script>
(function() {{
  const root = document.getElementById("{uid}");
  if (!root) return;
  const cvs = document.getElementById("{uid}_cvs");
  const ctx = cvs.getContext("2d");
  const dsSel = document.getElementById("{uid}_ds");
  const hidSel = document.getElementById("{uid}_hid");
  const actSel = document.getElementById("{uid}_act");
  const toggleBtn = root.querySelector("button[data-act='toggle']");
  const epEl = document.getElementById("{uid}_ep");
  const lossEl = document.getElementById("{uid}_loss");
  const accEl = document.getElementById("{uid}_acc");

  dsSel.value = {json.dumps(self.dataset)};
  hidSel.value = String({self.hidden});
  actSel.value = {json.dumps(self.activation)};

  let seed = 42;
  function rand() {{
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  }}
  function randn() {{
    return Math.sqrt(-2 * Math.log(Math.max(1e-7, rand()))) * Math.cos(2 * Math.PI * rand());
  }}

  let pts = [];
  let H = parseInt(hidSel.value, 10);
  let actName = actSel.value;
  let W1, b1, W2, b2, epoch = 0, running = false, rafId = null;

  function makeData(name) {{
    seed = 1337;
    pts = [];
    if (name === "XOR") {{
      const centers = [[-0.55,-0.55,0],[0.55,0.55,0],[-0.55,0.55,1],[0.55,-0.55,1]];
      for (const [cx, cy, y] of centers) {{
        for (let i = 0; i < 18; i++) {{
          pts.push([cx + randn() * 0.16, cy + randn() * 0.16, y]);
        }}
      }}
    }} else if (name === "Circle") {{
      for (let i = 0; i < 40; i++) {{
        const a = rand() * Math.PI * 2, r = rand() * 0.36;
        pts.push([r * Math.cos(a), r * Math.sin(a), 1]);
      }}
      for (let i = 0; i < 48; i++) {{
        const a = rand() * Math.PI * 2, r = 0.64 + rand() * 0.26;
        pts.push([r * Math.cos(a), r * Math.sin(a), 0]);
      }}
    }} else {{
      for (let i = 0; i < 44; i++) {{
        const t = (i / 44) * 2.5 * Math.PI;
        const r = 0.12 + 0.78 * (i / 44);
        pts.push([r * Math.cos(t) + randn() * 0.04, r * Math.sin(t) + randn() * 0.04, 1]);
        pts.push([-r * Math.cos(t) + randn() * 0.04, -r * Math.sin(t) + randn() * 0.04, 0]);
      }}
    }}
  }}

  function initNet() {{
    seed = 77 + H * 13;
    H = parseInt(hidSel.value, 10);
    actName = actSel.value;
    const scale = Math.sqrt(2 / (2 + H));
    W1 = Array.from({{length: H}}, () => [randn() * scale * 1.6, randn() * scale * 1.6]);
    b1 = Array.from({{length: H}}, () => randn() * 0.15);
    W2 = Array.from({{length: H}}, () => randn() * scale * 1.4);
    b2 = 0.0;
    epoch = 0;
  }}

  function act(z) {{
    if (actName === "relu") return z > 0 ? z : 0.05 * z;
    if (actName === "sigmoid") return 1 / (1 + Math.exp(-Math.max(-15, Math.min(15, z))));
    return Math.tanh(z);
  }}
  function dact(z, a) {{
    if (actName === "relu") return z > 0 ? 1 : 0.05;
    if (actName === "sigmoid") return a * (1 - a);
    return 1 - a * a;
  }}
  function sig(z) {{ return 1 / (1 + Math.exp(-Math.max(-18, Math.min(18, z)))); }}

  function forward(x1, x2) {{
    let z2 = b2;
    for (let j = 0; j < H; j++) {{
      z2 += W2[j] * act(W1[j][0] * x1 + W1[j][1] * x2 + b1[j]);
    }}
    return sig(z2);
  }}

  function trainEpochs(n) {{
    const lr = actName === "sigmoid" ? 0.6 : 0.22;
    const N = pts.length;
    for (let e = 0; e < n; e++) {{
      const gW1 = Array.from({{length: H}}, () => [0, 0]);
      const gb1 = new Array(H).fill(0);
      const gW2 = new Array(H).fill(0);
      let gb2 = 0;
      for (let i = 0; i < N; i++) {{
        const [x1, x2, y] = pts[i];
        const z1 = new Array(H), a1 = new Array(H);
        let z2 = b2;
        for (let j = 0; j < H; j++) {{
          z1[j] = W1[j][0] * x1 + W1[j][1] * x2 + b1[j];
          a1[j] = act(z1[j]);
          z2 += W2[j] * a1[j];
        }}
        const dz2 = sig(z2) - y;
        gb2 += dz2;
        for (let j = 0; j < H; j++) {{
          gW2[j] += dz2 * a1[j];
          const dz1 = dz2 * W2[j] * dact(z1[j], a1[j]);
          gW1[j][0] += dz1 * x1;
          gW1[j][1] += dz1 * x2;
          gb1[j] += dz1;
        }}
      }}
      for (let j = 0; j < H; j++) {{
        W1[j][0] -= lr * (gW1[j][0] / N + 0.001 * W1[j][0]);
        W1[j][1] -= lr * (gW1[j][1] / N + 0.001 * W1[j][1]);
        b1[j]    -= lr * (gb1[j] / N);
        W2[j]    -= lr * (gW2[j] / N + 0.001 * W2[j]);
      }}
      b2 -= lr * (gb2 / N);
      epoch++;
    }}
  }}

  function draw() {{
    const W = cvs.width, Hc = cvs.height;
    const pad = 18;
    const plotS = Math.min(Hc - 2 * pad, 304);
    const ox = pad, oy = (Hc - plotS) / 2;

    ctx.fillStyle = "#0d1326";
    ctx.fillRect(0, 0, W, Hc);

    // Decision heatmap
    const step = 4;
    for (let py = 0; py < plotS; py += step) {{
      const y = 1.15 - (py / plotS) * 2.3;
      for (let px = 0; px < plotS; px += step) {{
        const x = -1.15 + (px / plotS) * 2.3;
        const p = forward(x, y);
        const r = Math.round(24 * (1 - p) + 22 * p);
        const g = Math.round(44 * (1 - p) + 126 * p);
        const bl = Math.round(92 * (1 - p) + 88 * p);
        ctx.fillStyle = "rgb(" + r + "," + g + "," + bl + ")";
        ctx.fillRect(ox + px, oy + py, step, step);
      }}
    }}
    ctx.strokeStyle = "rgba(148,177,255,0.24)";
    ctx.strokeRect(ox, oy, plotS, plotS);

    // Points + metrics
    let loss = 0, correct = 0;
    for (const [x, y, label] of pts) {{
      const p = forward(x, y);
      const pc = Math.max(1e-6, Math.min(1 - 1e-6, p));
      loss += -(label * Math.log(pc) + (1 - label) * Math.log(1 - pc));
      if ((p >= 0.5 ? 1 : 0) === label) correct++;
      const px = ox + ((x + 1.15) / 2.3) * plotS;
      const py = oy + ((1.15 - y) / 2.3) * plotS;
      ctx.beginPath();
      ctx.arc(px, py, 4.8, 0, Math.PI * 2);
      ctx.fillStyle = label === 1 ? "#34d399" : "#38bdf8";
      ctx.fill();
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = "#0d1326";
      ctx.stroke();
    }}
    loss /= pts.length;
    const acc = (correct / pts.length) * 100;
    epEl.textContent = String(epoch);
    lossEl.textContent = loss.toFixed(3);
    accEl.textContent = acc.toFixed(1) + "%";

    // Mini network architecture diagram on the right
    const nx = ox + plotS + 26;
    const nw = W - nx - 18;
    ctx.fillStyle = "#ffffff";
    ctx.font = "700 13px 'DM Sans', -apple-system, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Live Network Weights", nx, oy + 16);
    ctx.fillStyle = "#9eb0d1";
    ctx.font = "11.5px 'JetBrains Mono', monospace";
    ctx.fillText("2 -> " + H + " (" + actName + ") -> 1", nx, oy + 34);

    const colX = [nx + 24, nx + nw * 0.52, nx + nw - 22];
    const inY = [oy + plotS * 0.38, oy + plotS * 0.68];
    const hidY = Array.from({{length: H}}, (_, j) => oy + 56 + ((plotS - 84) * (j + 0.5)) / H);
    const outY = oy + plotS * 0.53;

    for (let j = 0; j < H; j++) {{
      for (let i = 0; i < 2; i++) {{
        const w = W1[j][i];
        ctx.strokeStyle = w >= 0 ? "rgba(52,211,153," + Math.min(0.95, 0.15 + Math.abs(w) * 0.25) + ")" : "rgba(242,166,121," + Math.min(0.95, 0.15 + Math.abs(w) * 0.25) + ")";
        ctx.lineWidth = Math.min(3.5, 0.6 + Math.abs(w) * 0.7);
        ctx.beginPath(); ctx.moveTo(colX[0], inY[i]); ctx.lineTo(colX[1], hidY[j]); ctx.stroke();
      }}
      const wo = W2[j];
      ctx.strokeStyle = wo >= 0 ? "rgba(52,211,153," + Math.min(0.95, 0.15 + Math.abs(wo) * 0.25) + ")" : "rgba(242,166,121," + Math.min(0.95, 0.15 + Math.abs(wo) * 0.25) + ")";
      ctx.lineWidth = Math.min(3.5, 0.6 + Math.abs(wo) * 0.7);
      ctx.beginPath(); ctx.moveTo(colX[1], hidY[j]); ctx.lineTo(colX[2], outY); ctx.stroke();
    }}

    const drawNode = (x, y, col, lbl) => {{
      ctx.beginPath(); ctx.arc(x, y, 10, 0, Math.PI * 2);
      ctx.fillStyle = "#141c33"; ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = col; ctx.stroke();
      if (lbl) {{
        ctx.fillStyle = "#edf2ff"; ctx.font = "700 10px 'JetBrains Mono', monospace";
        ctx.textAlign = "center"; ctx.fillText(lbl, x, y + 3.5);
      }}
    }};
    drawNode(colX[0], inY[0], "#38bdf8", "x1");
    drawNode(colX[0], inY[1], "#38bdf8", "x2");
    hidY.forEach((y, j) => drawNode(colX[1], y, "#c084fc", "h" + (j + 1)));
    drawNode(colX[2], outY, "#34d399", "y");

    ctx.textAlign = "left";
    ctx.fillStyle = "#34d399"; ctx.font = "11px 'DM Sans', -apple-system, sans-serif";
    ctx.fillText("Green = +weight", nx, oy + plotS - 18);
    ctx.fillStyle = "#fb923c";
    ctx.fillText("Orange = -weight", nx, oy + plotS - 3);
  }}

  function stop() {{
    running = false;
    if (rafId) {{ cancelAnimationFrame(rafId); rafId = null; }}
    toggleBtn.innerHTML = "&#9654; Train";
  }}

  function loop() {{
    if (!running) return;
    trainEpochs(4);
    draw();
    if (epoch >= 800) {{ stop(); return; }}
    rafId = requestAnimationFrame(loop);
  }}

  toggleBtn.addEventListener("click", () => {{
    if (running) {{ stop(); }}
    else {{
      running = true;
      toggleBtn.innerHTML = "&#9208; Pause";
      loop();
    }}
  }});
  root.querySelector("button[data-act='step']").addEventListener("click", () => {{
    stop(); trainEpochs(25); draw();
  }});
  root.querySelector("button[data-act='reset']").addEventListener("click", () => {{
    stop(); initNet(); draw();
  }});
  [dsSel, hidSel, actSel].forEach(el => el.addEventListener("change", () => {{
    stop(); makeData(dsSel.value); initNet(); draw();
  }}));

  makeData(dsSel.value);
  initNet();
  trainEpochs(60);
  draw();
}})();
</script>
"""


def interact_mlp(
    dataset: str = "XOR",
    hidden: int = 6,
    activation: str = "tanh",
    width: int = 620,
    height: int = 340,
    title: str = "Interactive MLP Playground: Watch Backprop Bend Space",
) -> MLPPlayground:
    """Create an interactive 2-layer MLP backpropagation playground widget."""
    return MLPPlayground(
        dataset=dataset, hidden=hidden, activation=activation, width=width, height=height, title=title
    )


# ---------------------------------------------------------------------------
# 3. Interactive 2D Convolution & Edge-Filter Visualizer (Images Part 2)
# ---------------------------------------------------------------------------
class Conv2DPlayground(_BasePlayground):
    """Interactive 2D sliding 3x3 convolution kernel & ReLU feature-map explorer."""

    def __init__(
        self,
        preset: str = "boot",
        kernel: str = "edge",
        width: int = 640,
        height: int = 300,
        title: str = "Interactive 2D Convolution: Sliding 3x3 Filter Explorer",
    ) -> None:
        self.preset = preset if preset in ("boot", "shirt", "bag") else "boot"
        self.kernel = kernel if kernel in ("edge", "vert", "horiz", "sharpen", "blur") else "edge"
        self.width = int(width)
        self.height = int(height)
        self.title = str(title)

    def _repr_html_(self) -> str:
        uid = "vkp_conv_" + uuid.uuid4().hex[:8]
        return f"""
<div id="{uid}" style="background:#141c33;border:1px solid rgba(148,177,255,0.22);border-top:2px solid #fbbf24;border-radius:10px;padding:14px 16px;max-width:{self.width + 36}px;font-family:'DM Sans',-apple-system,sans-serif;color:#edf2ff;user-select:none;">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
    <span style="font-weight:700;font-size:15.5px;color:#ffffff;">{self.title}</span>
    <span style="font-size:12px;color:#9eb0d1;">Hover or tap the input grid to slide the 3&times;3 filter</span>
  </div>
  <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;align-items:center;">
    <label style="font-size:12px;color:#c6d4f0;">Image:
      <select id="{uid}_img" style="background:#1a2442;color:#edf2ff;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:3px 6px;font-size:12px;">
        <option value="boot">Ankle Boot</option>
        <option value="shirt">T-Shirt</option>
        <option value="bag">Handbag</option>
      </select>
    </label>
    <label style="font-size:12px;color:#c6d4f0;">3&times;3 Filter:
      <select id="{uid}_ker" style="background:#1a2442;color:#edf2ff;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:3px 6px;font-size:12px;">
        <option value="edge">Edge Detect (Laplacian)</option>
        <option value="vert">Vertical Edges (Sobel X)</option>
        <option value="horiz">Horizontal Edges (Sobel Y)</option>
        <option value="sharpen">Sharpen</option>
        <option value="blur">Box Blur</option>
      </select>
    </label>
    <label style="font-size:12px;color:#34d399;display:inline-flex;align-items:center;gap:4px;cursor:pointer;margin-left:4px;">
      <input id="{uid}_relu" type="checkbox" checked style="accent-color:#34d399;"> Apply ReLU
    </label>
    <span style="flex:1;"></span>
    <button type="button" data-act="scan" style="background:#1a2442;color:#fbbf24;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:4px 10px;font-size:12px;font-weight:700;cursor:pointer;">&#9654; Scan</button>
  </div>
  <canvas id="{uid}_cvs" width="{self.width}" height="{self.height}" style="width:100%;max-width:{self.width}px;height:auto;background:#0d1326;border:1px solid rgba(148,177,255,0.18);border-radius:8px;cursor:crosshair;touch-action:none;display:block;"></canvas>
  <div id="{uid}_math" style="margin-top:10px;background:#0d1326;border:1px solid rgba(148,177,255,0.18);border-radius:8px;padding:8px 12px;font-size:12px;font-family:'JetBrains Mono',monospace;color:#c6d4f0;overflow-x:auto;white-space:nowrap;"></div>
  <div style="margin-top:8px;font-size:11.5px;color:#9eb0d1;line-height:1.45;">
    <strong style="color:#c6d4f0;">Browser JS playground:</strong> Uses synthetic 12&times;12 pixel sprites and classic hand-crafted 3&times;3 kernels in JavaScript for intuition (separate from the real Vulkan GPU <code>Conv2d</code> training cells above).
  </div>
</div>
<script>
(function() {{
  const root = document.getElementById("{uid}");
  if (!root) return;
  const cvs = document.getElementById("{uid}_cvs");
  const ctx = cvs.getContext("2d");
  const imgSel = document.getElementById("{uid}_img");
  const kerSel = document.getElementById("{uid}_ker");
  const reluChk = document.getElementById("{uid}_relu");
  const scanBtn = root.querySelector("button[data-act='scan']");
  const mathEl = document.getElementById("{uid}_math");

  imgSel.value = {json.dumps(self.preset)};
  kerSel.value = {json.dumps(self.kernel)};

  const IMAGES = {{
    boot: [
      "............",
      ".....####...",
      ".....####...",
      ".....####...",
      ".....####...",
      "....#####...",
      "...######...",
      "..#######...",
      ".########...",
      ".#########..",
      ".#########..",
      "............"
    ],
    shirt: [
      "............",
      "..###..###..",
      ".##########.",
      ".##########.",
      ".##.####.##.",
      "....####....",
      "....####....",
      "....####....",
      "....####....",
      "....####....",
      "....####....",
      "............"
    ],
    bag: [
      "............",
      "....####....",
      "...#....#...",
      "...#....#...",
      ".##########.",
      ".##########.",
      ".###.##.###.",
      ".##########.",
      ".##########.",
      ".##########.",
      "............",
      "............"
    ]
  }};

  const KERNELS = {{
    edge:    [[-1,-1,-1],[-1,8,-1],[-1,-1,-1]],
    vert:    [[-1,0,1],[-2,0,2],[-1,0,1]],
    horiz:   [[-1,-2,-1],[0,0,0],[1,2,1]],
    sharpen: [[0,-1,0],[-1,5,-1],[0,-1,0]],
    blur:    [[0.11,0.11,0.11],[0.11,0.11,0.11],[0.11,0.11,0.11]]
  }};

  let curR = 4, curC = 3, scanning = false, timer = null;
  const N = 12, M = 10;
  const cell = 18;
  const inX = 24, inY = 44;
  const kerX = 266, kerY = 92;
  const outX = 432, outY = 62;

  function getGrid() {{
    return IMAGES[imgSel.value].map(row => Array.from(row).map(ch => ch === "#" ? 1.0 : 0.0));
  }}

  function convAt(grid, K, r, c) {{
    let s = 0;
    for (let dr = 0; dr < 3; dr++)
      for (let dc = 0; dc < 3; dc++)
        s += grid[r + dr][c + dc] * K[dr][dc];
    return s;
  }}

  function draw() {{
    const W = cvs.width, H = cvs.height;
    const grid = getGrid();
    const K = KERNELS[kerSel.value];
    const useRelu = reluChk.checked;

    ctx.fillStyle = "#0d1326";
    ctx.fillRect(0, 0, W, H);

    // Titles
    ctx.fillStyle = "#ffffff";
    ctx.font = "700 13px 'DM Sans', -apple-system, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Input Image (12x12)", inX, 28);
    ctx.fillText("3x3 Filter", kerX, 76);
    ctx.fillText("Feature Map (10x10)", outX, 46);

    // Input grid
    for (let r = 0; r < N; r++) {{
      for (let c = 0; c < N; c++) {{
        const v = grid[r][c];
        ctx.fillStyle = v > 0.5 ? "#38bdf8" : "#16203a";
        ctx.fillRect(inX + c * cell, inY + r * cell, cell - 1, cell - 1);
      }}
    }}
    // Receptive field 3x3 box
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(inX + curC * cell - 1, inY + curR * cell - 1, 3 * cell + 1, 3 * cell + 1);

    // 3x3 Kernel box
    const kc = 36;
    for (let dr = 0; dr < 3; dr++) {{
      for (let dc = 0; dc < 3; dc++) {{
        const w = K[dr][dc];
        ctx.fillStyle = w > 0 ? "rgba(52,211,153,0.22)" : w < 0 ? "rgba(242,166,121,0.22)" : "#16203a";
        ctx.fillRect(kerX + dc * kc, kerY + dr * kc, kc - 2, kc - 2);
        ctx.strokeStyle = "rgba(148,177,255,0.24)";
        ctx.lineWidth = 1;
        ctx.strokeRect(kerX + dc * kc, kerY + dr * kc, kc - 2, kc - 2);
        ctx.fillStyle = w > 0 ? "#34d399" : w < 0 ? "#fb923c" : "#9eb0d1";
        ctx.font = "700 11.5px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText(Number.isInteger(w) ? String(w) : w.toFixed(2), kerX + dc * kc + (kc - 2) / 2, kerY + dr * kc + 22);
      }}
    }}

    // Arrows
    ctx.fillStyle = "#9eb0d1";
    ctx.font = "700 18px 'DM Sans', -apple-system, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("*", kerX - 14, kerY + 60);
    ctx.fillText("=", outX - 24, kerY + 60);

    // Output feature map
    let maxAbs = 1e-4;
    const raw = [];
    for (let r = 0; r < M; r++) {{
      const row = [];
      for (let c = 0; c < M; c++) {{
        let v = convAt(grid, K, r, c);
        if (useRelu) v = Math.max(0, v);
        maxAbs = Math.max(maxAbs, Math.abs(v));
        row.push(v);
      }}
      raw.push(row);
    }}

    for (let r = 0; r < M; r++) {{
      for (let c = 0; c < M; c++) {{
        const v = raw[r][c] / maxAbs;
        if (v >= 0) {{
          const g = Math.round(28 + 210 * v);
          const b = Math.round(38 + 145 * v);
          ctx.fillStyle = "rgb(22," + g + "," + b + ")";
        }} else {{
          const a = Math.abs(v);
          ctx.fillStyle = "rgb(" + Math.round(45 + 195 * a) + "," + Math.round(30 + 70 * a) + ",48)";
        }}
        ctx.fillRect(outX + c * cell, outY + r * cell, cell - 1, cell - 1);
      }}
    }}
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(outX + curC * cell - 1, outY + curR * cell - 1, cell + 1, cell + 1);

    // Dot-product readout
    const z = convAt(grid, K, curR, curC);
    const outVal = useRelu ? Math.max(0, z) : z;
    mathEl.innerHTML =
      "<span style='color:#fbbf24;'>Patch[" + curR + ":" + (curR + 3) + ", " + curC + ":" + (curC + 3) + "]</span>" +
      " &middot; Filter = <strong style='color:#38bdf8;'>" + z.toFixed(2) + "</strong>" +
      (useRelu ? " &rarr; ReLU = <strong style='color:#34d399;'>" + outVal.toFixed(2) + "</strong>" : "") +
      " &nbsp; <span style='color:#9eb0d1;'>(Output pixel [" + curR + ", " + curC + "])</span>";
  }}

  function pickAt(clientX, clientY) {{
    const rect = cvs.getBoundingClientRect();
    const x = (clientX - rect.left) * (cvs.width / rect.width);
    const y = (clientY - rect.top) * (cvs.height / rect.height);
    if (x >= inX && x < inX + N * cell && y >= inY && y < inY + N * cell) {{
      curC = Math.max(0, Math.min(M - 1, Math.floor((x - inX) / cell) - 1));
      curR = Math.max(0, Math.min(M - 1, Math.floor((y - inY) / cell) - 1));
      draw();
    }} else if (x >= outX && x < outX + M * cell && y >= outY && y < outY + M * cell) {{
      curC = Math.max(0, Math.min(M - 1, Math.floor((x - outX) / cell)));
      curR = Math.max(0, Math.min(M - 1, Math.floor((y - outY) / cell)));
      draw();
    }}
  }}

  function stopScan() {{
    scanning = false;
    if (timer) {{ clearInterval(timer); timer = null; }}
    scanBtn.innerHTML = "&#9654; Scan";
  }}

  cvs.addEventListener("pointermove", e => {{ if (!scanning) pickAt(e.clientX, e.clientY); }});
  cvs.addEventListener("pointerdown", e => {{ stopScan(); pickAt(e.clientX, e.clientY); }});
  scanBtn.addEventListener("click", () => {{
    if (scanning) {{ stopScan(); return; }}
    scanning = true;
    scanBtn.innerHTML = "&#9208; Stop";
    timer = setInterval(() => {{
      curC++;
      if (curC >= M) {{ curC = 0; curR = (curR + 1) % M; }}
      draw();
    }}, 90);
  }});
  [imgSel, kerSel, reluChk].forEach(el => el.addEventListener("change", draw));
  draw();
}})();
</script>
"""


def interact_conv2d(
    preset: str = "boot",
    kernel: str = "edge",
    width: int = 640,
    height: int = 300,
    title: str = "Interactive 2D Convolution: Sliding 3x3 Filter Explorer",
) -> Conv2DPlayground:
    """Create an interactive 2D sliding-kernel convolution & ReLU visualizer."""
    return Conv2DPlayground(preset=preset, kernel=kernel, width=width, height=height, title=title)


# ---------------------------------------------------------------------------
# 4. Interactive Causal Self-Attention Visualizer (Sequences & Language Part 2)
# ---------------------------------------------------------------------------
class AttentionPlayground(_BasePlayground):
    """Interactive Transformer Q·K^T / sqrt(d) Self-Attention arc & heatmap explorer."""

    def __init__(
        self,
        preset: str = "bank",
        causal: bool = True,
        width: int = 640,
        height: int = 330,
        title: str = "Interactive Transformer Self-Attention Explorer",
    ) -> None:
        self.preset = preset if preset in ("bank", "england", "goal") else "bank"
        self.causal = bool(causal)
        self.width = int(width)
        self.height = int(height)
        self.title = str(title)

    def _repr_html_(self) -> str:
        uid = "vkp_attn_" + uuid.uuid4().hex[:8]
        checked = "checked" if self.causal else ""
        return f"""
<div id="{uid}" style="background:#141c33;border:1px solid rgba(148,177,255,0.22);border-top:2px solid #c084fc;border-radius:10px;padding:14px 16px;max-width:{self.width + 36}px;font-family:'DM Sans',-apple-system,sans-serif;color:#edf2ff;user-select:none;">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
    <span style="font-weight:700;font-size:15.5px;color:#ffffff;">{self.title}</span>
    <span style="font-size:12px;color:#9eb0d1;">Click any token to inspect its attention weights</span>
  </div>
  <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px;align-items:center;">
    <label style="font-size:12px;color:#c6d4f0;">Sentence:
      <select id="{uid}_sent" style="background:#1a2442;color:#edf2ff;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:3px 6px;font-size:12px;">
        <option value="bank">The bank approved the loan because it grew</option>
        <option value="england">The Bank of England raised rates today</option>
        <option value="goal">The striker scored and the crowd cheered</option>
      </select>
    </label>
    <label style="font-size:12px;color:#c6d4f0;">Head:
      <select id="{uid}_head" style="background:#1a2442;color:#edf2ff;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:3px 6px;font-size:12px;">
        <option value="entity">Head 1: Entity &amp; Pronoun</option>
        <option value="local">Head 2: Local Syntax</option>
      </select>
    </label>
    <label style="font-size:12px;color:#c084fc;display:inline-flex;align-items:center;gap:4px;cursor:pointer;">
      <input id="{uid}_causal" type="checkbox" {checked} style="accent-color:#c084fc;"> Causal Mask (Llama)
    </label>
    <label style="font-size:12px;color:#c6d4f0;display:inline-flex;align-items:center;gap:5px;">
      Temp &tau;=<strong id="{uid}_tv" style="color:#fbbf24;">0.7</strong>
      <input id="{uid}_temp" type="range" min="0.2" max="2.0" step="0.1" value="0.7" style="width:76px;accent-color:#fbbf24;cursor:pointer;">
    </label>
  </div>
  <canvas id="{uid}_cvs" width="{self.width}" height="{self.height}" style="width:100%;max-width:{self.width}px;height:auto;background:#0d1326;border:1px solid rgba(148,177,255,0.18);border-radius:8px;cursor:pointer;display:block;"></canvas>
  <div id="{uid}_info" style="margin-top:10px;background:#0d1326;border:1px solid rgba(148,177,255,0.18);border-radius:8px;padding:8px 12px;font-size:12px;font-family:'JetBrains Mono',monospace;color:#c6d4f0;"></div>
  <div style="margin-top:8px;font-size:11.5px;color:#9eb0d1;line-height:1.45;">
    <strong style="color:#c6d4f0;">Browser JS playground:</strong> Uses compact illustrative 4D Q/K vectors on 3 sample sentences computed in JavaScript so you can click tokens live (separate from the real Vulkan GPU Transformer cells above).
  </div>
</div>
<script>
(function() {{
  const root = document.getElementById("{uid}");
  if (!root) return;
  const cvs = document.getElementById("{uid}_cvs");
  const ctx = cvs.getContext("2d");
  const sentSel = document.getElementById("{uid}_sent");
  const headSel = document.getElementById("{uid}_head");
  const causalChk = document.getElementById("{uid}_causal");
  const tempIn = document.getElementById("{uid}_temp");
  const tvEl = document.getElementById("{uid}_tv");
  const infoEl = document.getElementById("{uid}_info");

  sentSel.value = {json.dumps(self.preset)};

  // Compact hand-crafted 4D semantic Q/K vectors so attention patterns reflect real Transformer heads
  const SENTENCES = {{
    bank: {{
      tokens: ["The", "bank", "approved", "the", "loan", "because", "it", "grew"],
      defaultQ: 6,
      // [finance_entity, action_verb, pronoun_ref, determiner]
      entity: [
        [0.1,0.0,0.0,1.0],[1.6,0.2,1.5,0.1],[0.5,1.4,0.3,0.0],[0.1,0.0,0.0,1.0],
        [1.2,0.5,0.9,0.1],[0.2,0.4,0.3,0.1],[1.6,0.1,1.6,0.0],[0.9,1.2,0.8,0.0]
      ]
    }},
    england: {{
      tokens: ["The", "Bank", "of", "England", "raised", "rates", "today"],
      defaultQ: 5,
      entity: [
        [0.1,0.0,0.0,1.0],[1.5,0.3,1.4,0.1],[0.3,0.1,0.5,0.4],[1.5,0.2,1.4,0.1],
        [0.7,1.4,0.5,0.0],[1.3,1.1,1.0,0.0],[0.2,0.8,0.2,0.1]
      ]
    }},
    goal: {{
      tokens: ["The", "striker", "scored", "and", "the", "crowd", "cheered"],
      defaultQ: 6,
      entity: [
        [0.1,0.0,0.0,1.0],[1.5,0.4,1.2,0.1],[1.1,1.5,0.9,0.0],[0.2,0.2,0.2,0.4],
        [0.1,0.0,0.0,1.0],[1.2,0.6,1.4,0.1],[1.0,1.4,1.4,0.0]
      ]
    }}
  }};

  let selectedQ = SENTENCES[sentSel.value].defaultQ;
  let tokenBoxes = [];

  function computeWeights() {{
    const s = SENTENCES[sentSel.value];
    const T = s.tokens.length;
    const head = headSel.value;
    const causal = causalChk.checked;
    const temp = parseFloat(tempIn.value);
    const mat = [];
    for (let i = 0; i < T; i++) {{
      const logits = [];
      for (let j = 0; j < T; j++) {{
        if (causal && j > i) {{ logits.push(-1e9); continue; }}
        let score = 0;
        if (head === "local") {{
          const dist = Math.abs(i - j);
          score = dist === 1 ? 2.2 : dist === 0 ? 1.0 : Math.max(-1.0, 1.4 - 0.55 * dist);
        }} else {{
          const vi = s.entity[i], vj = s.entity[j];
          for (let d = 0; d < 4; d++) score += vi[d] * vj[d];
          score = score / 2.0 - 0.08 * Math.abs(i - j);
        }}
        logits.push(score / temp);
      }}
      const mx = Math.max(...logits);
      const exps = logits.map(v => v < -1e8 ? 0 : Math.exp(v - mx));
      const sum = exps.reduce((a, b) => a + b, 0) || 1;
      mat.push(exps.map(e => e / sum));
    }}
    return mat;
  }}

  function draw() {{
    const W = cvs.width, H = cvs.height;
    const s = SENTENCES[sentSel.value];
    const toks = s.tokens;
    const T = toks.length;
    if (selectedQ >= T) selectedQ = T - 1;
    const mat = computeWeights();
    const row = mat[selectedQ];

    ctx.fillStyle = "#0d1326";
    ctx.fillRect(0, 0, W, H);

    // Left: Arc visualizer
    const leftW = 370;
    ctx.fillStyle = "#ffffff";
    ctx.font = "700 13px 'DM Sans', -apple-system, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Query Token -> Attended Keys", 16, 24);

    const qY = 66, kY = 266;
    const margin = 16;
    const slotW = (leftW - 2 * margin) / T;
    tokenBoxes = [];

    // Draw attention arcs from selectedQ (top) to all keys (bottom)
    const qx = margin + (selectedQ + 0.5) * slotW;
    for (let j = 0; j < T; j++) {{
      const w = row[j];
      if (w < 0.005) continue;
      const kx = margin + (j + 0.5) * slotW;
      ctx.strokeStyle = "rgba(192,132,252," + Math.min(0.98, 0.12 + w * 1.15) + ")";
      ctx.lineWidth = Math.max(1.2, w * 10);
      ctx.beginPath();
      ctx.moveTo(qx, qY + 18);
      ctx.bezierCurveTo(qx, qY + 100, kx, kY - 100, kx, kY - 18);
      ctx.stroke();
    }}

    // Portable rounded-rect helper (works on all browsers/WebViews)
    function rrect(x, y, w, h, r) {{
      ctx.beginPath();
      ctx.moveTo(x + r, y);
      ctx.arcTo(x + w, y, x + w, y + h, r);
      ctx.arcTo(x + w, y + h, x, y + h, r);
      ctx.arcTo(x, y + h, x, y, r);
      ctx.arcTo(x, y, x + w, y, r);
      ctx.closePath();
    }}

    // Draw top (Query) and bottom (Key) pills
    for (let i = 0; i < T; i++) {{
      const cx = margin + (i + 0.5) * slotW;
      const bw = Math.min(slotW - 4, 58);
      const isQ = i === selectedQ;
      tokenBoxes.push({{i, x: cx - bw / 2, y: qY - 14, w: bw, h: 30}});

      ctx.fillStyle = isQ ? "#352654" : "#16203a";
      ctx.strokeStyle = isQ ? "#c084fc" : "rgba(148,177,255,0.24)";
      ctx.lineWidth = isQ ? 2 : 1;
      rrect(cx - bw / 2, qY - 14, bw, 28, 6);
      ctx.fill(); ctx.stroke();

      ctx.fillStyle = isQ ? "#ffffff" : "#c6d4f0";
      ctx.font = (isQ ? "700 " : "500 ") + "10.5px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(toks[i].slice(0, 7), cx, qY + 4);

      // Key pill at bottom
      const w = row[i];
      const masked = causalChk.checked && i > selectedQ;
      ctx.fillStyle = masked ? "#10172b" : "rgba(52,211,153," + (0.08 + w * 0.55) + ")";
      ctx.strokeStyle = masked ? "rgba(148,177,255,0.16)" : w > 0.2 ? "#34d399" : "rgba(148,177,255,0.24)";
      ctx.lineWidth = 1.2;
      rrect(cx - bw / 2, kY - 14, bw, 28, 6);
      ctx.fill(); ctx.stroke();

      ctx.fillStyle = masked ? "rgba(148,177,255,0.34)" : "#edf2ff";
      ctx.fillText(toks[i].slice(0, 7), cx, kY + 4);

      ctx.fillStyle = masked ? "rgba(148,177,255,0.34)" : "#34d399";
      ctx.font = "600 9.5px 'JetBrains Mono', monospace";
      ctx.fillText(masked ? "mask" : Math.round(w * 100) + "%", cx, kY + 28);
    }}

    // Right: T x T Attention Heatmap Matrix
    const mx = 406, my = 54;
    const mCell = Math.floor(204 / T);
    ctx.fillStyle = "#ffffff";
    ctx.font = "700 13px 'DM Sans', -apple-system, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Attention Matrix (T x T)", mx, 24);
    for (let i = 0; i < T; i++) {{
      for (let j = 0; j < T; j++) {{
        const w = mat[i][j];
        const masked = causalChk.checked && j > i;
        if (masked) {{
          ctx.fillStyle = "#10172b";
        }} else {{
          const r = Math.round(28 + 164 * w);
          const g = Math.round(28 + 125 * w);
          const b = Math.round(48 + 207 * w);
          ctx.fillStyle = "rgb(" + r + "," + g + "," + b + ")";
        }}
        ctx.fillRect(mx + j * mCell, my + i * mCell, mCell - 1, mCell - 1);
      }}
    }}
    // Highlight selected query row in matrix
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 2;
    ctx.strokeRect(mx - 1, my + selectedQ * mCell - 1, T * mCell + 1, mCell + 1);

    // Top attended keys summary
    const pairs = toks.map((t, j) => [t, row[j]]).sort((a, b) => b[1] - a[1]).slice(0, 3);
    const summary = pairs.map(([t, w]) => t + " (" + Math.round(w * 100) + "%)").join("  |  ");
    infoEl.innerHTML =
      "Query <strong style='color:#c084fc;'>&quot;" + toks[selectedQ] + "&quot;</strong> attends most to: " +
      "<strong style='color:#34d399;'>" + summary + "</strong>";
  }}

  cvs.addEventListener("click", e => {{
    const rect = cvs.getBoundingClientRect();
    const x = (e.clientX - rect.left) * (cvs.width / rect.width);
    const y = (e.clientY - rect.top) * (cvs.height / rect.height);
    for (const b of tokenBoxes) {{
      if (x >= b.x && x <= b.x + b.w && y >= b.y - 10 && y <= b.y + b.h + 10) {{
        selectedQ = b.i;
        draw();
        return;
      }}
    }}
    // Also allow clicking rows in the right-hand matrix
    const s = SENTENCES[sentSel.value];
    const mCell = Math.floor(204 / s.tokens.length);
    if (x >= 406 && x <= 406 + s.tokens.length * mCell && y >= 54 && y <= 54 + s.tokens.length * mCell) {{
      selectedQ = Math.min(s.tokens.length - 1, Math.floor((y - 54) / mCell));
      draw();
    }}
  }});
  sentSel.addEventListener("change", () => {{
    selectedQ = SENTENCES[sentSel.value].defaultQ;
    draw();
  }});
  headSel.addEventListener("change", draw);
  causalChk.addEventListener("change", draw);
  tempIn.addEventListener("input", () => {{
    tvEl.textContent = parseFloat(tempIn.value).toFixed(1);
    draw();
  }});

  draw();
}})();
</script>
"""


def interact_attention(
    preset: str = "bank",
    causal: bool = True,
    width: int = 640,
    height: int = 330,
    title: str = "Interactive Transformer Self-Attention Explorer",
) -> AttentionPlayground:
    """Create an interactive Transformer Q*K^T / sqrt(d) self-attention visualizer."""
    return AttentionPlayground(preset=preset, causal=causal, width=width, height=height, title=title)
