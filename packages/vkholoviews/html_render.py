"""Interactive Vulkan-Vivid HTML5 Canvas renderer for vkholoviews.

Provides crisp, HiDPI, hover-interactive charts (Curve, Bars, Histogram, Points,
Overlay, Layout) that work identically in JupyterLab and static exported HTML
with zero external JS dependencies. Massive GPU-shaded point clouds / map tile
overlays automatically fall back to the Vulkan rasterizer wrapped in the same
Vulkan-Vivid card frame.
"""

from __future__ import annotations

import base64
import html as _html
import io
import json
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .core import Layout, Overlay, Viewable
from .elements import Bars, Curve, Histogram, Path, Points, Tiles

_PALETTE = [
    "#38bdf8",  # Vivid sky
    "#34d399",  # Vivid emerald
    "#c084fc",  # Vivid violet
    "#fbbf24",  # Vivid amber
    "#fb923c",  # Vivid orange
    "#22d3ee",  # Vivid cyan
    "#e879f9",  # Vivid orchid
    "#fb7185",  # Vivid rose
]

_COLOR_MAP = {
    "cyan": "#22d3ee",
    "magenta": "#e879f9",
    "yellow": "#fbbf24",
    "lime": "#4ade80",
    "green": "#34d399",
    "blue": "#38bdf8",
    "orange": "#fb923c",
    "red": "#fb7185",
    "purple": "#c084fc",
    "violet": "#c084fc",
    "white": "#edf2ff",
}

_MAX_CANVAS_POINTS = 4000


def _norm_color(c: Any, idx: int) -> str:
    if isinstance(c, str) and c:
        cl = c.strip().lower()
        if cl in _COLOR_MAP:
            return _COLOR_MAP[cl]
        if cl.startswith("#") or cl.startswith("rgb"):
            return c.strip()
    if isinstance(c, (tuple, list)) and len(c) >= 3:
        return f"rgb({int(c[0])},{int(c[1])},{int(c[2])})"
    return _PALETTE[idx % len(_PALETTE)]


def _extract_col(data: Any, col: str) -> Any:
    if isinstance(data, dict):
        v = data[col]
    else:
        v = data[col]
    if hasattr(v, "to_numpy"):
        return v.to_numpy()
    if hasattr(v, "values"):
        vv = v.values
        return vv.to_numpy() if hasattr(vv, "to_numpy") else np.asarray(vv)
    return np.asarray(v)


def _to_float_list(arr: Any) -> List[Optional[float]]:
    a = np.asarray(arr, dtype=np.float64).ravel()
    out: List[Optional[float]] = []
    for v in a:
        if np.isfinite(v):
            out.append(round(float(v), 6))
        else:
            out.append(None)
    return out


def _downsample_xy(xs: np.ndarray, ys: np.ndarray, max_n: int = 800) -> Tuple[List[float], List[float]]:
    n = min(len(xs), len(ys))
    xs = np.asarray(xs[:n], dtype=np.float64)
    ys = np.asarray(ys[:n], dtype=np.float64)
    mask = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[mask], ys[mask]
    if len(xs) > max_n:
        idx = np.linspace(0, len(xs) - 1, max_n).astype(int)
        xs, ys = xs[idx], ys[idx]
    return [round(float(v), 6) for v in xs], [round(float(v), 6) for v in ys]


def _render_raster_card(obj: Viewable) -> str:
    """Wrap Vulkan-rendered PIL image in the matching Vulkan-Vivid card."""
    title = str(obj.get_opt("title", "") or "")
    width = int(obj.get_opt("width", 660) or 660)
    img = obj.render()
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    hdr = ""
    if title:
        hdr = (
            f'<div style="display:flex;justify-content:space-between;align-items:center;'
            f'gap:8px;margin-bottom:10px;">'
            f'<span style="font-family:\'Plus Jakarta Sans\',\'DM Sans\',-apple-system,sans-serif;font-weight:700;font-size:15px;letter-spacing:-0.01em;color:#ffffff;">{_html.escape(title)}</span>'
            f'<span style="font-size:11.5px;color:#9eb0d1;">Vulkan GPU Render</span></div>'
        )
    return (
        f'<div style="background:linear-gradient(180deg,rgba(56,189,248,0.08) 0%,rgba(20,28,51,0) 64px),#141c33;'
        f'border:1px solid rgba(148,177,255,0.22);border-top:2px solid #38bdf8;'
        f'border-radius:12px;padding:14px 16px;max-width:{width + 32}px;'
        f'font-family:\'DM Sans\',-apple-system,sans-serif;color:#edf2ff;box-shadow:0 8px 24px rgba(4,8,20,0.38);">'
        f'{hdr}'
        f'<img src="data:image/png;base64,{b64}" alt="{_html.escape(title or "vkholoviews chart")}" '
        f'style="width:100%;max-width:{width}px;height:auto;border-radius:9px;border:1px solid rgba(148,177,255,0.18);display:block;"/>'
        f'</div>'
    )


def _build_chart_spec(obj: Viewable) -> Optional[Dict[str, Any]]:
    """Convert a Viewable into a JSON spec for the interactive Canvas renderer, or None for raster fallback."""
    if isinstance(obj, Bars):
        labels_raw = _extract_col(obj.data, obj.kdims[0])
        vals_raw = _extract_col(obj.data, obj.vdims[0])
        labels = [str(x) for x in np.asarray(labels_raw).ravel()]
        vals = [float(v) if np.isfinite(v) else 0.0 for v in np.asarray(vals_raw, dtype=np.float64).ravel()]
        color = _norm_color(obj.get_opt("color"), 0)
        return {
            "kind": "bars",
            "title": str(obj.get_opt("title", "") or f"{obj.vdims[0]} by {obj.kdims[0]}"),
            "xlabel": str(obj.get_opt("xlabel", obj.kdims[0])),
            "ylabel": str(obj.get_opt("ylabel", obj.vdims[0])),
            "width": int(obj.get_opt("width", 660) or 660),
            "height": int(obj.get_opt("height", 320) or 320),
            "labels": labels,
            "values": [round(v, 5) for v in vals],
            "color": color,
        }

    if isinstance(obj, Histogram):
        counts, edges = obj.compute_gpu()
        return {
            "kind": "hist",
            "title": str(obj.get_opt("title", "") or f"Distribution of {obj.kdims[0]}"),
            "xlabel": str(obj.get_opt("xlabel", obj.kdims[0])),
            "ylabel": str(obj.get_opt("ylabel", "Count")),
            "width": int(obj.get_opt("width", 660) or 660),
            "height": int(obj.get_opt("height", 310) or 310),
            "counts": [int(c) for c in np.asarray(counts).ravel()],
            "edges": [round(float(e), 6) for e in np.asarray(edges).ravel()],
            "color": _norm_color(obj.get_opt("color"), 0),
        }

    if isinstance(obj, Curve):
        xs_raw = _extract_col(obj.data, obj.kdims[0])
        ys_raw = _extract_col(obj.data, obj.vdims[0])
        xs, ys = _downsample_xy(xs_raw, ys_raw)
        return {
            "kind": "xy",
            "title": str(obj.get_opt("title", "") or f"{obj.vdims[0]} vs {obj.kdims[0]}"),
            "xlabel": str(obj.get_opt("xlabel", obj.kdims[0])),
            "ylabel": str(obj.get_opt("ylabel", obj.vdims[0])),
            "width": int(obj.get_opt("width", 660) or 660),
            "height": int(obj.get_opt("height", 320) or 320),
            "series": [
                {
                    "type": "line",
                    "name": str(obj.get_opt("label", "") or obj.vdims[0]),
                    "color": _norm_color(obj.get_opt("color"), 0),
                    "x": xs,
                    "y": ys,
                }
            ],
        }

    if isinstance(obj, Points):
        xs_raw = np.asarray(_extract_col(obj.data, obj.kdims[0]), dtype=np.float64).ravel()
        ys_raw = np.asarray(_extract_col(obj.data, obj.kdims[1]), dtype=np.float64).ravel()
        if len(xs_raw) > _MAX_CANVAS_POINTS:
            return None
        mask = np.isfinite(xs_raw) & np.isfinite(ys_raw)
        xs = [round(float(v), 6) for v in xs_raw[mask]]
        ys = [round(float(v), 6) for v in ys_raw[mask]]
        return {
            "kind": "xy",
            "title": str(obj.get_opt("title", "") or f"{obj.kdims[1]} vs {obj.kdims[0]}"),
            "xlabel": str(obj.get_opt("xlabel", obj.kdims[0])),
            "ylabel": str(obj.get_opt("ylabel", obj.kdims[1])),
            "width": int(obj.get_opt("width", 640) or 640),
            "height": int(obj.get_opt("height", 340) or 340),
            "series": [
                {
                    "type": "scatter",
                    "name": str(obj.get_opt("label", "") or obj.kdims[1]),
                    "color": _norm_color(obj.get_opt("color"), 0),
                    "x": xs,
                    "y": ys,
                }
            ],
        }

    if isinstance(obj, Overlay):
        # If any layer is Tiles or Path or a huge Points cloud, use Vulkan rasterizer
        for layer in obj.layers:
            if isinstance(layer, (Tiles, Path, Bars, Histogram)):
                return None
            if isinstance(layer, Points):
                xs_raw = _extract_col(layer.data, layer.kdims[0])
                if len(xs_raw) > _MAX_CANVAS_POINTS:
                    return None
        series: List[Dict[str, Any]] = []
        xlabel = str(obj.get_opt("xlabel", "") or "")
        ylabel = str(obj.get_opt("ylabel", "") or "")
        for idx, layer in enumerate(obj.layers):
            if isinstance(layer, Curve):
                xs, ys = _downsample_xy(_extract_col(layer.data, layer.kdims[0]), _extract_col(layer.data, layer.vdims[0]))
                if not xlabel:
                    xlabel = layer.kdims[0]
                if not ylabel:
                    ylabel = layer.vdims[0]
                series.append({
                    "type": "line",
                    "name": str(layer.get_opt("label", "") or layer.vdims[0] or f"Series {idx + 1}"),
                    "color": _norm_color(layer.get_opt("color"), idx),
                    "x": xs,
                    "y": ys,
                })
            elif isinstance(layer, Points):
                xs_raw = np.asarray(_extract_col(layer.data, layer.kdims[0]), dtype=np.float64).ravel()
                ys_raw = np.asarray(_extract_col(layer.data, layer.kdims[1]), dtype=np.float64).ravel()
                mask = np.isfinite(xs_raw) & np.isfinite(ys_raw)
                if not xlabel:
                    xlabel = layer.kdims[0]
                if not ylabel:
                    ylabel = layer.kdims[1]
                series.append({
                    "type": "scatter",
                    "name": str(layer.get_opt("label", "") or layer.kdims[1] or f"Points {idx + 1}"),
                    "color": _norm_color(layer.get_opt("color"), idx),
                    "x": [round(float(v), 6) for v in xs_raw[mask]],
                    "y": [round(float(v), 6) for v in ys_raw[mask]],
                })
        if not series:
            return None
        return {
            "kind": "xy",
            "title": str(obj.get_opt("title", "") or f"{ylabel} vs {xlabel}"),
            "xlabel": xlabel,
            "ylabel": ylabel,
            "width": int(obj.get_opt("width", 660) or 660),
            "height": int(obj.get_opt("height", 330) or 330),
            "series": series,
        }

    return None


def _render_canvas_card(spec: Dict[str, Any]) -> str:
    uid = "vkhv_" + uuid.uuid4().hex[:8]
    w = int(spec["width"])
    h = int(spec["height"])
    title = _html.escape(spec["title"])
    payload = json.dumps(spec, separators=(",", ":")).replace("</", "<\\/")
    legend_html = ""
    if spec["kind"] == "xy" and len(spec["series"]) > 1:
        pills = []
        for idx, s in enumerate(spec["series"]):
            nm = _html.escape(s["name"])
            col = _html.escape(s["color"])
            pills.append(
                f'<button type="button" data-idx="{idx}" style="display:inline-flex;align-items:center;gap:5px;'
                f'background:#1a2442;color:#edf2ff;border:1px solid rgba(148,177,255,0.24);border-radius:8px;'
                f'padding:3px 10px;font-size:11.5px;font-weight:600;font-family:inherit;cursor:pointer;">'
                f'<span style="width:8px;height:8px;border-radius:50%;background:{col};display:inline-block;"></span>'
                f'{nm}</button>'
            )
        legend_html = '<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:9px;">' + "".join(pills) + "</div>"

    return f"""
<div id="{uid}" style="position:relative;background:linear-gradient(180deg,rgba(56,189,248,0.08) 0%,rgba(20,28,51,0) 64px),#141c33;border:1px solid rgba(148,177,255,0.22);border-top:2px solid #38bdf8;border-radius:12px;padding:14px 16px;max-width:{w + 32}px;font-family:'DM Sans',-apple-system,sans-serif;color:#edf2ff;user-select:none;box-shadow:0 8px 24px rgba(4,8,20,0.38);">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;margin-bottom:10px;">
    <span style="font-family:'Plus Jakarta Sans','DM Sans',-apple-system,sans-serif;font-weight:700;font-size:15px;letter-spacing:-0.01em;color:#ffffff;">{title}</span>
    <span style="font-size:11.5px;color:#9eb0d1;">Hover chart to inspect values</span>
  </div>
  {legend_html}
  <div style="position:relative;">
    <canvas id="{uid}_cvs" width="{w}" height="{h}" style="width:100%;max-width:{w}px;height:auto;background:#0d1326;border:1px solid rgba(148,177,255,0.18);border-radius:9px;display:block;cursor:crosshair;"></canvas>
    <div id="{uid}_tip" style="display:none;position:absolute;pointer-events:none;background:rgba(11,16,32,0.96);border:1px solid rgba(148,177,255,0.34);border-radius:8px;padding:7px 10px;font-size:11.5px;font-family:'JetBrains Mono',monospace;color:#edf2ff;box-shadow:0 8px 22px rgba(4,8,20,0.55);z-index:10;white-space:nowrap;"></div>
  </div>
</div>
<script>
(function() {{
  const root = document.getElementById("{uid}");
  if (!root) return;
  const spec = {payload};
  const cvs = document.getElementById("{uid}_cvs");
  const tip = document.getElementById("{uid}_tip");
  const ctx = cvs.getContext("2d");
  const W = spec.width, H = spec.height;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  cvs.width = Math.round(W * dpr);
  cvs.height = Math.round(H * dpr);
  ctx.scale(dpr, dpr);

  const hidden = new Set();
  let hover = null;

  function fmt(v) {{
    if (Math.abs(v) >= 10000 || (Math.abs(v) > 0 && Math.abs(v) < 0.001)) return v.toExponential(2);
    if (Math.abs(v - Math.round(v)) < 1e-6) return String(Math.round(v));
    return Number(v.toFixed(3)).toString();
  }}

  function drawGrid(padL, padR, padT, padB, yMin, yMax) {{
    const pW = W - padL - padR, pH = H - padT - padB;
    ctx.strokeStyle = "rgba(148,177,255,0.12)";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#9eb0d1";
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {{
      const t = i / 4;
      const py = padT + (1 - t) * pH;
      const val = yMin + t * (yMax - yMin);
      ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + pW, py); ctx.stroke();
      ctx.fillText(fmt(val), padL - 8, py + 4);
    }}
    ctx.strokeStyle = "rgba(148,177,255,0.22)";
    ctx.strokeRect(padL, padT, pW, pH);
    // Axis labels
    ctx.fillStyle = "#c6d4f0";
    ctx.font = "600 11.5px 'DM Sans', -apple-system, sans-serif";
    ctx.textAlign = "center";
    if (spec.xlabel) ctx.fillText(spec.xlabel, padL + pW / 2, H - 6);
    if (spec.ylabel) {{
      ctx.save();
      ctx.translate(14, padT + pH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(spec.ylabel, 0, 0);
      ctx.restore();
    }}
  }}

  function draw() {{
    ctx.fillStyle = "#0d1326";
    ctx.fillRect(0, 0, W, H);

    if (spec.kind === "bars") {{
      const labels = spec.labels, vals = spec.values, N = labels.length;
      if (!N) return;
      const maxLen = Math.max(...labels.map(s => s.length), 1);
      const angled = N > 6 || maxLen > 10;
      const padL = 58, padR = 18, padT = 22, padB = angled ? 72 : 42;
      const pW = W - padL - padR, pH = H - padT - padB;
      let yMin = Math.min(0, ...vals), yMax = Math.max(0, ...vals);
      if (yMax === yMin) yMax = yMin + 1;
      yMax += (yMax - yMin) * 0.12;
      drawGrid(padL, padR, padT, padB, yMin, yMax);
      const slot = pW / N;
      const bw = Math.max(6, Math.min(48, slot * 0.68));
      const zeroY = padT + (1 - (0 - yMin) / (yMax - yMin)) * pH;
      for (let i = 0; i < N; i++) {{
        const v = vals[i];
        const bx = padL + i * slot + (slot - bw) / 2;
        const vy = padT + (1 - (v - yMin) / (yMax - yMin)) * pH;
        const top = Math.min(vy, zeroY), bh = Math.max(2, Math.abs(zeroY - vy));
        const isH = hover && hover.idx === i;
        ctx.fillStyle = isH ? "#ffffff" : spec.color;
        ctx.globalAlpha = isH ? 0.96 : 0.88;
        ctx.fillRect(bx, top, bw, bh);
        ctx.globalAlpha = 1;
        if (N <= 10) {{
          ctx.fillStyle = "#edf2ff";
          ctx.font = "600 10.5px 'JetBrains Mono', monospace";
          ctx.textAlign = "center";
          ctx.fillText(fmt(v), bx + bw / 2, top - 5);
        }}
        ctx.fillStyle = isH ? "#ffffff" : "#c6d4f0";
        ctx.font = "11px 'DM Sans', -apple-system, sans-serif";
        if (angled) {{
          ctx.save();
          ctx.translate(bx + bw / 2, padT + pH + 10);
          ctx.rotate(-Math.PI / 5);
          ctx.textAlign = "right";
          ctx.fillText(labels[i].slice(0, 16), 0, 0);
          ctx.restore();
        }} else {{
          ctx.textAlign = "center";
          ctx.fillText(labels[i].slice(0, 14), bx + bw / 2, padT + pH + 16);
        }}
      }}
      return;
    }}

    if (spec.kind === "hist") {{
      const counts = spec.counts, edges = spec.edges, N = counts.length;
      if (!N) return;
      const padL = 58, padR = 18, padT = 18, padB = 40;
      const pW = W - padL - padR, pH = H - padT - padB;
      const yMax = Math.max(1, ...counts) * 1.1;
      drawGrid(padL, padR, padT, padB, 0, yMax);
      const bw = pW / N;
      for (let i = 0; i < N; i++) {{
        const bh = (counts[i] / yMax) * pH;
        const isH = hover && hover.idx === i;
        ctx.fillStyle = isH ? "#34d399" : spec.color;
        ctx.globalAlpha = isH ? 0.98 : 0.84;
        ctx.fillRect(padL + i * bw + 0.5, padT + pH - bh, Math.max(1, bw - 1), bh);
        ctx.globalAlpha = 1;
      }}
      ctx.fillStyle = "#9eb0d1";
      ctx.font = "11px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      for (let t = 0; t <= 4; t++) {{
        const px = padL + (t / 4) * pW;
        const val = edges[0] + (t / 4) * (edges[edges.length - 1] - edges[0]);
        ctx.fillText(fmt(val), px, padT + pH + 15);
      }}
      return;
    }}

    // kind === "xy" (Curve / Points / Overlay)
    const padL = 62, padR = 18, padT = 18, padB = 42;
    const pW = W - padL - padR, pH = H - padT - padB;
    const active = spec.series.filter((_, i) => !hidden.has(i));
    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    for (const s of active) {{
      for (let i = 0; i < s.x.length; i++) {{
        if (s.x[i] < xMin) xMin = s.x[i];
        if (s.x[i] > xMax) xMax = s.x[i];
        if (s.y[i] < yMin) yMin = s.y[i];
        if (s.y[i] > yMax) yMax = s.y[i];
      }}
    }}
    if (!isFinite(xMin)) {{ xMin = 0; xMax = 1; yMin = 0; yMax = 1; }}
    if (xMax === xMin) xMax = xMin + 1;
    if (yMax === yMin) {{ yMin -= 0.5; yMax += 0.5; }}
    const yPad = (yMax - yMin) * 0.08;
    yMin -= yPad; yMax += yPad;
    drawGrid(padL, padR, padT, padB, yMin, yMax);

    // X ticks
    ctx.fillStyle = "#9eb0d1";
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    for (let t = 0; t <= 4; t++) {{
      const px = padL + (t / 4) * pW;
      const val = xMin + (t / 4) * (xMax - xMin);
      ctx.fillText(fmt(val), px, padT + pH + 15);
    }}

    const toX = x => padL + ((x - xMin) / (xMax - xMin)) * pW;
    const toY = y => padT + (1 - (y - yMin) / (yMax - yMin)) * pH;

    spec.series.forEach((s, si) => {{
      if (hidden.has(si)) return;
      if (s.type === "line") {{
        ctx.strokeStyle = s.color;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        for (let i = 0; i < s.x.length; i++) {{
          const px = toX(s.x[i]), py = toY(s.y[i]);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }}
        ctx.stroke();
        if (s.x.length <= 28) {{
          ctx.fillStyle = s.color;
          for (let i = 0; i < s.x.length; i++) {{
            ctx.beginPath(); ctx.arc(toX(s.x[i]), toY(s.y[i]), 3.2, 0, Math.PI * 2); ctx.fill();
          }}
        }}
      }} else {{
        ctx.fillStyle = s.color;
        ctx.globalAlpha = 0.78;
        for (let i = 0; i < s.x.length; i++) {{
          ctx.beginPath(); ctx.arc(toX(s.x[i]), toY(s.y[i]), 3, 0, Math.PI * 2); ctx.fill();
        }}
        ctx.globalAlpha = 1;
      }}
    }});

    if (hover && hover.pts && hover.pts.length) {{
      ctx.strokeStyle = "rgba(255,255,255,0.28)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(hover.px, padT); ctx.lineTo(hover.px, padT + pH); ctx.stroke();
      ctx.setLineDash([]);
      for (const p of hover.pts) {{
        ctx.beginPath(); ctx.arc(p.px, p.py, 5, 0, Math.PI * 2);
        ctx.fillStyle = p.color; ctx.fill();
        ctx.lineWidth = 1.8; ctx.strokeStyle = "#ffffff"; ctx.stroke();
      }}
    }}
  }}

  function showTip(mx, my, htmlStr) {{
    tip.innerHTML = htmlStr;
    tip.style.display = "block";
    const rect = cvs.getBoundingClientRect();
    const rx = (mx / W) * rect.width;
    const ry = (my / H) * rect.height;
    const left = rx > rect.width * 0.62 ? Math.max(6, rx - tip.offsetWidth - 12) : Math.min(rect.width - tip.offsetWidth - 6, rx + 12);
    const top = Math.max(6, Math.min(rect.height - tip.offsetHeight - 6, ry - 18));
    tip.style.left = left + "px";
    tip.style.top = top + "px";
  }}

  cvs.addEventListener("pointermove", e => {{
    const rect = cvs.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (W / rect.width);
    const my = (e.clientY - rect.top) * (H / rect.height);

    if (spec.kind === "bars") {{
      const padL = 58, padR = 18;
      const pW = W - padL - padR, N = spec.labels.length;
      if (mx < padL || mx > padL + pW || !N) {{ hover = null; tip.style.display = "none"; draw(); return; }}
      const idx = Math.max(0, Math.min(N - 1, Math.floor(((mx - padL) / pW) * N)));
      hover = {{idx}};
      draw();
      showTip(mx, my, "<strong style='color:#ffffff;'>" + spec.labels[idx] + "</strong><br>" + spec.ylabel + ": <strong style='color:" + spec.color + ";'>" + fmt(spec.values[idx]) + "</strong>");
      return;
    }}

    if (spec.kind === "hist") {{
      const padL = 58, padR = 18;
      const pW = W - padL - padR, N = spec.counts.length;
      if (mx < padL || mx > padL + pW || !N) {{ hover = null; tip.style.display = "none"; draw(); return; }}
      const idx = Math.max(0, Math.min(N - 1, Math.floor(((mx - padL) / pW) * N)));
      hover = {{idx}};
      draw();
      showTip(mx, my, "[" + fmt(spec.edges[idx]) + ", " + fmt(spec.edges[idx + 1]) + "]<br>Count: <strong style='color:#34d399;'>" + spec.counts[idx] + "</strong>");
      return;
    }}

    // xy hover
    const padL = 62, padR = 18, padT = 18, padB = 42;
    const pW = W - padL - padR, pH = H - padT - padB;
    if (mx < padL || mx > padL + pW || my < padT || my > padT + pH) {{
      hover = null; tip.style.display = "none"; draw(); return;
    }}
    const active = spec.series.map((s, si) => [s, si]).filter(([_, si]) => !hidden.has(si));
    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    for (const [s] of active) {{
      for (let i = 0; i < s.x.length; i++) {{
        if (s.x[i] < xMin) xMin = s.x[i]; if (s.x[i] > xMax) xMax = s.x[i];
        if (s.y[i] < yMin) yMin = s.y[i]; if (s.y[i] > yMax) yMax = s.y[i];
      }}
    }}
    if (!isFinite(xMin)) return;
    if (xMax === xMin) xMax = xMin + 1;
    if (yMax === yMin) {{ yMin -= 0.5; yMax += 0.5; }}
    const yPad = (yMax - yMin) * 0.08;
    yMin -= yPad; yMax += yPad;
    const xAt = xMin + ((mx - padL) / pW) * (xMax - xMin);
    const toX = x => padL + ((x - xMin) / (xMax - xMin)) * pW;
    const toY = y => padT + (1 - (y - yMin) / (yMax - yMin)) * pH;

    const pts = [];
    const lines = [];
    let snapPx = mx;
    for (const [s] of active) {{
      if (!s.x.length) continue;
      let best = 0, bestD = Infinity;
      for (let i = 0; i < s.x.length; i++) {{
        const d = s.type === "scatter"
          ? Math.hypot(toX(s.x[i]) - mx, toY(s.y[i]) - my)
          : Math.abs(s.x[i] - xAt);
        if (d < bestD) {{ bestD = d; best = i; }}
      }}
      const px = toX(s.x[best]), py = toY(s.y[best]);
      snapPx = px;
      pts.push({{px, py, color: s.color}});
      lines.push("<span style='color:" + s.color + ";'>&#9679;</span> " + s.name + ": <strong>" + fmt(s.y[best]) + "</strong> (x=" + fmt(s.x[best]) + ")");
    }}
    hover = {{px: snapPx, pts}};
    draw();
    showTip(mx, my, lines.join("<br>"));
  }});

  cvs.addEventListener("pointerleave", () => {{
    hover = null; tip.style.display = "none"; draw();
  }});

  root.querySelectorAll("button[data-idx]").forEach(btn => {{
    btn.addEventListener("click", () => {{
      const i = parseInt(btn.getAttribute("data-idx"), 10);
      if (hidden.has(i)) {{ hidden.delete(i); btn.style.opacity = "1"; }}
      else {{ hidden.add(i); btn.style.opacity = "0.4"; }}
      hover = null; tip.style.display = "none";
      draw();
    }});
  }});

  draw();
}})();
</script>
"""


def render_viewable_html(obj: Viewable) -> str:
    """Render any vkholoviews Viewable as an interactive Antigravity-Dark HTML5 card."""
    if isinstance(obj, Layout):
        cols = obj._cols or min(len(obj.items), 2)
        cards = "".join(f"<div>{render_viewable_html(item)}</div>" for item in obj.items)
        return (
            f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));'
            f'gap:14px;max-width:{cols * 680}px;align-items:start;">{cards}</div>'
        )
    spec = _build_chart_spec(obj)
    if spec is None:
        return _render_raster_card(obj)
    return _render_canvas_card(spec)
