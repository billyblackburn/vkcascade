"""vkplot.html_render: Antigravity-Dark interactive HTML5 <canvas> renderers for vkplot.charts."""

from __future__ import annotations

import base64
import html as _html
import io
import json
import uuid
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


class ChartImage:
    """PIL.Image-compatible proxy that renders as an Antigravity-Dark HTML5 card in Jupyter/nbconvert."""

    def __init__(self, img: Image.Image, html_str: str):
        self._img = img
        self._html = html_str

    def to_html(self) -> str:
        return self._html

    def _repr_html_(self) -> str:
        return self._html

    def _repr_png_(self) -> bytes:
        buf = io.BytesIO()
        self._img.save(buf, format="PNG")
        return buf.getvalue()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._img, name)

    def __repr__(self) -> str:
        return f"<vkplot.ChartImage {self._img.width}x{self._img.height}>"


def _uid(prefix: str = "vkp") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _card_shell(
    uid: str,
    title: str,
    subtitle: str,
    body_html: str,
    max_width: int = 920,
    accent: str = "#8ab4f8",
) -> str:
    t_esc = _html.escape(title) if title else ""
    s_esc = _html.escape(subtitle) if subtitle else ""
    header = ""
    if t_esc or s_esc:
        header = (
            f'<div style="display:flex;justify-content:space-between;align-items:baseline;'
            f'flex-wrap:wrap;gap:8px;margin-bottom:8px;">'
            f'<div style="font-size:14px;font-weight:700;color:#e8eaed;">{t_esc}</div>'
            f'<div style="font-size:11.5px;color:#8b949e;">{s_esc}</div>'
            f'</div>'
        )
    return (
        f'<div id="{uid}_card" style="background:#14171c;border:1px solid #262b35;'
        f'border-left:3px solid {accent};border-radius:10px;padding:14px 16px;margin:10px 0;'
        f'max-width:{max_width}px;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;'
        f'color:#e8eaed;box-sizing:border-box;">'
        f'{header}{body_html}</div>'
    )


def render_raster_card(img: Image.Image, title: str = "", subtitle: str = "Vulkan GPU Render") -> str:
    """Wrap any PIL Image inside the matching Antigravity-Dark card frame."""
    uid = _uid("vkpr")
    b64 = _pil_to_b64(img)
    body = (
        f'<div style="background:#0f1115;border:1px solid #262b35;border-radius:8px;'
        f'padding:6px;text-align:center;overflow:hidden;">'
        f'<img src="data:image/png;base64,{b64}" class="vkp-raster" '
        f'style="max-width:100%;height:auto;display:block;margin:0 auto;border-radius:4px;" />'
        f'</div>'
    )
    return _card_shell(uid, title, subtitle, body, max_width=max(560, min(960, img.width + 48)))


def render_side_by_side_html(items: Sequence[Any]) -> str:
    """Arrange ChartImage or PIL.Image items into a responsive Antigravity-Dark CSS grid."""
    uid = _uid("vkpg")
    n = max(1, len(items))
    cols = min(n, 2) if n <= 4 else min(n, 3)
    cells = []
    for item in items:
        if hasattr(item, "_repr_html_"):
            inner = item._repr_html_()
        elif isinstance(item, Image.Image):
            inner = render_raster_card(item, "", "")
        else:
            inner = str(item)
        cells.append(f'<div style="min-width:0;">{inner}</div>')
    return (
        f'<div id="{uid}" style="display:grid;'
        f'grid-template-columns:repeat({cols},minmax(0,1fr));'
        f'gap:12px;align-items:start;margin:10px 0;max-width:1040px;">'
        f'{"".join(cells)}</div>'
    )


def render_line_chart_html(
    parsed_series: Sequence[Tuple[np.ndarray, np.ndarray, str, int, str]],
    *,
    title: str = "",
    x_label: str = "",
    y_label: str = "",
    vline: Optional[Tuple[float, str]] = None,
    hlines: Optional[Sequence[Tuple[float, str, str]]] = None,
    width: int = 860,
    height: int = 330,
    y_min: Optional[float] = None,
) -> str:
    """Render an interactive Antigravity-Dark HTML5 Canvas multi-series line chart."""
    uid = _uid("vkpl")
    palette = ["#8ab4f8", "#72f1b8", "#c099ff", "#fede5d", "#ff7edb", "#ff9e64"]
    series_data = []
    for idx, (xs, ys, col, lw, lbl) in enumerate(parsed_series):
        x_arr = np.asarray(xs, dtype=np.float64).ravel()
        y_arr = np.asarray(ys, dtype=np.float64).ravel()
        n = min(len(x_arr), len(y_arr))
        if n > 1200:
            step = max(1, n // 1200)
            x_arr, y_arr = x_arr[::step], y_arr[::step]
            n = len(x_arr)
        pts = [
            [round(float(x_arr[i]), 5), round(float(y_arr[i]), 5)]
            for i in range(n)
            if np.isfinite(x_arr[i]) and np.isfinite(y_arr[i])
        ]
        # Remap harsh SynthWave colors to readable Antigravity-Dark hues if desired, keep custom
        c_use = col if col else palette[idx % len(palette)]
        series_data.append({
            "label": lbl or f"Series {idx + 1}",
            "color": c_use,
            "lw": max(1.5, float(lw)),
            "pts": pts,
        })

    payload = {
        "series": series_data,
        "xLabel": x_label,
        "yLabel": y_label,
        "vline": [float(vline[0]), str(vline[1])] if vline is not None else None,
        "hlines": [[float(h[0]), str(h[1]), str(h[2])] for h in hlines] if hlines else [],
        "yMin": float(y_min) if y_min is not None else None,
        "w": int(min(max(width, 460), 900)),
        "h": int(min(max(height, 240), 460)),
    }
    data_json = json.dumps(payload)

    legend_html = ""
    if any(s["label"] for s in series_data):
        pills = []
        for idx, s in enumerate(series_data):
            pills.append(
                f'<button type="button" data-idx="{idx}" '
                f'style="display:inline-flex;align-items:center;gap:6px;background:#1c2128;'
                f'border:1px solid #30363d;border-radius:999px;padding:3px 10px;font-size:11.5px;'
                f'color:#e8eaed;cursor:pointer;font-family:inherit;">'
                f'<span style="width:9px;height:9px;border-radius:50%;background:{_html.escape(s["color"])};display:inline-block;"></span>'
                f'{_html.escape(s["label"])}</button>'
            )
        legend_html = (
            f'<div id="{uid}_leg" style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px;">'
            f'{"".join(pills)}</div>'
        )

    body = (
        f'{legend_html}'
        f'<div style="position:relative;background:#0f1115;border:1px solid #262b35;border-radius:8px;overflow:hidden;">'
        f'<canvas id="{uid}_cv" style="display:block;width:100%;height:auto;cursor:crosshair;"></canvas>'
        f'<div id="{uid}_tip" style="display:none;position:absolute;pointer-events:none;'
        f'background:rgba(20,23,28,0.96);border:1px solid #3c4454;border-radius:6px;'
        f'padding:6px 9px;font-size:11.5px;color:#e8eaed;box-shadow:0 4px 12px rgba(0,0,0,0.45);'
        f'white-space:nowrap;z-index:5;"></div>'
        f'</div>'
        f'<script>(function(){{'
        f'const D={data_json};'
        f'const cv=document.getElementById("{uid}_cv");'
        f'const tip=document.getElementById("{uid}_tip");'
        f'const leg=document.getElementById("{uid}_leg");'
        f'if(!cv)return;'
        f'const ctx=cv.getContext("2d");'
        f'const W=D.w,H=D.h,dpr=Math.min(window.devicePixelRatio||1,2);'
        f'cv.width=W*dpr;cv.height=H*dpr;cv.style.aspectRatio=W+"/"+H;'
        f'const hidden=new Set();'
        f'const pad={{l:58,r:20,t:20,b:38}};'
        f'const pw=W-pad.l-pad.r,ph=H-pad.t-pad.b;'
        f'let hoverX=null;'
        f'function fmt(v){{const a=Math.abs(v);if(a===0)return "0";if(a>=1e4||(a>0&&a<1e-2))return v.toExponential(1);return a>=100?v.toFixed(0):a>=10?v.toFixed(1):v.toFixed(2);}}'
        f'function bounds(){{'
        f'  let xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity;'
        f'  D.series.forEach((s,i)=>{{if(hidden.has(i))return;s.pts.forEach(p=>{{if(p[0]<xmin)xmin=p[0];if(p[0]>xmax)xmax=p[0];if(p[1]<ymin)ymin=p[1];if(p[1]>ymax)ymax=p[1];}});}});'
        f'  D.hlines.forEach(h=>{{if(h[0]<ymin)ymin=h[0];if(h[0]>ymax)ymax=h[0];}});'
        f'  if(!isFinite(xmin)){{xmin=0;xmax=1;ymin=0;ymax=1;}}'
        f'  if(D.yMin!==null)ymin=D.yMin;'
        f'  if(xmax-xmin<1e-9)xmax=xmin+1;'
        f'  if(ymax-ymin<1e-9)ymax=ymin+1;'
        f'  if(D.yMin===null)ymin-=(ymax-ymin)*0.04;'
        f'  ymax+=(ymax-ymin)*0.08;'
        f'  return {{xmin,xmax,ymin,ymax}};'
        f'}}'
        f'function draw(){{'
        f'  const b=bounds();'
        f'  const sx=x=>pad.l+(x-b.xmin)/(b.xmax-b.xmin)*pw;'
        f'  const sy=y=>pad.t+ph-(y-b.ymin)/(b.ymax-b.ymin)*ph;'
        f'  ctx.save();ctx.scale(dpr,dpr);'
        f'  ctx.fillStyle="#0f1115";ctx.fillRect(0,0,W,H);'
        f'  ctx.strokeStyle="#21262d";ctx.lineWidth=1;'
        f'  ctx.font="11px system-ui,sans-serif";ctx.fillStyle="#8b949e";'
        f'  for(let g=0;g<=4;g++){{'
        f'    const gy=pad.t+g*ph/4,val=b.ymax-g*(b.ymax-b.ymin)/4;'
        f'    ctx.beginPath();ctx.moveTo(pad.l,gy);ctx.lineTo(W-pad.r,gy);ctx.stroke();'
        f'    ctx.textAlign="right";ctx.fillText(fmt(val),pad.l-8,gy+4);'
        f'  }}'
        f'  for(let g=0;g<=5;g++){{'
        f'    const gx=pad.l+g*pw/5,val=b.xmin+g*(b.xmax-b.xmin)/5;'
        f'    ctx.beginPath();ctx.moveTo(gx,pad.t);ctx.lineTo(gx,H-pad.b);ctx.stroke();'
        f'    ctx.textAlign="center";ctx.fillText(fmt(val),gx,H-pad.b+15);'
        f'  }}'
        f'  if(D.xLabel){{ctx.fillStyle="#b0b8c4";ctx.textAlign="center";ctx.fillText(D.xLabel,pad.l+pw/2,H-6);}}'
        f'  if(D.yLabel){{ctx.save();ctx.translate(14,pad.t+ph/2);ctx.rotate(-Math.PI/2);ctx.fillStyle="#b0b8c4";ctx.textAlign="center";ctx.fillText(D.yLabel,0,0);ctx.restore();}}'
        f'  if(D.hlines){{'
        f'    D.hlines.forEach(h=>{{'
        f'      const hy=sy(h[0]);ctx.save();ctx.setLineDash([5,4]);ctx.strokeStyle=h[2]||"#fede5d";ctx.lineWidth=1.2;'
        f'      ctx.beginPath();ctx.moveTo(pad.l,hy);ctx.lineTo(W-pad.r,hy);ctx.stroke();ctx.restore();'
        f'      if(h[1]){{ctx.fillStyle=h[2]||"#fede5d";ctx.textAlign="right";ctx.fillText(h[1],W-pad.r-4,Math.max(pad.t+11,hy-4));}}'
        f'    }});'
        f'  }}'
        f'  if(D.vline){{'
        f'    const vx=sx(D.vline[0]);ctx.save();ctx.setLineDash([4,4]);ctx.strokeStyle="#ff7edb";ctx.lineWidth=1.6;'
        f'    ctx.beginPath();ctx.moveTo(vx,pad.t);ctx.lineTo(vx,H-pad.b);ctx.stroke();ctx.restore();'
        f'    if(D.vline[1]){{ctx.fillStyle="#ff7edb";ctx.textAlign="left";ctx.fillText(D.vline[1],vx+6,pad.t+14);}}'
        f'  }}'
        f'  D.series.forEach((s,i)=>{{'
        f'    if(hidden.has(i)||s.pts.length<2)return;'
        f'    ctx.beginPath();ctx.strokeStyle=s.color;ctx.lineWidth=s.lw;ctx.lineJoin="round";'
        f'    s.pts.forEach((p,j)=>{{const px=sx(p[0]),py=sy(p[1]);if(j===0)ctx.moveTo(px,py);else ctx.lineTo(px,py);}});'
        f'    ctx.stroke();'
        f'  }});'
        f'  if(hoverX!==null){{'
        f'    const xv=b.xmin+(hoverX-pad.l)/pw*(b.xmax-b.xmin);'
        f'    ctx.strokeStyle="rgba(138,180,248,0.45)";ctx.lineWidth=1;'
        f'    ctx.beginPath();ctx.moveTo(hoverX,pad.t);ctx.lineTo(hoverX,H-pad.b);ctx.stroke();'
        f'    const rows=[];'
        f'    D.series.forEach((s,i)=>{{'
        f'      if(hidden.has(i)||!s.pts.length)return;'
        f'      let best=s.pts[0],bd=Math.abs(best[0]-xv);'
        f'      for(let k=1;k<s.pts.length;k++){{const d=Math.abs(s.pts[k][0]-xv);if(d<bd){{bd=d;best=s.pts[k];}}}}'
        f'      const px=sx(best[0]),py=sy(best[1]);'
        f'      ctx.fillStyle=s.color;ctx.beginPath();ctx.arc(px,py,3.5,0,Math.PI*2);ctx.fill();'
        f'      rows.push("<div style=\\"display:flex;align-items:center;gap:6px;\\"><span style=\\"width:8px;height:8px;border-radius:50%;background:"+s.color+";display:inline-block;\\"></span><span>"+s.label+": <b>"+fmt(best[1])+"</b></span></div>");'
        f'    }});'
        f'    tip.innerHTML="<div style=\\"color:#8b949e;margin-bottom:3px;\\">x = "+fmt(xv)+"</div>"+rows.join("");'
        f'    tip.style.display="block";'
        f'    const rect=cv.getBoundingClientRect();'
        f'    const tx=(hoverX/W)*rect.width+12,ty=14;'
        f'    tip.style.left=(tx+tip.offsetWidth>rect.width-8?Math.max(8,tx-tip.offsetWidth-24):tx)+"px";'
        f'    tip.style.top=ty+"px";'
        f'  }}else{{tip.style.display="none";}}'
        f'  ctx.restore();'
        f'}}'
        f'cv.addEventListener("mousemove",e=>{{const r=cv.getBoundingClientRect();const x=(e.clientX-r.left)*(W/r.width);hoverX=(x>=pad.l&&x<=W-pad.r)?x:null;draw();}});'
        f'cv.addEventListener("mouseleave",()=>{{hoverX=null;draw();}});'
        f'if(leg){{leg.querySelectorAll("button").forEach(btn=>{{btn.addEventListener("click",()=>{{const i=+btn.dataset.idx;if(hidden.has(i)){{hidden.delete(i);btn.style.opacity="1";}}else{{hidden.add(i);btn.style.opacity="0.38";}}draw();}});}});}}'
        f'draw();'
        f'}})();</script>'
    )
    return _card_shell(uid, title, "Hover to inspect · Click legend to toggle", body, max_width=920)


def render_barh_chart_html(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str = "",
    positive_color: str = "#72f1b8",
    negative_color: str = "#ff7edb",
    width: int = 760,
    height: Optional[int] = None,
) -> str:
    """Render an interactive Antigravity-Dark HTML5 Canvas horizontal bar chart."""
    uid = _uid("vkpb")
    vals = [round(float(v), 5) for v in values]
    lbls = [str(l) for l in labels]
    h = int(height) if height is not None else max(180, 44 + len(lbls) * 28)
    payload = {
        "labels": lbls,
        "values": vals,
        "pos": positive_color,
        "neg": negative_color,
        "w": int(min(max(width, 460), 860)),
        "h": int(min(max(h, 170), 640)),
    }
    data_json = json.dumps(payload)

    body = (
        f'<div style="position:relative;background:#0f1115;border:1px solid #262b35;border-radius:8px;overflow:hidden;">'
        f'<canvas id="{uid}_cv" style="display:block;width:100%;height:auto;cursor:pointer;"></canvas>'
        f'<div id="{uid}_tip" style="display:none;position:absolute;pointer-events:none;'
        f'background:rgba(20,23,28,0.96);border:1px solid #3c4454;border-radius:6px;'
        f'padding:6px 10px;font-size:12px;color:#e8eaed;box-shadow:0 4px 12px rgba(0,0,0,0.45);'
        f'white-space:nowrap;z-index:5;"></div>'
        f'</div>'
        f'<script>(function(){{'
        f'const D={data_json};'
        f'const cv=document.getElementById("{uid}_cv");'
        f'const tip=document.getElementById("{uid}_tip");'
        f'if(!cv)return;'
        f'const ctx=cv.getContext("2d");'
        f'const W=D.w,H=D.h,dpr=Math.min(window.devicePixelRatio||1,2);'
        f'cv.width=W*dpr;cv.height=H*dpr;cv.style.aspectRatio=W+"/"+H;'
        f'const n=D.labels.length||1;'
        f'const hasNeg=D.values.some(v=>v<0);'
        f'const maxAbs=Math.max(1e-9,...D.values.map(v=>Math.abs(v)));'
        f'const labelW=Math.min(240,Math.max(90,Math.max(...D.labels.map(s=>s.length),6)*7+20));'
        f'const padT=16,padB=16,rowH=(H-padT-padB)/n;'
        f'const xZero=hasNeg?labelW+(W-labelW-70)/2:labelW;'
        f'const scale=hasNeg?(W-labelW-120)/(2*maxAbs):(W-labelW-78)/maxAbs;'
        f'let hoverIdx=-1;'
        f'function draw(){{'
        f'  ctx.save();ctx.scale(dpr,dpr);'
        f'  ctx.fillStyle="#0f1115";ctx.fillRect(0,0,W,H);'
        f'  ctx.strokeStyle="#30363d";ctx.lineWidth=1;'
        f'  ctx.beginPath();ctx.moveTo(xZero,padT);ctx.lineTo(xZero,H-padB);ctx.stroke();'
        f'  ctx.font="12px system-ui,sans-serif";'
        f'  D.labels.forEach((lbl,i)=>{{'
        f'    const y=padT+i*rowH,v=D.values[i],bh=Math.max(10,Math.min(18,rowH-8)),by=y+(rowH-bh)/2;'
        f'    if(i===hoverIdx){{ctx.fillStyle="rgba(138,180,248,0.08)";ctx.fillRect(4,y+1,W-8,rowH-2);}}'
        f'    ctx.fillStyle=i===hoverIdx?"#ffffff":"#c9d1d9";ctx.textAlign="right";'
        f'    const sLbl=lbl.length>28?lbl.slice(0,26)+"…":lbl;'
        f'    ctx.fillText(sLbl,labelW-10,by+bh-3);'
        f'    const bw=v*scale,x0=Math.min(xZero,xZero+bw),wBar=Math.max(2,Math.abs(bw));'
        f'    ctx.fillStyle=v>=0?D.pos:D.neg;'
        f'    ctx.globalAlpha=hoverIdx===-1||i===hoverIdx?0.92:0.45;'
        f'    ctx.fillRect(x0,by,wBar,bh);ctx.globalAlpha=1;'
        f'    ctx.fillStyle="#e8eaed";ctx.textAlign=v>=0?"left":"right";'
        f'    const tx=v>=0?x0+wBar+6:x0-6;'
        f'    ctx.fillText((hasNeg&&v>=0?"+":"")+v.toFixed(3),tx,by+bh-3);'
        f'  }});'
        f'  ctx.restore();'
        f'}}'
        f'cv.addEventListener("mousemove",e=>{{'
        f'  const r=cv.getBoundingClientRect();const y=(e.clientY-r.top)*(H/r.height);'
        f'  const idx=Math.floor((y-padT)/rowH);'
        f'  hoverIdx=(idx>=0&&idx<n)?idx:-1;draw();'
        f'  if(hoverIdx>=0){{'
        f'    tip.innerHTML="<b>"+D.labels[hoverIdx]+"</b>: "+(D.values[hoverIdx]>=0&&hasNeg?"+":"")+D.values[hoverIdx].toFixed(4);'
        f'    tip.style.display="block";'
        f'    tip.style.left=Math.min(r.width-tip.offsetWidth-10,Math.max(8,e.clientX-r.left+12))+"px";'
        f'    tip.style.top=Math.max(6,e.clientY-r.top-28)+"px";'
        f'  }}else{{tip.style.display="none";}}'
        f'}});'
        f'cv.addEventListener("mouseleave",()=>{{hoverIdx=-1;tip.style.display="none";draw();}});'
        f'draw();'
        f'}})();</script>'
    )
    return _card_shell(uid, title, "Hover bars for exact values", body, max_width=860, accent="#72f1b8")


def render_confusion_matrix_html(
    cm: np.ndarray,
    class_names: Sequence[str],
    *,
    title: str = "Confusion Matrix (rows = True, cols = Pred)",
) -> str:
    """Render an interactive Antigravity-Dark HTML5 Canvas confusion matrix with cell inspection."""
    uid = _uid("vkpc")
    k = len(class_names)
    cell = max(36, min(58, int(460 / max(k, 1))))
    pad_l = min(130, max(74, max((len(str(c)) for c in class_names), default=6) * 7 + 16))
    pad_t = 52
    w = pad_l + k * cell + 20
    h = pad_t + k * cell + 24
    total = int(cm.sum())
    acc = float(np.trace(cm) / max(total, 1)) * 100.0
    payload = {
        "cm": [[int(cm[r, c]) for c in range(k)] for r in range(k)],
        "names": [str(c) for c in class_names],
        "cell": cell,
        "padL": pad_l,
        "padT": pad_t,
        "w": w,
        "h": h,
    }
    data_json = json.dumps(payload)

    body = (
        f'<div style="position:relative;background:#0f1115;border:1px solid #262b35;border-radius:8px;overflow:hidden;display:inline-block;max-width:100%;">'
        f'<canvas id="{uid}_cv" style="display:block;max-width:100%;height:auto;cursor:pointer;"></canvas>'
        f'<div id="{uid}_tip" style="display:none;position:absolute;pointer-events:none;'
        f'background:rgba(20,23,28,0.96);border:1px solid #3c4454;border-radius:6px;'
        f'padding:6px 10px;font-size:11.5px;color:#e8eaed;box-shadow:0 4px 12px rgba(0,0,0,0.45);'
        f'white-space:nowrap;z-index:5;"></div>'
        f'</div>'
        f'<script>(function(){{'
        f'const D={data_json};'
        f'const cv=document.getElementById("{uid}_cv");'
        f'const tip=document.getElementById("{uid}_tip");'
        f'if(!cv)return;'
        f'const ctx=cv.getContext("2d");'
        f'const W=D.w,H=D.h,dpr=Math.min(window.devicePixelRatio||1,2);'
        f'cv.width=W*dpr;cv.height=H*dpr;cv.style.width=W+"px";'
        f'const k=D.names.length;'
        f'const rowSums=D.cm.map(r=>r.reduce((a,b)=>a+b,0)||1);'
        f'let hr=-1,hc=-1;'
        f'function heat(t,diag){{'
        f'  if(diag){{const r=Math.round(20+t*94),g=Math.round(35+t*206),b=Math.round(45+t*139);return "rgb("+r+","+g+","+b+")";}}'
        f'  const r=Math.round(24+t*220),g=Math.round(26+t*78),b=Math.round(36+t*140);return "rgb("+r+","+g+","+b+")";'
        f'}}'
        f'function draw(){{'
        f'  ctx.save();ctx.scale(dpr,dpr);'
        f'  ctx.fillStyle="#0f1115";ctx.fillRect(0,0,W,H);'
        f'  ctx.font="11px system-ui,sans-serif";'
        f'  for(let i=0;i<k;i++){{'
        f'    ctx.fillStyle="#8ab4f8";ctx.textAlign="center";'
        f'    const sCol=D.names[i].length>7?D.names[i].slice(0,6)+"…":D.names[i];'
        f'    ctx.fillText(sCol,D.padL+i*D.cell+D.cell/2,D.padT-10);'
        f'    ctx.fillStyle="#c9d1d9";ctx.textAlign="right";'
        f'    const sRow=D.names[i].length>14?D.names[i].slice(0,13)+"…":D.names[i];'
        f'    ctx.fillText(sRow,D.padL-10,D.padT+i*D.cell+D.cell/2+4);'
        f'  }}'
        f'  for(let r=0;r<k;r++){{'
        f'    for(let c=0;c<k;c++){{'
        f'      const v=D.cm[r][c],t=Math.min(1,v/rowSums[r]);'
        f'      const x=D.padL+c*D.cell,y=D.padT+r*D.cell;'
        f'      ctx.fillStyle=heat(t,r===c);ctx.fillRect(x+1,y+1,D.cell-2,D.cell-2);'
        f'      if(r===hr&&c===hc){{ctx.strokeStyle="#ffffff";ctx.lineWidth=2;ctx.strokeRect(x+2,y+2,D.cell-4,D.cell-4);}}'
        f'      ctx.fillStyle=t>0.55?"#0f1115":"#e8eaed";ctx.textAlign="center";ctx.font="bold 11.5px system-ui,sans-serif";'
        f'      ctx.fillText(String(v),x+D.cell/2,y+D.cell/2+4);'
        f'    }}'
        f'  }}'
        f'  ctx.restore();'
        f'}}'
        f'cv.addEventListener("mousemove",e=>{{'
        f'  const rect=cv.getBoundingClientRect();'
        f'  const x=(e.clientX-rect.left)*(W/rect.width),y=(e.clientY-rect.top)*(H/rect.height);'
        f'  const c=Math.floor((x-D.padL)/D.cell),r=Math.floor((y-D.padT)/D.cell);'
        f'  if(r>=0&&r<k&&c>=0&&c<k){{'
        f'    hr=r;hc=c;draw();'
        f'    const v=D.cm[r][c],pct=(100*v/rowSums[r]).toFixed(1);'
        f'    tip.innerHTML="True <b>"+D.names[r]+"</b> → Pred <b>"+D.names[c]+"</b><br>Count: <b>"+v+"</b> ("+pct+"% of row)";'
        f'    tip.style.display="block";'
        f'    tip.style.left=Math.min(rect.width-tip.offsetWidth-6,Math.max(6,e.clientX-rect.left+12))+"px";'
        f'    tip.style.top=Math.max(6,e.clientY-rect.top-42)+"px";'
        f'  }}else{{hr=-1;hc=-1;tip.style.display="none";draw();}}'
        f'}});'
        f'cv.addEventListener("mouseleave",()=>{{hr=-1;hc=-1;tip.style.display="none";draw();}});'
        f'draw();'
        f'}})();</script>'
    )
    return _card_shell(
        uid,
        title,
        f"Accuracy {acc:.1f}% ({total:,} samples) · Hover cells",
        body,
        max_width=max(420, w + 40),
        accent="#c099ff",
    )


def render_pred_vs_actual_html(
    raster_img: Image.Image,
    *,
    lo: float,
    hi: float,
    title: str = "Predicted vs. Actual",
    n_points: int = 0,
) -> str:
    """Wrap the Vulkan GPU datashaded Pred-vs-Actual plot with an interactive coordinate/residual readout."""
    uid = _uid("vkpa")
    b64 = _pil_to_b64(raster_img)
    w, h = raster_img.size
    payload = {"lo": float(lo), "hi": float(hi), "w": w, "h": h}
    data_json = json.dumps(payload)

    body = (
        f'<div style="position:relative;background:#0f1115;border:1px solid #262b35;border-radius:8px;overflow:hidden;">'
        f'<img id="{uid}_img" src="data:image/png;base64,{b64}" class="vkp-raster" '
        f'style="display:block;width:100%;height:auto;cursor:crosshair;" />'
        f'<div id="{uid}_tip" style="display:none;position:absolute;pointer-events:none;'
        f'background:rgba(20,23,28,0.95);border:1px solid #3c4454;border-radius:6px;'
        f'padding:5px 9px;font-size:11px;color:#e8eaed;white-space:nowrap;z-index:5;"></div>'
        f'</div>'
        f'<div style="display:flex;justify-content:space-between;font-size:11px;color:#8b949e;margin-top:5px;">'
        f'<span>X: Actual ({lo:,.1f} – {hi:,.1f})</span>'
        f'<span>Y: Predicted · dashed = perfect y=x</span>'
        f'</div>'
        f'<script>(function(){{'
        f'const D={data_json};'
        f'const im=document.getElementById("{uid}_img");'
        f'const tip=document.getElementById("{uid}_tip");'
        f'if(!im)return;'
        f'function fmt(v){{return Math.abs(v)>=1000?v.toLocaleString(undefined,{{maximumFractionDigits:0}}):v.toFixed(2);}}'
        f'im.addEventListener("mousemove",e=>{{'
        f'  const r=im.getBoundingClientRect();'
        f'  const fx=Math.max(0,Math.min(1,(e.clientX-r.left)/r.width));'
        f'  const fy=Math.max(0,Math.min(1,1-(e.clientY-r.top)/r.height));'
        f'  const act=D.lo+fx*(D.hi-D.lo),pred=D.lo+fy*(D.hi-D.lo),err=pred-act;'
        f'  tip.innerHTML="Actual: <b>"+fmt(act)+"</b> · Pred: <b>"+fmt(pred)+"</b><br>Error: <span style=\\"color:"+(Math.abs(err)<(D.hi-D.lo)*0.08?"#72f1b8":"#ff7edb")+"\\">"+(err>=0?"+":"")+fmt(err)+"</span>";'
        f'  tip.style.display="block";'
        f'  tip.style.left=Math.min(r.width-tip.offsetWidth-8,Math.max(6,e.clientX-r.left+12))+"px";'
        f'  tip.style.top=Math.max(6,e.clientY-r.top-40)+"px";'
        f'}});'
        f'im.addEventListener("mouseleave",()=>{{tip.style.display="none";}});'
        f'}})();</script>'
    )
    sub = f"{n_points:,} pts · GPU Datashader" if n_points else "GPU Datashader"
    return _card_shell(uid, title, sub, body, max_width=520, accent="#fede5d")
