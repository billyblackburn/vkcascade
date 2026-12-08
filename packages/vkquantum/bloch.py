"""vkquantum.bloch: GPU Bloch vector calculation, Vulkan 3D rendering (vkshader), & interactive widget."""

from __future__ import annotations

import math
import uuid
from typing import Optional, Tuple, Union

import numpy as _np
from PIL import Image, ImageDraw

import vknumbers as vnp
import vkshader as vks

from .circuit import QuantumCircuit
from .state import StateVector

__all__ = [
    "BlochWidget",
    "bloch_vector",
    "render_bloch_3d",
    "interact_bloch",
]


def _as_statevector(state: Optional[Union[StateVector, QuantumCircuit]]) -> StateVector:
    if state is None:
        return StateVector(1)
    if isinstance(state, QuantumCircuit):
        return state.run()
    if isinstance(state, StateVector):
        return state
    raise TypeError(f"Expected StateVector, QuantumCircuit, or None; got {type(state).__name__}")


def bloch_vector(
    state: Optional[Union[StateVector, QuantumCircuit]] = None,
    qubit: int = 0,
) -> Tuple[float, float, float]:
    """Compute exact 3D Bloch coordinates ``(<X>, <Y>, <Z>)`` in ``[-1, +1]`` on Vulkan GPU.

    - Pure single-qubit states lie on the unit sphere (``||b|| = 1``):
      ``|0> -> (0, 0, +1)``, ``|1> -> (0, 0, -1)``, ``|+> -> (+1, 0, 0)``.
    - Maximally entangled multi-qubit states (e.g., Bell ``|Phi+>`` or GHZ) have
      zero single-qubit purity and collapse to the center ``(0, 0, 0)``!
    """
    sv = _as_statevector(state)
    q = int(qubit)
    if not 0 <= q < sv.n_qubits:
        raise IndexError(f"qubit {q} out of range for {sv.n_qubits}-qubit state")
    pre = "I" * q
    post = "I" * (sv.n_qubits - 1 - q)
    bx = float(sv.expectation_pauli(pre + "X" + post))
    by = float(sv.expectation_pauli(pre + "Y" + post))
    bz = float(sv.expectation_pauli(pre + "Z" + post))
    return (bx, by, bz)


def render_bloch_3d(
    state: Optional[Union[StateVector, QuantumCircuit]] = None,
    *,
    qubit: int = 0,
    width: int = 640,
    height: int = 440,
    yaw: float = 0.62,
    pitch: float = 0.36,
    bloom: bool = True,
    title: Optional[str] = None,
) -> vks.ShadedImage:
    """Render a 3D Bloch sphere on the Vulkan GPU via ``vkshader.render_3d`` + HDR Bloom."""
    bx, by, bz = bloch_vector(state, qubit=qubit)
    R = 10.0

    xs_list, ys_list, zs_list, cat_list = [], [], [], []

    def _add_polyline(px, py, pz, cat_id: int) -> None:
        xs_list.extend(px); xs_list.append(_np.nan)
        ys_list.extend(py); ys_list.append(_np.nan)
        zs_list.extend(pz); zs_list.append(_np.nan)
        cat_list.extend([cat_id] * (len(px) + 1))

    # 1. Wireframe sphere: Equator + 2 orthogonal meridians + 2 latitude rings (cat=0: muted slate-blue)
    ang = _np.linspace(0.0, 2.0 * math.pi, 181, dtype=_np.float32)
    ca, sa = _np.cos(ang), _np.sin(ang)
    zeros = _np.zeros_like(ang)
    _add_polyline((R * ca).tolist(), (R * sa).tolist(), zeros.tolist(), 0)
    _add_polyline((R * ca).tolist(), zeros.tolist(), (R * sa).tolist(), 0)
    _add_polyline(zeros.tolist(), (R * ca).tolist(), (R * sa).tolist(), 0)
    for lat in (-0.5 * R, 0.5 * R):
        rl = math.sqrt(max(R * R - lat * lat, 0.0))
        _add_polyline((rl * ca).tolist(), (rl * sa).tolist(), _np.full_like(ang, lat).tolist(), 0)

    # 2. X, Y, Z axes through origin (cat=1: Antigravity blue)
    ax = _np.linspace(-10.6, 10.6, 85, dtype=_np.float32)
    z_ax = _np.zeros_like(ax)
    _add_polyline(ax.tolist(), z_ax.tolist(), z_ax.tolist(), 1)
    _add_polyline(z_ax.tolist(), ax.tolist(), z_ax.tolist(), 1)
    _add_polyline(z_ax.tolist(), z_ax.tolist(), ax.tolist(), 1)

    # 3. Pole rings around North |0> and South |1> (cat=2: Antigravity mint)
    rp = 0.55
    _add_polyline((rp * ca).tolist(), (rp * sa).tolist(), _np.full_like(ang, R).tolist(), 2)
    _add_polyline((rp * ca).tolist(), (rp * sa).tolist(), _np.full_like(ang, -R).tolist(), 2)

    # 4. Glowing Bloch state vector arrow from (0,0,0) -> (R*bx, R*by, R*bz) (cat=3: warm gold)
    tx, ty, tz = R * bx, R * by, R * bz
    norm_b = math.sqrt(bx * bx + by * by + bz * bz)
    t_seg = _np.linspace(0.0, 1.0, 96, dtype=_np.float32)
    if norm_b >= 0.04:
        # Multi-strand bundle so HDR bloom gives the state vector a crisp, bright glow
        offsets = [(0.0, 0.0, 0.0), (0.12, 0.0, 0.0), (-0.12, 0.0, 0.0), (0.0, 0.12, 0.0), (0.0, 0.0, 0.12)]
        for ox, oy, oz in offsets:
            _add_polyline((tx * t_seg + ox).tolist(), (ty * t_seg + oy).tolist(), (tz * t_seg + oz).tolist(), 3)
        # Small glowing orb at arrow tip
        rt = 0.45
        _add_polyline((tx + rt * ca).tolist(), (ty + rt * sa).tolist(), _np.full_like(ang, tz).tolist(), 3)
        _add_polyline((tx + rt * ca).tolist(), _np.full_like(ang, ty).tolist(), (tz + rt * sa).tolist(), 3)
    else:
        # Maximally mixed / entangled center orb at (0, 0, 0)
        rc = 0.75
        _add_polyline((rc * ca).tolist(), (rc * sa).tolist(), zeros.tolist(), 3)
        _add_polyline((rc * ca).tolist(), zeros.tolist(), (rc * sa).tolist(), 3)

    src = {
        "x": vnp.array(_np.asarray(xs_list, dtype=_np.float32)),
        "y": vnp.array(_np.asarray(ys_list, dtype=_np.float32)),
        "z": vnp.array(_np.asarray(zs_list, dtype=_np.float32)),
        "cat": vnp.array(_np.asarray(cat_list, dtype=_np.int32)),
    }
    shaded = vks.render_3d(
        src, "x", "y", "z",
        width=width, height=height,
        x_range=(-11.5, 11.5), y_range=(-11.5, 11.5), z_range=(-11.5, 11.5),
        kind="lines",
        color_by="cat",
        color_key=["#334d7a", "#38bdf8", "#34d399", "#fbbf24"],
        basemap=None,
        yaw=yaw,
        pitch=pitch,
        dist=2.65,
        z_scale=1.0,
    )
    if bloom:
        shaded = vks.hdr_bloom(shaded, intensity=1.15, exposure=1.45)

    # Overlay crisp Vulkan Vivid HUD readout
    pil = Image.fromarray(shaded.rgba.copy(), mode="RGBA")
    draw = ImageDraw.Draw(pil)
    p1 = 0.5 * (1.0 - bz) * 100.0
    p0 = 100.0 - p1
    hdr = title or f"Vulkan 3D Bloch Sphere (qubit q{qubit})"
    draw.text((14, 10), hdr, fill=(237, 242, 255, 255))
    draw.text(
        (14, 28),
        f"Bloch (<X>,<Y>,<Z>) = ({bx:+.2f}, {by:+.2f}, {bz:+.2f})  |  ||b|| = {norm_b:.2f}",
        fill=(56, 189, 248, 255),
    )
    draw.text(
        (14, height - 24),
        f"North |0> No: {p0:5.1f}%   |   South |1> Yes: {p1:5.1f}%",
        fill=(52, 211, 153, 255),
    )
    return vks.ShadedImage(rgba=_np.asarray(pil, dtype=_np.uint8), x_range=shaded.x_range, y_range=shaded.y_range)


class BlochWidget:
    """Self-contained interactive 3D HTML5 Canvas Bloch Sphere (works in JupyterLab & static HTML export)."""

    def __init__(self, ar: float, ai: float, br: float, bi: float, width: int, height: int, title: str) -> None:
        self.ar = float(ar)
        self.ai = float(ai)
        self.br = float(br)
        self.bi = float(bi)
        self.width = int(width)
        self.height = int(height)
        self.title = str(title)

    def _repr_html_(self) -> str:
        uid = "vkb_" + uuid.uuid4().hex[:8]
        return f"""
<div id="{uid}" style="background:linear-gradient(180deg,rgba(192,132,252,0.09) 0%,rgba(20,28,51,0) 68px),#141c33;border:1px solid rgba(148,177,255,0.22);border-top:2px solid #c084fc;border-radius:12px;padding:16px 18px;max-width:{self.width + 36}px;font-family:'DM Sans',-apple-system,sans-serif;color:#edf2ff;user-select:none;box-shadow:0 8px 24px rgba(4,8,20,0.38);">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
    <span style="font-family:'Plus Jakarta Sans','DM Sans',-apple-system,sans-serif;font-weight:700;font-size:15.5px;letter-spacing:-0.01em;color:#ffffff;">{self.title}</span>
    <span style="font-size:12px;color:#9eb0d1;">Drag sphere to orbit 3D &middot; Tap gates or slide angles</span>
  </div>
  <canvas id="{uid}_cvs" width="{self.width}" height="{self.height}" style="width:100%;max-width:{self.width}px;height:auto;background:#0d1326;border:1px solid rgba(148,177,255,0.18);border-radius:10px;cursor:grab;touch-action:none;display:block;"></canvas>
  <div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:11px;align-items:center;">
    <span style="font-size:12.5px;color:#9eb0d1;font-weight:600;margin-right:4px;">Gates:</span>
    <button type="button" data-g="reset" style="background:#1a2442;color:#edf2ff;border:1px solid rgba(148,177,255,0.24);border-radius:8px;padding:5px 11px;font-size:12.5px;font-weight:600;font-family:inherit;cursor:pointer;">Reset |0&rangle;</button>
    <button type="button" data-g="X" style="background:#1a2442;color:#38bdf8;border:1px solid rgba(56,189,248,0.34);border-radius:8px;padding:5px 11px;font-size:12.5px;font-weight:700;font-family:inherit;cursor:pointer;">X (NOT)</button>
    <button type="button" data-g="H" style="background:#1a2442;color:#34d399;border:1px solid rgba(52,211,153,0.34);border-radius:8px;padding:5px 11px;font-size:12.5px;font-weight:700;font-family:inherit;cursor:pointer;">H (50/50)</button>
    <button type="button" data-g="Z" style="background:#1a2442;color:#c084fc;border:1px solid rgba(192,132,252,0.34);border-radius:8px;padding:5px 11px;font-size:12.5px;font-weight:700;font-family:inherit;cursor:pointer;">Z (Phase)</button>
    <button type="button" data-g="Y" style="background:#1a2442;color:#fb923c;border:1px solid rgba(251,146,60,0.34);border-radius:8px;padding:5px 11px;font-size:12.5px;font-weight:700;font-family:inherit;cursor:pointer;">Y</button>
    <button type="button" data-g="S" style="background:#1a2442;color:#fbbf24;border:1px solid rgba(251,191,36,0.34);border-radius:8px;padding:5px 11px;font-size:12.5px;font-weight:700;font-family:inherit;cursor:pointer;">S (+90&deg;)</button>
    <button type="button" data-g="T" style="background:#1a2442;color:#fbbf24;border:1px solid rgba(251,191,36,0.34);border-radius:8px;padding:5px 11px;font-size:12.5px;font-weight:700;font-family:inherit;cursor:pointer;">T (+45&deg;)</button>
  </div>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;margin-top:11px;">
    <label style="font-size:12.5px;color:#c6d4f0;display:flex;flex-direction:column;gap:4px;">
      <span>Tilt <code>RY(&theta;)</code>: <strong id="{uid}_th_lbl" style="color:#38bdf8;">0&deg;</strong></span>
      <input id="{uid}_th" type="range" min="0" max="180" step="1" value="0" style="accent-color:#38bdf8;cursor:pointer;">
    </label>
    <label style="font-size:12.5px;color:#c6d4f0;display:flex;flex-direction:column;gap:4px;">
      <span>Phase <code>RZ(&phi;)</code>: <strong id="{uid}_ph_lbl" style="color:#c084fc;">0&deg;</strong></span>
      <input id="{uid}_ph" type="range" min="0" max="360" step="1" value="0" style="accent-color:#c084fc;cursor:pointer;">
    </label>
  </div>
  <div style="margin-top:11px;background:#0d1326;border:1px solid rgba(148,177,255,0.18);border-radius:9px;padding:9px 13px;">
    <div style="display:flex;justify-content:space-between;font-size:13px;font-weight:600;margin-bottom:6px;flex-wrap:wrap;gap:6px;">
      <span style="color:#38bdf8;">|0&rangle; No: <span id="{uid}_p0">100.0%</span></span>
      <span style="color:#fbbf24;font-family:'JetBrains Mono',monospace;font-size:12px;" id="{uid}_xyz">Bloch (0.00, 0.00, +1.00)</span>
      <span style="color:#34d399;">|1&rangle; Yes: <span id="{uid}_p1">0.0%</span></span>
    </div>
    <div style="height:8px;background:#1a2442;border-radius:999px;overflow:hidden;display:flex;">
      <div id="{uid}_bar0" style="width:100%;background:#38bdf8;transition:width 0.08s;"></div>
      <div id="{uid}_bar1" style="width:0%;background:#34d399;transition:width 0.08s;"></div>
    </div>
  </div>
  <div style="margin-top:8px;font-size:11.5px;color:#9eb0d1;line-height:1.45;">
    <strong style="color:#c6d4f0;">Browser JS playground:</strong> Simulates exact 1-qubit gate math locally in JavaScript so you can orbit and click gates live on static pages (separate from the multi-qubit Vulkan GPU <code>vkquantum</code> cells above).
  </div>
</div>
<script>
(function() {{
  const root = document.getElementById("{uid}");
  if (!root) return;
  const cvs = document.getElementById("{uid}_cvs");
  const ctx = cvs.getContext("2d");
  const thIn = document.getElementById("{uid}_th");
  const phIn = document.getElementById("{uid}_ph");
  const thLbl = document.getElementById("{uid}_th_lbl");
  const phLbl = document.getElementById("{uid}_ph_lbl");
  const p0El = document.getElementById("{uid}_p0");
  const p1El = document.getElementById("{uid}_p1");
  const xyzEl = document.getElementById("{uid}_xyz");
  const bar0 = document.getElementById("{uid}_bar0");
  const bar1 = document.getElementById("{uid}_bar1");

  let ar = {self.ar:.8f}, ai = {self.ai:.8f}, br = {self.br:.8f}, bi = {self.bi:.8f};
  let yaw = 0.62, pitch = 0.34, dragging = false, lx = 0, ly = 0;
  const S2 = Math.SQRT1_2;

  function norm() {{
    const n = Math.hypot(ar, ai, br, bi) || 1;
    ar /= n; ai /= n; br /= n; bi /= n;
  }}
  function cmul(xr, xi, yr, yi) {{ return [xr*yr - xi*yi, xr*yi + xi*yr]; }}
  function applyU(u00r,u00i, u01r,u01i, u10r,u10i, u11r,u11i) {{
    const a0 = cmul(u00r,u00i, ar,ai), a1 = cmul(u01r,u01i, br,bi);
    const b0 = cmul(u10r,u10i, ar,ai), b1 = cmul(u11r,u11i, br,bi);
    ar = a0[0]+a1[0]; ai = a0[1]+a1[1];
    br = b0[0]+b1[0]; bi = b0[1]+b1[1];
    norm(); syncSliders(); draw();
  }}
  function bloch() {{
    const bx = 2*(ar*br + ai*bi);
    const by = 2*(ar*bi - ai*br);
    const bz = (ar*ar + ai*ai) - (br*br + bi*bi);
    return [bx, by, bz];
  }}
  function syncSliders() {{
    const [bx, by, bz] = bloch();
    const th = Math.acos(Math.max(-1, Math.min(1, bz)));
    let ph = Math.atan2(by, bx);
    if (ph < 0) ph += 2*Math.PI;
    thIn.value = Math.round(th * 180 / Math.PI);
    phIn.value = Math.round(ph * 180 / Math.PI);
    thLbl.textContent = thIn.value + "°";
    phLbl.textContent = phIn.value + "°";
  }}
  function fromSliders() {{
    const th = parseFloat(thIn.value) * Math.PI / 180;
    const ph = parseFloat(phIn.value) * Math.PI / 180;
    thLbl.textContent = thIn.value + "°";
    phLbl.textContent = phIn.value + "°";
    ar = Math.cos(th/2); ai = 0;
    br = Math.sin(th/2) * Math.cos(ph);
    bi = Math.sin(th/2) * Math.sin(ph);
    draw();
  }}
  thIn.addEventListener("input", fromSliders);
  phIn.addEventListener("input", fromSliders);

  root.querySelectorAll("button[data-g]").forEach(btn => {{
    btn.addEventListener("click", () => {{
      const g = btn.getAttribute("data-g");
      if (g === "reset") {{ ar=1; ai=0; br=0; bi=0; syncSliders(); draw(); }}
      else if (g === "X") applyU(0,0, 1,0, 1,0, 0,0);
      else if (g === "Y") applyU(0,0, 0,-1, 0,1, 0,0);
      else if (g === "Z") applyU(1,0, 0,0, 0,0, -1,0);
      else if (g === "H") applyU(S2,0, S2,0, S2,0, -S2,0);
      else if (g === "S") applyU(1,0, 0,0, 0,0, 0,1);
      else if (g === "T") applyU(1,0, 0,0, 0,0, S2,S2);
    }});
  }});

  function proj(x, y, z) {{
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x1 = x * cy - y * sy;
    const y1 = x * sy + y * cy;
    const z2 = z * cp - y1 * sp;
    const depth = y1 * cp + z * sp + 3.2;
    const scale = Math.min(cvs.width, cvs.height) * 1.18 / depth;
    return [cvs.width * 0.5 + x1 * scale, cvs.height * 0.52 - z2 * scale, depth];
  }}

  function drawRing(fn, steps, stroke, dash) {{
    ctx.save();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.25;
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i <= steps; ++i) {{
      const a = (i / steps) * Math.PI * 2;
      const [x, y, z] = fn(a);
      const [sx, sy] = proj(x, y, z);
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    }}
    ctx.stroke();
    ctx.restore();
  }}

  function draw() {{
    ctx.clearRect(0, 0, cvs.width, cvs.height);
    const [bx, by, bz] = bloch();
    const p0 = Math.max(0, Math.min(100, (ar*ar + ai*ai) * 100));
    const p1 = 100 - p0;
    p0El.textContent = p0.toFixed(1) + "%";
    p1El.textContent = p1.toFixed(1) + "%";
    bar0.style.width = p0.toFixed(1) + "%";
    bar1.style.width = p1.toFixed(1) + "%";
    const fmt = v => (v >= 0 ? "+" : "") + v.toFixed(2);
    xyzEl.textContent = `Bloch (${{fmt(bx)}}, ${{fmt(by)}}, ${{fmt(bz)}})`;

    // Wireframe sphere
    drawRing(a => [Math.cos(a), Math.sin(a), 0], 96, "rgba(56,189,248,0.46)");
    drawRing(a => [Math.cos(a), 0, Math.sin(a)], 96, "rgba(148,177,255,0.28)");
    drawRing(a => [0, Math.cos(a), Math.sin(a)], 96, "rgba(148,177,255,0.28)");

    // Axes X, Y, Z
    const axes = [
      [[-1.15,0,0],[1.15,0,0],"|+⟩ (+X)","rgba(56,189,248,0.62)"],
      [[0,-1.15,0],[0,1.15,0],"|+i⟩ (+Y)","rgba(192,132,252,0.52)"],
      [[0,0,-1.18],[0,0,1.18],null,"rgba(52,211,153,0.62)"]
    ];
    ctx.font = "600 12.5px 'DM Sans', -apple-system, sans-serif";
    axes.forEach(([pA, pB, lbl, col]) => {{
      const [x0, y0] = proj(pA[0], pA[1], pA[2]);
      const [x1, y1] = proj(pB[0], pB[1], pB[2]);
      ctx.save();
      ctx.strokeStyle = col; ctx.lineWidth = 1.2; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      ctx.restore();
      if (lbl) {{ ctx.fillStyle = "#9eb0d1"; ctx.fillText(lbl, x1 + 5, y1 + 4); }}
    }});

    const [nx, ny] = proj(0, 0, 1.22);
    const [sx, sy] = proj(0, 0, -1.24);
    ctx.fillStyle = "#38bdf8"; ctx.fillText("|0⟩ North (No)", nx - 38, ny - 4);
    ctx.fillStyle = "#34d399"; ctx.fillText("|1⟩ South (Yes)", sx - 42, sy + 12);

    // Equator shadow drop-line
    const [ox, oy] = proj(0, 0, 0);
    const [ex, ey] = proj(bx, by, 0);
    const [vx, vy] = proj(bx, by, bz);
    ctx.save();
    ctx.strokeStyle = "rgba(251,191,36,0.38)"; ctx.setLineDash([3, 3]); ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ex, ey); ctx.lineTo(vx, vy); ctx.stroke();
    ctx.restore();

    // Glowing Bloch state vector arrow
    ctx.save();
    ctx.shadowColor = "#fbbf24"; ctx.shadowBlur = 14;
    ctx.strokeStyle = "#fbbf24"; ctx.lineWidth = 3.2;
    ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(vx, vy); ctx.stroke();
    ctx.fillStyle = "#fbbf24";
    ctx.beginPath(); ctx.arc(vx, vy, 5.5, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
  }}

  function pt(e) {{
    const r = cvs.getBoundingClientRect();
    const t = e.touches ? e.touches[0] : e;
    return [t.clientX - r.left, t.clientY - r.top];
  }}
  cvs.addEventListener("mousedown", e => {{ dragging = true; [lx, ly] = pt(e); cvs.style.cursor = "grabbing"; }});
  window.addEventListener("mouseup", () => {{ dragging = false; cvs.style.cursor = "grab"; }});
  window.addEventListener("mousemove", e => {{
    if (!dragging) return;
    const [x, y] = pt(e);
    yaw += (x - lx) * 0.012;
    pitch = Math.max(-1.35, Math.min(1.35, pitch + (y - ly) * 0.012));
    lx = x; ly = y; draw();
  }});
  cvs.addEventListener("touchstart", e => {{ dragging = true; [lx, ly] = pt(e); }}, {{passive: true}});
  cvs.addEventListener("touchend", () => {{ dragging = false; }}, {{passive: true}});
  cvs.addEventListener("touchmove", e => {{
    if (!dragging) return;
    e.preventDefault();
    const [x, y] = pt(e);
    yaw += (x - lx) * 0.014;
    pitch = Math.max(-1.35, Math.min(1.35, pitch + (y - ly) * 0.014));
    lx = x; ly = y; draw();
  }}, {{passive: false}});

  norm(); syncSliders(); draw();
}})();
</script>
"""


def interact_bloch(
    state: Optional[Union[StateVector, QuantumCircuit]] = None,
    *,
    qubit: int = 0,
    width: int = 600,
    height: int = 340,
    title: str = "Interactive 3D Bloch Sphere",
) -> BlochWidget:
    """Create an interactive 3D Bloch Sphere widget initialized from ``state``."""
    sv = _as_statevector(state)
    if sv.n_qubits == 1:
        ri = sv.data.to_numpy()
        ar, ai = float(ri[0, 0]), float(ri[0, 1])
        br, bi = float(ri[1, 0]), float(ri[1, 1])
    else:
        bx, by, bz = bloch_vector(sv, qubit=qubit)
        r = math.sqrt(bx * bx + by * by + bz * bz)
        if r < 1e-6:
            ar, ai, br, bi = 1.0, 0.0, 0.0, 0.0
        else:
            th = math.acos(max(-1.0, min(1.0, bz / r)))
            ph = math.atan2(by, bx)
            ar, ai = math.cos(0.5 * th), 0.0
            br, bi = math.sin(0.5 * th) * math.cos(ph), math.sin(0.5 * th) * math.sin(ph)
    return BlochWidget(ar, ai, br, bi, width=width, height=height, title=title)
