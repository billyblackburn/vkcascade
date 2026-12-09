"""vkdashboards.domain_playgrounds: Interactive Vulkan Vivid HTML5 Canvas playgrounds for domain tracks."""

from __future__ import annotations

import html as _html
import uuid


def _uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class _BasePlayground:
    def __init__(self, width: int, height: int, title: str):
        self.width = int(width)
        self.height = int(height)
        self.title = str(title)

    def to_html(self) -> str:
        raise NotImplementedError

    def _repr_html_(self) -> str:
        return self.to_html()


# ---------------------------------------------------------------------------
# 1. Tabular: Interactive Polynomial Regression & Regularization Playground
# ---------------------------------------------------------------------------
class RegressionPlayground(_BasePlayground):
    """Click to add data points, adjust polynomial degree (1-7) & L2 Ridge penalty."""

    def __init__(
        self,
        degree: int = 3,
        ridge: float = 0.01,
        width: int = 640,
        height: int = 320,
        title: str = "Interactive Regression & Overfitting Playground",
    ):
        super().__init__(width, height, title)
        self.degree = max(1, min(7, int(degree)))
        self.ridge = float(ridge)

    def to_html(self) -> str:
        uid = _uid("reg")
        t_esc = _html.escape(self.title)
        return f"""
<div id="{uid}_card" style="background:#141c33;border:1px solid rgba(148,177,255,0.22);border-top:2px solid #34d399;border-radius:10px;padding:14px 16px;margin:12px 0;max-width:740px;font-family:'DM Sans',-apple-system,sans-serif;color:#edf2ff;box-sizing:border-box;">
  <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
    <div style="font-size:14.5px;font-weight:700;color:#edf2ff;">{t_esc}</div>
    <div style="font-size:11.5px;color:#9eb0d1;">Click plot to add points · Watch bias vs. variance</div>
  </div>
  <div style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:10px;font-size:12px;color:#c6d4f0;">
    <label style="display:flex;align-items:center;gap:6px;">Degree <b id="{uid}_dv" style="color:#38bdf8;">{self.degree}</b>
      <input id="{uid}_deg" type="range" min="1" max="7" step="1" value="{self.degree}" style="width:90px;accent-color:#38bdf8;" />
    </label>
    <label style="display:flex;align-items:center;gap:6px;">Ridge λ <b id="{uid}_rv" style="color:#fbbf24;">{self.ridge:.2f}</b>
      <input id="{uid}_rid" type="range" min="0" max="1" step="0.02" value="{self.ridge:.2f}" style="width:90px;accent-color:#fbbf24;" />
    </label>
    <button id="{uid}_rst" type="button" style="background:#1a2442;color:#edf2ff;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer;">Reset Data</button>
    <span id="{uid}_stat" style="margin-left:auto;font-size:12px;color:#34d399;"></span>
  </div>
  <div style="background:#0d1326;border:1px solid rgba(148,177,255,0.22);border-radius:8px;overflow:hidden;">
    <canvas id="{uid}_cv" style="display:block;width:100%;height:auto;cursor:crosshair;"></canvas>
  </div>
  <div style="margin-top:8px;font-size:11.5px;color:#9eb0d1;line-height:1.45;">
    <strong style="color:#c6d4f0;">Browser JS playground:</strong> Fits a polynomial to synthetic 1D sample points locally in JavaScript for interactive intuition (separate from the real Vulkan GPU regression cells above).
  </div>
</div>
<script>(function(){{
  const cv=document.getElementById('{uid}_cv');
  const degIn=document.getElementById('{uid}_deg'), dv=document.getElementById('{uid}_dv');
  const ridIn=document.getElementById('{uid}_rid'), rv=document.getElementById('{uid}_rv');
  const rstBtn=document.getElementById('{uid}_rst'), stat=document.getElementById('{uid}_stat');
  if(!cv) return;
  const ctx=cv.getContext('2d');
  const W={self.width}, H={self.height}, dpr=Math.min(window.devicePixelRatio||1,2);
  cv.width=W*dpr; cv.height=H*dpr; cv.style.aspectRatio=W+'/'+H;
  const pad={{l:46,r:18,t:18,b:30}}, pw=W-pad.l-pad.r, ph=H-pad.t-pad.b;
  function trueFn(x){{ return 0.55*Math.sin(1.4*x)+0.18*x; }}
  let pts=[];
  function seedPts(){{
    pts=[
      [-2.6,-0.12],[-2.1,-0.52],[-1.6,-0.78],[-1.1,-0.64],[-0.55,-0.52],
      [-0.1,0.08],[0.45,0.44],[0.95,0.82],[1.45,0.68],[1.95,0.48],[2.45,0.18]
    ];
  }}
  seedPts();
  function solve(A,b){{
    const n=b.length;
    const M=A.map((r,i)=>r.concat([b[i]]));
    for(let i=0;i<n;i++){{
      let piv=i;
      for(let r=i+1;r<n;r++) if(Math.abs(M[r][i])>Math.abs(M[piv][i])) piv=r;
      const tmp=M[i]; M[i]=M[piv]; M[piv]=tmp;
      const d=M[i][i]||1e-9;
      for(let c=i;c<=n;c++) M[i][c]/=d;
      for(let r=0;r<n;r++){{
        if(r===i) continue;
        const f=M[r][i];
        for(let c=i;c<=n;c++) M[r][c]-=f*M[i][c];
      }}
    }}
    return M.map(r=>r[n]);
  }}
  function fit(deg, lam){{
    const m=deg+1;
    const A=Array.from({{length:m}},()=>Array(m).fill(0));
    const b=Array(m).fill(0);
    for(const [x,y] of pts){{
      const xn=x/3.0;
      const phi=[]; let p=1;
      for(let k=0;k<m;k++){{ phi.push(p); p*=xn; }}
      for(let i=0;i<m;i++){{
        b[i]+=phi[i]*y;
        for(let j=0;j<m;j++) A[i][j]+=phi[i]*phi[j];
      }}
    }}
    for(let i=1;i<m;i++) A[i][i]+=lam*pts.length;
    return solve(A,b);
  }}
  function evalPoly(w, x){{
    const xn=x/3.0; let p=1, s=0;
    for(let k=0;k<w.length;k++){{ s+=w[k]*p; p*=xn; }}
    return s;
  }}
  const sx=x=>pad.l+(x+3)/6*pw;
  const sy=y=>pad.t+ph-(y+1.4)/2.8*ph;
  function draw(){{
    const deg=parseInt(degIn.value,10), lam=parseFloat(ridIn.value);
    dv.textContent=deg; rv.textContent=lam.toFixed(2);
    const w=fit(deg, lam);
    ctx.save(); ctx.scale(dpr,dpr);
    ctx.fillStyle='#0d1326'; ctx.fillRect(0,0,W,H);
    ctx.strokeStyle='rgba(148,177,255,0.12)'; ctx.lineWidth=1;
    for(let g=-2;g<=2;g++){{
      const gx=sx(g); ctx.beginPath(); ctx.moveTo(gx,pad.t); ctx.lineTo(gx,H-pad.b); ctx.stroke();
    }}
    for(let g=-1;g<=1;g+=0.5){{
      const gy=sy(g); ctx.beginPath(); ctx.moveTo(pad.l,gy); ctx.lineTo(W-pad.r,gy); ctx.stroke();
    }}
    // True curve (dashed)
    ctx.save(); ctx.setLineDash([5,4]); ctx.strokeStyle='#9eb0d1'; ctx.lineWidth=1.5;
    ctx.beginPath();
    for(let i=0;i<=120;i++){{
      const x=-3+6*i/120, px=sx(x), py=sy(trueFn(x));
      if(i===0) ctx.moveTo(px,py); else ctx.lineTo(px,py);
    }}
    ctx.stroke(); ctx.restore();
    // Fitted curve
    ctx.strokeStyle='#34d399'; ctx.lineWidth=2.5;
    ctx.beginPath();
    for(let i=0;i<=160;i++){{
      const x=-3+6*i/160, y=Math.max(-2.2,Math.min(2.2,evalPoly(w,x)));
      const px=sx(x), py=sy(y);
      if(i===0) ctx.moveTo(px,py); else ctx.lineTo(px,py);
    }}
    ctx.stroke();
    // Residuals + points
    let mse=0;
    for(const [x,y] of pts){{
      const yh=evalPoly(w,x); mse+=(y-yh)*(y-yh);
      ctx.strokeStyle='rgba(232,121,249,0.45)'; ctx.lineWidth=1.2;
      ctx.beginPath(); ctx.moveTo(sx(x),sy(y)); ctx.lineTo(sx(x),sy(yh)); ctx.stroke();
      ctx.fillStyle='#38bdf8'; ctx.beginPath(); ctx.arc(sx(x),sy(y),4.5,0,Math.PI*2); ctx.fill();
      ctx.strokeStyle='#0d1326'; ctx.lineWidth=1.5; ctx.stroke();
    }}
    const rmse=Math.sqrt(mse/Math.max(pts.length,1));
    stat.textContent='Train RMSE: '+rmse.toFixed(3)+' ('+pts.length+' pts)';
    ctx.fillStyle='#9eb0d1'; ctx.font="11px 'DM Sans',-apple-system,sans-serif";
    ctx.fillText('Dashed = True signal · Green = Fitted polynomial', pad.l+6, pad.t+14);
    ctx.restore();
  }}
  cv.addEventListener('click', e=>{{
    const r=cv.getBoundingClientRect();
    const px=(e.clientX-r.left)*(W/r.width), py=(e.clientY-r.top)*(H/r.height);
    const x=(px-pad.l)/pw*6-3, y=1.4-(py-pad.t)/ph*2.8;
    if(x>=-3&&x<=3&&y>=-1.4&&y<=1.4){{ pts.push([x,y]); draw(); }}
  }});
  degIn.addEventListener('input', draw);
  ridIn.addEventListener('input', draw);
  rstBtn.addEventListener('click', ()=>{{ seedPts(); draw(); }});
  draw();
}})();</script>
"""


def interact_regression(
    degree: int = 3,
    ridge: float = 0.01,
    width: int = 640,
    height: int = 320,
    title: str = "Interactive Regression & Overfitting Playground",
) -> RegressionPlayground:
    """Create an interactive polynomial regression & Ridge regularization playground."""
    return RegressionPlayground(degree=degree, ridge=ridge, width=width, height=height, title=title)


# ---------------------------------------------------------------------------
# 2. Vectors: Interactive Vector Embedding & Cosine Similarity Explorer
# ---------------------------------------------------------------------------
class CosineSearchPlayground(_BasePlayground):
    """Drag the query vector on the 2D semantic plane to inspect live cosine similarity & Top-K."""

    def __init__(
        self,
        top_k: int = 3,
        width: int = 640,
        height: int = 330,
        title: str = "Interactive Vector Search & Cosine Similarity Explorer",
    ):
        super().__init__(width, height, title)
        self.top_k = max(1, min(6, int(top_k)))

    def to_html(self) -> str:
        uid = _uid("cos")
        t_esc = _html.escape(self.title)
        return f"""
<div id="{uid}_card" style="background:#141c33;border:1px solid rgba(148,177,255,0.22);border-top:2px solid #38bdf8;border-radius:10px;padding:14px 16px;margin:12px 0;max-width:740px;font-family:'DM Sans',-apple-system,sans-serif;color:#edf2ff;box-sizing:border-box;">
  <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
    <div style="font-size:14.5px;font-weight:700;color:#edf2ff;">{t_esc}</div>
    <div style="font-size:11.5px;color:#9eb0d1;">Synthetic 2D sample demo (browser JS) · Drag query arrow</div>
  </div>
  <div style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:10px;font-size:12px;color:#c6d4f0;">
    <label style="display:flex;align-items:center;gap:6px;">Top-K <b id="{uid}_kv" style="color:#fbbf24;">{self.top_k}</b>
      <input id="{uid}_k" type="range" min="1" max="5" step="1" value="{self.top_k}" style="width:80px;accent-color:#fbbf24;" />
    </label>
    <span id="{uid}_top" style="font-size:12px;color:#34d399;"></span>
  </div>
  <div style="background:#0d1326;border:1px solid rgba(148,177,255,0.22);border-radius:8px;overflow:hidden;">
    <canvas id="{uid}_cv" style="display:block;width:100%;height:auto;cursor:grab;"></canvas>
  </div>
  <div style="margin-top:8px;font-size:11.5px;color:#9eb0d1;line-height:1.45;">
    <strong style="color:#c6d4f0;">Illustrative toy demo:</strong> Uses 11 made-up 2D topic labels computed in browser JavaScript so you can drag <strong>Q</strong> interactively on static pages (separate from the real Vulkan GPU vector search in the cells above).
  </div>
</div>
<script>(function(){{
  const cv=document.getElementById('{uid}_cv');
  const kIn=document.getElementById('{uid}_k'), kv=document.getElementById('{uid}_kv');
  const topEl=document.getElementById('{uid}_top');
  if(!cv) return;
  const ctx=cv.getContext('2d');
  const W={self.width}, H={self.height}, dpr=Math.min(window.devicePixelRatio||1,2);
  cv.width=W*dpr; cv.height=H*dpr; cv.style.aspectRatio=W+'/'+H;
  const docs=[
    {{name:'GPU Shaders',v:[0.92,0.38],c:'#38bdf8'}},
    {{name:'Vulkan Compute',v:[0.85,0.52],c:'#38bdf8'}},
    {{name:'Neural Nets',v:[0.62,0.78],c:'#38bdf8'}},
    {{name:'Interest Rates',v:[-0.86,0.50],c:'#34d399'}},
    {{name:'Central Bank',v:[-0.93,0.35],c:'#34d399'}},
    {{name:'Inflation Data',v:[-0.74,0.67],c:'#34d399'}},
    {{name:'Premier League',v:[-0.42,-0.90],c:'#e879f9'}},
    {{name:'World Cup Goal',v:[-0.18,-0.98],c:'#e879f9'}},
    {{name:'Tennis Final',v:[0.12,-0.99],c:'#e879f9'}},
    {{name:'Film Festival',v:[0.72,-0.69],c:'#c084fc'}},
    {{name:'Album Release',v:[0.88,-0.46],c:'#c084fc'}}
  ];
  let q=[0.84, 0.54], dragging=false;
  const cx=W*0.32, cy=H*0.52, R=Math.min(W*0.20, H*0.37);
  function norm(v){{ const n=Math.hypot(v[0],v[1])||1; return [v[0]/n,v[1]/n]; }}
  function draw(){{
    const K=parseInt(kIn.value,10); kv.textContent=K;
    const qn=norm(q);
    const scored=docs.map(d=>{{
      const dn=norm(d.v);
      return {{...d, dn, sim:qn[0]*dn[0]+qn[1]*dn[1]}};
    }}).sort((a,b)=>b.sim-a.sim);
    const topSet=new Set(scored.slice(0,K).map(d=>d.name));
    topEl.textContent='Top match: '+scored[0].name+' (cos='+scored[0].sim.toFixed(2)+')';
    ctx.save(); ctx.scale(dpr,dpr);
    ctx.fillStyle='#0d1326'; ctx.fillRect(0,0,W,H);
    // Unit circle & axes
    ctx.strokeStyle='rgba(148,177,255,0.22)'; ctx.lineWidth=1;
    ctx.beginPath(); ctx.arc(cx,cy,R,0,Math.PI*2); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx-R-14,cy); ctx.lineTo(cx+R+14,cy); ctx.moveTo(cx,cy-R-14); ctx.lineTo(cx,cy+R+14); ctx.stroke();
    // Document vectors
    scored.forEach(d=>{{
      const px=cx+d.dn[0]*R, py=cy-d.dn[1]*R;
      const hit=topSet.has(d.name);
      ctx.strokeStyle=hit?d.c:'rgba(139,148,158,0.25)'; ctx.lineWidth=hit?2:1;
      ctx.beginPath(); ctx.moveTo(cx,cy); ctx.lineTo(px,py); ctx.stroke();
      ctx.fillStyle=hit?d.c:'#7a8db5';
      ctx.beginPath(); ctx.arc(px,py,hit?5.5:3.5,0,Math.PI*2); ctx.fill();
      if(hit){{
        ctx.fillStyle='#edf2ff'; ctx.font="10.5px 'DM Sans',-apple-system,sans-serif";
        ctx.textAlign=d.dn[0]>=0?'left':'right';
        ctx.fillText(d.name, px+(d.dn[0]>=0?8:-8), py+3);
      }}
    }});
    // Query vector
    const qx=cx+qn[0]*R, qy=cy-qn[1]*R;
    ctx.strokeStyle='#fbbf24'; ctx.lineWidth=3;
    ctx.beginPath(); ctx.moveTo(cx,cy); ctx.lineTo(qx,qy); ctx.stroke();
    ctx.fillStyle='#fbbf24'; ctx.beginPath(); ctx.arc(qx,qy,6.5,0,Math.PI*2); ctx.fill();
    ctx.fillStyle='#0d1326'; ctx.font="bold 9px 'DM Sans',-apple-system,sans-serif"; ctx.textAlign='center';
    ctx.fillText('Q', qx, qy+3);
    // Right-hand ranked similarity bar panel
    const rx=W*0.66, rw=W-rx-16;
    ctx.fillStyle='#9eb0d1'; ctx.font="bold 11px 'DM Sans',-apple-system,sans-serif"; ctx.textAlign='left';
    ctx.fillText('Cosine Similarity Ranking', rx, 24);
    scored.slice(0,8).forEach((d,i)=>{{
      const y=38+i*33, hit=i<K;
      ctx.fillStyle=hit?'#edf2ff':'#9eb0d1'; ctx.font=(hit?'bold ':'')+"11px 'DM Sans',-apple-system,sans-serif";
      ctx.fillText(d.name, rx, y+10);
      ctx.textAlign='right'; ctx.fillText(d.sim.toFixed(2), rx+rw, y+10); ctx.textAlign='left';
      ctx.fillStyle='#1a2442'; ctx.fillRect(rx, y+14, rw, 8);
      const frac=Math.max(0, (d.sim+1)/2);
      ctx.fillStyle=hit?d.c:'rgba(148,177,255,0.34)'; ctx.fillRect(rx, y+14, rw*frac, 8);
    }});
    ctx.restore();
  }}
  function setQ(e){{
    const r=cv.getBoundingClientRect();
    const px=(e.clientX-r.left)*(W/r.width), py=(e.clientY-r.top)*(H/r.height);
    const dx=px-cx, dy=cy-py;
    if(Math.hypot(dx,dy)>8){{ q=[dx,dy]; draw(); }}
  }}
  cv.addEventListener('mousedown', e=>{{ dragging=true; setQ(e); }});
  window.addEventListener('mousemove', e=>{{ if(dragging) setQ(e); }});
  window.addEventListener('mouseup', ()=>{{ dragging=false; }});
  kIn.addEventListener('input', draw);
  draw();
}})();</script>
"""


def interact_cosine_search(
    top_k: int = 3,
    width: int = 640,
    height: int = 330,
    title: str = "Interactive Vector Search & Cosine Similarity Explorer",
) -> CosineSearchPlayground:
    """Create an interactive 2D vector embedding & cosine similarity explorer."""
    return CosineSearchPlayground(top_k=top_k, width=width, height=height, title=title)


# ---------------------------------------------------------------------------
# 3. Time Series: Interactive Decomposition & Moving-Average Forecast Playground
# ---------------------------------------------------------------------------
class TimeSeriesPlayground(_BasePlayground):
    """Tune seasonality, noise, and smoothing window to inspect live forecast MAE."""

    def __init__(
        self,
        window: int = 6,
        noise: float = 0.25,
        width: int = 660,
        height: int = 300,
        title: str = "Interactive Time-Series Forecast & Window Playground",
    ):
        super().__init__(width, height, title)
        self.window = max(2, min(24, int(window)))
        self.noise = float(noise)

    def to_html(self) -> str:
        uid = _uid("ts")
        t_esc = _html.escape(self.title)
        return f"""
<div id="{uid}_card" style="background:#141c33;border:1px solid rgba(148,177,255,0.22);border-top:2px solid #fbbf24;border-radius:10px;padding:14px 16px;margin:12px 0;max-width:740px;font-family:'DM Sans',-apple-system,sans-serif;color:#edf2ff;box-sizing:border-box;">
  <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
    <div style="font-size:14.5px;font-weight:700;color:#edf2ff;">{t_esc}</div>
    <div style="font-size:11.5px;color:#9eb0d1;">Compare Naive Lag-24 vs. Moving Average smoothing</div>
  </div>
  <div style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:10px;font-size:12px;color:#c6d4f0;">
    <label style="display:flex;align-items:center;gap:6px;">MA Window <b id="{uid}_wv" style="color:#38bdf8;">{self.window}h</b>
      <input id="{uid}_win" type="range" min="2" max="24" step="1" value="{self.window}" style="width:90px;accent-color:#38bdf8;" />
    </label>
    <label style="display:flex;align-items:center;gap:6px;">Cloud Noise <b id="{uid}_nv" style="color:#e879f9;">{self.noise:.2f}</b>
      <input id="{uid}_noi" type="range" min="0" max="0.8" step="0.05" value="{self.noise:.2f}" style="width:90px;accent-color:#e879f9;" />
    </label>
    <span id="{uid}_mae" style="margin-left:auto;font-size:12px;color:#34d399;"></span>
  </div>
  <div style="background:#0d1326;border:1px solid rgba(148,177,255,0.22);border-radius:8px;overflow:hidden;">
    <canvas id="{uid}_cv" style="display:block;width:100%;height:auto;"></canvas>
  </div>
  <div style="margin-top:8px;font-size:11.5px;color:#9eb0d1;line-height:1.45;">
    <strong style="color:#c6d4f0;">Browser JS playground:</strong> Simulates a synthetic 4-day solar curve locally in JavaScript so you can slide windows live (separate from the real Vulkan GPU time-series cells above).
  </div>
</div>
<script>(function(){{
  const cv=document.getElementById('{uid}_cv');
  const winIn=document.getElementById('{uid}_win'), wv=document.getElementById('{uid}_wv');
  const noiIn=document.getElementById('{uid}_noi'), nv=document.getElementById('{uid}_nv');
  const maeEl=document.getElementById('{uid}_mae');
  if(!cv) return;
  const ctx=cv.getContext('2d');
  const W={self.width}, H={self.height}, dpr=Math.min(window.devicePixelRatio||1,2);
  cv.width=W*dpr; cv.height=H*dpr; cv.style.aspectRatio=W+'/'+H;
  const N=96, pad={{l:44,r:16,t:24,b:28}}, pw=W-pad.l-pad.r, ph=H-pad.t-pad.b;
  // Deterministic pseudo-noise
  const eps=Array.from({{length:N}},(_,i)=>Math.sin(i*12.9898)*43758.5453%1);
  function draw(){{
    const win=parseInt(winIn.value,10), noise=parseFloat(noiIn.value);
    wv.textContent=win+'h'; nv.textContent=noise.toFixed(2);
    const y=[], ma=[], sLag=[];
    for(let t=0;t<N;t++){{
      const solar=Math.max(0, Math.sin((t%24-6)/12*Math.PI));
      const val=Math.max(0, solar*(1+0.08*t/N) + noise*(eps[t]*0.8));
      y.push(val);
    }}
    let errMA=0, errLag=0, cnt=0;
    for(let t=0;t<N;t++){{
      let s=0, c=0;
      for(let k=Math.max(0,t-win);k<t;k++){{ s+=y[k]; c++; }}
      ma.push(c?s/c:y[t]);
      sLag.push(t>=24?y[t-24]:y[t]);
      if(t>=24){{ errMA+=Math.abs(y[t]-ma[t]); errLag+=Math.abs(y[t]-sLag[t]); cnt++; }}
    }}
    maeEl.textContent='MA MAE: '+(errMA/cnt).toFixed(3)+' · Lag-24h MAE: '+(errLag/cnt).toFixed(3);
    const ymax=Math.max(1.4, ...y)*1.08;
    const sx=t=>pad.l+(t/(N-1))*pw;
    const sy=v=>pad.t+ph-(v/ymax)*ph;
    ctx.save(); ctx.scale(dpr,dpr);
    ctx.fillStyle='#0d1326'; ctx.fillRect(0,0,W,H);
    ctx.strokeStyle='rgba(148,177,255,0.12)'; ctx.lineWidth=1;
    for(let d=0;d<=4;d++){{
      const gx=sx(d*24); ctx.beginPath(); ctx.moveTo(gx,pad.t); ctx.lineTo(gx,H-pad.b); ctx.stroke();
      ctx.fillStyle='#9eb0d1'; ctx.font="10.5px 'DM Sans',-apple-system,sans-serif"; ctx.textAlign='center';
      ctx.fillText('Day '+d, gx, H-10);
    }}
    function plot(arr, col, lw){{
      ctx.strokeStyle=col; ctx.lineWidth=lw; ctx.beginPath();
      arr.forEach((v,i)=>{{ const px=sx(i), py=sy(v); if(i===0) ctx.moveTo(px,py); else ctx.lineTo(px,py); }});
      ctx.stroke();
    }}
    plot(y, '#38bdf8', 2.0);
    plot(ma, '#e879f9', 2.0);
    plot(sLag, '#34d399', 1.8);
    ctx.font="11px 'DM Sans',-apple-system,sans-serif"; ctx.textAlign='left';
    ctx.fillStyle='#38bdf8'; ctx.fillText('■ Actual Solar', pad.l+4, 15);
    ctx.fillStyle='#e879f9'; ctx.fillText('■ Moving Avg ('+win+'h)', pad.l+108, 15);
    ctx.fillStyle='#34d399'; ctx.fillText('■ Seasonal Lag-24h', pad.l+250, 15);
    ctx.restore();
  }}
  winIn.addEventListener('input', draw);
  noiIn.addEventListener('input', draw);
  draw();
}})();</script>
"""


def interact_timeseries(
    window: int = 6,
    noise: float = 0.25,
    width: int = 660,
    height: int = 300,
    title: str = "Interactive Time-Series Forecast & Window Playground",
) -> TimeSeriesPlayground:
    """Create an interactive solar time-series moving-average vs. seasonal-lag playground."""
    return TimeSeriesPlayground(window=window, noise=noise, width=width, height=height, title=title)


# ---------------------------------------------------------------------------
# 4. Graphs: Interactive GCN Message-Passing Playground
# ---------------------------------------------------------------------------
class GCNPlayground(_BasePlayground):
    """Click any node to inject a signal and step GCN message-passing layers (0-4)."""

    def __init__(
        self,
        layers: int = 1,
        width: int = 640,
        height: int = 310,
        title: str = "Interactive Graph Neural Network (GCN) Message-Passing Playground",
    ):
        super().__init__(width, height, title)
        self.layers = max(0, min(4, int(layers)))

    def to_html(self) -> str:
        uid = _uid("gcn")
        t_esc = _html.escape(self.title)
        return f"""
<div id="{uid}_card" style="background:#141c33;border:1px solid rgba(148,177,255,0.22);border-top:2px solid #c084fc;border-radius:10px;padding:14px 16px;margin:12px 0;max-width:740px;font-family:'DM Sans',-apple-system,sans-serif;color:#edf2ff;box-sizing:border-box;">
  <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
    <div style="font-size:14.5px;font-weight:700;color:#edf2ff;">{t_esc}</div>
    <div style="font-size:11.5px;color:#9eb0d1;">Click any node to seed a signal · Slide hops to see smoothing</div>
  </div>
  <div style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:10px;font-size:12px;color:#c6d4f0;">
    <label style="display:flex;align-items:center;gap:6px;">GCN Layers (Hops) <b id="{uid}_lv" style="color:#c084fc;">{self.layers}</b>
      <input id="{uid}_lay" type="range" min="0" max="4" step="1" value="{self.layers}" style="width:110px;accent-color:#c084fc;" />
    </label>
    <span id="{uid}_info" style="margin-left:auto;font-size:12px;color:#34d399;"></span>
  </div>
  <div style="background:#0d1326;border:1px solid rgba(148,177,255,0.22);border-radius:8px;overflow:hidden;">
    <canvas id="{uid}_cv" style="display:block;width:100%;height:auto;cursor:pointer;"></canvas>
  </div>
  <div style="margin-top:8px;font-size:11.5px;color:#9eb0d1;line-height:1.45;">
    <strong style="color:#c6d4f0;">Browser JS playground:</strong> Propagates activations over a synthetic 11-node toy graph locally in JavaScript for intuition (separate from the real Vulkan GPU <code>vkgraph</code> &amp; <code>vktensors</code> GCN cells above).
  </div>
</div>
<script>(function(){{
  const cv=document.getElementById('{uid}_cv');
  const layIn=document.getElementById('{uid}_lay'), lv=document.getElementById('{uid}_lv');
  const info=document.getElementById('{uid}_info');
  if(!cv) return;
  const ctx=cv.getContext('2d');
  const W={self.width}, H={self.height}, dpr=Math.min(window.devicePixelRatio||1,2);
  cv.width=W*dpr; cv.height=H*dpr; cv.style.aspectRatio=W+'/'+H;
  const nodes=[
    [110,155],[180,85],[180,225],[260,120],[260,190],
    [340,155],[420,105],[420,205],[500,80],[500,230],[540,155]
  ];
  const edges=[[0,1],[0,2],[1,2],[1,3],[2,4],[3,4],[3,5],[4,5],[5,6],[5,7],[6,7],[6,8],[7,9],[8,10],[9,10],[6,10]];
  const adj=nodes.map((_,i)=>[i]);
  edges.forEach(([u,v])=>{{ adj[u].push(v); adj[v].push(u); }});
  let seed=0;
  function propagate(k){{
    let h=nodes.map((_,i)=>i===seed?1.0:0.0);
    for(let step=0;step<k;step++){{
      h=h.map((_,i)=>{{
        let s=0; const di=adj[i].length;
        for(const j of adj[i]) s+=h[j]/Math.sqrt(di*adj[j].length);
        return s;
      }});
    }}
    const mx=Math.max(1e-6,...h);
    return h.map(v=>v/mx);
  }}
  function draw(){{
    const k=parseInt(layIn.value,10); lv.textContent=k;
    const act=propagate(k);
    const activeCnt=act.filter(v=>v>0.08).length;
    info.textContent='Seed Node '+seed+' · Reached '+activeCnt+'/'+nodes.length+' nodes';
    ctx.save(); ctx.scale(dpr,dpr);
    ctx.fillStyle='#0d1326'; ctx.fillRect(0,0,W,H);
    edges.forEach(([u,v])=>{{
      const w=Math.min(act[u],act[v]);
      ctx.strokeStyle=w>0.05?'rgba(192,132,252,'+(0.25+0.7*w)+')':'rgba(148,177,255,0.22)';
      ctx.lineWidth=w>0.05?2.2:1.2;
      ctx.beginPath(); ctx.moveTo(nodes[u][0],nodes[u][1]); ctx.lineTo(nodes[v][0],nodes[v][1]); ctx.stroke();
    }});
    nodes.forEach(([x,y],i)=>{{
      const a=act[i];
      const r=Math.round(30+a*162), g=Math.round(36+a*117), b=Math.round(48+a*207);
      ctx.fillStyle='rgb('+r+','+g+','+b+')';
      ctx.beginPath(); ctx.arc(x,y,17,0,Math.PI*2); ctx.fill();
      ctx.strokeStyle=i===seed?'#fbbf24':(a>0.1?'#c084fc':'rgba(148,177,255,0.24)');
      ctx.lineWidth=i===seed?3:1.5; ctx.stroke();
      ctx.fillStyle=a>0.55?'#0d1326':'#edf2ff';
      ctx.font="bold 11px 'DM Sans',-apple-system,sans-serif"; ctx.textAlign='center';
      ctx.fillText(String(i), x, y+4);
    }});
    ctx.fillStyle='#9eb0d1'; ctx.font="11px 'DM Sans',-apple-system,sans-serif"; ctx.textAlign='left';
    ctx.fillText('Normalized A_hat * H propagation · Bright = high activation', 16, H-12);
    ctx.restore();
  }}
  cv.addEventListener('click', e=>{{
    const r=cv.getBoundingClientRect();
    const px=(e.clientX-r.left)*(W/r.width), py=(e.clientY-r.top)*(H/r.height);
    let best=-1, bd=28;
    nodes.forEach(([x,y],i)=>{{ const d=Math.hypot(px-x,py-y); if(d<bd){{ bd=d; best=i; }} }});
    if(best>=0){{ seed=best; draw(); }}
  }});
  layIn.addEventListener('input', draw);
  draw();
}})();</script>
"""


def interact_gcn(
    layers: int = 1,
    width: int = 640,
    height: int = 310,
    title: str = "Interactive Graph Neural Network (GCN) Message-Passing Playground",
) -> GCNPlayground:
    """Create an interactive GCN neighborhood message-passing visualizer."""
    return GCNPlayground(layers=layers, width=width, height=height, title=title)


# ---------------------------------------------------------------------------
# 5. Genomics: Interactive DNA Motif 1D-CNN Scanner Playground
# ---------------------------------------------------------------------------
class DNAMotifPlayground(_BasePlayground):
    """Edit or select a DNA sequence & motif filter to watch 1D-CNN binding-site activations."""

    def __init__(
        self,
        motif: str = "TATAAT",
        width: int = 660,
        height: int = 270,
        title: str = "Interactive DNA Motif Scanner (1D-CNN Filter)",
    ):
        super().__init__(width, height, title)
        self.motif = motif.upper()

    def to_html(self) -> str:
        uid = _uid("dna")
        t_esc = _html.escape(self.title)
        m_esc = _html.escape(self.motif)
        return f"""
<div id="{uid}_card" style="background:#141c33;border:1px solid rgba(148,177,255,0.22);border-top:2px solid #34d399;border-radius:10px;padding:14px 16px;margin:12px 0;max-width:740px;font-family:'DM Sans',-apple-system,sans-serif;color:#edf2ff;box-sizing:border-box;">
  <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
    <div style="font-size:14.5px;font-weight:700;color:#edf2ff;">{t_esc}</div>
    <div style="font-size:11.5px;color:#9eb0d1;">Slide a 1D-CNN motif filter across a promoter sequence</div>
  </div>
  <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:10px;font-size:12px;color:#c6d4f0;">
    <label>Motif Filter:
      <select id="{uid}_mot" style="background:#1a2442;color:#edf2ff;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:3px 8px;font-family:'JetBrains Mono',ui-monospace,monospace;">
        <option value="TATAAT" {'selected' if m_esc=='TATAAT' else ''}>TATAAT (Pribnow Box)</option>
        <option value="TTGACA" {'selected' if m_esc=='TTGACA' else ''}>TTGACA (-35 Promoter)</option>
        <option value="GAATTC" {'selected' if m_esc=='GAATTC' else ''}>GAATTC (EcoRI Site)</option>
      </select>
    </label>
    <label style="display:flex;align-items:center;gap:6px;">Threshold <b id="{uid}_tv" style="color:#fbbf24;">0.75</b>
      <input id="{uid}_thr" type="range" min="0.4" max="1.0" step="0.05" value="0.75" style="width:90px;accent-color:#fbbf24;" />
    </label>
    <span id="{uid}_hit" style="margin-left:auto;font-size:12px;color:#34d399;"></span>
  </div>
  <div style="background:#0d1326;border:1px solid rgba(148,177,255,0.22);border-radius:8px;overflow:hidden;">
    <canvas id="{uid}_cv" style="display:block;width:100%;height:auto;"></canvas>
  </div>
  <div style="margin-top:8px;font-size:11.5px;color:#9eb0d1;line-height:1.45;">
    <strong style="color:#c6d4f0;">Browser JS playground:</strong> Scans an illustrative 35-base DNA sequence with preset motifs locally in JavaScript (separate from the real Vulkan GPU <code>Conv1d</code> genomics cells above).
  </div>
</div>
<script>(function(){{
  const cv=document.getElementById('{uid}_cv');
  const motSel=document.getElementById('{uid}_mot');
  const thrIn=document.getElementById('{uid}_thr'), tv=document.getElementById('{uid}_tv');
  const hitEl=document.getElementById('{uid}_hit');
  if(!cv) return;
  const ctx=cv.getContext('2d');
  const W={self.width}, H={self.height}, dpr=Math.min(window.devicePixelRatio||1,2);
  cv.width=W*dpr; cv.height=H*dpr; cv.style.aspectRatio=W+'/'+H;
  const seq='GCTATTGACACGATGCTATAATGGCGAATTCCGAT';
  const baseCol={{A:'#34d399',C:'#38bdf8',G:'#fbbf24',T:'#e879f9'}};
  function draw(){{
    const mot=motSel.value, thr=parseFloat(thrIn.value);
    tv.textContent=thr.toFixed(2);
    const L=seq.length, M=mot.length, scores=[];
    for(let i=0;i<=L-M;i++){{
      let match=0;
      for(let k=0;k<M;k++) if(seq[i+k]===mot[k]) match++;
      scores.push(match/M);
    }}
    const bestI=scores.indexOf(Math.max(...scores));
    const nHits=scores.filter(s=>s>=thr).length;
    hitEl.textContent='Peak pos '+bestI+' ('+Math.round(scores[bestI]*100)+'%) · '+nHits+' hit(s)';
    ctx.save(); ctx.scale(dpr,dpr);
    ctx.fillStyle='#0d1326'; ctx.fillRect(0,0,W,H);
    const padL=36, padR=16, cw=(W-padL-padR)/L;
    // Draw DNA bases along top
    ctx.font='bold 12px monospace'; ctx.textAlign='center';
    for(let i=0;i<L;i++){{
      const bx=padL+i*cw+cw/2;
      if(i>=bestI&&i<bestI+M){{
        ctx.fillStyle='rgba(52,211,153,0.18)'; ctx.fillRect(padL+i*cw, 16, cw, 24);
      }}
      ctx.fillStyle=baseCol[seq[i]]||'#edf2ff';
      ctx.fillText(seq[i], bx, 33);
    }}
    // Activation bar chart below
    const topY=58, botY=H-26, ph=botY-topY;
    const ty=botY-thr*ph;
    ctx.save(); ctx.setLineDash([5,4]); ctx.strokeStyle='#fbbf24'; ctx.lineWidth=1.2;
    ctx.beginPath(); ctx.moveTo(padL,ty); ctx.lineTo(W-padR,ty); ctx.stroke(); ctx.restore();
    scores.forEach((s,i)=>{{
      const x=padL+(i+M/2-0.4)*cw, bh=s*ph;
      ctx.fillStyle=s>=thr?'#34d399':'rgba(148,177,255,0.24)';
      ctx.fillRect(x, botY-bh, Math.max(4, cw*0.75), bh);
    }});
    ctx.fillStyle='#9eb0d1'; ctx.font="10.5px 'DM Sans',-apple-system,sans-serif"; ctx.textAlign='left';
    ctx.fillText('1D-CNN Filter Activation Score (0.0 – 1.0)', padL, H-8);
    ctx.restore();
  }}
  motSel.addEventListener('change', draw);
  thrIn.addEventListener('input', draw);
  draw();
}})();</script>
"""


def interact_dna_motif(
    motif: str = "TATAAT",
    width: int = 660,
    height: int = 270,
    title: str = "Interactive DNA Motif Scanner (1D-CNN Filter)",
) -> DNAMotifPlayground:
    """Create an interactive 1D-CNN DNA motif scanner playground."""
    return DNAMotifPlayground(motif=motif, width=width, height=height, title=title)


# ---------------------------------------------------------------------------
# 6. 3D Point Clouds: Interactive Orbitable 3D Point-Cloud & Voxel Playground
# ---------------------------------------------------------------------------
class PointCloudPlayground(_BasePlayground):
    """Drag to orbit a 3D point cloud, toggle 3D voxel grid & local k-NN neighborhood."""

    def __init__(
        self,
        width: int = 660,
        height: int = 340,
        title: str = "Interactive 3D Point Cloud Explorer (Drag to Orbit)",
    ):
        super().__init__(width, height, title)

    def to_html(self) -> str:
        uid = _uid("pc3d")
        t_esc = _html.escape(self.title)
        return f"""
<div id="{uid}_card" style="background:#141c33;border:1px solid rgba(148,177,255,0.22);border-top:2px solid #38bdf8;border-radius:10px;padding:14px 16px;margin:12px 0;max-width:740px;font-family:'DM Sans',-apple-system,sans-serif;color:#edf2ff;box-sizing:border-box;">
  <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
    <div style="font-size:14.5px;font-weight:700;color:#edf2ff;">{t_esc}</div>
    <div style="font-size:11.5px;color:#9eb0d1;">Drag to rotate 3D camera · Inspect clusters, voxels &amp; k-NN</div>
  </div>
  <div style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:10px;font-size:12px;color:#c6d4f0;">
    <label>Color:
      <select id="{uid}_col" style="background:#1a2442;color:#edf2ff;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:3px 8px;">
        <option value="class" selected>3D Population Class</option>
        <option value="antigravity">Elevation / Depth (Z)</option>
      </select>
    </label>
    <label style="display:flex;align-items:center;gap:5px;cursor:pointer;">
      <input id="{uid}_vox" type="checkbox" checked style="accent-color:#38bdf8;" /> 3D Voxel Box
    </label>
    <label style="display:flex;align-items:center;gap:5px;cursor:pointer;">
      <input id="{uid}_knn" type="checkbox" checked style="accent-color:#34d399;" /> Local k-NN Links
    </label>
    <label style="display:flex;align-items:center;gap:5px;">Yaw
      <input id="{uid}_yaw" type="range" min="-180" max="180" step="2" value="32" style="width:82px;accent-color:#38bdf8;" />
    </label>
    <button id="{uid}_spin" type="button" style="background:#1a2442;color:#edf2ff;border:1px solid rgba(148,177,255,0.24);border-radius:6px;padding:3px 9px;font-size:11.5px;cursor:pointer;">Auto-Spin</button>
    <span id="{uid}_stat" style="margin-left:auto;font-size:11.5px;color:#9eb0d1;"></span>
  </div>
  <div style="background:#0d1326;border:1px solid rgba(148,177,255,0.22);border-radius:8px;overflow:hidden;">
    <canvas id="{uid}_cv" style="display:block;width:100%;height:auto;cursor:grab;touch-action:none;user-select:none;-webkit-user-select:none;"></canvas>
  </div>
  <div style="margin-top:8px;font-size:11.5px;color:#9eb0d1;line-height:1.45;">
    <strong style="color:#c6d4f0;">Browser JS playground:</strong> Renders 320 synthetic 3D sample points locally in JavaScript so you can orbit live on static pages (separate from the real Vulkan GPU 3D point-cloud cells above).
  </div>
</div>
<script>(function(){{
  const cv=document.getElementById('{uid}_cv');
  const colSel=document.getElementById('{uid}_col');
  const voxChk=document.getElementById('{uid}_vox');
  const knnChk=document.getElementById('{uid}_knn');
  const yawIn=document.getElementById('{uid}_yaw');
  const spinBtn=document.getElementById('{uid}_spin');
  const stat=document.getElementById('{uid}_stat');
  if(!cv) return;
  const ctx=cv.getContext('2d');
  const W={self.width}, H={self.height}, dpr=Math.min(window.devicePixelRatio||1,2);
  cv.width=W*dpr; cv.height=H*dpr; cv.style.aspectRatio=W+'/'+H;
  // Deterministic PRNG
  let seed=42;
  function rand(){{ seed=(seed*1664525+1013904223)%4294967296; return seed/4294967296; }}
  function gauss(){{ return Math.sqrt(-2*Math.log(Math.max(1e-6,rand())))*Math.cos(2*Math.PI*rand()); }}
  const pts=[];
  // 0: Spiral Disk (planar)
  for(let i=0;i<160;i++){{
    const a=rand()*Math.PI*2, r=0.25+rand()*1.05;
    pts.push([r*Math.cos(a), r*Math.sin(a), gauss()*0.09, 0]);
  }}
  // 1: Globular Cluster (spherical core)
  for(let i=0;i<85;i++){{
    pts.push([0.65+gauss()*0.18, 0.45+gauss()*0.18, 0.55+gauss()*0.18, 1]);
  }}
  // 2: Tidal Halo Stream (linear filament)
  for(let i=0;i<75;i++){{
    const t=-1.0+2.0*rand();
    pts.push([-0.6+t*0.75+gauss()*0.06, -0.35+t*0.45+gauss()*0.06, -0.55+t*0.65+gauss()*0.06, 2]);
  }}
  const clsCols=['#38bdf8','#34d399','#c084fc'];
  const clsNames=['Disk (Planar)','Cluster (Spherical)','Stream (Linear)'];
  // Precompute 12 nearest neighbors for a probe point in the globular cluster
  const probe=175;
  const nbrs=pts.map((p,i)=>{{
    const dx=p[0]-pts[probe][0], dy=p[1]-pts[probe][1], dz=p[2]-pts[probe][2];
    return [i, dx*dx+dy*dy+dz*dz];
  }}).sort((a,b)=>a[1]-b[1]).slice(1,13).map(x=>x[0]);
  let yaw=0.55, pitch=0.38, dragging=false, lx=0, ly=0;
  function proj(x,y,z){{
    const cy=Math.cos(yaw), sy=Math.sin(yaw);
    const x1=x*cy-y*sy, y1=x*sy+y*cy;
    const cp=Math.cos(pitch), sp=Math.sin(pitch);
    const z2=z*cp-y1*sp, y2=z*sp+y1*cp;
    const scale=220/(3.4-y2);
    return [W/2+x1*scale, H/2-z2*scale, y2, scale];
  }}
  function agColor(t){{
    const u=Math.max(0,Math.min(1,t));
    if(u<0.5){{ const k=u*2; return 'rgb('+Math.round(34+k*104)+','+Math.round(48+k*132)+','+Math.round(82+k*166)+')'; }}
    const k=(u-0.5)*2; return 'rgb('+Math.round(138+k*116)+','+Math.round(180+k*42)+','+Math.round(248-k*155)+')';
  }}
  function draw(){{
    ctx.save(); ctx.scale(dpr,dpr);
    ctx.fillStyle='#0d1326'; ctx.fillRect(0,0,W,H);
    // Optional 3D Voxel Bounding Cube
    if(voxChk.checked){{
      const c=[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]].map(v=>proj(v[0]*1.15,v[1]*1.15,v[2]*0.95));
      const edges=[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
      ctx.strokeStyle='rgba(148,177,255,0.22)'; ctx.lineWidth=1;
      edges.forEach(([a,b])=>{{ ctx.beginPath(); ctx.moveTo(c[a][0],c[a][1]); ctx.lineTo(c[b][0],c[b][1]); ctx.stroke(); }});
    }}
    // Optional k-NN neighborhood links
    if(knnChk.checked){{
      const pp=proj(pts[probe][0],pts[probe][1],pts[probe][2]);
      ctx.strokeStyle='rgba(251,191,36,0.65)'; ctx.lineWidth=1.3;
      nbrs.forEach(idx=>{{
        const np=proj(pts[idx][0],pts[idx][1],pts[idx][2]);
        ctx.beginPath(); ctx.moveTo(pp[0],pp[1]); ctx.lineTo(np[0],np[1]); ctx.stroke();
      }});
    }}
    // Depth-sorted 3D points
    const mode=colSel.value;
    const mapped=pts.map((p,i)=>{{ const q=proj(p[0],p[1],p[2]); return {{x:q[0],y:q[1],d:q[2],c:p[3],z:p[2],i}}; }});
    mapped.sort((a,b)=>a.d-b.d);
    mapped.forEach(m=>{{
      const r=Math.max(1.8, Math.min(4.8, 2.8+m.d*0.9));
      ctx.fillStyle=m.i===probe&&knnChk.checked?'#fbbf24':(mode==='class'?clsCols[m.c]:agColor((m.z+1.0)/2.0));
      ctx.globalAlpha=Math.max(0.35, Math.min(1.0, 0.72+m.d*0.22));
      ctx.beginPath(); ctx.arc(m.x,m.y,m.i===probe&&knnChk.checked?5.5:r,0,Math.PI*2); ctx.fill();
    }});
    ctx.globalAlpha=1;
    // Legend
    ctx.font="11px 'DM Sans',-apple-system,sans-serif"; ctx.textAlign='left';
    clsNames.forEach((nm,i)=>{{
      ctx.fillStyle=clsCols[i]; ctx.fillText('● '+nm, 14+i*145, H-12);
    }});
    stat.textContent=pts.length+' 3D pts · yaw '+Math.round(yaw*57.3)%360+'°';
    ctx.restore();
  }}
  let spinId=null;
  function stopSpin(){{ if(spinId!==null){{ cancelAnimationFrame(spinId); spinId=null; spinBtn.textContent='Auto-Spin'; }} }}
  cv.addEventListener('pointerdown', e=>{{
    e.preventDefault(); stopSpin(); dragging=true; lx=e.clientX; ly=e.clientY;
    cv.style.cursor='grabbing';
    if(cv.setPointerCapture) try{{ cv.setPointerCapture(e.pointerId); }}catch(_){{}}
  }});
  cv.addEventListener('pointermove', e=>{{
    if(!dragging) return;
    e.preventDefault();
    yaw+=(e.clientX-lx)*0.012;
    pitch=Math.max(-1.4,Math.min(1.4,pitch+(e.clientY-ly)*0.012));
    lx=e.clientX; ly=e.clientY;
    if(yawIn){{ let d=Math.round(yaw*57.2958)%360; if(d>180)d-=360; if(d<-180)d+=360; yawIn.value=d; }}
    draw();
  }});
  function endDrag(e){{
    dragging=false; cv.style.cursor='grab';
    if(e&&cv.releasePointerCapture) try{{ cv.releasePointerCapture(e.pointerId); }}catch(_){{}}
  }}
  cv.addEventListener('pointerup', endDrag);
  cv.addEventListener('pointercancel', endDrag);
  if(yawIn) yawIn.addEventListener('input', ()=>{{ stopSpin(); yaw=parseFloat(yawIn.value)/57.2958; draw(); }});
  if(spinBtn) spinBtn.addEventListener('click', ()=>{{
    if(spinId!==null){{ stopSpin(); return; }}
    spinBtn.textContent='Pause';
    function tick(){{ yaw+=0.015; draw(); spinId=requestAnimationFrame(tick); }}
    spinId=requestAnimationFrame(tick);
  }});
  colSel.addEventListener('change', draw);
  voxChk.addEventListener('change', draw);
  knnChk.addEventListener('change', draw);
  draw();
}})();</script>
"""


def interact_pointcloud(
    width: int = 660,
    height: int = 340,
    title: str = "Interactive 3D Point Cloud Explorer (Drag to Orbit)",
) -> PointCloudPlayground:
    """Create an interactive drag-to-orbit 3D point cloud, voxel & k-NN explorer."""
    return PointCloudPlayground(width=width, height=height, title=title)
