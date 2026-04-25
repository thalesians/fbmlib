"""
Numerical experiments: Markovian SOE simulation of rough Volterra SDEs.

Five experiments:
  1. SOE approximation quality: GL vs NNLS
  2. Strong convergence:        order 1/2 (Euler) vs 1 (Milstein-ETD2)
  3. MLMC level variance:       order 1 vs 2
  4. Option pricing:            GL vs NNLS vs RL-fBS closed form, for N in {5,10,20}
  5. Timing:                    wall time per path vs N_SOE
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.special import roots_genlaguerre, gamma as sp_gamma, ndtr
from scipy.optimize import nnls
import time, warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({'font.family':'serif','font.size':11,'axes.labelsize':12,
    'axes.titlesize':12,'legend.fontsize':9,'xtick.labelsize':10,
    'ytick.labelsize':10,'lines.linewidth':1.8,'figure.dpi':150})
C = ['#1f77b4','#d62728','#2ca02c','#ff7f0e','#9467bd']

# ── Model ──────────────────────────────────────────────────────────────────
# Volterra SDE:  X_t = X0 + ∫_0^t t^{H-1/2} [f(X_s)ds + g(X_s)dW_s]
# f(x) = -αx,  g(x) = ν(1+βx),  g'(x) = νβ
H, T, X0 = 0.1, 1.0, 0.5
ALPHA, NU, BETA = 1.0, 0.3, 0.3
f   = lambda x: -ALPHA * x
g   = lambda x: NU * (1.0 + BETA * x)
gp  = lambda x: NU * BETA * np.ones_like(x)

# ═══════════════════════════════════════════════════════════════════════════
# SOE METHODS
# ═══════════════════════════════════════════════════════════════════════════

def soe_gl(H, N):
    """Gauss–Laguerre SOE: t^{H-1/2} ≈ Σ w_l exp(-x_l t).
    Valid for H ∈ (0, 0.5); α = -(H+1/2) ∈ (-1,0) required."""
    x, w = roots_genlaguerre(N, -(H+0.5))
    return x.copy(), (w * np.exp(x) / sp_gamma(0.5-H)).copy()

def soe_nnls(H, N, dt, T_end, ngrid=2000):
    """Log-uniform nodes + NNLS weights for t^{H-1/2} on [dt, T_end]."""
    nd = np.exp(np.linspace(np.log(0.3/T_end), np.log(3.0/dt), N))
    tg = np.exp(np.linspace(np.log(dt), np.log(T_end), ngrid))
    w, _ = nnls(np.exp(-np.outer(tg, nd)), tg**(H-0.5))
    return nd.copy(), w.copy()

def soe_err(H, nd, wt, dt, T_end, npts=3000):
    t = np.exp(np.linspace(np.log(dt), np.log(T_end), npts))
    return float(np.max(np.abs(np.exp(-np.outer(t,nd))@wt - t**(H-0.5)) / t**(H-0.5)))

# ═══════════════════════════════════════════════════════════════════════════
# INCREMENT GENERATION  (batch: M paths simultaneously)
# ═══════════════════════════════════════════════════════════════════════════

def gen_inc(nd, dt, M, n, rng):
    """Joint (dW, ξ): dW (M,n),  ξ (M,n,N).
    ξ_{l,k} = ∫_{t_k}^{t_{k+1}} e^{-λ_l(t_{k+1}-s)} dW_s  (exact simulation)."""
    N  = len(nd)
    s2 = (1-np.exp(-2*nd*dt))/(2*nd)        # Var[ξ_l]
    cv = (1-np.exp(-nd*dt))/nd              # Cov[ξ_l, dW]
    pp = np.sqrt(np.maximum(s2-cv**2/dt,0))
    Z1 = rng.standard_normal((M,n))
    Z2 = rng.standard_normal((M,n,N))
    dW = np.sqrt(dt)*Z1
    xi = cv/dt * dW[...,None] + pp*Z2
    return dW, xi

def coarsen(dW, xi, nd, dt):
    """dW_k^c = dW_{2k}^f+dW_{2k+1}^f;  ξ^c_{l,k} = e^{-λ_l δt} ξ^f_{l,2k} + ξ^f_{l,2k+1}."""
    el = np.exp(-nd*dt)
    return dW[:,0::2]+dW[:,1::2],  el*xi[:,0::2,:]+xi[:,1::2,:]

def coarsen_k(dW, xi, nd, dt, k):
    for _ in range(k):
        dW, xi = coarsen(dW, xi, nd, dt)
        dt *= 2
    return dW, xi, dt

# ═══════════════════════════════════════════════════════════════════════════
# BATCH SIMULATORS
# ═══════════════════════════════════════════════════════════════════════════

def _pc(nd, dt):
    el  = np.exp(-nd*dt);  ld = nd*dt
    p1  = (1-el)/nd;  p2 = (el-1+ld)/(nd**2*dt)
    return el, p1, p2

def euler(nd, wt, dW, xi, dt, x0, f, g, gp):
    """Exponential Euler (strong order 1/2)."""
    M,n = dW.shape;  N = len(nd)
    el,p1,_ = _pc(nd,dt)
    Hl = np.zeros((M,N));  Jl = Hl.copy();  X = np.full(M,float(x0))
    for k in range(n):
        Hl = el*Hl + p1*f(X)[:,None]
        Jl = el*Jl + g(X)[:,None]*xi[:,k,:]
        X  = x0 + (Hl+Jl)@wt
    return X

def milstein(nd, wt, dW, xi, dt, x0, f, g, gp):
    """ETD2 + Milstein correction (strong order 1).
    Correction derived from Itô–Taylor:
      ∫ e^{-λ(t_{k+1}-s)}(W_s-W_{t_k})dW_s = ½(ΔW_k²-δt) + O(δt^{3/2})
    giving a uniform (λ-independent) Milstein term."""
    M,n = dW.shape;  N = len(nd)
    el,p1,p2 = _pc(nd,dt);  sw = float(wt.sum())
    Hl = np.zeros((M,N));  Jl = Hl.copy();  X = np.full(M,float(x0))
    for k in range(n):
        fX=f(X); gX=g(X); gpX=gp(X)
        Hp = el*Hl + p1*fX[:,None]
        Jp = el*Jl + gX[:,None]*xi[:,k,:]
        Xp = x0 + (Hp+Jp)@wt
        Hl = el*Hl + (p1-p2)*fX[:,None] + p2*f(Xp)[:,None]
        mil = (gpX*gX*sw*0.5*(dW[:,k]**2-dt))[:,None]
        Jl  = el*Jl + gX[:,None]*xi[:,k,:] + mil
        X   = x0 + (Hl+Jl)@wt
    return X

# ═══════════════════════════════════════════════════════════════════════════
# EXP 1 — SOE APPROXIMATION QUALITY
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("Exp 1: SOE approximation quality")
print("=" * 60)
Nv = [4,6,8,10,12,15,18,21,25,30]
dt_soe = T/256
e_gl  = {0.1:[], 0.4:[]}
e_nn  = {0.1:[], 0.4:[]}
for hh in [0.1, 0.4]:
    for N in Nv:
        nd1,wt1 = soe_gl(hh,N)
        nd2,wt2 = soe_nnls(hh,N,dt_soe,T)
        e_gl[hh].append(soe_err(hh,nd1,wt1,dt_soe,T))
        e_nn[hh].append(soe_err(hh,nd2,wt2,dt_soe,T))
    print(f"  H={hh}: GL N=10 err={e_gl[hh][3]:.2e}  NNLS N=10 err={e_nn[hh][3]:.2e}")

# ═══════════════════════════════════════════════════════════════════════════
# EXP 2 — STRONG CONVERGENCE
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Exp 2: Strong convergence  (M=200, n_ref=2048, N_soe=25)")
print("=" * 60)
N_SOE=25;  M_SC=200;  N_REF=2048;  NC=[16,32,64,128,256,512]
nd_sc, wt_sc = soe_gl(H, N_SOE)
rng = np.random.default_rng(42)
dWr, xir = gen_inc(nd_sc, T/N_REF, M_SC, N_REF, rng)
Xref = milstein(nd_sc, wt_sc, dWr, xir, T/N_REF, X0, f, g, gp)
ee, em = [], []
for nc in NC:
    k = int(np.log2(N_REF//nc))
    dWc, xic, dtc = coarsen_k(dWr, xir, nd_sc, T/N_REF, k)
    Xe = euler(nd_sc,wt_sc,dWc,xic,dtc,X0,f,g,gp)
    Xm = milstein(nd_sc,wt_sc,dWc,xic,dtc,X0,f,g,gp)
    ee.append(np.sqrt(np.mean((Xe-Xref)**2)))
    em.append(np.sqrt(np.mean((Xm-Xref)**2)))
    print(f"  n={nc:>4d}  Euler={ee[-1]:.4f}  Milstein={em[-1]:.4f}")
dts_sc = T/np.array(NC);  ee=np.array(ee);  em=np.array(em)
# Fit only on asymptotic regime (finer half)
half = len(NC)//2
se = np.polyfit(np.log(dts_sc[half:]), np.log(ee[half:]), 1)[0]
sm = np.polyfit(np.log(dts_sc[half:]), np.log(em[half:]), 1)[0]
print(f"\n  Asymptotic slopes (fine half): Euler={se:.3f}  Milstein={sm:.3f}")
print(f"  Theory:                        Euler=0.5         Milstein=1.0")

# ═══════════════════════════════════════════════════════════════════════════
# EXP 3 — MLMC LEVEL VARIANCE
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Exp 3: MLMC level variance  (M=600, L=7, phi=ATM call)")
print("=" * 60)
L_MAX=7; n0=4; M_ML=600
nd_ml, wt_ml = soe_gl(H, N_SOE)
phi = lambda x: np.maximum(x-X0, 0.0)
rng_ml = np.random.default_rng(123)
dts_ml=[]; ve=[]; vm=[]
for ell in range(1, L_MAX+1):
    nf=n0*2**ell; dtf=T/nf
    dts_ml.append(dtf)
    dWf, xif = gen_inc(nd_ml, dtf, M_ML, nf, rng_ml)
    dWc, xic = coarsen(dWf, xif, nd_ml, dtf);  dtc=dtf*2
    Xfe=euler(nd_ml,wt_ml,dWf,xif,dtf,X0,f,g,gp)
    Xce=euler(nd_ml,wt_ml,dWc,xic,dtc,X0,f,g,gp)
    Xfm=milstein(nd_ml,wt_ml,dWf,xif,dtf,X0,f,g,gp)
    Xcm=milstein(nd_ml,wt_ml,dWc,xic,dtc,X0,f,g,gp)
    de=phi(Xfe)-phi(Xce);  dm=phi(Xfm)-phi(Xcm)
    ve.append(np.var(de,ddof=1));  vm.append(np.var(dm,ddof=1))
    print(f"  ℓ={ell}  δt={dtf:.4f}  Var_E={ve[-1]:.3e}  Var_M={vm[-1]:.3e}  "
          f"ratio_E={ve[-2]/ve[-1]:.2f}  ratio_M={vm[-2]/vm[-1]:.2f}" if ell>1
          else f"  ℓ={ell}  δt={dtf:.4f}  Var_E={ve[-1]:.3e}  Var_M={vm[-1]:.3e}")
dts_ml=np.array(dts_ml); ve=np.array(ve); vm=np.array(vm)
# Asymptotic slope from fine 4 levels
asi = -3
sve = np.polyfit(np.log(dts_ml[asi:]), np.log(ve[asi:]), 1)[0]
svm = np.polyfit(np.log(dts_ml[asi:]), np.log(vm[asi:]), 1)[0]
print(f"\n  Asymptotic var slopes (ℓ≥5): Euler={sve:.3f}  Milstein={svm:.3f}")
print(f"  Theory:                       Euler=1.0         Milstein=2.0")

# ═══════════════════════════════════════════════════════════════════════════
# EXP 4 — OPTION PRICING: GL vs NNLS vs RL-fBS closed form
#   Model:  X_T = ∫_0^T (T-s)^{H-1/2} dW_s ~ N(0, T^{2H}/(2H))
#   S_T = S0·exp(rT - ½σ²·V_H + σ·X_T),  V_H = T^{2H}/(2H)
#   RL-fBS call:  C = S0·Φ(d+) − K·e^{−rT}·Φ(d−)
#   d± = [log(S0/K)+rT ± ½V_H·σ²] / (σ·√V_H)
#   Note: H=0.5 excluded — GL needs α=-(H+½)>-1, so H<0.5 only.
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Exp 4: Option pricing  GL vs NNLS vs RL-fBS (H<0.5 only)")
print("=" * 60)
S0op,Kop,Rop,Sig,Top = 100.0,100.0,0.05,0.2,0.5
Hops = [0.1,0.2,0.3,0.4];  Nops = [5,10,20];  nstep=128;  Mop=8000
f0=lambda x:np.zeros_like(x); g1=lambda x:np.ones_like(x); gp0=lambda x:np.zeros_like(x)

def rlfbs(S0,K,r,s,T,Hv):
    vH2=s**2*T**(2*Hv)/(2*Hv); vH=np.sqrt(vH2)
    dp=(np.log(S0/K)+r*T+0.5*vH2)/vH; dm=dp-vH
    return S0*ndtr(dp)-K*np.exp(-r*T)*ndtr(dm)

def mc_op(nd,wt,Hv,rng_):
    dt=Top/nstep
    dW_,xi_ = gen_inc(nd,dt,Mop,nstep,rng_)
    XT = euler(nd,wt,dW_,xi_,dt,0.0,f0,g1,gp0)
    ST = S0op*np.exp(Rop*Top - 0.5*Sig**2*Top**(2*Hv)/(2*Hv) + Sig*XT)
    pay = np.maximum(ST-Kop,0)*np.exp(-Rop*Top)
    return float(np.mean(pay)), float(np.std(pay,ddof=1)/np.sqrt(Mop))

CFs = [rlfbs(S0op,Kop,Rop,Sig,Top,hv) for hv in Hops]
# Tables for each N
mc_gl_tab = np.zeros((len(Hops),len(Nops)))
mc_nn_tab = np.zeros_like(mc_gl_tab)
se_gl_tab = np.zeros_like(mc_gl_tab)
se_nn_tab = np.zeros_like(mc_gl_tab)

for j,Nop in enumerate(Nops):
    print(f"\n  ── N_SOE = {Nop} ──")
    print(f"  {'H':>4}  {'GL':>8}  {'NNLS':>8}  {'CF':>8}  {'GL|b|/SE':>9}  {'NNLS|b|/SE':>11}")
    for i,hv in enumerate(Hops):
        nd1,wt1=soe_gl(hv,Nop)
        nd2,wt2=soe_nnls(hv,Nop,Top/nstep,Top)
        mc1,s1=mc_op(nd1,wt1,hv,np.random.default_rng(77+j*100+i))
        mc2,s2=mc_op(nd2,wt2,hv,np.random.default_rng(77+j*100+i+50))
        mc_gl_tab[i,j]=mc1; se_gl_tab[i,j]=s1
        mc_nn_tab[i,j]=mc2; se_nn_tab[i,j]=s2
        cf=CFs[i]
        print(f"  {hv:.1f}  {mc1:>8.3f}  {mc2:>8.3f}  {cf:>8.3f}  "
              f"{abs(mc1-cf)/s1:>9.2f}  {abs(mc2-cf)/s2:>11.2f}")

# ═══════════════════════════════════════════════════════════════════════════
# EXP 5 — TIMING
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Exp 5: Wall time per path vs N_SOE  (n=256, M=500)")
print("=" * 60)
Nv_t=[4,6,8,10,12,15,18,20,25,30]; nstep_t=256; Mt=500; dt_t=T/nstep_t
t_gl=[]; t_nn=[]; err_gl_t=[]; err_nn_t=[]
rng0=np.random.default_rng(0); rng1=np.random.default_rng(1)
for Nv_ in Nv_t:
    nd1,wt1=soe_gl(H,Nv_);   nd2,wt2=soe_nnls(H,Nv_,dt_t,T)
    dW_,xi1=gen_inc(nd1,dt_t,Mt,nstep_t,rng0); _,xi2=gen_inc(nd2,dt_t,Mt,nstep_t,rng1)
    t0=time.perf_counter(); milstein(nd1,wt1,dW_,xi1,dt_t,X0,f,g,gp); t_gl.append(time.perf_counter()-t0)
    t0=time.perf_counter(); milstein(nd2,wt2,dW_,xi2,dt_t,X0,f,g,gp); t_nn.append(time.perf_counter()-t0)
    err_gl_t.append(soe_err(H,nd1,wt1,dt_t,T));  err_nn_t.append(soe_err(H,nd2,wt2,dt_t,T))
    print(f"  N={Nv_:>2d}  GL {t_gl[-1]*1e3/Mt:.3f}ms (err={err_gl_t[-1]:.1e})  "
          f"NNLS {t_nn[-1]*1e3/Mt:.3f}ms (err={err_nn_t[-1]:.1e})")
t_gl=np.array(t_gl)/Mt; t_nn=np.array(t_nn)/Mt

# ═══════════════════════════════════════════════════════════════════════════
# FIGURES
# ═══════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 14))
gs  = gridspec.GridSpec(3,2, hspace=0.45, wspace=0.32)

# ── Fig 1: SOE error ───────────────────────────────────────────────────────
for idx,(hh,ttl) in enumerate([(0.1,r'$H=0.1$ (rough)'),(0.4,r'$H=0.4$')]):
    ax=fig.add_subplot(gs[0,idx])
    ax.semilogy(Nv, e_gl[hh], 'o-', color=C[0], label='Gauss–Laguerre (paper)')
    ax.semilogy(Nv, e_nn[hh], 's--',color=C[1], label='Log-space NNLS (proposed)')
    ax.set_xlabel('SOE terms $N$'); ax.set_ylabel('Sup rel. error')
    ax.set_title(f'SOE Quality — {ttl}'); ax.legend(); ax.grid(alpha=0.3)
    ratio10 = e_gl[hh][3]/e_nn[hh][3]
    ax.text(0.6,0.7,f'×{ratio10:.0f} at N=10',transform=ax.transAxes,fontsize=9,
            bbox=dict(boxstyle='round',facecolor='lightyellow',alpha=0.8))

# ── Fig 2: Strong convergence ──────────────────────────────────────────────
ax=fig.add_subplot(gs[1,0])
ax.loglog(dts_sc, ee,'o-', color=C[0], label=f'Euler  (slope={se:.2f})')
ax.loglog(dts_sc, em,'s--',color=C[1], label=f'Milstein-ETD2  (slope={sm:.2f})')
d0=dts_sc[-1]
ax.loglog(dts_sc, ee[-1]*(dts_sc/d0)**0.5,'k:', lw=1.2, label=r'$O(\delta t^{1/2})$')
ax.loglog(dts_sc, em[-1]*(dts_sc/d0)**1.0,'k--',lw=1.2, label=r'$O(\delta t)$')
ax.set_xlabel(r'Step size $\delta t$')
ax.set_ylabel(r'$\mathbb{E}[|X_T^n-X_T^{\rm ref}|^2]^{1/2}$')
ax.set_title(r'Strong Convergence  ($H=0.1$)')
ax.legend(fontsize=8); ax.grid(alpha=0.3, which='both')

# ── Fig 3: MLMC variance ───────────────────────────────────────────────────
ax=fig.add_subplot(gs[1,1])
ax.loglog(dts_ml, ve,'o-', color=C[0], label=f'Euler coupling  (slope={sve:.2f})')
ax.loglog(dts_ml, vm,'s--',color=C[1], label=f'Milstein coupling  (slope={svm:.2f})')
d0v=dts_ml[-1]
ax.loglog(dts_ml, ve[-1]*(dts_ml/d0v)**1.0,'k:', lw=1.2, label=r'$O(\delta t)$')
ax.loglog(dts_ml, vm[-1]*(dts_ml/d0v)**2.0,'k--',lw=1.2, label=r'$O(\delta t^2)$')
ax.set_xlabel(r'Fine step $\delta t_\ell$')
ax.set_ylabel(r'${\rm Var}[\phi(X_T^f)-\phi(X_T^c)]$')
ax.set_title(r'MLMC Level Variance  ($H=0.1$, $\phi=$ ATM call)')
ax.legend(fontsize=8); ax.grid(alpha=0.3, which='both')

# ── Fig 4: Option pricing ─────────────────────────────────────────────────
ax=fig.add_subplot(gs[2,0])
x_pos=np.arange(len(Hops)); w=0.25
for j,Nop in enumerate(Nops):
    offset = (j - 1)*w
    ax.bar(x_pos+offset, mc_nn_tab[:,j], w, color=C[j], alpha=0.75,
           label=f'NNLS N={Nop}')
ax.bar(x_pos+1.5*w, CFs, w, color='black', alpha=0.6, label='RL-fBS closed form')
ax.set_xticks(x_pos+0.25); ax.set_xticklabels([f'H={h}' for h in Hops])
ax.set_ylabel('Call price');  ax.set_title(r'NNLS vs RL-fBS  ($S_0=K=100,\,\sigma=0.2,\,T=0.5$)')
ax.legend(fontsize=8); ax.grid(axis='y',alpha=0.3)

# Inset: show GL bias at H=0.1 across N
axin = ax.inset_axes([0.55, 0.55, 0.42, 0.40])
axin.semilogy(Nops, np.abs(mc_gl_tab[0,:]-CFs[0])/se_gl_tab[0,:],
              'o-', color=C[0], label='GL')
axin.semilogy(Nops, np.abs(mc_nn_tab[0,:]-CFs[0])/se_nn_tab[0,:],
              's--',color=C[1], label='NNLS')
axin.axhline(2, color='gray', ls=':', lw=1)
axin.set_xlabel('N',fontsize=8); axin.set_ylabel('|bias|/SE',fontsize=8)
axin.set_title('H=0.1 bias',fontsize=8); axin.legend(fontsize=7)
axin.tick_params(labelsize=7); axin.set_xticks(Nops)

# ── Fig 5: Timing ─────────────────────────────────────────────────────────
ax=fig.add_subplot(gs[2,1])
ax.plot(Nv_t, t_gl*1e3,'o-', color=C[0], label='Gauss–Laguerre')
ax.plot(Nv_t, t_nn*1e3,'s--',color=C[1], label='Log-space NNLS')
ax.set_xlabel('SOE terms $N$'); ax.set_ylabel('CPU time per path (ms)')
ax.set_title(f'Wall Time vs $N$  ($n=256$ steps)')
ax.legend(); ax.grid(alpha=0.3)
ax2t=ax.twinx()
ax2t.semilogy(Nv_t, err_gl_t,'o:', color=C[0], alpha=0.4, ms=5)
ax2t.semilogy(Nv_t, err_nn_t,'s:', color=C[1], alpha=0.4, ms=5)
ax2t.set_ylabel('SOE rel. error (dashed)', color='gray', fontsize=9)
ax2t.tick_params(labelcolor='gray')

fig.suptitle(
    r'Markovian SOE Simulation of Rough Volterra SDEs  —  '
    r'$f(x)=-\alpha x$,  $g(x)=\nu(1+\beta x)$,  $H=0.1$',
    fontsize=13, y=1.01)

plt.savefig('fbm_experiments.pdf', bbox_inches='tight')
plt.savefig('fbm_experiments.png', bbox_inches='tight', dpi=150)
print("\n✓ Figure saved.")

# ── Summary ────────────────────────────────────────────────────────────────
print("\n" + "═"*60)
print("SUMMARY")
print("═"*60)
print(f"  Strong convergence:  Euler={se:.3f} (theory 0.5)  Milstein={sm:.3f} (theory 1.0)")
print(f"  MLMC var (asymp.):   Euler={sve:.3f} (theory 1.0)  Milstein={svm:.3f} (theory 2.0)")
print(f"  SOE error at N=20:   GL={e_gl[0.1][7]:.1e}  NNLS={e_nn[0.1][7]:.1e}  (H=0.1)")
print(f"  Option pricing H=0.1, N=20:  GL |b|/SE={abs(mc_gl_tab[0,2]-CFs[0])/se_gl_tab[0,2]:.1f}  "
      f"NNLS |b|/SE={abs(mc_nn_tab[0,2]-CFs[0])/se_nn_tab[0,2]:.2f}")
