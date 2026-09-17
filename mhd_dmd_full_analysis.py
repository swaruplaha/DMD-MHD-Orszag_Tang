"""
mhd_dmd_full_analysis.py
=========================
Comprehensive, single-file Dynamic Mode Decomposition (DMD) analysis of the
Orszag-Tang vortex in 2D incompressible MHD.

This file unifies three previously separate scripts into one uniform pipeline,
removing the duplicated scaffolding (imports, plotting style, colour palette,
time-window definitions, and helper functions) that each script repeated. The
core methodology, the DMD algorithm, and all mathematics are unchanged; the
three formerly top-level script blocks are simply wrapped into functions that
are orchestrated from a single ``main()``.

Companion to:  mhd_orszag_tang.py  (DNS solver + snapshot generator)

Scope
-----
This script deliberately uses ONLY standard DMD (pydmd.DMD). The aim is not
to showcase DMD variants, but to extract physical interpretation from the
flow: how many active degrees of freedom does the system have, how does its
dominant spatial structure change across the dissipation cycle, and where
does a compact modal description break down. Three physically motivated
time windows are used throughout:

    Early       t in [0.00, 0.60]   before current-sheet onset
    Transition  t in [0.60, 1.40]   current-sheet formation, dissipation peak
    Late        t in [1.40, 2.50]   decaying turbulence

Figures produced
----------------
  Per-stage analysis (standard DMD)
    F1  DNS field snapshots (ω, j, A) at six times spanning the run
    F2  Global energy budget: ε(t), E^v/E^m/E^T(t), enstrophies — stage-annotated
    F3  Singular value spectrum per stage  →  active degrees of freedom
    F4  Leading DMD mode (ω and j components) for each of the three stages
    F5  DMD eigenvalue spectrum per stage  →  oscillatory vs. dissipative regime
    F6  Reconstruction error vs. rank per stage, plus field fidelity at t≈1

  Fluid-magnetic coupling
    A   Spatial coupling inside a DMD mode: ω_z and J_z components of the same
        joint mode side-by-side, plus a pixel-by-pixel scatter and a 1-D
        transect, for each of the three stages.
    B   Dominant mode amplitude vs. global dissipation: leading per-stage |b_i|
        as a bar chart against ε(t), with the excitation amplitude of the
        transition-window dominant mode projected onto every snapshot. Shows
        that the transition-window mode is the physical engine of the
        dissipation peak.

  Proof of coupling
    P   Rigorous proof that the stacked [ω_z; j_z] observable genuinely exploits
        the fluid-magnetic coupling rather than treating two independent fields
        that merely share a matrix row.  Three arguments in one figure:
          Panel A  Leave-one-out (LOO) cross-prediction: train joint DMD on
                   all-but-one snapshot; given ONLY ω at the held-out snapshot,
                   predict j via the joint mode basis. Compared against a
                   time-shuffled control (breaks the causal pairing) and a null
                   model (mean training j). Correct pairing gives ~99% lower
                   error than the shuffled control in every window.
          Panel B  Per-snapshot ratio (shuffled error / joint error). Values
                   >> 1 mean the temporal pairing is essential for prediction.
          Panel C  Geometric proof via principal angles between the ω-subspace
                   (top half of the joint mode matrix) and the j-subspace
                   (bottom half). Small angles => geometrically aligned.

All figures are saved as PDF and PNG.

Usage
-----
  python mhd_dmd_full_analysis.py          # run DNS, then DMD + coupling + proof
  python mhd_dmd_full_analysis.py --load   # skip DNS, load existing snapshots.npz

Dependencies: numpy, matplotlib, scipy, pydmd
"""

# ──────────────────────────────────────────────────────────────────
# IMPORTS  (single consolidated set for the whole pipeline)
# ──────────────────────────────────────────────────────────────────
import argparse
import warnings

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm
from scipy.linalg import svd as scipy_svd

from pydmd import DMD

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────
# PLOT STYLE  (single rcParams block)
# ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 600,

    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 18,

    "axes.titlesize": 14,
    "axes.labelsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,

    "legend.framealpha": 0.8,

    "axes.linewidth": 0.6,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.3,

    "lines.linewidth": 1.0,
})

# ──────────────────────────────────────────────────────────────────
# COLOURS  (single palette; STAGE_C kept as an alias for back-compat
#           with the coupling/proof blocks, which used that name)
# ──────────────────────────────────────────────────────────────────
CK    = "#3B6FD4"   # kinetic / vorticity / Early
CM    = "#C84B31"   # magnetic / current  / Transition
CT    = "#2E2E2E"   # total / neutral
CGY   = "black"
CLATE = "#1A7A4A"   # Late

CMAP_DIV = "RdBu_r"

# Consistent per-stage colours used in every figure
STAGE_COLOURS = {"Early": CK, "Transition": CM, "Late": CLATE}
STAGE_C = STAGE_COLOURS   # alias (coupling / proof blocks referred to STAGE_C)

# ──────────────────────────────────────────────────────────────────
# DNS PARAMETERS  (must match mhd_orszag_tang.py)
# ──────────────────────────────────────────────────────────────────
N          = 512
Lx         = 2.0 * np.pi
nu         = 0.02
eta        = 0.02
T_END      = 2.5
CFL        = 0.40
DT_MAX     = 4e-3
AMP        = 2.0

DT_SNAP    = 0.02
DIAG_EVERY = 10

WIN_EARLY  = (0.00, 0.60)
WIN_TRANS  = (0.60, 1.40)
WIN_LATE   = (1.40, 2.50)
WINDOWS    = {"Early": WIN_EARLY, "Transition": WIN_TRANS, "Late": WIN_LATE}

RANK_SWEEP     = [2, 5, 10, 20, 30]
DMD_RANK_STAGE = 20      # rank used for per-stage mode / eigenvalue figures
DMD_RANK_COUP  = 20      # rank used for the coupling figures (A / B)
DMD_RANK_PROOF = 20       # rank used for the proof-of-coupling (LOO / angles)
RNG_SEED_PROOF = 99      # rng seed for the proof-of-coupling experiment

# ──────────────────────────────────────────────────────────────────
# GRID  (spectral wavenumbers + 2/3-rule dealiasing mask)
# ──────────────────────────────────────────────────────────────────
x  = np.linspace(0.0, Lx, N, endpoint=False)
y  = np.linspace(0.0, Lx, N, endpoint=False)
X_grid, Y_grid = np.meshgrid(x, y)
dx = Lx / N

kx_arr = np.fft.fftfreq(N, d=1.0 / N).astype(float)
ky_arr = np.fft.fftfreq(N, d=1.0 / N).astype(float)
KX, KY = np.meshgrid(kx_arr, ky_arr)
K2      = KX**2 + KY**2
K2[0, 0] = 1.0
DEALIAS = ((np.abs(KX) < N / 3) & (np.abs(KY) < N / 3)).astype(float)


# ══════════════════════════════════════════════════════════════════
# DNS ENGINE  (identical physics to mhd_orszag_tang.py)
# ══════════════════════════════════════════════════════════════════

def _project(fx_h, fy_h):
    kf = KX * fx_h + KY * fy_h
    fx_h = fx_h - KX * (kf / K2)
    fy_h = fy_h - KY * (kf / K2)
    fx_h[0, 0] = 0.0
    fy_h[0, 0] = 0.0
    return fx_h, fy_h

def _rhs(ux_h, uy_h, Bx_h, By_h):
    ux = np.real(np.fft.ifft2(ux_h)); uy = np.real(np.fft.ifft2(uy_h))
    Bx = np.real(np.fft.ifft2(Bx_h)); By = np.real(np.fft.ifft2(By_h))
    def Dx(f): return np.real(np.fft.ifft2(1j * KX * f))
    def Dy(f): return np.real(np.fft.ifft2(1j * KY * f))
    NLux = -(ux*Dx(ux_h)+uy*Dy(ux_h)) + (Bx*Dx(Bx_h)+By*Dy(Bx_h))
    NLuy = -(ux*Dx(uy_h)+uy*Dy(uy_h)) + (Bx*Dx(By_h)+By*Dy(By_h))
    NLBx = -(ux*Dx(Bx_h)+uy*Dy(Bx_h)) + (Bx*Dx(ux_h)+By*Dy(ux_h))
    NLBy = -(ux*Dx(By_h)+uy*Dy(By_h)) + (Bx*Dx(uy_h)+By*Dy(uy_h))
    NLux_h, NLuy_h = _project(np.fft.fft2(NLux)*DEALIAS, np.fft.fft2(NLuy)*DEALIAS)
    NLBx_h, NLBy_h = _project(np.fft.fft2(NLBx)*DEALIAS, np.fft.fft2(NLBy)*DEALIAS)
    return (-nu*K2*ux_h+NLux_h, -nu*K2*uy_h+NLuy_h,
            -eta*K2*Bx_h+NLBx_h, -eta*K2*By_h+NLBy_h)

def _rk4(ux_h, uy_h, Bx_h, By_h, dt):
    k1 = _rhs(ux_h, uy_h, Bx_h, By_h)
    s2 = tuple(f + 0.5*dt*k for f, k in zip((ux_h,uy_h,Bx_h,By_h), k1))
    k2 = _rhs(*s2)
    s3 = tuple(f + 0.5*dt*k for f, k in zip((ux_h,uy_h,Bx_h,By_h), k2))
    k3 = _rhs(*s3)
    s4 = tuple(f + dt*k     for f, k in zip((ux_h,uy_h,Bx_h,By_h), k3))
    k4 = _rhs(*s4)
    ux_h = ux_h + (dt/6)*(k1[0]+2*k2[0]+2*k3[0]+k4[0])
    uy_h = uy_h + (dt/6)*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
    Bx_h = Bx_h + (dt/6)*(k1[2]+2*k2[2]+2*k3[2]+k4[2])
    By_h = By_h + (dt/6)*(k1[3]+2*k2[3]+2*k3[3]+k4[3])
    for f_h in (ux_h, uy_h, Bx_h, By_h):
        f_h *= DEALIAS
    ux_h, uy_h = _project(ux_h, uy_h)
    Bx_h, By_h = _project(Bx_h, By_h)
    return ux_h, uy_h, Bx_h, By_h

def _fields(ux_h, uy_h, Bx_h, By_h):
    omz_h = 1j*KX*uy_h - 1j*KY*ux_h
    Jz_h  = 1j*KX*By_h - 1j*KY*Bx_h
    A_h   = Jz_h / K2;  A_h[0,0] = 0.0
    omz = np.real(np.fft.ifft2(omz_h))
    Jz  = np.real(np.fft.ifft2(Jz_h))
    A   = np.real(np.fft.ifft2(A_h))
    return omz, Jz, A

def _diag(ux_h, uy_h, Bx_h, By_h):
    omz_h = 1j*KX*uy_h - 1j*KY*ux_h
    Jz_h  = 1j*KX*By_h - 1j*KY*Bx_h
    KE  = 0.5*(np.sum(np.abs(ux_h)**2)+np.sum(np.abs(uy_h)**2))/N**4
    ME  = 0.5*(np.sum(np.abs(Bx_h)**2)+np.sum(np.abs(By_h)**2))/N**4
    eps = nu*np.sum(np.abs(omz_h)**2)/N**4 + eta*np.sum(np.abs(Jz_h)**2)/N**4
    Ou  = 0.5*np.sum(np.abs(omz_h)**2)/N**4
    Om  = 0.5*np.sum(np.abs(Jz_h)**2)/N**4
    return KE, ME, eps, Ou, Om


def run_dns():
    """Run DNS and collect snapshots at DT_SNAP intervals."""
    print("=" * 62)
    print(f"  Running DNS  N={N}  nu=eta={nu}  T={T_END}  dt_snap={DT_SNAP}")
    print("=" * 62)

    ux_h = np.fft.fft2(AMP * (-np.sin(Y_grid))) * DEALIAS
    uy_h = np.fft.fft2(AMP *   np.sin(X_grid))  * DEALIAS
    Bx_h = np.fft.fft2(AMP * (-np.sin(Y_grid))) * DEALIAS
    By_h = np.fft.fft2(AMP *   np.sin(2*X_grid))* DEALIAS
    ux_h, uy_h = _project(ux_h, uy_h)
    Bx_h, By_h = _project(Bx_h, By_h)

    t            = 0.0
    t_next_snap  = 0.0
    snap_t       = []
    snap_omz     = []
    snap_Jz      = []
    snap_A       = []
    ts_t = []; ts_KE = []; ts_ME = []; ts_eps = []
    ts_Ou = []; ts_Om = []
    step = 0

    while t < T_END - 1e-14:
        ux_p = np.real(np.fft.ifft2(ux_h))
        uy_p = np.real(np.fft.ifft2(uy_h))
        Bx_p = np.real(np.fft.ifft2(Bx_h))
        By_p = np.real(np.fft.ifft2(By_h))
        spd  = np.sqrt(ux_p**2+uy_p**2) + np.sqrt(Bx_p**2+By_p**2)
        dt   = min(DT_MAX, CFL*dx/max(spd.max(), 1e-12), T_END-t,
                   t_next_snap - t + 1e-14)
        dt   = max(dt, 1e-8)

        ux_h, uy_h, Bx_h, By_h = _rk4(ux_h, uy_h, Bx_h, By_h, dt)
        t   += dt
        step += 1

        if step % DIAG_EVERY == 0:
            KE, ME, eps, Ou, Om = _diag(ux_h, uy_h, Bx_h, By_h)
            ts_t.append(t);   ts_KE.append(KE);  ts_ME.append(ME)
            ts_eps.append(eps); ts_Ou.append(Ou); ts_Om.append(Om)

        if t >= t_next_snap - 1e-12:
            omz, Jz, A = _fields(ux_h, uy_h, Bx_h, By_h)
            snap_t.append(t)
            snap_omz.append(omz.ravel())
            snap_Jz.append(Jz.ravel())
            snap_A.append(A.ravel())
            t_next_snap += DT_SNAP
            if len(snap_t) % 20 == 0:
                KE, ME, eps, *_ = _diag(ux_h, uy_h, Bx_h, By_h)
                print(f"  t={t:.3f}  KE={KE:.4f}  ME={ME:.4f}"
                      f"  eps={eps:.4f}  snaps={len(snap_t)}")

    snap_t   = np.asarray(snap_t)
    snap_omz = np.stack(snap_omz, axis=1)
    snap_Jz  = np.stack(snap_Jz,  axis=1)
    snap_A   = np.stack(snap_A,   axis=1)

    ts = dict(t=np.asarray(ts_t), KE=np.asarray(ts_KE),
              ME=np.asarray(ts_ME), eps=np.asarray(ts_eps),
              Ou=np.asarray(ts_Ou), Om=np.asarray(ts_Om))

    np.savez_compressed("snapshots.npz",
                        t=snap_t, omz=snap_omz, Jz=snap_Jz, A=snap_A,
                        ts_t=ts["t"], ts_KE=ts["KE"], ts_ME=ts["ME"],
                        ts_eps=ts["eps"], ts_Ou=ts["Ou"], ts_Om=ts["Om"])

    print(f"\n  Snapshots saved: {snap_omz.shape[1]} frames  "
          f"({snap_omz.shape[0]} DOF each)")
    print(f"  eps_peak = {ts['eps'].max():.4f} at "
          f"t = {ts['t'][ts['eps'].argmax()]:.4f}")
    return snap_t, snap_omz, snap_Jz, snap_A, ts


def load_snapshots():
    d = np.load("snapshots.npz")
    ts = dict(t=d["ts_t"], KE=d["ts_KE"], ME=d["ts_ME"],
              eps=d["ts_eps"], Ou=d["ts_Ou"], Om=d["ts_Om"])
    print(f"  Loaded {d['omz'].shape[1]} snapshots from snapshots.npz")
    return d["t"], d["omz"], d["Jz"], d["A"], ts


# ══════════════════════════════════════════════════════════════════
# SHARED HELPERS  (single definition of each; short-name aliases kept
#                  so the coupling / proof blocks read unchanged)
# ══════════════════════════════════════════════════════════════════

def _sym_lim(arr, pct=99.5):
    return max(float(np.percentile(np.abs(arr), pct)), 1e-6)

def _ax(ax, xlabel="t", ylabel="", title="", grid=True):
    ax.set_xlabel(xlabel, labelpad=3)
    if ylabel: ax.set_ylabel(ylabel, labelpad=4)
    if title:  ax.set_title(title, pad=4)
    if grid:   ax.grid(True, ls="--")
    ax.spines[["top", "right"]].set_visible(False)

def _ax_style(ax, xlabel="", ylabel="", title=""):
    """Lightweight axis styler (no default xlabel / grid) used by coupling figs."""
    if xlabel: ax.set_xlabel(xlabel, labelpad=3)
    if ylabel: ax.set_ylabel(ylabel, labelpad=4)
    if title:  ax.set_title(title, pad=4)
    ax.spines[["top", "right"]].set_visible(False)

def _annotate_windows(ax, alpha=0.10):
    for name, (t0, t1) in WINDOWS.items():
        ax.axvspan(t0, t1, alpha=alpha, color=STAGE_COLOURS[name],
                   label=f"{name} window")

def _window_mask(snap_t, t0, t1):
    return (snap_t >= t0) & (snap_t <= t1)

# Alias: the coupling / proof blocks used the shorter name _mask
_mask = _window_mask

def _obs_matrix(omz, Jz):
    """Stack ω and j into the DMD state vector: X ∈ R^{2N², m}."""
    return np.vstack([omz, Jz])

# Alias: the coupling block used the shorter name _obs
_obs = _obs_matrix

def _recon_error(dns, recon):
    diff = np.linalg.norm(dns - recon.real, "fro")
    base = np.linalg.norm(dns, "fro")
    return diff / base if base > 0 else np.nan

def _singular_values(X):
    _, s, _ = scipy_svd(X, full_matrices=False)
    return s

def _fit_dmd(X, rank, exact=True):
    dmd = DMD(svd_rank=rank, exact=exact, sorted_eigs="abs")
    dmd.fit(X)
    # FIX: Mutate the existing time dictionaries to scale continuous eigenvalues properly
    dmd.original_time['dt'] = DT_SNAP
    dmd.original_time['tend'] = (X.shape[1] - 1) * DT_SNAP
    dmd.dmd_time['dt'] = DT_SNAP
    dmd.dmd_time['tend'] = (X.shape[1] - 1) * DT_SNAP
    return dmd

def _save(fig, stem):
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.png", bbox_inches="tight")
    print(f"  Saved {stem}.pdf / .png")


# ══════════════════════════════════════════════════════════════════
# FIGURE 1  –  DNS FIELD SNAPSHOTS
# ══════════════════════════════════════════════════════════════════

def fig_dns_snapshots(snap_t, snap_omz, snap_Jz, snap_A, t_show):
    Ns = int(round(snap_omz.shape[0] ** 0.5))
    xs = np.linspace(0.0, Lx, Ns, endpoint=False)
    ys = np.linspace(0.0, Lx, Ns, endpoint=False)

    n_t = len(t_show)
    fig = plt.figure(figsize=(3.5 * n_t, 9.5))
    gs  = gridspec.GridSpec(3, n_t, figure=fig,
                            hspace=0.32, wspace=0.22,
                            left=0.06, right=0.97, top=0.86, bottom=0.05)
    row_labels = [r"$\omega_z$", r"$J_z$", r"$A(x,y)$"]

    for col, tval in enumerate(t_show):
        idx   = np.argmin(np.abs(snap_t - tval))
        t_act = snap_t[idx]

        omz2d = snap_omz[:, idx].reshape(Ns, Ns)
        Jz2d  = snap_Jz[:,  idx].reshape(Ns, Ns)
        A2d   = snap_A[:,   idx].reshape(Ns, Ns)
        fields = [omz2d, Jz2d, None]

        for row in range(3):
            ax = fig.add_subplot(gs[row, col])
            if row < 2:
                lim = _sym_lim(fields[row])
                im  = ax.imshow(fields[row],
                                origin="lower", extent=[0, Lx, 0, Lx],
                                cmap=CMAP_DIV,
                                norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),
                                interpolation="bilinear")
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            else:
                ax.contour(xs, ys, A2d, levels=20,
                           colors=["#2C4A7C"], linewidths=0.6)
                ax.set_xlim(0, Lx); ax.set_ylim(0, Lx)

            if col == 0:
                ax.set_ylabel(row_labels[row], fontsize=16)
            if row == 0:
                ax.set_title(rf"$t = {t_act:.2f}$", fontsize=16)
            ax.set_aspect("equal")
            if row < 2:
                ax.set_xlabel("x")

    fig.suptitle(
        rf"DNS field snapshots  ($N={Ns}$,  $\nu=\eta={nu}$,  amplitude = {AMP})",
        fontsize=14, fontweight = "bold")
    _save(fig, "dmd_F1_dns_snapshots")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════
# FIGURE 2  –  GLOBAL ENERGY BUDGET
# ══════════════════════════════════════════════════════════════════

def fig_global_diag(ts):
    t   = ts["t"]
    KE  = ts["KE"];  ME  = ts["ME"]
    eps = ts["eps"]; Ou  = ts["Ou"]; Om = ts["Om"]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))

    ax = axes[0]
    ax.plot(t, eps, color=CM, lw=2.0)
    _annotate_windows(ax)
    t_peak = t[eps.argmax()]
    ax.axvline(t_peak, color=CM, ls=":", lw=1.0)
    ax.text(t_peak + 0.04, eps.max()*0.95, f"peak t={t_peak:.2f}",
            fontsize=7.5, color=CM)
    _ax(ax, ylabel=r"$\varepsilon(t)=\nu\langle\omega^2\rangle+\eta\langle j^2\rangle$",
        title="Dissipation rate")

    ax = axes[1]
    ax.plot(t, KE,      color=CK, label=r"$E^v$")
    ax.plot(t, ME,      color=CM, label=r"$E^m$")
    ax.plot(t, KE+ME,   color=CT, ls="--", lw=1.2, label=r"$E^T$")
    _annotate_windows(ax)
    _ax(ax, ylabel="Energy", title="Energy evolution")
    ax.legend(fontsize=7)

    ax = axes[2]
    ax.plot(t, Ou, color=CK, label=r"$\Omega^v$")
    ax.plot(t, Om, color=CM, label=r"$\Omega^m$")
    _annotate_windows(ax)
    _ax(ax, ylabel="Enstrophy", title="Kinetic & magnetic enstrophy")
    ax.legend(fontsize=7)

    handles, labs = axes[0].get_legend_handles_labels()
    win_h = [h for h, l in zip(handles, labs) if "window" in l]
    win_l = [l for l in labs if "window" in l]
    if not win_h:
        # window legend lives on axvspan calls without explicit handles capture
        win_h = [mpatches.Patch(color=STAGE_COLOURS[n], alpha=0.3) for n in WINDOWS]
        win_l = [f"{n} window" for n in WINDOWS]
    fig.legend(win_h, win_l, loc="lower center", ncol=3, fontsize=8,
              bbox_to_anchor=(0.5, -0.03))

    fig.suptitle("Global MHD energy budget with DMD analysis windows",
                 fontsize=14, fontweight = "bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    _save(fig, "dmd_F2_global_diag")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════
# FIGURE 3  –  SINGULAR VALUE SPECTRUM PER STAGE
# ══════════════════════════════════════════════════════════════════

def fig_singular_values(snap_t, snap_omz, snap_Jz):
    X_full = _obs_matrix(snap_omz, snap_Jz)
    n_show = 20

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))

    ax = axes[0]
    for name, (t0, t1) in WINDOWS.items():
        Xw = X_full[:, _window_mask(snap_t, t0, t1)]
        s  = _singular_values(Xw)
        r  = np.arange(1, min(n_show, len(s)) + 1)
        ax.semilogy(r, s[:n_show] / s[0], "o-", markersize=3,
                    label=name, color=STAGE_COLOURS[name], lw=1.8)
    _ax(ax, xlabel="Mode index $i$", ylabel=r"$\sigma_i/\sigma_1$",
        title="Singular value decay per stage")
    ax.legend()

    ax = axes[1]
    rows = []
    for name, (t0, t1) in WINDOWS.items():
        Xw = X_full[:, _window_mask(snap_t, t0, t1)]
        s  = _singular_values(Xw)
        cum = np.cumsum(s**2) / np.sum(s**2)
        r   = np.arange(1, min(n_show, len(cum)) + 1)
        ax.plot(r, cum[:n_show], color=STAGE_COLOURS[name], lw=1.8, label=name)
        r90 = int(np.searchsorted(cum, 0.90) + 1)
        r99 = int(np.searchsorted(cum, 0.99) + 1)
        rows.append((name, r90, r99))
    ax.axhline(0.90, color=CGY, ls=":", lw=1.0)
    ax.axhline(0.99, color=CGY, ls="--", lw=1.0)
    _ax(ax, xlabel="Rank $r$", ylabel="Cumulative energy fraction",
        title="Active degrees of freedom per stage")
    ax.legend()

    # Annotate r90/r99 directly on the plot
    txt = "  /  ".join(f"{n}: r90={a}, r99={b}" for n, a, b in rows)
    fig.text(0.5, -0.02, txt, ha="center", fontsize=12, color=CGY)

    fig.suptitle("Singular value structure: how compressible is each stage?",
                 fontsize=14, fontweight = "bold")
    fig.tight_layout()
    _save(fig, "dmd_F3_singular_values")
    plt.close(fig)
    return rows


# ══════════════════════════════════════════════════════════════════
# FIGURE 4  –  LEADING DMD MODE PER STAGE
# ══════════════════════════════════════════════════════════════════

def fig_leading_modes_per_stage(snap_t, snap_omz, snap_Jz):
    X_full = _obs_matrix(snap_omz, snap_Jz)

    fig = plt.figure(figsize=(11.5, 6.4))
    gs  = gridspec.GridSpec(2, 3, figure=fig,
                            hspace=0.32, wspace=0.28,
                            left=0.06, right=0.97, top=0.84, bottom=0.07)
    row_labels = [r"$\omega_z$-component", r"$J_z$-component"]

    for col, (name, (t0, t1)) in enumerate(WINDOWS.items()):
        Xw  = X_full[:, _window_mask(snap_t, t0, t1)]
        r   = min(DMD_RANK_STAGE, Xw.shape[1] - 2)
        dmd = _fit_dmd(Xw, r)
        amps = np.abs(dmd.amplitudes)
        mi   = np.argmax(amps)

        mode = dmd.modes[:, mi]
        half = len(mode) // 2
        Ns   = int(round(half ** 0.5))
        omz_m = np.real(mode[:half]).reshape(Ns, Ns)
        Jz_m  = np.real(mode[half:]).reshape(Ns, Ns)
        fields = [omz_m, Jz_m]

        sigma = dmd.growth_rate[mi]
        freq  = dmd.frequency[mi]

        for row in range(2):
            ax  = fig.add_subplot(gs[row, col])
            lim = _sym_lim(fields[row])
            im  = ax.imshow(fields[row],
                            origin="lower", extent=[0, Lx, 0, Lx],
                            cmap=CMAP_DIV,
                            norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),
                            interpolation="bilinear")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            ax.set_aspect("equal")
            if col == 0:
                ax.set_ylabel(row_labels[row], fontsize=14)
            if row == 0:
                ax.set_title(
                    f"{name}  (r={r})\n"
                    rf"$|b|={amps[mi]:.1f}$  $\sigma={sigma:.2f}$  $f={freq:.3f}$",
                    fontsize=12, color=STAGE_COLOURS[name])
            ax.tick_params(labelsize=7)

    fig.suptitle(
        "Leading DMD mode per stage (highest amplitude $|b_i|$)",
        fontsize=14, fontweight = "bold")
    _save(fig, "dmd_F4_leading_modes_per_stage")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════
# FIGURE 5  –  EIGENVALUE SPECTRUM PER STAGE
# ══════════════════════════════════════════════════════════════════

def fig_eigenspectra_per_stage(snap_t, snap_omz, snap_Jz):
    X_full = _obs_matrix(snap_omz, snap_Jz)
    theta = np.linspace(0, 2*np.pi, 300)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    summary = []

    for ax, (name, (t0, t1)) in zip(axes, WINDOWS.items()):
        Xw  = X_full[:, _window_mask(snap_t, t0, t1)]
        r   = min(DMD_RANK_STAGE, Xw.shape[1] - 2)
        dmd = _fit_dmd(Xw, r)
        eigs = dmd.eigs
        amps = np.abs(dmd.amplitudes)

        ax.plot(np.cos(theta), np.sin(theta), color=CGY, lw=0.9, ls="--")
        sc = ax.scatter(eigs.real, eigs.imag,
                        c=np.log10(amps + 1e-15), cmap="plasma",
                        s=40, zorder=3, edgecolors=STAGE_COLOURS[name],
                        linewidths=0.6)
        plt.colorbar(sc, ax=ax, label=r"$\log_{10}|b_i|$",
                     fraction=0.046, pad=0.04)
        ax.axhline(0, color=CGY, lw=0.5); ax.axvline(0, color=CGY, lw=0.5)
        ax.set_xlabel(r"Re$(\lambda_i)$"); ax.set_ylabel(r"Im$(\lambda_i)$")
        ax.set_title(f"{name}  $t\\in[{t0},{t1}]$", color=STAGE_COLOURS[name], pad=6)
        ax.set_aspect("equal")
        lim = 1.5
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.spines[["top", "right"]].set_visible(False)

        mods = np.abs(eigs)
        dist = np.abs(mods - 1.0)
        n_near = int(np.sum(dist < 0.05))
        ax.text(0.03, 0.04,
                f"r={r}\nmean ||lam|-1| = {dist.mean():.3f}\n"
                f"{n_near}/{r} near unit circle",
                transform=ax.transAxes, fontsize=7.5, va="bottom")
        summary.append((name, r, mods.mean(), dist.mean(), n_near))

    fig.suptitle(
        "DMD eigenvalue spectrum per stage: oscillatory vs. dissipative regime",
        fontsize=14, fontweight = "bold")
    fig.tight_layout()
    _save(fig, "dmd_F5_eigenspectra_per_stage")
    plt.close(fig)
    return summary


# ══════════════════════════════════════════════════════════════════
# FIGURE 6  –  RECONSTRUCTION QUALITY  (error vs rank + field fidelity)
# ══════════════════════════════════════════════════════════════════

def fig_reconstruction_quality(snap_t, snap_omz, snap_Jz, target_t=1.0):
    X_full = _obs_matrix(snap_omz, snap_Jz)
    m      = X_full.shape[1]

    fig = plt.figure(figsize=(13, 11.0))
    gs  = gridspec.GridSpec(3, 3, figure=fig,
                            height_ratios=[1.0, 1.3, 1.3],
                            hspace=0.42, wspace=0.30,
                            left=0.06, right=0.97, top=0.93, bottom=0.05)

    # ── Top row (spans full width): error vs rank per stage ────────
    ax = fig.add_subplot(gs[0, :])
    for name, (t0, t1) in WINDOWS.items():
        Xw   = X_full[:, _window_mask(snap_t, t0, t1)]
        errs = []
        for r in RANK_SWEEP:
            r_use = min(r, Xw.shape[1] - 2, Xw.shape[0] - 1)
            if r_use < 1:
                errs.append(np.nan); continue
            dmd   = _fit_dmd(Xw, r_use)
            recon = dmd.reconstructed_data.real
            n_col = min(recon.shape[1], Xw.shape[1])
            errs.append(_recon_error(Xw[:, :n_col], recon[:, :n_col]))
        ax.semilogy(RANK_SWEEP, errs, "o-", color=STAGE_COLOURS[name],
                    label=name, lw=1.8, markersize=5)
    _ax(ax, xlabel="DMD rank $r$", ylabel="Relative reconstruction error",
        title="Reconstruction error vs. rank, per stage (joint observable)")
    ax.legend()

    # ── Field fidelity: DNS vs DMD(r=5) vs DMD(r=20) at t≈target_t ──
    idx   = np.argmin(np.abs(snap_t - target_t))
    t_act = snap_t[idx]
    Ns    = int(round(snap_omz.shape[0] ** 0.5))
    half_dof = snap_omz.shape[0]

    dns_omz = snap_omz[:, idx].reshape(Ns, Ns)
    dns_Jz  = snap_Jz[:,  idx].reshape(Ns, Ns)

    # Precompute full-trajectory DMD reconstructions once per rank
    recon_by_rank = {}
    for r in (5, 20):
        r_use = min(r, m - 2)
        dmd   = _fit_dmd(X_full, r_use)
        recon_by_rank[r] = (r_use, dmd.reconstructed_data.real)

    # Build the ω_z (row 1) and J_z (row 2) panel data
    #   field_key: (row index, DNS field, reconstruction slice, row label)
    row_specs = [
        (1, dns_omz, slice(0, half_dof),        r"$\omega_z$"),
        (2, dns_Jz,  slice(half_dof, 2*half_dof), r"$J_z$"),
    ]

    for row, dns_field, dof_slice, row_label in row_specs:
        panels = [("DNS", dns_field)]
        for r in (5, 20):
            r_use, recon = recon_by_rank[r]
            if idx < recon.shape[1]:
                recon_field = recon[dof_slice, idx].reshape(Ns, Ns)
                err = np.linalg.norm(dns_field - recon_field) / np.linalg.norm(dns_field)
                panels.append((f"DMD r={r_use}\nerr={err:.3f}", recon_field))
            else:
                panels.append((f"DMD r={r_use}\n(n/a)", None))

        lim = _sym_lim(dns_field)
        for col, (label, field) in enumerate(panels):
            ax = fig.add_subplot(gs[row, col])
            data = dns_field if field is None else field
            im = ax.imshow(data, origin="lower", extent=[0, Lx, 0, Lx],
                           cmap=CMAP_DIV,
                           norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),
                           interpolation="bilinear")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            ax.set_aspect("equal")
            if col == 0:
                title = f"DNS  $t={t_act:.3f}$"
            else:
                title = label
            ax.set_title(title, fontsize=14)
            ax.set_xlabel("x", fontsize = 12)
            if col == 0:
                ax.set_ylabel(f"{row_label}", fontsize=14)
            ax.tick_params(labelsize=8)

    fig.suptitle(
        rf"Reconstruction quality: error convergence and field fidelity at "
        rf"$t\approx{target_t}$ (full-trajectory DMD)",
        fontsize=14,fontweight = "bold")
    _save(fig, "dmd_F6_reconstruction_quality")
    plt.close(fig)

# ══════════════════════════════════════════════════════════════════
# COUPLING ANALYSIS  –  shared per-stage DMD fit for figures A and B
# ══════════════════════════════════════════════════════════════════
#
# For each window we fit standard DMD, take the leading (highest-amplitude)
# mode, split the stacked mode vector into its ω_z and j_z blocks, and record:
#   - the spatial Pearson correlation between the two blocks,
#   - the leading amplitude |b| and the continuous-time frequency / decay rate,
#   - the excitation of that mode projected onto every snapshot of the full
#     trajectory (used to relate the mode to the global dissipation curve).

def compute_stage_results(snap_t, snap_omz, snap_Jz):
    Ns     = int(round(snap_omz.shape[0] ** 0.5))
    X_full = _obs_matrix(snap_omz, snap_Jz)

    stage_results = {}
    for name, (t0, t1) in WINDOWS.items():
        mk  = _window_mask(snap_t, t0, t1)
        Xw  = X_full[:, mk]
        r   = min(DMD_RANK_COUP, Xw.shape[1] - 2)
        dmd = DMD(svd_rank=r, exact=True, sorted_eigs="abs")
        dmd.fit(Xw)
        amps    = np.abs(dmd.amplitudes)
        i_sorted = np.argsort(-amps)

        # Leading mode
        mi      = i_sorted[0]
        phi_raw = dmd.modes[:, mi]
        phi_re  = np.real(phi_raw)
        half    = len(phi_re) // 2
        omz_m   = phi_re[:half].reshape(Ns, Ns)
        Jz_m    = phi_re[half:].reshape(Ns, Ns)

        # Spatial Pearson correlation between ω and j blocks
        omz_flat = omz_m.ravel()
        Jz_flat  = Jz_m.ravel()
        omz_n    = omz_flat - omz_flat.mean()
        Jz_n     = Jz_flat  - Jz_flat.mean()
        denom    = np.linalg.norm(omz_n) * np.linalg.norm(Jz_n)
        pearson  = float(np.dot(omz_n, Jz_n) / denom) if denom > 0 else 0.0

        # Excitation of this mode projected onto every snapshot in full trajectory
        phi_conj  = np.conj(phi_raw)
        phi_norm2 = float(np.dot(phi_conj, phi_raw).real)
        excit     = np.array([
            abs(np.dot(phi_conj, X_full[:, k].astype(complex))) / phi_norm2
            for k in range(X_full.shape[1])
        ], dtype=float)

        stage_results[name] = dict(
            dmd=dmd, amps=amps, mi=mi,
            omz_m=omz_m, Jz_m=Jz_m,
            pearson=pearson,
            excit=excit,
            b_lead=float(amps[mi]),
            freq=float(dmd.frequency[mi]),
            true_sigma=float(np.log(dmd.eigs[mi]).real / (snap_t[1] - snap_t[0])),
            n_snap=Xw.shape[1],
        )
    return stage_results


# ══════════════════════════════════════════════════════════════════
# FIGURE A  –  FLUID-MAGNETIC SPATIAL COUPLING
# ══════════════════════════════════════════════════════════════════
# Layout: 3 columns (one per stage) × 3 rows
#   row 0: ω_z field of leading mode
#   row 1: J_z field of leading mode
#   row 2: scatter  ω_z pixel vs J_z pixel  +  1-D transect
"""

def fig_coupling_spatial(snap_t, snap_omz, snap_Jz, stage_results):
    Ns = int(round(snap_omz.shape[0] ** 0.5))
    xs = np.linspace(0, Lx, Ns, endpoint=False)
    ys = np.linspace(0, Lx, Ns, endpoint=False)

    fig_A = plt.figure(figsize=(13.5, 9.5))

    # Increased top margin for suptitle: top=0.88 (was 0.92)
    gs_A = gridspec.GridSpec(
        3, 3, figure=fig_A,
        hspace=0.42, wspace=0.42,
        left=0.06, right=0.97, top=0.88, bottom=0.06,
    )

    for col, (name, (t0, t1)) in enumerate(WINDOWS.items()):
        res    = stage_results[name]
        omz_m  = res["omz_m"]
        Jz_m   = res["Jz_m"]
        b_lead = res["b_lead"]
        pearson= res["pearson"]
        freq   = res["freq"]
        sigma  = res["true_sigma"]
        c      = STAGE_COLOURS[name]

        # ── Row 0: ω_z field ──────────────────────────────────────
        ax = fig_A.add_subplot(gs_A[0, col])
        lim = _sym_lim(omz_m)
        im  = ax.imshow(omz_m, origin="lower", extent=[0, Lx, 0, Lx],
                        cmap=CMAP_DIV,
                        norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),
                        interpolation="bilinear")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        ax.set_aspect("equal")
        ax.set_title(
            f"{name}  $t\\in[{t0},{t1}]$\n"
            rf"$|b|={b_lead:.0f}$  $f={freq:.3f}$  $\sigma={sigma:.2f}$",
            color=c, fontsize=14)
        if col == 0:
            ax.set_ylabel(r"$\omega_z$-component", fontsize=14)
        ax.tick_params(labelsize=7)

        # ── Row 1: J_z field ──────────────────────────────────────
        ax = fig_A.add_subplot(gs_A[1, col])
        lim = _sym_lim(Jz_m)
        im  = ax.imshow(Jz_m, origin="lower", extent=[0, Lx, 0, Lx],
                        cmap=CMAP_DIV,
                        norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),
                        interpolation="bilinear")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        ax.set_aspect("equal")
        if col == 0:
            ax.set_ylabel(r"$J_z$-component", fontsize=14)
        ax.tick_params(labelsize=7)

        # ── Row 2: scatter + transect ──────────────────────────────
        ax = fig_A.add_subplot(gs_A[2, col])

        # Pixel-by-pixel scatter (subsample to 2000 pts for readability)
        rng  = np.random.default_rng(42)
        npix = omz_m.size
        idx_s = rng.choice(npix, size=min(2000, npix), replace=False)
        omz_flat = omz_m.ravel()[idx_s]
        Jz_flat  = Jz_m.ravel()[idx_s]
        ax.scatter(omz_flat, Jz_flat, s=3, alpha=0.35, color=c, linewidths=0)

        # Regression line
        p = np.polyfit(omz_flat, Jz_flat, 1)
        xl = np.array([omz_flat.min(), omz_flat.max()])
        ax.plot(xl, np.polyval(p, xl), color="k", lw=1.0, ls="--")

        ax.axhline(0, color=CGY, lw=0.5)
        ax.axvline(0, color=CGY, lw=0.5)
        ax.set_xlabel(r"$\omega_z$ (mode)", fontsize=14)
        if col == 0:
            ax.set_ylabel(r"$J_z$ (mode)", fontsize=14)
        ax.set_title(
            rf"Spatial scatter  $r={pearson:+.3f}$",
            fontsize=14)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)

        # Inset: 1-D transect along row through max-|J_z| location
        row_peak = int(np.unravel_index(np.argmax(np.abs(Jz_m)), Jz_m.shape)[0])
        omz_line = omz_m[row_peak, :]
        Jz_line  = Jz_m[row_peak, :]
        # Normalize to common scale for overlay
        omz_sc   = omz_line / (np.max(np.abs(omz_line)) + 1e-30)
        Jz_sc    = Jz_line  / (np.max(np.abs(Jz_line))  + 1e-30)

        # Inset moved to lower-left corner
        ax_in = ax.inset_axes([0.08, 0.08, 0.32, 0.32])
        ax_in.plot(xs, omz_sc, color=CK, lw=1.0, label=r"$\omega_z$")
        ax_in.plot(xs, Jz_sc,  color=CM, lw=1.0, label=r"$J_z$", ls="--")
        ax_in.axhline(0, color=CGY, lw=0.4)
        ax_in.set_title(f"Transect y={ys[row_peak]:.2f}", fontsize=6.5, pad=2)
        ax_in.tick_params(labelsize=5.5)
        ax_in.legend(fontsize=5.5, loc="upper right", handlelength=1.2)
        ax_in.spines[["top", "right"]].set_visible(False)

    # Suptitle raised and given extra space
    fig_A.suptitle(
        r"Fluid–magnetic spatial coupling inside DMD modes: "
        r"$\omega_z$ (top) and $J_z$ (middle) components of the same joint mode",
        fontsize=16,
        y=0.99,
        va="bottom",
    )

    # Optional extra safety against overlap (uncomment if needed):
    # fig_A.tight_layout(rect=[0, 0, 1, 0.95], pad=3.0)

    _save(fig_A, "dmd_coupling_A_spatial")
    plt.close(fig_A)
"""
# ══════════════════════════════════════════════════════════════════
# FIGURE A  –  FLUID-MAGNETIC SPATIAL COUPLING
# ══════════════════════════════════════════════════════════════════
# The leading-mode field maps are already shown per stage in Figure F4
# (fig_leading_modes_per_stage); to avoid duplicating them, this figure
# shows ONLY the coupling evidence: for each stage, a pixel-by-pixel
# scatter of the mode's J_z component against its ω_z component (with the
# spatial Pearson correlation r), plus a 1-D transect inset through the
# row of maximum |J_z|.
# Layout: 1 row × 3 columns (one scatter panel per stage).

def fig_coupling_spatial(snap_t, snap_omz, snap_Jz, stage_results):
    Ns = int(round(snap_omz.shape[0] ** 0.5))
    xs = np.linspace(0, Lx, Ns, endpoint=False)
    ys = np.linspace(0, Lx, Ns, endpoint=False)

    fig_A = plt.figure(figsize=(13.5, 4.6))
    gs_A  = gridspec.GridSpec(
        1, 3, figure=fig_A,
        wspace=0.28,
        left=0.06, right=0.98, top=0.82, bottom=0.14,
    )

    for col, (name, (t0, t1)) in enumerate(WINDOWS.items()):
        res    = stage_results[name]
        omz_m  = res["omz_m"]
        Jz_m   = res["Jz_m"]
        pearson= res["pearson"]
        c      = STAGE_COLOURS[name]

        # ── Scatter: J_z pixel vs ω_z pixel ───────────────────────
        ax = fig_A.add_subplot(gs_A[0, col])

        # Pixel-by-pixel scatter (subsample to 2000 pts for readability)
        rng  = np.random.default_rng(42)
        npix = omz_m.size
        idx_s = rng.choice(npix, size=min(2000, npix), replace=False)
        omz_flat = omz_m.ravel()[idx_s]
        Jz_flat  = Jz_m.ravel()[idx_s]
        ax.scatter(omz_flat, Jz_flat, s=4, alpha=0.35, color=c, linewidths=0)

        # Regression line
        p = np.polyfit(omz_flat, Jz_flat, 1)
        xl = np.array([omz_flat.min(), omz_flat.max()])
        ax.plot(xl, np.polyval(p, xl), color="k", lw=1.0, ls="--")

        ax.axhline(0, color=CGY, lw=0.5)
        ax.axvline(0, color=CGY, lw=0.5)
        ax.set_xlabel(r"$\omega_z$ (mode)", fontsize=14)
        if col == 0:
            ax.set_ylabel(r"$J_z$ (mode)", fontsize=14)
        ax.set_title(
            f"{name}  $t\\in[{t0},{t1}]$\n"
            rf"Spatial scatter  $r={pearson:+.3f}$",
            color=c, fontsize=14)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)

        # Inset: 1-D transect along row through max-|J_z| location
        row_peak = int(np.unravel_index(np.argmax(np.abs(Jz_m)), Jz_m.shape)[0])
        omz_line = omz_m[row_peak, :]
        Jz_line  = Jz_m[row_peak, :]
        # Normalize to common scale for overlay
        omz_sc   = omz_line / (np.max(np.abs(omz_line)) + 1e-30)
        Jz_sc    = Jz_line  / (np.max(np.abs(Jz_line))  + 1e-30)

        ax_in = ax.inset_axes([0.60, 0.05, 0.4, 0.4]) # [x, y, width, height]
        ax_in.plot(xs, omz_sc, color=CK, lw=1.0, label=r"$\omega_z$")
        ax_in.plot(xs, Jz_sc,  color=CM, lw=1.0, label=r"$J_z$", ls="--")
        ax_in.axhline(0, color=CGY, lw=0.4)
        ax_in.set_title(f"Transect y={ys[row_peak]:.2f}", fontsize=10, pad=2)
        ax_in.tick_params(labelsize=8)
        ax_in.legend(fontsize=10, loc="upper right", handlelength=1.2)
        ax_in.spines[["top", "right"]].set_visible(False)

    fig_A.suptitle(
        r"Fluid–magnetic spatial coupling inside the leading DMD mode: "
        r"$J_z$ vs $\omega_z$ across the domain",
        fontsize=14, fontweight = "bold"
    )
    _save(fig_A, "dmd_coupling_A_spatial")
    plt.close(fig_A)
# ══════════════════════════════════════════════════════════════════
# FIGURE B  –  DOMINANT MODE AMPLITUDE vs GLOBAL DISSIPATION
# ══════════════════════════════════════════════════════════════════
# Layout:
#   Top panel  : ε(t) and per-window excitation amplitude of the
#                transition-window dominant mode  (shared time axis)
#   Bottom-left: |b_i| bar chart per stage  (three bars)
#   Bottom-right: E^v(t) and E^m(t) with stage shading

def fig_coupling_amplitude(snap_t, ts, stage_results):
    ts_t   = ts["t"]
    ts_eps = ts["eps"]
    ts_KE  = ts["KE"]
    ts_ME  = ts["ME"]

    eps_peak_t       = float(ts_t[np.argmax(ts_eps)])
    trans_excit      = stage_results["Transition"]["excit"]
    trans_excit_norm = trans_excit / trans_excit.max()
    eps_at_snaps     = np.interp(snap_t, ts_t, ts_eps)
    eps_norm         = eps_at_snaps / eps_at_snaps.max()

    fig_B = plt.figure(figsize=(12, 7.5))
    gs_B  = gridspec.GridSpec(
        2, 2, figure=fig_B,
        hspace=0.42, wspace=0.32,
        left=0.07, right=0.97, top=0.90, bottom=0.08,
        height_ratios=[1.3, 1],
    )

    # ── Top panel (spans full width): ε(t) + mode excitation ──────
    ax_top = fig_B.add_subplot(gs_B[0, :])

    # Window shading
    for wname, (t0, t1) in WINDOWS.items():
        ax_top.axvspan(t0, t1, alpha=0.08, color=STAGE_COLOURS[wname])

    # ε(t) (primary y-axis)
    ax_top.plot(ts_t, ts_eps, color=CM, lw=2.2, label=r"$\varepsilon(t)$  [left axis]", zorder=3)
    ax_top.axvline(eps_peak_t, color=CM, ls=":", lw=1.0)
    ax_top.set_ylabel(r"Dissipation rate $\varepsilon(t)$", color=CM, fontsize=14)
    ax_top.tick_params(axis="y", colors=CM, labelsize=14)

    # Excitation amplitude (secondary y-axis)
    ax2 = ax_top.twinx()
    ax2.plot(snap_t, trans_excit, color=STAGE_COLOURS["Transition"],
             lw=1.8, ls="--", alpha=0.85,
             label=r"$|\langle\phi^*_{\rm trans},\,x_k\rangle|$  [right axis]",
             zorder=4)
    ax2.set_ylabel(
        r"Transition-mode excitation $|\langle\phi^*,x_k\rangle|$",
        color=STAGE_COLOURS["Transition"], fontsize=14)
    ax2.tick_params(axis="y", colors=STAGE_COLOURS["Transition"], labelsize=8)

    # Combined legend
    lines_L, labs_L = ax_top.get_legend_handles_labels()
    lines_R, labs_R = ax2.get_legend_handles_labels()
    ax_top.legend(lines_L + lines_R, labs_L + labs_R,
                  loc="upper left", fontsize=8, ncol=2)

    # Annotations (use real newlines, not raw-string "\n")
    ax_top.annotate(
        f"$\\varepsilon$ peak\n$t={eps_peak_t:.2f}$",
        xy=(eps_peak_t, ts_eps.max()),
        xytext=(eps_peak_t + 0.15, ts_eps.max() * 0.92),
        fontsize=7.5, color=CM,
        arrowprops=dict(arrowstyle="-|>", color=CM, lw=0.8),
    )
    excit_peak_t = float(snap_t[np.argmax(trans_excit)])
    ax2.annotate(
        f"mode excitation peak\n$t={excit_peak_t:.2f}$",
        xy=(excit_peak_t, trans_excit.max()),
        xytext=(excit_peak_t + 0.2, trans_excit.max() * 0.88),
        fontsize=7.5, color=STAGE_COLOURS["Transition"],
        arrowprops=dict(arrowstyle="-|>", color=STAGE_COLOURS["Transition"], lw=0.8),
    )

    ax_top.set_xlabel("t", fontsize=9)
    ax_top.set_title(
        r"Transition-window dominant mode excitation vs global dissipation rate",
        fontsize=10)
    ax_top.spines[["top"]].set_visible(False)
    ax_top.grid(True, ls="--", alpha=0.35)

    # ── Bottom-left: per-stage leading |b_i| bar chart ────────────
    ax_bl = fig_B.add_subplot(gs_B[1, 0])

    stage_names = list(WINDOWS.keys())
    b_vals      = [stage_results[n]["b_lead"] for n in stage_names]
    bar_colors  = [STAGE_COLOURS[n] for n in stage_names]
    bars        = ax_bl.bar(stage_names, b_vals, color=bar_colors,
                            width=0.55, edgecolor="white", linewidth=0.5)

    for bar, val in zip(bars, b_vals):
        ax_bl.text(bar.get_x() + bar.get_width() / 2,
                   bar.get_height() * 1.02,
                   f"{val:.0f}", ha="center", va="bottom", fontsize=14)

    # Add mean-ε value for each window as a secondary annotation
    ax_bl2 = ax_bl.twinx()
    mean_eps = [float(np.mean(ts_eps[(_window_mask(ts_t, *WINDOWS[n]))])) for n in stage_names]
    ax_bl2.plot(stage_names, mean_eps, "D--",
                color=CM, ms=7, lw=1.2, alpha=0.8, label=r"$\langle\varepsilon\rangle$")
    ax_bl2.set_ylabel(r"Mean $\varepsilon$ in window", color=CM, fontsize=8)
    ax_bl2.tick_params(axis="y", colors=CM, labelsize=8)
    ax_bl2.legend(loc="upper right", fontsize=7.5)

    ax_bl.set_ylabel(r"Leading mode amplitude $|b_i|$", fontsize=9)
    ax_bl.set_title(r"Per-stage leading $|b_i|$ vs mean $\varepsilon$", fontsize=9)
    ax_bl.spines[["top", "right"]].set_visible(False)
    ax_bl.tick_params(labelsize=8)

    # ── Bottom-right: E^v(t) and E^m(t) with stage shading ────────
    ax_br = fig_B.add_subplot(gs_B[1, 1])

    for wname, (t0, t1) in WINDOWS.items():
        ax_br.axvspan(t0, t1, alpha=0.08, color=STAGE_COLOURS[wname])

    ax_br.plot(ts_t, ts_KE,        color=CK, lw=1.8, label=r"$E^v$")
    ax_br.plot(ts_t, ts_ME,        color=CM, lw=1.8, label=r"$E^m$")
    ax_br.plot(ts_t, ts_KE+ts_ME,  color=CT, lw=1.2, ls="--", label=r"$E^T$")

    # Mark E^m peak
    ME_peak_t = float(ts_t[np.argmax(ts_ME)])
    ax_br.axvline(ME_peak_t, color=CM, ls=":", lw=0.9)
    ax_br.text(ME_peak_t + 0.04, ts_ME.max() * 0.98,
               f"$E^m$ peak\nt={ME_peak_t:.2f}", fontsize=7, color=CM)
    ax_br.axvline(eps_peak_t, color="0.55", ls=":", lw=0.9)
    ax_br.text(eps_peak_t + 0.04, (ts_KE + ts_ME).min() * 1.02,
               f"$\\varepsilon$ peak\nt={eps_peak_t:.2f}", fontsize=7, color="0.45")

    ax_br.set_xlabel("t", fontsize=9)
    ax_br.set_ylabel("Energy", fontsize=9)
    ax_br.set_title(r"Kinetic, magnetic and total energy", fontsize=9)
    ax_br.legend(fontsize=8)
    ax_br.grid(True, ls="--", alpha=0.35)
    ax_br.spines[["top", "right"]].set_visible(False)

    fig_B.suptitle(
        r"Dominant DMD mode amplitude as the physical engine of the dissipation peak",
        fontsize=14, fontweight = "bold"
    )
    _save(fig_B, "dmd_coupling_B_amplitude")
    plt.close(fig_B)

    # ── PRINT SUMMARY TABLE ───────────────────────────────────────
    print()
    print("=" * 68)
    print(f"{'Stage':12s} {'|b|':>8s} {'freq':>8s} {'sigma':>8s} {'pearson':>10s}")
    print("-" * 82)
    for name in WINDOWS:
        res = stage_results[name]
        print(f"{name:12s} {res['b_lead']:8.1f} {res['freq']:8.4f} "
              f"{res['true_sigma']:8.3f} {res['pearson']:10.4f}")
    print()
    print(f"Transition-mode excitation peak:  t = {excit_peak_t:.3f}")
    print(f"Global eps peak:                  t = {eps_peak_t:.3f}")
    print(f"Temporal Pearson(excit, eps):     "
          f"{np.corrcoef(trans_excit_norm, eps_norm)[0,1]:.4f}")
    print("=" * 82)


# ══════════════════════════════════════════════════════════════════
# PROOF OF COUPLING  –  LOO cross-prediction + principal angles
# ══════════════════════════════════════════════════════════════════
#
# STEP 1 — Leave-one-out (LOO) cross-prediction for all three windows.
#          Train the joint DMD on all-but-one snapshot, then — given ONLY the
#          ω field at the held-out snapshot — predict the j field through the
#          joint mode basis. Compare against:
#            (2) a time-shuffled control (same data, but the temporal pairing
#                between ω and j is destroyed), and
#            (3) a null model (predict j as the mean training j field).
#
# STEP 2 — Principal angles between the ω-subspace (top half of the joint mode
#          matrix) and the j-subspace (bottom half). Small angles indicate the
#          two field-blocks span geometrically aligned subspaces.

def compute_proof_of_coupling(snap_t, snap_omz, snap_Jz):
    Ns  = int(round(snap_omz.shape[0] ** 0.5))
    rng = np.random.default_rng(RNG_SEED_PROOF)

    # ── STEP 1 — LOO experiment for all three windows ─────────────
    print("Running LOO cross-prediction experiments ...")
    loo_data = {}
    for wname, (t0, t1) in WINDOWS.items():
        mk        = _window_mask(snap_t, t0, t1)
        omz_w     = snap_omz[:, mk]
        Jz_w      = snap_Jz[:,  mk]
        n_snaps   = omz_w.shape[1]
        time_perm = rng.permutation(n_snaps)
        Jz_ts     = Jz_w[:, time_perm]   # time-shuffled j

        joint_e = []
        shuf_e  = []
        null_e  = []

        for k_test in range(n_snaps):
            tr       = [i for i in range(n_snaps) if i != k_test]
            omz_tr   = omz_w[:, tr];  Jz_tr  = Jz_w[:, tr]
            Jz_ts_tr = Jz_ts[:, tr]
            omz_test = omz_w[:, k_test];  Jz_test = Jz_w[:, k_test]
            r        = min(DMD_RANK_PROOF, len(tr) - 2)
            if r < 1:
                continue

            # ── (1) Joint [omega; j] with CORRECT temporal pairing ──
            X_jnt = np.vstack([omz_tr, Jz_tr])
            dmd_j = DMD(svd_rank=r, exact=True, sorted_eigs="abs")
            dmd_j.fit(X_jnt)
            phi_o = dmd_j.modes[:Ns**2, :]
            phi_j = dmd_j.modes[Ns**2:, :]
            c, _, _, _ = np.linalg.lstsq(phi_o, omz_test.astype(complex), rcond=None)
            Jz_pred = np.real(phi_j @ c)
            joint_e.append(np.linalg.norm(Jz_test - Jz_pred) / np.linalg.norm(Jz_test))

            # ── (2) Time-shuffled control ──────────────────────────
            X_shf = np.vstack([omz_tr, Jz_ts_tr])
            dmd_s = DMD(svd_rank=r, exact=True, sorted_eigs="abs")
            dmd_s.fit(X_shf)
            phi_os = dmd_s.modes[:Ns**2, :]
            phi_js = dmd_s.modes[Ns**2:, :]
            cs, _, _, _ = np.linalg.lstsq(phi_os, omz_test.astype(complex), rcond=None)
            Jz_pred_s = np.real(phi_js @ cs)
            shuf_e.append(np.linalg.norm(Jz_test - Jz_pred_s) / np.linalg.norm(Jz_test))

            # ── (3) Null model: mean training j ────────────────────
            null_e.append(np.linalg.norm(Jz_test - Jz_tr.mean(axis=1)) / np.linalg.norm(Jz_test))

        loo_data[wname] = dict(
            joint  = np.array(joint_e),
            shuf   = np.array(shuf_e),
            null   = np.array(null_e),
            snap_t_w = snap_t[mk],
        )
        print(f"  {wname:12s}: joint={np.mean(joint_e):.5f}  "
              f"shuf={np.mean(shuf_e):.5f}  null={np.mean(null_e):.5f}")

    # ── STEP 2 — Principal angles between ω and j subspaces ───────
    print("Computing principal angles between subspaces ...")
    subspace_angles = {}
    for wname, (t0, t1) in WINDOWS.items():
        mk    = _window_mask(snap_t, t0, t1)
        omz_w = snap_omz[:, mk]
        Jz_w  = snap_Jz[:,  mk]
        X_jnt = np.vstack([omz_w, Jz_w])
        r     = min(DMD_RANK_PROOF, X_jnt.shape[1] - 2)

        dmd_j = DMD(svd_rank=r, exact=True, sorted_eigs="abs")
        dmd_j.fit(X_jnt)

        # Real parts of the mode matrix columns
        M_re  = np.real(dmd_j.modes)    # shape (2N^2, r)
        Q_omz = M_re[:Ns**2, :]          # omega rows
        Q_Jz  = M_re[Ns**2:, :]          # j rows

        # Orthonormalise each subspace via thin SVD
        U_omz, _, _ = scipy_svd(Q_omz, full_matrices=False)
        U_Jz,  _, _ = scipy_svd(Q_Jz,  full_matrices=False)

        # Principal angles: singular values of U_omz^T U_Jz
        S = scipy_svd(U_omz.T @ U_Jz, compute_uv=False)
        S = np.clip(S, -1, 1)
        angles_deg = np.degrees(np.arccos(np.abs(S)))

        subspace_angles[wname] = angles_deg
        print(f"  {wname:12s}: principal angles (deg) = "
              f"{' '.join(f'{a:.1f}' for a in angles_deg)}")

    return loo_data, subspace_angles


# ══════════════════════════════════════════════════════════════════
# FIGURE P  –  PROOF OF COUPLING
# ══════════════════════════════════════════════════════════════════

def fig_proof_of_coupling(loo_data, subspace_angles):
    fig = plt.figure(figsize=(14, 9.5))
    gs  = gridspec.GridSpec(
        2, 3, figure=fig,
        hspace=0.48, wspace=0.32,
        left=0.07, right=0.97, top=0.91, bottom=0.08,
    )

    # ── Panel A: LOO error bars per window (mean ± std) ───────────
    ax_A = fig.add_subplot(gs[0, :2])

    x_ticks = np.arange(len(WINDOWS))
    width   = 0.26
    labels  = list(WINDOWS.keys())

    for offset, key, hatch, lab in [
        (-width, "joint", "", "Joint $[\\omega;j]$ — correct pairing"),
        (0,      "shuf",  "//", "Time-shuffled control"),
        (width,  "null",  "xx", "Null model (mean $j$)"),
    ]:
        means = [loo_data[n][key].mean() for n in labels]
        stds  = [loo_data[n][key].std()  for n in labels]
        bars  = ax_A.bar(
            x_ticks + offset, means, width,
            yerr=stds, capsize=4,
            color=[STAGE_COLOURS[n] if key == "joint" else ("0.75" if key=="shuf" else "0.88")
                   for n in labels],
            hatch=hatch, edgecolor="white" if key=="joint" else "0.5",
            linewidth=0.5, label=lab, error_kw=dict(elinewidth=0.8),
        )
        # Value labels on joint bars only
        if key == "joint":
            for bar, val in zip(bars, means):
                ax_A.text(bar.get_x() + bar.get_width()/2,
                          bar.get_height() + max(stds)*0.03,
                          f"{val:.4f}", ha="center", va="bottom", fontsize=7.5)

    ax_A.set_xticks(x_ticks)
    ax_A.set_xticklabels(labels, fontsize=9)
    ax_A.set_ylabel("Mean relative error $\\|j_{\\rm test} - \\hat{j}\\|/\\|j_{\\rm test}\\|$")
    ax_A.set_title(
        "Panel A — LOO cross-prediction: given $\\omega$ at a held-out snapshot, predict $j$\n"
        "Joint DMD exploits the correct temporal pairing; time-shuffled control destroys it",
        fontsize=9)
    ax_A.legend(fontsize=8, loc="upper left")
    ax_A.set_yscale("log")
    ax_A.spines[["top", "right"]].set_visible(False)
    ax_A.grid(True, ls="--", axis="y")

    # ── Panel B: per-snapshot ratio  shuf/joint ───────────────────
    ax_B = fig.add_subplot(gs[0, 2])

    for wname in WINDOWS:
        res   = loo_data[wname]
        ratio = res["shuf"] / (res["joint"] + 1e-10)
        k_arr = np.arange(len(ratio))
        ax_B.plot(k_arr, ratio, "o-", ms=5, lw=1.4,
                  color=STAGE_COLOURS[wname], label=wname)

    ax_B.axhline(1.0, color=CGY, ls="--", lw=0.9, label="ratio = 1 (no advantage)")
    ax_B.set_xlabel("Snapshot index $k$ within window")
    ax_B.set_ylabel("Error ratio  (shuffled / joint)")
    ax_B.set_title(
        "Panel B — Per-snapshot ratio\n"
        "$\\gg 1$: temporal pairing is essential for prediction",
        fontsize=9)
    ax_B.legend(fontsize=7.5)
    ax_B.set_yscale("log")
    ax_B.spines[["top", "right"]].set_visible(False)
    ax_B.grid(True, ls="--")

    # ── Panel C: principal angles between ω and j subspaces ───────
    ax_C = fig.add_subplot(gs[1, :2])

    angle_matrix = np.array([subspace_angles[n] for n in WINDOWS])
    x_ticks_sub  = np.arange(angle_matrix.shape[1]) + 1

    for i, wname in enumerate(WINDOWS):
        ax_C.plot(x_ticks_sub, angle_matrix[i], "o-",
                  ms=6, lw=1.6, color=STAGE_COLOURS[wname], label=wname)

    ax_C.axhline(90, color=CGY, ls=":", lw=1.0, label="90° = orthogonal (no coupling)")
    ax_C.axhline(45, color=CGY, ls="--", lw=0.8, label="45° = moderate alignment")
    ax_C.set_xlabel("Principal angle index $i$")
    ax_C.set_ylabel("Principal angle (degrees)")
    ax_C.set_title(
        "Panel C — Principal angles between $\\omega_z$ and $J_z$ column subspaces of joint DMD modes\n"
        "Small angles: $\\omega$ and $j$ portions of the same mode span geometrically aligned subspaces",
        fontsize=9)
    ax_C.legend(fontsize=7.5)
    ax_C.set_ylim(0, 95)
    ax_C.spines[["top", "right"]].set_visible(False)
    ax_C.grid(True, ls="--")

    # ── Panel D: interpretation summary diagram ───────────────────
    #    (values pulled live from loo_data / subspace_angles so the table
    #     can never drift out of sync with the computed results)
    ax_D = fig.add_subplot(gs[1, 2])
    ax_D.axis("off")

    j_tr = loo_data["Transition"]["joint"].mean()
    s_tr = loo_data["Transition"]["shuf"].mean()
    j_ea = loo_data["Early"]["joint"].mean()
    s_ea = loo_data["Early"]["shuf"].mean()
    imp_tr = (s_tr - j_tr) / s_tr * 100
    imp_ea = (s_ea - j_ea) / s_ea * 100

    rows = [
        ["Evidence",              "Value"],
        ["LOO joint err (Trans)", f"{j_tr:.3f}"],
        ["LOO shuf err  (Trans)", f"{s_tr:.3f}"],
        ["Improvement",           f"{imp_tr:.1f}%"],
        ["LOO joint err (Early)", f"{j_ea:.3f}"],
        ["LOO shuf err  (Early)", f"{s_ea:.3f}"],
        ["Improvement",           f"{imp_ea:.1f}%"],
        ["Principal angle 1",
         f'{subspace_angles["Transition"][0]:.1f}°(Trans)'],
        ["Principal angle 1",
         f'{subspace_angles["Early"][0]:.1f}°(Early)'],
        ["Conclusion",
         "Temporal pairing is the information\nthat proves coupling"],
    ]

    table = ax_D.table(
        cellText=rows[1:],
        colLabels=rows[0],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)

    # Increase horizontal scale so wide text fits; vertical scale kept ~1.5
    table.scale(1.5, 1.5)

    # Header style
    for j in range(2):
        table[(0, j)].set_facecolor("#3B6FD4")
        table[(0, j)].set_text_props(color="white", fontweight="bold")

    # Highlight improvement rows
    for i_row in [3, 6]:
        for j in range(2):
            table[(i_row, j)].set_facecolor("#D4F0DC")

    ax_D.set_title("Summary of coupling evidence", fontsize=9, pad=6)

    # ── Overall title ─────────────────────────────────────────────
    fig.suptitle(
        r"Proof of fluid–magnetic coupling in the stacked $[\omega_z;\,J_z]$ DMD observable",
        fontsize=14, fontweight = "bold"
    )

    _save(fig, "dmd_proof_of_coupling")
    plt.close(fig)

    # ── PRINT FULL RESULTS TABLE ──────────────────────────────────
    print()
    print("=" * 70)
    print(f"{'Window':12s} {'Joint err':>12s} {'Shuf err':>12s} "
          f"{'Null err':>12s} {'Improvement':>14s}")
    print("-" * 70)
    for wname in WINDOWS:
        res = loo_data[wname]
        j   = res["joint"].mean(); s = res["shuf"].mean(); n = res["null"].mean()
        imp = (s - j) / s * 100
        print(f"{wname:12s} {j:12.5f} {s:12.5f} {n:12.5f} {imp:12.1f}%")
    print()
    print("Principal angles (degrees) between omega and j subspaces:")
    print(f"  {'Window':12s} | " + " ".join(f"{'a'+str(i+1):>7s}" for i in range(DMD_RANK_PROOF)))
    print("  " + "-" * (12 + 3 + 8 * DMD_RANK_PROOF))
    for wname in WINDOWS:
        angles = subspace_angles[wname]
        print(f"  {wname:12s} | " + " ".join(f"{a:7.2f}" for a in angles))
    print("=" * 70)

# ══════════════════════════════════════════════════════════════════
# MAIN  –  orchestrates all nine figures
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load", action="store_true",
                        help="Load existing snapshots.npz instead of running DNS")
    # FIXED: Use parse_known_args() to handle Colab's hidden '-f' flag
    args, _ = parser.parse_known_args()

    if args.load:
        snap_t, snap_omz, snap_Jz, snap_A, ts = load_snapshots()
    else:
        snap_t, snap_omz, snap_Jz, snap_A, ts = run_dns()

    m = len(snap_t)
    print(f"\n  {m} snapshots x {snap_omz.shape[0]} DOF  (dt_snap={DT_SNAP})\n")

    t_show = [0.0, 0.5, 1.0, 1.5, 2.0]
    t_show = [t for t in t_show if t <= snap_t[-1]]

    # ── Per-stage standard-DMD analysis (F1–F6) ───────────────────
    print("F1  DNS field snapshots ...")
    fig_dns_snapshots(snap_t, snap_omz, snap_Jz, snap_A, t_show)

    print("F2  Global energy budget ...")
    fig_global_diag(ts)

    print("F3  Singular value spectrum per stage ...")
    rank_summary = fig_singular_values(snap_t, snap_omz, snap_Jz)

    print("F4  Leading DMD mode per stage ...")
    fig_leading_modes_per_stage(snap_t, snap_omz, snap_Jz)

    print("F5  Eigenvalue spectrum per stage ...")
    eig_summary = fig_eigenspectra_per_stage(snap_t, snap_omz, snap_Jz)

    print("F6  Reconstruction quality ...")
    fig_reconstruction_quality(snap_t, snap_omz, snap_Jz, target_t=1.0)

    # ── Fluid-magnetic coupling (A / B) ───────────────────────────
    print("A   Fluid-magnetic spatial coupling ...")
    stage_results = compute_stage_results(snap_t, snap_omz, snap_Jz)
    fig_coupling_spatial(snap_t, snap_omz, snap_Jz, stage_results)

    print("B   Dominant mode amplitude vs dissipation ...")
    fig_coupling_amplitude(snap_t, ts, stage_results)

    # ── Proof of coupling (P) ─────────────────────────────────────
    print("P   Proof of coupling (LOO + principal angles) ...")
    loo_data, subspace_angles = compute_proof_of_coupling(snap_t, snap_omz, snap_Jz)
    fig_proof_of_coupling(loo_data, subspace_angles)

    # ── Console summary ───────────────────────────────────────────
    print("\n  === Summary ===")
    for name, r90, r99 in rank_summary:
        print(f"  {name:10s}: r90={r90}  r99={r99}")
    for name, r, mean_mod, mean_dist, n_near in eig_summary:
        print(f"  {name:10s}: mean|lam|={mean_mod:.4f}  "
              f"mean||lam|-1|={mean_dist:.4f}  near-unit={n_near}/{r}")

    print("\n  All figures produced.")


if __name__ == "__main__":
    main()