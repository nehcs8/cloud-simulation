"""
Compare a Feldbach real-day run (cases/feldbach.py) with ARA, hour by hour: domain-mean profiles of θ, q_v, RH, cloud
(liquid + ice), u, v and the boundary-layer height, both on heights above sea level.

Model means are over fluid cells only (k ≥ k_sfc of the run's terrain.npz; profiles.npz also averages the solid cells
under the terrain). θ₀ is recovered as profiles.theta[0] − mean(snap_0.theta) (same cells, exact). ARA: domain means
of data/ara/feldbach_<date>.npz (the same file that forced the run).

BL height, the same method for both: parcel method on θ_v — lowest height above 100 m AGL (above the ground of the
domain mean) where θ_v exceeds the mean θ_v of the lowest 100 m AGL + 0.5 K. ARA's own blh (surface file) is listed too.

Run: ./venv/bin/python3 scripts/compare_feldbach_ara.py RUN_DIR [--hours 6 17]
Output: table on stdout + outputs/logs/compare_feldbach_<tag>.txt, figure outputs/plots/compare_feldbach_<tag>.png
"""
import argparse
import glob
import os
import re

import numpy as np

P00, RD, CP = 1e5, 287.04, 1004.0


def eff_config(run):
    out = {}
    for line in open(os.path.join(run, "effective_config.txt")):
        m = re.match(r"(\w+)\s*=\s*(.+)", line.strip())
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def qsat(T, p):
    """Saturation mixing ratio over water (Buck), [kg/kg]."""
    es = 611.21 * np.exp((18.678 - (T - 273.15) / 234.5) * ((T - 273.15) / (257.14 + T - 273.15)))
    return 0.622 * es / np.maximum(p - es, 1.0)


def bl_height(z_agl, thv, dthv=0.5):
    m0 = (z_agl >= 0) & (z_agl <= 100.0)
    ref = np.nanmean(thv[m0]) if m0.any() else thv[np.nanargmin(np.abs(z_agl))]
    k = np.nonzero((z_agl > 100.0) & (thv > ref + dthv))[0]
    return z_agl[k[0]] if len(k) else np.nan


def flat_z_base(eff):
    import ast
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import config as cfg
    from cases import feldbach as fb
    fb.configure()
    for k in ["NX", "NY", "DX", "DY", "TERRAIN_DEM_SMOOTH", "OPEN_RELAX_WIDTH", "TERRAIN_EDGE_TAPER", "FB_DATE",
              "FB_Z_BASE"]:
        if k in eff:
            setattr(cfg, k, ast.literal_eval(eff[k]))
    return float(fb.z_base())


def base_theta(run, s0):
    """
    θ₀(z) of a run (snapshots store θ − θ₀): from the snapshot itself (runs from 2026-11-30), else from profiles.npz
    (first profile minus the first snapshot's mean), else rebuilt from the case with the run's settings (runs killed
    before they wrote profiles.npz, e.g. fb7_* of 2026-11-29).
    """
    if "theta0" in s0.files:
        return s0["theta0"].astype(float)
    ppath = os.path.join(run, "profiles.npz")
    if os.path.exists(ppath):
        return np.load(ppath)["theta"][0] - s0["theta"].mean(axis=(0, 1))
    import ast
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import config as cfg
    from cases import feldbach as fb
    fb.configure()
    for k, v in eff_config(run).items():
        if k.startswith("FB_") or k in ("NX", "NY", "DX", "DY", "TERRAIN_TYPE", "TERRAIN_DEM_SMOOTH", "OPEN_RELAX_WIDTH",
                                         "TERRAIN_EDGE_TAPER"):
            try:
                setattr(cfg, k, ast.literal_eval(v))
            except (ValueError, SyntaxError):
                pass
    print(f"(no profiles.npz in {os.path.basename(run.rstrip('/'))}: θ₀ rebuilt from the case)")
    return fb.reference_profiles(s0["z"].astype(float))[0]


def model_hours(run, hours, t0):
    snaps = {int(round(float(re.search(r"snap_(\d+)", f).group(1)))): f
             for f in glob.glob(os.path.join(run, "snapshots", "snap_*.npz"))}
    s0 = np.load(snaps[0])
    theta0 = base_theta(run, s0)
    z = s0["z"].astype(float)
    eff = eff_config(run)
    tpath = os.path.join(run, "terrain.npz")
    if os.path.exists(tpath):
        ter = np.load(tpath)
        fluid = np.arange(len(z))[None, None, :] >= ter["k_sfc"][:, :, None]
        h_base = float(ter["h_base"])
    else:   # flat run: all cells fluid, z = 0 at the run's FB_Z_BASE (lowest DEM point of its NX×NY domain)
        h_base = flat_z_base(eff)
        ter = {"h": np.zeros(1), "h_base": h_base}
        fluid = np.ones(s0["theta"].shape, bool)
    pi_sfc = float(eff.get("PI0_SURF", 1.0))
    out = {}
    for h in hours:
        ts = int(round((h - t0) * 3600))
        if ts not in snaps:
            continue
        s = np.load(snaps[ts])
        n = fluid.sum(axis=(0, 1))
        mean = lambda a: np.where(n > 0, (a * fluid).sum(axis=(0, 1)) / np.maximum(n, 1), np.nan)
        th = mean(s["theta"] + theta0[None, None, :])
        qv, qc = mean(s["qv"]), mean(s["qc"])
        cover = ((s["qc"] * fluid).max(axis=2) > 1e-5).mean()
        low = ((s["qc"] * fluid)[:, :, z < 3000.0].max(axis=2) > 1e-5).mean()
        out[h] = dict(theta=th, qv=qv, qc=qc, u=mean(s["u"]), v=mean(s["v"]), cover=cover, low=low)
    # pressure from the hydrostatic reference: π(z) from π_sfc with the run's θ₀
    G = 9.80665
    pi = pi_sfc - np.concatenate([[0.0], np.cumsum(G / CP * np.diff(z) / (0.5 * (theta0[1:] + theta0[:-1])))]) \
        - G / CP * z[0] / theta0[0]
    p = P00 * pi ** (CP / RD)
    return z + h_base, z, p, out, h_base, ter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--hours", nargs=2, type=int, default=None)
    a = ap.parse_args()
    eff = eff_config(a.run)
    date = eff["FB_DATE"].strip("'\"")
    t0 = float(eff["FB_T0"])
    t_end = t0 + 12
    ara = np.load(os.path.join("data", "ara", f"feldbach_{date.replace('-', '')}.npz"))
    h0, h1 = a.hours or (int(np.ceil(t0)), int(min(t_end, ara["hours"][-1])))
    hours = list(range(h0, h1 + 1))
    zm_asl, zm, pm, M, h_base, ter = model_hours(a.run, hours, t0)
    hmean = float(ter["h"].mean())
    Z = ara["z"]
    ia = {int(h): i for i, h in enumerate(ara["hours"])}
    rows, figdata = [], []
    lines = [f"{os.path.basename(a.run.rstrip('/'))} vs ARA {date}; model z = 0 at {h_base:.0f} m a.s.l., mean ground "
             f"{h_base + hmean:.0f} m a.s.l. (heights below: AGL over the mean ground)", ""]
    hdr = ("UTC  | θ 0.1–1 km  M−A [K] | q_v 0.1–1 km M  A [g/kg] | θ 1–3 km M−A | q_v 1–3 km M  A | RH max <3 km M  A "
           "| BLH M  A  A_blh [m] | cover M  low<3km M  A_lcc  A_tcc")
    lines.append(hdr)
    sfc = {int(round(h + 0.5)): i for i, h in enumerate(ara["sfc_hours"])}     # interval [h-1, h] → hour h
    for h in hours:
        if h not in M or h not in ia:
            continue
        m, i = M[h], ia[h]
        # model on the ARA heights (a.s.l.)
        th_m = np.interp(Z, zm_asl, m["theta"], left=np.nan, right=np.nan)
        qv_m = np.interp(Z, zm_asl, m["qv"], left=np.nan, right=np.nan)
        qc_m = np.interp(Z, zm_asl, m["qc"], left=np.nan, right=np.nan)
        p_m = np.interp(Z, zm_asl, pm, left=np.nan, right=np.nan)
        th_a, qv_a = ara["dom_theta"][i], ara["dom_qv"][i]
        qc_a = ara["dom_ql"][i] + ara["dom_qi"][i]
        p_a = ara["dom_p"][i]
        rh = lambda th, qv, p: qv / qsat(th * (p / P00) ** (RD / CP), p)
        rh_m, rh_a = rh(th_m, qv_m, p_m), rh(th_a, qv_a, p_a)
        g0 = h_base + hmean
        agl = Z - g0
        lay = lambda lo, hi: (agl >= lo) & (agl <= hi)
        L1, L2, L3 = lay(100, 1000), lay(1000, 3000), lay(0, 3000)
        thv_m, thv_a = th_m * (1 + 0.61 * qv_m), th_a * (1 + 0.61 * qv_a)
        bm, ba = bl_height(agl, thv_m), bl_height(agl, thv_a)
        k = sfc.get(h)
        lcc = ara["sfc_lcc"][k] if k is not None else np.nan
        tcc = ara["sfc_tcc"][k] if k is not None else np.nan
        blh_a = ara["sfc_blh"][k] if k is not None else np.nan
        lines.append(
            f"{h:02d}   | {np.nanmean(th_m[L1] - th_a[L1]):+6.2f}             | {1e3*np.nanmean(qv_m[L1]):5.2f} "
            f"{1e3*np.nanmean(qv_a[L1]):5.2f}            | {np.nanmean(th_m[L2] - th_a[L2]):+6.2f}     | "
            f"{1e3*np.nanmean(qv_m[L2]):5.2f} {1e3*np.nanmean(qv_a[L2]):5.2f} | {np.nanmax(rh_m[L3]):4.2f} "
            f"{np.nanmax(rh_a[L3]):4.2f}       | {bm:5.0f} {ba:5.0f} {blh_a:5.0f}      | {100*m['cover']:5.1f} "
            f"{100*m['low']:5.1f}       {100*lcc:5.1f}  {100*tcc:5.1f}")
        figdata.append((h, agl, th_m, th_a, 1e3 * qv_m, 1e3 * qv_a, rh_m, rh_a, 1e3 * qc_m, 1e3 * qc_a,
                        np.interp(Z, zm_asl, m["u"], left=np.nan, right=np.nan), ara["dom_u"][i],
                        np.interp(Z, zm_asl, m["v"], left=np.nan, right=np.nan), ara["dom_v"][i], bm, ba))
    txt = "\n".join(lines)
    print(txt)
    # the run's full TAG (everything after "<date>_<time>_feldbach_<N>min_"), so fb7_20140818 and fb6_20140818_ef06 differ
    tag = re.sub(r"^\d{8}_\d{4}_feldbach_\d+min_?", "", os.path.basename(a.run.rstrip("/"))) or "notag"
    os.makedirs("outputs/logs", exist_ok=True)
    os.makedirs("outputs/plots", exist_ok=True)
    open(f"outputs/logs/compare_feldbach_{tag}.txt", "w").write(txt + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = [f for f in figdata if f[0] in (hours[0], 9, 12, 14, 16)] or figdata[:: max(1, len(figdata) // 5)]
    fig, ax = plt.subplots(1, 6, figsize=(22, 7), sharey=True)
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(sel)))
    for c, f in zip(cols, sel):
        h, agl = f[0], f[1]
        for j, (mm, aa) in enumerate([(f[2], f[3]), (f[4], f[5]), (f[6], f[7]), (f[8], f[9]), (f[10], f[11]), (f[12], f[13])]):
            ax[j].plot(mm, agl / 1e3, color=c, lw=1.8, label=f"{h:02d} UTC model" if j == 0 else None)
            ax[j].plot(aa, agl / 1e3, color=c, lw=1.2, ls="--", label=f"{h:02d} ARA" if j == 0 else None)
    for j, t in enumerate(["θ [K]", "q_v [g/kg]", "RH (over water)", "q_l + q_i [g/kg]", "u [m/s]", "v [m/s]"]):
        ax[j].set_xlabel(t)
        ax[j].grid(alpha=0.3)
    ax[0].set_ylim(0, 4)
    ax[0].set_xlim(np.nanmin([np.nanmin(f[3][(f[1] > 0) & (f[1] < 4000)]) for f in sel]) - 1,
                   np.nanmax([np.nanmax(f[3][(f[1] > 0) & (f[1] < 4000)]) for f in sel]) + 1)
    ax[0].set_ylabel("height above the mean ground [km]")
    ax[0].legend(fontsize=7)
    fig.suptitle(f"{os.path.basename(a.run.rstrip('/'))}: model (solid) vs ARA (dashed), Feldbach domain means")
    fig.tight_layout()
    out = f"outputs/plots/compare_feldbach_{tag}.png"
    fig.savefig(out, dpi=110)
    print(f"figure: {out}")


if __name__ == "__main__":
    main()
