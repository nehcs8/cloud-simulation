"""
Near-surface check of Feldbach runs against WegenerNet (and ARA) — 2026-11-29.

Hourly table + figure of the area means near the ground, for one or more runs of the same day:
  θ  [K]    WegenerNet 2 m (T_zTerrain_avg, the 200 m grid at the real terrain) | ARA sfc t (the extraction's surface-file
            t at ARA's orography: by its diurnal range most likely the skin temperature, not 2 m air — 3 K below ARA's
            25 m θ at 05 UTC, 4 K above it at 07–11 UTC on 2014-08-18) | ARA at ground + Δz | model 2 m (diagnostic,
            runs from 2026-11-30 on) or else its lowest fluid level (Δz = its mean height above the local ground)
  q_v [g/kg] WegenerNet 2 m (from RH_avg, T, p) | ARA at ground + Δz | model 2 m or lowest level
  Rn [W/m²] WegenerNet net radiation (one reference station) | ARA hourly net radiation | model forcing SHF + LHF
θ and q_v (not T) so that the different ground heights (WegenerNet terrain, ARA's smooth orography, the model's
ground) matter much less: in a daytime mixed layer both are nearly constant with height. They do not remove the
surface-layer gradient between 2 m and the model's first level (25 m in a 50 m grid): for older runs without the 2 m
diagnostic expect the first level to be cooler and drier than WegenerNet 2 m by day (2014-08-18 noon: ~0.5 K, ~0.4 g/kg).
WegenerNet pressure: P_z300m_RefStation (station pressure reduced to 300 m a.s.l.) taken hydrostatically to the
height --wn-z (default: ARA's mean orography over the domain).

Data: data/wegenernet/WN_L2_BD_v7_UTM_TF1_UTC_<YYYY-MM-DD>.nc (WegenerNet L2 v7 daily file; on the WEGC server in
/data/arsclisys/normal/wegnet/downloads/WN_L2_BD_v7_UTM_TF1_UTC_<YYYY>.zip), data/ara/feldbach_<YYYYMMDD>.npz.

Run (from the repo root):
    MPLBACKEND=Agg ./venv/bin/python3 scripts/compare_feldbach_wegenernet.py RUN_DIR [RUN_DIR …] [--wn-z 330]
        [--wn-file PATH] [--info]
Output: table on stdout + outputs/logs/compare_wn_<tag>.txt, figure outputs/plots/compare_wn_<tag>.png
(<tag> = the first run's TAG, "+N" when several runs are given). --info prints the WegenerNet file's
height/unit attributes and exits.
"""
import argparse
import glob
import importlib.util
import os
import re

import netCDF4
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("cfa", os.path.join(HERE, "compare_feldbach_ara.py"))
cfa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfa)

P00, RD, CP, G = 1e5, 287.04, 1004.0, 9.80665
KAPPA = RD / CP


def run_tag(run):
    return re.sub(r"^\d{8}_\d{4}_feldbach_\d+min_?", "", os.path.basename(run.rstrip("/"))) or "notag"


def qv_from_rh(T, rh_pct, p):
    """Mixing ratio [kg/kg] from T [K], RH [%] over water, p [Pa]."""
    return np.clip(rh_pct, 0, 100) / 100.0 * cfa.qsat(T, p)


def wn_file(date):
    return os.path.join("data", "wegenernet", f"WN_L2_BD_v7_UTM_TF1_UTC_{date}.nc")


def wn_info(path):
    with netCDF4.Dataset(path) as d:
        print(f"{path}: dims {dict((k, len(v)) for k, v in d.dimensions.items())}")
        for k in d.ncattrs():
            if re.search(r"height|terrain|altitude|elev|z_|station|ref", k, re.I):
                print(f"  global {k} = {d.getncattr(k)}")
        for name in ["time", "T_zTerrain_avg", "T_zAvgTerr_avg", "RH_avg", "P_z300m_RefStation", "Rnet_RefStation",
                     "Tsoil_AvgStations"]:
            if name in d.variables:
                v = d.variables[name]
                print(f"  {name}: " + "; ".join(f"{a}={v.getncattr(a)}" for a in v.ncattrs()))


def wn_series(path):
    """5-min area means: hours (UTC, float), T [K], RH [%], p300 [Pa], Rnet [W/m²], T sdev [K]."""
    with netCDF4.Dataset(path) as d:
        tv = d.variables["time"]
        t = netCDF4.num2date(tv[:], tv.units, getattr(tv, "calendar", "standard"))
        hours = np.array([x.hour + x.minute / 60.0 + x.second / 3600.0 for x in t])
        if hours[-1] == 0.0:                       # interval-end stamp of the last step = 24:00
            hours[-1] = 24.0
        get = lambda k: np.ma.filled(d.variables[k][:].astype(float), np.nan) if k in d.variables else \
            np.full(len(hours), np.nan)
        T, Tsd, RH = get("T_zTerrain_avg"), get("T_zTerrain_sdev"), get("RH_avg")
        p300, rn = get("P_z300m_RefStation"), get("Rnet_RefStation")
    if np.nanmean(T) < 100.0:                      # °C → K
        T = T + 273.15
    if np.nanmean(p300) < 2000.0:                  # hPa → Pa
        p300 = p300 * 100.0
    return hours, T, RH, p300, rn, Tsd


def hourly(hours, x, h):
    """Mean of x over the hour centred on h (h−0.5, h+0.5]."""
    m = (hours > h - 0.5) & (hours <= h + 0.5)
    return np.nanmean(x[m]) if m.any() and np.isfinite(x[m]).any() else np.nan


def model_surface(run, hours, t0):
    """
    Per hour: the model's near-surface area-mean θ, q_v; the mean height of the lowest fluid cell above the local ground
    [m]; and which level the values are at. Runs from 2026-11-30 on have the 2 m diagnostic (surface_layer.diagnose_2m,
    profiles.npz theta2m_mean / qv2m_mean): hourly means of it over (h−0.5, h+0.5], label "2 m". Older runs: the
    lowest fluid cell at the full hour, label "+<Δz> m".
    """
    snaps = {int(round(float(re.search(r"snap_(\d+)", f).group(1)))): f
             for f in glob.glob(os.path.join(run, "snapshots", "snap_*.npz"))}
    ppath = os.path.join(run, "profiles.npz")
    prof = np.load(ppath) if os.path.exists(ppath) else {}
    use_2m = "theta2m_mean" in prof and np.isfinite(prof["theta2m_mean"]).any()
    s0 = np.load(snaps[0])
    theta0 = cfa.base_theta(run, s0)
    z = s0["z"].astype(float)
    tpath = os.path.join(run, "terrain.npz")
    if os.path.exists(tpath):
        ter = np.load(tpath)
        ks = ter["k_sfc"].astype(int)
        dz_agl = float(np.mean(z[ks] - ter["h"]))
    else:
        ks = np.zeros(s0["theta"].shape[:2], int)
        dz_agl = float(z[0])
    I, J = np.indices(ks.shape)
    out = {}
    if use_2m:
        ph = t0 + prof["times"] / 3600.0
        for h in hours:
            m = (ph > h - 0.5) & (ph <= h + 0.5)
            if m.any():
                out[h] = dict(theta=float(np.nanmean(prof["theta2m_mean"][m])), qv=float(np.nanmean(prof["qv2m_mean"][m])))
        return out, dz_agl, "2 m"
    for h in hours:
        ts = int(round((h - t0) * 3600))
        if ts not in snaps:
            continue
        s = np.load(snaps[ts])
        out[h] = dict(theta=float(np.mean(s["theta"][I, J, ks] + theta0[ks])), qv=float(np.mean(s["qv"][I, J, ks])))
    return out, dz_agl, f"+{dz_agl:.0f} m"


def model_flux(run, hours):
    """SHF + LHF of the run's forcing table at each hour [W/m²] (rebuilt from its effective config)."""
    import ast
    import sys
    sys.path.insert(0, os.path.dirname(HERE))
    import config as cfg
    from cases import feldbach as fb
    fb.configure()
    for k, v in cfa.eff_config(run).items():
        if k.startswith("FB_"):
            try:
                setattr(cfg, k, ast.literal_eval(v))
            except (ValueError, SyntaxError):
                pass
    cfg.FB_FILE = None
    fb.reference_profiles(np.array([0.0]))      # sets FB_FILE from FB_DATE
    tab = fb.ls_forcing()
    th = cfg.FB_T0 + tab["t"] / 3600.0
    return {h: float(np.interp(h, th, tab["shf"] + tab["lhf"])) for h in hours}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--wn-z", type=float, default=None, help="height of the WegenerNet area mean [m a.s.l.]")
    ap.add_argument("--wn-file", default=None, help="WegenerNet daily file (default data/wegenernet/…<date>.nc)")
    ap.add_argument("--info", action="store_true")
    a = ap.parse_args()
    effs = [cfa.eff_config(r) for r in a.runs]
    date = effs[0]["FB_DATE"].strip("'\"")
    if any(e["FB_DATE"].strip("'\"") != date for e in effs):
        raise SystemExit("all runs must be of the same day")
    path = a.wn_file or wn_file(date)
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing (copy it from the server: ~/cloud-simulation/data/wegenernet/)")
    if a.info:
        wn_info(path)
        return
    t0 = float(effs[0]["FB_T0"])
    ara = np.load(os.path.join("data", "ara", f"feldbach_{date.replace('-', '')}.npz"))
    hours = list(range(int(np.ceil(t0)), int(min(t0 + 12, ara["hours"][-1])) + 1))
    whr, wT, wRH, wp300, wrn, wTsd = wn_series(path)
    orog = float(np.mean(ara["sfc_orog"]))
    wn_z = a.wn_z if a.wn_z is not None else orog
    Z, ia = ara["z"], {int(h): i for i, h in enumerate(ara["hours"])}
    sfc = {int(round(h + 0.5)): i for i, h in enumerate(ara["sfc_hours"])}     # interval [h-1, h] → hour h
    runs = [(run_tag(r),) + model_surface(r, hours, t0) + (model_flux(r, hours),) for r in a.runs]
    dz = runs[0][2]

    def ara_at(i, key, z):
        v = ara[key][i]
        ok = np.isfinite(v)
        return float(np.interp(z, Z[ok], v[ok])) if ok.any() else np.nan

    rows = []
    for h in hours:
        if h not in ia:
            continue
        i = ia[h]
        T, RH, p300 = hourly(whr, wT, h), hourly(whr, wRH, h), hourly(whr, wp300, h)
        p_wn = p300 * np.exp(-G * (wn_z - 300.0) / (RD * T))
        th_wn = T * (P00 / p_wn) ** KAPPA
        q_wn = qv_from_rh(T, RH, p_wn)
        k = sfc.get(h)
        p_ara2 = ara_at(i, "dom_p", orog + 2.0)
        th_ara2 = ara["sfc_t"][k] * (P00 / p_ara2) ** KAPPA if k is not None else np.nan
        th_araz = ara_at(i, "dom_theta", orog + dz)
        q_araz = ara_at(i, "dom_qv", orog + dz)
        rn_ara = max(ara["sfc_ssr_1h"][k] + ara["sfc_str_1h"][k], 0.0) if k is not None else np.nan
        rows.append(dict(h=h, th_wn=th_wn, Tsd=hourly(whr, wTsd, h), th_ara2=th_ara2, th_araz=th_araz, q_wn=q_wn,
                         q_araz=q_araz, rn_wn=hourly(whr, wrn, h), rn_ara=rn_ara,
                         m=[(r[1].get(h, {}).get("theta", np.nan), r[1].get(h, {}).get("qv", np.nan), r[4][h])
                            for r in runs]))

    names = [r[0] for r in runs]
    lines = [f"Near-surface area means, {date}: WegenerNet L2 (200 m grid) vs ARA vs model "
             f"({', '.join(names)})",
             f"θ, q_v: WN at 2 m (p from P_z300m_RefStation taken to {wn_z:.0f} m a.s.l.), ARA sfc t = skin? (orography "
             f"{orog:.0f} m), ARA at Δz = {dz:.0f} m above the ground, model at the level in each header. Rn: WN one reference station, ARA "
             f"area mean, model = forcing SHF+LHF.", ""]
    mh = "".join(f" | θ M−WN  q_v M   SHF+LHF  ({r[0]}, {r[3]})" for r in runs)
    lines.append("UTC | θ WN 2m (sd) ARA sfc ARA Δz [K] | q_v WN 2m  ARA Δz [g/kg] | Rn WN  ARA [W/m²]" + mh)
    for r in rows:
        s = (f"{r['h']:02d}  | {r['th_wn']:6.2f} ({r['Tsd']:3.1f}) {r['th_ara2']:6.2f} {r['th_araz']:6.2f}      | "
             f"{1e3*r['q_wn']:5.2f}     {1e3*r['q_araz']:5.2f}        | {r['rn_wn']:5.0f} {r['rn_ara']:5.0f}     ")
        for th, qv, fl in r["m"]:
            s += f" | {th - r['th_wn']:+6.2f} {1e3*qv:7.2f} {fl:7.0f}     "
        lines.append(s)
    txt = "\n".join(lines)
    print(txt)
    tag = names[0] + (f"+{len(names) - 1}" if len(names) > 1 else "")
    os.makedirs("outputs/logs", exist_ok=True)
    os.makedirs("outputs/plots", exist_ok=True)
    open(f"outputs/logs/compare_wn_{tag}.txt", "w").write(txt + "\n")

    import matplotlib.pyplot as plt
    hh = np.array([r["h"] for r in rows])
    col = lambda k: np.array([r[k] for r in rows])
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    m5 = (whr >= hours[0] - 0.5) & (whr <= hours[-1] + 0.5)
    p5 = wp300[m5] * np.exp(-G * (wn_z - 300.0) / (RD * wT[m5]))
    ax[0].plot(whr[m5], wT[m5] * (P00 / p5) ** KAPPA, color="k", lw=0.8, alpha=0.5, label="WN 2 m (5 min)")
    ax[0].plot(hh, col("th_wn"), "ko-", label="WN 2 m (hourly)")
    ax[0].plot(hh, col("th_ara2"), "s--", color="tab:gray", label="ARA sfc t (skin?)")
    ax[0].plot(hh, col("th_araz"), "^--", color="tab:gray", mfc="none", label=f"ARA +{dz:.0f} m")
    ax[1].plot(whr[m5], 1e3 * qv_from_rh(wT[m5], wRH[m5], p5), color="k", lw=0.8, alpha=0.5)
    ax[1].plot(hh, 1e3 * col("q_wn"), "ko-", label="WN 2 m")
    ax[1].plot(hh, 1e3 * col("q_araz"), "^--", color="tab:gray", mfc="none", label=f"ARA +{dz:.0f} m")
    ax[2].plot(whr[m5], wrn[m5], color="k", lw=0.8, alpha=0.5, label="WN Rnet (ref. station, 5 min)")
    ax[2].plot(hh, col("rn_ara"), "s--", color="tab:gray", label="ARA Rn (area mean)")
    for j, n in enumerate(names):
        c = f"C{j}"
        ax[0].plot(hh, [r["m"][j][0] for r in rows], "o-", color=c, label=f"{n} {runs[j][3]}")
        ax[1].plot(hh, [1e3 * r["m"][j][1] for r in rows], "o-", color=c, label=f"{n} {runs[j][3]}")
        ax[2].plot(hh, [r["m"][j][2] for r in rows], "-", color=c, label=f"{n} SHF+LHF")
    for x, t in zip(ax, ["θ [K]", "q_v [g/kg]", "[W/m²]"]):
        x.set_xlabel("UTC")
        x.set_ylabel(t)
        x.grid(alpha=0.3)
        x.legend(fontsize=7)
    fig.suptitle(f"Feldbach {date}: near-surface area means, WegenerNet vs ARA vs model")
    fig.tight_layout()
    out = f"outputs/plots/compare_wn_{tag}.png"
    fig.savefig(out, dpi=110)
    print(f"figure: {out}")


if __name__ == "__main__":
    main()
