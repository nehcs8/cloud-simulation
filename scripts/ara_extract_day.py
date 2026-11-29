"""
Extract one ARA day (control member, 90 model levels, hourly) for the Feldbach real-day case (cases/feldbach.py).

Per hour: download the model-level file (262 MB, whole Alpine domain), interpolate every column of a box around
the domain to fixed heights above sea level, keep
  - domain means over the Feldbach model domain (22 × 16 km): θ, θ_l, q_v, q_t, q_l, q_i, u, v, w, p
  - over a larger box (±BIG_DLAT × ±BIG_DLON, ~55 km): mean u, v, w and the least-squares horizontal gradients of θ_l
    and q_t, so the large-scale horizontal advection is −(u ∂/∂x + v ∂/∂y) of the box means
then delete the file. Surface files (6 MB) give the hourly net surface radiation (accumulated since the run start:
lead +1 → [r, r+1], lead +2 − lead +1 → [r+1, r+2]) and 2-D diagnostics (cloud cover, CAPE, precipitation).
q_v, q_t are mixing ratios (ARA gives specific humidity). Heights are above sea level.
The hybrid files of the early years (2014 at least) have no w: then w comes from the pressure-level file of that hour
(69 MB, 23 levels; flag w_from_pressure_file). big_wkin (kinematic w from the plane-fit divergence) is stored for reference
only: on a 55 km box it is noise (±15 cm/s vs ARA's ±2 cm/s on 2019-06-15 12 UTC).

Run: ./venv/bin/python3 scripts/ara_extract_day.py 2019-06-15 [--hours 3 19]
Output: data/ara/feldbach_YYYYMMDD.npz (a few MB)
"""
import argparse
import datetime as dt
import os
import tempfile
import time
import urllib.error
import urllib.request

import netCDF4
import numpy as np

URL = "https://data.eodc.eu/collections/ARA/full_ensemble/{d}/{r:02d}/MEM_00/ARA00_{ld:04d}_00_{kind}_cf.nc"
LAT0, LON0 = 46.95, 15.90
DOM = (0.072, 0.145)                   # half extent of the 22 × 16 km model domain [deg lat, deg lon]
BIG = (0.25, 0.37)                     # ±28 km box for the advection
Z = np.concatenate([np.arange(0.0, 4000.0, 50.0), np.arange(4000.0, 16001.0, 250.0)])   # m a.s.l.
G, RD, CP, LV, LS = 9.80665, 287.04, 1004.0, 2.501e6, 2.834e6
W_TOP = 14000.0                        # kinematic w forced to 0 here (above the tropopause)
SFC = ["tcc", "lcc", "mcc", "hcc", "cape", "cin", "blh", "pwat", "t", "orog"]
SFC_ACC = ["tp", "ssr", "str", "grad", "ligden", "sundur"]


def fetch(day, run, lead, kind, tries=5):
    fd, path = tempfile.mkstemp(suffix=".nc", dir="data/ara")
    os.close(fd)
    url = URL.format(d=day.strftime("%Y%m%d"), r=run, ld=lead, kind=kind)
    for n in range(tries):
        try:
            urllib.request.urlretrieve(url, path)
            return path
        except (urllib.error.URLError, urllib.error.ContentTooShortError, ConnectionError, TimeoutError) as e:
            print(f"  retry {n + 1}/{tries} {os.path.basename(url)}: {e}", flush=True)
            time.sleep(10 * (n + 1))
    os.remove(path)
    raise RuntimeError(f"download failed: {url}")


def boxes(lat, lon):
    jb = np.nonzero(abs(lat - LAT0) <= BIG[0])[0]
    ib = np.nonzero(abs(lon - LON0) <= BIG[1])[0]
    return jb, ib


def to_heights(zc, f):
    """Columns f (nlev, ny, nx) at heights zc (same shape, descending or ascending) → (len(Z), ny, nx), NaN below
    the ARA ground and above its top."""
    out = np.full((len(Z),) + f.shape[1:], np.nan)
    o = np.argsort(zc[:, 0, 0])
    for j in range(f.shape[1]):
        for i in range(f.shape[2]):
            zz = zc[o, j, i]
            out[:, j, i] = np.interp(Z, zz, f[o, j, i], left=np.nan, right=np.nan)
    return out


def plane_grad(H, x, y):
    """Least-squares plane a + b x + c y per level of H (len(Z), ny, nx), valid points only → (b, c); NaN where fewer
    than half the points are valid."""
    gx, gy = np.full(len(Z), np.nan), np.full(len(Z), np.nan)
    for n in range(len(Z)):
        m = np.isfinite(H[n])
        if m.sum() > 0.5 * m.size:
            A = np.stack([np.ones(m.sum()), x[m], y[m]], axis=1)
            c = np.linalg.lstsq(A, H[n][m], rcond=None)[0]
            gx[n], gy[n] = c[1], c[2]
    return gx, gy


def kinematic_w(div, rho, ztop=W_TOP):
    """Box-mean w from mass continuity: ρw(z) = −∫₀^z ρ ∇·V dz' (divergence 0 where the box is mostly below ground),
    then ρw corrected linearly in z so that it is 0 at ztop (O'Brien-type; removes the accumulated divergence error)."""
    f = np.where(np.isfinite(div) & np.isfinite(rho), rho * div, 0.0)
    rw = -np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(Z))])
    k = np.argmin(abs(Z - ztop))
    rw = np.where(Z <= ztop, rw - rw[k] * Z / ztop, 0.0)
    return rw / np.where(np.isfinite(rho) & (rho > 0), rho, np.nan)


def pressure_w(day, hour, path=None):
    """Box-mean and domain-mean w [m/s] on Z from the pressure-level file (23 levels, has w also in the years whose
    hybrid files do not). Per column: ω → w with ρ = p/(R_d T_v), then interpolated in height like the hybrid fields."""
    keep = path is not None
    if path is None:
        run, lead = 3 * (hour // 3), hour % 3
        path = fetch(day, run, lead, "pressure")
    try:
        with netCDF4.Dataset(path) as d:
            lat, lon = d["latitude"][:], d["longitude"][:]
            jb, ib = boxes(lat, lon)
            sl = (0, slice(None), slice(jb[0], jb[-1] + 1), slice(ib[0], ib[-1] + 1))
            f = {k: np.asarray(d[k][sl].filled(np.nan) if np.ma.isMaskedArray(d[k][sl]) else d[k][sl], dtype=float)
                 for k in ("z", "t", "q", "w")}
            plev = 100.0 * np.asarray(d["level"][:], float)
            la, lo = np.asarray(lat[jb], float), np.asarray(lon[ib], float)
    finally:
        if not keep:
            os.remove(path)
    rho = plev[:, None, None] / (RD * f["t"] * (1.0 + 0.61 * f["q"]))
    W = to_heights(f["z"] / G, -f["w"] / (rho * G))
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    dom = (abs(LA - LAT0) <= DOM[0]) & (abs(LO - LON0) <= DOM[1])
    return np.nanmean(W.reshape(len(Z), -1), axis=1), np.nanmean(W[:, dom], axis=1)


def hybrid_hour(day, hour, path=None, w_path=None):
    keep = path is not None
    if path is None:
        run, lead = 3 * (hour // 3), hour % 3
        path = fetch(day, run, lead, "hybrid")
    try:
        with netCDF4.Dataset(path) as d:
            lat, lon = d["latitude"][:], d["longitude"][:]
            jb, ib = boxes(lat, lon)
            sl = (0, slice(None), slice(jb[0], jb[-1] + 1), slice(ib[0], ib[-1] + 1))
            names = ("z", "t", "q", "lwc", "swc", "u", "v", "pres") + (("w",) if "w" in d.variables else ())
            f = {k: np.asarray(d[k][sl], dtype=float) for k in names}
            la, lo = np.asarray(lat[jb], float), np.asarray(lon[ib], float)
    finally:
        if not keep:
            os.remove(path)
    zc = f["z"] / G
    qt_s = f["q"] + f["lwc"] + f["swc"]                       # specific contents → mixing ratios
    r = lambda x: x / (1.0 - qt_s)
    theta = f["t"] * (1e5 / f["pres"]) ** (RD / CP)
    thl = theta - theta / f["t"] * (LV * f["lwc"] + LS * f["swc"]) / CP
    rho = f["pres"] / (RD * f["t"] * (1.0 + 0.61 * f["q"]))
    flds = dict(theta=theta, thl=thl, qv=r(f["q"]), qt=r(qt_s), ql=r(f["lwc"]), qi=r(f["swc"]), u=f["u"], v=f["v"],
                p=f["pres"], rho=rho)
    if "w" in f:                                                # not in the files of the early years (e.g. 2014)
        flds["w"] = f["w"]          # labelled "Pa s**-1" but it is geometric w [m/s] (AROME non-hydrostatic): on 2019-06-15
                                    # 12 UTC it spans −3.8…+8.3 (updrafts positive) and its box mean matches −ω/(ρg) of the
                                    # pressure file (ω −37…+22 Pa/s) — checked 2026-11-17
    H = {k: to_heights(zc, v) for k, v in flds.items()}
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    dom = (abs(LA - LAT0) <= DOM[0]) & (abs(LO - LON0) <= DOM[1])
    x = np.radians(LO - LON0) * 6.371e6 * np.cos(np.radians(LAT0))
    y = np.radians(LA - LAT0) * 6.371e6
    out = {f"dom_{k}": np.nanmean(v[:, dom], axis=1) for k, v in H.items()}
    out.update({f"big_{k}": np.nanmean(v.reshape(len(Z), -1), axis=1) for k, v in H.items() if k in ("u", "v", "w", "rho")})
    for k in ("thl", "qt"):
        out[f"big_d{k}_dx"], out[f"big_d{k}_dy"] = plane_grad(H[k], x, y)
    div = plane_grad(H["u"], x, y)[0] + plane_grad(H["v"], x, y)[1]
    out["big_div"] = div
    out["big_wkin"] = kinematic_w(div, out["big_rho"])
    out["w_from_pressure_file"] = "w" not in H
    if "w" not in H:
        out["big_w"], out["dom_w"] = pressure_w(day, hour, path=w_path)
    out["dom_ncol"] = int(dom.sum())
    return out


def surface_run(day, run):
    """Hourly mean net radiation [W/m²] for [run, run+1] and [run+1, run+2] and the 2-D diagnostics at run+1, run+2."""
    acc, inst = {}, {}
    for lead in (1, 2):
        path = fetch(day, run, lead, "surface")
        try:
            with netCDF4.Dataset(path) as d:
                lat, lon = d["latitude"][:], d["longitude"][:]
                j = abs(lat - LAT0) <= DOM[0]
                i = abs(lon - LON0) <= DOM[1]
                acc[lead] = {k: float(np.asarray(d[k][0], float)[np.ix_(j, i)].mean()) for k in SFC_ACC}
                inst[lead] = {k: float(np.asarray(d[k][0], float)[np.ix_(j, i)].mean()) for k in SFC}
                inst[lead]["tp_max"] = float(np.asarray(d["tp"][0], float)[np.ix_(j, i)].max())
        finally:
            os.remove(path)
    rows = []
    for lead in (1, 2):
        prev = acc[1] if lead == 2 else {k: 0.0 for k in SFC_ACC}
        row = {f"{k}_1h": (acc[lead][k] - prev[k]) for k in SFC_ACC}
        for k in ("ssr", "str", "grad"):
            row[f"{k}_1h"] /= 3600.0                            # J/m² over the hour → W/m²
        row.update(inst[lead])
        rows.append((run + lead - 0.5, row))                    # interval centre [UTC h]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("date")
    ap.add_argument("--hours", nargs=2, type=int, default=[3, 19], help="first and last UTC hour (inclusive)")
    a = ap.parse_args()
    day = dt.date.fromisoformat(a.date)
    os.makedirs("data/ara", exist_ok=True)
    hours = list(range(a.hours[0], a.hours[1] + 1))
    prof = []
    for h in hours:
        prof.append(hybrid_hour(day, h))
        p = prof[-1]
        k = np.nanargmin(abs(Z - 1500.0))
        print(f"{day} {h:02d} UTC: θ(1.5 km) {p['dom_theta'][k]:.1f} K, w_big(3 km) {100*p['big_w'][np.argmin(abs(Z-3000))]:+.1f} cm/s, "
              f"cloud max {1e3*np.nanmax(p['dom_ql'] + p['dom_qi']):.3f} g/kg", flush=True)
    sfc = []
    for run in sorted({3 * (h // 3) for h in hours}):
        sfc += surface_run(day, run)
    out = dict(z=Z, hours=np.array(hours, float), date=a.date, lat0=LAT0, lon0=LON0)
    for k in prof[0]:
        out[k] = np.array([p[k] for p in prof])
    out["sfc_hours"] = np.array([h for h, _ in sfc])
    for k in sfc[0][1]:
        out[f"sfc_{k}"] = np.array([r[k] for _, r in sfc])
    fn = f"data/ara/feldbach_{day.strftime('%Y%m%d')}.npz"
    np.savez(fn, **out)
    rn = out["sfc_ssr_1h"] + out["sfc_str_1h"]
    print(f"saved {fn}: {len(hours)} hours; net radiation max {rn.max():.0f} W/m², precip {out['sfc_tp_1h'].sum():.1f} mm")


if __name__ == "__main__":
    main()
