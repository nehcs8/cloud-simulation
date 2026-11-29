"""
Box-mean ARA w over wider boxes around Feldbach, to separate the synoptic ascent/descent from the local
thermally driven (upslope / valley) circulation that dominates the ±28 km box of ara_extract_day.py.

Per hour: download the pressure-level file (69 MB, 23 levels, whole domain), w = −ω/(ρg) per column with
ρ = p/(R_d T_v), interpolate to the heights Z of ara_extract_day.py, average over boxes of half-width HALVES_KM
(square in km), delete the file. Adds to data/ara/feldbach_YYYYMMDD.npz: w_box<km> (nhours, nz) for each half-width,
on the same hours as the file (missing hours → NaN).

Run: ./venv/bin/python3 scripts/ara_wide_w.py 2014-08-18 [--halves 28 50 100]
"""
import argparse
import datetime as dt
import os
import sys

import netCDF4
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ara_extract_day as ae   # noqa: E402

KM_LAT = 111.2


def hour_w(day, hour, halves):
    run, lead = 3 * (hour // 3), hour % 3
    path = ae.fetch(day, run, lead, "pressure")
    hmax = max(halves)
    dlat = hmax / KM_LAT
    dlon = hmax / (KM_LAT * np.cos(np.radians(ae.LAT0)))
    try:
        with netCDF4.Dataset(path) as d:
            lat, lon = np.asarray(d["latitude"][:], float), np.asarray(d["longitude"][:], float)
            jb = np.nonzero(abs(lat - ae.LAT0) <= dlat)[0]
            ib = np.nonzero(abs(lon - ae.LON0) <= dlon)[0]
            sl = (0, slice(None), slice(jb[0], jb[-1] + 1), slice(ib[0], ib[-1] + 1))
            get = lambda k: np.asarray(np.ma.filled(d[k][sl], np.nan), dtype=float)
            f = {k: get(k) for k in ("z", "t", "q", "w")}
            plev = 100.0 * np.asarray(d["level"][:], float)
    finally:
        os.remove(path)
    rho = plev[:, None, None] / (ae.RD * f["t"] * (1.0 + 0.61 * f["q"]))
    W = ae.to_heights(f["z"] / ae.G, -f["w"] / (rho * ae.G))
    LA, LO = np.meshgrid(lat[jb], lon[ib], indexing="ij")
    ykm, xkm = (LA - ae.LAT0) * KM_LAT, (LO - ae.LON0) * KM_LAT * np.cos(np.radians(ae.LAT0))
    out = {}
    for h in halves:
        m = (abs(ykm) <= h) & (abs(xkm) <= h)
        out[h] = np.nanmean(W[:, m], axis=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("date")
    ap.add_argument("--halves", nargs="+", type=int, default=[28, 50, 100])
    a = ap.parse_args()
    day = dt.date.fromisoformat(a.date)
    fn = f"data/ara/feldbach_{day.strftime('%Y%m%d')}.npz"
    data = dict(np.load(fn))
    hours = data["hours"].astype(int)
    res = {h: np.full((len(hours), len(ae.Z)), np.nan) for h in a.halves}
    for i, hr in enumerate(hours):
        w = hour_w(day, int(hr), a.halves)
        for h in a.halves:
            res[h][i] = w[h]
        k3 = np.argmin(abs(ae.Z - 1800.0))
        print(f"{a.date} {hr:02d} UTC: w(1.8 km a.s.l.) " + "  ".join(f"±{h} km {100 * w[h][k3]:+5.1f}" for h in a.halves)
              + " cm/s", flush=True)
    for h in a.halves:
        data[f"w_box{h}"] = res[h]
    np.savez(fn, **data)
    print(f"saved {fn}: " + ", ".join(f"w_box{h}" for h in a.halves))


if __name__ == "__main__":
    main()
