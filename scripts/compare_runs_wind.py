"""
Hourly BL wind of two or more runs side by side (profiles.npz): wind speed at the lowest level and averaged over
0–500 m and 500–1500 m above the model ground, wind direction 0–500 m, and the area-mean u* (if stored).
Written for the drag-fix comparison fb9f vs fb10f (2026-12-06).
Run: ./venv/bin/python3 scripts/compare_runs_wind.py RUN_A RUN_B [...]   (hours relative to FB_T0 if found, else t/3600)
"""
import os
import sys

import numpy as np


def load(run):
    p = np.load(os.path.join(run, "profiles.npz"))
    t0 = 0.0
    try:
        for line in open(os.path.join(run, "effective_config.txt")):
            if line.startswith("FB_T0 ="):
                t0 = float(line.split("=", 1)[1])
    except (OSError, ValueError):
        pass
    return p, t0


def main():
    runs = sys.argv[1:]
    data = [load(r) for r in runs]
    print("hour | " + " | ".join(f"{os.path.basename(r)[-26:]:>40s}" for r in runs))
    print("UTC  | " + " | ".join(f"{'|u|1  0-500 500-1500 dir   u*':>40s}" for _ in runs))
    hours = sorted({int(round(t / 3600 + t0)) for p, t0 in data for t in p["times"] if abs(t % 3600) < 1})
    for h in hours:
        cells = []
        for p, t0 in data:
            t = p["times"] / 3600 + t0
            i = np.argmin(abs(t - h))
            if abs(t[i] - h) > 0.05:
                cells.append(f"{'':>40s}"); continue
            z, u, v = p["z"], p["u"][i], p["v"][i]
            sp = np.hypot(u, v)
            lo, mid = z <= 500, (z > 500) & (z <= 1500)
            d = (np.degrees(np.arctan2(-u[lo].mean(), -v[lo].mean())) + 360) % 360
            us = f"{p['ustar_mean'][i]:.2f}" if "ustar_mean" in p.files and i < len(p["ustar_mean"]) else "  - "
            cells.append(f"{sp[0]:5.1f} {sp[lo].mean():5.1f} {sp[mid].mean():7.1f} {d:5.0f} {us:>5s}".rjust(40))
        print(f"{h:02d}   | " + " | ".join(cells))


if __name__ == "__main__":
    main()
