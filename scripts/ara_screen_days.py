"""
Screen ARA (Austrian Reanalysis with AROME, 2.5 km) surface files for candidate real days over the Feldbach domain.

For each day: control member, runs 12 and 15 UTC, lead +2 h (files valid 14 and 17 UTC). Each file is downloaded,
reduced to Feldbach-domain means/maxima and deleted. Accumulated fields (precipitation, lightning, radiation, sunshine)
are since the run start, so lead +2 gives 12–14 and 15–17 UTC.

Run: ./venv/bin/python3 scripts/ara_screen_days.py [--years 2012 2021] [--months 6 7 8] [--jobs 8]
Output: outputs/logs/ara_screen_feldbach.csv (resumable: days already in the file are skipped)
"""
import argparse
import csv
import datetime as dt
import os
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import netCDF4
import numpy as np

URL = "https://data.eodc.eu/collections/ARA/full_ensemble/{d}/{r:02d}/MEM_00/ARA00_0002_00_surface_cf.nc"
BOX = (46.88, 47.02, 15.755, 16.045)        # Feldbach model domain (22 × 16 km around 46.95 N 15.90 E)
OUT = "outputs/logs/ara_screen_feldbach.csv"
FIELDS = ["tcc", "lcc", "mcc", "hcc", "cape", "cin", "blh", "pwat", "dlsh", "t"]
ACC = ["tp", "ligden", "sundur", "ssr"]


def reduce_file(day, run):
    fd, path = tempfile.mkstemp(suffix=".nc", dir="data/ara")
    os.close(fd)
    try:
        urllib.request.urlretrieve(URL.format(d=day.strftime("%Y%m%d"), r=run), path)
        with netCDF4.Dataset(path) as d:
            lat, lon = d["latitude"][:], d["longitude"][:]
            j = (lat > BOX[0]) & (lat < BOX[1])
            i = (lon > BOX[2]) & (lon < BOX[3])
            out = {}
            for k in FIELDS + ACC:
                a = np.asarray(d[k][0], dtype=float)[np.ix_(j, i)]
                out[f"{k}{run + 2}"] = round(float(a.mean()), 4)
                if k in ("tp", "cape", "ligden"):
                    out[f"{k}{run + 2}_max"] = round(float(a.max()), 4)
            return out
    except Exception as e:
        print(f"{day} run {run}: {e}", flush=True)
        return None
    finally:
        os.remove(path)


def screen(day):
    row = {"date": day.isoformat()}
    for run in (12, 15):
        r = reduce_file(day, run)
        if r is None:
            return None
        row.update(r)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs=2, type=int, default=[2012, 2021])
    ap.add_argument("--months", nargs="+", type=int, default=[6, 7, 8])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    os.makedirs("data/ara", exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        done = {r["date"] for r in csv.DictReader(open(OUT))}
    days = [dt.date(y, m, 1) + dt.timedelta(n) for y in range(a.years[0], a.years[1] + 1) for m in a.months
            for n in range(31) if (dt.date(y, m, 1) + dt.timedelta(n)).month == m]
    days = [d for d in days if d.isoformat() not in done]
    print(f"{len(days)} days to screen ({len(done)} already done)", flush=True)
    cols = ["date"] + [f"{k}{h}" for h in (14, 17) for k in FIELDS + ACC] + \
           [f"{k}{h}_max" for h in (14, 17) for k in ("tp", "cape", "ligden")]
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f, ProcessPoolExecutor(a.jobs) as ex:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        for n, row in enumerate(ex.map(screen, days)):
            if row:
                w.writerow(row)
                f.flush()
            if n % 50 == 0:
                print(f"{n}/{len(days)} {days[n]}", flush=True)


if __name__ == "__main__":
    main()
