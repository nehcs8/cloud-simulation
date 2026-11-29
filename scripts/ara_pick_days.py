"""
Pick real-day candidates for the Feldbach case from the ARA screening table (scripts/ara_screen_days.py).

Columns "…14" / "…17": domain means over the Feldbach model domain at 14 / 17 UTC (cloud cover, CAPE, ...) and
accumulations over 12–14 / 15–17 UTC (tp [mm], ligden [flashes], sundur [s], ssr [J/m²]); "…_max" = domain maximum.
Each regime is a set of rules; within a regime the days are ranked by how clean they are (score, lower = better).

Run: ./venv/bin/python3 scripts/ara_pick_days.py [--n 8]
Output: printed table + outputs/logs/ara_pick_days.txt
"""
import argparse
import csv
import os

CSV = "outputs/logs/ara_screen_feldbach.csv"


def load():
    with open(CSV) as f:
        rows = []
        for r in csv.DictReader(f):
            rows.append({k: (v if k == "date" else float(v)) for k, v in r.items()})
    for r in rows:
        r["tp"] = max(r["tp14"], 0) + max(r["tp17"], 0)
        r["tpmax"] = max(r["tp14_max"], r["tp17_max"])
        r["lig"] = max(r["ligden14_max"], r["ligden17_max"])
        r["cape"] = max(r["cape14"], r["cape17"])
    return rows


# regime: (description, rule, score)
REGIMES = {
    "clear": ("clear-sky dry convective BL: no cloud at 14 and 17 UTC, no rain",
              lambda r: r["tcc14"] < 0.03 and r["tcc17"] < 0.05 and r["tp"] == 0 and r["tpmax"] < 0.1,
              lambda r: r["tcc14"] + r["tcc17"] - 1e-8 * r["ssr14"]),
    "shallow_cu": ("fair-weather shallow Cu: low cloud 10–40 %, no mid/high cloud, no rain",
                   lambda r: 0.10 <= r["lcc14"] <= 0.40 and r["mcc14"] < 0.05 and r["hcc14"] < 0.05
                   and r["hcc17"] < 0.1 and r["tpmax"] < 0.2 and r["lig"] <= 0,
                   lambda r: abs(r["lcc14"] - 0.25) + r["mcc14"] + r["hcc14"] + r["mcc17"]),
    "deep_conv": ("afternoon thunderstorms from a fair morning: little cloud at 14 UTC (< 50 %, no high cloud), lightning and "
                  "> 1 mm domain-mean rain by 17 UTC",
                  lambda r: r["tcc14"] < 0.5 and r["hcc14"] < 0.2 and r["lig"] > 0 and r["tp17"] > 1.0,
                  lambda r: r["tcc14"] - 0.1 * r["tp17"]),
    "multilayer": ("multilayer mid + high cloud (Ac/As over Ci), no rain",
                   lambda r: r["mcc14"] > 0.3 and r["hcc14"] > 0.3 and r["tp"] < 0.2 and r["lig"] <= 0,
                   lambda r: -min(r["mcc14"], r["hcc14"]) + r["lcc14"]),
    "frontal": ("frontal / stratiform rain: overcast at 14 and 17 UTC, > 2 mm, CAPE < 50 J/kg, at most a few flashes",
                lambda r: r["tcc14"] > 0.85 and r["tcc17"] > 0.85 and r["tp"] > 2.0 and r["lig"] < 0.2 and r["cape"] < 50,
                lambda r: -r["tp"]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    rows = load()
    out = [f"{len(rows)} JJA days screened ({CSV})"]
    hdr = (f"{'date':10s} {'tcc14':>5s} {'lcc':>5s} {'mcc':>5s} {'hcc':>5s} {'tcc17':>5s} {'CAPE':>6s} {'blh':>5s} "
           f"{'pwat':>5s} {'tp mm':>6s} {'tpmax':>6s} {'flash':>6s} {'sun14 h':>7s}")
    for name, (desc, rule, score) in REGIMES.items():
        sel = sorted([r for r in rows if rule(r)], key=score)
        out += ["", f"== {name}: {desc} — {len(sel)} days", hdr]
        for r in sel[:a.n]:
            out.append(f"{r['date']:10s} {r['tcc14']:5.2f} {r['lcc14']:5.2f} {r['mcc14']:5.2f} {r['hcc14']:5.2f} "
                       f"{r['tcc17']:5.2f} {r['cape']:6.0f} {r['blh14']:5.0f} {r['pwat14']:5.1f} {r['tp']:6.2f} "
                       f"{r['tpmax']:6.1f} {r['lig']:6.2f} {r['sundur14'] / 3600:7.2f}")
    txt = "\n".join(out)
    print(txt)
    os.makedirs("outputs/logs", exist_ok=True)
    with open("outputs/logs/ara_pick_days.txt", "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
