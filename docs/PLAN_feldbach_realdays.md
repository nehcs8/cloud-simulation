# Feldbach real days — plan and run log

Goal: simulate real summer days over the WegenerNet Feldbach region (SE Styria) with our own LES, forced by ARA
(2.5 km AROME reanalysis), and check them against ARA now and WegenerNet stations later. Case: `cases/feldbach.py`
(setup in CLAUDE.md, ARA access in `docs/PLAN_open_boundaries.md`). Compare a run with ARA:
`scripts/compare_feldbach_ara.py RUN` → hourly table (`outputs/logs/compare_*.txt`) + profile figure (`outputs/plots/`).
`scripts/compare_feldbach_wegenernet.py RUN [RUN …]` → near-surface θ, q_v, Rn vs WegenerNet 2 m and ARA (needs
`data/wegenernet/WN_L2_BD_v7_UTM_TF1_UTC_<date>.nc`; `--info` prints the file's units/height attributes).
Launchers: `outputs/logs/launch/fb*.sh`.

## Days (chosen 2026-11-17, `scripts/ara_screen_days.py` + `scripts/ara_pick_days.py`)

| Day | Regime (ARA) | ARA data | Status |
|---|---|---|---|
| 2014-08-18 | fair-weather shallow Cu, low cloud ~25 % at 14 UTC, no rain | `data/ara/feldbach_20140818.npz` | 3 full runs + 3 flat test series |
| 2019-06-29 | clear, dry convective BL, no cloud, no rain | `data/ara/feldbach_20190629.npz` | 1 full run (2026-11-22) |
| 2018-06-12 | afternoon thunderstorms | not extracted | — |
| 2017-06-08 | multilayer Ac/Ci | not extracted | — |
| 2020-07-11 | frontal rain | not extracted | — |

Extract a day with `scripts/ara_extract_day.py DATE --hours 4 18` (~6 GB of downloads per day, a few MB kept).

## Observations on the WEGC server (wegc203106, found 2026-11-29)

- **WegenerNet L2 gridded data** `/data/arsclisys/normal/wegnet/downloads/WN_L2_BD_v7_UTM_TF1_UTC_YYYY.zip` (2007–2023, 4.3 GB per
  year, one NetCDF per day ~13 MB): 200 m UTM33N grid 110 × 75 (≈ our 110 × 80 domain), 5-min steps (288 per day). Gridded: `T_zTerrain`
  (2 m T at the ground), `T_zAvgTerr`, `T_z300m`, `RH` [%], `Precip`, quality grids, area mean/sdev/min/max; near-surface lapse rates
  (`lr_up`, `lr_down`, `Z_top`, `T_top`); single stations: `Rnet_RefStation`, `P_z300m_RefStation`, `Vspeed_z400m_SelStation`,
  `Tsoil_AvgStations`. No soil moisture. Our two days extracted to `~/cloud-simulation/data/wegenernet/` on the server
  (`unzip -j ZIP 'WN_L2_BD_v7_UTM_TF1_UTC_DATE.nc'`). Also `.../wegnet/netcdf/{v4,v8.2_old_dimensions,wind}`, CALMET wind fields in `downloads`.
- `/data/reloclim/normal/ARA/wegnet/WN_hour_20120101-20211231_remapped.nc` (owner het): WegenerNet hourly 2 m T and precipitation remapped
  onto the 10 × 12 ARA cells — for ARA-vs-WegenerNet, not ARA itself.
- **HRLDAS** (Noah-MP, owner ars) `/data/users/ars/HRLDAS/`: only soil moisture kept — `HRLDAS_data_at_WegNet/SM_Station*` (12 stations,
  2006–2015), `Mainrun_HRLDAS_AUT_1km_20040101-20190430/SM_1km_YYYY.nc` (+ 3 km), `HRLDAS_E-AUT_eBOD_1km_20041001-20151231`,
  `HRLDAS_AUT_eBOD_1km_20160101-20181231`. No surface fluxes found; 2019-06-29 not covered. Ask ars before using; ask whether the
  HFX/LH output survives somewhere. Mainrun has `SM_3km_2019.nc` but ends 2019-04-30. `/data/users/ars/HRLDAS/data` = HRLDAS inputs
  (ERA5, INCA, WRF_input, scripts) — INCA (GeoSphere 1 km hourly analysis incl. global radiation) is an independent radiation check.
- Use: 2 m T / RH every 5 min to validate the lowest model levels (both days); `Rnet_RefStation` to check ARA's R_n; soil moisture →
  EF per day (fallback if no HRLDAS fluxes), later a land-surface scheme.

## Current standard setup (since `fb20140818c`, 2026-11-20)

110×80 at 200 m on GLO-30 terrain, open BCs + full-size precursor, 05–17 UTC, plus:
`SGS_THETA0` (default), `SGS_STABILITY=True`, `FB_W_SOURCE='w_box100'` (w_ls from the ±100 km box),
`LS_NUDGE_FOLLOW_BL=300.0 LS_NUDGE_TAU=3600.0` (nudging only above BL top + 300 m, τ 1 h), sponge toward ARA's current profile,
clear-sky cooling `RAD_COOLING=-1.5` K/day between 2.5/3.5 km and 10/12 km. Surface fluxes: SHF + LHF = 0.9 × ARA net radiation,
split by `FB_EF` = 0.6 (ARA has no turbulent fluxes — a placeholder). Cost: ~85 wall-min per simulated hour (17 h per day).
Flat 32² periodic test version: ~11 wall-min per simulated hour on 1 thread, ~2.3 h per day.

## Run log

Errors below: 0.1–1 km domain-mean θ (model − ARA) and q_v (model / ARA), at 11 / 14 / 17 UTC.

**2026-11-17 `fb20140818`** (first full run, defaults). The 7 K surface inversion of the 05 UTC sounding survived all day:
the SGS diffusion missed θ₀ (−K dθ₀/dz). θ −0.9 / −1.5 / −1.6 K, BL stuck at 144 m. → fix `SGS_THETA0` (2026-11-18).

**2026-11-18 `fbflat_sgs{True,False}`** (flat, 4 h): with the fix the BL mixes to the ground at ARA's θ.

**2026-11-18 `fb20140818b`** (full run with the fix). θ −0.7 / −0.9 / −0.7 K, q_v too dry (7.6–7.9 vs 8.9–9.2 g/kg),
low cloud 10 % vs ARA 23 % at 14 UTC.

**2026-11-19 flat series 1** (`fbflat_{ctl,wramp,stab,flux}`, 32² flat periodic): ctl θ −0.1 / −0.5 / −0.3 K but q_v
1.6–1.7 g/kg too dry and no cloud; w_ls on the advection ramp ≈ ctl; Lilly stability correction: −0.9 / −1.1 / −0.9 K,
q_v closer (8.1 / 7.9 / 8.1), cloud, but 100 % cover at 17 UTC (overcast deck); all of R_n with EF 0.7: similar to stab
(−0.6 / −1.1 / −0.9 K), 47 % cover at 17 UTC.

**2026-11-19 flat series 2** (`fb2_{base,nudgebl,wbox100,wz3,combo}`, all with stab + sponge to ARA + clear-sky cooling).
Cooling on the whole column made it colder (base −1.3 / −1.6 / −1.6 K) and still overcast at 17 UTC. w from the ±100 km
box removed the evening deck (the ±28 km box ascent was the local thermal circulation, which our terrain must make itself).
Best: `combo` (BL-following nudging + ±100 km w): −1.2 / −1.5 / −1.4 K, q_v 8.3–8.5, cover 0–2 %.

**2026-11-20 `fb20140818c`** (full run, combo forcing, cooling restricted to 2.5–12 km). θ −1.2 / −1.3 / −1.1 K,
q_v 8.5–8.6 vs 8.9–9.2, low cloud 9 % vs 23 % at 14 UTC, BLH matches ARA's profile-based BLH.

**2026-11-22 `fb3_stab_{on,off}`** (flat, combo forcing). The stability correction is most of the cold bias:
on −0.9 / −1.0 / −0.7 K, q_v 8.3–8.5; off −0.0 / −0.3 / −0.0 K, q_v 7.4–7.8 (too dry), no cloud. Correction on =
less entrainment of warm dry air through the inversion → BL colder and moister. Neither setting gets both θ and q_v.

**2026-11-22 `fb20190629`** (full run, clear day, standard setup with stab on). Morning good (θ within 0.5 K to 09 UTC,
BLH 844 vs 894 m at 08 UTC). Afternoon colder and moister than ARA: θ −1.3 / −1.6 / −1.8 K, q_v 7.8 / 7.9 / 8.3 vs
6.6 / 6.6 / 6.9 g/kg, max RH below 3 km 0.80 vs 0.50; spurious small Cu at 1.6–2.0 km from ~10:30 UTC (0.5–3 %, no rain)
where ARA is clear; BL 1.5–1.6 km vs ARA BLH 1.05–1.27 km; BL v ≈ −7 m/s vs ARA −1…+1 in the afternoon.
`outputs/logs/compare_fb20190629.txt`, mp4 `cloud_gifs/20261122_feldbach_20190629_clear_05-17utc.mp4`.

**2026-11-23 `fb4_stab{on,off}_ef{06,04,03}`** (2019-06-29, 32² flat periodic, forcing of `fb20190629`, 1 thread each,
~140 wall-min; `outputs/logs/compare_fb4_*.txt`). θ 0.1–1 km (model − ARA) and q_v (ARA 6.7 / 6.6 / 6.9 g/kg) at 11 / 14 / 17 UTC:

| | EF 0.6 | EF 0.4 | EF 0.3 |
|---|---|---|---|
| stab on | −1.1 / −1.5 / −1.7 K, 7.7 / 7.8 / 8.3, Cu 3–11 % | **+0.1 / +0.2 / +0.2 K, 6.9 / 6.9 / 7.3**, clear | +0.7 / +1.0 / +1.1 K, 6.5 / 6.5 / 6.9, clear |
| stab off | −0.5 / −0.7 / −0.6 K, 7.4 / 7.4 / 7.7, clear | +0.7 / +1.0 / +1.1 K, 6.6 / 6.5 / 6.8, clear | +1.3 / +1.8 / +2.0 K, 6.3 / 6.1 / 6.4, clear |

- The evaporative fraction is the main knob for the BL: EF 0.6 → 0.4 warms it ~1.6 K and dries it ~1 g/kg; EF 0.6 is too wet for
  this dry June day. Best: stab on + EF 0.4 (within 0.3 K and 0.4 g/kg all day), or stab off + EF ≈ 0.5 by interpolation.
- Stability correction vs EF are almost degenerate in the BL means: stab on ≈ 0.1 lower EF (−0.8 K, +0.35 g/kg). One day's domain
  means can't fix both; decide the stability correction on other grounds (inversion sharpness, entrainment flux, LES literature).
- **Not fixed by either knob:** the BL is too deep in every run (1.8–2.1 km vs ARA 1.3–1.4 km by profile, 1.05–1.27 km ARA BLH) and the
  1–3 km layer is too cold (−1.0 … −2.0 K) and too moist (4.4–5.0 vs 3.0–3.4 g/kg), growing through the afternoon. Lower EF (more SHF)
  deepens the BL further. Likely cause: missing subsidence. ARA's w at 1.8 km is −2 … −5 cm/s over ±28 km and −1 … −3 cm/s over ±50 km
  all day (also in the morning), but ~−0.3 cm/s over ±100 km (`outputs/logs/ara_wide_w_20190629.txt`); −3 cm/s over 8 h ≈ 860 m,
  the BL depth error. The ±100 km box was chosen on 2014-08-18, where the small-box ascent was the local thermal circulation; on
  2019-06-29 the small boxes subside all day, which looks like a regional (Alpine-pumping-scale) flow our 22 km domain can't make.

**2026-11-23 `fb5_*`** (2019-06-29, 32² flat periodic, stab on, EF 0.4, ~104 wall-min each with a niced NN training alongside;
`outputs/logs/compare_fb5_*.txt`). At 11 / 14 / 17 UTC: θ 0.1–1 km (model − ARA), q_v 0.1–1 km (ARA 6.7 / 6.6 / 6.9), θ 1–3 km, q_v 1–3 km
(ARA 2.5 / 3.0 / 3.4), BL depth (ARA profile 1.43 / 1.38 / 1.23 km):

| run | θ BL [K] | q_v BL | θ 1–3 km [K] | q_v 1–3 km | BL depth [km] |
|---|---|---|---|---|---|
| `fb4_stabon_ef04` (control) | +0.1 / +0.2 / +0.2 | 6.9 / 6.9 / 7.3 | −0.9 / −1.4 / −1.5 | 3.7 / 4.5 / 4.9 | 1.78 / 1.98 / 1.93 |
| `fb5_advbl_w100` | +0.2 / +0.5 / +0.9 | 6.9 / 6.5 / 6.3 | −0.7 / −1.1 / −1.1 | 3.6 / 4.0 / 4.1 | 1.78 / 1.98 / 1.93 |
| `fb5_advbl_w50` | +0.3 / +0.9 / +1.4 | 6.8 / 6.3 / 6.0 | −0.3 / −0.2 / −0.0 | 3.3 / 3.3 / 3.2 | 1.68 / 1.78 / 1.63 |
| `fb5_box28` | +0.4 / +1.1 / +1.5 | 6.8 / 6.3 / 6.2 | −0.1 / −0.1 / −0.1 | 3.1 / 3.3 / 3.6 | 1.58 / 1.73 / 1.68 |

- Advection out of the inversion alone (±100 km w) helps only a little: 1–3 km still 1.1 K too cold, BL depth unchanged. The missing piece
  is the subsidence: with ±50 km w (+ BL-following advection) or the consistent ±28 km pair, the 1–3 km layer is right within 0.3 K and
  0.5 g/kg all day, max RH below 3 km 0.48–0.57 vs ARA 0.49–0.57 (control 0.73–0.79), BL depth −200…−300 m.
- The BL itself is now too warm (+0.9…+1.5 K in the afternoon) and too dry (−0.3…−0.9 g/kg): EF 0.4 had been compensating the cold,
  moist lid. Warm + dry → EF back up (by the fb4 sensitivities, EF ≈ 0.5 should remove most of it); the BL is also still ~350 m deeper
  than ARA's profile, which less SHF would reduce too.
- ±50 km + BL-following advection ≈ ±28 km pair. The ±50 km choice is the cleaner one for the 3-D runs (the ±28 km w contains the local
  thermal circulation, which the model's own terrain should make — the reason ±100 km was chosen on 2014-08-18).

**2026-11-23 `fb6_*`** (flat 32², ±50 km w + `LS_ADV_FOLLOW_BL=300.0`, stab on; ~80 wall-min each; `outputs/logs/compare_fb6_*.txt`).
- `fb6_20190629_ef05` (EF 0.5): BL θ −0.3…+0.5 K, q_v +0.6 (11 UTC) → −0.3 g/kg (17 UTC); 1–3 km within 0.4 K / 0.6 g/kg; max RH below
  3 km 0.53–0.69 vs 0.49–0.57; clear all day like ARA; BL depth 1.53–1.63 km vs ARA 1.23–1.43 (still ~250 m too deep; was 350–700 m).
  The best 2019-06-29 run so far.
- `fb6_20140818_ef06` (EF 0.6) vs `fb3_stab_on` (same but ±100 km w, fixed advection ramp): BL θ −0.9…−1.3 K (was −0.75…−1.1), q_v 8.4 vs
  ARA 9.3–9.6 g/kg (unchanged, ~1 g/kg dry); 1–3 km −0.6…−1.2 K late (was −0.4…−0.8). Low cloud much closer to ARA: first Cu ~12 UTC, cover
  6 / 16 / 19 / 17 / 20 % at 13–17 UTC vs ARA low cloud 11 / 23 / – / 44 / 7 % (`fb3_stab_on` ≤ 2 %); no overcast deck (max 20 %, base
  1.3–1.5 km, tops ≤ 2.2 km). Cloud stays at ~20 % after 17 UTC where ARA clears (6.4 km domain, 3–7 clouds: noisy).
- So the forcing carries over. Remaining on 2014-08-18: BL ~1 K cold AND ~1 g/kg dry together — not a partition (EF) error but too little
  total heat + moisture input (`FB_RN_FRAC` 0.9 of R_n, or warm moist advection inside the BL that the forcing leaves out below 1 km).

## Code review of the forcing (2026-11-23)

ARA θ_l / q_t budget of the 1.6–2.4 km a.s.l. layer (just above ARA's afternoon BL top, ~1.6 km a.s.l.) on 2019-06-29, 10–17 UTC:
observed dθ_l/dt +0.2…+0.6 K/h. The forcing table combines subsidence from `w_box100` (+0.1…+0.3 K/h, −0.1 g/kg/h) with horizontal
advection from the plane fits over the **±28 km** box (`big_*`; −0.25…−0.66 K/h, +0.4…+0.9 g/kg/h). In the ±28 km box itself the
subsidence (+0.6…+1.4 K/h, −0.4…−0.9 g/kg/h) balances that advection; mixing w of one box with advection of another breaks the balance.
Net: the model's inversion layer is cooled and moistened by ~0.3 K/h and ~0.5 g/kg/h all afternoon (over 7 h ≈ −2 K, +3 g/kg where the
advection ramp is on) → weak lid, BL grows 0.5–0.7 km too deep, 1–3 km too cold and moist — the same sign and size as the `fb4` errors.
The advection ramp (0 at `FB_ADV_Z0` 1 km → full at `FB_ADV_Z1` 2 km AGL) was meant to keep fixed-height gradients through the BL out,
but the afternoon BL + entrainment zone reaches ~2 km AGL, so the moist/cold "advection" at those heights is likely the BL of the
surrounding (partly higher) terrain seen at fixed a.s.l. heights, not real transport. 2014-08-18 has the same moist term (+0.34 g/kg/h
at 1.6–2.4 km, 10–16 UTC) — and there the BL was too dry, so it may have been hiding a separate dry bias.

Minor: ARA's orography is 333 m, the model ground 255 m (3-D) / 273 m (flat); ARA profiles are NaN below ~300 m a.s.l. and `_fill` holds
the lowest value, so `PI0_SURF` uses ARA's pressure at ~300 m for the model ground (987.3 hPa on 2019-06-29; ~5 hPa too low → T at a given
θ ~0.4 K low, RH +2–3 %). Surface-flux hours are missing every third hour (5.5, 8.5, 11.5, 14.5 UTC: ARA lead-0 files have no
accumulation) and are interpolated — the noon peak is ~3 % low. Neither explains the BL errors.

Candidate fixes: (a) advection ramp that follows the diagnosed BL top like the nudging (e.g. 0 below BL top + 300 m); (b) w and advection
from the same box (extend `scripts/ara_wide_w.py` to plane-fit gradients and box winds for ±50 / ±100 km — re-download, ~4 GB per day);
(c) hydrostatic extrapolation of ARA's p below its ground for `PI0_SURF`.

**Fix (a) implemented 2026-11-23:** `LS_ADV_FOLLOW_BL` [m] (config.py, default None = unchanged) — in `forcing.apply_large_scale_forcing`
the θ_l / q_t advection tendencies are multiplied by a weight that is 0 below the smoothed diagnosed BL top + `LS_ADV_FOLLOW_BL` and ramps
(sin²) to 1 over `LS_ADV_DEPTH` (500 m), on top of the table's fixed `FB_ADV_Z0/Z1` ramp. Uses the same BL top as `LS_NUDGE_FOLLOW_BL`
(θ_v parcel method, relaxed over `LS_NUDGE_BL_TAU` 600 s). In passing: that smoothed BL top was one module global shared by the main
domain and the precursor (each updated it every step → a blend relaxed twice per step); it is now kept per state (`s._ls_bl_top`).
This changes 3-D runs with `LS_NUDGE_FOLLOW_BL` slightly (`fb20140818c`, `fb20190629` used the blend); flat periodic tests are unaffected.
Test: `tests/test_ls_forcing.py::test_adv_follows_bl`.

## Reading so far

Two knobs pull θ and q_v the same way: the stability correction and the moisture partition of the surface flux.
On 2014-08-18 stab off gets θ right but is ~1.5 g/kg too dry (→ EF too low that day, or missing moisture advection);
on 2019-06-29 stab on is 1.3 g/kg too moist and 1.6 K too cold (→ stab and/or EF too high). A fixed EF of 0.6 for every day
is the weakest part of the forcing: the real Bowen ratio depends on soil moisture (2019-06 was a dry, hot spell).

## Next steps

1. ~~Flat test `fb4_*`~~ (done 2026-11-23, see run log): EF 0.4 fixes the 2019-06-29 BL means; BL depth and the 1–3 km layer
   stay wrong.
2. ~~`fb5_*`~~ (done 2026-11-23): ±50 km w + `LS_ADV_FOLLOW_BL=300.0` fixes the 1–3 km layer; BL now warm/dry at EF 0.4.
   ~~`fb6_*`~~ (done 2026-11-23): carries over to 2014-08-18 (Cu cover 16–20 % vs ARA 23 % at 14 UTC, no deck).
   **Adopted forcing:** `FB_W_SOURCE='w_box50'`, `LS_ADV_FOLLOW_BL=300.0`, `SGS_STABILITY=True`, EF per day (2019-06-29: 0.5;
   2014-08-18: 0.6) + the rest of the `fb20190629` setup. Next: (a) 3-D runs of both days with it; (b) flat test of the 2014-08-18 cold + dry
   BL (`FB_RN_FRAC` 1.0; ARA BL advection).
   **fb7 (launched on wegc203106, 2026-11-29, `outputs/logs/launch/fb7_server.sh`):** (a) and (b) side by side: 3-D
   `fb7_20190629` (EF 0.5) and `fb7_20140818` (EF 0.6) with the adopted forcing, 2 threads each, mp4; flat 2014-08-18
   `fb7f_rn10` (RN_FRAC 1.0), `fb7f_rn10_ef07` (+ EF 0.7), `fb7f_rn10_advbl` (+ ARA box advection at all heights; in ARA's
   lowest 500 m it is −0.25 K/h, +0.15 g/kg/h over 08–16 UTC, i.e. it would help the dry bias but deepen the cold one).
   Rough budget: closing 1 K and 1 g/kg over a 1.5 km BL in 8 h needs ~+60 W/m² SHF and ~+150 W/m² LHF, well above the
   ~40 W/m² that RN_FRAC 0.9 → 1.0 adds, so RN_FRAC alone is not expected to close the gap.
   **fb7 flat results (2014-08-18, BL 0.1–1 km, 11–16 UTC, model − ARA):**
   | run | θ [K] | q_v [g/kg] | BLH 14 UTC (ARA 1427 / A_blh 1292) | low cover 14 / 16 / 17 UTC (ARA lcc 23 / 44 / 7 %) |
   |---|---|---|---|---|
   | fb6 (RN 0.9, EF 0.6) | −0.9…−1.3 | −0.6…−1.2 | 1577 | 19 / 20 / 20 |
   | `fb7f_rn10` (RN 1.0, EF 0.6) | −0.4…−0.7 | −0.3…−1.4 | 1727 | 13 / 22 / 17 |
   | `fb7f_rn10_ef07` (RN 1.0, EF 0.7) | −1.5…−1.9 | ≈ 0 (−0.4…+0.6) | 1427 | 14 / 48 / 72 (deck) |
   | `fb7f_rn10_advbl` (RN 1.0, EF 0.6, advection at all heights) | −1.1…−1.6 | +0.2…+0.9 | 1377 | 16 / 100 / 87 (deck) |
   No surface setting gets both θ and q: the model would need more SHF *and* more LHF than RN_FRAC 1.0 allows. The model's
   BL q stops rising at ~8.3 g/kg from 11 UTC (entrainment drying balances the surface input) while ARA's keeps rising to 9.6.
   **Profiles (`fb7f_rn10`, 2026-11-29):** the "1–3 km" cold is not in the free troposphere: above 2 km AGL the model stays
   within 0.1–0.5 K of ARA until 16 UTC. The bias sits at 1.0–2.0 km AGL (−1.0…−1.9 K from 12 UTC), the layer that is mixed
   BL in the model (BL top ~1.75 km) but ARA's stably stratified upper BL / entrainment zone. ARA's afternoon profile is not
   well mixed (16 UTC: θ rises 298.9 → 300.6 K from 0.2 to 1.6 km AGL), maybe its BL scheme or the averaging over terrain at
   fixed a.s.l. heights. So the comparison above the surface layer mostly tests BL *shape and depth*, which we can't check
   with ARA alone. ARA's own warming above 2.5 km (+0.3–0.45 K/h) is matched by w_box50 subsidence plus box advection
   (+0.1–0.3 and 0–0.3 K/h). Next: check the near-surface part against WegenerNet (station T/RH, 5-min, on the server) for
   model and ARA, and look for a sounding (Graz?) that shows the real BL profile. The ARA extraction has no turbulent
   fluxes, so SHF/LHF themselves can only come from WegenerNet or a land-surface model (step 3).
   **WegenerNet check (2026-11-29, `scripts/compare_feldbach_wegenernet.py` on the three fb7f runs; WN grid mean terrain
   333 m from GLO-30 = ARA's orography):**
   - Rn: the WN reference station's clear-sky envelope (~560–590 W/m² at 10–12 UTC) matches ARA's area-mean Rn; its hourly
     means are 10–30 % lower because of Cu shadows. So SHF+LHF = 1.0 × ARA Rn is already at the top of what is available
     (minus ground flux). "More surface flux" is not supported by the observations.
   - θ: WN 2 m vs model at 25 m, 10–15 UTC: fb7f_rn10 −1.3…−2.0 K, ef07 and advbl −2.3…−3.1 K, ARA at 25 m −0.8…−1.5 K.
     A daytime surface layer (θ* ≈ −0.4 K) makes 2 m roughly 1–1.5 K warmer than 25 m, so rn10 is about right near the ground,
     the EF 0.7 run is ~1 K too cold. The morning warming lags: −2…−2.6 K at 07–09 UTC in all runs (ARA −1.6…−2.0).
   - q_v: all three agree with WN until 07 UTC (q rises 7.7 → 9.3–10.4). After that WN keeps rising to 12.3 g/kg at 14 UTC,
     while rn10 *falls* from 9.5 (08 UTC) to 8.5, ef07 peaks at 10.5 (09 UTC) and settles at 9.4–9.6, and ARA stays at
     8.5–10.2. Even allowing ~1–1.5 g/kg for the 2 m vs 25 m surface-layer gradient, the model's BL is 1.5–2.5 g/kg too dry
     from midday, and ARA ~1 g/kg. Where the model diverges is when the BL deepens past ~600 m (entrainment drying wins).
   - Reading: no surface setting can close the q gap without cooling, and the total flux can't go up. What is left: the
     BL entrains too much dry air (too deep: 1.7 km vs ARA 1.3–1.4 km; no observed BL depth yet), or moist advection in
     the lowest few hundred m (ARA +0.15 g/kg/h, but advbl brought back the deck). To compare like with like, the model
     needs a 2 m T/q diagnostic (Monin–Obukhov from its own fluxes and u*) instead of the 25 m level.
   **2 m diagnostic added (2026-11-30, `surface_layer.diagnose_2m`):** for SHF 150 / LHF 300 W/m², u* 0.3, it puts 2 m
   0.55 K warmer and 0.44 g/kg moister than a 25 m first level (L ≈ −4 m), about half the 1–1.5 K and 1–1.5 g/kg I guessed
   above. A 30-min flat check at 10 UTC gave +0.85 K and +0.6 g/kg. So the fb7f dry bias against WegenerNet is larger than
   estimated above: ~2–3 g/kg for fb7f_rn10 at midday. `compare_feldbach_wegenernet.py` uses the 2 m values when a run has them.
   **2019-06-29 against WegenerNet (old flat run fb6_20190629_ef05, model at 25 m):** WN 2 m q_v 9.3–9.7 g/kg at 09–16 UTC,
   ARA at 25 m 6.8–7.4, model 6.8–7.6: both ~2.3 g/kg dry on the clear day too, so the dry bias is not a 2014 or a Cu
   problem. Model θ at 25 m 0.6–1.1 K below WN 2 m (≈ −0.1…−0.6 K at 2 m). Rn: on this clear day the WN station measures
   640–683 W/m² at 10–12 UTC, ARA 574–607: ARA ~10 % low, so FB_RN_FRAC 0.9 × ARA ≈ 0.8 × observed Rn.
   **fb7 3-D runs killed (2026-11-30 ~06:27, when the user's systemd manager on wegc203106 stopped; Linger=no):**
   fb7_20190629 stopped at 14:40 UTC (simulated), fb7_20140818 at 15:57 UTC (Cu 40–42 %), no profiles.npz, no mp4.
   Snapshots (1 min) are there; the comparison scripts now rebuild θ₀ for such runs. Model now stops cleanly on SIGTERM.
   Fix: `loginctl enable-linger sic` → Linger=yes (2026-11-30); long jobs from now on via `systemd-run --user`.
   **fb7 3-D partial results (to 14 / 15 UTC, model at the lowest cell +11 m, no 2 m diagnostic yet):**
   2019-06-29 (clear in model and ARA): BL θ within 0.4 K of ARA, BLH as ARA, 1–3 km within ±0.8 K; q_v 0.1–1 km 0.3–0.7 g/kg
   MOISTER than ARA. Against WN: θ −1.0…−1.5 K, q_v −1.5…−2.3 g/kg at +11 m (≈ −0.5…−1 K, −1…−1.8 g/kg at 2 m) — the same
   gap as ARA at 11 m, and it is there already at 05 UTC (WN 10.0, ARA 8.0 g/kg): inherited from the ARA initial state.
   2014-08-18: BL θ −0.8…−1.6 K vs ARA from 09 UTC, growing; 1–3 km cold too (−0.2 → −0.9 K); BL 100–350 m deeper than ARA
   after 12 UTC; q_v 0.1–1 km 0.3–0.8 g/kg drier. Low cloud 2 % at 11, 21–29 % at 13–15 UTC vs ARA lcc 5–23 % (tcc 23–61 %).
   Against WN: θ −2.2…−3.1 K, q_v −1.1…−3.4 g/kg. At 05 UTC model = ARA = WN (7.7 g/kg); WN moistens to 10.9 g/kg by 08 UTC
   (model 9.6, ARA 8.6) and keeps moistening to 12.3 at 14 UTC, while the model dries to 8.9 as its BL deepens. Model
   SHF+LHF ≈ WN Rn (504 vs 482 W/m² at 11 UTC; ARA Rn 572 is 20 % above WN on this cloudy day): more surface energy is not
   justified on 2014. The cold/dry 2014 BL looks like a BL that grows too deep into a too-cold 1–3 km layer.
   **fb8f (launcher `outputs/logs/launch/fb8f_server.sh`):** both days, adopted EF and EF + 0.2, with the 2 m diagnostic.
   **fb8f results (2026-11-30):** the 2 m diagnostic was wrong in light wind (morning 2 m up to +11 K, +5 g/kg above
   WN): it used the stress u* (≈ κU/ln(z/z0), 0.04 m/s at 0.5 m/s) with a dimensionally wrong L and ψ clipped at ±10.
   Fixed 2026-12-06 (own MO solution with Beljaars convective gustiness, unclipped ψ; calm SHF 200 → +0.85 K, 3 m/s
   SHF 150/LHF 300 → +0.9 K, +0.7 g/kg). Midday (11–15 UTC, u* larger, values roughly usable): 2019 EF 0.5 θ ≈ WN
   (+0.2…+0.5 K) but q_v 1.7–2.3 g/kg dry; EF 0.7 q_v only 0.4–0.6 dry but θ 1.6–2.1 K cold → neither EF fits both:
   too little total energy on 2019 (ARA Rn ~10 % < WN, ×0.9). 2014 EF 0.6 θ −1.2…−1.5 K, q_v −2.6…−3.2; EF 0.8 θ −4.5…−5 K,
   q_v −0.3…−0.7, fog/deck 99–100 % at 07–08 UTC and 60–95 % after 15 UTC, BL 500 m shallower than ARA → EF can't fix 2014.
   ARA comparison of flat 2014 EF 0.6: BL −0.6…−1.3 K, 1–3 km cooling to −1.1 K by 16 UTC, BL 1677 m vs ARA ~1300 m.
   **Open (pre-existing):** compute_friction_velocity uses L = −u*³θ/(κgθ*) with θ* in K (should be u*²), and no
   gustiness: u* (stress) is too small in light wind and wrong in strongly unstable air. Affects only the surface drag
   (fluxes are prescribed). Fix with a flat before/after pair before the next 3-D runs.
   **fb9f (launcher `outputs/logs/launch/fb9f_server.sh`, systemd-run):** clean 2 m reruns of the adopted cases, 2019 with
   FB_RN_FRAC 1.1 + EF 0.6, 2014 with EF 0.7.
   **fb9f results (2026-12-06, fixed 2 m diagnostic, model 2 m vs WN 2 m):**
   2019-06-29: EF 0.5: θ within ±0.5 K of WN at 06–15 UTC, q_v 1.5–2.2 g/kg dry. RN 1.1 + EF 0.6 (same SHF by construction,
   LHF +45 %, SHF+LHF ≈ 0.95 × WN-station Rn): θ unchanged (±0.1 K), q_v gap 0.7–1.1 g/kg — about the gap already there at
   05 UTC (WN 9.96, model 8.5–8.7): the model keeps but does not grow the initial ARA dryness. 16–17 UTC +0.9…+1.9 K: the
   forcing still has 90–180 W/m² while the WN Rn is ~0 (ARA Rn 135 W/m² at 17 UTC) — evening flux too large.
   2014-08-18: EF 0.6: θ −0.9…−2.0 K (worst 07–09 UTC), q_v gap 0.3 → 3.1 g/kg (grows all day); EF 0.7 trades 1.3 K for
   1.2 g/kg (θ −2.3…−3.0 K, q_v −0.3…−1.9). WN 2 m moist static energy rises ~25 kJ/kg from 05 to 14 UTC, the model's ~15
   with SHF+LHF ≈ WN Rn: the missing energy is not a surface-flux amount; the BL spreads it over too deep a layer (flat
   BLH ~1700 vs ARA ~1300 m) and/or WN 2 m sees moisture ARA lacks too (ARA 25 m is as dry as the model).
   → adopt FB_RN_FRAC 1.1, EF 0.6 for 2019-06-29; 2014 next: BL depth (subsidence/stability above the BL), not EF.
   **Drag fix (2026-12-06, default from now on; `SFC_USTAR_LEGACY=True` restores the old u*):** the stress u* now comes
   from `surface_layer.mo_solve` (prescribed fluxes, correct Obukhov length, Beljaars gustiness), the same solution as
   the 2 m diagnostic; τ = ρu*²·u/U. Heat/moisture fluxes unchanged. Light convective wind: u* 0.15 instead of ~0.01 m/s;
   8 m/s: 0.47 vs neutral 0.41. 1-h flat test at 3 m/s: winds differ by 0.01 m/s. **fb10f** (`outputs/logs/launch/
   fb10f_server.sh`): the four fb9f runs with the fix, compared pairwise (WN table + `scripts/compare_runs_wind.py`).
   **fb10f results (2026-12-06):** the drag fix is nearly neutral in the flat runs: BL wind +0.1…+0.4 m/s in the
   afternoon (τ scaled with u/U, U ≥ |u|, slightly less drag), direction ±3°, 2 m θ ±0.05 K, q_v ±0.06 g/kg. The
   area-mean wind never got calm enough (≥ 0.7 m/s at the first level, u* ≥ 0.08) for the old u* to fail badly; it may
   matter more locally in the 3-D runs (calm valley cells). Kept as default; all conclusions of fb9f stand.
   **fb11 (launcher `outputs/logs/launch/fb11_server.sh`, 2026-12-06):** 3-D full days 05–17 UTC with the settled setup
   (2019: RN 1.1, EF 0.6; 2014: EF 0.6; drag fix, fixed 2 m), mp4 + thinning + archive on the server; plus 2014 flat
   BL-lid tests vs control fb10f_20140818_ef06: `box28` (w from the advection's ±28 km box), `nudgefix` (nudging at fixed
   1.3→1.8 km, τ 1 h), `nudge30` (BL top + 100 m, τ 30 min), `advoff1k` (advection off up to BL top + 1 km).
   Thread scaling on the server: 3.19 s/step at 1 thread, 1.23× at 32 → run many jobs at 1–2 threads, not one wide job.
3. Decide the stability correction once for all days (EF and stab are degenerate in BL means); make EF per day. Better than a guessed EF: surface fluxes
   from WegenerNet (station T, q, wind, radiation, soil moisture) or a simple land-surface model — the plan from the start.
4. Look at the 2019-06-29 BL wind bias (v −7 vs ~0 m/s): u_g/v_g held below `FB_UG_Z` 1.5 km may not fit a day whose BL wind
   turns in the afternoon.
5. Then the next regime: extract 2018-06-12 (thunderstorms) and run it with the settled setup.
