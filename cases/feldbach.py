"""
Feldbach real day ("feldbach"): the WegenerNet Feldbach region (SE Styria) on its real terrain, driven by ARA
(Austrian Reanalysis with AROME, 2.5 km, hourly; extracted by scripts/ara_extract_day.py into
data/ara/feldbach_YYYYMMDD.npz). For later comparison with ARA and the WegenerNet stations.

Domain: 22 × 16 km around 46.95 N 15.90 E (110 × 80 at 200 m), Copernicus GLO-30 terrain (partial cells, smoothed 2
cells, flat over the open-boundary relaxation zone); z = 0 is the lowest DEM point of the domain (`FB_Z_BASE`, m a.s.l.).
Vertical: 50 m to 4 km, stretched to 15 km, sponge from 13 km. Open boundaries with a full-size flat precursor.

From ARA (all heights converted to z above FB_Z_BASE; below ARA's lowest level the lowest value is held):
  initial state  domain-mean θ, q_v (capped at saturation) and wind at FB_T0 (UTC hour); π₀ at the ground from ARA's p
  geostrophic    u_g, v_g(z, t) = ±28 km box-mean wind, held at its FB_UG_Z value below FB_UG_Z (the LES makes its own
                 boundary-layer wind against surface friction)
  large scale    w_ls = box-mean w (→ 0 at the ground below 1 km); horizontal advection −(u·∇)θ_l, −(u·∇)q_t from
                 plane fits over the box, tapered to 0 below FB_ADV_Z0 → full at FB_ADV_Z1 (in the boundary layer the
                 fixed-height gradients over hills and valleys are not advection); all smoothed over 3 h
                 With LS_ADV_FOLLOW_BL (2026-11-23) the advection is also 0 below the model's own BL top + that offset:
                 the ±28 km box advection near ARA's BL top is cold and moist and is balanced there by the ±28 km
                 subsidence, not by the ±100 / ±50 km w of FB_W_SOURCE (docs/PLAN_feldbach_realdays.md)
  nudging        domain-mean θ_l, q_t, u, v toward ARA above LS_NUDGE_Z0 → Z1 with LS_NUDGE_TAU (free troposphere only)
  surface        ARA's hourly net radiation R_n (its own clouds included): SHF = (1 − FB_EF)·0.9 R_n,
                 LHF = FB_EF·0.9 R_n (10 % ground heat flux), ≥ 0; uniform in space — a first guess, to be replaced by
                 WegenerNet / a land surface model. No cloud shading (ARA's R_n already has ARA's clouds).
Microphysics: graupel + 2-moment rain + falling cloud ice; cloud LW radiation.
"""
import functools
import os

import numpy as np

import config as cfg
from thermodynamics import saturation_mixing_ratio, qsat_mixed, _mixed
from cases.land_cu import exner_profile

Z_NOISE     = 200.0
THETA_NOISE = 0.1
QV_NOISE    = 1.0e-4


@functools.lru_cache(maxsize=None)
def _ara(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def ara():
    return _ara(cfg.FB_FILE)


@functools.lru_cache(maxsize=None)
def _z_base(nx, ny, dx, dy, smooth, relax, taper, lat, lon, path):
    from grid import Grid
    from terrain import Terrain
    return Terrain.from_dem_file(Grid(terrain=None), path, lat, lon, smooth=smooth, relax_cells=relax, taper=taper).h_base


def z_base() -> float:
    """m a.s.l. of the model's z = 0: the lowest DEM point of the domain (as Terrain.from_dem_file builds it)."""
    if cfg.FB_Z_BASE is not None:
        return cfg.FB_Z_BASE
    return _z_base(cfg.NX, cfg.NY, cfg.DX, cfg.DY, cfg.TERRAIN_DEM_SMOOTH, cfg.OPEN_RELAX_WIDTH, cfg.TERRAIN_EDGE_TAPER,
                   cfg.TERRAIN_DEM_LAT, cfg.TERRAIN_DEM_LON, cfg.TERRAIN_FILE)


def _fill(f):
    """NaNs (below ARA's ground / above its top) along the last axis → nearest valid value."""
    f = np.array(f, dtype=float)
    for row in f.reshape(-1, f.shape[-1]):
        ok = np.isfinite(row)
        idx = np.arange(len(row))
        row[:] = np.interp(idx, idx[ok], row[ok])
    return f


def _smooth_t(f, hours, width=3.0):
    """Running mean over `width` hours along axis 0 (ends: shorter window)."""
    out = np.empty_like(f)
    for n, h in enumerate(hours):
        m = abs(hours - h) <= 0.5 * width + 1e-9
        out[n] = f[m].mean(axis=0)
    return out


def _profile(key, hour):
    """Domain-mean ARA profile `key` at UTC hour (linear in time) on z above z_base."""
    a = ara()
    f = _fill(a[key])
    i = np.interp(hour, a["hours"], np.arange(len(a["hours"])))
    i0 = int(min(np.floor(i), len(a["hours"]) - 2)); w = i - i0
    return a["z"] - z_base(), (1 - w) * f[i0] + w * f[i0 + 1]


def _ug_profile(z):
    zt, u = _profile("dom_u", cfg.FB_T0)
    return np.interp(z, zt, u)


def _vg_profile(z):
    zt, v = _profile("dom_v", cfg.FB_T0)
    return np.interp(z, zt, v)


def configure() -> None:
    """Apply Feldbach settings to config. Applied once."""
    if getattr(cfg, '_FELDBACH_CONFIGURED', False):
        return
    cfg._FELDBACH_CONFIGURED = True

    cfg.FB_DATE = "2019-06-15"
    cfg.FB_FILE = None             # default data/ara/feldbach_<FB_DATE>.npz (set in reference_profiles)
    cfg.FB_T0 = 5.0                # UTC hour of the model start
    cfg.FB_Z_BASE = None           # m a.s.l. of z = 0; None = lowest DEM point of the domain
    cfg.FB_EF = 0.6                # evaporative fraction LHF / (SHF + LHF)
    cfg.FB_UG_Z = 1500.0           # m: geostrophic wind held constant below
    cfg.FB_ADV_Z0 = 1000.0         # m: horizontal advection 0 below …
    cfg.FB_ADV_Z1 = 2000.0         # … full above (sin² ramp)
    cfg.FB_W_RAMP = "linear"       # w_ls below 1 km: "linear" (0 at z = 0 → full at 1 km) or "adv" (same ramp as the advection)
    #                                or "z": 0 below FB_W_Z0, sin² ramp to full at FB_W_Z1
    cfg.FB_W_Z0 = 2500.0
    cfg.FB_W_Z1 = 3500.0
    cfg.FB_W_SOURCE = "big_w"      # box-mean w of the extraction (±28 km), or "w_box50" / "w_box100" (±50 / ±100 km,
    #                                scripts/ara_wide_w.py): wider boxes average out the local thermal circulation
    cfg.FB_RN_FRAC = 0.9           # SHF + LHF = FB_RN_FRAC × ARA net radiation (rest = ground heat flux)

    cfg.NX = 110
    cfg.NY = 80
    cfg.DX = 200.0
    cfg.DY = 200.0

    cfg.TERRAIN_TYPE = "dem"
    cfg.TERRAIN_PARTIAL_CELLS = True

    cfg.SHF = 100.0                # nominal; the LS table rescales to SHF(t), LHF(t)
    cfg.LHF = 100.0
    cfg.FLUX_RAMP_TIME = 0.0
    cfg.SHF_SIGMA = 0.0
    cfg.ENABLE_FLUX_PATTERN = False
    cfg.ENABLE_CLOUD_SHADING = False
    cfg.SHF_SPOT_AMP = 0.0
    cfg.SHF_SPOT_LHF_AMP = 0.0
    cfg.BUBBLE_DTHETA = 0.0

    cfg.U_GEO_PROFILE = _ug_profile    # initial wind = ARA domain mean at FB_T0; u_g, v_g then follow the LS table
    cfg.V_GEO_PROFILE = _vg_profile
    cfg.U_GEO = 0.0
    cfg.V_GEO = 0.0
    cfg.CORIOLIS_F = 2 * 7.292e-5 * np.sin(np.radians(46.95))

    cfg.Z_BL = 1000.0
    cfg.W_SUBS = 0.0
    cfg.RAD_COOLING = 0.0
    cfg.NUDGE_Z_TOP = 1.0e9
    cfg.TAU_NUDGE_T = 1.0e12
    cfg.TAU_NUDGE_Q = 1.0e12
    cfg.LS_FORCING = "case"
    cfg.LS_NUDGE_TAU = 10800.0
    cfg.LS_NUDGE_Z0 = 1500.0
    cfg.LS_NUDGE_Z1 = 3000.0

    cfg.ICE_SCHEME = "graupel"
    cfg.RAIN_MOMENTS = 2
    cfg.ICE_SEDIMENT = True
    cfg.RAD_SCHEME = "cloud_lw"

    cfg.BC_X = "open"
    cfg.BC_Y = "open"
    cfg.OPEN_INFLOW_REF = "precursor"
    cfg.PRECURSOR_NX = 0           # 0 = main domain size (no tiling)
    cfg.PRECURSOR_NY = 0

    cfg.GRID_TYPE = "uniform_stretched"
    cfg.DZ_UNIFORM = 50.0
    cfg.Z_UNIFORM_TOP = 4000.0
    cfg.Z_TOP = 15000.0
    cfg.N_STRETCH = 40
    cfg.Z_SPONGE = 13000.0

    cfg.CFL_SUM = True
    cfg.CFL_MAX = 0.8
    cfg.DT = 3.0
    cfg.SNAPSHOT_EVERY = 60.0


def _ensure_file():
    if cfg.FB_FILE is None:
        cfg.FB_FILE = os.path.join("data", "ara", f"feldbach_{cfg.FB_DATE.replace('-', '')}.npz")
    if not os.path.exists(cfg.FB_FILE):
        raise FileNotFoundError(f"{cfg.FB_FILE} missing: run scripts/ara_extract_day.py {cfg.FB_DATE}")
    # π₀ at the lowest level from ARA's pressure at z_base (+ first level), so T, q_sat are right
    zt, p = _profile("dom_p", cfg.FB_T0)
    cfg.PI0_SURF = float((np.interp(0.0, zt, p) / cfg.P00) ** (cfg.RD / cfg.CP))


def qsat_profile(theta0: np.ndarray, z: np.ndarray) -> np.ndarray:
    pi0 = exner_profile(theta0, z)
    T = theta0 * pi0
    if _mixed():
        return qsat_mixed(T, cfg.P00 * pi0 ** (cfg.CP / cfg.RD))[0]
    return saturation_mixing_ratio(T, pi0)


def reference_profiles(z: np.ndarray):
    """(θ₀, q_v0): ARA domain mean at FB_T0, q_v capped at 0.99 of the model saturation."""
    _ensure_file()
    zt, th = _profile("dom_theta", cfg.FB_T0)
    _, qv = _profile("dom_qv", cfg.FB_T0)
    theta0 = np.interp(z, zt, th)
    return theta0, np.minimum(np.interp(z, zt, qv), 0.99 * qsat_profile(theta0, z))


def ls_forcing() -> dict:
    """Real-day LS_FORCING table from the ARA extraction (see the module docstring)."""
    _ensure_file()
    a = ara()
    hours = a["hours"]
    z = a["z"] - z_base()
    keep = z >= -100.0
    z = z[keep]
    F = lambda k: _fill(a[k])[:, keep]
    ramp = lambda z0, z1: np.sin(0.5 * np.pi * np.clip((z - z0) / (z1 - z0), 0.0, 1.0)) ** 2
    adv = ramp(cfg.FB_ADV_Z0, cfg.FB_ADV_Z1)
    if cfg.FB_W_SOURCE not in a:
        raise KeyError(f"{cfg.FB_W_SOURCE} not in the ARA file; run scripts/ara_wide_w.py {cfg.FB_DATE}")
    w_ramp = {"adv": lambda: adv, "z": lambda: ramp(cfg.FB_W_Z0, cfg.FB_W_Z1),
              "linear": lambda: np.clip(z / 1000.0, 0.0, 1.0)}[cfg.FB_W_RAMP]()
    w = _smooth_t(F(cfg.FB_W_SOURCE), hours) * w_ramp
    thl_adv = -(F("big_u") * F("big_dthl_dx") + F("big_v") * F("big_dthl_dy"))
    qt_adv = -(F("big_u") * F("big_dqt_dx") + F("big_v") * F("big_dqt_dy"))
    ug, vg = F("big_u"), F("big_v")
    k_ug = np.argmin(abs(z - cfg.FB_UG_Z))
    ug[:, :k_ug] = ug[:, k_ug:k_ug + 1]
    vg[:, :k_ug] = vg[:, k_ug:k_ug + 1]
    t = (hours - cfg.FB_T0) * 3600.0
    tab = dict(t=t, z=z, w=w, thl_adv=_smooth_t(thl_adv, hours) * adv, qt_adv=_smooth_t(qt_adv, hours) * adv,
               ug=_smooth_t(ug, hours), vg=_smooth_t(vg, hours),
               thl_ref=F("dom_thl"), qt_ref=F("dom_qt"), u_ref=F("dom_u"), v_ref=F("dom_v"))
    # Surface fluxes: hourly means at interval centres → the table's times (the hybrid hours)
    rn = np.maximum(a["sfc_ssr_1h"] + a["sfc_str_1h"], 0.0) * cfg.FB_RN_FRAC
    sh = (a["sfc_hours"] - cfg.FB_T0) * 3600.0
    tab["shf"] = np.interp(t, sh, (1.0 - cfg.FB_EF) * rn)
    tab["lhf"] = np.interp(t, sh, cfg.FB_EF * rn)
    return tab


def init_perturbations(s, g) -> None:
    """q_v = q_v0 everywhere, white-noise θ′, q_v′ in the lowest 200 m above the ground."""
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    shape = (g.nx, g.ny, g.nz)
    low = g.z_agl() < Z_NOISE
    s.qv[:] = s.qv0[np.newaxis, np.newaxis, :]
    s.theta += THETA_NOISE * rng.uniform(-1.0, 1.0, shape) * low
    s.qv    += QV_NOISE    * rng.uniform(-1.0, 1.0, shape) * low


def print_rh_profile(s, g) -> None:
    """Initial θ₀, T₀, q_v0, RH and wind every ~500 m, plus the surface-flux range of the day."""
    pi0 = s._pi0()[0, 0]
    qsat = qsat_profile(s.theta0, g.z)
    zb = z_base()
    print("=" * 74)
    print(f"Feldbach {cfg.FB_DATE}, start {cfg.FB_T0:04.1f} UTC, z = 0 at {zb:.0f} m a.s.l., "
          f"p(z0) {cfg.P00 * pi0[0] ** (cfg.CP / cfg.RD) / 100:.1f} hPa")
    print("=" * 74)
    print(f"{'z (m)':>8} {'θ0 (K)':>9} {'T0 (°C)':>8} {'qv0 (g/kg)':>11} {'RH':>6} {'u':>6} {'v':>6}")
    last = -1e9
    for k in range(g.nz):
        if g.z[k] - last < 480.0:
            continue
        last = g.z[k]
        print(f"{g.z[k]:8.0f} {s.theta0[k]:9.2f} {s.theta0[k] * pi0[k] - 273.15:8.1f} "
              f"{s.qv0[k]*1e3:11.3f} {s.qv0[k] / qsat[k]:6.2f} {s.u_g[k]:6.1f} {s.v_g[k]:6.1f}")
    tab = ls_forcing()
    print(f"SHF max {tab['shf'].max():.0f} W/m², LHF max {tab['lhf'].max():.0f} W/m² (EF {cfg.FB_EF})")
    print("=" * 74)
