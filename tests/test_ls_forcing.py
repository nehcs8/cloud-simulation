"""
Large-scale forcing (forcing.apply_large_scale_forcing, LS_FORCING): table interpolation in t and z, no-op when
off, upwind vertical advection of the mean θ_l / q_t by w_ls, advective tendencies, and the layered_day
trough lifting its moist layers to saturation (forcing alone, no dynamics, on an 8×8 column set).

Run: ./venv/bin/python3 tests/test_ls_forcing.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np

import config as cfg
import cases
from forcing import apply_large_scale_forcing, large_scale_profiles

cfg.CASE = 'layered_day'
cases.get('layered_day').configure()
cfg.NX = cfg.NY = 8

from grid import Grid
from state import State


def fresh():
    g = Grid(terrain=None)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        s = State(g)
    return g, s


def test_off_is_noop():
    g, s = fresh()
    cfg.LS_FORCING = None
    thl, qt = s.theta_l.copy(), s.qt.copy()
    apply_large_scale_forcing(s, g, 3.0, 0.0)
    assert np.array_equal(thl, s.theta_l) and np.array_equal(qt, s.qt)
    print("off: no-op")


def test_interpolation():
    g, _ = fresh()
    cfg.LS_FORCING = dict(t=[0.0, 1000.0], z=[0.0, 10000.0], w=[[0.0, 0.0], [0.0, 0.1]])
    w, thl, qt = large_scale_profiles(g, 500.0)
    k = np.argmin(abs(g.z - 5000.0))
    assert abs(w[k] - 0.5 * 0.1 * g.z[k] / 10000.0) < 1e-12, w[k]
    assert np.all(thl == 0) and np.all(qt == 0)
    w2 = large_scale_profiles(g, 5000.0)[0]          # held beyond the table end
    assert abs(w2[k] - 0.1 * g.z[k] / 10000.0) < 1e-12
    print(f"interpolation: w(5 km, 500 s) = {w[k]*100:.3f} cm/s, held after the end")


def test_upwind_advection():
    """Dry interior (2–3.5 km, linear θ₀): Δθ_l = −w dt dθ₀/dz for ascent and descent; tendencies add."""
    for wv in (0.05, -0.05):
        g, s = fresh()
        cfg.LS_FORCING = dict(t=[0.0], z=[0.0, 20000.0], w=[[wv, wv]], thl_adv=[[1e-4, 1e-4]], qt_adv=[[0.0, 0.0]])
        thl0 = s.theta_l.mean(axis=(0, 1)).copy()
        dt = 10.0
        apply_large_scale_forcing(s, g, dt, 0.0)
        k = np.where((g.z > 2000.0) & (g.z < 3500.0))[0]
        dthl = (s.theta_l.mean(axis=(0, 1)) - thl0)[k]
        expect = -wv * dt * np.gradient(s.theta0, g.z)[k] + 1e-4 * dt
        assert np.allclose(dthl, expect, rtol=1e-6, atol=1e-9), (dthl, expect)
        print(f"w = {wv:+.2f} m/s: Δθ_l = {dthl.mean():+.5f} K (expected {expect.mean():+.5f})")


def test_trough_saturates_layers():
    """layered_day trough, forcing only: which layer reaches saturation when (q_c > 1e-6 anywhere in the layer)."""
    g, s = fresh()
    cfg.LS_FORCING = "case"
    dt, first = 10.0, {}
    layers = dict(A=(3800.0, 4700.0), C=(8500.0, 10000.0), dry=(5200.0, 8000.0))
    for n in range(int(6 * 3600 / dt)):
        t = n * dt
        apply_large_scale_forcing(s, g, dt, t)
        for name, (z0, z1) in layers.items():
            k = (g.z > z0) & (g.z < z1)
            if name not in first and s.qc[:, :, k].max() > 1e-6:
                first[name] = t + dt
    qc = s.qc.mean(axis=(0, 1))
    print("trough, forcing only — first saturation: "
          + ", ".join(f"{n} {first[n]/3600:.2f} h" if n in first else f"{n} never" for n in layers))
    for name, (z0, z1) in layers.items():
        k = (g.z > z0) & (g.z < z1)
        print(f"  {name}: q_c at 6 h max {qc[k].max()*1e3:.3f} g/kg")
    assert 'A' in first and 'C' in first and 'dry' not in first
    assert first['A'] < 4 * 3600 and first['C'] < 4 * 3600


def test_real_day_keys():
    """Real-day table: u_g, v_g follow the table in time; nudging moves the mean only above LS_NUDGE_Z0 (sin² ramp,
    rate dt/τ at full weight); SHF/LHF interpolated in time; without these keys nothing changes (v_g = V_GEO)."""
    from forcing import ls_surface_fluxes
    g, s = fresh()
    assert np.all(s.v_g == cfg.V_GEO)
    z2 = [0.0, 20000.0]
    ones = lambda v: [[v, v], [v, v]]
    cfg.LS_FORCING = dict(t=[0.0, 3600.0], z=z2, ug=[[1.0, 1.0], [5.0, 5.0]], vg=[[-2.0, -2.0], [2.0, 2.0]],
                          thl_ref=[[400.0, 400.0], [400.0, 400.0]], qt_ref=ones(0.0), u_ref=ones(10.0), v_ref=ones(0.0),
                          shf=[0.0, 200.0], lhf=[100.0, 300.0])
    cfg.LS_NUDGE_TAU, cfg.LS_NUDGE_Z0, cfg.LS_NUDGE_Z1 = 3600.0, 1500.0, 3000.0
    thl0, u0 = s.theta_l.mean(axis=(0, 1)).copy(), s.u.mean(axis=(0, 1)).copy()
    dt = 10.0
    apply_large_scale_forcing(s, g, dt, 1800.0)
    assert np.allclose(s.u_g, 3.0) and np.allclose(s.v_g, 0.0)
    dthl = s.theta_l.mean(axis=(0, 1)) - thl0
    du = s.u.mean(axis=(0, 1)) - u0
    lo, hi = g.z < 1500.0, g.z > 3000.0
    assert np.all(dthl[lo] == 0.0) and np.all(du[lo] == 0.0), "boundary layer must not be nudged"
    k = np.nonzero(hi)[0][0]
    expect = dt / 3600.0 * (400.0 - s.theta0[k] - thl0[k])
    assert abs(dthl[k] - expect) < 1e-9 * abs(expect), (dthl[k], expect)
    assert abs(du[k] - dt / 3600.0 * (10.0 - u0[k])) < 1e-9
    assert ls_surface_fluxes(g, 900.0) == (50.0, 150.0)
    cfg.LS_FORCING = dict(t=[0.0], z=z2, w=[[0.0, 0.0]])
    assert ls_surface_fluxes(g, 900.0) is None
    print(f"real-day keys: u_g/v_g at 30 min {s.u_g[0]:.1f}/{s.v_g[0]:.1f} m/s, θ_l nudged {dthl[k]*1e3:.2f} mK at "
          f"{g.z[k]:.0f} m and 0 below 1.5 km, fluxes at 15 min (50, 150) W/m²")


def test_adv_follows_bl():
    """LS_ADV_FOLLOW_BL (2026-11-23): advection tendencies are 0 below the state's smoothed BL top + offset and full above
    the ramp; unchanged when off; the BL top is kept per state (main domain and precursor don't share it)."""
    from forcing import update_bl_top, diagnose_bl_top
    z2 = [0.0, 20000.0]
    cfg.LS_FORCING = dict(t=[0.0], z=z2, thl_adv=[[1e-4, 1e-4]], qt_adv=[[1e-7, 1e-7]])
    cfg.LS_NUDGE_FOLLOW_BL = None
    dt = 10.0
    g, s = fresh()
    cfg.LS_ADV_FOLLOW_BL = None
    thl0 = s.theta_l.mean(axis=(0, 1)).copy()
    apply_large_scale_forcing(s, g, dt, 0.0)
    assert np.allclose(s.theta_l.mean(axis=(0, 1)) - thl0, dt * 1e-4), "off: advection everywhere"
    g, s = fresh()
    cfg.LS_ADV_FOLLOW_BL, cfg.LS_ADV_DEPTH = 300.0, 500.0
    thl0, qt0 = s.theta_l.mean(axis=(0, 1)).copy(), s.qt.mean(axis=(0, 1)).copy()
    apply_large_scale_forcing(s, g, dt, 0.0)
    h = s._ls_bl_top
    d = s.theta_l.mean(axis=(0, 1)) - thl0
    dq = s.qt.mean(axis=(0, 1)) - qt0
    lo, hi = g.z < h + 300.0, g.z > h + 800.0
    assert lo.any() and hi.any()
    assert np.all(d[lo] == 0.0) and np.all(dq[lo] == 0.0), "no advection inside BL + offset"
    assert np.allclose(d[hi], dt * 1e-4) and np.allclose(dq[hi], dt * 1e-7)
    g2, s2 = fresh()
    h2 = update_bl_top(s2, g2, dt)
    assert getattr(s, "_ls_bl_top") == h and h2 == diagnose_bl_top(s2, g2), "BL top kept per state"
    cfg.LS_ADV_FOLLOW_BL = None
    print(f"advection follows BL: BL top {h:.0f} m, 0 below {h + 300:.0f} m, full above {h + 800:.0f} m")


if __name__ == '__main__':
    test_off_is_noop()
    test_interpolation()
    test_upwind_advection()
    test_trough_saturates_layers()
    test_real_day_keys()
    test_adv_follows_bl()
    print("all passed")
