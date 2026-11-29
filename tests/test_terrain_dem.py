"""
Terrain.from_dem_file (TERRAIN_TYPE='dem'): a synthetic lat/lon GeoTIFF with a known height field — orientation
(x east, y north), cell means, flat edges over the relaxation zone + taper, base height, missing coverage — and,
if the Copernicus GLO-30 tiles are in data/dem/copernicus_glo30/, the Feldbach (WegenerNet) domain statistics.

Run: ./venv/bin/python3 tests/test_terrain_dem.py
"""
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import rasterio
from rasterio.transform import from_origin

import config as cfg
from grid import Grid
from terrain import Terrain

LAT0, LON0 = 46.95, 15.90
R = 6371000.0
RES = 1.0 / 3600.0                       # 1 arc-second, like GLO-30


def write_dem(path, f):
    """GeoTIFF over 46.8–47.1 N, 15.6–16.2 E with height f(east_m, north_m) relative to (LAT0, LON0)."""
    w, n = 15.6, 47.1
    rows, cols = int(round(0.3 / RES)), int(round(0.6 / RES))
    lat = n - (np.arange(rows) + 0.5) * RES
    lon = w + (np.arange(cols) + 0.5) * RES
    E = np.radians(lon - LON0)[None, :] * R * math.cos(math.radians(LAT0))
    N = np.radians(lat - LAT0)[:, None] * R
    z = f(E + 0 * N, N + 0 * E).astype(np.float32)
    with rasterio.open(path, 'w', driver='GTiff', height=rows, width=cols, count=1, dtype='float32',
                       crs='EPSG:4326', transform=from_origin(w, n, RES, RES)) as dst:
        dst.write(z, 1)


def grid(nx=60, ny=40, dx=200.0):
    cfg.NX, cfg.NY, cfg.DX, cfg.DY = nx, ny, dx, dx
    return Grid(terrain=None)


def test_plane_orientation_and_edges():
    g = grid()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'dem.tif')
        write_dem(p, lambda e, n: 300.0 + 0.02 * e + 0.01 * n)       # rises to the east, less to the north
        t = Terrain.from_dem_file(g, p, LAT0, LON0, smooth=0.0, relax_cells=4, taper=2000.0)
    xc, yc = g.x - 0.5 * g.nx * g.dx, g.y - 0.5 * g.ny * g.dy
    exact = 300.0 + 0.02 * xc[:, None] + 0.01 * yc[None, :]
    base = exact.min()
    print(f"  plane: h_base {t.h_base:.2f} m (exact {base:.2f}), relief {t.h.max():.1f} m")
    assert abs(t.h_base - base) < 0.5
    assert np.all(t.h[:4] == 0) and np.all(t.h[-4:] == 0) and np.all(t.h[:, :4] == 0) and np.all(t.h[:, -4:] == 0)
    inner = slice(4 + 10, -4 - 10)                                    # beyond relax zone + 2 km taper at 200 m
    err = np.abs(t.h[inner, inner] - (exact - base)[inner, inner]).max()
    print(f"  plane: max error inside the taper {err:.3f} m")
    assert err < 0.5
    assert t.h[-15, 20] > t.h[15, 20] and t.h[30, -15] > t.h[30, 15]   # east and north are up


def test_cell_mean_and_smoothing():
    g = grid()
    bump = lambda e, n: 250.0 + 400.0 * np.exp(-((e - 1000.0) ** 2 + (n + 500.0) ** 2) / (2 * 800.0 ** 2))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'dem.tif')
        write_dem(p, bump)
        t0 = Terrain.from_dem_file(g, p, LAT0, LON0, smooth=0.0)
        t1 = Terrain.from_dem_file(g, p, LAT0, LON0, smooth=1.0)
    i, j = np.unravel_index(np.argmax(t0.h), t0.h.shape)
    xc, yc = g.x[i] - 0.5 * g.nx * g.dx, g.y[j] - 0.5 * g.ny * g.dy
    print(f"  bump: peak at ({xc:.0f}, {yc:.0f}) m (true 1000, −500), {t0.h.max() + t0.h_base:.1f} m a.s.l.; "
          f"smoothed {t1.h.max() + t1.h_base:.1f}")
    assert abs(xc - 1000.0) <= g.dx and abs(yc + 500.0) <= g.dy
    assert 640.0 < t0.h.max() + t0.h_base <= 650.0                    # cell mean slightly below the 650 m peak
    assert t1.h.max() < t0.h.max()
    assert abs(t0.h_base - 250.0) < 0.5


def test_missing_coverage():
    g = grid()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'dem.tif')
        write_dem(p, lambda e, n: 0 * e + 300.0)
        try:
            Terrain.from_dem_file(g, p, 45.0, 10.0)
        except FileNotFoundError as ex:
            print(f"  outside the DEM: {ex}")
        else:
            raise AssertionError("no error for a domain outside the DEM")


def test_feldbach_glo30():
    d = os.path.join(os.path.dirname(__file__), '..', 'data', 'dem', 'copernicus_glo30')
    if not os.path.isdir(d):
        print("  (no GLO-30 tiles — skipped)")
        return
    g = grid(220, 160, 100.0)
    t = Terrain.from_dem_file(g, d, LAT0, LON0, smooth=1.0)
    s = t.stats()
    slope = np.degrees(np.arctan(np.hypot(*np.gradient(t.h, g.dx))))
    print(f"  Feldbach 22 × 16 km at 100 m: base {t.h_base:.0f} m a.s.l., relief {s['h_max']:.0f} m "
          f"(top {t.h_base + s['h_max']:.0f} m), mean {s['h_mean']:.0f} m, slope median {np.median(slope):.1f}°, "
          f"95 % {np.percentile(slope, 95):.1f}°, max {slope.max():.1f}°")
    assert 150.0 < t.h_base < 350.0 and 100.0 < s['h_max'] < 500.0


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print(f"{name}: ok")
