#!/bin/bash
# Feldbach 2014-08-18 sensitivity tests, 32² flat periodic, 05–17 UTC (with SGS_THETA0): control, w_ls on the advection
# ramp, Lilly stability correction, surface fluxes (all of R_n, EF 0.7). 1 thread each, side by side.
COMMON=(feldbach 43200 "FB_DATE='2014-08-18'" FB_T0=5.0 NX=32 NY=32 "TERRAIN_TYPE='flat'" "BC_X='periodic'" "BC_Y='periodic'"
        "OPEN_INFLOW_REF='sounding'" SNAPSHOT_EVERY=900.0)
run() { tag=$1; shift; NUMBA_NUM_THREADS=1 MPLBACKEND=Agg ./venv/bin/python3 run_case.py "${COMMON[@]}" "$@" TAG=$tag \
        > outputs/logs/$tag.runner.log 2>&1; }
run fbflat_ctl &
run fbflat_wramp "FB_W_RAMP='adv'" &
run fbflat_stab SGS_STABILITY=True &
run fbflat_flux FB_RN_FRAC=1.0 FB_EF=0.7 &
wait
