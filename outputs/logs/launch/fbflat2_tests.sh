#!/bin/bash
# Feldbach 2014-08-18 forcing tests (step 1 of the 2026-11-19 plan), 32² flat periodic, 05–17 UTC. All runs: SGS_THETA0,
# Lilly stability correction, sponge toward ARA's current profile (SPONGE_LS_REF, default), clear-sky cooling
# −1.5 K/day up to 10 km (→ 0 at 12 km). Variants: base; nudging that follows the BL top (+300 m, 500 m ramp, τ 1 h);
# w from the ±100 km box; w = 0 below 2.5 km (full at 3.5 km); BL-following nudging + ±100 km w. 1 thread each.
# Start with:
#   systemd-run --user --unit=fbflat2-tests --working-directory="$PWD" /bin/bash outputs/logs/launch/fbflat2_tests.sh
COMMON=(feldbach 43200 "FB_DATE='2014-08-18'" FB_T0=5.0 NX=32 NY=32 "TERRAIN_TYPE='flat'" "BC_X='periodic'" "BC_Y='periodic'"
        "OPEN_INFLOW_REF='sounding'" SNAPSHOT_EVERY=900.0 SGS_STABILITY=True RAD_COOLING=-1.5 RAD_Z_TOP=10000.0
        RAD_Z_ZERO=12000.0)
NUDGE_BL=(LS_NUDGE_FOLLOW_BL=300.0 LS_NUDGE_TAU=3600.0)
run() { tag=$1; shift; NUMBA_NUM_THREADS=1 MPLBACKEND=Agg ./venv/bin/python3 run_case.py "${COMMON[@]}" "$@" TAG=$tag \
        > outputs/logs/$tag.runner.log 2>&1; }
run fb2_base &
run fb2_nudgebl "${NUDGE_BL[@]}" &
run fb2_wbox100 "FB_W_SOURCE='w_box100'" &
run fb2_wz3 "FB_W_RAMP='z'" &
run fb2_combo "${NUDGE_BL[@]}" "FB_W_SOURCE='w_box100'" &
wait
