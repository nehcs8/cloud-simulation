#!/bin/bash
# Feldbach 2014-08-18, 32² flat periodic, 05–17 UTC: the combo forcing of run fb20140818c (±100 km w, BL-following
# nudging τ 1 h, sponge to ARA, clear-sky cooling 2.5/3.5–10/12 km) with and without the Lilly stability correction,
# to see how much of the BL cold bias (−1.3 K) the correction causes. 4 threads each.
#   systemd-run --user --unit=fbflat3-stab --working-directory="$PWD" /bin/bash outputs/logs/launch/fbflat3_stab.sh
COMMON=(feldbach 43200 "FB_DATE='2014-08-18'" FB_T0=5.0 NX=32 NY=32 "TERRAIN_TYPE='flat'" "BC_X='periodic'" "BC_Y='periodic'"
        "OPEN_INFLOW_REF='sounding'" SNAPSHOT_EVERY=900.0 "FB_W_SOURCE='w_box100'" LS_NUDGE_FOLLOW_BL=300.0 LS_NUDGE_TAU=3600.0
        RAD_COOLING=-1.5 RAD_Z_TOP=10000.0 RAD_Z_ZERO=12000.0 RAD_Z_BOT0=2500.0 RAD_Z_BOT1=3500.0)
run() { tag=$1; shift; NUMBA_NUM_THREADS=4 MPLBACKEND=Agg ./venv/bin/python3 run_case.py "${COMMON[@]}" "$@" TAG=$tag \
        > outputs/logs/$tag.runner.log 2>&1; }
run fb3_stab_on SGS_STABILITY=True &
run fb3_stab_off SGS_STABILITY=False &
wait
