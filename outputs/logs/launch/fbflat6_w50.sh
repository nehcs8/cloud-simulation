#!/bin/bash
# Feldbach flat 32² periodic, 05–17 UTC: the forcing chosen from fb5 (±50 km w, horizontal advection only above the BL top
# + 300 m via LS_ADV_FOLLOW_BL, BL-following nudging τ 1 h, sponge to ARA, clear-sky cooling 2.5/3.5–10/12 km, stab on)
# on both days: 2019-06-29 with FB_EF 0.5 (EF 0.4 left the BL warm/dry once the lid was right) and 2014-08-18 with FB_EF 0.6
# (does the setting carry over to the Cu day without bringing back the evening deck?). 2 runs × 1 thread (niced NN training
# shares the CPU). ARA comparison of each at the end. Start with:
#   systemd-run --user --unit=fbflat6-w50 --working-directory="$PWD" /bin/bash outputs/logs/launch/fbflat6_w50.sh
COMMON=(feldbach 43200 FB_T0=5.0 NX=32 NY=32 "TERRAIN_TYPE='flat'" "BC_X='periodic'" "BC_Y='periodic'"
        "OPEN_INFLOW_REF='sounding'" SNAPSHOT_EVERY=900.0 LS_NUDGE_FOLLOW_BL=300.0 LS_NUDGE_TAU=3600.0
        RAD_COOLING=-1.5 RAD_Z_TOP=10000.0 RAD_Z_ZERO=12000.0 RAD_Z_BOT0=2500.0 RAD_Z_BOT1=3500.0 SGS_STABILITY=True
        "FB_W_SOURCE='w_box50'" LS_ADV_FOLLOW_BL=300.0)
run() { tag=$1; shift; NUMBA_NUM_THREADS=1 MPLBACKEND=Agg ./venv/bin/python3 run_case.py "${COMMON[@]}" "$@" TAG=$tag \
        > outputs/logs/$tag.runner.log 2>&1
        RUN=$(ls -d runs/*_feldbach_720min_$tag | tail -n 1)
        MPLBACKEND=Agg ./venv/bin/python3 scripts/compare_feldbach_ara.py $RUN > outputs/logs/compare_$tag.txt 2>&1; }
run fb6_20190629_ef05 "FB_DATE='2019-06-29'" FB_EF=0.5 &
run fb6_20140818_ef06 "FB_DATE='2014-08-18'" FB_EF=0.6 &
wait
