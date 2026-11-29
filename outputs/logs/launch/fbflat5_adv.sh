#!/bin/bash
# Feldbach 2019-06-29 (clear day), 32² flat periodic, 05–17 UTC, stab on + FB_EF 0.4 (best of fb4), forcing of fb20190629
# otherwise (BL-following nudging τ 1 h, sponge to ARA, clear-sky cooling 2.5/3.5–10/12 km). Tests the advection/subsidence
# mismatch found 2026-11-23 (docs/PLAN_feldbach_realdays.md): advection kept out of the BL + 300 m (LS_ADV_FOLLOW_BL) with
# ±100 / ±50 km w, and w + advection both from the ±28 km box. Control: fb4_stabon_ef04. 3 runs × 1 thread (a niced NN training
# shares the CPU). ARA comparison of each at the end. Start with:
#   systemd-run --user --unit=fbflat5-adv --working-directory="$PWD" /bin/bash outputs/logs/launch/fbflat5_adv.sh
COMMON=(feldbach 43200 "FB_DATE='2019-06-29'" FB_T0=5.0 NX=32 NY=32 "TERRAIN_TYPE='flat'" "BC_X='periodic'" "BC_Y='periodic'"
        "OPEN_INFLOW_REF='sounding'" SNAPSHOT_EVERY=900.0 LS_NUDGE_FOLLOW_BL=300.0 LS_NUDGE_TAU=3600.0
        RAD_COOLING=-1.5 RAD_Z_TOP=10000.0 RAD_Z_ZERO=12000.0 RAD_Z_BOT0=2500.0 RAD_Z_BOT1=3500.0 SGS_STABILITY=True FB_EF=0.4)
run() { tag=$1; shift; NUMBA_NUM_THREADS=1 MPLBACKEND=Agg ./venv/bin/python3 run_case.py "${COMMON[@]}" "$@" TAG=$tag \
        > outputs/logs/$tag.runner.log 2>&1
        RUN=$(ls -d runs/*_feldbach_720min_$tag | tail -n 1)
        MPLBACKEND=Agg ./venv/bin/python3 scripts/compare_feldbach_ara.py $RUN > outputs/logs/compare_$tag.txt 2>&1; }
run fb5_advbl_w100 "FB_W_SOURCE='w_box100'" LS_ADV_FOLLOW_BL=300.0 &
run fb5_advbl_w50 "FB_W_SOURCE='w_box50'" LS_ADV_FOLLOW_BL=300.0 &
run fb5_box28 "FB_W_SOURCE='big_w'" &
wait
