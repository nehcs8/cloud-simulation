#!/bin/bash
# Feldbach 2019-06-29 (clear day), 32² flat periodic, 05–17 UTC, with the forcing of run fb20190629 (±100 km w,
# BL-following nudging τ 1 h, sponge to ARA, clear-sky cooling 2.5/3.5–10/12 km). Lilly stability correction on/off ×
# evaporative fraction FB_EF 0.6 / 0.4 / 0.3, to see which closes the afternoon BL bias of fb20190629 (−1.6 K, +1.3 g/kg).
# 1 thread each, 6 side by side; ARA comparison of each at the end. Start with:
#   systemd-run --user --unit=fbflat4-ef --working-directory="$PWD" /bin/bash outputs/logs/launch/fbflat4_ef.sh
COMMON=(feldbach 43200 "FB_DATE='2019-06-29'" FB_T0=5.0 NX=32 NY=32 "TERRAIN_TYPE='flat'" "BC_X='periodic'" "BC_Y='periodic'"
        "OPEN_INFLOW_REF='sounding'" SNAPSHOT_EVERY=900.0 "FB_W_SOURCE='w_box100'" LS_NUDGE_FOLLOW_BL=300.0 LS_NUDGE_TAU=3600.0
        RAD_COOLING=-1.5 RAD_Z_TOP=10000.0 RAD_Z_ZERO=12000.0 RAD_Z_BOT0=2500.0 RAD_Z_BOT1=3500.0)
run() { tag=$1; shift; NUMBA_NUM_THREADS=1 MPLBACKEND=Agg ./venv/bin/python3 run_case.py "${COMMON[@]}" "$@" TAG=$tag \
        > outputs/logs/$tag.runner.log 2>&1
        RUN=$(ls -d runs/*_feldbach_720min_$tag | tail -n 1)
        MPLBACKEND=Agg ./venv/bin/python3 scripts/compare_feldbach_ara.py $RUN > outputs/logs/compare_$tag.txt 2>&1; }
for st in on off; do
  S=$([ $st = on ] && echo True || echo False)
  for ef in 0.6 0.4 0.3; do
    run fb4_stab${st}_ef${ef/./} SGS_STABILITY=$S FB_EF=$ef &
  done
done
wait
