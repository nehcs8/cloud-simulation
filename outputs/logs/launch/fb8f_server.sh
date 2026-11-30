#!/bin/bash
# fb8f (2026-11-30, WEGC server): flat 32x32 periodic runs, 05-17 UTC, with the new 2 m diagnostic, adopted forcing
# (w_ls +-50 km, horizontal advection only above BL top + 300 m, BL-following nudging tau 1 h, sponge, clear-sky cooling
# 2.5/3.5-10/12 km, stab on, FB_RN_FRAC 0.9 default). Question: is the model (and ARA) too dry near the ground against
# WegenerNet on both days, and how far can surface evaporation move 2 m q_v, at what cost in 2 m theta?
#   fb8f_20190629_ef05   2019-06-29, adopted EF 0.5
#   fb8f_20190629_ef07   2019-06-29, EF 0.7
#   fb8f_20140818_ef06   2014-08-18, adopted EF 0.6
#   fb8f_20140818_ef08   2014-08-18, EF 0.8
# 4 runs x 1 thread side by side (~35 min). Each run: ARA comparison (outputs/logs/compare_<tag>.txt); at the end one
# WegenerNet comparison per day with both of its runs (outputs/logs/compare_wn_<first tag>+1.txt + figure).
# Needs data/wegenernet/WN_L2_BD_v7_UTM_TF1_UTC_<date>.nc. Start from the repo root with:
#   nohup bash outputs/logs/launch/fb8f_server.sh > outputs/logs/fb8f_server.log 2>&1 &
ADOPTED=(SGS_STABILITY=True "FB_W_SOURCE='w_box50'" LS_ADV_FOLLOW_BL=300.0 LS_NUDGE_FOLLOW_BL=300.0 LS_NUDGE_TAU=3600.0
         RAD_COOLING=-1.5 RAD_Z_TOP=10000.0 RAD_Z_ZERO=12000.0 RAD_Z_BOT0=2500.0 RAD_Z_BOT1=3500.0)
FLAT=(NX=32 NY=32 "TERRAIN_TYPE='flat'" "BC_X='periodic'" "BC_Y='periodic'" "OPEN_INFLOW_REF='sounding'")

threads() { echo NUMBA_NUM_THREADS=$1 OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 MPLBACKEND=Agg; }
lastrun() { ls -d runs/*_feldbach_720min_$1 | tail -n 1; }

runflat() { tag=$1; shift
            env $(threads 1) ./venv/bin/python3 run_case.py feldbach 43200 FB_T0=5.0 SNAPSHOT_EVERY=900.0 "${FLAT[@]}" \
                "${ADOPTED[@]}" "$@" TAG=$tag > outputs/logs/$tag.runner.log 2>&1 || { echo "$(date '+%F %T') $tag FAILED"; return; }
            MPLBACKEND=Agg ./venv/bin/python3 scripts/compare_feldbach_ara.py $(lastrun $tag) > outputs/logs/compare_$tag.txt 2>&1
            echo "$(date '+%F %T') $tag done"; }

mkdir -p outputs/logs outputs/plots
echo "$(date '+%F %T') $(hostname): load $(cut -d' ' -f1-3 /proc/loadavg), free on /home: $(df -h --output=avail /home | tail -1)"
for f in data/wegenernet/WN_L2_BD_v7_UTM_TF1_UTC_2019-06-29.nc data/wegenernet/WN_L2_BD_v7_UTM_TF1_UTC_2014-08-18.nc; do
    [ -f $f ] || echo "WARNING: $f missing, the WegenerNet comparison will fail"
done
runflat fb8f_20190629_ef05 "FB_DATE='2019-06-29'" FB_EF=0.5 &
runflat fb8f_20190629_ef07 "FB_DATE='2019-06-29'" FB_EF=0.7 &
runflat fb8f_20140818_ef06 "FB_DATE='2014-08-18'" FB_EF=0.6 &
runflat fb8f_20140818_ef08 "FB_DATE='2014-08-18'" FB_EF=0.8 &
wait
for pair in "fb8f_20190629_ef05 fb8f_20190629_ef07" "fb8f_20140818_ef06 fb8f_20140818_ef08"; do
    set -- $pair
    MPLBACKEND=Agg ./venv/bin/python3 scripts/compare_feldbach_wegenernet.py $(lastrun $1) $(lastrun $2) \
        > outputs/logs/compare_wn_$1.log 2>&1 && echo "$(date '+%F %T') WegenerNet comparison $1 + $2 done" \
        || echo "$(date '+%F %T') WegenerNet comparison $1 FAILED, see outputs/logs/compare_wn_$1.log"
done
echo "$(date '+%F %T') all done"
