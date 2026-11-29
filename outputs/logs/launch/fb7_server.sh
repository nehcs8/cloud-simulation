#!/bin/bash
# First run set on the WEGC server wegc203106 (2026-11-29), all jobs side by side (scaling test: >2 threads per run gain
# almost nothing, 1.23x at 32 threads), ~7 cores in total:
#  3-D (real terrain, open BCs + precursor, 05-17 UTC, 1-min snapshots -> mp4, then thinned), 2 threads each, adopted
#  forcing from fb6 (w_ls +-50 km, horizontal advection only above BL top + 300 m, BL-following nudging tau 1 h, sponge,
#  clear-sky cooling 2.5/3.5-10/12 km, stab on):
#    fb7_20190629       2019-06-29, FB_EF 0.5
#    fb7_20140818       2014-08-18, FB_EF 0.6
#  flat 32x32 periodic tests of the 2014-08-18 BL that fb6 left ~1 K cold AND ~1 g/kg dry, 1 thread each:
#    fb7f_rn10          FB_RN_FRAC 1.0 (was 0.9): more total surface flux, same EF
#    fb7f_rn10_ef07     FB_RN_FRAC 1.0, FB_EF 0.7
#    fb7f_rn10_advbl    FB_RN_FRAC 1.0 + ARA box advection in the BL too (LS_ADV_FOLLOW_BL off, fixed ramp moved below
#                       the ground: full advection at all heights; in ARA it is -0.25 K/h, +0.15 g/kg/h in the lowest 500 m)
# Each run ends with the ARA comparison (outputs/logs/compare_<tag>.txt). Start from the repo root with:
#   nohup bash outputs/logs/launch/fb7_server.sh > outputs/logs/fb7_server.log 2>&1 &
ADOPTED=(SGS_STABILITY=True "FB_W_SOURCE='w_box50'" LS_ADV_FOLLOW_BL=300.0 LS_NUDGE_FOLLOW_BL=300.0 LS_NUDGE_TAU=3600.0
         RAD_COOLING=-1.5 RAD_Z_TOP=10000.0 RAD_Z_ZERO=12000.0 RAD_Z_BOT0=2500.0 RAD_Z_BOT1=3500.0)
FLAT=(NX=32 NY=32 "TERRAIN_TYPE='flat'" "BC_X='periodic'" "BC_Y='periodic'" "OPEN_INFLOW_REF='sounding'")

threads() { echo NUMBA_NUM_THREADS=$1 OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 MPLBACKEND=Agg; }

compare() { RUN=$(ls -d runs/*_feldbach_720min_$1 | tail -n 1)
            MPLBACKEND=Agg ./venv/bin/python3 scripts/compare_feldbach_ara.py $RUN > outputs/logs/compare_$1.txt 2>&1; }

run3d() { tag=$1; mp4=$2; shift 2
          env $(threads 2) ./venv/bin/python3 run_case.py feldbach 43200 FB_T0=5.0 SNAPSHOT_EVERY=60.0 "${ADOPTED[@]}" "$@" \
              TAG=$tag > outputs/logs/$tag.runner.log 2>&1 || { echo "$(date '+%F %T') $tag FAILED"; return; }
          compare $tag
          RUN=$(ls -d runs/*_feldbach_720min_$tag | tail -n 1)
          cp outputs/logs/$tag.runner.log $RUN/runner.log
          env $(threads 2) VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow ./venv/bin/python3 scripts/finish_run.py $RUN \
              --out cloud_gifs/$mp4 > outputs/logs/finish_$tag.txt 2>&1 || echo "$(date '+%F %T') $tag mp4 FAILED"
          echo "$(date '+%F %T') $tag done"; }

runflat() { tag=$1; shift
            env $(threads 1) ./venv/bin/python3 run_case.py feldbach 43200 FB_T0=5.0 SNAPSHOT_EVERY=900.0 "${FLAT[@]}" \
                "${ADOPTED[@]}" "$@" TAG=$tag > outputs/logs/$tag.runner.log 2>&1 || { echo "$(date '+%F %T') $tag FAILED"; return; }
            compare $tag
            echo "$(date '+%F %T') $tag done"; }

mkdir -p cloud_gifs
echo "$(date '+%F %T') $(hostname): load $(cut -d' ' -f1-3 /proc/loadavg), free on /home: $(df -h --output=avail /home | tail -1)"
run3d fb7_20190629 20261129_feldbach_20190629_adopted_05-17utc.mp4 "FB_DATE='2019-06-29'" FB_EF=0.5 &
run3d fb7_20140818 20261129_feldbach_20140818_adopted_05-17utc.mp4 "FB_DATE='2014-08-18'" FB_EF=0.6 &
D14=("FB_DATE='2014-08-18'")
runflat fb7f_rn10       "${D14[@]}" FB_EF=0.6 FB_RN_FRAC=1.0 &
runflat fb7f_rn10_ef07  "${D14[@]}" FB_EF=0.7 FB_RN_FRAC=1.0 &
runflat fb7f_rn10_advbl "${D14[@]}" FB_EF=0.6 FB_RN_FRAC=1.0 LS_ADV_FOLLOW_BL=None FB_ADV_Z0=-200.0 FB_ADV_Z1=-100.0 &
wait
echo "$(date '+%F %T') all done"
