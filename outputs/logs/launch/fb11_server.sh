#!/bin/bash
# fb11 (2026-12-06, WEGC server): the settled setup in 3-D for full days + flat tests of the too-deep 2014 BL.
# Setup since fb9f/fb10f: adopted forcing (w_ls +-50 km, horizontal advection only above BL top + 300 m, BL-following
# nudging tau 1 h, sponge, clear-sky cooling 2.5/3.5-10/12 km, stab on), drag fix (default), fixed 2 m diagnostic.
#  3-D (real terrain, open BCs + precursor, 05-17 UTC, 1-min snapshots), 2 threads each, ~13 h:
#    fb11_20190629   2019-06-29, FB_RN_FRAC 1.1, EF 0.6 (adopted since fb9f)
#    fb11_20140818   2014-08-18, EF 0.6
#    each: ARA + WegenerNet comparison, then scripts/server_finish.sh = mp4 on the server (cloud_gifs/), snapshots
#    thinned to 300 s, run archived. Download only the mp4s.
#  flat 32x32 periodic, 2014-08-18 EF 0.6, 1 thread each (~35 min). fb10f_20140818_ef06 is the control: BL ~1700 m vs
#  ARA ~1300 m, BL -1 K / -1...-3 g/kg vs WN 2 m, 1-3 km cooling to -1.1 K vs ARA. Four ways to keep the lid:
#    fb11f_box28      FB_W_SOURCE big_w: w_ls from the same +-28 km box as the advection (consistent pair; on 2019 this
#                     fixed the 1-3 km layer, but on 2014 the small box holds the local thermal circulation)
#    fb11f_nudgefix   nudging toward ARA at FIXED heights above ARA's BL top (1.3 -> 1.8 km, tau 1 h) instead of following
#                     the model's own BL top: does holding ARA's lid cap the BL, and what does that do to the 2 m values?
#    fb11f_nudge30    BL-following nudging, tighter: BL top + 100 m, tau 30 min
#    fb11f_advoff1k   horizontal advection off up to BL top + 1 km (instead of + 300 m): is the box-advection cooling and
#                     moistening just above the BL what weakens the lid?
#  then one WegenerNet comparison of the control + the 4 tests, ARA comparison per run, flat runs archived.
# ~8 cores in total. Start from the repo root (survives logout) with:
#   systemd-run --user --unit=fb11 --working-directory=$PWD bash -c 'bash outputs/logs/launch/fb11_server.sh > outputs/logs/fb11_server.log 2>&1'
# check: systemctl --user status fb11; cat outputs/logs/fb11_server.log; tail -n 2 outputs/logs/fb11_*.runner.log
ADOPTED=(SGS_STABILITY=True "FB_W_SOURCE='w_box50'" LS_ADV_FOLLOW_BL=300.0 LS_NUDGE_FOLLOW_BL=300.0 LS_NUDGE_TAU=3600.0
         RAD_COOLING=-1.5 RAD_Z_TOP=10000.0 RAD_Z_ZERO=12000.0 RAD_Z_BOT0=2500.0 RAD_Z_BOT1=3500.0)
FLAT=(NX=32 NY=32 "TERRAIN_TYPE='flat'" "BC_X='periodic'" "BC_Y='periodic'" "OPEN_INFLOW_REF='sounding'")
D14=("FB_DATE='2014-08-18'" FB_EF=0.6)
D19=("FB_DATE='2019-06-29'" FB_EF=0.6 FB_RN_FRAC=1.1)

threads() { echo NUMBA_NUM_THREADS=$1 OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 MPLBACKEND=Agg; }
lastrun() { ls -d runs/*_feldbach_720min_$1 | tail -n 1; }
compare_ara() { MPLBACKEND=Agg ./venv/bin/python3 scripts/compare_feldbach_ara.py $(lastrun $1) > outputs/logs/compare_$1.txt 2>&1; }
compare_wn() { MPLBACKEND=Agg ./venv/bin/python3 scripts/compare_feldbach_wegenernet.py "$@" > outputs/logs/compare_wn_$(basename $1).log 2>&1 \
               || echo "$(date '+%F %T') WegenerNet comparison $(basename $1) FAILED"; }

run3d() { tag=$1; mp4=$2; shift 2
          env $(threads 2) ./venv/bin/python3 run_case.py feldbach 43200 FB_T0=5.0 SNAPSHOT_EVERY=60.0 "${ADOPTED[@]}" "$@" \
              TAG=$tag > outputs/logs/$tag.runner.log 2>&1 || echo "$(date '+%F %T') $tag FAILED (finishing what is there)"
          RUN=$(lastrun $tag); [ -n "$RUN" ] || return
          cp outputs/logs/$tag.runner.log $RUN/runner.log
          compare_ara $tag
          compare_wn $RUN
          bash scripts/server_finish.sh $RUN $mp4 2
          echo "$(date '+%F %T') $tag done"; }

runflat() { tag=$1; shift
            env $(threads 1) ./venv/bin/python3 run_case.py feldbach 43200 FB_T0=5.0 SNAPSHOT_EVERY=900.0 "${FLAT[@]}" \
                "${ADOPTED[@]}" "$@" TAG=$tag > outputs/logs/$tag.runner.log 2>&1 || { echo "$(date '+%F %T') $tag FAILED"; return; }
            compare_ara $tag
            echo "$(date '+%F %T') $tag done"; }

mkdir -p outputs/logs outputs/plots cloud_gifs
echo "$(date '+%F %T') $(hostname): load $(cut -d' ' -f1-3 /proc/loadavg), free on /home: $(df -h --output=avail /home | tail -1)"
for f in data/wegenernet/WN_L2_BD_v7_UTM_TF1_UTC_2019-06-29.nc data/wegenernet/WN_L2_BD_v7_UTM_TF1_UTC_2014-08-18.nc; do
    [ -f $f ] || echo "WARNING: $f missing, the WegenerNet comparison will fail"
done
run3d fb11_20190629 20261206_feldbach_20190629_fb11_05-17utc.mp4 "${D19[@]}" &
run3d fb11_20140818 20261206_feldbach_20140818_fb11_05-17utc.mp4 "${D14[@]}" &
(
  runflat fb11f_box28    "${D14[@]}" "FB_W_SOURCE='big_w'" &
  runflat fb11f_nudgefix "${D14[@]}" LS_NUDGE_FOLLOW_BL=None LS_NUDGE_Z0=1300.0 LS_NUDGE_Z1=1800.0 &
  runflat fb11f_nudge30  "${D14[@]}" LS_NUDGE_FOLLOW_BL=100.0 LS_NUDGE_TAU=1800.0 &
  runflat fb11f_advoff1k "${D14[@]}" LS_ADV_FOLLOW_BL=1000.0 &
  wait
  CTL=$(lastrun fb10f_20140818_ef06)
  compare_wn ${CTL:+$CTL} $(for t in fb11f_box28 fb11f_nudgefix fb11f_nudge30 fb11f_advoff1k; do lastrun $t; done)
  ./venv/bin/python3 scripts/compare_runs_wind.py ${CTL:+$CTL} $(for t in fb11f_box28 fb11f_nudgefix fb11f_nudge30 fb11f_advoff1k; do lastrun $t; done) \
      > outputs/logs/compare_wind_fb11f.txt 2>&1
  bash scripts/archive_run.sh $(for t in fb11f_box28 fb11f_nudgefix fb11f_nudge30 fb11f_advoff1k; do lastrun $t; done)
  echo "$(date '+%F %T') flat tests done"
) &
wait
echo "$(date '+%F %T') all done"
