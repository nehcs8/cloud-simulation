#!/bin/bash
# fb9f (2026-12-06, WEGC server): flat 32x32 periodic runs, 05-17 UTC, adopted forcing, with the FIXED 2 m diagnostic
# (fb8f's 2 m values were up to +11 K off in the light-wind mornings: the diagnostic used the stress u*, which collapses
# in calm air; it now has its own Monin-Obukhov solution with convective gustiness). fb8f at midday: on 2019 EF 0.5
# gets 2 m theta right but is ~2 g/kg dry, EF 0.7 gets q_v nearly right but is ~2 K cold -> the surface gets too
# little energy in total (ARA Rn ~10 % below the WN station, x FB_RN_FRAC 0.9). On 2014 SHF+LHF already ~ WN Rn and
# EF 0.8 makes fog/a deck, so not a flux problem there.
#   fb9f_20190629_ef05        2019-06-29, adopted (rerun for clean 2 m values)
#   fb9f_20190629_rn11_ef06   2019-06-29, FB_RN_FRAC 1.1 (SHF+LHF ~ 0.9 x WN-observed Rn) and EF 0.6
#   fb9f_20140818_ef06        2014-08-18, adopted (rerun for clean 2 m values)
#   fb9f_20140818_ef07        2014-08-18, EF 0.7 (between adopted and the foggy 0.8)
# 4 runs x 1 thread side by side (~35 min). Start from the repo root (survives logout, Linger=yes) with:
#   systemd-run --user --unit=fb9f --working-directory=$PWD bash -c 'bash outputs/logs/launch/fb9f_server.sh > outputs/logs/fb9f_server.log 2>&1'
# check:  systemctl --user status fb9f;  cat outputs/logs/fb9f_server.log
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
runflat fb9f_20190629_ef05      "FB_DATE='2019-06-29'" FB_EF=0.5 &
runflat fb9f_20190629_rn11_ef06 "FB_DATE='2019-06-29'" FB_EF=0.6 FB_RN_FRAC=1.1 &
runflat fb9f_20140818_ef06      "FB_DATE='2014-08-18'" FB_EF=0.6 &
runflat fb9f_20140818_ef07      "FB_DATE='2014-08-18'" FB_EF=0.7 &
wait
for pair in "fb9f_20190629_ef05 fb9f_20190629_rn11_ef06" "fb9f_20140818_ef06 fb9f_20140818_ef07"; do
    set -- $pair
    MPLBACKEND=Agg ./venv/bin/python3 scripts/compare_feldbach_wegenernet.py $(lastrun $1) $(lastrun $2) \
        > outputs/logs/compare_wn_$1.log 2>&1 && echo "$(date '+%F %T') WegenerNet comparison $1 + $2 done" \
        || echo "$(date '+%F %T') WegenerNet comparison $1 FAILED, see outputs/logs/compare_wn_$1.log"
done
# runs off /home: to /data/reloclim/sic/runs, symlinks left in runs/ (scripts/archive_run.sh)
bash scripts/archive_run.sh $(for t in fb9f_20190629_ef05 fb9f_20190629_rn11_ef06 fb9f_20140818_ef06 fb9f_20140818_ef07; do lastrun $t; done)
echo "$(date '+%F %T') all done"
