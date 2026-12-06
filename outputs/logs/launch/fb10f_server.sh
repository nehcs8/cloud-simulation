#!/bin/bash
# fb10f (2026-12-06, WEGC server): flat 32x32 periodic runs, 05-17 UTC — the fb9f set again with the surface-drag fix
# (SFC_USTAR_LEGACY False, now the default: stress u* from the prescribed fluxes with convective gustiness,
# surface_layer.mo_solve; the old u* had a dimensionally wrong Obukhov length and collapsed in light wind).
# Heat and moisture fluxes are unchanged (prescribed), so any difference to fb9f is the drag -> BL wind -> mixing.
#   fb10f_20190629_ef05        = fb9f_20190629_ef05        + drag fix
#   fb10f_20190629_rn11_ef06   = fb9f_20190629_rn11_ef06   + drag fix   (adopted for 2019-06-29 since fb9f)
#   fb10f_20140818_ef06        = fb9f_20140818_ef06        + drag fix   (adopted for 2014-08-18)
#   fb10f_20140818_ef07        = fb9f_20140818_ef07        + drag fix
# Each run: ARA comparison; then one WegenerNet comparison per pair fb9f vs fb10f (same settings, old vs new drag),
# outputs/logs/compare_wn_fb9f_<..>+1.txt is overwritten by the pair table (fb9f run first, fb10f second), and a BL wind
# table per pair (scripts/compare_runs_wind.py) in outputs/logs/compare_wind_drag_<date_settings>.txt.
# Needs the fb9f runs in runs/ (or their archive links). 4 runs x 1 thread (~35 min), then the runs are archived.
# Start from the repo root (survives logout) with:
#   systemd-run --user --unit=fb10f --working-directory=$PWD bash -c 'bash outputs/logs/launch/fb10f_server.sh > outputs/logs/fb10f_server.log 2>&1'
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
runflat fb10f_20190629_ef05      "FB_DATE='2019-06-29'" FB_EF=0.5 &
runflat fb10f_20190629_rn11_ef06 "FB_DATE='2019-06-29'" FB_EF=0.6 FB_RN_FRAC=1.1 &
runflat fb10f_20140818_ef06      "FB_DATE='2014-08-18'" FB_EF=0.6 &
runflat fb10f_20140818_ef07      "FB_DATE='2014-08-18'" FB_EF=0.7 &
wait
for t in 20190629_ef05 20190629_rn11_ef06 20140818_ef06 20140818_ef07; do
    MPLBACKEND=Agg ./venv/bin/python3 scripts/compare_feldbach_wegenernet.py $(lastrun fb9f_$t) $(lastrun fb10f_$t) \
        > outputs/logs/compare_wn_drag_$t.log 2>&1 && echo "$(date '+%F %T') WegenerNet comparison fb9f vs fb10f $t done" \
        || echo "$(date '+%F %T') WegenerNet comparison $t FAILED, see outputs/logs/compare_wn_drag_$t.log"
    ./venv/bin/python3 scripts/compare_runs_wind.py $(lastrun fb9f_$t) $(lastrun fb10f_$t) > outputs/logs/compare_wind_drag_$t.txt 2>&1
done
# runs off /home: to /data/reloclim/sic/runs, symlinks left in runs/ (scripts/archive_run.sh)
bash scripts/archive_run.sh $(for t in fb10f_20190629_ef05 fb10f_20190629_rn11_ef06 fb10f_20140818_ef06 fb10f_20140818_ef07; do lastrun $t; done)
echo "$(date '+%F %T') all done"
