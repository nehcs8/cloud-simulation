#!/bin/bash
# Thread-scaling test of the 3-D Feldbach setup (110×80 at 200 m on terrain, open BCs + full-size precursor, adopted forcing
# of 2026-11-23) on a new machine: one numba warm-up run, then 5 simulated minutes (~100 steps) for each NUMBA_NUM_THREADS in
# THREADS, one after the other. Result: s/step and wall-min per simulated hour per thread count → outputs/logs/scaling_<host>.txt.
# The test runs are deleted afterwards (they are only for timing). Takes ~30–60 min. Start from the repo root with:
#   nohup bash outputs/logs/launch/scaling_feldbach.sh > outputs/logs/scaling_$(hostname).log 2>&1 &
# Override the list with e.g.  THREADS="4 8 16" nohup bash ...
set -u
THREADS=${THREADS:-"1 2 4 8 12 16 24 32"}
HOST=$(hostname)
OUT=outputs/logs/scaling_$HOST.txt
COMMON=(feldbach 300 "FB_DATE='2019-06-29'" FB_T0=10.0 SNAPSHOT_EVERY=1.0e9 SGS_STABILITY=True FB_EF=0.5
        "FB_W_SOURCE='w_box50'" LS_ADV_FOLLOW_BL=300.0 LS_NUDGE_FOLLOW_BL=300.0 LS_NUDGE_TAU=3600.0
        RAD_COOLING=-1.5 RAD_Z_TOP=10000.0 RAD_Z_ZERO=12000.0 RAD_Z_BOT0=2500.0 RAD_Z_BOT1=3500.0)

# numpy's BLAS / OpenMP pools get the same count as numba, so nothing oversubscribes the machine
echo "$(date '+%F %T') $HOST: $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg)"
echo "warm-up (numba compile), 4 threads ..."
NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg \
    ./venv/bin/python3 run_case.py feldbach 30 "FB_DATE='2019-06-29'" FB_T0=10.0 SNAPSHOT_EVERY=1.0e9 TAG=scal_warm \
    > outputs/logs/scal_warm.runner.log 2>&1 || { echo "warm-up failed, see outputs/logs/scal_warm.runner.log"; exit 1; }

{
echo "Feldbach 3-D scaling on $HOST ($(nproc) CPUs), $(date '+%F %T'); 5 simulated min each, 10 UTC start"
printf "%8s %10s %12s %10s %8s\n" threads s/step wall-min/h speedup load
} > $OUT
base=""
for n in $THREADS; do
    tag=scal_t$n
    echo "$(date '+%T') $n threads ..."
    NUMBA_NUM_THREADS=$n OMP_NUM_THREADS=$n OPENBLAS_NUM_THREADS=$n MKL_NUM_THREADS=$n MPLBACKEND=Agg \
        ./venv/bin/python3 run_case.py "${COMMON[@]}" TAG=$tag > outputs/logs/$tag.runner.log 2>&1
    line=$(grep "Wall time" outputs/logs/$tag.runner.log)
    sps=$(echo "$line" | sed -E 's/.*\(([0-9.]+) s\/step.*/\1/')
    wmh=$(echo "$line" | sed -E 's/.*s\/step, ([0-9.]+) wall-min.*/\1/')
    [ -z "$base" ] && base=$sps
    spd=$(awk -v a="$base" -v b="$sps" 'BEGIN{ if (b > 0) printf "%.2f", a / b; else print "nan" }')
    printf "%8s %10s %12s %10s %8s\n" "$n" "$sps" "$wmh" "$spd" "$(cut -d' ' -f1 /proc/loadavg)" >> $OUT
done
rm -rf runs/*_feldbach_*_scal_*
echo "$(date '+%T') done:"; cat $OUT
