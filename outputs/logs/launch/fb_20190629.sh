#!/bin/bash
# Feldbach real day 2019-06-29 (ARA: clear-sky dry convective BL, no cloud at 14 and 17 UTC, no rain), 05–17 UTC, real
# terrain + open BCs, with the forcing of run fb20140818c: w_ls from the ±100 km box, nudging that follows the BL top
# (+300 m, 500 m ramp, τ 1 h), sponge toward ARA's current profile, clear-sky cooling −1.5 K/day between 2.5/3.5 and
# 10/12 km. Lilly stability correction from the first argument (True/False, set by the 2026-11-22 flat on/off test).
# Then mp4 from the 1-min snapshots and thinning. Start with:
#   systemd-run --user --unit=fb-20190629 --working-directory="$PWD" /bin/bash outputs/logs/launch/fb_20190629.sh True
set -e
STAB=${1:?SGS_STABILITY True or False}
TAG=fb20190629
MPLBACKEND=Agg ./venv/bin/python3 run_case.py feldbach 43200 "FB_DATE='2019-06-29'" FB_T0=5.0 SNAPSHOT_EVERY=60.0 \
  SGS_STABILITY=$STAB "FB_W_SOURCE='w_box100'" LS_NUDGE_FOLLOW_BL=300.0 LS_NUDGE_TAU=3600.0 \
  RAD_COOLING=-1.5 RAD_Z_TOP=10000.0 RAD_Z_ZERO=12000.0 RAD_Z_BOT0=2500.0 RAD_Z_BOT1=3500.0 \
  TAG=$TAG > outputs/logs/$TAG.runner.log 2>&1
RUN=$(ls -d runs/*_feldbach_720min_$TAG | tail -n 1)
cp outputs/logs/$TAG.runner.log $RUN/runner.log
VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow ./venv/bin/python3 scripts/finish_run.py $RUN \
  --out cloud_gifs/20261122_feldbach_20190629_clear_05-17utc.mp4 > outputs/logs/finish_$TAG.txt 2>&1
