#!/bin/bash
# Feldbach real day 2014-08-18 (ARA: fair-weather shallow Cu, no rain), 05–17 UTC, real terrain + open BCs, with the
# forcing changes of the 2026-11-19 flat tests (best: "combo"): w_ls from the ±100 km box (the ±28 km box ascent was the
# local thermal circulation, which our own terrain has to make), nudging that follows the BL top (+300 m, 500 m ramp,
# τ 1 h), Lilly stability correction, sponge toward ARA's current profile, clear-sky cooling −1.5 K/day only between
# 2.5–3.5 km (ramp in) and 10–12 km (ramp out). Then mp4 from the 1-min snapshots and thinning. Start with:
#   systemd-run --user --unit=fb-20140818c --working-directory="$PWD" /bin/bash outputs/logs/launch/fb_20140818c.sh
set -e
TAG=fb20140818c
MPLBACKEND=Agg ./venv/bin/python3 run_case.py feldbach 43200 "FB_DATE='2014-08-18'" FB_T0=5.0 SNAPSHOT_EVERY=60.0 \
  SGS_STABILITY=True "FB_W_SOURCE='w_box100'" LS_NUDGE_FOLLOW_BL=300.0 LS_NUDGE_TAU=3600.0 \
  RAD_COOLING=-1.5 RAD_Z_TOP=10000.0 RAD_Z_ZERO=12000.0 RAD_Z_BOT0=2500.0 RAD_Z_BOT1=3500.0 \
  TAG=$TAG > outputs/logs/$TAG.runner.log 2>&1
RUN=$(ls -d runs/*_feldbach_720min_$TAG | tail -n 1)
cp outputs/logs/$TAG.runner.log $RUN/runner.log
VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow ./venv/bin/python3 scripts/finish_run.py $RUN \
  --out cloud_gifs/20261120_feldbach_20140818_shallowcu_combo_05-17utc.mp4 > outputs/logs/finish_$TAG.txt 2>&1
