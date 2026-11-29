#!/bin/bash
# Rerun with SGS_THETA0 (θ₀ in the SGS diffusion, 2026-11-18). Feldbach real day 2014-08-18 (ARA: fair-weather shallow Cu, low cloud ~25 % at 14 UTC, no rain), 05–17 UTC (12 h),
# then mp4 from the 1-min snapshots and thinning. Start with:
#   systemd-run --user --unit=fb-20140818b --working-directory="$PWD" /bin/bash outputs/logs/launch/fb_20140818.sh
set -e
TAG=fb20140818b
MPLBACKEND=Agg ./venv/bin/python3 run_case.py feldbach 43200 "FB_DATE='2014-08-18'" FB_T0=5.0 SNAPSHOT_EVERY=60.0 \
  TAG=$TAG > outputs/logs/$TAG.runner.log 2>&1
RUN=$(ls -d runs/*_feldbach_720min_$TAG | tail -n 1)
cp outputs/logs/$TAG.runner.log $RUN/runner.log
VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow ./venv/bin/python3 scripts/finish_run.py $RUN \
  --out cloud_gifs/20261117_feldbach_20140818_shallowcu_sgsfix_05-17utc.mp4 > outputs/logs/finish_$TAG.txt 2>&1
