#!/bin/bash
# Finish a 3-D run on the WEGC server, so that only the mp4 has to be downloaded:
#   1. render the mp4 from the 1-minute snapshots (scripts/finish_run.py: one frame per snapshot, 3 fps) — headless,
#      EGL first, then OSMesa (software, no GPU needed) if EGL fails,
#   2. thin the snapshots to every 300 s (finish_run.py does this only after a complete mp4; nothing is deleted if
#      rendering fails),
#   3. copy the mp4 into the run folder and move the run to the archive (scripts/archive_run.sh, symlink left in runs/).
# The mp4 stays in cloud_gifs/ for download:  rsync sic@wegc203106:cloud-simulation/cloud_gifs/<name>.mp4 cloud_gifs/
# If rendering fails the run is archived with all its 1-min snapshots (render later from the archive copy).
# Usage (repo root):  bash scripts/server_finish.sh RUN_DIR NAME.mp4 [threads, default 2] [extra render_clouds options]
RUN=${1%/}; MP4=$2; T=${3:-2}; shift 3 2>/dev/null || shift $#
[ -d "$RUN" ] && [ -n "$MP4" ] || { echo "usage: server_finish.sh RUN_DIR NAME.mp4 [threads]"; exit 1; }
mkdir -p cloud_gifs outputs/logs
LOG=outputs/logs/finish_$(basename "$RUN").txt
ok=0
for W in vtkEGLRenderWindow vtkOSOpenGLRenderWindow; do
    echo "== $(date '+%F %T') rendering with $W" >> "$LOG"
    if env NUMBA_NUM_THREADS=$T OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T MPLBACKEND=Agg \
           VTK_DEFAULT_OPENGL_WINDOW=$W ./venv/bin/python3 scripts/finish_run.py "$RUN" --out "cloud_gifs/$MP4" \
           --jobs $T "$@" >> "$LOG" 2>&1; then ok=1; break; fi
done
if [ $ok = 1 ]; then
    cp "cloud_gifs/$MP4" "$RUN/"
    echo "$(date '+%F %T') $(basename "$RUN"): cloud_gifs/$MP4 ($(du -h "cloud_gifs/$MP4" | cut -f1)), snapshots thinned"
else
    echo "$(date '+%F %T') $(basename "$RUN"): mp4 FAILED (see $LOG), archived with all 1-min snapshots"
fi
bash scripts/archive_run.sh "$RUN"
