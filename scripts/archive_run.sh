#!/bin/bash
# Move finished runs off the WEGC server's local /home to the archive and leave a symlink behind, so runs/<name>
# (and the comparison scripts, `ls -d runs/*_<tag>`) still work. Copies with rsync, checks that the file count matches,
# then deletes the local copy. Does nothing where $ARCHIVE_ROOT (/data/reloclim) does not exist (e.g. on the laptop).
# Snapshots are moved as they are (1-min data stays, the mp4 is rendered from the archive copy and thinned there).
# Usage (repo root):  bash scripts/archive_run.sh runs/<run> [runs/<run> …]      archive: $ARCHIVE or the default below
ARCHIVE=${ARCHIVE:-/data/reloclim/sic/runs}
ROOT=${ARCHIVE_ROOT:-/data/reloclim}            # must exist (the mounted share); sic/runs below it is created
[ -d "$ROOT" ] || { echo "archive_run: $ROOT not found, runs stay where they are"; exit 0; }
mkdir -p "$ARCHIVE" || exit 1
for R in "$@"; do
    R=${R%/}
    [ -L "$R" ] && { echo "archive_run: $R is already a link, skipped"; continue; }
    [ -d "$R" ] || { echo "archive_run: $R not found"; continue; }
    name=$(basename "$R")
    rsync -a "$R" "$ARCHIVE/" || { echo "archive_run: copying $R FAILED, kept"; continue; }
    n1=$(find "$R" -type f | wc -l); n2=$(find "$ARCHIVE/$name" -type f | wc -l)
    if [ "$n1" -ne "$n2" ]; then echo "archive_run: $R: $n1 files here, $n2 in the archive, kept"; continue; fi
    rm -rf "$R" && ln -s "$ARCHIVE/$name" "$R" && echo "archive_run: $R -> $ARCHIVE/$name ($n2 files, $(du -sh "$ARCHIVE/$name" | cut -f1))"
done
