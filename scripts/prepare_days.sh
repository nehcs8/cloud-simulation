#!/bin/bash
# Prepare real days for the Feldbach case on the WEGC server: per date
#   1. ARA forcing  data/ara/feldbach_YYYYMMDD.npz  (scripts/ara_extract_day.py: streams ~17 h × (262 + 69) MB from EODC,
#      reduces each hour to the Feldbach box and deletes it; output a few MB; ~10–30 min per day, network-bound),
#   2. WegenerNet   data/wegenernet/WN_L2_BD_v7_UTM_TF1_UTC_YYYY-MM-DD.nc  (unzipped from the yearly archive on /data).
# Days already prepared are skipped. Days run one after the other (be polite to the EODC server).
# Usage (repo root, survives logout):
#   systemd-run --user --unit=prep --working-directory=$PWD bash -c 'bash scripts/prepare_days.sh 2018-06-12 2017-06-08 > outputs/logs/prepare_days.log 2>&1'
WNZIP=/data/arsclisys/normal/wegnet/downloads
mkdir -p data/ara data/wegenernet outputs/logs
for d in "$@"; do
    ymd=${d//-/}
    if [ -f data/ara/feldbach_$ymd.npz ]; then echo "$(date '+%F %T') $d ARA already there"
    else
        echo "$(date '+%F %T') $d ARA extraction ..."
        OMP_NUM_THREADS=1 ./venv/bin/python3 scripts/ara_extract_day.py $d > outputs/logs/ara_extract_$ymd.log 2>&1 \
            && echo "$(date '+%F %T') $d ARA done: $(tail -n 1 outputs/logs/ara_extract_$ymd.log)" \
            || echo "$(date '+%F %T') $d ARA FAILED, see outputs/logs/ara_extract_$ymd.log"
        rm -f data/ara/tmp*.nc
    fi
    wn=WN_L2_BD_v7_UTM_TF1_UTC_$d.nc
    if [ -f data/wegenernet/$wn ]; then echo "$(date '+%F %T') $d WegenerNet already there"
    elif [ -f $WNZIP/WN_L2_BD_v7_UTM_TF1_UTC_${d:0:4}.zip ]; then
        unzip -q -j -o $WNZIP/WN_L2_BD_v7_UTM_TF1_UTC_${d:0:4}.zip "$wn" -d data/wegenernet \
            && echo "$(date '+%F %T') $d WegenerNet done" || echo "$(date '+%F %T') $d WegenerNet: $wn not in the zip"
    else echo "$(date '+%F %T') $d WegenerNet: no zip for ${d:0:4} in $WNZIP"; fi
done
echo "$(date '+%F %T') all done"; ls -lh data/ara/feldbach_*.npz
