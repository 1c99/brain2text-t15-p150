#!/bin/bash
# A/B, old (541429b) and new (fix) alternately: run_ab.sh <pairs>. One flock hold per pair; a busy lock is retried
# every 10 minutes for up to 6 hours.
set -u
PORTS=$HOME/ports D=$HOME/data/brain2text-t15-p150
NEW=$PORTS/brain2text-t15-p150.gcfix OLD=$PORTS/brain2text-t15-p150.gcold
REC=$PORTS/brain2text-t15-p150/eval/cache/device_accurate_test.pt
E=$NEW/packaging/evidence/p150/wavefive-r7-9700x/gc-freeze-2026-12-26
J=$HOME/jobs/b2t/gcfix
mkdir -p "$E" "$J"

run_one() { # <name> <checkout>
  source "$2/dev/env.sh"
  export OMP_NUM_THREADS=8
  cd /tmp
  { echo "== $1 $(date -Is)"; uptime; cat /proc/pressure/cpu
    ps -eo pid,pcpu,rss,psr,ni,comm --sort=-pcpu | head -8; } >> "$E/load.txt"
  systemd-run --user --scope -q -p MemoryMax=8000M -p MemorySwapMax=0 /usr/bin/time -v -o "$J/$1.time" \
    python -I "$E/ab_gc.py" "$2/code" "$1" "$REC" "$E" --ckpt "$D/raw/rnn/t15_pretrained_rnn_baseline.zip" \
    --data "$D/extracted/hdf5_data_final" --split test > "$J/$1.log" 2>&1
  local rc=$?
  echo "$1 rc=$rc $(grep SUMMARY "$J/$1.log" | cut -c1-600)"
  { echo "after $1 rc=$rc"; uptime; grep -E "Maximum resident" "$J/$1.time"; } >> "$E/load.txt"
  return $rc
}

if [ "${1:-}" = pair ]; then
  run_one "old$2" "$OLD" && run_one "new$2" "$NEW"
  exit $?
fi
deadline=$(($(date +%s) + 21600))
for i in $(seq 1 "$1"); do
  while :; do
    flock -n -E 75 "$HOME/.p150.lock" timeout 900 nice -n 10 bash "$E/run_ab.sh" pair "$i"
    rc=$?
    [ $rc -ne 75 ] && break
    [ "$(date +%s)" -ge "$deadline" ] && { echo "lock busy for 6 h"; exit 75; }
    echo "lock busy $(date -Is)"; sleep 600
  done
  [ $rc -ne 0 ] && { echo "pair $i failed rc=$rc, stopping"; exit $rc; }
  sleep 30
done
echo ALL DONE
