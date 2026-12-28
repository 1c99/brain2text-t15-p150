#!/bin/bash
# One card hold: probe_frozen.py on the fixed checkout.
set -u
NEW=$HOME/ports/brain2text-t15-p150.gcfix D=$HOME/data/brain2text-t15-p150
E=$NEW/packaging/evidence/p150/wavefive-r7-9700x/gc-freeze-2026-12-26
J=$HOME/jobs/b2t/gcfix
source "$NEW/dev/env.sh"
export OMP_NUM_THREADS=8
cd /tmp
systemd-run --user --scope -q -p MemoryMax=8000M -p MemorySwapMax=0 python -I "$E/probe_frozen.py" "$NEW/code" "$E" \
  --ckpt "$D/raw/rnn/t15_pretrained_rnn_baseline.zip" --data "$D/extracted/hdf5_data_final" --split test > "$J/probe.log" 2>&1
rc=$?
echo "probe rc=$rc $(grep SUMMARY "$J/probe.log")"
exit $rc
