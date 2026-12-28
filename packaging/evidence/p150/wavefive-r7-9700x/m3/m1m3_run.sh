set -u
cd /tmp
source ~/ports/brain2text-t15-p150/dev/env.sh
R=~/ports/brain2text-t15-p150 D=~/data/brain2text-t15-p150
CK=$D/raw/rnn/t15_pretrained_rnn_baseline.zip H=$D/extracted/hdf5_data_final
L="bash $R/dev/locked.sh"
echo "== $(date -Is) refs (canonical env)"
for split in val test; do
  env ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    $L 10000 3600 cpu python -I $R/code/scripts/refs.py $R/code --ckpt $CK --data $H --split $split || exit 1
done
echo "== $(date -Is) M1"
python -I $R/code/scripts/m1_per.py $R/code --data $H --out $R/packaging/evidence/p150/wavefive-r7-9700x/m1/m1_per.json | tail -30
echo "== $(date -Is) device"
for split in test val; do
  OMP_NUM_THREADS=8 $L 10000 3600 card python -I $R/code/scripts/device_eval.py $R/code --ckpt $CK --data $H --split $split | tail -25 || exit 1
done
echo "== $(date -Is) gate"
python -I $R/code/scripts/m3_gate.py $R/code --data $H | tail -80
echo "== $(date -Is) done"
