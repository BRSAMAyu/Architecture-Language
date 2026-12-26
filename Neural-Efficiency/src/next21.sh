set -eu
cd /root/codex-eff01
export PATH=/root/miniconda3/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in {1..90};do
 if [ "$(find e07 -name '*.pt'|wc -l)" = 48 ];then
  export CUDA_VISIBLE_DEVICES=$1
  exec flock -n "shift-$1.guard" nice -n 12 python3 -u src/shifts.py "$1"
 fi
 sleep 4
done
exit 1
