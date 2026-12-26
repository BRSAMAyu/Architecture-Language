set -eu
cd /root/codex-eff01
export PATH=/root/miniconda3/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
for i in {1..150};do
  if [ "$(find e17 -type f -name '*.npz' 2>/dev/null|wc -l)" = 576 ];then
    flock cpu-negative.guard true
    exec flock -n cpu-last.guard nice -n 15 python3 -u src/last.py
  fi
  sleep 5
done
exit 1
