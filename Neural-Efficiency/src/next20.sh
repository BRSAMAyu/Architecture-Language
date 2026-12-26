set -eu
cd /root/codex-eff01
export PATH=/root/miniconda3/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
for i in {1..180};do
  if [ "$(find e19 -type f -name '*.json' 2>/dev/null|wc -l)" = 4608 ];then
    flock cpu-energy.guard true
    exec flock -n cpu-gated.guard nice -n 15 python3 -u src/gated.py
  fi
  sleep 5
done
exit 1
