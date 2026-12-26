set -eu
cd /root/codex-eff01
export PATH=/root/miniconda3/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
for i in {1..180};do
  if [ "$(find e18 -type f -name '*.npz' 2>/dev/null|wc -l)" = 768 ];then
    flock cpu-last.guard true
    exec flock -n cpu-energy.guard nice -n 15 python3 -u src/order_energy.py
  fi
  sleep 5
done
exit 1
