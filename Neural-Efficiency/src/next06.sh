set -eu
cd /root/codex-eff01
export PATH=/root/miniconda3/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
flock cpu-subset.guard true
exec flock -n cpu-accelerated.guard nice -n 12 python3 -u src/accelerated.py cpu 23
