set -eu
cd /root/codex-eff01
export PATH=/root/miniconda3/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 8>e32.guard
flock -n 8
seq 0 17 | xargs -P 18 -n 1 nice -n 16 python3 -u src/pairs32.py
