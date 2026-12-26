set -eu
cd /root/codex-eff01
export PATH=/root/miniconda3/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 8>e30.guard
flock -n 8
while [ "$(find /root/autodl-tmp/codex-eff02/e29 -name '*.npz'|wc -l)" -lt 4032 ]; do sleep 20;done
exec nice -n 16 python3 -u src/pairs30.py
