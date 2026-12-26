set -eu
cd /root/codex-eff01
export PATH=/root/miniconda3/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 8>e29.guard
flock -n 8
while [ "$(find /root/autodl-tmp/codex-eff02/e28 -name '*.json'|wc -l)" -lt 2195 ]; do sleep 20;done
exec nice -n 16 python3 -u src/pairs29.py
