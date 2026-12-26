set -eu
cd /root/codex-eff01
export PATH=/root/miniconda3/bin:$PATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
flock "e04-$2.guard" true
if [ "$1" = e07 ]; then export CUDA_VISIBLE_DEVICES="$2"; else export CUDA_VISIBLE_DEVICES=""; fi
exec flock -n "$1-$2.guard" nice -n 12 python3 -u src/bridge.py "$2"
