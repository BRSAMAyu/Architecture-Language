set -eu
cd /root/codex-eff01
export PATH=/root/miniconda3/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
flock cpu-letters.guard true
python3 src/wikitext.py
exec flock -n cpu-wt.guard nice -n 12 python3 -u src/transfer.py
