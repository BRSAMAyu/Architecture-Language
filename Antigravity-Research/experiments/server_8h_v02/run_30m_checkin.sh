#!/usr/bin/env bash
set -euo pipefail

# Every-30-minute Server-8h v0.2 live pull + Codex 6.3 Astra (high effort) read-only audit.
BASE_LOCAL="${BASE_LOCAL:-$(cd "$(dirname "$0")" && pwd)}"
SYNC_ROOT="${SYNC_ROOT:-$BASE_LOCAL/live_sync}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="$SYNC_ROOT/checkin_$TS"
mkdir -p "$OUT_DIR"

SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
SSH_PORT="${SSH_PORT:-22}"
SSH_OPTS="-i $SSH_KEY -p $SSH_PORT -o BatchMode=yes -o ConnectTimeout=15"
SCP_OPTS="-i $SSH_KEY -P $SSH_PORT -o BatchMode=yes -o ConnectTimeout=15"
REMOTE="${REMOTE_HOST:-user@gpu-host}"
RBASE="${REMOTE_BASE:-/workspace/ice-research}"

echo "[CHECKIN $TS] Running live_analyze.py on server (Primary 180 frozen + Wave 2 if present)..."
ssh $SSH_OPTS "$REMOTE" "
  source $RBASE/env.sh
  python3 $RBASE/server_8h_v02/live_analyze.py \
    --run-dir $RBASE/run_live \
    --target-gpu 180 \
    --out-json $RBASE/run_live/live_summary.json \
    --out-csv $RBASE/run_live/live_curves.csv
  if [ -d $RBASE/run_wave2 ]; then
    echo '--- WAVE2 ---'
    python3 $RBASE/server_8h_v02/live_analyze.py \
      --run-dir $RBASE/run_wave2 \
      --target-gpu 134 \
      --out-json $RBASE/run_wave2/wave2_summary.json \
      --out-csv $RBASE/run_wave2/wave2_curves.csv
  fi
  if [ -d $RBASE/run_wave3 ]; then
    echo '--- WAVE3 ---'
    python3 $RBASE/server_8h_v02/live_analyze.py \
      --run-dir $RBASE/run_wave3 \
      --target-gpu 157 \
      --out-json $RBASE/run_wave3/wave3_summary.json \
      --out-csv $RBASE/run_wave3/wave3_curves.csv
  fi
  if [ -d $RBASE/run_wave4 ]; then
    echo '--- WAVE4 ---'
    python3 $RBASE/server_8h_v02/live_analyze.py \
      --run-dir $RBASE/run_wave4 \
      --target-gpu 167 \
      --out-json $RBASE/run_wave4/wave4_summary.json \
      --out-csv $RBASE/run_wave4/wave4_curves.csv
  fi
  if [ -d $RBASE/run_wave5 ]; then
    echo '--- WAVE5 ---'
    python3 $RBASE/server_8h_v02/live_analyze.py \
      --run-dir $RBASE/run_wave5 \
      --target-gpu 179 \
      --out-json $RBASE/run_wave5/wave5_summary.json \
      --out-csv $RBASE/run_wave5/wave5_curves.csv
  fi
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader
  df -h /root/autodl-tmp | tail -n 1
" > "$OUT_DIR/server_status.txt"

echo "[CHECKIN $TS] Pulling summary JSON & curves..."
scp $SCP_OPTS \
  "$REMOTE:$RBASE/run_live/live_summary.json" \
  "$REMOTE:$RBASE/run_live/live_curves.csv" \
  "$REMOTE:$RBASE/run_live/preflight_cuda.json" \
  "$REMOTE:$RBASE/run_live/preflight_cuda_full.json" \
  "$REMOTE:$RBASE/run_live/preflight_cuda_full_step.json" \
  "$OUT_DIR/" 2>/dev/null || true

scp $SCP_OPTS \
  "$REMOTE:$RBASE/run_wave2/wave2_summary.json" \
  "$REMOTE:$RBASE/run_wave2/wave2_curves.csv" \
  "$REMOTE:$RBASE/run_wave2/formal_root_wave2_commitment.json" \
  "$REMOTE:$RBASE/run_wave2/preflight_cuda_wave2c.json" \
  "$REMOTE:$RBASE/run_wave2/w2b_smem_counterfactual_audit.json" \
  "$OUT_DIR/" 2>/dev/null || true

scp $SCP_OPTS \
  "$REMOTE:$RBASE/run_wave3/wave3_summary.json" \
  "$REMOTE:$RBASE/run_wave3/wave3_curves.csv" \
  "$REMOTE:$RBASE/run_wave3/preflight_cuda_wave3.json" \
  "$REMOTE:$RBASE/run_wave3/w3a_smem_counterfactual_audit.json" \
  "$OUT_DIR/" 2>/dev/null || true

scp $SCP_OPTS \
  "$REMOTE:$RBASE/run_wave4/wave4_summary.json" \
  "$REMOTE:$RBASE/run_wave4/wave4_curves.csv" \
  "$REMOTE:$RBASE/run_wave4/formal_root_wave4_commitment.json" \
  "$REMOTE:$RBASE/run_wave4/preflight_cuda_wave4.json" \
  "$REMOTE:$RBASE/run_wave4/w4a_shortcut_counterfactual_audit.json" \
  "$REMOTE:$RBASE/run_wave4/chinchilla_lr_manifest_audit.json" \
  "$OUT_DIR/" 2>/dev/null || true

scp $SCP_OPTS \
  "$REMOTE:$RBASE/run_wave5/wave5_summary.json" \
  "$REMOTE:$RBASE/run_wave5/wave5_curves.csv" \
  "$REMOTE:$RBASE/run_wave5/formal_root_wave5_commitment.json" \
  "$REMOTE:$RBASE/run_wave5/preflight_cuda_wave5.json" \
  "$REMOTE:$RBASE/run_wave5/w5a_bijective_counterfactual_audit.json" \
  "$OUT_DIR/" 2>/dev/null || true

# Tail last 20 lines of worker logs for anomaly inspection
ssh $SSH_OPTS "$REMOTE" "
  for f in $RBASE/run_live/logs/*.log; do
    echo \"=== \$f ===\"
    tail -n 20 \"\$f\" 2>/dev/null || true
  done
" > "$OUT_DIR/worker_log_tails.txt"

ssh $SSH_OPTS "$REMOTE" "
  if [ -d $RBASE/run_wave2/logs ]; then
    for f in $RBASE/run_wave2/logs/*.log; do
      echo \"=== \$f ===\"
      tail -n 30 \"\$f\" 2>/dev/null || true
    done
  fi
" > "$OUT_DIR/wave2_worker_log_tails.txt"

ssh $SSH_OPTS "$REMOTE" "
  if [ -d $RBASE/run_wave3/logs ]; then
    for f in $RBASE/run_wave3/logs/*.log; do
      echo \"=== \$f ===\"
      tail -n 30 \"\$f\" 2>/dev/null || true
    done
  fi
" > "$OUT_DIR/wave3_worker_log_tails.txt"

ssh $SSH_OPTS "$REMOTE" "
  if [ -d $RBASE/run_wave4/logs ]; then
    for f in $RBASE/run_wave4/logs/*.log; do
      echo \"=== \$f ===\"
      tail -n 30 \"\$f\" 2>/dev/null || true
    done
  fi
" > "$OUT_DIR/wave4_worker_log_tails.txt"

ssh $SSH_OPTS "$REMOTE" "
  if [ -d $RBASE/run_wave5/logs ]; then
    for f in $RBASE/run_wave5/logs/*.log; do
      echo \"=== \$f ===\"
      tail -n 30 \"\$f\" 2>/dev/null || true
    done
  fi
" > "$OUT_DIR/wave5_worker_log_tails.txt"

echo "[CHECKIN $TS] Running Codex 6.3 Astra (high effort, read-only) audit..."
PROMPT="你正在担任独立科学审计官，对正在 SeetaCloud 2x RTX 4090 上运行的 Server-8h v0.2（Primary 180 + Wave 2/3/4 + Wave 5）做每 30 分钟一次的严格审查。请只读检查以下最新现场文件：
1. $OUT_DIR/live_summary.json 及 $OUT_DIR/live_curves.csv（Primary 180 已封存数据）
2. $OUT_DIR/wave2_summary.json、$OUT_DIR/wave2_curves.csv、$OUT_DIR/formal_root_wave2_commitment.json、$OUT_DIR/preflight_cuda_wave2c.json 及 $OUT_DIR/w2b_smem_counterfactual_audit.json（Wave 2 共 134 条）
3. $OUT_DIR/wave3_summary.json、$OUT_DIR/wave3_curves.csv、$OUT_DIR/preflight_cuda_wave3.json、$OUT_DIR/w3a_smem_counterfactual_audit.json 及 $OUT_DIR/wave3_worker_log_tails.txt（Wave 3 共 157 条）
4. $OUT_DIR/wave4_summary.json、$OUT_DIR/wave4_curves.csv、$OUT_DIR/formal_root_wave4_commitment.json、$OUT_DIR/preflight_cuda_wave4.json、$OUT_DIR/w4a_shortcut_counterfactual_audit.json、$OUT_DIR/chinchilla_lr_manifest_audit.json 及 $OUT_DIR/wave4_worker_log_tails.txt（Wave 4 共 167 条）
5. $OUT_DIR/wave5_summary.json、$OUT_DIR/wave5_curves.csv、$OUT_DIR/formal_root_wave5_commitment.json、$OUT_DIR/preflight_cuda_wave5.json、$OUT_DIR/w5a_bijective_counterfactual_audit.json 及 $OUT_DIR/wave5_worker_log_tails.txt（Wave 5：W5A 零捷径双射 KV + SlowDecay 初始化对照 + W5B 真实语言 SlowDecay 对照，目标 179 条，若存在）
6. $OUT_DIR/preflight_cuda_full_step.json（真实 B=32,T=512 CUDA 前向+BF16训练步+CPU FP32 bwd/fwd 实测比值审计）及 preflight_cuda_full.json
7. $OUT_DIR/server_status.txt、$OUT_DIR/worker_log_tails.txt 及 $OUT_DIR/wave2_worker_log_tails.txt
8. （如需对照方法细节）Antigravity-Research/experiments/server_8h_v02/README.md

请用简洁、锋利、有定量依据的中文给出审查报告（不要修改任何文件）：
一、对齐标准与科学性：Primary 180 封存一致性、FLOP 核算链、W4A/W3A BoV* 捷径反事实撤回、W4B/W3C Chinchilla 真实 manifest LR 与 Primary B3 种子重叠剔除情况，以及 W5A 双射 KV 反事实门控（Q_FLIP%、delta_qswap、delta_kshuf）与 SlowDecay 控制是否严格闭合？
二、工程健康度：GPU 利用率、显存、磁盘余量（/root/autodl-tmp 警示线 11 GB / 停机线 8 GB）、失败率、是否存在明显空档或异常？
三、是否跑偏：有没有为了跑得快/数据好看而偏离统一单位训练算力智能本质的风险？
四、未来 30 分钟最值得立刻执行的 1-3 个纠偏或推进动作（含最终统一分析、零查表结构律 LOFO/LOTO 验证、Report 14 综合交付前的关键风险）。"

codex exec -m gpt-6.3-astra -c model_reasoning_effort=high -s read-only \
  --skip-git-repo-check \
  -C "/Users/a/research/CGI asset/Architecture-Language" \
  -o "$OUT_DIR/codex_astra_review.md" \
  "$PROMPT" > "$OUT_DIR/codex_stdout.log" 2>&1 || echo "[WARN] Codex exec exited non-zero; see codex_stdout.log"

echo "[CHECKIN $TS] Done -> $OUT_DIR"
ls -lh "$OUT_DIR"
