#!/usr/bin/env bash
set -euo pipefail
# 用法：未设置 CUDA_VISIBLE_DEVICES 时，在候选物理卡中选「当前显存占用最低」的一张。
# 0 号卡可能损坏时，默认用 FUSION_CUDA_EXCLUDE_GPUS=0 跳过；若机器上卡号不同，请改候选列表或手动 export CUDA_VISIBLE_DEVICES=N。

PY="${PYTHON:-/home/wbw/miniconda3/envs/isgn_train_cu118/bin/python}"
if [[ ! -x "$PY" ]]; then
  echo "Missing python: $PY" >&2
  exit 1
fi

pick_least_used_gpu() {
  # 候选：空格分隔的物理 GPU 序号，例如 "1 2 3 4"；避免用 nvidia-smi 不带 -i 扫全盘（坏卡 0 可能导致 NVML 报错）。
  local candidates="${FUSION_CUDA_CANDIDATES:-1 2 3 4 5 6 7}"
  # 默认跳过 0（坏卡）；本机 GPU4 易出现首次 launch failure，可同时 export FUSION_CUDA_EXCLUDE_GPUS=0,4
  local exclude_csv="${FUSION_CUDA_EXCLUDE_GPUS:-0,4}"
  local best="" best_mem=2147483647
  local idx mem
  for idx in $candidates; do
    [[ ",${exclude_csv}," == *",${idx},"* ]] && continue
    mem=$(nvidia-smi -i "$idx" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d '[:space:]')
    [[ -z "${mem:-}" || ! "$mem" =~ ^[0-9]+$ ]] && continue
    if [[ "$mem" -lt "$best_mem" ]]; then
      best_mem=$mem
      best=$idx
    fi
  done
  echo "${best:-1}"
}

RUN_NAME="${FUSION_RUN_NAME:-fusion_rand_split_$(date +%Y%m%d_%H%M%S)}"
OUT="${FUSION_OUTPUT_DIR:-/mnt/nas/wbw/talpha_ehign/runs/${RUN_NAME}}"
mkdir -p "$OUT"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  CUDA_VISIBLE_DEVICES="$(pick_least_used_gpu)"
  export CUDA_VISIBLE_DEVICES
  echo "[run_fusion_single_gpu] Auto CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (least memory.used among candidates)"
else
  export CUDA_VISIBLE_DEVICES
  echo "[run_fusion_single_gpu] Using preset CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
fi

export TRAINCACHE_DIR=/mnt/nas/wbw/talpha_ehign_preprocess/pt/random_train_cache
export VALIDCACHE_DIR=/mnt/nas/wbw/talpha_ehign_preprocess/pt/random_valid_cache
export TESTCACHE_DIR="${VALIDCACHE_DIR}"

export FUSION_TRAIN_CSV=/mnt/nas/wbw/talpha_ehign_preprocess/cluster_split/random_train.csv
export FUSION_VALID_CSV=/mnt/nas/wbw/talpha_ehign_preprocess/cluster_split/random_valid.csv
export FUSION_TEST_CSV=/mnt/nas/wbw/talpha_ehign_preprocess/cluster_split/random_valid.csv

# 至少 2：T-ALPHA 分支里 BatchNorm 在 train() 下 batch=1 会报错；大图 + KeOps 若 OOM 再降到 2 勿低于 2。
export FUSION_BATCH_SIZE="${FUSION_BATCH_SIZE:-2}"
# 默认可改为 8；若遇 CUDA launch failure，先用 0 排除 DataLoader 多进程 + CUDA fork 问题
# DataLoader 多进程易与 DGL/PyG 大 batch 交互导致 worker 崩溃 EOF；默认可改为 4/8。
export FUSION_NUM_WORKERS="${FUSION_NUM_WORKERS:-0}"
export FUSION_RUN_NAME="${RUN_NAME}"
export FUSION_OUTPUT_DIR="${OUT}"
export FUSION_USE_DATAPARALLEL=0
export FUSION_STARTUP_CHECK="${FUSION_STARTUP_CHECK:-0}"
export WANDB_MODE="${WANDB_MODE:-offline}"
# 定位 CUDA 异步报错时可设为 1（会显著变慢）
export CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-0}"
# 大复合物 batch 下 KeOps 反向易炸；默认冻 dMaSIF 反传（表面仍前向）。若必须训表面，设为 0 且减小 batch。
export FUSION_FREEZE_DMASIF="${FUSION_FREEZE_DMASIF:-1}"
export FUSION_CAT_ATOM_ON_CPU="${FUSION_CAT_ATOM_ON_CPU:-1}"

cd /home/wbw/isgn
LOG="$OUT/${RUN_NAME}.log"
{
  echo "=== $(date -Iseconds) ==="
  echo "LOG=$LOG"
  env | sort | grep -E '^(CUDA|TRAINCACHE|VALIDCACHE|TESTCACHE|FUSION_|WANDB_)' || true
} | tee "$OUT/env_snapshot.txt"
echo "python=$PY" | tee -a "$OUT/env_snapshot.txt"
"$PY" -c "import sys; import dgl; print('python_exe',sys.executable,'dgl',dgl.__version__)" | tee -a "$OUT/env_snapshot.txt"

"$PY" train_talpha_delta_only.py 2>&1 | tee -a "$LOG"
