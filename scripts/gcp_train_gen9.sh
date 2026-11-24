#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-all}"
if [[ "$MODE" != "all" && "$MODE" != "mnn7" && "$MODE" != "mnn9" ]]; then
  echo "Usage: bash scripts/gcp_train_gen9.sh [all|mnn7|mnn9]"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p models logs data/selfplay

echo "=== GPU & Environment Info ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
else
  echo "WARNING: nvidia-smi not found!"
fi

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" -c "import torch, numpy; print('PyTorch:', torch.__version__, '| NumPy:', numpy.__version__, '| CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0)"

POOL=(
  "data/selfplay/gen9_remote.jsonl"
  "data/selfplay/gen9_vps.jsonl"
  "data/selfplay/gen9_ux305.jsonl"
  "data/selfplay/gen9_local.jsonl"
  "data/selfplay/gen9_pgn_clash_depth9.jsonl"
  "data/selfplay/gen8_vps.jsonl"
  "data/selfplay/gen8_ux305.jsonl"
  "data/selfplay/gen8_local.jsonl"
  "data/selfplay/gen7_pgn_clash_depth9.jsonl"
)

echo "=== Verifying 9 Frozen Dataset Files ==="
for f in "${POOL[@]}"; do
  if [[ ! -f "$f" ]]; then
    echo "ERROR: Missing dataset file: $f"
    exit 1
  fi
  ls -lh "$f"
done

if [[ "$MODE" == "all" || "$MODE" == "mnn7" ]]; then
  echo ""
  echo "=== [1/2] Training Gen-9 MNN7 k=256 ==="
  "${PYTHON_BIN}" -u training/train_nnue_selfplay_scratch.py \
    --arch mnn7 --hidden-size 256 --specialist-profile tactical \
    --lambda-start 0.85 --lambda-end 0.75 --loss-exponent 2.8 \
    --prev-gen-weight 0.50 --old-gen-weight 0.35 --seed 42 \
    --jsonl "${POOL[@]}" \
    --dataset-cache data/selfplay/.mnn7_gen9_split_cache.pt \
    --out models/mahix_nnue_scratch_gen9_mnn7.bin \
    --epochs 8 --patience 8 --batch-size 2048 --lr 2.0e-3 --min-lr 1.0e-5 \
    --warmup-steps 500 --delta-reg 1e-3 --ema-beta 0.999 --ema-epochs 2 \
    --no-irls-head-fit --save-late-epochs 3 2>&1 | tee logs/train_gen9_mnn7.log
fi

if [[ "$MODE" == "all" || "$MODE" == "mnn9" ]]; then
  echo ""
  echo "=== [2/2] Training Gen-9 MNN9 k=256 ==="
  "${PYTHON_BIN}" -u training/train_nnue_selfplay_scratch.py \
    --arch mnn9 --hidden-size 256 --specialist-profile tactical \
    --lambda-start 0.85 --lambda-end 0.75 --loss-exponent 2.8 \
    --prev-gen-weight 0.50 --old-gen-weight 0.35 --seed 42 \
    --jsonl "${POOL[@]}" \
    --dataset-cache data/selfplay/.mnn9_gen9_split_cache.pt \
    --out models/mahix_nnue_scratch_gen9_mnn9.bin \
    --epochs 8 --patience 8 --batch-size 4096 --lr 2.0e-3 --min-lr 1.0e-5 \
    --warmup-steps 500 --delta-reg 1e-3 --ema-beta 0.999 --ema-epochs 2 \
    --no-irls-head-fit --save-late-epochs 3 2>&1 | tee logs/train_gen9_mnn9.log
fi

echo ""
echo "=== Epoch Summary ==="
for logf in logs/train_gen9_mnn7.log logs/train_gen9_mnn9.log; do
  if [[ -f "$logf" ]]; then
    echo "--- $logf ---"
    grep -E "Training config:|Epoch \[|Early stopping|Exported " "$logf" || true
  fi
done

echo ""
echo "=== Packaging Trained Models & Logs ==="
shopt -s nullglob
OUT_FILES=(models/mahix_nnue_scratch_gen9_*.bin logs/train_gen9_*.log)
shopt -u nullglob
if [[ ${#OUT_FILES[@]} -eq 0 ]]; then
  echo "ERROR: No trained Gen-9 model/log files found to package!"
  exit 1
fi
tar -czf gen9_trained_models.tar.gz "${OUT_FILES[@]}"
ls -lh gen9_trained_models.tar.gz
sha256sum "${OUT_FILES[@]}" gen9_trained_models.tar.gz
