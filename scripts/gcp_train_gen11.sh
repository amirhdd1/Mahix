#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-all}"
if [[ "$MODE" != "all" && "$MODE" != "mnn7" && "$MODE" != "mnn11_384" && "$MODE" != "mnn11_512" ]]; then
  echo "Usage: bash scripts/gcp_train_gen11.sh [all|mnn7|mnn11_384|mnn11_512]"
  exit 1
fi

INCLUDE_GEN10="${INCLUDE_GEN10:-0}"
SEED="${SEED:-42}"
VAL_FRAC="${VAL_FRAC:-0.05}"
MAX_PER_GAME="${MAX_PER_GAME:-16}"
PREV_GEN_WEIGHT="${PREV_GEN_WEIGHT:-0.35}"
OLD_GEN_WEIGHT="${OLD_GEN_WEIGHT:-0.25}"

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
NPROC="$(nproc 2>/dev/null || echo 8)"
echo "Python: ${PYTHON_BIN} | CPU Threads: ${NPROC}"
"${PYTHON_BIN}" -c "import torch, numpy; print('PyTorch:', torch.__version__, '| NumPy:', numpy.__version__, '| CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0)"

# Expose Xbox Gen-11 stream (stored locally as gen10_xbox.jsonl) under gen11_xbox.jsonl so encode gives it full w=1.0
if [[ -f "data/selfplay/gen10_xbox.jsonl" && ! -e "data/selfplay/gen11_xbox.jsonl" ]]; then
  ln -s gen10_xbox.jsonl data/selfplay/gen11_xbox.jsonl
fi

shopt -s nullglob
POOL=(data/selfplay/gen11*.jsonl)
if [[ "${INCLUDE_GEN10}" == "1" ]]; then
  POOL+=(data/selfplay/gen10*.jsonl)
  if [[ -L "data/selfplay/gen11_xbox.jsonl" ]]; then
    FILTERED_POOL=()
    for f in "${POOL[@]}"; do
      if [[ "$(basename "$f")" != "gen10_xbox.jsonl" ]]; then
        FILTERED_POOL+=("$f")
      fi
    done
    POOL=("${FILTERED_POOL[@]}")
  fi
fi
shopt -u nullglob

if [[ ${#POOL[@]} -eq 0 ]]; then
  echo "ERROR: No gen11* JSONL files found in data/selfplay/"
  exit 1
fi

echo "=== Dataset Pool (${#POOL[@]} files, INCLUDE_GEN10=${INCLUDE_GEN10}) ==="
ls -lh "${POOL[@]}"

REBUILD_UCI=0
if [[ ! -x "./mahix_uci" ]]; then
  REBUILD_UCI=1
else
  for src in native/mahix_m18_core/*.cpp native/mahix_m18_core/*.h native/mahix_m18_core/pyrrhic/*.cpp native/mahix_m18_core/pyrrhic/*.h; do
    if [[ -f "$src" && "$src" -nt "./mahix_uci" ]]; then
      REBUILD_UCI=1
      break
    fi
  done
fi

if [[ "${REBUILD_UCI}" -eq 1 ]]; then
  echo ""
  echo "=== Building Native C++20 Encoder (mahix_uci) ==="
  g++ -std=c++20 -O3 -march=x86-64-v3 -mavx2 -mfma -mbmi2 -mpopcnt -flto -DNDEBUG -ffast-math -pthread \
    -I native/mahix_m18_core \
    native/mahix_m18_core/bitboard.cpp \
    native/mahix_m18_core/zobrist.cpp \
    native/mahix_m18_core/position.cpp \
    native/mahix_m18_core/classical_eval.cpp \
    native/mahix_m18_core/evaluator.cpp \
    native/mahix_m18_core/nnue.cpp \
    native/mahix_m18_core/transposition_table.cpp \
    native/mahix_m18_core/search.cpp \
    native/mahix_m18_core/pyrrhic/tbprobe.cpp \
    native/mahix_m18_core/uci_main.cpp \
    -o mahix_uci
fi

if [[ "$MODE" == "all" || "$MODE" == "mnn7" ]]; then
  ENC_MNN7="data/selfplay/.encoded_mnn7_gen11"
  echo ""
  echo "=== Encoding MED1 Dataset for MNN7 (${ENC_MNN7}) ==="
  ./mahix_uci encode mnn7 "${ENC_MNN7}" "${NPROC}" "${SEED}" "${VAL_FRAC}" "${MAX_PER_GAME}" "${PREV_GEN_WEIGHT}" "${OLD_GEN_WEIGHT}" "${POOL[@]}"

  echo ""
  echo "=== [1/3 MNN7 Control] Training Gen-11 MNN7 k=256 ==="
  "${PYTHON_BIN}" -u training/train_nnue_selfplay_scratch.py \
    --arch mnn7 --hidden-size 256 --specialist-profile tactical \
    --lambda-start 0.85 --lambda-end 0.75 --loss-exponent 2.8 \
    --prev-gen-weight "${PREV_GEN_WEIGHT}" --old-gen-weight "${OLD_GEN_WEIGHT}" --seed "${SEED}" \
    --encoded-dir "${ENC_MNN7}" \
    --out models/mahix_nnue_scratch_gen11_mnn7.bin \
    --epochs 8 --patience 8 --batch-size 4096 --lr 2.5e-3 --min-lr 1.0e-5 \
    --warmup-steps 500 --delta-reg 1e-3 --ema-beta 0.9995 --ema-epochs 2 \
    --no-irls-head-fit --save-late-epochs 3 2>&1 | tee logs/train_gen11_mnn7.log
  if [[ "$MODE" == "all" ]]; then
    rm -rf "${ENC_MNN7}"
  fi
fi

if [[ "$MODE" == "all" || "$MODE" == "mnn11_384" || "$MODE" == "mnn11_512" ]]; then
  ENC_4HM="data/selfplay/.encoded_4hm_gen11"
  echo ""
  echo "=== Encoding Shared MED1 4-HM Dataset (${ENC_4HM}) ==="
  ./mahix_uci encode 4hm "${ENC_4HM}" "${NPROC}" "${SEED}" "${VAL_FRAC}" "${MAX_PER_GAME}" "${PREV_GEN_WEIGHT}" "${OLD_GEN_WEIGHT}" "${POOL[@]}"
fi

if [[ "$MODE" == "all" || "$MODE" == "mnn11_384" ]]; then
  echo ""
  echo "=== [2/3 MN11-384] Training Gen-11 MN11-Pairwise k=384 ==="
  "${PYTHON_BIN}" -u training/train_nnue_selfplay_scratch.py \
    --arch mnn11 --hidden-size 384 --specialist-profile tactical \
    --lambda-start 0.85 --lambda-end 0.75 --loss-exponent 2.8 \
    --prev-gen-weight "${PREV_GEN_WEIGHT}" --old-gen-weight "${OLD_GEN_WEIGHT}" --seed "${SEED}" \
    --encoded-dir "${ENC_4HM}" \
    --out models/mahix_nnue_scratch_gen11_mnn11_k384.bin \
    --epochs 10 --patience 10 --batch-size 4096 --lr 2.2e-3 --min-lr 1.0e-5 \
    --warmup-steps 500 --delta-reg 1.25e-3 --ema-beta 0.9995 --ema-epochs 2 \
    --no-irls-head-fit --save-late-epochs 3 2>&1 | tee logs/train_gen11_mnn11_k384.log
fi

if [[ "$MODE" == "all" || "$MODE" == "mnn11_512" ]]; then
  echo ""
  echo "=== [3/3 MN11-512] Training Gen-11 MN11-Pairwise k=512 ==="
  "${PYTHON_BIN}" -u training/train_nnue_selfplay_scratch.py \
    --arch mnn11 --hidden-size 512 --specialist-profile tactical \
    --lambda-start 0.85 --lambda-end 0.75 --loss-exponent 2.8 \
    --prev-gen-weight "${PREV_GEN_WEIGHT}" --old-gen-weight "${OLD_GEN_WEIGHT}" --seed "${SEED}" \
    --encoded-dir "${ENC_4HM}" \
    --out models/mahix_nnue_scratch_gen11_mnn11_k512.bin \
    --epochs 10 --patience 10 --batch-size 4096 --lr 2.0e-3 --min-lr 1.0e-5 \
    --warmup-steps 500 --delta-reg 1.5e-3 --ema-beta 0.9995 --ema-epochs 2 \
    --no-irls-head-fit --save-late-epochs 3 2>&1 | tee logs/train_gen11_mnn11_k512.log
fi

echo ""
echo "=== Epoch Summary ==="
for logf in logs/train_gen11_mnn7.log logs/train_gen11_mnn11_k384.log logs/train_gen11_mnn11_k512.log; do
  if [[ -f "$logf" ]]; then
    echo "--- $logf ---"
    grep -E "Training config:|Loaded MED1|Epoch \[|Early stopping|Exported " "$logf" || true
  fi
done

echo ""
echo "=== Packaging Trained Models & Logs ==="
shopt -s nullglob
OUT_FILES=(models/mahix_nnue_scratch_gen11_*.bin logs/train_gen11_*.log)
shopt -u nullglob
if [[ ${#OUT_FILES[@]} -eq 0 ]]; then
  echo "ERROR: No trained Gen-11 model/log files found to package!"
  exit 1
fi
tar -czf gen11_trained_models.tar.gz "${OUT_FILES[@]}"
ls -lh gen11_trained_models.tar.gz
sha256sum "${OUT_FILES[@]}" gen11_trained_models.tar.gz
