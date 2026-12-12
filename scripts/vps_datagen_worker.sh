#!/usr/bin/env bash
# vps_datagen_worker.sh — Resource-capped Gen-12 self-play & batch re-scoring worker for Linux VPS nodes
# Auto-adapts to:
#   - 4-core VPS: 2 threads pinned to cores 2-3 (taskset -c 2,3 nice -n 19)
#   - 1-core VPS: 1 thread at lowest OS priority (nice -n 19), 2500-game chunks

set -euo pipefail

WORKDIR="${HOME}/mahix_vps_worker"
mkdir -p "${WORKDIR}/chunks" "${WORKDIR}/done" "${WORKDIR}/rescore_in" "${WORKDIR}/rescore_out"
cd "${WORKDIR}"

if ! command -v g++ >/dev/null 2>&1; then
    echo "[VPS Worker] Installing g++ compiler..."
    while fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1; do sleep 2; done
    DEBIAN_FRONTEND=noninteractive apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq g++
fi

NPROC=$(nproc 2>/dev/null || echo 1)
MEM_KB=$(awk '/MemTotal/ {print $2}' /proc/meminfo 2>/dev/null || echo 4000000)

if [ ! -x "./mahix_uci" ]; then
    echo "[VPS Worker] Compiling native Linux mahix_uci binary (nproc=${NPROC}, mem_kb=${MEM_KB})..."
    LTO_FLAG="-flto"
    if [ "${MEM_KB}" -lt 2000000 ]; then
        LTO_FLAG=""
    fi
    COMPILE_PREFIX="nice -n 19"
    if [ "${NPROC}" -ge 6 ]; then
        COMPILE_PREFIX="taskset -c 3-$(( NPROC - 1 )) nice -n 19"
    elif [ "${NPROC}" -ge 4 ]; then
        COMPILE_PREFIX="taskset -c 1-$(( NPROC - 1 )) nice -n 19"
    fi
    ${COMPILE_PREFIX} g++ -std=c++20 -O3 -march=x86-64-v3 -mavx2 -mfma -mbmi2 -mpopcnt ${LTO_FLAG} -DNDEBUG -ffast-math -pthread \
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
    echo "[VPS Worker] Compilation complete!"
fi

NODES_PER_MOVE=5000
RESCORE_DEPTH=7
GDRIVE_REMOTE="${GDRIVE_REMOTE:-}"

if [ "${NPROC}" -ge 6 ]; then
    THREADS=$(( NPROC - 3 ))
    GAMES_PER_CHUNK=2500
    RUN_PREFIX="taskset -c 3-$(( NPROC - 1 )) ionice -c 3 nice -n 19"
elif [ "${NPROC}" -ge 4 ]; then
    THREADS=3
    GAMES_PER_CHUNK=2500
    RUN_PREFIX="taskset -c 1,2,3 ionice -c 3 nice -n 19"
else
    THREADS=1
    GAMES_PER_CHUNK=1000
    RUN_PREFIX="ionice -c 3 nice -n 19"
fi

echo "[VPS Worker] Starting resource-capped Gen-12 pure Gen-11 MN11 k=512 + Phase-13 worker loop (${RUN_PREFIX}, ${THREADS} thread(s), ${GAMES_PER_CHUNK} games/chunk)..."

# Stop any SPRT/Round-Robin service before starting datagen
systemctl stop mahix-sprt.service 2>/dev/null || true

# Ensure mahix_gen11_mn11_k512_master.bin points to the 6.4 MB k=512 Gen-11 MN11 model
if [ -f "${WORKDIR}/models/mahix_nnue_scratch_gen11_mnn11_k512.bin" ]; then
    GEN11_BYTES=$(wc -c < "${WORKDIR}/models/mahix_nnue_scratch_gen11_mnn11_k512.bin" | tr -d ' ')
    if [ "${GEN11_BYTES}" -gt 6000000 ]; then
        cp -f "${WORKDIR}/models/mahix_nnue_scratch_gen11_mnn11_k512.bin" "${WORKDIR}/models/mahix_gen11_mn11_k512_master.bin"
    fi
fi

CHUNK_IDX=0

while true; do
    # Coexistence guard (optional): keep any user-configured host services active
    if [ "${NPROC}" -ge 4 ] && [ -n "${PROTECTED_SERVICES:-}" ]; then
        for svc in ${PROTECTED_SERVICES}; do
            if systemctl list-unit-files "${svc}" >/dev/null 2>&1; then
                systemctl is-active --quiet "${svc}" || systemctl start "${svc}" 2>/dev/null || true
            fi
        done
    fi
    # Priority 1: Process any queued FEN re-scoring chunks at depth 7 with Gen-6 k=256 master
    NEXT_RESCORE=$(ls -1 "${WORKDIR}/rescore_in"/chunk_*.jsonl 2>/dev/null | sort | head -n 1 || true)
    if [ -n "${NEXT_RESCORE}" ] && [ -f "${NEXT_RESCORE}" ]; then
        CNAME=$(basename "${NEXT_RESCORE}")
        TMP_RESCORE="${WORKDIR}/rescore_out/${CNAME}.tmp"
        OUT_RESCORE="${WORKDIR}/rescore_out/${CNAME}"
        if [ -f "${WORKDIR}/models/mahix_gen6_k256_master.bin" ]; then
            cp -f "${WORKDIR}/models/mahix_gen6_k256_master.bin" "${WORKDIR}/models/mahix_nnue_scratch_gen6.bin"
            cp -f "${WORKDIR}/models/mahix_gen6_k256_master.bin" "${WORKDIR}/models/mahix_nnue_scratch_gen5.bin"
        fi
        echo "[VPS Worker] Re-scoring ${CNAME} at depth ${RESCORE_DEPTH} (${THREADS} thread(s))..."
        ${RUN_PREFIX} ./mahix_uci rescore "${NEXT_RESCORE}" "${TMP_RESCORE}" "${RESCORE_DEPTH}" "${THREADS}"
        mv "${TMP_RESCORE}" "${OUT_RESCORE}"
        rm -f "${NEXT_RESCORE}"
        echo "[VPS Worker] Completed re-scoring ${CNAME} -> ${OUT_RESCORE} ($(du -h "${OUT_RESCORE}" | awk '{print $1}'))"
        continue
    fi

    # Disk safety check: never allow chunks/ + rescore_out/ to exceed 300 MB
    CHUNK_KB=$(du -sk "${WORKDIR}/chunks" "${WORKDIR}/rescore_out" 2>/dev/null | awk '{s+=$1} END {print s+0}')
    if [ "${CHUNK_KB}" -gt 307200 ]; then
        echo "[VPS Worker] Output directories exceeded 300 MB (${CHUNK_KB} KB); waiting 60s for sync/upload to drain..."
        sleep 60
        continue
    fi

    # Priority 2: Generate new Gen-12 self-play data using 100% pure Gen-11 (MN11 k=512) + Phase 13 search
    CHUNK_IDX=$(( CHUNK_IDX + 1 ))
    if [ -f "${WORKDIR}/models/mahix_gen11_mn11_k512_master.bin" ]; then
        cp -f "${WORKDIR}/models/mahix_gen11_mn11_k512_master.bin" "${WORKDIR}/models/mahix_nnue_scratch_gen11_mnn11_k512.bin"
    fi
    if [ ! -f "${WORKDIR}/models/mahix_nnue_scratch_gen11_mnn11_k512.bin" ]; then
        echo "[VPS Worker] ERROR: Missing models/mahix_nnue_scratch_gen11_mnn11_k512.bin; sleeping 60s..."
        sleep 60
        continue
    fi

    TS=$(date +%Y%m%d_%H%M%S)_$$_${CHUNK_IDX}
    TMP_FILE="${WORKDIR}/chunks/gen12_vps_mn11k512_${TS}.jsonl.tmp"
    OUT_FILE="${WORKDIR}/chunks/gen12_vps_mn11k512_${TS}.jsonl"
    OPENING_BOOK="data/openings/datagen_balanced.epd"
    if [ -f "${WORKDIR}/data/openings/datagen_gen10_mixed.epd" ]; then
        OPENING_BOOK="data/openings/datagen_gen10_mixed.epd"
    fi

    echo "[VPS Worker] Generating Gen-12 chunk ${TS} [profile=gen11_mn11k512_phase13, book=${OPENING_BOOK}] (${GAMES_PER_CHUNK} games, ${NODES_PER_MOVE} nodes/move, ${THREADS} thread(s))..."
    ${RUN_PREFIX} ./mahix_uci datagen "${GAMES_PER_CHUNK}" "${NODES_PER_MOVE}" "${THREADS}" "${TMP_FILE}" "${OPENING_BOOK}"
    mv "${TMP_FILE}" "${OUT_FILE}"
    echo "[VPS Worker] Completed Gen-12 chunk: ${OUT_FILE} ($(du -h "${OUT_FILE}" | awk '{print $1}'))"

    if [ -n "${GDRIVE_REMOTE}" ] && command -v rclone >/dev/null 2>&1; then
        echo "[VPS Worker] Uploading ${OUT_FILE} to ${GDRIVE_REMOTE} and deleting local copy..."
        if rclone move "${OUT_FILE}" "${GDRIVE_REMOTE}/" --transfers 1; then
            echo "[VPS Worker] Uploaded and removed ${OUT_FILE}."
        fi
    fi
done
