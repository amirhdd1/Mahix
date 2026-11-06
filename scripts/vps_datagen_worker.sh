#!/usr/bin/env bash
# vps_datagen_worker.sh — Resource-capped Gen-3 self-play generator for Linux VPS nodes
# Auto-adapts to:
#   - 4-core VPS (YOUR_VPS_IP): 2 threads pinned to cores 2-3 (taskset -c 2,3 nice -n 19)
#   - 1-core VPS (YOUR_SINGLE_CORE_VPS_IP):   1 thread at lowest OS priority (nice -n 19), 2500-game chunks

set -euo pipefail

WORKDIR="${HOME}/mahix_vps_worker"
mkdir -p "${WORKDIR}/chunks" "${WORKDIR}/done"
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
    nice -n 19 g++ -std=c++20 -O3 -march=x86-64-v3 -mavx2 -mfma -mbmi2 -mpopcnt ${LTO_FLAG} -DNDEBUG -ffast-math -pthread \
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
GDRIVE_REMOTE="${GDRIVE_REMOTE:-}"

if [ "${NPROC}" -ge 4 ]; then
    THREADS=2
    GAMES_PER_CHUNK=5000
    RUN_PREFIX="taskset -c 2,3 nice -n 19"
else
    THREADS=1
    GAMES_PER_CHUNK=2500
    RUN_PREFIX="nice -n 19"
fi

echo "[VPS Worker] Starting resource-capped datagen loop (${RUN_PREFIX}, ${THREADS} thread(s), ${GAMES_PER_CHUNK} games/chunk)..."

while true; do
    # Disk safety check: never allow chunks/ to exceed 300 MB
    CHUNK_KB=$(du -sk "${WORKDIR}/chunks" | awk '{print $1}')
    if [ "${CHUNK_KB}" -gt 307200 ]; then
        echo "[VPS Worker] chunks/ exceeded 300 MB (${CHUNK_KB} KB); waiting 60s for sync/upload to drain..."
        sleep 60
        continue
    fi

    TS=$(date +%Y%m%d_%H%M%S)_$$
    TMP_FILE="${WORKDIR}/chunks/gen3_vps_${TS}.jsonl.tmp"
    OUT_FILE="${WORKDIR}/chunks/gen3_vps_${TS}.jsonl"

    echo "[VPS Worker] Generating chunk ${TS} (${GAMES_PER_CHUNK} games, ${NODES_PER_MOVE} nodes/move, ${THREADS} thread(s))..."
    ${RUN_PREFIX} ./mahix_uci datagen "${GAMES_PER_CHUNK}" "${NODES_PER_MOVE}" "${THREADS}" "${TMP_FILE}" data/openings/datagen_balanced.epd

    mv "${TMP_FILE}" "${OUT_FILE}"
    echo "[VPS Worker] Completed chunk: ${OUT_FILE} ($(du -h "${OUT_FILE}" | awk '{print $1}'))"

    if [ -n "${GDRIVE_REMOTE}" ] && command -v rclone >/dev/null 2>&1; then
        echo "[VPS Worker] Uploading ${OUT_FILE} to ${GDRIVE_REMOTE} and deleting local copy..."
        if rclone move "${OUT_FILE}" "${GDRIVE_REMOTE}/" --transfers 1; then
            echo "[VPS Worker] Uploaded and removed ${OUT_FILE}."
        fi
    fi
done
