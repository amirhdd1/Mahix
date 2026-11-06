#!/usr/bin/env bash
# vps_datagen_worker.sh — Resource-capped Gen-3 self-play generator for Linux VPS (YOUR_VPS_IP)
# Constraints enforced:
#   1. Hard-capped to 2 threads (50% of 4 vCPUs), pinned to cores 2-3 (taskset -c 2,3) + lowest priority (nice -n 19).
#      Cores 0-1 remain 100% idle for other VPS services.
#   2. Modest memory footprint: Datagen uses 16 MB TT per thread = 32 MB total RAM (~35 MB RSS).
#   3. Disk safety: Generates in small 5,000-game (~7 MB) chunks, optionally uploads via rclone to Google Drive,
#      and pauses automatically if unsynced local chunks ever exceed 500 MB.

set -euo pipefail

WORKDIR="${HOME}/mahix_vps_worker"
mkdir -p "${WORKDIR}/chunks" "${WORKDIR}/done"
cd "${WORKDIR}"

if [ ! -x "./mahix_uci" ]; then
    echo "[VPS Worker] Compiling native Linux mahix_uci binary..."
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
    echo "[VPS Worker] Compilation complete!"
fi

GAMES_PER_CHUNK=5000
NODES_PER_MOVE=5000
THREADS=2
GDRIVE_REMOTE="${GDRIVE_REMOTE:-}" # e.g. "gdrive:mahix_gen3" if rclone is configured

echo "[VPS Worker] Starting resource-capped datagen loop (taskset -c 2,3 nice -n 19, 2 threads, 32 MB RAM)..."

while true; do
    # Disk safety check: never allow chunks/ to exceed 500 MB on the 30 GB VPS disk
    CHUNK_KB=$(du -sk "${WORKDIR}/chunks" | awk '{print $1}')
    if [ "${CHUNK_KB}" -gt 512000 ]; then
        echo "[VPS Worker] chunks/ exceeded 500 MB (${CHUNK_KB} KB); waiting 60s for sync/upload to drain..."
        sleep 60
        continue
    fi

    TS=$(date +%Y%m%d_%H%M%S)
    TMP_FILE="${WORKDIR}/chunks/gen3_vps_${TS}.jsonl.tmp"
    OUT_FILE="${WORKDIR}/chunks/gen3_vps_${TS}.jsonl"

    echo "[VPS Worker] Generating chunk ${TS} (${GAMES_PER_CHUNK} games, ${NODES_PER_MOVE} nodes/move, ${THREADS} threads on cores 2,3)..."
    taskset -c 2,3 nice -n 19 ./mahix_uci datagen "${GAMES_PER_CHUNK}" "${NODES_PER_MOVE}" "${THREADS}" "${TMP_FILE}" data/openings/datagen_balanced.epd

    mv "${TMP_FILE}" "${OUT_FILE}"
    echo "[VPS Worker] Completed chunk: ${OUT_FILE} ($(du -h "${OUT_FILE}" | awk '{print $1}'))"

    # If rclone Google Drive remote is configured, upload and delete local chunk immediately
    if [ -n "${GDRIVE_REMOTE}" ] && command -v rclone >/dev/null 2>&1; then
        echo "[VPS Worker] Uploading ${OUT_FILE} to ${GDRIVE_REMOTE} and deleting local copy..."
        if rclone move "${OUT_FILE}" "${GDRIVE_REMOTE}/" --transfers 1; then
            echo "[VPS Worker] Uploaded and removed ${OUT_FILE}."
        fi
    fi
done
