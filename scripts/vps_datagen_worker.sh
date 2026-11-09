#!/usr/bin/env bash
# vps_datagen_worker.sh — Resource-capped Gen-4 self-play & batch re-scoring worker for Linux VPS nodes
# Auto-adapts to:
#   - 4-core VPS (YOUR_VPS_IP): 2 threads pinned to cores 2-3 (taskset -c 2,3 nice -n 19)
#   - 1-core VPS (YOUR_SINGLE_CORE_VPS_IP):   1 thread at lowest OS priority (nice -n 19), 2500-game chunks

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
RESCORE_DEPTH=7
GDRIVE_REMOTE="${GDRIVE_REMOTE:-}"

if [ "${NPROC}" -ge 4 ]; then
    THREADS=3
    GAMES_PER_CHUNK=5000
    RUN_PREFIX="taskset -c 1,2,3 ionice -c 3 nice -n 19"
else
    THREADS=1
    GAMES_PER_CHUNK=2500
    RUN_PREFIX="ionice -c 3 nice -n 19"
fi

echo "[VPS Worker] Starting resource-capped Gen-5 Specialist League worker loop (${RUN_PREFIX}, ${THREADS} thread(s), ${GAMES_PER_CHUNK} games/chunk)..."

# Stop any SPRT/Round-Robin service before starting datagen
systemctl stop mahix-sprt.service 2>/dev/null || true

# Preserve original Gen-4 Main weights if not yet backed up
if [ -f "${WORKDIR}/models/mahix_nnue_scratch_gen4.bin" ] && [ ! -f "${WORKDIR}/models/mahix_gen4_main.bin" ]; then
    cp -f "${WORKDIR}/models/mahix_nnue_scratch_gen4.bin" "${WORKDIR}/models/mahix_gen4_main.bin"
fi

LEAGUE_PROFILES=("tactical" "main" "tactical" "solid" "tactical" "endgame")
CHUNK_IDX=0

while true; do
    # Coexistence guard (VPS 1 only): never interfere with host-service-a / host-service-b; ensure they stay active
    if [ "${NPROC}" -ge 4 ]; then
        if systemctl list-unit-files host-service-a.service >/dev/null 2>&1; then
            systemctl is-active --quiet host-service-a.service || systemctl start host-service-a.service 2>/dev/null || true
        fi
        if systemctl list-unit-files host-service-b.service >/dev/null 2>&1; then
            systemctl is-active --quiet host-service-b.service || systemctl start host-service-b.service 2>/dev/null || true
        fi
    fi
    # Priority 1: Process any queued Gen-1/Gen-2 FEN re-scoring chunks at depth 7
    NEXT_RESCORE=$(ls -1 "${WORKDIR}/rescore_in"/chunk_*.jsonl 2>/dev/null | sort | head -n 1 || true)
    if [ -n "${NEXT_RESCORE}" ] && [ -f "${NEXT_RESCORE}" ]; then
        CNAME=$(basename "${NEXT_RESCORE}")
        TMP_RESCORE="${WORKDIR}/rescore_out/${CNAME}.tmp"
        OUT_RESCORE="${WORKDIR}/rescore_out/${CNAME}"
        # Always use the crowned Tactical winner for depth-7 teacher re-scoring
        if [ -f "${WORKDIR}/models/mahix_gen4_tactical.bin" ]; then
            cp -f "${WORKDIR}/models/mahix_gen4_tactical.bin" "${WORKDIR}/models/mahix_nnue_scratch_gen4.bin"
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

    # Priority 2: Generate new Gen-5 self-play data rotating across the 4-Specialist League
    PROF_IDX=$(( CHUNK_IDX % 6 ))
    PROFILE="${LEAGUE_PROFILES[$PROF_IDX]}"
    CHUNK_IDX=$(( CHUNK_IDX + 1 ))
    SRC_MODEL="${WORKDIR}/models/mahix_gen4_${PROFILE}.bin"
    if [ -f "${SRC_MODEL}" ]; then
        cp -f "${SRC_MODEL}" "${WORKDIR}/models/mahix_nnue_scratch_gen4.bin"
        cp -f "${SRC_MODEL}" "${WORKDIR}/models/mahix_nnue_scratch_gen3.bin"
    fi

    TS=$(date +%Y%m%d_%H%M%S)_$$
    TMP_FILE="${WORKDIR}/chunks/gen5_vps_${PROFILE}_${TS}.jsonl.tmp"
    OUT_FILE="${WORKDIR}/chunks/gen5_vps_${PROFILE}_${TS}.jsonl"

    echo "[VPS Worker] Generating Gen-5 League chunk ${TS} [profile=${PROFILE}] (${GAMES_PER_CHUNK} games, ${NODES_PER_MOVE} nodes/move, ${THREADS} thread(s))..."
    ${RUN_PREFIX} ./mahix_uci datagen "${GAMES_PER_CHUNK}" "${NODES_PER_MOVE}" "${THREADS}" "${TMP_FILE}" data/openings/datagen_balanced.epd

    # If trajectory was generated by a non-Tactical specialist (main/solid/endgame), re-score FENs at depth 7
    # with the crowned Mahix_Tactical teacher so all Gen-5 chunks share a unified evaluation scale!
    if [ "${PROFILE}" != "tactical" ] && [ -f "${WORKDIR}/models/mahix_gen4_tactical.bin" ]; then
        cp -f "${WORKDIR}/models/mahix_gen4_tactical.bin" "${WORKDIR}/models/mahix_nnue_scratch_gen4.bin"
        cp -f "${WORKDIR}/models/mahix_gen4_tactical.bin" "${WORKDIR}/models/mahix_nnue_scratch_gen3.bin"
        RESCORED_TMP="${WORKDIR}/chunks/gen5_vps_${PROFILE}_rescored_${TS}.jsonl.tmp"
        OUT_FILE="${WORKDIR}/chunks/gen5_vps_${PROFILE}_rescored_${TS}.jsonl"
        echo "[VPS Worker] Unifying ${PROFILE} chunk evals with Mahix_Tactical at depth ${RESCORE_DEPTH}..."
        ${RUN_PREFIX} ./mahix_uci rescore "${TMP_FILE}" "${RESCORED_TMP}" "${RESCORE_DEPTH}" "${THREADS}"
        rm -f "${TMP_FILE}"
        mv "${RESCORED_TMP}" "${OUT_FILE}"
    else
        mv "${TMP_FILE}" "${OUT_FILE}"
    fi
    echo "[VPS Worker] Completed Gen-5 chunk: ${OUT_FILE} ($(du -h "${OUT_FILE}" | awk '{print $1}'))"

    if [ -n "${GDRIVE_REMOTE}" ] && command -v rclone >/dev/null 2>&1; then
        echo "[VPS Worker] Uploading ${OUT_FILE} to ${GDRIVE_REMOTE} and deleting local copy..."
        if rclone move "${OUT_FILE}" "${GDRIVE_REMOTE}/" --transfers 1; then
            echo "[VPS Worker] Uploaded and removed ${OUT_FILE}."
        fi
    fi
done
