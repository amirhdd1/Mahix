// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#include "transposition_table.h"
#include <algorithm>

namespace mahix {

TranspositionTable::TranspositionTable(size_t size_mb) {
    size_t num_entries = (size_mb * 1024 * 1024) / sizeof(TTEntry);
    // Round down to power of 2
    size_t power = 1;
    while (power * 2 <= num_entries) {
        power *= 2;
    }
    m_entries.resize(power);
    m_mask = power - 1;
    clear();
}

void TranspositionTable::clear() {
    std::fill(m_entries.begin(), m_entries.end(), TTEntry{});
    m_generation = 0;
    m_hits = 0;
    m_probes = 0;
}

void TranspositionTable::new_search() {
    m_generation++;
}

void TranspositionTable::store(uint64_t key, int depth, uint8_t flag, int score, Move best_move, int ply) {
    size_t index = key & m_mask;
    TTEntry& entry = m_entries[index];

    // Normalize mate score to be relative to root
    int tt_score = score;
    if (tt_score >= MATE_SCORE - 100) tt_score += ply;
    else if (tt_score <= -MATE_SCORE + 100) tt_score -= ply;

    // Replacement condition: empty, same key, different generation, or deeper
    bool replace = (entry.key == 0) ||
                   (entry.key == key) ||
                   (entry.generation != m_generation) ||
                   (depth >= entry.depth);

    if (replace) {
        entry.key = key;
        entry.score = static_cast<int16_t>(tt_score);
        entry.depth = static_cast<uint8_t>(depth);
        entry.flag = flag;
        entry.generation = m_generation;
        if (!best_move.is_null() || entry.key != key) {
            entry.best_move = best_move;
        }
    }
}

bool TranspositionTable::probe(uint64_t key, int depth, int alpha, int beta, int& out_score, Move& out_move, int ply) {
    m_probes++;
    size_t index = key & m_mask;
    const TTEntry& entry = m_entries[index];

    if (entry.key == key) {
        m_hits++;
        out_move = entry.best_move;

        // Restore mate score from root-relative to current search ply
        int restored_score = entry.score;
        if (restored_score >= MATE_SCORE - 100) restored_score -= ply;
        else if (restored_score <= -MATE_SCORE + 100) restored_score += ply;

        if (entry.depth >= depth) {
            if (entry.flag == FLAG_EXACT) {
                out_score = restored_score;
                return true;
            }
            if (entry.flag == FLAG_LOWERBOUND && restored_score >= beta) {
                out_score = restored_score;
                return true;
            }
            if (entry.flag == FLAG_UPPERBOUND && restored_score <= alpha) {
                out_score = restored_score;
                return true;
            }
        }
    }
    return false;
}

bool TranspositionTable::get_best_move(uint64_t key, Move& out_move) {
    size_t index = key & m_mask;
    const TTEntry& entry = m_entries[index];
    if (entry.key == key && !entry.best_move.is_null()) {
        out_move = entry.best_move;
        return true;
    }
    return false;
}

} // namespace mahix
