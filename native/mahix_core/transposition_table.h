// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "types.h"
#include <vector>
#include <cstdint>

namespace mahix {

constexpr uint8_t FLAG_NONE = 0;
constexpr uint8_t FLAG_EXACT = 1;
constexpr uint8_t FLAG_LOWERBOUND = 2;
constexpr uint8_t FLAG_UPPERBOUND = 3;

struct TTEntry {
    uint64_t key = 0;
    int16_t score = 0;
    uint8_t depth = 0;
    uint8_t flag = FLAG_NONE;
    uint8_t generation = 0;
    Move best_move;
};

class TranspositionTable {
public:
    TranspositionTable(size_t size_mb = 64);

    void clear();
    void new_search();

    void store(uint64_t key, int depth, uint8_t flag, int score, Move best_move, int ply = 0);
    bool probe(uint64_t key, int depth, int alpha, int beta, int& out_score, Move& out_move, int ply = 0);
    bool get_best_move(uint64_t key, Move& out_move);

    size_t size() const { return m_entries.size(); }
    uint64_t hits() const { return m_hits; }
    uint64_t probes() const { return m_probes; }

private:
    std::vector<TTEntry> m_entries;
    size_t m_mask = 0;
    uint8_t m_generation = 0;
    uint64_t m_hits = 0;
    uint64_t m_probes = 0;
};

} // namespace mahix
