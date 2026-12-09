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
    int16_t static_eval = VALUE_NONE;
    uint8_t depth = 0;
    uint8_t flag = FLAG_NONE;
    uint8_t generation = 0;
    bool tt_pv = false;
    Move best_move;
};

struct alignas(16) TTSlot {
    uint64_t key_xor_data = 0;
    uint64_t data = 0;
};

struct alignas(64) TTCluster {
    TTSlot slots[4];
};

class TranspositionTable {
public:
    TranspositionTable(size_t size_mb = 64);

    void clear();
    void new_search();

    void store(uint64_t key, int depth, uint8_t flag, int score, Move best_move, int ply = 0, bool is_pv = false, int static_eval = VALUE_NONE);
    bool probe(uint64_t key, int depth, int alpha, int beta, int& out_score, Move& out_move, int ply = 0);
    bool probe_entry(uint64_t key, TTEntry& out_entry, int& out_restored_score, int ply = 0);
    bool get_best_move(uint64_t key, Move& out_move);
    void prefetch(uint64_t key) const;

    size_t size() const { return m_clusters.size() * 4; }
    int hashfull() const;
    uint64_t hits() const { return m_hits; }
    uint64_t probes() const { return m_probes; }

private:
    std::vector<TTCluster> m_clusters;
    size_t m_mask = 0;
    uint8_t m_generation = 0;
    uint64_t m_hits = 0;
    uint64_t m_probes = 0;
};

} // namespace mahix
