// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#include "transposition_table.h"
#include <algorithm>
#include <atomic>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

namespace mahix {

static inline uint64_t tt_load_relaxed(const uint64_t* ptr) {
#ifdef _MSC_VER
    return std::atomic_ref<uint64_t>(*const_cast<uint64_t*>(ptr)).load(std::memory_order_relaxed);
#else
    return __atomic_load_n(ptr, __ATOMIC_RELAXED);
#endif
}

static inline void tt_store_relaxed(uint64_t* ptr, uint64_t val) {
#ifdef _MSC_VER
    std::atomic_ref<uint64_t>(*ptr).store(val, std::memory_order_relaxed);
#else
    __atomic_store_n(ptr, val, __ATOMIC_RELAXED);
#endif
}

static inline uint64_t pack_tt_data(int16_t score, int16_t static_eval, uint8_t depth, uint8_t flag, uint8_t gen, Move best_move, bool tt_pv) {
    uint64_t m  = static_cast<uint64_t>(best_move.data & 0xFFFFU);
    uint64_t s  = static_cast<uint64_t>(static_cast<uint16_t>(score));
    uint64_t se = static_cast<uint64_t>(static_cast<uint16_t>(static_eval));
    uint64_t d  = static_cast<uint64_t>(depth & 0x7FU);
    uint64_t f  = static_cast<uint64_t>(flag & 0x3U);
    uint64_t p  = tt_pv ? 1ULL : 0ULL;
    uint64_t g  = static_cast<uint64_t>(gen & 0x3FU);
    return m | (s << 16) | (se << 32) | (d << 48) | (f << 55) | (p << 57) | (g << 58);
}

static inline void unpack_tt_data(uint64_t key, uint64_t data, TTEntry& out) {
    out.key = key;
    out.best_move.data = static_cast<uint32_t>(data & 0xFFFFULL);
    out.score = static_cast<int16_t>(static_cast<uint16_t>((data >> 16) & 0xFFFFULL));
    out.static_eval = static_cast<int16_t>(static_cast<uint16_t>((data >> 32) & 0xFFFFULL));
    out.depth = static_cast<uint8_t>((data >> 48) & 0x7FULL);
    out.flag = static_cast<uint8_t>((data >> 55) & 0x3ULL);
    out.tt_pv = ((data >> 57) & 1ULL) != 0;
    out.generation = static_cast<uint8_t>((data >> 58) & 0x3FULL);
}

TranspositionTable::TranspositionTable(size_t size_mb) {
    size_t num_clusters = (size_mb * 1024 * 1024) / sizeof(TTCluster);
    size_t power = 1;
    while (power * 2 <= num_clusters) {
        power *= 2;
    }
    m_clusters.resize(power);
    m_mask = power - 1;
    clear();
}

void TranspositionTable::clear() {
    std::fill(m_clusters.begin(), m_clusters.end(), TTCluster{});
    m_generation = 0;
    m_hits = 0;
    m_probes = 0;
}

void TranspositionTable::new_search() {
    m_generation = static_cast<uint8_t>((m_generation + 1) & 0x3FU);
}

void TranspositionTable::prefetch(uint64_t key) const {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    if (!m_clusters.empty()) {
        _mm_prefetch(reinterpret_cast<const char*>(&m_clusters[key & m_mask]), _MM_HINT_T0);
    }
#elif defined(__GNUC__) || defined(__clang__)
    if (!m_clusters.empty()) {
        __builtin_prefetch(&m_clusters[key & m_mask], 0, 3);
    }
#else
    (void)key;
#endif
}

void TranspositionTable::store(uint64_t key, int depth, uint8_t flag, int score, Move best_move, int ply, bool is_pv, int static_eval) {
    TTCluster& cluster = m_clusters[key & m_mask];

    // Normalize mate and tablebase win/loss scores to be relative to root
    int tt_score = score;
    if (tt_score >= TB_WIN_IN_MAX_PLY) tt_score += ply;
    else if (tt_score <= -TB_WIN_IN_MAX_PLY) tt_score -= ply;

    uint8_t clamped_depth = static_cast<uint8_t>(std::min(127, std::max(0, depth)));
    int16_t se16 = static_cast<int16_t>(std::max(-32000, std::min(static_cast<int>(VALUE_NONE), static_eval)));

    // 1. Check for same-key hit or empty slot in the 4-way cache-line cluster
    for (int i = 0; i < 4; ++i) {
        TTSlot& slot = cluster.slots[i];
        uint64_t old_kd = tt_load_relaxed(&slot.key_xor_data);
        uint64_t old_d  = tt_load_relaxed(&slot.data);

        if (old_d == 0) {
            uint64_t new_d = pack_tt_data(
                static_cast<int16_t>(tt_score),
                se16,
                clamped_depth,
                flag,
                m_generation,
                best_move,
                is_pv
            );
            tt_store_relaxed(&slot.key_xor_data, key ^ new_d);
            tt_store_relaxed(&slot.data, new_d);
            return;
        }

        if ((old_kd ^ old_d) == key) {
            uint8_t old_depth = static_cast<uint8_t>((old_d >> 48) & 0x7FULL);
            uint8_t old_gen   = static_cast<uint8_t>((old_d >> 58) & 0x3FULL);
            bool old_pv       = (old_gen == m_generation) && (((old_d >> 57) & 1ULL) != 0);
            int16_t old_se    = static_cast<int16_t>(static_cast<uint16_t>((old_d >> 32) & 0xFFFFULL));
            int16_t final_se  = (se16 != VALUE_NONE) ? se16 : old_se;

            // Never let a depth-0 qsearch store overwrite a current-generation main-search (old_depth > 0) entry
            if (depth <= 0 && old_depth > 0 && old_gen == m_generation) {
                return;
            }

            bool replace = (old_gen != m_generation) ||
                           (flag == FLAG_EXACT && depth > 0) ||
                           (depth + 2 + (is_pv ? 2 : 0) >= static_cast<int>(old_depth));

            if (replace) {
                Move move_to_store = best_move;
                if (move_to_store.is_null()) {
                    move_to_store.data = static_cast<uint32_t>(old_d & 0xFFFFULL);
                }
                uint64_t new_d = pack_tt_data(
                    static_cast<int16_t>(tt_score),
                    final_se,
                    clamped_depth,
                    flag,
                    m_generation,
                    move_to_store,
                    is_pv || old_pv
                );
                tt_store_relaxed(&slot.key_xor_data, key ^ new_d);
                tt_store_relaxed(&slot.data, new_d);
            }
            return;
        }
    }

    // 2. All 4 slots occupied by distinct keys: find lowest-priority victim using graduated age
    int victim_idx = 0;
    int min_pri = 1000000;
    for (int i = 0; i < 4; ++i) {
        uint64_t d = tt_load_relaxed(&cluster.slots[i].data);
        int s_depth = static_cast<int>((d >> 48) & 0x7FULL);
        uint8_t s_flag = static_cast<uint8_t>((d >> 55) & 0x3ULL);
        bool s_pv      = ((d >> 57) & 1ULL) != 0;
        uint8_t s_gen  = static_cast<uint8_t>((d >> 58) & 0x3FULL);

        int rel_age = (static_cast<int>(m_generation) - static_cast<int>(s_gen)) & 63;
        int pri = s_depth - 8 * rel_age + ((s_flag == FLAG_EXACT && s_depth > 0) ? 2 : 0) + (s_pv ? 2 : 0);
        if (pri < min_pri) {
            min_pri = pri;
            victim_idx = i;
        }
    }

    // Always replace the lowest-priority slot in the 4-way cluster (deep/fresh entries remain protected in the other 3 slots)
    TTSlot& victim = cluster.slots[victim_idx];
    uint64_t new_d = pack_tt_data(
        static_cast<int16_t>(tt_score),
        se16,
        clamped_depth,
        flag,
        m_generation,
        best_move,
        is_pv
    );
    tt_store_relaxed(&victim.key_xor_data, key ^ new_d);
    tt_store_relaxed(&victim.data, new_d);
}

bool TranspositionTable::probe_entry(uint64_t key, TTEntry& out_entry, int& out_restored_score, int ply) {
#ifdef MAHIX_TT_STATS
    m_probes++;
#endif
    const TTCluster& cluster = m_clusters[key & m_mask];

    for (int i = 0; i < 4; ++i) {
        uint64_t kd = tt_load_relaxed(&cluster.slots[i].key_xor_data);
        uint64_t d  = tt_load_relaxed(&cluster.slots[i].data);

        if (d != 0 && (kd ^ d) == key) {
            unpack_tt_data(key, d, out_entry);
            if (out_entry.flag != FLAG_NONE) {
#ifdef MAHIX_TT_STATS
                m_hits++;
#endif
                int restored_score = out_entry.score;
                if (restored_score >= TB_WIN_IN_MAX_PLY) restored_score -= ply;
                else if (restored_score <= -TB_WIN_IN_MAX_PLY) restored_score += ply;
                out_restored_score = restored_score;
                return true;
            }
        }
    }
    return false;
}

bool TranspositionTable::probe(uint64_t key, int depth, int alpha, int beta, int& out_score, Move& out_move, int ply) {
    TTEntry entry;
    int restored_score = 0;
    if (probe_entry(key, entry, restored_score, ply)) {
        out_move = entry.best_move;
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
    const TTCluster& cluster = m_clusters[key & m_mask];
    for (int i = 0; i < 4; ++i) {
        uint64_t kd = tt_load_relaxed(&cluster.slots[i].key_xor_data);
        uint64_t d  = tt_load_relaxed(&cluster.slots[i].data);
        if (d != 0 && (kd ^ d) == key) {
            Move m;
            m.data = static_cast<uint32_t>(d & 0xFFFFULL);
            if (!m.is_null()) {
                out_move = m;
                return true;
            }
        }
    }
    return false;
}

int TranspositionTable::hashfull() const {
    if (m_clusters.empty()) return 0;
    size_t sample_clusters = std::min<size_t>(250, m_clusters.size());
    int used = 0;
    for (size_t i = 0; i < sample_clusters; ++i) {
        for (int s = 0; s < 4; ++s) {
            uint64_t d = tt_load_relaxed(&m_clusters[i].slots[s].data);
            if (d != 0 && static_cast<uint8_t>((d >> 58) & 0x3FULL) == m_generation) {
                used++;
            }
        }
    }
    return static_cast<int>((used * 1000) / (sample_clusters * 4));
}

} // namespace mahix
