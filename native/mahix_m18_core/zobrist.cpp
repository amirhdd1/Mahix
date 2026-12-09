// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#include "zobrist.h"

namespace mahix {

std::array<std::array<uint64_t, 64>, 13> Zobrist::s_pieces;
std::array<uint64_t, 16> Zobrist::s_castling;
std::array<uint64_t, 64> Zobrist::s_en_passant;
uint64_t Zobrist::s_side = 0;

namespace {
    bool s_zobrist_initialized = false;

    // SplitMix64 PRNG for deterministic keys
    uint64_t splitmix64(uint64_t& state) {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
}

void Zobrist::init() {
    if (s_zobrist_initialized) return;
    s_zobrist_initialized = true;

    uint64_t state = 1070372; // Fixed seed for reproducibility

    for (int p = 0; p < 13; ++p) {
        for (int sq = 0; sq < 64; ++sq) {
            s_pieces[p][sq] = (p == NO_PIECE) ? 0ULL : splitmix64(state);
        }
    }

    for (int i = 0; i < 16; ++i) {
        s_castling[i] = splitmix64(state);
    }

    for (int sq = 0; sq < 64; ++sq) {
        s_en_passant[sq] = splitmix64(state);
    }

    s_side = splitmix64(state);
}

} // namespace mahix
