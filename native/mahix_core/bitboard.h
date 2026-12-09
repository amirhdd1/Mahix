// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "types.h"
#include <array>

namespace mahix {

inline int popcount(Bitboard b) {
    return __builtin_popcountll(b);
}

inline Square lsb(Bitboard b) {
    return static_cast<Square>(__builtin_ctzll(b));
}

inline Square pop_lsb(Bitboard& b) {
    Square s = lsb(b);
    b &= b - 1;
    return s;
}

inline Bitboard square_bb(Square s) {
    return 1ULL << s;
}

inline int file_of(Square s) { return s & 7; }
inline int rank_of(Square s) { return s >> 3; }
inline Square make_square(int file, int rank) { return static_cast<Square>((rank << 3) + file); }

constexpr Bitboard FILE_A = 0x0101010101010101ULL;
constexpr Bitboard FILE_B = FILE_A << 1;
constexpr Bitboard FILE_C = FILE_A << 2;
constexpr Bitboard FILE_D = FILE_A << 3;
constexpr Bitboard FILE_E = FILE_A << 4;
constexpr Bitboard FILE_F = FILE_A << 5;
constexpr Bitboard FILE_G = FILE_A << 6;
constexpr Bitboard FILE_H = FILE_A << 7;

constexpr Bitboard RANK_1 = 0x00000000000000FFULL;
constexpr Bitboard RANK_2 = RANK_1 << 8;
constexpr Bitboard RANK_3 = RANK_1 << 16;
constexpr Bitboard RANK_4 = RANK_1 << 24;
constexpr Bitboard RANK_5 = RANK_1 << 32;
constexpr Bitboard RANK_6 = RANK_1 << 40;
constexpr Bitboard RANK_7 = RANK_1 << 48;
constexpr Bitboard RANK_8 = RANK_1 << 56;

class Bitboards {
public:
    static void init();

    static Bitboard knight_attacks(Square sq) { return s_knight_attacks[sq]; }
    static Bitboard king_attacks(Square sq) { return s_king_attacks[sq]; }
    static Bitboard pawn_attacks(Color c, Square sq) { return s_pawn_attacks[c][sq]; }
    
    static Bitboard bishop_attacks(Square sq, Bitboard occ);
    static Bitboard rook_attacks(Square sq, Bitboard occ);
    static Bitboard queen_attacks(Square sq, Bitboard occ) {
        return bishop_attacks(sq, occ) | rook_attacks(sq, occ);
    }

private:
    static std::array<Bitboard, 64> s_knight_attacks;
    static std::array<Bitboard, 64> s_king_attacks;
    static std::array<std::array<Bitboard, 64>, 2> s_pawn_attacks;
    static std::array<std::array<Bitboard, 64>, 8> s_ray_masks;
};

} // namespace mahix
