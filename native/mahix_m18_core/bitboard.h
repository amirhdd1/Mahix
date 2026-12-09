// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "types.h"
#include <array>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace mahix {

#ifdef _MSC_VER
#define MAHIX_LIKELY(x) (x)
#else
#define MAHIX_LIKELY(x) __builtin_expect((x), 1)
#endif

inline int popcount(Bitboard b) {
#ifdef _MSC_VER
    return static_cast<int>(__popcnt64(b));
#else
    return __builtin_popcountll(b);
#endif
}

inline Square lsb(Bitboard b) {
#ifdef _MSC_VER
    unsigned long idx = 0;
    _BitScanForward64(&idx, b);
    return static_cast<Square>(idx);
#else
    return static_cast<Square>(__builtin_ctzll(b));
#endif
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
    struct alignas(16) SliderSlot {
        const Bitboard* table;
        Bitboard mask;
    };

    static void init();

    static inline Bitboard knight_attacks(Square sq) { return s_knight_attacks[sq]; }
    static inline Bitboard king_attacks(Square sq) { return s_king_attacks[sq]; }
    static inline Bitboard pawn_attacks(Color c, Square sq) { return s_pawn_attacks[c][sq]; }
    static inline Bitboard between_bb(Square s1, Square s2) { return s_between_bb[s1][s2]; }
    static inline Bitboard line_bb(Square s1, Square s2) { return s_line_bb[s1][s2]; }

    static inline uint64_t pext_idx(Bitboard occ, Bitboard mask) {
#ifdef __BMI2__
        return _pext_u64(occ, mask);
#else
        uint64_t res = 0;
        for (uint64_t bb = 1; mask; bb += bb) {
            if (occ & (mask & (0ULL - mask))) res |= bb;
            mask &= mask - 1;
        }
        return res;
#endif
    }

    static inline Bitboard bishop_attacks_magic(Square sq, Bitboard occ) {
        uint64_t idx = ((occ & s_bishop_masks[sq]) * s_bishop_magics[sq]) >> s_bishop_shifts[sq];
        return s_bishop_magic_table[s_bishop_offsets[sq] + idx];
    }

    static inline Bitboard rook_attacks_magic(Square sq, Bitboard occ) {
        uint64_t idx = ((occ & s_rook_masks[sq]) * s_rook_magics[sq]) >> s_rook_shifts[sq];
        return s_rook_magic_table[s_rook_offsets[sq] + idx];
    }

    static inline Bitboard bishop_attacks(Square sq, Bitboard occ) {
#if defined(__BMI2__) && !defined(MAHIX_USE_MAGIC)
#if defined(MAHIX_DYNAMIC_PEXT)
        if (MAHIX_LIKELY(s_use_pext)) {
            const auto& slot = s_bishop_slots[sq];
            return slot.table[_pext_u64(occ, slot.mask)];
        }
#else
        const auto& slot = s_bishop_slots[sq];
        return slot.table[_pext_u64(occ, slot.mask)];
#endif
#endif
        return bishop_attacks_magic(sq, occ);
    }

    static inline Bitboard rook_attacks(Square sq, Bitboard occ) {
#if defined(__BMI2__) && !defined(MAHIX_USE_MAGIC)
#if defined(MAHIX_DYNAMIC_PEXT)
        if (MAHIX_LIKELY(s_use_pext)) {
            const auto& slot = s_rook_slots[sq];
            return slot.table[_pext_u64(occ, slot.mask)];
        }
#else
        const auto& slot = s_rook_slots[sq];
        return slot.table[_pext_u64(occ, slot.mask)];
#endif
#endif
        return rook_attacks_magic(sq, occ);
    }

    static inline Bitboard queen_attacks(Square sq, Bitboard occ) {
        return bishop_attacks(sq, occ) | rook_attacks(sq, occ);
    }

    static bool uses_pext() { return s_use_pext; }
    static void set_use_pext(bool enable) { s_use_pext = enable; }

private:
    static Bitboard bishop_attacks_slow(Square sq, Bitboard occ);
    static Bitboard rook_attacks_slow(Square sq, Bitboard occ);

    static bool s_use_pext;
    static std::array<Bitboard, 64> s_knight_attacks;
    static std::array<Bitboard, 64> s_king_attacks;
    static std::array<std::array<Bitboard, 64>, 2> s_pawn_attacks;
    static std::array<std::array<Bitboard, 64>, 8> s_ray_masks;
    static std::array<std::array<Bitboard, 64>, 64> s_between_bb;
    static std::array<std::array<Bitboard, 64>, 64> s_line_bb;

    static std::array<SliderSlot, 64> s_bishop_slots;
    static std::array<Bitboard, 64> s_bishop_masks;
    static std::array<Bitboard, 64> s_bishop_magics;
    static std::array<uint8_t, 64> s_bishop_shifts;
    static std::array<uint32_t, 64> s_bishop_offsets;
    static std::array<Bitboard, 5248> s_bishop_table;
    static std::array<Bitboard, 5248> s_bishop_magic_table;

    static std::array<SliderSlot, 64> s_rook_slots;
    static std::array<Bitboard, 64> s_rook_masks;
    static std::array<Bitboard, 64> s_rook_magics;
    static std::array<uint8_t, 64> s_rook_shifts;
    static std::array<uint32_t, 64> s_rook_offsets;
    static std::array<Bitboard, 102400> s_rook_table;
    static std::array<Bitboard, 102400> s_rook_magic_table;
};

} // namespace mahix
