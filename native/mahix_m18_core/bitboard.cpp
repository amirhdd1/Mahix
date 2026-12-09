// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#include "bitboard.h"
#include <cstdlib>
#include <cstring>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace mahix {

bool Bitboards::s_use_pext = true;
std::array<Bitboard, 64> Bitboards::s_knight_attacks;
std::array<Bitboard, 64> Bitboards::s_king_attacks;
std::array<std::array<Bitboard, 64>, 2> Bitboards::s_pawn_attacks;
std::array<std::array<Bitboard, 64>, 8> Bitboards::s_ray_masks;
std::array<std::array<Bitboard, 64>, 64> Bitboards::s_between_bb;
std::array<std::array<Bitboard, 64>, 64> Bitboards::s_line_bb;

std::array<Bitboards::SliderSlot, 64> Bitboards::s_bishop_slots;
std::array<Bitboard, 64> Bitboards::s_bishop_masks;
std::array<Bitboard, 64> Bitboards::s_bishop_magics;
std::array<uint8_t, 64> Bitboards::s_bishop_shifts;
std::array<uint32_t, 64> Bitboards::s_bishop_offsets;
std::array<Bitboard, 5248> Bitboards::s_bishop_table;
std::array<Bitboard, 5248> Bitboards::s_bishop_magic_table;

std::array<Bitboards::SliderSlot, 64> Bitboards::s_rook_slots;
std::array<Bitboard, 64> Bitboards::s_rook_masks;
std::array<Bitboard, 64> Bitboards::s_rook_magics;
std::array<uint8_t, 64> Bitboards::s_rook_shifts;
std::array<uint32_t, 64> Bitboards::s_rook_offsets;
std::array<Bitboard, 102400> Bitboards::s_rook_table;
std::array<Bitboard, 102400> Bitboards::s_rook_magic_table;

namespace {
    bool s_initialized = false;

    struct MagicPRNG {
        uint64_t s;
        explicit MagicPRNG(uint64_t seed) : s(seed) {}
        uint64_t rand64() {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            return s * 2685821657736338717ULL;
        }
        uint64_t sparse_rand() {
            return rand64() & rand64() & rand64();
        }
    };

    inline Square msb_sq(Bitboard b) {
#ifdef _MSC_VER
        unsigned long idx = 0;
        _BitScanReverse64(&idx, b);
        return static_cast<Square>(idx);
#else
        return static_cast<Square>(63 - __builtin_clzll(b));
#endif
    }

    bool detect_fast_pext() {
#if !defined(__BMI2__) || defined(MAHIX_USE_MAGIC)
        return false;
#else
#ifndef MAHIX_UWP
        if (const char* env = std::getenv("MAHIX_USE_MAGIC")) {
            if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0) {
                return false;
            }
        }
#endif
#if defined(__x86_64__) || defined(_M_X64)
#ifdef _MSC_VER
        int regs[4] = {0, 0, 0, 0};
        __cpuid(regs, 0);
        if (regs[0] > 0) {
            bool is_amd = (static_cast<unsigned int>(regs[1]) == 0x68747541U &&
                           static_cast<unsigned int>(regs[3]) == 0x69746E65U &&
                           static_cast<unsigned int>(regs[2]) == 0x444D4163U);
            if (is_amd) {
                __cpuid(regs, 1);
                unsigned int eax = static_cast<unsigned int>(regs[0]);
                unsigned int base_family = (eax >> 8) & 0xFU;
                unsigned int ext_family  = (eax >> 20) & 0xFFU;
                unsigned int family = (base_family == 0xFU) ? (base_family + ext_family) : base_family;
                if (family <= 0x17U) {
                    return false;
                }
            }
        }
#else
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (__get_cpuid(0, &eax, &ebx, &ecx, &edx)) {
            // Check for "AuthenticAMD": ebx="Auth", edx="enti", ecx="cAMD"
            bool is_amd = (ebx == 0x68747541U && edx == 0x69746E65U && ecx == 0x444D4163U);
            if (is_amd && __get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
                unsigned int base_family = (eax >> 8) & 0xFU;
                unsigned int ext_family  = (eax >> 20) & 0xFFU;
                unsigned int family = (base_family == 0xFU) ? (base_family + ext_family) : base_family;
                // AMD Family 0x17 (Zen / Zen+ / Zen 2) has slow microcoded PEXT (18 cycles)
                if (family <= 0x17U) {
                    return false;
                }
            }
        }
#endif
#endif
        return true;
#endif
    }
}

Bitboard Bitboards::bishop_attacks_slow(Square sq, Bitboard occ) {
    Bitboard attacks = 0;
    for (int dir = 4; dir <= 5; ++dir) {
        Bitboard ray = s_ray_masks[dir][sq];
        Bitboard blockers = occ & ray;
        if (blockers) {
            Square b_sq = lsb(blockers);
            attacks |= ray ^ s_ray_masks[dir][b_sq];
        } else {
            attacks |= ray;
        }
    }
    for (int dir = 6; dir <= 7; ++dir) {
        Bitboard ray = s_ray_masks[dir][sq];
        Bitboard blockers = occ & ray;
        if (blockers) {
            Square b_sq = msb_sq(blockers);
            attacks |= ray ^ s_ray_masks[dir][b_sq];
        } else {
            attacks |= ray;
        }
    }
    return attacks;
}

Bitboard Bitboards::rook_attacks_slow(Square sq, Bitboard occ) {
    Bitboard attacks = 0;
    for (int dir = 0; dir <= 2; dir += 2) {
        Bitboard ray = s_ray_masks[dir][sq];
        Bitboard blockers = occ & ray;
        if (blockers) {
            Square b_sq = lsb(blockers);
            attacks |= ray ^ s_ray_masks[dir][b_sq];
        } else {
            attacks |= ray;
        }
    }
    for (int dir = 1; dir <= 3; dir += 2) {
        Bitboard ray = s_ray_masks[dir][sq];
        Bitboard blockers = occ & ray;
        if (blockers) {
            Square b_sq = msb_sq(blockers);
            attacks |= ray ^ s_ray_masks[dir][b_sq];
        } else {
            attacks |= ray;
        }
    }
    return attacks;
}

void Bitboards::init() {
    if (s_initialized) return;
    s_initialized = true;

    // Knight attacks
    const int knight_dx[] = {-2, -2, -1, -1,  1,  1,  2,  2};
    const int knight_dy[] = {-1,  1, -2,  2, -2,  2, -1,  1};
    for (int sq = 0; sq < 64; ++sq) {
        int f = file_of(sq);
        int r = rank_of(sq);
        Bitboard b = 0;
        for (int i = 0; i < 8; ++i) {
            int nf = f + knight_dx[i];
            int nr = r + knight_dy[i];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) {
                b |= square_bb(make_square(nf, nr));
            }
        }
        s_knight_attacks[sq] = b;
    }

    // King attacks
    const int king_dx[] = {-1, -1, -1,  0, 0,  1, 1, 1};
    const int king_dy[] = {-1,  0,  1, -1, 1, -1, 0, 1};
    for (int sq = 0; sq < 64; ++sq) {
        int f = file_of(sq);
        int r = rank_of(sq);
        Bitboard b = 0;
        for (int i = 0; i < 8; ++i) {
            int nf = f + king_dx[i];
            int nr = r + king_dy[i];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) {
                b |= square_bb(make_square(nf, nr));
            }
        }
        s_king_attacks[sq] = b;
    }

    // Pawn attacks
    for (int sq = 0; sq < 64; ++sq) {
        int f = file_of(sq);
        int r = rank_of(sq);
        Bitboard w = 0;
        if (r < 7) {
            if (f > 0) w |= square_bb(make_square(f - 1, r + 1));
            if (f < 7) w |= square_bb(make_square(f + 1, r + 1));
        }
        s_pawn_attacks[WHITE][sq] = w;

        Bitboard blk = 0;
        if (r > 0) {
            if (f > 0) blk |= square_bb(make_square(f - 1, r - 1));
            if (f < 7) blk |= square_bb(make_square(f + 1, r - 1));
        }
        s_pawn_attacks[BLACK][sq] = blk;
    }

    // Ray masks
    // 0: N (+8), 1: S (-8), 2: E (+1), 3: W (-1)
    // 4: NE (+9), 5: NW (+7), 6: SE (-7), 7: SW (-9)
    const int ray_df[] = { 0,  0, 1, -1, 1, -1,  1, -1};
    const int ray_dr[] = { 1, -1, 0,  0, 1,  1, -1, -1};

    for (int dir = 0; dir < 8; ++dir) {
        int df = ray_df[dir];
        int dr = ray_dr[dir];
        for (int sq = 0; sq < 64; ++sq) {
            Bitboard ray = 0;
            int f = file_of(sq) + df;
            int r = rank_of(sq) + dr;
            while (f >= 0 && f < 8 && r >= 0 && r < 8) {
                ray |= square_bb(make_square(f, r));
                f += df;
                r += dr;
            }
            s_ray_masks[dir][sq] = ray;
        }
    }

    // Between and full-line masks for every square pair
    for (int s1 = 0; s1 < 64; ++s1) {
        Bitboard bb1 = square_bb(static_cast<Square>(s1));
        Bitboard diag1 = bishop_attacks_slow(static_cast<Square>(s1), 0ULL);
        Bitboard ortho1 = rook_attacks_slow(static_cast<Square>(s1), 0ULL);
        for (int s2 = 0; s2 < 64; ++s2) {
            s_between_bb[s1][s2] = 0ULL;
            s_line_bb[s1][s2] = 0ULL;
            if (s1 == s2) continue;
            Bitboard bb2 = square_bb(static_cast<Square>(s2));
            if (diag1 & bb2) {
                Bitboard diag2 = bishop_attacks_slow(static_cast<Square>(s2), 0ULL);
                s_line_bb[s1][s2] = (diag1 & diag2) | bb1 | bb2;
                s_between_bb[s1][s2] = bishop_attacks_slow(static_cast<Square>(s1), bb2)
                                     & bishop_attacks_slow(static_cast<Square>(s2), bb1);
            } else if (ortho1 & bb2) {
                Bitboard ortho2 = rook_attacks_slow(static_cast<Square>(s2), 0ULL);
                s_line_bb[s1][s2] = (ortho1 & ortho2) | bb1 | bb2;
                s_between_bb[s1][s2] = rook_attacks_slow(static_cast<Square>(s1), bb2)
                                     & rook_attacks_slow(static_cast<Square>(s2), bb1);
            }
        }
    }

    // Initialize PEXT & Fancy Magic Bishop & Rook attack tables
    s_use_pext = detect_fast_pext();
    constexpr Bitboard outer_edges = FILE_A | FILE_H | RANK_1 | RANK_8;
    uint32_t b_offset = 0;
    uint32_t r_offset = 0;
    static const uint32_t prng_seeds[8] = {728, 10316, 55013, 32803, 12281, 15100, 16645, 255};
    std::vector<Bitboard> occ_list(4096);
    std::vector<Bitboard> ref_list(4096);
    std::vector<uint32_t> visited(4096, 0);
    uint32_t epoch = 0;

    for (int sq = 0; sq < 64; ++sq) {
        Square s = static_cast<Square>(sq);
        Bitboard b_mask = (s_ray_masks[4][sq] | s_ray_masks[5][sq] | s_ray_masks[6][sq] | s_ray_masks[7][sq]) & ~outer_edges;
        int b_bits = popcount(b_mask);
        uint8_t b_shift = static_cast<uint8_t>(64 - b_bits);
        s_bishop_masks[sq] = b_mask;
        s_bishop_shifts[sq] = b_shift;
        s_bishop_offsets[sq] = b_offset;
        s_bishop_slots[sq] = {&s_bishop_table[b_offset], b_mask};

        int b_size = 0;
        Bitboard sub = 0;
        do {
            uint64_t idx = pext_idx(sub, b_mask);
            Bitboard atk = bishop_attacks_slow(s, sub);
            s_bishop_table[b_offset + idx] = atk;
            occ_list[b_size] = sub;
            ref_list[b_size] = atk;
            b_size++;
            sub = (sub - b_mask) & b_mask;
        } while (sub);

        MagicPRNG b_rng(prng_seeds[rank_of(s)]);
        while (true) {
            Bitboard magic = b_rng.sparse_rand();
            if (popcount((b_mask * magic) >> 56) < 6) continue;
            ++epoch;
            int i = 0;
            for (; i < b_size; ++i) {
                uint64_t m_idx = (occ_list[i] * magic) >> b_shift;
                if (visited[m_idx] < epoch) {
                    visited[m_idx] = epoch;
                    s_bishop_magic_table[b_offset + m_idx] = ref_list[i];
                } else if (s_bishop_magic_table[b_offset + m_idx] != ref_list[i]) {
                    break;
                }
            }
            if (i == b_size) {
                s_bishop_magics[sq] = magic;
                break;
            }
        }
        b_offset += static_cast<uint32_t>(b_size);

        Bitboard r_mask = (s_ray_masks[0][sq] & ~RANK_8)
                        | (s_ray_masks[1][sq] & ~RANK_1)
                        | (s_ray_masks[2][sq] & ~FILE_H)
                        | (s_ray_masks[3][sq] & ~FILE_A);
        int r_bits = popcount(r_mask);
        uint8_t r_shift = static_cast<uint8_t>(64 - r_bits);
        s_rook_masks[sq] = r_mask;
        s_rook_shifts[sq] = r_shift;
        s_rook_offsets[sq] = r_offset;
        s_rook_slots[sq] = {&s_rook_table[r_offset], r_mask};

        int r_size = 0;
        sub = 0;
        do {
            uint64_t idx = pext_idx(sub, r_mask);
            Bitboard atk = rook_attacks_slow(s, sub);
            s_rook_table[r_offset + idx] = atk;
            occ_list[r_size] = sub;
            ref_list[r_size] = atk;
            r_size++;
            sub = (sub - r_mask) & r_mask;
        } while (sub);

        MagicPRNG r_rng(prng_seeds[rank_of(s)]);
        while (true) {
            Bitboard magic = r_rng.sparse_rand();
            if (popcount((r_mask * magic) >> 56) < 6) continue;
            ++epoch;
            int i = 0;
            for (; i < r_size; ++i) {
                uint64_t m_idx = (occ_list[i] * magic) >> r_shift;
                if (visited[m_idx] < epoch) {
                    visited[m_idx] = epoch;
                    s_rook_magic_table[r_offset + m_idx] = ref_list[i];
                } else if (s_rook_magic_table[r_offset + m_idx] != ref_list[i]) {
                    break;
                }
            }
            if (i == r_size) {
                s_rook_magics[sq] = magic;
                break;
            }
        }
        r_offset += static_cast<uint32_t>(r_size);
    }
}

} // namespace mahix
