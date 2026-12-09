// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#include "bitboard.h"

namespace mahix {

std::array<Bitboard, 64> Bitboards::s_knight_attacks;
std::array<Bitboard, 64> Bitboards::s_king_attacks;
std::array<std::array<Bitboard, 64>, 2> Bitboards::s_pawn_attacks;
std::array<std::array<Bitboard, 64>, 8> Bitboards::s_ray_masks;

namespace {
    bool s_initialized = false;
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
        // White pawns capture up
        Bitboard w = 0;
        if (r < 7) {
            if (f > 0) w |= square_bb(make_square(f - 1, r + 1));
            if (f < 7) w |= square_bb(make_square(f + 1, r + 1));
        }
        s_pawn_attacks[WHITE][sq] = w;

        // Black pawns capture down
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
}

Bitboard Bitboards::bishop_attacks(Square sq, Bitboard occ) {
    Bitboard attacks = 0;
    // Dirs 4..7: NE, NW, SE, SW
    // Positive rays (NE=4, NW=5): blocker is LSB of (occ & ray)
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
    // Negative rays (SE=6, SW=7): blocker is MSB of (occ & ray)
    for (int dir = 6; dir <= 7; ++dir) {
        Bitboard ray = s_ray_masks[dir][sq];
        Bitboard blockers = occ & ray;
        if (blockers) {
            Square b_sq = static_cast<Square>(63 - __builtin_clzll(blockers));
            attacks |= ray ^ s_ray_masks[dir][b_sq];
        } else {
            attacks |= ray;
        }
    }
    return attacks;
}

Bitboard Bitboards::rook_attacks(Square sq, Bitboard occ) {
    Bitboard attacks = 0;
    // Dirs 0..3: N(0), S(1), E(2), W(3)
    // Positive rays (N=0, E=2): blocker is LSB
    for (int dir : {0, 2}) {
        Bitboard ray = s_ray_masks[dir][sq];
        Bitboard blockers = occ & ray;
        if (blockers) {
            Square b_sq = lsb(blockers);
            attacks |= ray ^ s_ray_masks[dir][b_sq];
        } else {
            attacks |= ray;
        }
    }
    // Negative rays (S=1, W=3): blocker is MSB
    for (int dir : {1, 3}) {
        Bitboard ray = s_ray_masks[dir][sq];
        Bitboard blockers = occ & ray;
        if (blockers) {
            Square b_sq = static_cast<Square>(63 - __builtin_clzll(blockers));
            attacks |= ray ^ s_ray_masks[dir][b_sq];
        } else {
            attacks |= ray;
        }
    }
    return attacks;
}

} // namespace mahix
