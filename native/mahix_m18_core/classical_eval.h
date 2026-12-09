// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "types.h"
#include "position.h"
#include "bitboard.h"
#include <algorithm>
#include <array>

namespace mahix {

class ClassicalEval {
public:
    // Midgame and Endgame piece values (Texel-tuned values in centipawns)
    static constexpr int MG_VALUE[7] = {0, 75, 327, 355, 467, 1015, 0};
    static constexpr int EG_VALUE[7] = {0, 85, 271, 286, 501, 926, 0};

    // PeSTO Piece-Square Tables (White perspective, squares 0=a1 .. 63=h8)
    static const int MG_PAWN_TABLE[64];
    static const int EG_PAWN_TABLE[64];

    static const int MG_KNIGHT_TABLE[64];
    static const int EG_KNIGHT_TABLE[64];

    static const int MG_BISHOP_TABLE[64];
    static const int EG_BISHOP_TABLE[64];

    static const int MG_ROOK_TABLE[64];
    static const int EG_ROOK_TABLE[64];

    static const int MG_QUEEN_TABLE[64];
    static const int EG_QUEEN_TABLE[64];

    static const int MG_KING_TABLE[64];
    static const int EG_KING_TABLE[64];

    // Evaluates position from side to move's perspective in centipawns
    static int evaluate(const Position& pos);

    // Fast static evaluation from White's perspective in centipawns
    static int evaluate_white(const Position& pos);

    // Feature extraction for Texel tuning (24 floats)
    static void extract_features(const Position& pos, float* out_features);
};

} // namespace mahix
