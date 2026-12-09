// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "types.h"
#include <array>

namespace mahix {

class Zobrist {
public:
    static void init();

    static uint64_t piece(Piece p, Square sq) { return s_pieces[p][sq]; }
    static uint64_t castling(uint8_t cr) { return s_castling[cr & 15]; }
    static uint64_t en_passant(Square sq) { return (sq >= 0 && sq < 64) ? s_en_passant[sq] : 0ULL; }
    static uint64_t side_to_move() { return s_side; }

private:
    static std::array<std::array<uint64_t, 64>, 13> s_pieces;
    static std::array<uint64_t, 16> s_castling;
    static std::array<uint64_t, 64> s_en_passant;
    static uint64_t s_side;
};

} // namespace mahix
