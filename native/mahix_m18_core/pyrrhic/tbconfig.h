#pragma once

#include "../bitboard.h"

inline int pyrrhic_poplsb(uint64_t* x) {
    int lsb = mahix::lsb(*x);
    *x &= *x - 1;
    return lsb;
}

#define PYRRHIC_POPCOUNT(x) (mahix::popcount(x))
#define PYRRHIC_LSB(x) (mahix::lsb(x))
#define PYRRHIC_POPLSB(x) (pyrrhic_poplsb(x))

#define PYRRHIC_PAWN_ATTACKS(sq, c) (mahix::Bitboards::pawn_attacks((c) ? mahix::WHITE : mahix::BLACK, static_cast<mahix::Square>(sq)))
#define PYRRHIC_KNIGHT_ATTACKS(sq) (mahix::Bitboards::knight_attacks(static_cast<mahix::Square>(sq)))
#define PYRRHIC_BISHOP_ATTACKS(sq, occ) (mahix::Bitboards::bishop_attacks(static_cast<mahix::Square>(sq), static_cast<mahix::Bitboard>(occ)))
#define PYRRHIC_ROOK_ATTACKS(sq, occ) (mahix::Bitboards::rook_attacks(static_cast<mahix::Square>(sq), static_cast<mahix::Bitboard>(occ)))
#define PYRRHIC_QUEEN_ATTACKS(sq, occ) (mahix::Bitboards::queen_attacks(static_cast<mahix::Square>(sq), static_cast<mahix::Bitboard>(occ)))
#define PYRRHIC_KING_ATTACKS(sq) (mahix::Bitboards::king_attacks(static_cast<mahix::Square>(sq)))
