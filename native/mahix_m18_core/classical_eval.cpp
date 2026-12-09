// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#include "classical_eval.h"

namespace mahix {

// PeSTO Piece-Square Tables (White perspective, indexed 0=a1 .. 63=h8)
// Ranks 1 to 8:
// Rank 1: 0..7
// Rank 2: 8..15
// Rank 3: 16..23
// Rank 4: 24..31
// Rank 5: 32..39
// Rank 6: 40..47
// Rank 7: 48..55
// Rank 8: 56..63

const int ClassicalEval::MG_PAWN_TABLE[64] = {
      0,   0,   0,   0,   0,   0,   0,   0,
     98, 134,  61,  95,  68, 126,  34, -11,
     -6,   7,  26,  31,  65,  56,  25, -20,
    -14,  13,   6,  21,  23,  12,  17, -23,
    -27,  -2,  -5,  12,  17,   6,  10, -25,
    -26,  -4,  -4, -10,   3,   3,  33, -12,
    -35,  -1, -20, -23, -15,  24,  38, -22,
      0,   0,   0,   0,   0,   0,   0,   0,
};

const int ClassicalEval::EG_PAWN_TABLE[64] = {
      0,   0,   0,   0,   0,   0,   0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,   0,   0,
};

const int ClassicalEval::MG_KNIGHT_TABLE[64] = {
   -167, -89, -34, -49,  61, -97, -15, -107,
    -73, -41,  72,  36,  23,  62,   7,  -17,
    -47,  60,  37,  65,  84, 129,  73,   44,
     -9,  17,  19,  53,  37,  69,  18,   22,
    -13,   4,  16,  13,  28,  19,  21,   -8,
    -23,  -9,  12,  10,  19,  17,  25,  -16,
    -29, -53, -12,  -3,  -1,  18, -14,  -19,
   -105, -21, -58, -33, -17, -28, -19,  -23,
};

const int ClassicalEval::EG_KNIGHT_TABLE[64] = {
    -58, -38, -13, -28, -31, -27, -63,  -99,
    -25,  -8, -25,  -2,  -9, -25, -24,  -52,
    -24, -20,  10,   9,  -1,  -9, -19,  -41,
    -17,   3,  22,  22,  22,  11,   8,  -18,
    -18,  -6,  16,  25,  16,  17,   4,  -18,
    -23,  -3,  -1,  15,  10,  -3, -20,  -22,
    -42, -20, -10,  -5,  -2, -20, -23,  -44,
    -29, -51, -23, -15, -22, -18, -50,  -64,
};

const int ClassicalEval::MG_BISHOP_TABLE[64] = {
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
};

const int ClassicalEval::EG_BISHOP_TABLE[64] = {
    -14, -21, -11,  -8,  -7,  -9, -17, -24,
     -8,  -4,   7, -12,  -3, -13,  -4, -14,
      2,  -8,   0,  -1,  -2,   6,   0,   4,
     -3,   9,  12,   9,  14,  10,   3,   2,
     -6,   3,  13,  19,   7,  10,  -3,  -9,
    -12,  -3,   8,  10,  13,   3,  -7, -15,
    -14, -18,  -7,  -1,   4,  -9, -15, -27,
    -23,  -9, -23,  -5,  -9, -16,  -5, -17,
};

const int ClassicalEval::MG_ROOK_TABLE[64] = {
     32,  42,  32,  51,  63,   9,  31,  43,
     27,  32,  58,  62,  80,  67,  26,  44,
     -5,  19,  26,  36,  17,  45,  61,  16,
    -24, -11,   7,  26,  24,  35,  -8, -20,
    -36, -26, -12,  -1,   9,  -7,   6, -23,
    -45, -25, -16, -17,   3,   0,  -5, -33,
    -44, -16, -20,  -9,  -1,  11,  -6, -71,
    -19, -13,   1,  17,  16,   7, -37, -26,
};

const int ClassicalEval::EG_ROOK_TABLE[64] = {
     13,  10,  18,  15,  12,  12,   8,   5,
     11,  13,  13,  11,  -3,   3,   8,   3,
      7,   7,   7,   5,   4,  -3,  -5,  -3,
      4,   3,  13,   1,   2,   1,  -1,   2,
      3,   5,   8,   4,  -5,  -6,  -8, -11,
     -4,   0,  -5,  -1,  -7, -12,  -8, -16,
     -6,  -6,   0,   2,  -9,  -9, -11,  -3,
     -9,   2,   3,  -1,  -5, -13,   4, -20,
};

const int ClassicalEval::MG_QUEEN_TABLE[64] = {
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -48, -18,
};

const int ClassicalEval::EG_QUEEN_TABLE[64] = {
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  18,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41,
};

const int ClassicalEval::MG_KING_TABLE[64] = {
   -65,  23,  16, -15, -56, -34,   2,  13,
    29,  -1, -20,  -7,  -8,  -4, -38, -29,
    -9,  24,   2, -16, -20,   6,  22, -22,
   -17, -20, -12, -27, -30, -25, -14, -36,
   -49,  -1, -27, -39, -46, -44, -33, -51,
   -14, -14, -22, -46, -44, -30, -15, -27,
     1,   7,  -8, -64, -43, -16,   9,   8,
   -15,  36,  12, -54,   8, -28,  24,  14,
};

const int ClassicalEval::EG_KING_TABLE[64] = {
   -74, -35, -18, -18, -11,  15,   4, -17,
   -12,  17,  14,  17,  17,  38,  23,  11,
    10,  17,  23,  15,  20,  45,  44,  13,
    -8,  22,  24,  27,  26,  33,  26,   3,
   -14,  -4,  11,  17,  13,  20,  10,  -8,
   -17, -16,   5,   0,  -4,  -2,   4, -14,
};

namespace {

struct PawnBitboardTables {
    Bitboard file_bb[8];
    Bitboard adjacent_files_bb[8];
    Bitboard white_passed_mask[64];
    Bitboard black_passed_mask[64];

    PawnBitboardTables() {
        for (int f = 0; f < 8; ++f) {
            file_bb[f] = 0x0101010101010101ULL << f;
            Bitboard adj = 0;
            if (f > 0) adj |= (0x0101010101010101ULL << (f - 1));
            if (f < 7) adj |= (0x0101010101010101ULL << (f + 1));
            adjacent_files_bb[f] = adj;
        }

        for (int sq = 0; sq < 64; ++sq) {
            int f = sq & 7;
            int r = sq >> 3;

            Bitboard w_mask = 0;
            for (int r_ahead = r + 1; r_ahead < 8; ++r_ahead) {
                if (f > 0) w_mask |= (1ULL << (r_ahead * 8 + (f - 1)));
                w_mask |= (1ULL << (r_ahead * 8 + f));
                if (f < 7) w_mask |= (1ULL << (r_ahead * 8 + (f + 1)));
            }
            white_passed_mask[sq] = w_mask;

            Bitboard b_mask = 0;
            for (int r_ahead = r - 1; r_ahead >= 0; --r_ahead) {
                if (f > 0) b_mask |= (1ULL << (r_ahead * 8 + (f - 1)));
                b_mask |= (1ULL << (r_ahead * 8 + f));
                if (f < 7) b_mask |= (1ULL << (r_ahead * 8 + (f + 1)));
            }
            black_passed_mask[sq] = b_mask;
        }
    }
};

const PawnBitboardTables PAWN_TABLES;

// Passed pawn bonus by relative rank (0..7) (Texel-tuned)
constexpr int PASSED_PAWN_MG[8] = {0, 5, 0, 9, 26, 50, 90, 0};
constexpr int PASSED_PAWN_EG[8] = {0, 10, 9, 34, 70, 139, 239, 0};

} // anonymous namespace

int ClassicalEval::evaluate_white(const Position& pos) {
    int mg_white = 0;
    int eg_white = 0;
    int mg_black = 0;
    int eg_black = 0;

    int phase_sum = 0;

    Square w_king = pos.king_square(WHITE);
    Square b_king = pos.king_square(BLACK);
    Bitboard w_king_zone = (1ULL << w_king) | Bitboards::king_attacks(w_king);
    if (w_king_zone & (RANK_1 | RANK_2)) w_king_zone |= (w_king_zone << 8);
    Bitboard b_king_zone = (1ULL << b_king) | Bitboards::king_attacks(b_king);
    if (b_king_zone & (RANK_8 | RANK_7)) b_king_zone |= (b_king_zone >> 8);

    int w_attackers_count = 0;
    int w_attack_units = 0;
    int b_attackers_count = 0;
    int b_attack_units = 0;

    // Piece loop
    for (int pt = 1; pt <= 6; ++pt) {
        PieceType ptype = static_cast<PieceType>(pt);
        const int* mg_table = nullptr;
        const int* eg_table = nullptr;

        switch (ptype) {
            case PAWN:   mg_table = MG_PAWN_TABLE;   eg_table = EG_PAWN_TABLE;   break;
            case KNIGHT: mg_table = MG_KNIGHT_TABLE; eg_table = EG_KNIGHT_TABLE; break;
            case BISHOP: mg_table = MG_BISHOP_TABLE; eg_table = EG_BISHOP_TABLE; break;
            case ROOK:   mg_table = MG_ROOK_TABLE;   eg_table = EG_ROOK_TABLE;   break;
            case QUEEN:  mg_table = MG_QUEEN_TABLE;  eg_table = EG_QUEEN_TABLE;  break;
            case KING:   mg_table = MG_KING_TABLE;   eg_table = EG_KING_TABLE;   break;
            default: break;
        }

        int mg_val = MG_VALUE[pt];
        int eg_val = EG_VALUE[pt];

        // White pieces
        Bitboard w_bb = pos.pieces(ptype, WHITE);
        while (w_bb) {
            Square sq = pop_lsb(w_bb);
            mg_white += mg_val + mg_table[sq];
            eg_white += eg_val + eg_table[sq];

            if (ptype == KNIGHT) {
                phase_sum += 1;
                Bitboard attacks = Bitboards::knight_attacks(sq) & ~pos.pieces(WHITE);
                int mob = popcount(attacks);
                mg_white += (mob - 4) * 3;
                eg_white += (mob - 4) * 3;
                if (attacks & b_king_zone) {
                    w_attackers_count++;
                    w_attack_units += 2;
                }
            }
            else if (ptype == BISHOP) {
                phase_sum += 1;
                Bitboard attacks = Bitboards::bishop_attacks(sq, pos.all_pieces()) & ~pos.pieces(WHITE);
                int mob = popcount(attacks);
                mg_white += (mob - 6) * 8;
                eg_white += (mob - 6) * 4;
                if (attacks & b_king_zone) {
                    w_attackers_count++;
                    w_attack_units += 2;
                }
            }
            else if (ptype == ROOK) {
                phase_sum += 2;
                Bitboard attacks = Bitboards::rook_attacks(sq, pos.all_pieces()) & ~pos.pieces(WHITE);
                int mob = popcount(attacks);
                mg_white += (mob - 7) * 6;
                eg_white += (mob - 7) * 3;
                if (attacks & b_king_zone) {
                    w_attackers_count++;
                    w_attack_units += 3;
                }
            }
            else if (ptype == QUEEN) {
                phase_sum += 4;
                Bitboard attacks = Bitboards::queen_attacks(sq, pos.all_pieces()) & ~pos.pieces(WHITE);
                if (attacks & b_king_zone) {
                    w_attackers_count++;
                    w_attack_units += 5;
                }
            }
        }

        // Black pieces
        Bitboard b_bb = pos.pieces(ptype, BLACK);
        while (b_bb) {
            Square sq = pop_lsb(b_bb);
            Square flipped_sq = sq ^ 56; // Mirror square vertically
            mg_black += mg_val + mg_table[flipped_sq];
            eg_black += eg_val + eg_table[flipped_sq];

            if (ptype == KNIGHT) {
                phase_sum += 1;
                Bitboard attacks = Bitboards::knight_attacks(sq) & ~pos.pieces(BLACK);
                int mob = popcount(attacks);
                mg_black += (mob - 4) * 3;
                eg_black += (mob - 4) * 3;
                if (attacks & w_king_zone) {
                    b_attackers_count++;
                    b_attack_units += 2;
                }
            }
            else if (ptype == BISHOP) {
                phase_sum += 1;
                Bitboard attacks = Bitboards::bishop_attacks(sq, pos.all_pieces()) & ~pos.pieces(BLACK);
                int mob = popcount(attacks);
                mg_black += (mob - 6) * 8;
                eg_black += (mob - 6) * 4;
                if (attacks & w_king_zone) {
                    b_attackers_count++;
                    b_attack_units += 2;
                }
            }
            else if (ptype == ROOK) {
                phase_sum += 2;
                Bitboard attacks = Bitboards::rook_attacks(sq, pos.all_pieces()) & ~pos.pieces(BLACK);
                int mob = popcount(attacks);
                mg_black += (mob - 7) * 6;
                eg_black += (mob - 7) * 3;
                if (attacks & w_king_zone) {
                    b_attackers_count++;
                    b_attack_units += 3;
                }
            }
            else if (ptype == QUEEN) {
                phase_sum += 4;
                Bitboard attacks = Bitboards::queen_attacks(sq, pos.all_pieces()) & ~pos.pieces(BLACK);
                if (attacks & w_king_zone) {
                    b_attackers_count++;
                    b_attack_units += 5;
                }
            }
        }
    }

    // Bishop pair bonus (Texel-tuned)
    if (popcount(pos.pieces(BISHOP, WHITE)) >= 2) {
        mg_white += 21;
        eg_white += 39;
    }
    if (popcount(pos.pieces(BISHOP, BLACK)) >= 2) {
        mg_black += 21;
        eg_black += 39;
    }

    // Rook on open file bonus (Texel-tuned)
    Bitboard w_pawns = pos.pieces(PAWN, WHITE);
    Bitboard b_pawns = pos.pieces(PAWN, BLACK);
    Bitboard all_pawns = w_pawns | b_pawns;

    Bitboard w_rooks = pos.pieces(ROOK, WHITE);
    while (w_rooks) {
        Square sq = pop_lsb(w_rooks);
        int file = sq & 7;
        Bitboard file_bb = 0x0101010101010101ULL << file;
        if (!(file_bb & all_pawns)) {
            mg_white += 16; // Fully open file
            eg_white += 10;
        } else if (!(file_bb & w_pawns)) {
            mg_white += 8; // Semi-open file
            eg_white += 5;
        }
    }

    Bitboard b_rooks = pos.pieces(ROOK, BLACK);
    while (b_rooks) {
        Square sq = pop_lsb(b_rooks);
        int file = sq & 7;
        Bitboard file_bb = 0x0101010101010101ULL << file;
        if (!(file_bb & all_pawns)) {
            mg_black += 16;
            eg_black += 10;
        } else if (!(file_bb & b_pawns)) {
            mg_black += 8;
            eg_black += 5;
        }
    }

    // ----------------------------------------------------
    // Pawn Structure Evaluation (Passed, Isolated, Doubled)
    // ----------------------------------------------------
    // White Pawns
    Bitboard wp_loop = w_pawns;
    while (wp_loop) {
        Square sq = pop_lsb(wp_loop);
        int f = sq & 7;
        int r = sq >> 3;

        // Passed pawn bonus
        if (!(PAWN_TABLES.white_passed_mask[sq] & b_pawns)) {
            mg_white += PASSED_PAWN_MG[r];
            eg_white += PASSED_PAWN_EG[r];
        }

        // Isolated pawn penalty (Texel-tuned)
        if (!(PAWN_TABLES.adjacent_files_bb[f] & w_pawns)) {
            mg_white -= 8;
            eg_white -= 35;
        }
    }

    // White Doubled Pawns (Texel-tuned)
    for (int f = 0; f < 8; ++f) {
        int count = popcount(w_pawns & PAWN_TABLES.file_bb[f]);
        if (count > 1) {
            mg_white -= (count - 1) * 22;
            eg_white -= (count - 1) * 18;
        }
    }

    // Black Pawns
    Bitboard bp_loop = b_pawns;
    while (bp_loop) {
        Square sq = pop_lsb(bp_loop);
        int f = sq & 7;
        int r = sq >> 3;
        int flipped_r = 7 - r;

        // Passed pawn bonus
        if (!(PAWN_TABLES.black_passed_mask[sq] & w_pawns)) {
            mg_black += PASSED_PAWN_MG[flipped_r];
            eg_black += PASSED_PAWN_EG[flipped_r];
        }

        // Isolated pawn penalty (Texel-tuned)
        if (!(PAWN_TABLES.adjacent_files_bb[f] & b_pawns)) {
            mg_black -= 8;
            eg_black -= 35;
        }
    }

    // Black Doubled Pawns (Texel-tuned)
    for (int f = 0; f < 8; ++f) {
        int count = popcount(b_pawns & PAWN_TABLES.file_bb[f]);
        if (count > 1) {
            mg_black -= (count - 1) * 22;
            eg_black -= (count - 1) * 18;
        }
    }

    // King Safety:
    // 1. King Danger from Enemy Attackers on King Zone
    if (w_attackers_count >= 2) {
        int danger = std::min(180, (w_attack_units * w_attack_units * 3) / 2);
        mg_white += danger; // White is attacking Black's king
    }
    if (b_attackers_count >= 2) {
        int danger = std::min(180, (b_attack_units * b_attack_units * 3) / 2);
        mg_black += danger; // Black is attacking White's king
    }

    // 2. Castled King Pawn Shields (Middlegame)
    if (phase_sum > 10) {
        // White King Shield
        if (w_king == 6 || w_king == 7) { // Kingside (g1, h1)
            // f-file
            if (!(w_pawns & ((1ULL << 13) | (1ULL << 21)))) mg_white -= 15;
            // g-file (critical!)
            if (!(w_pawns & ((1ULL << 14) | (1ULL << 22)))) mg_white -= 25;
            else if (w_pawns & (1ULL << 22)) mg_white -= 10; // pushed to g3
            // h-file
            if (!(w_pawns & ((1ULL << 15) | (1ULL << 23)))) mg_white -= 10;
        } else if (w_king == 2 || w_king == 1) { // Queenside (c1, b1)
            // b-file (critical!)
            if (!(w_pawns & ((1ULL << 9) | (1ULL << 17)))) mg_white -= 25;
            // c-file
            if (!(w_pawns & ((1ULL << 10) | (1ULL << 18)))) mg_white -= 15;
            // a-file
            if (!(w_pawns & ((1ULL << 8) | (1ULL << 16)))) mg_white -= 10;
        } else if (w_king == 4 && phase_sum > 14) { // King stuck in center on e1
            if (!(w_pawns & PAWN_TABLES.file_bb[4])) mg_white -= 25; // open e-file
            if (!(w_pawns & PAWN_TABLES.file_bb[3])) mg_white -= 15; // open d-file
        }

        // Black King Shield
        if (b_king == 62 || b_king == 63) { // Kingside (g8, h8)
            // f-file
            if (!(b_pawns & ((1ULL << 53) | (1ULL << 45)))) mg_black -= 15;
            // g-file (critical!)
            if (!(b_pawns & ((1ULL << 54) | (1ULL << 46)))) mg_black -= 25;
            else if (b_pawns & (1ULL << 46)) mg_black -= 10; // pushed to g6
            // h-file
            if (!(b_pawns & ((1ULL << 55) | (1ULL << 47)))) mg_black -= 10;
        } else if (b_king == 58 || b_king == 57) { // Queenside (c8, b8)
            // b-file (critical!)
            if (!(b_pawns & ((1ULL << 49) | (1ULL << 41)))) mg_black -= 25;
            // c-file
            if (!(b_pawns & ((1ULL << 50) | (1ULL << 42)))) mg_black -= 15;
            // a-file
            if (!(b_pawns & ((1ULL << 48) | (1ULL << 40)))) mg_black -= 10;
        } else if (b_king == 60 && phase_sum > 14) { // King stuck in center on e8
            if (!(b_pawns & PAWN_TABLES.file_bb[4])) mg_black -= 25; // open e-file
            if (!(b_pawns & PAWN_TABLES.file_bb[3])) mg_black -= 15; // open d-file
        }
    }

    // Tapered phase interpolation
    // Max phase is 24 (4 knights + 4 bishops + 4 rooks*2 + 2 queens*4)
    int phase = std::min(24, phase_sum);
    int mg_score = mg_white - mg_black;
    int eg_score = eg_white - eg_black;

    int eval = (mg_score * phase + eg_score * (24 - phase)) / 24;
    return eval;
}

int ClassicalEval::evaluate(const Position& pos) {
    if (pos.is_draw()) return 0;
    int eval_white = evaluate_white(pos);
    return (pos.turn() == WHITE) ? eval_white : -eval_white;
}

void ClassicalEval::extract_features(const Position& pos, float* out) {
    std::fill(out, out + 24, 0.0f);

    int phase_sum = 0;
    int pst_mg_white = 0, pst_eg_white = 0;
    int pst_mg_black = 0, pst_eg_black = 0;

    Square w_king = pos.king_square(WHITE);
    Square b_king = pos.king_square(BLACK);
    Bitboard w_king_zone = (1ULL << w_king) | Bitboards::king_attacks(w_king);
    if (w_king_zone & (RANK_1 | RANK_2)) w_king_zone |= (w_king_zone << 8);
    Bitboard b_king_zone = (1ULL << b_king) | Bitboards::king_attacks(b_king);
    if (b_king_zone & (RANK_8 | RANK_7)) b_king_zone |= (b_king_zone >> 8);

    int w_attackers_count = 0;
    int w_attack_units = 0;
    int b_attackers_count = 0;
    int b_attack_units = 0;

    int n_mob_w = 0, n_mob_b = 0;
    int b_mob_w = 0, b_mob_b = 0;
    int r_mob_w = 0, r_mob_b = 0;

    for (int pt = 1; pt <= 6; ++pt) {
        PieceType ptype = static_cast<PieceType>(pt);
        const int* mg_table = nullptr;
        const int* eg_table = nullptr;

        switch (ptype) {
            case PAWN:   mg_table = MG_PAWN_TABLE;   eg_table = EG_PAWN_TABLE;   break;
            case KNIGHT: mg_table = MG_KNIGHT_TABLE; eg_table = EG_KNIGHT_TABLE; break;
            case BISHOP: mg_table = MG_BISHOP_TABLE; eg_table = EG_BISHOP_TABLE; break;
            case ROOK:   mg_table = MG_ROOK_TABLE;   eg_table = EG_ROOK_TABLE;   break;
            case QUEEN:  mg_table = MG_QUEEN_TABLE;  eg_table = EG_QUEEN_TABLE;  break;
            case KING:   mg_table = MG_KING_TABLE;   eg_table = EG_KING_TABLE;   break;
            default: break;
        }

        // White pieces
        Bitboard w_bb = pos.pieces(ptype, WHITE);
        while (w_bb) {
            Square sq = pop_lsb(w_bb);
            pst_mg_white += mg_table[sq];
            pst_eg_white += eg_table[sq];

            if (ptype == KNIGHT) {
                phase_sum += 1;
                Bitboard attacks = Bitboards::knight_attacks(sq) & ~pos.pieces(WHITE);
                n_mob_w += popcount(attacks) - 4;
                if (attacks & b_king_zone) {
                    w_attackers_count++;
                    w_attack_units += 2;
                }
            } else if (ptype == BISHOP) {
                phase_sum += 1;
                Bitboard attacks = Bitboards::bishop_attacks(sq, pos.all_pieces()) & ~pos.pieces(WHITE);
                b_mob_w += popcount(attacks) - 6;
                if (attacks & b_king_zone) {
                    w_attackers_count++;
                    w_attack_units += 2;
                }
            } else if (ptype == ROOK) {
                phase_sum += 2;
                Bitboard attacks = Bitboards::rook_attacks(sq, pos.all_pieces()) & ~pos.pieces(WHITE);
                r_mob_w += popcount(attacks) - 7;
                if (attacks & b_king_zone) {
                    w_attackers_count++;
                    w_attack_units += 3;
                }
            } else if (ptype == QUEEN) {
                phase_sum += 4;
                Bitboard attacks = Bitboards::queen_attacks(sq, pos.all_pieces()) & ~pos.pieces(WHITE);
                if (attacks & b_king_zone) {
                    w_attackers_count++;
                    w_attack_units += 5;
                }
            }
        }

        // Black pieces
        Bitboard b_bb = pos.pieces(ptype, BLACK);
        while (b_bb) {
            Square sq = pop_lsb(b_bb);
            Square flipped_sq = sq ^ 56;
            pst_mg_black += mg_table[flipped_sq];
            pst_eg_black += eg_table[flipped_sq];

            if (ptype == KNIGHT) {
                phase_sum += 1;
                Bitboard attacks = Bitboards::knight_attacks(sq) & ~pos.pieces(BLACK);
                n_mob_b += popcount(attacks) - 4;
                if (attacks & w_king_zone) {
                    b_attackers_count++;
                    b_attack_units += 2;
                }
            } else if (ptype == BISHOP) {
                phase_sum += 1;
                Bitboard attacks = Bitboards::bishop_attacks(sq, pos.all_pieces()) & ~pos.pieces(BLACK);
                b_mob_b += popcount(attacks) - 6;
                if (attacks & w_king_zone) {
                    b_attackers_count++;
                    b_attack_units += 2;
                }
            } else if (ptype == ROOK) {
                phase_sum += 2;
                Bitboard attacks = Bitboards::rook_attacks(sq, pos.all_pieces()) & ~pos.pieces(BLACK);
                r_mob_b += popcount(attacks) - 7;
                if (attacks & w_king_zone) {
                    b_attackers_count++;
                    b_attack_units += 3;
                }
            } else if (ptype == QUEEN) {
                phase_sum += 4;
                Bitboard attacks = Bitboards::queen_attacks(sq, pos.all_pieces()) & ~pos.pieces(BLACK);
                if (attacks & w_king_zone) {
                    b_attackers_count++;
                    b_attack_units += 5;
                }
            }
        }
    }

    int phase = std::min(24, phase_sum);
    out[0] = static_cast<float>(phase) / 24.0f;       // mg weight
    out[1] = static_cast<float>(24 - phase) / 24.0f;  // eg weight
    out[2] = static_cast<float>(pst_mg_white - pst_mg_black);
    out[3] = static_cast<float>(pst_eg_white - pst_eg_black);

    // Piece count diffs (White - Black)
    out[4] = static_cast<float>(popcount(pos.pieces(PAWN, WHITE)) - popcount(pos.pieces(PAWN, BLACK)));
    out[5] = static_cast<float>(popcount(pos.pieces(KNIGHT, WHITE)) - popcount(pos.pieces(KNIGHT, BLACK)));
    out[6] = static_cast<float>(popcount(pos.pieces(BISHOP, WHITE)) - popcount(pos.pieces(BISHOP, BLACK)));
    out[7] = static_cast<float>(popcount(pos.pieces(ROOK, WHITE)) - popcount(pos.pieces(ROOK, BLACK)));
    out[8] = static_cast<float>(popcount(pos.pieces(QUEEN, WHITE)) - popcount(pos.pieces(QUEEN, BLACK)));

    // Bishop pair diff
    int w_b_pair = popcount(pos.pieces(BISHOP, WHITE)) >= 2 ? 1 : 0;
    int b_b_pair = popcount(pos.pieces(BISHOP, BLACK)) >= 2 ? 1 : 0;
    out[9] = static_cast<float>(w_b_pair - b_b_pair);

    // Rook on open/semi-open files
    Bitboard w_pawns = pos.pieces(PAWN, WHITE);
    Bitboard b_pawns = pos.pieces(PAWN, BLACK);
    Bitboard all_pawns = w_pawns | b_pawns;

    int r_open_w = 0, r_semi_w = 0;
    Bitboard w_rooks = pos.pieces(ROOK, WHITE);
    while (w_rooks) {
        Square sq = pop_lsb(w_rooks);
        int file = sq & 7;
        Bitboard file_bb = 0x0101010101010101ULL << file;
        if (!(file_bb & all_pawns)) r_open_w++;
        else if (!(file_bb & w_pawns)) r_semi_w++;
    }

    int r_open_b = 0, r_semi_b = 0;
    Bitboard b_rooks = pos.pieces(ROOK, BLACK);
    while (b_rooks) {
        Square sq = pop_lsb(b_rooks);
        int file = sq & 7;
        Bitboard file_bb = 0x0101010101010101ULL << file;
        if (!(file_bb & all_pawns)) r_open_b++;
        else if (!(file_bb & b_pawns)) r_semi_b++;
    }
    out[10] = static_cast<float>(r_open_w - r_open_b);
    out[11] = static_cast<float>(r_semi_w - r_semi_b);

    // Passed pawns by rank
    int pass_w[8] = {0}, pass_b[8] = {0};
    Bitboard wp_loop = w_pawns;
    int iso_w = 0, dbl_w = 0;
    while (wp_loop) {
        Square sq = pop_lsb(wp_loop);
        int f = sq & 7;
        int r = sq >> 3;
        if (!(PAWN_TABLES.white_passed_mask[sq] & b_pawns)) pass_w[r]++;
        if (!(PAWN_TABLES.adjacent_files_bb[f] & w_pawns)) iso_w++;
    }
    for (int f = 0; f < 8; ++f) {
        int count = popcount(w_pawns & PAWN_TABLES.file_bb[f]);
        if (count > 1) dbl_w += (count - 1);
    }

    Bitboard bp_loop = b_pawns;
    int iso_b = 0, dbl_b = 0;
    while (bp_loop) {
        Square sq = pop_lsb(bp_loop);
        int f = sq & 7;
        int r = sq >> 3;
        int flipped_r = 7 - r;
        if (!(PAWN_TABLES.black_passed_mask[sq] & w_pawns)) pass_b[flipped_r]++;
        if (!(PAWN_TABLES.adjacent_files_bb[f] & b_pawns)) iso_b++;
    }
    for (int f = 0; f < 8; ++f) {
        int count = popcount(b_pawns & PAWN_TABLES.file_bb[f]);
        if (count > 1) dbl_b += (count - 1);
    }

    out[12] = static_cast<float>(pass_w[2] - pass_b[2]);
    out[13] = static_cast<float>(pass_w[3] - pass_b[3]);
    out[14] = static_cast<float>(pass_w[4] - pass_b[4]);
    out[15] = static_cast<float>(pass_w[5] - pass_b[5]);
    out[16] = static_cast<float>(pass_w[6] - pass_b[6]);

    out[17] = static_cast<float>(iso_w - iso_b);
    out[18] = static_cast<float>(dbl_w - dbl_b);

    // Mobility diffs
    out[19] = static_cast<float>(n_mob_w - n_mob_b);
    out[20] = static_cast<float>(b_mob_w - b_mob_b);
    out[21] = static_cast<float>(r_mob_w - r_mob_b);

    // King danger (White attacking Black - Black attacking White)
    float w_danger = (w_attackers_count >= 2) ? std::min(180.0f, static_cast<float>((w_attack_units * w_attack_units * 3) / 2)) : 0.0f;
    float b_danger = (b_attackers_count >= 2) ? std::min(180.0f, static_cast<float>((b_attack_units * b_attack_units * 3) / 2)) : 0.0f;
    out[22] = w_danger - b_danger;

    // Pawn shields
    int w_shield_pen = 0;
    int b_shield_pen = 0;
    if (phase_sum > 10) {
        if (w_king == 6 || w_king == 7) {
            if (!(w_pawns & ((1ULL << 13) | (1ULL << 21)))) w_shield_pen += 15;
            if (!(w_pawns & ((1ULL << 14) | (1ULL << 22)))) w_shield_pen += 25;
            else if (w_pawns & (1ULL << 22)) w_shield_pen += 10;
            if (!(w_pawns & ((1ULL << 15) | (1ULL << 23)))) w_shield_pen += 10;
        } else if (w_king == 2 || w_king == 1) {
            if (!(w_pawns & ((1ULL << 9) | (1ULL << 17)))) w_shield_pen += 25;
            if (!(w_pawns & ((1ULL << 10) | (1ULL << 18)))) w_shield_pen += 15;
            if (!(w_pawns & ((1ULL << 8) | (1ULL << 16)))) w_shield_pen += 10;
        } else if (w_king == 4 && phase_sum > 14) {
            if (!(w_pawns & PAWN_TABLES.file_bb[4])) w_shield_pen += 25;
            if (!(w_pawns & PAWN_TABLES.file_bb[3])) w_shield_pen += 15;
        }

        if (b_king == 62 || b_king == 63) {
            if (!(b_pawns & ((1ULL << 53) | (1ULL << 45)))) b_shield_pen += 15;
            if (!(b_pawns & ((1ULL << 54) | (1ULL << 46)))) b_shield_pen += 25;
            else if (b_pawns & (1ULL << 46)) b_shield_pen += 10;
            if (!(b_pawns & ((1ULL << 55) | (1ULL << 47)))) b_shield_pen += 10;
        } else if (b_king == 58 || b_king == 57) {
            if (!(b_pawns & ((1ULL << 49) | (1ULL << 41)))) b_shield_pen += 25;
            if (!(b_pawns & ((1ULL << 50) | (1ULL << 42)))) b_shield_pen += 15;
            if (!(b_pawns & ((1ULL << 48) | (1ULL << 40)))) b_shield_pen += 10;
        } else if (b_king == 60 && phase_sum > 14) {
            if (!(b_pawns & PAWN_TABLES.file_bb[4])) b_shield_pen += 25;
            if (!(b_pawns & PAWN_TABLES.file_bb[3])) b_shield_pen += 15;
        }
    }
    out[23] = static_cast<float>(-w_shield_pen + b_shield_pen); // White benefit
}

} // namespace mahix
