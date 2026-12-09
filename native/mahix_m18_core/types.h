// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <iostream>

namespace mahix {

using Bitboard = uint64_t;
using Square = int8_t;

enum Color : uint8_t {
    WHITE = 0,
    BLACK = 1,
    COLOR_NB = 2
};

enum SearchPolicy : uint8_t {
    POLICY_FIXED_T1 = 0,
    POLICY_EGS = 1,
    POLICY_TACTICAL_ADAPTIVE = 2,
    POLICY_HYBRID = 3,
    POLICY_HCE = 4
};

inline Color operator~(Color c) {
    return static_cast<Color>(c ^ 1);
}

enum PieceType : uint8_t {
    NO_PIECE_TYPE = 0,
    PAWN = 1,
    KNIGHT = 2,
    BISHOP = 3,
    ROOK = 4,
    QUEEN = 5,
    KING = 6,
    PIECE_TYPE_NB = 7
};

enum Piece : uint8_t {
    NO_PIECE = 0,
    W_PAWN = 1, W_KNIGHT = 2, W_BISHOP = 3, W_ROOK = 4, W_QUEEN = 5, W_KING = 6,
    B_PAWN = 7, B_KNIGHT = 8, B_BISHOP = 9, B_ROOK = 10, B_QUEEN = 11, B_KING = 12
};

inline Piece make_piece(PieceType pt, Color c) {
    if (pt == NO_PIECE_TYPE) return NO_PIECE;
    return static_cast<Piece>((c == WHITE) ? pt : (pt + 6));
}

inline PieceType piece_type(Piece p) {
    if (p == NO_PIECE) return NO_PIECE_TYPE;
    return static_cast<PieceType>((p > 6) ? (p - 6) : p);
}

inline Color piece_color(Piece p) {
    return (p > 6) ? BLACK : WHITE;
}

// 773-dimension feature vector encoder offset for piece type and color
// White: 0..5 -> offsets 0, 64, 128, 192, 256, 320
// Black: 6..11 -> offsets 384, 448, 512, 576, 640, 704
inline int piece_feature_offset(PieceType pt, Color c) {
    int idx = (pt - 1) + (c == WHITE ? 0 : 6);
    return idx * 64;
}

enum CastlingRights : uint8_t {
    NO_CASTLING = 0,
    WHITE_OO = 1 << 0,
    WHITE_OOO = 1 << 1,
    BLACK_OO = 1 << 2,
    BLACK_OOO = 1 << 3,
    ALL_CASTLING = 15
};

enum MoveType : uint8_t {
    NORMAL = 0,
    PROMOTION = 1,
    EN_PASSANT = 2,
    CASTLING = 3
};

struct Move {
    uint32_t data = 0;

    Move() = default;
    constexpr Move(Square from, Square to, MoveType type = NORMAL, PieceType promo = NO_PIECE_TYPE) {
        data = (static_cast<uint32_t>(from) & 0x3F) |
               ((static_cast<uint32_t>(to) & 0x3F) << 6) |
               ((static_cast<uint32_t>(type) & 0x3) << 12) |
               ((static_cast<uint32_t>(type == PROMOTION && promo >= KNIGHT ? (promo - KNIGHT) : 0) & 0x3) << 14);
    }

    Square from() const { return static_cast<Square>(data & 0x3F); }
    Square to() const { return static_cast<Square>((data >> 6) & 0x3F); }
    MoveType type() const { return static_cast<MoveType>((data >> 12) & 0x3); }
    PieceType promotion() const {
        if (type() != PROMOTION) return NO_PIECE_TYPE;
        return static_cast<PieceType>(((data >> 14) & 0x3) + KNIGHT);
    }

    bool is_null() const { return data == 0; }
    bool operator==(const Move& other) const { return data == other.data; }
    bool operator!=(const Move& other) const { return data != other.data; }

    std::string uci() const {
        if (is_null()) return "0000";
        static const char* sq_names[] = {
            "a1","b1","c1","d1","e1","f1","g1","h1",
            "a2","b2","c2","d2","e2","f2","g2","h2",
            "a3","b3","c3","d3","e3","f3","g3","h3",
            "a4","b4","c4","d4","e4","f4","g4","h4",
            "a5","b5","c5","d5","e5","f5","g5","h5",
            "a6","b6","c6","d6","e6","f6","g6","h6",
            "a7","b7","c7","d7","e7","f7","g7","h7",
            "a8","b8","c8","d8","e8","f8","g8","h8"
        };
        std::string s = std::string(sq_names[from()]) + std::string(sq_names[to()]);
        if (type() == PROMOTION) {
            switch (promotion()) {
                case QUEEN: s += 'q'; break;
                case ROOK: s += 'r'; break;
                case BISHOP: s += 'b'; break;
                case KNIGHT: s += 'n'; break;
                default: break;
            }
        }
        return s;
    }
};

constexpr int INF = 32000;
constexpr int VALUE_NONE = 32001;
constexpr int MATE_SCORE = 30000;
constexpr int MAX_PLY = 128;
constexpr int MATE_IN_MAX_PLY = MATE_SCORE - 200;
constexpr int TB_WIN_SCORE = 20000;
constexpr int TB_WIN_IN_MAX_PLY = TB_WIN_SCORE - MAX_PLY;

} // namespace mahix
