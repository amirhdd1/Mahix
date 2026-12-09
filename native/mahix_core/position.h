// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "types.h"
#include "bitboard.h"
#include "zobrist.h"
#include <string>
#include <vector>
#include <array>

namespace mahix {

struct UndoInfo {
    Piece captured_piece = NO_PIECE;
    uint8_t castling_rights = NO_CASTLING;
    Square ep_square = -1;
    uint8_t halfmove_clock = 0;
    uint64_t zobrist_hash = 0;
};

class Position {
public:
    Position();
    explicit Position(const std::string& fen);

    void set_startpos();
    bool set_fen(const std::string& fen);
    std::string fen() const;

    Color turn() const { return m_turn; }
    uint64_t hash() const { return m_hash; }
    Square ep_square() const { return m_ep_square; }
    uint8_t castling_rights() const { return m_castling_rights; }
    uint8_t halfmove_clock() const { return m_halfmove_clock; }
    uint16_t fullmove_number() const { return m_fullmove_number; }

    Piece piece_at(Square sq) const { return m_board[sq]; }
    Bitboard pieces(PieceType pt, Color c) const { return m_piece_bb[pt] & m_color_bb[c]; }
    Bitboard pieces(Color c) const { return m_color_bb[c]; }
    Bitboard all_pieces() const { return m_color_bb[WHITE] | m_color_bb[BLACK]; }
    Square king_square(Color c) const { return lsb(pieces(KING, c)); }

    bool is_attacked(Square sq, Color by_color) const;
    bool is_check() const { return is_attacked(king_square(m_turn), ~m_turn); }
    bool is_check(Color c) const { return is_attacked(king_square(c), ~c); }

    void generate_legal_moves(std::vector<Move>& out_moves, bool captures_only = false);
    bool is_legal(Move m);

    void make_move(Move m, UndoInfo& undo);
    void unmake_move(Move m, const UndoInfo& undo);

    void make_null_move(UndoInfo& undo);
    void unmake_null_move(const UndoInfo& undo);

    bool is_repetition(int count = 2) const;
    bool is_insufficient_material() const;
    bool is_draw() const;
    bool has_non_pawn_material(Color c) const;

    int material_balance() const;
    float phase() const;

    // Feature encoding into buffer (773 floats)
    void encode_features(float* buffer) const;

private:
    void generate_pseudo_legal_moves(std::vector<Move>& out_moves, bool captures_only) const;
    void put_piece(Piece p, Square sq);
    void remove_piece(Square sq);
    uint64_t compute_hash() const;

    std::array<Piece, 64> m_board;
    std::array<Bitboard, 7> m_piece_bb; // Index 0 unused, 1..6 for PAWN..KING
    std::array<Bitboard, 2> m_color_bb; // 0 for WHITE, 1 for BLACK

    Color m_turn = WHITE;
    uint8_t m_castling_rights = NO_CASTLING;
    Square m_ep_square = -1;
    uint8_t m_halfmove_clock = 0;
    uint16_t m_fullmove_number = 1;
    uint64_t m_hash = 0;

    std::vector<uint64_t> m_history;
};

} // namespace mahix
