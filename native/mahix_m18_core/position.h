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
    uint16_t halfmove_clock = 0;
    uint16_t plies_from_null = 0;
    uint64_t zobrist_hash = 0;
    uint64_t pawn_key = 0;
    uint64_t nonpawn_key[2] = {0ULL, 0ULL};
    uint64_t minor_key = 0;
    uint64_t major_key = 0;
};

class Position {
public:
    Position();
    explicit Position(const std::string& fen);

    void set_startpos();
    bool set_fen(const std::string& fen);
    bool set_position_with_moves(const std::string& initial_fen, const std::string& moves_uci);
    Move parse_uci(const std::string& uci);
    std::string fen() const;

    Color turn() const { return m_turn; }
    uint64_t hash() const { return m_hash; }
    uint64_t pawn_key() const { return m_pawn_key; }
    uint64_t nonpawn_key(Color c) const { return m_nonpawn_key[c]; }
    uint64_t minor_key() const { return m_minor_key; }
    uint64_t major_key() const { return m_major_key; }
    Square ep_square() const { return m_ep_square; }
    uint8_t castling_rights() const { return m_castling_rights; }
    uint16_t halfmove_clock() const { return m_halfmove_clock; }
    uint16_t fullmove_number() const { return m_fullmove_number; }
    uint16_t plies_from_null() const { return m_plies_from_null; }

    Piece piece_at(Square sq) const { return m_board[sq]; }
    Bitboard pieces(PieceType pt, Color c) const { return m_piece_bb[pt] & m_color_bb[c]; }
    Bitboard pieces(Color c) const { return m_color_bb[c]; }
    Bitboard all_pieces() const { return m_color_bb[WHITE] | m_color_bb[BLACK]; }
    Square king_square(Color c) const { return lsb(pieces(KING, c)); }

    bool is_attacked_occ(Square sq, Color by_color, Bitboard occ) const;
    bool is_attacked(Square sq, Color by_color) const;
    bool is_check() const { return is_attacked(king_square(m_turn), ~m_turn); }
    bool is_check(Color c) const { return is_attacked(king_square(c), ~c); }

    void generate_legal_moves(std::vector<Move>& out_moves, bool captures_only = false);
    int generate_legal_moves_buf(Move* out_buf, bool captures_only = false) const;
    int generate_quiet_moves_buf(Move* out_buf) const;
    int generate_quiet_checks_buf(Move* out_buf, bool known_not_in_check = false) const;
    bool is_pseudo_legal(Move m) const;
    bool is_legal_pseudo(Move m) const;
    bool is_legal(Move m) const;

    void make_move(Move m, UndoInfo& undo);
    void unmake_move(Move m, const UndoInfo& undo);

    void make_null_move(UndoInfo& undo);
    void unmake_null_move(const UndoInfo& undo);

    bool is_repetition(int count = 2) const;
    bool is_repetition_draw(int ply) const;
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
    uint64_t put_piece_zk(Piece p, Square sq);
    uint64_t remove_piece_zk(Piece p, Square sq);
    void put_piece_nohash(Piece p, Square sq);
    void remove_piece_nohash(Square sq);
    uint64_t compute_hash() const;

    std::array<Piece, 64> m_board;
    std::array<Bitboard, 7> m_piece_bb; // Index 0 unused, 1..6 for PAWN..KING
    std::array<Bitboard, 2> m_color_bb; // 0 for WHITE, 1 for BLACK

    Color m_turn = WHITE;
    uint8_t m_castling_rights = NO_CASTLING;
    Square m_ep_square = -1;
    uint16_t m_halfmove_clock = 0;
    uint16_t m_fullmove_number = 1;
    uint16_t m_plies_from_null = 0;
    uint64_t m_hash = 0;
    uint64_t m_pawn_key = 0;
    std::array<uint64_t, 2> m_nonpawn_key = {0ULL, 0ULL};
    uint64_t m_minor_key = 0;
    uint64_t m_major_key = 0;

    static constexpr int MAX_HISTORY = 1024;
    std::array<uint64_t, MAX_HISTORY> m_history;
    int m_history_ply = 0;
};

} // namespace mahix
