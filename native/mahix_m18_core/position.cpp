// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#include "position.h"
#include <sstream>
#include <cctype>
#include <algorithm>

namespace mahix {

Position::Position() {
    Bitboards::init();
    Zobrist::init();
    set_startpos();
}

Position::Position(const std::string& fen) {
    Bitboards::init();
    Zobrist::init();
    set_fen(fen);
}

static constexpr uint64_t MINOR_KEY_MASK[7] = {0ULL, 0ULL, ~0ULL, ~0ULL, 0ULL, 0ULL, ~0ULL};
static constexpr uint64_t MAJOR_KEY_MASK[7] = {0ULL, 0ULL, 0ULL, 0ULL, ~0ULL, ~0ULL, ~0ULL};

void Position::put_piece(Piece p, Square sq) {
    m_board[sq] = p;
    PieceType pt = piece_type(p);
    Color c = piece_color(p);
    m_piece_bb[pt] |= square_bb(sq);
    m_color_bb[c] |= square_bb(sq);
    uint64_t zk = Zobrist::piece(p, sq);
    if (pt == PAWN) m_pawn_key ^= zk;
    else {
        m_nonpawn_key[c] ^= zk;
        m_minor_key ^= zk & MINOR_KEY_MASK[pt];
        m_major_key ^= zk & MAJOR_KEY_MASK[pt];
    }
}

void Position::remove_piece(Square sq) {
    Piece p = m_board[sq];
    if (p != NO_PIECE) {
        PieceType pt = piece_type(p);
        Color c = piece_color(p);
        m_piece_bb[pt] &= ~square_bb(sq);
        m_color_bb[c] &= ~square_bb(sq);
        m_board[sq] = NO_PIECE;
        uint64_t zk = Zobrist::piece(p, sq);
        if (pt == PAWN) m_pawn_key ^= zk;
        else {
            m_nonpawn_key[c] ^= zk;
            m_minor_key ^= zk & MINOR_KEY_MASK[pt];
            m_major_key ^= zk & MAJOR_KEY_MASK[pt];
        }
    }
}

inline uint64_t Position::put_piece_zk(Piece p, Square sq) {
    m_board[sq] = p;
    PieceType pt = piece_type(p);
    Color c = piece_color(p);
    Bitboard bb = square_bb(sq);
    m_piece_bb[pt] |= bb;
    m_color_bb[c] |= bb;
    uint64_t zk = Zobrist::piece(p, sq);
    if (pt == PAWN) m_pawn_key ^= zk;
    else {
        m_nonpawn_key[c] ^= zk;
        m_minor_key ^= zk & MINOR_KEY_MASK[pt];
        m_major_key ^= zk & MAJOR_KEY_MASK[pt];
    }
    return zk;
}

inline uint64_t Position::remove_piece_zk(Piece p, Square sq) {
    PieceType pt = piece_type(p);
    Color c = piece_color(p);
    Bitboard mask = ~square_bb(sq);
    m_piece_bb[pt] &= mask;
    m_color_bb[c] &= mask;
    m_board[sq] = NO_PIECE;
    uint64_t zk = Zobrist::piece(p, sq);
    if (pt == PAWN) m_pawn_key ^= zk;
    else {
        m_nonpawn_key[c] ^= zk;
        m_minor_key ^= zk & MINOR_KEY_MASK[pt];
        m_major_key ^= zk & MAJOR_KEY_MASK[pt];
    }
    return zk;
}

inline void Position::put_piece_nohash(Piece p, Square sq) {
    m_board[sq] = p;
    PieceType pt = piece_type(p);
    Color c = piece_color(p);
    Bitboard bb = square_bb(sq);
    m_piece_bb[pt] |= bb;
    m_color_bb[c] |= bb;
}

inline void Position::remove_piece_nohash(Square sq) {
    Piece p = m_board[sq];
    if (p != NO_PIECE) {
        PieceType pt = piece_type(p);
        Color c = piece_color(p);
        Bitboard mask = ~square_bb(sq);
        m_piece_bb[pt] &= mask;
        m_color_bb[c] &= mask;
        m_board[sq] = NO_PIECE;
    }
}

void Position::set_startpos() {
    set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
}

bool Position::set_fen(const std::string& fen) {
    static const std::string kStartFen =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    m_board.fill(NO_PIECE);
    m_piece_bb.fill(0ULL);
    m_color_bb.fill(0ULL);
    m_castling_rights = NO_CASTLING;
    m_ep_square = -1;
    m_halfmove_clock = 0;
    m_fullmove_number = 1;
    m_plies_from_null = 0;
    m_pawn_key = 0ULL;
    m_nonpawn_key = {0ULL, 0ULL};
    m_minor_key = 0ULL;
    m_major_key = 0ULL;
    m_history_ply = 0;

    std::istringstream ss(fen);
    std::string placement, active, castling, ep;
    int halfmove = 0, fullmove = 1;

    auto fail = [&]() -> bool {
        // Restore a legal start position so callers never keep a kingless / OOB board.
        if (fen != kStartFen) {
            set_fen(kStartFen);
        }
        return false;
    };

    if (!(ss >> placement >> active)) return fail();
    if (active != "w" && active != "b") return fail();
    ss >> castling >> ep >> halfmove >> fullmove;

    // 1. Piece placement (strict file/rank bounds — never write outside 0..63)
    int rank = 7;
    int file = 0;
    for (char ch : placement) {
        if (ch == '/') {
            if (file != 8 || rank <= 0) return fail();
            rank--;
            file = 0;
        } else if (std::isdigit(static_cast<unsigned char>(ch))) {
            int empty = ch - '0';
            if (empty < 1 || empty > 8 || file + empty > 8) return fail();
            file += empty;
        } else {
            if (file < 0 || file >= 8 || rank < 0 || rank >= 8) return fail();
            Square sq = make_square(file, rank);
            switch (ch) {
                case 'P': put_piece(W_PAWN, sq); break;
                case 'N': put_piece(W_KNIGHT, sq); break;
                case 'B': put_piece(W_BISHOP, sq); break;
                case 'R': put_piece(W_ROOK, sq); break;
                case 'Q': put_piece(W_QUEEN, sq); break;
                case 'K': put_piece(W_KING, sq); break;
                case 'p': put_piece(B_PAWN, sq); break;
                case 'n': put_piece(B_KNIGHT, sq); break;
                case 'b': put_piece(B_BISHOP, sq); break;
                case 'r': put_piece(B_ROOK, sq); break;
                case 'q': put_piece(B_QUEEN, sq); break;
                case 'k': put_piece(B_KING, sq); break;
                default: return fail();
            }
            file++;
        }
    }
    if (rank != 0 || file != 8) return fail();
    if (popcount(pieces(KING, WHITE)) != 1 || popcount(pieces(KING, BLACK)) != 1) {
        return fail();
    }

    // 2. Active turn
    m_turn = (active == "w") ? WHITE : BLACK;

    // 3. Castling rights
    m_castling_rights = NO_CASTLING;
    if (!castling.empty() && castling != "-") {
        for (char ch : castling) {
            if (ch == 'K') m_castling_rights |= WHITE_OO;
            else if (ch == 'Q') m_castling_rights |= WHITE_OOO;
            else if (ch == 'k') m_castling_rights |= BLACK_OO;
            else if (ch == 'q') m_castling_rights |= BLACK_OOO;
            else return fail();
        }
    }
    // Validate castling rights against physical king and rook positions
    if (m_board[4] != W_KING) m_castling_rights &= ~(WHITE_OO | WHITE_OOO);
    if (m_board[7] != W_ROOK) m_castling_rights &= ~WHITE_OO;
    if (m_board[0] != W_ROOK) m_castling_rights &= ~WHITE_OOO;

    if (m_board[60] != B_KING) m_castling_rights &= ~(BLACK_OO | BLACK_OOO);
    if (m_board[63] != B_ROOK) m_castling_rights &= ~BLACK_OO;
    if (m_board[56] != B_ROOK) m_castling_rights &= ~BLACK_OOO;

    // 4. En passant
    if (!ep.empty() && ep != "-") {
        if (ep.size() != 2) return fail();
        int ep_file = ep[0] - 'a';
        int ep_rank = ep[1] - '1';
        if (ep_file < 0 || ep_file >= 8 || (ep_rank != 2 && ep_rank != 5)) return fail();
        m_ep_square = make_square(ep_file, ep_rank);
    }

    m_halfmove_clock = static_cast<uint16_t>(std::max(0, std::min(65535, halfmove)));
    m_fullmove_number = static_cast<uint16_t>(std::max(1, std::min(65535, fullmove)));
    m_hash = compute_hash();
    m_history[m_history_ply++] = m_hash;
    return true;
}

Move Position::parse_uci(const std::string& uci) {
    if (uci.length() < 4) return Move();
    std::vector<Move> legal;
    generate_legal_moves(legal);
    for (const auto& m : legal) {
        if (m.uci() == uci) {
            return m;
        }
    }
    return Move();
}

bool Position::set_position_with_moves(const std::string& initial_fen, const std::string& moves_uci) {
    std::string start_fen = initial_fen;
    if (start_fen.empty() || start_fen == "startpos") {
        start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    }
    if (!set_fen(start_fen)) {
        return false;
    }
    if (moves_uci.empty()) {
        return true;
    }

    std::istringstream ss(moves_uci);
    std::string move_str;
    UndoInfo undo;
    while (ss >> move_str) {
        Move m = parse_uci(move_str);
        if (m.is_null()) {
            return false;
        }
        make_move(m, undo);
    }
    return true;
}

std::string Position::fen() const {
    std::ostringstream ss;
    // 1. Placement
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Piece p = piece_at(make_square(f, r));
            if (p == NO_PIECE) {
                empty++;
            } else {
                if (empty > 0) {
                    ss << empty;
                    empty = 0;
                }
                static const char p_chars[] = " PNBRQKpnbrqk";
                ss << p_chars[p];
            }
        }
        if (empty > 0) ss << empty;
        if (r > 0) ss << '/';
    }

    // 2. Turn
    ss << (m_turn == WHITE ? " w " : " b ");

    // 3. Castling
    if (m_castling_rights == NO_CASTLING) {
        ss << "- ";
    } else {
        if (m_castling_rights & WHITE_OO) ss << 'K';
        if (m_castling_rights & WHITE_OOO) ss << 'Q';
        if (m_castling_rights & BLACK_OO) ss << 'k';
        if (m_castling_rights & BLACK_OOO) ss << 'q';
        ss << ' ';
    }

    // 4. En passant
    if (m_ep_square == -1) {
        ss << "- ";
    } else {
        ss << static_cast<char>('a' + file_of(m_ep_square))
           << static_cast<char>('1' + rank_of(m_ep_square)) << ' ';
    }

    // 5. Clocks
    ss << static_cast<int>(m_halfmove_clock) << ' ' << m_fullmove_number;
    return ss.str();
}

uint64_t Position::compute_hash() const {
    uint64_t h = 0;
    for (int sq = 0; sq < 64; ++sq) {
        Piece p = m_board[sq];
        if (p != NO_PIECE) {
            h ^= Zobrist::piece(p, sq);
        }
    }
    h ^= Zobrist::castling(m_castling_rights);
    if (m_ep_square != -1 && (Bitboards::pawn_attacks(~m_turn, m_ep_square) & pieces(PAWN, m_turn))) {
        h ^= Zobrist::en_passant(m_ep_square);
    }
    if (m_turn == BLACK) {
        h ^= Zobrist::side_to_move();
    }
    return h;
}

bool Position::is_attacked_occ(Square sq, Color by_color, Bitboard occ) const {
    // Pawn attacks from attacker
    if (Bitboards::pawn_attacks(~by_color, sq) & pieces(PAWN, by_color)) return true;
    // Knight attacks
    if (Bitboards::knight_attacks(sq) & pieces(KNIGHT, by_color)) return true;
    // Bishop / Queen diagonals
    Bitboard bq = pieces(BISHOP, by_color) | pieces(QUEEN, by_color);
    if (bq && (Bitboards::bishop_attacks(sq, occ) & bq)) return true;
    // Rook / Queen straights
    Bitboard rq = pieces(ROOK, by_color) | pieces(QUEEN, by_color);
    if (rq && (Bitboards::rook_attacks(sq, occ) & rq)) return true;
    // King attacks
    if (Bitboards::king_attacks(sq) & pieces(KING, by_color)) return true;

    return false;
}

bool Position::is_attacked(Square sq, Color by_color) const {
    return is_attacked_occ(sq, by_color, all_pieces());
}

void Position::generate_pseudo_legal_moves(std::vector<Move>& out_moves, bool captures_only) const {
    Color us = m_turn;
    Color them = ~us;
    Bitboard friendly = m_color_bb[us];
    Bitboard enemy = m_color_bb[them];
    Bitboard occ = friendly | enemy;

    // Target mask: if captures_only, must hit enemy (or EP)
    Bitboard target_mask = captures_only ? enemy : ~friendly;

    // --- Pawns ---
    Bitboard my_pawns = pieces(PAWN, us);
    int push_dir = (us == WHITE) ? 8 : -8;
    int start_rank = (us == WHITE) ? 1 : 6;
    int promo_rank = (us == WHITE) ? 7 : 0;

    // Pawn pushes (if not captures_only)
    if (!captures_only) {
        Bitboard p = my_pawns;
        while (p) {
            Square from = pop_lsb(p);
            Square to = from + push_dir;
            if (m_board[to] == NO_PIECE) {
                if (rank_of(to) == promo_rank) {
                    out_moves.emplace_back(from, to, PROMOTION, QUEEN);
                    out_moves.emplace_back(from, to, PROMOTION, ROOK);
                    out_moves.emplace_back(from, to, PROMOTION, BISHOP);
                    out_moves.emplace_back(from, to, PROMOTION, KNIGHT);
                } else {
                    out_moves.emplace_back(from, to, NORMAL);
                    // Double push
                    if (rank_of(from) == start_rank) {
                        Square to2 = to + push_dir;
                        if (m_board[to2] == NO_PIECE) {
                            out_moves.emplace_back(from, to2, NORMAL);
                        }
                    }
                }
            }
        }
    } else {
        // In quiescence/captures, we also include queen promotions even on push
        Bitboard p = my_pawns;
        while (p) {
            Square from = pop_lsb(p);
            Square to = from + push_dir;
            if (m_board[to] == NO_PIECE && rank_of(to) == promo_rank) {
                out_moves.emplace_back(from, to, PROMOTION, QUEEN);
            }
        }
    }

    // Pawn captures
    Bitboard p_cap = my_pawns;
    while (p_cap) {
        Square from = pop_lsb(p_cap);
        Bitboard attacks = Bitboards::pawn_attacks(us, from);
        // Enemy captures
        Bitboard cap_targets = attacks & enemy;
        while (cap_targets) {
            Square to = pop_lsb(cap_targets);
            if (rank_of(to) == promo_rank) {
                out_moves.emplace_back(from, to, PROMOTION, QUEEN);
                if (!captures_only) {
                    out_moves.emplace_back(from, to, PROMOTION, ROOK);
                    out_moves.emplace_back(from, to, PROMOTION, BISHOP);
                    out_moves.emplace_back(from, to, PROMOTION, KNIGHT);
                }
            } else {
                out_moves.emplace_back(from, to, NORMAL);
            }
        }
        // En passant
        if (m_ep_square != -1 && (attacks & square_bb(m_ep_square))) {
            out_moves.emplace_back(from, m_ep_square, EN_PASSANT);
        }
    }

    // --- Knights ---
    Bitboard my_knights = pieces(KNIGHT, us);
    while (my_knights) {
        Square from = pop_lsb(my_knights);
        Bitboard attacks = Bitboards::knight_attacks(from) & target_mask;
        while (attacks) {
            out_moves.emplace_back(from, pop_lsb(attacks), NORMAL);
        }
    }

    // --- Bishops ---
    Bitboard my_bishops = pieces(BISHOP, us);
    while (my_bishops) {
        Square from = pop_lsb(my_bishops);
        Bitboard attacks = Bitboards::bishop_attacks(from, occ) & target_mask;
        while (attacks) {
            out_moves.emplace_back(from, pop_lsb(attacks), NORMAL);
        }
    }

    // --- Rooks ---
    Bitboard my_rooks = pieces(ROOK, us);
    while (my_rooks) {
        Square from = pop_lsb(my_rooks);
        Bitboard attacks = Bitboards::rook_attacks(from, occ) & target_mask;
        while (attacks) {
            out_moves.emplace_back(from, pop_lsb(attacks), NORMAL);
        }
    }

    // --- Queens ---
    Bitboard my_queens = pieces(QUEEN, us);
    while (my_queens) {
        Square from = pop_lsb(my_queens);
        Bitboard attacks = Bitboards::queen_attacks(from, occ) & target_mask;
        while (attacks) {
            out_moves.emplace_back(from, pop_lsb(attacks), NORMAL);
        }
    }

    // --- King ---
    Square king_sq = king_square(us);
    Bitboard k_attacks = Bitboards::king_attacks(king_sq) & target_mask;
    while (k_attacks) {
        out_moves.emplace_back(king_sq, pop_lsb(k_attacks), NORMAL);
    }

    // --- Castling ---
    if (!captures_only) {
        if (us == WHITE) {
            // Kingside OO (E1 to G1, squares F1 and G1 empty, E1, F1, G1 not in check)
            if ((m_castling_rights & WHITE_OO) &&
                !(occ & (square_bb(5) | square_bb(6))) &&
                !is_attacked(4, BLACK) && !is_attacked(5, BLACK) && !is_attacked(6, BLACK)) {
                out_moves.emplace_back(4, 6, CASTLING);
            }
            // Queenside OOO (E1 to C1, squares D1, C1, B1 empty, E1, D1, C1 not in check)
            if ((m_castling_rights & WHITE_OOO) &&
                !(occ & (square_bb(1) | square_bb(2) | square_bb(3))) &&
                !is_attacked(4, BLACK) && !is_attacked(3, BLACK) && !is_attacked(2, BLACK)) {
                out_moves.emplace_back(4, 2, CASTLING);
            }
        } else {
            // Kingside OO (E8 to G8, squares F8 and G8 empty, E8, F8, G8 not in check)
            if ((m_castling_rights & BLACK_OO) &&
                !(occ & (square_bb(61) | square_bb(62))) &&
                !is_attacked(60, WHITE) && !is_attacked(61, WHITE) && !is_attacked(62, WHITE)) {
                out_moves.emplace_back(60, 62, CASTLING);
            }
            // Queenside OOO (E8 to C8, squares D8, C8, B8 empty, E8, D8, C8 not in check)
            if ((m_castling_rights & BLACK_OOO) &&
                !(occ & (square_bb(57) | square_bb(58) | square_bb(59))) &&
                !is_attacked(60, WHITE) && !is_attacked(59, WHITE) && !is_attacked(58, WHITE)) {
                out_moves.emplace_back(60, 58, CASTLING);
            }
        }
    }
}

int Position::generate_legal_moves_buf(Move* out_buf, bool captures_only) const {
    int out_cnt = 0;

    Color us = m_turn;
    Color them = ~us;
    Bitboard friendly = m_color_bb[us];
    Bitboard enemy = m_color_bb[them];
    Bitboard occ = friendly | enemy;
    Bitboard target_mask = captures_only ? enemy : ~friendly;
    Square ksq = king_square(us);

    Bitboard enemy_rq = pieces(ROOK, them) | pieces(QUEEN, them);
    Bitboard enemy_bq = pieces(BISHOP, them) | pieces(QUEEN, them);
    Bitboard enemy_knights = pieces(KNIGHT, them);
    Bitboard enemy_pawns = pieces(PAWN, them);

    Bitboard checkers =
        (Bitboards::pawn_attacks(us, ksq) & enemy_pawns) |
        (Bitboards::knight_attacks(ksq) & enemy_knights) |
        (enemy_bq ? (Bitboards::bishop_attacks(ksq, occ) & enemy_bq) : 0ULL) |
        (enemy_rq ? (Bitboards::rook_attacks(ksq, occ) & enemy_rq) : 0ULL);

    // Double check: only king moves are legal
    if (checkers & (checkers - 1)) {
        Bitboard k_attacks = Bitboards::king_attacks(ksq) & target_mask;
        Bitboard occ_no_k = occ ^ square_bb(ksq);
        while (k_attacks) {
            Square to = pop_lsb(k_attacks);
            if (!is_attacked_occ(to, them, occ_no_k)) {
                out_buf[out_cnt++] = Move(ksq, to, NORMAL);
            }
        }
        return out_cnt;
    }

    Bitboard check_mask = checkers ? (Bitboards::between_bb(ksq, lsb(checkers)) | checkers) : ~0ULL;

    Bitboard pinned = 0ULL;
    Bitboard snipers = (enemy_rq ? (Bitboards::rook_attacks(ksq, 0ULL) & enemy_rq) : 0ULL) |
                       (enemy_bq ? (Bitboards::bishop_attacks(ksq, 0ULL) & enemy_bq) : 0ULL);
    while (snipers) {
        Square s_sq = pop_lsb(snipers);
        Bitboard b = Bitboards::between_bb(ksq, s_sq) & occ;
        if (b && !(b & (b - 1))) {
            pinned |= (b & friendly);
        }
    }

    // --- Pawns ---
    Bitboard my_pawns = pieces(PAWN, us);
    int push_dir = (us == WHITE) ? 8 : -8;
    int start_rank = (us == WHITE) ? 1 : 6;
    int promo_rank = (us == WHITE) ? 7 : 0;

    if (!captures_only) {
        Bitboard p = my_pawns;
        while (p) {
            Square from = pop_lsb(p);
            Square to = from + push_dir;
            if (m_board[to] == NO_PIECE) {
                Bitboard allow = check_mask & ((pinned & square_bb(from)) ? Bitboards::line_bb(ksq, from) : ~0ULL);
                if (rank_of(to) == promo_rank) {
                    if (allow & square_bb(to)) {
                        out_buf[out_cnt++] = Move(from, to, PROMOTION, QUEEN);
                        out_buf[out_cnt++] = Move(from, to, PROMOTION, ROOK);
                        out_buf[out_cnt++] = Move(from, to, PROMOTION, BISHOP);
                        out_buf[out_cnt++] = Move(from, to, PROMOTION, KNIGHT);
                    }
                } else {
                    if (allow & square_bb(to)) {
                        out_buf[out_cnt++] = Move(from, to, NORMAL);
                    }
                    if (rank_of(from) == start_rank) {
                        Square to2 = to + push_dir;
                        if (m_board[to2] == NO_PIECE && (allow & square_bb(to2))) {
                            out_buf[out_cnt++] = Move(from, to2, NORMAL);
                        }
                    }
                }
            }
        }
    } else {
        Bitboard p = my_pawns & ((us == WHITE) ? RANK_7 : RANK_2);
        while (p) {
            Square from = pop_lsb(p);
            Square to = from + push_dir;
            if (m_board[to] == NO_PIECE) {
                Bitboard allow = check_mask & ((pinned & square_bb(from)) ? Bitboards::line_bb(ksq, from) : ~0ULL);
                if (allow & square_bb(to)) {
                    out_buf[out_cnt++] = Move(from, to, PROMOTION, QUEEN);
                }
            }
        }
    }

    Bitboard p_cap = my_pawns;
    while (p_cap) {
        Square from = pop_lsb(p_cap);
        Bitboard attacks = Bitboards::pawn_attacks(us, from);
        Bitboard allow = check_mask & ((pinned & square_bb(from)) ? Bitboards::line_bb(ksq, from) : ~0ULL);
        Bitboard cap_targets = attacks & enemy & allow;
        while (cap_targets) {
            Square to = pop_lsb(cap_targets);
            if (rank_of(to) == promo_rank) {
                out_buf[out_cnt++] = Move(from, to, PROMOTION, QUEEN);
                if (!captures_only) {
                    out_buf[out_cnt++] = Move(from, to, PROMOTION, ROOK);
                    out_buf[out_cnt++] = Move(from, to, PROMOTION, BISHOP);
                    out_buf[out_cnt++] = Move(from, to, PROMOTION, KNIGHT);
                }
            } else {
                out_buf[out_cnt++] = Move(from, to, NORMAL);
            }
        }
        if (m_ep_square != -1 && (attacks & square_bb(m_ep_square))) {
            Square cap_sq = make_square(file_of(m_ep_square), rank_of(from));
            Bitboard occ_ep = (occ ^ square_bb(from) ^ square_bb(cap_sq)) | square_bb(m_ep_square);
            Bitboard not_cap = ~square_bb(cap_sq);
            bool ep_att =
                ((Bitboards::pawn_attacks(us, ksq) & enemy_pawns & not_cap) != 0) ||
                ((Bitboards::knight_attacks(ksq) & enemy_knights) != 0) ||
                (enemy_bq && (Bitboards::bishop_attacks(ksq, occ_ep) & enemy_bq) != 0) ||
                (enemy_rq && (Bitboards::rook_attacks(ksq, occ_ep) & enemy_rq) != 0);
            if (!ep_att) {
                out_buf[out_cnt++] = Move(from, m_ep_square, EN_PASSANT);
            }
        }
    }

    Bitboard mask_non_king = target_mask & check_mask;

    // --- Knights --- (a pinned knight can never move along its pin ray)
    Bitboard my_knights = pieces(KNIGHT, us) & ~pinned;
    while (my_knights) {
        Square from = pop_lsb(my_knights);
        Bitboard attacks = Bitboards::knight_attacks(from) & mask_non_king;
        while (attacks) {
            out_buf[out_cnt++] = Move(from, pop_lsb(attacks), NORMAL);
        }
    }

    // --- Bishops ---
    Bitboard my_bishops = pieces(BISHOP, us);
    while (my_bishops) {
        Square from = pop_lsb(my_bishops);
        Bitboard allow = mask_non_king & ((pinned & square_bb(from)) ? Bitboards::line_bb(ksq, from) : ~0ULL);
        Bitboard attacks = Bitboards::bishop_attacks(from, occ) & allow;
        while (attacks) {
            out_buf[out_cnt++] = Move(from, pop_lsb(attacks), NORMAL);
        }
    }

    // --- Rooks ---
    Bitboard my_rooks = pieces(ROOK, us);
    while (my_rooks) {
        Square from = pop_lsb(my_rooks);
        Bitboard allow = mask_non_king & ((pinned & square_bb(from)) ? Bitboards::line_bb(ksq, from) : ~0ULL);
        Bitboard attacks = Bitboards::rook_attacks(from, occ) & allow;
        while (attacks) {
            out_buf[out_cnt++] = Move(from, pop_lsb(attacks), NORMAL);
        }
    }

    // --- Queens ---
    Bitboard my_queens = pieces(QUEEN, us);
    while (my_queens) {
        Square from = pop_lsb(my_queens);
        Bitboard allow = mask_non_king & ((pinned & square_bb(from)) ? Bitboards::line_bb(ksq, from) : ~0ULL);
        Bitboard attacks = Bitboards::queen_attacks(from, occ) & allow;
        while (attacks) {
            out_buf[out_cnt++] = Move(from, pop_lsb(attacks), NORMAL);
        }
    }

    // --- King ---
    Bitboard k_attacks = Bitboards::king_attacks(ksq) & target_mask;
    Bitboard occ_no_k = occ ^ square_bb(ksq);
    while (k_attacks) {
        Square to = pop_lsb(k_attacks);
        if (!is_attacked_occ(to, them, occ_no_k)) {
            out_buf[out_cnt++] = Move(ksq, to, NORMAL);
        }
    }

    // --- Castling ---
    if (!captures_only && !checkers) {
        if (us == WHITE) {
            if ((m_castling_rights & WHITE_OO) &&
                !(occ & (square_bb(5) | square_bb(6))) &&
                !is_attacked_occ(5, BLACK, occ) && !is_attacked_occ(6, BLACK, occ)) {
                out_buf[out_cnt++] = Move(4, 6, CASTLING);
            }
            if ((m_castling_rights & WHITE_OOO) &&
                !(occ & (square_bb(1) | square_bb(2) | square_bb(3))) &&
                !is_attacked_occ(3, BLACK, occ) && !is_attacked_occ(2, BLACK, occ)) {
                out_buf[out_cnt++] = Move(4, 2, CASTLING);
            }
        } else {
            if ((m_castling_rights & BLACK_OO) &&
                !(occ & (square_bb(61) | square_bb(62))) &&
                !is_attacked_occ(61, WHITE, occ) && !is_attacked_occ(62, WHITE, occ)) {
                out_buf[out_cnt++] = Move(60, 62, CASTLING);
            }
            if ((m_castling_rights & BLACK_OOO) &&
                !(occ & (square_bb(57) | square_bb(58) | square_bb(59))) &&
                !is_attacked_occ(59, WHITE, occ) && !is_attacked_occ(58, WHITE, occ)) {
                out_buf[out_cnt++] = Move(60, 58, CASTLING);
            }
        }
    }

    return out_cnt;
}

int Position::generate_quiet_moves_buf(Move* out_buf) const {
    int out_cnt = 0;

    Color us = m_turn;
    Color them = ~us;
    Bitboard friendly = m_color_bb[us];
    Bitboard enemy = m_color_bb[them];
    Bitboard occ = friendly | enemy;
    Bitboard empty = ~occ;
    Square ksq = king_square(us);

    Bitboard enemy_rq = pieces(ROOK, them) | pieces(QUEEN, them);
    Bitboard enemy_bq = pieces(BISHOP, them) | pieces(QUEEN, them);
    Bitboard enemy_knights = pieces(KNIGHT, them);
    Bitboard enemy_pawns = pieces(PAWN, them);

    Bitboard checkers =
        (Bitboards::pawn_attacks(us, ksq) & enemy_pawns) |
        (Bitboards::knight_attacks(ksq) & enemy_knights) |
        (enemy_bq ? (Bitboards::bishop_attacks(ksq, occ) & enemy_bq) : 0ULL) |
        (enemy_rq ? (Bitboards::rook_attacks(ksq, occ) & enemy_rq) : 0ULL);

    if (checkers & (checkers - 1)) {
        Bitboard k_attacks = Bitboards::king_attacks(ksq) & empty;
        Bitboard occ_no_k = occ ^ square_bb(ksq);
        while (k_attacks) {
            Square to = pop_lsb(k_attacks);
            if (!is_attacked_occ(to, them, occ_no_k)) {
                out_buf[out_cnt++] = Move(ksq, to, NORMAL);
            }
        }
        return out_cnt;
    }

    Bitboard check_mask = checkers ? (Bitboards::between_bb(ksq, lsb(checkers)) | checkers) : ~0ULL;

    Bitboard pinned = 0ULL;
    Bitboard snipers = (enemy_rq ? (Bitboards::rook_attacks(ksq, 0ULL) & enemy_rq) : 0ULL) |
                       (enemy_bq ? (Bitboards::bishop_attacks(ksq, 0ULL) & enemy_bq) : 0ULL);
    while (snipers) {
        Square s_sq = pop_lsb(snipers);
        Bitboard b = Bitboards::between_bb(ksq, s_sq) & occ;
        if (b && !(b & (b - 1))) {
            pinned |= (b & friendly);
        }
    }

    // --- Pawns: non-promo pushes, double pushes, push underpromotions, capture underpromotions ---
    Bitboard my_pawns = pieces(PAWN, us);
    int push_dir = (us == WHITE) ? 8 : -8;
    int start_rank = (us == WHITE) ? 1 : 6;
    int promo_rank = (us == WHITE) ? 7 : 0;

    Bitboard p = my_pawns;
    while (p) {
        Square from = pop_lsb(p);
        Square to = from + push_dir;
        if (m_board[to] == NO_PIECE) {
            Bitboard allow = check_mask & ((pinned & square_bb(from)) ? Bitboards::line_bb(ksq, from) : ~0ULL);
            if (rank_of(to) == promo_rank) {
                if (allow & square_bb(to)) {
                    out_buf[out_cnt++] = Move(from, to, PROMOTION, ROOK);
                    out_buf[out_cnt++] = Move(from, to, PROMOTION, BISHOP);
                    out_buf[out_cnt++] = Move(from, to, PROMOTION, KNIGHT);
                }
            } else {
                if (allow & square_bb(to)) {
                    out_buf[out_cnt++] = Move(from, to, NORMAL);
                }
                if (rank_of(from) == start_rank) {
                    Square to2 = to + push_dir;
                    if (m_board[to2] == NO_PIECE && (allow & square_bb(to2))) {
                        out_buf[out_cnt++] = Move(from, to2, NORMAL);
                    }
                }
            }
        }
    }

    Bitboard promo_pawns = my_pawns & ((us == WHITE) ? RANK_7 : RANK_2);
    while (promo_pawns) {
        Square from = pop_lsb(promo_pawns);
        Bitboard allow = check_mask & ((pinned & square_bb(from)) ? Bitboards::line_bb(ksq, from) : ~0ULL);
        Bitboard cap_targets = Bitboards::pawn_attacks(us, from) & enemy & allow;
        while (cap_targets) {
            Square to = pop_lsb(cap_targets);
            out_buf[out_cnt++] = Move(from, to, PROMOTION, ROOK);
            out_buf[out_cnt++] = Move(from, to, PROMOTION, BISHOP);
            out_buf[out_cnt++] = Move(from, to, PROMOTION, KNIGHT);
        }
    }

    Bitboard mask_quiet = empty & check_mask;

    // --- Knights ---
    Bitboard my_knights = pieces(KNIGHT, us) & ~pinned;
    while (my_knights) {
        Square from = pop_lsb(my_knights);
        Bitboard attacks = Bitboards::knight_attacks(from) & mask_quiet;
        while (attacks) {
            out_buf[out_cnt++] = Move(from, pop_lsb(attacks), NORMAL);
        }
    }

    // --- Bishops ---
    Bitboard my_bishops = pieces(BISHOP, us);
    while (my_bishops) {
        Square from = pop_lsb(my_bishops);
        Bitboard allow = mask_quiet & ((pinned & square_bb(from)) ? Bitboards::line_bb(ksq, from) : ~0ULL);
        Bitboard attacks = Bitboards::bishop_attacks(from, occ) & allow;
        while (attacks) {
            out_buf[out_cnt++] = Move(from, pop_lsb(attacks), NORMAL);
        }
    }

    // --- Rooks ---
    Bitboard my_rooks = pieces(ROOK, us);
    while (my_rooks) {
        Square from = pop_lsb(my_rooks);
        Bitboard allow = mask_quiet & ((pinned & square_bb(from)) ? Bitboards::line_bb(ksq, from) : ~0ULL);
        Bitboard attacks = Bitboards::rook_attacks(from, occ) & allow;
        while (attacks) {
            out_buf[out_cnt++] = Move(from, pop_lsb(attacks), NORMAL);
        }
    }

    // --- Queens ---
    Bitboard my_queens = pieces(QUEEN, us);
    while (my_queens) {
        Square from = pop_lsb(my_queens);
        Bitboard allow = mask_quiet & ((pinned & square_bb(from)) ? Bitboards::line_bb(ksq, from) : ~0ULL);
        Bitboard attacks = Bitboards::queen_attacks(from, occ) & allow;
        while (attacks) {
            out_buf[out_cnt++] = Move(from, pop_lsb(attacks), NORMAL);
        }
    }

    // --- King ---
    Bitboard k_attacks = Bitboards::king_attacks(ksq) & empty;
    Bitboard occ_no_k = occ ^ square_bb(ksq);
    while (k_attacks) {
        Square to = pop_lsb(k_attacks);
        if (!is_attacked_occ(to, them, occ_no_k)) {
            out_buf[out_cnt++] = Move(ksq, to, NORMAL);
        }
    }

    // --- Castling ---
    if (!checkers) {
        if (us == WHITE) {
            if ((m_castling_rights & WHITE_OO) &&
                !(occ & (square_bb(5) | square_bb(6))) &&
                !is_attacked_occ(5, BLACK, occ) && !is_attacked_occ(6, BLACK, occ)) {
                out_buf[out_cnt++] = Move(4, 6, CASTLING);
            }
            if ((m_castling_rights & WHITE_OOO) &&
                !(occ & (square_bb(1) | square_bb(2) | square_bb(3))) &&
                !is_attacked_occ(3, BLACK, occ) && !is_attacked_occ(2, BLACK, occ)) {
                out_buf[out_cnt++] = Move(4, 2, CASTLING);
            }
        } else {
            if ((m_castling_rights & BLACK_OO) &&
                !(occ & (square_bb(61) | square_bb(62))) &&
                !is_attacked_occ(61, WHITE, occ) && !is_attacked_occ(62, WHITE, occ)) {
                out_buf[out_cnt++] = Move(60, 62, CASTLING);
            }
            if ((m_castling_rights & BLACK_OOO) &&
                !(occ & (square_bb(57) | square_bb(58) | square_bb(59))) &&
                !is_attacked_occ(59, WHITE, occ) && !is_attacked_occ(58, WHITE, occ)) {
                out_buf[out_cnt++] = Move(60, 58, CASTLING);
            }
        }
    }

    return out_cnt;
}

void Position::generate_legal_moves(std::vector<Move>& out_moves, bool captures_only) {
    Move buf[256];
    int cnt = generate_legal_moves_buf(buf, captures_only);
    out_moves.assign(buf, buf + cnt);
}

int Position::generate_quiet_checks_buf(Move* out_buf, bool known_not_in_check) const {
    Color us = m_turn;
    Color them = ~us;
    Bitboard friendly = m_color_bb[us];
    Bitboard enemy = m_color_bb[them];
    Bitboard occ = friendly | enemy;
    Bitboard empty = ~occ;
    Square opp_k = king_square(them);

    Bitboard b_chk = Bitboards::bishop_attacks(opp_k, occ) & empty;
    Bitboard r_chk = Bitboards::rook_attacks(opp_k, occ) & empty;
    Bitboard q_chk = b_chk | r_chk;
    Bitboard n_chk = Bitboards::knight_attacks(opp_k) & empty;
    Bitboard p_chk = Bitboards::pawn_attacks(them, opp_k) & empty;

    Move pseudo_buf[128];
    int pseudo_cnt = 0;
    auto push_pseudo = [&](Square from, Square to) {
        if (pseudo_cnt < 128) {
            pseudo_buf[pseudo_cnt++] = Move(from, to, NORMAL);
        }
    };

    if (p_chk) {
        Bitboard my_pawns = pieces(PAWN, us);
        int push_dir = (us == WHITE) ? 8 : -8;
        int start_rank = (us == WHITE) ? 1 : 6;
        int promo_rank = (us == WHITE) ? 7 : 0;
        Bitboard p = my_pawns;
        while (p) {
            Square from = pop_lsb(p);
            Square to = from + push_dir;
            if (m_board[to] == NO_PIECE && rank_of(to) != promo_rank) {
                if (p_chk & square_bb(to)) {
                    push_pseudo(from, to);
                }
                if (rank_of(from) == start_rank) {
                    Square to2 = to + push_dir;
                    if (m_board[to2] == NO_PIECE && (p_chk & square_bb(to2))) {
                        push_pseudo(from, to2);
                    }
                }
            }
        }
    }

    if (n_chk) {
        Bitboard my_knights = pieces(KNIGHT, us);
        while (my_knights) {
            Square from = pop_lsb(my_knights);
            Bitboard attacks = Bitboards::knight_attacks(from) & n_chk;
            while (attacks) {
                push_pseudo(from, pop_lsb(attacks));
            }
        }
    }

    if (b_chk) {
        Bitboard my_bishops = pieces(BISHOP, us);
        while (my_bishops) {
            Square from = pop_lsb(my_bishops);
            Bitboard attacks = Bitboards::bishop_attacks(from, occ) & b_chk;
            while (attacks) {
                push_pseudo(from, pop_lsb(attacks));
            }
        }
    }

    if (r_chk) {
        Bitboard my_rooks = pieces(ROOK, us);
        while (my_rooks) {
            Square from = pop_lsb(my_rooks);
            Bitboard attacks = Bitboards::rook_attacks(from, occ) & r_chk;
            while (attacks) {
                push_pseudo(from, pop_lsb(attacks));
            }
        }
    }

    if (q_chk) {
        Bitboard my_queens = pieces(QUEEN, us);
        while (my_queens) {
            Square from = pop_lsb(my_queens);
            Bitboard attacks = Bitboards::queen_attacks(from, occ) & q_chk;
            while (attacks) {
                push_pseudo(from, pop_lsb(attacks));
            }
        }
    }

    if (pseudo_cnt == 0) return 0;

    int out_cnt = 0;
    Square ksq = king_square(us);
    Bitboard enemy_rq = pieces(ROOK, them) | pieces(QUEEN, them);
    Bitboard enemy_bq = pieces(BISHOP, them) | pieces(QUEEN, them);
    Bitboard enemy_knights = pieces(KNIGHT, them);
    Bitboard enemy_pawns = pieces(PAWN, them);
    bool currently_in_check = known_not_in_check ? false : is_attacked(ksq, them);
    Bitboard king_slider_rays = (enemy_rq ? Bitboards::rook_attacks(ksq, 0ULL) : 0ULL) |
                                (enemy_bq ? Bitboards::bishop_attacks(ksq, 0ULL) : 0ULL);

    for (int i = 0; i < pseudo_cnt; ++i) {
        const Move m = pseudo_buf[i];
        Square from = m.from();
        Square to = m.to();

        if (!currently_in_check && !(king_slider_rays & square_bb(from))) {
            out_buf[out_cnt++] = m;
            continue;
        }

        Bitboard occ_after = (occ ^ square_bb(from)) | square_bb(to);
        Bitboard not_to = ~square_bb(to);
        bool pin_att =
            (enemy_bq && (Bitboards::bishop_attacks(ksq, occ_after) & enemy_bq & not_to) != 0) ||
            (enemy_rq && (Bitboards::rook_attacks(ksq, occ_after) & enemy_rq & not_to) != 0);
        if (!pin_att && currently_in_check) {
            pin_att =
                ((Bitboards::pawn_attacks(us, ksq) & enemy_pawns & not_to) != 0) ||
                ((Bitboards::knight_attacks(ksq) & enemy_knights & not_to) != 0);
        }
        if (!pin_att) {
            out_buf[out_cnt++] = m;
        }
    }
    return out_cnt;
}

bool Position::is_pseudo_legal(Move m) const {
    if (m.is_null() || (m.data >> 16) != 0) return false;
    Square from = m.from();
    Square to = m.to();
    if (from == to) return false;

    MoveType mt = m.type();
    if (mt != PROMOTION && ((m.data >> 14) & 3U) != 0) return false;

    Piece moving = m_board[from];
    Color us = m_turn;
    if (moving == NO_PIECE || piece_color(moving) != us) return false;

    PieceType pt = piece_type(moving);
    Piece target = m_board[to];

    if (mt == CASTLING) {
        if (pt != KING) return false;
        Bitboard occ = all_pieces();
        if (us == WHITE) {
            if (from != 4) return false;
            if (to == 6) {
                return (m_castling_rights & WHITE_OO) != 0 &&
                       !(occ & (square_bb(5) | square_bb(6))) &&
                       !is_attacked_occ(4, BLACK, occ) &&
                       !is_attacked_occ(5, BLACK, occ) &&
                       !is_attacked_occ(6, BLACK, occ);
            }
            if (to == 2) {
                return (m_castling_rights & WHITE_OOO) != 0 &&
                       !(occ & (square_bb(1) | square_bb(2) | square_bb(3))) &&
                       !is_attacked_occ(4, BLACK, occ) &&
                       !is_attacked_occ(3, BLACK, occ) &&
                       !is_attacked_occ(2, BLACK, occ);
            }
            return false;
        } else {
            if (from != 60) return false;
            if (to == 62) {
                return (m_castling_rights & BLACK_OO) != 0 &&
                       !(occ & (square_bb(61) | square_bb(62))) &&
                       !is_attacked_occ(60, WHITE, occ) &&
                       !is_attacked_occ(61, WHITE, occ) &&
                       !is_attacked_occ(62, WHITE, occ);
            }
            if (to == 58) {
                return (m_castling_rights & BLACK_OOO) != 0 &&
                       !(occ & (square_bb(57) | square_bb(58) | square_bb(59))) &&
                       !is_attacked_occ(60, WHITE, occ) &&
                       !is_attacked_occ(59, WHITE, occ) &&
                       !is_attacked_occ(58, WHITE, occ);
            }
            return false;
        }
    }

    if (mt == EN_PASSANT) {
        if (pt != PAWN) return false;
        if (m_ep_square == -1 || to != m_ep_square) return false;
        if ((Bitboards::pawn_attacks(us, from) & square_bb(to)) == 0) return false;
        if (target != NO_PIECE) return false;
        Square cap_sq = make_square(file_of(to), rank_of(from));
        return m_board[cap_sq] == make_piece(PAWN, ~us);
    }

    if (target != NO_PIECE && piece_color(target) == us) return false;

    if (mt == PROMOTION) {
        if (pt != PAWN) return false;
        int promo_rank = (us == WHITE) ? 7 : 0;
        if (rank_of(to) != promo_rank) return false;
        if (target != NO_PIECE) {
            return (Bitboards::pawn_attacks(us, from) & square_bb(to)) != 0;
        } else {
            int push_dir = (us == WHITE) ? 8 : -8;
            return to == from + push_dir;
        }
    }

    // mt == NORMAL
    switch (pt) {
        case PAWN: {
            int promo_rank = (us == WHITE) ? 7 : 0;
            if (rank_of(to) == promo_rank) return false;
            if (target != NO_PIECE) {
                return (Bitboards::pawn_attacks(us, from) & square_bb(to)) != 0;
            }
            int push_dir = (us == WHITE) ? 8 : -8;
            if (to == from + push_dir) return true;
            int start_rank = (us == WHITE) ? 1 : 6;
            return rank_of(from) == start_rank &&
                   to == from + 2 * push_dir &&
                   m_board[from + push_dir] == NO_PIECE;
        }
        case KNIGHT:
            return (Bitboards::knight_attacks(from) & square_bb(to)) != 0;
        case BISHOP:
            return (Bitboards::bishop_attacks(from, all_pieces()) & square_bb(to)) != 0;
        case ROOK:
            return (Bitboards::rook_attacks(from, all_pieces()) & square_bb(to)) != 0;
        case QUEEN:
            return (Bitboards::queen_attacks(from, all_pieces()) & square_bb(to)) != 0;
        case KING:
            return (Bitboards::king_attacks(from) & square_bb(to)) != 0;
        default:
            return false;
    }
}

bool Position::is_legal_pseudo(Move m) const {
    if (m.type() == CASTLING) return true;

    Color us = m_turn;
    Color them = ~us;
    Square ksq = king_square(us);
    Square from = m.from();
    Square to = m.to();
    Bitboard occ = all_pieces();

    if (from == ksq) {
        return !is_attacked_occ(to, them, occ ^ square_bb(ksq));
    }

    Bitboard enemy_rq = pieces(ROOK, them) | pieces(QUEEN, them);
    Bitboard enemy_bq = pieces(BISHOP, them) | pieces(QUEEN, them);
    Bitboard enemy_knights = pieces(KNIGHT, them);
    Bitboard enemy_pawns = pieces(PAWN, them);

    if (m.type() == EN_PASSANT) {
        Square cap_sq = make_square(file_of(to), rank_of(from));
        Bitboard occ_ep = (occ ^ square_bb(from) ^ square_bb(cap_sq)) | square_bb(to);
        Bitboard not_cap = ~square_bb(cap_sq);
        return ((Bitboards::pawn_attacks(us, ksq) & enemy_pawns & not_cap) == 0) &&
               ((Bitboards::knight_attacks(ksq) & enemy_knights) == 0) &&
               (!enemy_bq || (Bitboards::bishop_attacks(ksq, occ_ep) & enemy_bq) == 0) &&
               (!enemy_rq || (Bitboards::rook_attacks(ksq, occ_ep) & enemy_rq) == 0);
    }

    Bitboard occ_after = (occ ^ square_bb(from)) | square_bb(to);
    Bitboard not_to = ~square_bb(to);
    if ((Bitboards::pawn_attacks(us, ksq) & enemy_pawns & not_to) != 0) return false;
    if ((Bitboards::knight_attacks(ksq) & enemy_knights & not_to) != 0) return false;
    if (enemy_bq && (Bitboards::bishop_attacks(ksq, occ_after) & enemy_bq & not_to) != 0) return false;
    if (enemy_rq && (Bitboards::rook_attacks(ksq, occ_after) & enemy_rq & not_to) != 0) return false;
    return true;
}

bool Position::is_legal(Move m) const {
    return is_pseudo_legal(m) && is_legal_pseudo(m);
}

void Position::make_move(Move m, UndoInfo& undo) {
    Square from = m.from();
    Square to = m.to();
    MoveType type = m.type();
    Color us = m_turn;
    Color them = ~us;
    Piece moved_piece = m_board[from];
    PieceType moved_pt = piece_type(moved_piece);

    undo.captured_piece = m_board[to];
    undo.castling_rights = m_castling_rights;
    undo.ep_square = m_ep_square;
    undo.halfmove_clock = m_halfmove_clock;
    undo.plies_from_null = m_plies_from_null;
    undo.zobrist_hash = m_hash;
    undo.pawn_key = m_pawn_key;
    undo.nonpawn_key[0] = m_nonpawn_key[0];
    undo.nonpawn_key[1] = m_nonpawn_key[1];
    undo.minor_key = m_minor_key;
    undo.major_key = m_major_key;

    // Clear old EP square from Zobrist if an en-passant capture was possible (E3)
    if (m_ep_square != -1) {
        if (Bitboards::pawn_attacks(~us, m_ep_square) & pieces(PAWN, us)) {
            m_hash ^= Zobrist::en_passant(m_ep_square);
        }
        m_ep_square = -1;
    }

    // Reset halfmove clock on pawn move or capture
    if (moved_pt == PAWN || undo.captured_piece != NO_PIECE) {
        m_halfmove_clock = 0;
    } else if (m_halfmove_clock < 65535) {
        m_halfmove_clock++;
    }
    if (m_plies_from_null < 65535) {
        m_plies_from_null++;
    }

    if (us == BLACK) {
        m_fullmove_number++;
    }

    // Incremental Zobrist update (single Zobrist table lookup per piece):
    m_hash ^= remove_piece_zk(moved_piece, from);

    // If regular capture, remove captured piece
    if (undo.captured_piece != NO_PIECE && type != EN_PASSANT) {
        m_hash ^= remove_piece_zk(undo.captured_piece, to);
    }

    // Handle special moves
    if (type == NORMAL) {
        m_hash ^= put_piece_zk(moved_piece, to);
    } else if (type == PROMOTION) {
        Piece promo_piece = make_piece(m.promotion(), us);
        m_hash ^= put_piece_zk(promo_piece, to);
    } else if (type == EN_PASSANT) {
        m_hash ^= put_piece_zk(moved_piece, to);
        // Captured pawn is on the same file as `to`, but rank of `from`
        Square cap_sq = make_square(file_of(to), rank_of(from));
        undo.captured_piece = m_board[cap_sq];
        m_hash ^= remove_piece_zk(undo.captured_piece, cap_sq);
    } else if (type == CASTLING) {
        m_hash ^= put_piece_zk(moved_piece, to);
        // Move the rook
        if (to == 6) { // White OO: F1 rook
            m_hash ^= remove_piece_zk(W_ROOK, 7) ^ put_piece_zk(W_ROOK, 5);
        } else if (to == 2) { // White OOO: D1 rook
            m_hash ^= remove_piece_zk(W_ROOK, 0) ^ put_piece_zk(W_ROOK, 3);
        } else if (to == 62) { // Black OO: F8 rook
            m_hash ^= remove_piece_zk(B_ROOK, 63) ^ put_piece_zk(B_ROOK, 61);
        } else if (to == 58) { // Black OOO: D8 rook
            m_hash ^= remove_piece_zk(B_ROOK, 56) ^ put_piece_zk(B_ROOK, 59);
        }
    }

    // Set new EP square and XOR into Zobrist only when an enemy pawn can capture it (E3)
    if (moved_pt == PAWN && std::abs(to - from) == 16) {
        m_ep_square = (from + to) / 2;
        if (Bitboards::pawn_attacks(us, m_ep_square) & pieces(PAWN, them)) {
            m_hash ^= Zobrist::en_passant(m_ep_square);
        }
    }

    // Update Castling Rights using standard CASTLING_MASKS
    static const uint8_t CASTLING_MASKS[64] = {
        13, 15, 15, 15, 12, 15, 15, 14, // 0..7   (A1=13 removes W_OOO, E1=12 removes W_OO+W_OOO, H1=14 removes W_OO)
        15, 15, 15, 15, 15, 15, 15, 15,
        15, 15, 15, 15, 15, 15, 15, 15,
        15, 15, 15, 15, 15, 15, 15, 15,
        15, 15, 15, 15, 15, 15, 15, 15,
        15, 15, 15, 15, 15, 15, 15, 15,
        15, 15, 15, 15, 15, 15, 15, 15,
        7,  15, 15, 15, 3,  15, 15, 11  // 56..63 (A8=7 removes B_OOO, E8=3 removes B_OO+B_OOO, H8=11 removes B_OO)
    };

    uint8_t old_cr = m_castling_rights;
    m_castling_rights &= CASTLING_MASKS[from] & CASTLING_MASKS[to];

    if (old_cr != m_castling_rights) {
        m_hash ^= Zobrist::castling(old_cr) ^ Zobrist::castling(m_castling_rights);
    }

    // Switch turn
    m_turn = them;
    m_hash ^= Zobrist::side_to_move();

    if (m_history_ply < MAX_HISTORY) {
        m_history[m_history_ply++] = m_hash;
    } else {
        m_history_ply++;
    }
}

void Position::unmake_move(Move m, const UndoInfo& undo) {
    m_history_ply--;

    Square from = m.from();
    Square to = m.to();
    MoveType type = m.type();
    m_turn = ~m_turn;
    Color us = m_turn;

    Piece placed_piece = m_board[to];
    remove_piece_nohash(to);

    if (type == NORMAL) {
        put_piece_nohash(placed_piece, from);
    } else if (type == PROMOTION) {
        put_piece_nohash(make_piece(PAWN, us), from);
    } else if (type == EN_PASSANT) {
        put_piece_nohash(make_piece(PAWN, us), from);
        Square cap_sq = make_square(file_of(to), rank_of(from));
        put_piece_nohash(undo.captured_piece, cap_sq);
    } else if (type == CASTLING) {
        put_piece_nohash(placed_piece, from);
        if (to == 6) { remove_piece_nohash(5); put_piece_nohash(W_ROOK, 7); }
        else if (to == 2) { remove_piece_nohash(3); put_piece_nohash(W_ROOK, 0); }
        else if (to == 62) { remove_piece_nohash(61); put_piece_nohash(B_ROOK, 63); }
        else if (to == 58) { remove_piece_nohash(59); put_piece_nohash(B_ROOK, 56); }
    }

    if (undo.captured_piece != NO_PIECE && type != EN_PASSANT) {
        put_piece_nohash(undo.captured_piece, to);
    }

    m_castling_rights = undo.castling_rights;
    m_ep_square = undo.ep_square;
    m_halfmove_clock = undo.halfmove_clock;
    m_plies_from_null = undo.plies_from_null;
    if (us == BLACK) {
        m_fullmove_number--;
    }
    m_hash = undo.zobrist_hash;
    m_pawn_key = undo.pawn_key;
    m_nonpawn_key[0] = undo.nonpawn_key[0];
    m_nonpawn_key[1] = undo.nonpawn_key[1];
    m_minor_key = undo.minor_key;
    m_major_key = undo.major_key;
}

void Position::make_null_move(UndoInfo& undo) {
    undo.captured_piece = NO_PIECE;
    undo.castling_rights = m_castling_rights;
    undo.ep_square = m_ep_square;
    undo.halfmove_clock = m_halfmove_clock;
    undo.plies_from_null = m_plies_from_null;
    undo.zobrist_hash = m_hash;
    undo.pawn_key = m_pawn_key;
    undo.nonpawn_key[0] = m_nonpawn_key[0];
    undo.nonpawn_key[1] = m_nonpawn_key[1];
    undo.minor_key = m_minor_key;
    undo.major_key = m_major_key;

    if (m_ep_square != -1) {
        if (Bitboards::pawn_attacks(~m_turn, m_ep_square) & pieces(PAWN, m_turn)) {
            m_hash ^= Zobrist::en_passant(m_ep_square);
        }
        m_ep_square = -1;
    }

    m_plies_from_null = 0;
    m_turn = ~m_turn;
    m_hash ^= Zobrist::side_to_move();
    if (m_history_ply < MAX_HISTORY) {
        m_history[m_history_ply++] = m_hash;
    } else {
        m_history_ply++;
    }
}

void Position::unmake_null_move(const UndoInfo& undo) {
    m_history_ply--;
    m_turn = ~m_turn;
    m_ep_square = undo.ep_square;
    m_plies_from_null = undo.plies_from_null;
    m_hash = undo.zobrist_hash;
}

bool Position::is_repetition(int count) const {
    int n = std::min(m_history_ply, MAX_HISTORY);
    int limit = std::min({
        n,
        static_cast<int>(m_halfmove_clock) + 1,
        static_cast<int>(m_plies_from_null) + 1
    });
    int occurrences = 0;
    for (int i = 0; i < limit; i += 2) {
        if (m_history[n - 1 - i] == m_hash) {
            occurrences++;
            if (occurrences >= count) return true;
        }
    }
    return false;
}

bool Position::is_repetition_draw(int ply) const {
    if (m_halfmove_clock < 4 || m_plies_from_null < 4) return false;
    int n = std::min(m_history_ply, MAX_HISTORY);
    int limit = std::min({
        n,
        static_cast<int>(m_halfmove_clock) + 1,
        static_cast<int>(m_plies_from_null) + 1
    });
    int cnt = 1; // current position at m_history[n - 1]
    for (int i = 4; i < limit; i += 2) {
        if (m_history[n - 1 - i] == m_hash) {
            if (i <= ply) return true;
            cnt++;
            if (cnt >= 3) return true;
        }
    }
    return false;
}

bool Position::is_insufficient_material() const {
    if (m_piece_bb[PAWN] | m_piece_bb[ROOK] | m_piece_bb[QUEEN]) {
        return false;
    }

    int w_knights = popcount(pieces(KNIGHT, WHITE));
    int b_knights = popcount(pieces(KNIGHT, BLACK));
    int w_bishops = popcount(pieces(BISHOP, WHITE));
    int b_bishops = popcount(pieces(BISHOP, BLACK));

    int total_minors = w_knights + b_knights + w_bishops + b_bishops;
    // King vs King
    if (total_minors == 0) return true;
    // King + minor vs King
    if (total_minors == 1) return true;
    // King + Bishop vs King + Bishop of same square color
    if (w_knights == 0 && b_knights == 0 && w_bishops == 1 && b_bishops == 1) {
        Square w_sq = lsb(pieces(BISHOP, WHITE));
        Square b_sq = lsb(pieces(BISHOP, BLACK));
        bool w_light = ((file_of(w_sq) + rank_of(w_sq)) % 2) == 1;
        bool b_light = ((file_of(b_sq) + rank_of(b_sq)) % 2) == 1;
        if (w_light == b_light) return true;
    }
    return false;
}

bool Position::is_draw() const {
    if (m_halfmove_clock >= 100) return true;
    if (is_repetition(3)) return true;
    if (is_insufficient_material()) return true;
    return false;
}

bool Position::has_non_pawn_material(Color c) const {
    return (pieces(KNIGHT, c) | pieces(BISHOP, c) | pieces(ROOK, c) | pieces(QUEEN, c)) != 0ULL;
}

int Position::material_balance() const {
    int balance = 0;
    static const int values[] = {0, 100, 320, 330, 500, 900, 0};
    for (int pt = 1; pt <= 5; ++pt) {
        balance += popcount(pieces(static_cast<PieceType>(pt), WHITE)) * values[pt];
        balance -= popcount(pieces(static_cast<PieceType>(pt), BLACK)) * values[pt];
    }
    return balance;
}

float Position::phase() const {
    int phase_sum = 0;
    phase_sum += popcount(pieces(KNIGHT, WHITE)) * 1 + popcount(pieces(KNIGHT, BLACK)) * 1;
    phase_sum += popcount(pieces(BISHOP, WHITE)) * 1 + popcount(pieces(BISHOP, BLACK)) * 1;
    phase_sum += popcount(pieces(ROOK, WHITE)) * 2 + popcount(pieces(ROOK, BLACK)) * 2;
    phase_sum += popcount(pieces(QUEEN, WHITE)) * 4 + popcount(pieces(QUEEN, BLACK)) * 4;
    return std::min(1.0f, std::max(0.0f, static_cast<float>(phase_sum) / 24.0f));
}

void Position::encode_features(float* buffer) const {
    std::fill(buffer, buffer + 773, 0.0f);

    // 12 piece bitboards
    // Piece offsets:
    // White: P=0, N=64, B=128, R=192, Q=256, K=320
    // Black: P=384, N=448, B=512, R=576, Q=640, K=704
    for (int pt = 1; pt <= 6; ++pt) {
        PieceType ptype = static_cast<PieceType>(pt);
        // White
        Bitboard w_bb = pieces(ptype, WHITE);
        int w_offset = piece_feature_offset(ptype, WHITE);
        while (w_bb) {
            Square sq = pop_lsb(w_bb);
            buffer[w_offset + sq] = 1.0f;
        }
        // Black
        Bitboard b_bb = pieces(ptype, BLACK);
        int b_offset = piece_feature_offset(ptype, BLACK);
        while (b_bb) {
            Square sq = pop_lsb(b_bb);
            buffer[b_offset + sq] = 1.0f;
        }
    }

    // Side to move: index 768
    buffer[768] = (m_turn == WHITE) ? 1.0f : -1.0f;

    // Castling rights: 769..772 [W_OO, W_OOO, B_OO, B_OOO]
    buffer[769] = (m_castling_rights & WHITE_OO) ? 1.0f : 0.0f;
    buffer[770] = (m_castling_rights & WHITE_OOO) ? 1.0f : 0.0f;
    buffer[771] = (m_castling_rights & BLACK_OO) ? 1.0f : 0.0f;
    buffer[772] = (m_castling_rights & BLACK_OOO) ? 1.0f : 0.0f;
}

} // namespace mahix
