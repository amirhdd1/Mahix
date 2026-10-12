#include "search.h"
#include "tactical_detector.h"
#include "tactical_verifier.h"
#include <algorithm>
#include <iostream>
#include <cstring>

namespace mahix {

// MVV-LVA Victim/Attacker scores matching Python
static const int VICTIM_SCORES[] = {
    0,     // NO_PIECE_TYPE
    100,   // PAWN
    300,   // KNIGHT
    320,   // BISHOP
    500,   // ROOK
    900,   // QUEEN
    10000  // KING
};

// Static Exchange Evaluation piece values (Knight = Bishop = 300 to avoid pruning minor trades)
static const int SEE_PIECE_VALUES[] = {
    0,     // NO_PIECE_TYPE
    100,   // PAWN
    300,   // KNIGHT
    300,   // BISHOP
    500,   // ROOK
    900,   // QUEEN
    10000  // KING
};

SearchEngine::SearchEngine(Evaluator* evaluator, TranspositionTable* tt)
    : m_evaluator(evaluator), m_tt(tt) {
    reset_search_stats();
}

void SearchEngine::stop() {
    m_stop_search = true;
}

void SearchEngine::reset_search_stats() {
    m_nodes = 0;
    m_stop_search = false;
    for (auto& k : m_killers) {
        k[0] = Move();
        k[1] = Move();
    }
    for (int c = 0; c < 2; ++c) {
        for (int from = 0; from < 64; ++from) {
            for (int to = 0; to < 64; ++to) {
                m_history[c][from][to] = 0;
            }
        }
    }
    if (m_tt) m_tt->new_search();
}

bool SearchEngine::check_limits() {
    if (m_stop_search) return true;
    if (m_max_nodes > 0 && m_nodes >= m_max_nodes) {
        m_stop_search = true;
        return true;
    }
    // Check time unconditionally on every node for strict wall-clock discipline
    if (m_has_time_limit) {
        if (std::chrono::high_resolution_clock::now() >= m_deadline) {
            m_stop_search = true;
            return true;
        }
    }
    return false;
}

int SearchEngine::score_move(const Position& pos, Move m, Move tt_move, int ply) {
    if (m == tt_move) return 10000000;

    // Queen promotions: Prioritize at top of tactical tree
    if (m.type() == PROMOTION && m.promotion() == QUEEN) {
        Piece target_piece = pos.piece_at(m.to());
        if (target_piece != NO_PIECE) {
            return 9000000 + VICTIM_SCORES[piece_type(target_piece)];
        }
        return 8000000;
    }

    Piece target_piece = pos.piece_at(m.to());
    if (target_piece != NO_PIECE || m.type() == EN_PASSANT) {
        PieceType victim = (m.type() == EN_PASSANT) ? PAWN : piece_type(target_piece);
        PieceType attacker = piece_type(pos.piece_at(m.from()));
        int base = 1000000 + VICTIM_SCORES[victim] * 10 - VICTIM_SCORES[attacker];
        if (ply == 0 && m_use_root_ordering) {
            base += m_root_scores[m.from()][m.to()];
        }
        return base;
    }

    if (ply < 64) {
        if (m == m_killers[ply][0]) return 900000;
        if (m == m_killers[ply][1]) return 800000;
    }

    Color c = pos.turn();
    int hist = m_history[c][m.from()][m.to()];
    if (ply == 0 && m_use_root_ordering) {
        hist += m_root_scores[m.from()][m.to()];
    }
    return hist;
}

void SearchEngine::order_moves(Position& pos, std::vector<Move>& moves, Move tt_move, int ply) {
    std::vector<std::pair<int, Move>> scored;
    scored.reserve(moves.size());
    for (const auto& m : moves) {
        scored.emplace_back(score_move(pos, m, tt_move, ply), m);
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    for (size_t i = 0; i < moves.size(); ++i) {
        moves[i] = scored[i].second;
    }
}

bool SearchEngine::see_ge(const Position& pos, Move m, int threshold) const {
    if (m.is_null()) return 0 >= threshold;
    if (m.type() == CASTLING) return 0 >= threshold;
    if (m.type() == PROMOTION) return true; // Queen promotions are highly valuable

    Square from_sq = m.from();
    Square to_sq = m.to();
    Color us = pos.turn();

    Piece mover = pos.piece_at(from_sq);
    Piece target = pos.piece_at(to_sq);

    PieceType captured_type = NO_PIECE_TYPE;
    if (m.type() == EN_PASSANT) {
        captured_type = PAWN;
    } else if (target != NO_PIECE) {
        captured_type = piece_type(target);
    }

    if (captured_type == NO_PIECE_TYPE) {
        return 0 >= threshold;
    }

    int P[32];
    P[0] = SEE_PIECE_VALUES[captured_type];

    // If initial capture alone does not meet threshold, we can never reach threshold
    if (P[0] < threshold) {
        return false;
    }

    int current_target_val = SEE_PIECE_VALUES[piece_type(mover)];

    // If initial capture minus our attacker's value still meets threshold,
    // we are guaranteed to meet threshold even in the worst-case recapture.
    if (P[0] - current_target_val >= threshold) {
        return true;
    }

    Bitboard occ = pos.all_pieces() ^ square_bb(from_sq);
    if (m.type() == EN_PASSANT) {
        Square ep_sq = make_square(file_of(to_sq), rank_of(from_sq));
        occ ^= square_bb(ep_sq);
    }

    Color side = ~us;
    int k = 0;

    while (true) {
        Square next_from = -1;
        PieceType next_attacker_type = NO_PIECE_TYPE;

        // 1. Pawn
        Bitboard pawns = Bitboards::pawn_attacks(~side, to_sq) & pos.pieces(PAWN, side) & occ;
        if (pawns) {
            next_from = lsb(pawns);
            next_attacker_type = PAWN;
        } else {
            // 2. Knight
            Bitboard knights = Bitboards::knight_attacks(to_sq) & pos.pieces(KNIGHT, side) & occ;
            if (knights) {
                next_from = lsb(knights);
                next_attacker_type = KNIGHT;
            } else {
                // 3. Bishop
                Bitboard bishops = Bitboards::bishop_attacks(to_sq, occ) & pos.pieces(BISHOP, side) & occ;
                if (bishops) {
                    next_from = lsb(bishops);
                    next_attacker_type = BISHOP;
                } else {
                    // 4. Rook
                    Bitboard rooks = Bitboards::rook_attacks(to_sq, occ) & pos.pieces(ROOK, side) & occ;
                    if (rooks) {
                        next_from = lsb(rooks);
                        next_attacker_type = ROOK;
                    } else {
                        // 5. Queen
                        Bitboard queens = Bitboards::queen_attacks(to_sq, occ) & pos.pieces(QUEEN, side) & occ;
                        if (queens) {
                            next_from = lsb(queens);
                            next_attacker_type = QUEEN;
                        } else {
                            // 6. King
                            Bitboard kings = Bitboards::king_attacks(to_sq) & pos.pieces(KING, side) & occ;
                            if (kings) {
                                Color opp = ~side;
                                Bitboard opp_attackers =
                                    (Bitboards::pawn_attacks(~opp, to_sq) & pos.pieces(PAWN, opp) & occ) |
                                    (Bitboards::knight_attacks(to_sq) & pos.pieces(KNIGHT, opp) & occ) |
                                    (Bitboards::bishop_attacks(to_sq, occ) & (pos.pieces(BISHOP, opp) | pos.pieces(QUEEN, opp)) & occ) |
                                    (Bitboards::rook_attacks(to_sq, occ) & (pos.pieces(ROOK, opp) | pos.pieces(QUEEN, opp)) & occ) |
                                    (Bitboards::king_attacks(to_sq) & pos.pieces(KING, opp) & occ);

                                if (!opp_attackers) {
                                    next_from = lsb(kings);
                                    next_attacker_type = KING;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (next_attacker_type == NO_PIECE_TYPE) {
            break;
        }

        k++;
        P[k] = current_target_val;
        current_target_val = SEE_PIECE_VALUES[next_attacker_type];
        occ ^= square_bb(next_from);
        side = ~side;
    }

    int current_val = 0;
    for (int i = k; i >= 1; --i) {
        current_val = std::max(0, P[i] - current_val);
    }
    int see_score = P[0] - current_val;
    return see_score >= threshold;
}

int SearchEngine::quiescence(Position& pos, int alpha, int beta, int ply) {
    m_nodes++;
    if (check_limits()) return 0;

    if (ply >= 64) {
        return m_evaluator ? m_evaluator->evaluate(pos) : 0;
    }

    bool in_check = pos.is_check();
    if (in_check) {
        std::vector<Move> evasions;
        pos.generate_legal_moves(evasions, false);
        if (evasions.empty()) {
            return -MATE_SCORE + ply;
        }

        order_moves(pos, evasions, Move(), ply);

        int best_score = -INF;
        UndoInfo undo;
        for (const auto& m : evasions) {
            if (m_stop_search) return 0;
            if (m_has_time_limit && std::chrono::high_resolution_clock::now() >= m_deadline) {
                m_stop_search = true;
                return 0;
            }

            pos.make_move(m, undo);
            int score = -quiescence(pos, -beta, -alpha, ply + 1);
            pos.unmake_move(m, undo);

            if (m_stop_search) return 0;
            if (score > best_score) {
                best_score = score;
                if (score > alpha) {
                    alpha = score;
                    if (score >= beta) return beta;
                }
            }
        }
        return best_score;
    }

    int stand_pat = 0;
    if (m_evaluator) {
        if (m_policy == POLICY_FIXED_T1) {
            stand_pat = m_evaluator->evaluate(pos);
        } else if (m_policy == POLICY_EGS) {
            stand_pat = m_evaluator->evaluate(pos);
            auto tv = TacticalDetector::detect(pos);
            if (tv.is_volatile_egs && (!m_has_time_limit || std::chrono::high_resolution_clock::now() < m_deadline)) {
                stand_pat = TacticalVerifier::verify(pos, stand_pat, m_tt, 4, 40, m_has_time_limit ? &m_deadline : nullptr);
            }
        } else if (m_policy == POLICY_TACTICAL_ADAPTIVE) {
            if (check_limits()) return 0;
            float uncertainty = 0.0f;
            stand_pat = m_evaluator->evaluate_with_uncertainty(pos, uncertainty);
            auto tv = TacticalDetector::detect(pos);
            if ((tv.is_volatile_ta || uncertainty > 0.040f) && !check_limits()) {
                stand_pat = TacticalVerifier::verify(pos, stand_pat, m_tt, 4, 40, m_has_time_limit ? &m_deadline : nullptr);
            }
        }
    }
    if (stand_pat >= beta) return beta;
    if (stand_pat > alpha) alpha = stand_pat;

    // Delta pruning margin: 900 cp (Queen value)
    constexpr int BIG_DELTA = 900;
    if (stand_pat < alpha - BIG_DELTA) {
        return alpha;
    }

    std::vector<Move> captures;
    pos.generate_legal_moves(captures, true);
    order_moves(pos, captures, Move(), ply);

    UndoInfo undo;
    for (const auto& m : captures) {
        if (m_stop_search) return 0;
        if (m_has_time_limit && std::chrono::high_resolution_clock::now() >= m_deadline) {
            m_stop_search = true;
            return 0;
        }

        // SEE pruning: prune losing captures (e.g. QxP defended by P)
        if (m_use_see && !pos.is_check() && !see_ge(pos, m, 0)) {
            continue;
        }

        pos.make_move(m, undo);
        int score = -quiescence(pos, -beta, -alpha, ply + 1);
        pos.unmake_move(m, undo);

        if (m_stop_search) return 0;
        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }

    return alpha;
}

int SearchEngine::negamax(Position& pos, int depth, int alpha, int beta, int ply, bool is_pv_node, bool allow_null) {
    if (check_limits()) return 0;

    // Terminal conditions
    bool in_check = pos.is_check();
    if (pos.is_draw()) return 0;
    if (ply > 0 && pos.is_repetition(2)) {
        return (ply <= 6) ? -20 : 0;
    }

    if (depth <= 0) {
        return quiescence(pos, alpha, beta, ply);
    }

    m_nodes++;

    // TT Probe
    uint64_t key = pos.hash();
    int tt_val = 0;
    Move tt_move;
    if (m_tt && !is_pv_node) {
        if (m_tt->probe(key, depth, alpha, beta, tt_val, tt_move, ply)) {
            return tt_val;
        }
    } else if (m_tt) {
        m_tt->get_best_move(key, tt_move);
    }

    // Null-Move Pruning (NMP)
    if (allow_null && !is_pv_node && !in_check && depth >= 3 && pos.has_non_pawn_material(pos.turn())) {
        int R = (depth < 6) ? 2 : 3;
        UndoInfo undo;
        pos.make_null_move(undo);
        int null_score = -negamax(pos, depth - 1 - R, -beta, -beta + 1, ply + 1, false, false);
        pos.unmake_null_move(undo);

        if (m_stop_search) return 0;
        if (null_score >= beta) return beta;
    }

    std::vector<Move> moves;
    pos.generate_legal_moves(moves, false);
    if (moves.empty()) {
        if (in_check) return -MATE_SCORE + ply;
        return 0; // Stalemate
    }

    order_moves(pos, moves, tt_move, ply);

    int best_score = -INF;
    Move best_move;
    int orig_alpha = alpha;
    int moves_searched = 0;
    UndoInfo undo;

    for (const auto& m : moves) {
        if (m_stop_search) return 0;
        if (m_has_time_limit && std::chrono::high_resolution_clock::now() >= m_deadline) {
            m_stop_search = true;
            return 0;
        }

        bool is_capture = (pos.piece_at(m.to()) != NO_PIECE || m.type() == EN_PASSANT);
        pos.make_move(m, undo);
        moves_searched++;

        int score = 0;
        if (moves_searched == 1) {
            // PV move with full window
            score = -negamax(pos, depth - 1, -beta, -alpha, ply + 1, is_pv_node, true);
        } else {
            // Late Move Reductions (LMR)
            int reduction = 0;
            if (moves_searched >= 4 && depth >= 3 && !is_capture && !in_check && !pos.is_check()) {
                reduction = (moves_searched >= 8 && depth >= 5) ? 2 : 1;
            }

            bool do_research = false;
            if (reduction > 0) {
                int reduced_depth = std::max(1, depth - 1 - reduction);
                score = -negamax(pos, reduced_depth, -alpha - 1, -alpha, ply + 1, false, true);
                do_research = (score > alpha);
            } else {
                score = -negamax(pos, depth - 1, -alpha - 1, -alpha, ply + 1, false, true);
                do_research = (score > alpha && score < beta);
            }

            // Re-search if reduced search exceeded alpha
            if (do_research) {
                if (check_limits()) {
                    pos.unmake_move(m, undo);
                    return 0;
                }
                score = -negamax(pos, depth - 1, -beta, -alpha, ply + 1, is_pv_node, true);
            }
        }

        pos.unmake_move(m, undo);

        if (m_stop_search) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = m;
        }

        if (score > alpha) {
            alpha = score;
            if (score >= beta) {
                // Beta cutoff
                if (!is_capture && ply < 64) {
                    if (m_killers[ply][0] != m) {
                        m_killers[ply][1] = m_killers[ply][0];
                        m_killers[ply][0] = m;
                    }
                    Color c = pos.turn();
                    m_history[c][m.from()][m.to()] += depth * depth;
                }
                break;
            }
        }
    }

    // TT Store (only if search was not aborted)
    if (m_tt && !m_stop_search) {
        uint8_t flag = FLAG_EXACT;
        if (best_score <= orig_alpha) flag = FLAG_UPPERBOUND;
        else if (best_score >= beta) flag = FLAG_LOWERBOUND;
        m_tt->store(key, depth, flag, best_score, best_move, ply);
    }

    return best_score;
}

std::vector<Move> SearchEngine::extract_pv(Position& pos, int max_depth) {
    std::vector<Move> pv;
    if (!m_tt) return pv;

    std::vector<uint64_t> visited;
    Position curr = pos;
    UndoInfo undo;

    for (int i = 0; i < max_depth; ++i) {
        uint64_t k = curr.hash();
        if (std::find(visited.begin(), visited.end(), k) != visited.end()) break;
        visited.push_back(k);

        Move m;
        if (!m_tt->get_best_move(k, m)) break;
        if (!curr.is_legal(m)) break;

        pv.push_back(m);
        curr.make_move(m, undo);
    }
    return pv;
}

SearchResult SearchEngine::search(Position& pos, const SearchLimits& limits, InfoCallback info_callback) {
    reset_search_stats();
    m_max_nodes = limits.max_nodes;
    m_start_time = std::chrono::high_resolution_clock::now();
    int effective_limit_ms = limits.time_limit_ms;
    if (limits.time_limit_ms > 0) {
        m_has_time_limit = true;
        // Native C++ safety cushion: 15ms is more than enough for stack unwinding (<50µs)
        // and C API return (<1ms), reclaiming 60ms of calculation time while guaranteeing 0 overshoots.
        int cushion_ms = std::min(15, std::max(5, static_cast<int>(limits.time_limit_ms * 0.06)));
        effective_limit_ms = std::max(10, limits.time_limit_ms - cushion_ms);
        m_deadline = m_start_time + std::chrono::milliseconds(effective_limit_ms);
    } else {
        m_has_time_limit = false;
    }

    std::vector<Move> legal_moves;
    pos.generate_legal_moves(legal_moves, false);
    if (legal_moves.empty()) {
        return SearchResult{Move(), 0, 0, 0, 0.0, {}};
    }

    // Initialize root scores
    std::memset(m_root_scores, 0, sizeof(m_root_scores));

    Move verified_best_move = legal_moves[0];
    int verified_best_score = 0;
    int last_completed_depth = 0;
    std::vector<Move> verified_pv;

    UndoInfo undo;

    // Milestone 18 Option B: Recurrent Root Ordering
    if (m_use_root_ordering && legal_moves.size() > 1) {
        Evaluator* eval_to_use = (m_root_evaluator && m_root_evaluator->is_loaded()) 
                                 ? m_root_evaluator 
                                 : m_evaluator;
        if (eval_to_use && eval_to_use->is_loaded()) {
            Move best_root_m = legal_moves[0];
            int best_root_ev = -INF;
            for (const auto& m : legal_moves) {
                pos.make_move(m, undo);
                int ev = -eval_to_use->evaluate(pos);
                pos.unmake_move(m, undo);
                // Clamp ev so it doesn't collide with higher priority tiers
                ev = std::max(-5000, std::min(5000, ev));
                m_root_scores[m.from()][m.to()] = ev;
                if (ev > best_root_ev) {
                    best_root_ev = ev;
                    best_root_m = m;
                }
            }
            verified_best_move = best_root_m;
            verified_best_score = best_root_ev;
        }
    }

    double prev_iter_end_ms = 0.0;
    for (int depth = 1; depth <= limits.max_depth; ++depth) {
        Move tt_move;
        if (m_tt) m_tt->get_best_move(pos.hash(), tt_move);
        if (tt_move.is_null()) tt_move = verified_best_move;

        order_moves(pos, legal_moves, tt_move, 0);

        int alpha = -INF;
        int beta = INF;
        int delta = 30;

        if (depth >= 4 && verified_best_score > -MATE_SCORE + 100 && verified_best_score < MATE_SCORE - 100) {
            alpha = std::max(-INF, verified_best_score - delta);
            beta = std::min(INF, verified_best_score + delta);
        }

        int depth_best_score = -INF;
        Move depth_best_move;
        bool aborted = false;

        while (true) {
            depth_best_score = -INF;
            depth_best_move = Move();
            aborted = false;
            int current_alpha = alpha;

            for (size_t i = 0; i < legal_moves.size(); ++i) {
                if (m_stop_search) {
                    aborted = (depth > 1);
                    break;
                }
                if (m_has_time_limit && std::chrono::high_resolution_clock::now() >= m_deadline) {
                    m_stop_search = true;
                    aborted = (depth > 1);
                    break;
                }

                Move m = legal_moves[i];
                pos.make_move(m, undo);

                int score = 0;
                if (i == 0) {
                    score = -negamax(pos, depth - 1, -beta, -current_alpha, 1, true, true);
                } else {
                    score = -negamax(pos, depth - 1, -current_alpha - 1, -current_alpha, 1, false, true);
                    if (score > current_alpha && score < beta) {
                        if (m_stop_search || (m_has_time_limit && std::chrono::high_resolution_clock::now() >= m_deadline)) {
                            m_stop_search = true;
                            pos.unmake_move(m, undo);
                            aborted = (depth > 1);
                            break;
                        }
                        score = -negamax(pos, depth - 1, -beta, -current_alpha, 1, true, true);
                    }
                }

                pos.unmake_move(m, undo);

                if (m_stop_search) {
                    aborted = (depth > 1);
                    break;
                }

                if (score > depth_best_score || depth_best_move.is_null()) {
                    depth_best_score = score;
                    depth_best_move = m;
                }

                if (score > current_alpha) {
                    current_alpha = score;
                }
            }

            if (aborted || m_stop_search) break;

            // Aspiration window checks
            if (depth >= 4 && verified_best_score > -MATE_SCORE + 100 && verified_best_score < MATE_SCORE - 100) {
                if (depth_best_score <= alpha) {
                    // Failed low: score dropped below lower bound
                    alpha = std::max(-INF, alpha - delta * 2);
                    delta += delta / 2;
                    if (!depth_best_move.is_null()) {
                        auto it = std::find(legal_moves.begin(), legal_moves.end(), depth_best_move);
                        if (it != legal_moves.end()) {
                            std::iter_swap(legal_moves.begin(), it);
                        }
                    }
                    continue;
                } else if (depth_best_score >= beta) {
                    // Failed high: score exceeded upper bound
                    beta = std::min(INF, beta + delta * 2);
                    delta += delta / 2;
                    if (!depth_best_move.is_null()) {
                        auto it = std::find(legal_moves.begin(), legal_moves.end(), depth_best_move);
                        if (it != legal_moves.end()) {
                            std::iter_swap(legal_moves.begin(), it);
                        }
                    }
                    continue;
                }
            }

            // Completed within window or depth < 4
            break;
        }

        // Completed iteration protection: do not allow incomplete iteration to pollute root choice
        if (!aborted || depth == 1) {
            if (!depth_best_move.is_null()) {
                verified_best_move = depth_best_move;
                verified_best_score = depth_best_score;
                last_completed_depth = depth;
                if (m_tt) {
                    m_tt->store(pos.hash(), depth, FLAG_EXACT, verified_best_score, verified_best_move);
                }
            }

            verified_pv = extract_pv(pos, depth);
            if (verified_pv.empty()) verified_pv = {verified_best_move};

            if (info_callback) {
                auto now = std::chrono::high_resolution_clock::now();
                double el_ms = std::chrono::duration<double, std::milli>(now - m_start_time).count();
                uint64_t nps = static_cast<uint64_t>(m_nodes / std::max(0.0001, el_ms / 1000.0));
                info_callback(depth, verified_best_score, m_nodes, nps, static_cast<int>(el_ms), verified_pv);
            }
        }

        if (m_stop_search) break;

        // Check if remaining time is sufficient to complete the next iteration
        if (m_has_time_limit) {
            auto now = std::chrono::high_resolution_clock::now();
            double el_ms = std::chrono::duration<double, std::milli>(now - m_start_time).count();
            double last_iter_duration_ms = el_ms - prev_iter_end_ms;
            prev_iter_end_ms = el_ms;

            // Reclaim unspent time:
            // Use empirical branching factor ~2.0x without premature 65% ceiling.
            double remaining_ms = static_cast<double>(effective_limit_ms) - el_ms;
            double est_next_iter_ms = last_iter_duration_ms * 2.0;

            if (remaining_ms < 12.0 || est_next_iter_ms > remaining_ms) {
                break;
            }
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double total_sec = std::chrono::duration<double>(end_time - m_start_time).count();

    SearchResult res;
    res.best_move = verified_best_move;
    res.score = verified_best_score;
    res.depth = last_completed_depth;
    res.nodes = m_nodes;
    res.elapsed_seconds = total_sec;
    res.pv = verified_pv;
    return res;
}

} // namespace mahix
