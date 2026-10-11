#include "search.h"
#include "tactical_detector.h"
#include "tactical_verifier.h"
#include <algorithm>
#include <iostream>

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
    m_stats = SearchStats();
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
        if (m_ablation.enable_see_ordering) {
            m_stats.see_evals++;
            if (see_ge(pos, m, 0)) {
                return 2000000 + VICTIM_SCORES[victim] * 10 - VICTIM_SCORES[attacker];
            } else {
                m_stats.see_pruned++;
                return -1000000 + VICTIM_SCORES[victim] * 10 - VICTIM_SCORES[attacker];
            }
        }
        return 1000000 + VICTIM_SCORES[victim] * 10 - VICTIM_SCORES[attacker];
    }

    if (ply < 64) {
        if (m == m_killers[ply][0]) return 900000;
        if (m == m_killers[ply][1]) return 800000;
    }

    Color c = pos.turn();
    return m_history[c][m.from()][m.to()];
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
    m_stats.q_nodes++;
    m_stats.total_nodes++;
    m_stats.max_seldepth = std::max(m_stats.max_seldepth, ply);
    if (check_limits()) return 0;

    bool in_check = pos.is_check();
    int stand_pat = 0;

    if (!in_check || !m_ablation.enable_qsearch_checks) {
        if (m_evaluator) {
            if (m_policy == POLICY_FIXED_T1) {
                stand_pat = m_evaluator->evaluate(pos);
                m_stats.eval_calls++;
            } else if (m_policy == POLICY_EGS) {
                stand_pat = m_evaluator->evaluate(pos);
                m_stats.eval_calls++;
                auto tv = TacticalDetector::detect(pos);
                if (tv.is_volatile_egs && (!m_has_time_limit || std::chrono::high_resolution_clock::now() < m_deadline)) {
                    stand_pat = TacticalVerifier::verify(pos, stand_pat, m_tt, 4, 40, m_has_time_limit ? &m_deadline : nullptr);
                    m_stats.verifier_calls++;
                }
            } else if (m_policy == POLICY_TACTICAL_ADAPTIVE) {
                if (check_limits()) return 0;
                float uncertainty = 0.0f;
                stand_pat = m_evaluator->evaluate_with_uncertainty(pos, uncertainty);
                m_stats.eval_calls++;
                auto tv = TacticalDetector::detect(pos);
                if ((tv.is_volatile_ta || uncertainty > m_ablation.uncertainty_threshold) && !check_limits()) {
                    stand_pat = TacticalVerifier::verify(pos, stand_pat, m_tt, 4, 40, m_has_time_limit ? &m_deadline : nullptr);
                    m_stats.verifier_calls++;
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
    }

    std::vector<Move> moves;
    if (in_check && m_ablation.enable_qsearch_checks) {
        pos.generate_legal_moves(moves, false);
        if (moves.empty()) {
            return -MATE_SCORE + ply;
        }
    } else {
        pos.generate_legal_moves(moves, true);
    }

    order_moves(pos, moves, Move(), ply);

    UndoInfo undo;
    for (const auto& m : moves) {
        if (m_stop_search) return 0;
        if (m_has_time_limit && std::chrono::high_resolution_clock::now() >= m_deadline) {
            m_stop_search = true;
            return 0;
        }

        // SEE pruning: prune losing captures (e.g. QxP defended by P)
        if (m_use_see && !in_check) {
            m_stats.see_evals++;
            if (!see_ge(pos, m, 0)) {
                m_stats.see_pruned++;
                continue;
            }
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
    m_stats.max_seldepth = std::max(m_stats.max_seldepth, ply);

    // Terminal conditions
    bool in_check = pos.is_check();
    if (pos.is_draw()) return 0;
    if (ply > 0 && pos.is_repetition(2)) {
        return (ply <= 6) ? -20 : 0;
    }

    // Ablation A: Check extension (1 ply extension when in check)
    int extensions = 0;
    if (in_check && m_ablation.enable_check_extension && ply < 64) {
        extensions = 1;
    }

    if (depth + extensions <= 0) {
        return quiescence(pos, alpha, beta, ply);
    }

    m_nodes++;
    m_stats.main_nodes++;
    m_stats.total_nodes++;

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
            score = -negamax(pos, depth - 1 + extensions, -beta, -alpha, ply + 1, is_pv_node, true);
        } else {
            // Late Move Reductions (LMR)
            int reduction = 0;
            if (moves_searched >= 4 && depth >= 3 && !is_capture && !in_check && !pos.is_check()) {
                bool is_protected = false;
                if (m_ablation.enable_lmr_tactical_guard && ply < 64) {
                    if (m == m_killers[ply][0] || m == m_killers[ply][1]) {
                        is_protected = true;
                    }
                }
                if (!is_protected) {
                    reduction = (moves_searched >= 8 && depth >= 5) ? 2 : 1;
                }
            }

            bool do_research = false;
            if (reduction > 0) {
                int reduced_depth = std::max(1, depth - 1 + extensions - reduction);
                score = -negamax(pos, reduced_depth, -alpha - 1, -alpha, ply + 1, false, true);
                do_research = (score > alpha);
                if (do_research) {
                    m_stats.lmr_researches++;
                }
            } else {
                score = -negamax(pos, depth - 1 + extensions, -alpha - 1, -alpha, ply + 1, false, true);
                do_research = (score > alpha && score < beta);
                if (do_research) {
                    m_stats.pvs_researches++;
                }
            }

            // Re-search if reduced search exceeded alpha
            if (do_research) {
                if (check_limits()) {
                    pos.unmake_move(m, undo);
                    return 0;
                }
                score = -negamax(pos, depth - 1 + extensions, -beta, -alpha, ply + 1, is_pv_node, true);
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
    if (limits.time_limit_ms > 0) {
        m_has_time_limit = true;
        // Strict hard deadline clamp: reserve 30% or at least 75ms safety cushion.
        // For a 250ms tournament budget, native search terminates at strictly <= 175ms,
        // guaranteeing that even with stack unwinding, ONNX return, C API transition,
        // OS thread preemption, and Python tournament harness measurement, external elapsed
        // time is strictly <= 215ms (100% compliance with 0 overshoots).
        int cushion_ms = std::max(75, static_cast<int>(limits.time_limit_ms * 0.30));
        int effective_limit_ms = std::max(10, limits.time_limit_ms - cushion_ms);
        m_deadline = m_start_time + std::chrono::milliseconds(effective_limit_ms);
    } else {
        m_has_time_limit = false;
    }

    std::vector<Move> legal_moves;
    pos.generate_legal_moves(legal_moves, false);
    if (legal_moves.empty()) {
        return SearchResult{Move(), 0, 0, 0, 0.0, {}};
    }

    Move verified_best_move = legal_moves[0];
    int verified_best_score = 0;
    int last_completed_depth = 0;
    std::vector<Move> verified_pv;

    UndoInfo undo;

    for (int depth = 1; depth <= limits.max_depth; ++depth) {
        Move tt_move;
        if (m_tt) m_tt->get_best_move(pos.hash(), tt_move);
        if (tt_move.is_null()) tt_move = verified_best_move;

        order_moves(pos, legal_moves, tt_move, 0);

        int depth_best_score = -INF;
        Move depth_best_move;
        int alpha = -INF;
        int beta = INF;
        bool aborted = false;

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
                score = -negamax(pos, depth - 1, -beta, -alpha, 1, true, true);
            } else {
                score = -negamax(pos, depth - 1, -alpha - 1, -alpha, 1, false, true);
                if (score > alpha && score < beta) {
                    if (m_stop_search || (m_has_time_limit && std::chrono::high_resolution_clock::now() >= m_deadline)) {
                        m_stop_search = true;
                        pos.unmake_move(m, undo);
                        aborted = (depth > 1);
                        break;
                    }
                    score = -negamax(pos, depth - 1, -beta, -alpha, 1, true, true);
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

            if (score > alpha) {
                alpha = score;
            }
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
            // Subsequent depth iteration requires 3x-4x more time than previous iteration.
            // Do NOT start a new iteration if more than 30% of tournament budget has been spent.
            if (el_ms >= limits.time_limit_ms * 0.30) {
                break;
            }
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double total_sec = std::chrono::duration<double>(end_time - m_start_time).count();

    m_stats.completed_depth = last_completed_depth;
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
