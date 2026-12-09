// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "position.h"
#include "transposition_table.h"
#include <algorithm>
#include <vector>

namespace mahix {

class TacticalVerifier {
public:
    static int verify(Position& pos, int neural_eval_cp, TranspositionTable* tt = nullptr, int max_depth = 4, int max_nodes = 40,
                      const std::chrono::high_resolution_clock::time_point* deadline = nullptr) {
        if (deadline && std::chrono::high_resolution_clock::now() >= *deadline) {
            return neural_eval_cp;
        }
        int nodes = 0;
        int mat_base = pos.material_balance() * (pos.turn() == WHITE ? 1 : -1);
        int tactical_score = forcing_search(pos, max_depth, -32000, 32000, 0, tt, nodes, max_nodes, deadline);

        // Breakthrough detection
        if (tactical_score >= 10000) {
            return tactical_score;
        }
        if (tactical_score >= mat_base + 150) {
            return neural_eval_cp + (tactical_score - mat_base);
        }
        if (pos.is_check() && tactical_score <= -10000) {
            return tactical_score;
        }
        return neural_eval_cp;
    }

private:
    static int forcing_search(Position& pos, int depth, int alpha, int beta, int ply,
                              TranspositionTable* tt, int& nodes, int max_nodes,
                              const std::chrono::high_resolution_clock::time_point* deadline = nullptr) {
        nodes++;
        if (nodes >= max_nodes) return alpha;
        if (deadline && std::chrono::high_resolution_clock::now() >= *deadline) return alpha;

        bool in_check = pos.is_check();
        if (pos.is_draw()) return 0;

        int stand_pat = 0;
        if (!in_check) {
            stand_pat = pos.material_balance() * (pos.turn() == WHITE ? 1 : -1);
            if (stand_pat >= beta) return beta;
            if (stand_pat > alpha) alpha = stand_pat;
        }

        if (depth <= 0) {
            return in_check ? alpha : stand_pat;
        }

        std::vector<Move> moves;
        if (in_check) {
            pos.generate_legal_moves(moves, false);
            if (moves.empty()) return -MATE_SCORE + ply;
        } else {
            pos.generate_legal_moves(moves, true);
        }

        if (moves.empty()) {
            return in_check ? (-MATE_SCORE + ply) : alpha;
        }

        // MVV-LVA move ordering
        std::sort(moves.begin(), moves.end(), [&](const Move& a, const Move& b) {
            int score_a = 0, score_b = 0;
            Piece target_a = pos.piece_at(a.to());
            Piece target_b = pos.piece_at(b.to());
            if (target_a != NO_PIECE) {
                score_a = piece_type(target_a) * 10 - piece_type(pos.piece_at(a.from()));
            }
            if (target_b != NO_PIECE) {
                score_b = piece_type(target_b) * 10 - piece_type(pos.piece_at(b.from()));
            }
            return score_a > score_b;
        });

        UndoInfo undo;
        for (const auto& m : moves) {
            pos.make_move(m, undo);
            int score = -forcing_search(pos, depth - 1, -beta, -alpha, ply + 1, tt, nodes, max_nodes, deadline);
            pos.unmake_move(m, undo);

            if (score >= beta) return beta;
            if (score > alpha) alpha = score;
        }

        return alpha;
    }
};

} // namespace mahix
