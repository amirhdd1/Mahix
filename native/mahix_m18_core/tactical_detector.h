// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "position.h"
#include "bitboard.h"
#include <algorithm>
#include <vector>

namespace mahix {

struct TacticalVolatility {
    bool is_volatile_egs = false;
    bool is_volatile_ta = false;
    float egs_score = 0.0f;
    float ta_volatility = 0.0f;
    int checks = 0;
    int forcing_count = 0;
    int hanging_count = 0;
    float king_exposure = 0.0f;
};

class TacticalDetector {
public:
    static TacticalVolatility detect(Position& pos) {
        TacticalVolatility tv;

        // 1. In check check
        if (pos.is_check()) {
            tv.is_volatile_egs = true;
            tv.is_volatile_ta = true;
            tv.checks = 1;
            tv.forcing_count = 1;
            tv.egs_score = 1.0f;
            tv.ta_volatility = 1.0f;
            tv.king_exposure = 1.0f;
            return tv;
        }

        // 2. Generate legal moves to count forcing moves
        std::vector<Move> legal;
        pos.generate_legal_moves(legal, false);
        int total_legal = static_cast<int>(legal.size());
        if (total_legal == 0) {
            return tv;
        }

        int checks = 0;
        int captures = 0;
        int promotions = 0;

        for (const auto& m : legal) {
            if (pos.piece_at(m.to()) != NO_PIECE || m.type() == EN_PASSANT) {
                captures++;
            } else if (m.type() == PROMOTION) {
                promotions++;
            } else {
                UndoInfo undo;
                pos.make_move(m, undo);
                if (pos.is_check()) {
                    checks++;
                }
                pos.unmake_move(m, undo);
            }
        }

        tv.checks = checks;
        tv.forcing_count = checks + captures + promotions;
        float forcing_ratio = std::min(1.0f, static_cast<float>(tv.forcing_count) / std::max(1, total_legal));

        // 3. King exposure: enemy piece attacks to friendly king ring squares
        Square ksq = pos.king_square(pos.turn());
        Bitboard king_ring = Bitboards::king_attacks(ksq);
        Color opp = ~pos.turn();
        int attacks_on_ring = 0;
        Bitboard ring_copy = king_ring;
        while (ring_copy) {
            Square s = pop_lsb(ring_copy);
            if (pos.is_attacked(s, opp)) {
                attacks_on_ring++;
            }
        }
        tv.king_exposure = std::min(1.0f, static_cast<float>(attacks_on_ring) / 3.0f);

        // 4. Hanging / attacked pieces
        Color us = pos.turn();
        Bitboard friendly_pieces = pos.pieces(us) & ~pos.pieces(KING, us);
        int hanging_count = 0;
        Bitboard p_copy = friendly_pieces;
        while (p_copy) {
            Square s = pop_lsb(p_copy);
            if (pos.is_attacked(s, opp) && !pos.is_attacked(s, us)) {
                hanging_count++;
            }
        }
        tv.hanging_count = hanging_count;
        float hanging_score = std::min(1.0f, hanging_count * 0.5f);

        // 5. Composite EGS score
        tv.egs_score = (checks > 0 ? 0.50f : 0.0f) +
                       (0.35f * forcing_ratio) +
                       (0.25f * tv.king_exposure) +
                       (0.30f * hanging_score);
        tv.egs_score = std::min(1.0f, tv.egs_score);

        // Selective trigger for EGS
        tv.is_volatile_egs = (checks > 0) || (hanging_count > 0 && tv.forcing_count >= 1) || (tv.egs_score >= 0.40f);

        // Tactical-Adaptive volatility
        tv.ta_volatility = std::min(1.0f, (static_cast<float>(tv.forcing_count) / total_legal) * 2.0f);
        tv.is_volatile_ta = (checks > 0) || (tv.forcing_count >= 3) || (tv.ta_volatility > 0.35f);

        return tv;
    }
};

} // namespace mahix
