// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#include "search.h"
#include "classical_eval.h"
#include "nnue.h"
#include "tactical_detector.h"
#include "tactical_verifier.h"
#include "pyrrhic/tbprobe.h"
#include <algorithm>
#include <iostream>
#include <cstring>
#include <mutex>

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

static int s_lmr_fp[64][64];
static std::once_flag s_lmr_init_flag;
static int s_lmr_divisor_cached = SearchTuningParams{}.lmr_divisor;

static void rebuild_lmr_table(int lmr_divisor) {
    double div = std::max(0.50, static_cast<double>(lmr_divisor) / 100.0);
    for (int d = 1; d < 64; ++d) {
        for (int m = 1; m < 64; ++m) {
            s_lmr_fp[d][m] = static_cast<int>(1024.0 * (0.75 + std::log(d) * std::log(m) / div));
        }
    }
    s_lmr_divisor_cached = lmr_divisor;
}

static void init_lmr_table() {
    std::call_once(s_lmr_init_flag, []() {
        rebuild_lmr_table(SearchTuningParams{}.lmr_divisor);
    });
}

static inline void apply_history_gravity(int16_t& entry, int delta) {
    constexpr int MAX_HISTORY = 16384;
    int clamped = std::max(-MAX_HISTORY, std::min(MAX_HISTORY, delta));
    int next = static_cast<int>(entry) + clamped - (static_cast<int>(entry) * std::abs(clamped)) / MAX_HISTORY;
    entry = static_cast<int16_t>(next);
}

static inline void apply_corrhist_gravity(int16_t& entry, int bonus) {
    constexpr int MAX_CORR = 16384;
    int clamped = std::clamp(bonus, -4096, 4096);
    int next = static_cast<int>(entry) + clamped - (static_cast<int>(entry) * std::abs(clamped)) / MAX_CORR;
    entry = static_cast<int16_t>(std::clamp(next, -MAX_CORR, MAX_CORR));
}

static inline Bitboard enemy_pawn_attacks_bb(const Position& pos, Color us) {
    Bitboard ep = pos.pieces(PAWN, ~us);
    if (us == WHITE) {
        return ((ep & ~FILE_A) >> 9) | ((ep & ~FILE_H) >> 7);
    } else {
        return ((ep & ~FILE_A) << 7) | ((ep & ~FILE_H) << 9);
    }
}

static constexpr int PAWN_HIST_SIZE = 512;

static inline uint32_t compute_pawn_hist_index(const Position& pos) {
    uint64_t k = pos.pawn_key();
    return static_cast<uint32_t>((k ^ (k >> 32)) & (PAWN_HIST_SIZE - 1));
}

static inline uint32_t compute_pawn_corr_index(const Position& pos) {
    uint64_t k = pos.pawn_key();
    return static_cast<uint32_t>((k ^ (k >> 32)) & 16383ULL);
}

static inline uint32_t compute_nonpawn_corr_index(const Position& pos, Color c) {
    uint64_t k = pos.nonpawn_key(c);
    return static_cast<uint32_t>((k ^ (k >> 32)) & 16383ULL);
}

static inline uint32_t compute_minor_corr_index(const Position& pos) {
    uint64_t k = pos.minor_key();
    return static_cast<uint32_t>((k ^ (k >> 32)) & 16383ULL);
}

static inline uint32_t compute_major_corr_index(const Position& pos) {
    uint64_t k = pos.major_key();
    return static_cast<uint32_t>((k ^ (k >> 32)) & 16383ULL);
}

static constexpr int CONT_STRIDE = 12 * 64; // 768

static inline int cont_piece_sq(Piece p, Square sq) {
    return ((static_cast<int>(p) - 1) << 6) | (sq & 63);
}

SearchEngine::SearchEngine(Evaluator* evaluator, TranspositionTable* tt)
    : m_evaluator(evaluator),
      m_tt(tt),
      m_cont_history(CONT_STRIDE * CONT_STRIDE, 0),
      m_pawn_history(PAWN_HIST_SIZE * CONT_STRIDE, 0),
      m_cont_corrhist(CONT_STRIDE * CONT_STRIDE, int16_t(0)),
      m_acc_stack(std::make_unique<AccumulatorStack>()),
      m_finny(std::make_unique<FinnyTable>()) {
    m_acc_stack->bind(NNUE::active_k());
    m_finny->bind(NNUE::active_k());
    init_lmr_table();
    clear_histories();
    reset_search_stats();
}

static inline int64_t now_epoch_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::high_resolution_clock::now().time_since_epoch()
    ).count();
}

void SearchEngine::prepare_search(bool ponder, int time_limit_ms, int soft_limit_ms) {
    int h_ms = 0;
    if (time_limit_ms > 0) {
        int cushion_ms = std::min(10, std::max(2, static_cast<int>(time_limit_ms * 0.05)));
        h_ms = std::max(1, time_limit_ms - cushion_ms);
    }
    int s_ms = (soft_limit_ms > 0 && h_ms > 0) ? std::min(soft_limit_ms, h_ms) : soft_limit_ms;
    int64_t now_ns = now_epoch_ns();
    m_reported_nodes.store(0, std::memory_order_relaxed);
    if (m_thread_id == 0) {
        for (const auto& h : m_helpers) {
            if (h) h->m_reported_nodes.store(0, std::memory_order_relaxed);
        }
    }
    m_hard_limit_ms.store(h_ms, std::memory_order_release);
    m_soft_limit_ms.store(s_ms, std::memory_order_release);
    m_clock_origin_ns.store(now_ns, std::memory_order_release);
    m_ponder_start_ns.store(ponder ? now_ns : 0LL, std::memory_order_release);
    m_deadline_ns.store((!ponder && h_ms > 0) ? (now_ns + static_cast<int64_t>(h_ms) * 1000000LL) : 0LL, std::memory_order_release);
    m_pondering.store(ponder, std::memory_order_release);
    m_stop_search.store(false, std::memory_order_release);
}

void SearchEngine::ponderhit() {
    if (m_pondering.load(std::memory_order_acquire)) {
        int h_ms = m_hard_limit_ms.load(std::memory_order_acquire);
        int s_ms = m_soft_limit_ms.load(std::memory_order_acquire);
        int64_t now_ns = now_epoch_ns();
        int64_t p_start_ns = m_ponder_start_ns.load(std::memory_order_acquire);
        double pondered_ms = (p_start_ns > 0 && now_ns > p_start_ns)
            ? (static_cast<double>(now_ns - p_start_ns) / 1000000.0)
            : 0.0;
        if (h_ms > 0) {
            int credit_h = static_cast<int>(pondered_ms * 0.50);
            int min_h = std::min(h_ms, std::max(8, h_ms / 5));
            int max_h = (pondered_ms >= 50.0) ? std::max(min_h, (h_ms * 3) / 4) : h_ms;
            h_ms = std::clamp(h_ms - credit_h, min_h, max_h);
        }
        if (s_ms > 0) {
            int credit_s = static_cast<int>(pondered_ms * 0.65);
            int min_s = std::min(s_ms, std::max(4, s_ms / 8));
            int upper_s = (h_ms > 0) ? h_ms : s_ms;
            s_ms = std::clamp(s_ms - credit_s, min_s, upper_s);
        }
        m_hard_limit_ms.store(h_ms, std::memory_order_release);
        m_soft_limit_ms.store(s_ms, std::memory_order_release);
        m_clock_origin_ns.store(now_ns, std::memory_order_release);
        m_deadline_ns.store((h_ms > 0) ? (now_ns + static_cast<int64_t>(h_ms) * 1000000LL) : 0LL, std::memory_order_release);
        m_pondering.store(false, std::memory_order_release);
    }
}

void SearchEngine::stop() {
    // Helpers observe master stop via m_master_stop; do not iterate m_helpers
    // while Lazy SMP may still be resizing it from the search thread.
    m_stop_search.store(true, std::memory_order_release);
    m_pondering.store(false, std::memory_order_release);
}

uint64_t SearchEngine::total_nodes_live() const {
    uint64_t total = m_nodes;
    if (m_thread_id == 0 && m_num_threads > 1) {
        size_t num_helpers = static_cast<size_t>(m_num_threads - 1);
        for (size_t i = 0; i < num_helpers && i < m_helpers.size(); ++i) {
            if (m_helpers[i]) {
                total += m_helpers[i]->reported_nodes();
            }
        }
    }
    return total;
}

void SearchEngine::set_tuning_params(const SearchTuningParams& params) {
    m_tune = params;
    if (m_tune.lmr_divisor != s_lmr_divisor_cached) {
        rebuild_lmr_table(m_tune.lmr_divisor);
    }
}

void SearchEngine::clear_histories() {
    std::memset(m_history, 0, sizeof(m_history));
    for (auto& row : m_countermoves) {
        row.fill(Move());
    }
    std::fill(m_cont_history.begin(), m_cont_history.end(), 0);
    std::fill(m_pawn_history.begin(), m_pawn_history.end(), 0);
    std::memset(m_cap_history, 0, sizeof(m_cap_history));
    std::memset(m_pawn_corrhist, 0, sizeof(m_pawn_corrhist));
    std::memset(m_nonpawn_corrhist, 0, sizeof(m_nonpawn_corrhist));
    std::memset(m_minor_corrhist, 0, sizeof(m_minor_corrhist));
    std::memset(m_major_corrhist, 0, sizeof(m_major_corrhist));
    std::fill(m_cont_corrhist.begin(), m_cont_corrhist.end(), int16_t(0));
    for (auto& h : m_helpers) {
        if (h) h->clear_histories();
    }
}

void SearchEngine::reset_search_stats() {
    m_nodes = 0;
    m_reported_nodes.store(0, std::memory_order_relaxed);
    m_completed_best_move = Move();
    m_completed_best_score = 0;
    m_completed_depth = 0;
    for (auto& k : m_killers) {
        k[0] = Move();
        k[1] = Move();
    }
    // Age history tables by / 2 across moves instead of wiping learned move ordering
    for (int c = 0; c < 2; ++c) {
        for (int from = 0; from < 64; ++from) {
            for (int to = 0; to < 64; ++to) {
                for (int fa = 0; fa < 2; ++fa) {
                    for (int ta = 0; ta < 2; ++ta) {
                        m_history[c][from][to][fa][ta] /= 2;
                    }
                }
            }
        }
    }
    for (int p = 0; p < 16; ++p) {
        for (int sq = 0; sq < 64; ++sq) {
            for (int v = 0; v < 8; ++v) {
                m_cap_history[p][sq][v] /= 2;
            }
        }
    }
    m_move_stack.fill(Move());
    m_piece_stack.fill(NO_PIECE);
    m_static_eval_stack.fill(VALUE_NONE);
    m_double_ext_stack.fill(0);
    m_quiet_hist_ptr_stack.fill(nullptr);
    m_nmp_verif_ply = -1;
    if (m_tt && m_thread_id == 0) m_tt->new_search();
}

SearchEngine::ContHistPtrs SearchEngine::get_cont_hist_ptrs(const Position& pos, int ply) const {
    ContHistPtrs ch;
    ch.pawn = m_pawn_history.data() + compute_pawn_hist_index(pos) * CONT_STRIDE;
    const int16_t* base = m_cont_history.data();
    if (ply >= 1 && ply < 128) {
        Move pm = m_move_stack[ply - 1];
        Piece pp = m_piece_stack[ply - 1];
        if (!pm.is_null() && pp != NO_PIECE) ch.p1 = base + cont_piece_sq(pp, pm.to()) * CONT_STRIDE;
    }
    if (ply >= 2 && ply < 128) {
        Move pm = m_move_stack[ply - 2];
        Piece pp = m_piece_stack[ply - 2];
        if (!pm.is_null() && pp != NO_PIECE) ch.p2 = base + cont_piece_sq(pp, pm.to()) * CONT_STRIDE;
    }
    if (ply >= 4 && ply < 128) {
        Move pm = m_move_stack[ply - 4];
        Piece pp = m_piece_stack[ply - 4];
        if (!pm.is_null() && pp != NO_PIECE) ch.p4 = base + cont_piece_sq(pp, pm.to()) * CONT_STRIDE;
    }
    if (ply >= 6 && ply < 128) {
        Move pm = m_move_stack[ply - 6];
        Piece pp = m_piece_stack[ply - 6];
        if (!pm.is_null() && pp != NO_PIECE) ch.p6 = base + cont_piece_sq(pp, pm.to()) * CONT_STRIDE;
    }
    return ch;
}

static inline int eval_cont_hist_ptrs(const SearchEngine::ContHistPtrs& ch, Piece mover, Square to) {
    if (mover == NO_PIECE) return 0;
    int idx = cont_piece_sq(mover, to);
    int total = 0;
    if (ch.pawn) total += ch.pawn[idx];
    if (ch.p1) total += ch.p1[idx];
    if (ch.p2) total += ch.p2[idx];
    if (ch.p4) total += ch.p4[idx] / 2;
    if (ch.p6) total += ch.p6[idx] / 4;
    return total;
}

int SearchEngine::get_cont_history(const Position& pos, int ply, Piece mover, Square to) const {
    return eval_cont_hist_ptrs(get_cont_hist_ptrs(pos, ply), mover, to);
}

void SearchEngine::update_cont_history(int ply, Piece mover, Square to, int bonus) {
    if (mover == NO_PIECE) return;
    int cur_idx = cont_piece_sq(mover, to);
    int16_t* base = m_cont_history.data();
    if (ply >= 1 && ply < 128) {
        Move pm1 = m_move_stack[ply - 1];
        Piece pp1 = m_piece_stack[ply - 1];
        if (!pm1.is_null() && pp1 != NO_PIECE) {
            apply_history_gravity(base[cont_piece_sq(pp1, pm1.to()) * CONT_STRIDE + cur_idx], bonus);
        }
    }
    if (ply >= 2 && ply < 128) {
        Move pm2 = m_move_stack[ply - 2];
        Piece pp2 = m_piece_stack[ply - 2];
        if (!pm2.is_null() && pp2 != NO_PIECE) {
            apply_history_gravity(base[cont_piece_sq(pp2, pm2.to()) * CONT_STRIDE + cur_idx], bonus);
        }
    }
    if (ply >= 4 && ply < 128) {
        Move pm4 = m_move_stack[ply - 4];
        Piece pp4 = m_piece_stack[ply - 4];
        if (!pm4.is_null() && pp4 != NO_PIECE) {
            apply_history_gravity(base[cont_piece_sq(pp4, pm4.to()) * CONT_STRIDE + cur_idx], bonus / 2);
        }
    }
    if (ply >= 6 && ply < 128) {
        Move pm6 = m_move_stack[ply - 6];
        Piece pp6 = m_piece_stack[ply - 6];
        if (!pm6.is_null() && pp6 != NO_PIECE) {
            apply_history_gravity(base[cont_piece_sq(pp6, pm6.to()) * CONT_STRIDE + cur_idx], bonus / 4);
        }
    }
}

bool SearchEngine::check_limits() {
    if (is_stopped()) {
        m_stop_search.store(true, std::memory_order_relaxed);
        return true;
    }
    if (m_max_nodes > 0 && m_nodes >= m_max_nodes) {
        m_stop_search.store(true, std::memory_order_relaxed);
        return true;
    }
    // Check clock & publish live node count periodically (every 1024 nodes)
    if ((m_nodes & 1023) == 0) {
        m_reported_nodes.store(m_nodes, std::memory_order_relaxed);
        if (m_has_time_limit && !m_pondering.load(std::memory_order_acquire)) {
            int64_t dl_ns = m_deadline_ns.load(std::memory_order_acquire);
            if (dl_ns > 0 && now_epoch_ns() >= dl_ns) {
                m_stop_search.store(true, std::memory_order_relaxed);
                return true;
            }
        }
    }
    return false;
}

int SearchEngine::score_quiet_base(const Position& pos, Move m, int ply, Bitboard enemy_pawn_threats, const ContHistPtrs& ch) const {
    if (ply < MAX_PLY) {
        if (m == m_killers[ply][0]) return 900000;
        if (m == m_killers[ply][1]) return 800000;
    }
    if (ply > 0 && ply < MAX_PLY) {
        Move prev = m_move_stack[ply - 1];
        Piece prev_pc = m_piece_stack[ply - 1];
        if (!prev.is_null() && prev_pc != NO_PIECE && m == m_countermoves[static_cast<int>(prev_pc) & 15][prev.to()]) {
            return 750000;
        }
    }
    Square from_sq = m.from();
    Square to_sq = m.to();
    Piece mover = pos.piece_at(from_sq);
    Color c = pos.turn();
    int fa = (enemy_pawn_threats & square_bb(from_sq)) ? 1 : 0;
    int ta = (enemy_pawn_threats & square_bb(to_sq)) ? 1 : 0;
    int hist = m_history[c][from_sq][to_sq][fa][ta] + eval_cont_hist_ptrs(ch, mover, to_sq);
    if (m_thread_id > 0) {
        uint32_t h_noise = ((m.data * 2654435761U) ^ (static_cast<uint32_t>(m_thread_id) * 2246822519U) ^ (static_cast<uint32_t>(ply) * 3266489917U)) >> 26;
        hist += static_cast<int>(h_noise) - 32;
    }
    if (ply == 0 && m_use_root_ordering) {
        hist += m_root_scores[from_sq][to_sq];
    }
    return hist;
}

int SearchEngine::score_move_fast(const Position& pos, Move m, int ply, const Bitboard* check_sq, Bitboard enemy_pawn_threats, const ContHistPtrs& ch, uint8_t& out_needs_see) const {
    out_needs_see = 0;

    if (m.type() == PROMOTION) {
        Piece target_piece = pos.piece_at(m.to());
        int v_val = (target_piece != NO_PIECE) ? VICTIM_SCORES[piece_type(target_piece)] : 0;
        if (m.promotion() == QUEEN) {
            return (target_piece != NO_PIECE) ? (9000000 + v_val) : 8000000;
        }
        if (m.promotion() == KNIGHT) {
            return 920000 + v_val;
        }
        return -3000000 + v_val;
    }

    Square from_sq = m.from();
    Square to_sq = m.to();
    Piece mover = pos.piece_at(from_sq);
    Piece target_piece = pos.piece_at(to_sq);

    if (target_piece != NO_PIECE || m.type() == EN_PASSANT) {
        PieceType victim = (m.type() == EN_PASSANT) ? PAWN : piece_type(target_piece);
        PieceType attacker = piece_type(mover);
        int mvv_lva = VICTIM_SCORES[victim] * 10 - VICTIM_SCORES[attacker];
        int raw_cap_h = m_cap_history[static_cast<int>(mover) & 15][to_sq][static_cast<int>(victim) & 7];
        int cap_h = raw_cap_h / 16;
        if (m_use_see) {
            if (SEE_PIECE_VALUES[victim] < SEE_PIECE_VALUES[attacker]) {
                out_needs_see = 1;
            } else if (raw_cap_h < -1024) {
                out_needs_see = 3; // Equal/winning nominal capture with negative history: check SEE >= -raw_cap_h/32 in main search only
            }
        }
        int base = 2000000 + mvv_lva + cap_h;
        if (ply == 0 && m_use_root_ordering) {
            base += m_root_scores[from_sq][to_sq];
        }
        return base;
    }

    PieceType pt = piece_type(mover);
    if ((check_sq[pt] & square_bb(to_sq)) != 0) {
        if (m_use_see) {
            out_needs_see = 2;
        }
        return 950000;
    }

    return score_quiet_base(pos, m, ply, enemy_pawn_threats, ch);
}

Move SearchEngine::pick_next_move(const Position& pos, Move* moves, int* scores, uint8_t* needs_see, int idx, int count, int ply, Bitboard enemy_pawn_threats, const ContHistPtrs& ch) const {
    while (true) {
        int best_j = idx;
        int best_sc = scores[idx];
        for (int j = idx + 1; j < count; ++j) {
            if (scores[j] > best_sc) {
                best_sc = scores[j];
                best_j = j;
            }
        }
        uint8_t ns = needs_see[best_j];
        if (ns != 0) {
            needs_see[best_j] = 0;
            Move cand = moves[best_j];
            int thresh = 0;
            if (ns == 3 || ns == 4) {
                Piece mv_p = pos.piece_at(cand.from());
                Piece tg_p = pos.piece_at(cand.to());
                PieceType vic_t = (cand.type() == EN_PASSANT) ? PAWN : piece_type(tg_p);
                int raw_ch = m_cap_history[static_cast<int>(mv_p) & 15][cand.to()][static_cast<int>(vic_t) & 7];
                thresh = -raw_ch / 32;
            }
            if (!see_ge(pos, cand, thresh)) {
                if (ns == 1 || ns == 3 || ns == 4) {
                    scores[best_j] -= 2500000;
                } else {
                    scores[best_j] = score_quiet_base(pos, cand, ply, enemy_pawn_threats, ch);
                }
                continue;
            }
        }
        if (best_j != idx) {
            std::swap(moves[idx], moves[best_j]);
            std::swap(scores[idx], scores[best_j]);
            std::swap(needs_see[idx], needs_see[best_j]);
        }
        return moves[idx];
    }
}

int SearchEngine::score_move(const Position& pos, Move m, Move tt_move, int ply) {
    if (m == tt_move) return 10000000;

    // Queen promotions: Prioritize at top of tactical tree
    if (m.type() == PROMOTION) {
        Piece target_piece = pos.piece_at(m.to());
        int v_val = (target_piece != NO_PIECE) ? VICTIM_SCORES[piece_type(target_piece)] : 0;
        if (m.promotion() == QUEEN) {
            return (target_piece != NO_PIECE) ? (9000000 + v_val) : 8000000;
        }
        if (m.promotion() == KNIGHT) {
            return 920000 + v_val;
        }
        return -3000000 + v_val;
    }

    Square from_sq = m.from();
    Square to_sq = m.to();
    Piece mover = pos.piece_at(from_sq);

    Piece target_piece = pos.piece_at(to_sq);
    if (target_piece != NO_PIECE || m.type() == EN_PASSANT) {
        PieceType victim = (m.type() == EN_PASSANT) ? PAWN : piece_type(target_piece);
        PieceType attacker = piece_type(mover);
        int mvv_lva = VICTIM_SCORES[victim] * 10 - VICTIM_SCORES[attacker];
        int cap_h = m_cap_history[static_cast<int>(mover) & 15][to_sq][static_cast<int>(victim) & 7] / 16;
        bool good_cap = !m_use_see || see_ge(pos, m, 0);
        int base = (good_cap ? 2000000 : -500000) + mvv_lva + cap_h;
        if (ply == 0 && m_use_root_ordering) {
            base += m_root_scores[from_sq][to_sq];
        }
        return base;
    }

    // Safe direct checks: Prioritize ahead of quiet killers ONLY if the checking piece is not hung (SEE >= 0)
    Square opp_k = pos.king_square(~pos.turn());
    PieceType pt = piece_type(mover);
    Bitboard occ = (pos.all_pieces() ^ square_bb(from_sq)) | square_bb(to_sq);
    bool gives_direct_chk = false;
    if (pt == KNIGHT) gives_direct_chk = (Bitboards::knight_attacks(to_sq) & square_bb(opp_k)) != 0;
    else if (pt == BISHOP) gives_direct_chk = (Bitboards::bishop_attacks(to_sq, occ) & square_bb(opp_k)) != 0;
    else if (pt == ROOK) gives_direct_chk = (Bitboards::rook_attacks(to_sq, occ) & square_bb(opp_k)) != 0;
    else if (pt == QUEEN) gives_direct_chk = (Bitboards::queen_attacks(to_sq, occ) & square_bb(opp_k)) != 0;
    else if (pt == PAWN) gives_direct_chk = (Bitboards::pawn_attacks(pos.turn(), to_sq) & square_bb(opp_k)) != 0;

    if (gives_direct_chk && (!m_use_see || see_ge(pos, m, 0))) {
        return 950000;
    }

    if (ply < 128) {
        if (m == m_killers[ply][0]) return 900000;
        if (m == m_killers[ply][1]) return 800000;
    }

    if (ply > 0 && ply < 128) {
        Move prev = m_move_stack[ply - 1];
        Piece prev_pc = m_piece_stack[ply - 1];
        if (!prev.is_null() && prev_pc != NO_PIECE && m == m_countermoves[static_cast<int>(prev_pc) & 15][prev.to()]) {
            return 750000;
        }
    }

    Color c = pos.turn();
    Bitboard threats = enemy_pawn_attacks_bb(pos, c);
    int fa = (threats & square_bb(from_sq)) ? 1 : 0;
    int ta = (threats & square_bb(to_sq)) ? 1 : 0;
    int hist = m_history[c][from_sq][to_sq][fa][ta] + get_cont_history(pos, ply, mover, to_sq);
    if (m_thread_id > 0) {
        uint32_t h_noise = ((m.data * 2654435761U) ^ (static_cast<uint32_t>(m_thread_id) * 2246822519U) ^ (static_cast<uint32_t>(ply) * 3266489917U)) >> 26;
        hist += static_cast<int>(h_noise) - 32;
    }
    if (ply == 0 && m_use_root_ordering) {
        hist += m_root_scores[from_sq][to_sq];
    }
    return hist;
}

void SearchEngine::order_moves_buf(Position& pos, Move* moves, int count, Move tt_move, int ply) {
    if (count <= 1) return;
    const int n = (count < 256) ? count : 256;
    std::pair<int, Move> scored_buf[256];
    for (int i = 0; i < n; ++i) {
        scored_buf[i] = {score_move(pos, moves[i], tt_move, ply), moves[i]};
    }
    std::sort(scored_buf, scored_buf + n, [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    for (int i = 0; i < n; ++i) {
        moves[i] = scored_buf[i].second;
    }
}

void SearchEngine::order_moves(Position& pos, std::vector<Move>& moves, Move tt_move, int ply) {
    if (moves.size() <= 1) return;
    order_moves_buf(pos, moves.data(), static_cast<int>(moves.size()), tt_move, ply);
}

bool SearchEngine::see_ge(const Position& pos, Move m, int threshold) const {
    if (m.is_null() || m.type() == CASTLING) return 0 >= threshold;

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

    const bool is_promo = (m.type() == PROMOTION);
    const PieceType promo_pt = is_promo ? m.promotion() : NO_PIECE_TYPE;

    int P0 = SEE_PIECE_VALUES[captured_type]
           + (is_promo ? (SEE_PIECE_VALUES[promo_pt] - SEE_PIECE_VALUES[PAWN]) : 0);

    int swap = P0 - threshold;
    if (swap < 0) {
        return false;
    }

    int current_target_val = is_promo ? SEE_PIECE_VALUES[promo_pt] : SEE_PIECE_VALUES[piece_type(mover)];
    if (swap - current_target_val >= 0) {
        return true;
    }

    Bitboard occ = pos.all_pieces() ^ square_bb(from_sq);
    if (m.type() == EN_PASSANT) {
        Square ep_sq = make_square(file_of(to_sq), rank_of(from_sq));
        occ ^= square_bb(ep_sq);
    }

    Bitboard diag_sliders = pos.pieces(BISHOP, WHITE) | pos.pieces(BISHOP, BLACK)
                          | pos.pieces(QUEEN, WHITE) | pos.pieces(QUEEN, BLACK);
    Bitboard ortho_sliders = pos.pieces(ROOK, WHITE) | pos.pieces(ROOK, BLACK)
                           | pos.pieces(QUEEN, WHITE) | pos.pieces(QUEEN, BLACK);

    Bitboard attackers =
        (Bitboards::pawn_attacks(BLACK, to_sq) & pos.pieces(PAWN, WHITE)) |
        (Bitboards::pawn_attacks(WHITE, to_sq) & pos.pieces(PAWN, BLACK)) |
        (Bitboards::knight_attacks(to_sq) & (pos.pieces(KNIGHT, WHITE) | pos.pieces(KNIGHT, BLACK))) |
        (Bitboards::bishop_attacks(to_sq, occ) & diag_sliders) |
        (Bitboards::rook_attacks(to_sq, occ) & ortho_sliders) |
        (Bitboards::king_attacks(to_sq) & (pos.pieces(KING, WHITE) | pos.pieces(KING, BLACK)));
    attackers &= occ;

    bool res = true;
    Color side = ~us;
    const bool is_promo_rank = (rank_of(to_sq) == 0 || rank_of(to_sq) == 7);

    while (true) {
        Bitboard my_att = attackers & pos.pieces(side);
        if (!my_att) {
            break;
        }

        Square next_from;
        PieceType lva;
        Bitboard bb;
        if ((bb = my_att & pos.pieces(PAWN, side))) {
            next_from = lsb(bb);
            lva = PAWN;
        } else if ((bb = my_att & pos.pieces(KNIGHT, side))) {
            next_from = lsb(bb);
            lva = KNIGHT;
        } else if ((bb = my_att & pos.pieces(BISHOP, side))) {
            next_from = lsb(bb);
            lva = BISHOP;
        } else if ((bb = my_att & pos.pieces(ROOK, side))) {
            next_from = lsb(bb);
            lva = ROOK;
        } else if ((bb = my_att & pos.pieces(QUEEN, side))) {
            next_from = lsb(bb);
            lva = QUEEN;
        } else {
            if ((attackers & pos.pieces(~side)) != 0ULL) {
                break;
            }
            next_from = lsb(my_att);
            lva = KING;
        }

        const bool sub_promo = (lva == PAWN && is_promo_rank);
        const int pk = current_target_val + (sub_promo ? (SEE_PIECE_VALUES[QUEEN] - SEE_PIECE_VALUES[PAWN]) : 0);
        swap = pk - swap - 1;
        if (swap < 0) {
            break;
        }
        res = !res;
        current_target_val = sub_promo ? SEE_PIECE_VALUES[QUEEN] : SEE_PIECE_VALUES[lva];

        occ ^= square_bb(next_from);
        if (lva == PAWN || lva == BISHOP || lva == QUEEN || lva == KING) {
            attackers |= Bitboards::bishop_attacks(to_sq, occ) & diag_sliders;
        }
        if (lva == ROOK || lva == QUEEN || lva == KING) {
            attackers |= Bitboards::rook_attacks(to_sq, occ) & ortho_sliders;
        }
        attackers &= occ;
        side = ~side;
    }

    return res;
}

inline void SearchEngine::ensure_accumulator(const Position& pos, int ply) {
    auto& acc_stack = *m_acc_stack;
    if (acc_stack[ply].computed[WHITE] && acc_stack[ply].computed[BLACK]) return;

    int k_w = ply;
    while (k_w > 0 && !acc_stack[k_w].computed[WHITE]) {
        const Accumulator& a = acc_stack[k_w];
        if (a.dirty_moving != NO_PIECE && piece_color(a.dirty_moving) == WHITE &&
            NNUE::needs_king_bucket_refresh(a.dirty_moving, a.dirty_move)) {
            k_w = -1;
            break;
        }
        --k_w;
    }

    int k_b = ply;
    while (k_b > 0 && !acc_stack[k_b].computed[BLACK]) {
        const Accumulator& a = acc_stack[k_b];
        if (a.dirty_moving != NO_PIECE && piece_color(a.dirty_moving) == BLACK &&
            NNUE::needs_king_bucket_refresh(a.dirty_moving, a.dirty_move)) {
            k_b = -1;
            break;
        }
        --k_b;
    }

    if (k_w == -1) {
        NNUE::refresh_side_finny(pos, acc_stack[ply], WHITE, *m_finny);
    }
    if (k_b == -1) {
        NNUE::refresh_side_finny(pos, acc_stack[ply], BLACK, *m_finny);
    }

    if (k_w >= 0 && k_b >= 0 && k_w == k_b) {
        for (int p = k_w + 1; p <= ply; ++p) {
            Accumulator& dst = acc_stack[p];
            const Accumulator& src = acc_stack[p - 1];
            if (dst.dirty_moving == NO_PIECE) {
                NNUE::copy_active(dst, src);
            } else {
                NNUE::apply_lazy_move(dst, src, dst.dirty_move, dst.dirty_moving, dst.dirty_captured);
            }
        }
    } else {
        if (k_w >= 0) {
            for (int p = k_w + 1; p <= ply; ++p) {
                Accumulator& dst = acc_stack[p];
                const Accumulator& src = acc_stack[p - 1];
                NNUE::apply_lazy_move_side(dst, src, WHITE, dst.dirty_move, dst.dirty_moving, dst.dirty_captured);
            }
        }
        if (k_b >= 0) {
            for (int p = k_b + 1; p <= ply; ++p) {
                Accumulator& dst = acc_stack[p];
                const Accumulator& src = acc_stack[p - 1];
                NNUE::apply_lazy_move_side(dst, src, BLACK, dst.dirty_move, dst.dirty_moving, dst.dirty_captured);
            }
        }
    }
}

inline void SearchEngine::push_lazy_acc(const Position&, int ply, Move m, Piece mover, Piece captured) {
    if (!m_use_nnue || !NNUE::is_loaded() || ply + 1 >= MAX_PLY) return;
    Accumulator& next_acc = (*m_acc_stack)[ply + 1];
    next_acc.computed[WHITE] = false;
    next_acc.computed[BLACK] = false;
    next_acc.dirty_move = m;
    next_acc.dirty_moving = mover;
    next_acc.dirty_captured = captured;
}

int SearchEngine::evaluate_nnue_node(const Position& pos, int ply) {
    Bitboard w_all = pos.pieces(WHITE);
    Bitboard b_all = pos.pieces(BLACK);
    if ((b_all & (b_all - 1)) == 0 && (w_all & (w_all - 1)) != 0) {
        bool w_elem_win = pos.pieces(QUEEN, WHITE) || pos.pieces(ROOK, WHITE) ||
                          popcount(pos.pieces(BISHOP, WHITE)) >= 2 ||
                          (pos.pieces(BISHOP, WHITE) && pos.pieces(KNIGHT, WHITE));
        if (w_elem_win) {
            int w_mat = 100 * popcount(pos.pieces(PAWN, WHITE))
                      + 320 * popcount(pos.pieces(KNIGHT, WHITE))
                      + 340 * popcount(pos.pieces(BISHOP, WHITE))
                      + 500 * popcount(pos.pieces(ROOK, WHITE))
                      + 950 * popcount(pos.pieces(QUEEN, WHITE));
            int bk = static_cast<int>(pos.king_square(BLACK));
            int wk = static_cast<int>(pos.king_square(WHITE));
            int bk_f = bk & 7, bk_r = bk >> 3;
            int wk_f = wk & 7, wk_r = wk >> 3;
            int center_dist = std::max(std::abs(2 * bk_f - 7), std::abs(2 * bk_r - 7));
            int king_dist = std::max(std::abs(wk_f - bk_f), std::abs(wk_r - bk_r));
            int sc = 1500 + w_mat + center_dist * 45 + (7 - king_dist) * 35;
            return (pos.turn() == WHITE) ? sc : -sc;
        }
    } else if ((w_all & (w_all - 1)) == 0 && (b_all & (b_all - 1)) != 0) {
        bool b_elem_win = pos.pieces(QUEEN, BLACK) || pos.pieces(ROOK, BLACK) ||
                          popcount(pos.pieces(BISHOP, BLACK)) >= 2 ||
                          (pos.pieces(BISHOP, BLACK) && pos.pieces(KNIGHT, BLACK));
        if (b_elem_win) {
            int b_mat = 100 * popcount(pos.pieces(PAWN, BLACK))
                      + 320 * popcount(pos.pieces(KNIGHT, BLACK))
                      + 340 * popcount(pos.pieces(BISHOP, BLACK))
                      + 500 * popcount(pos.pieces(ROOK, BLACK))
                      + 950 * popcount(pos.pieces(QUEEN, BLACK));
            int wk = static_cast<int>(pos.king_square(WHITE));
            int bk = static_cast<int>(pos.king_square(BLACK));
            int wk_f = wk & 7, wk_r = wk >> 3;
            int bk_f = bk & 7, bk_r = bk >> 3;
            int center_dist = std::max(std::abs(2 * wk_f - 7), std::abs(2 * wk_r - 7));
            int king_dist = std::max(std::abs(wk_f - bk_f), std::abs(wk_r - bk_r));
            int sc = 1500 + b_mat + center_dist * 45 + (7 - king_dist) * 35;
            return (pos.turn() == BLACK) ? sc : -sc;
        }
    }

    ensure_accumulator(pos, ply);
    Bitboard occ = w_all | b_all;
    return NNUE::evaluate((*m_acc_stack)[ply], pos.turn(), popcount(occ));
}

int SearchEngine::quiescence(Position& pos, int alpha, int beta, int ply, int qply, int8_t known_in_check) {
    if (check_limits()) return 0;
    m_nodes++;

    if (ply > 0 && (pos.is_repetition_draw(ply) || pos.is_insufficient_material())) {
        return 0;
    }

    if (ply >= MAX_PLY - 1 || ply >= 64) {
        int safe_ply = std::min(ply, MAX_PLY - 1);
        if (m_use_nnue && NNUE::is_loaded()) {
            return evaluate_nnue_node(pos, safe_ply);
        }
        return ClassicalEval::evaluate(pos);
    }

    bool in_check = (known_in_check >= 0) ? (known_in_check != 0) : pos.is_check();
    if (!in_check && pos.halfmove_clock() >= 100) {
        return 0;
    }

    uint64_t key = pos.hash();
    int orig_alpha = alpha;
    TTEntry q_tt_entry;
    int q_tt_val = 0;
    Move q_tt_move;
    bool q_tt_hit = false;
    if (m_tt) {
        q_tt_hit = m_tt->probe_entry(key, q_tt_entry, q_tt_val, ply);
        if (q_tt_hit) {
            q_tt_move = q_tt_entry.best_move;
            if (q_tt_entry.flag == FLAG_EXACT ||
                (q_tt_entry.flag == FLAG_LOWERBOUND && q_tt_val >= beta) ||
                (q_tt_entry.flag == FLAG_UPPERBOUND && q_tt_val <= alpha)) {
                return q_tt_val;
            }
        }
    }

    Color us = pos.turn();

    if (in_check) {
        Move evasions[256];
        int num_evasions = pos.generate_legal_moves_buf(evasions, false);
        if (num_evasions == 0) {
            return -MATE_SCORE + ply;
        }
        if (pos.halfmove_clock() >= 100) {
            return 0;
        }

        Square opp_k = pos.king_square(~us);
        Bitboard occ_all = pos.all_pieces();
        Bitboard b_chk = Bitboards::bishop_attacks(opp_k, occ_all);
        Bitboard r_chk = Bitboards::rook_attacks(opp_k, occ_all);
        const Bitboard check_sq[7] = {
            0ULL,
            Bitboards::pawn_attacks(~us, opp_k),
            Bitboards::knight_attacks(opp_k),
            b_chk,
            r_chk,
            b_chk | r_chk,
            0ULL
        };

        bool has_tt_first = false;
        if (!q_tt_move.is_null()) {
            for (int i = 0; i < num_evasions; ++i) {
                if (evasions[i] == q_tt_move) {
                    std::swap(evasions[0], evasions[i]);
                    has_tt_first = true;
                    break;
                }
            }
        }
        int ev_scores[256];
        uint8_t ev_needs_see[256];
        bool ev_scored = false;
        Bitboard ev_threats = 0ULL;
        ContHistPtrs ev_ch;

        int best_score = -INF;
        Move best_move;
        UndoInfo undo;
        for (int i = 0; i < num_evasions; ++i) {
            Move m;
            if (i == 0 && has_tt_first) {
                m = evasions[0];
            } else {
                if (!ev_scored) {
                    ev_threats = enemy_pawn_attacks_bb(pos, us);
                    ev_ch = get_cont_hist_ptrs(pos, ply);
                    for (int k = i; k < num_evasions; ++k) {
                        ev_scores[k] = score_move_fast(pos, evasions[k], ply, check_sq, ev_threats, ev_ch, ev_needs_see[k]);
                        if (ev_needs_see[k] == 3) ev_needs_see[k] = 0;
                    }
                    ev_scored = true;
                }
                m = pick_next_move(pos, evasions, ev_scores, ev_needs_see, i, num_evasions, ply, ev_threats, ev_ch);
            }

            if (is_stopped()) return 0;

            Piece mover = pos.piece_at(m.from());
            Piece cap = pos.piece_at(m.to());
            m_move_stack[ply] = m;
            m_piece_stack[ply] = mover;
            push_lazy_acc(pos, ply, m, mover, cap);

            pos.make_move(m, undo);
            if (m_tt) m_tt->prefetch(pos.hash());
            int score = -quiescence(pos, -beta, -alpha, ply + 1, qply + 1);
            pos.unmake_move(m, undo);

            if (is_stopped()) return 0;
            if (score > best_score) {
                best_score = score;
                best_move = m;
                if (score > alpha) {
                    alpha = score;
                    if (score >= beta) {
                        if (m_tt) m_tt->store(key, 0, FLAG_LOWERBOUND, best_score, best_move, ply);
                        return best_score;
                    }
                }
            }
        }
        if (m_tt && !is_stopped()) {
            uint8_t flag = (best_score <= orig_alpha) ? FLAG_UPPERBOUND : FLAG_EXACT;
            m_tt->store(key, 0, flag, best_score, best_move, ply);
        }
        return best_score;
    }

    int raw_stand_pat = VALUE_NONE;
    int stand_pat = 0;
    if (m_use_nnue && NNUE::is_loaded()) {
        if (q_tt_hit && q_tt_entry.static_eval != VALUE_NONE) {
            raw_stand_pat = q_tt_entry.static_eval;
        } else {
            raw_stand_pat = evaluate_nnue_node(pos, ply);
        }
        stand_pat = raw_stand_pat;
        if (pos.halfmove_clock() >= 40) {
            stand_pat = (stand_pat * (200 - std::min(100, static_cast<int>(pos.halfmove_clock())))) / 200;
        }
        if (std::abs(raw_stand_pat) < 3000) {
            int cont_c = 0;
            if (ply >= 2 && ply < 128) {
                Move pm1 = m_move_stack[ply - 1];
                Piece pp1 = m_piece_stack[ply - 1];
                Move pm2 = m_move_stack[ply - 2];
                Piece pp2 = m_piece_stack[ply - 2];
                if (!pm1.is_null() && pp1 != NO_PIECE && !pm2.is_null() && pp2 != NO_PIECE) {
                    int c_idx = cont_piece_sq(pp2, pm2.to()) * CONT_STRIDE + cont_piece_sq(pp1, pm1.to());
                    cont_c = m_cont_corrhist[c_idx];
                }
            }
            int corr_q = (static_cast<int>(m_pawn_corrhist[us][compute_pawn_corr_index(pos)])
                        + static_cast<int>(m_nonpawn_corrhist[us][WHITE][compute_nonpawn_corr_index(pos, WHITE)])
                        + static_cast<int>(m_nonpawn_corrhist[us][BLACK][compute_nonpawn_corr_index(pos, BLACK)])
                        + static_cast<int>(m_minor_corrhist[us][compute_minor_corr_index(pos)])
                        + static_cast<int>(m_major_corrhist[us][compute_major_corr_index(pos)])
                        + cont_c) / 256;
            stand_pat = std::clamp(stand_pat + std::clamp(corr_q, -256, 256), -TB_WIN_IN_MAX_PLY + 1, TB_WIN_IN_MAX_PLY - 1);
        }
    } else if (m_evaluator && m_evaluator->is_loaded() && (m_policy == POLICY_FIXED_T1 || m_policy == POLICY_EGS)) {
        stand_pat = m_evaluator->evaluate(pos);
        if (m_policy == POLICY_EGS) {
            auto tv = TacticalDetector::detect(pos);
            if (tv.is_volatile_egs && (!m_has_time_limit || std::chrono::high_resolution_clock::now() < m_deadline)) {
                stand_pat = TacticalVerifier::verify(pos, stand_pat, m_tt, 4, 40, m_has_time_limit ? &m_deadline : nullptr);
            }
        }
        raw_stand_pat = stand_pat;
    } else {
        stand_pat = ClassicalEval::evaluate(pos);
        raw_stand_pat = stand_pat;
    }

    int best_score = stand_pat;
    if (q_tt_hit && std::abs(q_tt_val) < TB_WIN_IN_MAX_PLY) {
        if (q_tt_entry.flag == FLAG_EXACT ||
            (q_tt_entry.flag == FLAG_LOWERBOUND && q_tt_val > best_score) ||
            (q_tt_entry.flag == FLAG_UPPERBOUND && q_tt_val < best_score)) {
            best_score = q_tt_val;
        }
    }

    if (best_score >= beta) return best_score;
    if (best_score > alpha) alpha = best_score;

    // Delta pruning margin: 900 cp (Queen value), +800 cp if we have a pawn on 7th rank that could promote
    Bitboard promo_rank = (us == WHITE) ? 0x00FF000000000000ULL : 0x000000000000FF00ULL;
    int big_delta = 900 + ((pos.pieces(PAWN, us) & promo_rank) ? 800 : 0);
    if (alpha < TB_WIN_IN_MAX_PLY && stand_pat < alpha - big_delta) {
        return alpha;
    }

    Move q_moves[256];
    int num_q_moves = pos.generate_legal_moves_buf(q_moves, true);
    if (qply == 0) {
        num_q_moves += pos.generate_quiet_checks_buf(q_moves + num_q_moves, true);
    }
    if (num_q_moves == 0) {
        if (m_tt && !is_stopped()) {
            uint8_t flag = (best_score <= orig_alpha) ? FLAG_UPPERBOUND : FLAG_EXACT;
            m_tt->store(key, 0, flag, best_score, Move(), ply, false, raw_stand_pat);
        }
        return best_score;
    }

    Square opp_k = pos.king_square(~us);
    Bitboard occ_all = pos.all_pieces();
    Bitboard b_chk = Bitboards::bishop_attacks(opp_k, occ_all);
    Bitboard r_chk = Bitboards::rook_attacks(opp_k, occ_all);
    const Bitboard check_sq[7] = {
        0ULL,
        Bitboards::pawn_attacks(~us, opp_k),
        Bitboards::knight_attacks(opp_k),
        b_chk,
        r_chk,
        b_chk | r_chk,
        0ULL
    };

    bool has_tt_first = false;
    if (!q_tt_move.is_null()) {
        for (int i = 0; i < num_q_moves; ++i) {
            if (q_moves[i] == q_tt_move) {
                std::swap(q_moves[0], q_moves[i]);
                has_tt_first = true;
                break;
            }
        }
    }
    int q_scores[256];
    uint8_t q_needs_see[256];
    bool q_scored = false;
    Bitboard q_threats = 0ULL;
    ContHistPtrs q_ch;

    Move best_move;
    int q_moves_searched = 0;
    UndoInfo undo;
    for (int i = 0; i < num_q_moves; ++i) {
        Move m;
        if (i == 0 && has_tt_first) {
            m = q_moves[0];
            if (m_use_see && !see_ge(pos, m, 0)) {
                continue;
            }
        } else {
            if (!q_scored) {
                q_threats = enemy_pawn_attacks_bb(pos, us);
                q_ch = get_cont_hist_ptrs(pos, ply);
                for (int k = i; k < num_q_moves; ++k) {
                    q_scores[k] = score_move_fast(pos, q_moves[k], ply, check_sq, q_threats, q_ch, q_needs_see[k]);
                    if (q_needs_see[k] == 3) q_needs_see[k] = 0; // Keep QSearch strictly at SEE >= 0
                }
                q_scored = true;
            }
            m = pick_next_move(pos, q_moves, q_scores, q_needs_see, i, num_q_moves, ply, q_threats, q_ch);
            // Since pick_next_move selects the max remaining score, < 940000 means all remaining moves failed SEE >= 0
            if (q_scores[i] < 940000) {
                break;
            }
        }

        if (is_stopped()) return 0;

        Piece mover = pos.piece_at(m.from());
        Piece cap = pos.piece_at(m.to());

        // QSearch per-move futility pruning (never prune at qply 0, promotions, checks, or the first searched move)
        if (!in_check && qply >= 1 && q_moves_searched > 0 && m.type() != PROMOTION && std::abs(orig_alpha) < TB_WIN_IN_MAX_PLY) {
            PieceType victim = (m.type() == EN_PASSANT) ? PAWN : piece_type(cap);
            if (victim != NO_PIECE_TYPE && (check_sq[piece_type(mover)] & square_bb(m.to())) == 0) {
                if (stand_pat + SEE_PIECE_VALUES[victim] + 300 <= orig_alpha) {
                    continue;
                }
            }
        }
        q_moves_searched++;

        m_move_stack[ply] = m;
        m_piece_stack[ply] = mover;
        push_lazy_acc(pos, ply, m, mover, cap);

        pos.make_move(m, undo);
        if (m_tt) m_tt->prefetch(pos.hash());
        int score = -quiescence(pos, -beta, -alpha, ply + 1, qply + 1);
        pos.unmake_move(m, undo);

        if (is_stopped()) return 0;
        if (score > best_score) {
            best_score = score;
            best_move = m;
            if (score > alpha) {
                alpha = score;
                if (score >= beta) {
                    if (m_tt) m_tt->store(key, 0, FLAG_LOWERBOUND, best_score, best_move, ply, false, raw_stand_pat);
                    return best_score;
                }
            }
        }
    }

    if (m_tt && !is_stopped()) {
        uint8_t flag = (best_score <= orig_alpha) ? FLAG_UPPERBOUND : FLAG_EXACT;
        m_tt->store(key, 0, flag, best_score, best_move, ply, false, raw_stand_pat);
    }

    return best_score;
}

int SearchEngine::negamax(Position& pos, int depth, int alpha, int beta, int ply, bool is_pv_node, bool allow_null, Move excluded_move, bool cut_node, int8_t known_in_check) {
    if (check_limits()) return 0;

    if (ply > 0 && (pos.is_repetition_draw(ply) || pos.is_insufficient_material())) {
        return 0;
    }

    if (ply >= MAX_PLY - 1) {
        if (m_use_nnue && NNUE::is_loaded()) {
            return evaluate_nnue_node(pos, MAX_PLY - 1);
        }
        return ClassicalEval::evaluate(pos);
    }

    // Mate Distance Pruning
    if (ply > 0) {
        alpha = std::max(alpha, -MATE_SCORE + ply);
        beta = std::min(beta, MATE_SCORE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    bool in_check = (known_in_check >= 0) ? (known_in_check != 0) : pos.is_check();
    if (!in_check && pos.halfmove_clock() >= 100) {
        return 0;
    }

    // Check Extension: extend search depth by 1 ply when in check
    if (in_check && ply < 64) {
        depth++;
    }

    if (depth <= 0) {
        return quiescence(pos, alpha, beta, ply, 0, in_check ? 1 : 0);
    }

    m_nodes++;

    // TT Probe
    uint64_t key = pos.hash();
    TTEntry tt_entry;
    int tt_val = 0;
    Move tt_move;
    bool tt_hit = false;
    if (m_tt && excluded_move.is_null()) {
        tt_hit = m_tt->probe_entry(key, tt_entry, tt_val, ply);
        if (tt_hit) {
            tt_move = tt_entry.best_move;
            if (!is_pv_node && tt_entry.depth >= depth) {
                if (tt_entry.flag == FLAG_EXACT ||
                    (tt_entry.flag == FLAG_LOWERBOUND && tt_val >= beta) ||
                    (tt_entry.flag == FLAG_UPPERBOUND && tt_val <= alpha)) {
                    // Reward quiet TT cutoff move in history tables
                    if (tt_val >= beta && !tt_move.is_null() &&
                        tt_move.type() != PROMOTION && tt_move.type() != EN_PASSANT &&
                        pos.piece_at(tt_move.to()) == NO_PIECE) {
                        Piece tm_mover = pos.piece_at(tt_move.from());
                        Color c = pos.turn();
                        if (tm_mover != NO_PIECE && piece_color(tm_mover) == c) {
                            int tt_bonus = std::min(1000, depth * depth * 10);
                            Bitboard ep_threats = enemy_pawn_attacks_bb(pos, c);
                            int fa = (ep_threats & square_bb(tt_move.from())) ? 1 : 0;
                            int ta = (ep_threats & square_bb(tt_move.to())) ? 1 : 0;
                            apply_history_gravity(m_history[c][tt_move.from()][tt_move.to()][fa][ta], tt_bonus);
                            int16_t* pawn_h_row = m_pawn_history.data() + compute_pawn_hist_index(pos) * CONT_STRIDE;
                            apply_history_gravity(pawn_h_row[cont_piece_sq(tm_mover, tt_move.to())], tt_bonus);
                            update_cont_history(ply, tm_mover, tt_move.to(), tt_bonus);
                        }
                    }
                    return tt_val;
                }
            }
        }
    }
    bool tt_pv = is_pv_node || (tt_hit && tt_entry.tt_pv);

    // In-search Syzygy WDL Probing (active when SyzygyPath is loaded and TB_LARGEST > 0)
    // Gate leaf probing by remaining depth (d>=2 for <=5pc, d>=3 for 6+pc) to avoid disk I/O bottlenecks
    int tb_min_score = -INF;
    int tb_max_score = INF;
    int tb_pieces = (TB_LARGEST > 0) ? popcount(pos.all_pieces()) : 32;
    if (ply > 0 && excluded_move.is_null() && TB_LARGEST > 0 &&
        pos.halfmove_clock() == 0 && pos.castling_rights() == 0 &&
        tb_pieces <= TB_LARGEST && depth >= ((tb_pieces >= 6) ? 3 : 2)) {
        unsigned ep_sq = (pos.ep_square() < 0) ? 0U : static_cast<unsigned>(pos.ep_square());
        unsigned wdl = tb_probe_wdl(
            pos.pieces(WHITE), pos.pieces(BLACK),
            pos.pieces(KING, WHITE) | pos.pieces(KING, BLACK),
            pos.pieces(QUEEN, WHITE) | pos.pieces(QUEEN, BLACK),
            pos.pieces(ROOK, WHITE) | pos.pieces(ROOK, BLACK),
            pos.pieces(BISHOP, WHITE) | pos.pieces(BISHOP, BLACK),
            pos.pieces(KNIGHT, WHITE) | pos.pieces(KNIGHT, BLACK),
            pos.pieces(PAWN, WHITE) | pos.pieces(PAWN, BLACK),
            ep_sq, pos.turn() == WHITE
        );
        if (wdl != TB_RESULT_FAILED) {
            int tb_score = 0;
            uint8_t tb_flag = FLAG_EXACT;
            if (wdl == TB_WIN) {
                tb_score = TB_WIN_SCORE - ply;
                tb_flag = FLAG_LOWERBOUND;
            } else if (wdl == TB_LOSS) {
                tb_score = -TB_WIN_SCORE + ply;
                tb_flag = FLAG_UPPERBOUND;
            } else {
                tb_score = 0;
                tb_flag = FLAG_EXACT;
            }
            if (tb_flag == FLAG_EXACT ||
                (tb_flag == FLAG_LOWERBOUND && tb_score >= beta) ||
                (tb_flag == FLAG_UPPERBOUND && tb_score <= alpha)) {
                if (m_tt) {
                    m_tt->store(key, std::min(126, depth + 6), tb_flag, tb_score, Move(), ply, tt_pv);
                }
                return tb_score;
            }
            if (is_pv_node) {
                if (tb_flag == FLAG_LOWERBOUND) {
                    tb_min_score = tb_score;
                } else if (tb_flag == FLAG_UPPERBOUND) {
                    tb_max_score = tb_score;
                }
            }
        }
    }

    // Internal Iterative Reductions (IIR): reduce depth when searching a node with no TT move
    if (depth >= 4 && tt_move.is_null() && !in_check && excluded_move.is_null()) {
        depth--;
    }

    // Static evaluation + Pawn/Non-Pawn/Minor/Major/Cont Correction History + TT score refinement
    Color us = pos.turn();
    uint32_t pawn_corr_idx = compute_pawn_corr_index(pos);
    uint32_t w_np_idx = compute_nonpawn_corr_index(pos, WHITE);
    uint32_t b_np_idx = compute_nonpawn_corr_index(pos, BLACK);
    uint32_t minor_corr_idx = compute_minor_corr_index(pos);
    uint32_t major_corr_idx = compute_major_corr_index(pos);
    int cont_corr_idx = -1;
    if (ply >= 2 && ply < 128) {
        Move pm1 = m_move_stack[ply - 1];
        Piece pp1 = m_piece_stack[ply - 1];
        Move pm2 = m_move_stack[ply - 2];
        Piece pp2 = m_piece_stack[ply - 2];
        if (!pm1.is_null() && pp1 != NO_PIECE && !pm2.is_null() && pp2 != NO_PIECE) {
            cont_corr_idx = cont_piece_sq(pp2, pm2.to()) * CONT_STRIDE + cont_piece_sq(pp1, pm1.to());
        }
    }
    int raw_static_eval = 0;
    int static_eval = VALUE_NONE;
    int eval = 0;
    bool has_static_eval = false;
    if (!in_check) {
        if (tt_hit && tt_entry.static_eval != VALUE_NONE) {
            raw_static_eval = tt_entry.static_eval;
        } else if (m_use_nnue && NNUE::is_loaded()) {
            raw_static_eval = evaluate_nnue_node(pos, ply);
        } else {
            raw_static_eval = ClassicalEval::evaluate(pos);
        }
        static_eval = raw_static_eval;
        if (pos.halfmove_clock() >= 40) {
            static_eval = (static_eval * (200 - std::min(100, static_cast<int>(pos.halfmove_clock())))) / 200;
        }
        if (std::abs(raw_static_eval) < 3000) {
            int corr_val = (static_cast<int>(m_pawn_corrhist[us][pawn_corr_idx])
                          + static_cast<int>(m_nonpawn_corrhist[us][WHITE][w_np_idx])
                          + static_cast<int>(m_nonpawn_corrhist[us][BLACK][b_np_idx])
                          + static_cast<int>(m_minor_corrhist[us][minor_corr_idx])
                          + static_cast<int>(m_major_corrhist[us][major_corr_idx])
                          + (cont_corr_idx >= 0 ? static_cast<int>(m_cont_corrhist[cont_corr_idx]) : 0)) / 256;
            static_eval = std::clamp(static_eval + std::clamp(corr_val, -256, 256), -TB_WIN_IN_MAX_PLY + 1, TB_WIN_IN_MAX_PLY - 1);
        }
        eval = static_eval;
        if (tt_hit && std::abs(tt_val) < TB_WIN_IN_MAX_PLY) {
            if (tt_entry.flag == FLAG_EXACT ||
                (tt_entry.flag == FLAG_LOWERBOUND && tt_val > eval) ||
                (tt_entry.flag == FLAG_UPPERBOUND && tt_val < eval)) {
                eval = tt_val;
            }
        }
        has_static_eval = true;
    }
    m_static_eval_stack[ply] = static_eval;

    // Prior-move eval-delta quiet history update: reward/penalize opponent's quiet move based on static eval swing
    if (has_static_eval && excluded_move.is_null() && ply > 0 && ply < 128 &&
        m_static_eval_stack[ply - 1] != VALUE_NONE &&
        m_quiet_hist_ptr_stack[ply - 1] != nullptr) {
        int eval_gain = -(m_static_eval_stack[ply - 1] + static_eval);
        if (eval_gain > 10 || eval_gain < -20) {
            int e_bonus = std::clamp(eval_gain * 4, -256, 400);
            apply_history_gravity(*m_quiet_hist_ptr_stack[ply - 1], e_bonus);
        }
    }

    bool improving = false;
    if (has_static_eval) {
        if (ply >= 2 && m_static_eval_stack[ply - 2] != VALUE_NONE) {
            improving = (static_eval > m_static_eval_stack[ply - 2]);
        } else if (ply >= 4 && m_static_eval_stack[ply - 4] != VALUE_NONE) {
            improving = (static_eval > m_static_eval_stack[ply - 4]);
        }
    }

    // Razoring at shallow depth
    if (!is_pv_node && !in_check && excluded_move.is_null() && depth <= 2 && has_static_eval && std::abs(alpha) < TB_WIN_IN_MAX_PLY) {
        if (eval + m_tune.razor_margin * depth <= alpha) {
            int r_score = quiescence(pos, alpha, beta, ply, 0, 0);
            if (r_score <= alpha) return r_score;
        }
    }

    // Reverse Futility Pruning (Static Null-Move Pruning) - allowed on NMP child nodes, skipped at NMP verification root
    if (ply != m_nmp_verif_ply && !is_pv_node && !in_check && excluded_move.is_null() && depth <= 6 && has_static_eval && std::abs(beta) < TB_WIN_IN_MAX_PLY) {
        int rfp_margin = (improving ? m_tune.rfp_improving : m_tune.rfp_non_improving) * depth;
        if (eval - rfp_margin >= beta) {
            return eval;
        }
    }

    // Null-Move Pruning (NMP)
    if (allow_null && !is_pv_node && !in_check && excluded_move.is_null() && depth >= 3 && has_static_eval && eval >= beta && pos.has_non_pawn_material(us)) {
        int R = 3 + depth / 4 + std::min(3, (eval - beta) / std::max(1, m_tune.nmp_divisor)) + (improving ? 0 : 1);
        int nmp_depth = std::max(0, depth - 1 - R);
        UndoInfo undo;
        if (m_use_nnue && NNUE::is_loaded() && ply + 1 < MAX_PLY) {
            Accumulator& next_acc = (*m_acc_stack)[ply + 1];
            next_acc.computed[WHITE] = false;
            next_acc.computed[BLACK] = false;
            next_acc.dirty_move = Move();
            next_acc.dirty_moving = NO_PIECE;
            next_acc.dirty_captured = NO_PIECE;
        }
        m_move_stack[ply] = Move();
        m_piece_stack[ply] = NO_PIECE;
        if (ply < 128) m_quiet_hist_ptr_stack[ply] = nullptr;
        if (ply + 1 < 128) m_double_ext_stack[ply + 1] = m_double_ext_stack[ply];
        pos.make_null_move(undo);
        if (m_tt) m_tt->prefetch(pos.hash());
        int null_score = -negamax(pos, nmp_depth, -beta, -beta + 1, ply + 1, false, false, Move(), !cut_node, 0);
        pos.unmake_null_move(undo);

        if (is_stopped()) return 0;
        if (null_score >= beta) {
            if (null_score >= TB_WIN_IN_MAX_PLY) null_score = beta;
            if (depth < 12 || nmp_depth <= 0) {
                return null_score;
            }
            int prev_verif = m_nmp_verif_ply;
            m_nmp_verif_ply = ply;
            int v_score = negamax(pos, nmp_depth, beta - 1, beta, ply, false, false, Move(), false, 0);
            m_nmp_verif_ply = prev_verif;
            m_static_eval_stack[ply] = static_eval;
            if (is_stopped()) return 0;
            if (v_score >= beta) {
                return null_score;
            }
        }
    }

    // ProbCut: shallow tactical verification search BEFORE full move generation
    if (!is_pv_node && !in_check && excluded_move.is_null() && depth >= 5 && has_static_eval && std::abs(beta) < TB_WIN_IN_MAX_PLY) {
        int probcut_beta = std::min(TB_WIN_IN_MAX_PLY - 1, beta + 185 - 45 * (improving ? 1 : 0));
        if (!(tt_hit && tt_entry.depth >= depth - 3 && tt_val != VALUE_NONE && tt_val < probcut_beta && tt_entry.flag != FLAG_LOWERBOUND)) {
            int pc_see_thresh = std::max(0, probcut_beta - static_eval);
            Color them = ~us;
            int max_victim_val = 0;
            if (pos.pieces(QUEEN, them)) max_victim_val = VICTIM_SCORES[QUEEN];
            else if (pos.pieces(ROOK, them)) max_victim_val = VICTIM_SCORES[ROOK];
            else if (pos.pieces(BISHOP, them) | pos.pieces(KNIGHT, them)) max_victim_val = VICTIM_SCORES[BISHOP];
            else if (pos.pieces(PAWN, them)) max_victim_val = VICTIM_SCORES[PAWN];
            Bitboard promo_rank = (us == WHITE) ? 0x00FF000000000000ULL : 0x000000000000FF00ULL;
            if (pos.pieces(PAWN, us) & promo_rank) {
                max_victim_val = std::max(max_victim_val, VICTIM_SCORES[QUEEN] - VICTIM_SCORES[PAWN] + max_victim_val);
            }
            if (static_eval + max_victim_val >= probcut_beta) {
                Move pc_moves[128];
                int pc_scores[128];
                int num_pc_raw = pos.generate_legal_moves_buf(pc_moves, true);
                int num_pc = 0;
                for (int i = 0; i < num_pc_raw && num_pc < 128; ++i) {
                    Move pm = pc_moves[i];
                    Piece target_p = pos.piece_at(pm.to());
                    bool is_cap = (target_p != NO_PIECE || pm.type() == EN_PASSANT);
                    PieceType victim_t = (pm.type() == EN_PASSANT) ? PAWN : ((target_p != NO_PIECE) ? piece_type(target_p) : NO_PIECE_TYPE);
                    int max_gain = is_cap ? VICTIM_SCORES[victim_t] : 0;
                    if (pm.type() == PROMOTION) {
                        max_gain += VICTIM_SCORES[QUEEN] - VICTIM_SCORES[PAWN];
                    }
                    if (max_gain < pc_see_thresh) continue;

                    pc_moves[num_pc] = pm;
                    if (pm == tt_move) {
                        pc_scores[num_pc] = 20000000;
                    } else {
                        Piece mover_p = pos.piece_at(pm.from());
                        int mvv = (is_cap ? VICTIM_SCORES[victim_t] * 10 : 0) - VICTIM_SCORES[piece_type(mover_p)];
                        int ch = is_cap ? (m_cap_history[static_cast<int>(mover_p) & 15][pm.to()][static_cast<int>(victim_t) & 7] / 16) : 0;
                        pc_scores[num_pc] = ((pm.type() == PROMOTION) ? 9000000 : 2000000) + mvv + ch;
                    }
                    num_pc++;
                }
                UndoInfo pc_undo;
                for (int i = 0; i < num_pc; ++i) {
                    int best_j = i;
                    for (int j = i + 1; j < num_pc; ++j) {
                        if (pc_scores[j] > pc_scores[best_j]) best_j = j;
                    }
                    if (best_j != i) {
                        std::swap(pc_moves[i], pc_moves[best_j]);
                        std::swap(pc_scores[i], pc_scores[best_j]);
                    }
                    Move pm = pc_moves[i];
                    if (m_use_see && !see_ge(pos, pm, pc_see_thresh)) {
                        continue;
                    }
                    Piece pc_mover = pos.piece_at(pm.from());
                    Piece pc_target = pos.piece_at(pm.to());
                    push_lazy_acc(pos, ply, pm, pc_mover, pc_target);
                    if (ply < 128) {
                        m_move_stack[ply] = pm;
                        m_piece_stack[ply] = pc_mover;
                        m_quiet_hist_ptr_stack[ply] = nullptr;
                    }
                    if (ply + 1 < 128) {
                        m_double_ext_stack[ply + 1] = m_double_ext_stack[ply];
                    }
                    pos.make_move(pm, pc_undo);
                    if (m_tt) m_tt->prefetch(pos.hash());

                    int pc_val = -quiescence(pos, -probcut_beta, -probcut_beta + 1, ply + 1, 0);
                    if (pc_val >= probcut_beta && !is_stopped()) {
                        pc_val = -negamax(pos, depth - 4, -probcut_beta, -probcut_beta + 1, ply + 1, false, true, Move(), !cut_node);
                    }
                    pos.unmake_move(pm, pc_undo);
                    m_static_eval_stack[ply] = static_eval;

                    if (is_stopped()) return 0;
                    if (pc_val >= probcut_beta) {
                        if (m_tt) {
                            Move store_m = tt_move.is_null() ? pm : tt_move;
                            m_tt->store(key, depth - 3, FLAG_LOWERBOUND, pc_val, store_m, ply, tt_pv, raw_static_eval);
                        }
                        return pc_val;
                    }
                }
            }
        }
    }

    const Square opp_k = pos.king_square(~us);
    const Bitboard occ_all = pos.all_pieces();
    const Bitboard rq_us = pos.pieces(ROOK, us) | pos.pieces(QUEEN, us);
    const Bitboard bq_us = pos.pieces(BISHOP, us) | pos.pieces(QUEEN, us);
    Bitboard check_sq[7] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    Bitboard dc_candidates = 0ULL;
    bool check_info_ready = false;

    auto ensure_check_info = [&]() {
        if (check_info_ready) return;
        check_info_ready = true;
        Bitboard b_chk = Bitboards::bishop_attacks(opp_k, occ_all);
        Bitboard r_chk = Bitboards::rook_attacks(opp_k, occ_all);
        check_sq[PAWN]   = Bitboards::pawn_attacks(~us, opp_k);
        check_sq[KNIGHT] = Bitboards::knight_attacks(opp_k);
        check_sq[BISHOP] = b_chk;
        check_sq[ROOK]   = r_chk;
        check_sq[QUEEN]  = b_chk | r_chk;

        Bitboard snipers = (rq_us ? (Bitboards::rook_attacks(opp_k, 0ULL) & rq_us) : 0ULL)
                         | (bq_us ? (Bitboards::bishop_attacks(opp_k, 0ULL) & bq_us) : 0ULL);
        while (snipers) {
            Square s_sq = pop_lsb(snipers);
            Bitboard b = Bitboards::between_bb(opp_k, s_sq) & occ_all;
            if (b && !(b & (b - 1))) {
                dc_candidates |= (b & pos.pieces(us));
            }
        }
    };

    const Bitboard enemy_pawn_threats = enemy_pawn_attacks_bb(pos, us);
    const ContHistPtrs ch_ptrs = get_cont_hist_ptrs(pos, ply);

    Move moves[256];
    int move_scores[256];
    uint8_t move_needs_see[256];
    Move bad_caps[128];
    int bad_cap_scores[128];
    int num_bad_caps = 0;
    int bad_cap_idx = 0;

    enum PickStage : uint8_t {
        PICK_EVASION_TT = 0,
        PICK_EVASIONS,
        PICK_TT,
        PICK_GEN_CAPS,
        PICK_GOOD_CAPS,
        PICK_REFUTATIONS,
        PICK_GEN_QUIETS,
        PICK_QUIETS,
        PICK_BAD_CAPS,
        PICK_DONE
    };

    int move_count = 0;
    int move_idx = 0;
    bool evasion_scored = false;
    bool had_any_legal_move = !excluded_move.is_null();
    bool tt_move_legal = false;
    bool tt_capture = false;
    PickStage stage = in_check ? PICK_EVASION_TT : PICK_TT;

    if (in_check) {
        move_count = pos.generate_legal_moves_buf(moves, false);
        if (move_count == 0) {
            return -MATE_SCORE + ply;
        }
        if (pos.halfmove_clock() >= 100) {
            return 0;
        }
        had_any_legal_move = true;
        if (!tt_move.is_null()) {
            bool found_tt = false;
            for (int i = 0; i < move_count; ++i) {
                if (moves[i] == tt_move) {
                    std::swap(moves[0], moves[i]);
                    found_tt = true;
                    break;
                }
            }
            if (!found_tt) stage = PICK_EVASIONS;
        } else {
            stage = PICK_EVASIONS;
        }
    }

    Move ref_cands[3];
    int ref_cand_scores[3] = {900000, 800000, 750000};
    int ref_idx = 0;
    Move refs_played[3];
    int num_refs_played = 0;
    if (!in_check) {
        ref_cands[0] = (ply < MAX_PLY) ? m_killers[ply][0] : Move();
        ref_cands[1] = (ply < MAX_PLY) ? m_killers[ply][1] : Move();
        if (ply > 0 && ply < MAX_PLY) {
            Move prev = m_move_stack[ply - 1];
            Piece prev_pc = m_piece_stack[ply - 1];
            if (!prev.is_null() && prev_pc != NO_PIECE) {
                ref_cands[2] = m_countermoves[static_cast<int>(prev_pc) & 15][prev.to()];
            }
        }
    }

    bool skip_quiets = false;
    auto next_staged_move = [&](Move& out_m, int& out_sc) -> bool {
        while (true) {
            switch (stage) {
                case PICK_EVASION_TT: {
                    stage = PICK_EVASIONS;
                    move_idx = 1;
                    if (moves[0] != excluded_move) {
                        tt_move_legal = true;
                        tt_capture = (pos.piece_at(tt_move.to()) != NO_PIECE || tt_move.type() == EN_PASSANT || tt_move.type() == PROMOTION);
                        out_m = moves[0];
                        out_sc = 10000000;
                        return true;
                    }
                    break;
                }
                case PICK_EVASIONS: {
                    if (!evasion_scored) {
                        ensure_check_info();
                        for (int k = move_idx; k < move_count; ++k) {
                            move_scores[k] = score_move_fast(pos, moves[k], ply, check_sq, enemy_pawn_threats, ch_ptrs, move_needs_see[k]);
                            if (move_needs_see[k] == 1) move_needs_see[k] = 4;
                        }
                        evasion_scored = true;
                    }
                    while (move_idx < move_count) {
                        out_m = pick_next_move(pos, moves, move_scores, move_needs_see, move_idx, move_count, ply, enemy_pawn_threats, ch_ptrs);
                        out_sc = move_scores[move_idx];
                        move_idx++;
                        if (out_m == excluded_move) continue;
                        return true;
                    }
                    stage = PICK_DONE;
                    return false;
                }
                case PICK_TT: {
                    stage = PICK_GEN_CAPS;
                    if (!tt_move.is_null() && tt_move != excluded_move &&
                        pos.is_pseudo_legal(tt_move) && pos.is_legal_pseudo(tt_move)) {
                        had_any_legal_move = true;
                        tt_move_legal = true;
                        tt_capture = (pos.piece_at(tt_move.to()) != NO_PIECE || tt_move.type() == EN_PASSANT || tt_move.type() == PROMOTION);
                        out_m = tt_move;
                        out_sc = 10000000;
                        return true;
                    }
                    break;
                }
                case PICK_GEN_CAPS: {
                    int raw_caps = pos.generate_legal_moves_buf(moves, true);
                    if (raw_caps > 0) had_any_legal_move = true;
                    move_count = 0;
                    move_idx = 0;
                    for (int i = 0; i < raw_caps; ++i) {
                        Move cm = moves[i];
                        if (cm == tt_move || cm == excluded_move) continue;
                        moves[move_count] = cm;
                        move_scores[move_count] = score_move_fast(pos, cm, ply, check_sq, enemy_pawn_threats, ch_ptrs, move_needs_see[move_count]);
                        if (move_needs_see[move_count] == 1) move_needs_see[move_count] = 4;
                        move_count++;
                    }
                    stage = PICK_GOOD_CAPS;
                    break;
                }
                case PICK_GOOD_CAPS: {
                    bool deferred_done = false;
                    while (move_idx < move_count) {
                        int best_j = move_idx;
                        int best_sc = move_scores[move_idx];
                        for (int j = move_idx + 1; j < move_count; ++j) {
                            if (move_scores[j] > best_sc) {
                                best_sc = move_scores[j];
                                best_j = j;
                            }
                        }
                        if (best_sc < 0) {
                            deferred_done = true;
                            break;
                        }
                        uint8_t ns = move_needs_see[best_j];
                        if (ns != 0) {
                            move_needs_see[best_j] = 0;
                            Move cand = moves[best_j];
                            int thresh = 0;
                            if (ns == 3 || ns == 4) {
                                Piece mv_p = pos.piece_at(cand.from());
                                Piece tg_p = pos.piece_at(cand.to());
                                PieceType vic_t = (cand.type() == EN_PASSANT) ? PAWN : piece_type(tg_p);
                                int raw_ch = m_cap_history[static_cast<int>(mv_p) & 15][cand.to()][static_cast<int>(vic_t) & 7];
                                thresh = -raw_ch / 32;
                            }
                            if (!see_ge(pos, cand, thresh)) {
                                if (num_bad_caps < 128) {
                                    bad_caps[num_bad_caps] = cand;
                                    bad_cap_scores[num_bad_caps] = best_sc - 2500000;
                                    num_bad_caps++;
                                }
                                if (best_j != move_idx) {
                                    moves[best_j] = moves[move_idx];
                                    move_scores[best_j] = move_scores[move_idx];
                                    move_needs_see[best_j] = move_needs_see[move_idx];
                                }
                                move_idx++;
                                continue;
                            }
                        }
                        if (best_j != move_idx) {
                            std::swap(moves[move_idx], moves[best_j]);
                            std::swap(move_scores[move_idx], move_scores[best_j]);
                            std::swap(move_needs_see[move_idx], move_needs_see[best_j]);
                        }
                        out_m = moves[move_idx];
                        out_sc = move_scores[move_idx];
                        move_idx++;
                        return true;
                    }
                    if (deferred_done || move_idx >= move_count) {
                        stage = PICK_REFUTATIONS;
                    }
                    break;
                }
                case PICK_REFUTATIONS: {
                    while (ref_idx < 3) {
                        Move rm = ref_cands[ref_idx];
                        int rsc = ref_cand_scores[ref_idx];
                        ref_idx++;
                        if (rm.is_null() || rm == tt_move || rm == excluded_move) continue;
                        if (rm.type() != NORMAL && rm.type() != CASTLING) continue;
                        if (pos.piece_at(rm.to()) != NO_PIECE) continue;
                        bool dup = false;
                        for (int ri = 0; ri < num_refs_played; ++ri) {
                            if (refs_played[ri] == rm) { dup = true; break; }
                        }
                        if (dup) continue;
                        if (pos.is_pseudo_legal(rm) && pos.is_legal_pseudo(rm)) {
                            had_any_legal_move = true;
                            refs_played[num_refs_played++] = rm;
                            out_m = rm;
                            out_sc = rsc;
                            return true;
                        }
                    }
                    stage = PICK_GEN_QUIETS;
                    break;
                }
                case PICK_GEN_QUIETS: {
                    ensure_check_info();
                    int raw_q = pos.generate_quiet_moves_buf(moves);
                    if (raw_q > 0) had_any_legal_move = true;
                    move_count = 0;
                    move_idx = 0;
                    for (int i = 0; i < raw_q; ++i) {
                        Move qm = moves[i];
                        if (qm == tt_move || qm == excluded_move) continue;
                        bool dup = false;
                        for (int ri = 0; ri < num_refs_played; ++ri) {
                            if (refs_played[ri] == qm) { dup = true; break; }
                        }
                        if (dup) continue;
                        moves[move_count] = qm;
                        move_scores[move_count] = score_move_fast(pos, qm, ply, check_sq, enemy_pawn_threats, ch_ptrs, move_needs_see[move_count]);
                        move_count++;
                    }
                    stage = PICK_QUIETS;
                    break;
                }
                case PICK_QUIETS: {
                    if (skip_quiets) {
                        stage = PICK_BAD_CAPS;
                        break;
                    }
                    if (move_idx < move_count) {
                        out_m = pick_next_move(pos, moves, move_scores, move_needs_see, move_idx, move_count, ply, enemy_pawn_threats, ch_ptrs);
                        out_sc = move_scores[move_idx];
                        move_idx++;
                        return true;
                    }
                    stage = PICK_BAD_CAPS;
                    break;
                }
                case PICK_BAD_CAPS: {
                    if (bad_cap_idx < num_bad_caps) {
                        int best_j = bad_cap_idx;
                        for (int j = bad_cap_idx + 1; j < num_bad_caps; ++j) {
                            if (bad_cap_scores[j] > bad_cap_scores[best_j]) best_j = j;
                        }
                        if (best_j != bad_cap_idx) {
                            std::swap(bad_caps[bad_cap_idx], bad_caps[best_j]);
                            std::swap(bad_cap_scores[bad_cap_idx], bad_cap_scores[best_j]);
                        }
                        out_m = bad_caps[bad_cap_idx];
                        out_sc = bad_cap_scores[bad_cap_idx];
                        bad_cap_idx++;
                        return true;
                    }
                    stage = PICK_DONE;
                    return false;
                }
                case PICK_DONE:
                    return false;
            }
        }
    };

    int best_score = -INF;
    Move best_move;
    int orig_alpha = alpha;
    int moves_searched = 0;
    UndoInfo undo;

    Move quiets_tried[64];
    Piece quiet_pieces[64];
    int num_quiets = 0;

    Move caps_tried[64];
    Piece cap_movers[64];
    PieceType cap_victims[64];
    int num_caps = 0;

    Move m;
    int cur_move_score = 10000000;
    while (next_staged_move(m, cur_move_score)) {
        if (is_stopped()) return 0;

        Piece target_piece = pos.piece_at(m.to());
        bool is_capture = (target_piece != NO_PIECE || m.type() == EN_PASSANT);
        bool is_promotion = (m.type() == PROMOTION);

        Piece mover = pos.piece_at(m.from());
        PieceType pt = piece_type(mover);
        bool gives_chk = false;
        bool is_quiet = false;
        bool is_killer = false;
        bool is_cm = false;
        int combined_hist = 0;
        if (moves_searched > 0) {
            ensure_check_info();
            gives_chk = (check_sq[pt] & square_bb(m.to())) != 0;
            if (!gives_chk && (dc_candidates & square_bb(m.from())) != 0) {
                Bitboard occ_after = (occ_all ^ square_bb(m.from())) | square_bb(m.to());
                gives_chk = ((Bitboards::rook_attacks(opp_k, occ_after) & rq_us) |
                             (Bitboards::bishop_attacks(opp_k, occ_after) & bq_us)) != 0;
            }
            is_quiet = !is_capture && !is_promotion && !gives_chk;
            is_killer = (ply < 128) && (m == m_killers[ply][0] || m == m_killers[ply][1]);
            if (is_quiet) {
                int fa = (enemy_pawn_threats & square_bb(m.from())) ? 1 : 0;
                int ta = (enemy_pawn_threats & square_bb(m.to())) ? 1 : 0;
                combined_hist = m_history[us][m.from()][m.to()][fa][ta] + eval_cont_hist_ptrs(ch_ptrs, mover, m.to());
                if (!is_killer && ply > 0 && ply < 128) {
                    Move prev = m_move_stack[ply - 1];
                    Piece prev_pc = m_piece_stack[ply - 1];
                    is_cm = (!prev.is_null() && prev_pc != NO_PIECE &&
                             m == m_countermoves[static_cast<int>(prev_pc) & 15][prev.to()]);
                }
            }
        }

        if (moves_searched > 0 && !is_pv_node && !in_check && best_score > -TB_WIN_IN_MAX_PLY) {
            int lmr_depth = depth;
            if (is_quiet && !is_killer && moves_searched >= 2 && depth >= 3) {
                int pred_r_fp = s_lmr_fp[std::min(depth, 63)][std::min(moves_searched + 1, 63)];
                if (!improving) pred_r_fp += 1024;
                if (cut_node && !tt_pv) pred_r_fp += 1024;
                if (tt_pv) {
                    pred_r_fp -= 1024;
                    if (tt_hit && tt_val <= alpha) pred_r_fp += 512;
                }
                if (tt_capture) pred_r_fp += 1024;
                if (is_cm) pred_r_fp -= 1024;
                pred_r_fp -= std::clamp((combined_hist * 1024) / 5120, -2048, 2560);
                lmr_depth = std::max(1, depth - std::max(0, pred_r_fp / 1024));
            }

            // Late Move Pruning (LMP) at shallow depths (with picker fast-skip once safe direct checks are done)
            if (depth <= 4 && is_quiet && !is_killer) {
                int lmp_threshold = (improving ? (m_tune.lmp_base + 2) : m_tune.lmp_base) + 2 * depth * depth;
                if (moves_searched >= lmp_threshold) {
                    if (stage == PICK_QUIETS && cur_move_score < 700000) {
                        skip_quiets = true;
                    }
                    continue;
                }
            }

            // Quiet History Pruning at shallow LMR-predicted depths
            if (lmr_depth <= 2 && is_quiet && !is_killer && combined_hist < -m_tune.hist_pruning_margin * lmr_depth) {
                continue;
            }

            // Futility Pruning (FP) at LMR-predicted depth <= 4
            if (lmr_depth <= 4 && is_quiet && has_static_eval && !is_killer) {
                int futility_margin = m_tune.futility_base + (improving ? m_tune.futility_improving_slope : m_tune.futility_slope) * lmr_depth + combined_hist / 128;
                if (eval + futility_margin <= alpha) {
                    continue;
                }
            }

            // Main-Search SEE Pruning for quiet moves and captures (History-Modulated, LMR-depth for quiets)
            if (m_use_see && (is_quiet ? (lmr_depth <= 5) : (depth <= 4)) && !is_killer) {
                int cap_h = 0;
                if (is_capture) {
                    PieceType victim_t = (m.type() == EN_PASSANT) ? PAWN : piece_type(target_piece);
                    cap_h = m_cap_history[static_cast<int>(mover) & 15][m.to()][static_cast<int>(victim_t) & 7];
                }
                int see_thresh = is_quiet
                    ? (-m_tune.see_quiet_margin * lmr_depth - combined_hist / 128)
                    : (-m_tune.see_capture_margin * depth * depth - cap_h / 64);
                if (!see_ge(pos, m, see_thresh)) {
                    continue;
                }
            }
        }

        // Singular Extensions (SE), Negative Extensions & Multi-Cut Pruning
        int extension = 0;
        if (ply > 0 && ply < 64 && depth >= 6 && m == tt_move && excluded_move.is_null() &&
            tt_hit && tt_entry.depth >= depth - 3 &&
            (tt_entry.flag == FLAG_LOWERBOUND || tt_entry.flag == FLAG_EXACT) &&
            std::abs(tt_val) < TB_WIN_IN_MAX_PLY) {
            int s_beta = tt_val - m_tune.singular_margin * depth;
            int s_depth = (depth - 1) / 2;
            int s_score = negamax(pos, s_depth, s_beta - 1, s_beta, ply, false, false, m, cut_node, in_check ? 1 : 0);
            m_static_eval_stack[ply] = static_eval;
            if (is_stopped()) return 0;
            if (s_score < s_beta) {
                if (!is_pv_node && s_score < s_beta - 45 && m_double_ext_stack[ply] <= 6) {
                    extension = 2;
                } else {
                    extension = 1;
                }
            } else if (s_beta >= beta) {
                return s_beta;
            } else if (tt_val >= beta) {
                extension = (!is_pv_node && depth >= 8) ? -2 : -1;
            } else if (cut_node) {
                extension = -1;
            } else if (tt_val <= alpha) {
                extension = -1;
            }
        }

        push_lazy_acc(pos, ply, m, mover, target_piece);

        if (ply < 128) {
            m_move_stack[ply] = m;
            m_piece_stack[ply] = mover;
            if (!is_capture && !is_promotion) {
                int qfa = (enemy_pawn_threats & square_bb(m.from())) ? 1 : 0;
                int qta = (enemy_pawn_threats & square_bb(m.to())) ? 1 : 0;
                m_quiet_hist_ptr_stack[ply] = &m_history[us][m.from()][m.to()][qfa][qta];
            } else {
                m_quiet_hist_ptr_stack[ply] = nullptr;
            }
        }
        if (ply + 1 < 128) {
            m_double_ext_stack[ply + 1] = m_double_ext_stack[ply] + (extension == 2 ? 1 : 0);
        }

        pos.make_move(m, undo);
        if (m_tt) m_tt->prefetch(pos.hash());
        moves_searched++;

        int new_depth = std::max(0, depth - 1 + extension);
        int score = 0;
        if (moves_searched == 1) {
            // PV move with full window
            score = -negamax(pos, new_depth, -beta, -alpha, ply + 1, is_pv_node, true, Move(), is_pv_node ? false : !cut_node);
        } else {
            // Late Move Reductions (LMR)
            int r = 0;
            bool child_in_check = (m.type() == NORMAL && check_info_ready) ? gives_chk : pos.is_check();
            if (moves_searched >= 2 && depth >= 3 && !in_check && !child_in_check) {
                const bool is_underpromo = is_promotion && m.promotion() != QUEEN;
                if (is_quiet || is_underpromo) {
                    int r_fp = s_lmr_fp[std::min(depth, 63)][std::min(moves_searched, 63)];

                    // Reduce less in PV or TT-PV nodes (except dominated =R/=B underpromotions)
                    if (tt_pv && !is_underpromo) {
                        r_fp -= 1024;
                        if (tt_hit && tt_val <= alpha) r_fp += 512;
                    }
                    if (is_pv_node && !is_underpromo) r_fp -= 512;

                    // Reduce more when static eval is not improving
                    if (!improving) r_fp += 1024;

                    // Cut node adjustment
                    if (cut_node && (!tt_pv || is_underpromo)) r_fp += 1024;

                    // Reduce quiet/underpromo moves more when TT move was a capture/promotion
                    if (tt_capture && !is_underpromo) r_fp += 1024;

                    if (!is_underpromo) {
                        if (is_killer || is_cm) r_fp -= 1024;
                        r_fp -= std::clamp((combined_hist * 1024) / 5120, -2048, 2560);
                    }

                    // Clamp: never reduce into qsearch or extend
                    r = std::max(0, std::min(new_depth - 1, r_fp / 1024));
                } else if (is_capture && !is_promotion && depth >= 3 && moves_searched >= 2) {
                    PieceType victim_t = (m.type() == EN_PASSANT) ? PAWN : piece_type(target_piece);
                    int cap_h = m_cap_history[static_cast<int>(mover) & 15][m.to()][static_cast<int>(victim_t) & 7];
                    int r_fp = s_lmr_fp[std::min(depth, 63)][std::min(moves_searched, 63)] / 2;
                    if (tt_pv) r_fp -= 1024;
                    if (!improving) r_fp += 512;
                    if (cut_node && !tt_pv) r_fp += 512;
                    if (cur_move_score < 0) r_fp += 1024;
                    r_fp -= std::clamp((cap_h * 1024) / 6144, -1024, 1536);
                    r = std::max(0, std::min(new_depth - 1, r_fp / 1024));
                }
            }

            int pv_search_depth = new_depth;
            int8_t child_chk_flag = child_in_check ? 1 : 0;
            if (r > 0) {
                int reduced_depth = new_depth - r;
                score = -negamax(pos, reduced_depth, -alpha - 1, -alpha, ply + 1, false, true, Move(), true, child_chk_flag);
                if (score > alpha) {
                    if (is_stopped()) {
                        pos.unmake_move(m, undo);
                        return 0;
                    }
                    bool do_deeper = score > best_score + 55 + 2 * new_depth;
                    bool do_shallower = score < best_score + new_depth;
                    int re_depth = new_depth + static_cast<int>(do_deeper) - static_cast<int>(do_shallower);
                    pv_search_depth = std::max(1, re_depth);
                    if (re_depth > reduced_depth) {
                        score = -negamax(pos, re_depth, -alpha - 1, -alpha, ply + 1, false, true, Move(), !cut_node, child_chk_flag);
                        if (is_quiet && score <= alpha && !is_stopped()) {
                            int lmr_malus = std::min(1200, depth * depth * 12);
                            update_cont_history(ply, mover, m.to(), -lmr_malus);
                            if (mover != NO_PIECE) {
                                int16_t* pawn_h_row = m_pawn_history.data() + compute_pawn_hist_index(pos) * CONT_STRIDE;
                                apply_history_gravity(pawn_h_row[cont_piece_sq(mover, m.to())], -lmr_malus);
                            }
                        }
                    }
                }
            } else {
                score = -negamax(pos, new_depth, -alpha - 1, -alpha, ply + 1, false, true, Move(), !cut_node, child_chk_flag);
            }

            // If full-depth search also beat alpha in a PV node, do a full-window re-search
            if (is_pv_node && score > alpha && score < beta) {
                if (check_limits()) {
                    pos.unmake_move(m, undo);
                    return 0;
                }
                score = -negamax(pos, pv_search_depth, -beta, -alpha, ply + 1, true, true, Move(), false, child_chk_flag);
            }
        }

        pos.unmake_move(m, undo);

        if (is_stopped()) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = m;
        }

        if (score > alpha) {
            alpha = score;
            if (score >= beta) {
                // Beta cutoff: reward cutoff move and apply History Malus (Gravity) to failed moves!
                bool trivial_cutoff = (depth == 1 && moves_searched == 1 && has_static_eval && static_eval >= beta);
                if (!is_capture && !is_promotion && ply < 128) {
                    if (m_killers[ply][0] != m) {
                        m_killers[ply][1] = m_killers[ply][0];
                        m_killers[ply][0] = m;
                    }
                    if (ply > 0) {
                        Move prev = m_move_stack[ply - 1];
                        Piece prev_pc = m_piece_stack[ply - 1];
                        if (!prev.is_null() && prev_pc != NO_PIECE) {
                            m_countermoves[static_cast<int>(prev_pc) & 15][prev.to()] = m;
                        }
                    }
                }
                if (!trivial_cutoff) {
                    int bonus_depth = depth + ((has_static_eval && static_eval <= orig_alpha) ? 1 : 0);
                    int bonus = std::min(2100, std::max(60, 180 * bonus_depth - 100));
                    if (!is_capture && !is_promotion && ply < 128) {
                        int16_t* pawn_h_row = m_pawn_history.data() + compute_pawn_hist_index(pos) * CONT_STRIDE;
                        int fa = (enemy_pawn_threats & square_bb(m.from())) ? 1 : 0;
                        int ta = (enemy_pawn_threats & square_bb(m.to())) ? 1 : 0;
                        apply_history_gravity(m_history[us][m.from()][m.to()][fa][ta], bonus);
                        if (mover != NO_PIECE) {
                            apply_history_gravity(pawn_h_row[cont_piece_sq(mover, m.to())], bonus);
                        }
                        update_cont_history(ply, mover, m.to(), bonus);
                        for (int q_i = 0; q_i < num_quiets; ++q_i) {
                            Move qm = quiets_tried[q_i];
                            int qfa = (enemy_pawn_threats & square_bb(qm.from())) ? 1 : 0;
                            int qta = (enemy_pawn_threats & square_bb(qm.to())) ? 1 : 0;
                            apply_history_gravity(m_history[us][qm.from()][qm.to()][qfa][qta], -bonus);
                            if (quiet_pieces[q_i] != NO_PIECE) {
                                apply_history_gravity(pawn_h_row[cont_piece_sq(quiet_pieces[q_i], qm.to())], -bonus);
                            }
                            update_cont_history(ply, quiet_pieces[q_i], qm.to(), -bonus);
                        }
                    } else if (is_capture) {
                        PieceType victim = (m.type() == EN_PASSANT) ? PAWN : piece_type(target_piece);
                        apply_history_gravity(m_cap_history[static_cast<int>(mover) & 15][m.to()][static_cast<int>(victim) & 7], bonus);
                    }
                    for (int c_i = 0; c_i < num_caps; ++c_i) {
                        Move cm = caps_tried[c_i];
                        apply_history_gravity(m_cap_history[static_cast<int>(cap_movers[c_i]) & 15][cm.to()][static_cast<int>(cap_victims[c_i]) & 7], -bonus);
                    }
                }
                break;
            }
        }

        if (!is_capture && !is_promotion) {
            if (num_quiets < 64) {
                quiets_tried[num_quiets] = m;
                quiet_pieces[num_quiets] = mover;
                num_quiets++;
            }
        } else if (is_capture) {
            if (num_caps < 64) {
                caps_tried[num_caps] = m;
                cap_movers[num_caps] = mover;
                cap_victims[num_caps] = (m.type() == EN_PASSANT) ? PAWN : piece_type(target_piece);
                num_caps++;
            }
        }
    }

    if (!had_any_legal_move) {
        return in_check ? (-MATE_SCORE + ply) : 0;
    }
    if (moves_searched == 0) {
        return excluded_move.is_null() ? (has_static_eval ? static_eval : alpha) : alpha;
    }

    if (is_pv_node) {
        best_score = std::max(tb_min_score, std::min(tb_max_score, best_score));
    }

    // TT Store & Pawn/Non-Pawn Correction History Update (only if search was not aborted and not in singular verification)
    if (!is_stopped() && excluded_move.is_null()) {
        uint8_t flag = FLAG_EXACT;
        if (best_score <= orig_alpha) flag = FLAG_UPPERBOUND;
        else if (best_score >= beta) flag = FLAG_LOWERBOUND;
        if (m_tt) {
            m_tt->store(key, depth, flag, best_score, best_move, ply, tt_pv, has_static_eval ? raw_static_eval : VALUE_NONE);
        }

        if (!in_check && has_static_eval && std::abs(raw_static_eval) < 3000 && std::abs(best_score) < TB_WIN_IN_MAX_PLY) {
            bool quiet_best = best_move.is_null() ||
                              (pos.piece_at(best_move.to()) == NO_PIECE && best_move.type() != EN_PASSANT && best_move.type() != PROMOTION);
            if (quiet_best &&
                (flag == FLAG_EXACT ||
                 (flag == FLAG_LOWERBOUND && best_score > static_eval) ||
                 (flag == FLAG_UPPERBOUND && best_score < static_eval))) {
                int error = std::clamp(best_score - static_eval, -256, 256);
                int c_bonus = std::clamp(error * std::min(depth + 1, 16) * 2, -4096, 4096);
                apply_corrhist_gravity(m_pawn_corrhist[us][pawn_corr_idx], c_bonus);
                apply_corrhist_gravity(m_nonpawn_corrhist[us][WHITE][w_np_idx], c_bonus);
                apply_corrhist_gravity(m_nonpawn_corrhist[us][BLACK][b_np_idx], c_bonus);
                apply_corrhist_gravity(m_minor_corrhist[us][minor_corr_idx], c_bonus);
                apply_corrhist_gravity(m_major_corrhist[us][major_corr_idx], c_bonus);
                if (cont_corr_idx >= 0) {
                    apply_corrhist_gravity(m_cont_corrhist[cont_corr_idx], c_bonus);
                }
            }
        }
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
        if (curr.is_repetition_draw(i + 1) || curr.halfmove_clock() >= 100 || curr.is_insufficient_material()) break;
    }
    return pv;
}

SearchResult SearchEngine::search(Position& pos, const SearchLimits& limits, InfoCallback info_callback) {
    reset_search_stats();
    m_max_nodes = limits.max_nodes;
    m_start_time = std::chrono::high_resolution_clock::now();
    int hard_limit_ms = limits.time_limit_ms;
    int base_soft_ms = limits.soft_limit_ms;
    if (limits.time_limit_ms > 0) {
        m_has_time_limit = true;
        int cushion_ms = std::min(10, std::max(2, static_cast<int>(limits.time_limit_ms * 0.05)));
        hard_limit_ms = std::max(1, limits.time_limit_ms - cushion_ms);
        m_deadline = m_start_time + std::chrono::milliseconds(hard_limit_ms);
        if (!limits.ponder) {
            int64_t start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(m_start_time.time_since_epoch()).count();
            m_hard_limit_ms.store(hard_limit_ms, std::memory_order_release);
            m_soft_limit_ms.store((base_soft_ms > 0) ? std::min(base_soft_ms, hard_limit_ms) : base_soft_ms, std::memory_order_release);
            m_clock_origin_ns.store(start_ns, std::memory_order_release);
            m_deadline_ns.store(start_ns + static_cast<int64_t>(hard_limit_ms) * 1000000LL, std::memory_order_release);
        } else {
            if (m_hard_limit_ms.load(std::memory_order_acquire) <= 0) {
                m_hard_limit_ms.store(hard_limit_ms, std::memory_order_release);
            }
            if (m_soft_limit_ms.load(std::memory_order_acquire) <= 0 && base_soft_ms > 0) {
                m_soft_limit_ms.store(std::min(base_soft_ms, hard_limit_ms), std::memory_order_release);
            }
        }
    } else {
        m_has_time_limit = false;
        if (!limits.ponder) {
            m_hard_limit_ms.store(0, std::memory_order_release);
            m_soft_limit_ms.store(0, std::memory_order_release);
            m_deadline_ns.store(0, std::memory_order_release);
        }
    }

    std::vector<Move> legal_moves;
    pos.generate_legal_moves(legal_moves, false);
    if (legal_moves.empty()) {
        return SearchResult{Move(), 0, 0, 0, 0.0, {}};
    }

    if (m_use_nnue && NNUE::is_loaded()) {
        m_acc_stack->bind(NNUE::active_k());
        m_finny->bind(NNUE::active_k());
        NNUE::refresh_side_finny(pos, (*m_acc_stack)[0], WHITE, *m_finny);
        NNUE::refresh_side_finny(pos, (*m_acc_stack)[0], BLACK, *m_finny);
    }
    if (!pos.is_check()) {
        int r_eval = (m_use_nnue && NNUE::is_loaded()) ? evaluate_nnue_node(pos, 0) : ClassicalEval::evaluate(pos);
        if (pos.halfmove_clock() >= 40) {
            r_eval = (r_eval * (200 - std::min(100, static_cast<int>(pos.halfmove_clock())))) / 200;
        }
        if (std::abs(r_eval) < 3000) {
            Color us = pos.turn();
            int corr_r = (static_cast<int>(m_pawn_corrhist[us][compute_pawn_corr_index(pos)])
                        + static_cast<int>(m_nonpawn_corrhist[us][WHITE][compute_nonpawn_corr_index(pos, WHITE)])
                        + static_cast<int>(m_nonpawn_corrhist[us][BLACK][compute_nonpawn_corr_index(pos, BLACK)])
                        + static_cast<int>(m_minor_corrhist[us][compute_minor_corr_index(pos)])
                        + static_cast<int>(m_major_corrhist[us][compute_major_corr_index(pos)])) / 256;
            r_eval = std::clamp(r_eval + std::clamp(corr_r, -256, 256), -TB_WIN_IN_MAX_PLY + 1, TB_WIN_IN_MAX_PLY - 1);
        }
        m_static_eval_stack[0] = r_eval;
    } else {
        m_static_eval_stack[0] = VALUE_NONE;
    }

    // Initialize root scores if not custom set
    if (!m_custom_root_scores) {
        std::memset(m_root_scores, 0, sizeof(m_root_scores));
    }

    Move verified_best_move = legal_moves[0];
    int verified_best_score = 0;
    int last_completed_depth = 0;
    std::vector<Move> verified_pv;

    UndoInfo undo;

    // Milestone 18 Option B: Recurrent Root Ordering (only if custom scores not supplied)
    if (!m_custom_root_scores && m_use_root_ordering && legal_moves.size() > 1) {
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

    // Launch Lazy SMP helper threads for time-limited searches on master thread
    std::vector<std::thread> helper_threads;
    bool use_lazy_smp = (m_thread_id == 0 && m_num_threads > 1 && (limits.time_limit_ms >= 20 || limits.ponder) && legal_moves.size() > 1);
    if (use_lazy_smp) {
        size_t num_helpers = static_cast<size_t>(m_num_threads - 1);
        while (m_helpers.size() < num_helpers) {
            int tid = static_cast<int>(m_helpers.size()) + 1;
            auto helper = std::make_unique<SearchEngine>(m_evaluator, m_tt);
            helper->set_thread_id(tid, &m_stop_search);
            helper->set_num_threads(1);
            m_helpers.push_back(std::move(helper));
        }
        helper_threads.reserve(num_helpers);
        for (size_t h = 0; h < num_helpers; ++h) {
            SearchEngine* h_ptr = m_helpers[h].get();
            h_ptr->prepare_search();
            h_ptr->set_use_nnue(m_use_nnue);
            h_ptr->set_use_see(m_use_see);
            h_ptr->set_search_policy(m_policy);
            h_ptr->set_tuning_params(m_tune);
            Position h_pos = pos;
            SearchLimits h_limits = limits;
            h_limits.time_limit_ms = 0;
            h_limits.max_nodes = 0;
            h_limits.soft_nodes = 0;
            helper_threads.emplace_back([h_ptr, h_pos, h_limits]() mutable {
                h_ptr->search(h_pos, h_limits, nullptr);
            });
        }
    }

    Move prev_iter_best_move;
    int prev_iter_score = 0;
    double avg_score = 0.0;
    int bm_stability = 0;
    uint64_t root_move_nodes[64][64] = {{0}};

    for (int depth = 1; depth <= limits.max_depth; ++depth) {
        // Stagger depths for helper threads 2+ to leapfrog into shared TT
        if (m_thread_id >= 2 && depth >= 5 && ((depth + m_thread_id) % 4 == 0)) {
            continue;
        }

        int asp_delta = m_tune.aspiration_delta + 6 * m_thread_id;
        int asp_alpha = -INF;
        int asp_beta = INF;
        if (depth >= 5 && std::abs(verified_best_score) < MATE_SCORE - 500) {
            asp_alpha = std::max(-INF, verified_best_score - asp_delta);
            asp_beta = std::min(INF, verified_best_score + asp_delta);
        }

        int depth_best_score = -INF;
        Move depth_best_move;
        bool aborted = false;
        bool has_valid_bound_move = false;
        bool root_failed_low = false;

        while (true) {
            Move tt_move = has_valid_bound_move ? depth_best_move : verified_best_move;
            if (tt_move.is_null() && m_tt) m_tt->get_best_move(pos.hash(), tt_move);

            order_moves(pos, legal_moves, tt_move, 0);
            if (depth >= 3 && legal_moves.size() > 2) {
                size_t start_idx = (!tt_move.is_null() && legal_moves[0] == tt_move) ? 1 : 0;
                std::stable_sort(legal_moves.begin() + start_idx, legal_moves.end(), [&](const Move& a, const Move& b) {
                    return root_move_nodes[a.from()][a.to()] > root_move_nodes[b.from()][b.to()];
                });
            }

            int pass_best_score = -INF;
            Move pass_best_move;
            int alpha = asp_alpha;
            int beta = asp_beta;

            for (size_t i = 0; i < legal_moves.size(); ++i) {
                if (check_limits()) {
                    aborted = (depth > 1 || i > 0);
                    break;
                }

                Move m = legal_moves[i];
                Piece mover = pos.piece_at(m.from());
                Piece cap = pos.piece_at(m.to());
                m_move_stack[0] = m;
                m_piece_stack[0] = mover;
                m_quiet_hist_ptr_stack[0] = nullptr;
                m_double_ext_stack[1] = 0;
                push_lazy_acc(pos, 0, m, mover, cap);

                uint64_t move_start_nodes = m_nodes;
                pos.make_move(m, undo);
                if (m_tt) m_tt->prefetch(pos.hash());

                int score = 0;
                if (i == 0) {
                    score = -negamax(pos, depth - 1, -beta, -alpha, 1, true, true, Move(), false);
                } else {
                    int r = 0;
                    bool is_cap = (undo.captured_piece != NO_PIECE || m.type() == EN_PASSANT || m.type() == PROMOTION);
                    if (i >= 3 && depth >= 4 && !is_cap && !pos.is_check()) {
                        r = std::max(0, std::min(depth - 2, (s_lmr_fp[std::min(depth, 63)][std::min(static_cast<int>(i + 1), 63)] - 1024) / 1024));
                    }
                    score = -negamax(pos, depth - 1 - r, -alpha - 1, -alpha, 1, false, true, Move(), true);
                    if (is_stopped()) {
                        m_stop_search.store(true, std::memory_order_relaxed);
                        pos.unmake_move(m, undo);
                        aborted = (depth > 1 || i > 0);
                        break;
                    }
                    if (score > alpha && r > 0) {
                        score = -negamax(pos, depth - 1, -alpha - 1, -alpha, 1, false, true, Move(), true);
                        if (is_stopped()) {
                            m_stop_search.store(true, std::memory_order_relaxed);
                            pos.unmake_move(m, undo);
                            aborted = (depth > 1 || i > 0);
                            break;
                        }
                    }
                    if (score > alpha && score < beta) {
                        if (check_limits()) {
                            pos.unmake_move(m, undo);
                            aborted = (depth > 1 || i > 0);
                            break;
                        }
                        score = -negamax(pos, depth - 1, -beta, -alpha, 1, true, true, Move(), false);
                    }
                }

                pos.unmake_move(m, undo);
                root_move_nodes[m.from()][m.to()] += (m_nodes - move_start_nodes);

                if (is_stopped()) {
                    m_stop_search.store(true, std::memory_order_relaxed);
                    aborted = (depth > 1 || i > 0);
                    break;
                }

                if (score > pass_best_score || pass_best_move.is_null()) {
                    pass_best_score = score;
                    pass_best_move = m;
                }

                if (score > alpha) {
                    alpha = score;
                    depth_best_score = score;
                    depth_best_move = m;
                    has_valid_bound_move = true;
                    if (score >= beta) {
                        break;
                    }
                }
            }

            if (aborted || is_stopped()) break;

            if (pass_best_score <= asp_alpha) {
                root_failed_low = true;
                asp_beta = (asp_alpha + asp_beta) / 2;
                asp_alpha = std::max(-INF, pass_best_score - asp_delta);
                asp_delta *= 2;
                if (asp_delta > 500) asp_alpha = -INF;
            } else if (pass_best_score >= asp_beta) {
                asp_beta = std::min(INF, pass_best_score + asp_delta);
                asp_delta *= 2;
                if (asp_delta > 500) asp_beta = INF;
            } else {
                depth_best_score = pass_best_score;
                depth_best_move = pass_best_move;
                has_valid_bound_move = true;
                break;
            }
        }

        // Completed iteration protection: do not allow a failed-low or unverified pass to pollute root choice
        if (!aborted || depth == 1) {
            if (!depth_best_move.is_null() && std::abs(depth_best_score) < INF) {
                verified_best_move = depth_best_move;
                verified_best_score = depth_best_score;
                last_completed_depth = depth;
                m_completed_best_move = verified_best_move;
                m_completed_best_score = verified_best_score;
                m_completed_depth = last_completed_depth;
                if (m_tt) {
                    m_tt->store(pos.hash(), depth, FLAG_EXACT, verified_best_score, verified_best_move, 0, true);
                }
            }

            if (m_thread_id == 0) {
                verified_pv = extract_pv(pos, depth);
                if (verified_pv.empty() || verified_pv[0] != verified_best_move) {
                    verified_pv = {verified_best_move};
                }

                if (info_callback) {
                    auto now = std::chrono::high_resolution_clock::now();
                    double el_ms = std::chrono::duration<double, std::milli>(now - m_start_time).count();
                    uint64_t live_nodes = total_nodes_live();
                    uint64_t nps = static_cast<uint64_t>(live_nodes / std::max(0.0001, el_ms / 1000.0));
                    info_callback(depth, verified_best_score, live_nodes, nps, static_cast<int>(el_ms), verified_pv);
                }
            }
        } else if (aborted && has_valid_bound_move && !depth_best_move.is_null() &&
                   std::abs(depth_best_score) < INF &&
                   (depth_best_score >= verified_best_score || (root_failed_low && depth_best_move != verified_best_move))) {
            verified_best_move = depth_best_move;
            verified_best_score = depth_best_score;
            last_completed_depth = depth;
            if (m_tt) {
                m_tt->store(pos.hash(), depth, FLAG_LOWERBOUND, verified_best_score, verified_best_move, 0, true);
            }
            if (m_thread_id == 0) {
                verified_pv = extract_pv(pos, depth);
                if (verified_pv.empty() || verified_pv[0] != verified_best_move) {
                    verified_pv = {verified_best_move};
                }
                if (info_callback) {
                    auto now = std::chrono::high_resolution_clock::now();
                    double el_ms = std::chrono::duration<double, std::milli>(now - m_start_time).count();
                    uint64_t live_nodes = total_nodes_live();
                    uint64_t nps = static_cast<uint64_t>(live_nodes / std::max(0.0001, el_ms / 1000.0));
                    info_callback(depth, verified_best_score, live_nodes, nps, static_cast<int>(el_ms), verified_pv);
                }
            }
        }

        if (is_stopped()) break;
        if (limits.soft_nodes > 0 && m_nodes >= limits.soft_nodes) {
            break;
        }

        if (depth >= 2) {
            if (verified_best_move == prev_iter_best_move) {
                bm_stability = std::min(4, bm_stability + 1);
            } else {
                bm_stability = 0;
            }
        }
        if (depth <= 2) {
            avg_score = static_cast<double>(verified_best_score);
        } else {
            avg_score = 0.65 * avg_score + 0.35 * static_cast<double>(verified_best_score);
        }

        if (m_has_time_limit) {
            if (legal_moves.size() == 1 && depth >= 4) {
                break;
            }
            if (!m_pondering.load(std::memory_order_acquire)) {
                int64_t origin_ns = m_clock_origin_ns.load(std::memory_order_acquire);
                double el_ms = (origin_ns > 0)
                    ? (static_cast<double>(now_epoch_ns() - origin_ns) / 1000000.0)
                    : std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - m_start_time).count();
                int active_hard_ms = m_hard_limit_ms.load(std::memory_order_acquire);
                if (active_hard_ms <= 0) active_hard_ms = hard_limit_ms;
                double remaining_ms = static_cast<double>(active_hard_ms) - el_ms;
                if (remaining_ms < 4.0 || el_ms >= static_cast<double>(active_hard_ms)) {
                    break;
                }
                if (depth >= 1) {
                    int score_drop = (depth >= 3)
                        ? std::max(0, std::max(prev_iter_score, static_cast<int>(avg_score)) - verified_best_score)
                        : 0;
                    uint64_t total_root_nodes = std::max<uint64_t>(1, m_nodes);
                    uint64_t bm_nodes = root_move_nodes[verified_best_move.from()][verified_best_move.to()];
                    double bm_frac = std::clamp(static_cast<double>(bm_nodes) / static_cast<double>(total_root_nodes), 0.0, 1.0);

                    if (base_soft_ms > 0) {
                        int active_soft_ms = m_soft_limit_ms.load(std::memory_order_acquire);
                        if (active_soft_ms <= 0) active_soft_ms = base_soft_ms;
                        double opt_soft_ms = static_cast<double>(active_soft_ms);
                        if (depth >= 6) {
                            static constexpr double stab_scale[5] = {1.22, 1.10, 1.00, 0.90, 0.80};
                            double stab_factor = stab_scale[std::min(4, bm_stability)];
                            double node_scale = std::clamp((1.35 - bm_frac) * 1.10, 0.48, 1.35);
                            double drop_factor = (score_drop >= 50) ? 1.35 : ((score_drop >= 22) ? 1.18 : 1.00);
                            double combined_scale = std::clamp(stab_factor * node_scale * drop_factor, 0.42, 1.85);
                            opt_soft_ms *= combined_scale;
                        }
                        opt_soft_ms = std::min(static_cast<double>(active_hard_ms) * 0.85, opt_soft_ms);
                        if (el_ms >= opt_soft_ms) {
                            break;
                        }
                    } else {
                        // Fixed movetime mode: saving time does not carry over to future moves, so utilize budget fully
                        if (el_ms >= static_cast<double>(active_hard_ms) * 0.94) {
                            break;
                        }
                    }
                }
            }
        }
        prev_iter_best_move = verified_best_move;
        prev_iter_score = verified_best_score;
    }

    uint64_t total_nodes = m_nodes;
    if (use_lazy_smp) {
        m_stop_search.store(true, std::memory_order_relaxed);
        for (auto& th : helper_threads) {
            if (th.joinable()) th.join();
        }
        size_t num_helpers = static_cast<size_t>(m_num_threads - 1);
        for (size_t h = 0; h < num_helpers && h < m_helpers.size(); ++h) {
            total_nodes += m_helpers[h]->nodes_searched();
        }
        // Check if any helper thread completed a strictly deeper full iteration with a strong score
        for (size_t h = 0; h < num_helpers && h < m_helpers.size(); ++h) {
            const auto& hp = m_helpers[h];
            if (hp && hp->m_completed_depth > last_completed_depth &&
                !hp->m_completed_best_move.is_null() &&
                hp->m_completed_best_score >= verified_best_score - 15 &&
                pos.is_legal(hp->m_completed_best_move)) {
                verified_best_move = hp->m_completed_best_move;
                verified_best_score = hp->m_completed_best_score;
                last_completed_depth = hp->m_completed_depth;
                verified_pv = extract_pv(pos, last_completed_depth);
                if (verified_pv.empty()) verified_pv = {verified_best_move};
            }
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double total_sec = std::chrono::duration<double>(end_time - m_start_time).count();

    SearchResult res;
    res.best_move = verified_best_move;
    res.score = verified_best_score;
    res.depth = last_completed_depth;
    res.nodes = total_nodes;
    res.elapsed_seconds = total_sec;
    res.pv = verified_pv;
    clear_custom_root_scores();
    return res;
}

void SearchEngine::set_custom_root_scores(const int* scores_4096) {
    if (!scores_4096) return;
    std::memcpy(m_root_scores, scores_4096, 64 * 64 * sizeof(int));
    m_use_root_ordering = true;
    m_custom_root_scores = true;
}

void SearchEngine::clear_custom_root_scores() {
    m_custom_root_scores = false;
    // Preserved m_use_root_ordering so root ordering setting persists across moves
    std::memset(m_root_scores, 0, sizeof(m_root_scores));
}

} // namespace mahix
