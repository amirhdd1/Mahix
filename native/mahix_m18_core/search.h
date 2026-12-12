// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "position.h"
#include "evaluator.h"
#include "nnue.h"
#include "transposition_table.h"
#include <chrono>
#include <atomic>
#include <functional>
#include <thread>
#include <memory>

namespace mahix {

struct SearchLimits {
    int max_depth = 64;
    uint64_t max_nodes = 0;
    uint64_t soft_nodes = 0;
    int time_limit_ms = 0;
    int soft_limit_ms = 0;
    bool ponder = false;
};

struct SearchTuningParams {
    int rfp_improving = 57;
    int rfp_non_improving = 80;
    int razor_margin = 256;
    int nmp_divisor = 161;
    int lmp_base = 2;
    int hist_pruning_margin = 6175;
    int futility_base = 72;
    int futility_slope = 76;
    int futility_improving_slope = 93;
    int see_quiet_margin = 72;
    int see_capture_margin = 33;
    int singular_margin = 1;
    int lmr_divisor = 226;
    int aspiration_delta = 14;
};

struct SearchResult {
    Move best_move;
    int score = 0;
    int depth = 0;
    uint64_t nodes = 0;
    double elapsed_seconds = 0.0;
    std::vector<Move> pv;
};

using InfoCallback = std::function<void(int depth, int score, uint64_t nodes, uint64_t nps, int time_ms, const std::vector<Move>& pv)>;

class SearchEngine {
public:
    SearchEngine(Evaluator* evaluator, TranspositionTable* tt);

    SearchResult search(Position& pos, const SearchLimits& limits, InfoCallback info_callback = nullptr);
    void prepare_search(bool ponder = false, int time_limit_ms = 0, int soft_limit_ms = 0);
    void ponderhit();
    void stop();
    bool is_pondering() const { return m_pondering.load(std::memory_order_acquire); }
    uint64_t reported_nodes() const { return m_reported_nodes.load(std::memory_order_relaxed); }
    uint64_t total_nodes_live() const;

    void set_search_policy(SearchPolicy policy) { m_policy = policy; }
    SearchPolicy get_search_policy() const { return m_policy; }

    void set_use_see(bool enable) { m_use_see = enable; }
    bool get_use_see() const { return m_use_see; }

    void set_use_nnue(bool enable) { m_use_nnue = enable; }
    bool get_use_nnue() const { return m_use_nnue; }

    void set_num_threads(int threads) { m_num_threads = std::max(1, std::min(16, threads)); }
    int get_num_threads() const { return m_num_threads; }
    void set_thread_id(int id, std::atomic<bool>* master_stop) {
        m_thread_id = id;
        m_master_stop = master_stop;
    }

    void set_root_evaluator(Evaluator* root_eval) { m_root_evaluator = root_eval; }
    void set_use_root_ordering(bool enable) { m_use_root_ordering = enable; }
    bool get_use_root_ordering() const { return m_use_root_ordering; }
    void set_custom_root_scores(const int* scores_4096);
    void clear_custom_root_scores();

    void set_tuning_params(const SearchTuningParams& params);
    const SearchTuningParams& get_tuning_params() const { return m_tune; }

    uint64_t nodes_searched() const { return m_nodes; }

    // Diagnostic & testing entrypoints
    void reset_search_stats();
    void clear_histories();
    bool check_limits();
    inline bool is_stopped() const {
        return m_stop_search.load(std::memory_order_relaxed) ||
               (m_master_stop && m_master_stop->load(std::memory_order_relaxed));
    }
    struct ContHistPtrs {
        const int16_t* pawn = nullptr;
        const int16_t* p1 = nullptr;
        const int16_t* p2 = nullptr;
        const int16_t* p4 = nullptr;
        const int16_t* p6 = nullptr;
    };

    bool see_ge(const Position& pos, Move m, int threshold = 0) const;
    ContHistPtrs get_cont_hist_ptrs(const Position& pos, int ply) const;
    int score_quiet_base(const Position& pos, Move m, int ply, Bitboard enemy_pawn_threats, const ContHistPtrs& ch) const;
    int score_move_fast(const Position& pos, Move m, int ply, const Bitboard* check_sq, Bitboard enemy_pawn_threats, const ContHistPtrs& ch, uint8_t& out_needs_see) const;
    Move pick_next_move(const Position& pos, Move* moves, int* scores, uint8_t* needs_see, int idx, int count, int ply, Bitboard enemy_pawn_threats, const ContHistPtrs& ch) const;
    int score_move(const Position& pos, Move m, Move tt_move, int ply);
    void order_moves(Position& pos, std::vector<Move>& moves, Move tt_move, int ply);
    void order_moves_buf(Position& pos, Move* moves, int count, Move tt_move, int ply);
    int quiescence(Position& pos, int alpha, int beta, int ply, int qply = 0, int8_t known_in_check = -1);
    int negamax(Position& pos, int depth, int alpha, int beta, int ply, bool is_pv_node, bool allow_null, Move excluded_move = Move(), bool cut_node = false, int8_t known_in_check = -1);
    std::vector<Move> extract_pv(Position& pos, int max_depth);

private:
    inline void ensure_accumulator(const Position& pos, int ply);
    inline void push_lazy_acc(const Position& pos, int ply, Move m, Piece mover, Piece captured);
    int evaluate_nnue_node(const Position& pos, int ply);

    int get_cont_history(const Position& pos, int ply, Piece mover, Square to) const;
    void update_cont_history(int ply, Piece mover, Square to, int bonus);

    Evaluator* m_evaluator = nullptr;
    Evaluator* m_root_evaluator = nullptr;
    TranspositionTable* m_tt = nullptr;
    SearchPolicy m_policy = POLICY_FIXED_T1;
    bool m_use_see = true;
    bool m_use_nnue = false;
    bool m_use_root_ordering = false;
    bool m_custom_root_scores = false;
    SearchTuningParams m_tune;
    int m_root_scores[64][64] = {{0}};

    int m_thread_id = 0;
    int m_num_threads = 1;
    std::atomic<bool>* m_master_stop = nullptr;
    std::vector<std::unique_ptr<SearchEngine>> m_helpers;

    Move m_completed_best_move;
    int m_completed_best_score = 0;
    int m_completed_depth = 0;

    std::atomic<bool> m_stop_search{false};
    std::atomic<bool> m_pondering{false};
    std::atomic<int> m_hard_limit_ms{0};
    std::atomic<int> m_soft_limit_ms{0};
    std::atomic<int64_t> m_clock_origin_ns{0};
    std::atomic<int64_t> m_ponder_start_ns{0};
    std::atomic<int64_t> m_deadline_ns{0};
    std::atomic<uint64_t> m_reported_nodes{0};
    uint64_t m_nodes = 0;
    uint64_t m_max_nodes = 0;
    std::chrono::high_resolution_clock::time_point m_start_time;
    std::chrono::high_resolution_clock::time_point m_deadline;
    bool m_has_time_limit = false;

    // Move ordering & correction heuristics
    std::array<std::array<Move, 2>, 128> m_killers;
    int16_t m_history[2][64][64][2][2] = {{{{{0}}}}};
    std::array<std::array<Move, 64>, 16> m_countermoves;
    std::vector<int16_t> m_cont_history; // [12][64][12][64] flattened (589,824 int16_t = 1.125 MB)
    std::vector<int16_t> m_pawn_history; // [512][12][64] flattened (393,216 int16_t = 768 KB)
    int16_t m_cap_history[16][64][8] = {{{0}}};
    int16_t m_pawn_corrhist[2][16384] = {{0}};
    int16_t m_nonpawn_corrhist[2][2][16384] = {{{0}}};
    int16_t m_minor_corrhist[2][16384] = {{0}};
    int16_t m_major_corrhist[2][16384] = {{0}};
    std::vector<int16_t> m_cont_corrhist; // [12][64][12][64] flattened (589,824 int16_t = 1.125 MB)
    std::array<Move, 128> m_move_stack;
    std::array<Piece, 128> m_piece_stack;
    std::array<int, 128> m_static_eval_stack;
    std::array<int, 128> m_double_ext_stack;
    std::array<int16_t*, 128> m_quiet_hist_ptr_stack;
    int m_nmp_verif_ply = -1;
    std::array<std::pair<int, Move>, 256> m_scored_buf;

    // Compact dynamic-stride NNUE accumulator stack & Finny table (1 KB/ply at k=256)
    std::unique_ptr<AccumulatorStack> m_acc_stack;
    std::unique_ptr<FinnyTable> m_finny;
};

} // namespace mahix
