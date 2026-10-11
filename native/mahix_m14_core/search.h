#pragma once

#include "position.h"
#include "evaluator.h"
#include "transposition_table.h"
#include <chrono>
#include <atomic>
#include <functional>

namespace mahix {

struct SearchLimits {
    int max_depth = 64;
    uint64_t max_nodes = 0;
    int time_limit_ms = 0;
};

struct SearchResult {
    Move best_move;
    int score = 0;
    int depth = 0;
    uint64_t nodes = 0;
    double elapsed_seconds = 0.0;
    std::vector<Move> pv;
};

struct SearchStats {
    uint64_t total_nodes = 0;
    uint64_t main_nodes = 0;
    uint64_t q_nodes = 0;
    uint64_t eval_calls = 0;
    uint64_t verifier_calls = 0;
    uint64_t pvs_researches = 0;
    uint64_t lmr_researches = 0;
    uint64_t see_evals = 0;
    uint64_t see_pruned = 0;
    int max_seldepth = 0;
    int completed_depth = 0;
};

struct AblationConfig {
    bool enable_check_extension = false;     // Ablation A: 1-ply check extension in main search
    bool enable_see_ordering = false;        // Ablation B: SEE-guided capture ordering
    bool enable_qsearch_checks = false;      // Ablation C: Check evasion in quiescence
    bool enable_lmr_tactical_guard = false;  // Ablation D: Tactical protection against LMR
    float uncertainty_threshold = 0.040f;    // Ablation E: Volatility uncertainty threshold
};

using InfoCallback = std::function<void(int depth, int score, uint64_t nodes, uint64_t nps, int time_ms, const std::vector<Move>& pv)>;

class SearchEngine {
public:
    SearchEngine(Evaluator* evaluator, TranspositionTable* tt);

    SearchResult search(Position& pos, const SearchLimits& limits, InfoCallback info_callback = nullptr);
    void stop();

    void set_search_policy(SearchPolicy policy) { m_policy = policy; }
    SearchPolicy get_search_policy() const { return m_policy; }

    void set_use_see(bool enable) { m_use_see = enable; }
    bool get_use_see() const { return m_use_see; }

    void set_ablation_config(const AblationConfig& cfg) { m_ablation = cfg; }
    const AblationConfig& get_ablation_config() const { return m_ablation; }

    const SearchStats& get_search_stats() const { return m_stats; }
    uint64_t nodes_searched() const { return m_nodes; }

    // Diagnostic & testing entrypoints
    void reset_search_stats();
    bool check_limits();
    bool see_ge(const Position& pos, Move m, int threshold = 0) const;
    int score_move(const Position& pos, Move m, Move tt_move, int ply);
    void order_moves(Position& pos, std::vector<Move>& moves, Move tt_move, int ply);
    int quiescence(Position& pos, int alpha, int beta, int ply);
    int negamax(Position& pos, int depth, int alpha, int beta, int ply, bool is_pv_node, bool allow_null);
    std::vector<Move> extract_pv(Position& pos, int max_depth);

private:

    Evaluator* m_evaluator = nullptr;
    TranspositionTable* m_tt = nullptr;
    SearchPolicy m_policy = POLICY_FIXED_T1;
    bool m_use_see = true;
    SearchStats m_stats;
    AblationConfig m_ablation;

    std::atomic<bool> m_stop_search{false};
    uint64_t m_nodes = 0;
    uint64_t m_max_nodes = 0;
    std::chrono::high_resolution_clock::time_point m_start_time;
    std::chrono::high_resolution_clock::time_point m_deadline;
    bool m_has_time_limit = false;

    // Move ordering heuristics
    std::array<std::array<Move, 2>, 64> m_killers;
    std::array<std::array<std::array<int, 64>, 64>, 2> m_history;
};

} // namespace mahix
