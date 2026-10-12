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

    void set_root_evaluator(Evaluator* root_eval) { m_root_evaluator = root_eval; }
    void set_use_root_ordering(bool enable) { m_use_root_ordering = enable; }
    bool get_use_root_ordering() const { return m_use_root_ordering; }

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
    Evaluator* m_root_evaluator = nullptr;
    TranspositionTable* m_tt = nullptr;
    SearchPolicy m_policy = POLICY_FIXED_T1;
    bool m_use_see = true;
    bool m_use_root_ordering = false;
    int m_root_scores[64][64] = {{0}};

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
