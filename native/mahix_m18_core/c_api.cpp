// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#include "c_api.h"
#include "position.h"
#include "evaluator.h"
#include "classical_eval.h"
#include "nnue.h"
#include "transposition_table.h"
#include "search.h"
#include <cstring>
#include <memory>
#include <sstream>
#ifdef _WIN32
#include <windows.h>
#include <mmsystem.h>
#endif

namespace mahix {

struct EngineInstance {
    std::unique_ptr<Evaluator> evaluator;
    std::unique_ptr<Evaluator> root_evaluator;
    std::unique_ptr<TranspositionTable> tt;
    std::unique_ptr<SearchEngine> searcher;
    std::string last_pv;
};

static uint64_t run_perft_internal(Position& pos, int depth) {
    if (depth <= 0) return 1ULL;
    Move moves[256];
    int cnt = pos.generate_legal_moves_buf(moves, false);
    if (depth == 1) return static_cast<uint64_t>(cnt);

    uint64_t nodes = 0;
    UndoInfo undo;
    for (int i = 0; i < cnt; ++i) {
        pos.make_move(moves[i], undo);
        nodes += run_perft_internal(pos, depth - 1);
        pos.unmake_move(moves[i], undo);
    }
    return nodes;
}

} // namespace mahix

using namespace mahix;

extern "C" {

MahixEngineHandle mahix_create_engine(const char* model_path, int hash_size_mb) {
#ifdef _WIN32
    timeBeginPeriod(1);
#endif
    Bitboards::init();
    Zobrist::init();

    auto inst = new EngineInstance();
    inst->evaluator = std::make_unique<Evaluator>();
    if (model_path && strlen(model_path) > 0) {
        inst->evaluator->load_model(model_path);
    }
    inst->tt = std::make_unique<TranspositionTable>(hash_size_mb > 0 ? hash_size_mb : 64);
    inst->searcher = std::make_unique<SearchEngine>(inst->evaluator.get(), inst->tt.get());
    return static_cast<MahixEngineHandle>(inst);
}

void mahix_destroy_engine(MahixEngineHandle handle) {
    if (!handle) return;
    auto inst = static_cast<EngineInstance*>(handle);
    delete inst;
#ifdef _WIN32
    timeEndPeriod(1);
#endif
}

void mahix_clear_engine(MahixEngineHandle handle) {
    if (!handle) return;
    auto inst = static_cast<EngineInstance*>(handle);
    if (inst->tt) inst->tt->clear();
    if (inst->searcher) inst->searcher->clear_histories();
}

void mahix_set_threads(MahixEngineHandle handle, int threads) {
    if (!handle) return;
    auto inst = static_cast<EngineInstance*>(handle);
    if (inst->searcher) inst->searcher->set_num_threads(threads);
}

int mahix_search_with_moves(
    MahixEngineHandle handle,
    const char* initial_fen,
    const char* moves_uci,
    int max_depth,
    uint64_t max_nodes,
    int time_limit_ms,
    char* out_best_move_uci,
    int* out_score,
    int* out_depth,
    uint64_t* out_nodes
) {
    if (!handle) return 0;
    auto inst = static_cast<EngineInstance*>(handle);

    Position pos;
    if (moves_uci && strlen(moves_uci) > 0) {
        if (!pos.set_position_with_moves(initial_fen ? initial_fen : "", moves_uci)) {
            return 0;
        }
    } else {
        if (!initial_fen || !pos.set_fen(initial_fen)) return 0;
    }

    SearchLimits limits;
    limits.max_depth = max_depth > 0 ? max_depth : 64;
    limits.max_nodes = max_nodes;
    limits.time_limit_ms = time_limit_ms;

    inst->searcher->prepare_search();
    SearchResult res = inst->searcher->search(pos, limits);

    if (out_best_move_uci) {
        std::string uci = res.best_move.uci();
        std::strncpy(out_best_move_uci, uci.c_str(), 16);
        out_best_move_uci[15] = '\0';
    }
    inst->last_pv.clear();
    for (size_t i = 0; i < res.pv.size() && i < 12; ++i) {
        if (i > 0) inst->last_pv += " ";
        inst->last_pv += res.pv[i].uci();
    }
    if (out_score) *out_score = res.score;
    if (out_depth) *out_depth = res.depth;
    if (out_nodes) *out_nodes = res.nodes;
    return 1;
}

int mahix_search(
    MahixEngineHandle handle,
    const char* fen,
    int max_depth,
    uint64_t max_nodes,
    int time_limit_ms,
    char* out_best_move_uci,
    int* out_score,
    int* out_depth,
    uint64_t* out_nodes
) {
    return mahix_search_with_moves(
        handle,
        fen,
        nullptr,
        max_depth,
        max_nodes,
        time_limit_ms,
        out_best_move_uci,
        out_score,
        out_depth,
        out_nodes
    );
}

int mahix_is_repetition(const char* initial_fen, const char* moves_uci, int count) {
    Position pos;
    if (!pos.set_position_with_moves(initial_fen ? initial_fen : "", moves_uci ? moves_uci : "")) {
        return -1;
    }
    return pos.is_repetition(count) ? 1 : 0;
}

void mahix_get_last_pv(MahixEngineHandle handle, char* out_pv_buffer, int buffer_size) {
    if (!handle || !out_pv_buffer || buffer_size <= 0) return;
    auto inst = static_cast<EngineInstance*>(handle);
    std::strncpy(out_pv_buffer, inst->last_pv.c_str(), buffer_size);
    out_pv_buffer[buffer_size - 1] = '\0';
}

void mahix_request_stop(MahixEngineHandle handle) {
    if (!handle) return;
    auto inst = static_cast<EngineInstance*>(handle);
    inst->searcher->stop();
}

void mahix_set_search_policy(MahixEngineHandle handle, int policy) {
    if (!handle) return;
    auto inst = static_cast<EngineInstance*>(handle);
    inst->searcher->set_search_policy(static_cast<SearchPolicy>(policy));
}

int mahix_get_search_policy(MahixEngineHandle handle) {
    if (!handle) return 0;
    auto inst = static_cast<EngineInstance*>(handle);
    return static_cast<int>(inst->searcher->get_search_policy());
}

void mahix_set_use_see(MahixEngineHandle handle, int enable) {
    if (!handle) return;
    auto inst = static_cast<EngineInstance*>(handle);
    inst->searcher->set_use_see(enable != 0);
}

int mahix_get_use_see(MahixEngineHandle handle) {
    if (!handle) return 1;
    auto inst = static_cast<EngineInstance*>(handle);
    return inst->searcher->get_use_see() ? 1 : 0;
}

int mahix_evaluate_fen(MahixEngineHandle handle, const char* fen) {
    if (!handle || !fen) return 0;
    auto inst = static_cast<EngineInstance*>(handle);
    Position pos;
    if (!pos.set_fen(fen)) return 0;
    return inst->evaluator->evaluate(pos);
}

float mahix_evaluate_raw_fen(MahixEngineHandle handle, const char* fen) {
    if (!handle || !fen) return 0.5f;
    auto inst = static_cast<EngineInstance*>(handle);
    Position pos;
    if (!pos.set_fen(fen)) return 0.5f;
    return inst->evaluator->evaluate_raw(pos);
}

int mahix_load_root_model(MahixEngineHandle handle, const char* root_model_path) {
    if (!handle || !root_model_path) return 0;
    auto inst = static_cast<EngineInstance*>(handle);
    inst->root_evaluator = std::make_unique<Evaluator>();
    bool ok = inst->root_evaluator->load_model(root_model_path);
    if (ok) {
        inst->searcher->set_root_evaluator(inst->root_evaluator.get());
        inst->searcher->set_use_root_ordering(true);
        return 1;
    }
    return 0;
}

void mahix_set_root_ordering(MahixEngineHandle handle, int enable) {
    if (!handle) return;
    auto inst = static_cast<EngineInstance*>(handle);
    inst->searcher->set_use_root_ordering(enable != 0);
}

void mahix_set_root_scores(MahixEngineHandle handle, const int* scores_4096) {
    if (!handle || !scores_4096) return;
    auto inst = static_cast<EngineInstance*>(handle);
    inst->searcher->set_custom_root_scores(scores_4096);
}

int mahix_load_nnue(const char* nnue_path) {
    if (!nnue_path) return 0;
    return NNUE::load_weights(nnue_path) ? 1 : 0;
}

int mahix_evaluate_nnue(const char* fen) {
    if (!fen) return 0;
    Bitboards::init();
    Zobrist::init();
    Position pos;
    if (!pos.set_fen(fen)) return 0;
    return NNUE::evaluate(pos);
}

void mahix_set_use_nnue(MahixEngineHandle handle, int enable) {
    if (!handle) return;
    auto inst = static_cast<EngineInstance*>(handle);
    inst->searcher->set_use_nnue(enable != 0);
}

int mahix_get_use_nnue(MahixEngineHandle handle) {
    if (!handle) return 0;
    auto inst = static_cast<EngineInstance*>(handle);
    return inst->searcher->get_use_nnue() ? 1 : 0;
}

int mahix_evaluate_classical(const char* fen) {
    if (!fen) return 0;
    Bitboards::init();
    Zobrist::init();
    Position pos;
    if (!pos.set_fen(fen)) return 0;
    return ClassicalEval::evaluate(pos);
}

int mahix_extract_classical_features(const char* fen, float* out_features_24) {
    if (!fen || !out_features_24) return 0;
    Bitboards::init();
    Zobrist::init();
    Position pos;
    if (!pos.set_fen(fen)) return 0;
    ClassicalEval::extract_features(pos, out_features_24);
    return 1;
}

void mahix_encode_features(const char* fen, float* out_buffer_773) {
    if (!fen || !out_buffer_773) return;
    Bitboards::init();
    Zobrist::init();
    Position pos;
    if (!pos.set_fen(fen)) {
        for (int i = 0; i < 773; ++i) out_buffer_773[i] = 0.0f;
        return;
    }
    pos.encode_features(out_buffer_773);
}

uint64_t mahix_perft(const char* fen, int depth) {
    if (!fen) return 0;
    Bitboards::init();
    Zobrist::init();
    Position pos;
    if (!pos.set_fen(fen)) return 0;
    return run_perft_internal(pos, depth);
}

int mahix_get_legal_moves(const char* fen, char* out_buffer, int buffer_size) {
    if (!fen || !out_buffer || buffer_size <= 0) return -1;
    Bitboards::init();
    Zobrist::init();
    Position pos;
    if (!pos.set_fen(fen)) return -1;
    std::vector<Move> moves;
    pos.generate_legal_moves(moves, false);

    std::ostringstream ss;
    for (size_t i = 0; i < moves.size(); ++i) {
        if (i > 0) ss << " ";
        ss << moves[i].uci();
    }
    std::string s = ss.str();
    if (static_cast<int>(s.size()) >= buffer_size) {
        return -1;
    }
    std::strncpy(out_buffer, s.c_str(), buffer_size);
    return static_cast<int>(moves.size());
}

} // extern "C"
