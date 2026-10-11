#pragma once

#include <cstdint>

#ifdef _WIN32
#define MAHIX_EXPORT __declspec(dllexport)
#else
#define MAHIX_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef void* MahixEngineHandle;

struct MahixSearchStats {
    uint64_t total_nodes;
    uint64_t main_nodes;
    uint64_t q_nodes;
    uint64_t eval_calls;
    uint64_t verifier_calls;
    uint64_t pvs_researches;
    uint64_t lmr_researches;
    uint64_t see_evals;
    uint64_t see_pruned;
    int max_seldepth;
    int completed_depth;
};

// Lifecycle
MAHIX_EXPORT MahixEngineHandle mahix_create_engine(const char* model_path, int hash_size_mb);
MAHIX_EXPORT void mahix_destroy_engine(MahixEngineHandle handle);

// Search & Evaluation
MAHIX_EXPORT int mahix_search(
    MahixEngineHandle handle,
    const char* fen,
    int max_depth,
    uint64_t max_nodes,
    int time_limit_ms,
    char* out_best_move_uci,
    int* out_score,
    int* out_depth,
    uint64_t* out_nodes
);

MAHIX_EXPORT void mahix_request_stop(MahixEngineHandle handle);
MAHIX_EXPORT void mahix_set_search_policy(MahixEngineHandle handle, int policy);
MAHIX_EXPORT int mahix_get_search_policy(MahixEngineHandle handle);
MAHIX_EXPORT void mahix_set_use_see(MahixEngineHandle handle, int enable);
MAHIX_EXPORT int mahix_get_use_see(MahixEngineHandle handle);
MAHIX_EXPORT int mahix_evaluate_fen(MahixEngineHandle handle, const char* fen);
MAHIX_EXPORT float mahix_evaluate_raw_fen(MahixEngineHandle handle, const char* fen);

// Instrumentation & Ablations (Milestone 14)
MAHIX_EXPORT void mahix_get_last_search_stats(MahixEngineHandle handle, MahixSearchStats* out_stats);
MAHIX_EXPORT void mahix_configure_ablation(
    MahixEngineHandle handle,
    int check_ext,
    int see_ordering,
    int q_checks,
    int lmr_guard,
    float uncertainty_threshold
);

// Correctness & Parity utilities
MAHIX_EXPORT void mahix_encode_features(const char* fen, float* out_buffer_773);
MAHIX_EXPORT uint64_t mahix_perft(const char* fen, int depth);
MAHIX_EXPORT int mahix_get_legal_moves(const char* fen, char* out_buffer, int buffer_size);

#ifdef __cplusplus
}
#endif
