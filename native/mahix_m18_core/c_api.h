// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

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

// Lifecycle
MAHIX_EXPORT MahixEngineHandle mahix_create_engine(const char* model_path, int hash_size_mb);
MAHIX_EXPORT void mahix_destroy_engine(MahixEngineHandle handle);
MAHIX_EXPORT void mahix_clear_engine(MahixEngineHandle handle);
MAHIX_EXPORT void mahix_set_threads(MahixEngineHandle handle, int threads);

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

MAHIX_EXPORT int mahix_search_with_moves(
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
);

MAHIX_EXPORT int mahix_is_repetition(const char* initial_fen, const char* moves_uci, int count);
MAHIX_EXPORT void mahix_get_last_pv(MahixEngineHandle handle, char* out_pv_buffer, int buffer_size);

MAHIX_EXPORT void mahix_request_stop(MahixEngineHandle handle);
MAHIX_EXPORT void mahix_set_search_policy(MahixEngineHandle handle, int policy);
MAHIX_EXPORT int mahix_get_search_policy(MahixEngineHandle handle);
MAHIX_EXPORT void mahix_set_use_see(MahixEngineHandle handle, int enable);
MAHIX_EXPORT int mahix_get_use_see(MahixEngineHandle handle);
MAHIX_EXPORT int mahix_evaluate_fen(MahixEngineHandle handle, const char* fen);
MAHIX_EXPORT float mahix_evaluate_raw_fen(MahixEngineHandle handle, const char* fen);
MAHIX_EXPORT int mahix_load_root_model(MahixEngineHandle handle, const char* root_model_path);
MAHIX_EXPORT void mahix_set_root_ordering(MahixEngineHandle handle, int enable);
MAHIX_EXPORT void mahix_set_root_scores(MahixEngineHandle handle, const int* scores_4096);

// Classical evaluation & Texel tuning
MAHIX_EXPORT int mahix_evaluate_classical(const char* fen);
MAHIX_EXPORT int mahix_extract_classical_features(const char* fen, float* out_features_24);

// Native NNUE evaluation
MAHIX_EXPORT int mahix_load_nnue(const char* nnue_path);
MAHIX_EXPORT int mahix_evaluate_nnue(const char* fen);
MAHIX_EXPORT void mahix_set_use_nnue(MahixEngineHandle handle, int enable);
MAHIX_EXPORT int mahix_get_use_nnue(MahixEngineHandle handle);

// Correctness & Parity utilities
MAHIX_EXPORT void mahix_encode_features(const char* fen, float* out_buffer_773);
MAHIX_EXPORT uint64_t mahix_perft(const char* fen, int depth);
MAHIX_EXPORT int mahix_get_legal_moves(const char* fen, char* out_buffer, int buffer_size);

#ifdef __cplusplus
}
#endif
