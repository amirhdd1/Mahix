// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "position.h"
#include <string>
#include <memory>
#if defined(_WIN32) && !defined(MAHIX_UWP)
#include <windows.h>
#else
using HMODULE = void*;
#endif

// Forward declarations of ORT types
struct OrtApi;
struct OrtEnv;
struct OrtSession;
struct OrtSessionOptions;
struct OrtMemoryInfo;
struct OrtValue;

namespace mahix {

struct EvalCacheEntry {
    uint64_t key = 0;
    float value = 0.0f;
    float uncertainty = 0.0f;
};

class Evaluator {
public:
    Evaluator();
    ~Evaluator();

    bool load_model(const std::string& model_path);
    int evaluate(const Position& pos);
    float evaluate_raw(const Position& pos);
    int evaluate_with_uncertainty(const Position& pos, float& out_uncertainty);
    float evaluate_raw_with_uncertainty(const Position& pos, float& out_uncertainty);
    void clear_cache();

    bool is_loaded() const { return m_session != nullptr; }

private:
    HMODULE m_hMod = nullptr;
    const OrtApi* m_api = nullptr;
    OrtEnv* m_env = nullptr;
    OrtSession* m_session = nullptr;
    OrtSessionOptions* m_session_options = nullptr;
    OrtMemoryInfo* m_memory_info = nullptr;

    float m_input_buffer[773];
    int64_t m_input_shape[2] = {1, 773};
    OrtValue* m_input_tensor = nullptr;

    const char* m_input_names[1] = {"input"};
    const char* m_output_names[2] = {"output_0", "output_1"}; // value and uncertainty heads

    static constexpr size_t EVAL_CACHE_SIZE = 65536; // 64K entries
    static constexpr size_t EVAL_CACHE_MASK = EVAL_CACHE_SIZE - 1;
    std::unique_ptr<EvalCacheEntry[]> m_cache;
};

} // namespace mahix
