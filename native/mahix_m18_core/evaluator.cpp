// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#include "evaluator.h"
#include "classical_eval.h"
#include <cmath>
#include <iostream>
#include <algorithm>
#include <cstring>
#if defined(_WIN32) && !defined(MAHIX_UWP)
#include "../include/onnxruntime/onnxruntime_c_api.h"
#endif

namespace mahix {

inline float win_prob_to_cp(float p) {
    p = std::max(1e-5f, std::min(1.0f - 1e-5f, p));
    return -400.0f * std::log10((1.0f - p) / p);
}

Evaluator::Evaluator() {
#if defined(_WIN32) && !defined(MAHIX_UWP)
    // Dynamic runtime loading of onnxruntime.dll
    char env_dll_path[MAX_PATH] = {0};
    DWORD env_len = GetEnvironmentVariableA("MAHIX_ONNXRUNTIME_DLL", env_dll_path, MAX_PATH);
    if (env_len > 0 && env_len < MAX_PATH) {
        m_hMod = LoadLibraryA(env_dll_path);
    }
    if (!m_hMod) {
        m_hMod = LoadLibraryA("onnxruntime.dll");
    }

    if (!m_hMod) {
        std::cerr << "Evaluator: Warning - could not load onnxruntime.dll" << std::endl;
        return;
    }

    auto get_api_base = reinterpret_cast<const OrtApiBase* (ORT_API_CALL*)()>(
        GetProcAddress(m_hMod, "OrtGetApiBase")
    );

    if (!get_api_base) {
        std::cerr << "Evaluator: OrtGetApiBase symbol not found" << std::endl;
        return;
    }

    const OrtApiBase* api_base = get_api_base();
    m_api = api_base->GetApi(17);
    if (!m_api) {
        std::cerr << "Evaluator: OrtApi 17 not available" << std::endl;
        return;
    }

    // Initialize ORT environment and options
    m_api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "mahix_eval", &m_env);
    m_api->CreateSessionOptions(&m_session_options);
    m_api->SetIntraOpNumThreads(m_session_options, 1);
    m_api->SetInterOpNumThreads(m_session_options, 1);
    m_api->SetSessionGraphOptimizationLevel(m_session_options, ORT_ENABLE_ALL);

    // Create CPU memory info
    m_api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &m_memory_info);

    // Preallocate input tensor handle wrapping m_input_buffer
    m_api->CreateTensorWithDataAsOrtValue(
        m_memory_info,
        m_input_buffer,
        773 * sizeof(float),
        m_input_shape,
        2,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &m_input_tensor
    );

    m_cache = std::make_unique<EvalCacheEntry[]>(EVAL_CACHE_SIZE);
    clear_cache();
#endif
}

void Evaluator::clear_cache() {
    if (m_cache) {
        std::memset(m_cache.get(), 0, EVAL_CACHE_SIZE * sizeof(EvalCacheEntry));
    }
}

Evaluator::~Evaluator() {
#if defined(_WIN32) && !defined(MAHIX_UWP)
    if (m_api) {
        if (m_input_tensor) m_api->ReleaseValue(m_input_tensor);
        if (m_session) m_api->ReleaseSession(m_session);
        if (m_session_options) m_api->ReleaseSessionOptions(m_session_options);
        if (m_memory_info) m_api->ReleaseMemoryInfo(m_memory_info);
        if (m_env) m_api->ReleaseEnv(m_env);
    }
    if (m_hMod) {
        FreeLibrary(m_hMod);
    }
#endif
}

bool Evaluator::load_model(const std::string& model_path) {
#if defined(_WIN32) && !defined(MAHIX_UWP)
    if (!m_api || !m_env || !m_session_options) return false;

    if (m_session) {
        m_api->ReleaseSession(m_session);
        m_session = nullptr;
    }

    // Convert path to wide string
    int wlen = MultiByteToWideChar(CP_UTF8, 0, model_path.c_str(), -1, nullptr, 0);
    if (wlen <= 0) return false;
    std::wstring wpath(wlen, 0);
    MultiByteToWideChar(CP_UTF8, 0, model_path.c_str(), -1, &wpath[0], wlen);

    OrtStatus* status = m_api->CreateSession(m_env, wpath.c_str(), m_session_options, &m_session);
    if (status != nullptr) {
        const char* msg = m_api->GetErrorMessage(status);
        std::cerr << "Evaluator: Error loading ONNX model: " << msg << std::endl;
        m_api->ReleaseStatus(status);
        m_session = nullptr;
        return false;
    }

    return true;
#else
    (void)model_path;
    return false;
#endif
}

float Evaluator::evaluate_raw(const Position& pos) {
    float dummy_unc = 0.0f;
    return evaluate_raw_with_uncertainty(pos, dummy_unc);
}

float Evaluator::evaluate_raw_with_uncertainty(const Position& pos, float& out_uncertainty) {
    out_uncertainty = 0.0f;
#if defined(_WIN32) && !defined(MAHIX_UWP)
    if (!m_session || !m_api) {
        // Fallback heuristic if no model loaded
        return 0.5f;
    }

    uint64_t key = pos.hash();
    size_t idx = key & EVAL_CACHE_MASK;
    if (m_cache && m_cache[idx].key == key) {
        out_uncertainty = m_cache[idx].uncertainty;
        return m_cache[idx].value;
    }

    // 1. Encode 773 features into direct buffer
    pos.encode_features(m_input_buffer);

    // 2. Run session using preallocated input tensor handle
    OrtValue* output_tensors[2] = {nullptr, nullptr};
    const char* in_names[] = {"input"};
    const char* out_names[] = {"value", "uncertainty"};
    OrtStatus* status = m_api->Run(
        m_session,
        nullptr,
        in_names,
        (const OrtValue* const*)&m_input_tensor,
        1,
        out_names,
        2,
        output_tensors
    );

    float val = 0.5f;
    if (status == nullptr) {
        float* out_data = nullptr;
        m_api->GetTensorMutableData(output_tensors[0], (void**)&out_data);
        if (out_data) {
            val = *out_data;
        }

        if (output_tensors[1]) {
            float* unc_data = nullptr;
            m_api->GetTensorMutableData(output_tensors[1], (void**)&unc_data);
            if (unc_data) {
                out_uncertainty = *unc_data;
            }
        }

        if (output_tensors[0]) m_api->ReleaseValue(output_tensors[0]);
        if (output_tensors[1]) m_api->ReleaseValue(output_tensors[1]);

        // Store into evaluation cache
        if (m_cache) {
            m_cache[idx].key = key;
            m_cache[idx].value = val;
            m_cache[idx].uncertainty = out_uncertainty;
        }
    } else {
        m_api->ReleaseStatus(status);
    }

    return val;
#else
    (void)pos;
    return 0.5f;
#endif
}

int Evaluator::evaluate(const Position& pos) {
    if (pos.is_draw()) return 0;
    if (!m_session || !m_api) {
        return ClassicalEval::evaluate(pos);
    }
    float p_white = evaluate_raw(pos);
    float cp_white = win_prob_to_cp(p_white);
    int mat_white = pos.material_balance();
    float total_white = cp_white + static_cast<float>(mat_white);
    int cp = static_cast<int>(std::round(pos.turn() == WHITE ? total_white : -total_white));
    return cp;
}

int Evaluator::evaluate_with_uncertainty(const Position& pos, float& out_uncertainty) {
    if (pos.is_draw()) {
        out_uncertainty = 0.0f;
        return 0;
    }
    if (!m_session || !m_api) {
        out_uncertainty = 0.0f;
        return ClassicalEval::evaluate(pos);
    }
    float p_white = evaluate_raw_with_uncertainty(pos, out_uncertainty);
    float cp_white = win_prob_to_cp(p_white);
    int mat_white = pos.material_balance();
    float total_white = cp_white + static_cast<float>(mat_white);
    int cp = static_cast<int>(std::round(pos.turn() == WHITE ? total_white : -total_white));
    return cp;
}

} // namespace mahix
