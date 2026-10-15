#include <iostream>
#include <fstream>
#include <vector>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <immintrin.h>

constexpr size_t NNUE_K = 128;
constexpr size_t NNUE_M = 32;

// Original Float Model
struct FloatModel {
    alignas(64) std::array<float, NNUE_K> bias;
    alignas(64) std::array<float, 768 * NNUE_K> weights;
    alignas(64) std::array<float, NNUE_M * 2 * NNUE_K> d1_w;
    alignas(64) std::array<float, NNUE_M> d1_b;
    alignas(64) std::array<float, NNUE_M> d2_w;
    float d2_b = 0.0f;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) return false;
        char magic[4];
        f.read(magic, 4);
        uint32_t k, m;
        f.read(reinterpret_cast<char*>(&k), 4);
        f.read(reinterpret_cast<char*>(&m), 4);
        f.read(reinterpret_cast<char*>(bias.data()), sizeof(float) * NNUE_K);
        f.read(reinterpret_cast<char*>(weights.data()), sizeof(float) * (768 * NNUE_K));
        f.read(reinterpret_cast<char*>(d1_w.data()), sizeof(float) * (NNUE_M * 2 * NNUE_K));
        f.read(reinterpret_cast<char*>(d1_b.data()), sizeof(float) * NNUE_M);
        f.read(reinterpret_cast<char*>(d2_w.data()), sizeof(float) * NNUE_M);
        f.read(reinterpret_cast<char*>(&d2_b), sizeof(float));
        return f.good();
    }
};

// Int8 / AVX2 Quantized Model
struct QuantModel {
    static constexpr float S1 = 508.0f; // Scale for accumulator: 508 / 4 = 127
    static constexpr float S2 = 64.0f;  // Scale for dense 1 weights

    alignas(64) std::array<int16_t, NNUE_K> bias;
    alignas(64) std::array<int16_t, 768 * NNUE_K> weights;
    alignas(64) std::array<int8_t, NNUE_M * 2 * NNUE_K> d1_w;
    alignas(64) std::array<int32_t, NNUE_M> d1_b;
    alignas(64) std::array<float, NNUE_M> d2_w_scaled;
    float d2_b = 0.0f;

    void quantize_from(const FloatModel& fm) {
        for (size_t i = 0; i < NNUE_K; ++i) {
            bias[i] = static_cast<int16_t>(std::round(fm.bias[i] * S1));
        }
        for (size_t i = 0; i < 768 * NNUE_K; ++i) {
            weights[i] = static_cast<int16_t>(std::round(fm.weights[i] * S1));
        }
        for (size_t i = 0; i < NNUE_M * 2 * NNUE_K; ++i) {
            float val = std::round(fm.d1_w[i] * S2);
            val = std::max(-128.0f, std::min(127.0f, val));
            d1_w[i] = static_cast<int8_t>(val);
        }
        for (size_t j = 0; j < NNUE_M; ++j) {
            d1_b[j] = static_cast<int32_t>(std::round(fm.d1_b[j] * (127.0f * S2)));
            // Pre-divide d2_w by 8128.0f (127 * 64)
            d2_w_scaled[j] = fm.d2_w[j] / (127.0f * S2);
        }
        d2_b = fm.d2_b;
    }
};

struct FloatAcc {
    alignas(64) std::array<float, NNUE_K> white;
    alignas(64) std::array<float, NNUE_K> black;
};

struct QuantAcc {
    alignas(64) std::array<int16_t, NNUE_K> white;
    alignas(64) std::array<int16_t, NNUE_K> black;
};

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float win_prob_to_cp(float p) {
    p = std::max(1e-5f, std::min(1.0f - 1e-5f, p));
    return -400.0f * std::log10((1.0f - p) / p);
}

int eval_float(const FloatModel& m, const FloatAcc& acc, bool white_stm) {
    const float* stm = white_stm ? acc.white.data() : acc.black.data();
    const float* opp = white_stm ? acc.black.data() : acc.white.data();

    alignas(64) std::array<float, 2 * NNUE_K> h;
    for (size_t i = 0; i < NNUE_K; ++i) {
        h[i]          = std::max(0.0f, std::min(1.0f, stm[i]));
        h[NNUE_K + i] = std::max(0.0f, std::min(1.0f, opp[i]));
    }

    alignas(64) std::array<float, NNUE_M> z1;
    for (size_t j = 0; j < NNUE_M; ++j) {
        float sum = m.d1_b[j];
        const float* w = &m.d1_w[j * (2 * NNUE_K)];
        for (size_t i = 0; i < 2 * NNUE_K; ++i) {
            sum += w[i] * h[i];
        }
        z1[j] = std::max(0.0f, std::min(1.0f, sum));
    }

    float out = m.d2_b;
    for (size_t j = 0; j < NNUE_M; ++j) {
        out += m.d2_w[j] * z1[j];
    }
    return static_cast<int>(std::round(win_prob_to_cp(sigmoid(out))));
}

int eval_avx2(const QuantModel& qm, const QuantAcc& acc, bool white_stm) {
    const int16_t* stm = white_stm ? acc.white.data() : acc.black.data();
    const int16_t* opp = white_stm ? acc.black.data() : acc.white.data();

    // 1. Pack accumulator to uint8_t [0..127]
    alignas(64) uint8_t h[2 * NNUE_K];
    const __m128i clamp_max = _mm_set1_epi8(127);

    // stm perspective (128 int16 -> 128 uint8)
    for (size_t i = 0; i < NNUE_K; i += 16) {
        __m128i v0 = _mm_load_si128(reinterpret_cast<const __m128i*>(&stm[i]));
        __m128i v1 = _mm_load_si128(reinterpret_cast<const __m128i*>(&stm[i + 8]));
        v0 = _mm_srai_epi16(v0, 2);
        v1 = _mm_srai_epi16(v1, 2);
        __m128i p = _mm_packus_epi16(v0, v1);
        p = _mm_min_epu8(p, clamp_max);
        _mm_store_si128(reinterpret_cast<__m128i*>(&h[i]), p);
    }

    // opp perspective (128 int16 -> 128 uint8)
    for (size_t i = 0; i < NNUE_K; i += 16) {
        __m128i v0 = _mm_load_si128(reinterpret_cast<const __m128i*>(&opp[i]));
        __m128i v1 = _mm_load_si128(reinterpret_cast<const __m128i*>(&opp[i + 8]));
        v0 = _mm_srai_epi16(v0, 2);
        v1 = _mm_srai_epi16(v1, 2);
        __m128i p = _mm_packus_epi16(v0, v1);
        p = _mm_min_epu8(p, clamp_max);
        _mm_store_si128(reinterpret_cast<__m128i*>(&h[NNUE_K + i]), p);
    }

    // 2. Pre-load all 8 chunks of h into AVX2 registers
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i h0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&h[0]));
    const __m256i h1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&h[32]));
    const __m256i h2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&h[64]));
    const __m256i h3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&h[96]));
    const __m256i h4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&h[128]));
    const __m256i h5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&h[160]));
    const __m256i h6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&h[192]));
    const __m256i h7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&h[224]));

    alignas(64) float z1[NNUE_M];

    for (size_t j = 0; j < NNUE_M; ++j) {
        const int8_t* w_row = &qm.d1_w[j * (2 * NNUE_K)];
        
        __m256i acc32 = _mm256_madd_epi16(_mm256_maddubs_epi16(h0, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_row[0]))), ones);
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_maddubs_epi16(h1, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_row[32]))), ones));
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_maddubs_epi16(h2, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_row[64]))), ones));
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_maddubs_epi16(h3, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_row[96]))), ones));
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_maddubs_epi16(h4, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_row[128]))), ones));
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_maddubs_epi16(h5, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_row[160]))), ones));
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_maddubs_epi16(h6, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_row[192]))), ones));
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_maddubs_epi16(h7, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_row[224]))), ones));

        // Horizontal sum of 8 int32
        __m128i lo = _mm256_castsi256_si128(acc32);
        __m128i hi = _mm256_extracti128_si256(acc32, 1);
        __m128i s128 = _mm_add_epi32(lo, hi);
        s128 = _mm_hadd_epi32(s128, s128);
        s128 = _mm_hadd_epi32(s128, s128);
        int32_t dot = _mm_cvtsi128_si32(s128);

        int32_t sum = qm.d1_b[j] + dot;
        // Clipped ReLU [0, 8128]
        int32_t clamped = std::max(0, std::min(8128, sum));
        z1[j] = static_cast<float>(clamped);
    }

    // 3. Dense 2: dot product with d2_w_scaled + d2_b
    __m256 out_vec0 = _mm256_mul_ps(_mm256_load_ps(&z1[0]),  _mm256_load_ps(&qm.d2_w_scaled[0]));
    __m256 out_vec1 = _mm256_mul_ps(_mm256_load_ps(&z1[8]),  _mm256_load_ps(&qm.d2_w_scaled[8]));
    __m256 out_vec2 = _mm256_mul_ps(_mm256_load_ps(&z1[16]), _mm256_load_ps(&qm.d2_w_scaled[16]));
    __m256 out_vec3 = _mm256_mul_ps(_mm256_load_ps(&z1[24]), _mm256_load_ps(&qm.d2_w_scaled[24]));

    __m256 s01 = _mm256_add_ps(out_vec0, out_vec1);
    __m256 s23 = _mm256_add_ps(out_vec2, out_vec3);
    __m256 s_all = _mm256_add_ps(s01, s23);

    __m128 flo = _mm256_castps256_ps128(s_all);
    __m128 fhi = _mm256_extractf128_ps(s_all, 1);
    __m128 fs = _mm_add_ps(flo, fhi);
    fs = _mm_hadd_ps(fs, fs);
    fs = _mm_hadd_ps(fs, fs);
    float out = _mm_cvtss_f32(fs) + qm.d2_b;

    return static_cast<int>(std::round(win_prob_to_cp(sigmoid(out))));
}

int main() {
    FloatModel fm;
    if (!fm.load("models/mahix_nnue_v2.bin")) {
        std::cerr << "Failed to load float model\n";
        return 1;
    }
    QuantModel qm;
    qm.quantize_from(fm);
    std::cout << "Model loaded and quantized successfully.\n";

    // Create starting position accumulator
    FloatAcc f_acc;
    QuantAcc q_acc;
    std::copy(fm.bias.begin(), fm.bias.end(), f_acc.white.begin());
    std::copy(fm.bias.begin(), fm.bias.end(), f_acc.black.begin());
    std::copy(qm.bias.begin(), qm.bias.end(), q_acc.white.begin());
    std::copy(qm.bias.begin(), qm.bias.end(), q_acc.black.begin());

    // Add starting pieces (pawns, knights, bishops, rooks, queens, kings)
    // For test, add some random features
    for (int feat : {0, 1, 2, 3, 12, 15, 60, 68, 85, 120, 200, 300, 450, 500}) {
        for (size_t i = 0; i < NNUE_K; ++i) {
            f_acc.white[i] += fm.weights[feat * NNUE_K + i];
            f_acc.black[i] += fm.weights[feat * NNUE_K + i];
            q_acc.white[i] += qm.weights[feat * NNUE_K + i];
            q_acc.black[i] += qm.weights[feat * NNUE_K + i];
        }
    }

    int score_f = eval_float(fm, f_acc, true);
    int score_q = eval_avx2(qm, q_acc, true);
    std::cout << "Float Eval: " << score_f << " cp\n";
    std::cout << "AVX2  Eval: " << score_q << " cp\n";
    std::cout << "Difference: " << std::abs(score_f - score_q) << " cp\n";

    // Benchmark throughput: 1,000,000 evaluations
    constexpr int N = 1000000;
    auto t0 = std::chrono::high_resolution_clock::now();
    volatile int dummy = 0;
    for (int i = 0; i < N; ++i) {
        dummy += eval_avx2(qm, q_acc, (i & 1));
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec_avx2 = std::chrono::duration<double>(t1 - t0).count();

    auto t2 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N; ++i) {
        dummy += eval_float(fm, f_acc, (i & 1));
    }
    auto t3 = std::chrono::high_resolution_clock::now();
    double sec_float = std::chrono::duration<double>(t3 - t2).count();

    std::cout << "AVX2 Throughput:  " << (N / sec_avx2 / 1000.0) << " kEvals/sec (" << (sec_avx2 * 1e9 / N) << " ns/eval)\n";
    std::cout << "Float Throughput: " << (N / sec_float / 1000.0) << " kEvals/sec (" << (sec_float * 1e9 / N) << " ns/eval)\n";
    std::cout << "Speedup factor:   " << (sec_float / sec_avx2) << "x\n";

    return 0;
}
