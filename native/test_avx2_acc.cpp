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

struct QuantAcc {
    alignas(64) std::array<int16_t, NNUE_K> white;
    alignas(64) std::array<int16_t, NNUE_K> black;
};

struct FloatAcc {
    alignas(64) std::array<float, NNUE_K> white;
    alignas(64) std::array<float, NNUE_K> black;
};

alignas(64) std::array<int16_t, 768 * NNUE_K> q_weights;
alignas(64) std::array<float, 768 * NNUE_K> f_weights;

inline void add_piece_avx2(QuantAcc& acc, int w_feat, int b_feat) {
    const int16_t* w_w = &q_weights[w_feat * NNUE_K];
    const int16_t* b_w = &q_weights[b_feat * NNUE_K];

    for (size_t i = 0; i < NNUE_K; i += 16) {
        __m256i aw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.white[i]));
        __m256i fw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_w[i]));
        _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.white[i]), _mm256_add_epi16(aw, fw));

        __m256i ab = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.black[i]));
        __m256i fb = _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_w[i]));
        _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.black[i]), _mm256_add_epi16(ab, fb));
    }
}

inline void add_piece_float(FloatAcc& acc, int w_feat, int b_feat) {
    const float* w_w = &f_weights[w_feat * NNUE_K];
    const float* b_w = &f_weights[b_feat * NNUE_K];

    for (size_t i = 0; i < NNUE_K; ++i) {
        acc.white[i] += w_w[i];
        acc.black[i] += b_w[i];
    }
}

int main() {
    QuantAcc q_acc{};
    FloatAcc f_acc{};
    for (size_t i = 0; i < 768 * NNUE_K; ++i) {
        q_weights[i] = static_cast<int16_t>(i % 31);
        f_weights[i] = static_cast<float>(i % 31);
    }

    constexpr int N = 10000000;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N; ++i) {
        add_piece_avx2(q_acc, i % 768, (i + 1) % 768);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec_avx2 = std::chrono::duration<double>(t1 - t0).count();

    auto t2 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N; ++i) {
        add_piece_float(f_acc, i % 768, (i + 1) % 768);
    }
    auto t3 = std::chrono::high_resolution_clock::now();
    double sec_float = std::chrono::duration<double>(t3 - t2).count();

    std::cout << "q_acc sum: " << q_acc.white[0] << ", f_acc sum: " << f_acc.white[0] << "\n";
    std::cout << "AVX2 Accumulator Updates:  " << (N / sec_avx2 / 1000000.0) << " MUpdates/sec (" << (sec_avx2 * 1e9 / N) << " ns/update)\n";
    std::cout << "Float Accumulator Updates: " << (N / sec_float / 1000000.0) << " MUpdates/sec (" << (sec_float * 1e9 / N) << " ns/update)\n";
    std::cout << "Update Speedup factor:     " << (sec_float / sec_avx2) << "x\n";

    return 0;
}
