#pragma once

#include "types.h"
#include "position.h"
#include <array>
#include <string>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <immintrin.h>

namespace mahix {

constexpr size_t NNUE_K = 256; // Max Feature transformer output dimension (supports k=128 and k=256)
constexpr size_t NNUE_M = 32;  // Dense hidden dimension
constexpr size_t NNUE_MAX_BUCKETS = 4;
constexpr size_t NNUE_PHASE_BUCKETS = 8;

struct Accumulator {
    alignas(64) std::array<int16_t, NNUE_K> white;
    alignas(64) std::array<int16_t, NNUE_K> black;
    uint8_t w_kb = 0;
    uint8_t b_kb = 0;
    bool computed = false;
    Move dirty_move;
    Piece dirty_moving = NO_PIECE;
    Piece dirty_captured = NO_PIECE;
};

class NNUE {
public:
    static bool load_weights(const std::string& path);
    static bool is_loaded() { return s_loaded; }

    static inline uint8_t king_bucket(Square ksq) {
        return static_cast<uint8_t>((ksq & 7) >> 1);
    }

    static inline bool needs_king_bucket_refresh(Piece moving, Move m) {
        return s_num_buckets == 4 && piece_type(moving) == KING && king_bucket(m.to()) != king_bucket(m.from());
    }

    static inline size_t phase_bucket(int piece_count) {
        int b = (piece_count - 2) >> 2;
        return static_cast<size_t>(std::min(7, std::max(0, b)));
    }

    // Full computation of accumulator from scratch
    static void compute_accumulator(const Position& pos, Accumulator& acc);
    static void compute_single_side(const Position& pos, Accumulator& acc, Color side);

    // Incremental update methods
    static void add_piece(Accumulator& acc, Piece piece, Square sq);
    static void remove_piece(Accumulator& acc, Piece piece, Square sq);
    static void add_piece_side(Accumulator& acc, Color side, Piece piece, Square sq);
    static void remove_piece_side(Accumulator& acc, Color side, Piece piece, Square sq);
    static void copy_active(Accumulator& dst, const Accumulator& src);
    static void apply_lazy_move(Accumulator& next, const Accumulator& curr, Move m, Piece moving, Piece captured);
    static void update_move(Accumulator& next, const Accumulator& curr, const Position& pos, Move m);

    // Forward pass given precomputed accumulator, side to move, and piece count -> score in centipawns
    static int evaluate(const Accumulator& acc, Color turn, int piece_count = 32);

    // Direct convenience evaluation from Position
    static int evaluate(const Position& pos);

private:
    static bool s_loaded;
    static bool s_use_screlu; // True when loaded from MNN3..MNN7 (SCReLU: clamp(x, 0, 1)^2)
    static bool s_has_hidden2; // True when loaded from MNN5..MNN7 (2nd hidden layer: 32 -> 32 -> 1)
    static bool s_has_psqt_skip; // True when loaded from MNN7 (Direct 8-Phase 256 -> 1 SCReLU Accumulator Skip-PSQT Head)
    static size_t s_num_buckets; // 1 for MNN1/MNN3, 4 for MNN4..MNN7
    static size_t s_num_phase_buckets; // 1 for MNN1..MNN5, 8 for MNN6/MNN7
    static size_t s_k; // Active feature transformer dimension (128 or 256)

    // Fixed-point scaling parameters
    static constexpr float S1 = 508.0f; // Scale for accumulator: 508 / 4 = 127
    static constexpr float S2 = 64.0f;  // Scale for dense 1 weights

    // Model parameters in int16 / int8 / float
    alignas(64) static std::array<int16_t, NNUE_K> s_feature_bias;
    alignas(64) static std::array<int16_t, NNUE_MAX_BUCKETS * 768 * NNUE_K> s_feature_weights;
    alignas(64) static std::array<int8_t, NNUE_M * (2 * NNUE_K)> s_dense1_weights;
    alignas(64) static std::array<int8_t, (2 * NNUE_K / 4) * NNUE_M * 4> s_dense1_sparse;
    alignas(64) static std::array<int32_t, NNUE_M> s_dense1_bias;
    alignas(64) static std::array<float, NNUE_PHASE_BUCKETS * NNUE_M> s_dense2_weights_scaled;
    alignas(64) static std::array<float, NNUE_PHASE_BUCKETS> s_dense2_bias;
    alignas(64) static std::array<float, NNUE_PHASE_BUCKETS * NNUE_M * NNUE_M> s_hidden2_weights_t;
    alignas(64) static std::array<float, NNUE_PHASE_BUCKETS * NNUE_M> s_hidden2_bias;
    alignas(64) static std::array<float, NNUE_PHASE_BUCKETS * NNUE_M> s_dense3_weights_scaled;
    alignas(64) static std::array<int16_t, NNUE_PHASE_BUCKETS * (2 * NNUE_K)> s_psqt_skip_weights_q;

    static inline float sigmoid(float x) {
        return 1.0f / (1.0f + std::exp(-x));
    }

    static inline float win_prob_to_cp(float p) {
        p = std::max(1e-5f, std::min(1.0f - 1e-5f, p));
        return -400.0f * std::log10((1.0f - p) / p);
    }
};

} // namespace mahix
