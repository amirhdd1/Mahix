// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "types.h"
#include "position.h"
#include <array>
#include <string>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <iostream>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif
#ifdef _MSC_VER
#include <intrin.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define MAHIX_HOT __attribute__((hot))
#define MAHIX_FORCE_INLINE __attribute__((always_inline))
#define MAHIX_HOT_INLINE __attribute__((hot, always_inline))
#elif defined(_MSC_VER)
#define MAHIX_HOT
#define MAHIX_FORCE_INLINE __forceinline
#define MAHIX_HOT_INLINE __forceinline
#else
#define MAHIX_HOT
#define MAHIX_FORCE_INLINE
#define MAHIX_HOT_INLINE
#endif

namespace mahix {

constexpr size_t NNUE_K = 1024; // Max Feature transformer output dimension (supports k=128..1024)
constexpr size_t NNUE_D1_IN_MAX = 512; // Max Dense1 input dimension (2*256 or pairwise 512)
constexpr size_t NNUE_M = 32;  // Dense hidden dimension
constexpr size_t NNUE_MAX_BUCKETS = 8;
constexpr size_t NNUE_PHASE_BUCKETS = 8;

struct Accumulator {
    int16_t* white = nullptr;
    int16_t* black = nullptr;
    Move dirty_move;
    Piece dirty_moving = NO_PIECE;
    Piece dirty_captured = NO_PIECE;
    uint8_t w_kb = 0;
    uint8_t b_kb = 0;
    uint8_t w_orient = 0;
    uint8_t b_orient = 56;
    bool computed[2] = {false, false};
};

struct AccumulatorStack {
    alignas(64) std::array<int16_t, MAX_PLY * 2 * NNUE_K> slab;
    std::array<Accumulator, MAX_PLY> accs;
    size_t bound_k = 0;

    void bind(size_t k) {
        if (k == 0) k = 256;
        if (bound_k == k && accs[0].white != nullptr) return;
        bound_k = k;
        int16_t* base = slab.data();
        for (size_t p = 0; p < MAX_PLY; ++p) {
            accs[p].white = base + (2 * p) * k;
            accs[p].black = base + (2 * p + 1) * k;
        }
    }

    Accumulator& operator[](size_t ply) { return accs[ply]; }
    const Accumulator& operator[](size_t ply) const { return accs[ply]; }
};

struct FinnyEntry {
    int16_t* acc = nullptr;
    std::array<Bitboard, 2> color_bb = {0ULL, 0ULL};
    std::array<Bitboard, 7> piece_bb = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    bool valid = false;
};

struct FinnyTable {
    alignas(64) std::array<int16_t, 2 * NNUE_MAX_BUCKETS * 2 * NNUE_K> slab;
    FinnyEntry entries[2][NNUE_MAX_BUCKETS][2];
    uint32_t weights_gen = 0;
    size_t bound_k = 0;

    void bind(size_t k) {
        if (k == 0) k = 256;
        if (bound_k == k && entries[0][0][0].acc != nullptr) return;
        bound_k = k;
        int16_t* ptr = slab.data();
        // Orientation outer-most so MNN7 (o==0) keeps all 8 active entries contiguous in 4 KB
        for (int o = 0; o < 2; ++o) {
            for (int s = 0; s < 2; ++s) {
                for (size_t b = 0; b < NNUE_MAX_BUCKETS; ++b) {
                    entries[s][b][o].acc = ptr;
                    entries[s][b][o].valid = false;
                    ptr += k;
                }
            }
        }
    }

    void clear() {
        for (int s = 0; s < 2; ++s) {
            for (size_t b = 0; b < NNUE_MAX_BUCKETS; ++b) {
                for (int o = 0; o < 2; ++o) {
                    entries[s][b][o].valid = false;
                }
            }
        }
    }
};

class NNUE {
public:
    static bool load_weights(const std::string& path);
    static bool is_loaded() { return s_loaded; }
    static size_t active_k() { return s_k; }
    static bool is_mnn8() { return s_is_mnn8; }
    static bool is_mnn9() { return s_is_mnn9; }
    static bool is_mnn10() { return s_is_mnn10; }
    static bool is_mnn11() { return s_is_mnn11; }

    static inline uint8_t king_orient(Square ksq, Color side) {
        uint8_t rank_flip = (side == WHITE) ? 0 : 56;
        if (!s_is_mnn8 && !s_is_mnn9 && !s_is_mnn10 && !s_is_mnn11) return rank_flip;
        uint8_t hm_flip = ((ksq & 7) >= 4) ? 7 : 0;
        return rank_flip ^ hm_flip;
    }

    static inline uint8_t king_bucket(Square ksq, Color side = WHITE) {
        if (s_is_mnn10 || s_is_mnn11) {
            int k_can = static_cast<int>(ksq) ^ static_cast<int>(king_orient(ksq, side));
            int file_half = (k_can & 7) >> 1;            // 0 = flank (a-b / g-h), 1 = center (c-d / e-f)
            int active_rank = ((k_can >> 3) >= 2) ? 1 : 0; // 0 = home ranks 1-2, 1 = active ranks 3-8
            return static_cast<uint8_t>((active_rank << 1) | file_half);
        }
        if (s_is_mnn9) {
            int k_can = static_cast<int>(ksq) ^ static_cast<int>(king_orient(ksq, side));
            int kr = k_can >> 3;
            int kf = k_can & 7;
            if (kr == 0) return static_cast<uint8_t>(kf);
            if (kr == 1) return static_cast<uint8_t>(4 + (kf >> 1));
            return static_cast<uint8_t>(6 + (kf >> 1));
        }
        if (!s_is_mnn8) {
            return static_cast<uint8_t>((ksq & 7) >> 1);
        }
        int k_can = static_cast<int>(ksq) ^ static_cast<int>(king_orient(ksq, side));
        int file_half = (k_can & 7) >> 1;      // 0 = flank (a-b/g-h), 1 = center (c-d/e-f)
        int rank_half = (k_can >> 5) & 1;      // 0 = own half (ranks 1-4), 1 = advanced half (ranks 5-8)
        return static_cast<uint8_t>((rank_half << 1) | file_half);
    }

    static inline bool needs_king_bucket_refresh(Piece moving, Move m) {
        if (s_num_buckets <= 1 || piece_type(moving) != KING) return false;
        Color side = piece_color(moving);
        return king_bucket(m.to(), side) != king_bucket(m.from(), side) ||
               king_orient(m.to(), side) != king_orient(m.from(), side);
    }

    static inline size_t phase_bucket(int piece_count) {
        int b = (piece_count - 2) >> 2;
        return static_cast<size_t>(std::min(7, std::max(0, b)));
    }

    // Full computation of accumulator from scratch or FinnyTable delta
    static void compute_accumulator(const Position& pos, Accumulator& acc);
    static void compute_single_side(const Position& pos, Accumulator& acc, Color side);
    static void refresh_side_finny(const Position& pos, Accumulator& acc, Color side, FinnyTable& finny);

    // Incremental update methods
    static void add_piece(Accumulator& acc, Piece piece, Square sq);
    static void remove_piece(Accumulator& acc, Piece piece, Square sq);
    static void add_piece_side(Accumulator& acc, Color side, Piece piece, Square sq);
    static void remove_piece_side(Accumulator& acc, Color side, Piece piece, Square sq);
    static void copy_active(Accumulator& dst, const Accumulator& src);
    static void apply_lazy_move(Accumulator& next, const Accumulator& curr, Move m, Piece moving, Piece captured);
    static void apply_lazy_move_side(Accumulator& next, const Accumulator& curr, Color side, Move m, Piece moving, Piece captured);
    static void update_move(Accumulator& next, const Accumulator& curr, const Position& pos, Move m);

    // Forward pass given precomputed accumulator, side to move, and piece count -> score in centipawns
    static int evaluate(const Accumulator& acc, Color turn, int piece_count = 32);

    // Direct convenience evaluation from Position
    static int evaluate(const Position& pos);

private:
    static bool s_loaded;
    static uint32_t s_weights_gen;
    static bool s_use_screlu; // True when loaded from MNN3..MNN9 (SCReLU: clamp(x, 0, 1)^2)
    static bool s_has_hidden2; // True when loaded from MNN5..MNN9 (2nd hidden layer: 32 -> 32 -> 1)
    static bool s_has_psqt_skip; // True when loaded from MNN7..MNN9 (Direct 8-Phase 256 -> 1 SCReLU Accumulator Skip-PSQT Head)
    static bool s_is_mnn8; // True when loaded from MNN8 (HalfKAv2_hm King Canonicalization + 4x4 Quadrant Buckets + Per-Phase Dense1)
    static bool s_is_mnn9; // True when loaded from MNN9 (HalfKAv2_hm 8 Balanced King Buckets + Shared 16KB Dense1)
    static bool s_is_mnn10; // True when loaded from MN10 (4-HM Home/Active Shallow-Wide SCReLU -> 8 Phase Buckets)
    static bool s_is_mnn11; // True when loaded from MN11 (4-HM Home/Active Pairwise 512->256 + Dense1+H2+SkipPSQT)
    static size_t s_num_buckets; // 1 for MNN1/MNN3, 4 for MNN4..MNN8/MN10/MN11, 8 for MNN9
    static size_t s_num_phase_buckets; // 1 for MNN1..MNN5, 8 for MNN6..MNN9/MN10/MN11
    static size_t s_k; // Active feature transformer dimension (128..1024)

    // Fixed-point scaling parameters
    static constexpr float S1 = 508.0f; // Scale for accumulator: 508 / 4 = 127
    static constexpr float S2 = 64.0f;  // Scale for dense 1 weights

    // Model parameters in int16 / int8 / float
    alignas(64) static std::array<int16_t, NNUE_K> s_feature_bias;
    alignas(64) static std::array<int16_t, NNUE_MAX_BUCKETS * 768 * NNUE_K> s_feature_weights;
    alignas(64) static std::array<int8_t, NNUE_PHASE_BUCKETS * NNUE_M * NNUE_D1_IN_MAX> s_dense1_weights;
    alignas(64) static std::array<int8_t, NNUE_PHASE_BUCKETS * (NNUE_D1_IN_MAX / 4) * NNUE_M * 4> s_dense1_sparse;
    alignas(64) static std::array<int32_t, NNUE_PHASE_BUCKETS * NNUE_M> s_dense1_bias;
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

    template <size_t K>
    MAHIX_HOT
    static void refresh_side_finny_impl(const Position& pos, Accumulator& acc, Color side, FinnyTable& finny);
    template <size_t K>
    MAHIX_HOT
    static void apply_lazy_move_impl(Accumulator& next, const Accumulator& curr, Move m, Piece moving, Piece captured);
    template <size_t K>
    MAHIX_HOT
    static void apply_lazy_move_side_impl(Accumulator& next, const Accumulator& curr, Color side, Move m, Piece moving, Piece captured);
    template <size_t K, bool HasPsqtSkip, bool HasHidden2, bool IsMnn8>
    MAHIX_HOT
    static int evaluate_screlu_impl(const Accumulator& acc, Color turn, int piece_count);
    template <bool HasPsqtSkip, bool HasHidden2, bool IsMnn8, bool UseSCReLU>
    MAHIX_HOT_INLINE
    static inline int evaluate_dense_head_impl(const int32_t* h32, const uint8_t* nz_idx, size_t nnz, size_t pb, const int32_t* psqt_lanes);
    template <size_t K>
    MAHIX_HOT
    static int evaluate_wide_screlu_impl(const Accumulator& acc, Color turn, int piece_count);
    template <size_t K>
    MAHIX_HOT
    static int evaluate_pairwise_impl(const Accumulator& acc, Color turn, int piece_count);
};

} // namespace mahix
