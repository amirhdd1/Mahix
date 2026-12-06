#include "nnue.h"
#include <cstring>
#include <vector>

namespace mahix {

bool NNUE::s_loaded = false;
uint32_t NNUE::s_weights_gen = 0;
bool NNUE::s_use_screlu = false;
bool NNUE::s_has_hidden2 = false;
bool NNUE::s_has_psqt_skip = false;
bool NNUE::s_is_mnn8 = false;
bool NNUE::s_is_mnn9 = false;
bool NNUE::s_is_mnn10 = false;
bool NNUE::s_is_mnn11 = false;
size_t NNUE::s_num_buckets = 1;
size_t NNUE::s_num_phase_buckets = 1;
size_t NNUE::s_k = 128;
alignas(64) std::array<int16_t, NNUE_K> NNUE::s_feature_bias;
alignas(64) std::array<int16_t, NNUE_MAX_BUCKETS * 768 * NNUE_K> NNUE::s_feature_weights;
alignas(64) std::array<int8_t, NNUE_PHASE_BUCKETS * NNUE_M * NNUE_D1_IN_MAX> NNUE::s_dense1_weights;
alignas(64) std::array<int8_t, NNUE_PHASE_BUCKETS * (NNUE_D1_IN_MAX / 4) * NNUE_M * 4> NNUE::s_dense1_sparse;
alignas(64) std::array<int32_t, NNUE_PHASE_BUCKETS * NNUE_M> NNUE::s_dense1_bias;
alignas(64) std::array<float, NNUE_PHASE_BUCKETS * NNUE_M> NNUE::s_dense2_weights_scaled;
alignas(64) std::array<float, NNUE_PHASE_BUCKETS> NNUE::s_dense2_bias;
alignas(64) std::array<float, NNUE_PHASE_BUCKETS * NNUE_M * NNUE_M> NNUE::s_hidden2_weights_t;
alignas(64) std::array<float, NNUE_PHASE_BUCKETS * NNUE_M> NNUE::s_hidden2_bias;
alignas(64) std::array<float, NNUE_PHASE_BUCKETS * NNUE_M> NNUE::s_dense3_weights_scaled;
alignas(64) std::array<int16_t, NNUE_PHASE_BUCKETS * (2 * NNUE_K)> NNUE::s_psqt_skip_weights_q;

static constexpr std::array<uint64_t, 256> make_nz_lut() {
    std::array<uint64_t, 256> lut{};
    for (int m = 0; m < 256; ++m) {
        uint64_t val = 0;
        int count = 0;
        for (int b = 0; b < 8; ++b) {
            if (m & (1 << b)) {
                val |= (static_cast<uint64_t>(b) << (count * 8));
                ++count;
            }
        }
        lut[m] = val;
    }
    return lut;
}
alignas(64) static constexpr std::array<uint64_t, 256> s_nz_lut = make_nz_lut();

bool NNUE::load_weights(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "NNUE: Error - could not open " << path << std::endl;
        s_loaded = false;
        return false;
    }

    char magic[4];
    f.read(magic, 4);
    bool is_mnn1 = (std::memcmp(magic, "MNN1", 4) == 0);
    bool is_mnn3 = (std::memcmp(magic, "MNN3", 4) == 0);
    bool is_mnn4 = (std::memcmp(magic, "MNN4", 4) == 0);
    bool is_mnn5 = (std::memcmp(magic, "MNN5", 4) == 0);
    bool is_mnn6 = (std::memcmp(magic, "MNN6", 4) == 0);
    bool is_mnn7 = (std::memcmp(magic, "MNN7", 4) == 0);
    bool is_mnn8 = (std::memcmp(magic, "MNN8", 4) == 0);
    bool is_mnn9 = (std::memcmp(magic, "MNN9", 4) == 0);
    bool is_mnn10 = (std::memcmp(magic, "MN10", 4) == 0);
    bool is_mnn11 = (std::memcmp(magic, "MN11", 4) == 0);
    if (!is_mnn1 && !is_mnn3 && !is_mnn4 && !is_mnn5 && !is_mnn6 && !is_mnn7 && !is_mnn8 && !is_mnn9 && !is_mnn10 && !is_mnn11) {
        std::cerr << "NNUE: Invalid magic in " << path << std::endl;
        s_loaded = false;
        return false;
    }

    uint32_t k = 0, m = 0;
    f.read(reinterpret_cast<char*>(&k), 4);
    f.read(reinterpret_cast<char*>(&m), 4);

    bool dims_ok = false;
    if (is_mnn10) {
        dims_ok = (k == 256 || k == 512 || k == 768 || k == 1024) && (m == 0);
    } else if (is_mnn11) {
        dims_ok = (k == 256 || k == 512) && (m == NNUE_M);
    } else {
        dims_ok = (k == 128 || k == 256) && (m == NNUE_M);
    }
    if (!dims_ok) {
        std::cerr << "NNUE: Dimension mismatch! File has k=" << k << ", m=" << m << std::endl;
        s_loaded = false;
        return false;
    }

    size_t num_buckets = is_mnn9 ? 8 : ((is_mnn4 || is_mnn5 || is_mnn6 || is_mnn7 || is_mnn8 || is_mnn10 || is_mnn11) ? 4 : 1);
    size_t num_phase_buckets = (is_mnn6 || is_mnn7 || is_mnn8 || is_mnn9 || is_mnn10 || is_mnn11) ? NNUE_PHASE_BUCKETS : 1;
    size_t num_d1_phase_buckets = is_mnn8 ? NNUE_PHASE_BUCKETS : 1;
    size_t num_ft_weights = num_buckets * 768 * k;
    size_t d1_in = is_mnn10 ? 0 : (is_mnn11 ? k : (2 * k));
    size_t psqt_in = (is_mnn10 || is_mnn7 || is_mnn8 || is_mnn9) ? (2 * k) : (is_mnn11 ? k : 0);

    // Temporary float buffers to read original float weights
    std::vector<float> f_bias(k);
    std::vector<float> f_weights(num_ft_weights);
    std::vector<float> f_d1_w(is_mnn10 ? 0 : (num_d1_phase_buckets * NNUE_M * d1_in));
    std::vector<float> f_d1_b(is_mnn10 ? 0 : (num_d1_phase_buckets * NNUE_M));
    std::vector<float> f_d2_w(is_mnn10 ? 0 : (num_phase_buckets * NNUE_M), 0.0f);
    std::vector<float> f_d2_b(num_phase_buckets, 0.0f);
    std::vector<float> f_h2_w(is_mnn10 ? 0 : (num_phase_buckets * NNUE_M * NNUE_M), 0.0f);
    std::vector<float> f_h2_b(is_mnn10 ? 0 : (num_phase_buckets * NNUE_M), 0.0f);
    std::vector<float> f_d3_w(is_mnn10 ? 0 : (num_phase_buckets * NNUE_M), 0.0f);
    std::vector<float> f_psqt_skip_w(psqt_in > 0 ? (num_phase_buckets * psqt_in) : 0, 0.0f);

    f.read(reinterpret_cast<char*>(f_bias.data()), sizeof(float) * k);
    f.read(reinterpret_cast<char*>(f_weights.data()), sizeof(float) * num_ft_weights);
    if (is_mnn10) {
        f.read(reinterpret_cast<char*>(f_psqt_skip_w.data()), sizeof(float) * (num_phase_buckets * psqt_in));
        f.read(reinterpret_cast<char*>(f_d2_b.data()), sizeof(float) * num_phase_buckets);
    } else {
        f.read(reinterpret_cast<char*>(f_d1_w.data()), sizeof(float) * (num_d1_phase_buckets * NNUE_M * d1_in));
        f.read(reinterpret_cast<char*>(f_d1_b.data()), sizeof(float) * (num_d1_phase_buckets * NNUE_M));
        f.read(reinterpret_cast<char*>(f_d2_w.data()), sizeof(float) * (num_phase_buckets * NNUE_M));
        f.read(reinterpret_cast<char*>(f_d2_b.data()), sizeof(float) * num_phase_buckets);

        if (is_mnn5 || is_mnn6 || is_mnn7 || is_mnn8 || is_mnn9 || is_mnn11) {
            f.read(reinterpret_cast<char*>(f_h2_w.data()), sizeof(float) * (num_phase_buckets * NNUE_M * NNUE_M));
            f.read(reinterpret_cast<char*>(f_h2_b.data()), sizeof(float) * (num_phase_buckets * NNUE_M));
            f.read(reinterpret_cast<char*>(f_d3_w.data()), sizeof(float) * (num_phase_buckets * NNUE_M));
        }
        if (is_mnn7 || is_mnn8 || is_mnn9 || is_mnn11) {
            f.read(reinterpret_cast<char*>(f_psqt_skip_w.data()), sizeof(float) * (num_phase_buckets * psqt_in));
        }
    }

    if (!f.good()) {
        std::cerr << "NNUE: Error reading weights from " << path << std::endl;
        s_loaded = false;
        return false;
    }

    s_use_screlu = (is_mnn3 || is_mnn4 || is_mnn5 || is_mnn6 || is_mnn7 || is_mnn8 || is_mnn9 || is_mnn10 || is_mnn11);
    s_has_hidden2 = (is_mnn5 || is_mnn6 || is_mnn7 || is_mnn8 || is_mnn9 || is_mnn11);
    s_has_psqt_skip = (is_mnn7 || is_mnn8 || is_mnn9 || is_mnn10 || is_mnn11);
    s_is_mnn8 = is_mnn8;
    s_is_mnn9 = is_mnn9;
    s_is_mnn10 = is_mnn10;
    s_is_mnn11 = is_mnn11;
    s_num_buckets = num_buckets;
    s_num_phase_buckets = num_phase_buckets;
    s_k = k;

    // Quantize into fixed-point representations for AVX2 execution
    for (size_t i = 0; i < s_k; ++i) {
        s_feature_bias[i] = static_cast<int16_t>(std::round(f_bias[i] * S1));
    }
    for (size_t i = 0; i < num_ft_weights; ++i) {
        s_feature_weights[i] = static_cast<int16_t>(std::round(f_weights[i] * S1));
    }
    if (!is_mnn10) {
        size_t num_chunks = d1_in / 4;
        size_t d1_stride = NNUE_M * NNUE_D1_IN_MAX;
        size_t d1_sparse_stride = (NNUE_D1_IN_MAX / 4) * NNUE_M * 4;
        for (size_t pb = 0; pb < NNUE_PHASE_BUCKETS; ++pb) {
            size_t src_d1_pb = (pb < num_d1_phase_buckets) ? pb : 0;
            for (size_t i = 0; i < NNUE_M * d1_in; ++i) {
                float val = std::round(f_d1_w[src_d1_pb * (NNUE_M * d1_in) + i] * S2);
                val = std::max(-128.0f, std::min(127.0f, val));
                s_dense1_weights[pb * d1_stride + i] = static_cast<int8_t>(val);
            }
            // Pre-permute 4-byte chunks within each 32-byte block (2<->4, 3<->5) to match
            // unpermuted _mm256_packus_epi16 output, eliminating 16 vpermq instructions per eval.
            static constexpr size_t kPackChunkPerm[8] = {0, 1, 4, 5, 2, 3, 6, 7};
            for (size_t c = 0; c < num_chunks; ++c) {
                size_t perm_c = (c & ~size_t(7)) | kPackChunkPerm[c & 7];
                for (size_t j = 0; j < NNUE_M; ++j) {
                    for (size_t r = 0; r < 4; ++r) {
                        s_dense1_sparse[pb * d1_sparse_stride + (perm_c * NNUE_M + j) * 4 + r] =
                            s_dense1_weights[pb * d1_stride + j * d1_in + 4 * c + r];
                    }
                }
            }
            for (size_t j = 0; j < NNUE_M; ++j) {
                s_dense1_bias[pb * NNUE_M + j] = static_cast<int32_t>(std::round(f_d1_b[src_d1_pb * NNUE_M + j] * (127.0f * S2)));
            }
        }
    }
    const float psqt_q_scale = is_mnn10 ? 1024.0f : 8192.0f;
    const float psqt_q_max = is_mnn10 ? 2047.0f : 32767.0f;
    for (size_t pb = 0; pb < NNUE_PHASE_BUCKETS; ++pb) {
        size_t src_pb = (pb < num_phase_buckets) ? pb : 0;
        s_dense2_bias[pb] = f_d2_b[src_pb];
        if (!is_mnn10) {
            for (size_t j = 0; j < NNUE_M; ++j) {
                float d2w = f_d2_w[src_pb * NNUE_M + j];
                s_dense2_weights_scaled[pb * NNUE_M + j] = s_use_screlu ? d2w : (d2w / (127.0f * S2));
                s_hidden2_bias[pb * NNUE_M + j] = f_h2_b[src_pb * NNUE_M + j];
                s_dense3_weights_scaled[pb * NNUE_M + j] = f_d3_w[src_pb * NNUE_M + j];
                for (size_t i = 0; i < NNUE_M; ++i) {
                    // Transpose [out_j, in_i] -> [in_i, out_j] for contiguous 32-wide AVX2 FMA
                    s_hidden2_weights_t[(pb * NNUE_M + i) * NNUE_M + j] = f_h2_w[(src_pb * NNUE_M + j) * NNUE_M + i];
                }
            }
        }
        for (size_t i = 0; i < psqt_in; ++i) {
            float pw = s_has_psqt_skip ? f_psqt_skip_w[src_pb * psqt_in + i] : 0.0f;
            float pw_q = std::max(-psqt_q_max, std::min(psqt_q_max, std::round(pw * psqt_q_scale)));
            s_psqt_skip_weights_q[pb * (2 * NNUE_K) + i] = static_cast<int16_t>(pw_q);
        }
    }

    s_loaded = true;
    ++s_weights_gen;
    const char* arch_desc =
        is_mnn11 ? "MN11 4-HM Pairwise + Dense1+H2+SkipPSQT"
      : is_mnn10 ? "MN10 4-HM Shallow-Wide SCReLU -> 8 PhaseBuckets"
      : is_mnn9  ? "MNN9 HalfKAv2_hm 8-KingBucket x 8-PhaseBucket Shared-Dense1+Dense2+H2+SkipPSQT"
      : is_mnn8  ? "MNN8 HalfKAv2_hm 4x4-Quadrant x 8-PhaseBucket Dense1+Dense2+H2+SkipPSQT"
      : is_mnn7  ? "MNN7 4-KingBucket x 8-PhaseBucket 2-Layer SCReLU + 256->1 Skip-PSQT Head"
      : is_mnn6  ? "MNN6 4-KingBucket x 8-PhaseBucket 2-Layer SCReLU"
      : is_mnn5  ? "MNN5 4-Bucket 2-Hidden-Layer SCReLU"
      : is_mnn4  ? "MNN4 4-Bucket SCReLU"
      : s_use_screlu ? "MNN3 SCReLU" : "MNN1 CReLU";
    std::cout << "NNUE: Successfully loaded and quantized AVX2 neural weights ("
              << arch_desc << ", k=" << s_k << ") from " << path << std::endl;
    return true;
}

void NNUE::compute_single_side(const Position& pos, Accumulator& acc, Color side) {
    if (side == WHITE) {
        std::memcpy(acc.white, s_feature_bias.data(), s_k * sizeof(int16_t));
        Square wk = pos.king_square(WHITE);
        uint8_t w_kb = (s_num_buckets > 1) ? king_bucket(wk, WHITE) : 0;
        uint8_t w_or = king_orient(wk, WHITE);
        acc.w_kb = w_kb;
        acc.w_orient = w_or;
        int w_base = static_cast<int>(w_kb) * 768;

        for (int pt = 1; pt <= 6; ++pt) {
            PieceType ptype = static_cast<PieceType>(pt);
            int pt_idx = pt - 1;
            Bitboard w_bb = pos.pieces(ptype, WHITE);
            while (w_bb) {
                Square sq = pop_lsb(w_bb);
                int w_feat = w_base + pt_idx * 64 + (sq ^ w_or);
                const int16_t* w_w = &s_feature_weights[w_feat * s_k];
                for (size_t i = 0; i < s_k; i += 16) {
                    __m256i aw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.white[i]));
                    __m256i fw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_w[i]));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.white[i]), _mm256_add_epi16(aw, fw));
                }
            }
            Bitboard b_bb = pos.pieces(ptype, BLACK);
            while (b_bb) {
                Square sq = pop_lsb(b_bb);
                int w_feat = w_base + (6 + pt_idx) * 64 + (sq ^ w_or);
                const int16_t* w_w = &s_feature_weights[w_feat * s_k];
                for (size_t i = 0; i < s_k; i += 16) {
                    __m256i aw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.white[i]));
                    __m256i fw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_w[i]));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.white[i]), _mm256_add_epi16(aw, fw));
                }
            }
        }
    } else {
        std::memcpy(acc.black, s_feature_bias.data(), s_k * sizeof(int16_t));
        Square bk = pos.king_square(BLACK);
        uint8_t b_kb = (s_num_buckets > 1) ? king_bucket(bk, BLACK) : 0;
        uint8_t b_or = king_orient(bk, BLACK);
        acc.b_kb = b_kb;
        acc.b_orient = b_or;
        int b_base = static_cast<int>(b_kb) * 768;

        for (int pt = 1; pt <= 6; ++pt) {
            PieceType ptype = static_cast<PieceType>(pt);
            int pt_idx = pt - 1;
            Bitboard w_bb = pos.pieces(ptype, WHITE);
            while (w_bb) {
                Square sq = pop_lsb(w_bb);
                int b_feat = b_base + (6 + pt_idx) * 64 + (sq ^ b_or);
                const int16_t* b_w = &s_feature_weights[b_feat * s_k];
                for (size_t i = 0; i < s_k; i += 16) {
                    __m256i ab = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.black[i]));
                    __m256i fb = _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_w[i]));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.black[i]), _mm256_add_epi16(ab, fb));
                }
            }
            Bitboard b_bb = pos.pieces(ptype, BLACK);
            while (b_bb) {
                Square sq = pop_lsb(b_bb);
                int b_feat = b_base + pt_idx * 64 + (sq ^ b_or);
                const int16_t* b_w = &s_feature_weights[b_feat * s_k];
                for (size_t i = 0; i < s_k; i += 16) {
                    __m256i ab = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.black[i]));
                    __m256i fb = _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_w[i]));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.black[i]), _mm256_add_epi16(ab, fb));
                }
            }
        }
    }
}

void NNUE::compute_accumulator(const Position& pos, Accumulator& acc) {
    std::memcpy(acc.white, s_feature_bias.data(), s_k * sizeof(int16_t));
    std::memcpy(acc.black, s_feature_bias.data(), s_k * sizeof(int16_t));

    Square wk = pos.king_square(WHITE);
    Square bk = pos.king_square(BLACK);
    acc.w_kb = (s_num_buckets > 1) ? king_bucket(wk, WHITE) : 0;
    acc.b_kb = (s_num_buckets > 1) ? king_bucket(bk, BLACK) : 0;
    acc.w_orient = king_orient(wk, WHITE);
    acc.b_orient = king_orient(bk, BLACK);
    int w_base = static_cast<int>(acc.w_kb) * 768;
    int b_base = static_cast<int>(acc.b_kb) * 768;

    for (int pt = 1; pt <= 6; ++pt) {
        PieceType ptype = static_cast<PieceType>(pt);
        int pt_idx = pt - 1;

        // White pieces
        Bitboard w_bb = pos.pieces(ptype, WHITE);
        while (w_bb) {
            Square sq = pop_lsb(w_bb);
            int w_feat = w_base + pt_idx * 64 + (sq ^ acc.w_orient);
            int b_feat = b_base + (6 + pt_idx) * 64 + (sq ^ acc.b_orient);

            const int16_t* w_w = &s_feature_weights[w_feat * s_k];
            const int16_t* b_w = &s_feature_weights[b_feat * s_k];

            for (size_t i = 0; i < s_k; i += 16) {
                __m256i aw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.white[i]));
                __m256i fw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_w[i]));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.white[i]), _mm256_add_epi16(aw, fw));

                __m256i ab = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.black[i]));
                __m256i fb = _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_w[i]));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.black[i]), _mm256_add_epi16(ab, fb));
            }
        }

        // Black pieces
        Bitboard b_bb = pos.pieces(ptype, BLACK);
        while (b_bb) {
            Square sq = pop_lsb(b_bb);
            int w_feat = w_base + (6 + pt_idx) * 64 + (sq ^ acc.w_orient);
            int b_feat = b_base + pt_idx * 64 + (sq ^ acc.b_orient);

            const int16_t* w_w = &s_feature_weights[w_feat * s_k];
            const int16_t* b_w = &s_feature_weights[b_feat * s_k];

            for (size_t i = 0; i < s_k; i += 16) {
                __m256i aw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.white[i]));
                __m256i fw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_w[i]));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.white[i]), _mm256_add_epi16(aw, fw));

                __m256i ab = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.black[i]));
                __m256i fb = _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_w[i]));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.black[i]), _mm256_add_epi16(ab, fb));
            }
        }
    }
    acc.computed[WHITE] = true;
    acc.computed[BLACK] = true;
}

template <size_t K>
void NNUE::refresh_side_finny_impl(const Position& pos, Accumulator& acc, Color side, FinnyTable& finny) {
    if (finny.bound_k != K) {
        finny.bind(K);
        finny.weights_gen = s_weights_gen;
    } else if (finny.weights_gen != s_weights_gen) {
        finny.clear();
        finny.weights_gen = s_weights_gen;
    }

    Square ksq = pos.king_square(side);
    uint8_t kb = (s_num_buckets > 1) ? king_bucket(ksq, side) : 0;
    uint8_t orient = king_orient(ksq, side);
    uint8_t orient_hm = (orient & 7) ? 1 : 0;

    if (side == WHITE) {
        acc.w_kb = kb;
        acc.w_orient = orient;
        acc.computed[WHITE] = true;
    } else {
        acc.b_kb = kb;
        acc.b_orient = orient;
        acc.computed[BLACK] = true;
    }

    FinnyEntry& entry = finny.entries[side][kb][orient_hm];
    int base = static_cast<int>(kb) * 768;

    const int16_t* adds[64];
    const int16_t* subs[64];
    int n_add = 0;
    int n_sub = 0;

    bool was_valid = entry.valid;
    Bitboard old_color_w = was_valid ? entry.color_bb[WHITE] : 0ULL;
    Bitboard old_color_b = was_valid ? entry.color_bb[BLACK] : 0ULL;

    for (int pt = 1; pt <= 6; ++pt) {
        PieceType ptype = static_cast<PieceType>(pt);
        int pt_idx = pt - 1;
        Bitboard old_pt = was_valid ? entry.piece_bb[pt] : 0ULL;

        Bitboard cur_w = pos.pieces(ptype, WHITE);
        Bitboard old_w = old_pt & old_color_w;
        Bitboard add_w = cur_w & ~old_w;
        Bitboard sub_w = old_w & ~cur_w;
        int w_off = base + (side == WHITE ? pt_idx : (6 + pt_idx)) * 64;
        while (add_w) {
            Square sq = pop_lsb(add_w);
            adds[n_add++] = &s_feature_weights[(w_off + (sq ^ orient)) * K];
        }
        while (sub_w) {
            Square sq = pop_lsb(sub_w);
            subs[n_sub++] = &s_feature_weights[(w_off + (sq ^ orient)) * K];
        }

        Bitboard cur_b = pos.pieces(ptype, BLACK);
        Bitboard old_b = old_pt & old_color_b;
        Bitboard add_b = cur_b & ~old_b;
        Bitboard sub_b = old_b & ~cur_b;
        int b_off = base + (side == BLACK ? pt_idx : (6 + pt_idx)) * 64;
        while (add_b) {
            Square sq = pop_lsb(add_b);
            adds[n_add++] = &s_feature_weights[(b_off + (sq ^ orient)) * K];
        }
        while (sub_b) {
            Square sq = pop_lsb(sub_b);
            subs[n_sub++] = &s_feature_weights[(b_off + (sq ^ orient)) * K];
        }

        entry.piece_bb[pt] = cur_w | cur_b;
    }

    entry.color_bb[WHITE] = pos.pieces(WHITE);
    entry.color_bb[BLACK] = pos.pieces(BLACK);
    entry.valid = true;

    int16_t* dst = (side == WHITE) ? acc.white : acc.black;
    const int16_t* src_base = was_valid ? entry.acc : s_feature_bias.data();

    for (size_t i = 0; i < K; i += 64) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src_base[i + 0]));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src_base[i + 16]));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src_base[i + 32]));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src_base[i + 48]));

        for (int a = 0; a < n_add; ++a) {
            const int16_t* w = adds[a] + i;
            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 0)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
        }
        for (int s = 0; s < n_sub; ++s) {
            const int16_t* w = subs[s] + i;
            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 0)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
        }

        _mm256_store_si256(reinterpret_cast<__m256i*>(&entry.acc[i + 0]), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&entry.acc[i + 16]), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&entry.acc[i + 32]), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&entry.acc[i + 48]), v3);

        _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 0]), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 16]), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 32]), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 48]), v3);
    }
}

void NNUE::refresh_side_finny(const Position& pos, Accumulator& acc, Color side, FinnyTable& finny) {
    switch (s_k) {
        case 1024: refresh_side_finny_impl<1024>(pos, acc, side, finny); break;
        case 768:  refresh_side_finny_impl<768>(pos, acc, side, finny); break;
        case 512:  refresh_side_finny_impl<512>(pos, acc, side, finny); break;
        case 256:  refresh_side_finny_impl<256>(pos, acc, side, finny); break;
        default:   refresh_side_finny_impl<128>(pos, acc, side, finny); break;
    }
}

void NNUE::add_piece(Accumulator& acc, Piece piece, Square sq) {
    if (piece == NO_PIECE) return;
    PieceType pt = piece_type(piece);
    Color c = piece_color(piece);
    int pt_idx = pt - 1;

    int w_feat = static_cast<int>(acc.w_kb) * 768 + (c == WHITE ? pt_idx : (6 + pt_idx)) * 64 + (sq ^ acc.w_orient);
    int b_feat = static_cast<int>(acc.b_kb) * 768 + (c == BLACK ? pt_idx : (6 + pt_idx)) * 64 + (sq ^ acc.b_orient);

    const int16_t* w_w = &s_feature_weights[w_feat * s_k];
    const int16_t* b_w = &s_feature_weights[b_feat * s_k];

    for (size_t i = 0; i < s_k; i += 16) {
        __m256i aw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.white[i]));
        __m256i fw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_w[i]));
        _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.white[i]), _mm256_add_epi16(aw, fw));

        __m256i ab = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.black[i]));
        __m256i fb = _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_w[i]));
        _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.black[i]), _mm256_add_epi16(ab, fb));
    }
}

void NNUE::remove_piece(Accumulator& acc, Piece piece, Square sq) {
    if (piece == NO_PIECE) return;
    PieceType pt = piece_type(piece);
    Color c = piece_color(piece);
    int pt_idx = pt - 1;

    int w_feat = static_cast<int>(acc.w_kb) * 768 + (c == WHITE ? pt_idx : (6 + pt_idx)) * 64 + (sq ^ acc.w_orient);
    int b_feat = static_cast<int>(acc.b_kb) * 768 + (c == BLACK ? pt_idx : (6 + pt_idx)) * 64 + (sq ^ acc.b_orient);

    const int16_t* w_w = &s_feature_weights[w_feat * s_k];
    const int16_t* b_w = &s_feature_weights[b_feat * s_k];

    for (size_t i = 0; i < s_k; i += 16) {
        __m256i aw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.white[i]));
        __m256i fw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_w[i]));
        _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.white[i]), _mm256_sub_epi16(aw, fw));

        __m256i ab = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.black[i]));
        __m256i fb = _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_w[i]));
        _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.black[i]), _mm256_sub_epi16(ab, fb));
    }
}

void NNUE::add_piece_side(Accumulator& acc, Color side, Piece piece, Square sq) {
    if (piece == NO_PIECE) return;
    int pt_idx = piece_type(piece) - 1;
    Color c = piece_color(piece);
    if (side == WHITE) {
        int w_feat = static_cast<int>(acc.w_kb) * 768 + (c == WHITE ? pt_idx : (6 + pt_idx)) * 64 + (sq ^ acc.w_orient);
        const int16_t* w_w = &s_feature_weights[w_feat * s_k];
        for (size_t i = 0; i < s_k; i += 16) {
            __m256i aw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.white[i]));
            __m256i fw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_w[i]));
            _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.white[i]), _mm256_add_epi16(aw, fw));
        }
    } else {
        int b_feat = static_cast<int>(acc.b_kb) * 768 + (c == BLACK ? pt_idx : (6 + pt_idx)) * 64 + (sq ^ acc.b_orient);
        const int16_t* b_w = &s_feature_weights[b_feat * s_k];
        for (size_t i = 0; i < s_k; i += 16) {
            __m256i ab = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.black[i]));
            __m256i fb = _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_w[i]));
            _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.black[i]), _mm256_add_epi16(ab, fb));
        }
    }
}

void NNUE::remove_piece_side(Accumulator& acc, Color side, Piece piece, Square sq) {
    if (piece == NO_PIECE) return;
    int pt_idx = piece_type(piece) - 1;
    Color c = piece_color(piece);
    if (side == WHITE) {
        int w_feat = static_cast<int>(acc.w_kb) * 768 + (c == WHITE ? pt_idx : (6 + pt_idx)) * 64 + (sq ^ acc.w_orient);
        const int16_t* w_w = &s_feature_weights[w_feat * s_k];
        for (size_t i = 0; i < s_k; i += 16) {
            __m256i aw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.white[i]));
            __m256i fw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_w[i]));
            _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.white[i]), _mm256_sub_epi16(aw, fw));
        }
    } else {
        int b_feat = static_cast<int>(acc.b_kb) * 768 + (c == BLACK ? pt_idx : (6 + pt_idx)) * 64 + (sq ^ acc.b_orient);
        const int16_t* b_w = &s_feature_weights[b_feat * s_k];
        for (size_t i = 0; i < s_k; i += 16) {
            __m256i ab = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc.black[i]));
            __m256i fb = _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_w[i]));
            _mm256_store_si256(reinterpret_cast<__m256i*>(&acc.black[i]), _mm256_sub_epi16(ab, fb));
        }
    }
}

void NNUE::copy_active(Accumulator& dst, const Accumulator& src) {
    dst.w_kb = src.w_kb;
    dst.b_kb = src.b_kb;
    dst.w_orient = src.w_orient;
    dst.b_orient = src.b_orient;
    std::memcpy(dst.white, src.white, s_k * sizeof(int16_t));
    std::memcpy(dst.black, src.black, s_k * sizeof(int16_t));
    dst.computed[WHITE] = true;
    dst.computed[BLACK] = true;
}

template <size_t K>
void NNUE::apply_lazy_move_side_impl(Accumulator& next, const Accumulator& curr, Color side, Move m, Piece moving, Piece captured) {
    if (side == WHITE) {
        next.w_kb = curr.w_kb;
        next.w_orient = curr.w_orient;
        next.computed[WHITE] = true;
    } else {
        next.b_kb = curr.b_kb;
        next.b_orient = curr.b_orient;
        next.computed[BLACK] = true;
    }

    int16_t* dst = (side == WHITE) ? next.white : next.black;
    const int16_t* src = (side == WHITE) ? curr.white : curr.black;

    if (moving == NO_PIECE) {
        std::memcpy(dst, src, K * sizeof(int16_t));
        return;
    }

    Square from = m.from();
    Square to = m.to();
    uint8_t kb = (side == WHITE) ? curr.w_kb : curr.b_kb;
    uint8_t orient = (side == WHITE) ? curr.w_orient : curr.b_orient;

    if (m.type() == NORMAL) {
        int pt_idx = piece_type(moving) - 1;
        Color c = piece_color(moving);
        int base = static_cast<int>(kb) * 768;
        int off = (c == side ? pt_idx : (6 + pt_idx)) * 64;

        const int16_t* sub0 = &s_feature_weights[(base + off + (from ^ orient)) * K];
        const int16_t* add0 = &s_feature_weights[(base + off + (to ^ orient)) * K];

        if (captured == NO_PIECE) {
            for (size_t i = 0; i < K; i += 32) {
                __m256i c0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i]));
                __m256i c1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 16]));
                c0 = _mm256_add_epi16(_mm256_sub_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(&sub0[i]))),
                                      _mm256_load_si256(reinterpret_cast<const __m256i*>(&add0[i])));
                c1 = _mm256_add_epi16(_mm256_sub_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(&sub0[i + 16]))),
                                      _mm256_load_si256(reinterpret_cast<const __m256i*>(&add0[i + 16])));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i]), c0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 16]), c1);
            }
        } else {
            int cap_pt_idx = piece_type(captured) - 1;
            Color cap_c = piece_color(captured);
            int cap_feat = base + (cap_c == side ? cap_pt_idx : (6 + cap_pt_idx)) * 64 + (to ^ orient);
            const int16_t* sub1 = &s_feature_weights[cap_feat * K];

            for (size_t i = 0; i < K; i += 32) {
                __m256i c0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i]));
                __m256i c1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 16]));
                c0 = _mm256_sub_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(&sub0[i])));
                c1 = _mm256_sub_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(&sub0[i + 16])));
                c0 = _mm256_sub_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(&sub1[i])));
                c1 = _mm256_sub_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(&sub1[i + 16])));
                c0 = _mm256_add_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(&add0[i])));
                c1 = _mm256_add_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(&add0[i + 16])));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i]), c0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 16]), c1);
            }
        }
        return;
    }

    std::memcpy(dst, src, K * sizeof(int16_t));
    if (m.type() == CASTLING) {
        remove_piece_side(next, side, moving, from);
        add_piece_side(next, side, moving, to);
        if (to == 6) { remove_piece_side(next, side, W_ROOK, 7); add_piece_side(next, side, W_ROOK, 5); }
        else if (to == 2) { remove_piece_side(next, side, W_ROOK, 0); add_piece_side(next, side, W_ROOK, 3); }
        else if (to == 62) { remove_piece_side(next, side, B_ROOK, 63); add_piece_side(next, side, B_ROOK, 61); }
        else if (to == 58) { remove_piece_side(next, side, B_ROOK, 56); add_piece_side(next, side, B_ROOK, 59); }
    } else if (m.type() == EN_PASSANT) {
        Color turn = piece_color(moving);
        remove_piece_side(next, side, moving, from);
        Square cap_sq = (turn == WHITE) ? (to - 8) : (to + 8);
        Piece cap_pawn = (turn == WHITE) ? B_PAWN : W_PAWN;
        remove_piece_side(next, side, cap_pawn, cap_sq);
        add_piece_side(next, side, moving, to);
    } else if (m.type() == PROMOTION) {
        Color turn = piece_color(moving);
        remove_piece_side(next, side, moving, from);
        if (captured != NO_PIECE) remove_piece_side(next, side, captured, to);
        Piece promo = make_piece(m.promotion(), turn);
        add_piece_side(next, side, promo, to);
    }
}

void NNUE::apply_lazy_move_side(Accumulator& next, const Accumulator& curr, Color side, Move m, Piece moving, Piece captured) {
    switch (s_k) {
        case 1024: apply_lazy_move_side_impl<1024>(next, curr, side, m, moving, captured); break;
        case 768:  apply_lazy_move_side_impl<768>(next, curr, side, m, moving, captured); break;
        case 512:  apply_lazy_move_side_impl<512>(next, curr, side, m, moving, captured); break;
        case 256:  apply_lazy_move_side_impl<256>(next, curr, side, m, moving, captured); break;
        default:   apply_lazy_move_side_impl<128>(next, curr, side, m, moving, captured); break;
    }
}

template <size_t K>
void NNUE::apply_lazy_move_impl(Accumulator& next, const Accumulator& curr, Move m, Piece moving, Piece captured) {
    Square from = m.from();
    Square to = m.to();
    next.w_kb = curr.w_kb;
    next.b_kb = curr.b_kb;
    next.w_orient = curr.w_orient;
    next.b_orient = curr.b_orient;
    next.computed[WHITE] = true;
    next.computed[BLACK] = true;

    if (m.type() == NORMAL) {
        int pt_idx = piece_type(moving) - 1;
        Color c = piece_color(moving);
        int w_base = static_cast<int>(curr.w_kb) * 768;
        int b_base = static_cast<int>(curr.b_kb) * 768;

        int w_off = (c == WHITE ? pt_idx : (6 + pt_idx)) * 64;
        int b_off = (c == BLACK ? pt_idx : (6 + pt_idx)) * 64;

        const int16_t* w_sub0 = &s_feature_weights[(w_base + w_off + (from ^ curr.w_orient)) * K];
        const int16_t* w_add0 = &s_feature_weights[(w_base + w_off + (to ^ curr.w_orient)) * K];
        const int16_t* b_sub0 = &s_feature_weights[(b_base + b_off + (from ^ curr.b_orient)) * K];
        const int16_t* b_add0 = &s_feature_weights[(b_base + b_off + (to ^ curr.b_orient)) * K];

        if (captured == NO_PIECE) {
            for (size_t i = 0; i < K; i += 64) {
                __m256i cw0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.white[i + 0]));
                __m256i cw1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.white[i + 16]));
                __m256i cw2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.white[i + 32]));
                __m256i cw3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.white[i + 48]));
                cw0 = _mm256_add_epi16(_mm256_sub_epi16(cw0, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_sub0[i + 0]))),  _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 0])));
                cw1 = _mm256_add_epi16(_mm256_sub_epi16(cw1, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_sub0[i + 16]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 16])));
                cw2 = _mm256_add_epi16(_mm256_sub_epi16(cw2, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_sub0[i + 32]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 32])));
                cw3 = _mm256_add_epi16(_mm256_sub_epi16(cw3, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_sub0[i + 48]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 48])));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.white[i + 0]),  cw0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.white[i + 16]), cw1);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.white[i + 32]), cw2);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.white[i + 48]), cw3);
            }
            for (size_t i = 0; i < K; i += 64) {
                __m256i cb0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.black[i + 0]));
                __m256i cb1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.black[i + 16]));
                __m256i cb2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.black[i + 32]));
                __m256i cb3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.black[i + 48]));
                cb0 = _mm256_add_epi16(_mm256_sub_epi16(cb0, _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_sub0[i + 0]))),  _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_add0[i + 0])));
                cb1 = _mm256_add_epi16(_mm256_sub_epi16(cb1, _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_sub0[i + 16]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_add0[i + 16])));
                cb2 = _mm256_add_epi16(_mm256_sub_epi16(cb2, _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_sub0[i + 32]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_add0[i + 32])));
                cb3 = _mm256_add_epi16(_mm256_sub_epi16(cb3, _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_sub0[i + 48]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_add0[i + 48])));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.black[i + 0]),  cb0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.black[i + 16]), cb1);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.black[i + 32]), cb2);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.black[i + 48]), cb3);
            }
        } else {
            int cap_pt_idx = piece_type(captured) - 1;
            Color cap_c = piece_color(captured);
            int w_cap_feat = w_base + (cap_c == WHITE ? cap_pt_idx : (6 + cap_pt_idx)) * 64 + (to ^ curr.w_orient);
            int b_cap_feat = b_base + (cap_c == BLACK ? cap_pt_idx : (6 + cap_pt_idx)) * 64 + (to ^ curr.b_orient);
            const int16_t* w_sub1 = &s_feature_weights[w_cap_feat * K];
            const int16_t* b_sub1 = &s_feature_weights[b_cap_feat * K];

            for (size_t i = 0; i < K; i += 64) {
                __m256i cw0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.white[i + 0]));
                __m256i cw1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.white[i + 16]));
                __m256i cw2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.white[i + 32]));
                __m256i cw3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.white[i + 48]));
                cw0 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(cw0, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_sub0[i + 0]))),  _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_sub1[i + 0]))),  _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 0])));
                cw1 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(cw1, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_sub0[i + 16]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_sub1[i + 16]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 16])));
                cw2 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(cw2, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_sub0[i + 32]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_sub1[i + 32]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 32])));
                cw3 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(cw3, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_sub0[i + 48]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_sub1[i + 48]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 48])));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.white[i + 0]),  cw0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.white[i + 16]), cw1);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.white[i + 32]), cw2);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.white[i + 48]), cw3);
            }
            for (size_t i = 0; i < K; i += 64) {
                __m256i cb0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.black[i + 0]));
                __m256i cb1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.black[i + 16]));
                __m256i cb2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.black[i + 32]));
                __m256i cb3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.black[i + 48]));
                cb0 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(cb0, _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_sub0[i + 0]))),  _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_sub1[i + 0]))),  _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_add0[i + 0])));
                cb1 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(cb1, _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_sub0[i + 16]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_sub1[i + 16]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_add0[i + 16])));
                cb2 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(cb2, _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_sub0[i + 32]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_sub1[i + 32]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_add0[i + 32])));
                cb3 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(cb3, _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_sub0[i + 48]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_sub1[i + 48]))), _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_add0[i + 48])));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.black[i + 0]),  cb0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.black[i + 16]), cb1);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.black[i + 32]), cb2);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.black[i + 48]), cb3);
            }
        }
        return;
    }

    // Special moves (Castling without bucket change, En Passant, Promotion): copy active K elements only
    std::memcpy(next.white, curr.white, K * sizeof(int16_t));
    std::memcpy(next.black, curr.black, K * sizeof(int16_t));

    if (m.type() == CASTLING) {
        remove_piece(next, moving, from);
        add_piece(next, moving, to);
        if (to == 6) {
            remove_piece(next, W_ROOK, 7);
            add_piece(next, W_ROOK, 5);
        } else if (to == 2) {
            remove_piece(next, W_ROOK, 0);
            add_piece(next, W_ROOK, 3);
        } else if (to == 62) {
            remove_piece(next, B_ROOK, 63);
            add_piece(next, B_ROOK, 61);
        } else if (to == 58) {
            remove_piece(next, B_ROOK, 56);
            add_piece(next, B_ROOK, 59);
        }
    } else if (m.type() == EN_PASSANT) {
        Color turn = piece_color(moving);
        remove_piece(next, moving, from);
        Square cap_sq = (turn == WHITE) ? (to - 8) : (to + 8);
        Piece cap_pawn = (turn == WHITE) ? B_PAWN : W_PAWN;
        remove_piece(next, cap_pawn, cap_sq);
        add_piece(next, moving, to);
    } else if (m.type() == PROMOTION) {
        Color turn = piece_color(moving);
        remove_piece(next, moving, from);
        if (captured != NO_PIECE) {
            remove_piece(next, captured, to);
        }
        Piece promo = make_piece(m.promotion(), turn);
        add_piece(next, promo, to);
    }
}

void NNUE::apply_lazy_move(Accumulator& next, const Accumulator& curr, Move m, Piece moving, Piece captured) {
    switch (s_k) {
        case 1024: apply_lazy_move_impl<1024>(next, curr, m, moving, captured); break;
        case 768:  apply_lazy_move_impl<768>(next, curr, m, moving, captured); break;
        case 512:  apply_lazy_move_impl<512>(next, curr, m, moving, captured); break;
        case 256:  apply_lazy_move_impl<256>(next, curr, m, moving, captured); break;
        default:   apply_lazy_move_impl<128>(next, curr, m, moving, captured); break;
    }
}

void NNUE::update_move(Accumulator& next, const Accumulator& curr, const Position& pos, Move m) {
    Piece moving = pos.piece_at(m.from());
    Square from = m.from();
    Square to = m.to();

    if (s_num_buckets > 1 && piece_type(moving) == KING) {
        Color mover_c = piece_color(moving);
        uint8_t new_kb = king_bucket(to, mover_c);
        uint8_t old_kb = (mover_c == WHITE) ? curr.w_kb : curr.b_kb;
        uint8_t new_or = king_orient(to, mover_c);
        uint8_t old_or = (mover_c == WHITE) ? curr.w_orient : curr.b_orient;
        if (new_kb != old_kb || new_or != old_or) {
            // Copy only the opponent's active s_k accumulator elements, then incrementally update opponent and recompute mover
            next.w_kb = curr.w_kb;
            next.b_kb = curr.b_kb;
            next.w_orient = curr.w_orient;
            next.b_orient = curr.b_orient;
            next.computed[WHITE] = true;
            next.computed[BLACK] = true;
            Color opp_c = ~mover_c;
            if (opp_c == WHITE) {
                std::memcpy(next.white, curr.white, s_k * sizeof(int16_t));
            } else {
                std::memcpy(next.black, curr.black, s_k * sizeof(int16_t));
            }
            if (m.type() == NORMAL) {
                Piece cap = pos.piece_at(to);
                remove_piece_side(next, opp_c, moving, from);
                if (cap != NO_PIECE) remove_piece_side(next, opp_c, cap, to);
                add_piece_side(next, opp_c, moving, to);
            } else if (m.type() == CASTLING) {
                remove_piece_side(next, opp_c, moving, from);
                add_piece_side(next, opp_c, moving, to);
                if (to == 6) { remove_piece_side(next, opp_c, W_ROOK, 7); add_piece_side(next, opp_c, W_ROOK, 5); }
                else if (to == 2) { remove_piece_side(next, opp_c, W_ROOK, 0); add_piece_side(next, opp_c, W_ROOK, 3); }
                else if (to == 62) { remove_piece_side(next, opp_c, B_ROOK, 63); add_piece_side(next, opp_c, B_ROOK, 61); }
                else if (to == 58) { remove_piece_side(next, opp_c, B_ROOK, 56); add_piece_side(next, opp_c, B_ROOK, 59); }
            }
            // Recompute mover_c perspective for the post-move board state
            if (mover_c == WHITE) {
                std::memcpy(next.white, s_feature_bias.data(), s_k * sizeof(int16_t));
                next.w_kb = new_kb;
                next.w_orient = new_or;
            } else {
                std::memcpy(next.black, s_feature_bias.data(), s_k * sizeof(int16_t));
                next.b_kb = new_kb;
                next.b_orient = new_or;
            }
            for (int pt = 1; pt <= 6; ++pt) {
                PieceType ptype = static_cast<PieceType>(pt);
                for (int c_idx = 0; c_idx < 2; ++c_idx) {
                    Color pc = static_cast<Color>(c_idx);
                    Bitboard bb = pos.pieces(ptype, pc);
                    while (bb) {
                        Square sq = pop_lsb(bb);
                        if (sq == from || sq == to) continue;
                        if (m.type() == CASTLING) {
                            if ((to == 6 && sq == 7) || (to == 2 && sq == 0) || (to == 62 && sq == 63) || (to == 58 && sq == 56)) continue;
                        }
                        add_piece_side(next, mover_c, make_piece(ptype, pc), sq);
                    }
                }
            }
            add_piece_side(next, mover_c, moving, to);
            if (m.type() == CASTLING) {
                if (to == 6) add_piece_side(next, mover_c, W_ROOK, 5);
                else if (to == 2) add_piece_side(next, mover_c, W_ROOK, 3);
                else if (to == 62) add_piece_side(next, mover_c, B_ROOK, 61);
                else if (to == 58) add_piece_side(next, mover_c, B_ROOK, 59);
            }
            return;
        }
    }

    apply_lazy_move(next, curr, m, moving, pos.piece_at(to));
}

template <bool HasPsqtSkip, bool HasHidden2, bool IsMnn8, bool UseSCReLU>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
inline int NNUE::evaluate_dense_head_impl(const int32_t* h32, const uint8_t* nz_idx, size_t nnz, size_t pb, const int32_t* psqt_lanes) {
    const __m256i zero256 = _mm256_setzero_si256();
#if !defined(__AVXVNNI__) && !(defined(__AVX512VNNI__) && defined(__AVX512VL__))
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    const size_t d1_pb = IsMnn8 ? pb : 0;
    const int32_t* d1_b = &s_dense1_bias[d1_pb * NNUE_M];
    const int8_t* d1_sparse_pb = &s_dense1_sparse[d1_pb * (NNUE_D1_IN_MAX / 4) * NNUE_M * 4];

    __m256i acc0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&d1_b[0]));
    __m256i acc1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&d1_b[8]));
    __m256i acc2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&d1_b[16]));
    __m256i acc3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&d1_b[24]));

    __m256i acc0_b = zero256;
    __m256i acc1_b = zero256;
    __m256i acc2_b = zero256;
    __m256i acc3_b = zero256;

    size_t k = 0;
    for (; k + 1 < nnz; k += 2) {
        size_t c0 = nz_idx[k];
        size_t c1 = nz_idx[k + 1];
        __m256i hv0 = _mm256_set1_epi32(h32[c0]);
        __m256i hv1 = _mm256_set1_epi32(h32[c1]);
        const int8_t* w0 = &d1_sparse_pb[c0 * 128];
        const int8_t* w1 = &d1_sparse_pb[c1 * 128];

#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
        acc0   = _mm256_dpbusd_epi32(acc0,   hv0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 0)));
        acc1   = _mm256_dpbusd_epi32(acc1,   hv0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 32)));
        acc2   = _mm256_dpbusd_epi32(acc2,   hv0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 64)));
        acc3   = _mm256_dpbusd_epi32(acc3,   hv0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 96)));

        acc0_b = _mm256_dpbusd_epi32(acc0_b, hv1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + 0)));
        acc1_b = _mm256_dpbusd_epi32(acc1_b, hv1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + 32)));
        acc2_b = _mm256_dpbusd_epi32(acc2_b, hv1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + 64)));
        acc3_b = _mm256_dpbusd_epi32(acc3_b, hv1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + 96)));
#else
        acc0   = _mm256_add_epi32(acc0,   _mm256_madd_epi16(_mm256_maddubs_epi16(hv0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 0))),  ones));
        acc1   = _mm256_add_epi32(acc1,   _mm256_madd_epi16(_mm256_maddubs_epi16(hv0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 32))), ones));
        acc2   = _mm256_add_epi32(acc2,   _mm256_madd_epi16(_mm256_maddubs_epi16(hv0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 64))), ones));
        acc3   = _mm256_add_epi32(acc3,   _mm256_madd_epi16(_mm256_maddubs_epi16(hv0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 96))), ones));

        acc0_b = _mm256_add_epi32(acc0_b, _mm256_madd_epi16(_mm256_maddubs_epi16(hv1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + 0))),  ones));
        acc1_b = _mm256_add_epi32(acc1_b, _mm256_madd_epi16(_mm256_maddubs_epi16(hv1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + 32))), ones));
        acc2_b = _mm256_add_epi32(acc2_b, _mm256_madd_epi16(_mm256_maddubs_epi16(hv1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + 64))), ones));
        acc3_b = _mm256_add_epi32(acc3_b, _mm256_madd_epi16(_mm256_maddubs_epi16(hv1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + 96))), ones));
#endif
    }
    if (k < nnz) {
        size_t c = nz_idx[k];
        __m256i hv = _mm256_set1_epi32(h32[c]);
        const int8_t* w_ptr = &d1_sparse_pb[c * 128];
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
        acc0 = _mm256_dpbusd_epi32(acc0, hv, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr + 0)));
        acc1 = _mm256_dpbusd_epi32(acc1, hv, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr + 32)));
        acc2 = _mm256_dpbusd_epi32(acc2, hv, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr + 64)));
        acc3 = _mm256_dpbusd_epi32(acc3, hv, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr + 96)));
#else
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(hv, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr + 0))),  ones));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(hv, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr + 32))), ones));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(hv, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr + 64))), ones));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(hv, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr + 96))), ones));
#endif
    }
    acc0 = _mm256_add_epi32(acc0, acc0_b);
    acc1 = _mm256_add_epi32(acc1, acc1_b);
    acc2 = _mm256_add_epi32(acc2, acc2_b);
    acc3 = _mm256_add_epi32(acc3, acc3_b);

    const __m256i max8128 = _mm256_set1_epi32(8128);
    acc0 = _mm256_max_epi32(zero256, _mm256_min_epi32(max8128, acc0));
    acc1 = _mm256_max_epi32(zero256, _mm256_min_epi32(max8128, acc1));
    acc2 = _mm256_max_epi32(zero256, _mm256_min_epi32(max8128, acc2));
    acc3 = _mm256_max_epi32(zero256, _mm256_min_epi32(max8128, acc3));

    __m256 zf0 = _mm256_cvtepi32_ps(acc0);
    __m256 zf1 = _mm256_cvtepi32_ps(acc1);
    __m256 zf2 = _mm256_cvtepi32_ps(acc2);
    __m256 zf3 = _mm256_cvtepi32_ps(acc3);

    if constexpr (UseSCReLU) {
        const __m256 inv8128 = _mm256_set1_ps(1.0f / 8128.0f);
        zf0 = _mm256_mul_ps(zf0, inv8128); zf0 = _mm256_mul_ps(zf0, zf0);
        zf1 = _mm256_mul_ps(zf1, inv8128); zf1 = _mm256_mul_ps(zf1, zf1);
        zf2 = _mm256_mul_ps(zf2, inv8128); zf2 = _mm256_mul_ps(zf2, zf2);
        zf3 = _mm256_mul_ps(zf3, inv8128); zf3 = _mm256_mul_ps(zf3, zf3);
    }

    const float* d2_w = &s_dense2_weights_scaled[pb * NNUE_M];

    __m256 out_vec0 = _mm256_mul_ps(zf0, _mm256_load_ps(d2_w + 0));
    __m256 out_vec1 = _mm256_mul_ps(zf1, _mm256_load_ps(d2_w + 8));
    __m256 out_vec2 = _mm256_mul_ps(zf2, _mm256_load_ps(d2_w + 16));
    __m256 out_vec3 = _mm256_mul_ps(zf3, _mm256_load_ps(d2_w + 24));

    if constexpr (HasHidden2) {
        alignas(32) float z1_buf[NNUE_M];
        _mm256_store_ps(&z1_buf[0], zf0);
        _mm256_store_ps(&z1_buf[8], zf1);
        _mm256_store_ps(&z1_buf[16], zf2);
        _mm256_store_ps(&z1_buf[24], zf3);

        uint32_t z1_mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(acc0, zero256))) & 0xFF)
                         | (static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(acc1, zero256))) & 0xFF) << 8)
                         | (static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(acc2, zero256))) & 0xFF) << 16)
                         | (static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(acc3, zero256))) & 0xFF) << 24);

        const float* h2_b = &s_hidden2_bias[pb * NNUE_M];
        const float* h2_w_base = &s_hidden2_weights_t[pb * NNUE_M * NNUE_M];
        const float* d3_w = &s_dense3_weights_scaled[pb * NNUE_M];

        __m256 h2_0 = _mm256_load_ps(h2_b + 0);
        __m256 h2_1 = _mm256_load_ps(h2_b + 8);
        __m256 h2_2 = _mm256_load_ps(h2_b + 16);
        __m256 h2_3 = _mm256_load_ps(h2_b + 24);

        while (z1_mask) {
            int i = __builtin_ctz(z1_mask);
            z1_mask &= z1_mask - 1;
            __m256 zv = _mm256_set1_ps(z1_buf[i]);
            const float* w2 = &h2_w_base[i * NNUE_M];
            h2_0 = _mm256_fmadd_ps(zv, _mm256_load_ps(w2 + 0),  h2_0);
            h2_1 = _mm256_fmadd_ps(zv, _mm256_load_ps(w2 + 8),  h2_1);
            h2_2 = _mm256_fmadd_ps(zv, _mm256_load_ps(w2 + 16), h2_2);
            h2_3 = _mm256_fmadd_ps(zv, _mm256_load_ps(w2 + 24), h2_3);
        }

        const __m256 zero_ps = _mm256_setzero_ps();
        const __m256 one_ps  = _mm256_set1_ps(1.0f);
        h2_0 = _mm256_min_ps(one_ps, _mm256_max_ps(zero_ps, h2_0)); h2_0 = _mm256_mul_ps(h2_0, h2_0);
        h2_1 = _mm256_min_ps(one_ps, _mm256_max_ps(zero_ps, h2_1)); h2_1 = _mm256_mul_ps(h2_1, h2_1);
        h2_2 = _mm256_min_ps(one_ps, _mm256_max_ps(zero_ps, h2_2)); h2_2 = _mm256_mul_ps(h2_2, h2_2);
        h2_3 = _mm256_min_ps(one_ps, _mm256_max_ps(zero_ps, h2_3)); h2_3 = _mm256_mul_ps(h2_3, h2_3);

        out_vec0 = _mm256_fmadd_ps(h2_0, _mm256_load_ps(d3_w + 0),  out_vec0);
        out_vec1 = _mm256_fmadd_ps(h2_1, _mm256_load_ps(d3_w + 8),  out_vec1);
        out_vec2 = _mm256_fmadd_ps(h2_2, _mm256_load_ps(d3_w + 16), out_vec2);
        out_vec3 = _mm256_fmadd_ps(h2_3, _mm256_load_ps(d3_w + 24), out_vec3);
    }

    __m256 s01 = _mm256_add_ps(out_vec0, out_vec1);
    __m256 s23 = _mm256_add_ps(out_vec2, out_vec3);
    __m256 s_all = _mm256_add_ps(s01, s23);
    if constexpr (HasPsqtSkip) {
        const __m256 inv_psqt = _mm256_set1_ps(1.0f / (127.0f * 127.0f * 8192.0f));
        __m256i psqt_vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(psqt_lanes));
        s_all = _mm256_fmadd_ps(_mm256_cvtepi32_ps(psqt_vec), inv_psqt, s_all);
    } else {
        (void)psqt_lanes;
    }

    __m128 flo = _mm256_castps256_ps128(s_all);
    __m128 fhi = _mm256_extractf128_ps(s_all, 1);
    __m128 fs = _mm_add_ps(flo, fhi);
    fs = _mm_hadd_ps(fs, fs);
    fs = _mm_hadd_ps(fs, fs);
    float out = _mm_cvtss_f32(fs) + s_dense2_bias[pb];

    float cp = std::max(-2000.0f, std::min(2000.0f, out * 173.71779276f));
    return static_cast<int>(cp + (cp >= 0.0f ? 0.5f : -0.5f));
}

template <size_t K, bool HasPsqtSkip, bool HasHidden2, bool IsMnn8>
int NNUE::evaluate_screlu_impl(const Accumulator& acc, Color turn, int piece_count) {
    const int16_t* stm = (turn == WHITE) ? acc.white : acc.black;
    const int16_t* opp = (turn == WHITE) ? acc.black : acc.white;

    alignas(64) uint8_t h[NNUE_D1_IN_MAX];
    alignas(8) uint8_t nz_idx[NNUE_D1_IN_MAX / 4 + 8];
    size_t nnz = 0;
    const __m256i zero256 = _mm256_setzero_si256();
    const __m256i max127 = _mm256_set1_epi16(127);

    const size_t pb = (s_num_phase_buckets == NNUE_PHASE_BUCKETS) ? phase_bucket(piece_count) : 0;
    const int16_t* psqt_w = &s_psqt_skip_weights_q[pb * (2 * NNUE_K)];
    __m256i psqt_acc0 = zero256;
    __m256i psqt_acc1 = zero256;

    for (size_t i = 0; i < K; i += 32) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&stm[i]));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&stm[i + 16]));
        v0 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(v0, 2), max127));
        v1 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(v1, 2), max127));
        __m256i v0_sq = _mm256_mullo_epi16(v0, v0);
        __m256i v1_sq = _mm256_mullo_epi16(v1, v1);
        if constexpr (HasPsqtSkip) {
            psqt_acc0 = _mm256_add_epi32(psqt_acc0, _mm256_madd_epi16(v0_sq, _mm256_load_si256(reinterpret_cast<const __m256i*>(&psqt_w[i]))));
            psqt_acc1 = _mm256_add_epi32(psqt_acc1, _mm256_madd_epi16(v1_sq, _mm256_load_si256(reinterpret_cast<const __m256i*>(&psqt_w[i + 16]))));
        }
        v0 = _mm256_srli_epi16(_mm256_add_epi16(v0_sq, v0), 7);
        v1 = _mm256_srli_epi16(_mm256_add_epi16(v1_sq, v1), 7);
        __m256i packed = _mm256_packus_epi16(v0, v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&h[i]), packed);

        uint32_t mask = static_cast<uint32_t>(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(packed, zero256)))) & 0xFFu;
        uint64_t base_c = static_cast<uint64_t>(i >> 2);
        *reinterpret_cast<uint64_t*>(&nz_idx[nnz]) = s_nz_lut[mask] + 0x0101010101010101ULL * base_c;
        nnz += __builtin_popcount(mask);
    }

    for (size_t i = 0; i < K; i += 32) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&opp[i]));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&opp[i + 16]));
        v0 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(v0, 2), max127));
        v1 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(v1, 2), max127));
        __m256i v0_sq = _mm256_mullo_epi16(v0, v0);
        __m256i v1_sq = _mm256_mullo_epi16(v1, v1);
        if constexpr (HasPsqtSkip) {
            psqt_acc0 = _mm256_add_epi32(psqt_acc0, _mm256_madd_epi16(v0_sq, _mm256_load_si256(reinterpret_cast<const __m256i*>(&psqt_w[K + i]))));
            psqt_acc1 = _mm256_add_epi32(psqt_acc1, _mm256_madd_epi16(v1_sq, _mm256_load_si256(reinterpret_cast<const __m256i*>(&psqt_w[K + i + 16]))));
        }
        v0 = _mm256_srli_epi16(_mm256_add_epi16(v0_sq, v0), 7);
        v1 = _mm256_srli_epi16(_mm256_add_epi16(v1_sq, v1), 7);
        __m256i packed = _mm256_packus_epi16(v0, v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&h[K + i]), packed);

        uint32_t mask = static_cast<uint32_t>(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(packed, zero256)))) & 0xFFu;
        uint64_t base_c = static_cast<uint64_t>((K + i) >> 2);
        *reinterpret_cast<uint64_t*>(&nz_idx[nnz]) = s_nz_lut[mask] + 0x0101010101010101ULL * base_c;
        nnz += __builtin_popcount(mask);
    }

    int32_t psqt_lanes[8];
    if constexpr (HasPsqtSkip) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(psqt_lanes), _mm256_add_epi32(psqt_acc0, psqt_acc1));
    }
    return evaluate_dense_head_impl<HasPsqtSkip, HasHidden2, IsMnn8, true>(
        reinterpret_cast<const int32_t*>(h), nz_idx, nnz, pb, HasPsqtSkip ? psqt_lanes : nullptr
    );
}

template <size_t K>
int NNUE::evaluate_wide_screlu_impl(const Accumulator& acc, Color turn, int piece_count) {
    const int16_t* stm = (turn == WHITE) ? acc.white : acc.black;
    const int16_t* opp = (turn == WHITE) ? acc.black : acc.white;

    const size_t pb = phase_bucket(piece_count);
    const int16_t* w_out = &s_psqt_skip_weights_q[pb * (2 * NNUE_K)];

    const __m256i zero256 = _mm256_setzero_si256();
    const __m256i max127 = _mm256_set1_epi16(127);

    // Four independent int32 accumulators keep partial lane sums <= 2.11e9 (< INT32_MAX) even at K=1024
    __m256i acc0 = zero256;
    __m256i acc1 = zero256;
    __m256i acc2 = zero256;
    __m256i acc3 = zero256;

    for (size_t i = 0; i < K; i += 32) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&stm[i]));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&stm[i + 16]));
        v0 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(v0, 2), max127));
        v1 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(v1, 2), max127));
        __m256i sq0 = _mm256_mullo_epi16(v0, v0);
        __m256i sq1 = _mm256_mullo_epi16(v1, v1);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(sq0, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_out[i]))));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(sq1, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_out[i + 16]))));
    }

    for (size_t i = 0; i < K; i += 32) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&opp[i]));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&opp[i + 16]));
        v0 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(v0, 2), max127));
        v1 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(v1, 2), max127));
        __m256i sq0 = _mm256_mullo_epi16(v0, v0);
        __m256i sq1 = _mm256_mullo_epi16(v1, v1);
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(sq0, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_out[K + i]))));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(sq1, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_out[K + i + 16]))));
    }

    __m256 sum_stm = _mm256_add_ps(_mm256_cvtepi32_ps(acc0), _mm256_cvtepi32_ps(acc1));
    __m256 sum_opp = _mm256_add_ps(_mm256_cvtepi32_ps(acc2), _mm256_cvtepi32_ps(acc3));
    __m256 s_all = _mm256_mul_ps(_mm256_add_ps(sum_stm, sum_opp), _mm256_set1_ps(1.0f / (127.0f * 127.0f * 1024.0f)));

    __m128 flo = _mm256_castps256_ps128(s_all);
    __m128 fhi = _mm256_extractf128_ps(s_all, 1);
    __m128 fs = _mm_add_ps(flo, fhi);
    fs = _mm_hadd_ps(fs, fs);
    fs = _mm_hadd_ps(fs, fs);
    float out = _mm_cvtss_f32(fs) + s_dense2_bias[pb];

    float cp = std::max(-2000.0f, std::min(2000.0f, out * 173.71779276f));
    return static_cast<int>(cp + (cp >= 0.0f ? 0.5f : -0.5f));
}

template <size_t K>
int NNUE::evaluate_pairwise_impl(const Accumulator& acc, Color turn, int piece_count) {
    constexpr size_t KH = K / 2;
    const int16_t* stm = (turn == WHITE) ? acc.white : acc.black;
    const int16_t* opp = (turn == WHITE) ? acc.black : acc.white;

    alignas(64) uint8_t h[NNUE_D1_IN_MAX];
    alignas(8) uint8_t nz_idx[NNUE_D1_IN_MAX / 4 + 8];
    size_t nnz = 0;
    const __m256i zero256 = _mm256_setzero_si256();
    const __m256i max127 = _mm256_set1_epi16(127);

    const size_t pb = phase_bucket(piece_count);
    const int16_t* psqt_w = &s_psqt_skip_weights_q[pb * (2 * NNUE_K)];
    __m256i psqt_acc0 = zero256;
    __m256i psqt_acc1 = zero256;

    for (size_t i = 0; i < KH; i += 32) {
        __m256i a0 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&stm[i])), 2), max127));
        __m256i a1 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&stm[i + 16])), 2), max127));
        __m256i b0 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&stm[KH + i])), 2), max127));
        __m256i b1 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&stm[KH + i + 16])), 2), max127));

        __m256i ab0 = _mm256_mullo_epi16(a0, b0);
        __m256i ab1 = _mm256_mullo_epi16(a1, b1);
        psqt_acc0 = _mm256_add_epi32(psqt_acc0, _mm256_madd_epi16(ab0, _mm256_load_si256(reinterpret_cast<const __m256i*>(&psqt_w[i]))));
        psqt_acc1 = _mm256_add_epi32(psqt_acc1, _mm256_madd_epi16(ab1, _mm256_load_si256(reinterpret_cast<const __m256i*>(&psqt_w[i + 16]))));

        __m256i p0 = _mm256_srli_epi16(ab0, 7);
        __m256i p1 = _mm256_srli_epi16(ab1, 7);
        __m256i packed = _mm256_packus_epi16(p0, p1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&h[i]), packed);

        uint32_t mask = static_cast<uint32_t>(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(packed, zero256)))) & 0xFFu;
        uint64_t base_c = static_cast<uint64_t>(i >> 2);
        *reinterpret_cast<uint64_t*>(&nz_idx[nnz]) = s_nz_lut[mask] + 0x0101010101010101ULL * base_c;
        nnz += __builtin_popcount(mask);
    }

    for (size_t i = 0; i < KH; i += 32) {
        __m256i a0 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&opp[i])), 2), max127));
        __m256i a1 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&opp[i + 16])), 2), max127));
        __m256i b0 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&opp[KH + i])), 2), max127));
        __m256i b1 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&opp[KH + i + 16])), 2), max127));

        __m256i ab0 = _mm256_mullo_epi16(a0, b0);
        __m256i ab1 = _mm256_mullo_epi16(a1, b1);
        psqt_acc0 = _mm256_add_epi32(psqt_acc0, _mm256_madd_epi16(ab0, _mm256_load_si256(reinterpret_cast<const __m256i*>(&psqt_w[KH + i]))));
        psqt_acc1 = _mm256_add_epi32(psqt_acc1, _mm256_madd_epi16(ab1, _mm256_load_si256(reinterpret_cast<const __m256i*>(&psqt_w[KH + i + 16]))));

        __m256i p0 = _mm256_srli_epi16(ab0, 7);
        __m256i p1 = _mm256_srli_epi16(ab1, 7);
        __m256i packed = _mm256_packus_epi16(p0, p1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&h[KH + i]), packed);

        uint32_t mask = static_cast<uint32_t>(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(packed, zero256)))) & 0xFFu;
        uint64_t base_c = static_cast<uint64_t>((KH + i) >> 2);
        *reinterpret_cast<uint64_t*>(&nz_idx[nnz]) = s_nz_lut[mask] + 0x0101010101010101ULL * base_c;
        nnz += __builtin_popcount(mask);
    }

    int32_t psqt_lanes[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(psqt_lanes), _mm256_add_epi32(psqt_acc0, psqt_acc1));
    return evaluate_dense_head_impl<true, true, false, true>(
        reinterpret_cast<const int32_t*>(h), nz_idx, nnz, pb, psqt_lanes
    );
}

int NNUE::evaluate(const Accumulator& acc, Color turn, int piece_count) {
    if (!s_loaded) return 0;

    if (s_is_mnn10) {
        switch (s_k) {
            case 1024: return evaluate_wide_screlu_impl<1024>(acc, turn, piece_count);
            case 768:  return evaluate_wide_screlu_impl<768>(acc, turn, piece_count);
            case 512:  return evaluate_wide_screlu_impl<512>(acc, turn, piece_count);
            default:   return evaluate_wide_screlu_impl<256>(acc, turn, piece_count);
        }
    }
    if (s_is_mnn11) {
        return (s_k == 512)
            ? evaluate_pairwise_impl<512>(acc, turn, piece_count)
            : evaluate_pairwise_impl<256>(acc, turn, piece_count);
    }

    if (s_use_screlu && s_has_psqt_skip && s_has_hidden2) {
        if (s_k == 256) {
            return s_is_mnn8
                ? evaluate_screlu_impl<256, true, true, true>(acc, turn, piece_count)
                : evaluate_screlu_impl<256, true, true, false>(acc, turn, piece_count);
        }
        return s_is_mnn8
            ? evaluate_screlu_impl<128, true, true, true>(acc, turn, piece_count)
            : evaluate_screlu_impl<128, true, true, false>(acc, turn, piece_count);
    }

    const int16_t* stm = (turn == WHITE) ? acc.white : acc.black;
    const int16_t* opp = (turn == WHITE) ? acc.black : acc.white;

    alignas(64) uint8_t h[NNUE_D1_IN_MAX];
    alignas(8) uint8_t nz_idx[NNUE_D1_IN_MAX / 4 + 8];
    size_t nnz = 0;
    const __m256i zero256 = _mm256_setzero_si256();

    size_t pb = (s_num_phase_buckets == NNUE_PHASE_BUCKETS) ? phase_bucket(piece_count) : 0;
    const int16_t* psqt_w = &s_psqt_skip_weights_q[pb * (2 * NNUE_K)];
    __m256i psqt_acc = zero256;

    if (s_use_screlu) {
        const __m256i max127 = _mm256_set1_epi16(127);
        const size_t k_dim = (s_k == 256) ? 256 : 128;

        for (size_t i = 0; i < k_dim; i += 32) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&stm[i]));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&stm[i + 16]));
            v0 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(v0, 2), max127));
            v1 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(v1, 2), max127));
            __m256i v0_sq = _mm256_mullo_epi16(v0, v0);
            __m256i v1_sq = _mm256_mullo_epi16(v1, v1);
            if (s_has_psqt_skip) {
                psqt_acc = _mm256_add_epi32(psqt_acc, _mm256_madd_epi16(v0_sq, _mm256_load_si256(reinterpret_cast<const __m256i*>(&psqt_w[i]))));
                psqt_acc = _mm256_add_epi32(psqt_acc, _mm256_madd_epi16(v1_sq, _mm256_load_si256(reinterpret_cast<const __m256i*>(&psqt_w[i + 16]))));
            }
            v0 = _mm256_srli_epi16(_mm256_add_epi16(v0_sq, v0), 7);
            v1 = _mm256_srli_epi16(_mm256_add_epi16(v1_sq, v1), 7);
            __m256i packed = _mm256_packus_epi16(v0, v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&h[i]), packed);

            uint32_t mask = static_cast<uint32_t>(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(packed, zero256)))) & 0xFFu;
            uint64_t base_c = static_cast<uint64_t>(i >> 2);
            *reinterpret_cast<uint64_t*>(&nz_idx[nnz]) = s_nz_lut[mask] + 0x0101010101010101ULL * base_c;
            nnz += __builtin_popcount(mask);
        }

        for (size_t i = 0; i < k_dim; i += 32) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&opp[i]));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&opp[i + 16]));
            v0 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(v0, 2), max127));
            v1 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(v1, 2), max127));
            __m256i v0_sq = _mm256_mullo_epi16(v0, v0);
            __m256i v1_sq = _mm256_mullo_epi16(v1, v1);
            if (s_has_psqt_skip) {
                psqt_acc = _mm256_add_epi32(psqt_acc, _mm256_madd_epi16(v0_sq, _mm256_load_si256(reinterpret_cast<const __m256i*>(&psqt_w[k_dim + i]))));
                psqt_acc = _mm256_add_epi32(psqt_acc, _mm256_madd_epi16(v1_sq, _mm256_load_si256(reinterpret_cast<const __m256i*>(&psqt_w[k_dim + i + 16]))));
            }
            v0 = _mm256_srli_epi16(_mm256_add_epi16(v0_sq, v0), 7);
            v1 = _mm256_srli_epi16(_mm256_add_epi16(v1_sq, v1), 7);
            __m256i packed = _mm256_packus_epi16(v0, v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&h[k_dim + i]), packed);

            uint32_t mask = static_cast<uint32_t>(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(packed, zero256)))) & 0xFFu;
            uint64_t base_c = static_cast<uint64_t>((k_dim + i) >> 2);
            *reinterpret_cast<uint64_t*>(&nz_idx[nnz]) = s_nz_lut[mask] + 0x0101010101010101ULL * base_c;
            nnz += __builtin_popcount(mask);
        }

        const int32_t* h32 = reinterpret_cast<const int32_t*>(h);
        if (s_has_hidden2) {
            return evaluate_dense_head_impl<false, true, false, true>(h32, nz_idx, nnz, pb, nullptr);
        }
        return evaluate_dense_head_impl<false, false, false, true>(h32, nz_idx, nnz, pb, nullptr);
    } else {
        const __m256i clamp_max = _mm256_set1_epi8(127);

        for (size_t i = 0; i < s_k; i += 32) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&stm[i]));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&stm[i + 16]));
            v0 = _mm256_srai_epi16(v0, 2);
            v1 = _mm256_srai_epi16(v1, 2);
            __m256i p = _mm256_packus_epi16(v0, v1);
            p = _mm256_min_epu8(p, clamp_max);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&h[i]), p);

            uint32_t mask = static_cast<uint32_t>(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(p, zero256)))) & 0xFFu;
            uint64_t base_c = static_cast<uint64_t>(i >> 2);
            *reinterpret_cast<uint64_t*>(&nz_idx[nnz]) = s_nz_lut[mask] + 0x0101010101010101ULL * base_c;
            nnz += __builtin_popcount(mask);
        }

        for (size_t i = 0; i < s_k; i += 32) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&opp[i]));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&opp[i + 16]));
            v0 = _mm256_srai_epi16(v0, 2);
            v1 = _mm256_srai_epi16(v1, 2);
            __m256i p = _mm256_packus_epi16(v0, v1);
            p = _mm256_min_epu8(p, clamp_max);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&h[s_k + i]), p);

            uint32_t mask = static_cast<uint32_t>(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(p, zero256)))) & 0xFFu;
            uint64_t base_c = static_cast<uint64_t>((s_k + i) >> 2);
            *reinterpret_cast<uint64_t*>(&nz_idx[nnz]) = s_nz_lut[mask] + 0x0101010101010101ULL * base_c;
            nnz += __builtin_popcount(mask);
        }

        return evaluate_dense_head_impl<false, false, false, false>(
            reinterpret_cast<const int32_t*>(h), nz_idx, nnz, pb, nullptr
        );
    }
}

int NNUE::evaluate(const Position& pos) {
    if (!s_loaded) return 0;
    alignas(64) std::array<int16_t, 2 * NNUE_K> local_buf;
    Accumulator acc;
    acc.white = local_buf.data();
    acc.black = local_buf.data() + s_k;
    compute_accumulator(pos, acc);
    return evaluate(acc, pos.turn(), popcount(pos.all_pieces()));
}

} // namespace mahix
