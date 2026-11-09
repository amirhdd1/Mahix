#include "nnue.h"
#include <cstring>
#include <vector>

namespace mahix {

bool NNUE::s_loaded = false;
bool NNUE::s_use_screlu = false;
bool NNUE::s_has_hidden2 = false;
bool NNUE::s_has_psqt_skip = false;
bool NNUE::s_is_mnn8 = false;
size_t NNUE::s_num_buckets = 1;
size_t NNUE::s_num_phase_buckets = 1;
size_t NNUE::s_k = 128;
alignas(64) std::array<int16_t, NNUE_K> NNUE::s_feature_bias;
alignas(64) std::array<int16_t, NNUE_MAX_BUCKETS * 768 * NNUE_K> NNUE::s_feature_weights;
alignas(64) std::array<int8_t, NNUE_PHASE_BUCKETS * NNUE_M * (2 * NNUE_K)> NNUE::s_dense1_weights;
alignas(64) std::array<int8_t, NNUE_PHASE_BUCKETS * (2 * NNUE_K / 4) * NNUE_M * 4> NNUE::s_dense1_sparse;
alignas(64) std::array<int32_t, NNUE_PHASE_BUCKETS * NNUE_M> NNUE::s_dense1_bias;
alignas(64) std::array<float, NNUE_PHASE_BUCKETS * NNUE_M> NNUE::s_dense2_weights_scaled;
alignas(64) std::array<float, NNUE_PHASE_BUCKETS> NNUE::s_dense2_bias;
alignas(64) std::array<float, NNUE_PHASE_BUCKETS * NNUE_M * NNUE_M> NNUE::s_hidden2_weights_t;
alignas(64) std::array<float, NNUE_PHASE_BUCKETS * NNUE_M> NNUE::s_hidden2_bias;
alignas(64) std::array<float, NNUE_PHASE_BUCKETS * NNUE_M> NNUE::s_dense3_weights_scaled;
alignas(64) std::array<int16_t, NNUE_PHASE_BUCKETS * (2 * NNUE_K)> NNUE::s_psqt_skip_weights_q;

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
    if (!is_mnn1 && !is_mnn3 && !is_mnn4 && !is_mnn5 && !is_mnn6 && !is_mnn7 && !is_mnn8) {
        std::cerr << "NNUE: Invalid magic in " << path << std::endl;
        s_loaded = false;
        return false;
    }

    uint32_t k = 0, m = 0;
    f.read(reinterpret_cast<char*>(&k), 4);
    f.read(reinterpret_cast<char*>(&m), 4);

    if ((k != 128 && k != 256) || m != NNUE_M) {
        std::cerr << "NNUE: Dimension mismatch! File has k=" << k << ", m=" << m 
                  << "; expected k=128 or 256, m=" << NNUE_M << std::endl;
        s_loaded = false;
        return false;
    }

    size_t num_buckets = (is_mnn4 || is_mnn5 || is_mnn6 || is_mnn7 || is_mnn8) ? 4 : 1;
    size_t num_phase_buckets = (is_mnn6 || is_mnn7 || is_mnn8) ? NNUE_PHASE_BUCKETS : 1;
    size_t num_d1_phase_buckets = is_mnn8 ? NNUE_PHASE_BUCKETS : 1;
    size_t num_ft_weights = num_buckets * 768 * k;

    // Temporary float buffers to read original float weights
    std::vector<float> f_bias(k);
    std::vector<float> f_weights(num_ft_weights);
    std::vector<float> f_d1_w(num_d1_phase_buckets * NNUE_M * 2 * k);
    std::vector<float> f_d1_b(num_d1_phase_buckets * NNUE_M);
    std::vector<float> f_d2_w(num_phase_buckets * NNUE_M, 0.0f);
    std::vector<float> f_d2_b(num_phase_buckets, 0.0f);
    std::vector<float> f_h2_w(num_phase_buckets * NNUE_M * NNUE_M, 0.0f);
    std::vector<float> f_h2_b(num_phase_buckets * NNUE_M, 0.0f);
    std::vector<float> f_d3_w(num_phase_buckets * NNUE_M, 0.0f);
    std::vector<float> f_psqt_skip_w(num_phase_buckets * 2 * k, 0.0f);

    f.read(reinterpret_cast<char*>(f_bias.data()), sizeof(float) * k);
    f.read(reinterpret_cast<char*>(f_weights.data()), sizeof(float) * num_ft_weights);
    f.read(reinterpret_cast<char*>(f_d1_w.data()), sizeof(float) * (num_d1_phase_buckets * NNUE_M * 2 * k));
    f.read(reinterpret_cast<char*>(f_d1_b.data()), sizeof(float) * (num_d1_phase_buckets * NNUE_M));
    f.read(reinterpret_cast<char*>(f_d2_w.data()), sizeof(float) * (num_phase_buckets * NNUE_M));
    f.read(reinterpret_cast<char*>(f_d2_b.data()), sizeof(float) * num_phase_buckets);

    if (is_mnn5 || is_mnn6 || is_mnn7 || is_mnn8) {
        f.read(reinterpret_cast<char*>(f_h2_w.data()), sizeof(float) * (num_phase_buckets * NNUE_M * NNUE_M));
        f.read(reinterpret_cast<char*>(f_h2_b.data()), sizeof(float) * (num_phase_buckets * NNUE_M));
        f.read(reinterpret_cast<char*>(f_d3_w.data()), sizeof(float) * (num_phase_buckets * NNUE_M));
    }
    if (is_mnn7 || is_mnn8) {
        f.read(reinterpret_cast<char*>(f_psqt_skip_w.data()), sizeof(float) * (num_phase_buckets * 2 * k));
    }

    if (!f.good()) {
        std::cerr << "NNUE: Error reading weights from " << path << std::endl;
        s_loaded = false;
        return false;
    }

    s_use_screlu = (is_mnn3 || is_mnn4 || is_mnn5 || is_mnn6 || is_mnn7 || is_mnn8);
    s_has_hidden2 = (is_mnn5 || is_mnn6 || is_mnn7 || is_mnn8);
    s_has_psqt_skip = (is_mnn7 || is_mnn8);
    s_is_mnn8 = is_mnn8;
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
    size_t num_chunks = (2 * s_k) / 4;
    size_t d1_stride = NNUE_M * (2 * NNUE_K);
    size_t d1_sparse_stride = (2 * NNUE_K / 4) * NNUE_M * 4;
    for (size_t pb = 0; pb < NNUE_PHASE_BUCKETS; ++pb) {
        size_t src_d1_pb = (pb < num_d1_phase_buckets) ? pb : 0;
        for (size_t i = 0; i < NNUE_M * 2 * s_k; ++i) {
            float val = std::round(f_d1_w[src_d1_pb * (NNUE_M * 2 * s_k) + i] * S2);
            val = std::max(-128.0f, std::min(127.0f, val));
            s_dense1_weights[pb * d1_stride + i] = static_cast<int8_t>(val);
        }
        for (size_t c = 0; c < num_chunks; ++c) {
            for (size_t j = 0; j < NNUE_M; ++j) {
                for (size_t r = 0; r < 4; ++r) {
                    s_dense1_sparse[pb * d1_sparse_stride + (c * NNUE_M + j) * 4 + r] =
                        s_dense1_weights[pb * d1_stride + j * (2 * s_k) + 4 * c + r];
                }
            }
        }
        for (size_t j = 0; j < NNUE_M; ++j) {
            s_dense1_bias[pb * NNUE_M + j] = static_cast<int32_t>(std::round(f_d1_b[src_d1_pb * NNUE_M + j] * (127.0f * S2)));
        }
    }
    for (size_t pb = 0; pb < NNUE_PHASE_BUCKETS; ++pb) {
        size_t src_pb = (pb < num_phase_buckets) ? pb : 0;
        s_dense2_bias[pb] = f_d2_b[src_pb];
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
        for (size_t i = 0; i < 2 * s_k; ++i) {
            float pw = (is_mnn7 || is_mnn8) ? f_psqt_skip_w[src_pb * (2 * s_k) + i] : 0.0f;
            float pw_q = std::max(-32767.0f, std::min(32767.0f, std::round(pw * 65536.0f)));
            s_psqt_skip_weights_q[pb * (2 * NNUE_K) + i] = static_cast<int16_t>(pw_q);
        }
    }

    s_loaded = true;
    std::cout << "NNUE: Successfully loaded and quantized AVX2 neural weights ("
              << (is_mnn8 ? "MNN8 HalfKAv2_hm 4x4-Quadrant x 8-PhaseBucket Dense1+Dense2+H2+SkipPSQT" : (is_mnn7 ? "MNN7 4-KingBucket x 8-PhaseBucket 2-Layer SCReLU + 256->1 Skip-PSQT Head" : (is_mnn6 ? "MNN6 4-KingBucket x 8-PhaseBucket 2-Layer SCReLU" : (is_mnn5 ? "MNN5 4-Bucket 2-Hidden-Layer SCReLU" : (is_mnn4 ? "MNN4 4-Bucket SCReLU" : (s_use_screlu ? "MNN3 SCReLU" : "MNN1 CReLU"))))))
              << ", k=" << s_k << ") from " << path << std::endl;
    return true;
}

void NNUE::compute_single_side(const Position& pos, Accumulator& acc, Color side) {
    if (side == WHITE) {
        std::copy(s_feature_bias.begin(), s_feature_bias.begin() + s_k, acc.white.begin());
        Square wk = pos.king_square(WHITE);
        uint8_t w_kb = (s_num_buckets == 4) ? king_bucket(wk, WHITE) : 0;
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
        std::copy(s_feature_bias.begin(), s_feature_bias.begin() + s_k, acc.black.begin());
        Square bk = pos.king_square(BLACK);
        uint8_t b_kb = (s_num_buckets == 4) ? king_bucket(bk, BLACK) : 0;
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
    std::copy(s_feature_bias.begin(), s_feature_bias.begin() + s_k, acc.white.begin());
    std::copy(s_feature_bias.begin(), s_feature_bias.begin() + s_k, acc.black.begin());

    Square wk = pos.king_square(WHITE);
    Square bk = pos.king_square(BLACK);
    acc.w_kb = (s_num_buckets == 4) ? king_bucket(wk, WHITE) : 0;
    acc.b_kb = (s_num_buckets == 4) ? king_bucket(bk, BLACK) : 0;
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
    acc.computed = true;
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
    std::copy(src.white.begin(), src.white.begin() + s_k, dst.white.begin());
    std::copy(src.black.begin(), src.black.begin() + s_k, dst.black.begin());
    dst.computed = true;
}

void NNUE::apply_lazy_move(Accumulator& next, const Accumulator& curr, Move m, Piece moving, Piece captured) {
    Square from = m.from();
    Square to = m.to();
    next.w_kb = curr.w_kb;
    next.b_kb = curr.b_kb;
    next.w_orient = curr.w_orient;
    next.b_orient = curr.b_orient;
    next.computed = true;

    if (m.type() == NORMAL) {
        int pt_idx = piece_type(moving) - 1;
        Color c = piece_color(moving);
        int w_base = static_cast<int>(curr.w_kb) * 768;
        int b_base = static_cast<int>(curr.b_kb) * 768;

        int w_off = (c == WHITE ? pt_idx : (6 + pt_idx)) * 64;
        int b_off = (c == BLACK ? pt_idx : (6 + pt_idx)) * 64;

        const int16_t* w_sub0 = &s_feature_weights[(w_base + w_off + (from ^ curr.w_orient)) * s_k];
        const int16_t* w_add0 = &s_feature_weights[(w_base + w_off + (to ^ curr.w_orient)) * s_k];
        const int16_t* b_sub0 = &s_feature_weights[(b_base + b_off + (from ^ curr.b_orient)) * s_k];
        const int16_t* b_add0 = &s_feature_weights[(b_base + b_off + (to ^ curr.b_orient)) * s_k];

        if (captured == NO_PIECE) {
            for (size_t i = 0; i < s_k; i += 16) {
                __m256i cw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.white[i]));
                __m256i fws = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_sub0[i]));
                __m256i fwa = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i]));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.white[i]), _mm256_add_epi16(_mm256_sub_epi16(cw, fws), fwa));

                __m256i cb = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.black[i]));
                __m256i fbs = _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_sub0[i]));
                __m256i fba = _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_add0[i]));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.black[i]), _mm256_add_epi16(_mm256_sub_epi16(cb, fbs), fba));
            }
        } else {
            int cap_pt_idx = piece_type(captured) - 1;
            Color cap_c = piece_color(captured);
            int w_cap_feat = w_base + (cap_c == WHITE ? cap_pt_idx : (6 + cap_pt_idx)) * 64 + (to ^ curr.w_orient);
            int b_cap_feat = b_base + (cap_c == BLACK ? cap_pt_idx : (6 + cap_pt_idx)) * 64 + (to ^ curr.b_orient);
            const int16_t* w_sub1 = &s_feature_weights[w_cap_feat * s_k];
            const int16_t* b_sub1 = &s_feature_weights[b_cap_feat * s_k];

            for (size_t i = 0; i < s_k; i += 16) {
                __m256i cw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.white[i]));
                __m256i fws0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_sub0[i]));
                __m256i fws1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_sub1[i]));
                __m256i fwa  = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i]));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.white[i]), _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(cw, fws0), fws1), fwa));

                __m256i cb = _mm256_load_si256(reinterpret_cast<const __m256i*>(&curr.black[i]));
                __m256i fbs0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_sub0[i]));
                __m256i fbs1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_sub1[i]));
                __m256i fba  = _mm256_load_si256(reinterpret_cast<const __m256i*>(&b_add0[i]));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&next.black[i]), _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(cb, fbs0), fbs1), fba));
            }
        }
        return;
    }

    // Special moves (Castling without bucket change, En Passant, Promotion): copy active s_k elements only
    std::copy(curr.white.begin(), curr.white.begin() + s_k, next.white.begin());
    std::copy(curr.black.begin(), curr.black.begin() + s_k, next.black.begin());

    if (m.type() == CASTLING) {
        remove_piece(next, moving, from);
        add_piece(next, moving, to);
        if (to == 6) { // White OO (f1, g1)
            remove_piece(next, W_ROOK, 7);
            add_piece(next, W_ROOK, 5);
        } else if (to == 2) { // White OOO (c1, d1)
            remove_piece(next, W_ROOK, 0);
            add_piece(next, W_ROOK, 3);
        } else if (to == 62) { // Black OO (f8, g8)
            remove_piece(next, B_ROOK, 63);
            add_piece(next, B_ROOK, 61);
        } else if (to == 58) { // Black OOO (c8, d8)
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

void NNUE::update_move(Accumulator& next, const Accumulator& curr, const Position& pos, Move m) {
    Piece moving = pos.piece_at(m.from());
    Square from = m.from();
    Square to = m.to();

    if (s_num_buckets == 4 && piece_type(moving) == KING) {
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
            next.computed = true;
            Color opp_c = ~mover_c;
            if (opp_c == WHITE) {
                std::copy(curr.white.begin(), curr.white.begin() + s_k, next.white.begin());
            } else {
                std::copy(curr.black.begin(), curr.black.begin() + s_k, next.black.begin());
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
                std::copy(s_feature_bias.begin(), s_feature_bias.begin() + s_k, next.white.begin());
                next.w_kb = new_kb;
                next.w_orient = new_or;
            } else {
                std::copy(s_feature_bias.begin(), s_feature_bias.begin() + s_k, next.black.begin());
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

int NNUE::evaluate(const Accumulator& acc, Color turn, int piece_count) {
    if (!s_loaded) return 0;

    const int16_t* stm = (turn == WHITE) ? acc.white.data() : acc.black.data();
    const int16_t* opp = (turn == WHITE) ? acc.black.data() : acc.white.data();

    // 1. Pack accumulator to uint8_t [0..127] using 256-bit AVX2 and extract non-zero 4-byte chunk indices
    alignas(64) uint8_t h[2 * NNUE_K];
    uint16_t nz_idx[2 * NNUE_K / 4];
    size_t nnz = 0;
    const __m256i zero256 = _mm256_setzero_si256();

    size_t pb = (s_num_phase_buckets == NNUE_PHASE_BUCKETS) ? phase_bucket(piece_count) : 0;
    const int16_t* psqt_w = &s_psqt_skip_weights_q[pb * (2 * NNUE_K)];
    __m256i psqt_acc = zero256;

    if (s_use_screlu) {
        const __m256i max127 = _mm256_set1_epi16(127);

        for (size_t i = 0; i < s_k; i += 32) {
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
            __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(v0, v1), 0xD8);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&h[i]), packed);

            int mask = ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(packed, zero256))) & 0xFF;
            size_t base_c = i >> 2;
            while (mask) {
                int bit = __builtin_ctz(mask);
                nz_idx[nnz++] = static_cast<uint16_t>(base_c + bit);
                mask &= mask - 1;
            }
        }

        for (size_t i = 0; i < s_k; i += 32) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&opp[i]));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&opp[i + 16]));
            v0 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(v0, 2), max127));
            v1 = _mm256_max_epi16(zero256, _mm256_min_epi16(_mm256_srai_epi16(v1, 2), max127));
            __m256i v0_sq = _mm256_mullo_epi16(v0, v0);
            __m256i v1_sq = _mm256_mullo_epi16(v1, v1);
            if (s_has_psqt_skip) {
                psqt_acc = _mm256_add_epi32(psqt_acc, _mm256_madd_epi16(v0_sq, _mm256_load_si256(reinterpret_cast<const __m256i*>(&psqt_w[s_k + i]))));
                psqt_acc = _mm256_add_epi32(psqt_acc, _mm256_madd_epi16(v1_sq, _mm256_load_si256(reinterpret_cast<const __m256i*>(&psqt_w[s_k + i + 16]))));
            }
            v0 = _mm256_srli_epi16(_mm256_add_epi16(v0_sq, v0), 7);
            v1 = _mm256_srli_epi16(_mm256_add_epi16(v1_sq, v1), 7);
            __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(v0, v1), 0xD8);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&h[s_k + i]), packed);

            int mask = ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(packed, zero256))) & 0xFF;
            size_t base_c = (s_k + i) >> 2;
            while (mask) {
                int bit = __builtin_ctz(mask);
                nz_idx[nnz++] = static_cast<uint16_t>(base_c + bit);
                mask &= mask - 1;
            }
        }
    } else {
        const __m256i clamp_max = _mm256_set1_epi8(127);

        for (size_t i = 0; i < s_k; i += 32) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&stm[i]));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&stm[i + 16]));
            v0 = _mm256_srai_epi16(v0, 2);
            v1 = _mm256_srai_epi16(v1, 2);
            __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi16(v0, v1), 0xD8);
            p = _mm256_min_epu8(p, clamp_max);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&h[i]), p);

            int mask = ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(p, zero256))) & 0xFF;
            size_t base_c = i >> 2;
            while (mask) {
                int bit = __builtin_ctz(mask);
                nz_idx[nnz++] = static_cast<uint16_t>(base_c + bit);
                mask &= mask - 1;
            }
        }

        for (size_t i = 0; i < s_k; i += 32) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&opp[i]));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&opp[i + 16]));
            v0 = _mm256_srai_epi16(v0, 2);
            v1 = _mm256_srai_epi16(v1, 2);
            __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi16(v0, v1), 0xD8);
            p = _mm256_min_epu8(p, clamp_max);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&h[s_k + i]), p);

            int mask = ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(p, zero256))) & 0xFF;
            size_t base_c = (s_k + i) >> 2;
            while (mask) {
                int bit = __builtin_ctz(mask);
                nz_idx[nnz++] = static_cast<uint16_t>(base_c + bit);
                mask &= mask - 1;
            }
        }
    }

    // 2. Sparse Chunk-Transposed AVX2 Dense 1 across only non-zero 4-byte chunks (phase-bucketed in MNN8)
    const int32_t* h32 = reinterpret_cast<const int32_t*>(h);
    const __m256i ones = _mm256_set1_epi16(1);
    const int32_t* d1_b = &s_dense1_bias[pb * NNUE_M];
    const int8_t* d1_sparse_pb = &s_dense1_sparse[pb * (2 * NNUE_K / 4) * NNUE_M * 4];

    __m256i acc0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&d1_b[0]));
    __m256i acc1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&d1_b[8]));
    __m256i acc2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&d1_b[16]));
    __m256i acc3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&d1_b[24]));

    for (size_t k = 0; k < nnz; ++k) {
        size_t c = nz_idx[k];
        __m256i hv = _mm256_set1_epi32(h32[c]);
        const int8_t* w_ptr = &d1_sparse_pb[c * 128];
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(hv, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr + 0))), ones));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(hv, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr + 32))), ones));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(hv, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr + 64))), ones));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(hv, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr + 96))), ones));
    }

    const __m256i max8128 = _mm256_set1_epi32(8128);
    acc0 = _mm256_max_epi32(zero256, _mm256_min_epi32(max8128, acc0));
    acc1 = _mm256_max_epi32(zero256, _mm256_min_epi32(max8128, acc1));
    acc2 = _mm256_max_epi32(zero256, _mm256_min_epi32(max8128, acc2));
    acc3 = _mm256_max_epi32(zero256, _mm256_min_epi32(max8128, acc3));

    __m256 zf0 = _mm256_cvtepi32_ps(acc0);
    __m256 zf1 = _mm256_cvtepi32_ps(acc1);
    __m256 zf2 = _mm256_cvtepi32_ps(acc2);
    __m256 zf3 = _mm256_cvtepi32_ps(acc3);

    if (s_use_screlu) {
        const __m256 inv8128 = _mm256_set1_ps(1.0f / 8128.0f);
        zf0 = _mm256_mul_ps(zf0, inv8128); zf0 = _mm256_mul_ps(zf0, zf0);
        zf1 = _mm256_mul_ps(zf1, inv8128); zf1 = _mm256_mul_ps(zf1, zf1);
        zf2 = _mm256_mul_ps(zf2, inv8128); zf2 = _mm256_mul_ps(zf2, zf2);
        zf3 = _mm256_mul_ps(zf3, inv8128); zf3 = _mm256_mul_ps(zf3, zf3);
    }

    const float* d2_w = &s_dense2_weights_scaled[pb * NNUE_M];

    // 3. Dense 2 (skip connection from z1 -> out) fused directly in YMM registers
    __m256 out_vec0 = _mm256_mul_ps(zf0, _mm256_load_ps(d2_w + 0));
    __m256 out_vec1 = _mm256_mul_ps(zf1, _mm256_load_ps(d2_w + 8));
    __m256 out_vec2 = _mm256_mul_ps(zf2, _mm256_load_ps(d2_w + 16));
    __m256 out_vec3 = _mm256_mul_ps(zf3, _mm256_load_ps(d2_w + 24));

    // 4. Optional MNN5/MNN6/MNN7 Second Hidden Layer (32 -> 32 SCReLU -> 1) in YMM registers
    if (s_has_hidden2) {
        alignas(32) float z1_buf[NNUE_M];
        _mm256_store_ps(&z1_buf[0], zf0);
        _mm256_store_ps(&z1_buf[8], zf1);
        _mm256_store_ps(&z1_buf[16], zf2);
        _mm256_store_ps(&z1_buf[24], zf3);

        const float* h2_b = &s_hidden2_bias[pb * NNUE_M];
        const float* h2_w_base = &s_hidden2_weights_t[pb * NNUE_M * NNUE_M];
        const float* d3_w = &s_dense3_weights_scaled[pb * NNUE_M];

        __m256 h2_0 = _mm256_load_ps(h2_b + 0);
        __m256 h2_1 = _mm256_load_ps(h2_b + 8);
        __m256 h2_2 = _mm256_load_ps(h2_b + 16);
        __m256 h2_3 = _mm256_load_ps(h2_b + 24);

        for (size_t i = 0; i < NNUE_M; ++i) {
            float z_val = z1_buf[i];
            if (z_val == 0.0f) continue;
            __m256 zv = _mm256_set1_ps(z_val);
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
    if (s_has_psqt_skip) {
        const __m256 inv_psqt = _mm256_set1_ps(1.0f / (127.0f * 127.0f * 65536.0f));
        s_all = _mm256_fmadd_ps(_mm256_cvtepi32_ps(psqt_acc), inv_psqt, s_all);
    }

    __m128 flo = _mm256_castps256_ps128(s_all);
    __m128 fhi = _mm256_extractf128_ps(s_all, 1);
    __m128 fs = _mm_add_ps(flo, fhi);
    fs = _mm_hadd_ps(fs, fs);
    fs = _mm_hadd_ps(fs, fs);
    float out = _mm_cvtss_f32(fs) + s_dense2_bias[pb];

    float cp = std::max(-2000.0f, std::min(2000.0f, out * 173.71779276f));
    return static_cast<int>(std::lround(cp));
}

int NNUE::evaluate(const Position& pos) {
    if (!s_loaded) return 0;
    Accumulator acc;
    compute_accumulator(pos, acc);
    return evaluate(acc, pos.turn(), popcount(pos.all_pieces()));
}

} // namespace mahix
