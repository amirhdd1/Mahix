// Copyright (C) 2026 Amirhossein Haddadi
// SPDX-License-Identifier: GPL-3.0-only

#include "types.h"
#include "bitboard.h"
#include "zobrist.h"
#include "position.h"
#include "evaluator.h"
#include "classical_eval.h"
#include "nnue.h"
#include "transposition_table.h"
#include "search.h"
#include "polyglot.h"
#include "pyrrhic/tbprobe.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <thread>
#include <mutex>
#include <random>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cmath>

#ifdef _WIN32
#include <windows.h>
#include <mmsystem.h>
#endif

namespace fs = std::filesystem;
using namespace mahix;

namespace {

static const std::vector<std::string> BENCH_FENS = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bq1rk1/pp1n1ppp/2pbpn2/3p4/2PP4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 2 8",
    "r1bqk2r/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 0 6",
    "2kr3r/pbpnqppp/1p2pn2/3p4/2PP4/1PN1PN2/PBQ1BPPP/2KR3R w - - 3 10",
    "r2q1rk1/ppp1bppp/2np1n2/4p1B1/2B1P1b1/2NP1N2/PPP1QPPP/R4RK1 w - - 6 8",
    "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 1 8",
    "3r2k1/pp1rqppp/2n1pn2/2pp4/3P4/1P1BPN2/PBPN1PPP/2RQR1K1 w - - 4 12",
    "r2qk2r/ppp1bppp/2n1bn2/3pp3/8/1P1P1NP1/PBP1PPBP/RN1Q1RK1 b kq - 1 7",
    "4rrk1/1pp2ppp/p1n2q2/3p4/3P2b1/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 3 11",
    "r1b2rk1/pp1p1ppp/2n1pn2/q1b5/2P5/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 4 8",
    "8/5pk1/R6p/2r3p1/5P2/6P1/7P/6K1 w - - 0 40",
    "8/8/4kpp1/3p1b2/p6P/2B5/6P1/6K1 b - - 0 45",
    "2r3k1/5ppp/p3p3/1p6/3R4/P3P3/1P3PPP/6K1 w - - 0 30",
    "4k3/8/8/3K4/4P3/8/8/8 w - - 0 60",
    "8/2k5/8/2p1K3/2P5/8/8/8 w - - 0 55",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",
    "rnbqk2r/ppppppbp/5np1/8/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP3PPP/R1BQKB1R w KQ - 1 6"
};

struct PerftTestCase {
    const char* name;
    const char* fen;
    int depth;
    uint64_t expected;
};

static const PerftTestCase PERFT_SUITE[] = {
    {"Startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4865609ULL},
    {"Kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603ULL},
    {"Pos 3",    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11030083ULL},
    {"Pos 4",    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15833292ULL},
    {"Pos 5",    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487ULL},
    {"Pos 6",    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3894594ULL}
};

uint64_t run_perft(Position& pos, int depth) {
    if (depth <= 0) return 1ULL;
    Move moves[256];
    int cnt = pos.generate_legal_moves_buf(moves, false);
    if (depth == 1) return static_cast<uint64_t>(cnt);

    uint64_t nodes = 0;
    UndoInfo undo;
    for (int i = 0; i < cnt; ++i) {
        pos.make_move(moves[i], undo);
        nodes += run_perft(pos, depth - 1);
        pos.unmake_move(moves[i], undo);
    }
    return nodes;
}

std::string find_default_nnue(const char* argv0) {
    std::vector<std::string> rel_candidates = {
        "models/mahix_nnue_scratch_gen12_mnn10_k768.bin",
        "mahix_nnue_scratch_gen12_mnn10_k768.bin",
        "models/mahix_nnue_scratch_gen11_mnn11_k512.bin",
        "mahix_nnue_scratch_gen11_mnn11_k512.bin",
        "models/mahix_nnue_scratch_gen11_mnn7.bin",
        "models/mahix_nnue_scratch_gen10.bin",
        "models/mahix_nnue_scratch_gen9.bin",
        "models/mahix_nnue_scratch_gen8.bin",
        "models/mahix_nnue_scratch_gen7.bin",
        "models/mahix_nnue_scratch_gen6.bin",
        "models/mahix_nnue_scratch_gen5.bin",
        "models/mahix_nnue_scratch_gen4.bin",
        "models/mahix_nnue_scratch_gen3.bin",
        "models/mahix_nnue_scratch_gen2.bin",
        "models/mahix_nnue_scratch_gen1.bin",
        "models/mahix_nnue_v18_mnn7_frozen_backbone.bin",
        "models/mahix_nnue_v19_mnn7_step3_candidate.bin"
    };

    std::vector<fs::path> base_dirs;
    base_dirs.push_back(fs::current_path());
    if (argv0) {
        std::error_code ec;
        fs::path exe_path = fs::canonical(fs::path(argv0), ec);
        if (!ec) {
            fs::path exe_dir = exe_path.parent_path();
            base_dirs.push_back(exe_dir);
            if (exe_dir.has_parent_path()) {
                base_dirs.push_back(exe_dir.parent_path());
            }
        }
    }

    for (const auto& base : base_dirs) {
        for (const auto& rel : rel_candidates) {
            fs::path p = base / rel;
            std::error_code ec;
            if (fs::exists(p, ec)) {
                return p.string();
            }
        }
    }
    return "models/mahix_nnue_scratch_gen4.bin";
}

int run_perft_suite() {
    Bitboards::init();
    Zobrist::init();
    std::cout << "=== Mahix Native Perft Suite ===" << std::endl;
    auto t0 = std::chrono::high_resolution_clock::now();
    uint64_t total_nodes = 0;
    bool all_ok = true;

    for (const auto& tc : PERFT_SUITE) {
        Position pos(tc.fen);
        auto pt0 = std::chrono::high_resolution_clock::now();
        uint64_t nodes = run_perft(pos, tc.depth);
        auto pt1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(pt1 - pt0).count();
        double mnps = (nodes / std::max(0.001, ms / 1000.0)) / 1e6;
        bool ok = (nodes == tc.expected);
        if (!ok) all_ok = false;
        total_nodes += nodes;
        std::cout << "  " << tc.name << " (d=" << tc.depth << "): " << nodes
                  << " nodes in " << ms << " ms (" << mnps << "M NPS) ["
                  << (ok ? "PASS" : "FAIL") << "]" << std::endl;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double total_mnps = (total_nodes / std::max(0.001, total_ms / 1000.0)) / 1e6;
    std::cout << "Total Perft: " << total_nodes << " nodes in " << total_ms
              << " ms (" << total_mnps << "M NPS) - " << (all_ok ? "ALL PASSED" : "FAILED") << std::endl;
    return all_ok ? 0 : 1;
}

void run_bench(SearchEngine& searcher, TranspositionTable& tt, int depth) {
    tt.clear();
    searcher.clear_histories();
    searcher.set_num_threads(1);
    searcher.set_use_nnue(NNUE::is_loaded());

    uint64_t total_nodes = 0;
    auto t0 = std::chrono::high_resolution_clock::now();

    for (size_t i = 0; i < BENCH_FENS.size(); ++i) {
        Position pos(BENCH_FENS[i]);
        SearchLimits limits;
        limits.max_depth = depth;
        limits.max_nodes = 0;
        limits.time_limit_ms = 0;

        searcher.prepare_search();
        SearchResult res = searcher.search(pos, limits);
        total_nodes += res.nodes;
        std::cout << "Position [" << (i + 1) << "/" << BENCH_FENS.size() << "] bestmove "
                  << res.best_move.uci() << " score cp " << res.score
                  << " depth " << res.depth << " nodes " << res.nodes << std::endl;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    uint64_t elapsed_ms = static_cast<uint64_t>(std::max(1.0, std::chrono::duration<double, std::milli>(t1 - t0).count()));
    uint64_t nps = (total_nodes * 1000ULL) / elapsed_ms;

    std::cout << "===========================" << std::endl;
    std::cout << "Total time (ms) : " << elapsed_ms << std::endl;
    std::cout << "Nodes searched  : " << total_nodes << std::endl;
    std::cout << "Nodes/second    : " << nps << std::endl;
}

Move probe_syzygy_root_dtz(Position& pos, int& out_score) {
    if (TB_LARGEST <= 0 || pos.castling_rights() != 0 ||
        popcount(pos.all_pieces()) > TB_LARGEST || pos.is_check(~pos.turn())) {
        return Move();
    }
    unsigned ep_sq = (pos.ep_square() < 0) ? 0U : static_cast<unsigned>(pos.ep_square());
    unsigned res = tb_probe_root(
        pos.pieces(WHITE), pos.pieces(BLACK),
        pos.pieces(KING, WHITE) | pos.pieces(KING, BLACK),
        pos.pieces(QUEEN, WHITE) | pos.pieces(QUEEN, BLACK),
        pos.pieces(ROOK, WHITE) | pos.pieces(ROOK, BLACK),
        pos.pieces(BISHOP, WHITE) | pos.pieces(BISHOP, BLACK),
        pos.pieces(KNIGHT, WHITE) | pos.pieces(KNIGHT, BLACK),
        pos.pieces(PAWN, WHITE) | pos.pieces(PAWN, BLACK),
        static_cast<unsigned>(pos.halfmove_clock()),
        ep_sq,
        pos.turn() == WHITE,
        nullptr
    );
    if (res == TB_RESULT_FAILED || res == TB_RESULT_CHECKMATE || res == TB_RESULT_STALEMATE) {
        return Move();
    }
    unsigned wdl = TB_GET_WDL(res);
    Square from_sq = static_cast<Square>(TB_GET_FROM(res));
    Square to_sq   = static_cast<Square>(TB_GET_TO(res));
    unsigned promo = TB_GET_PROMOTES(res);

    PieceType want_promo = NO_PIECE_TYPE;
    if (promo == PYRRHIC_FLAG_QPROMO) want_promo = QUEEN;
    else if (promo == PYRRHIC_FLAG_RPROMO) want_promo = ROOK;
    else if (promo == PYRRHIC_FLAG_BPROMO) want_promo = BISHOP;
    else if (promo == PYRRHIC_FLAG_NPROMO) want_promo = KNIGHT;

    std::vector<Move> legal;
    pos.generate_legal_moves(legal, false);
    for (const auto& m : legal) {
        if (m.from() == from_sq && m.to() == to_sq) {
            if (want_promo != NO_PIECE_TYPE) {
                if (m.type() == PROMOTION && m.promotion() == want_promo) {
                    out_score = (wdl == TB_WIN) ? 20000 : ((wdl == TB_LOSS) ? -20000 : 0);
                    return m;
                }
            } else if (m.type() != PROMOTION) {
                out_score = (wdl == TB_WIN) ? 20000 : ((wdl == TB_LOSS) ? -20000 : 0);
                return m;
            }
        }
    }
    return Move();
}

int run_datagen(int num_games, uint64_t nodes_per_move, int num_threads, const std::string& out_path, const std::string& epd_path) {
    std::vector<std::string> book_fens;
    if (!epd_path.empty()) {
        std::ifstream bf(epd_path);
        std::string line;
        while (std::getline(bf, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            // Extract first 4 or 6 FEN fields before ';' or 'bm'
            std::istringstream iss(line);
            std::string f0, f1, f2, f3;
            if (iss >> f0 >> f1 >> f2 >> f3) {
                book_fens.push_back(f0 + " " + f1 + " " + f2 + " " + f3 + " 0 1");
            }
        }
    }
    if (book_fens.empty()) {
        book_fens = BENCH_FENS;
    }

    fs::path p(out_path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream out_file(out_path, std::ios::app);
    if (!out_file.is_open()) {
        std::cerr << "Error: Cannot open output file " << out_path << std::endl;
        return 1;
    }

    std::cout << "=== Mahix Native Self-Play Data Generator ===" << std::endl;
    std::cout << "Games: " << num_games << " | Nodes/move: " << nodes_per_move
              << " | Threads: " << num_threads << " | Book FENs: " << book_fens.size()
              << " | Output: " << out_path << std::endl;

    std::atomic<int> games_started{0};
    std::atomic<int> games_done{0};
    std::atomic<uint64_t> total_positions{0};
    std::atomic<uint64_t> total_nodes{0};
    std::mutex out_mutex;
    auto t_start = std::chrono::high_resolution_clock::now();
    uint64_t run_id = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()
        ).count()
    );

    struct PendingSample {
        std::string fen;
        int cp_white;
        int ply;
    };

    auto worker_fn = [&](int tid) {
        Evaluator ev;
        TranspositionTable w_tt(4);
        SearchEngine w_search(&ev, &w_tt);
        w_search.set_num_threads(1);
        w_search.set_use_nnue(NNUE::is_loaded());
        std::mt19937_64 rng(1337ULL + static_cast<uint64_t>(tid) * 999983ULL +
                            static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count()));

        while (true) {
            int g_idx = games_started.fetch_add(1);
            if (g_idx >= num_games) break;

            std::vector<PendingSample> game_samples;
            game_samples.reserve(128);
            std::vector<UndoInfo> undo_stack(512);
            double game_result_white = 0.5; // 1.0 = White win, 0.0 = Black win, 0.5 = Draw

            while (true) {
                w_tt.clear();
                w_search.clear_histories();
                game_samples.clear();

                Position pos;
                const std::string& start_fen = book_fens[rng() % book_fens.size()];
                if (!pos.set_fen(start_fen)) {
                    pos.set_startpos();
                }

                // Play 6 to 8 random legal plies on top of the balanced book position (§4)
                UndoInfo u_init[16];
                int init_random_plies = 6 + static_cast<int>(rng() % 3);
                bool random_ok = true;
                for (int rp = 0; rp < init_random_plies; ++rp) {
                    Move legals[256];
                    int cnt = pos.generate_legal_moves_buf(legals, false);
                    if (cnt == 0 || pos.halfmove_clock() >= 100 || pos.is_insufficient_material() || pos.is_repetition(3)) {
                        random_ok = false;
                        break;
                    }
                    Move rm = legals[rng() % cnt];
                    pos.make_move(rm, u_init[rp]);
                }
                if (!random_ok) continue;

                int ply = 0;
                int win_adj_count = 0;
                int draw_adj_count = 0;
                bool discarded = false;
                game_result_white = 0.5;
                int last_score_white = 0;
                bool had_score = false;

                while (ply < 320) {
                    Move legals[256];
                    int cnt = pos.generate_legal_moves_buf(legals, false);
                    if (cnt == 0) {
                        if (pos.is_check()) {
                            game_result_white = (pos.turn() == WHITE) ? 0.0 : 1.0;
                        } else {
                            game_result_white = 0.5;
                        }
                        break;
                    }
                    if (pos.halfmove_clock() >= 100 || pos.is_insufficient_material() || pos.is_repetition(3)) {
                        game_result_white = 0.5;
                        break;
                    }

                    SearchLimits limits;
                    limits.max_depth = 32;
                    limits.soft_nodes = nodes_per_move;
                    limits.max_nodes = nodes_per_move * 5;
                    limits.time_limit_ms = 0;

                    w_search.prepare_search();
                    SearchResult res = w_search.search(pos, limits);
                    total_nodes.fetch_add(res.nodes, std::memory_order_relaxed);

                    Move best_m = res.best_move;
                    if (best_m.is_null()) best_m = legals[0];

                    int score_white = (pos.turn() == WHITE) ? res.score : -res.score;
                    last_score_white = score_white;
                    had_score = true;

                    // Discard the game if the exit search after random plies (or before the first quiet sample) has |eval| > 300 (§4)
                    if (game_samples.empty() && std::abs(score_white) > 300) {
                        discarded = true;
                        break;
                    }

                    // G2: Milder adjudication so generator's own eval does not prematurely bias WDL labels
                    if (std::abs(score_white) >= 1000) {
                        win_adj_count++;
                        if (win_adj_count >= 5) {
                            game_result_white = (score_white > 0) ? 1.0 : 0.0;
                            break;
                        }
                    } else {
                        win_adj_count = 0;
                    }

                    if (ply >= 80 && std::abs(score_white) <= 10) {
                        draw_adj_count++;
                        if (draw_adj_count >= 8) {
                            game_result_white = 0.5;
                            break;
                        }
                    } else {
                        draw_adj_count = 0;
                    }

                    // Record quiet positions only: not in check, and best move is not a capture, promotion, or check
                    bool in_check_before = pos.is_check();
                    bool best_is_cap_or_promo = (pos.piece_at(best_m.to()) != NO_PIECE ||
                                                 best_m.type() == EN_PASSANT ||
                                                 best_m.type() == PROMOTION);
                    bool candidate_quiet = (!in_check_before && !best_is_cap_or_promo && std::abs(score_white) < 2500);
                    std::string candidate_fen;
                    if (candidate_quiet) {
                        candidate_fen = pos.fen();
                    }

                    pos.make_move(best_m, undo_stack[ply]);
                    bool best_gives_check = pos.is_check();
                    if (candidate_quiet && !best_gives_check) {
                        game_samples.push_back(PendingSample{std::move(candidate_fen), score_white, ply});
                    }
                    ply++;
                }

                // Discard ply-cap games where the final eval clearly contradicts a draw label.
                if (!discarded && ply >= 320 && had_score && game_result_white == 0.5) {
                    if (std::abs(last_score_white) >= 200) {
                        discarded = true;
                    }
                }

                if (!discarded && game_samples.size() >= 4) {
                    break;
                }
            }

            if (!game_samples.empty()) {
                // Sample 8-16 random quiet positions per game instead of taking every ply
                size_t target_samples = 8 + static_cast<size_t>(rng() % 9);
                if (game_samples.size() > target_samples) {
                    std::shuffle(game_samples.begin(), game_samples.end(), rng);
                    game_samples.resize(target_samples);
                    std::sort(game_samples.begin(), game_samples.end(),
                              [](const PendingSample& a, const PendingSample& b) { return a.ply < b.ply; });
                }

                std::ostringstream batch_ss;
                for (const auto& s : game_samples) {
                    batch_ss << "{\"fen\":\"" << s.fen << "\",\"cp\":" << s.cp_white
                             << ",\"wdl\":" << game_result_white << ",\"ply\":" << s.ply
                             << ",\"game\":\"" << run_id << "-" << g_idx << "\"}\n";
                }
                {
                    std::lock_guard<std::mutex> lock(out_mutex);
                    out_file << batch_ss.str();
                }
                total_positions.fetch_add(game_samples.size(), std::memory_order_relaxed);
            }

            int done = games_done.fetch_add(1) + 1;
            if (done % 10 == 0 || done == num_games) {
                std::lock_guard<std::mutex> lock(out_mutex);
                out_file.flush();
                auto now = std::chrono::high_resolution_clock::now();
                double el_s = std::max(0.001, std::chrono::duration<double>(now - t_start).count());
                uint64_t pos_cnt = total_positions.load();
                uint64_t nd_cnt = total_nodes.load();
                std::cout << "[Datagen] Games: " << done << "/" << num_games
                          << " | Positions: " << pos_cnt
                          << " (" << static_cast<int>(pos_cnt / el_s) << " pos/s, ~"
                          << static_cast<long long>((pos_cnt / el_s) * 86400.0) << "/day)"
                          << " | NPS: " << static_cast<uint64_t>(nd_cnt / el_s) << std::endl;
            }
        }
    };

    std::vector<std::thread> workers;
    int actual_threads = std::max(1, std::min(16, num_threads));
    for (int t = 0; t < actual_threads; ++t) {
        workers.emplace_back(worker_fn, t);
    }
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
    out_file.flush();
    std::cout << "=== Datagen Complete: " << total_positions.load() << " positions written to " << out_path << " ===" << std::endl;
    return 0;
}

static std::string extract_json_str(const std::string& line, const std::string& key) {
    std::string pat = "\"" + key + "\":";
    size_t p = line.find(pat);
    if (p == std::string::npos) return "";
    p += pat.size();
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
    if (p >= line.size()) return "";
    if (line[p] == '"') {
        ++p;
        size_t e = line.find('"', p);
        if (e == std::string::npos) return "";
        return line.substr(p, e - p);
    }
    size_t e = p;
    while (e < line.size() && line[e] != ',' && line[e] != '}' && line[e] != ' ') ++e;
    if (e <= p) return "";
    return line.substr(p, e - p);
}

static std::string extract_json_num_str(const std::string& line, const std::string& key, const std::string& def_val) {
    std::string pat = "\"" + key + "\":";
    size_t p = line.find(pat);
    if (p == std::string::npos) return def_val;
    p += pat.size();
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
    size_t e = p;
    while (e < line.size() && line[e] != ',' && line[e] != '}' && line[e] != ' ') ++e;
    if (e <= p) return def_val;
    return line.substr(p, e - p);
}

int run_rescore(const std::string& in_path, const std::string& out_path, int depth, int num_threads) {
    std::ifstream in_file(in_path);
    if (!in_file.is_open()) {
        std::cerr << "Error: Cannot open input JSONL " << in_path << std::endl;
        return 1;
    }

    fs::path p(out_path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }

    // Count already written lines in out_path for crash-safe resume
    uint64_t skip_lines = 0;
    {
        std::ifstream existing(out_path);
        if (existing.is_open()) {
            std::string l;
            while (std::getline(existing, l)) {
                if (!l.empty() && l.find('}') != std::string::npos) ++skip_lines;
            }
        }
    }

    std::ofstream out_file(out_path, skip_lines > 0 ? std::ios::app : std::ios::trunc);
    if (!out_file.is_open()) {
        std::cerr << "Error: Cannot open output JSONL " << out_path << std::endl;
        return 1;
    }

    struct RescoreItem {
        std::string fen;
        std::string wdl_str;
        int ply = 0;
        std::string game_str;
        int new_cp_white = 0;
        bool skipped = false;
    };

    int actual_threads = std::max(1, std::min(16, num_threads));
    std::cout << "=== Mahix Native JSONL Batch Re-Scorer ===" << std::endl;
    std::cout << "Input: " << in_path << " | Output: " << out_path
              << " | Depth: " << depth << " | Threads: " << actual_threads
              << " | Resume skip: " << skip_lines << std::endl;

    auto t_start = std::chrono::high_resolution_clock::now();
    std::atomic<uint64_t> total_nodes{0};
    uint64_t total_processed = skip_lines;
    uint64_t line_idx = 0;
    int auto_game_id = -1;
    int last_ply = 1000000;

    // Persistent worker pool state across batches
    struct WorkerCtx {
        Evaluator ev;
        TranspositionTable tt{16};
        std::unique_ptr<SearchEngine> search;
        std::string last_game;
        WorkerCtx() {
            search = std::make_unique<SearchEngine>(&ev, &tt);
            search->set_num_threads(1);
            search->set_use_nnue(NNUE::is_loaded());
        }
    };
    std::vector<std::unique_ptr<WorkerCtx>> ctxs;
    for (int t = 0; t < actual_threads; ++t) {
        ctxs.push_back(std::make_unique<WorkerCtx>());
    }

    constexpr size_t BATCH_SIZE = 5000;
    std::vector<RescoreItem> batch;
    batch.reserve(BATCH_SIZE);

    auto process_batch = [&]() {
        if (batch.empty()) return;
        std::atomic<size_t> next_i{0};
        auto worker_fn = [&](int tid) {
            WorkerCtx& w = *ctxs[tid];
            Position pos;
            SearchLimits limits;
            limits.max_depth = depth;
            limits.max_nodes = 0;
            limits.time_limit_ms = 0;

            while (true) {
                size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                if (i >= batch.size()) break;
                RescoreItem& item = batch[i];
                if (item.game_str != w.last_game) {
                    w.search->clear_histories();
                    w.last_game = item.game_str;
                }
                if (!pos.set_fen(item.fen)) {
                    // Never silently label an unparseable FEN with startpos eval.
                    item.skipped = true;
                    continue;
                }
                w.search->prepare_search();
                SearchResult res = w.search->search(pos, limits);
                total_nodes.fetch_add(res.nodes, std::memory_order_relaxed);
                int sc = (pos.turn() == WHITE) ? res.score : -res.score;
                // Keep training labels in the same cp band as datagen (drop mate/TB extremes).
                if (std::abs(sc) >= TB_WIN_IN_MAX_PLY) {
                    item.skipped = true;
                    continue;
                }
                item.new_cp_white = sc;
            }
        };

        std::vector<std::thread> threads;
        for (int t = 0; t < actual_threads; ++t) {
            threads.emplace_back(worker_fn, t);
        }
        for (auto& th : threads) {
            if (th.joinable()) th.join();
        }

        std::ostringstream oss;
        for (const auto& item : batch) {
            if (item.skipped) continue;
            oss << "{\"fen\":\"" << item.fen << "\",\"cp\":" << item.new_cp_white
                << ",\"wdl\":" << item.wdl_str << ",\"ply\":" << item.ply
                << ",\"game\":\"" << item.game_str << "\"}\n";
        }
        out_file << oss.str();
        out_file.flush();
        total_processed += batch.size();
        batch.clear();

        auto now = std::chrono::high_resolution_clock::now();
        double el_s = std::max(0.001, std::chrono::duration<double>(now - t_start).count());
        uint64_t done_this_run = total_processed - skip_lines;
        uint64_t nd_cnt = total_nodes.load();
        std::cout << "[Rescore] Positions: " << total_processed
                  << " (" << static_cast<int>(done_this_run / el_s) << " pos/s)"
                  << " | Depth: " << depth
                  << " | NPS: " << static_cast<uint64_t>(nd_cnt / el_s) << std::endl;
    };

    std::string line;
    while (std::getline(in_file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::string fen = extract_json_str(line, "fen");
        if (fen.empty()) continue;

        std::string ply_s = extract_json_num_str(line, "ply", "0");
        int ply = std::atoi(ply_s.c_str());
        std::string game_s = extract_json_str(line, "game");
        if (game_s.empty()) {
            if (ply <= last_ply) ++auto_game_id;
            game_s = "gen2-" + std::to_string(auto_game_id);
        }
        last_ply = ply;

        if (line_idx < skip_lines) {
            ++line_idx;
            continue;
        }
        ++line_idx;

        std::string wdl_s = extract_json_num_str(line, "wdl", "0.5");
        batch.push_back(RescoreItem{std::move(fen), std::move(wdl_s), ply, std::move(game_s), 0});
        if (batch.size() >= BATCH_SIZE) {
            process_batch();
        }
    }
    if (!batch.empty()) {
        process_batch();
    }
    std::cout << "=== Rescore Complete: " << total_processed << " positions written to " << out_path << " ===" << std::endl;
    return 0;
}

static uint64_t splitmix64_hash(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

static std::pair<int, int> parse_file_gen_cpp(const std::string& bname_lower) {
    int r_gen = -1;
    size_t rpos = bname_lower.find("rescored_by_gen");
    std::string stripped = bname_lower;
    if (rpos != std::string::npos) {
        size_t num_start = rpos + 15;
        size_t num_end = num_start;
        while (num_end < bname_lower.size() && std::isdigit(static_cast<unsigned char>(bname_lower[num_end]))) {
            ++num_end;
        }
        if (num_end > num_start) {
            r_gen = std::atoi(bname_lower.substr(num_start, num_end - num_start).c_str());
            stripped = bname_lower.substr(0, rpos) + bname_lower.substr(num_end);
        }
    }
    int p_gen = -1;
    for (size_t i = 0; i + 3 < stripped.size(); ++i) {
        if (stripped[i] == 'g' && stripped[i + 1] == 'e' && stripped[i + 2] == 'n' &&
            std::isdigit(static_cast<unsigned char>(stripped[i + 3]))) {
            size_t j = i + 3;
            while (j < stripped.size() && std::isdigit(static_cast<unsigned char>(stripped[j]))) ++j;
            int g = std::atoi(stripped.substr(i + 3, j - (i + 3)).c_str());
            if (g > p_gen) p_gen = g;
        }
    }
    return {p_gen, r_gen};
}

static float infer_file_generation_weight_cpp(
    const std::string& path,
    const std::vector<std::string>& all_paths,
    float old_gen_weight,
    float prev_gen_weight
) {
    int max_gen = -1;
    for (const auto& p : all_paths) {
        std::string pb = to_lower_ascii(fs::path(p).filename().string());
        if (pb.find("pgn_clash") != std::string::npos || pb.find("rr_gen") != std::string::npos) {
            continue;
        }
        auto [pg, rg] = parse_file_gen_cpp(pb);
        if (pg > max_gen) max_gen = pg;
        if (rg > max_gen) max_gen = rg;
    }

    std::string bname = to_lower_ascii(fs::path(path).filename().string());
    auto [p_gen, r_gen] = parse_file_gen_cpp(bname);
    int eff_gen = (r_gen >= 0) ? r_gen : p_gen;

    if (bname.find("pgn_clash") != std::string::npos || bname.find("rr_gen") != std::string::npos) {
        if (max_gen < 0 || eff_gen < 0 || eff_gen >= max_gen) return 1.50f;
        if (eff_gen == max_gen - 1) return 1.00f;
        return 0.50f;
    }

    if (max_gen < 0) return 1.0f;

    float w_prev = (prev_gen_weight >= 0.0f)
        ? prev_gen_weight
        : (max_gen >= 6 ? 0.65f : (max_gen == 5 ? 0.75f : old_gen_weight));

    bool has_rescored = (r_gen >= 0) || (bname.find("rescored") != std::string::npos);
    if (eff_gen >= 0) {
        if (eff_gen >= max_gen) {
            if (r_gen < 0 && bname.find("rescored") == std::string::npos &&
                (bname.find("diversity") != std::string::npos ||
                 bname.find("solid") != std::string::npos ||
                 bname.find("endgame") != std::string::npos ||
                 bname.find("_main_") != std::string::npos)) {
                return 0.75f;
            }
            return 1.00f;
        }
        if (eff_gen == max_gen - 1) {
            if (max_gen <= 4 && has_rescored && prev_gen_weight < 0.0f) return 1.00f;
            return w_prev;
        }
        return (has_rescored && max_gen <= 4) ? 1.00f : old_gen_weight;
    }

    if (bname.find("rescored") != std::string::npos) {
        return (max_gen <= 4) ? 1.00f : old_gen_weight;
    }
    return old_gen_weight;
}

int run_encode_dataset(
    const std::string& arch_raw,
    const std::string& out_dir,
    int num_threads,
    uint64_t seed,
    double val_frac,
    int max_per_game,
    float prev_gen_weight,
    float old_gen_weight,
    const std::vector<std::string>& input_files
) {
    std::string arch = to_lower_ascii(arch_raw);
    int arch_mode = -1; // 0=mnn7, 1=mnn8, 2=mnn9, 3=mnn10/mnn11/4hm
    int16_t pad_idx = 3072;
    if (arch == "mnn7") { arch_mode = 0; pad_idx = 3072; }
    else if (arch == "mnn8") { arch_mode = 1; pad_idx = 3072; }
    else if (arch == "mnn9") { arch_mode = 2; pad_idx = 6144; }
    else if (arch == "mnn10" || arch == "mnn11" || arch == "4hm") { arch_mode = 3; pad_idx = 3072; }
    else {
        std::cerr << "Error: Unsupported encode arch '" << arch_raw << "' (expected mnn7|mnn8|mnn9|mnn10|mnn11|4hm)" << std::endl;
        return 1;
    }

    std::error_code ec;
    fs::create_directories(out_dir, ec);

    auto open_bin = [&](const std::string& name) {
        return std::ofstream((fs::path(out_dir) / name).string(), std::ios::binary | std::ios::trunc);
    };
    std::ofstream tr_w_f = open_bin("train_w.bin");
    std::ofstream tr_b_f = open_bin("train_b.bin");
    std::ofstream tr_t_f = open_bin("train_t.bin");
    std::ofstream tr_cp_f = open_bin("train_cp.bin");
    std::ofstream tr_wdl_f = open_bin("train_wdl.bin");
    std::ofstream tr_ply_f = open_bin("train_ply.bin");
    std::ofstream tr_sw_f = open_bin("train_sw.bin");

    std::ofstream va_w_f = open_bin("val_w.bin");
    std::ofstream va_b_f = open_bin("val_b.bin");
    std::ofstream va_t_f = open_bin("val_t.bin");
    std::ofstream va_cp_f = open_bin("val_cp.bin");
    std::ofstream va_wdl_f = open_bin("val_wdl.bin");
    std::ofstream va_ply_f = open_bin("val_ply.bin");
    std::ofstream va_sw_f = open_bin("val_sw.bin");

    if (!tr_w_f.is_open() || !va_w_f.is_open()) {
        std::cerr << "Error: Cannot open output binaries in " << out_dir << std::endl;
        return 1;
    }

    struct RawItem {
        std::string line;
        float file_w;
        uint8_t is_val;
    };
    struct EncodedItem {
        int16_t w[32];
        int16_t b[32];
        int8_t turn;
        float cp;
        float wdl;
        int16_t ply;
        float sw;
        uint8_t is_val;
        uint8_t valid;
    };

    auto encode_one_record = [&](const RawItem& in, EncodedItem& out) {
        out.valid = 0;
        const std::string& line = in.line;
        std::string fen = extract_json_str(line, "fen");
        if (fen.empty()) return;

        size_t sp1 = fen.find(' ');
        if (sp1 == std::string::npos || sp1 + 1 >= fen.size()) return;
        char turn_ch = fen[sp1 + 1];
        if (turn_ch != 'w' && turn_ch != 'b') return;

        int w_pt_arr[32], b_pt_arr[32], sq_arr[32];
        int rank = 7, file = 0, wk_sq = 4, bk_sq = 60, c = 0;
        for (size_t p = 0; p < sp1; ++p) {
            char ch = fen[p];
            if (ch == '/') {
                --rank;
                file = 0;
            } else if (ch >= '1' && ch <= '8') {
                file += (ch - '0');
            } else {
                int w_pt = -1, b_pt = -1;
                switch (ch) {
                    case 'P': w_pt = 0; b_pt = 6; break;
                    case 'N': w_pt = 1; b_pt = 7; break;
                    case 'B': w_pt = 2; b_pt = 8; break;
                    case 'R': w_pt = 3; b_pt = 9; break;
                    case 'Q': w_pt = 4; b_pt = 10; break;
                    case 'K': w_pt = 5; b_pt = 11; break;
                    case 'p': w_pt = 6; b_pt = 0; break;
                    case 'n': w_pt = 7; b_pt = 1; break;
                    case 'b': w_pt = 8; b_pt = 2; break;
                    case 'r': w_pt = 9; b_pt = 3; break;
                    case 'q': w_pt = 10; b_pt = 4; break;
                    case 'k': w_pt = 11; b_pt = 5; break;
                    default: return;
                }
                if (rank < 0 || rank > 7 || file < 0 || file > 7) return;
                int sq = (rank << 3) | file;
                ++file;
                if (ch == 'K') wk_sq = sq;
                else if (ch == 'k') bk_sq = sq;
                if (c < 32) {
                    w_pt_arr[c] = w_pt;
                    b_pt_arr[c] = b_pt;
                    sq_arr[c] = sq;
                    ++c;
                }
            }
        }

        int w_orient = 0, b_orient = 56, w_kb = 0, b_kb = 0;
        if (arch_mode == 3) { // mnn10 / mnn11 / 4hm
            w_orient = ((wk_sq & 7) >= 4) ? 7 : 0;
            b_orient = 56 ^ (((bk_sq & 7) >= 4) ? 7 : 0);
            int wk_can = wk_sq ^ w_orient;
            int bk_can = bk_sq ^ b_orient;
            w_kb = ((((wk_can >> 3) >= 2) ? 1 : 0) << 1) | ((wk_can & 7) >> 1);
            b_kb = ((((bk_can >> 3) >= 2) ? 1 : 0) << 1) | ((bk_can & 7) >> 1);
        } else if (arch_mode == 2) { // mnn9
            w_orient = ((wk_sq & 7) >= 4) ? 7 : 0;
            b_orient = 56 ^ (((bk_sq & 7) >= 4) ? 7 : 0);
            int wk_can = wk_sq ^ w_orient;
            int bk_can = bk_sq ^ b_orient;
            int w_kr = wk_can >> 3, w_kf = wk_can & 7;
            int b_kr = bk_can >> 3, b_kf = bk_can & 7;
            w_kb = (w_kr == 0) ? w_kf : ((w_kr == 1) ? (4 + (w_kf >> 1)) : (6 + (w_kf >> 1)));
            b_kb = (b_kr == 0) ? b_kf : ((b_kr == 1) ? (4 + (b_kf >> 1)) : (6 + (b_kf >> 1)));
        } else if (arch_mode == 1) { // mnn8
            w_orient = ((wk_sq & 7) >= 4) ? 7 : 0;
            b_orient = 56 ^ (((bk_sq & 7) >= 4) ? 7 : 0);
            int wk_can = wk_sq ^ w_orient;
            int bk_can = bk_sq ^ b_orient;
            w_kb = (((wk_can >> 5) & 1) << 1) | ((wk_can & 7) >> 1);
            b_kb = (((bk_can >> 5) & 1) << 1) | ((bk_can & 7) >> 1);
        } else { // mnn7
            w_orient = 0;
            b_orient = 56;
            w_kb = (wk_sq & 7) >> 1;
            b_kb = (bk_sq & 7) >> 1;
        }

        int w_base = w_kb * 768;
        int b_base = b_kb * 768;
        for (int i = 0; i < c; ++i) {
            out.w[i] = static_cast<int16_t>(w_base + (w_pt_arr[i] << 6) + (sq_arr[i] ^ w_orient));
            out.b[i] = static_cast<int16_t>(b_base + (b_pt_arr[i] << 6) + (sq_arr[i] ^ b_orient));
        }
        for (int i = c; i < 32; ++i) {
            out.w[i] = pad_idx;
            out.b[i] = pad_idx;
        }

        std::string cp_s = extract_json_num_str(line, "cp", "0");
        std::string wdl_s = extract_json_num_str(line, "wdl", "0.5");
        std::string ply_s = extract_json_num_str(line, "ply", "-1");
        int eff_ply = -1;
        if (!ply_s.empty() && ply_s != "null") {
            eff_ply = std::atoi(ply_s.c_str());
        }
        if (eff_ply < 0) {
            // Fallback to FEN fullmove clock
            std::istringstream fiss(fen.substr(sp1 + 1));
            std::string ft, fcast, fep, fhm, ffm;
            if (fiss >> ft >> fcast >> fep >> fhm >> ffm) {
                int fm = std::max(1, std::atoi(ffm.c_str()));
                eff_ply = 2 * (fm - 1) + (turn_ch == 'b' ? 1 : 0);
            } else {
                eff_ply = -1;
            }
        }

        out.turn = (turn_ch == 'w') ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
        out.cp = std::strtof(cp_s.c_str(), nullptr);
        out.wdl = std::strtof(wdl_s.c_str(), nullptr);
        out.ply = static_cast<int16_t>(eff_ply);
        out.sw = in.file_w;
        out.is_val = in.is_val;
        out.valid = 1;
    };

    const int actual_threads = std::max(1, std::min(64, num_threads));
    const uint64_t val_thresh = (val_frac <= 0.0) ? 0ULL : ((val_frac >= 1.0) ? 10000ULL : static_cast<uint64_t>(std::llround(val_frac * 10000.0)));
    constexpr size_t BATCH_SIZE = 250000;

    std::cout << "=== Mahix Fast C++ Dataset Encoder ===" << std::endl;
    std::cout << "Arch: " << arch << " (pad_idx=" << pad_idx << ") | Threads: " << actual_threads
              << " | Files: " << input_files.size() << " | OutDir: " << out_dir << std::endl;

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<RawItem> batch;
    batch.reserve(BATCH_SIZE);
    std::vector<EncodedItem> encoded;

    uint64_t n_train = 0, n_val = 0, n_games = 0, n_val_games = 0;
    int64_t current_game_id = -1;
    int current_game_pos_cnt = 0;
    uint8_t current_game_is_val = 0;

    std::vector<int16_t> tr_w_buf, tr_b_buf, va_w_buf, va_b_buf;
    std::vector<int8_t> tr_t_buf, va_t_buf;
    std::vector<float> tr_cp_buf, tr_wdl_buf, tr_sw_buf, va_cp_buf, va_wdl_buf, va_sw_buf;
    std::vector<int16_t> tr_ply_buf, va_ply_buf;

    auto flush_batch = [&]() {
        if (batch.empty()) return;
        encoded.resize(batch.size());
        std::atomic<size_t> next_idx{0};
        auto worker = [&]() {
            while (true) {
                size_t start = next_idx.fetch_add(1024, std::memory_order_relaxed);
                if (start >= batch.size()) break;
                size_t end = std::min(batch.size(), start + 1024);
                for (size_t i = start; i < end; ++i) {
                    encode_one_record(batch[i], encoded[i]);
                }
            }
        };
        if (actual_threads == 1 || batch.size() < 4096) {
            worker();
        } else {
            std::vector<std::thread> workers;
            for (int t = 0; t < actual_threads; ++t) workers.emplace_back(worker);
            for (auto& th : workers) if (th.joinable()) th.join();
        }

        tr_w_buf.clear(); tr_b_buf.clear(); tr_t_buf.clear(); tr_cp_buf.clear(); tr_wdl_buf.clear(); tr_ply_buf.clear(); tr_sw_buf.clear();
        va_w_buf.clear(); va_b_buf.clear(); va_t_buf.clear(); va_cp_buf.clear(); va_wdl_buf.clear(); va_ply_buf.clear(); va_sw_buf.clear();

        for (const auto& e : encoded) {
            if (!e.valid) continue;
            if (e.is_val) {
                va_w_buf.insert(va_w_buf.end(), e.w, e.w + 32);
                va_b_buf.insert(va_b_buf.end(), e.b, e.b + 32);
                va_t_buf.push_back(e.turn);
                va_cp_buf.push_back(e.cp);
                va_wdl_buf.push_back(e.wdl);
                va_ply_buf.push_back(e.ply);
                va_sw_buf.push_back(e.sw);
                ++n_val;
            } else {
                tr_w_buf.insert(tr_w_buf.end(), e.w, e.w + 32);
                tr_b_buf.insert(tr_b_buf.end(), e.b, e.b + 32);
                tr_t_buf.push_back(e.turn);
                tr_cp_buf.push_back(e.cp);
                tr_wdl_buf.push_back(e.wdl);
                tr_ply_buf.push_back(e.ply);
                tr_sw_buf.push_back(e.sw);
                ++n_train;
            }
        }
        auto write_vec = [](std::ofstream& ofs, const auto& vec) {
            if (!vec.empty()) {
                ofs.write(reinterpret_cast<const char*>(vec.data()), static_cast<std::streamsize>(vec.size() * sizeof(vec[0])));
            }
        };
        write_vec(tr_w_f, tr_w_buf); write_vec(tr_b_f, tr_b_buf); write_vec(tr_t_f, tr_t_buf);
        write_vec(tr_cp_f, tr_cp_buf); write_vec(tr_wdl_f, tr_wdl_buf); write_vec(tr_ply_f, tr_ply_buf); write_vec(tr_sw_f, tr_sw_buf);
        write_vec(va_w_f, va_w_buf); write_vec(va_b_f, va_b_buf); write_vec(va_t_f, va_t_buf);
        write_vec(va_cp_f, va_cp_buf); write_vec(va_wdl_f, va_wdl_buf); write_vec(va_ply_f, va_ply_buf); write_vec(va_sw_f, va_sw_buf);
        batch.clear();
    };

    for (const auto& fpath : input_files) {
        std::ifstream ifs(fpath);
        if (!ifs.is_open()) {
            std::cerr << "Error: Cannot open input JSONL " << fpath << std::endl;
            return 1;
        }
        float file_w = infer_file_generation_weight_cpp(fpath, input_files, old_gen_weight, prev_gen_weight);
        std::cout << "  [Dataset Weight] " << fs::path(fpath).filename().string() << " -> w = " << file_w << std::endl;

        bool has_last_raw_game = false;
        std::string last_raw_game;
        int last_ply = 1000000000;
        std::string line;

        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line.find("\"fen\"") == std::string::npos || line.find('}') == std::string::npos) continue;

            std::string raw_game = extract_json_str(line, "game");
            std::string ply_s = extract_json_num_str(line, "ply", "-1");
            int ply = (!ply_s.empty() && ply_s != "null") ? std::atoi(ply_s.c_str()) : -1;

            bool new_game = false;
            if (!raw_game.empty()) {
                if (!has_last_raw_game || raw_game != last_raw_game || (ply >= 0 && ply <= last_ply)) {
                    new_game = true;
                    last_raw_game = raw_game;
                    has_last_raw_game = true;
                }
            } else {
                if (current_game_id < 0 || ply <= last_ply) {
                    new_game = true;
                }
            }
            if (ply >= 0) last_ply = ply;

            if (new_game) {
                ++current_game_id;
                ++n_games;
                current_game_pos_cnt = 0;
                uint64_t h = splitmix64_hash(seed ^ static_cast<uint64_t>(current_game_id)) % 10000ULL;
                current_game_is_val = (h < val_thresh) ? 1 : 0;
                if (current_game_is_val) ++n_val_games;
            }

            if (max_per_game > 0 && current_game_pos_cnt >= max_per_game) {
                continue;
            }
            ++current_game_pos_cnt;

            batch.push_back(RawItem{std::move(line), file_w, current_game_is_val});
            if (batch.size() >= BATCH_SIZE) {
                flush_batch();
            }
        }
    }
    flush_batch();

    tr_w_f.close(); tr_b_f.close(); tr_t_f.close(); tr_cp_f.close(); tr_wdl_f.close(); tr_ply_f.close(); tr_sw_f.close();
    va_w_f.close(); va_b_f.close(); va_t_f.close(); va_cp_f.close(); va_wdl_f.close(); va_ply_f.close(); va_sw_f.close();

    {
        std::ofstream mf((fs::path(out_dir) / "meta.json").string(), std::ios::trunc);
        mf << "{\n"
           << "  \"format\": \"MED1\",\n"
           << "  \"arch\": \"" << arch << "\",\n"
           << "  \"pad_idx\": " << pad_idx << ",\n"
           << "  \"n_train\": " << n_train << ",\n"
           << "  \"n_val\": " << n_val << ",\n"
           << "  \"n_games\": " << n_games << ",\n"
           << "  \"n_val_games\": " << n_val_games << ",\n"
           << "  \"seed\": " << seed << ",\n"
           << "  \"val_frac\": " << val_frac << ",\n"
           << "  \"max_per_game\": " << max_per_game << "\n"
           << "}\n";
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed_s = std::max(0.001, std::chrono::duration<double>(t1 - t0).count());
    uint64_t tot = n_train + n_val;
    std::cout << "Encoded " << tot << " positions (" << n_train << " train / " << n_val
              << " val across " << n_games << " games) in " << elapsed_s << "s ("
              << static_cast<uint64_t>(tot / elapsed_s) << " pos/s)" << std::endl;
    return 0;
}

} // namespace

int main(int argc, char* argv[]) {
#ifdef _WIN32
    timeBeginPeriod(1);
#endif
    Bitboards::init();
    Zobrist::init();

    std::string nnue_path = find_default_nnue(argc > 0 ? argv[0] : nullptr);
    // Load NNUE silently, but emit a warning if loading fails (N9)
    std::streambuf* orig_cout = std::cout.rdbuf();
    std::ostringstream null_ss;
    std::cout.rdbuf(null_ss.rdbuf());
    bool nnue_ok = NNUE::load_weights(nnue_path);
    std::cout.rdbuf(orig_cout);
    if (!nnue_ok) {
        std::cout << "info string WARNING: Failed to load NNUE weights from '" << nnue_path
                  << "'; falling back to classical eval" << std::endl;
    }

    int hash_mb = 64;
    int num_threads = 1;
    int move_overhead_ms = 15;
    bool ponder_enabled = false;
    bool own_book = false;
    bool book_best_move = false;
    std::string book_path = "data/master_book.bin";
    std::string syzygy_path = "";

    PolyglotBook polyglot_book;
    Evaluator evaluator;
    SearchTuningParams tune_params;
    auto tt = std::make_unique<TranspositionTable>(hash_mb);
    auto searcher = std::make_unique<SearchEngine>(&evaluator, tt.get());
    searcher->set_num_threads(num_threads);
    searcher->set_use_nnue(NNUE::is_loaded());
    searcher->set_tuning_params(tune_params);

    // CLI direct subcommands: `bench [depth]`, `perft`, `datagen [games] [nodes] [threads] [out_jsonl] [epd_book]`
    if (argc >= 2) {
        std::string cmd = argv[1];
        if (cmd == "bench") {
            int depth = (argc >= 3) ? std::max(1, std::atoi(argv[2])) : 11;
            run_bench(*searcher, *tt, depth);
#ifdef _WIN32
            timeEndPeriod(1);
#endif
            return 0;
        } else if (cmd == "perft" || cmd == "perftsuite") {
            int rc = run_perft_suite();
#ifdef _WIN32
            timeEndPeriod(1);
#endif
            return rc;
        } else if (cmd == "datagen") {
            int num_games = (argc >= 3) ? std::max(1, std::atoi(argv[2])) : 100;
            uint64_t nodes_lim = (argc >= 4) ? std::max<uint64_t>(100, std::strtoull(argv[3], nullptr, 10)) : 5000ULL;
            int dg_threads = (argc >= 5) ? std::max(1, std::atoi(argv[4])) : 3;
            std::string out_file = (argc >= 6) ? argv[5] : "data/selfplay/gen1.jsonl";
            std::string epd_file = (argc >= 7) ? argv[6] : "data/openings/datagen_balanced.epd";
            int rc = run_datagen(num_games, nodes_lim, dg_threads, out_file, epd_file);
#ifdef _WIN32
            timeEndPeriod(1);
#endif
            return rc;
        } else if (cmd == "rescore") {
            if (argc < 4) {
                std::cerr << "Usage: mahix_uci rescore <in_jsonl> <out_jsonl> [depth=7] [threads=2]" << std::endl;
                return 1;
            }
            std::string in_file = argv[2];
            std::string out_file = argv[3];
            int depth = (argc >= 5) ? std::max(1, std::atoi(argv[4])) : 7;
            int rs_threads = (argc >= 6) ? std::max(1, std::atoi(argv[5])) : 2;
            int rc = run_rescore(in_file, out_file, depth, rs_threads);
#ifdef _WIN32
            timeEndPeriod(1);
#endif
            return rc;
        } else if (cmd == "encode") {
            if (argc < 11) {
                std::cerr << "Usage: mahix_uci encode <arch> <out_dir> <threads> <seed> <val_frac> <max_per_game> <prev_gen_weight> <old_gen_weight> <file1.jsonl> [file2.jsonl ...]" << std::endl;
                return 1;
            }
            std::string enc_arch = argv[2];
            std::string enc_out = argv[3];
            int enc_threads = std::max(1, std::atoi(argv[4]));
            uint64_t enc_seed = std::strtoull(argv[5], nullptr, 10);
            double enc_val_frac = std::strtod(argv[6], nullptr);
            int enc_max_per_game = std::atoi(argv[7]);
            float enc_prev_w = std::strtof(argv[8], nullptr);
            float enc_old_w = std::strtof(argv[9], nullptr);
            std::vector<std::string> enc_files;
            for (int a = 10; a < argc; ++a) enc_files.emplace_back(argv[a]);
            int rc = run_encode_dataset(
                enc_arch, enc_out, enc_threads, enc_seed, enc_val_frac,
                enc_max_per_game, enc_prev_w, enc_old_w, enc_files
            );
#ifdef _WIN32
            timeEndPeriod(1);
#endif
            return rc;
        }
    }

    Position pos;
    pos.set_startpos();
    std::thread search_thread;
    std::atomic<bool> searching{false};

    auto stop_search_thread = [&]() {
        searcher->stop();
        if (search_thread.joinable()) {
            search_thread.join();
        }
        searching.store(false, std::memory_order_relaxed);
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF) {
            line.erase(0, 3);
        }
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) continue;

        std::istringstream iss(line);
        std::string token;
        iss >> token;

        if (token == "uci") {
            std::cout << "id name Mahix 2.5 (MN10 Native)\n";
            std::cout << "id author Amirhossein Haddadi\n";
            std::cout << "option name Hash type spin default 64 min 1 max 4096\n";
            std::cout << "option name Threads type spin default 1 min 1 max 16\n";
            std::cout << "option name MoveOverhead type spin default 15 min 0 max 2000\n";
            std::cout << "option name EvalFile type string default " << nnue_path << "\n";
            std::cout << "option name Ponder type check default false\n";
            std::cout << "option name OwnBook type check default false\n";
            std::cout << "option name BookFile type string default " << book_path << "\n";
            std::cout << "option name BookBestMove type check default false\n";
            std::cout << "option name SyzygyPath type string default <empty>\n";
            const SearchTuningParams def_tune;
            std::cout << "option name RFPImproving type spin default " << def_tune.rfp_improving << " min 25 max 150\n";
            std::cout << "option name RFPNonImproving type spin default " << def_tune.rfp_non_improving << " min 35 max 200\n";
            std::cout << "option name RazorMargin type spin default " << def_tune.razor_margin << " min 100 max 500\n";
            std::cout << "option name NMPDivisor type spin default " << def_tune.nmp_divisor << " min 80 max 400\n";
            std::cout << "option name LMPBase type spin default " << def_tune.lmp_base << " min 1 max 8\n";
            std::cout << "option name HistoryPruningMargin type spin default " << def_tune.hist_pruning_margin << " min 1500 max 12000\n";
            std::cout << "option name FutilityBase type spin default " << def_tune.futility_base << " min 20 max 180\n";
            std::cout << "option name FutilitySlope type spin default " << def_tune.futility_slope << " min 25 max 180\n";
            std::cout << "option name FutilityImprovingSlope type spin default " << def_tune.futility_improving_slope << " min 35 max 220\n";
            std::cout << "option name SEEQuietMargin type spin default " << def_tune.see_quiet_margin << " min 20 max 140\n";
            std::cout << "option name SEECaptureMargin type spin default " << def_tune.see_capture_margin << " min 10 max 90\n";
            std::cout << "option name SingularMargin type spin default " << def_tune.singular_margin << " min 1 max 5\n";
            std::cout << "option name LMRDivisor type spin default " << def_tune.lmr_divisor << " min 125 max 350\n";
            std::cout << "option name AspirationDelta type spin default " << def_tune.aspiration_delta << " min 8 max 65\n";
            std::cout << "uciok" << std::endl;
        } else if (token == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (token == "setoption") {
            std::string t, opt_name, opt_val;
            while (iss >> t) {
                if (t == "name") {
                    while (iss >> t && t != "value") {
                        if (!opt_name.empty()) opt_name += " ";
                        opt_name += t;
                    }
                    if (t == "value") {
                        std::getline(iss, opt_val);
                        size_t first = opt_val.find_first_not_of(' ');
                        if (first != std::string::npos) opt_val = opt_val.substr(first);
                        else opt_val.clear();
                    }
                    break;
                }
            }
            std::string lower_name = opt_name;
            std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(), ::tolower);

            if (lower_name == "hash" && !opt_val.empty()) {
                stop_search_thread();
                hash_mb = std::max(1, std::min(4096, std::atoi(opt_val.c_str())));
                tt = std::make_unique<TranspositionTable>(hash_mb);
                searcher = std::make_unique<SearchEngine>(&evaluator, tt.get());
                searcher->set_num_threads(num_threads);
                searcher->set_use_nnue(NNUE::is_loaded());
                searcher->set_tuning_params(tune_params);
            } else if (lower_name == "threads" && !opt_val.empty()) {
                stop_search_thread();
                num_threads = std::max(1, std::min(16, std::atoi(opt_val.c_str())));
                searcher->set_num_threads(num_threads);
            } else if (lower_name == "moveoverhead" && !opt_val.empty()) {
                move_overhead_ms = std::max(0, std::min(2000, std::atoi(opt_val.c_str())));
            } else if (lower_name == "ponder" && !opt_val.empty()) {
                ponder_enabled = (opt_val == "true" || opt_val == "1");
                (void)ponder_enabled;
            } else if (lower_name == "evalfile" && !opt_val.empty()) {
                stop_search_thread();
                nnue_path = opt_val;
                std::streambuf* saved = std::cout.rdbuf();
                std::ostringstream sink;
                std::cout.rdbuf(sink.rdbuf());
                bool ok = NNUE::load_weights(nnue_path);
                std::cout.rdbuf(saved);
                searcher->set_use_nnue(NNUE::is_loaded());
                if (!ok) {
                    std::cout << "info string WARNING: Failed to load NNUE weights from '" << nnue_path
                              << "'; falling back to classical eval" << std::endl;
                }
            } else if (lower_name == "ownbook" && !opt_val.empty()) {
                own_book = (opt_val == "true" || opt_val == "1");
                if (own_book && !polyglot_book.is_loaded()) {
                    if (!polyglot_book.load(book_path)) {
                        std::cout << "info string WARNING: Failed to load Polyglot book from '" << book_path << "'" << std::endl;
                    }
                }
            } else if (lower_name == "bookfile" && !opt_val.empty() && opt_val != "<empty>") {
                book_path = opt_val;
                if (own_book) {
                    if (!polyglot_book.load(book_path)) {
                        std::cout << "info string WARNING: Failed to load Polyglot book from '" << book_path << "'" << std::endl;
                    }
                }
            } else if (lower_name == "bookbestmove" && !opt_val.empty()) {
                book_best_move = (opt_val == "true" || opt_val == "1");
            } else if (lower_name == "syzygypath" && !opt_val.empty() && opt_val != "<empty>") {
                stop_search_thread();
                syzygy_path = opt_val;
                if (tb_init(syzygy_path.c_str()) && TB_LARGEST > 0) {
                    std::cout << "info string Loaded Syzygy tablebases up to " << TB_LARGEST
                              << " pieces (WDL=" << TB_NUM_WDL << ", DTZ=" << TB_NUM_DTZ << ")" << std::endl;
                } else {
                    std::cout << "info string WARNING: No Syzygy tablebases found in '" << syzygy_path << "'" << std::endl;
                }
            } else if (!opt_val.empty()) {
                int v = std::atoi(opt_val.c_str());
                bool tuned = true;
                if (lower_name == "rfpimproving") tune_params.rfp_improving = std::max(25, std::min(150, v));
                else if (lower_name == "rfpnonimproving") tune_params.rfp_non_improving = std::max(35, std::min(200, v));
                else if (lower_name == "razormargin") tune_params.razor_margin = std::max(100, std::min(500, v));
                else if (lower_name == "nmpdivisor") tune_params.nmp_divisor = std::max(80, std::min(400, v));
                else if (lower_name == "lmpbase") tune_params.lmp_base = std::max(1, std::min(8, v));
                else if (lower_name == "historypruningmargin") tune_params.hist_pruning_margin = std::max(1500, std::min(12000, v));
                else if (lower_name == "futilitybase") tune_params.futility_base = std::max(20, std::min(180, v));
                else if (lower_name == "futilityslope") tune_params.futility_slope = std::max(25, std::min(180, v));
                else if (lower_name == "futilityimprovingslope") tune_params.futility_improving_slope = std::max(35, std::min(220, v));
                else if (lower_name == "seequietmargin") tune_params.see_quiet_margin = std::max(20, std::min(140, v));
                else if (lower_name == "seecapturemargin") tune_params.see_capture_margin = std::max(10, std::min(90, v));
                else if (lower_name == "singularmargin") tune_params.singular_margin = std::max(1, std::min(5, v));
                else if (lower_name == "lmrdivisor") tune_params.lmr_divisor = std::max(125, std::min(350, v));
                else if (lower_name == "aspirationdelta") tune_params.aspiration_delta = std::max(8, std::min(65, v));
                else tuned = false;
                if (tuned) {
                    searcher->set_tuning_params(tune_params);
                }
            }
        } else if (token == "ucinewgame") {
            stop_search_thread();
            tt->clear();
            searcher->clear_histories();
            pos.set_startpos();
        } else if (token == "position") {
            stop_search_thread();
            std::string sub;
            iss >> sub;
            std::string fen_str = "startpos";
            std::string moves_str;

            if (sub == "startpos") {
                if (iss >> sub && sub == "moves") {
                    std::getline(iss, moves_str);
                }
            } else if (sub == "fen") {
                fen_str.clear();
                while (iss >> sub && sub != "moves") {
                    if (!fen_str.empty()) fen_str += " ";
                    fen_str += sub;
                }
                if (sub == "moves") {
                    std::getline(iss, moves_str);
                }
            }
            pos.set_position_with_moves(fen_str, moves_str);
        } else if (token == "go") {
            stop_search_thread();

            int max_depth = 64;
            uint64_t max_nodes = 0;
            int movetime = -1;
            int wtime = 0, btime = 0, winc = 0, binc = 0, movestogo = 0;
            bool has_wtime = false, has_btime = false, has_movetime = false;
            bool infinite = false;
            bool ponder = false;
            int perft_depth = -1;

            std::string param;
            while (iss >> param) {
                if (param == "depth") iss >> max_depth;
                else if (param == "nodes") iss >> max_nodes;
                else if (param == "movetime") { iss >> movetime; has_movetime = true; }
                else if (param == "wtime") { iss >> wtime; has_wtime = true; }
                else if (param == "btime") { iss >> btime; has_btime = true; }
                else if (param == "winc") iss >> winc;
                else if (param == "binc") iss >> binc;
                else if (param == "movestogo") iss >> movestogo;
                else if (param == "perft") iss >> perft_depth;
                else if (param == "ponder") { ponder = true; }
                else if (param == "infinite") { infinite = true; max_depth = 64; }
            }

            if (perft_depth > 0) {
                auto pt0 = std::chrono::high_resolution_clock::now();
                Move moves[256];
                int cnt = pos.generate_legal_moves_buf(moves, false);
                uint64_t total = 0;
                UndoInfo undo;
                for (int i = 0; i < cnt; ++i) {
                    pos.make_move(moves[i], undo);
                    uint64_t c_nodes = run_perft(pos, perft_depth - 1);
                    pos.unmake_move(moves[i], undo);
                    total += c_nodes;
                    std::cout << moves[i].uci() << ": " << c_nodes << "\n";
                }
                auto pt1 = std::chrono::high_resolution_clock::now();
                double ms = std::chrono::duration<double, std::milli>(pt1 - pt0).count();
                std::cout << "\nNodes searched: " << total << " (" << ms << " ms)" << std::endl;
                continue;
            }

            auto go_recv_time = std::chrono::high_resolution_clock::now();
            int time_limit_ms = 0;
            int soft_limit_ms = 0;
            if (has_movetime) {
                time_limit_ms = std::max(5, movetime - move_overhead_ms);
            } else {
                bool has_my_clock = (pos.turn() == WHITE) ? has_wtime : has_btime;
                int my_time = (pos.turn() == WHITE) ? wtime : btime;
                int my_inc  = (pos.turn() == WHITE) ? winc  : binc;
                if (has_my_clock) {
                    if (my_time <= 0) {
                        // N4: Fall back to minimal movetime when clock is 0 or negative
                        time_limit_ms = 2;
                        soft_limit_ms = 1;
                    } else {
                        int max_safe_hard = std::max(5, my_time - move_overhead_ms);
                        int usable = std::max(0, my_time - move_overhead_ms);
                        if (usable <= 15) {
                            time_limit_ms = std::min(5, max_safe_hard);
                            soft_limit_ms = 1;
                        } else {
                            int fullmove = std::max(1, static_cast<int>(pos.fullmove_number()));
                            double phase_scale = 1.0;
                            if (movestogo <= 0) {
                                if (fullmove <= 18) {
                                    phase_scale = 0.62 + static_cast<double>(fullmove - 1) * (0.44 / 17.0);
                                } else if (fullmove <= 32) {
                                    phase_scale = 1.06;
                                } else {
                                    phase_scale = std::max(0.84, 1.06 - static_cast<double>(fullmove - 32) * 0.008);
                                }
                            }

                            double mtg = 34.0;
                            int max_soft = usable / 5;
                            int hard_cap = usable / 5;
                            double hard_mult = 2.20;
                            int hard_inc_bonus = (my_inc * 3) / 10;

                            if (movestogo > 0) {
                                mtg = std::min(static_cast<double>(movestogo), 40.0) + 1.5;
                                max_soft = (usable < 1000) ? (usable / 5) : (usable / 4);
                                hard_cap = (usable < 1000) ? (usable / 3) : ((usable * 2) / 5);
                                hard_mult = 2.25;
                            } else if (my_inc == 0) {
                                // Sudden death (+0): conservative horizon & tight low-clock scramble caps for 100+ move endgames
                                if (usable < 1000) {
                                    mtg = 64.0;
                                    max_soft = std::max(2, usable / 18);
                                    hard_cap = std::max(4, usable / 12);
                                    hard_mult = 1.75;
                                } else if (usable < 2500) {
                                    mtg = 56.0;
                                    max_soft = std::max(2, usable / 14);
                                    hard_cap = std::max(4, usable / 10);
                                    hard_mult = 1.85;
                                } else if (usable < 6000) {
                                    mtg = 50.0;
                                    max_soft = usable / 11;
                                    hard_cap = usable / 8;
                                    hard_mult = 1.95;
                                } else if (usable >= 120000) {
                                    mtg = 36.0;
                                    max_soft = usable / 7;
                                    hard_cap = usable / 6;
                                    hard_mult = 2.15;
                                } else {
                                    mtg = 42.0;
                                    max_soft = usable / 7;
                                    hard_cap = usable / 6;
                                    hard_mult = 2.15;
                                }
                                hard_inc_bonus = 0;
                            } else {
                                // Increment (> 0): utilize excess bullet/rapid reserves while keeping low-clock scrambles tight
                                if (usable >= 120000) {
                                    mtg = 22.0;
                                } else if (usable >= 60000) {
                                    mtg = 27.0;
                                } else if (usable >= 15000) {
                                    mtg = (my_inc <= 1000) ? 32.0 : 29.0;
                                } else {
                                    mtg = (my_inc <= 1000) ? 38.0 : 33.0;
                                }
                                if (usable < 1500) {
                                    max_soft = std::max(2, usable / 8);
                                    hard_cap = std::max(4, usable / 5);
                                    hard_inc_bonus = 0;
                                } else if (usable < 5000) {
                                    max_soft = usable / 6;
                                    hard_cap = usable / 4;
                                    hard_inc_bonus = std::min(usable / 12, (my_inc * 3) / 10);
                                } else {
                                    max_soft = usable / 5;
                                    hard_cap = usable / 4;
                                    hard_inc_bonus = (my_inc * 3) / 10;
                                }
                                hard_mult = 2.25;
                            }

                            int base_share = static_cast<int>((static_cast<double>(usable) / mtg) * phase_scale);
                            int inc_share  = (my_inc > 0) ? std::max(0, ((my_inc - move_overhead_ms) * 4) / 5) : 0;
                            int soft_alloc = base_share + inc_share;
                            soft_limit_ms = std::max(2, std::min(soft_alloc, max_soft));

                            int target_hard = static_cast<int>(static_cast<double>(soft_limit_ms) * hard_mult) + hard_inc_bonus;
                            time_limit_ms = std::max(soft_limit_ms, std::min(hard_cap, target_hard));
                            time_limit_ms = std::min(time_limit_ms, max_safe_hard);
                            soft_limit_ms = std::min(soft_limit_ms, time_limit_ms);
                        }
                    }
                }
            }

            SearchLimits limits;
            limits.max_depth = std::max(1, std::min(64, max_depth));
            limits.max_nodes = max_nodes;
            limits.time_limit_ms = time_limit_ms;
            limits.soft_limit_ms = soft_limit_ms;
            limits.ponder = ponder;

            // N3: Clear stop flag on main thread BEFORE spawning the worker thread
            searcher->prepare_search(ponder, limits.time_limit_ms, limits.soft_limit_ms);

            Position search_pos = pos;
            searching.store(true, std::memory_order_relaxed);
            search_thread = std::thread([&, search_pos, limits, infinite, ponder, go_recv_time]() mutable {
                if (!ponder && limits.time_limit_ms > 0) {
                    int spawn_ms = static_cast<int>(std::chrono::duration<double, std::milli>(
                        std::chrono::high_resolution_clock::now() - go_recv_time).count());
                    if (spawn_ms > 0) {
                        limits.time_limit_ms = std::max(2, limits.time_limit_ms - spawn_ms);
                        limits.soft_limit_ms = std::min(limits.soft_limit_ms, limits.time_limit_ms);
                    }
                }
                if (!infinite && !ponder) {
                    // 1. Optional Polyglot Opening Book Probe (N8)
                    if (own_book && polyglot_book.is_loaded() && search_pos.fullmove_number() <= 14) {
                        Move bm = polyglot_book.probe(search_pos, book_best_move);
                        if (!bm.is_null()) {
                            std::cout << "info depth 1 score cp 0 nodes 1 nps 1000 time 0 pv " << bm.uci() << "\n";
                            std::cout << "bestmove " << bm.uci() << std::endl;
                            searching.store(false, std::memory_order_relaxed);
                            return;
                        }
                    }
                    // 2. Optional Syzygy Root DTZ Probe (N8)
                    if (TB_LARGEST > 0 && search_pos.castling_rights() == 0 &&
                        popcount(search_pos.all_pieces()) <= TB_LARGEST) {
                        int tb_sc = 0;
                        Move tb_m = probe_syzygy_root_dtz(search_pos, tb_sc);
                        if (!tb_m.is_null()) {
                            std::cout << "info depth 64 score cp " << tb_sc << " nodes 1 nps 1000 time 0 pv " << tb_m.uci() << "\n";
                            std::cout << "bestmove " << tb_m.uci() << std::endl;
                            searching.store(false, std::memory_order_relaxed);
                            return;
                        }
                    }
                }

                auto info_cb = [&](int d, int sc, uint64_t nodes, uint64_t nps, int t_ms, const std::vector<Move>& pv) {
                    std::ostringstream oss;
                    oss << "info depth " << d << " score ";
                    if (std::abs(sc) >= MATE_IN_MAX_PLY) {
                        int mate_plies = MATE_SCORE - std::abs(sc);
                        int mate_moves = (mate_plies + 1) / 2;
                        oss << "mate " << (sc > 0 ? mate_moves : -mate_moves);
                    } else {
                        oss << "cp " << sc;
                    }
                    oss << " nodes " << nodes << " nps " << nps
                        << " hashfull " << tt->hashfull()
                        << " time " << t_ms << " pv";
                    for (const auto& m : pv) {
                        oss << " " << m.uci();
                    }
                    std::cout << oss.str() << std::endl;
                };

                SearchResult res = searcher->search(search_pos, limits, info_cb);

                // N7: Under `go infinite` or `go ponder`, UCI spec requires waiting until `ponderhit`/`stop`/`quit` before printing `bestmove`
                while ((infinite || searcher->is_pondering()) && !searcher->is_stopped()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }

                Move best = res.best_move;
                if (best.is_null()) {
                    Move legals[256];
                    int cnt = search_pos.generate_legal_moves_buf(legals, false);
                    if (cnt > 0) best = legals[0];
                }
                Move ponder_move;
                if (!best.is_null() && search_pos.is_legal(best)) {
                    Position after_pos = search_pos;
                    UndoInfo p_undo;
                    after_pos.make_move(best, p_undo);
                    if (res.pv.size() >= 2 && after_pos.is_legal(res.pv[1])) {
                        ponder_move = res.pv[1];
                    } else {
                        Move tt_pm;
                        if (tt->get_best_move(after_pos.hash(), tt_pm) && after_pos.is_legal(tt_pm)) {
                            ponder_move = tt_pm;
                        }
                    }
                }
                if (!ponder_move.is_null()) {
                    std::cout << "bestmove " << best.uci() << " ponder " << ponder_move.uci() << std::endl;
                } else {
                    std::cout << "bestmove " << best.uci() << std::endl;
                }
                searching.store(false, std::memory_order_relaxed);
            });
        } else if (token == "bench") {
            stop_search_thread();
            int b_depth = 11;
            if (iss >> b_depth) b_depth = std::max(1, std::min(30, b_depth));
            run_bench(*searcher, *tt, b_depth);
        } else if (token == "perft" || token == "perftsuite") {
            stop_search_thread();
            int p_depth = -1;
            if (iss >> p_depth && p_depth > 0) {
                auto pt0 = std::chrono::high_resolution_clock::now();
                uint64_t nodes = run_perft(pos, p_depth);
                auto pt1 = std::chrono::high_resolution_clock::now();
                double ms = std::chrono::duration<double, std::milli>(pt1 - pt0).count();
                std::cout << "Perft(" << p_depth << ") = " << nodes << " nodes in " << ms << " ms" << std::endl;
            } else {
                run_perft_suite();
            }
        } else if (token == "eval") {
            stop_search_thread();
            int ev = NNUE::is_loaded() ? NNUE::evaluate(pos) : ClassicalEval::evaluate(pos);
            std::cout << "Eval: " << ev << " cp (side to move)" << std::endl;
        } else if (token == "ponderhit") {
            searcher->ponderhit();
        } else if (token == "stop") {
            stop_search_thread();
        } else if (token == "quit") {
            stop_search_thread();
            break;
        }
    }

    stop_search_thread();
    tb_free();
#ifdef _WIN32
    timeEndPeriod(1);
#endif
    return 0;
}
