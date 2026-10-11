#include "../mahix_core/position.h"
#include <iostream>
#include <vector>
#include <cassert>
#include <random>

using namespace mahix;

const std::vector<std::string> TEST_FENS = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqk2r/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 b kq - 3 7",
    "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",
    "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5",
    "8/8/5k2/8/8/2K5/4Q3/6r1 w - - 0 1",
    "8/5pk1/4p1p1/7p/7P/4P1P1/5PK1/8 w - - 0 45",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "8/8/8/8/8/8/k7/4K2R w K - 0 1",
    "8/8/8/8/8/8/k7/R3K3 w Q - 0 1",
    "k7/8/8/8/8/8/8/4K2R b K - 0 1",
    "3k4/8/8/8/4pP2/8/8/4K3 b - f3 0 1" // en passant test
};

bool test_make_unmake_reversibility(const std::string& fen) {
    Position pos(fen);
    uint64_t initial_hash = pos.hash();
    std::string initial_fen = pos.fen();
    uint8_t initial_cr = pos.castling_rights();
    Square initial_ep = pos.ep_square();
    uint8_t initial_hm = pos.halfmove_clock();

    std::vector<Move> moves;
    pos.generate_legal_moves(moves, false);

    UndoInfo undo;
    for (const auto& m : moves) {
        pos.make_move(m, undo);
        pos.unmake_move(m, undo);

        if (pos.hash() != initial_hash ||
            pos.castling_rights() != initial_cr ||
            pos.ep_square() != initial_ep ||
            pos.halfmove_clock() != initial_hm) {
            std::cerr << "Reversibility failed for move " << m.uci() << " on FEN: " << fen << std::endl;
            return false;
        }
    }
    return true;
}

bool test_random_walk_reversibility(const std::string& start_fen, int plies) {
    Position pos(start_fen);
    std::mt19937 rng(42);

    struct Step {
        Move m;
        UndoInfo undo;
        std::string fen_before;
        uint64_t hash_before;
    };
    std::vector<Step> steps;

    for (int p = 0; p < plies; ++p) {
        std::vector<Move> moves;
        pos.generate_legal_moves(moves, false);
        if (moves.empty() || pos.is_draw()) break;

        std::uniform_int_distribution<size_t> dist(0, moves.size() - 1);
        Move selected = moves[dist(rng)];

        Step s;
        s.m = selected;
        s.fen_before = pos.fen();
        s.hash_before = pos.hash();

        pos.make_move(selected, s.undo);
        steps.push_back(s);
    }

    // Now unmake all steps in reverse order
    while (!steps.empty()) {
        const Step& s = steps.back();
        pos.unmake_move(s.m, s.undo);
        if (pos.hash() != s.hash_before) {
            std::cerr << "Random walk hash mismatch on unmake of " << s.m.uci() << std::endl;
            return false;
        }
        steps.pop_back();
    }

    return true;
}

int main() {
    Bitboards::init();
    Zobrist::init();

    std::cout << "========================================" << std::endl;
    std::cout << "MAHIX NATIVE DIFFERENTIAL TESTS" << std::endl;
    std::cout << "========================================" << std::endl;

    bool all_passed = true;

    // 1. Single-ply reversibility
    std::cout << "Testing single-ply make/unmake reversibility across test suite..." << std::endl;
    for (size_t i = 0; i < TEST_FENS.size(); ++i) {
        bool ok = test_make_unmake_reversibility(TEST_FENS[i]);
        if (!ok) all_passed = false;
        std::cout << "  Position " << (i + 1) << ": " << (ok ? "[PASS]" : "[FAIL]") << std::endl;
    }

    // 2. Multi-ply random walk reversibility
    std::cout << "\nTesting 50-ply random walk full unmake reversibility..." << std::endl;
    for (size_t i = 0; i < 5; ++i) {
        bool ok = test_random_walk_reversibility(TEST_FENS[i], 50);
        if (!ok) all_passed = false;
        std::cout << "  Walk " << (i + 1) << " (50 plies): " << (ok ? "[PASS]" : "[FAIL]") << std::endl;
    }

    // 3. Feature encoder shape & values check
    std::cout << "\nTesting 773-feature tensor encoding..." << std::endl;
    Position startpos;
    float feats[773];
    startpos.encode_features(feats);
    // In startpos: 32 pieces present -> exactly 32 piece bits set
    int piece_bits = 0;
    for (int i = 0; i < 768; ++i) {
        if (feats[i] == 1.0f) piece_bits++;
    }
    bool encoder_ok = (piece_bits == 32) &&
                      (feats[768] == 1.0f) && // White to move
                      (feats[769] == 1.0f && feats[770] == 1.0f && feats[771] == 1.0f && feats[772] == 1.0f); // All castling rights
    std::cout << "  Startpos feature tensor: " << (encoder_ok ? "[PASS]" : "[FAIL]")
              << " (Pieces: " << piece_bits << ", Side: " << feats[768] << ")" << std::endl;
    if (!encoder_ok) all_passed = false;

    if (all_passed) {
        std::cout << "\nALL DIFFERENTIAL REVERSIBILITY TESTS PASSED!" << std::endl;
        return 0;
    } else {
        std::cerr << "\nDIFFERENTIAL TESTS FAILED!" << std::endl;
        return 1;
    }
}
