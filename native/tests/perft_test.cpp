#include "../mahix_core/position.h"
#include <iostream>
#include <chrono>
#include <vector>
#include <iomanip>

using namespace mahix;

uint64_t perft(Position& pos, int depth) {
    if (depth <= 0) return 1ULL;

    std::vector<Move> moves;
    pos.generate_legal_moves(moves, false);

    if (depth == 1) return moves.size();

    uint64_t nodes = 0;
    UndoInfo undo;
    for (const auto& m : moves) {
        pos.make_move(m, undo);
        nodes += perft(pos, depth - 1);
        pos.unmake_move(m, undo);
    }
    return nodes;
}

int main() {
    Bitboards::init();
    Zobrist::init();

    std::cout << "========================================" << std::endl;
    std::cout << "MAHIX NATIVE C++ PERFT VERIFICATION" << std::endl;
    std::cout << "========================================" << std::endl;

    Position pos;
    pos.set_startpos();

    const uint64_t expected[] = {
        1,
        20,
        400,
        8902,
        197281,
        4865609
    };

    bool all_passed = true;
    for (int d = 1; d <= 5; ++d) {
        auto t0 = std::chrono::high_resolution_clock::now();
        uint64_t nodes = perft(pos, d);
        auto t1 = std::chrono::high_resolution_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double nps = (nodes / (elapsed_ms / 1000.0));

        bool ok = (nodes == expected[d]);
        if (!ok) all_passed = false;

        std::cout << "Depth " << d << ": " << std::setw(9) << nodes
                  << " (Expected: " << std::setw(9) << expected[d] << ") "
                  << (ok ? "[PASS]" : "[FAIL]")
                  << "  " << std::fixed << std::setprecision(1) << elapsed_ms << " ms"
                  << "  (" << static_cast<uint64_t>(nps) << " NPS)" << std::endl;
    }

    // Also test KiwiPete position (notorious perft benchmark with heavy tactical / pin / promotion cases)
    std::cout << "\nTesting KiwiPete position..." << std::endl;
    Position kiwi("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    // KiwiPete expected: depth 1: 48, depth 2: 2039, depth 3: 97862, depth 4: 4085603
    const uint64_t kiwi_expected[] = {1, 48, 2039, 97862, 4085603};
    for (int d = 1; d <= 4; ++d) {
        auto t0 = std::chrono::high_resolution_clock::now();
        uint64_t nodes = perft(kiwi, d);
        auto t1 = std::chrono::high_resolution_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        bool ok = (nodes == kiwi_expected[d]);
        if (!ok) all_passed = false;

        std::cout << "KiwiPete Depth " << d << ": " << std::setw(8) << nodes
                  << " (Expected: " << std::setw(8) << kiwi_expected[d] << ") "
                  << (ok ? "[PASS]" : "[FAIL]")
                  << "  " << std::fixed << std::setprecision(1) << elapsed_ms << " ms" << std::endl;
    }

    if (all_passed) {
        std::cout << "\nALL PERFT VERIFICATION TESTS PASSED SUCCESSFULLY!" << std::endl;
        return 0;
    } else {
        std::cerr << "\nPERFT VERIFICATION FAILED!" << std::endl;
        return 1;
    }
}
