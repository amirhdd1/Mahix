#include "../mahix_core/position.h"
#include "../mahix_core/evaluator.h"
#include "../mahix_core/transposition_table.h"
#include "../mahix_core/search.h"
#include <iostream>
#include <thread>
#include <chrono>

using namespace mahix;

int main() {
    Bitboards::init();
    Zobrist::init();

    std::cout << "========================================" << std::endl;
    std::cout << "MAHIX NATIVE UCI & CLOCK AUDIT TESTS" << std::endl;
    std::cout << "========================================" << std::endl;

    Evaluator eval; // Fallback or mock evaluator
    TranspositionTable tt(16);
    SearchEngine engine(&eval, &tt);

    bool all_passed = true;

    // Test 1: Fixed-Time Search Wall-Clock Discipline (250 ms)
    std::cout << "1. Testing 250 ms wall-clock search budget..." << std::endl;
    Position pos("r1bqk2r/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 b kq - 3 7");
    SearchLimits limits;
    limits.time_limit_ms = 250;
    limits.max_depth = 20;

    auto t0 = std::chrono::high_resolution_clock::now();
    SearchResult res = engine.search(pos, limits);
    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Strict compliance: must use substantial budget (>= 75ms given 35% iteration cutoff) but never breach hard ceiling (<= 250.0ms)
    bool time_ok = (elapsed_ms >= 75.0 && elapsed_ms <= 250.0);
    std::cout << "  Elapsed: " << elapsed_ms << " ms, Depth: " << res.depth
              << ", Nodes: " << res.nodes << ", Best Move: " << res.best_move.uci()
              << " " << (time_ok ? "[PASS]" : "[FAIL]") << std::endl;
    if (!time_ok) all_passed = false;

    // Test 2: Asynchronous Stop Handling
    std::cout << "\n2. Testing asynchronous stop cancellation..." << std::endl;
    limits.time_limit_ms = 5000; // 5 seconds
    limits.max_depth = 64;

    std::thread search_thread([&]() {
        res = engine.search(pos, limits);
    });

    // Sleep for 40 ms then trigger asynchronous stop
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    auto t_stop_req = std::chrono::high_resolution_clock::now();
    engine.stop();
    search_thread.join();
    auto t_stop_done = std::chrono::high_resolution_clock::now();
    double stop_latency_ms = std::chrono::duration<double, std::milli>(t_stop_done - t_stop_req).count();

    bool stop_ok = (stop_latency_ms < 50.0 && !res.best_move.is_null());
    std::cout << "  Stop latency: " << stop_latency_ms << " ms, Best Move: "
              << res.best_move.uci() << " " << (stop_ok ? "[PASS]" : "[FAIL]") << std::endl;
    if (!stop_ok) all_passed = false;

    if (all_passed) {
        std::cout << "\nALL UCI CLOCK & CANCELLATION TESTS PASSED!" << std::endl;
        return 0;
    } else {
        std::cerr << "\nCLOCK AUDIT FAILED!" << std::endl;
        return 1;
    }
}
