#include "../mahix_core/position.h"
#include <iostream>
#include <vector>
#include <algorithm>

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

int main(int argc, char** argv) {
    Bitboards::init();
    Zobrist::init();

    std::string fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    if (argc > 1) fen = argv[1];

    int target_depth = 4;
    if (argc > 2) target_depth = std::atoi(argv[2]);

    Position pos(fen);
    std::vector<Move> root_moves;
    pos.generate_legal_moves(root_moves, false);

    UndoInfo undo;
    uint64_t total = 0;
    for (const auto& m : root_moves) {
        pos.make_move(m, undo);
        uint64_t sub_nodes = (target_depth > 1) ? perft(pos, target_depth - 1) : 1;
        pos.unmake_move(m, undo);
        std::cout << m.uci() << ": " << sub_nodes << "\n";
        total += sub_nodes;
    }
    std::cout << "total: " << total << std::endl;
    return 0;
}
