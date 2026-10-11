#include "../mahix_core/position.h"
#include "../mahix_core/evaluator.h"
#include "../mahix_core/transposition_table.h"
#include "../mahix_core/search.h"
#include <iostream>
#include <vector>
#include <cassert>

using namespace mahix;

// Helper to print pass/fail
void report_test(const char* name, bool passed, const std::string& detail = "") {
    std::cout << "  " << (passed ? "[PASS] " : "[FAIL] ") << name;
    if (!detail.empty()) {
        std::cout << " (" << detail << ")";
    }
    std::cout << std::endl;
}

// -----------------------------------------------------------------------------
// 1. TRANSPOSITION TABLE AUDITS
// -----------------------------------------------------------------------------
bool audit_tt_bounds() {
    TranspositionTable tt(16);
    uint64_t key = 0x123456789ABCDEF0ULL;
    Move m(make_square(4, 1), make_square(4, 3), NORMAL); // e2e4

    // EXACT bound
    tt.store(key, 4, FLAG_EXACT, 150, m);
    int out_score = 0;
    Move out_move;
    bool ok_exact = tt.probe(key, 4, 100, 200, out_score, out_move);
    bool pass_exact = ok_exact && (out_score == 150) && (out_move == m);

    // LOWERBOUND: score >= beta causes cutoff
    tt.store(key, 4, FLAG_LOWERBOUND, 250, m);
    bool ok_lb_cut = tt.probe(key, 4, 100, 200, out_score, out_move); // 250 >= 200 (cutoff)
    bool ok_lb_nocut = !tt.probe(key, 4, 100, 300, out_score, out_move); // 250 < 300 (no cutoff)
    bool pass_lb = ok_lb_cut && ok_lb_nocut;

    // UPPERBOUND: score <= alpha causes cutoff
    tt.store(key, 4, FLAG_UPPERBOUND, 50, m);
    bool ok_ub_cut = tt.probe(key, 4, 100, 200, out_score, out_move); // 50 <= 100 (cutoff)
    bool ok_ub_nocut = !tt.probe(key, 4, 0, 200, out_score, out_move); // 50 > 0 (no cutoff)
    bool pass_ub = ok_ub_cut && ok_ub_nocut;

    // Depth condition: shallower search cannot satisfy deeper probe
    bool ok_depth_reject = !tt.probe(key, 6, 100, 200, out_score, out_move);

    bool all_pass = pass_exact && pass_lb && pass_ub && ok_depth_reject;
    report_test("TT Bounds & Probe Logic", all_pass);
    return all_pass;
}

bool audit_tt_mate_normalization() {
    TranspositionTable tt(16);
    uint64_t key = 0xAABBCCDDEEFF0011ULL;
    Move m(make_square(3, 0), make_square(7, 4), NORMAL); // d1h5

    // Position found to be mate in 2 moves at ply 4: score = MATE_SCORE - 6
    int mate_score_at_ply_4 = MATE_SCORE - 6;
    tt.store(key, 5, FLAG_EXACT, mate_score_at_ply_4, m, /*ply=*/4);

    // Later reached via transposition at ply 2:
    // Distance to mate from current node is 2 moves, so score should be MATE_SCORE - 4
    int probe_score = 0;
    Move probe_move;
    tt.probe(key, 5, -MATE_SCORE, MATE_SCORE, probe_score, probe_move, /*ply=*/2);

    bool correct = (probe_score == MATE_SCORE - 4);
    report_test("TT Mate Score Normalization Audit", correct, 
        correct ? "Mate distance normalized across search plies" : ("Score mismatch: expected " + std::to_string(MATE_SCORE - 4) + ", got " + std::to_string(probe_score)));
    return correct;
}

bool audit_tt_best_move_retention() {
    TranspositionTable tt(16);
    uint64_t key = 0x5566778899AABBCCULL;
    Move m_good(make_square(6, 0), make_square(5, 2), NORMAL); // g1f3
    Move m_null;

    // First store good move at depth 4
    tt.store(key, 4, FLAG_EXACT, 100, m_good);

    // Later, fail-low store at depth 4 with null move
    tt.store(key, 4, FLAG_UPPERBOUND, -50, m_null);

    Move out_move;
    bool found = tt.get_best_move(key, out_move);
    bool retained = found && (out_move == m_good);
    report_test("TT Best Move Retention on Fail-Low", retained, retained ? "Retained" : "Overwritten by null");
    return retained;
}

// -----------------------------------------------------------------------------
// 2. MOVE ORDERING AUDITS
// -----------------------------------------------------------------------------
bool audit_move_ordering_tt_first() {
    Evaluator eval;
    TranspositionTable tt(16);
    SearchEngine engine(&eval, &tt);

    Position pos("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3");
    std::vector<Move> moves;
    pos.generate_legal_moves(moves, false);

    Move tt_move(make_square(5, 0), make_square(1, 4), NORMAL); // f1b5 (Bb5 Ruy Lopez)
    engine.order_moves(pos, moves, tt_move, 0);

    bool first_is_tt = (!moves.empty() && moves[0] == tt_move);
    report_test("Move Ordering: TT Move Priority", first_is_tt, 
        first_is_tt ? "TT move ordered 1st" : "TT move not 1st");
    return first_is_tt;
}

bool audit_move_ordering_mvv_lva() {
    Evaluator eval;
    TranspositionTable tt(16);
    SearchEngine engine(&eval, &tt);

    // Position with diverse captures:
    // White Bishop on c4 can take Black Queen on d5 (BxQ)
    Position pos("r1b1kbnr/ppp2ppp/2n5/3qp3/2BP4/5N2/PPP2PPP/RNBQK2R w KQkq - 0 6");
    std::vector<Move> moves;
    pos.generate_legal_moves(moves, true); // Captures only

    engine.order_moves(pos, moves, Move(), 0);

    Move bxq(make_square(2, 3), make_square(3, 4), NORMAL); // c4d5 (Bishop takes Queen!)

    bool bxq_top = (!moves.empty() && moves[0] == bxq);
    report_test("Move Ordering: MVV-LVA High-Value Victim", bxq_top,
        bxq_top ? "BxQ ordered first" : "BxQ not ordered first");
    return bxq_top;
}

bool audit_move_ordering_promotions() {
    Evaluator eval;
    TranspositionTable tt(16);
    SearchEngine engine(&eval, &tt);

    // Position with quiet promotion: White pawn on e7 can push to e8=Q
    // Also White Knight on c3 can make quiet move Nc3-d5
    Position pos("8/4P3/8/3n4/8/2N2k2/8/4K3 w - - 0 1");
    std::vector<Move> moves;
    pos.generate_legal_moves(moves, false);

    engine.order_moves(pos, moves, Move(), 0);

    Move quiet_promo(make_square(4, 6), make_square(4, 7), PROMOTION, QUEEN); // e7e8q
    bool promo_first = (!moves.empty() && moves[0] == quiet_promo);
    int promo_idx = -1;
    for (size_t i = 0; i < moves.size(); ++i) {
        if (moves[i] == quiet_promo) {
            promo_idx = (int)i;
            break;
        }
    }

    report_test("Move Ordering: Quiet Queen Promotion Priority", promo_first,
        promo_first ? "e8=Q ordered 1st" : ("DEFECT CONFIRMED: e8=Q ordered at index " + std::to_string(promo_idx) + " behind quiet moves"));
    return promo_first;
}

// -----------------------------------------------------------------------------
// 3. QUIESCENCE SEARCH AUDITS
// -----------------------------------------------------------------------------
bool audit_quiescence_stand_pat() {
    Evaluator eval;
    eval.load_model("models/fixed_t1_v2.onnx");
    TranspositionTable tt(16);
    SearchEngine engine(&eval, &tt);

    // Position where White is up a full Queen, no urgent captures
    Position pos("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1");
    int score = engine.quiescence(pos, 0, 500, 0);
    bool cut = (score >= 500);
    report_test("Quiescence: Stand-Pat Beta Cutoff", cut,
        cut ? "Fail-high cutoff verified" : "Failed cutoff");
    return cut;
}

bool audit_quiescence_promotions() {
    Evaluator eval;
    TranspositionTable tt(16);
    SearchEngine engine(&eval, &tt);

    // Position where White pawn on e7 is about to promote e8=Q
    Position pos("8/4P3/8/8/8/5k2/8/4K3 w - - 0 1");
    std::vector<Move> q_moves;
    pos.generate_legal_moves(q_moves, true);

    bool has_promo = false;
    for (const auto& m : q_moves) {
        if (m.type() == PROMOTION && m.promotion() == QUEEN) {
            has_promo = true;
            break;
        }
    }

    report_test("Quiescence: Queen Promotion Generated in Captures-Only Mode", has_promo,
        has_promo ? "e8=Q generated" : "DEFECT: e8=Q omitted in captures_only");
    return has_promo;
}

// -----------------------------------------------------------------------------
// 4. STATIC EXCHANGE EVALUATION (SEE) AUDITS
// -----------------------------------------------------------------------------
bool audit_see_losing_captures() {
    Evaluator eval;
    TranspositionTable tt(16);
    SearchEngine engine(&eval, &tt);

    // 1. Undefended Pawn capture: Q on d2, P on d5 (undefended)
    Position pos_undef("4k3/8/8/3p4/8/8/3Q4/4K3 w - - 0 1");
    Move qxd5_undef(make_square(3, 1), make_square(3, 4), NORMAL); // d2d5
    bool pass_undef = engine.see_ge(pos_undef, qxd5_undef, 0);

    // 2. Defended Pawn capture: Q on d2, P on d5 defended by P on c6
    Position pos_def("4k3/8/2p5/3p4/8/8/3Q4/4K3 w - - 0 1");
    Move qxd5_def(make_square(3, 1), make_square(3, 4), NORMAL); // d2d5
    bool prune_def = !engine.see_ge(pos_def, qxd5_def, 0); // Must be rejected (score -800)

    // 3. Queen takes Rook defended by Rook: Q on d2, R on d5 defended by R on c5
    Position pos_qxr("4k3/8/8/2rr4/8/8/3Q4/4K3 w - - 0 1");
    Move qxd5_rook(make_square(3, 1), make_square(3, 4), NORMAL); // d2d5
    bool prune_qxr = !engine.see_ge(pos_qxr, qxd5_rook, 0); // Must be rejected (score -400)

    bool all_pass = pass_undef && prune_def && prune_qxr;
    report_test("SEE: Losing Capture Detection (QxP, QxR)", all_pass,
        all_pass ? "Losing captures properly pruned" : "Failed to prune losing captures");
    return all_pass;
}

bool audit_see_winning_and_equal_captures() {
    Evaluator eval;
    TranspositionTable tt(16);
    SearchEngine engine(&eval, &tt);

    // 1. Equal Rook trade: R on d2, R on d5 defended by King on e8
    Position pos_rxr("4k3/8/8/3r4/8/8/3R4/4K3 w - - 0 1");
    Move rxr(make_square(3, 1), make_square(3, 4), NORMAL); // d2d5
    bool pass_rxr = engine.see_ge(pos_rxr, rxr, 0); // Equal trade (0 cp), must pass

    // 2. Minor piece trade: B on d2, N on d5 defended by King on e8
    Position pos_bxn("4k3/8/8/3n4/8/8/3B4/4K3 w - - 0 1");
    Move bxn(make_square(3, 1), make_square(3, 4), NORMAL); // d2d5
    bool pass_bxn = engine.see_ge(pos_bxn, bxn, 0); // Minor trade (0 cp), must pass

    // 3. Winning capture: P on d4 takes Q on e5 defended by King on e8
    Position pos_pxq("4k3/8/8/4q3/3P4/8/8/4K3 w - - 0 1");
    Move pxq(make_square(3, 3), make_square(4, 4), NORMAL); // d4e5
    bool pass_pxq = engine.see_ge(pos_pxq, pxq, 0); // +800 cp, must pass

    bool all_pass = pass_rxr && pass_bxn && pass_pxq;
    report_test("SEE: Equal Trades & Winning Captures (RxR, BxN, PxQ)", all_pass,
        all_pass ? "Equal and winning captures preserved" : "Incorrectly pruned equal/winning captures");
    return all_pass;
}

bool audit_see_xray_battery() {
    Evaluator eval;
    TranspositionTable tt(16);
    SearchEngine engine(&eval, &tt);

    // White: R on d1, R on d2. Black: R on d7 defended by Q on d8.
    // White plays Rd2xd7: Black recaptures Qd8xd7, White recaptures Rd1xd7 winning Queen!
    Position pos_battery("3q1k2/3r4/8/8/8/8/3R4/3R2K1 w - - 0 1");
    Move rxd7(make_square(3, 1), make_square(3, 6), NORMAL); // d2d7
    bool pass_battery = engine.see_ge(pos_battery, rxd7, 0);

    report_test("SEE: X-Ray Slider Battery Resolution", pass_battery,
        pass_battery ? "X-ray slider battery correctly evaluated as winning" : "Failed to resolve X-ray battery");
    return pass_battery;
}

// -----------------------------------------------------------------------------
// MAIN ENTRY POINT
// -----------------------------------------------------------------------------
int main() {
    Bitboards::init();
    Zobrist::init();

    std::cout << "========================================================" << std::endl;
    std::cout << "MAHIX NATIVE SEARCH COMPONENTS AUDIT (C++20)" << std::endl;
    std::cout << "========================================================" << std::endl;

    std::cout << "\n[1. Transposition Table Correctness]" << std::endl;
    audit_tt_bounds();
    audit_tt_mate_normalization();
    audit_tt_best_move_retention();

    std::cout << "\n[2. Move Ordering Correctness]" << std::endl;
    audit_move_ordering_tt_first();
    audit_move_ordering_mvv_lva();
    audit_move_ordering_promotions();

    std::cout << "\n[3. Quiescence Search Correctness]" << std::endl;
    audit_quiescence_stand_pat();
    audit_quiescence_promotions();

    std::cout << "\n[4. Static Exchange Evaluation (SEE) Correctness]" << std::endl;
    audit_see_losing_captures();
    audit_see_winning_and_equal_captures();
    audit_see_xray_battery();

    std::cout << "\n========================================================" << std::endl;
    std::cout << "AUDIT COMPLETE." << std::endl;
    std::cout << "========================================================" << std::endl;

    return 0;
}
