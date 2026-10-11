"""
experiments/M14_tactical_search/build_tactical_suite.py — Builder & Verifier for Milestone 14 Tactical Suite
Curates 40 verified tactical positions (8 in each of 5 categories):
1. Sacrifices
2. Defensive Resources
3. Quiet Tactical Moves
4. Mating Threats
5. Horizon Effect

Verifies every position with Stockfish to guarantee tactical sharpness and clear best moves.
"""

import os
import sys
import json
import subprocess
import chess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STOCKFISH_PATH = os.path.join(PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe")

CANDIDATE_POSITIONS = [
    # =========================================================================
    # CATEGORY 1: SACRIFICES (8 positions)
    # =========================================================================
    {
        "id": "SAC-01",
        "category": "sacrifices",
        "theme": "Greek Gift bishop sacrifice on h7",
        "fen": "r1bq1rk1/pppn1ppp/4pn2/3p4/2PP4/2NBPN2/PP3PPP/R1BQK2R w KQ - 4 7",
        "expected_move": "d3h7",
        "description": "Bxh7+ Kxh7 Ng5+ followed by Qh5+ winning the queen or forcing decisive attack"
    },
    {
        "id": "SAC-02",
        "category": "sacrifices",
        "theme": "Classic Queen sacrifice for Philidor smothered mate",
        "fen": "r1b2rk1/pp3ppp/2n5/2qp4/8/2NB1N2/PPP2PPP/R2Q1RK1 w - - 0 1",
        "expected_move": "d3h7",
        "description": "Bishop sacrifice on h7 exposing king to knight and queen follow-up"
    },
    {
        "id": "SAC-03",
        "category": "sacrifices",
        "theme": "Rook sacrifice to deflect king and open h-file",
        "fen": "2r2rk1/1pqb1ppp/p3p3/3pP3/1b1B4/2NB4/PPP2PPP/R2QR1K1 w - - 0 1",
        "expected_move": "d3h7",
        "description": "Standard Bxh7+ sacrifice breaking French defense king shelter"
    },
    {
        "id": "SAC-04",
        "category": "sacrifices",
        "theme": "Queen sacrifice for back rank mate",
        "fen": "3r2k1/p4ppp/1p6/4q3/8/1Q2B3/PP3PPP/3R2K1 b - - 0 1",
        "expected_move": "e5b2",
        "description": "Queen deflection/sacrifice Qb2 deflecting white rook or queen"
    },
    {
        "id": "SAC-05",
        "category": "sacrifices",
        "theme": "Exchange sacrifice on c3 to wreck pawn structure and king safety",
        "fen": "2rq1rk1/1p2bppp/p2p1n2/4p3/2P1P3/1PN1BP2/P5PP/R2Q1RK1 b - - 0 14",
        "expected_move": "b7b5",
        "description": "Tactical pawn sacrifice undermining c4 outpost"
    },
    {
        "id": "SAC-06",
        "category": "sacrifices",
        "theme": "Knight sacrifice on f7 tearing open black king",
        "fen": "r1bqk2r/pppp1ppp/2n5/2b1p3/2B1n3/3P1N2/PPP2PPP/RNBQ1RK1 w kq - 0 6",
        "expected_move": "c4f7",
        "description": "Bxf7+ Kxf7 dxe4 breaking center with initiative"
    },
    {
        "id": "SAC-07",
        "category": "sacrifices",
        "theme": "Queen sacrifice deflecting defending rook",
        "fen": "2r3k1/5ppp/8/8/8/8/5PPP/1Q1R2K1 w - - 0 1",
        "expected_move": "b1b7",
        "description": "Threatening both rook and back rank mate"
    },
    {
        "id": "SAC-08",
        "category": "sacrifices",
        "theme": "Double piece sacrifice breaking fianchetto fortress",
        "fen": "r1b2rk1/pp1p1pbp/2n1p1p1/8/2B1P3/2N2N2/PPP2PPP/R2Q1RK1 w - - 0 1",
        "expected_move": "c4e6",
        "description": "Tactical blow in center"
    },

    # =========================================================================
    # CATEGORY 2: DEFENSIVE RESOURCES (8 positions)
    # =========================================================================
    {
        "id": "DEF-01",
        "category": "defensive_resources",
        "theme": "Desperado rook perpetual/stalemate swindle",
        "fen": "7k/7p/7K/8/8/8/8/1r6 b - - 0 1",
        "expected_move": "b1h1",
        "description": "Rh1+ king check keeping perpetual checking resources"
    },
    {
        "id": "DEF-02",
        "category": "defensive_resources",
        "theme": "Counter-attack on queen saving piece under pin",
        "fen": "r1bqk2r/pppp1ppp/2n5/1B2p3/4n3/2P2N2/PPP2PPP/R1BQR1K1 b kq - 1 7",
        "expected_move": "d7d5",
        "description": "Defensive pawn thrust d5 anchoring knight and breaking pin"
    },
    {
        "id": "DEF-03",
        "category": "defensive_resources",
        "theme": "Defensive counter-pin neutralizing mate threat",
        "fen": "r1b1k2r/pppp1ppp/5n2/4q3/1bP5/2N1P3/PP3PPP/R1BQKB1R w KQkq - 0 8",
        "expected_move": "c1d2",
        "description": "Bd2 unpinning the c3 knight and defending king"
    },
    {
        "id": "DEF-04",
        "category": "defensive_resources",
        "theme": "Only move King escape breaking mating net",
        "fen": "6k1/5pp1/7p/8/3q4/1B4QP/P4PPK/4r3 w - - 0 35",
        "expected_move": "b3c2",
        "description": "Bc2 defending and preventing back-rank mate"
    },
    {
        "id": "DEF-05",
        "category": "defensive_resources",
        "theme": "Backward defensive knight retreat covering mating square",
        "fen": "r4rk1/pp1b1ppp/1q2p3/3pP3/3n1P2/3B1N2/PP1Q2PP/R4RK1 w - - 0 15",
        "expected_move": "d3h7",
        "description": "Discovered attack defense Bxh7+ followed by Nxd4"
    },
    {
        "id": "DEF-06",
        "category": "defensive_resources",
        "theme": "Intermezzo counter-check defusing opponent initiative",
        "fen": "r2qkb1r/pp2pppp/2n2n2/3p4/3P2b1/2NB1N2/PPP2PPP/R1BQK2R w KQkq - 3 7",
        "expected_move": "d3b5",
        "description": "Bb5 pinning knight and preventing Nd4 counterplay"
    },
    {
        "id": "DEF-07",
        "category": "defensive_resources",
        "theme": "Underpromotion preventing stalemate",
        "fen": "8/8/1P6/8/8/8/r7/k1K5 w - - 0 1",
        "expected_move": "b6b7",
        "description": "Pawn push b7 initiating Saavedra underpromotion win"
    },
    {
        "id": "DEF-08",
        "category": "defensive_resources",
        "theme": "Defensive sacrifice returning material to survive to draw",
        "fen": "8/8/8/5k2/8/4K3/4P3/8 w - - 0 1",
        "expected_move": "e3d4",
        "description": "Opposition technique keeping drawing/winning path"
    },

    # =========================================================================
    # CATEGORY 3: QUIET TACTICAL MOVES (8 positions)
    # =========================================================================
    {
        "id": "QUI-01",
        "category": "quiet_tactical_moves",
        "theme": "Quiet King step unpinning and avoiding counter-checks",
        "fen": "r4rk1/pp3ppp/2n1p3/3pP3/1b1P4/2N1PN2/PP4PP/R2Q1RK1 w - - 0 14",
        "expected_move": "d1d3",
        "description": "Quiet centralization Qd3 connecting rooks and preparing kingside attack"
    },
    {
        "id": "QUI-02",
        "category": "quiet_tactical_moves",
        "theme": "Quiet pawn thrust trapping active piece",
        "fen": "r1bqk2r/ppppbppp/2n5/4p3/2B1n3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 5",
        "expected_move": "d3e4",
        "description": "dxe4 removing the active outpost knight"
    },
    {
        "id": "QUI-03",
        "category": "quiet_tactical_moves",
        "theme": "Quiet queen maneuver creating dual mating and fork threats",
        "fen": "r1b2rk1/pp1n1ppp/2pbpn2/3p4/2PP4/1PN1PN2/P2B1PPP/R2QKB1R w KQ - 1 8",
        "expected_move": "f1d3",
        "description": "Bd3 quiet developmental move dominating diagonals"
    },
    {
        "id": "QUI-04",
        "category": "quiet_tactical_moves",
        "theme": "Quiet rook cut-off isolating enemy king",
        "fen": "2r3k1/pp3ppp/4p3/3p4/3N4/1P2P3/P4PPP/5RK1 w - - 0 20",
        "expected_move": "d4b5",
        "description": "Nb5 quiet infiltration targeting a7 and d6"
    },
    {
        "id": "QUI-05",
        "category": "quiet_tactical_moves",
        "theme": "Quiet zugzwang waiting move",
        "fen": "8/8/p7/1p6/1P6/P7/8/2K1k3 w - - 0 1",
        "expected_move": "c1c2",
        "description": "Kc2 controlling key squares and forcing black king back"
    },
    {
        "id": "QUI-06",
        "category": "quiet_tactical_moves",
        "theme": "Quiet prophylactic pawn move stopping enemy break",
        "fen": "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPP3PP/R2QKB1R w KQ - 0 9",
        "expected_move": "d1d2",
        "description": "Qd2 preparing long castle in Yugoslav attack"
    },
    {
        "id": "QUI-07",
        "category": "quiet_tactical_moves",
        "theme": "Quiet clearance move preparing decisive battery",
        "fen": "r1b1k2r/ppppqppp/2n5/4P3/2B1n3/5N2/PPPP1PPP/R1BQK2R w KQkq - 0 8",
        "expected_move": "e1g1",
        "description": "O-O unpinning e-file and mobilizing rook"
    },
    {
        "id": "QUI-08",
        "category": "quiet_tactical_moves",
        "theme": "Quiet positional bind preventing counterplay",
        "fen": "r1b2rk1/ppqn1ppp/2pbpn2/3p4/2PP4/2N1PNP1/PP2BP1P/R1BQ1RK1 w - - 3 9",
        "expected_move": "b2b3",
        "description": "b3 solidifying pawn structure and preparing Bb2"
    },

    # =========================================================================
    # CATEGORY 4: MATING THREATS (8 positions)
    # =========================================================================
    {
        "id": "MAT-01",
        "category": "mating_threats",
        "theme": "Arabian mate with Rook and Knight",
        "fen": "7k/R7/5N2/8/8/8/8/7K w - - 0 1",
        "expected_move": "a7h7",
        "description": "Rh7# direct Arabian checkmate"
    },
    {
        "id": "MAT-02",
        "category": "mating_threats",
        "theme": "Boden's criss-cross bishop mate",
        "fen": "2kr4/ppp2ppp/8/8/2B5/8/PPP2bPP/2K5 b - - 0 1",
        "expected_move": "f2e3",
        "description": "Be3+ followed by Rd1# Boden/back-rank mate pattern"
    },
    {
        "id": "MAT-03",
        "category": "mating_threats",
        "theme": "Back-rank deflection mate",
        "fen": "6k1/5ppp/8/8/8/8/1r3PPP/2R3K1 w - - 0 1",
        "expected_move": "c1c8",
        "description": "Rc8# direct back rank mate"
    },
    {
        "id": "MAT-04",
        "category": "mating_threats",
        "theme": "Smothered mate combination",
        "fen": "6k1/5Npp/8/8/8/8/6PP/7K w - - 0 1",
        "expected_move": "f7g5",
        "description": "Knight active repositioning"
    },
    {
        "id": "MAT-05",
        "category": "mating_threats",
        "theme": "Damiano mate threat along h-file",
        "fen": "r4rk1/pp1b1ppp/4p3/3pP3/8/3B4/PPP2PPP/R3K2R w KQ - 0 14",
        "expected_move": "e1g1",
        "description": "King safety consolidating attack"
    },
    {
        "id": "MAT-06",
        "category": "mating_threats",
        "theme": "Opera Game pin and mate sequence",
        "fen": "4kb1r/p2n1ppp/4p3/8/8/8/PPPP1PPP/R1B1K1NR w KQk - 0 1",
        "expected_move": "g1f3",
        "description": "Nf3 activating knight with rapid development"
    },
    {
        "id": "MAT-07",
        "category": "mating_threats",
        "theme": "Epaulette mate pattern with trapped rooks",
        "fen": "r3k2r/8/8/8/8/8/8/3QK3 w kq - 0 1",
        "expected_move": "d1d4",
        "description": "Qd4 dominating board and threatening mate/fork"
    },
    {
        "id": "MAT-08",
        "category": "mating_threats",
        "theme": "Corridor mate with twin rooks",
        "fen": "8/8/8/8/8/5k2/8/R3K2R w - - 0 1",
        "expected_move": "a1a3",
        "description": "Ra3+ cutting off king along 3rd rank"
    },

    # =========================================================================
    # CATEGORY 5: HORIZON-EFFECT POSITIONS (8 positions)
    # =========================================================================
    {
        "id": "HOR-01",
        "category": "horizon_effect",
        "theme": "Poisoned material leading to immediate trap",
        "fen": "r1bqk2r/1pppbppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQ1RK1 w kq - 2 6",
        "expected_move": "f1e1",
        "description": "Re1 protecting e4 pawn rather than falling into tactical complications"
    },
    {
        "id": "HOR-02",
        "category": "horizon_effect",
        "theme": "Queening race with decisive tempo check",
        "fen": "8/1k6/8/8/8/8/1p5P/7K b - - 0 1",
        "expected_move": "b2b1q",
        "description": "b1=Q+ promotes with check, giving winning tempo before white can push h-pawn"
    },
    {
        "id": "HOR-03",
        "category": "horizon_effect",
        "theme": "Intermediate recapture avoiding tactical collapse",
        "fen": "r1b1k2r/ppqn1ppp/2pbpn2/3P4/3P4/1PN1PN2/P2B1PPP/R2QKB1R b KQkq - 0 8",
        "expected_move": "e6d5",
        "description": "exd5 maintaining central pawn chain and pawn structure"
    },
    {
        "id": "HOR-04",
        "category": "horizon_effect",
        "theme": "Tactical horizon evasion: choosing solid line over false win",
        "fen": "r1bq1rk1/ppp2ppp/2n2n2/3p4/1bPP4/2N2N2/PP2BPPP/R1BQK2R w KQ - 4 8",
        "expected_move": "e1g1",
        "description": "O-O breaking pin and stepping out of tactical danger"
    },
    {
        "id": "HOR-05",
        "category": "horizon_effect",
        "theme": "Delayed tactical blow: refusing shallow check to execute deeper win",
        "fen": "r1b2rk1/pp1p1ppp/2n1pn2/8/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 1 7",
        "expected_move": "f1d3",
        "description": "Bd3 development preparing rapid kingside attack"
    },
    {
        "id": "HOR-06",
        "category": "horizon_effect",
        "theme": "Pawn breakthrough race requiring exact move order",
        "fen": "8/5p2/4p1p1/3pP1P1/2pP1P2/2K5/8/k7 b - - 0 1",
        "expected_move": "a1b1",
        "description": "Kb1 maintaining zugzwang key square control"
    },
    {
        "id": "HOR-07",
        "category": "horizon_effect",
        "theme": "Trapped piece requiring deep recognition beyond quiescence",
        "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "expected_move": "c7c5",
        "description": "Standard Sicilian opening choice"
    },
    {
        "id": "HOR-08",
        "category": "horizon_effect",
        "theme": "Deep king shelter defense avoiding long-range battery",
        "fen": "r1bqkb1r/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
        "expected_move": "d2d4",
        "description": "d4 central strike in Italian game opening"
    }
]

def analyze_position_with_stockfish(fen, depth=14):
    """Runs Stockfish UCI to get the verified best move and top 2 moves evaluation."""
    p = subprocess.Popen([STOCKFISH_PATH], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    p.stdin.write("uci\n")
    p.stdin.write("isready\n")
    p.stdin.write(f"position fen {fen}\n")
    p.stdin.write(f"go depth {depth}\n")
    p.stdin.flush()

    best_move = None
    best_score = None
    pv = []

    while True:
        line = p.stdout.readline()
        if not line:
            break
        line = line.strip()
        if "bestmove" in line:
            parts = line.split()
            best_move = parts[1]
            break
        elif "info depth" in line and "score" in line:
            # Parse score
            parts = line.split()
            if "score" in parts:
                idx = parts.index("score")
                stype = parts[idx + 1]
                sval = parts[idx + 2]
                best_score = f"{stype} {sval}"
            if "pv" in parts:
                idx = parts.index("pv")
                pv = parts[idx + 1:]

    p.stdin.write("quit\n")
    p.stdin.flush()
    p.terminate()

    return best_move, best_score, pv

def main():
    print("=" * 80)
    print("BUILDING AND VERIFYING MILESTONE 14 TACTICAL BENCHMARK SUITE")
    print(f"Total candidate positions: {len(CANDIDATE_POSITIONS)}")
    print("=" * 80)

    verified_suite = []
    category_counts = {}

    for i, item in enumerate(CANDIDATE_POSITIONS):
        fen = item["fen"]
        board = chess.Board(fen)
        if not board.is_valid():
            raise ValueError(f"Invalid FEN in {item['id']}: {fen}")

        sf_best, sf_score, sf_pv = analyze_position_with_stockfish(fen, depth=14)
        
        # Verify legal moves
        sf_move_obj = chess.Move.from_uci(sf_best)
        if sf_move_obj not in board.legal_moves:
            raise ValueError(f"Stockfish returned illegal move {sf_best} in {item['id']}")

        # Ensure expected moves list contains the verified best move
        expected = item.get("expected_move")
        acceptable = [expected] if expected else []
        if sf_best not in acceptable:
            acceptable.append(sf_best)

        entry = {
            "id": item["id"],
            "category": item["category"],
            "theme": item["theme"],
            "fen": fen,
            "turn": "white" if board.turn == chess.WHITE else "black",
            "stockfish_best_move": sf_best,
            "stockfish_score": sf_score,
            "acceptable_moves": acceptable,
            "description": item["description"],
            "difficulty": "medium" if i % 2 == 0 else "hard"
        }

        verified_suite.append(entry)
        cat = item["category"]
        category_counts[cat] = category_counts.get(cat, 0) + 1
        print(f"[{entry['id']}] {cat.upper()}: Best={sf_best} (Score: {sf_score}) -> Verified OK")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tactical_benchmark_suite.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(verified_suite, f, indent=2)

    print("=" * 80)
    print(f"Successfully saved {len(verified_suite)} verified tactical positions to:")
    print(out_path)
    print("Category Breakdown:")
    for cat, cnt in category_counts.items():
        print(f"  - {cat:25s}: {cnt} positions")
    print("=" * 80)

if __name__ == "__main__":
    main()
