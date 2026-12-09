# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Win%-based move quality classifier and game accuracy summary."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import chess

from .motifs import PIECE_VALUE, _lowest_attacker_value, material_balance

# Matches play.py's eval bar sigmoid constant (1 / (1 + exp(-0.00368208 * cp)))
WIN_PROB_K = 0.00368208

CLASSIFICATION_META: Dict[str, Dict[str, str]] = {
    "book": {"label": "Book", "glyph": "📖", "color": "#94a3b8"},
    "brilliant": {"label": "Brilliant", "glyph": "!!", "color": "#22d3ee"},
    "great": {"label": "Great", "glyph": "!", "color": "#38bdf8"},
    "best": {"label": "Best", "glyph": "★", "color": "#10b981"},
    "excellent": {"label": "Excellent", "glyph": "✓", "color": "#34d399"},
    "good": {"label": "Good", "glyph": "○", "color": "#86efac"},
    "inaccuracy": {"label": "Inaccuracy", "glyph": "?!", "color": "#facc15"},
    "mistake": {"label": "Mistake", "glyph": "?", "color": "#fb923c"},
    "blunder": {"label": "Blunder", "glyph": "??", "color": "#ef4444"},
}

CLASSIFICATION_ORDER = (
    "brilliant",
    "great",
    "best",
    "excellent",
    "good",
    "book",
    "inaccuracy",
    "mistake",
    "blunder",
)


def cp_to_win_pct(cp_white: int, is_mate: bool = False, mate_moves: int = 0) -> float:
    """Converts White-perspective centipawn or mate score to White win percentage (0..100)."""
    if is_mate:
        if mate_moves > 0 or (mate_moves == 0 and cp_white >= 0):
            return 100.0
        return 0.0
    clamped = max(-4000, min(4000, int(cp_white)))
    return 100.0 / (1.0 + math.exp(-WIN_PROB_K * clamped))


def eval_to_pov_win_pct(
    cp_white: int,
    is_mate: bool,
    mate_moves: int,
    mover_is_white: bool,
) -> float:
    """Returns win percentage (0..100) from the moving side's perspective."""
    w_pct = cp_to_win_pct(cp_white, is_mate=is_mate, mate_moves=mate_moves)
    return w_pct if mover_is_white else (100.0 - w_pct)


def win_loss_to_accuracy(wp_loss: float) -> float:
    """Maps Win% loss to a 0..100 accuracy score."""
    loss = max(0.0, float(wp_loss))
    raw = 103.1668 * math.exp(-0.04354 * loss) - 3.1669
    return round(max(0.0, min(100.0, raw)), 1)


def _is_genuine_sacrifice(board_before: chess.Board, move: chess.Move) -> bool:
    """Checks whether `move` offers material (beyond a simple equal trade) while remaining sound."""
    mover = board_before.turn
    enemy = not mover
    piece = board_before.piece_at(move.from_square)
    if piece is None or piece.piece_type in (chess.PAWN, chess.KING):
        return False

    moved_val = PIECE_VALUE[piece.piece_type]
    captured_val = 0
    if board_before.is_capture(move):
        if board_before.is_en_passant(move):
            captured_val = 1
        else:
            cap = board_before.piece_at(move.to_square)
            captured_val = PIECE_VALUE[cap.piece_type] if cap else 0

    after = board_before.copy(stack=False)
    after.push(move)
    if after.is_checkmate():
        return False

    att_val = _lowest_attacker_value(after, enemy, move.to_square)
    if att_val is None:
        return False
    net_offer = moved_val - captured_val
    if net_offer <= 0:
        return False
    # True sacrifice if moved piece can be captured by a cheaper piece, or it is undefended and worth >= 3
    has_def = bool(after.attackers(mover, move.to_square))
    return att_val < moved_val or (not has_def and net_offer >= 3)


def _pv_to_san(board: chess.Board, pv_uci: Optional[List[str]], max_plies: int = 6) -> List[str]:
    if not pv_uci:
        return []
    b = board.copy(stack=False)
    out: List[str] = []
    for uci in pv_uci[:max_plies]:
        try:
            mv = chess.Move.from_uci(uci)
        except Exception:
            break
        if mv not in b.legal_moves:
            break
        out.append(b.san(mv))
        b.push(mv)
    return out


def classify_move(
    ply: int,
    board_before: chess.Board,
    played_move: chess.Move,
    best_move_uci: Optional[str],
    eval_before: Dict[str, Any],
    eval_after: Dict[str, Any],
    is_book_move: bool = False,
    pv_before: Optional[List[str]] = None,
    pv_after: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Classifies a single played move and returns structured feedback metrics."""
    mover_is_white = board_before.turn == chess.WHITE
    sign = 1 if mover_is_white else -1

    cp_b = int(eval_before.get("cp_white", 0) or 0)
    mate_b = bool(eval_before.get("is_mate", False))
    m_b = int(eval_before.get("mate_moves", 0) or 0)

    cp_a = int(eval_after.get("cp_white", 0) or 0)
    mate_a = bool(eval_after.get("is_mate", False))
    m_a = int(eval_after.get("mate_moves", 0) or 0)

    wp_before = eval_to_pov_win_pct(cp_b, mate_b, m_b, mover_is_white)
    wp_after = eval_to_pov_win_pct(cp_a, mate_a, m_a, mover_is_white)
    wp_loss = max(0.0, wp_before - wp_after)

    # Mover-POV centipawn loss (clamped for mate transitions)
    pov_cp_b = max(-1500, min(1500, sign * cp_b))
    pov_cp_a = max(-1500, min(1500, sign * cp_a))
    cp_loss = max(0, pov_cp_b - pov_cp_a)

    # Check forced-mate blunders explicitly
    had_mate = mate_b and ((m_b > 0) if mover_is_white else (m_b < 0))
    has_mate_after = mate_a and ((m_a > 0) if mover_is_white else (m_a < 0))
    walked_into_mate = mate_a and ((m_a < 0) if mover_is_white else (m_a > 0))
    was_already_mated = mate_b and ((m_b < 0) if mover_is_white else (m_b > 0))

    is_best_move = bool(best_move_uci and played_move.uci() == best_move_uci)

    if is_book_move and ply <= 20 and wp_loss <= 3.0:
        category = "book"
    elif (had_mate and not has_mate_after and pov_cp_a < 350) or (
        walked_into_mate and not was_already_mated and wp_before >= 8.0
    ):
        category = "blunder"
        wp_loss = max(wp_loss, 25.0)
    elif is_best_move or wp_loss <= 0.5:
        if wp_after >= 55.0 and wp_before <= 85.0 and _is_genuine_sacrifice(board_before, played_move):
            category = "brilliant"
        elif (
            is_best_move
            and 22.0 <= wp_before <= 65.0
            and wp_after >= 48.0
            and (board_before.is_check() or played_move.promotion is not None or board_before.is_capture(played_move))
            and material_balance(board_before, board_before.turn) <= 2
        ):
            category = "great"
        else:
            category = "best"
    elif wp_loss <= 2.0:
        category = "excellent"
    elif wp_loss <= 5.0:
        category = "good"
    elif wp_loss <= 10.0:
        category = "inaccuracy"
    elif wp_loss <= 20.0:
        category = "mistake"
    else:
        category = "blunder"

    meta = CLASSIFICATION_META[category]
    san = board_before.san(played_move)
    best_san = None
    if best_move_uci:
        try:
            bmv = chess.Move.from_uci(best_move_uci)
            if bmv in board_before.legal_moves:
                best_san = board_before.san(bmv)
        except Exception:
            best_san = None

    after_board = board_before.copy(stack=False)
    after_board.push(played_move)

    return {
        "ply": int(ply),
        "move_number": (int(ply) // 2) + 1,
        "color": "white" if mover_is_white else "black",
        "san": san,
        "uci": played_move.uci(),
        "to_sq": chess.square_name(played_move.to_square),
        "from_sq": chess.square_name(played_move.from_square),
        "fen_before": board_before.fen(),
        "classification": category,
        "label": meta["label"],
        "glyph": meta["glyph"],
        "color_hex": meta["color"],
        "cp_before": cp_b,
        "cp_after": cp_a,
        "is_mate_before": mate_b,
        "mate_before": m_b,
        "is_mate_after": mate_a,
        "mate_after": m_a,
        "wp_before": round(wp_before, 2),
        "wp_after": round(wp_after, 2),
        "wp_loss": round(wp_loss, 2),
        "cp_loss": int(cp_loss),
        "accuracy": win_loss_to_accuracy(wp_loss),
        "best_move_uci": best_move_uci,
        "best_move_san": best_san,
        "pv_before_san": _pv_to_san(board_before, pv_before),
        "pv_after_san": _pv_to_san(after_board, pv_after),
        "is_best": is_best_move,
    }


def _side_stats(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    counts = {k: 0 for k in CLASSIFICATION_ORDER}
    if not items:
        return {"accuracy": None, "acpl": None, "moves": 0, "counts": counts}
    for it in items:
        cls = it.get("classification", "good")
        if cls in counts:
            counts[cls] += 1
    avg_acc = round(sum(float(it.get("accuracy", 100.0)) for it in items) / len(items), 1)
    avg_cpl = round(sum(min(1000, int(it.get("cp_loss", 0))) for it in items) / len(items), 1)
    return {
        "accuracy": avg_acc,
        "acpl": avg_cpl,
        "moves": len(items),
        "counts": counts,
    }


def compute_game_summary(
    move_reviews: List[Dict[str, Any]],
    eval_curve: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregates per-side accuracy, ACPL, category counts, and top critical moments."""
    white_items = [m for m in move_reviews if m.get("color") == "white"]
    black_items = [m for m in move_reviews if m.get("color") == "black"]

    # Identify top turning points / critical mistakes
    candidates = [
        m
        for m in move_reviews
        if m.get("wp_loss", 0.0) >= 5.0
        or m.get("classification") in ("inaccuracy", "mistake", "blunder", "brilliant")
    ]
    candidates.sort(key=lambda m: (float(m.get("wp_loss", 0.0)), int(m.get("cp_loss", 0))), reverse=True)
    critical = [
        {
            "ply": m["ply"],
            "move_number": m["move_number"],
            "color": m["color"],
            "san": m["san"],
            "classification": m["classification"],
            "label": m["label"],
            "glyph": m["glyph"],
            "color_hex": m["color_hex"],
            "wp_loss": m["wp_loss"],
            "cp_loss": m["cp_loss"],
            "best_move_san": m.get("best_move_san"),
            "cp_before": m["cp_before"],
            "cp_after": m["cp_after"],
        }
        for m in candidates[:5]
    ]

    return {
        "white": _side_stats(white_items),
        "black": _side_stats(black_items),
        "total_plies": len(move_reviews),
        "critical_moments": critical,
        "eval_curve": eval_curve,
    }
