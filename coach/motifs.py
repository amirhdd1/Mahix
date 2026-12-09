# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Deterministic chess tactical and structural motif detector using python-chess."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import chess

PIECE_VALUE: Dict[int, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}

PIECE_LABEL: Dict[int, str] = {
    chess.PAWN: "pawn",
    chess.KNIGHT: "knight",
    chess.BISHOP: "bishop",
    chess.ROOK: "rook",
    chess.QUEEN: "queen",
    chess.KING: "king",
}

CENTER_SQUARES = {chess.D4, chess.D5, chess.E4, chess.E5}


def _color_name(color: chess.Color) -> str:
    return "White" if color == chess.WHITE else "Black"


def material_balance(board: chess.Board, color: chess.Color) -> int:
    """Returns material balance (in pawn units) from `color`'s perspective."""
    score = 0
    for ptype, val in PIECE_VALUE.items():
        if val == 0:
            continue
        ours = len(board.pieces(ptype, color))
        theirs = len(board.pieces(ptype, not color))
        score += val * (ours - theirs)
    return score


def _lowest_attacker_value(board: chess.Board, attacker_color: chess.Color, sq: int) -> Optional[int]:
    attackers = board.attackers(attacker_color, sq)
    if not attackers:
        return None
    best: Optional[int] = None
    for asq in attackers:
        p = board.piece_at(asq)
        if p is None:
            continue
        val = 100 if p.piece_type == chess.KING else PIECE_VALUE[p.piece_type]
        if best is None or val < best:
            best = val
    return best


def _is_square_vulnerable(board: chess.Board, defender_color: chess.Color, sq: int) -> bool:
    """Checks if piece on `sq` is undefended and attacked, or attacked by a strictly cheaper piece."""
    piece = board.piece_at(sq)
    if piece is None or piece.color != defender_color:
        return False
    attacker_color = not defender_color
    attackers = board.attackers(attacker_color, sq)
    if not attackers:
        return False
    defenders = board.attackers(defender_color, sq)
    if not defenders:
        return True
    min_att = _lowest_attacker_value(board, attacker_color, sq)
    if min_att is not None and piece.piece_type != chess.KING and min_att < PIECE_VALUE[piece.piece_type]:
        return True
    return len(attackers) > len(defenders)


def _slider_valuable_targets(board: chess.Board, sq: int, mover_color: chess.Color) -> set[int]:
    piece = board.piece_at(sq)
    if piece is None or piece.piece_type not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
        return set()
    targets: set[int] = set()
    enemy = not mover_color
    for tsq in board.attacks(sq):
        tp = board.piece_at(tsq)
        if tp is not None and tp.color == enemy and tp.piece_type != chess.PAWN:
            targets.add(tsq)
    return targets


def detect_move_motifs(board_before: chess.Board, move: chess.Move) -> Dict[str, Any]:
    """Extracts exact, non-hallucinated tactical and positional facts for a single legal move."""
    if move not in board_before.legal_moves:
        return {"legal": False, "tags": []}

    mover_color = board_before.turn
    enemy_color = not mover_color
    san = board_before.san(move)
    moving_piece = board_before.piece_at(move.from_square)
    moving_type = moving_piece.piece_type if moving_piece else chess.PAWN
    moving_name = PIECE_LABEL.get(moving_type, "piece")

    is_capture = board_before.is_capture(move)
    is_ep = board_before.is_en_passant(move)
    is_castling = board_before.is_castling(move)
    captured_type: Optional[int] = None
    if is_capture:
        if is_ep:
            captured_type = chess.PAWN
        else:
            cap_piece = board_before.piece_at(move.to_square)
            captured_type = cap_piece.piece_type if cap_piece else None

    # Pre-move pin & slider state
    pre_pinned = {
        sq
        for sq, p in board_before.piece_map().items()
        if p.color == enemy_color and p.piece_type != chess.KING and board_before.is_pinned(enemy_color, sq)
    }
    pre_slider_targets: Dict[int, set[int]] = {}
    for sq, p in board_before.piece_map().items():
        if p.color == mover_color and sq != move.from_square and p.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN):
            pre_slider_targets[sq] = _slider_valuable_targets(board_before, sq, mover_color)

    after = board_before.copy(stack=False)
    after.push(move)

    landed_piece = after.piece_at(move.to_square)
    landed_type = landed_piece.piece_type if landed_piece else moving_type
    landed_val = PIECE_VALUE.get(landed_type, 1)

    gives_check = after.is_check()
    is_checkmate = after.is_checkmate()
    is_stalemate = after.is_stalemate()
    is_double_check = len(after.checkers()) >= 2

    # 1. Forks & hanging targets attacked from destination square
    fork_candidates: List[Tuple[int, str, str]] = []
    attacked_undefended: List[str] = []
    for tsq in after.attacks(move.to_square):
        tp = after.piece_at(tsq)
        if tp is None or tp.color != enemy_color:
            continue
        t_name = PIECE_LABEL[tp.piece_type]
        c_label = _color_name(enemy_color)
        sq_name = chess.square_name(tsq)
        t_val = PIECE_VALUE[tp.piece_type]
        is_undef = not after.is_attacked_by(enemy_color, tsq)
        if tp.piece_type != chess.PAWN and (is_undef or (tp.piece_type != chess.KING and t_val > landed_val)):
            attacked_undefended.append(f"{c_label} {t_name} on {sq_name}")
        if tp.piece_type == chess.KING or t_val > landed_val or (is_undef and t_val >= 3):
            fork_candidates.append((10 if tp.piece_type == chess.KING else t_val, f"{c_label} {t_name}", sq_name))

    # Check if moved piece itself is immediately en prise to a cheaper piece or undefended capture
    moved_piece_hanging = False
    if landed_type != chess.KING:
        att = after.attackers(enemy_color, move.to_square)
        if att:
            defs = after.attackers(mover_color, move.to_square)
            min_enemy_att = _lowest_attacker_value(after, enemy_color, move.to_square)
            if not defs or (min_enemy_att is not None and min_enemy_att < landed_val):
                moved_piece_hanging = True

    fork_targets: List[str] = []
    if len(fork_candidates) >= 2 and (not moved_piece_hanging or gives_check):
        fork_candidates.sort(key=lambda x: x[0], reverse=True)
        fork_targets = [f"{name} on {sq}" for _, name, sq in fork_candidates[:3]]

    # 2. Newly created pins against enemy king
    new_pins: List[str] = []
    for sq, p in after.piece_map().items():
        if p.color == enemy_color and p.piece_type != chess.KING and sq not in pre_pinned:
            if after.is_pinned(enemy_color, sq):
                new_pins.append(f"{_color_name(enemy_color)} {PIECE_LABEL[p.piece_type]} on {chess.square_name(sq)}")

    # 3. Discovered attacks from stationary friendly sliders
    discovered_attacks: List[str] = []
    for sq, pre_t in pre_slider_targets.items():
        if after.piece_at(sq) is None:
            continue
        post_t = _slider_valuable_targets(after, sq, mover_color)
        gained = post_t - pre_t
        for tsq in sorted(gained):
            tp = after.piece_at(tsq)
            if tp is not None:
                discovered_attacks.append(f"{_color_name(enemy_color)} {PIECE_LABEL[tp.piece_type]} on {chess.square_name(tsq)}")

    # 3b. Trapped enemy non-pawn pieces with no safe retreat
    trapped_pieces = detect_trapped_pieces(board_before, after, move)

    # 4. Positional cues
    positional_cues: List[str] = []
    if is_castling:
        side_label = "kingside" if chess.square_file(move.to_square) == 6 else "queenside"
        positional_cues.append(f"castles {side_label} to safeguard the king")
    else:
        back_rank = 0 if mover_color == chess.WHITE else 7
        if moving_type in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(move.from_square) == back_rank:
            if chess.square_rank(move.to_square) != back_rank:
                positional_cues.append(f"develops the {moving_name} to {chess.square_name(move.to_square)}")
        if move.to_square in CENTER_SQUARES and moving_type in (chess.PAWN, chess.KNIGHT, chess.BISHOP):
            positional_cues.append(f"claims central square {chess.square_name(move.to_square)}")
        if landed_type == chess.ROOK:
            f_idx = chess.square_file(move.to_square)
            file_mask = chess.BB_FILES[f_idx]
            our_pawns_on_file = bool(after.pieces(chess.PAWN, mover_color) & file_mask)
            their_pawns_on_file = bool(after.pieces(chess.PAWN, enemy_color) & file_mask)
            file_name = chess.FILE_NAMES[f_idx]
            if not our_pawns_on_file and not their_pawns_on_file:
                positional_cues.append(f"activates the rook on open {file_name}-file")
            elif not our_pawns_on_file:
                positional_cues.append(f"places the rook on half-open {file_name}-file")

        # Vacating the final blocker between king and castling rook prepares castling
        king_sq = board_before.king(mover_color)
        if king_sq is not None:
            rank = 0 if mover_color == chess.WHITE else 7
            if king_sq == chess.square(4, rank):
                ks_span = [chess.square(5, rank), chess.square(6, rank)]
                qs_span = [chess.square(1, rank), chess.square(2, rank), chess.square(3, rank)]
                if (
                    board_before.has_kingside_castling_rights(mover_color)
                    and move.from_square in ks_span
                    and all(after.piece_at(s) is None for s in ks_span)
                ):
                    positional_cues.append("prepares kingside castling")
                elif (
                    board_before.has_queenside_castling_rights(mover_color)
                    and move.from_square in qs_span
                    and all(after.piece_at(s) is None for s in qs_span)
                ):
                    positional_cues.append("prepares queenside castling")

    # Assemble crisp, strictly verified human-readable tags
    tags: List[str] = []
    if is_checkmate:
        tags.append("delivers checkmate")
    elif is_double_check:
        tags.append("delivers double check")
    elif gives_check:
        tags.append("gives check")

    if is_capture and captured_type is not None:
        cap_name = PIECE_LABEL[captured_type]
        tags.append(f"captures {cap_name} on {chess.square_name(move.to_square)}")
    if move.promotion is not None:
        tags.append(f"promotes to {PIECE_LABEL[move.promotion]}")
    if fork_targets:
        tags.append(f"forks {' and '.join(fork_targets)}")
    if new_pins:
        tags.append(f"pins {' and '.join(new_pins[:2])} to the king")
    if trapped_pieces:
        tags.append(f"traps {' and '.join(trapped_pieces[:2])} with no safe retreat")
    if discovered_attacks:
        tags.append(f"uncovers a discovered attack on {', '.join(discovered_attacks[:2])}")
    elif attacked_undefended and not fork_targets:
        tags.append(f"targets {', '.join(attacked_undefended[:2])}")
    for cue in positional_cues[:2]:
        tags.append(cue)

    return {
        "legal": True,
        "san": san,
        "uci": move.uci(),
        "piece": moving_name,
        "is_capture": is_capture,
        "captured_piece": PIECE_LABEL.get(captured_type) if captured_type else None,
        "is_promotion": move.promotion is not None,
        "promotion_piece": PIECE_LABEL.get(move.promotion) if move.promotion else None,
        "is_castling": is_castling,
        "gives_check": gives_check,
        "is_double_check": is_double_check,
        "is_checkmate": is_checkmate,
        "is_stalemate": is_stalemate,
        "fork_targets": fork_targets,
        "new_pins": new_pins,
        "trapped_pieces": trapped_pieces,
        "discovered_attacks": discovered_attacks,
        "attacked_targets": attacked_undefended[:3],
        "moved_piece_hanging": moved_piece_hanging,
        "positional_cues": positional_cues,
        "tags": tags,
    }


def detect_trapped_pieces(
    board_before: chess.Board,
    board_after: chess.Board,
    move: chess.Move,
) -> List[str]:
    """Detects enemy non-pawn pieces left threatened with zero safe escape squares after `move`."""
    mover_color = board_before.turn
    enemy_color = not mover_color
    if board_after.is_game_over():
        return []

    # If the attacking moved piece can itself be safely/favorably captured right away, don't claim a trap
    if _is_square_vulnerable(board_after, mover_color, move.to_square):
        return []

    trapped: List[str] = []
    for sq, piece in board_after.piece_map().items():
        if piece.color != enemy_color or piece.piece_type not in (
            chess.KNIGHT,
            chess.BISHOP,
            chess.ROOK,
            chess.QUEEN,
        ):
            continue

        # Pinned pieces are reported as pins, not trapped-with-no-retreat
        if board_after.is_pinned(enemy_color, sq):
            continue

        p_val = PIECE_VALUE[piece.piece_type]
        attacked_by_mover = bool(board_after.is_attacked_by(mover_color, sq))
        if not attacked_by_mover:
            continue

        min_att = _lowest_attacker_value(board_after, mover_color, sq)
        vulnerable_now = _is_square_vulnerable(board_after, enemy_color, sq) or (
            min_att is not None and min_att <= p_val and sq in board_after.attacks(move.to_square)
        )
        if not vulnerable_now:
            continue

        # Must be newly threatened or newly restricted by `move`
        was_vulnerable_before = _is_square_vulnerable(board_before, enemy_color, sq)
        directly_attacked = sq in board_after.attacks(move.to_square)
        if was_vulnerable_before and not directly_attacked:
            continue

        has_safe_escape = False
        for esc in board_after.legal_moves:
            if esc.from_square != sq:
                continue
            if board_after.is_capture(esc):
                cap = board_after.piece_at(esc.to_square)
                if cap is not None and PIECE_VALUE.get(cap.piece_type, 0) >= p_val:
                    has_safe_escape = True
                    break
            test_b = board_after.copy(stack=False)
            test_b.push(esc)
            if not _is_square_vulnerable(test_b, enemy_color, esc.to_square):
                has_safe_escape = True
                break

        if not has_safe_escape:
            trapped.append(f"{_color_name(enemy_color)} {PIECE_LABEL[piece.piece_type]} on {chess.square_name(sq)}")

    return trapped


def detect_hanging_pieces(board: chess.Board, color: chess.Color) -> List[str]:
    """Lists pieces belonging to `color` that are currently undefended and attacked (or under-defended)."""
    out: List[str] = []
    c_label = _color_name(color)
    for sq, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue
        if _is_square_vulnerable(board, color, sq):
            out.append(f"{c_label} {PIECE_LABEL[piece.piece_type]} on {chess.square_name(sq)}")
    return out


def analyze_pv(board: chess.Board, pv_uci: List[str], max_plies: int = 8) -> Dict[str, Any]:
    """Safely walks a PV list, producing SAN moves, leaf material delta, and verified tactical highlights."""
    if not pv_uci:
        return {
            "san_moves": [],
            "uci_moves": [],
            "material_delta": 0,
            "ends_in_checkmate": False,
            "has_promotion": False,
            "first_move_motifs": None,
            "highlights": [],
        }

    pov_color = board.turn
    start_mat = material_balance(board, pov_color)
    b = board.copy(stack=False)
    san_moves: List[str] = []
    uci_moves: List[str] = []
    highlights: List[str] = []
    first_motifs: Optional[Dict[str, Any]] = None
    has_promotion = False

    for idx, uci in enumerate(pv_uci[:max_plies]):
        try:
            mv = chess.Move.from_uci(uci)
        except Exception:
            break
        if mv not in b.legal_moves:
            break
        san = b.san(mv)
        motifs = detect_move_motifs(b, mv)
        if idx == 0:
            first_motifs = motifs
        if mv.promotion is not None:
            has_promotion = True
        if idx > 0 and motifs.get("tags"):
            # Record noteworthy follow-up tactics in PV
            for tag in motifs["tags"]:
                if any(k in tag for k in ("checkmate", "fork", "pins", "traps", "captures", "promotes", "discovered")):
                    highlights.append(f"{san} ({tag})")
                    break
        san_moves.append(san)
        uci_moves.append(uci)
        b.push(mv)
        if b.is_checkmate():
            break

    end_mat = material_balance(b, pov_color)
    mat_delta = end_mat - start_mat

    return {
        "san_moves": san_moves,
        "uci_moves": uci_moves,
        "material_delta": mat_delta,
        "ends_in_checkmate": b.is_checkmate(),
        "has_promotion": has_promotion,
        "first_move_motifs": first_motifs,
        "highlights": highlights[:3],
    }
