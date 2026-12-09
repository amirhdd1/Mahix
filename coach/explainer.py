# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Grounded Coach explainer: narrative prompt synthesis, SAN verification, and paragraph fallback."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterator, List, Optional, Set

import chess

from .llm_client import LocalLLMClient

SYSTEM_PROMPT = """You are Mahix 2.0's Chess Coach.
Write clear, instructive, encouraging chess explanations as a single flowing narrative paragraph (no bullet points, no numbered lists, and no headings).
STRICT GROUNDING & STYLE RULES:
1. Focus on chess ideas and causality: explain WHY the move works or fails, what threat it creates or stops, how pieces coordinate, and what the opponent's counterplay or refutation is.
2. When `opening_knowledge` is present in the brief, explain the opening by name, the core strategic plans for both sides, typical pawn breaks or piece placements, and how the move fits general opening principles (center control, rapid development, king safety), mentioning main book alternatives if relevant.
3. If `if_sacrifice_accepted` is present in the brief, explain why the seemingly hanging or offered piece cannot safely be taken—name the tempting capture, the punishment move, and how it traps the piece, forces checkmate, or restores material.
4. Base EVERY tactical, positional, assessment, and neural-network claim strictly on the JSON Chess Brief provided. NEVER invent moves, squares, pins, forks, or piece locations that are not in the brief.
5. Always refer to moves in Standard Algebraic Notation (e.g., g6, Nf3, Qxf7#), never coordinate strings like g7g6.
6. Do NOT recite raw engine numbers—never output centipawns, "cp", win percentages, search depths, ACPL, or numeric NNUE deltas. Express advantages and piece activity in natural chess terms."""

# Matches SAN move tokens while avoiding English words like "Be", "Re", "a", "b".
_SAN_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(O-O-O|O-O|[KQRBN][a-h]?[1-8]?x?[a-h][1-9](?:=[QRBN])?[+#]?|[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?|[a-h][1-8](?:=[QRBN])?[+#]?)"
    r"(?![A-Za-z0-9_])"
)

_BARE_SQUARE_RE = re.compile(r"^[a-h][1-8]$")
_SQUARE_PREPOSITIONS = (
    "on ",
    "at ",
    "to ",
    "from ",
    "square ",
    "squares ",
    "the ",
    "of ",
    "via ",
    "toward ",
    "towards ",
)
_TRAILING_PARENS_NUM_RE = re.compile(r"\s*\([^)]*[+-]?\d+[^)]*\)")


def _strip_san_suffix(san: str) -> str:
    return san.rstrip("+#!?")


def _collect_allowed_sans(board: chess.Board, pv_uci_lists: List[List[str]]) -> Set[str]:
    allowed: Set[str] = set()
    for mv in board.legal_moves:
        san = board.san(mv)
        allowed.add(san)
        allowed.add(_strip_san_suffix(san))

    for pv_uci in pv_uci_lists:
        b = board.copy(stack=False)
        for uci in pv_uci:
            try:
                mv = chess.Move.from_uci(uci)
            except Exception:
                break
            if mv not in b.legal_moves:
                break
            san = b.san(mv)
            allowed.add(san)
            allowed.add(_strip_san_suffix(san))
            b.push(mv)
            if len(allowed) < 512:
                for next_mv in b.legal_moves:
                    ns = b.san(next_mv)
                    allowed.add(ns)
                    allowed.add(_strip_san_suffix(ns))
    return allowed


def _extract_opening_allowed_sans(opening_ctx: Optional[Dict[str, Any]]) -> List[str]:
    if not opening_ctx:
        return []
    tokens: List[str] = []
    for alt in opening_ctx.get("book_alternatives") or []:
        if alt:
            tokens.append(str(alt))
    if opening_ctx.get("book_top_move"):
        tokens.append(str(opening_ctx["book_top_move"]))
    for field in ("white_plan", "black_plan"):
        txt = opening_ctx.get(field) or ""
        for m in _SAN_CANDIDATE_RE.finditer(txt):
            tokens.append(m.group(1))
    for theme in opening_ctx.get("themes") or []:
        for m in _SAN_CANDIDATE_RE.finditer(str(theme)):
            tokens.append(m.group(1))
    return tokens


def verify_san_mentions(
    text: str,
    board: chess.Board,
    pv_uci_lists: List[List[str]],
    extra_allowed_sans: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Checks that SAN moves mentioned by the LLM are legal in the root or verified PV continuations."""
    allowed = _collect_allowed_sans(board, pv_uci_lists)
    for san in extra_allowed_sans or []:
        if san:
            allowed.add(san)
            allowed.add(_strip_san_suffix(san))
    cited: List[str] = []
    unverified: List[str] = []
    seen: Set[str] = set()
    src = text or ""

    for match in _SAN_CANDIDATE_RE.finditer(src):
        token = match.group(1)
        start = match.start(1)
        # Ignore bare square names preceded by spatial prepositions (e.g., "queen on d8", "threat on f7")
        if _BARE_SQUARE_RE.match(token):
            prefix = src[max(0, start - 16):start].lower()
            if any(prefix.endswith(prep) for prep in _SQUARE_PREPOSITIONS):
                continue
        if token in seen:
            continue
        seen.add(token)
        cited.append(token)
        if token not in allowed and _strip_san_suffix(token) not in allowed:
            unverified.append(token)

    return {
        "verified": len(unverified) == 0,
        "cited_moves": cited,
        "unverified_moves": unverified,
    }


def _eval_to_prose(
    cp_white: int,
    is_mate: bool = False,
    mate_moves: int = 0,
    pov_side: Optional[str] = None,
) -> str:
    """Converts White-POV centipawn/mate evaluation into natural chess prose."""
    if is_mate:
        winner = "White" if (mate_moves > 0 or (mate_moves == 0 and cp_white >= 0)) else "Black"
        return f"a forced checkmate for {winner}"

    abs_cp = abs(int(cp_white))
    if abs_cp < 35:
        return "a roughly balanced position"

    ahead = "White" if cp_white > 0 else "Black"
    if abs_cp < 100:
        phrase = f"a slight edge for {ahead}"
    elif abs_cp < 220:
        phrase = f"a clear advantage for {ahead}"
    elif abs_cp < 500:
        phrase = f"a strong, likely winning advantage for {ahead}"
    else:
        phrase = f"a decisive, winning advantage for {ahead}"

    if pov_side and pov_side.lower() in ("white", "black"):
        if ahead.lower() == pov_side.lower():
            return phrase
        return phrase
    return phrase


def _eval_text_to_prose(eval_text: str) -> str:
    txt = (eval_text or "").strip()
    if not txt:
        return "an unclear balance"
    if "M" in txt or "#" in txt:
        winner = "Black" if txt.startswith("-") else "White"
        return f"a forced checkmate for {winner}"
    try:
        pawns = float(txt)
        return _eval_to_prose(int(round(pawns * 100)))
    except Exception:
        return "an unclear balance"


def _clean_structural_note(note: str) -> str:
    return _TRAILING_PARENS_NUM_RE.sub("", (note or "").strip()).strip()


def _material_outcome_phrase(delta_pawns: int, beneficiary: str = "the side to move") -> Optional[str]:
    if delta_pawns >= 7:
        return f"wins a queen for {beneficiary}"
    if delta_pawns >= 4:
        return f"wins a rook or major material for {beneficiary}"
    if delta_pawns == 3:
        return f"wins a minor piece for {beneficiary}"
    if delta_pawns == 2:
        return f"wins the exchange or two pawns for {beneficiary}"
    if delta_pawns == 1:
        return f"wins a pawn for {beneficiary}"
    return None


def _describe_nnue_qualitatively(nnue: Optional[Dict[str, Any]]) -> Optional[str]:
    if not nnue:
        return None
    drivers = nnue.get("top_piece_drivers") or []
    parts: List[str] = []
    if drivers:
        top = drivers[0]
        color = str(top.get("color", "")).capitalize()
        piece = str(top.get("piece", "piece"))
        sq = str(top.get("square", ""))
        delta = float(top.get("delta_cp", 0.0) or 0.0)
        if delta >= 15.0:
            parts.append(
                f"Mahix's neural evaluation sees the {color} {piece} on {sq} as a central driver whose influence grows after this move"
            )
        elif delta <= -15.0:
            parts.append(
                f"Mahix's neural evaluation notes that the {color} {piece} on {sq} loses influence here"
            )
        else:
            parts.append(
                f"Mahix's neural evaluation highlights the {color} {piece} on {sq} as a key piece in the position"
            )

    psqt_d = abs(float(nnue.get("psqt_delta_cp", 0.0) or 0.0))
    dense2_d = abs(float(nnue.get("dense2_delta_cp", 0.0) or 0.0))
    deep_d = abs(float(nnue.get("deep_h2_delta_cp", 0.0) or 0.0))
    coord_d = deep_d + dense2_d
    is_pairwise = bool(nnue.get("is_pairwise"))
    if coord_d >= 20.0 and coord_d > psqt_d * 1.25:
        if is_pairwise:
            parts.append("driven mainly by deeper pairwise piece interactions and tactical coordination rather than static piece placement")
        else:
            parts.append("driven mainly by deeper piece coordination and tactical interaction rather than static piece placement")
    elif psqt_d >= 20.0 and psqt_d > coord_d * 1.25:
        parts.append("driven mainly by improved piece placement")
    return ", ".join(parts) + "." if parts else None


def _build_opening_brief(evidence: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    oc = evidence.get("opening_context")
    if not oc:
        return None
    brief: Dict[str, Any] = {}
    if oc.get("eco"):
        brief["eco"] = oc["eco"]
    if oc.get("name"):
        brief["name"] = oc["name"]
    if oc.get("white_plan"):
        brief["white_plan"] = oc["white_plan"]
    if oc.get("black_plan"):
        brief["black_plan"] = oc["black_plan"]
    if oc.get("themes"):
        brief["themes"] = list(oc["themes"])
    if oc.get("move_opening_purpose"):
        brief["move_opening_purpose"] = oc["move_opening_purpose"]
    if oc.get("in_book"):
        brief["in_book"] = True
        if oc.get("book_top_move"):
            brief["book_top_move"] = oc["book_top_move"]
        if oc.get("book_alternatives"):
            brief["book_alternatives"] = list(oc["book_alternatives"])
    if "move_in_book" in oc:
        brief["move_in_book"] = bool(oc["move_in_book"])
    return brief or None


def _build_position_brief(evidence: Dict[str, Any]) -> Dict[str, Any]:
    ev = evidence.get("eval") or {}
    best = evidence.get("best_move") or {}
    pv = evidence.get("pv") or {}
    threat = evidence.get("opponent_threat")
    side = evidence.get("side_to_move", "White")

    pv_outcome = None
    if pv.get("ends_in_checkmate"):
        pv_outcome = "forces checkmate"
    else:
        pv_outcome = _material_outcome_phrase(int(pv.get("material_delta_pawns", 0) or 0), side)

    brief: Dict[str, Any] = {
        "side_to_move": side,
        "game_phase": evidence.get("phase", "middlegame"),
        "position_assessment": _eval_to_prose(
            int(ev.get("cp_white", 0) or 0),
            bool(ev.get("is_mate", False)),
            int(ev.get("mate_moves", 0) or 0),
            pov_side=side,
        ),
        "recommended_move": best.get("san"),
        "move_ideas": list(best.get("motifs") or []),
        "expected_continuation": " ".join((pv.get("san") or [])[:6]),
        "continuation_outcome": pv_outcome,
    }
    if threat:
        brief["opponent_threat_if_ignored"] = {
            "move": threat.get("move_san"),
            "line": " ".join((threat.get("pv_san") or [])[:4]),
            "ideas": list(threat.get("tags") or []),
        }
    sc = evidence.get("sacrifice_check")
    if sc:
        brief["if_sacrifice_accepted"] = {
            "tempting_capture": sc.get("tempting_capture_san"),
            "offered_piece": sc.get("offered_piece"),
            "punishment_move": sc.get("punishment_move_san"),
            "punishment_line": " ".join((sc.get("punishment_pv_san") or [])[:5]),
            "punishment_ideas": list(sc.get("punishment_motifs") or []),
            "outcome": sc.get("outcome"),
        }
    if evidence.get("hanging_own_pieces"):
        brief["vulnerable_own_pieces"] = evidence["hanging_own_pieces"]
    if evidence.get("hanging_enemy_pieces"):
        brief["vulnerable_enemy_pieces"] = evidence["hanging_enemy_pieces"]
    structural = [_clean_structural_note(d) for d in (evidence.get("classical_deltas") or [])]
    if structural:
        brief["structural_effects"] = structural
    nnue_note = _describe_nnue_qualitatively(evidence.get("nnue_attribution"))
    if nnue_note:
        brief["neural_piece_focus"] = nnue_note
    opening_brief = _build_opening_brief(evidence)
    if opening_brief:
        brief["opening_knowledge"] = opening_brief
    return brief


def _build_move_brief(evidence: Dict[str, Any]) -> Dict[str, Any]:
    pm = evidence.get("played_move") or {}
    bm = evidence.get("best_move") or {}
    ref = evidence.get("refutation") or {}
    side = evidence.get("side", "White")
    opp = "Black" if side == "White" else "White"

    brief: Dict[str, Any] = {
        "side": side,
        "game_phase": evidence.get("phase", "middlegame"),
        "played_move": pm.get("san"),
        "verdict": pm.get("label"),
        "assessment_before": _eval_text_to_prose(str(pm.get("eval_before", ""))),
        "assessment_after": _eval_text_to_prose(str(pm.get("eval_after", ""))),
        "played_move_ideas": list(pm.get("motifs") or []),
    }
    if pm.get("left_hanging"):
        brief["left_vulnerable"] = pm["left_hanging"]

    rep = ref.get("top_reply")
    if rep and pm.get("classification") in ("inaccuracy", "mistake", "blunder"):
        gain = int(ref.get("opponent_material_gain_pawns", 0) or 0)
        brief["opponent_refutation"] = {
            "reply": rep.get("san"),
            "line": " ".join((ref.get("pv_san") or [])[:5]),
            "ideas": list(rep.get("motifs") or []),
            "outcome": _material_outcome_phrase(gain, opp),
        }

    if bm.get("san"):
        top_choice: Dict[str, Any] = {
            "move": bm.get("san"),
            "matches_played": bm.get("san") == pm.get("san"),
            "line": " ".join((bm.get("pv_san") or [])[:5]),
            "ideas": list(bm.get("motifs") or []),
        }
        if pm.get("classification") in ("best", "brilliant", "great", "book") and bm.get("san") != pm.get("san"):
            top_choice["note"] = "played move is equally strong; this is just another equal option"
        brief["engine_top_choice"] = top_choice

    sc = evidence.get("sacrifice_check")
    if sc:
        brief["if_sacrifice_accepted"] = {
            "tempting_capture": sc.get("tempting_capture_san"),
            "offered_piece": sc.get("offered_piece"),
            "punishment_move": sc.get("punishment_move_san"),
            "punishment_line": " ".join((sc.get("punishment_pv_san") or [])[:5]),
            "punishment_ideas": list(sc.get("punishment_motifs") or []),
            "outcome": sc.get("outcome"),
        }

    threat = evidence.get("opponent_threat_before_move")
    if threat:
        brief["threat_before_move"] = {
            "move": threat.get("move_san"),
            "ideas": list(threat.get("tags") or []),
        }

    structural = [_clean_structural_note(d) for d in (evidence.get("classical_deltas") or [])]
    if structural:
        brief["structural_effects"] = structural
    nnue_note = _describe_nnue_qualitatively(evidence.get("nnue_attribution"))
    if nnue_note:
        brief["neural_piece_focus"] = nnue_note
    opening_brief = _build_opening_brief(evidence)
    if opening_brief:
        brief["opening_knowledge"] = opening_brief
    return brief


def _accuracy_tier(acc: Optional[float]) -> str:
    if acc is None:
        return "unrated play"
    if acc >= 92.0:
        return "highly accurate, near-master-level play"
    if acc >= 84.0:
        return "strong, well-controlled play"
    if acc >= 75.0:
        return "solid play with a few missed chances"
    if acc >= 62.0:
        return "resourceful but uneven play with notable tactical swings"
    return "error-prone play with decisive tactical oversights"


def _build_game_brief(review: Dict[str, Any], headers: Dict[str, Any]) -> Dict[str, Any]:
    summary = review.get("summary") or {}
    w = summary.get("white") or {}
    b = summary.get("black") or {}
    crit = summary.get("critical_moments") or []
    turning_points = [
        {
            "move": f"{m['move_number']}{'.' if m['color'] == 'white' else '...'} {m['san']}",
            "side": m["color"],
            "verdict": m["label"],
            "stronger_move": m.get("best_move_san"),
        }
        for m in crit[:3]
    ]
    return {
        "white_player": headers.get("White", "White"),
        "black_player": headers.get("Black", "Black"),
        "white_performance": _accuracy_tier(w.get("accuracy")),
        "black_performance": _accuracy_tier(b.get("accuracy")),
        "white_error_profile": w.get("counts") or {},
        "black_error_profile": b.get("counts") or {},
        "key_turning_points": turning_points,
    }


def _join_ideas(items: List[str]) -> str:
    cleaned = [x.strip() for x in items if x and x.strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return f"{cleaned[0]} and {cleaned[1]}"
    return f"{', '.join(cleaned[:-1])}, and {cleaned[-1]}"


def _lcfirst(text: str) -> str:
    txt = (text or "").strip().rstrip(".")
    if not txt:
        return ""
    if len(txt) > 1 and txt[0].isupper() and txt[1].islower():
        return txt[0].lower() + txt[1:]
    return txt


def _opening_label(ok: Dict[str, Any]) -> str:
    name = (ok.get("name") or "").strip()
    eco = (ok.get("eco") or "").strip()
    if name and eco:
        return f"{name} ({eco})"
    return name or eco


def _opening_plans_sentence(ok: Dict[str, Any], side: str, opening_label: str) -> Optional[str]:
    w_plan = _lcfirst(ok.get("white_plan") or "")
    b_plan = _lcfirst(ok.get("black_plan") or "")
    if not w_plan and not b_plan:
        return None
    prefix = f"In the {opening_label}, " if opening_label else "In this opening, "
    if side == "White":
        if w_plan and b_plan:
            return f"{prefix}White aims to {w_plan}, while Black looks to {b_plan}."
        if w_plan:
            return f"{prefix}White aims to {w_plan}."
        return f"{prefix}Black looks to {b_plan}."
    else:
        if b_plan and w_plan:
            return f"{prefix}Black aims to {b_plan}, while White looks to {w_plan}."
        if b_plan:
            return f"{prefix}Black aims to {b_plan}."
        return f"{prefix}White looks to {w_plan}."


def render_deterministic_position(evidence: Dict[str, Any]) -> str:
    if not evidence.get("engine_available"):
        return "Mahix engine is unavailable right now, so a position explanation could not be generated."

    brief = _build_position_brief(evidence)
    best_san = brief.get("recommended_move") or "the top move"
    side = brief["side_to_move"]
    ok = brief.get("opening_knowledge") or {}
    opening_label = _opening_label(ok)
    purpose = (ok.get("move_opening_purpose") or "").strip()
    sentences: List[str] = []

    raw_ideas = list((brief.get("move_ideas") or [])[:3])
    if purpose and purpose not in raw_ideas and len(raw_ideas) < 2:
        raw_ideas.append(purpose)
    ideas = _join_ideas(raw_ideas)

    phase_intro = (
        f"In the {opening_label}"
        if opening_label
        else f"In this {brief['game_phase']} position"
    )
    if ideas:
        sentences.append(
            f"{phase_intro} with {brief['position_assessment']}, "
            f"Mahix recommends {best_san} for {side} because it {ideas}."
        )
    else:
        sentences.append(
            f"{phase_intro} with {brief['position_assessment']}, "
            f"Mahix recommends {best_san} as the cleanest way forward for {side}."
        )

    plan_sentence = _opening_plans_sentence(ok, side, opening_label="")
    if plan_sentence:
        sentences.append(plan_sentence)

    alts = [a for a in (ok.get("book_alternatives") or []) if a != best_san][:3]
    if alts:
        sentences.append(f"Other established book continuations here include {_join_ideas(alts)}.")

    threat = brief.get("opponent_threat_if_ignored")
    if threat and threat.get("move"):
        t_line = threat.get("line") or threat["move"]
        sentences.append(
            f"Importantly, {best_san} also addresses the opponent's immediate threat of {threat['move']} "
            f"(which would otherwise follow with {t_line})."
        )

    cont = brief.get("expected_continuation")
    if cont and " " in cont:
        outcome = brief.get("continuation_outcome")
        outcome_clause = f", which {outcome}" if outcome else ""
        sentences.append(f"After {best_san}, play typically continues {cont}{outcome_clause}.")

    sc = brief.get("if_sacrifice_accepted")
    if sc and sc.get("tempting_capture") and sc.get("punishment_move"):
        sc_ideas = _join_ideas((sc.get("punishment_ideas") or [])[:2])
        idea_clause = f" ({sc_ideas})" if sc_ideas else ""
        sentences.append(
            f"Although the {sc['offered_piece']} appears vulnerable to {sc['tempting_capture']}, "
            f"taking it runs into {sc['punishment_move']}{idea_clause}, which {sc['outcome']}."
        )

    structural = _join_ideas((brief.get("structural_effects") or [])[:2])
    nnue_note = brief.get("neural_piece_focus")
    if structural and nnue_note:
        sentences.append(f"Positionally, this {structural}, and {nnue_note[0].lower()}{nnue_note[1:]}")
    elif structural:
        sentences.append(f"Positionally, the resulting line {structural}.")
    elif nnue_note:
        sentences.append(nnue_note)

    return " ".join(sentences)


def render_deterministic_move(evidence: Dict[str, Any]) -> str:
    if not evidence.get("engine_available"):
        return "Mahix engine is unavailable right now, so move feedback could not be generated."

    brief = _build_move_brief(evidence)
    san = brief.get("played_move") or "This move"
    side = brief.get("side", "White")
    verdict = str(brief.get("verdict") or "Good").lower()
    ok = brief.get("opening_knowledge") or {}
    opening_label = _opening_label(ok)
    purpose = (ok.get("move_opening_purpose") or "").strip()

    raw_ideas = list((brief.get("played_move_ideas") or [])[:3])
    if purpose and purpose not in raw_ideas and len(raw_ideas) < 2:
        raw_ideas.append(purpose)
    ideas = _join_ideas(raw_ideas)
    sentences: List[str] = []

    action_clause = f", as it {ideas}" if ideas else ""
    if verdict == "book":
        stage = f"In the {opening_label}, " if opening_label else ""
        sentences.append(
            f"{stage}{san} is standard opening theory{action_clause}, maintaining {brief['assessment_after']}."
        )
    else:
        stage = f"In the {opening_label}, " if opening_label else ""
        sentences.append(
            f"{stage}{san} is assessed as a {verdict} move{action_clause}, leaving {brief['assessment_after']}."
        )

    plan_sentence = _opening_plans_sentence(ok, side, opening_label="")
    if plan_sentence and (verdict == "book" or brief.get("game_phase") == "opening"):
        themes = list((ok.get("themes") or [])[:3])
        if themes:
            sentences.append(f"{plan_sentence[:-1]}, with recurring themes around {_join_ideas(themes)}.")
        else:
            sentences.append(plan_sentence)

    ref = brief.get("opponent_refutation")
    alt = brief.get("engine_top_choice") or {}
    if ref and ref.get("reply"):
        line = ref.get("line") or ref["reply"]
        outcome = f" and {ref['outcome']}" if ref.get("outcome") else ""
        sentences.append(
            f"The drawback is that the opponent can punish it with {line}{outcome}."
        )
        if alt.get("move") and not alt.get("matches_played"):
            alt_ideas = _join_ideas((alt.get("ideas") or [])[:2])
            alt_why = f" because it {alt_ideas}" if alt_ideas else ""
            alt_line = f" (continuing {alt['line']})" if alt.get("line") else ""
            sentences.append(f"Instead, {alt['move']} was stronger{alt_why}{alt_line}.")
    elif verdict == "book":
        book_alts = [a for a in (ok.get("book_alternatives") or []) if a != san][:3]
        if book_alts:
            sentences.append(f"Established theory in this position also explores {_join_ideas(book_alts)}.")
    elif alt.get("matches_played"):
        threat = brief.get("threat_before_move")
        if threat and threat.get("move"):
            sentences.append(
                f"It matches Mahix's top choice and cleanly neutralizes the opponent's threat of {threat['move']}."
            )
        else:
            sentences.append("It matches Mahix's top choice and maintains full control of the position.")
    elif alt.get("move"):
        if alt.get("note"):
            sentences.append(f"It matches Mahix's top evaluation, alongside {alt['move']}.")
        else:
            alt_ideas = _join_ideas((alt.get("ideas") or [])[:2])
            alt_why = f" since it {alt_ideas}" if alt_ideas else ""
            sentences.append(f"While playable, Mahix slightly preferred {alt['move']}{alt_why}.")

    sc = brief.get("if_sacrifice_accepted")
    if sc and sc.get("tempting_capture") and sc.get("punishment_move"):
        sc_ideas = _join_ideas((sc.get("punishment_ideas") or [])[:2])
        idea_clause = f" ({sc_ideas})" if sc_ideas else ""
        sentences.append(
            f"Although the {sc['offered_piece']} looks vulnerable to {sc['tempting_capture']}, "
            f"taking it fails to {sc['punishment_move']}{idea_clause}, which {sc['outcome']}."
        )

    structural = _join_ideas((brief.get("structural_effects") or [])[:2])
    nnue_note = brief.get("neural_piece_focus")
    if structural and verdict != "book":
        sentences.append(f"Structurally, the move {structural}.")
    if nnue_note and verdict != "book":
        sentences.append(nnue_note)

    return " ".join(sentences)


def render_deterministic_game_summary(review: Dict[str, Any], headers: Dict[str, Any]) -> str:
    brief = _build_game_brief(review, headers)
    w_name = brief["white_player"]
    b_name = brief["black_player"]
    sentences: List[str] = [
        f"This game featured {brief['white_performance']} from {w_name} alongside {brief['black_performance']} from {b_name}."
    ]
    turning = brief.get("key_turning_points") or []
    if turning:
        tp_phrases = []
        for tp in turning:
            better = f" (where {tp['stronger_move']} was stronger)" if tp.get("stronger_move") else ""
            tp_phrases.append(f"{tp['move']} ({str(tp['verdict']).lower()}{better})")
        sentences.append(
            f"The decisive moments centered around {_join_ideas(tp_phrases)}, which shifted the tactical and positional balance."
        )
    else:
        sentences.append(
            "Both sides kept mistakes to a minimum, resulting in a clean contest without dramatic tactical swings."
        )
    return " ".join(sentences)


def _extract_arrows(evidence: Dict[str, Any]) -> List[Dict[str, str]]:
    arrows: List[Dict[str, str]] = []
    kind = evidence.get("kind")
    if kind == "position":
        best = evidence.get("best_move") or {}
        if best.get("from_sq") and best.get("to_sq"):
            arrows.append({"from": best["from_sq"], "to": best["to_sq"], "kind": "best"})
        threat = evidence.get("opponent_threat") or {}
        if threat.get("from_sq") and threat.get("to_sq"):
            arrows.append({"from": threat["from_sq"], "to": threat["to_sq"], "kind": "threat"})
    elif kind == "move":
        best = evidence.get("best_move") or {}
        played = evidence.get("played_move") or {}
        cls = str(played.get("classification") or "").lower()
        if cls in ("inaccuracy", "mistake", "blunder"):
            if best.get("from_sq") and best.get("to_sq") and best.get("uci") != played.get("uci"):
                arrows.append({"from": best["from_sq"], "to": best["to_sq"], "kind": "best"})
            rep = (evidence.get("refutation") or {}).get("top_reply") or {}
            if rep.get("from_sq") and rep.get("to_sq"):
                arrows.append({"from": rep["from_sq"], "to": rep["to_sq"], "kind": "refutation"})
    return arrows


class CoachExplainer:
    """Synthesizes grounded coaching paragraphs via local open-weight LLM with deterministic fallback."""

    def __init__(self, llm_client: LocalLLMClient):
        self.llm_client = llm_client

    def _build_position_prompt(self, evidence: Dict[str, Any]) -> str:
        brief = _build_position_brief(evidence)
        best_san = brief.get("recommended_move") or "the recommended move"
        opening_hint = (
            "Because `opening_knowledge` is present, identify the opening/ECO if known, explain how the move serves general opening principles and both sides' strategic plans/pawn breaks, and mention established book alternatives if relevant. "
            if brief.get("opening_knowledge")
            else ""
        )
        return (
            f"Write a single, clear coaching paragraph (4-5 sentences, no bullet points) explaining why {best_san} "
            f"is Mahix's top recommendation. {opening_hint}Explain the chess purpose behind the move, what opponent threat it "
            "prevents or creates, why any offered piece cannot be safely captured if `if_sacrifice_accepted` is present, "
            "how the expected continuation unfolds, and which pieces or structural factors matter most. "
            "Avoid raw numbers and engine jargon.\n\n"
            f"Chess Brief JSON:\n{json.dumps(brief, ensure_ascii=False)}"
        )

    def _verify_position_text(self, text: str, evidence: Dict[str, Any], board: chess.Board) -> Dict[str, Any]:
        pv_lists = [evidence.get("pv", {}).get("uci") or []]
        sc = evidence.get("sacrifice_check")
        best_uci = (evidence.get("best_move") or {}).get("uci")
        if sc and best_uci and sc.get("tempting_capture_uci"):
            pv_lists.append(
                [best_uci, sc["tempting_capture_uci"]] + list(sc.get("punishment_pv_uci") or [])
            )
        extra_sans = _extract_opening_allowed_sans(evidence.get("opening_context"))
        return verify_san_mentions(text, board, pv_lists, extra_allowed_sans=extra_sans)

    def _build_move_prompt(self, evidence: Dict[str, Any]) -> str:
        brief = _build_move_brief(evidence)
        played_san = brief.get("played_move") or "this move"
        verdict = brief.get("verdict") or "evaluated"
        opening_hint = (
            "Because `opening_knowledge` is present, ground the explanation in the opening's identity/ECO, strategic plans and pawn breaks for both sides, general opening principles (center control, piece development, king safety), and main book alternatives rather than relying on a single thin move description. "
            if brief.get("opening_knowledge")
            else ""
        )
        return (
            f"Write a single, clear coaching paragraph (4-5 sentences, no bullet points) explaining why {played_san} "
            f"is rated {verdict}. {opening_hint}Describe what the move does in the position, explain why any seemingly offered "
            "piece cannot safely be taken if `if_sacrifice_accepted` is present, and explain the opponent's "
            "refutation if the move is flawed. Only recommend an alternative move as better if the played move "
            "was an inaccuracy, mistake, or blunder; if it was already Best, Great, Excellent, or Book, focus on why the "
            "played move works. Avoid raw numbers and engine jargon.\n\n"
            f"Chess Brief JSON:\n{json.dumps(brief, ensure_ascii=False)}"
        )

    def _verify_move_text(
        self,
        text: str,
        evidence: Dict[str, Any],
        board_before: chess.Board,
        pv_before_uci: List[str],
        pv_after_uci: List[str],
    ) -> Dict[str, Any]:
        board_after = board_before.copy(stack=False)
        try:
            pmv = chess.Move.from_uci(evidence["played_move"]["uci"])
            if pmv in board_after.legal_moves:
                board_after.push(pmv)
        except Exception:
            pass
        after_pvs = [pv_after_uci]
        sc = evidence.get("sacrifice_check")
        if sc and sc.get("tempting_capture_uci"):
            after_pvs.append([sc["tempting_capture_uci"]] + list(sc.get("punishment_pv_uci") or []))
        extra_sans = _extract_opening_allowed_sans(evidence.get("opening_context"))
        if evidence.get("played_move", {}).get("san"):
            extra_sans.append(str(evidence["played_move"]["san"]))
        ver_root = verify_san_mentions(text, board_before, [pv_before_uci], extra_allowed_sans=extra_sans)
        ver_after = verify_san_mentions(text, board_after, after_pvs, extra_allowed_sans=extra_sans)
        unverified = [
            m for m in ver_root["unverified_moves"]
            if m in ver_after["unverified_moves"]
        ]
        return {
            "verified": len(unverified) == 0,
            "cited_moves": ver_root["cited_moves"],
            "unverified_moves": unverified,
        }

    def _build_game_prompt(self, review: Dict[str, Any], headers: Dict[str, Any]) -> str:
        brief = _build_game_brief(review, headers)
        return (
            "Write one or two cohesive coaching paragraphs (no bullet points) telling the story of the game: "
            "how cleanly each side played, which critical turning points decided the outcome, and one practical "
            "chess lesson to focus on next time. Avoid listing raw statistics tables or centipawn numbers.\n\n"
            f"Game Brief JSON:\n{json.dumps(brief, ensure_ascii=False)}"
        )

    def explain_position(
        self,
        evidence: Dict[str, Any],
        board: chess.Board,
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        arrows = _extract_arrows(evidence)
        if not evidence.get("engine_available"):
            return {
                "ok": False,
                "source": "deterministic",
                "text": render_deterministic_position(evidence),
                "evidence": evidence,
                "arrows": arrows,
                "verification": {"verified": True, "cited_moves": [], "unverified_moves": []},
            }

        llm_error: Optional[str] = None
        if use_llm:
            prompt = self._build_position_prompt(evidence)
            res = self.llm_client.generate(SYSTEM_PROMPT, prompt)
            if res.get("ok") and res.get("text"):
                ver = self._verify_position_text(res["text"], evidence, board)
                return {
                    "ok": True,
                    "source": "local_llm",
                    "model": res.get("model"),
                    "latency_ms": res.get("latency_ms"),
                    "text": res["text"],
                    "verification": ver,
                    "evidence": evidence,
                    "arrows": arrows,
                }
            llm_error = res.get("error")

        return {
            "ok": True,
            "source": "deterministic",
            "model": None,
            "latency_ms": 0,
            "llm_error": llm_error,
            "text": render_deterministic_position(evidence),
            "verification": {"verified": True, "cited_moves": [], "unverified_moves": []},
            "evidence": evidence,
            "arrows": arrows,
        }

    def stream_position(
        self,
        evidence: Dict[str, Any],
        board: chess.Board,
        use_llm: bool = True,
    ) -> Iterator[Dict[str, Any]]:
        arrows = _extract_arrows(evidence)
        yield {"event": "meta", "mode": "position", "arrows": arrows, "evidence": evidence}
        if not evidence.get("engine_available"):
            yield {
                "event": "done",
                "ok": False,
                "source": "deterministic",
                "model": None,
                "latency_ms": 0,
                "text": render_deterministic_position(evidence),
                "verification": {"verified": True, "cited_moves": [], "unverified_moves": []},
                "evidence": evidence,
                "arrows": arrows,
            }
            return

        llm_error: Optional[str] = None
        if use_llm:
            prompt = self._build_position_prompt(evidence)
            for ev in self.llm_client.generate_stream(SYSTEM_PROMPT, prompt):
                if ev.get("event") == "delta":
                    yield ev
                elif ev.get("event") == "done" and ev.get("ok") and ev.get("text"):
                    ver = self._verify_position_text(ev["text"], evidence, board)
                    yield {
                        "event": "done",
                        "ok": True,
                        "source": "local_llm",
                        "model": ev.get("model"),
                        "latency_ms": ev.get("latency_ms"),
                        "text": ev["text"],
                        "verification": ver,
                        "evidence": evidence,
                        "arrows": arrows,
                    }
                    return
                elif ev.get("event") == "error":
                    llm_error = ev.get("error")

        yield {
            "event": "done",
            "ok": True,
            "source": "deterministic",
            "model": None,
            "latency_ms": 0,
            "llm_error": llm_error,
            "text": render_deterministic_position(evidence),
            "verification": {"verified": True, "cited_moves": [], "unverified_moves": []},
            "evidence": evidence,
            "arrows": arrows,
        }

    def explain_move(
        self,
        evidence: Dict[str, Any],
        board_before: chess.Board,
        pv_before_uci: List[str],
        pv_after_uci: List[str],
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        arrows = _extract_arrows(evidence)
        if not evidence.get("engine_available"):
            return {
                "ok": False,
                "source": "deterministic",
                "text": render_deterministic_move(evidence),
                "evidence": evidence,
                "arrows": arrows,
                "verification": {"verified": True, "cited_moves": [], "unverified_moves": []},
            }

        llm_error: Optional[str] = None
        if use_llm:
            prompt = self._build_move_prompt(evidence)
            res = self.llm_client.generate(SYSTEM_PROMPT, prompt)
            if res.get("ok") and res.get("text"):
                ver = self._verify_move_text(res["text"], evidence, board_before, pv_before_uci, pv_after_uci)
                return {
                    "ok": True,
                    "source": "local_llm",
                    "model": res.get("model"),
                    "latency_ms": res.get("latency_ms"),
                    "text": res["text"],
                    "verification": ver,
                    "evidence": evidence,
                    "arrows": arrows,
                }
            llm_error = res.get("error")

        return {
            "ok": True,
            "source": "deterministic",
            "model": None,
            "latency_ms": 0,
            "llm_error": llm_error,
            "text": render_deterministic_move(evidence),
            "verification": {"verified": True, "cited_moves": [], "unverified_moves": []},
            "evidence": evidence,
            "arrows": arrows,
        }

    def stream_move(
        self,
        evidence: Dict[str, Any],
        board_before: chess.Board,
        pv_before_uci: List[str],
        pv_after_uci: List[str],
        use_llm: bool = True,
    ) -> Iterator[Dict[str, Any]]:
        arrows = _extract_arrows(evidence)
        yield {"event": "meta", "mode": "move", "arrows": arrows, "evidence": evidence}
        if not evidence.get("engine_available"):
            yield {
                "event": "done",
                "ok": False,
                "source": "deterministic",
                "model": None,
                "latency_ms": 0,
                "text": render_deterministic_move(evidence),
                "verification": {"verified": True, "cited_moves": [], "unverified_moves": []},
                "evidence": evidence,
                "arrows": arrows,
            }
            return

        llm_error: Optional[str] = None
        if use_llm:
            prompt = self._build_move_prompt(evidence)
            for ev in self.llm_client.generate_stream(SYSTEM_PROMPT, prompt):
                if ev.get("event") == "delta":
                    yield ev
                elif ev.get("event") == "done" and ev.get("ok") and ev.get("text"):
                    ver = self._verify_move_text(ev["text"], evidence, board_before, pv_before_uci, pv_after_uci)
                    yield {
                        "event": "done",
                        "ok": True,
                        "source": "local_llm",
                        "model": ev.get("model"),
                        "latency_ms": ev.get("latency_ms"),
                        "text": ev["text"],
                        "verification": ver,
                        "evidence": evidence,
                        "arrows": arrows,
                    }
                    return
                elif ev.get("event") == "error":
                    llm_error = ev.get("error")

        yield {
            "event": "done",
            "ok": True,
            "source": "deterministic",
            "model": None,
            "latency_ms": 0,
            "llm_error": llm_error,
            "text": render_deterministic_move(evidence),
            "verification": {"verified": True, "cited_moves": [], "unverified_moves": []},
            "evidence": evidence,
            "arrows": arrows,
        }

    def summarize_game(
        self,
        review: Dict[str, Any],
        headers: Dict[str, Any],
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        summary = review.get("summary") or {}
        if not summary:
            return {
                "ok": False,
                "source": "deterministic",
                "text": "Run Game Review first so Mahix can summarize the full game.",
                "arrows": [],
            }

        llm_error: Optional[str] = None
        if use_llm:
            prompt = self._build_game_prompt(review, headers)
            res = self.llm_client.generate(SYSTEM_PROMPT, prompt)
            if res.get("ok") and res.get("text"):
                return {
                    "ok": True,
                    "source": "local_llm",
                    "model": res.get("model"),
                    "latency_ms": res.get("latency_ms"),
                    "text": res["text"],
                    "verification": {"verified": True, "cited_moves": [], "unverified_moves": []},
                    "evidence": summary,
                    "arrows": [],
                }
            llm_error = res.get("error")

        return {
            "ok": True,
            "source": "deterministic",
            "model": None,
            "latency_ms": 0,
            "llm_error": llm_error,
            "text": render_deterministic_game_summary(review, headers),
            "verification": {"verified": True, "cited_moves": [], "unverified_moves": []},
            "evidence": summary,
            "arrows": [],
        }

    def stream_game(
        self,
        review: Dict[str, Any],
        headers: Dict[str, Any],
        use_llm: bool = True,
    ) -> Iterator[Dict[str, Any]]:
        summary = review.get("summary") or {}
        if not summary:
            yield {
                "event": "done",
                "ok": False,
                "source": "deterministic",
                "text": "Run Game Review first so Mahix can summarize the full game.",
                "arrows": [],
            }
            return

        yield {"event": "meta", "mode": "game", "arrows": [], "evidence": summary}
        llm_error: Optional[str] = None
        if use_llm:
            prompt = self._build_game_prompt(review, headers)
            for ev in self.llm_client.generate_stream(SYSTEM_PROMPT, prompt):
                if ev.get("event") == "delta":
                    yield ev
                elif ev.get("event") == "done" and ev.get("ok") and ev.get("text"):
                    yield {
                        "event": "done",
                        "ok": True,
                        "source": "local_llm",
                        "model": ev.get("model"),
                        "latency_ms": ev.get("latency_ms"),
                        "text": ev["text"],
                        "verification": {"verified": True, "cited_moves": [], "unverified_moves": []},
                        "evidence": summary,
                        "arrows": [],
                    }
                    return
                elif ev.get("event") == "error":
                    llm_error = ev.get("error")

        yield {
            "event": "done",
            "ok": True,
            "source": "deterministic",
            "model": None,
            "latency_ms": 0,
            "llm_error": llm_error,
            "text": render_deterministic_game_summary(review, headers),
            "verification": {"verified": True, "cited_moves": [], "unverified_moves": []},
            "evidence": summary,
            "arrows": [],
        }
