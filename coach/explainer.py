# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Grounded Coach explainer: narrative prompt synthesis, SAN verification, and paragraph fallback."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterator, List, Optional, Set

import chess

from .llm_client import LocalLLMClient

SYSTEM_PROMPT = """You are Mahix 2.4's Chess Coach.
Write clear, instructive chess explanations as a single flowing narrative paragraph (2-4 concise sentences, no bullet points, no numbered lists, and no headings).
STRICT GROUNDING & STYLE RULES:
1. Prioritize the single most important tactical or strategic fact first—especially `primary_reason` when explaining a mistake or blunder (such as a hanging piece or mate threat).
2. Base EVERY tactical, positional, assessment, and neural-network claim strictly on the JSON Chess Brief provided. NEVER invent moves, squares, pins, traps, or plans not explicitly stated in the brief, and NEVER assign `opponent_plan` to the moving side.
3. Always refer to moves in Standard Algebraic Notation (e.g., g6, Nf3, Qxf7#), never coordinate strings like g7g6.
4. Do NOT recite raw engine numbers—never output centipawns, "cp", win percentages, search depths, ACPL, or numeric NNUE deltas. Express advantages and piece activity in natural chess terms."""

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


def _build_opening_brief(evidence: Dict[str, Any], side: Optional[str] = None) -> Optional[Dict[str, Any]]:
    oc = evidence.get("opening_context")
    if not oc:
        return None
    pov = side or evidence.get("side") or evidence.get("side_to_move") or "White"
    brief: Dict[str, Any] = {}
    if oc.get("eco"):
        brief["eco"] = oc["eco"]
    if oc.get("name"):
        brief["name"] = oc["name"]
    w_plan = oc.get("white_plan")
    b_plan = oc.get("black_plan")
    if pov == "White":
        if w_plan:
            brief["your_plan"] = w_plan
        if b_plan:
            brief["opponent_plan"] = b_plan
    else:
        if b_plan:
            brief["your_plan"] = b_plan
        if w_plan:
            brief["opponent_plan"] = w_plan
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
    oc = evidence.get("opening_context") or {}
    if evidence.get("phase") == "opening" or oc.get("in_book"):
        opening_brief = _build_opening_brief(evidence, side=side)
        if opening_brief:
            brief["opening_knowledge"] = opening_brief
    return brief


def _build_move_brief(evidence: Dict[str, Any]) -> Dict[str, Any]:
    pm = evidence.get("played_move") or {}
    bm = evidence.get("best_move") or {}
    ref = evidence.get("refutation") or {}
    side = evidence.get("side", "White")
    opp = "Black" if side == "White" else "White"
    cls = str(pm.get("classification") or "").lower()
    phase = str(evidence.get("phase") or "middlegame")
    pos_after = _eval_text_to_prose(str(pm.get("eval_after", "")))

    rep = ref.get("top_reply") or {}
    gain = int(ref.get("opponent_material_gain_pawns", 0) or 0)
    outcome = _material_outcome_phrase(gain, opp)

    # Focused Blunder / Mistake brief: highlight hung pieces / checkmate refutation first, without clutter
    if cls in ("mistake", "blunder"):
        primary_reason = pm.get("direct_blunder_summary")
        if not primary_reason and rep.get("san"):
            primary_reason = (
                f"{pm.get('san') or 'This move'} runs into {rep['san']}, which {outcome}"
                if outcome
                else f"{pm.get('san') or 'This move'} runs into {rep['san']}"
            )
        brief: Dict[str, Any] = {
            "side": side,
            "game_phase": phase,
            "played_move": pm.get("san"),
            "verdict": pm.get("label"),
            "position_after_move": pos_after,
        }
        if primary_reason:
            brief["primary_reason"] = primary_reason
        if rep.get("san"):
            brief["opponent_refutation"] = {
                "reply": rep.get("san"),
                "line": " ".join((ref.get("pv_san") or [])[:3]),
                "outcome": outcome,
            }
        if bm.get("san") and bm.get("san") != pm.get("san"):
            better: Dict[str, Any] = {
                "move": bm.get("san"),
                "line": " ".join((bm.get("pv_san") or [])[:4]),
            }
            if bm.get("motifs"):
                better["ideas"] = list(bm["motifs"])
            brief["better_move"] = better
        return brief

    brief = {
        "side": side,
        "game_phase": phase,
        "played_move": pm.get("san"),
        "verdict": pm.get("label"),
        "position_after_move": pos_after,
        "played_move_ideas": list(pm.get("motifs") or []),
    }
    if pm.get("left_hanging"):
        brief["left_vulnerable"] = pm["left_hanging"]

    if rep.get("san") and cls == "inaccuracy":
        brief["opponent_refutation"] = {
            "reply": rep.get("san"),
            "line": " ".join((ref.get("pv_san") or [])[:4]),
            "ideas": list(rep.get("motifs") or []),
            "outcome": outcome,
        }

    if cls == "inaccuracy" and bm.get("san") and bm.get("san") != pm.get("san"):
        better = {
            "move": bm.get("san"),
            "line": " ".join((bm.get("pv_san") or [])[:4]),
        }
        if bm.get("motifs"):
            better["ideas"] = list(bm["motifs"])
        brief["better_move"] = better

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
        brief["threat_prevented"] = {
            "move": threat.get("move_san"),
            "ideas": list(threat.get("tags") or []),
        }

    if cls != "book":
        structural = [_clean_structural_note(d) for d in (evidence.get("classical_deltas") or [])]
        if structural:
            brief["structural_effects"] = structural

        has_cp_pair = ("eval_before_cp_white" in pm) and ("eval_after_cp_white" in pm)
        eval_shift = (
            abs(int(pm["eval_after_cp_white"]) - int(pm["eval_before_cp_white"]))
            if has_cp_pair
            else 50
        )
        if eval_shift >= 35:
            nnue_note = _describe_nnue_qualitatively(evidence.get("nnue_attribution"))
            if nnue_note:
                brief["neural_piece_focus"] = nnue_note

    if cls == "book" or (phase == "opening" and cls != "inaccuracy"):
        opening_brief = _build_opening_brief(evidence, side=side)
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
    opp = "Black" if side == "White" else "White"
    own_plan = _lcfirst(ok.get("your_plan") or (ok.get("white_plan") if side == "White" else ok.get("black_plan")) or "")
    opp_plan = _lcfirst(ok.get("opponent_plan") or (ok.get("black_plan") if side == "White" else ok.get("white_plan")) or "")
    if not own_plan and not opp_plan:
        return None
    prefix = f"In the {opening_label}, " if opening_label else "In this opening, "
    if own_plan and opp_plan:
        return f"{prefix}{side} aims to {own_plan}, while {opp} looks to {opp_plan}."
    if own_plan:
        return f"{prefix}{side} aims to {own_plan}."
    return f"{prefix}{opp} looks to {opp_plan}."


def render_deterministic_position(evidence: Dict[str, Any]) -> str:
    if not evidence.get("engine_available"):
        return (
            "Mahix engine is unavailable right now, so a position explanation could not be generated. "
            "Build the native binary with `python native/build_m18_native.py` "
            "(Apple Silicon is supported via --arch auto/native), then restart play.py."
        )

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
        return (
            "Mahix engine is unavailable right now, so move feedback could not be generated. "
            "Build the native binary with `python native/build_m18_native.py` "
            "(Apple Silicon is supported via --arch auto/native), then restart play.py."
        )

    brief = _build_move_brief(evidence)
    san = brief.get("played_move") or "This move"
    side = brief.get("side", "White")
    verdict = str(brief.get("verdict") or "Good").lower()
    ok = brief.get("opening_knowledge") or {}
    opening_label = _opening_label(ok)
    purpose = (ok.get("move_opening_purpose") or "").strip()
    pos_after = brief.get("position_after_move", "an unclear balance")
    sentences: List[str] = []

    if verdict in ("mistake", "blunder"):
        reason = (brief.get("primary_reason") or "").strip().rstrip(".")
        if reason:
            if reason.startswith(san + " "):
                why_phrase = reason[len(san):].strip()
                sentences.append(f"{san} is a {verdict} because it {why_phrase}, leaving {pos_after}.")
            else:
                sentences.append(f"{san} is a {verdict} because {reason}, leaving {pos_after}.")
        else:
            sentences.append(f"{san} is assessed as a {verdict}, leaving {pos_after}.")

        ref = brief.get("opponent_refutation") or {}
        if ref.get("line") and ref["line"] != ref.get("reply"):
            outcome = f" and {ref['outcome']}" if ref.get("outcome") else ""
            sentences.append(f"Play can continue {ref['line']}{outcome}.")

        alt = brief.get("better_move") or {}
        if alt.get("move"):
            alt_ideas = _join_ideas((alt.get("ideas") or [])[:2])
            alt_why = f" because it {alt_ideas}" if alt_ideas else ""
            alt_line = f" (continuing {alt['line']})" if alt.get("line") else ""
            sentences.append(f"Instead, {alt['move']} was much stronger{alt_why}{alt_line}.")
        return " ".join(sentences)

    raw_ideas = list((brief.get("played_move_ideas") or [])[:3])
    if purpose and purpose not in raw_ideas and len(raw_ideas) < 2:
        raw_ideas.append(purpose)
    ideas = _join_ideas(raw_ideas)

    action_clause = f", as it {ideas}" if ideas else ""
    if verdict == "book":
        stage = f"In the {opening_label}, " if opening_label else ""
        sentences.append(
            f"{stage}{san} is standard opening theory{action_clause}, maintaining {pos_after}."
        )
    else:
        stage = f"In the {opening_label}, " if opening_label else ""
        sentences.append(
            f"{stage}{san} is assessed as a {verdict} move{action_clause}, leaving {pos_after}."
        )

    plan_sentence = _opening_plans_sentence(ok, side, opening_label="")
    if plan_sentence:
        themes = list((ok.get("themes") or [])[:3])
        if themes:
            sentences.append(f"{plan_sentence[:-1]}, with recurring themes around {_join_ideas(themes)}.")
        else:
            sentences.append(plan_sentence)

    ref = brief.get("opponent_refutation")
    alt = brief.get("better_move") or {}
    if ref and ref.get("reply"):
        line = ref.get("line") or ref["reply"]
        outcome = f" and {ref['outcome']}" if ref.get("outcome") else ""
        sentences.append(
            f"The drawback is that the opponent can challenge it with {line}{outcome}."
        )
        if alt.get("move"):
            alt_ideas = _join_ideas((alt.get("ideas") or [])[:2])
            alt_why = f" because it {alt_ideas}" if alt_ideas else ""
            alt_line = f" (continuing {alt['line']})" if alt.get("line") else ""
            sentences.append(f"Instead, {alt['move']} was more accurate{alt_why}{alt_line}.")
    elif verdict == "book":
        book_alts = [a for a in (ok.get("book_alternatives") or []) if a != san][:3]
        if book_alts:
            sentences.append(f"Established theory in this position also explores {_join_ideas(book_alts)}.")
    else:
        threat = brief.get("threat_prevented")
        if threat and threat.get("move"):
            sentences.append(f"It also cleanly prevents the opponent's threat of {threat['move']}.")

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
        side = brief.get("side_to_move", "White")
        opp = "Black" if side == "White" else "White"
        clauses: List[str] = ["Explain the chess purpose behind the move and how the expected continuation unfolds."]
        if brief.get("opponent_threat_if_ignored"):
            clauses.append("Mention the opponent threat it prevents.")
        if brief.get("if_sacrifice_accepted"):
            clauses.append("Explain why capturing the offered piece fails.")
        ok = brief.get("opening_knowledge") or {}
        if ok:
            plan_part = f"Identify the opening and explain {side}'s `your_plan` vs {opp}'s `opponent_plan`"
            if ok.get("book_alternatives"):
                plan_part += ", plus listed `book_alternatives`"
            clauses.append(plan_part + ".")
        sent_range = "3-4" if (ok or brief.get("if_sacrifice_accepted")) else "2-3"
        return (
            f"Write a single, clear coaching paragraph ({sent_range} concise sentences, no bullet points) explaining why {best_san} "
            f"is Mahix's top recommendation. {' '.join(clauses)} "
            "State only facts directly present in the JSON below without inventing extra threats or variations.\n\n"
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
        side = brief.get("side", "White")
        opp = "Black" if side == "White" else "White"
        clauses: List[str] = []

        if brief.get("primary_reason"):
            clauses.append(
                f"Lead immediately with the main tactical flaw from `primary_reason` and why {opp}'s refutation works, "
                "using `position_after_move` for the resulting balance."
            )
            if brief.get("better_move"):
                clauses.append("Conclude by recommending `better_move` and what it achieves.")
        else:
            clauses.append("Explain concisely why the move works based on `played_move_ideas` and `position_after_move`.")
            if brief.get("threat_prevented"):
                clauses.append("Mention the opponent threat (`threat_prevented`) that this move stops.")
            if brief.get("if_sacrifice_accepted"):
                clauses.append("Explain why taking the offered piece fails (`if_sacrifice_accepted`).")
            if brief.get("better_move"):
                clauses.append("Note the opponent reply (`opponent_refutation`) and recommend `better_move`.")
            ok = brief.get("opening_knowledge") or {}
            if ok:
                plan_part = f"Frame this in the named opening using {side}'s `your_plan` (and {opp}'s `opponent_plan`)"
                if ok.get("book_alternatives"):
                    plan_part += " plus listed `book_alternatives`"
                clauses.append(plan_part + ".")

        sent_range = "3-4" if (brief.get("if_sacrifice_accepted") or brief.get("opening_knowledge")) else "2-3"
        return (
            f"Write a single, clear coaching paragraph ({sent_range} concise sentences, no bullet points) explaining why {played_san} "
            f"is rated {verdict}. {' '.join(clauses)} "
            "State only facts directly present in the JSON below without inventing extra threats, pins, or variations.\n\n"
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

    def _verify_game_text(self, text: str, review: Dict[str, Any]) -> Dict[str, Any]:
        """Verifies SAN mentions strictly against moves/PVs present in the reviewed game."""
        allowed: List[str] = []
        for item in review.get("moves") or []:
            for key in ("san", "best_move_san"):
                san = item.get(key)
                if san:
                    allowed.append(str(san))
                    allowed.append(_strip_san_suffix(str(san)))
            for san in item.get("pv_before_san") or []:
                allowed.append(str(san))
                allowed.append(_strip_san_suffix(str(san)))
            for san in item.get("pv_after_san") or []:
                allowed.append(str(san))
                allowed.append(_strip_san_suffix(str(san)))
        # Empty board so unplayed opening moves from startpos are not silently whitelisted.
        return verify_san_mentions(
            text,
            chess.Board(None),
            [],
            extra_allowed_sans=allowed,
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
                if ver.get("verified"):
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
                llm_error = "SAN verification failed; using offline engine facts."
            else:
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
                    if ver.get("verified"):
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
                    llm_error = "SAN verification failed; using offline engine facts."
                    break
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
                if ver.get("verified"):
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
                llm_error = "SAN verification failed; using offline engine facts."
            else:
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
                    if ver.get("verified"):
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
                    llm_error = "SAN verification failed; using offline engine facts."
                    break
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
                ver = self._verify_game_text(res["text"], review)
                if ver.get("verified"):
                    return {
                        "ok": True,
                        "source": "local_llm",
                        "model": res.get("model"),
                        "latency_ms": res.get("latency_ms"),
                        "text": res["text"],
                        "verification": ver,
                        "evidence": summary,
                        "arrows": [],
                    }
                llm_error = "SAN verification failed; using offline engine facts."
            else:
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
                    ver = self._verify_game_text(ev["text"], review)
                    if ver.get("verified"):
                        yield {
                            "event": "done",
                            "ok": True,
                            "source": "local_llm",
                            "model": ev.get("model"),
                            "latency_ms": ev.get("latency_ms"),
                            "text": ev["text"],
                            "verification": ver,
                            "evidence": summary,
                            "arrows": [],
                        }
                        return
                    llm_error = "SAN verification failed; using offline engine facts."
                    break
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
