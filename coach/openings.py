# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only

"""Curated ECO opening knowledge base, transposition lookup, and book probing."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import chess


OPENING_BOOK_KNOWLEDGE: List[Dict[str, Any]] = [
    # --- Open Games (1.e4 e5) ---
    {
        "eco": "C20",
        "name": "King's Pawn Opening",
        "moves_san": ["e4", "e5"],
        "white_plan": "Develop minor pieces rapidly toward f3 and c4 or b5, castle early, and prepare a central break with d4.",
        "black_plan": "Maintain equal central influence on e5, develop knights to c6 and f6, and safeguard the king.",
        "themes": ["central symmetry", "rapid development", "king safety"],
    },
    {
        "eco": "C23",
        "name": "Bishop's Opening",
        "moves_san": ["e4", "e5", "Bc4"],
        "white_plan": "Target the vulnerable f7 square immediately while keeping d3/c3/d4 and f4 options flexible.",
        "black_plan": "Develop Nf6 to attack e4, answer cleanly in the center, and neutralize pressure on f7.",
        "themes": ["f7 pressure", "flexible pawn structure", "piece activity"],
    },
    {
        "eco": "C25",
        "name": "Vienna Game",
        "moves_san": ["e4", "e5", "Nc3"],
        "white_plan": "Reinforce the e4 pawn before deciding between Bc4, g3, or a delayed f4 kingside strike.",
        "black_plan": "Develop actively with Nf6 or Nc6 and meet any f4 advance with a timely central d5 counterstrike.",
        "themes": ["overprotection of e4", "kingside f4 break", "central counterplay"],
    },
    {
        "eco": "C30",
        "name": "King's Gambit",
        "moves_san": ["e4", "e5", "f4"],
        "white_plan": "Deflect Black's e5 pawn to seize the center with d4 and open the f-file for attacking play against f7.",
        "black_plan": "Fight for the d4 square and dark squares, either holding material cautiously or counterattacking in the center with d5.",
        "themes": ["open f-file", "king safety imbalance", "tactical initiative"],
    },
    {
        "eco": "C41",
        "name": "Philidor Defense",
        "moves_san": ["e4", "e5", "Nf3", "d6"],
        "white_plan": "Challenge the center with d4, gain a spatial advantage, and develop briskly toward open lines.",
        "black_plan": "Keep a solid defensive bastion on e5 and d6, complete kingside development, and seek counterplay with exd4 or c6/f5.",
        "themes": ["space advantage", "solid central bastion", "cramped dark-squared bishop"],
    },
    {
        "eco": "C42",
        "name": "Petroff Defense",
        "moves_san": ["e4", "e5", "Nf3", "Nf6"],
        "white_plan": "Capture e5 or develop solidly with d4/Nc3 to claim a slight lead in space and active piece play.",
        "black_plan": "Neutralize symmetry cleanly after kicking White's knight with d6, trade down dangerous pieces, and hold solid central parity.",
        "themes": ["symmetrical center", "solid structure", "open e-file"],
    },
    {
        "eco": "C44",
        "name": "Scotch Game",
        "moves_san": ["e4", "e5", "Nf3", "Nc6", "d4"],
        "white_plan": "Open the center immediately with d4 to eliminate Black's central foothold and activate pieces along open files.",
        "black_plan": "Capture on d4 and fight for rapid piece development with Bc5 or Nf6 to pressure White's exposed e4 pawn.",
        "themes": ["early central tension", "open diagonals", "active piece play"],
    },
    {
        "eco": "C45",
        "name": "Scotch Game: Main Line",
        "moves_san": ["e4", "e5", "Nf3", "Nc6", "d4", "exd4", "Nxd4"],
        "white_plan": "Exploit central space on e4 and open diagonals by developing smoothly and targeting weaknesses if Black retreats passively.",
        "black_plan": "Challenge the d4 knight and hit e4 immediately with Nf6 or Bc5, forcing concrete concessions before White consolidates.",
        "themes": ["open center", "e4 vs d4 tension", "dynamic equality"],
    },
    {
        "eco": "C46",
        "name": "Three Knights Opening",
        "moves_san": ["e4", "e5", "Nf3", "Nc6", "Nc3"],
        "white_plan": "Develop calmly toward the center while keeping Bc4, Bb5, or d4 flexible.",
        "black_plan": "Transpose into the Four Knights with Nf6 or break symmetry asymmetrically with Bc5 or g6.",
        "themes": ["classical development", "flexible bishop placement"],
    },
    {
        "eco": "C47",
        "name": "Four Knights Game",
        "moves_san": ["e4", "e5", "Nf3", "Nc6", "Nc3", "Nf6"],
        "white_plan": "Choose between the Spanish pin with Bb5 or a central d4 break to test Black's solid structure.",
        "black_plan": "Match development cleanly with Bb4 or Bc5 and fight for symmetrical balance or an active d5 break.",
        "themes": ["classical symmetry", "central control", "pin tactics"],
    },
    {
        "eco": "C50",
        "name": "Italian Game",
        "moves_san": ["e4", "e5", "Nf3", "Nc6", "Bc4"],
        "white_plan": "Aim the light-squared bishop at f7, castle quickly, and build a central pawn duo with c3 and d4.",
        "black_plan": "Develop harmoniously with Bc5 or Nf6, castle to safety, and counter in the center with d6/a6 or d5.",
        "themes": ["f7 diagonal", "c3-d4 center", "piece harmony"],
    },
    {
        "eco": "C53",
        "name": "Italian Game: Giuoco Piano",
        "moves_san": ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"],
        "white_plan": "Prepare c3 and d4 to claim the center, or play a slower d3 maneuvering game aimed at the kingside.",
        "black_plan": "Develop Nf6 and d6, tuck the bishop safely on b6 or a7 if challenged, and contest the d4 break.",
        "themes": ["central tension", "a7-g1 diagonal", "slow buildup"],
    },
    {
        "eco": "C54",
        "name": "Italian Game: Giuoco Pianissimo",
        "moves_san": ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "c3", "Nf6", "d3"],
        "white_plan": "Protect e4 quietly, transfer the b1-knight via d2 to f1 and g3, and build kingside pressure or a delayed d4 break.",
        "black_plan": "Ensure the c5 bishop has an escape square with a6/a5, castle safely, and strike back with d5 at the right moment.",
        "themes": ["knight maneuvering", "structural balance", "gradual buildup"],
    },
    {
        "eco": "C55",
        "name": "Italian Game: Two Knights Defense",
        "moves_san": ["e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6"],
        "white_plan": "Either play solidly with d3 or test Black's kingside immediately with Ng5 or d4.",
        "black_plan": "Counterattack e4 actively and fight for the initiative with d5, sacrificing a pawn for rapid development if needed.",
        "themes": ["tactical alertness", "d5 counterstrike", "f7 pressure"],
    },
    {
        "eco": "C60",
        "name": "Ruy Lopez",
        "moves_san": ["e4", "e5", "Nf3", "Nc6", "Bb5"],
        "white_plan": "Apply long-term pressure against e5 via c6, castle early, support e4 with Re1, and prepare c3 and d4.",
        "black_plan": "Challenge the b5 bishop with a6 or counterattack e4 with Nf6, fighting for active piece play and central stability.",
        "themes": ["pressure on e5", "long-term maneuvering", "c3-d4 center"],
    },
    {
        "eco": "C65",
        "name": "Ruy Lopez: Berlin Defense",
        "moves_san": ["e4", "e5", "Nf3", "Nc6", "Bb5", "Nf6"],
        "white_plan": "Either protect e4 with d3 for a rich middlegame or castle to steer toward the dynamic Berlin structure.",
        "black_plan": "Counterattack the e4 pawn directly to force concrete simplification and neutralize White's opening initiative.",
        "themes": ["counterattack on e4", "structural endgame imbalance", "solid defense"],
    },
    {
        "eco": "C67",
        "name": "Ruy Lopez: Berlin Defense, Open Variation",
        "moves_san": ["e4", "e5", "Nf3", "Nc6", "Bb5", "Nf6", "O-O", "Nxe4", "d4", "Nd6"],
        "white_plan": "Consider Bxc6 to damage Black's queenside or dxe5 while exploiting Black's uncastled king and central tension.",
        "black_plan": "Complete development quickly after Bxc6 dxc6 or recapture cleanly if the b5 bishop retreats, relying on the bishop pair in the endgame.",
        "themes": ["queenless endgame race", "bishop pair vs kingside pawn majority", "tactical b5-c6 tension"],
    },
    {
        "eco": "C68",
        "name": "Ruy Lopez: Exchange Variation",
        "moves_san": ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Bxc6"],
        "white_plan": "Trade queens to leverage a healthy kingside 4-vs-3 pawn majority while limiting Black's bishop pair.",
        "black_plan": "Keep pieces active on open lines, use the bishop pair boldly, and avoid passive endgame simplifications.",
        "themes": ["doubled c-pawns", "kingside majority vs bishop pair", "endgame conversion"],
    },
    {
        "eco": "C78",
        "name": "Ruy Lopez: Morphy Defense",
        "moves_san": ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O"],
        "white_plan": "Support e4 with Re1, build c3 and d4, and keep the bishop ready on the a2-g8 diagonal.",
        "black_plan": "Choose between the sharp Open Variation with Nxe4 or the Classical Be7 setup with b5 and d6.",
        "themes": ["a2-g8 diagonal", "central buildup", "open vs closed tension"],
    },
    {
        "eco": "C84",
        "name": "Ruy Lopez: Closed Defense",
        "moves_san": ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7"],
        "white_plan": "Play Re1, c3, h3, and d4, maneuvering the queen's knight via d2-f1-g3 toward the kingside.",
        "black_plan": "Push b5, castle, reinforce e5 with d6, and choose between c5 queenside play, d5 Marshall counterplay, or Na5.",
        "themes": ["classic Spanish maneuvering", "c3-d4 tension", "kingside vs queenside plans"],
    },
    {
        "eco": "C88",
        "name": "Ruy Lopez: Closed Main Line",
        "moves_san": ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7", "Re1", "b5", "Bb3"],
        "white_plan": "Consolidate e4 before deciding between c3-d4 or quiet anti-Marshall moves like a4 or h3.",
        "black_plan": "Castle promptly and choose between the solid Chigorin/Breyer setups or an aggressive d5 break.",
        "themes": ["battle for d4", "prophylaxis", "piece regrouping"],
    },

    # --- Semi-Open Games (1.e4 vs ...c5 / ...e6 / ...c6 / ...d5 / ...d6 / ...g6 / ...Nf6) ---
    {
        "eco": "B01",
        "name": "Scandinavian Defense",
        "moves_san": ["e4", "d5"],
        "white_plan": "Capture on d5 and use Nc3 or rapid development to gain tempi against Black's queen or recapture piece.",
        "black_plan": "Activate the light-squared bishop outside the pawn chain before playing e6 and c6 for a rock-solid structure.",
        "themes": ["early central trade", "tempo gain vs solidity", "light-squared bishop activity"],
    },
    {
        "eco": "B02",
        "name": "Alekhine's Defense",
        "moves_san": ["e4", "Nf6"],
        "white_plan": "Advance central pawns deliberately to gain space without overextending them past support.",
        "black_plan": "Provoke White's pawns forward and undermine them later with d6, c5, and Nc6.",
        "themes": ["hypermodern provocation", "overextended center", "pawn breaks with d6 and c5"],
    },
    {
        "eco": "B06",
        "name": "Modern Defense",
        "moves_san": ["e4", "g6"],
        "white_plan": "Claim a broad classical center with d4, develop harmoniously, and challenge Black's fianchettoed bishop.",
        "black_plan": "Fianchetto on g7 and wait to strike White's center at the right moment with c5, d6, or e5.",
        "themes": ["hypermodern control", "long dark diagonal", "delayed central strike"],
    },
    {
        "eco": "B07",
        "name": "Pirc Defense",
        "moves_san": ["e4", "d6", "d4", "Nf6", "Nc3"],
        "white_plan": "Choose between aggressive setups with Be3/f3 or f4, or classical Be2 development to exploit space.",
        "black_plan": "Fianchetto on g7, castle quickly, and undermine White's center with c5 or e5.",
        "themes": ["space vs counterattack", "g7 bishop pressure", "e5/c5 pawn breaks"],
    },
    {
        "eco": "B10",
        "name": "Caro-Kann Defense",
        "moves_san": ["e4", "c6"],
        "white_plan": "Take central space with d4 and seek active piece play before Black finishes queenside development.",
        "black_plan": "Challenge e4 safely with d5 while keeping the light-squared bishop free to develop outside the pawn chain.",
        "themes": ["solid light-square pawn chain", "d5 challenge", "healthy endgame structure"],
    },
    {
        "eco": "B12",
        "name": "Caro-Kann Defense: Advance Variation",
        "moves_san": ["e4", "c6", "d4", "d5", "e5"],
        "white_plan": "Hold the space advantage on e5, target Black's kingside, and restrain Black's c5 break.",
        "black_plan": "Develop the c8-bishop to f5 or g4 before playing e6, then attack White's d4-e5 chain with c5.",
        "themes": ["locked pawn chain", "base attack with c5", "light-squared bishop trade"],
    },
    {
        "eco": "B13",
        "name": "Caro-Kann Defense: Exchange Variation",
        "moves_san": ["e4", "c6", "d4", "d5", "exd5", "cxd5"],
        "white_plan": "Pressure the e-file and c-file or play a Panov c4 attack to test Black's center.",
        "black_plan": "Use the open c-file, develop the c8-bishop cleanly, and target a minority attack on the queenside.",
        "themes": ["Carlsbad-like structure", "open c- and e-files", "minority attack"],
    },
    {
        "eco": "B18",
        "name": "Caro-Kann Defense: Classical Variation",
        "moves_san": ["e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Bf5"],
        "white_plan": "Harass the f5 bishop with Ng3, develop rapidly, and weigh opposite-side castling or kingside pressure.",
        "black_plan": "Tuck the bishop on g6 or trade it cleanly, complete e6/Nd7/Nf6 development, and undermine White's center with c5.",
        "themes": ["central outpost e4", "sound structure", "tactical kingside vs queenside play"],
    },
    {
        "eco": "C00",
        "name": "French Defense",
        "moves_san": ["e4", "e6"],
        "white_plan": "Claim central space with d4 and prepare to restrict Black's light-squared bishop on c8.",
        "black_plan": "Counter in the center immediately with d5 and prepare a timely c5 or f6 break against White's pawn chain.",
        "themes": ["central tension", "pawn chain battles", "problem c8 bishop"],
    },
    {
        "eco": "C02",
        "name": "French Defense: Advance Variation",
        "moves_san": ["e4", "e6", "d4", "d5", "e5"],
        "white_plan": "Support the d4 base firmly with c3 and Nf3 and expand on the kingside.",
        "black_plan": "Strike the d4 pawn chain with c5 and Nc6, adding pressure with Qb6 and later f6.",
        "themes": ["attacking the pawn chain base d4", "kingside space vs queenside counterplay"],
    },
    {
        "eco": "C03",
        "name": "French Defense: Tarrasch Variation",
        "moves_san": ["e4", "e6", "d4", "d5", "Nd2"],
        "white_plan": "Avoid the Bb4 pin, recapture smoothly on c3 or support d4 with c3, and maintain flexible central control.",
        "black_plan": "Break up White's center with c5 or play solidly with Nf6 and c5 to target the d4 square.",
        "themes": ["avoiding the pin", "isolated queen's pawn battles", "c5 break"],
    },
    {
        "eco": "C11",
        "name": "French Defense: Classical Variation",
        "moves_san": ["e4", "e6", "d4", "d5", "Nc3", "Nf6"],
        "white_plan": "Push e5 (Steinitz) to claim kingside space or develop Bg5 to keep tension on e6/f6.",
        "black_plan": "Challenge the e5 wedge with c5 and f6, or meet Bg5 with Be7 and central counterplay.",
        "themes": ["fight for e5", "f6 and c5 breaks", "attack vs counterattack"],
    },
    {
        "eco": "C15",
        "name": "French Defense: Winawer Variation",
        "moves_san": ["e4", "e6", "d4", "d5", "Nc3", "Bb4"],
        "white_plan": "Exploit Black's missing dark-squared bishop on g7/f8 with kingside pressure and Qg4 threats.",
        "black_plan": "Create doubled c-pawns after Bxc3, attack White's queenside structure with c5, and keep the kingside defended.",
        "themes": ["structural imbalance", "dark-square weakness", "sharp double-edged play"],
    },
    {
        "eco": "B20",
        "name": "Sicilian Defense",
        "moves_san": ["e4", "c5"],
        "white_plan": "Either play an Open Sicilian with Nf3 and d4 for rapid attacking development, or pick an anti-Sicilian like c3 or Nc3.",
        "black_plan": "Use the asymmetrical c5 pawn to trade a flank pawn for a center pawn, fight on the half-open c-file, and seek queenside counterplay.",
        "themes": ["asymmetrical pawns", "half-open c-file", "dynamic imbalance"],
    },
    {
        "eco": "B22",
        "name": "Sicilian Defense: Alapin Variation",
        "moves_san": ["e4", "c5", "c3"],
        "white_plan": "Build a classical e4-d4 pawn center immediately and exploit Black's lack of central pawn presence.",
        "black_plan": "Challenge the center directly with Nf6 or d5 so White cannot hold an uncontested central duo.",
        "themes": ["central pawn duo", "early d5 counterstrike", "clear structural plans"],
    },
    {
        "eco": "B23",
        "name": "Sicilian Defense: Closed Sicilian",
        "moves_san": ["e4", "c5", "Nc3"],
        "white_plan": "Control d5 quietly, fianchetto the f1-bishop or develop Be3/f4, and steer toward a kingside pawn storm.",
        "black_plan": "Expand on the queenside with Nc6, g6/Bg7, Rb8, and b5 while targeting the light squares.",
        "themes": ["opposite-wing play", "f4-f5 kingside push", "b5 queenside expansion"],
    },
    {
        "eco": "B30",
        "name": "Sicilian Defense: Rossolimo Variation",
        "moves_san": ["e4", "c5", "Nf3", "Nc6", "Bb5"],
        "white_plan": "Sidestep main-line Open Sicilian theory, threaten to double Black's c-pawns, and build a positional grip with O-O, Re1, and c3.",
        "black_plan": "Choose between g6/e6/Nf6 setups, neutralize the pressure on c6, and leverage the bishop pair if White takes.",
        "themes": ["positional anti-Sicilian", "c6 structure", "c3-d4 vs queenside play"],
    },
    {
        "eco": "B33",
        "name": "Sicilian Defense: Sveshnikov Variation",
        "moves_san": ["e4", "c5", "Nf3", "Nc6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "e5"],
        "white_plan": "Drive the knights, target the backward d6 pawn and the hole on d5, and consolidate piece control.",
        "black_plan": "Accept the d5 outpost in return for dynamic piece play, kingside f5 breaks, and bishop-pair pressure.",
        "themes": ["d5 hole vs dynamic activity", "backward d6 pawn", "f5 counterplay"],
    },
    {
        "eco": "B51",
        "name": "Sicilian Defense: Moscow Variation",
        "moves_san": ["e4", "c5", "Nf3", "d6", "Bb5+"],
        "white_plan": "Trade dark-squared bishops or sidestep deep Najdorf lines, then contest the center with c3/d4 or O-O.",
        "black_plan": "Block cleanly with Bd7 or Nd7 and fight for equality along the c-file and dark squares.",
        "themes": ["solid positional play", "dark-squared bishop exchange", "flexible center"],
    },
    {
        "eco": "B54",
        "name": "Sicilian Defense: Open Sicilian",
        "moves_san": ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3"],
        "white_plan": "Capitalize on the central lead in development and piece space before Black catches up and launches queenside play.",
        "black_plan": "Control the d5/e5 squares, finish development on the c-file, and pick between Najdorf, Dragon, Scheveningen, or Classical structures.",
        "themes": ["lead in development", "half-open c-file", "e4 vs d6 structure"],
    },
    {
        "eco": "B60",
        "name": "Sicilian Defense: Classical Variation",
        "moves_san": ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "Nc6"],
        "white_plan": "Attack with Bg5 (Richter-Rauzer) or Be3/Bc4 while eyeing opposite-side castling and f4/e5 breaks.",
        "black_plan": "Maintain strong central piece activity, counter down the c-file, and prepare e5 or d5 counterstrikes.",
        "themes": ["opposite-side castling", "central piece pressure", "sharp tactical play"],
    },
    {
        "eco": "B70",
        "name": "Sicilian Defense: Dragon Variation",
        "moves_san": ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "g6"],
        "white_plan": "Set up the Yugoslav Attack with Be3, f3, Qd2, O-O-O, and h4-h5 to pry open the kingside.",
        "black_plan": "Use the g7 dragon bishop, the half-open c-file, and tactical exchanges on c3 to attack White's queenside king.",
        "themes": ["opposite-side attacks", "h1-a8 dragon diagonal", "Yugoslav race"],
    },
    {
        "eco": "B80",
        "name": "Sicilian Defense: Scheveningen Variation",
        "moves_san": ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "e6"],
        "white_plan": "Push g4 (Keres Attack) or play Be2/f4 or English Attack setups to crack Black's resilient small center.",
        "black_plan": "Maintain the elastic d6-e6 pawn shield, place rooks on c8/d8, and strike back with b5, d5, or e5.",
        "themes": ["small center flexibility", "kingside storm vs c-file play"],
    },
    {
        "eco": "B90",
        "name": "Sicilian Defense: Najdorf Variation",
        "moves_san": ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6"],
        "white_plan": "Choose aggressive setups like Be3, Bg5, or Bc4 to pressure Black's center and kingside before queenside play erupts.",
        "black_plan": "Guard b5 to prepare b5, Bb7, Nbd7, and a timely e5 or e6 setup with dynamic counterplay on the queenside and center.",
        "themes": ["control of b5", "sharp tactical battleground", "queenside expansion vs kingside attack"],
    },

    # --- Closed & Indian Systems (1.d4) ---
    {
        "eco": "D00",
        "name": "Queen's Pawn Game",
        "moves_san": ["d4", "d5"],
        "white_plan": "Challenge the center with c4 or develop smoothly into a London or Colle setup.",
        "black_plan": "Hold central equality on d5, develop cleanly, and strike back with c5 or e6/c6.",
        "themes": ["closed center", "piece development", "battle for c4 and e4"],
    },
    {
        "eco": "D02",
        "name": "London System",
        "moves_san": ["d4", "d5", "Nf3", "Nf6", "Bf4"],
        "white_plan": "Reinforce d4 with the c3-e3 triangle, plant a knight on e5, and aim for a smooth kingside initiative.",
        "black_plan": "Challenge the d4 center with c5 and Qb6 or trade off White's active dark-squared bishop with Bd6.",
        "themes": ["solid pyramid structure", "e5 outpost", "c5 counterplay"],
    },
    {
        "eco": "D05",
        "name": "Colle System",
        "moves_san": ["d4", "d5", "Nf3", "Nf6", "e3"],
        "white_plan": "Develop smoothly with Bd3, Nbd2, c3, and O-O before unleashing the central e4 pawn break.",
        "black_plan": "Develop the c8-bishop actively, contest e4, and push c5 to challenge White's center.",
        "themes": ["preparatory e4 break", "king safety", "bishop-knight coordination"],
    },
    {
        "eco": "D06",
        "name": "Queen's Gambit",
        "moves_san": ["d4", "d5", "c4"],
        "white_plan": "Pressure Black's d5 pawn with a flank pawn to gain central control and open lines for the pieces.",
        "black_plan": "Support d5 with e6 (QGD) or c6 (Slav), or temporarily capture on c4 for free piece development.",
        "themes": ["pressure on d5", "fight for e4", "queenside space"],
    },
    {
        "eco": "D10",
        "name": "Slav Defense",
        "moves_san": ["d4", "d5", "c4", "c6"],
        "white_plan": "Keep pressure on d5, develop Nc3 and Nf3, and target a space edge if Black plays passively.",
        "black_plan": "Defend d5 without blocking the c8-bishop, then solve development with Bf5/Bg4 or dxc4 and b5.",
        "themes": ["free c8-bishop", "rock-solid d5", "c5/e5 break"],
    },
    {
        "eco": "D20",
        "name": "Queen's Gambit Accepted",
        "moves_san": ["d4", "d5", "c4", "dxc4"],
        "white_plan": "Reclaim c4 cleanly while building a powerful e4-d4 pawn center and brisk piece activity.",
        "black_plan": "Surrender the center temporarily in favor of rapid development, an e6/a6/c5 break, and balanced queenside activity.",
        "themes": ["central space vs rapid development", "c5 break", "open lines"],
    },
    {
        "eco": "D30",
        "name": "Queen's Gambit Declined",
        "moves_san": ["d4", "d5", "c4", "e6"],
        "white_plan": "Build central pressure on d5 with Nc3 and Bg5, or shift to an Exchange Structure with a minority attack.",
        "black_plan": "Hold the d5 stronghold firmly, castle quickly, and seek freeing pawn breaks with c5 or e5.",
        "themes": ["battle for d5 and e4", "problem c8-bishop", "freeing c5 break"],
    },
    {
        "eco": "D35",
        "name": "Queen's Gambit Declined: Exchange Variation",
        "moves_san": ["d4", "d5", "c4", "e6", "Nc3", "Nf6", "cxd5", "exd5"],
        "white_plan": "Launch a queenside minority attack (b4-b5) or pursue a central e3-f3-e4 plan.",
        "black_plan": "Activate pieces toward e4 and the kingside, trade off the light-squared bishop, and neutralize queenside weaknesses.",
        "themes": ["Carlsbad pawn structure", "minority attack vs kingside play"],
    },
    {
        "eco": "D37",
        "name": "Queen's Gambit Declined: Classical Variation",
        "moves_san": ["d4", "d5", "c4", "e6", "Nc3", "Nf6", "Nf3"],
        "white_plan": "Increase central pressure with Bf4 or Bg5, castle early, and contest the e4 and c5 squares.",
        "black_plan": "Develop Be7, O-O, and Nbd7 or c5 to keep equal central footing.",
        "themes": ["classical piece coordination", "central tension", "c5 counterplay"],
    },
    {
        "eco": "D37",
        "name": "Queen's Gambit Declined: Three Knights",
        "moves_san": ["d4", "d5", "c4", "e6", "Nf3", "Nf6"],
        "white_plan": "Develop Nc3 or play g3 toward a Catalan, keeping flexible central pressure against d5.",
        "black_plan": "Hold d5 solidly, prepare Be7 and O-O, and choose between c5 or Nbd7/c6 counterplay.",
        "themes": ["flexible QGD vs Catalan move orders", "battle for d5 and e4", "classical development"],
    },
    {
        "eco": "D43",
        "name": "Semi-Slav Defense",
        "moves_san": ["d4", "d5", "c4", "c6", "Nf3", "Nf6", "Nc3", "e6"],
        "white_plan": "Choose between sharp central play with Bg5 or solid e3 setups to challenge Black's compact structure.",
        "black_plan": "Hold d5 securely, wait to take on c4, and break out dynamically with b5, Bb7, and c5.",
        "themes": ["triangle structure", "dxc4 + b5 counterplay", "rich central tension"],
    },
    {
        "eco": "D85",
        "name": "Grünfeld Defense",
        "moves_san": ["d4", "Nf6", "c4", "g6", "Nc3", "d5"],
        "white_plan": "Build a big e4-d4 center after cxd5 Nxd5 and safeguard it while pushing for central dominance.",
        "black_plan": "Target White's broad pawn center ruthlessly using the g7 bishop, c5 strikes, and rapid piece pressure.",
        "themes": ["classical center vs hypermodern pressure", "c5 break", "long dark diagonal"],
    },
    {
        "eco": "E00",
        "name": "Catalan Opening",
        "moves_san": ["d4", "Nf6", "c4", "e6", "g3"],
        "white_plan": "Place the light-squared bishop on g2 to exert persistent long-diagonal pressure against Black's queenside.",
        "black_plan": "Reinforce d5 solidly or snatch c4 selectively, striving to neutralize the g2 bishop with c5 or b6/Bb7.",
        "themes": ["Catalan bishop on g2", "long-term queenside pressure", "c4/d5 tension"],
    },
    {
        "eco": "E11",
        "name": "Bogo-Indian Defense",
        "moves_san": ["d4", "Nf6", "c4", "e6", "Nf3", "Bb4+"],
        "white_plan": "Retain the bishop pair if Bd2 is played or claim space in the center with a3/c5 setups.",
        "black_plan": "Trade dark-squared bishops cleanly, control e4 with d6/e5 or d5, and construct a flexible dark-square shell.",
        "themes": ["dark-square control", "flexible pawn structure", "fight for e4"],
    },
    {
        "eco": "E12",
        "name": "Queen's Indian Defense",
        "moves_san": ["d4", "Nf6", "c4", "e6", "Nf3", "b6"],
        "white_plan": "Contest the a8-h1 diagonal with g3-Bg2 or a3 and Nc3 to build central presence.",
        "black_plan": "Control the crucial e4 and d5 squares with Bb7, Bb4/Be7, and active piece placement.",
        "themes": ["control of e4", "fianchetto duel", "hypermodern strategy"],
    },
    {
        "eco": "E20",
        "name": "Nimzo-Indian Defense",
        "moves_san": ["d4", "Nf6", "c4", "e6", "Nc3", "Bb4"],
        "white_plan": "Resolve the pin on c3, build a strong central pawn center, or seek the bishop pair cleanly.",
        "black_plan": "Dominate the e4 square, damage White's queenside pawn structure if allowed, and counter with c5 or d5.",
        "themes": ["pin on c3", "control of e4", "structural asymmetry"],
    },
    {
        "eco": "E60",
        "name": "King's Indian Defense",
        "moves_san": ["d4", "Nf6", "c4", "g6"],
        "white_plan": "Claim central space with e4 and Nc3, preparing queenside expansion with c5.",
        "black_plan": "Castle quickly after Bg7 and d6, then counterattack the center and kingside with e5 or c5.",
        "themes": ["space vs counterattack", "locked center races", "e5 and f5 breaks"],
    },
    {
        "eco": "E90",
        "name": "King's Indian Defense: Classical Variation",
        "moves_san": ["d4", "Nf6", "c4", "g6", "Nc3", "Bg7", "e4", "d6", "Nf3", "O-O"],
        "white_plan": "Push on the queenside with b4 and c5 once the center closes with d5, targeting Black's queenside.",
        "black_plan": "Play e5 and then launch a kingside storm with f5-f4 and g5-g4 against White's castled king.",
        "themes": ["opposite-wing pawn storms", "c5 vs f5 race", "locked central chain"],
    },
    {
        "eco": "A45",
        "name": "Trompowsky Attack",
        "moves_san": ["d4", "Nf6", "Bg5"],
        "white_plan": "Sidestep Indian theory, challenge the f6 knight immediately, and steer toward sharp imbalances.",
        "black_plan": "Choose between solid e6/d5 play or aggressive Ne4/c5 strikes to exploit White's early bishop foray.",
        "themes": ["early bishop pin/trade", "sidestepping mainlines", "structural imbalances"],
    },
    {
        "eco": "A57",
        "name": "Benko Gambit",
        "moves_san": ["d4", "Nf6", "c4", "c5", "d5", "b5"],
        "white_plan": "Absorb queenside pressure carefully while pushing through the center with e4 and f4.",
        "black_plan": "Open the a- and b-files for long-term rook and g7-bishop pressure in exchange for a pawn.",
        "themes": ["long-term queenside pressure", "half-open a/b files", "endgame compensation"],
    },
    {
        "eco": "A60",
        "name": "Benoni Defense",
        "moves_san": ["d4", "Nf6", "c4", "c5", "d5"],
        "white_plan": "Capitalize on the central pawn majority and prepare a sharp central e4-e5 break.",
        "black_plan": "Expand on the queenside with a6-b5, mobilize the g7 dragon bishop, and pressure e4.",
        "themes": ["asymmetrical pawn majorities", "e5 vs b5 breaks", "dynamic imbalance"],
    },
    {
        "eco": "A80",
        "name": "Dutch Defense",
        "moves_san": ["d4", "f5"],
        "white_plan": "Exploit Black's weakened e8-h5 diagonal and e5/e6 squares with smooth g3/Bg2 or Nc3/Bg5 development.",
        "black_plan": "Fight for the e4 square and build a kingside attack via Leningrad g6 or Stonewall d5/e6 setups.",
        "themes": ["control of e4", "kingside imbalance", "weakened dark squares"],
    },

    # --- Flank Openings (1.c4 / 1.Nf3 / 1.f4) ---
    {
        "eco": "A02",
        "name": "Bird's Opening",
        "moves_san": ["f4"],
        "white_plan": "Clamp down on the e5 square, fianchetto the queenside bishop to b2, and build kingside attacking chances.",
        "black_plan": "Challenge the center promptly with d5 or strike boldly with From's Gambit (e5).",
        "themes": ["control of e5", "b2-g7 diagonal", "kingside initiative"],
    },
    {
        "eco": "A04",
        "name": "Réti Opening",
        "moves_san": ["Nf3", "d5"],
        "white_plan": "Attack Black's center from the flanks with c4 and g3-Bg2 rather than occupying it immediately.",
        "black_plan": "Maintain central stability with c6/e6 or grab central space cleanly with Nc6/Bf5.",
        "themes": ["hypermodern flank pressure", "transpositional flexibility", "control over e5 and d5"],
    },
    {
        "eco": "A10",
        "name": "English Opening",
        "moves_san": ["c4"],
        "white_plan": "Exert early influence over d5 while keeping central d3/d4 and kingside g3 setups highly flexible.",
        "black_plan": "Meet c4 ambitiously with e5 (Reversed Sicilian) or symmetrically with c5/e6/Nf6.",
        "themes": ["control of d5", "flexible move orders", "queenside c-file pressure"],
    },
    {
        "eco": "A20",
        "name": "English Opening: Reversed Sicilian",
        "moves_san": ["c4", "e5"],
        "white_plan": "Play a Sicilian setup with an extra tempo, eyeing b4 queenside expansion and d3/e3/g3 flexibility.",
        "black_plan": "Develop smoothly toward d5 and f5, using the space gained on e5 for active piece play.",
        "themes": ["extra-tempo Sicilian", "battle for d4 and d5", "queenside vs kingside breaks"],
    },
    {
        "eco": "A30",
        "name": "English Opening: Symmetrical Variation",
        "moves_san": ["c4", "c5"],
        "white_plan": "Contest central squares around d4/d5 with Nf3, g3, and Nc3, aiming for a subtle queenside edge.",
        "black_plan": "Mirror flexibility cleanly, fight for d4, and choose between d5 breaks or Hedgehog structures.",
        "themes": ["symmetrical tension", "battle for d4 and d5", "long-term positional maneuvering"],
    },
]


_FEN_TO_OPENING: Optional[Dict[str, Tuple[int, Dict[str, Any]]]] = None


def _norm_fen(board: chess.Board) -> str:
    """Normalized 4-field FEN key matching transposition independently of move counters."""
    parts = board.fen().split()
    return " ".join(parts[:4])


def _get_opening_index() -> Dict[str, Tuple[int, Dict[str, Any]]]:
    """Lazily builds a normalized-FEN lookup table preferring deeper/more specific lines."""
    global _FEN_TO_OPENING
    if _FEN_TO_OPENING is not None:
        return _FEN_TO_OPENING

    index: Dict[str, Tuple[int, Dict[str, Any]]] = {}
    for entry in OPENING_BOOK_KNOWLEDGE:
        b = chess.Board()
        for san in entry["moves_san"]:
            mv = b.parse_san(san)
            b.push(mv)
        key = _norm_fen(b)
        depth = len(entry["moves_san"])
        prev = index.get(key)
        if prev is None or depth >= prev[0]:
            index[key] = (depth, entry)
    _FEN_TO_OPENING = index
    return index


def identify_opening(
    board: chess.Board,
    root_fen: Optional[str] = None,
    moves_uci: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Identifies the opening for `board` via exact/transposition match, or by
    walking back from the move sequence `(root_fen, moves_uci)` to find the
    deepest known opening ancestor.
    """
    if board.fullmove_number > 16:
        return None

    index = _get_opening_index()

    # Direct transposition / exact board match first
    direct = index.get(_norm_fen(board))
    if direct is not None:
        _, entry = direct
        return dict(entry)

    # Walk game history from root_fen + moves_uci if available (handles slight
    # move-order extensions just past a known mainline tabiya).
    if moves_uci:
        try:
            walk = chess.Board(root_fen) if root_fen else chess.Board()
            target_norm = _norm_fen(board)
            best_entry: Optional[Dict[str, Any]] = None
            best_depth = -1

            chk = index.get(_norm_fen(walk))
            if chk is not None:
                best_depth, best_entry = chk

            for uci in moves_uci:
                mv = chess.Move.from_uci(uci)
                if mv not in walk.legal_moves:
                    break
                walk.push(mv)
                chk = index.get(_norm_fen(walk))
                if chk is not None and chk[0] >= best_depth:
                    best_depth, best_entry = chk
                if _norm_fen(walk) == target_norm:
                    break

            if best_entry is not None:
                return dict(best_entry)
        except Exception:
            pass

    return None


def describe_opening_move_purpose(board_before: chess.Board, move: chess.Move) -> str:
    """
    Returns a general chess-principle reason for an early opening move
    (first 12 full moves), independent of specific engine lines.
    """
    if board_before.fullmove_number > 12 or move not in board_before.legal_moves:
        return ""

    piece = board_before.piece_at(move.from_square)
    if piece is None:
        return ""

    file_idx = chess.square_file(move.to_square)
    rank_idx = chess.square_rank(move.to_square)
    to_name = chess.square_name(move.to_square)

    if board_before.is_castling(move):
        return "tucks the king into safety away from central tension and brings a rook toward the center"

    if piece.piece_type == chess.PAWN:
        if to_name in ("e4", "d4", "e5", "d5"):
            return f"claims central space on {to_name} and opens diagonals for piece development"
        if to_name in ("c4", "c5", "c3", "c6", "e3", "e6", "d3", "d6", "f4", "f5"):
            return "supports central control and opens lines for harmonious piece development"
        if to_name in ("g3", "b3", "g6", "b6"):
            return "prepares a bishop fianchetto to exert long-diagonal influence over the center"
        if to_name in ("a3", "h3", "a6", "h6"):
            return "provides prophylaxis against bishop pins or knight jumps on the flank"
        return "adjusts the pawn structure to support piece coordination"

    if piece.piece_type == chess.KNIGHT:
        if file_idx in (2, 3, 4, 5) and rank_idx in (1, 2, 5, 6):
            return "develops a knight toward the center and strengthens control over the key central squares"
        return "brings a knight into active play to assist central control"

    if piece.piece_type == chess.BISHOP:
        if to_name in ("g2", "b2", "g7", "b7"):
            return f"completes the fianchetto on {to_name} to pressure the long diagonal across the center"
        return f"develops a bishop to an active diagonal via {to_name} and clears the back rank for castling"

    if piece.piece_type == chess.ROOK:
        if file_idx in (2, 3, 4, 5):
            return "centralizes a rook onto an important file to support central pawns and future breaks"
        return "activates a rook to connect coordination with the rest of the pieces"

    if piece.piece_type == chess.QUEEN:
        return "connects the back rank cleanly and reinforces central or queenside squares without overexposing the queen"

    return "improves king safety and overall piece coordination"


def probe_book_options(
    book: Any,
    board: chess.Board,
    move: Optional[chess.Move] = None,
) -> Dict[str, Any]:
    """
    Safely inspects the loaded Polyglot opening book for all legal book entries at `board`.
    Returns top weighted alternatives (up to 5) and whether `move` is in the book.
    """
    alternatives: List[str] = []
    seen_ucis = set()

    reader = getattr(book, "reader", None) if book is not None else None
    if reader is not None:
        try:
            entries = list(reader.find_all(board))
            entries.sort(key=lambda e: getattr(e, "weight", 0), reverse=True)
            for entry in entries:
                mv = getattr(entry, "move", None)
                if mv is not None and mv in board.legal_moves and mv.uci() not in seen_ucis:
                    seen_ucis.add(mv.uci())
                    alternatives.append(board.san(mv))
                    if len(alternatives) >= 5:
                        break
        except Exception:
            pass

    if not alternatives and book is not None and hasattr(book, "get_book_move"):
        try:
            mv = book.get_book_move(board)
            if mv is not None and mv in board.legal_moves:
                seen_ucis.add(mv.uci())
                alternatives.append(board.san(mv))
        except Exception:
            pass

    move_in_book = bool(move is not None and move.uci() in seen_ucis)
    return {
        "in_book": bool(alternatives),
        "move_in_book": move_in_book,
        "book_top_move": alternatives[0] if alternatives else None,
        "book_alternatives": alternatives,
    }
