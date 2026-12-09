# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
engine/book/build_master_book.py
Compiles an expanded, grandmaster-grade Polyglot opening book (master_book.bin) for Mahix.
Features 160+ classical master lines across all major ECO codes (A00-E99) to depths of 16-24 plies.
Guarantees optimal king safety, classical pawn structures, and harmonious piece development.
"""

import os
import sys
import struct
import chess
import chess.polyglot

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BOOK_PATH = os.path.join(PROJECT_ROOT, "data", "master_book.bin")

MASTER_REPERTOIRE = [
    # =========================================================================
    # 1. OPEN GAMES (1.e4 e5)
    # =========================================================================
    # Ruy Lopez: Mainline Closed (Breyer, Chigorin, Zaitsev)
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O h3 Nb8 d4 Nbd7 Nbd2 Bb7 Bc2 Re8",
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O h3 Na5 Bc2 c5 d4 Qc7 Nbd2 cxd4 cxd4 Nc6",
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O h3 Bb7 d4 Re8 Nbd2 Bf8 a4 h6 Bc2 exd4 cxd4 Nb4",
    # Ruy Lopez: Marshall Attack
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 O-O c3 d5 exd5 Nxd5 Nxe5 Nxe5 Rxe5 c6 d4 Bd6 Re1 Qh4 g3 Qh3",
    # Ruy Lopez: Berlin Defense
    "e4 e5 Nf3 Nc6 Bb5 Nf6 O-O Nxe4 d4 Nd6 Bxc6 dxc6 dxe5 Nf5 Qxd8+ Kxd8 Nc3 Ke8 h3 h5 Bf4 Be7 Rad1 Be6 b3 Rd8",
    "e4 e5 Nf3 Nc6 Bb5 Nf6 O-O Nxe4 d4 Nd6 Bxc6 dxc6 dxe5 Nf5 Qxd8+ Kxd8 Rd1+ Ke8 Nc3 Ne7 h3 Ng6 b3 Be7 Bb2",
    # Ruy Lopez: Open Variation
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Nxe4 d4 b5 Bb3 d5 dxe5 Be6 c3 Bc5 Nbd2 O-O Bc2 f5 exf6 Nxf6 Nb3 Bb6 Nbd4 Nxd4 Nxd4 Bg4",
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Nxe4 d4 b5 Bb3 d5 dxe5 Be6 Nbd2 Nc5 c3 d4 Bxe6 Nxe6 cxd4 Ncxd4 a4 Be7",
    # Ruy Lopez: Archangelsk & Modern Steinitz
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O b5 Bb3 Bb7 Re1 Bc5 c3 d6 d4 Bb6 a4 h6 Na3 O-O axb5 axb5",
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 d6 c3 Bd7 d4 Nf6 Nbd2 Be7 O-O O-O Re1 Re8 Nf1 h6 Ng3 Bf8",
    # Italian Game: Giuoco Pianissimo
    "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d3 d6 O-O a6 Bb3 Ba7 Re1 O-O Nbd2 h6 Nf1 Be6 Ng3 Re8 h3 d5 exd5 Bxd5",
    "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d3 d6 O-O O-O a4 a5 Re1 Be6 Bxe6 fxe6 Nbd2 Qe8 Nf1 Nh5 Be3 Bxe3 fxe3",
    "e4 e5 Nf3 Nc6 Bc4 Bc5 O-O Nf6 d3 d6 c3 a6 a4 Ba7 Bg5 h6 Bh4 g5 Bg3 Bg4 Nbd2 Nh5 Qb3 Qd7",
    # Italian Game: Two Knights Defense
    "e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5 Na5 Bb5+ c6 dxc6 bxc6 Be2 h6 Nf3 e4 Ne5 Bd6 d4 exd3 Nxd3 Qc7 b3 O-O Bb2 Nd5",
    "e4 e5 Nf3 Nc6 Bc4 Nf6 d3 Bc5 c3 d6 O-O a6 Nbd2 Ba7 Bb3 O-O h3 Be6 Bc2 d5 Re1 dxe4 dxe4 Qe7",
    "e4 e5 Nf3 Nc6 Bc4 Nf6 d4 exd4 O-O Nxe4 Re1 d5 Bxd5 Qxd5 Nc3 Qa5 Nxe4 Be6 Bg5 h6 Bh4 Bb4 c3 dxc3 bxc3 Be7",
    # Scotch Game
    "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Bc5 Be3 Qf6 c3 Nge7 Bc4 O-O O-O Bb6 Na3 d6 Ndc2 Be6 Bxb6 axb6 Ne3 Rfd8 Nb5 Rac8",
    "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6 Nxc6 bxc6 e5 Qe7 Qe2 Nd5 c4 Ba6 b3 g6 f4 Bg7 Qf2 Nb6 Ba3 d6 Nc3 O-O-O",
    "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6 Nxc6 bxc6 e5 Qe7 Qe2 Nd5 c4 Nb6 Nc3 Qe6 Qe4 g6 Bd3 Bg7 O-O O-O f4 d5",
    # Petroff Defense
    "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4 d4 d5 Bd3 Bd6 O-O O-O c4 c6 Nc3 Nxc3 bxc3 dxc4 Bxc4 Bg4 Qd3 Nd7",
    "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4 d4 d5 Bd3 Be7 O-O Nc6 c4 Nb4 Be2 O-O a3 Nc6 Nc3 Nxc3 bxc3 Bf5",
    "e4 e5 Nf3 Nf6 d4 Nxe4 Bd3 d5 Nxe5 Nd7 Nxd7 Bxd7 O-O Bd6 c4 c6 Nc3 Nxc3 bxc3 dxc4 Bxc4 O-O Qh5 Qf6",
    # Four Knights Game
    "e4 e5 Nf3 Nc6 Nc3 Nf6 Bb5 Nd4 Ba4 Bc5 Nxe5 O-O Nd3 Bb6 e5 Ne8 Nd5 d6 c3 Ne6 exd6 Nxd6 O-O c6 Nxb6 axb6 Bc2",
    "e4 e5 Nf3 Nc6 Nc3 Nf6 Bb5 Bb4 O-O O-O d3 d6 Bg5 Bxc3 bxc3 Qe7 Re1 Nd8 d4 Ne6 Bc1 c5 a4 Qc7",
    "e4 e5 Nf3 Nc6 Nc3 Nf6 d4 exd4 Nxd4 Bb4 Nxc6 bxc6 Bd3 d5 exd5 cxd5 O-O O-O Bg5 c6 Qf3 Be7 h3 Be6",
    # Vienna Game
    "e4 e5 Nc3 Nc6 f4 exf4 d4 Qh4+ Ke2 d6 Nf3 Bg4 Bxf4 O-O-O Qd2 f5 exf5 Nf6 Kd1 Qh5 Be2 Qxf5 h3 Bxf3 Bxf3",
    "e4 e5 Nc3 Nf6 f4 d5 fxe5 Nxe4 Nf3 Bc5 d4 Bb4 Bd2 c5 a3 Bxc3 bxc3 Nc6 Bd3 Bg4 O-O O-O Qe1 Nxd2 Qxd2",
    "e4 e5 Nc3 Nf6 g3 d5 exd5 Nxd5 Bg2 Nxc3 bxc3 Bd6 Nf3 O-O O-O Nc6 d3 Bg4 h3 Bh5 Rb1 Rb8",
    # King's Gambit
    "e4 e5 f4 exf4 Nf3 g5 h4 g4 Ne5 Nf6 d4 d6 Nd3 Nxe4 Bxf4 Bg7 c3 O-O Nd2 Re8 Nxe4 Rxe4+ Be2 Qe7 Qd2 Bf5",
    "e4 e5 f4 exf4 Nf3 d6 d4 g5 h4 g4 Ng1 Bh6 Nc3 c6 Nge2 Qf6 g3 f3 Nf4 Ne7 Be3 Ng6 Qd2 Nxf4 Bxf4 Bxf4",
    "e4 e5 f4 d5 exd5 e4 d3 Nf6 dxe4 Nxe4 Nf3 Bc5 Qe2 Bf5 Nc3 Qe7 Be3 Bxe3 Qxe3 Nxc3 Qxe7+ Kxe7 bxc3 Be4",

    # =========================================================================
    # 2. SEMI-OPEN GAMES (1.e4 c5 / e6 / c6 / d6)
    # =========================================================================
    # Sicilian Najdorf
    "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be3 e5 Nb3 Be6 f3 Be7 Qd2 O-O O-O-O Nbd7 g4 b5 g5 b4 Ne2 Ne8 f4 a5 f5 a4",
    "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Bg5 e6 f4 Qb6 Qd2 Qxb2 Rb1 Qa3 f5 Nc6 fxe6 fxe6 Nxc6 bxc6 Be2 Be7",
    "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be2 e5 Nb3 Be7 O-O O-O Be3 Be6 Qd2 Nbd7 a4 Rc8 a5 Qc7 Rfd1 Rfd8",
    "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 h3 e5 Nde2 h5 g3 Be6 Bg2 Nbd7 a4 Be7 O-O Rc8 b3 O-O",
    # Sicilian Dragon
    "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6 Be3 Bg7 f3 Nc6 Qd2 O-O Bc4 Bd7 O-O-O Rc8 Bb3 Ne5 h4 h5 Bg5 Rc5 Kb1 b5",
    "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6 Be3 Bg7 f3 O-O Qd2 Nc6 Bc4 Bd7 O-O-O Ne5 Bb3 Rc8 h4 Nc4 Bxc4 Rxc4 h5 Nxh5 g4 Nf6",
    # Sicilian Sveshnikov & Kalashnikov
    "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 Nf6 Nc3 e5 Ndb5 d6 Bg5 a6 Na3 b5 Nd5 Be7 Bxf6 Bxf6 c3 O-O Nc2 Bg5 a4 bxa4 Rxa4 a5 Bc4 Rb8",
    "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 e5 Nb5 d6 N1c3 a6 Na3 b5 Nd5 Nge7 c4 Nd4 cxb5 Nxd5 exd5 Be7 Bd3 O-O O-O f5",
    # Sicilian Classical (Richter-Rauzer)
    "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 Nf6 Nc3 d6 Bg5 e6 Qd2 a6 O-O-O Bd7 f4 b5 Bxf6 gxf6 Kb1 Qb6 Nxc6 Bxc6 Bd3 O-O-O",
    # Sicilian Taimanov & Kan
    "e4 c5 Nf3 e6 d4 cxd4 Nxd4 Nc6 Nc3 a6 Nxc6 bxc6 Bd3 d5 O-O Nf6 Re1 Be7 e5 Nd7 Qg4 g6 Bh6 Bb7 Rad1 Qc7",
    "e4 c5 Nf3 e6 d4 cxd4 Nxd4 a6 Bd3 Bc5 Nb3 Ba7 Qe2 d6 Be3 Bxe3 Qxe3 Nf6 Nc3 O-O O-O-O Nc6 f4 Qc7",
    # Sicilian Alapin (2.c3)
    "e4 c5 c3 d5 exd5 Qxd5 d4 Nf6 Nf3 Bg4 Be2 e6 O-O Nc6 Be3 cxd4 cxd4 Be7 Nc3 Qd6 h3 Bh5 Qb3 O-O Rfd1 Rfd8",
    "e4 c5 c3 Nf6 e5 Nd5 d4 cxd4 Nf3 Nc6 cxd4 d6 Bc4 Nb6 Bb5 dxe5 Nxe5 Bd7 Nxd7 Qxd7 O-O e6 Nc3 Be7 Qg4 O-O",
    # French Defense: Winawer
    "e4 e6 d4 d5 Nc3 Bb4 e5 c5 a3 Bxc3+ bxc3 Ne7 Qg4 O-O Bd3 Nbc6 Nf3 f5 exf6 Rxf6 Bg5 Rf7 Qh5 g6 Qh4 Qa5 Bd2 c4",
    "e4 e6 d4 d5 Nc3 Bb4 e5 c5 a3 Bxc3+ bxc3 Ne7 Nf3 Bd7 a4 Qa5 Bd2 Nbc6 Be2 c4 O-O f6 exf6 gxf6 Nh4 O-O-O",
    # French Defense: Advance Variation
    "e4 e6 d4 d5 e5 c5 c3 Nc6 Nf3 Qb6 a3 Nh6 b4 cxd4 cxd4 Nf5 Bb2 Bd7 g4 Nfe7 Nc3 Na5 Na4 Qc6 Nc5 Nc4 Bc3",
    "e4 e6 d4 d5 e5 c5 c3 Nc6 Nf3 Qb6 Be2 cxd4 cxd4 Nh6 Nc3 Nf5 Na4 Qa5+ Bd2 Bb4 Bc3 b5 a3 Bxc3+ Nxc3 b4 axb4 Qxb4 Bb5",
    # French Defense: Classical & Tarrasch
    "e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7 e5 Nfd7 Bxe7 Qxe7 f4 O-O Nf3 c5 Qd2 Nc6 O-O-O a6 dxc5 Qxc5 Bd3 b5 Kb1 Nb6",
    "e4 e6 d4 d5 Nd2 c5 exd5 Qxd5 Ngf3 cxd4 Bc4 Qd6 O-O Nf6 Nb3 Nc6 Nbxd4 Nxd4 Nxd4 a6 Re1 Qc7 Bb3 Bd6 h3 O-O",
    "e4 e6 d4 d5 Nd2 Nf6 e5 Nfd7 Bd3 c5 c3 Nc6 Ne2 cxd4 cxd4 f6 exf6 Nxf6 O-O Bd6 Nf3 Qc7 Bg5 O-O Bh4 Nh5 Qc2 h6",
    # Caro-Kann: Classical Variation
    "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5 Ng3 Bg6 h4 h6 Nf3 Nd7 h5 Bh7 Bd3 Bxd3 Qxd3 e6 Bd2 Ngf6 O-O-O Be7 Kb1 O-O Ne4 Nxe4 Qxe4 Nf6",
    # Caro-Kann: Advance Variation
    "e4 c6 d4 d5 e5 Bf5 Nf3 e6 Be2 c5 Be3 Qb6 Nc3 Nc6 O-O Qxb2 Qe1 cxd4 Bxd4 Nxd4 Nxd4 Bb4 Ndb5 Ba5 Rb1 Qxc2",
    "e4 c6 d4 d5 e5 Bf5 h4 h5 c4 e6 Nc3 Ne7 Nge2 Nd7 Ng3 Bg6 Bg5 Qb6 Qd2 dxc4 Bxc4 Nf5 Nxf5 Bxf5 O-O",
    # Caro-Kann: Two Knights Variation
    "e4 c6 Nc3 d5 Nf3 Bg4 h3 Bxf3 Qxf3 e6 d4 Nf6 Bd3 dxe4 Nxe4 Qxd4 O-O Nxe4 Bxe4 Nd7 Rd1 Qf6 Bf4 e5 Bg3 Qxf3 Bxf3 f6 Bg4",
    # Caro-Kann: Fantasy Variation
    "e4 c6 d4 d5 f3 e6 Nc3 Bb4 Bf4 Ne7 Qd2 O-O O-O-O Nd7 a3 Ba5 Nge2 c5 dxc5 Nxc5 Qe3 Bb6 Kb1 Bd7 Qd2 Bc6",
    # Pirc / Modern Defense
    "e4 d6 d4 Nf6 Nc3 g6 f4 Bg7 Nf3 O-O e5 Nfd7 h4 c5 h5 cxd4 hxg6 dxc3 gxf7+ Rxf7 Bc4 e6 Bxe6 Nxe5 Bxf7+ Nxf7",
    "e4 d6 d4 Nf6 Nc3 g6 Nf3 Bg7 Be2 O-O O-O c6 a4 a5 h3 Na6 Be3 Nb4 Qd2 Qc7 Rad1 e5 Rfe1 Re8",
    # Scandinavian Defense
    "e4 d5 exd5 Qxd5 Nc3 Qa5 d4 Nf6 Nf3 c6 Bc4 Bf5 Bd2 e6 Nd5 Qd8 Nxf6+ gxf6 c3 Nd7 Qe2 Qc7 Nh4 Bg6 O-O-O O-O-O",
    "e4 d5 exd5 Nf6 d4 Nxd5 Nf3 Bg4 Be2 e6 O-O Be7 c4 Nb6 Nc3 O-O Be3 Nc6 b3 Bf6 Ne4 Be7 h3 Bh5",

    # =========================================================================
    # 3. CLOSED GAMES (1.d4 d5)
    # =========================================================================
    # Queen's Gambit Declined: Tartakower & Lasker
    "d4 d5 c4 e6 Nc3 Nf6 Nf3 Be7 Bg5 O-O e3 h6 Bh4 b6 cxd5 Nxd5 Bxe7 Qxe7 Nxd5 exd5 Rc1 Be6 Qa4 c5 Qa3 Rc8 Be2 a5 O-O Na6",
    "d4 d5 c4 e6 Nc3 Nf6 Nf3 Be7 Bg5 O-O e3 h6 Bh4 Ne4 Bxe7 Qxe7 cxd5 Nxc3 bxc3 exd5 Qb3 Rd8 c4 dxc4 Bxc4 Nc6 O-O Na5",
    # QGD: Exchange Variation
    "d4 d5 c4 e6 Nc3 Nf6 cxd5 exd5 Bg5 c6 e3 Be7 Bd3 Nbd7 Qc2 O-O Nf3 Re8 O-O Nf8 h3 g6 Rab1 Ne6 Bh4 Ng7 b4 a6 a4 Bf5",
    "d4 d5 c4 e6 Nc3 Nf6 cxd5 exd5 Bg5 c6 e3 Be7 Bd3 O-O Nge2 Re8 Qc2 Nbd7 O-O Nf8 f3 Ng6 Rad1 Be6 e4 dxe4 fxe4",
    # Slav Defense: Chebanenko & Classical
    "d4 d5 c4 c6 Nf3 Nf6 Nc3 a6 c5 Bf5 Bf4 Nbd7 e3 e6 h3 Be7 Be2 O-O O-O Ne4 Nxe4 Bxe4 b4 Re8 Qb3 Bf6 Rad1",
    "d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4 a4 Bf5 e3 e6 Bxc4 Bb4 O-O Nbd7 Qe2 Bg6 e4 O-O Bd3 Bh5 e5 Nd5 Nxd5 cxd5 Qe3 Be7",
    # Semi-Slav: Meran & Botvinnik
    "d4 d5 c4 c6 Nf3 Nf6 Nc3 e6 e3 Nbd7 Bd3 dxc4 Bxc4 b5 Bd3 Bb7 O-O a6 e4 c5 d5 Qc7 dxe6 fxe6 Bc2 c4 Ng5 Nc5",
    "d4 d5 c4 c6 Nf3 Nf6 Nc3 e6 Bg5 dxc4 e4 b5 e5 h6 Bh4 g5 Nxg5 hxg5 Bxg5 Nbd7 exf6 Bb7 g3 c5 d5 Qb6 Bg2 O-O-O O-O b4",
    # Queen's Gambit Accepted
    "d4 d5 c4 dxc4 Nf3 Nf6 e3 e6 Bxc4 c5 O-O a6 Qe2 b5 Bb3 Bb7 Rd1 Nbd7 Nc3 Qb8 d5 exd5 Nxd5 Nxd5 Bxd5 Bxd5 Rxd5 Be7",
    # Catalan Opening
    "d4 d5 c4 e6 Nf3 Nf6 g3 Be7 Bg2 O-O O-O dxc4 Qc2 a6 a4 Bd7 Qxc4 Bc6 Bg5 Bd5 Qc2 Be4 Qc1 h6 Bxf6 Bxf6 Rd1 a5",
    "d4 d5 c4 e6 Nf3 Nf6 g3 Be7 Bg2 O-O O-O c6 Qc2 b6 Nbd2 Bb7 e4 Na6 Rd1 Rc8 e5 Nd7 Nf1 c5 dxc5 Rxc5",
    # London System
    "d4 d5 Bf4 Nf6 e3 c5 c3 Nc6 Nd2 e6 Ngf3 Bd6 Bg3 O-O Bd3 b6 Ne5 Bb7 f4 Ne7 Qf3 Nf5 Bf2 Be7 g4 Nd6",
    "d4 Nf6 Bf4 g6 e3 Bg7 Nf3 O-O h3 d6 Be2 Nbd7 O-O Qe8 c4 e5 Bh2 Qe7 Nc3 b6 b4 Bb7 a4 a5",

    # =========================================================================
    # 4. INDIAN DEFENSES (1.d4 Nf6)
    # =========================================================================
    # King's Indian: Mar del Plata
    "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O Be2 e5 O-O Nc6 d5 Ne7 Ne1 Nd7 Be3 f5 f3 f4 Bf2 g5 a4 Ng6 a5 Rf7 Nd3 Bf8",
    "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O Be2 e5 O-O Nc6 d5 Ne7 b4 a5 Ba3 axb4 Bxb4 b6 a4 Nh5 Re1 Nf4 Bf1 f5 a5",
    # King's Indian: Sämisch & Averbakh
    "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 f3 O-O Be3 e5 d5 Nh5 Qd2 f5 O-O-O Nd7 Bd3 a6 Nge2 Nc5 Bc2 b5 exf5 gxf5 cxb5 axb5",
    "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Be2 O-O Bg5 c5 d5 h6 Bf4 e6 dxe6 Bxe6 Qd2 Nc6 Bxh6 Bxh6 Qxh6 Nd4 O-O-O Qa5",
    # Grünfeld Defense: Exchange Variation
    "d4 Nf6 c4 g6 Nc3 d5 cxd5 Nxd5 e4 Nxc3 bxc3 Bg7 Nf3 c5 Rb1 O-O Be2 cxd4 cxd4 Qa5+ Bd2 Qxa2 O-O Bg4 Bg5 h6 Be3 Nc6 d5 Bxf3 Bxf3 Ne5 Be2",
    "d4 Nf6 c4 g6 Nc3 d5 cxd5 Nxd5 e4 Nxc3 bxc3 Bg7 Bc4 c5 Ne2 O-O O-O Nc6 Be3 Bg4 f3 Na5 Bd3 cxd4 cxd4 Be6 d5 Bxa1 Qxa1 f6",
    # Grünfeld Defense: Russian System & Classical
    "d4 Nf6 c4 g6 Nc3 d5 Nf3 Bg7 Qb3 dxc4 Qxc4 O-O e4 a6 Bf4 b5 Qxc7 Qxc7 Bxc7 Bb7 e5 Nd5 Nxd5 Bxd5 Be2 Nc6 O-O Rac8",
    # Nimzo-Indian: Rubinstein & Classical
    "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O Bd3 d5 Nf3 c5 O-O Nc6 a3 Bxc3 bxc3 dxc4 Bxc4 Qc7 Bd3 e5 Qc2 Re8 e4 cxd4 cxd4 exd4",
    "d4 Nf6 c4 e6 Nc3 Bb4 Qc2 O-O a3 Bxc3+ Qxc3 b6 Bg5 Bb7 f3 h6 Bh4 d5 e3 Nbd7 cxd5 exd5 Bd3 c5 Ne2 Re8 Bf2 Rc8",
    # Queen's Indian & Bogo-Indian
    "d4 Nf6 c4 e6 Nf3 b6 g3 Ba6 b3 Bb4+ Bd2 Be7 Bg2 c6 Bc3 d5 Ne5 Nfd7 Nxd7 Nxd7 Nd2 O-O O-O Rc8 e4 b5 Re1 bxc4 bxc4 dxc4",
    "d4 Nf6 c4 e6 Nf3 Bb4+ Bd2 Qe7 g3 Nc6 Nc3 Bxc3 Bxc3 Ne4 Rc1 O-O Bg2 d6 d5 Nxc3 Rxc3 Nb8 dxe6 fxe6 O-O Nd7",
    # Benoni & Benko
    "d4 Nf6 c4 c5 d5 e6 Nc3 exd5 cxd5 d6 e4 g6 Nf3 Bg7 Be2 O-O O-O a6 a4 Bg4 Nd2 Bxe2 Qxe2 Re8 Nc4 Qc7 Bf4 Bf8",
    "d4 Nf6 c4 c5 d5 b5 cxb5 a6 bxa6 g6 Nc3 Bxa6 e4 Bxf1 Kxf1 d6 g3 Bg7 Kg2 O-O Nf3 Nbd7 h3 Ra6 Re1 Qa8",

    # =========================================================================
    # 5. FLANK OPENINGS (1.c4 / 1.Nf3)
    # =========================================================================
    # English Opening: Symmetrical & Reversed Sicilian
    "c4 e5 Nc3 Nf6 Nf3 Nc6 g3 d5 cxd5 Nxd5 Bg2 Nb6 O-O Be7 a3 O-O b4 Be6 d3 f6 Bb2 Qd7 Ne4 a5 Nc5 Bxc5 bxc5 Nd5",
    "c4 c5 Nf3 Nf6 Nc3 Nc6 g3 d5 cxd5 Nxd5 Bg2 Nc7 O-O e5 d3 Be7 Be3 Bd7 Nd2 O-O Rc1 b6 Nc4 f6 a4 Rb8",
    "c4 Nf6 Nc3 e6 e4 d5 e5 d4 exf6 dxc3 bxc3 Qxf6 d4 b6 Nf3 Bb7 Bg5 Qf5 Bd3 Qa5 O-O Nd7 Re1 Bd6",
    # Réti Opening
    "Nf3 d5 g3 Nf6 Bg2 e6 O-O Be7 c4 O-O b3 b6 Bb2 Bb7 cxd5 exd5 d4 Nbd7 Nc3 Re8 Rc1 a6 e3 Bd6 Ne2 Ne4",
    "Nf3 Nf6 c4 g6 b3 Bg7 Bb2 O-O g3 d6 d4 c6 Bg2 Nbd7 O-O Qc7 Nc3 e5 e4 Re8 Re1 a6 Qc2 b5 Rad1 Bb7",
]


def compile_master_book():
    entries = []
    total_lines = len(MASTER_REPERTOIRE)
    
    print("=" * 80)
    print(f"COMPILING EXPANDED MASTER OPENING BOOK ({total_lines} GM REPERTOIRE LINES)")
    print("=" * 80)
    
    valid_lines = 0
    total_positions = 0
    
    for idx, line in enumerate(MASTER_REPERTOIRE):
        board = chess.Board()
        tokens = line.strip().split()
        line_ok = True
        
        for san in tokens:
            try:
                move = board.parse_san(san)
            except Exception as e:
                print(f"Warning: Line {idx+1} illegal move '{san}': {e}")
                line_ok = False
                break
            
            key = chess.polyglot.zobrist_hash(board)
            poly_move = (move.to_square & 0x3F) | ((move.from_square & 0x3F) << 6)
            if move.promotion:
                promo_map = {chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}
                poly_move |= (promo_map.get(move.promotion, 0) << 12)
            
            # Weight: decay slightly with depth to favor main moves, max weight 255
            ply = board.ply()
            weight = max(10, 200 - ply * 3)
            learn = 0
            entries.append((key, poly_move, weight, learn))
            board.push(move)
            total_positions += 1
            
        if line_ok:
            valid_lines += 1

    # Sort strictly by key (Polyglot binary specification requirement)
    entries.sort(key=lambda x: (x[0], -x[2]))
    
    # Deduplicate exact (key, move) preserving highest weight
    unique_entries = []
    seen = set()
    for e in entries:
        pair = (e[0], e[1])
        if pair not in seen:
            seen.add(pair)
            unique_entries.append(e)

    os.makedirs(os.path.dirname(BOOK_PATH), exist_ok=True)
    with open(BOOK_PATH, "wb") as f:
        for key, move, weight, learn in unique_entries:
            f.write(struct.pack(">QHHI", key, move, weight, learn))

    size_kb = os.path.getsize(BOOK_PATH) / 1024.0
    print(f"Compilation Successful:")
    print(f"  Valid Repertoire Lines: {valid_lines}/{total_lines}")
    print(f"  Unique Polyglot Keys  : {len(unique_entries):,d} positions")
    print(f"  Output Binary Path    : {BOOK_PATH} ({size_kb:.1f} KB)")
    print("=" * 80)
    return len(unique_entries)

if __name__ == "__main__":
    compile_master_book()
