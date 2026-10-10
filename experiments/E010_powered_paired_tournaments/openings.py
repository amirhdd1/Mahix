"""
Standardized 50-Opening Suite for Milestone 5 Powered Paired Tournaments.
Spans ECO A00 to E99, providing diverse pawn structures, piece imbalances,
and strategic themes for balanced paired evaluations (colors reversed).
"""

from typing import List, Tuple

# Each entry is (opening_name, eco, [move_uci_list])
TOURNAMENT_OPENINGS_50: List[Tuple[str, str, List[str]]] = [
    # --- Flank & Unorthodox (ECO A) ---
    ("Reti Opening", "A04", ["Nf3", "d5", "g3", "Nf6", "Bg2", "c6"]),
    ("English: Anglo-Scandinavian", "A10", ["c4", "d5", "cxd5", "Qxd5", "Nc3", "Qa5"]),
    ("English: Symmetrical", "A30", ["c4", "c5", "Nf3", "Nf6", "g3", "b6", "Bg2", "Bb7"]),
    ("English: Four Knights", "A35", ["c4", "c5", "Nc3", "Nc6", "Nf3", "Nf6", "d4", "cxd4", "Nxd4"]),
    ("Bird's Opening", "A02", ["f4", "d5", "Nf3", "Nf6", "e3", "g6", "b3", "Bg7"]),
    ("King's Indian Attack", "A07", ["Nf3", "d5", "g3", "Nf6", "Bg2", "e6", "O-O", "Be7", "d3"]),
    ("Larsen's Opening", "A01", ["b3", "e5", "Bb2", "Nc6", "e3", "d5", "Bb5", "Bd6"]),
    ("Dutch Defense: Stonewall", "A90", ["d4", "f5", "g3", "Nf6", "Bg2", "e6", "Nf3", "d5", "O-O", "Bd6"]),
    ("Dutch Defense: Leningrad", "A87", ["d4", "f5", "g3", "Nf6", "Bg2", "g6", "Nf3", "Bg7", "O-O", "O-O"]),
    ("Old Indian Defense", "A53", ["d4", "Nf6", "c4", "d6", "Nc3", "e5", "Nf3", "Nbd7"]),
    ("Polish Opening", "A00", ["b4", "e5", "Bb2", "Bxb4", "Bxe5", "Nf6", "c4", "O-O"]),
    
    # --- Semi-Open Games (ECO B) ---
    ("Scandinavian: Mieses-Kotroc", "B01", ["e4", "d5", "exd5", "Qxd5", "Nc3", "Qa5", "d4", "Nf6"]),
    ("Alekhine Defense: Modern", "B04", ["e4", "Nf6", "e5", "Nd5", "d4", "d6", "Nf3", "g6"]),
    ("Pirc Defense: Classical", "B08", ["e4", "d6", "d4", "Nf6", "Nc3", "g6", "Nf3", "Bg7", "Be2", "O-O"]),
    ("Caro-Kann: Classical", "B18", ["e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Bf5", "Ng3", "Bg6"]),
    ("Caro-Kann: Advance", "B12", ["e4", "c6", "d4", "d5", "e5", "Bf5", "Nf3", "e6", "Be2", "Nd7"]),
    ("Caro-Kann: Panov-Botvinnik", "B13", ["e4", "c6", "d4", "d5", "exd5", "cxd5", "c4", "Nf6", "Nc3", "e6"]),
    ("Sicilian: Closed", "B23", ["e4", "c5", "Nc3", "Nc6", "g3", "g6", "Bg2", "Bg7", "d3", "d6"]),
    ("Sicilian: Alapin", "B22", ["e4", "c5", "c3", "d5", "exd5", "Qxd5", "d4", "Nf6", "Nf3", "e6"]),
    ("Sicilian: Classical", "B56", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "Nc6"]),
    ("Sicilian: Dragon", "B70", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "g6", "Be3", "Bg7"]),
    ("Sicilian: Scheveningen", "B80", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "e6", "Be3", "a6"]),
    ("Sicilian: Najdorf", "B90", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6", "Be3", "e5"]),
    ("Sicilian: Richter-Rauzer", "B60", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "Nc6", "Bg5", "e6"]),
    
    # --- Open Games & French (ECO C) ---
    ("French: Advance", "C02", ["e4", "e6", "d4", "d5", "e5", "c5", "c3", "Nc6", "Nf3", "Qb6"]),
    ("French: Tarrasch", "C07", ["e4", "e6", "d4", "d5", "Nd2", "c5", "exd5", "Qxd5", "Ngf3", "cxd4"]),
    ("French: Winawer", "C15", ["e4", "e6", "d4", "d5", "Nc3", "Bb4", "e5", "c5", "a3", "Bxc3+", "bxc3"]),
    ("French: Classical", "C14", ["e4", "e6", "d4", "d5", "Nc3", "Nf6", "Bg5", "Be7", "e5", "Nfd7", "Bxe7", "Qxe7"]),
    ("Center Game", "C22", ["e4", "e5", "d4", "exd4", "Qxd4", "Nc6", "Qe3", "Nf6", "Nc3", "Bb4"]),
    ("Vienna Game", "C26", ["e4", "e5", "Nc3", "Nf6", "g3", "Bc5", "Bg2", "Nc6", "Nge2", "d6"]),
    ("King's Gambit Accepted", "C34", ["e4", "e5", "f4", "exf4", "Nf3", "d6", "d4", "g5", "h4", "g4"]),
    ("Philidor Defense", "C41", ["e4", "e5", "Nf3", "d6", "d4", "exd4", "Nxd4", "Nf6", "Nc3", "Be7"]),
    ("Petroff Defense", "C42", ["e4", "e5", "Nf3", "Nf6", "Nxe5", "d6", "Nf3", "Nxe4", "d4", "d5"]),
    ("Scotch Game", "C45", ["e4", "e5", "Nf3", "Nc6", "d4", "exd4", "Nxd4", "Nf6", "Nxc6", "bxc6"]),
    ("Four Knights Game", "C47", ["e4", "e5", "Nf3", "Nc6", "Nc3", "Nf6", "d4", "exd4", "Nxd4", "Bb4"]),
    ("Italian: Giuoco Piano", "C50", ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "d3", "Nf6", "c3", "d6"]),
    ("Italian: Two Knights", "C55", ["e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6", "d3", "Be7", "O-O", "O-O"]),
    ("Ruy Lopez: Exchange", "C68", ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Bxc6", "dxc6", "O-O", "f6"]),
    ("Ruy Lopez: Open", "C80", ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Nxe4", "d4", "b5", "Bb3", "d5"]),
    ("Ruy Lopez: Closed", "C84", ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7", "Re1", "b5", "Bb3", "d6"]),
    
    # --- Closed & Semi-Closed (ECO D) ---
    ("Queen's Gambit Accepted", "D20", ["d4", "d5", "c4", "dxc4", "e3", "Nf6", "Bxc4", "e6", "Nf3", "c5"]),
    ("QGD: Orthodox", "D60", ["d4", "d5", "c4", "e6", "Nc3", "Nf6", "Bg5", "Be7", "e3", "O-O", "Nf3", "Nbd7"]),
    ("QGD: Tartakower", "D58", ["d4", "d5", "c4", "e6", "Nc3", "Nf6", "Bg5", "Be7", "e3", "O-O", "Nf3", "h6", "Bh4", "b6"]),
    ("Slav Defense: Chebanenko", "D15", ["d4", "d5", "c4", "c6", "Nf3", "Nf6", "Nc3", "a6", "e3", "b5"]),
    ("Semi-Slav: Meran", "D45", ["d4", "d5", "c4", "c6", "Nf3", "Nf6", "Nc3", "e6", "e3", "Nbd7", "Qc2", "Bd6"]),
    ("Grünfeld: Exchange", "D85", ["d4", "Nf6", "c4", "g6", "Nc3", "d5", "cxd5", "Nxd5", "e4", "Nxc3", "bxc3", "Bg7"]),
    
    # --- Indian Defenses & Flank (ECO E) ---
    ("Catalan Opening: Open", "E04", ["d4", "Nf6", "c4", "e6", "g3", "d5", "Bg2", "dxc4", "Nf3", "a6", "O-O", "Nc6"]),
    ("Nimzo-Indian: Rubinstein", "E40", ["d4", "Nf6", "c4", "e6", "Nc3", "Bb4", "e3", "c5", "Bd3", "d5"]),
    ("Nimzo-Indian: Classical", "E32", ["d4", "Nf6", "c4", "e6", "Nc3", "Bb4", "Qc2", "O-O", "a3", "Bxc3+", "Qxc3"]),
    ("King's Indian: Mar del Plata", "E97", ["d4", "Nf6", "c4", "g6", "Nc3", "Bg7", "e4", "d6", "Nf3", "O-O", "Be2", "e5", "O-O", "Nc6"]),
]
