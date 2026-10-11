"""
experiments/E017_egs_ta_native_revival/fresh_openings.py
Fresh, completely disjoint 50-opening suite for rigorous generalization testing.
Zero overlap with TOURNAMENT_OPENINGS_50.
"""

from typing import List, Tuple
import chess

FRESH_OPENINGS_50: List[Tuple[str, str, List[str]]] = [
    # 1. English: Botvinnik System (A26)
    ("English: Botvinnik", "A26", ["c4", "g6", "Nc3", "Bg7", "g3", "d6", "Bg2", "e5", "e4", "Nc6", "Nge2"]),
    # 2. English: Mikenas-Carls (A18)
    ("English: Mikenas-Carls", "A18", ["c4", "Nf6", "Nc3", "e6", "e4", "d5", "e5", "d4", "exf6", "dxc3", "bxc3", "Qxf6"]),
    # 3. Dutch: Classical (A85)
    ("Dutch: Classical", "A85", ["d4", "f5", "c4", "Nf6", "Nc3", "e6", "Nf3", "d5", "Bg5", "Be7"]),
    # 4. Benko Gambit (A57)
    ("Benko Gambit", "A57", ["d4", "Nf6", "c4", "c5", "d5", "b5", "cxb5", "a6", "bxa6", "g6"]),
    # 5. Modern Defense (B06)
    ("Modern Defense", "B06", ["e4", "g6", "d4", "Bg7", "Nc3", "d6", "Nf3", "a6"]),
    # 6. Alekhine: Four Pawns Attack (B03)
    ("Alekhine: Four Pawns", "B03", ["e4", "Nf6", "e5", "Nd5", "d4", "d6", "c4", "Nb6", "f4"]),
    # 7. Caro-Kann: Tartakower (B15)
    ("Caro-Kann: Tartakower", "B15", ["e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nf6", "Nxf6+", "exf6"]),
    # 8. Sicilian: Kan (B42)
    ("Sicilian: Kan", "B42", ["e4", "c5", "Nf3", "e6", "d4", "cxd4", "Nxd4", "a6", "Bd3", "Bc5"]),
    # 9. Sicilian: Taimanov (B46)
    ("Sicilian: Taimanov", "B46", ["e4", "c5", "Nf3", "e6", "d4", "cxd4", "Nxd4", "Nc6", "Nc3", "a6"]),
    # 10. Sicilian: Accelerated Dragon (B35)
    ("Sicilian: Accel Dragon", "B35", ["e4", "c5", "Nf3", "Nc6", "d4", "cxd4", "Nxd4", "g6", "Nc3", "Bg7", "Be3", "Nf6"]),
    # 11. French: Rubinstein (C10)
    ("French: Rubinstein", "C10", ["e4", "e6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nd7", "Nf3", "Ngf6"]),
    # 12. French: McCutcheon (C12)
    ("French: McCutcheon", "C12", ["e4", "e6", "d4", "d5", "Nc3", "Nf6", "Bg5", "Bb4", "e5", "h6"]),
    # 13. King's Gambit Declined (C30)
    ("King's Gambit Declined", "C30", ["e4", "e5", "f4", "Bc5", "Nf3", "d6", "Nc3", "Nf6", "Bc4", "Nc6"]),
    # 14. Scotch: Mieses (C45)
    ("Scotch: Mieses", "C45", ["e4", "e5", "Nf3", "Nc6", "d4", "exd4", "Nxd4", "Nf6", "Nxc6", "bxc6", "e5", "Qe7"]),
    # 15. Italian: Evans Gambit (C51)
    ("Italian: Evans Gambit", "C51", ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "b4", "Bxb4", "c3", "Ba5"]),
    # 16. Ruy Lopez: Berlin Defense (C65)
    ("Ruy Lopez: Berlin", "C65", ["e4", "e5", "Nf3", "Nc6", "Bb5", "Nf6", "O-O", "Nxe4", "d4", "Nd6"]),
    # 17. Ruy Lopez: Marshall Attack (C89)
    ("Ruy Lopez: Marshall", "C89", ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7", "Re1", "b5", "Bb3", "O-O", "c3", "d5"]),
    # 18. QGD: Exchange Variation (D35)
    ("QGD: Exchange", "D35", ["d4", "d5", "c4", "e6", "Nc3", "Nf6", "cxd5", "exd5", "Bg5", "c6", "e3", "Be7"]),
    # 19. Slav: Botvinnik Semi-Slav (D44)
    ("Semi-Slav: Botvinnik", "D44", ["d4", "d5", "c4", "c6", "Nf3", "Nf6", "Nc3", "e6", "Bg5", "dxc4", "e4", "b5"]),
    # 20. Grünfeld: Russian System (D96)
    ("Grünfeld: Russian", "D96", ["d4", "Nf6", "c4", "g6", "Nc3", "d5", "Nf3", "Bg7", "Qb3", "dxc4", "Qxc4", "O-O"]),
    # 21. Catalan: Closed (E06)
    ("Catalan: Closed", "E06", ["d4", "Nf6", "c4", "e6", "g3", "d5", "Bg2", "Be7", "Nf3", "O-O", "O-O", "c6"]),
    # 22. Bogo-Indian Defense (E11)
    ("Bogo-Indian", "E11", ["d4", "Nf6", "c4", "e6", "Nf3", "Bb4+", "Bd2", "Qe7", "g3", "Nc6"]),
    # 23. Queen's Indian: Petrosian (E12)
    ("Queen's Indian: Petrosian", "E12", ["d4", "Nf6", "c4", "e6", "Nf3", "b6", "a3", "Bb7", "Nc3", "d5"]),
    # 24. Nimzo-Indian: Saemisch (E24)
    ("Nimzo-Indian: Saemisch", "E24", ["d4", "Nf6", "c4", "e6", "Nc3", "Bb4", "a3", "Bxc3+", "bxc3", "c5", "f3", "d5"]),
    # 25. King's Indian: Saemisch (E81)
    ("King's Indian: Saemisch", "E81", ["d4", "Nf6", "c4", "g6", "Nc3", "Bg7", "e4", "d6", "f3", "O-O", "Be3", "c5"]),
    # 26. English: Ultra-Symmetrical (A36)
    ("English: Ultra-Symmetrical", "A36", ["c4", "c5", "Nc3", "Nc6", "g3", "g6", "Bg2", "Bg7", "Nf3", "e6"]),
    # 27. King's English: Two Knights (A22)
    ("King's English: Two Knights", "A22", ["c4", "e5", "Nc3", "Nf6", "g3", "d5", "cxd5", "Nxd5", "Bg2", "Nb6"]),
    # 28. Bird: From Gambit (A02)
    ("Bird: From Gambit", "A02", ["f4", "e5", "fxe5", "d6", "exd6", "Bxd6", "Nf3", "g5"]),
    # 29. Dutch: Staunton Gambit (A82)
    ("Dutch: Staunton Gambit", "A82", ["d4", "f5", "e4", "fxe4", "Nc3", "Nf6", "Bg5", "Nc6"]),
    # 30. Trompowsky Attack (A45)
    ("Trompowsky Attack", "A45", ["d4", "Nf6", "Bg5", "d5", "Bxf6", "exf6", "e3", "Bd6", "c4"]),
    # 31. London System (A46)
    ("London System", "A46", ["d4", "Nf6", "Nf3", "d5", "Bf4", "c5", "e3", "Nc6", "c3", "Qb6"]),
    # 32. Torre Attack (A46)
    ("Torre Attack", "A46", ["d4", "Nf6", "Nf3", "e6", "Bg5", "h6", "Bxf6", "Qxf6", "e4", "d6"]),
    # 33. Scandinavian: Modern (B01)
    ("Scandinavian: Modern", "B01", ["e4", "d5", "exd5", "Nf6", "d4", "Nxd5", "Nf3", "g6", "Be2", "Bg7"]),
    # 34. Alekhine: Exchange (B03)
    ("Alekhine: Exchange", "B03", ["e4", "Nf6", "e5", "Nd5", "d4", "d6", "c4", "Nb6", "exd6", "cxd6"]),
    # 35. Caro-Kann: Steinitz (B17)
    ("Caro-Kann: Steinitz", "B17", ["e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nd7", "Ng5", "Ngf6", "Bd3"]),
    # 36. Sicilian: Sveshnikov (B33)
    ("Sicilian: Sveshnikov", "B33", ["e4", "c5", "Nf3", "Nc6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "e5", "Ndb5", "d6", "Bg5", "a6", "Na3", "b5"]),
    # 37. Sicilian: Kalashnikov (B32)
    ("Sicilian: Kalashnikov", "B32", ["e4", "c5", "Nf3", "Nc6", "d4", "cxd4", "Nxd4", "e5", "Nb5", "d6", "c4"]),
    # 38. French: Burn Variation (C11)
    ("French: Burn Variation", "C11", ["e4", "e6", "d4", "d5", "Nc3", "Nf6", "Bg5", "dxe4", "Nxe4", "Be7", "Bxf6", "Bxf6"]),
    # 39. French: Steinitz (C11)
    ("French: Steinitz", "C11", ["e4", "e6", "d4", "d5", "Nc3", "Nf6", "e5", "Nfd7", "f4", "c5", "Nf3", "Nc6"]),
    # 40. Vienna: Max Lange (C28)
    ("Vienna: Max Lange", "C28", ["e4", "e5", "Nc3", "Nf6", "Bc4", "Nc6", "d3", "Na5", "Nge2", "Nxc4", "dxc4"]),
    # 41. Ruy Lopez: Chigorin (C97)
    ("Ruy Lopez: Chigorin", "C97", ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7", "Re1", "b5", "Bb3", "d6", "c3", "O-O", "h3", "Na5", "Bc2", "c5", "d4", "Qc7"]),
    # 42. Ruy Lopez: Breyer (C95)
    ("Ruy Lopez: Breyer", "C95", ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7", "Re1", "b5", "Bb3", "d6", "c3", "O-O", "h3", "Nb8", "d4"]),
    # 43. QGA: Classical (D27)
    ("QGA: Classical", "D27", ["d4", "d5", "c4", "dxc4", "Nf3", "Nf6", "e3", "e6", "Bxc4", "c5", "O-O", "a6"]),
    # 44. QGD: Cambridge Springs (D52)
    ("QGD: Cambridge Springs", "D52", ["d4", "d5", "c4", "e6", "Nc3", "Nf6", "Bg5", "Nbd7", "e3", "c6", "Nf3", "Qa5"]),
    # 45. Slav: Exchange (D10)
    ("Slav: Exchange", "D10", ["d4", "d5", "c4", "c6", "cxd5", "cxd5", "Nc3", "Nf6", "Bf4", "Nc6", "e3", "a6"]),
    # 46. Grünfeld: Modern Exchange (D85)
    ("Grünfeld: Modern Exchange", "D85", ["d4", "Nf6", "c4", "g6", "Nc3", "d5", "cxd5", "Nxd5", "e4", "Nxc3", "bxc3", "Bg7", "Nf3", "c5", "Be3"]),
    # 47. Catalan: Open Classical (E05)
    ("Catalan: Open Classical", "E05", ["d4", "Nf6", "c4", "e6", "g3", "d5", "Bg2", "Be7", "Nf3", "O-O", "O-O", "dxc4", "Qc2", "a6", "Qxc4", "b5"]),
    # 48. Queen's Indian: 4.g3 (E15)
    ("Queen's Indian: 4.g3", "E15", ["d4", "Nf6", "c4", "e6", "Nf3", "b6", "g3", "Ba6", "b3", "Bb4+", "Bd2", "Be7"]),
    # 49. Nimzo-Indian: Leningrad (E30)
    ("Nimzo-Indian: Leningrad", "E30", ["d4", "Nf6", "c4", "e6", "Nc3", "Bb4", "Bg5", "c5", "d5", "d6", "e3", "h6", "Bh4"]),
    # 50. King's Indian: Fianchetto (E62)
    ("King's Indian: Fianchetto", "E62", ["d4", "Nf6", "c4", "g6", "Nf3", "Bg7", "g3", "O-O", "Bg2", "d6", "O-O", "Nc6", "Nc3", "e5", "d5", "Ne7"]),
]

FRESH_OPENINGS_25 = FRESH_OPENINGS_50[:25]


def validate_all_openings():
    for i, (name, eco, moves) in enumerate(FRESH_OPENINGS_50, 1):
        b = chess.Board()
        for m in moves:
            try:
                b.push_san(m)
            except Exception as e:
                raise ValueError(f"Illegal move {m} in #{i} {name} ({eco}): {e}")
    print(f"All {len(FRESH_OPENINGS_50)} fresh openings validated successfully!")


if __name__ == "__main__":
    validate_all_openings()
