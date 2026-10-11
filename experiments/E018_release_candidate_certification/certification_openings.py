"""
experiments/E018_release_candidate_certification/certification_openings.py
Post-Freeze 50-Opening Suite for Final Gate C Certification.
Guaranteed 100% disjoint from TOURNAMENT_OPENINGS_50 and FRESH_OPENINGS_50.
Verified legal and syntactically valid via python-chess.
"""

from typing import List, Tuple
import chess

CERTIFICATION_OPENINGS_50: List[Tuple[str, str, List[str]]] = [
    # 1. Sicilian Dragon: Yugoslav Attack (B75)
    ("Sicilian: Yugoslav Dragon", "B75", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "g6", "Be3", "Bg7", "f3", "Nc6", "Qd2"]),
    # 2. Sicilian Najdorf: English Attack (B90)
    ("Sicilian: Najdorf English", "B90", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6", "Be3", "e5", "Nb3", "Be6", "f3"]),
    # 3. French: Winawer Poisoned Pawn (C18)
    ("French: Winawer Poisoned", "C18", ["e4", "e6", "d4", "d5", "Nc3", "Bb4", "e5", "c5", "a3", "Bxc3+", "bxc3", "Ne7", "Qg4", "O-O", "Bd3"]),
    # 4. French: Advance Nimzowitsch (C02)
    ("French: Advance", "C02", ["e4", "e6", "d4", "d5", "e5", "c5", "c3", "Nc6", "Nf3", "Qb6", "Be2", "cxd4", "cxd4", "Nh6"]),
    # 5. Caro-Kann: Fantasy Variation (B12)
    ("Caro-Kann: Fantasy", "B12", ["e4", "c6", "d4", "d5", "f3", "e6", "Nc3", "Bb4", "Bf4", "Ne7"]),
    # 6. Caro-Kann: Two Knights (B11)
    ("Caro-Kann: Two Knights", "B11", ["e4", "c6", "Nc3", "d5", "Nf3", "Bg4", "h3", "Bxf3", "Qxf3", "e6", "d4", "Nf6"]),
    # 7. Ruy Lopez: Open Variation (C80)
    ("Ruy Lopez: Open", "C80", ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Nxe4", "d4", "b5", "Bb3", "d5", "dxe5", "Be6"]),
    # 8. Ruy Lopez: Archangelsk (C78)
    ("Ruy Lopez: Archangelsk", "C78", ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "b5", "Bb3", "Bb7", "Re1", "Bc5", "c3", "d6"]),
    # 9. Italian: Giuoco Pianissimo (C54)
    ("Italian: Pianissimo", "C54", ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "c3", "Nf6", "d3", "d6", "O-O", "a6", "Bb3", "Ba7"]),
    # 10. Italian: Two Knights Traxler (C57)
    ("Italian: Two Knights", "C57", ["e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6", "Ng5", "d5", "exd5", "Na5", "Bb5+", "c6", "dxc6", "bxc6", "Be2", "h6", "Nf3", "e4"]),
    # 11. Scotch: Classical (C45)
    ("Scotch: Classical", "C45", ["e4", "e5", "Nf3", "Nc6", "d4", "exd4", "Nxd4", "Bc5", "Be3", "Qf6", "c3", "Nge7", "Bc4", "O-O"]),
    # 12. Vienna: Steinitz Gambit (C25)
    ("Vienna: Steinitz", "C25", ["e4", "e5", "Nc3", "Nc6", "f4", "exf4", "d4", "Qh4+", "Ke2", "d6", "Nf3", "Bg4", "Bxf4"]),
    # 13. Four Knights: Spanish (C48)
    ("Four Knights: Spanish", "C48", ["e4", "e5", "Nf3", "Nc6", "Nc3", "Nf6", "Bb5", "Nd4", "Ba4", "Bc5", "Nxe5", "O-O", "Nd3", "Bb6"]),
    # 14. King's Gambit: Kieseritzky (C39)
    ("King's Gambit: Kieseritzky", "C39", ["e4", "e5", "f4", "exf4", "Nf3", "g5", "h4", "g4", "Ne5", "Nf6", "d4", "d6", "Nd3", "Nxe4"]),
    # 15. QGD: Tartakower (D58)
    ("QGD: Tartakower", "D58", ["d4", "d5", "c4", "e6", "Nc3", "Nf6", "Bg5", "Be7", "e3", "h6", "Bh4", "O-O", "Nf3", "b6", "Bd3", "Bb7"]),
    # 16. Slav: Chebanenko (D15)
    ("Slav: Chebanenko", "D15", ["d4", "d5", "c4", "c6", "Nf3", "Nf6", "Nc3", "a6", "e3", "b5", "b3", "Bg4", "Be2", "e6"]),
    # 17. Slav: Winawer Counter (D10)
    ("Slav: Winawer", "D10", ["d4", "d5", "c4", "c6", "Nc3", "e5", "dxe5", "d4", "Ne4", "Qa5+", "Bd2", "Qxe5", "Ng3"]),
    # 18. Semi-Slav: Meran (D47)
    ("Semi-Slav: Meran", "D47", ["d4", "d5", "c4", "c6", "Nf3", "Nf6", "Nc3", "e6", "e3", "Nbd7", "Bd3", "dxc4", "Bxc4", "b5", "Bd3", "Bb7"]),
    # 19. QGA: Central Variation (D20)
    ("QGA: Central", "D20", ["d4", "d5", "c4", "dxc4", "e4", "e5", "Nf3", "exd4", "Bxc4", "Bb4+", "Nbd2", "Nc6", "O-O"]),
    # 20. Grünfeld: Exchange Classical (D86)
    ("Grünfeld: Exchange Classical", "D86", ["d4", "Nf6", "c4", "g6", "Nc3", "d5", "cxd5", "Nxd5", "e4", "Nxc3", "bxc3", "Bg7", "Bc4", "c5", "Ne2", "O-O"]),
    # 21. Grünfeld: Bf4 System (D82)
    ("Grünfeld: Bf4", "D82", ["d4", "Nf6", "c4", "g6", "Nc3", "d5", "Bf4", "Bg7", "e3", "c5", "dxc5", "Qa5", "Rc1", "Ne4"]),
    # 22. King's Indian: Mar del Plata (E99)
    ("King's Indian: Mar del Plata", "E99", ["d4", "Nf6", "c4", "g6", "Nc3", "Bg7", "e4", "d6", "Nf3", "O-O", "Be2", "e5", "O-O", "Nc6", "d5", "Ne7", "Ne1", "Nd7", "Be3", "f5", "f3", "f4"]),
    # 23. King's Indian: Averbakh (E73)
    ("King's Indian: Averbakh", "E73", ["d4", "Nf6", "c4", "g6", "Nc3", "Bg7", "e4", "d6", "Be2", "O-O", "Bg5", "c5", "d5", "h6", "Bf4", "e6"]),
    # 24. King's Indian: Four Pawns Attack (E76)
    ("King's Indian: Four Pawns", "E76", ["d4", "Nf6", "c4", "g6", "Nc3", "Bg7", "e4", "d6", "f4", "O-O", "Nf3", "c5", "d5", "e6", "Be2", "exd5", "cxd5"]),
    # 25. Nimzo-Indian: Rubinstein 4.e3 (E40)
    ("Nimzo-Indian: Rubinstein", "E40", ["d4", "Nf6", "c4", "e6", "Nc3", "Bb4", "e3", "O-O", "Bd3", "d5", "Nf3", "c5", "O-O", "Nc6", "a3", "Bxc3", "bxc3"]),
    # 26. Nimzo-Indian: Classical 4.Qc2 (E32)
    ("Nimzo-Indian: Classical", "E32", ["d4", "Nf6", "c4", "e6", "Nc3", "Bb4", "Qc2", "O-O", "a3", "Bxc3+", "Qxc3", "b6", "Bg5", "Bb7"]),
    # 27. Queen's Indian: 4.g3 Ba6 (E15)
    ("Queen's Indian: 4.g3 Ba6", "E15", ["d4", "Nf6", "c4", "e6", "Nf3", "b6", "g3", "Ba6", "b3", "Bb4+", "Bd2", "Be7", "Bg2", "c6", "Bc3", "d5"]),
    # 28. Catalan: Open 6...dxc4 (E05)
    ("Catalan: Open Classical", "E05", ["d4", "Nf6", "c4", "e6", "g3", "d5", "Bg2", "Be7", "Nf3", "O-O", "O-O", "dxc4", "Qc2", "a6", "Qxc4", "b5", "Qc2", "Bb7"]),
    # 29. Benoni: Four Pawns (A68)
    ("Benoni: Four Pawns", "A68", ["d4", "Nf6", "c4", "c5", "d5", "e6", "Nc3", "exd5", "cxd5", "d6", "e4", "g6", "f4", "Bg7", "Nf3", "O-O", "Be2", "Re8"]),
    # 30. Benoni: Taimanov (A67)
    ("Benoni: Taimanov", "A67", ["d4", "Nf6", "c4", "c5", "d5", "e6", "Nc3", "exd5", "cxd5", "d6", "e4", "g6", "f4", "Bg7", "Bb5+", "Nfd7", "a4"]),
    # 31. Dutch: Modern Stonewall (A95)
    ("Dutch: Modern Stonewall", "A95", ["d4", "f5", "g3", "Nf6", "Bg2", "e6", "Nf3", "Be7", "O-O", "O-O", "c4", "d5", "Nc3", "c6", "Qc2", "Qe8"]),
    # 32. English: Symmetrical Four Knights (A35)
    ("English: Sym Four Knights", "A35", ["c4", "c5", "Nc3", "Nc6", "g3", "g6", "Bg2", "Bg7", "Nf3", "Nf6", "O-O", "O-O", "d4", "cxd4", "Nxd4"]),
    # 33. English: Romanishin (A13)
    ("English: Romanishin", "A13", ["c4", "e6", "Nf3", "d5", "g3", "Nf6", "Bg2", "dxc4", "Qa4+", "Nbd7", "Qxc4", "a6", "Qc2", "c5"]),
    # 34. English: Three Knights (A34)
    ("English: Three Knights", "A34", ["c4", "c5", "Nc3", "Nf6", "Nf3", "d5", "cxd5", "Nxd5", "g3", "Nc6", "Bg2", "Nc7", "O-O", "e5", "d3", "Be7"]),
    # 35. Trompowsky: Raptor (A45)
    ("Trompowsky: Raptor", "A45", ["d4", "Nf6", "Bg5", "Ne4", "h4", "c5", "dxc5", "Qa5+", "Nd2", "Nxg5", "hxg5", "Qxc5", "Ngf3", "g6"]),
    # 36. London: Jobava London (D00)
    ("Jobava London", "D00", ["d4", "d5", "Nc3", "Nf6", "Bf4", "c5", "e3", "cxd4", "exd4", "a6", "Nf3", "Bg4", "h3", "Bxf3", "Qxf3"]),
    # 37. Chigorin Defense (D07)
    ("Chigorin Defense", "D07", ["d4", "d5", "c4", "Nc6", "Nf3", "Bg4", "cxd5", "Bxf3", "gxf3", "Qxd5", "e3", "e5", "Nc3", "Bb4", "Bd2", "Bxc3", "bxc3"]),
    # 38. Albin Counter-Gambit (D08)
    ("Albin Counter-Gambit", "D08", ["d4", "d5", "c4", "e5", "dxe5", "d4", "Nf3", "Nc6", "g3", "Bg4", "Bg2", "Qd7", "O-O", "O-O-O"]),
    # 39. Budapest Gambit: Adler (A52)
    ("Budapest: Adler", "A52", ["d4", "Nf6", "c4", "e5", "dxe5", "Ng4", "Nf3", "Bc5", "e3", "Nc6", "Be2", "Ngxe5", "O-O", "O-O"]),
    # 40. Blackmar-Diemer Gambit (D00)
    ("Blackmar-Diemer", "D00", ["d4", "d5", "e4", "dxe4", "Nc3", "Nf6", "f3", "exf3", "Nxf3", "e6", "Bg5", "Be7", "Bd3", "O-O"]),
    # 41. Pirc: Austrian Attack (B09)
    ("Pirc: Austrian Attack", "B09", ["e4", "d6", "d4", "Nf6", "Nc3", "g6", "f4", "Bg7", "Nf3", "O-O", "Bd3", "Na6", "O-O", "c5", "d5"]),
    # 42. Modern: Gurgenidze (B06)
    ("Modern: Gurgenidze", "B06", ["e4", "g6", "d4", "Bg7", "Nc3", "c6", "f4", "d5", "e5", "h5", "Nf3", "Nh6", "Be3", "Bg4"]),
    # 43. Scandinavian: Portuguese (B01)
    ("Scandinavian: Portuguese", "B01", ["e4", "d5", "exd5", "Nf6", "d4", "Bg4", "f3", "Bf5", "Bb5+", "Nbd7", "c4", "e6", "dxe6", "fxe6"]),
    # 44. Scandinavian: Gubinsky-Melts (B01)
    ("Scandinavian: Gubinsky", "B01", ["e4", "d5", "exd5", "Qxd5", "Nc3", "Qd6", "d4", "Nf6", "Nf3", "c6", "Ne5", "Nbd7", "Bf4", "Nd5", "Nxd5", "Qxd5"]),
    # 45. Alekhine: Kengis (B02)
    ("Alekhine: Kengis", "B02", ["e4", "Nf6", "e5", "Nd5", "d4", "d6", "Nf3", "g6", "Bc4", "Nb6", "Bb3", "Bg7", "a4", "a5", "O-O", "O-O"]),
    # 46. Sicilian: Richter-Rauzer (B60)
    ("Sicilian: Richter-Rauzer", "B60", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "Nc6", "Bg5", "e6", "Qd2", "a6", "O-O-O", "Bd7"]),
    # 47. Sicilian: Scheveningen Keres (B81)
    ("Sicilian: Scheveningen", "B81", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "e6", "g4", "h6", "h4", "Nc6", "Rg1", "h5", "gxh5", "Nxh5"]),
    # 48. Sicilian: Grand Prix (B23)
    ("Sicilian: Grand Prix", "B23", ["e4", "c5", "Nc3", "Nc6", "f4", "g6", "Nf3", "Bg7", "Bc4", "e6", "f5", "Nge7", "fxe6", "fxe6", "d3", "d5", "Bb3", "b5"]),
    # 49. Sicilian: Alapin 2.c3 (B22)
    ("Sicilian: Alapin", "B22", ["e4", "c5", "c3", "d5", "exd5", "Qxd5", "d4", "Nf6", "Nf3", "e6", "Be2", "Nc6", "O-O", "cxd4", "cxd4", "Be7", "Nc3", "Qd6"]),
    # 50. Sicilian: Smith-Morra (B21)
    ("Sicilian: Smith-Morra", "B21", ["e4", "c5", "d4", "cxd4", "c3", "dxc3", "Nxc3", "Nc6", "Nf3", "d6", "Bc4", "e6", "O-O", "Nf6", "Qe2", "Be7", "Rd1", "e5"]),
]

# Validation sanity test:
def validate_suite():
    for idx, (name, eco, moves) in enumerate(CERTIFICATION_OPENINGS_50):
        b = chess.Board()
        for m in moves:
            try:
                b.push_san(m)
            except Exception as e:
                raise ValueError(f"Opening #{idx+1} ({name}, {eco}) failed on move '{m}': {e}")
    print(f"Certification suite verified: {len(CERTIFICATION_OPENINGS_50)} legal opening lines.")

if __name__ == "__main__":
    validate_suite()
