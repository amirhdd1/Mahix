import os
import tempfile
import unittest
import numpy as np

from scripts.optimize_nnue_weights import (
    _default_paths,
    apply_head_transform,
    check_psqt_overflow_safety,
    clean_weights_exact,
    compute_accumulators_quant,
    compute_chunk_nnz_stats,
    encode_fens_mn11,
    eval_mn11_quant,
    load_mn11,
    optimize_permutation_exact,
    save_mn11,
    verify_cpp_dll_parity,
)


def _make_synthetic_mn11(k: int = 256, m: int = 32, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "k": k,
        "m": m,
        "fb": rng.normal(0.0, 0.4, size=(k,)).astype(np.float32),
        "fw": rng.normal(0.0, 0.35, size=(4, 768, k)).astype(np.float32),
        "d1w": rng.normal(0.0, 0.5, size=(m, k)).astype(np.float32),
        "d1b": rng.normal(-0.2, 0.3, size=(m,)).astype(np.float32),
        "d2w": rng.normal(0.0, 0.2, size=(8, m)).astype(np.float32),
        "d2b": rng.normal(0.05, 0.03, size=(8,)).astype(np.float32),
        "h2w": rng.normal(0.0, 0.3, size=(8, m, m)).astype(np.float32),
        "h2b": rng.normal(-0.1, 0.2, size=(8, m)).astype(np.float32),
        "d3w": rng.normal(0.0, 0.2, size=(8, m)).astype(np.float32),
        "psqt": rng.normal(0.0, 0.08, size=(8, k)).astype(np.float32),
    }


SAMPLE_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqk2r/pp1pppbp/2n2np1/8/2BPP3/2N2N2/PPP2PPP/R1BQK2R b KQkq - 2 6",
    "r2q1rk1/pb1nbppp/1p2pn2/2pp4/3P4/2NBPN2/PPQ2PPP/R1B2RK1 w - - 2 10",
    "8/5pk1/6p1/3P3p/2R4P/6P1/5PK1/3r4 w - - 0 40",
    "4k3/8/8/8/8/8/8/4K2R w - - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
]


class TestNNUEWeightOptimizer(unittest.TestCase):
    def test_load_save_roundtrip_bit_exact(self):
        w = _make_synthetic_mn11(k=256, m=32)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "syn.bin")
            save_mn11(w, p)
            w2 = load_mn11(p)
        self.assertEqual(w2["k"], 256)
        self.assertEqual(w2["m"], 32)
        for key in ("fb", "fw", "d1w", "d1b", "d2w", "d2b", "h2w", "h2b", "d3w", "psqt"):
            np.testing.assert_array_equal(w[key], w2[key])

    def test_clean_weights_exact_zeros_illegal_features_and_clamps_d1w(self):
        w = _make_synthetic_mn11(k=256, m=32)
        w["d1w"][0, 0] = -10.0
        w["d1w"][1, 1] = 8.0
        cleaned = clean_weights_exact(w)
        # Illegal rank 1 & 8 pawn indices for friendly (pt=0) and enemy (pt=6)
        self.assertTrue(np.all(cleaned["fw"][:, 0:8, :] == 0.0))
        self.assertTrue(np.all(cleaned["fw"][:, 56:64, :] == 0.0))
        self.assertTrue(np.all(cleaned["fw"][:, 6 * 64 : 6 * 64 + 8, :] == 0.0))
        self.assertTrue(np.all(cleaned["fw"][:, 6 * 64 + 56 : 6 * 64 + 64, :] == 0.0))
        # Own-king (pt=5) invalid canonical square (e.g., sq=63 in bucket 0) must be zero
        self.assertTrue(np.all(cleaned["fw"][0, 5 * 64 + 63, :] == 0.0))
        # d1w clamped to int8 representable range
        self.assertGreaterEqual(float(cleaned["d1w"].min()), -2.0)
        self.assertLessEqual(float(cleaned["d1w"].max()), 127.0 / 64.0)

        wf, bf, turns, pbs, _ = encode_fens_mn11(SAMPLE_FENS)
        cp_orig, _ = eval_mn11_quant(w, wf, bf, turns, pbs)
        cp_clean, _ = eval_mn11_quant(cleaned, wf, bf, turns, pbs)
        np.testing.assert_array_equal(cp_orig, cp_clean)

    def test_pillar1_permutation_zero_cp_invariance_and_nnz_reduction(self):
        w = _make_synthetic_mn11(k=256, m=32, seed=11)
        # Bias fb negatively on half the units so sparse chunks exist realistically
        w["fb"][:64] = -1.2
        w["fb"][128:192] = -1.2
        fens = SAMPLE_FENS * 16
        w_perm, info = optimize_permutation_exact(
            w, fens, n_restarts=2, sa_steps=500, seed=42, verbose=False
        )
        self.assertEqual(info["max_cp_diff"], 0)
        self.assertLessEqual(info["new_nnz"], info["orig_nnz"])

        wf, bf, turns, pbs, _ = encode_fens_mn11(SAMPLE_FENS)
        cp_before, _ = eval_mn11_quant(w, wf, bf, turns, pbs)
        cp_after, _ = eval_mn11_quant(w_perm, wf, bf, turns, pbs)
        np.testing.assert_array_equal(cp_before, cp_after)

        _, _, _, h_cat = compute_accumulators_quant(w_perm, wf, bf, turns)
        st = compute_chunk_nnz_stats(w_perm, h_cat)
        self.assertGreater(st["nnz_mean"], 0.0)

    def test_apply_head_transform_and_overflow_guard(self):
        w = _make_synthetic_mn11(k=256, m=32)
        params = {"s_base": 0.93, "s_lin": 0.12, "smooth_d2b": 1.0, "tempo_base_cp": -3.5}
        w_t = apply_head_transform(w, params)
        safe, worst = check_psqt_overflow_safety(w_t)
        self.assertTrue(safe)
        self.assertLess(worst, 1_800_000_000)

        # Verify PSQT overflow rejection when scaling absurdly high
        w_huge = _make_synthetic_mn11(k=256, m=32)
        w_huge["psqt"][:] = 3.9  # near max int16 32767/8192 -> 32 * 32000 * 16129 > 1.6e10
        safe_huge, _ = check_psqt_overflow_safety(w_huge)
        self.assertFalse(safe_huge)
        with self.assertRaises(ValueError):
            apply_head_transform(w_huge, {"s_base": 1.0})

    def test_installed_model_and_cpp_dll_parity(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        model_path = os.path.join(root, "models", "mahix_nnue_scratch_gen11_mnn11_k512.bin")
        dll_path = _default_paths()["dll"]
        if not os.path.exists(model_path) or not os.path.exists(dll_path):
            self.skipTest("Installed MN11 k=512 model or native DLL not present in environment.")
        w = load_mn11(model_path)
        self.assertEqual(w["k"], 512)
        self.assertEqual(w["m"], 32)
        safe, _ = check_psqt_overflow_safety(w)
        self.assertTrue(safe)
        max_diff, mismatches = verify_cpp_dll_parity(model_path, dll_path, SAMPLE_FENS, w)
        self.assertEqual(max_diff, 0)
        self.assertEqual(mismatches, 0)

    def test_mn10_load_save_roundtrip_bit_exact(self):
        rng = np.random.default_rng(19)
        w = {
            "arch": "MN10",
            "k": 768,
            "m": 0,
            "fb": rng.normal(0.0, 0.3, size=(768,)).astype(np.float32),
            "fw": rng.normal(0.0, 0.2, size=(4, 768, 768)).astype(np.float32),
            "psqt": rng.normal(0.0, 0.08, size=(8, 1536)).astype(np.float32),
            "d2b": rng.normal(0.04, 0.02, size=(8,)).astype(np.float32),
        }
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "syn_mn10.bin")
            save_mn11(w, p)
            self.assertEqual(os.path.getsize(p), 9_489_452)
            w2 = load_mn11(p)
        self.assertEqual(w2["arch"], "MN10")
        self.assertEqual(w2["k"], 768)
        self.assertEqual(w2["m"], 0)
        for key in ("fb", "fw", "psqt", "d2b"):
            np.testing.assert_array_equal(w[key], w2[key])

    def test_mn10_clean_weights_and_head_transform(self):
        rng = np.random.default_rng(23)
        w = {
            "arch": "MN10",
            "k": 256,
            "m": 0,
            "fb": rng.normal(0.0, 0.3, size=(256,)).astype(np.float32),
            "fw": rng.normal(0.0, 0.2, size=(4, 768, 256)).astype(np.float32),
            "psqt": rng.normal(0.0, 0.08, size=(8, 512)).astype(np.float32),
            "d2b": rng.normal(0.04, 0.02, size=(8,)).astype(np.float32),
        }
        w["psqt"][0, 0] = -5.0
        w["psqt"][0, 256] = 5.0
        cleaned = clean_weights_exact(w)
        self.assertTrue(np.all(cleaned["fw"][:, 0:8, :] == 0.0))
        self.assertTrue(np.all(cleaned["fw"][:, 56:64, :] == 0.0))
        self.assertTrue(np.all(cleaned["fw"][:, 6 * 64 : 6 * 64 + 8, :] == 0.0))
        self.assertTrue(np.all(cleaned["fw"][:, 6 * 64 + 56 : 6 * 64 + 64, :] == 0.0))
        self.assertTrue(np.all(cleaned["fw"][0, 5 * 64 + 63, :] == 0.0))
        self.assertAlmostEqual(float(cleaned["psqt"].min()), -2047.0 / 1024.0, places=6)
        self.assertAlmostEqual(float(cleaned["psqt"].max()), 2047.0 / 1024.0, places=6)

        wf, bf, turns, pbs, _ = encode_fens_mn11(SAMPLE_FENS)
        cp_orig, _ = eval_mn11_quant(w, wf, bf, turns, pbs)
        cp_clean, _ = eval_mn11_quant(cleaned, wf, bf, turns, pbs)
        np.testing.assert_array_equal(cp_orig, cp_clean)

        w_t = apply_head_transform(
            cleaned,
            {"s_base": 1.0, "stm_opp_tilt": 0.05, "tempo_base_cp": 0.0},
        )
        safe, worst = check_psqt_overflow_safety(w_t)
        self.assertTrue(safe)
        self.assertLess(worst, 1_800_000_000)
        # STM slice [:k] scaled by 1.05, OPP slice [k:] scaled by 0.95 (unclipped interior element)
        interior_stm = cleaned["psqt"][1, 5]
        interior_opp = cleaned["psqt"][1, 256 + 5]
        self.assertAlmostEqual(float(w_t["psqt"][1, 5]), float(interior_stm * 1.05), places=5)
        self.assertAlmostEqual(float(w_t["psqt"][1, 256 + 5]), float(interior_opp * 0.95), places=5)

    def test_installed_mn10_model_and_cpp_dll_parity(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        model_path = os.path.join(root, "models", "mahix_nnue_scratch_gen12_mnn10_k768.bin")
        dll_path = _default_paths()["dll"]
        if not os.path.exists(model_path) or not os.path.exists(dll_path):
            self.skipTest("Installed MN10 k=768 model or native DLL not present in environment.")
        w = load_mn11(model_path)
        self.assertEqual(w["arch"], "MN10")
        self.assertEqual(w["k"], 768)
        self.assertEqual(w["m"], 0)
        safe, _ = check_psqt_overflow_safety(w)
        self.assertTrue(safe)
        max_diff, mismatches = verify_cpp_dll_parity(model_path, dll_path, SAMPLE_FENS, w)
        self.assertEqual(max_diff, 0)
        self.assertEqual(mismatches, 0)


if __name__ == "__main__":
    unittest.main()
