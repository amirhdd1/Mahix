import os
import sys
import ctypes
import unittest
import numpy as np
import chess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.board.representation import board_to_feature_vector

FROZEN_SUITE = [
    ("Startpos", chess.STARTING_FEN),
    ("Ruy Lopez", "r1bqk2r/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 b kq - 3 7"),
    ("Sicilian Najdorf", "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6"),
    ("French Defense", "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"),
    ("Tactical Fork", "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5"),
    ("Queen vs Rook Tactical", "8/8/5k2/8/8/2K5/4Q3/6r1 w - - 0 1"),
    ("Endgame KRPvKR", "8/5pk1/4p1p1/7p/7P/4P1P1/5PK1/8 w - - 0 45"),
    ("King Under Attack", "r1b2rk1/pp1p1ppp/2p5/4q3/2B5/5Q2/P1P2PPP/R3R1K1 b - - 1 15"),
    ("King's Indian Classical", "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQK2R b KQkq - 1 6"),
    ("Slav Chebanenko", "r1bqkb1r/pp1n1ppp/2p1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 1 6"),
]


class TestEncoderParity(unittest.TestCase):
    @staticmethod
    def _dll_path() -> str:
        return os.environ.get("MAHIX_TEST_DLL") or os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")

    @staticmethod
    def _exe_path() -> str:
        return os.environ.get("MAHIX_TEST_EXE") or os.path.join(PROJECT_ROOT, "mahix_uci.exe")

    def _load_test_dll(self):
        dll_path = self._dll_path()
        if not os.path.exists(dll_path):
            self.skipTest(f"Native DLL not found: {dll_path}")
        dll = ctypes.CDLL(dll_path)
        dll.mahix_encode_features.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_float)]
        dll.mahix_encode_features.restype = None
        dll.mahix_load_nnue.argtypes = [ctypes.c_char_p]
        dll.mahix_load_nnue.restype = ctypes.c_bool
        dll.mahix_evaluate_nnue.argtypes = [ctypes.c_char_p]
        dll.mahix_evaluate_nnue.restype = ctypes.c_int
        return dll

    def _verify_nnue_eval_parity_and_uci(self, model, eval_fens, arch: str, expected_size: int):
        import subprocess
        import tempfile
        import torch
        from training.train_nnue_selfplay_scratch import CPP_LOGIT_TO_CP, encode_fens_compact_int16

        dll = self._load_test_dll()
        model.eval()
        tmp = tempfile.NamedTemporaryFile(suffix=".bin", delete=False)
        tmp.close()
        try:
            model.export_binary(tmp.name)
            self.assertEqual(os.path.getsize(tmp.name), expected_size)
            self.assertTrue(dll.mahix_load_nnue(tmp.name.encode("utf-8")))

            fens = [fen for _, fen in eval_fens]
            w_act, b_act, turns, _, _ = encode_fens_compact_int16(
                fens, np.full(len(fens), 0.5, dtype=np.float32), arch=arch
            )
            with torch.no_grad():
                probs = model(w_act, b_act, turns, use_qat=True)
                logits = torch.logit(probs)

            for (name, fen), logit in zip(eval_fens, logits):
                py_cp = int(round(logit.item() * CPP_LOGIT_TO_CP))
                cpp_cp = int(dll.mahix_evaluate_nnue(fen.encode("utf-8")))
                self.assertLessEqual(
                    abs(py_cp - cpp_cp), 1, f"{arch.upper()} parity mismatch on {name}: py={py_cp} vs cpp={cpp_cp}"
                )

                # Horizontal mirror invariance (HalfKAv2_hm)
                parts = fen.split()
                mirrored_ranks = "/".join(r[::-1] for r in parts[0].split("/"))
                hm_fen = f"{mirrored_ranks} {parts[1]} - - 0 1"
                cpp_hm_cp = int(dll.mahix_evaluate_nnue(hm_fen.encode("utf-8")))
                self.assertEqual(cpp_cp, cpp_hm_cp, f"{arch.upper()} HM mismatch on {name}: {cpp_cp} != {cpp_hm_cp}")

                # White/Black vertical flip + color swap symmetry
                vf_fen = chess.Board(fen).mirror().fen()
                cpp_vf_cp = int(dll.mahix_evaluate_nnue(vf_fen.encode("utf-8")))
                self.assertEqual(cpp_cp, cpp_vf_cp, f"{arch.upper()} W/B symmetry mismatch on {name}: {cpp_cp} != {cpp_vf_cp}")

            uci_exe = self._exe_path()
            if os.path.exists(uci_exe):
                castling_fen = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1"
                expected_ev = int(dll.mahix_evaluate_nnue(castling_fen.encode("utf-8")))
                proc = subprocess.Popen(
                    [uci_exe],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    cwd=PROJECT_ROOT,
                )
                try:
                    def send(line: str):
                        assert proc.stdin is not None
                        proc.stdin.write(line + "\n")
                        proc.stdin.flush()

                    def read_until(tok: str) -> list[str]:
                        assert proc.stdout is not None
                        lines = []
                        for ln in proc.stdout:
                            s = ln.rstrip("\r\n")
                            lines.append(s)
                            if tok in s:
                                break
                        return lines

                    send("uci")
                    read_until("uciok")
                    send(f"setoption name EvalFile value {tmp.name}")
                    send("setoption name Hash value 16")
                    send("setoption name Threads value 1")
                    send("isready")
                    ready_out = "\n".join(read_until("readyok"))
                    self.assertNotIn("WARNING: Failed to load NNUE", ready_out)

                    send(f"position fen {castling_fen}")
                    send("eval")
                    eval_lines = read_until("Eval:")
                    self.assertIn(f"Eval: {expected_ev} cp", "\n".join(eval_lines))

                    send("go depth 6")
                    go_out = "\n".join(read_until("bestmove"))
                    self.assertIn("info depth 6 ", go_out)
                    self.assertIn("bestmove ", go_out)
                    send("quit")
                    rc = proc.wait(timeout=15)
                    self.assertEqual(rc, 0)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=5)
                    if proc.stdin:
                        proc.stdin.close()
                    if proc.stdout:
                        proc.stdout.close()
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)
            default_bin = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen10.bin")
            if os.path.exists(default_bin):
                dll.mahix_load_nnue(default_bin.encode("utf-8"))

    def test_feature_encoding_parity(self):
        dll = self._load_test_dll()

        c_buf = (ctypes.c_float * 773)()
        for name, fen in FROZEN_SUITE:
            board = chess.Board(fen)
            py_features = board_to_feature_vector(board)
            dll.mahix_encode_features(fen.encode(), c_buf)
            c_features = np.ctypeslib.as_array(c_buf)
            max_diff = float(np.max(np.abs(py_features - c_features)))
            self.assertLess(max_diff, 1e-5, f"Feature mismatch on {name}: {max_diff}")

    def test_mnn8_eval_parity_and_phase2_helpers(self):
        import tempfile
        import torch
        from training.train_nnue_selfplay_scratch import (
            CPP_LOGIT_TO_CP,
            ScratchMNN7NNUE,
            compute_ply_lambda,
            encode_fens_compact_int16,
            infer_file_generation_weight,
        )

        # Verify Phase 2 ply-dependent lambda(ply) schedule
        self.assertAlmostEqual(compute_ply_lambda(8), 0.85, places=6)
        self.assertAlmostEqual(compute_ply_lambda(16), 0.85, places=6)
        self.assertAlmostEqual(compute_ply_lambda(51), 0.675, places=6)
        self.assertAlmostEqual(compute_ply_lambda(86), 0.50, places=6)
        self.assertAlmostEqual(compute_ply_lambda(120), 0.50, places=6)
        # FEN fallback: fullmove 10 white -> ply 18 -> 0.85 - 0.005*2 = 0.84
        self.assertAlmostEqual(
            compute_ply_lambda(None, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 10"),
            0.84,
            places=6,
        )

        # Verify Phase 2 generation-weighted sampling / loss weights
        all_files = [
            "data/selfplay/gen2_rescored_by_gen3.jsonl",
            "data/selfplay/gen3_vps.jsonl",
            "data/selfplay/gen4_vps.jsonl",
        ]
        self.assertAlmostEqual(infer_file_generation_weight("data/selfplay/gen4_vps.jsonl", all_files, 0.6), 1.0)
        self.assertAlmostEqual(
            infer_file_generation_weight("data/selfplay/gen2_rescored_by_gen3.jsonl", all_files, 0.6), 1.0
        )
        self.assertAlmostEqual(infer_file_generation_weight("data/selfplay/gen3_vps.jsonl", all_files, 0.6), 0.6)

        gen7_files = [
            "data/selfplay/gen7_pgn_clash_depth9.jsonl",
            "data/selfplay/gen7_vps.jsonl",
            "data/selfplay/gen6_pgn_clash_depth9.jsonl",
            "data/selfplay/gen6_vps.jsonl",
            "data/selfplay/gen6_local.jsonl",
            "data/selfplay/gen5_pgn_clash_rescored.jsonl",
            "data/selfplay/gen5_vps_tactical.jsonl",
        ]
        expected_gen7 = {
            "data/selfplay/gen7_pgn_clash_depth9.jsonl": 1.50,
            "data/selfplay/gen7_vps.jsonl": 1.00,
            "data/selfplay/gen6_pgn_clash_depth9.jsonl": 1.00,
            "data/selfplay/gen6_vps.jsonl": 0.65,
            "data/selfplay/gen6_local.jsonl": 0.65,
            "data/selfplay/gen5_pgn_clash_rescored.jsonl": 0.50,
            "data/selfplay/gen5_vps_tactical.jsonl": 0.35,
        }
        for path, exp_w in expected_gen7.items():
            self.assertAlmostEqual(
                infer_file_generation_weight(path, gen7_files, old_gen_weight=0.35, prev_gen_weight=0.65),
                exp_w,
                places=6,
                msg=f"Unexpected Gen-7 weight for {path}",
            )

        dll = self._load_test_dll()

        torch.manual_seed(123)
        model = ScratchMNN7NNUE(k=128, m=32, output_scale=1.0, is_mnn8=True)
        with torch.no_grad():
            for p in [
                model.delta_flank,
                model.delta_center,
                model.delta_adv_flank,
                model.delta_adv_center,
                model.psqt_skip_weight,
                model.d1_weight,
            ]:
                torch.nn.init.normal_(p, 0.0, 0.05)
        model.eval()

        tmp = tempfile.NamedTemporaryFile(suffix=".bin", delete=False)
        tmp.close()
        try:
            model.export_binary(tmp.name)
            self.assertTrue(dll.mahix_load_nnue(tmp.name.encode("utf-8")))

            fens = [fen for _, fen in FROZEN_SUITE]
            w_act, b_act, turns, _, _ = encode_fens_compact_int16(
                fens, np.full(len(fens), 0.5, dtype=np.float32), is_mnn8=True
            )
            probs = model(w_act, b_act, turns, use_qat=True)
            logits = torch.logit(probs)
            for (name, fen), logit in zip(FROZEN_SUITE, logits):
                py_cp = int(round(logit.item() * CPP_LOGIT_TO_CP))
                cpp_cp = int(dll.mahix_evaluate_nnue(fen.encode("utf-8")))
                self.assertLessEqual(
                    abs(py_cp - cpp_cp), 1, f"MNN8 parity mismatch on {name}: py={py_cp} vs cpp={cpp_cp}"
                )

                # Verify HalfKAv2_hm horizontal mirror invariance
                parts = fen.split()
                mirrored_ranks = "/".join(r[::-1] for r in parts[0].split("/"))
                mirrored_fen = f"{mirrored_ranks} {parts[1]} - - 0 1"
                cpp_mir_cp = int(dll.mahix_evaluate_nnue(mirrored_fen.encode("utf-8")))
                self.assertEqual(
                    cpp_cp, cpp_mir_cp, f"HalfKAv2_hm horizontal mirror mismatch on {name}: {cpp_cp} != {cpp_mir_cp}"
                )
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)
            default_bin = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen3.bin")
            if os.path.exists(default_bin):
                dll.mahix_load_nnue(default_bin.encode("utf-8"))

    def test_mnn9_eval_parity_and_symmetry(self):
        import torch
        from training.train_nnue_selfplay_scratch import ScratchMNN7NNUE, king_bucket
        from training.weight_space import ILLEGAL_PAWN_INDICES, clamp_illegal_pawn_weights

        torch.manual_seed(321)
        model = ScratchMNN7NNUE(k=256, m=32, output_scale=1.0, arch="mnn9")
        with torch.no_grad():
            for p in [
                model.delta_buckets,
                model.psqt_skip_weight,
                model.dense1.weight,
            ]:
                torch.nn.init.normal_(p, 0.0, 0.05)
            model.delta_buckets[:, 0, :].fill_(1.0)
            model.delta_buckets[:, 6 * 64 + 63, :].fill_(1.0)
        clamp_illegal_pawn_weights(model)
        for idx in ILLEGAL_PAWN_INDICES:
            self.assertEqual(float(model.delta_buckets[:, idx, :].abs().max().item()), 0.0)

        bucket_coverage_fens = [
            ("Bucket 0 (Ka1)", "3r1k2/pp3ppp/2n5/8/2B5/8/PP3PPP/K2R4 w - - 0 20"),
            ("Bucket 1 (Kg1)", "3r1k2/pp3ppp/2n5/8/2B5/8/PP3PPP/3R2K1 w - - 0 20"),
            ("Bucket 2 (Kc1)", "3r1k2/pp3ppp/2n5/8/2B5/8/PP3PPP/2KR4 w - - 0 20"),
            ("Bucket 3 (Ke1)", "3r1k2/pp3ppp/2n5/8/2B5/8/PP3PPP/3RK3 w - - 0 20"),
            ("Bucket 4 (Kg2)", "3r4/pp3pkp/2n5/8/2B5/8/PP3PKP/3R4 w - - 0 25"),
            ("Bucket 5 (Ke2)", "3r4/pp2kppp/2n5/8/2B5/8/PP2KPPP/3R4 b - - 0 25"),
            ("Bucket 6 (Kb4)", "8/pp3ppp/5k2/8/1K6/8/PP3PPP/3R4 w - - 0 35"),
            ("Bucket 7 (Kd5)", "8/pp3ppp/5k2/3K4/8/8/PP3PPP/3R4 w - - 0 35"),
        ]
        seen_buckets = set()
        for idx, (label, fen) in enumerate(bucket_coverage_fens):
            ksq = chess.Board(fen).king(chess.WHITE)
            self.assertIsNotNone(ksq, label)
            kb = king_bucket(int(ksq), side=1, arch="mnn9")
            self.assertEqual(kb, idx, f"Expected bucket {idx} on {label}, got {kb}")
            seen_buckets.add(kb)
        self.assertEqual(seen_buckets, set(range(8)))

        self._verify_nnue_eval_parity_and_uci(
            model, FROZEN_SUITE + bucket_coverage_fens, arch="mnn9", expected_size=6_410_412
        )

    def test_mnn10_wide_eval_parity_and_symmetry(self):
        import torch
        from training.train_nnue_selfplay_scratch import ScratchMNN7NNUE, king_bucket
        from training.weight_space import ILLEGAL_PAWN_INDICES, clamp_illegal_pawn_weights

        bucket_coverage_fens = [
            ("4HM Bucket 0 (Ka1)", "3r1k2/pp3ppp/2n5/8/2B5/8/PP3PPP/K2R4 w - - 0 20"),
            ("4HM Bucket 0 (Kg1)", "3r1k2/pp3ppp/2n5/8/2B5/8/PP3PPP/3R2K1 w - - 0 20"),
            ("4HM Bucket 1 (Kc1)", "3r1k2/pp3ppp/2n5/8/2B5/8/PP3PPP/2KR4 w - - 0 20"),
            ("4HM Bucket 1 (Kf2)", "3r1k2/pp3ppp/2n5/8/2B5/8/PP3KPP/3R4 w - - 0 25"),
            ("4HM Bucket 2 (Kb3)", "3r1k2/pp3ppp/2n5/8/2B5/1K6/PP3PPP/3R4 w - - 0 30"),
            ("4HM Bucket 3 (Kd5)", "8/pp3ppp/5k2/3K4/8/8/PP3PPP/3R4 w - - 0 35"),
            ("4HM Bucket 3 (Ke3)", "8/pp3ppp/5k2/8/8/4K3/PP3PPP/3R4 w - - 0 35"),
        ]
        expected_b = [0, 0, 1, 1, 2, 3, 3]
        seen = set()
        for (label, fen), exp in zip(bucket_coverage_fens, expected_b):
            ksq = chess.Board(fen).king(chess.WHITE)
            self.assertIsNotNone(ksq, label)
            kb = king_bucket(int(ksq), side=1, arch="mnn10")
            self.assertEqual(kb, exp, f"4HM bucket mismatch on {label}: {kb} != {exp}")
            seen.add(kb)
        self.assertEqual(seen, set(range(4)))

        for idx_seed, k_dim in [(410, 768), (411, 1024)]:
            torch.manual_seed(idx_seed)
            model = ScratchMNN7NNUE(k=k_dim, m=0, output_scale=1.0, arch="mnn10")
            with torch.no_grad():
                torch.nn.init.normal_(model.delta_buckets, 0.0, 0.05)
                torch.nn.init.normal_(model.psqt_skip_weight, 0.0, 0.15)
                torch.nn.init.normal_(model.d2_bias, 0.0, 0.05)
                model.delta_buckets[:, 0, :].fill_(1.0)
                model.delta_buckets[:, 6 * 64 + 63, :].fill_(1.0)
            clamp_illegal_pawn_weights(model)
            for idx in ILLEGAL_PAWN_INDICES:
                self.assertEqual(float(model.delta_buckets[:, idx, :].abs().max().item()), 0.0)
            exp_bytes = (3 + k_dim + 4 * 768 * k_dim + 8 * 2 * k_dim + 8) * 4
            self._verify_nnue_eval_parity_and_uci(
                model, FROZEN_SUITE + bucket_coverage_fens, arch="mnn10", expected_size=exp_bytes
            )

    def test_mnn11_pairwise_eval_parity_and_symmetry(self):
        import torch
        from training.train_nnue_selfplay_scratch import ScratchMNN7NNUE
        from training.weight_space import ILLEGAL_PAWN_INDICES, clamp_illegal_pawn_weights

        bucket_coverage_fens = [
            ("4HM Bucket 0 (Ka1)", "3r1k2/pp3ppp/2n5/8/2B5/8/PP3PPP/K2R4 w - - 0 20"),
            ("4HM Bucket 1 (Kc1)", "3r1k2/pp3ppp/2n5/8/2B5/8/PP3PPP/2KR4 w - - 0 20"),
            ("4HM Bucket 2 (Kb3)", "3r1k2/pp3ppp/2n5/8/2B5/1K6/PP3PPP/3R4 w - - 0 30"),
            ("4HM Bucket 3 (Kd5)", "8/pp3ppp/5k2/3K4/8/8/PP3PPP/3R4 w - - 0 35"),
        ]
        for seed, k_dim in [(512, 512), (384, 384)]:
            torch.manual_seed(seed)
            model = ScratchMNN7NNUE(k=k_dim, m=32, output_scale=1.0, arch="mnn11")
            with torch.no_grad():
                for p in [model.delta_buckets, model.psqt_skip_weight, model.dense1.weight, model.d2_bias]:
                    torch.nn.init.normal_(p, 0.0, 0.05)
                model.delta_buckets[:, 0, :].fill_(1.0)
                model.delta_buckets[:, 6 * 64 + 63, :].fill_(1.0)
            clamp_illegal_pawn_weights(model)
            for idx in ILLEGAL_PAWN_INDICES:
                self.assertEqual(float(model.delta_buckets[:, idx, :].abs().max().item()), 0.0)

            exp_bytes = (3 + k_dim + 4 * 768 * k_dim + 32 * k_dim + 32 + 8 * 32 + 8 + 8 * 32 * 32 + 8 * 32 + 8 * 32 + 8 * k_dim) * 4
            self._verify_nnue_eval_parity_and_uci(
                model, FROZEN_SUITE + bucket_coverage_fens, arch="mnn11", expected_size=exp_bytes
            )

    def test_cpp_dataset_encoder_and_encoded_dir_loader(self):
        import json
        import shutil
        import subprocess
        import tempfile
        from training.train_nnue_selfplay_scratch import (
            CPP_LOGIT_TO_CP,
            encode_fens_compact_int16,
            load_encoded_dir,
            load_jsonl_records,
        )

        uci_exe = self._exe_path()
        if not os.path.exists(uci_exe):
            self.skipTest(f"UCI executable not found: {uci_exe}")
        dll = self._load_test_dll()

        work_dir = tempfile.mkdtemp(prefix="mahix_enc_test_")
        try:
            file_specs = [
                ("gen9_pgn_clash_depth9.jsonl", 5),
                ("gen9_vps.jsonl", 8),
                ("gen8_vps.jsonl", 7),
            ]
            rows_meta = {}
            jsonl_paths = []
            gid = 0
            row_id = 0
            suite_len = len(FROZEN_SUITE)

            for fname, n_games in file_specs:
                fpath = os.path.join(work_dir, fname)
                jsonl_paths.append(fpath)
                with open(fpath, "w", encoding="utf-8") as f:
                    for _ in range(n_games):
                        g_str = f"g-{gid}"
                        for step in range(4):
                            _, fen = FROZEN_SUITE[(gid + step) % suite_len]
                            cp_val = 1000 + row_id
                            wdl_val = [1.0, 0.5, 0.0][row_id % 3]
                            ply_val = 10 + step * 2
                            if gid % 4 == 0 and step == 1:
                                rec = {"fen": fen, "cp": cp_val, "wdl": wdl_val, "game": g_str}
                            else:
                                rec = {"fen": fen, "cp": cp_val, "wdl": wdl_val, "ply": ply_val, "game": g_str}
                            f.write(json.dumps(rec) + "\n")
                            rows_meta[cp_val] = (row_id, g_str)
                            row_id += 1
                        gid += 1

            total_rows = row_id
            py_fens, py_targets, _, py_sw, py_cps, _, py_plies = load_jsonl_records(
                jsonl_paths,
                cp_scale=CPP_LOGIT_TO_CP,
                old_gen_weight=0.35,
                prev_gen_weight=None,
                return_raw_meta=True,
            )
            self.assertEqual(len(py_fens), total_rows)
            cp_to_py_idx = {int(round(float(py_cps[i]))): i for i in range(total_rows)}

            enc_dirs = {}
            for arch in ("mnn7", "mnn8", "mnn9", "mnn10"):
                out_dir = os.path.join(work_dir, f"enc_{arch}")
                enc_dirs[arch] = out_dir
                cmd = [
                    uci_exe,
                    "encode",
                    arch,
                    out_dir,
                    "2",
                    "42",
                    "0.20",
                    "16",
                    "-1",
                    "0.35",
                ] + jsonl_paths
                res = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
                self.assertIn("Encoded ", res.stdout)

                py_w, py_b, py_t, _, py_sw_t = encode_fens_compact_int16(
                    py_fens, py_targets, py_sw, arch=arch
                )

                w_tr, b_tr, t_tr, _, sw_tr, w_val, b_val, t_val, _, sw_val, cp_tr, _, meta = load_encoded_dir(
                    out_dir,
                    expected_arch=arch,
                    cp_scale=CPP_LOGIT_TO_CP,
                    lambda_start=0.85,
                    lambda_end=0.50,
                    static_lambda=None,
                    endgame_weight_mult=1.0,
                )
                self.assertEqual(int(meta["n_train"]) + int(meta["n_val"]), total_rows)
                self.assertGreater(int(meta["n_train"]), 0)
                self.assertGreater(int(meta["n_val"]), 0)

                tr_games = {rows_meta[int(round(float(c)))][1] for c in cp_tr.numpy()}
                va_cps = np.fromfile(os.path.join(out_dir, "val_cp.bin"), dtype=np.float32)
                va_games = {rows_meta[int(round(float(c)))][1] for c in va_cps}
                self.assertTrue(tr_games.isdisjoint(va_games), f"Game leakage detected for {arch}")

                tr_ply_arr = np.fromfile(os.path.join(out_dir, "train_ply.bin"), dtype=np.int16)
                va_ply_arr = np.fromfile(os.path.join(out_dir, "val_ply.bin"), dtype=np.int16)

                def _assert_split_exact(w_s, b_s, t_s, sw_s, cp_s, ply_s):
                    for j in range(len(cp_s)):
                        pi = cp_to_py_idx[int(round(float(cp_s[j])))]
                        self.assertTrue(np.array_equal(w_s[j].numpy(), py_w[pi].numpy()))
                        self.assertTrue(np.array_equal(b_s[j].numpy(), py_b[pi].numpy()))
                        self.assertEqual(int(t_s[j].item()), int(py_t[pi].item()))
                        self.assertAlmostEqual(float(sw_s[j].item()), float(py_sw_t[pi].item()), places=5)
                        self.assertEqual(int(ply_s[j]), int(py_plies[pi]))

                _assert_split_exact(w_tr, b_tr, t_tr, sw_tr, cp_tr.numpy(), tr_ply_arr)
                _assert_split_exact(w_val, b_val, t_val, sw_val, va_cps, va_ply_arr)

            train_script = os.path.join(PROJECT_ROOT, "training", "train_nnue_selfplay_scratch.py")
            for train_arch, hidden_k, args_extra in [
                ("mnn10", "256", ["--no-irls-head-fit"]),
                ("mnn11", "256", ["--no-irls-head-fit"]),
                ("mnn11", "384", ["--no-irls-head-fit"]),
            ]:
                out_bin = os.path.join(work_dir, f"smoke_{train_arch}_k{hidden_k}.bin")
                cmd = [
                    sys.executable,
                    train_script,
                    "--arch",
                    train_arch,
                    "--hidden-size",
                    hidden_k,
                    "--encoded-dir",
                    enc_dirs["mnn10"],
                    "--out",
                    out_bin,
                    "--epochs",
                    "1",
                    "--batch-size",
                    "16",
                    "--allow-small-dataset",
                    "--save-late-epochs",
                    "0",
                    "--no-gpu-preload",
                ] + args_extra
                tr_res = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
                self.assertIn("Loaded MED1 encoded split", tr_res.stdout)
                self.assertTrue(os.path.exists(out_bin))
                self.assertTrue(dll.mahix_load_nnue(out_bin.encode("utf-8")))
        finally:
            default_bin = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen10.bin")
            if os.path.exists(default_bin):
                dll.mahix_load_nnue(default_bin.encode("utf-8"))
            shutil.rmtree(work_dir, ignore_errors=True)

    def test_weight_space_module(self):
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from training.train_nnue_selfplay_scratch import ScratchMNN7NNUE, encode_fens_compact_int16
        from training.weight_space import (
            ILLEGAL_PAWN_INDICES,
            ModelEMA,
            clamp_illegal_pawn_weights,
            evaluate_qat_power_loss,
            fit_phase_output_heads_irls,
            run_specialist_task_vector_merge,
        )

        torch.manual_seed(99)
        model = ScratchMNN7NNUE(k=128, m=32, output_scale=1.0, is_mnn8=True)
        with torch.no_grad():
            model.w_shared[0].fill_(1.0)
            model.delta_flank[63].fill_(1.0)
        clamp_illegal_pawn_weights(model)
        for idx in ILLEGAL_PAWN_INDICES:
            self.assertEqual(float(model.w_shared[idx].abs().max().item()), 0.0)
            self.assertEqual(float(model.delta_flank[idx].abs().max().item()), 0.0)

        ema = ModelEMA(model, beta=0.9)
        with torch.no_grad():
            model.d2_bias.fill_(0.5)
        ema.update(model)
        ema.copy_to(model)
        self.assertAlmostEqual(float(model.d2_bias[0].item()), 0.05, places=5)

        fens = [fen for _, fen in FROZEN_SUITE] * 20
        targets = np.linspace(0.15, 0.85, len(fens), dtype=np.float32)
        w_t, b_t, turns_t, y_t, sw_t = encode_fens_compact_int16(fens, targets, is_mnn8=True)
        loader = DataLoader(TensorDataset(w_t, b_t, turns_t, y_t, sw_t), batch_size=64, shuffle=False)
        device = torch.device("cpu")

        loss_before = evaluate_qat_power_loss(model, loader, device, loss_exponent=2.5)
        fit_phase_output_heads_irls(model, loader, device, loss_exponent=2.5, num_steps=3)
        loss_after = evaluate_qat_power_loss(model, loader, device, loss_exponent=2.5)
        self.assertLessEqual(loss_after, loss_before + 1e-6)

        _, _, merged_loss = run_specialist_task_vector_merge(
            model,
            w_t,
            b_t,
            turns_t,
            y_t,
            sw_t,
            val_loader=loader,
            device=device,
            base_loss_exponent=2.5,
            batch_size=64,
        )
        self.assertLessEqual(merged_loss, loss_after + 1e-6)


if __name__ == "__main__":
    unittest.main()
