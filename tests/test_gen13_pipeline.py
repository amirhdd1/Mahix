#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only

import json
import os
from pathlib import Path
import tempfile
import unittest

import scripts.drain_gen12_all as drain12
import scripts.drain_gen13_all as drain13
import scripts.optimize_nnue_weights as opt_w
import scripts.run_local_gen13_datagen as run13


VALID_LINE_1 = json.dumps({
    "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "cp": 15,
    "wdl": 0.5,
    "ply": 0,
    "game": "1800000001000-1",
}) + "\n"

VALID_LINE_2 = json.dumps({
    "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "cp": -10,
    "wdl": 0.5,
    "ply": 1,
    "game": "1800000001000-1",
}) + "\n"

VALID_LINE_3 = json.dumps({
    "fen": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "cp": 20,
    "wdl": 1.0,
    "ply": 2,
    "game": "1800000002000-1",
}) + "\n"


class TestGen13Pipeline(unittest.TestCase):
    def test_route_drive_filename(self):
        self.assertEqual(drain13.route_drive_filename("gen13_pg2_20261223_0001.jsonl"), "gen13_pg2.jsonl")
        self.assertEqual(drain13.route_drive_filename("gen13_laptop_20261223_0001.jsonl"), "gen13_laptop.jsonl")
        self.assertEqual(drain13.route_drive_filename("gen13_local_20261223_0001.jsonl"), "gen13_laptop.jsonl")
        self.assertEqual(drain13.route_drive_filename("gen13_sp11_20261223_0001.jsonl"), "gen13_sp11.jsonl")
        self.assertEqual(drain13.route_drive_filename("gen13_surfacepro11_20261223_0001.jsonl"), "gen13_sp11.jsonl")
        self.assertEqual(drain13.route_drive_filename("gen13_amireda_chunk1.jsonl"), "gen13_amireda.jsonl")
        self.assertEqual(drain13.route_drive_filename("gen13_remote3_chunk1.jsonl"), "gen13_remote3.jsonl")
        self.assertEqual(drain13.route_drive_filename("gen13_remote2_chunk1.jsonl"), "gen13_remote2.jsonl")
        self.assertEqual(drain13.route_drive_filename("gen13_remote_chunk1.jsonl"), "gen13_remote.jsonl")
        self.assertEqual(drain13.route_drive_filename("gen13_offline_chunk1.jsonl"), "gen13_offline.jsonl")
        # Dynamic worker fallback
        self.assertEqual(drain13.route_drive_filename("gen13_NewBox-2_001.jsonl"), "gen13_newbox-2.jsonl")
        # Rejected inputs
        self.assertIsNone(drain13.route_drive_filename("gen12_pg2_001.jsonl"))
        self.assertIsNone(drain13.route_drive_filename("gen13_pg2_001.jsonl.tmp"))
        self.assertIsNone(drain13.route_drive_filename("notes.txt"))

    def test_drain_remote_validation_dedup_and_zero_chunk_cache(self):
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td)
            # First pass: 1 valid+corrupt mixed chunk, 1 content-duplicate under new filename, 1 corrupt-only chunk, 1 gen12 ignored
            remote_files = {
                "f1": ("gen13_laptop_001.jsonl", (VALID_LINE_1 + "{bad json\n" + VALID_LINE_2).encode("utf-8")),
                "f2": ("gen13_laptop_002_dup.jsonl", (VALID_LINE_1 + VALID_LINE_2).encode("utf-8")),
                "f3": ("gen13_laptop_003_corrupt.jsonl", b"not json at all\n{\"fen\":\"only\"}\n"),
                "f4": ("gen12_ignored_001.jsonl", VALID_LINE_3.encode("utf-8")),
            }
            deleted: list[str] = []

            def fake_list():
                return [{"id": fid, "name": meta[0]} for fid, meta in remote_files.items()]

            def fake_download(fid: str, dst: Path):
                dst.write_bytes(remote_files[fid][1])
                return True, ""

            def fake_delete(fid: str, fname: str):
                deleted.append(fid)
                return True

            stats = drain13.drain_remote(
                selfplay_dir=sp,
                gdrive_folder_id="dummy",
                rclone_remote="",
                max_workers=1,
                list_fn=fake_list,
                download_fn=fake_download,
                delete_fn=fake_delete,
            )
            self.assertEqual(stats, {"gen13_laptop.jsonl": (1, 2)})
            # f1 (merged) and f2 (content dup) deleted; f3 (corrupt) NOT deleted; f4 (gen12) ignored
            self.assertEqual(set(deleted), {"f1", "f2"})
            out_lines = (sp / "gen13_laptop.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(out_lines), 2)
            # No *_chunks cache directory left behind
            self.assertEqual(list(sp.glob("*_chunks")), [])
            self.assertFalse((sp / drain13.TMP_DIRNAME).exists())

            # Second pass: re-seeing f1 filename must delete without downloading; new f5 merges cleanly
            downloaded_pass2: list[str] = []
            deleted_pass2: list[str] = []
            remote_pass2 = {
                "f1_again": ("gen13_laptop_001.jsonl", VALID_LINE_1.encode("utf-8")),
                "f5": ("gen13_laptop_005_new.jsonl", VALID_LINE_3.encode("utf-8")),
            }

            stats2 = drain13.drain_remote(
                selfplay_dir=sp,
                gdrive_folder_id="dummy",
                rclone_remote="",
                max_workers=1,
                list_fn=lambda: [{"id": k, "name": v[0]} for k, v in remote_pass2.items()],
                download_fn=lambda fid, dst: (
                    downloaded_pass2.append(fid),
                    dst.write_bytes(remote_pass2[fid][1]),
                ) and (True, ""),
                delete_fn=lambda fid, fname: (deleted_pass2.append(fid), True)[1],
            )
            self.assertEqual(downloaded_pass2, ["f5"])
            self.assertEqual(set(deleted_pass2), {"f1_again", "f5"})
            self.assertEqual(stats2, {"gen13_laptop.jsonl": (1, 1)})
            self.assertEqual(len((sp / "gen13_laptop.jsonl").read_text(encoding="utf-8").splitlines()), 3)

            # Verify compact state file exists and records both filenames & content sigs
            state = json.loads((sp / drain13.STATE_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(
                state["routes"]["gen13_laptop.jsonl"]["filenames"],
                ["gen13_laptop_001.jsonl", "gen13_laptop_002_dup.jsonl", "gen13_laptop_005_new.jsonl"],
            )

    def test_drain_gen12_removed_retired_workers(self):
        self.assertFalse(hasattr(drain12, "drain_vps1"))
        self.assertFalse(hasattr(drain12, "drain_ux305"))
        self.assertFalse(hasattr(drain12, "drain_surface_pro4"))
        self.assertTrue(hasattr(drain12, "drain_gdrive"))

    def test_run_local_gen13_merge_and_salvage(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tmp_dir = root / "gen13_pg2_chunks"
            pending_dir = tmp_dir / "pending_upload"
            out_path = root / "gen13_pg2.jsonl"
            tmp_dir.mkdir(parents=True)

            # Hub mode merge_valid_chunk
            chunk1 = tmp_dir / "gen13_pg2_20261223_000001.jsonl.tmp"
            chunk1.write_text(VALID_LINE_1 + "corrupt\n" + VALID_LINE_2, encoding="utf-8")
            self.assertEqual(run13.merge_valid_chunk(chunk1, out_path), 2)
            chunk1.unlink()

            # Hub mode salvage_leftovers
            leftover = tmp_dir / "gen13_pg2_20261223_000002.jsonl.tmp"
            leftover.write_text(VALID_LINE_3 + "{\"missing\":\"keys\"}\n", encoding="utf-8")
            salvaged = run13.salvage_leftovers(tmp_dir, "pg2", out_path, pending_dir, upload_mode=False)
            self.assertEqual(salvaged, 1)
            self.assertFalse(leftover.exists())
            self.assertEqual(len(out_path.read_text(encoding="utf-8").splitlines()), 3)

            # Satellite mode salvage_leftovers
            sat_leftover = tmp_dir / "gen13_pg2_20261223_000003.jsonl.tmp"
            sat_leftover.write_text(VALID_LINE_1, encoding="utf-8")
            sat_salvaged = run13.salvage_leftovers(tmp_dir, "pg2", out_path, pending_dir, upload_mode=True)
            self.assertEqual(sat_salvaged, 1)
            self.assertFalse(sat_leftover.exists())
            staged = pending_dir / "gen13_pg2_20261223_000003.jsonl"
            self.assertTrue(staged.exists())
            self.assertEqual(len(staged.read_text(encoding="utf-8").splitlines()), 1)

    def test_validate_expected_nnue(self):
        run13.validate_expected_nnue("models/mahix_nnue_scratch_gen12_mnn10_k768.bin", "")
        run13.validate_expected_nnue("models/mahix_nnue_scratch_gen12_mnn10_k768.bin", "GEN12")
        with self.assertRaises(ValueError):
            run13.validate_expected_nnue("models/mahix_nnue_scratch_gen11_mnn11_k512.bin", "gen12")

    def test_optimize_discover_default_jsonls(self):
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "data" / "selfplay"
            sp.mkdir(parents=True)
            self.assertEqual(opt_w._discover_default_jsonls(td), [])

            g12_b = sp / "gen12_local.jsonl"
            g12_a = sp / "gen12_remote3.jsonl"
            g12_b.write_text("", encoding="utf-8")
            g12_a.write_text("", encoding="utf-8")
            self.assertEqual(
                [os.path.basename(p) for p in opt_w._discover_default_jsonls(td)],
                ["gen12_local.jsonl", "gen12_remote3.jsonl"],
            )

            g13 = sp / "gen13_pg2.jsonl"
            g13.write_text("", encoding="utf-8")
            self.assertEqual(
                [os.path.basename(p) for p in opt_w._discover_default_jsonls(td)],
                ["gen13_pg2.jsonl"],
            )


if __name__ == "__main__":
    unittest.main()
