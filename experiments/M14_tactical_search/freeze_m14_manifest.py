"""
experiments/M14_tactical_search/freeze_m14_manifest.py — Cryptographic Candidate Freeze for Milestone 14.1
Generates SHA-256 hashes for all M14 artifacts and verifies immutability of certified baseline artifacts.
"""

import os
import sys
import hashlib
import json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().upper()

def main():
    print("=" * 80)
    print("MILESTONE 14.1 — CRYPTOGRAPHIC CANDIDATE FREEZE & AUDIT")
    print("=" * 80)

    # 1. Baseline verification
    baseline_artifacts = {
        "native/mahix_core.dll": "4AA3DA8062149638EF9C2035378E919137E4639255F29F847EA738FD2E5E7F0F",
        "models/fixed_t1_v2.onnx": "049CB32289DB9A453B6BC735300443EB3B8CABB990D1794A170D7081B7074861",
        "configs/candidates/ta_v2.json": "05F81C152169092F0A8FA80BF8B2DF34369D076E8C9186B566882E7D3B92B3AF",
        "configs/candidates/d_baseline.json": "405CCAB4B2F3A478EDF58DE1C34EF07A55AD8E0F53C16E913CF6DFDD314F4D35"
    }

    baseline_status = {}
    all_baseline_passed = True
    for rel_path, expected_hash in baseline_artifacts.items():
        full_path = os.path.join(PROJECT_ROOT, rel_path)
        actual_hash = compute_sha256(full_path)
        match = (actual_hash == expected_hash)
        if not match:
            all_baseline_passed = False
        baseline_status[rel_path] = {
            "expected_sha256": expected_hash,
            "actual_sha256": actual_hash,
            "intact": match
        }
        status_str = "[VERIFIED INTACT]" if match else "[FAILED MISMATCH]"
        print(f"  {rel_path:36s} : {actual_hash[:16]}... {status_str}")

    assert all_baseline_passed, "Baseline artifact integrity violated!"
    print("\n[CONFIRMED] All certified baseline artifacts are 100% UNMODIFIED.")

    # 2. Experimental M14 Candidate Freeze
    m14_artifacts = [
        "native/mahix_m14_core.dll",
        "configs/candidates/m14_ta_v2_synergy.json",
        "configs/candidates/m14_ta_v2_see_ordering.json",
        "experiments/M14_tactical_search/run_tactical_benchmark.py",
        "experiments/M14_tactical_search/build_tactical_suite.py",
        "experiments/M14_tactical_search/tactical_benchmark_suite.json",
        "experiments/M14_tactical_search/search_instrumentation.py",
        "experiments/M14_tactical_search/run_tactical_tournament.py"
    ]

    m14_manifest = {}
    print("\n--- FREEZING M14 EXPERIMENTAL ARTIFACTS ---")
    for rel_path in m14_artifacts:
        full_path = os.path.join(PROJECT_ROOT, rel_path)
        h = compute_sha256(full_path)
        sz = os.path.getsize(full_path)
        m14_manifest[rel_path] = {
            "sha256": h,
            "size_bytes": sz
        }
        print(f"  {rel_path:60s} : {h[:16]}... ({sz:,} bytes)")

    out_file = os.path.join(PROJECT_ROOT, "experiments", "M14_tactical_search", "m14_manifest.json")
    with open(out_file, "w") as f:
        json.dump({
            "milestone": "14.1",
            "timestamp": "2026-10-11T22:25:00Z",
            "baseline_verification": baseline_status,
            "m14_frozen_artifacts": m14_manifest
        }, f, indent=2)

    print(f"\nSaved cryptographic freeze manifest to: {out_file}")
    print("=" * 80)

if __name__ == "__main__":
    main()
