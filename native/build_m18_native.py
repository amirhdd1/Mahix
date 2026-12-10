import argparse
import os
import shutil
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NATIVE_DIR = os.path.join(PROJECT_ROOT, "native")
TOOLCHAIN_BIN = os.path.join(PROJECT_ROOT, "tools", "toolchain", "w64devkit", "bin")


def resolve_compiler(env: dict) -> str:
    if sys.platform == "win32":
        if os.path.isdir(TOOLCHAIN_BIN):
            env["PATH"] = TOOLCHAIN_BIN + os.pathsep + env.get("PATH", "")
            gxx = os.path.join(TOOLCHAIN_BIN, "g++.exe")
            if os.path.exists(gxx):
                return gxx
        found = shutil.which("g++", path=env.get("PATH"))
        if found:
            return found
        print(f"Error: Compiler not found at {TOOLCHAIN_BIN} or PATH")
        sys.exit(1)
    else:
        found = shutil.which("g++", path=env.get("PATH"))
        if not found:
            print("Error: g++ not found in PATH")
            sys.exit(1)
        return found


def safe_rotate_existing(target_path: str) -> str:
    old_path = target_path + ".old"
    if os.path.exists(old_path):
        try:
            os.remove(old_path)
        except Exception:
            pass
    if os.path.exists(target_path):
        try:
            os.replace(target_path, old_path)
        except Exception:
            pass
    return old_path


def cleanup_backups(*paths: str) -> None:
    for p in paths:
        if p and os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass


def compile_objects(
    gxx: str,
    sources: list[str],
    obj_dir: str,
    flags: list[str],
    inc_flags: list[str],
    env: dict,
    extra_per_src: dict[str, list[str]] | None = None,
) -> list[str]:
    objs = []
    for src in sources:
        stem = os.path.splitext(os.path.basename(src))[0]
        obj_path = os.path.join(obj_dir, f"{stem}.o").replace("\\", "/")
        per_flags = (extra_per_src or {}).get(src, [])
        cmd = [gxx, "-c", src, "-o", obj_path] + flags + per_flags + inc_flags
        res = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"Object compilation failed for {src}:\n{res.stderr}")
            sys.exit(1)
        objs.append(obj_path)
    return objs


def main():
    parser = argparse.ArgumentParser(description="Build Mahix M18 C++ Core (Shared Library & UCI Binary)")
    parser.add_argument(
        "--pgo",
        dest="pgo",
        action="store_true",
        default=True,
        help="Enable 2-stage Profile-Guided Optimization via `bench 10` (default: enabled)",
    )
    parser.add_argument(
        "--no-pgo",
        dest="pgo",
        action="store_false",
        help="Disable PGO for fast development compiles",
    )
    parser.add_argument(
        "--arch",
        choices=["x86-64-v3", "native"],
        default="x86-64-v3",
        help="Target CPU architecture flag (default: x86-64-v3; use native for AVX-VNNI / host tuning)",
    )
    parser.add_argument(
        "--exe-only",
        action="store_true",
        help="Compile only the standalone UCI executable (skip shared library)",
    )
    parser.add_argument(
        "--pgo-extra-eval",
        default=os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen11_mnn7.bin"),
        help="Optional secondary NNUE weights path to also profile with `bench 9` during PGO Stage 2",
    )
    args = parser.parse_args()

    env = os.environ.copy()
    gxx = resolve_compiler(env)
    is_win = sys.platform == "win32"

    common_sources = [
        "native/mahix_m18_core/bitboard.cpp",
        "native/mahix_m18_core/zobrist.cpp",
        "native/mahix_m18_core/position.cpp",
        "native/mahix_m18_core/classical_eval.cpp",
        "native/mahix_m18_core/evaluator.cpp",
        "native/mahix_m18_core/nnue.cpp",
        "native/mahix_m18_core/transposition_table.cpp",
        "native/mahix_m18_core/search.cpp",
        "native/mahix_m18_core/pyrrhic/tbprobe.cpp",
    ]
    c_api_src = "native/mahix_m18_core/c_api.cpp"
    uci_src = "native/mahix_m18_core/uci_main.cpp"

    arch_flags = (
        ["-march=native"]
        if args.arch == "native"
        else ["-march=x86-64-v3", "-mavx2", "-mfma", "-mbmi2", "-mpopcnt"]
    )
    base_opt_flags = (
        ["-std=c++20", "-O3"]
        + arch_flags
        + ["-flto=auto", "-DNDEBUG", "-ffast-math", "-fno-rtti"]
    )
    if not is_win:
        base_opt_flags.extend(["-pthread", "-fPIC"])

    inc_flags = ["-I", "native/mahix_m18_core", "-I", "native/include/onnxruntime"]
    link_tail = ["-s"] + (["-lwinmm"] if is_win else [])

    dll_ext = ".dll" if is_win else ".so"
    exe_ext = ".exe" if is_win else ""
    dll_out = os.path.join(NATIVE_DIR, f"mahix_m18_core{dll_ext}")
    exe_out = os.path.join(NATIVE_DIR, f"mahix_uci{exe_ext}")
    root_exe = os.path.join(PROJECT_ROOT, f"mahix_uci{exe_ext}")

    work_dir = os.path.join(NATIVE_DIR, "_pgo_build")
    obj_dir = os.path.join("native", "_pgo_build", "objs")
    obj_dir_abs = os.path.join(PROJECT_ROOT, obj_dir)

    mode_str = "PGO (bench 10)" if args.pgo else "Standard (no-PGO)"
    print(f"Building Mahix Native C++ Core [{mode_str}, arch={args.arch}]...")

    if os.path.exists(work_dir):
        shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(obj_dir_abs, exist_ok=True)

    try:
        pgo_use_flags: list[str] = []
        extra_per_src: dict[str, list[str]] = {}

        if args.pgo:
            pgo_exe = os.path.join(work_dir, f"mahix_uci_pgo_gen{exe_ext}")
            # Stage 1 compiles per-TU objects without LTO using relative obj_dir so .gcda files
            # land deterministically right next to each <stem>.o without Windows C: colon mangling
            stage1_flags = [f for f in base_opt_flags if not f.startswith("-flto")] + ["-fprofile-generate"]
            print("  [PGO 1/3] Compiling instrumented objects & UCI binary...")
            gen_objs = compile_objects(
                gxx, common_sources + [uci_src], obj_dir, stage1_flags, inc_flags, env
            )
            cmd_link_gen = [gxx] + stage1_flags + gen_objs + ["-o", pgo_exe] + (["-lwinmm"] if is_win else [])
            res_gen = subprocess.run(cmd_link_gen, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
            if res_gen.returncode != 0:
                print("PGO Stage 1 link failed:\n", res_gen.stderr)
                sys.exit(1)

            print("  [PGO 2/3] Running `bench 10` profile workload...")
            res_prof = subprocess.run([pgo_exe, "bench", "10"], cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
            if res_prof.returncode != 0:
                print("PGO `bench 10` run failed:\n", res_prof.stderr)
                sys.exit(1)

            if args.pgo_extra_eval:
                extra_eval_path = (
                    args.pgo_extra_eval
                    if os.path.isabs(args.pgo_extra_eval)
                    else os.path.join(PROJECT_ROOT, args.pgo_extra_eval)
                )
                if os.path.exists(extra_eval_path):
                    print(f"  [PGO 2/3] Running secondary `bench 9` profile pass on {os.path.basename(extra_eval_path)}...")
                    uci_script = f"setoption name EvalFile value {extra_eval_path}\nbench 9\nquit\n"
                    res_extra = subprocess.run(
                        [pgo_exe], input=uci_script, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True
                    )
                    if res_extra.returncode != 0:
                        print("PGO secondary `bench 9` run failed:\n", res_extra.stderr)
                        sys.exit(1)

            gcda_files = [f for f in os.listdir(obj_dir_abs) if f.endswith(".gcda")]
            print(f"  [PGO 2/3] Collected {len(gcda_files)} profile (.gcda) files: {sorted(gcda_files)}")
            if len(gcda_files) == 0:
                print("Error: PGO Stage 2 produced 0 .gcda files!")
                sys.exit(1)

            pgo_use_flags = [
                "-fprofile-use",
                "-fprofile-correction",
            ]
            extra_per_src = {c_api_src: ["-Wno-missing-profile"]}
            print("  [PGO 3/3] Recompiling final PGO + LTO optimized objects & targets...")

        all_needed = common_sources + ([uci_src] if args.exe_only else [c_api_src, uci_src])
        compiled_map: dict[str, str] = {}
        objs_list = compile_objects(
            gxx, all_needed, obj_dir, base_opt_flags + pgo_use_flags, inc_flags, env, extra_per_src
        )
        for src, obj_p in zip(all_needed, objs_list):
            compiled_map[src] = obj_p

        common_objs = [compiled_map[s] for s in common_sources]

        old_dll = None
        if not args.exe_only:
            old_dll = safe_rotate_existing(dll_out)
            dll_static = ["-static", "-static-libgcc", "-static-libstdc++"] if is_win else []
            cmd_dll = (
                [gxx]
                + base_opt_flags
                + pgo_use_flags
                + ["-shared"]
                + common_objs
                + [compiled_map[c_api_src]]
                + ["-o", dll_out]
                + dll_static
                + link_tail
            )
            print(f"Linking {dll_out}...")
            res = subprocess.run(cmd_dll, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
            if res.returncode != 0:
                print("Shared library link failed:\n", res.stderr)
                sys.exit(1)
            print(f"{os.path.basename(dll_out)} build succeeded!")

        old_exe = safe_rotate_existing(exe_out)
        exe_static = ["-static"] if is_win else []
        cmd_exe = (
            [gxx]
            + base_opt_flags
            + pgo_use_flags
            + common_objs
            + [compiled_map[uci_src]]
            + ["-o", exe_out]
            + exe_static
            + link_tail
        )
        print(f"Linking {exe_out}...")
        res_exe = subprocess.run(cmd_exe, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
        if res_exe.returncode != 0:
            print("Executable link failed:\n", res_exe.stderr)
            sys.exit(1)
        print(f"{os.path.basename(exe_out)} build succeeded!")

        old_root = safe_rotate_existing(root_exe)
        try:
            shutil.copy2(exe_out, root_exe)
            print(f"Copied standalone UCI binary to {root_exe}")
        except Exception as e:
            print(f"Warning: could not copy to {root_exe}: {e}")

        cleanup_backups(old_dll, old_exe, old_root)
    finally:
        if os.path.exists(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
