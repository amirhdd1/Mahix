import os
import sys
import shutil
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NATIVE_DIR = os.path.join(PROJECT_ROOT, "native")
TOOLCHAIN_BIN = os.path.join(PROJECT_ROOT, "tools", "toolchain", "w64devkit", "bin")

def main():
    env = os.environ.copy()
    env["PATH"] = TOOLCHAIN_BIN + os.pathsep + env.get("PATH", "")

    gxx = os.path.join(TOOLCHAIN_BIN, "g++.exe")
    if not os.path.exists(gxx):
        print(f"Error: Compiler not found at {gxx}")
        sys.exit(1)

    print("Building Mahix Native C++ Core (mahix_m18_core.dll & mahix_uci.exe)...")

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
    dll_sources = common_sources + ["native/mahix_m18_core/c_api.cpp"]
    exe_sources = common_sources + ["native/mahix_m18_core/uci_main.cpp"]

    opt_flags = [
        "-std=c++20", "-O3", "-march=x86-64-v3", "-mavx2", "-mfma",
        "-mbmi2", "-mpopcnt", "-flto", "-DNDEBUG", "-ffast-math"
    ]

    dll_out = os.path.join(NATIVE_DIR, "mahix_m18_core.dll")
    old_dll = os.path.join(NATIVE_DIR, "mahix_m18_core.old.dll")
    if os.path.exists(old_dll):
        try:
            os.remove(old_dll)
        except Exception:
            pass
    if os.path.exists(dll_out):
        try:
            os.replace(dll_out, old_dll)
        except Exception:
            pass

    cmd_dll = [gxx] + opt_flags + [
        "-shared",
        "-I", "native/mahix_m18_core",
        "-I", "native/include/onnxruntime",
        "-o", dll_out
    ] + dll_sources + ["-lwinmm"]

    print(f"Compiling {dll_out}...")
    res = subprocess.run(cmd_dll, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print("DLL compilation failed:\n", res.stderr)
        sys.exit(1)
    print("mahix_m18_core.dll compilation succeeded!")

    exe_out = os.path.join(NATIVE_DIR, "mahix_uci.exe")
    old_exe = os.path.join(NATIVE_DIR, "mahix_uci.old.exe")
    if os.path.exists(old_exe):
        try:
            os.remove(old_exe)
        except Exception:
            pass
    if os.path.exists(exe_out):
        try:
            os.replace(exe_out, old_exe)
        except Exception:
            pass

    cmd_exe = [gxx] + opt_flags + [
        "-I", "native/mahix_m18_core",
        "-I", "native/include/onnxruntime",
        "-o", exe_out
    ] + exe_sources + ["-lwinmm"]

    print(f"Compiling {exe_out}...")
    res_exe = subprocess.run(cmd_exe, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
    if res_exe.returncode != 0:
        print("EXE compilation failed:\n", res_exe.stderr)
        sys.exit(1)
    print("mahix_uci.exe compilation succeeded!")

    root_exe = os.path.join(PROJECT_ROOT, "mahix_uci.exe")
    try:
        shutil.copy2(exe_out, root_exe)
        print(f"Copied standalone UCI binary to {root_exe}")
    except Exception:
        pass

    for backup in (old_dll, old_exe):
        if os.path.exists(backup):
            try:
                os.remove(backup)
            except Exception:
                pass

if __name__ == "__main__":
    main()
