import os
import sys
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

    print("Building Mahix Milestone 17 Native C++ Core (mahix_m17_core.dll)...")

    core_sources = [
        "native/mahix_m17_core/bitboard.cpp",
        "native/mahix_m17_core/zobrist.cpp",
        "native/mahix_m17_core/position.cpp",
        "native/mahix_m17_core/evaluator.cpp",
        "native/mahix_m17_core/transposition_table.cpp",
        "native/mahix_m17_core/search.cpp",
        "native/mahix_m17_core/c_api.cpp",
    ]

    dll_out = os.path.join(NATIVE_DIR, "mahix_m17_core.dll")
    cmd_dll = [
        gxx, "-std=c++20", "-O3", "-shared",
        "-I", "native/mahix_m17_core",
        "-I", "native/include/onnxruntime",
        "-o", dll_out
    ] + core_sources + ["-lwinmm"]

    print(f"Compiling {dll_out}...")
    res = subprocess.run(cmd_dll, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print("DLL compilation failed:\n", res.stderr)
        sys.exit(1)
    print("mahix_m17_core.dll compilation succeeded!")

if __name__ == "__main__":
    main()
