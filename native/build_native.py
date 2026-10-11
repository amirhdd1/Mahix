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

    print("Building Mahix Native C++ Core and Test Suite...")

    core_sources = [
        "native/mahix_core/bitboard.cpp",
        "native/mahix_core/zobrist.cpp",
        "native/mahix_core/position.cpp",
        "native/mahix_core/evaluator.cpp",
        "native/mahix_core/transposition_table.cpp",
        "native/mahix_core/search.cpp",
        "native/mahix_core/c_api.cpp",
    ]

    # 1. Compile shared library: native/mahix_core.dll
    dll_out = os.path.join(NATIVE_DIR, "mahix_core.dll")
    cmd_dll = [
        gxx, "-std=c++20", "-O3", "-shared",
        "-I", "native/mahix_core",
        "-I", "native/include/onnxruntime",
        "-o", dll_out
    ] + core_sources + ["-lwinmm"]

    print(f"Compiling {dll_out}...")
    res = subprocess.run(cmd_dll, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print("DLL compilation failed:\n", res.stderr)
        sys.exit(1)
    print("DLL compilation succeeded!")

    # 2. Compile perft_tests.exe
    perft_out = os.path.join(NATIVE_DIR, "tests", "perft_tests.exe")
    cmd_perft = [
        gxx, "-std=c++20", "-O3",
        "-I", "native/mahix_core",
        "-o", perft_out,
        "native/tests/perft_test.cpp",
        "native/mahix_core/bitboard.cpp",
        "native/mahix_core/zobrist.cpp",
        "native/mahix_core/position.cpp"
    ]
    print(f"Compiling {perft_out}...")
    res = subprocess.run(cmd_perft, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print("perft_tests compilation failed:\n", res.stderr)
        sys.exit(1)
    print("perft_tests compiled!")

    # 3. Compile differential_tests.exe
    diff_out = os.path.join(NATIVE_DIR, "tests", "differential_tests.exe")
    cmd_diff = [
        gxx, "-std=c++20", "-O3",
        "-I", "native/mahix_core",
        "-o", diff_out,
        "native/tests/differential_test.cpp",
        "native/mahix_core/bitboard.cpp",
        "native/mahix_core/zobrist.cpp",
        "native/mahix_core/position.cpp"
    ]
    print(f"Compiling {diff_out}...")
    res = subprocess.run(cmd_diff, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print("differential_tests compilation failed:\n", res.stderr)
        sys.exit(1)
    print("differential_tests compiled!")

    # 4. Compile uci_clock_tests.exe
    uci_out = os.path.join(NATIVE_DIR, "tests", "uci_clock_tests.exe")
    cmd_uci = [
        gxx, "-std=c++20", "-O3",
        "-I", "native/mahix_core",
        "-I", "native/include/onnxruntime",
        "-o", uci_out,
        "native/tests/uci_clock_test.cpp"
    ] + core_sources + ["-lwinmm"]
    print(f"Compiling {uci_out}...")
    res = subprocess.run(cmd_uci, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print("uci_clock_tests compilation failed:\n", res.stderr)
        sys.exit(1)
    print("uci_clock_tests compiled!")

    # 5. Compile search_audit_tests.exe
    search_audit_out = os.path.join(NATIVE_DIR, "tests", "search_audit_tests.exe")
    cmd_search_audit = [
        gxx, "-std=c++20", "-O3",
        "-I", "native/mahix_core",
        "-I", "native/include/onnxruntime",
        "-o", search_audit_out,
        "native/tests/search_audit_test.cpp"
    ] + core_sources + ["-lwinmm"]
    print(f"Compiling {search_audit_out}...")
    res = subprocess.run(cmd_search_audit, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print("search_audit_tests compilation failed:\n", res.stderr)
        sys.exit(1)
    print("search_audit_tests compiled!")

    print("\nALL NATIVE ARTIFACTS COMPILED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
