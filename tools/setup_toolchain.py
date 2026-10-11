import os
import sys
import zipfile
import urllib.request

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
TOOLCHAIN_DIR = os.path.join(TOOLS_DIR, "toolchain")
os.makedirs(TOOLCHAIN_DIR, exist_ok=True)

def download_and_extract(url: str, target_dir: str, name: str):
    zip_path = os.path.join(TOOLCHAIN_DIR, f"{name}.zip")
    if not os.path.exists(zip_path):
        print(f"Downloading {name} from {url}...")
        urllib.request.urlretrieve(url, zip_path)
        print(f"Downloaded {name} ({os.path.getsize(zip_path) / (1024*1024):.1f} MB)")
    else:
        print(f"Found cached {name}.zip")

    print(f"Extracting {name} to {target_dir}...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(target_dir)
    print(f"Extraction of {name} complete.")

def main():
    # 1. w64devkit (GCC 13/14, C++20, make, etc.)
    w64_url = "https://github.com/skeeto/w64devkit/releases/download/v1.21.0/w64devkit-1.21.0.zip"
    w64_dir = os.path.join(TOOLCHAIN_DIR, "w64devkit")
    if not os.path.exists(os.path.join(w64_dir, "bin", "g++.exe")):
        download_and_extract(w64_url, TOOLCHAIN_DIR, "w64devkit")

    # 2. CMake portable
    cmake_url = "https://github.com/Kitware/CMake/releases/download/v3.30.5/cmake-3.30.5-windows-x86_64.zip"
    cmake_dir = os.path.join(TOOLCHAIN_DIR, "cmake")
    cmake_bin = None
    if not os.path.exists(cmake_dir):
        download_and_extract(cmake_url, TOOLCHAIN_DIR, "cmake_archive")
        # Rename extracted cmake-3.30.5-windows-x86_64 to cmake
        for item in os.listdir(TOOLCHAIN_DIR):
            if item.startswith("cmake-3.") and os.path.isdir(os.path.join(TOOLCHAIN_DIR, item)):
                os.rename(os.path.join(TOOLCHAIN_DIR, item), cmake_dir)
                break

    gxx_path = os.path.join(w64_dir, "bin", "g++.exe")
    cmake_path = os.path.join(cmake_dir, "bin", "cmake.exe")

    print(f"G++ exists: {os.path.exists(gxx_path)} at {gxx_path}")
    print(f"CMake exists: {os.path.exists(cmake_path)} at {cmake_path}")

if __name__ == "__main__":
    main()
