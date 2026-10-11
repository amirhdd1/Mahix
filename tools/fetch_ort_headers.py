import os
import urllib.request

INCLUDE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "native", "include", "onnxruntime")
os.makedirs(INCLUDE_DIR, exist_ok=True)

BASE_URL = "https://raw.githubusercontent.com/microsoft/onnxruntime/main/include/onnxruntime/core/session/"
FILES = [
    "onnxruntime_c_api.h",
    "onnxruntime_cxx_api.h",
    "onnxruntime_cxx_inline.h",
    "onnxruntime_run_options_config_keys.h",
    "onnxruntime_session_options_config_keys.h"
]

for fname in FILES:
    target = os.path.join(INCLUDE_DIR, fname)
    if not os.path.exists(target):
        url = BASE_URL + fname
        print(f"Fetching {fname}...")
        try:
            urllib.request.urlretrieve(url, target)
            print(f"Saved {fname} ({os.path.getsize(target)} bytes)")
        except Exception as e:
            print(f"Error fetching {fname}: {e}")
    else:
        print(f"{fname} already exists.")
