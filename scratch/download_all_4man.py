import os
import sys
import re
import urllib.request
import chess
import chess.syzygy

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEST_DIR = os.path.join(PROJECT_ROOT, "data", "syzygy")
os.makedirs(DEST_DIR, exist_ok=True)

URL = "http://tablebase.sesse.net/syzygy/3-4-5/"

def download_missing_tables():
    print(f"Connecting to {URL}...")
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        html = resp.read().decode("utf-8", errors="ignore")

    files = re.findall(r'href=[\'"]([A-Za-z0-9_\-\.]+\.rtb[wz])[\'"]', html)
    
    target_files = []
    for f in set(files):
        stem = f.split(".")[0]
        if "v" in stem:
            parts = stem.split("v")
            count = len(parts[0]) + len(parts[1])
            if count <= 4:
                target_files.append(f)

    print(f"Found {len(target_files)} 3-man and 4-man table files on server.")
    
    downloaded = 0
    skipped = 0
    total_bytes = 0
    for fn in sorted(target_files):
        dest_path = os.path.join(DEST_DIR, fn)
        if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
            skipped += 1
            continue

        file_url = URL + fn
        try:
            req_file = urllib.request.Request(file_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req_file, timeout=15) as r, open(dest_path, "wb") as out:
                content = r.read()
                out.write(content)
                sz = len(content)
                total_bytes += sz
            print(f"  [DOWNLOADED] {fn:12s} ({sz:6d} bytes)")
            downloaded += 1
        except Exception as e:
            print(f"  [ERROR] {fn:12s}: {e}")

    print(f"\nDownload summary: {downloaded} downloaded, {skipped} existing. Total new bytes: {total_bytes/1024:.1f} KB")

    # Verify with chess.syzygy
    tb = chess.syzygy.open_tablebase(DEST_DIR)
    print(f"Verified Syzygy open: {len(tb.wdl)} WDL tables loaded, {len(tb.dtz)} DTZ tables loaded.")

if __name__ == "__main__":
    download_missing_tables()
