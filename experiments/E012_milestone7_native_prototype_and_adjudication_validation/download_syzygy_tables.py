"""
Downloads 3-man Syzygy tablebases (WDL and DTZ) and key 4-man tables from sesse.net.
Files:
- 3-man: KBvK, KNvK, KPvK, KQvK, KRvK (WDL and DTZ)
- 4-man: KBBvK, KQvKR, KRvKP, KQvKP (WDL and DTZ)
"""

import os
import re
import urllib.request

DEST_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "syzygy"))
os.makedirs(DEST_DIR, exist_ok=True)

URL = "http://tablebase.sesse.net/syzygy/3-4-5/"

def main():
    print(f"Connecting to {URL}...")
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        html = resp.read().decode("utf-8", errors="ignore")

    files = re.findall(r'href=[\'"]([A-Za-z0-9_\-\.]+\.rtb[wz])[\'"]', html)
    print(f"Found {len(files)} total Syzygy files on server.")

    selected_tables = []
    for f in set(files):
        stem = f.split(".")[0]
        if "v" in stem:
            parts = stem.split("v")
            count = len(parts[0]) + len(parts[1])
            # Select all 3-man tables (e.g. KQvK, KRvK, KPvK, KBvK, KNvK)
            if count == 3:
                selected_tables.append(f)
            # And key 4-man tables
            elif stem in ["KBBvK", "KQvKR", "KRvKP", "KQvKP", "KBNvK"]:
                selected_tables.append(f)

    print(f"Targeting {len(selected_tables)} tables (all 3-man + key 4-man): {sorted(selected_tables)}")

    downloaded = 0
    total_bytes = 0
    for fn in sorted(selected_tables):
        dest_path = os.path.join(DEST_DIR, fn)
        if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
            sz = os.path.getsize(dest_path)
            total_bytes += sz
            print(f"  [EXISTS] {fn:12s} ({sz:6d} bytes)")
            downloaded += 1
            continue

        file_url = URL + fn
        try:
            req_file = urllib.request.Request(file_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req_file, timeout=15) as r, open(dest_path, "wb") as out:
                content = r.read()
                out.write(content)
                sz = len(content)
                total_bytes += sz
            print(f"  [SAVED]  {fn:12s} ({sz:6d} bytes)")
            downloaded += 1
        except Exception as e:
            print(f"  [ERROR]  {fn:12s}: {e}")

    print(f"\nSummary: {downloaded}/{len(selected_tables)} Syzygy tables downloaded ({total_bytes/1024:.1f} KB total) to {DEST_DIR}")

if __name__ == "__main__":
    main()
