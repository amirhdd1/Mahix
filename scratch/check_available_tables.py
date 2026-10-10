import urllib.request
import re

url = "http://tablebase.sesse.net/syzygy/3-4-5/"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=10) as resp:
    html = resp.read().decode("utf-8", errors="ignore")

files = re.findall(r'href=[\'"]([A-Za-z0-9_\-\.]+\.rtb[wz])[\'"]', html)
four_man = set()
for f in files:
    stem = f.split(".")[0]
    if "v" in stem:
        parts = stem.split("v")
        if len(parts[0]) + len(parts[1]) == 4:
            four_man.add(stem)

print(f"Total 4-man types found: {len(four_man)}")
print(f"4-man types: {sorted(four_man)}")
