import urllib.request
import re

url = "http://tablebase.sesse.net/syzygy/3-4-5/"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=10) as resp:
    html = resp.read().decode("utf-8", errors="ignore")

# Find filename and size
matches = re.findall(r'href=[\'"]([A-Za-z0-9_\-\.]+\.rtb[wz])[\'"].*?(\d+[KkMmGg]?)', html)
print("Matches found:", len(matches))
