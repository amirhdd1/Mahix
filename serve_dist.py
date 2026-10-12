#!/usr/bin/env python3
"""
serve_dist.py — HTTP File Server for Ethernet Distribution.
Serves the self-contained tournament package to the second laptop over Ethernet (192.168.50.1:8000).
"""

import os
import sys
from http.server import HTTPServer, SimpleHTTPRequestHandler

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
DIST_DIR = os.path.join(PROJECT_ROOT, "dist")

class DualDirectoryHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIST_DIR, **kwargs)

def main():
    port = 8000
    host = "0.0.0.0"
    server_address = (host, port)
    httpd = HTTPServer(server_address, DualDirectoryHandler)
    print(f"Ethernet Distribution Server running on http://192.168.50.1:{port}/")
    print(f"Serving files from: {DIST_DIR}")
    print(f"Download URL: http://192.168.50.1:{port}/mahix_sf_match.zip")
    httpd.serve_forever()

if __name__ == "__main__":
    main()
