#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Launch the Mahix 3D Neural + Alpha-Beta Search Observatory."""

from __future__ import annotations

import argparse
import threading
import webbrowser

from visualizer.server import create_server, discover_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Mahix 3D NNUE + Alpha-Beta Search Observatory")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8090, help="HTTP port (default: 8090)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser tab automatically")
    args = parser.parse_args()

    models = discover_models()
    server = create_server(host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"Mahix 3D Observatory listening at {url} ({len(models)} NNUE models discovered)", flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Mahix 3D Observatory...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
