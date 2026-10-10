#!/usr/bin/env python3
"""
EvilTwin (Mahix 1.0) — Play Launcher.
Launches the Desktop Tkinter GUI or Web Browser GUI.
Usage:
  python play.py         # Launch Desktop GUI (Tkinter)
  python play.py --web   # Launch Modern Web GUI in your browser
"""

import sys
import argparse

def main():
    parser = argparse.ArgumentParser(
        description="EvilTwin / Mahix 1.0 Chess GUI Launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python play.py            Launch native desktop GUI
  python play.py --web      Launch browser-based GUI
  python play.py --web --port 8080
        """
    )
    parser.add_argument("--web", action="store_true", help="Launch the modern Web GUI in browser instead of desktop window")
    parser.add_argument("--port", type=int, default=8080, help="Web server port (default: 8080, if --web is used)")
    parser.add_argument("--no-browser", action="store_true", help="Don't auto-open browser (if --web is used)")

    args = parser.parse_args()

    if args.web:
        from play_web import main as web_main
        sys.argv = [sys.argv[0]]
        if args.port != 8080:
            sys.argv.extend(["--port", str(args.port)])
        if args.no_browser:
            sys.argv.append("--no-browser")
        web_main()
    else:
        from play_gui import main as gui_main
        gui_main()


if __name__ == "__main__":
    main()
