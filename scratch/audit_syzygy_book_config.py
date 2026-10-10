import os
import sys
import json
import chess
import chess.syzygy

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.endgame.tablebase import TablebaseManager
from engine.book.opening_book import OpeningBookManager
from experiments.E010_powered_paired_tournaments.openings import TOURNAMENT_OPENINGS_50

tb = TablebaseManager()
book = OpeningBookManager()

print("=" * 80)
print("TASK 1 AUDIT: EXACT SYZYGY & OPENING-BOOK CONFIGURATION")
print("=" * 80)

# 1. Syzygy audit
syz_dir = tb.syzygy_path
files = os.listdir(syz_dir) if os.path.exists(syz_dir) else []
wdl_files = [f for f in files if f.endswith(".rtbw")]
dtz_files = [f for f in files if f.endswith(".rtbz")]
total_bytes = sum(os.path.getsize(os.path.join(syz_dir, f)) for f in files)

print(f"Syzygy Path:                {syz_dir}")
print(f"Total Tablebase Files:      {len(files)} ({len(wdl_files)} WDL, {len(dtz_files)} DTZ)")
print(f"Total Disk Footprint:       {total_bytes / (1024*1024):.2f} MB")
print(f"Loaded Tables via Manager:  {len(tb.tablebase.wdl)} WDL tables, {len(tb.tablebase.dtz)} DTZ tables")
print(f"Table Inventory Status:     {sum(1 for v in tb.get_table_inventory().values() if v)} / {len(tb.get_table_inventory())} canonical configs active")

# 2. Opening Book audit
print("-" * 80)
print(f"Opening Book Path:          {book.book_path}")
print(f"Book Exists:                {os.path.exists(book.book_path)}")
print(f"Book File Size:             {os.path.getsize(book.book_path) if os.path.exists(book.book_path) else 0} bytes")
# Count entries in reader
entries_count = 0
if book.reader:
    try:
        entries_count = sum(1 for _ in chess.polyglot.open_reader(book.book_path))
    except Exception:
        entries_count = os.path.getsize(book.book_path) // 16
print(f"Total Unique Book Entries:  {entries_count}")

# Check how many tournament opening lines have book moves after the opening prefix
book_hits_after_prefix = 0
for idx, (name, eco, moves) in enumerate(TOURNAMENT_OPENINGS_50):
    b = chess.Board()
    for m in moves:
        try: b.push_san(m)
        except Exception: b.push(chess.Move.from_uci(m))
    bm = book.get_book_move(b)
    if bm is not None:
        book_hits_after_prefix += 1

print(f"Tournament Openings Count:  {len(TOURNAMENT_OPENINGS_50)} standardized pairs")
print(f"Book Hits at Root (Ply 1):  {book_hits_after_prefix} / {len(TOURNAMENT_OPENINGS_50)} positions")
