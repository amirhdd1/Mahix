import sys
sys.path.insert(0, ".")
import chess
from engine.book.opening_book import OpeningBookManager

bm = OpeningBookManager()
b = chess.Board()
print("Startpos book move:", bm.get_book_move(b))
b.push_san("e4")
print("After 1.e4 book move:", bm.get_book_move(b))
b.push_san("c5")
print("After 1...c5 book move:", bm.get_book_move(b))
b.push_san("Nf3")
print("After 2.Nf3 book move:", bm.get_book_move(b))
bm.close()
