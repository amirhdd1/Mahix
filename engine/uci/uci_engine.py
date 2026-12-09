# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Standard Universal Chess Interface (UCI) Protocol Engine for EvilTwin (Mahix).
Supports standard chess GUIs (Cutechess, Arena, Banksia, Lichess bot)
and external automated rating tournament runners.
"""

import sys
import os
import time
import threading
from typing import Optional, List, Dict
import chess

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.search.alpha_beta import SearchEngine
from engine.search.time_manager import TimeManager
from engine.search.native_search import NativeSearchEngine
from engine.evaluation.classical import ClassicalEvaluator
from engine.evaluation.neural_evaluator import NeuralEvaluator
from engine.tt.transposition_table import TranspositionTable
from engine.book.opening_book import OpeningBookManager
from engine.endgame.tablebase import TablebaseManager
from neural.value.small_value_net import SmallValueNet


class UCIEngine:
    def __init__(self, default_model_path: Optional[str] = None):
        self.default_model_path = default_model_path or os.path.join(
            PROJECT_ROOT, "models", "mahix_nnue_v18_mnn7_frozen_backbone.bin"
        )
        self.model_path = self.default_model_path
        self.backend = "native"
        self.evaluator_type = "frontier_nnue"
        self.hash_size_mb = 64
        self.move_overhead_ms = 20
        self.use_book = True

        self.board = chess.Board()
        self.time_manager = TimeManager(move_overhead_ms=self.move_overhead_ms)
        self.tt = TranspositionTable(size_power_of_two=16)
        self.book_manager = OpeningBookManager()
        self.tablebase_manager = TablebaseManager()

        # Lazy load evaluator on isready
        self.evaluator = None
        self.search_engine = None
        self.search_thread: Optional[threading.Thread] = None
        self.is_searching = False

    def _init_evaluator(self):
        resolved_path = self.model_path
        if not os.path.exists(resolved_path):
            alt = os.path.join(PROJECT_ROOT, os.path.basename(resolved_path))
            if os.path.exists(alt):
                resolved_path = alt

        if self.backend == "native" and self.evaluator_type not in ("classical_python", "baseline"):
            use_nnue = self.evaluator_type not in ("hce", "classical")
            self.search_engine = NativeSearchEngine(
                model_path="",
                use_nnue=use_nnue,
                nnue_path=resolved_path if resolved_path.endswith(".bin") else None,
                hash_size_mb=self.hash_size_mb,
                book=self.book_manager if self.use_book else None,
                tablebase=self.tablebase_manager,
            )
            self.evaluator = self.search_engine
            return

        if self.evaluator_type == "baseline" and os.path.exists(resolved_path) and resolved_path.endswith(".pt"):
            import torch
            net = SmallValueNet()
            net.load_state_dict(torch.load(resolved_path, map_location="cpu"))
            net.eval()
            self.evaluator = NeuralEvaluator(net)
        else:
            self.evaluator = ClassicalEvaluator()

        self.search_engine = SearchEngine(
            evaluator=self.evaluator,
            tt=self.tt,
            book=self.book_manager if self.use_book else None,
            tablebase=self.tablebase_manager,
        )

    def _uci_info_callback(self, depth: int, score: int, nodes: int, nps: int, time_ms: int, pv: List[chess.Move]):
        pv_str = " ".join(m.uci() for m in pv)
        if abs(score) >= 29000:
            mate_plies = 30000 - abs(score)
            mate_moves = (mate_plies + 1) // 2
            score_str = f"mate {mate_moves if score > 0 else -mate_moves}"
        else:
            score_str = f"cp {score}"

        line = f"info depth {depth} score {score_str} nodes {nodes} nps {nps} time {time_ms} pv {pv_str}"
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

    def process_command(self, cmd_line: str) -> bool:
        cmd_line = cmd_line.strip()
        if not cmd_line:
            return True

        tokens = cmd_line.split()
        cmd = tokens[0]

        if cmd == "uci":
            sys.stdout.write("id name Mahix 2.0 (NNUE)\n")
            sys.stdout.write("id author Amirhossein Haddadi\n")
            sys.stdout.write("option name Hash type spin default 64 min 1 max 1024\n")
            sys.stdout.write("option name Backend type combo default native var native var pytorch\n")
            sys.stdout.write(f"option name ModelPath type string default {self.model_path}\n")
            sys.stdout.write("option name EvaluatorType type combo default frontier_nnue var frontier_nnue var hce var baseline\n")
            sys.stdout.write("option name MoveOverhead type spin default 20 min 0 max 500\n")
            sys.stdout.write("option name OwnBook type check default true\n")
            sys.stdout.write(f"option name BookFile type string default {self.book_manager.book_path}\n")
            sys.stdout.write(f"option name SyzygyPath type string default {self.tablebase_manager.syzygy_path}\n")
            sys.stdout.write("uciok\n")
            sys.stdout.flush()

        elif cmd == "isready":
            if self.evaluator is None:
                self._init_evaluator()
            sys.stdout.write("readyok\n")
            sys.stdout.flush()

        elif cmd == "setoption":
            # setoption name Hash value 128
            try:
                name_idx = tokens.index("name") + 1
                val_idx = tokens.index("value") + 1 if "value" in tokens else None
                opt_name = tokens[name_idx].lower()
                opt_val = " ".join(tokens[val_idx:]) if val_idx else ""

                if opt_name == "hash" and opt_val.isdigit():
                    self.hash_size_mb = int(opt_val)
                    power = 16 if self.hash_size_mb <= 64 else 18
                    self.tt = TranspositionTable(size_power_of_two=power)
                    if self.search_engine:
                        self.search_engine.tt = self.tt
                elif opt_name == "backend":
                    self.backend = opt_val.lower()
                    self._init_evaluator()
                elif opt_name == "evaluatortype":
                    self.evaluator_type = opt_val.lower()
                    self._init_evaluator()
                elif opt_name == "modelpath":
                    self.model_path = opt_val
                    self._init_evaluator()
                elif opt_name == "ownbook":
                    self.use_book = (opt_val.lower() in ("true", "1", "yes"))
                    if self.search_engine:
                        self.search_engine.book = self.book_manager if self.use_book else None
                elif opt_name == "bookfile":
                    self.book_manager = OpeningBookManager(opt_val)
                    if self.search_engine:
                        self.search_engine.book = self.book_manager if self.use_book else None
                elif opt_name == "syzygypath":
                    self.tablebase_manager = TablebaseManager(opt_val)
                    if self.search_engine:
                        self.search_engine.tablebase = self.tablebase_manager
                elif opt_name == "moveoverhead" and opt_val.isdigit():
                    self.move_overhead_ms = int(opt_val)
                    self.time_manager.move_overhead_sec = self.move_overhead_ms / 1000.0
            except Exception as e:
                pass

        elif cmd == "ucinewgame":
            if self.search_engine:
                self.search_engine.stop()
            self.tt.clear()
            self.board = chess.Board()

        elif cmd == "position":
            # position [startpos | fen <fen>] [moves <m1> ...]
            idx = 1
            if idx < len(tokens) and tokens[idx] == "startpos":
                self.board = chess.Board()
                idx += 1
            elif idx < len(tokens) and tokens[idx] == "fen":
                idx += 1
                fen_tokens = []
                while idx < len(tokens) and tokens[idx] != "moves":
                    fen_tokens.append(tokens[idx])
                    idx += 1
                self.board = chess.Board(" ".join(fen_tokens))

            if idx < len(tokens) and tokens[idx] == "moves":
                idx += 1
                for m_str in tokens[idx:]:
                    try:
                        mv = chess.Move.from_uci(m_str)
                        if mv in self.board.legal_moves:
                            self.board.push(mv)
                    except ValueError:
                        pass

        elif cmd == "go":
            if self.evaluator is None:
                self._init_evaluator()

            # Parse go parameters
            movetime = None
            wtime = None
            btime = None
            winc = None
            binc = None
            movestogo = None
            max_depth = 12
            max_nodes = None

            i = 1
            while i < len(tokens):
                t = tokens[i]
                if t == "movetime" and i + 1 < len(tokens):
                    movetime = int(tokens[i + 1])
                    i += 2
                elif t == "wtime" and i + 1 < len(tokens):
                    wtime = int(tokens[i + 1])
                    i += 2
                elif t == "btime" and i + 1 < len(tokens):
                    btime = int(tokens[i + 1])
                    i += 2
                elif t == "winc" and i + 1 < len(tokens):
                    winc = int(tokens[i + 1])
                    i += 2
                elif t == "binc" and i + 1 < len(tokens):
                    binc = int(tokens[i + 1])
                    i += 2
                elif t == "movestogo" and i + 1 < len(tokens):
                    movestogo = int(tokens[i + 1])
                    i += 2
                elif t == "depth" and i + 1 < len(tokens):
                    max_depth = int(tokens[i + 1])
                    i += 2
                elif t == "nodes" and i + 1 < len(tokens):
                    max_nodes = int(tokens[i + 1])
                    i += 2
                elif t == "infinite":
                    max_depth = 30
                    i += 1
                else:
                    i += 1

            time_limit = None
            if movetime is not None or wtime is not None or btime is not None:
                time_limit = self.time_manager.allocate_time(
                    self.board,
                    movetime_ms=movetime,
                    wtime_ms=wtime,
                    btime_ms=btime,
                    winc_ms=winc,
                    binc_ms=binc,
                    movestogo=movestogo,
                )

            go_recv_time = time.perf_counter()

            # Perform search in worker thread
            def search_worker():
                self.is_searching = True
                res = self.search_engine.search(
                    self.board,
                    max_depth=max_depth,
                    max_nodes=max_nodes,
                    time_limit=time_limit,
                    info_callback=self._uci_info_callback,
                )
                self.is_searching = False
                best = res.best_move
                if best is None or best not in self.board.legal_moves:
                    legals = list(self.board.legal_moves)
                    best = legals[0] if legals else chess.Move.null()

                bestmove_emit_time = time.perf_counter()
                total_harness_elapsed_ms = (bestmove_emit_time - go_recv_time) * 1000.0

                req_ms = (time_limit * 1000.0) if time_limit is not None else 0.0
                timing_log = (
                    f"info string [UCI_TIMING] requested_ms={req_ms:.1f} "
                    f"search_start={res.start_time:.4f} search_stop={res.stop_time:.4f} "
                    f"search_ms={res.time_taken*1000.0:.1f} harness_elapsed_ms={total_harness_elapsed_ms:.1f} "
                    f"overshoot_ms={max(0.0, total_harness_elapsed_ms - req_ms):.1f}\n"
                )
                sys.stdout.write(timing_log)
                sys.stdout.write(f"bestmove {best.uci()}\n")
                sys.stdout.flush()

            self.search_thread = threading.Thread(target=search_worker, daemon=True)
            self.search_thread.start()

        elif cmd == "stop":
            if self.search_engine:
                self.search_engine.stop()
            if self.search_thread and self.search_thread.is_alive():
                self.search_thread.join(timeout=0.2)

        elif cmd == "quit":
            if self.search_engine:
                self.search_engine.stop()
            if self.search_thread and self.search_thread.is_alive():
                self.search_thread.join(timeout=0.5)
            sys.exit(0)
            return False

        return True

    def loop(self):
        """Standard UCI read loop reading commands from stdin."""
        while True:
            try:
                line = sys.stdin.readline()
                if not line:
                    break
                should_continue = self.process_command(line)
                if not should_continue:
                    break
            except (KeyboardInterrupt, SystemExit):
                break
