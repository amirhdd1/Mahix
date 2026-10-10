"""
Evil Twin 2.0 — Evolutionary Position Forger.
Evolves move sequences from seed positions to discover positions that maximize
evaluation disagreement, tactical complexity, and novelty while enforcing plausibility.
"""

from dataclasses import dataclass
import copy
import math
import random
from typing import Dict, List, Optional, Tuple
import chess

from engine.evaluators import StockfishOracle
from forger.lie_detector import GapCalculator, GapMetrics
from forger.plausibility import PlausibilityFilter
from forger.novelty import NoveltyFilter


@dataclass
class Genome:
    seed_fen: str
    move_sequence_uci: List[str]
    terminal_fen: str
    fitness: float
    gap_cp: float
    plausibility: float
    tactical_density: float
    novelty_score: float
    best_move_deep: str

    def to_dict(self) -> dict:
        return {
            "seed_fen": self.seed_fen,
            "move_sequence_uci": self.move_sequence_uci,
            "terminal_fen": self.terminal_fen,
            "fitness": self.fitness,
            "gap_cp": self.gap_cp,
            "plausibility": self.plausibility,
            "tactical_density": self.tactical_density,
            "novelty_score": self.novelty_score,
            "best_move_deep": self.best_move_deep,
        }


class EvolutionaryForger:
    def __init__(
        self,
        oracle: StockfishOracle,
        gap_calculator: Optional[GapCalculator] = None,
        plausibility_filter: Optional[PlausibilityFilter] = None,
        novelty_filter: Optional[NoveltyFilter] = None,
        shallow_depth: int = 6,
        deep_depth: int = 16,
        population_size: int = 40,
        elite_fraction: float = 0.20,
        mutation_rate: float = 0.70,
        crossover_rate: float = 0.30,
        seed: int = 42,
    ):
        self.oracle = oracle
        self.gap_calculator = gap_calculator or GapCalculator()
        self.plausibility_filter = plausibility_filter or PlausibilityFilter()
        self.novelty_filter = novelty_filter or NoveltyFilter()
        self.shallow_depth = shallow_depth
        self.deep_depth = deep_depth
        self.pop_size = population_size
        self.elite_count = max(2, int(population_size * elite_fraction))
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.rng = random.Random(seed)

    def _execute_moves(self, seed_fen: str, moves_uci: List[str]) -> Tuple[chess.Board, List[str], List[Tuple[float, float]]]:
        """
        Executes moves sequentially, truncating if a move becomes illegal.
        Returns (final_board, valid_moves_applied, transitions)
        """
        board = chess.Board(seed_fen)
        applied = []
        transitions = []

        for mv_str in moves_uci:
            if board.is_game_over():
                break
            try:
                move = chess.Move.from_uci(mv_str)
                if move not in board.legal_moves:
                    break

                is_tactical = board.is_capture(move) or board.gives_check(move)
                eval_move = 0.0
                eval_best = 20.0 if is_tactical else 60.0
                transitions.append((eval_move, eval_best))

                board.push(move)
                applied.append(mv_str)
            except Exception:
                break

        return board, applied, transitions

    def evaluate_individual(self, seed_fen: str, moves_uci: List[str]) -> Optional[Genome]:
        board, valid_moves, transitions = self._execute_moves(seed_fen, moves_uci)
        if len(valid_moves) < 2 or board.is_game_over() or not board.is_valid():
            return None

        # 1. Plausibility
        plaus = self.plausibility_filter.sequence_plausibility(transitions)

        # 2. Shallow vs Deep Oracle Evaluation
        shallow_res = self.oracle.evaluate(board, depth=self.shallow_depth)
        deep_res = self.oracle.evaluate(board, depth=self.deep_depth)

        gap_metrics = self.gap_calculator.calculate(shallow_res, deep_res, board)
        gap_cp = gap_metrics.gap_cp

        # 3. Tactical Density: fraction of moves in final position that are captures or checks
        legal = list(board.legal_moves)
        if legal:
            tactical_moves = sum(1 for m in legal if board.is_capture(m) or board.gives_check(m))
            tactical_density = tactical_moves / len(legal)
        else:
            tactical_density = 0.0

        # 4. Novelty score
        is_novel, min_dist = self.novelty_filter.is_novel(board)
        novelty_score = 1.0 if is_novel else max(0.2, min_dist)

        # Fitness: F = gap * plausibility^alpha * (1 + tactical_density) * novelty
        raw_fitness = (gap_metrics.difficulty) * (plaus ** self.plausibility_filter.alpha) * (1.0 + tactical_density) * novelty_score
        fitness = max(1e-4, raw_fitness)

        return Genome(
            seed_fen=seed_fen,
            move_sequence_uci=valid_moves,
            terminal_fen=board.fen(),
            fitness=fitness,
            gap_cp=gap_cp,
            plausibility=plaus,
            tactical_density=tactical_density,
            novelty_score=novelty_score,
            best_move_deep=deep_res.best_move.uci() if deep_res.best_move else "",
        )

    def _random_walk_sequence(self, seed_fen: str, plies: int) -> List[str]:
        board = chess.Board(seed_fen)
        seq = []
        for _ in range(plies):
            if board.is_game_over():
                break
            legal = list(board.legal_moves)
            if not legal:
                break
            tactical = [m for m in legal if board.is_capture(m) or board.gives_check(m)]
            move = self.rng.choice(tactical) if (tactical and self.rng.random() < 0.60) else self.rng.choice(legal)
            board.push(move)
            seq.append(move.uci())
        return seq

    def mutate(self, genome: Genome) -> List[str]:
        """
        Applies genetic mutations: replace, extend, truncate, or branch.
        """
        moves = list(genome.move_sequence_uci)
        op = self.rng.choice(["replace", "extend", "truncate", "branch"])

        if op == "truncate" and len(moves) > 2:
            return moves[:-1]

        elif op == "extend" and len(moves) < 10:
            board, _, _ = self._execute_moves(genome.seed_fen, moves)
            if not board.is_game_over() and board.legal_moves:
                legal = list(board.legal_moves)
                tactical = [m for m in legal if board.is_capture(m) or board.gives_check(m)]
                m = self.rng.choice(tactical) if tactical else self.rng.choice(legal)
                return moves + [m.uci()]
            return moves

        elif op == "replace" and len(moves) >= 2:
            idx = self.rng.randint(0, len(moves) - 1)
            prefix = moves[:idx]
            board, _, _ = self._execute_moves(genome.seed_fen, prefix)
            legal = list(board.legal_moves)
            if legal:
                tactical = [m for m in legal if board.is_capture(m) or board.gives_check(m)]
                new_move = self.rng.choice(tactical) if (tactical and self.rng.random() < 0.6) else self.rng.choice(legal)
                # Re-walk subsequent plies
                rem_len = len(moves) - idx - 1
                suffix = []
                board.push(new_move)
                for _ in range(rem_len):
                    if board.is_game_over():
                        break
                    l_moves = list(board.legal_moves)
                    if not l_moves:
                        break
                    t_moves = [m for m in l_moves if board.is_capture(m) or board.gives_check(m)]
                    next_m = self.rng.choice(t_moves) if (t_moves and self.rng.random() < 0.5) else self.rng.choice(l_moves)
                    board.push(next_m)
                    suffix.append(next_m.uci())
                return prefix + [new_move.uci()] + suffix
            return moves

        else:  # branch
            cut = max(1, len(moves) // 2)
            prefix = moves[:cut]
            return prefix + self._random_walk_sequence(genome.seed_fen, self.rng.randint(2, 4))

    def crossover(self, p1: Genome, p2: Genome) -> List[str]:
        """
        Single-point crossover combining prefix of Parent 1 with valid continuation.
        """
        cut = max(1, len(p1.move_sequence_uci) // 2)
        prefix = p1.move_sequence_uci[:cut]
        # Try to append moves from parent 2
        board, applied, _ = self._execute_moves(p1.seed_fen, prefix)
        for mv_str in p2.move_sequence_uci[cut:]:
            if board.is_game_over():
                break
            try:
                move = chess.Move.from_uci(mv_str)
                if move in board.legal_moves:
                    board.push(move)
                    applied.append(mv_str)
                else:
                    break
            except Exception:
                break
        return applied if len(applied) >= 2 else p1.move_sequence_uci

    def evolve_from_seeds(
        self,
        seeds: List[str],
        generations: int = 5,
        target_positions: int = 50,
    ) -> List[Genome]:
        """
        Runs evolutionary search starting from a set of seed positions.
        """
        print(f"[Evolutionary Forger] Initializing population across {len(seeds)} seeds...")
        population: List[Genome] = []

        # 1. Initialize Population
        for seed_fen in seeds:
            for _ in range(max(2, self.pop_size // len(seeds))):
                seq = self._random_walk_sequence(seed_fen, self.rng.randint(2, 6))
                ind = self.evaluate_individual(seed_fen, seq)
                if ind is not None:
                    population.append(ind)

        if not population:
            raise RuntimeError("Failed to generate initial population in evolutionary forger.")

        population.sort(key=lambda g: g.fitness, reverse=True)
        population = population[:self.pop_size]

        print(f"[Evolutionary Forger] Starting evolution: {generations} generations (Pop size: {len(population)})...")

        # 2. Evolutionary Loop
        for gen in range(1, generations + 1):
            population.sort(key=lambda g: g.fitness, reverse=True)
            top_f = population[0].fitness
            avg_f = sum(g.fitness for g in population) / len(population)
            avg_gap = sum(g.gap_cp for g in population) / len(population)

            print(f"  Gen {gen:02d}/{generations:02d} | Top Fitness: {top_f:.3f} | Avg Fitness: {avg_f:.3f} | Avg Gap: {avg_gap:.1f} cp")

            # Elitism: retain top elite individuals
            new_pop: List[Genome] = copy.deepcopy(population[:self.elite_count])

            while len(new_pop) < self.pop_size:
                parent1 = self.rng.choice(population[:self.elite_count * 2])
                if self.rng.random() < self.crossover_rate:
                    parent2 = self.rng.choice(population)
                    child_seq = self.crossover(parent1, parent2)
                else:
                    child_seq = list(parent1.move_sequence_uci)

                if self.rng.random() < self.mutation_rate:
                    child_seq = self.mutate(parent1)

                child = self.evaluate_individual(parent1.seed_fen, child_seq)
                if child is not None:
                    new_pop.append(child)

            population = new_pop

        population.sort(key=lambda g: g.fitness, reverse=True)
        print(f"[Evolutionary Forger] Evolution complete. Yielded {len(population)} evolved individuals.")
        return population[:target_positions]
