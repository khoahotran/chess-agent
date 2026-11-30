"""Chess agents. UciAgent = the real one (Rust engine in engine/, UCI). Agent = a pure-Python
reference (same features, ~28x slower, own 10-level table), kept for comparison; it reads weights.npz."""
import random
import time
from pathlib import Path

import chess
import numpy as np

N_FEATURES = 12 * 64 + 4
MATE = 100.0  # beyond the net's tanh range [-1, 1], so any mate outranks any eval
ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "models" / "weights.npz"


def features(board: chess.Board) -> list[int]:
    """Active feature indices, always from the side to move's view (ranks flipped for black)."""
    flip = 56 if board.turn == chess.BLACK else 0
    idx = []
    for color in (board.turn, not board.turn):
        base = 0 if color == board.turn else 6
        for pt in range(1, 7):
            idx += [(base + pt - 1) * 64 + (sq ^ flip) for sq in chess.scan_reversed(board.pieces_mask(pt, color))]
    for i, (color, kside) in enumerate([(board.turn, True), (board.turn, False), (not board.turn, True), (not board.turn, False)]):
        if (board.has_kingside_castling_rights if kside else board.has_queenside_castling_rights)(color):
            idx.append(768 + i)
    return idx


class Evaluator:
    """numpy inference of the trained MLP; sparse first layer = sum of active rows."""

    def __init__(self, path=WEIGHTS):
        w = np.load(path)
        self.W1, self.b1, self.W2, self.b2, self.W3, self.b3 = (w[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
        self.cache = {}

    def __call__(self, board: chess.Board) -> float:
        key = board._transposition_key()
        v = self.cache.get(key)
        if v is None:
            if len(self.cache) > 2_000_000:
                self.cache.clear()
            v = self.cache[key] = self.score(board)
        return v

    def score(self, board: chess.Board) -> float:
        h = np.maximum(self.W1[features(board)].sum(0) + self.b1, 0)
        h = np.maximum(h @ self.W2 + self.b2, 0)
        return float(np.tanh(h @ self.W3 + self.b3)[0])  # expected result for side to move


# level -> (max depth, seconds per move or None, probability of a random move, gaussian noise on root scores)
LEVELS = {
    1: (1, None, 0.75, 0.0), 2: (1, None, 0.5, 0.0), 3: (1, None, 0.25, 0.3), 4: (1, None, 0.1, 0.2),
    5: (2, None, 0.05, 0.1), 6: (2, None, 0.0, 0.05), 7: (2, None, 0.0, 0.0), 8: (3, 0.5, 0.0, 0.0),
    9: (8, 1.5, 0.0, 0.0), 10: (8, 4.0, 0.0, 0.0),
}
VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def order(board, moves):
    # captures first, most valuable victim / least valuable attacker (MVV-LVA); promotions too
    def key(m):
        victim = board.piece_type_at(m.to_square) or (chess.PAWN if board.is_en_passant(m) else 0)
        return -(10 * VALUE.get(victim, 0) - VALUE[board.piece_type_at(m.from_square)] + 20 * bool(m.promotion))
    return sorted(moves, key=key)


class OutOfTime(Exception):
    pass


class Agent:
    def __init__(self, level=10, evaluator=None, seed=None):
        self.depth, self.budget, self.p_random, self.noise = LEVELS[level]
        self.eval = evaluator or Evaluator()
        self.rng = random.Random(seed)

    def choose(self, board: chess.Board) -> chess.Move:
        moves = list(board.legal_moves)
        if self.rng.random() < self.p_random:
            return self.rng.choice(moves)
        # iterative deepening: each finished depth re-orders the root for the next; on timeout keep the last finished one
        self.deadline = time.monotonic() + self.budget if self.budget else None
        moves, scored, root_len = order(board, moves), None, len(board.move_stack)
        for depth in range(1, self.depth + 1):
            try:
                result = []
                for m in moves:
                    board.push(m)
                    result.append((-self.search(board, depth - 1, -MATE - 1, MATE + 1, 1), m))
                    board.pop()
            except OutOfTime:
                while len(board.move_stack) > root_len:  # unwind pushes left by the aborted search
                    board.pop()
                break
            scored = result
            moves = [m for _, m in sorted(scored, key=lambda t: -t[0])]
            if abs(scored[0][0]) > MATE - 50 and max(s for s, _ in scored) > MATE - 50:
                break  # forced mate found
        return max((s + (self.rng.gauss(0, self.noise) if self.noise else 0), self.rng.random(), m) for s, m in scored)[2]

    def search(self, board, depth, alpha, beta, ply):
        if self.deadline and time.monotonic() > self.deadline:
            raise OutOfTime
        if board.is_repetition(2) or board.halfmove_clock >= 100 or board.is_insufficient_material():
            return 0.0
        if depth <= 0:
            return self.quiesce(board, alpha, beta, ply)
        moves = list(board.legal_moves)
        if not moves:
            return -MATE + ply if board.is_check() else 0.0  # prefer faster mates
        for m in order(board, moves):
            board.push(m)
            s = -self.search(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()
            if s >= beta:
                return s
            alpha = max(alpha, s)
        return alpha

    def quiesce(self, board, alpha, beta, ply, qdepth=4):
        if board.is_check():  # in check: every evasion, so mates are seen
            moves = list(board.legal_moves)
            if not moves:
                return -MATE + ply
        else:
            moves = list(board.generate_legal_captures())
            if not moves and not any(board.generate_legal_moves()):
                return 0.0  # stalemate
            stand = self.eval(board)
            if stand >= beta or qdepth <= 0:
                return stand
            alpha = max(alpha, stand)
        if qdepth <= 0:
            return self.eval(board)
        for m in order(board, moves):
            board.push(m)
            s = -self.quiesce(board, -beta, -alpha, ply + 1, qdepth - 1)
            board.pop()
            if s >= beta:
                return s
            alpha = max(alpha, s)
        return alpha


class UciAgent:
    """Rust engine (engine/target/release/uci) over UCI; one process per agent, level 1-6."""
    BIN = ROOT / "engine" / "target" / "release" / "uci"

    def __init__(self, level=6, seed=0, weights=ROOT / "models" / "weights.bin", bin=None):
        import chess.engine
        self.engine = chess.engine.SimpleEngine.popen_uci(str(bin or self.BIN))
        self.engine.configure({"Level": level, "Seed": seed, "Weights": str(weights)})
        self.limit = chess.engine.Limit()  # empty limit: the level's own depth/time budget

    def choose(self, board: chess.Board) -> chess.Move:
        return self.engine.play(board, self.limit).move

    def close(self):
        self.engine.quit()


class RandomAgent:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def choose(self, board):
        return self.rng.choice(list(board.legal_moves))


def play_game(white, black, max_plies=400, board=None) -> str:
    """Returns '1-0', '0-1' or '1/2-1/2'. Every move is asserted legal."""
    board = board or chess.Board()
    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        m = (white if board.turn == chess.WHITE else black).choose(board)
        assert m in board.legal_moves, f"illegal move {m} in {board.fen()}"
        board.push(m)
    return board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "1/2-1/2"
