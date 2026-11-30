"""Evaluations: games vs a random player, a ladder between levels, and Lichess puzzles.

  python evaluate.py random  [--level 6]       # 10 games vs a random player, colours alternate
  python evaluate.py ladder  [--games 10]      # levels play each other -> relative Elo per level
  python evaluate.py puzzles [--n 300]         # human-comparable rating from Lichess puzzles
  python evaluate.py match --a W1.bin --b W2.bin [--level 5] [--games 40]   # two weight files head to head
  python evaluate.py match --bin-a NEW --bin-b OLD [--level 6] [--games 100]  # two engine binaries, same weights
Legality is asserted on every move inside agent.play_game.
"""
import argparse
import csv
import io
import math
import random
import urllib.request
from multiprocessing import Pool

import chess
import zstandard

from agent import ROOT, RandomAgent, UciAgent, play_game

N = 6  # number of engine levels (engine/src/search.rs LEVELS)
PUZZLES = "https://database.lichess.org/lichess_db_puzzle.csv.zst"


def fit_rating(results, lo=-1000, hi=3500):
    """MLE rating r given [(opponent_rating, score in {0, .5, 1})] under the Elo logistic model."""
    def ll(r):
        s = 0.0
        for opp, score in results:
            p = 1 / (1 + 10 ** ((opp - r) / 400))
            s += score * math.log(max(p, 1e-12)) + (1 - score) * math.log(max(1 - p, 1e-12))
        return s
    return max(range(lo, hi, 5), key=ll)


_ENGINES = {}


def make(level, seed):
    if level == 0:
        return RandomAgent(seed)
    if level not in _ENGINES:  # one engine process per (worker, level), reused across games
        _ENGINES[level] = UciAgent(level, seed)
    return _ENGINES[level]


def game(job):
    """job = (level_a, level_b, g); a is white on even g. Returns a's score."""
    la, lb, g = job
    a, b = make(la, g), make(lb, 1000 + g)
    res = play_game(a, b) if g % 2 == 0 else play_game(b, a)
    s = {"1-0": 1.0, "0-1": 0.0}.get(res, 0.5)
    return s if g % 2 == 0 else 1 - s


def match_game(job):
    """job = ((weights_a, bin_a), (weights_b, bin_b), level, g). Pair g//2 shares a random 4-ply opening, colours swap."""
    pa, pb, level, g = job
    for w, bin in (pa, pb):
        if (w, bin) not in _ENGINES:
            _ENGINES[w, bin] = UciAgent(level, g, w, bin)
    a, b = _ENGINES[pa], _ENGINES[pb]
    board, rng = chess.Board(), random.Random(g // 2)
    for _ in range(4):
        board.push(rng.choice(list(board.legal_moves)))
    res = play_game(a, b, board=board) if g % 2 == 0 else play_game(b, a, board=board)
    s = {"1-0": 1.0, "0-1": 0.0}.get(res, 0.5)
    return s if g % 2 == 0 else 1 - s


def match(wa, wb, level, games, bin_a=None, bin_b=None):
    with Pool() as pool:
        scores = pool.map(match_game, [((wa, bin_a), (wb, bin_b), level, g) for g in range(games)])
    score = sum(scores)
    p = min(max(score / games, 0.01), 0.99)
    elo = lambda p: -400 * math.log10(1 / p - 1)
    se = math.sqrt(sum((s - score / games) ** 2 for s in scores) / games / games)  # std error of the mean score
    lo, hi = max(p - 2 * se, 0.01), min(p + 2 * se, 0.99)
    wdl = "-".join(str(sum(s == v for s in scores)) for v in (1, 0.5, 0))
    name = lambda w, bin: f"{w} [{bin}]" if bin else w
    print(f"{name(wa, bin_a)} vs {name(wb, bin_b)} at level {level}: {score}/{games} (W-D-L {wdl})  "
          f"({elo(p):+.0f} Elo for A, 95% ~[{elo(lo):+.0f}, {elo(hi):+.0f}])")


def vs_random(level, games=10):
    with Pool() as pool:
        scores = pool.map(game, [(level, 0, g) for g in range(games)])
    for g, s in enumerate(scores):
        print(f"game {g + 1}: agent {'white' if g % 2 == 0 else 'black'}  {'WIN' if s == 1 else 'NOT WIN (%s)' % s}")
    wins = sum(s == 1 for s in scores)
    print(f"level {level} vs random: {wins}/{games} wins")
    return wins


def ladder(games):
    """Each level plays its neighbours (+1, +2); Elo is relative, random agent anchored at 0."""
    pairs = [(lv, lv + 1) for lv in range(0, N)] + [(lv, lv + 2) for lv in range(0, N - 1)]
    jobs = [(a, b, g) for a, b in pairs for g in range(games)]
    with Pool() as pool:
        scores = pool.map(game, jobs, chunksize=1)
    record = {lv: [] for lv in range(N + 1)}
    for (a, b, _), s in zip(jobs, scores):
        record[a].append((b, s))
        record[b].append((a, 1 - s))
    for a, b in pairs:
        print(f"L{a} vs L{b}: {sum(s for (x, y, _), s in zip(jobs, scores) if (x, y) == (a, b))}/{games}")
    elo = {lv: 0.0 for lv in record}
    for _ in range(30):  # iterate the per-player MLE until stable
        for lv in range(1, N + 1):
            elo[lv] = fit_rating([(elo[o], s) for o, s in record[lv]])
    for lv in record:
        print(f"{'random  ' if lv == 0 else f'level {lv:2d}'}: {elo[lv]:+5.0f} Elo vs random")
    return elo


def solved(agent, fen, moves):
    """Lichess puzzle: first move is the opponent's; agent must find every following move of its side."""
    board = chess.Board(fen)
    board.push_uci(moves[0])
    for i in range(1, len(moves), 2):
        m = agent.choose(board)
        expected = chess.Move.from_uci(moves[i])
        if m != expected:
            board.push(m)
            return board.is_checkmate()  # any mating move counts, as on Lichess
        board.push(m)
        if i + 1 < len(moves):
            board.push_uci(moves[i + 1])
    return True


def puzzle_job(job):
    level, fen, moves = job
    return solved(make(level, 0), fen, moves.split())


def puzzles(n, levels, seed=0):
    # stream only the first ~20k rows of the dump; ids are random so ratings are well spread
    rows = []
    with urllib.request.urlopen(PUZZLES) as resp:
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(resp), encoding="utf-8")
        for i, row in enumerate(csv.DictReader(text)):
            if int(row["RatingDeviation"]) < 100:
                rows.append(row)
            if i >= 20000:
                break
    rows = random.Random(seed).sample(rows, min(n, len(rows)))
    with Pool() as pool:
        for lv in levels:
            ok = pool.map(puzzle_job, [(lv, r["FEN"], r["Moves"]) for r in rows], chunksize=1)
            res = [(int(r["Rating"]), float(s)) for r, s in zip(rows, ok)]
            print(f"level {lv:2d}: solved {sum(ok) / len(ok):.0%} of {len(ok)}  ->  puzzle rating ~ {fit_rating(res)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["random", "ladder", "puzzles", "match"])
    ap.add_argument("--a", default=str(ROOT / "models" / "weights.bin"))
    ap.add_argument("--b", default=str(ROOT / "models" / "weights.bin"))
    ap.add_argument("--bin-a")
    ap.add_argument("--bin-b")
    ap.add_argument("--level", type=int, default=N)
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--levels", default=",".join(map(str, range(1, N + 1))))
    a = ap.parse_args()
    if a.mode == "random":
        assert vs_random(a.level, a.games) == a.games, "lost or drew against the random player"
    elif a.mode == "match":
        match(a.a, a.b, a.level, a.games, a.bin_a, a.bin_b)
    elif a.mode == "ladder":
        ladder(a.games)
    else:
        puzzles(a.n, [int(x) for x in a.levels.split(",")])


if __name__ == "__main__":
    main()
