"""Train the evaluation net from scratch on human games (Lichess open database, CC0).

Input : 772 binary features (agent.features), side-to-move view.
Output: tanh value = expected game result for the side to move (+1 win, 0 draw, -1 loss).
Data  : random positions from rated games; label = the game's final result.
Usage : python python/train_prototype.py [--games 60000] [--epochs 2]
"""
import argparse
import io
import random
import urllib.request
from pathlib import Path

import chess.pgn
import numpy as np
import torch
import zstandard

from agent import N_FEATURES, WEIGHTS, features

URL = "https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst"
PGN = Path(__file__).resolve().parent.parent / "data" / "games.pgn.zst"
CACHE = PGN.parent / "positions.npz"
RESULT = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}


def load_positions(n_games, per_game=8, seed=0):
    if not PGN.exists():
        PGN.parent.mkdir(exist_ok=True)
        print("downloading", URL)
        urllib.request.urlretrieve(URL, PGN)
    rng = random.Random(seed)
    X, y, gid = [], [], []
    with open(PGN, "rb") as fh:
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
        for g in range(n_games):
            game = chess.pgn.read_game(text)
            if game is None:
                break
            result = RESULT.get(game.headers.get("Result"))
            moves = list(game.mainline_moves())
            if result is None or len(moves) < 20:
                continue
            plies = set(rng.sample(range(10, len(moves)), min(per_game, len(moves) - 10)))
            board = game.board()
            for i, m in enumerate(moves):
                if i in plies:
                    row = np.zeros(N_FEATURES, np.uint8)
                    row[features(board)] = 1
                    X.append(row)
                    y.append(result if board.turn == chess.WHITE else -result)
                    gid.append(g)
                board.push(m)
            if g % 5000 == 0:
                print(f"games {g}  positions {len(X)}")
    return np.stack(X), np.array(y, np.float32), np.array(gid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=60000)
    ap.add_argument("--epochs", type=int, default=2)  # val loss rises from epoch 3 (overfit)
    a = ap.parse_args()
    if CACHE.exists():
        c = np.load(CACHE)
        X, y, gid = c["X"], c["y"], c["gid"]
    else:
        X, y, gid = load_positions(a.games)
        np.savez(CACHE, X=X, y=y, gid=gid)
    # split by game, not by position: positions of one game in both sets would leak the label
    va = np.flatnonzero(gid % 20 == 0)
    tr = np.random.default_rng(0).permutation(np.flatnonzero(gid % 20 != 0))
    net = torch.nn.Sequential(torch.nn.Linear(N_FEATURES, 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    for ep in range(a.epochs):
        net.train()
        np.random.default_rng(ep).shuffle(tr)
        for i in range(0, len(tr), 512):
            b = torch.from_numpy(tr[i:i + 512])
            loss = torch.nn.functional.mse_loss(torch.tanh(net(Xt[b].float())).squeeze(1), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vb = torch.from_numpy(va)
            vl = torch.nn.functional.mse_loss(torch.tanh(net(Xt[vb].float())).squeeze(1), yt[vb])
        print(f"epoch {ep + 1}  val mse {vl:.4f}  (baseline predict-0: {float((yt[vb] ** 2).mean()):.4f})")
    l1, l2, l3 = net[0], net[2], net[4]
    np.savez(WEIGHTS, W1=l1.weight.T.detach().numpy(), b1=l1.bias.detach().numpy(),
             W2=l2.weight.T.detach().numpy(), b2=l2.bias.detach().numpy(),
             W3=l3.weight.T.detach().numpy(), b3=l3.bias.detach().numpy())
    print("saved", WEIGHTS)


if __name__ == "__main__":
    main()
