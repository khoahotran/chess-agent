"""Play against the agent in the terminal: python play.py --level 5 [--black]
Results are appended to results/human_games.csv (level, colour, result) so you can fit a rating against real people."""
import argparse
import csv
from pathlib import Path

import chess

from agent import UciAgent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--black", action="store_true", help="you play black")
    ap.add_argument("--name", default="me")
    a = ap.parse_args()
    agent, human = UciAgent(a.level), chess.BLACK if a.black else chess.WHITE
    board = chess.Board()
    while not board.is_game_over(claim_draw=True):
        if board.turn == human:
            print(board.unicode(invert_color=True, borders=True, orientation=human))
            text = input("your move (e.g. e4, Nf3, e2e4; 'resign'): ").strip()
            if text == "resign":
                break
            try:
                board.push_san(text)
            except ValueError:
                try:
                    board.push_uci(text)
                except ValueError:
                    print("illegal / unreadable move")
        else:
            m = agent.choose(board)
            print("agent:", board.san(m))
            board.push(m)
    result = board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else ("0-1" if human == chess.WHITE else "1-0")
    print(board, "\nresult:", result)
    with open(Path(__file__).resolve().parent.parent / "results" / "human_games.csv", "a", newline="") as f:
        csv.writer(f).writerow([a.name, a.level, "black" if a.black else "white", result])


if __name__ == "__main__":
    main()
