# Chess Agent

A chess engine whose evaluation function is a neural network trained from scratch on human games, driven by alpha-beta search, with 6 strength levels and a browser board to play against it.

## How it works

**Data.** Lichess open database, October 2026 (CC0): the first 3 GB of the monthly file (9.16M games), keeping only games where both players are rated >= 1800, not bullet and not lost on time (`--min-elo 1800`). Up to 8 random positions per game from ply 10 onward, 9.09M positions total. Train/validation split is by game, so positions from one game never land in both sets.

**Labels (distillation).** Label = 0.7 x search score + 0.3 x game result, both from the side to move's view in [-1, 1]. The search score comes from this engine's own depth-3 search using the previous net (trained on game results only), so nothing outside the project is used. Labelling 9.09M positions takes ~6.5 h on 8 cores and is cached in `data/`.

**How each step helped** (head to head at level 5, 40-60 games, `results/match_2026.log`):

| Net | Score vs previous | ~ Elo |
|---|---|---|
| 2013 data, 925k positions, result labels | - | - |
| 2026 data filtered, 3.06M positions | 33.5/40 | +285 |
| 2026 data, 9.09M positions | 45/60 | +190 |
| same, distilled labels (in use) | 46/60 | +205 |

At equal data (1M positions), distilled labels beat result labels by about +145 Elo. Directly against the 3.06M-position net, the distilled net scores 49.5/60 (+270).

**Model.** MLP `772 -> 256 -> 32 -> 1` (ReLU, ReLU, tanh).
- Input: 12 piece types x 64 squares + 4 castling rights, always from the side to move's view (board flipped for Black).
  Sparse, so layer 1 is a sum of ~30 weight rows.
- Output: expected result for the side to move, in [-1, 1].
- Training: MSE, Adam (lr 1e-3, halved each epoch), batch 512, hand-written backprop (verified by finite differences), keep the best-validation epoch. 3 epochs, val MSE 0.104 against distilled labels (0.265 for always predicting 0). A 512-wide hidden layer was no better. On 8 CPU cores: ~2 min to parse 3 GB, ~100 s per epoch, 700 MB RAM.

**Search.** Negamax alpha-beta with principal variation search and iterative deepening under a time budget, transposition table, TT-move / MVV-LVA / killer / history move ordering, null-move pruning (depth-scaled reduction), late-move reductions, check extension and quiescence search. When the depth cap is 6 or more (level 6), reverse futility, futility and late-move pruning also apply: together the changes cut nodes to depth 7 by 91% (`cargo run --release --example bench 7`) and the new level 6 beats the old one 145.5/200, about +170 Elo (`results/search_ab.log`); at depth caps <= 5 the extra pruning lost strength, so levels 1-5 play as before. Mate scores sit outside the net's [-1, 1] range; repetition, 50-move rule, stalemate and insufficient material score 0. ~340k nodes/s, depth ~6 in 1-2 s. Alpha-beta was chosen over MCTS: with a small value net and a CPU it searches far deeper per second.

**Levels.** Six levels. Low levels play a random move with some probability and add noise to root scores; high levels search deeper or longer. They were picked from an earlier 10-level sweep, keeping only settings that were clearly stronger than the one below.

| Level | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Depth | 1 | 1 | 2 | 3 | 5 | time |
| Time/move | - | - | - | - | 0.3 s | 2 s |
| Random move | 75% | 10% | 5% | - | - | - |
| Root noise | - | 0.2 | 0.1 | - | - | - |

## Results

- **Legal play:** every move comes from the legal move generator; tests check it on random positions, and the web server rejects illegal moves.
- **vs random player:** level 6 wins 10/10 (5 as White, 5 as Black).
- **Ladder** (each level plays levels +1 and +2, 20 games per pair, max-likelihood Elo, random player = 0):

  | Level | 1 | 2 | 3 | 4 | 5 | 6 |
  |---|---|---|---|---|---|---|
  | Score vs level below | 14/20 vs random | 16/20 | 19.5/20 | 20/20 | 17/20 | 20/20 |
  | Elo vs random | 160 | 425 | 1035 | 1870 | 2175 | 3495 |

  Every level beats the one below. Most pairs end 14-20 out of 20, which only bounds the gap from below, so the Elo numbers are rough; the order is reliable, the exact gaps are not.

- **Against humans - Lichess puzzles:** 300 random puzzles whose ratings come from millions of human attempts. The agent must find every move of the solution; its rating is the max-likelihood fit.

  | Level | 1 | 2 | 3 | 4 | 5 | 6 |
  |---|---|---|---|---|---|---|
  | Solved | 13% | 37% | 60% | 83% | 89% | 96% |
  | Puzzle rating | 810 | 1300 | 1705 | 2150 | 2340 | 2665 |

  Measured with the current net and the improved search. Levels 1-3 are dominated by random moves and root noise, so they play well below what their puzzle ratings suggest in full games; the level-6 Elo gap is inflated because it won 20/20 against level 5. A second distillation round (teacher = the current net) was tried and lost 24.5/60, so the round-1 net stays in use.

  Puzzle ratings measure tactics and run higher than a player's game rating. For a game rating, play humans: `python/play.py` logs results to `results/human_games.csv`, or run the engine as a Lichess BOT (lichess-bot speaks UCI).

## Layout

| Path | |
|---|---|
| `engine/src/features.rs`, `nn.rs` | Input encoding; network forward/backward and `weights.bin` format |
| `engine/src/bin/train.rs` | Data pipeline, filtering, training, distillation |
| `engine/src/search.rs`, `bin/uci.rs` | Search, level table, UCI engine |
| `engine/src/bin/serve.rs`, `web/` | Web board (libraries vendored in `web/vendor/`, works offline): click or drag to move, legal-move dots, last move and check highlights, undo, game-over dialog with the reason, promotion picker; move list with review (click or <-/->/Home/End), flip (F), hint (arrow plus highlighted from/to squares), player bars with captured pieces, material and turn/thinking indicators, opening name for common lines, synthesized sounds with an on/off toggle, new-game dialog (level, white/black/random), phone action bar, game saved across reloads (files embedded in the server binary; browser tests in `web/test/`) |
| `engine/tests/` | Legality, mates, draws, gradient check, Rust/Python parity, 10 games vs random |
| `python/evaluate.py` | `random`, `ladder`, `puzzles`, `match` evaluations (Python, drives the engine over UCI) |
| `python/play.py` | Terminal play |
| `python/agent.py`, `python/train_prototype.py` | Python glue (`UciAgent`, random player) and the original Python prototype |
| `models/` | `weights.bin`, the net in use (training runs add `weights-<datetime>.bin`; `train_prototype.py` writes the prototype's `weights.npz`) |
| `data/` | Lichess PGN (downloaded), cached distillation labels |
| `results/` | Logs of the training and evaluation runs |

## Run

Everything runs from the `chess-agent/` folder. Playing needs only the Rust build; Python is only for the evaluation scripts.

### 1. Build (once, and again after changing Rust code)

```bash
curl -sSf https://sh.rustup.rs | sh -s -- -y        # install Rust if missing
(cd engine && cargo build --release)
```

### 2. Play in the browser

```bash
engine/target/release/serve                          # then open http://localhost:8000
```

It loads `models/weights.bin` once at start-up, so restart it (Ctrl+C, run again) after replacing that file. `serve 8000 models/<file>.bin` plays a specific version instead.

API (all files embedded in the binary; one thread per request, so files never wait behind an engine move):
- `POST /` `{"moves": ["e2e4", ...], "level": 1-6}` -> `{"agent": "e7e5"|null, "fen": "...", "status": ""|"checkmate"|"stalemate"|"insufficient"|"repetition"|"fifty"}`

Illegal moves and bodies over 64 KB get `400`.

### 3. Train a new net (optional)

```bash
mkdir -p data
# the start of a monthly dump is enough; the trainer stops cleanly at the cut (Lichess rate-limits many parallel downloads)
curl -r 0-2999999999 -o data/2026-10.3g.pgn.zst https://database.lichess.org/standard/lichess_db_standard_rated_2026-10.pgn.zst
# 1) result labels (~7 min), saved as models/weights-<datetime>.bin
engine/target/release/train --pgn data/2026-10.3g.pgn.zst --min-elo 1800 --epochs 3
# 2) distill from that net (~6.5 h the first time, labels then cached)
engine/target/release/train --pgn data/2026-10.3g.pgn.zst --min-elo 1800 --epochs 3 \
    --teacher models/weights-<datetime>.bin --depth 3 --lambda 0.7
```

Each run saves `models/weights-YYYYMMDD-HHMMSS.bin` and copies it to `models/weights.bin`, the net in use. To switch versions: `cp models/weights-<datetime>.bin models/weights.bin`, then restart `serve`. With `--out PATH` the run saves only there and leaves `weights.bin` alone.

### 4. Test and evaluate (optional, needs Python)

```bash
(cd engine && cargo test --release)
uv venv && uv pip install chess numpy zstandard
.venv/bin/python python/evaluate.py random --level 6       # 10 games vs a random player
.venv/bin/python python/evaluate.py ladder --games 20      # levels against each other
.venv/bin/python python/evaluate.py puzzles --n 300        # Lichess puzzle rating per level
.venv/bin/python python/evaluate.py match --a models/A.bin --b models/B.bin --level 5 --games 40
```

Data: Lichess (CC0). Libraries: shakmaty, pgn-reader, python-chess (GPL-3.0), Chessground (GPL-3.0, lichess board), chess.js (BSD-2).
