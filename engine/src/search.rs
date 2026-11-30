//! Alpha-beta (PVS) search over the learned eval: iterative deepening, transposition table, MVV-LVA +
//! killer + history ordering, null-move pruning, reverse futility / futility / late-move pruning near the
//! leaves, late-move reductions, quiescence. Scores are for the side to move:
//! net eval in [-1, 1], mate = MATE - ply (outside the eval range so any mate outranks any eval).
use crate::{features::features, nn::Net};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use shakmaty::{zobrist::Zobrist64, CastlingMode, Chess, EnPassantMode, FromSetup, Move, Position};
use std::time::{Duration, Instant};

pub const MATE: f32 = 100.0;
const MATE_BOUND: f32 = MATE - 50.0; // |score| above this is a mate score (plies never reach 50)
const QDEPTH: i32 = 8;
const MAX_PLY: usize = 40; // + QDEPTH stays below 50, keeping mate scores above MATE_BOUND
const EPS: f32 = 1e-4; // null window width; evals are floats, so "beta - 1" becomes "beta - EPS"
const TT_SIZE: usize = 1 << 20;
const RFP_MARGIN: f32 = 0.07; // per ply of depth; a pawn is worth ~0.05-0.1 near equality
// Forward pruning trades accuracy at a given depth for reaching deeper in the same time, so only
// searches allowed to go deep use it: depth-capped levels 1-5 measured ~110 (level 4) / ~60 (level 5)
// Elo weaker with it, level 6 (time-limited) ~140 Elo stronger.
const SELECTIVE_DEPTH: u32 = 6;
const FUT_MARGIN: f32 = 0.1;
const HIST_MAX: i32 = 7_000;
const EVAL_CACHE: usize = 1 << 18;

/// level -> (max depth, ms per move or 0 = none, probability of a random move, gaussian noise on root scores).
/// Each level is clearly stronger than the one below (Lichess puzzle rating ~810, 1300, 1705, 2150, 2340, 2665).
pub const LEVELS: [(u32, u64, f64, f32); 6] = [
    (1, 0, 0.75, 0.0),
    (1, 0, 0.1, 0.2),
    (2, 0, 0.05, 0.1),
    (3, 0, 0.0, 0.0),
    (5, 300, 0.0, 0.0),
    (64, 2000, 0.0, 0.0),
];

const VALUE: [i32; 7] = [0, 1, 3, 3, 5, 9, 0]; // indexed by Role as usize (Pawn = 1)

#[derive(Clone, Copy, Default)]
struct Entry {
    key: u64,
    mv: Option<Move>,
    score: f32,
    depth: i8,
    bound: u8, // EXACT / LOWER / UPPER
}
const EXACT: u8 = 1;
const LOWER: u8 = 2;
const UPPER: u8 = 3;

pub fn hash(pos: &Chess) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

pub struct Searcher {
    pub net: Net,
    pub verbose: bool, // print UCI `info` lines
    pub nodes: u64,
    rng: StdRng,
    tt: Vec<Entry>,
    evals: Vec<(u64, f32)>,
    killers: [[Option<Move>; 2]; MAX_PLY + 1],
    history: [[[i32; 64]; 64]; 2], // [side to move][from][to]: quiet moves that caused cutoffs, for ordering
    path: Vec<u64>, // hashes of game history + current search line, for repetition detection
    deadline: Option<Instant>,
    stop: bool,
    selective: bool, // forward pruning near the leaves (RFP, futility, LMP), see SELECTIVE_DEPTH
}

impl Searcher {
    pub fn new(net: Net, seed: u64) -> Searcher {
        Searcher { net, verbose: false, nodes: 0, rng: StdRng::seed_from_u64(seed), tt: vec![Entry::default(); TT_SIZE],
                   evals: vec![(0, 0.0); EVAL_CACHE], killers: [[None; 2]; MAX_PLY + 1], history: [[[0; 64]; 64]; 2], path: Vec::new(),
                   deadline: None, stop: false, selective: false }
    }

    pub fn seed(&mut self, seed: u64) {
        self.rng = StdRng::seed_from_u64(seed);
    }

    pub fn clear(&mut self) {
        self.tt.fill(Entry::default());
        self.history = [[[0; 64]; 64]; 2];
    }

    /// Pick a move at `level` (1..=LEVELS.len()); `depth`/`time` can only tighten the level's own limits.
    /// `history` = hashes of the positions before `pos` in the game. Panics if there is no legal move.
    pub fn go(&mut self, pos: &Chess, history: &[u64], level: usize, depth: Option<u32>, time: Option<Duration>) -> Move {
        let (ldepth, ms, p_random, noise) = LEVELS[level.clamp(1, LEVELS.len()) - 1];
        let moves = pos.legal_moves();
        if self.rng.random::<f64>() < p_random {
            return moves[self.rng.random_range(0..moves.len())];
        }
        let level_time = (ms > 0).then(|| Duration::from_millis(ms));
        let time = match (level_time, time) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        self.search(pos, history, depth.map_or(ldepth, |d| d.min(ldepth)), time, noise).0
    }

    /// Iterative deepening. Returns (best move, its score). With noise > 0 every root move gets an exact
    /// score (full window, like agent.py) and the move maximising score + N(0, noise) is played.
    pub fn search(&mut self, pos: &Chess, history: &[u64], max_depth: u32, time: Option<Duration>, noise: f32) -> (Move, f32) {
        let start = Instant::now();
        self.deadline = time.map(|t| start + t);
        self.stop = false;
        self.selective = max_depth >= SELECTIVE_DEPTH;
        self.nodes = 0;
        self.killers = [[None; 2]; MAX_PLY + 1];
        self.history.iter_mut().flatten().flatten().for_each(|h| *h /= 2);
        self.path = history.to_vec();
        let root_hash = hash(pos);
        let tt_move = self.probe(root_hash).and_then(|e| e.mv);
        let mut moves: Vec<(f32, Move)> = self.ordered(pos, tt_move, 0).into_iter().map(|m| (0.0, m)).collect();
        assert!(!moves.is_empty(), "no legal moves");
        if moves.len() == 1 {
            return (moves[0].1, 0.0);
        }
        self.path.push(root_hash);
        let mut best = (moves[0].1, -MATE - 1.0);
        for depth in 1..=max_depth.max(1) as i32 {
            let mut alpha = -MATE - 1.0;
            let mut iter_best: Option<(Move, f32)> = None;
            for i in 0..moves.len() {
                let m = moves[i].1;
                let mut child = pos.clone();
                child.play_unchecked(m);
                // PVS: once a best move exists, the others only need to prove they are not better (null window)
                let mut s = if i == 0 || noise > 0.0 { f32::INFINITY } else { -self.negamax(&child, depth - 1, -alpha - EPS, -alpha, 1, true) };
                if s > alpha && !self.stop {
                    let a = if noise > 0.0 { -MATE - 1.0 } else { alpha };
                    s = -self.negamax(&child, depth - 1, -MATE - 1.0, -a, 1, true);
                }
                if self.stop {
                    break;
                }
                moves[i].0 = s;
                if s > alpha {
                    alpha = s;
                    iter_best = Some((m, s));
                }
            }
            // an aborted iteration still searched the previous best first, so its best is at least as informed
            if let Some((m, s)) = iter_best {
                best = (m, s);
            }
            if self.stop {
                break;
            }
            moves.sort_by(|a, b| b.0.total_cmp(&a.0));
            self.store(root_hash, best.0.into(), best.1, depth, EXACT, 0);
            if self.verbose {
                let el = start.elapsed().as_secs_f64().max(1e-6);
                println!("info depth {depth} score {} nodes {} nps {} time {} pv {}", uci_score(best.1), self.nodes,
                         (self.nodes as f64 / el) as u64, (el * 1000.0) as u64, best.0.to_uci(CastlingMode::Standard));
            }
            if best.1 > MATE_BOUND {
                break; // forced mate found
            }
            // the next iteration would very likely not finish in time
            if time.is_some_and(|t| start.elapsed() * 2 > t) {
                break;
            }
        }
        self.path.pop();
        if noise > 0.0 {
            let mut pick = (f32::NEG_INFINITY, best.0, best.1);
            for &(s, m) in &moves {
                let n = s + noise * gauss(&mut self.rng);
                if n > pick.0 {
                    pick = (n, m, s);
                }
            }
            return (pick.1, pick.2);
        }
        best
    }

    fn time_up(&mut self) -> bool {
        if self.nodes & 1023 == 0 && self.deadline.is_some_and(|d| Instant::now() >= d) {
            self.stop = true;
        }
        self.stop
    }

    fn is_draw(&self, pos: &Chess, h: u64) -> bool {
        let hm = pos.halfmoves() as usize;
        if hm >= 100 || pos.is_insufficient_material() {
            return true;
        }
        // repetition: same side to move, within the reversible-move window. Twofold counts, as in agent.py.
        let n = self.path.len();
        (4..=hm.min(n)).step_by(2).any(|k| self.path[n - k] == h)
    }

    fn negamax(&mut self, pos: &Chess, mut depth: i32, mut alpha: f32, beta: f32, ply: usize, null_ok: bool) -> f32 {
        self.nodes += 1;
        if self.time_up() {
            return 0.0;
        }
        let h = hash(pos);
        if self.is_draw(pos, h) {
            return 0.0;
        }
        let in_check = pos.is_check();
        if in_check && ply < MAX_PLY / 2 {
            depth += 1; // check extension: forcing lines, finds mates
        }
        if depth <= 0 || ply >= MAX_PLY {
            return self.quiesce(pos, alpha, beta, ply, QDEPTH);
        }
        let entry = self.probe(h);
        if let Some(e) = entry {
            let s = from_tt(e.score, ply);
            if e.depth as i32 >= depth && (e.bound == EXACT || (e.bound == LOWER && s >= beta) || (e.bound == UPPER && s <= alpha)) {
                return s;
            }
        }
        let moves = self.ordered(pos, entry.and_then(|e| e.mv), ply);
        if moves.is_empty() {
            return if in_check { -MATE + ply as f32 } else { 0.0 };
        }
        let pv = beta - alpha > 2.0 * EPS;
        let eval = if in_check { -MATE } else { self.eval(pos, h) };
        // reverse futility: near the leaves, a static eval far above beta is not going to drop below it
        if self.selective && !pv && !in_check && depth <= 3 && beta.abs() < MATE_BOUND && eval - RFP_MARGIN * depth as f32 >= beta {
            return eval;
        }
        // null move: if passing still fails high, a real move will too (unsafe in zugzwang, so need a piece)
        if null_ok && !in_check && depth >= 3 && beta.abs() < MATE_BOUND && has_piece(pos) && eval >= beta {
            let mut setup = pos.to_setup(EnPassantMode::Always);
            setup.swap_turn();
            setup.halfmoves = 0; // repetitions cannot span a null move
            if let Ok(null) = Chess::from_setup(setup, CastlingMode::Standard) {
                self.path.push(h);
                let s = -self.negamax(&null, depth - 3 - depth / 4, -beta, -beta + EPS, ply + 1, false);
                self.path.pop();
                if self.stop {
                    return 0.0;
                }
                if s >= beta {
                    return if s > MATE_BOUND { beta } else { s };
                }
            }
        }
        let orig_alpha = alpha;
        let mut best = (-MATE - 1.0, None);
        self.path.push(h);
        for (i, &m) in moves.iter().enumerate() {
            let mut child = pos.clone();
            child.play_unchecked(m);
            let quiet = !m.is_capture() && !m.is_promotion();
            // futility: near the leaves, a quiet move cannot lift a static eval far below alpha up to it
            let fut = eval + FUT_MARGIN * depth as f32;
            // late move pruning: at low depth, quiets this far down the ordering are not worth a search
            let late = i as i32 >= 4 + 2 * depth * depth;
            if self.selective && i > 0 && quiet && !pv && !in_check && depth <= 3 && (late || depth <= 2 && fut <= alpha) && alpha.abs() < MATE_BOUND && !child.is_check() {
                if !late {
                    best.0 = best.0.max(fut);
                }
                continue;
            }
            // PVS: after the first move, null-window searches; late quiet moves are rarely best, so also
            // shallower (LMR). Re-search at full depth, then with the full window, while they beat alpha.
            let mut s = alpha;
            if i > 0 {
                let r = if i >= 3 && depth >= 3 && quiet && !in_check && !child.is_check() && !self.killers[ply].contains(&Some(m)) {
                    // more for later moves at higher depth, less on the PV
                    let r = ((depth as f32).ln() * (i as f32).ln() / 2.0) as i32 - pv as i32;
                    r.clamp(1, depth - 2)
                } else { 0 };
                s = -self.negamax(&child, depth - 1 - r, -alpha - EPS, -alpha, ply + 1, true);
                if s > alpha && r > 0 && !self.stop {
                    s = -self.negamax(&child, depth - 1, -alpha - EPS, -alpha, ply + 1, true);
                }
            }
            if i == 0 || (s > alpha && s < beta && !self.stop) {
                s = -self.negamax(&child, depth - 1, -beta, -alpha, ply + 1, true);
            }
            if self.stop {
                self.path.pop();
                return 0.0;
            }
            if s > best.0 {
                best = (s, Some(m));
            }
            if s > alpha {
                alpha = s;
            }
            if alpha >= beta {
                if quiet {
                    if self.killers[ply][0] != Some(m) {
                        self.killers[ply] = [Some(m), self.killers[ply][0]];
                    }
                    // reward the cutoff move, penalise the quiets searched before it
                    let bonus = depth * depth;
                    self.add_history(pos, m, bonus);
                    for &q in moves[..i].iter().filter(|q| !q.is_capture() && !q.is_promotion()) {
                        self.add_history(pos, q, -bonus);
                    }
                }
                break;
            }
        }
        self.path.pop();
        let bound = if best.0 >= beta { LOWER } else if best.0 > orig_alpha { EXACT } else { UPPER };
        self.store(h, best.1, best.0, depth, bound, ply);
        best.0
    }

    fn quiesce(&mut self, pos: &Chess, mut alpha: f32, beta: f32, ply: usize, qd: i32) -> f32 {
        self.nodes += 1;
        if self.time_up() {
            return 0.0;
        }
        if pos.is_insufficient_material() {
            return 0.0;
        }
        let mut moves = pos.legal_moves();
        let in_check = pos.is_check();
        if moves.is_empty() {
            return if in_check { -MATE + ply as f32 } else { 0.0 };
        }
        if qd <= 0 {
            return self.eval(pos, hash(pos));
        }
        if !in_check {
            // stand pat; otherwise only captures and promotions (in check: every evasion, so mates are seen)
            let stand = self.eval(pos, hash(pos));
            if stand >= beta {
                return stand;
            }
            alpha = alpha.max(stand);
            moves.retain(|m| m.is_capture() || m.is_promotion());
        }
        moves.sort_by_key(|&m| -mvv_lva(m));
        for m in moves {
            let mut child = pos.clone();
            child.play_unchecked(m);
            let s = -self.quiesce(&child, -beta, -alpha, ply + 1, qd - 1);
            if self.stop {
                return 0.0;
            }
            if s >= beta {
                return s;
            }
            alpha = alpha.max(s);
        }
        alpha
    }

    fn eval(&mut self, pos: &Chess, h: u64) -> f32 {
        let slot = &mut self.evals[h as usize & (EVAL_CACHE - 1)];
        if slot.0 != h {
            *slot = (h, self.net.eval(&features(pos)));
        }
        slot.1
    }

    /// TT move first, then captures/promotions by MVV-LVA, then killers, then the remaining quiets.
    fn ordered(&self, pos: &Chess, tt_move: Option<Move>, ply: usize) -> shakmaty::MoveList {
        let mut moves = pos.legal_moves();
        let k = self.killers[ply.min(MAX_PLY)];
        moves.sort_by_cached_key(|&m| {
            -if Some(m) == tt_move { 1_000_000 }
            else if m.is_capture() || m.is_promotion() { 10_000 + mvv_lva(m) }
            else if Some(m) == k[0] { 9_000 } else if Some(m) == k[1] { 8_000 } else { self.history_of(pos, m) }
        });
        moves
    }

    fn history_of(&self, pos: &Chess, m: Move) -> i32 {
        self.history[pos.turn() as usize][m.from().map_or(0, |f| f as usize)][m.to() as usize]
    }

    fn add_history(&mut self, pos: &Chess, m: Move, bonus: i32) {
        // gravity: saturates towards +-HIST_MAX, so quiets always order below killers (8000)
        let h = &mut self.history[pos.turn() as usize][m.from().map_or(0, |f| f as usize)][m.to() as usize];
        *h += bonus - *h * bonus.abs() / HIST_MAX;
    }

    fn probe(&self, h: u64) -> Option<Entry> {
        let e = self.tt[h as usize & (TT_SIZE - 1)];
        (e.key == h && e.bound != 0).then_some(e)
    }

    fn store(&mut self, h: u64, mv: Option<Move>, score: f32, depth: i32, bound: u8, ply: usize) {
        // mate scores are stored relative to this node, so they stay right when reached at another ply
        let score = if score > MATE_BOUND { score + ply as f32 } else if score < -MATE_BOUND { score - ply as f32 } else { score };
        self.tt[h as usize & (TT_SIZE - 1)] = Entry { key: h, mv, score, depth: depth.min(127) as i8, bound };
    }
}

fn from_tt(s: f32, ply: usize) -> f32 {
    if s > MATE_BOUND { s - ply as f32 } else if s < -MATE_BOUND { s + ply as f32 } else { s }
}

fn mvv_lva(m: Move) -> i32 {
    let victim = if m.is_en_passant() { 1 } else { m.capture().map_or(0, |r| VALUE[r as usize]) };
    10 * victim - VALUE[m.role() as usize] + if m.is_promotion() { 20 } else { 0 }
}

fn has_piece(pos: &Chess) -> bool {
    let b = pos.board();
    (pos.us() & !b.pawns() & !b.kings()).any()
}

fn gauss(rng: &mut StdRng) -> f32 {
    // Box-Muller; rand_distr is not a dependency
    let (u, v): (f64, f64) = (rng.random::<f64>().max(1e-12), rng.random());
    ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
}

/// UCI score string: `mate N` for mates, else `cp` = eval * 1000 (the net's [-1, 1] has no pawn unit).
pub fn uci_score(s: f32) -> String {
    if s.abs() > MATE_BOUND {
        let plies = (MATE - s.abs()).round() as i32;
        format!("mate {}", if s > 0.0 { (plies + 1) / 2 } else { -(plies + 1) / 2 })
    } else {
        format!("cp {}", (s * 1000.0).round() as i32)
    }
}
