//! Train the value net from scratch on human games.
//! Usage: train [--games N] [--epochs E] [--hidden H] [--min-elo R] [--out PATH] [--pgn PATH] [--eval WEIGHTS]...
//! --min-elo R keeps only games where both players are rated >= R, not bullet, not lost on time.
//! --teacher W [--depth D] [--lambda L]: distillation, label = L * (search score of net W at depth D) + (1 - L) * result;
//!   the teacher scores are cached in data/labels-<teacher hash>-d<D>-n<positions>.bin (search is the slow part).
//! With --eval, only reports val MSE + sign checks of the given weights on the same split.
use std::{fs::File, ops::ControlFlow, time::Instant};

use engine::{features::{features, N_FEATURES}, nn::Net, search::Searcher};
use pgn_reader::{RawTag, Reader, SanPlus, Visitor};
use rand::{RngExt, SeedableRng, rngs::StdRng, seq::{SliceRandom, index::sample}};
use rayon::prelude::*;
use shakmaty::{CastlingMode, Chess, Color, Position, fen::Fen};

const PER_GAME: usize = 8;
const BATCH: usize = 512;
const LR: f32 = 1e-3; // halved every epoch after the first

/// Sparse dataset: position p has features idx[off[p]..off[p + 1]].
#[derive(Default)]
struct Data {
    idx: Vec<u16>,
    off: Vec<usize>,
    y: Vec<f32>,
    gid: Vec<usize>,
    pos: Vec<Chess>, // only kept for distillation
}

impl Data {
    fn x(&self, p: usize) -> &[u16] {
        &self.idx[self.off[p]..self.off[p + 1]]
    }
}

struct Sampler {
    data: Data,
    min_elo: u32,
    keep_pos: bool,
    rng: StdRng,
    games: usize,
}

impl Visitor for Sampler {
    type Tags = (Option<f32>, bool); // (result, passes the filter)
    type Movetext = (f32, Chess, Vec<Chess>);
    type Output = ();

    fn begin_tags(&mut self) -> ControlFlow<(), Self::Tags> {
        self.games += 1;
        ControlFlow::Continue((None, true))
    }

    fn tag(&mut self, (result, ok): &mut Self::Tags, name: &[u8], value: RawTag<'_>) -> ControlFlow<()> {
        let v = value.as_bytes();
        if self.min_elo > 0 {
            let num = |s: &[u8]| std::str::from_utf8(s).ok().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
            match name {
                b"WhiteElo" | b"BlackElo" => *ok &= num(v) >= self.min_elo,
                // "base+inc" in seconds; under 3 minutes for a 40-move game is bullet
                b"TimeControl" => *ok &= v.split(|&c| c == b'+').map(num).collect::<Vec<_>>()
                    .as_slice().get(..2).is_some_and(|t| t[0] + 40 * t[1] >= 180),
                b"Termination" => *ok &= v != b"Time forfeit",
                _ => {}
            }
        }
        if name == b"Result" {
            *result = match v {
                b"1-0" => Some(1.0),
                b"0-1" => Some(-1.0),
                b"1/2-1/2" => Some(0.0),
                _ => None,
            };
        }
        ControlFlow::Continue(())
    }

    fn begin_movetext(&mut self, (result, ok): Self::Tags) -> ControlFlow<(), Self::Movetext> {
        match result.filter(|_| ok) {
            Some(r) => ControlFlow::Continue((r, Chess::default(), Vec::new())),
            None => ControlFlow::Break(()),
        }
    }

    fn san(&mut self, (_, pos, seen): &mut Self::Movetext, san: SanPlus) -> ControlFlow<()> {
        let Ok(m) = san.san.to_move(pos) else { return ControlFlow::Break(()) };
        seen.push(pos.clone());
        pos.play_unchecked(m);
        ControlFlow::Continue(())
    }

    fn end_game(&mut self, (result, _, seen): Self::Movetext) {
        if seen.len() < 20 {
            return;
        }
        for i in sample(&mut self.rng, seen.len() - 10, PER_GAME.min(seen.len() - 10)) {
            let pos = &seen[10 + i];
            self.data.idx.extend(features(pos).into_iter().map(|f| f as u16));
            self.data.off.push(self.data.idx.len());
            self.data.y.push(if pos.turn() == Color::White { result } else { -result });
            self.data.gid.push(self.games - 1);
            if self.keep_pos {
                self.data.pos.push(pos.clone());
            }
        }
    }
}

fn load(path: &str, max_games: usize, min_elo: u32, keep_pos: bool) -> (Data, usize) {
    let mut reader = Reader::new(zstd::Decoder::new(File::open(path).expect("open pgn")).unwrap());
    let mut s = Sampler { data: Data { off: vec![0], ..Data::default() }, min_elo, keep_pos, rng: StdRng::seed_from_u64(0), games: 0 };
    while s.games < max_games {
        match reader.read_game(&mut s) {
            Ok(Some(())) => {}
            Ok(None) => break,
            Err(e) => { eprintln!("stopping at game {}: {e} (truncated download?)", s.games); break }
        }
        if s.games % 200000 == 0 {
            eprintln!("games {}  positions {}", s.games, s.data.y.len());
        }
    }
    (s.data, s.games)
}

/// Blend each label with the teacher's search score (side-to-move view, mates clamped to +-1).
fn distill(d: &mut Data, teacher: &str, depth: u32, lambda: f32, cache: &str) {
    let scores: Vec<f32> = match std::fs::read(cache) {
        Ok(b) if b.len() == 4 * d.y.len() => b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        _ => {
            let net = Net::load(teacher).expect("load teacher");
            let t0 = Instant::now();
            let done = std::sync::atomic::AtomicUsize::new(0);
            let scores: Vec<f32> = d.pos.par_chunks(5000).flat_map_iter(|c| {
                let mut s = Searcher::new(net.clone(), 0);
                let out: Vec<f32> = c.iter().map(|p| s.search(p, &[], depth, None, 0.0).1.clamp(-1.0, 1.0)).collect();
                let n = done.fetch_add(c.len(), std::sync::atomic::Ordering::Relaxed) + c.len();
                eprintln!("labelled {n}/{}  {:.0}s", d.pos.len(), t0.elapsed().as_secs_f64());
                out
            }).collect();
            std::fs::write(cache, scores.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).expect("write label cache");
            scores
        }
    };
    for (y, s) in d.y.iter_mut().zip(scores) {
        *y = lambda * s + (1.0 - lambda) * *y;
    }
}

fn mse(net: &Net, d: &Data, rows: &[usize]) -> f64 {
    rows.par_iter().map(|&p| {
        let x: Vec<usize> = d.x(p).iter().map(|&i| i as usize).collect();
        (net.eval(&x) as f64 - d.y[p] as f64).powi(2)
    }).sum::<f64>() / rows.len() as f64
}

fn add(a: &mut Net, b: &Net) {
    for (x, y) in a.arrays_mut().into_iter().zip(b.arrays()) {
        x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
    }
}

/// One Adam step (PyTorch defaults: betas 0.9/0.999, eps 1e-8); dense, like torch with a dense grad.
fn adam(net: &mut Net, m: &mut Net, v: &mut Net, g: &Net, t: i32, lr: f32) {
    let (b1, b2) = (0.9f32, 0.999f32);
    let (c1, c2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
    for (((p, m), v), g) in net.arrays_mut().into_iter().zip(m.arrays_mut()).zip(v.arrays_mut()).zip(g.arrays()) {
        for i in 0..p.len() {
            m[i] = b1 * m[i] + (1.0 - b1) * g[i];
            v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
            p[i] -= lr * (m[i] / c1) / ((v[i] / c2).sqrt() + 1e-8);
        }
    }
}

fn sign_checks(net: &Net) {
    // white is a queen up (black's queen removed); same position with either side to move
    for fen in ["rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"] {
        let pos: Chess = fen.parse::<Fen>().unwrap().into_position(CastlingMode::Standard).unwrap();
        println!("  {:+.3}  {fen}", net.eval(&features(&pos)));
    }
}

fn main() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let (mut games, mut epochs, mut hidden, mut min_elo) = (usize::MAX, 2, 256, 0);
    // each run gets its own file; the best one is then copied to models/weights.bin (the active net)
    let stamp = std::process::Command::new("date").arg("+%Y%m%d-%H%M%S").output().expect("date");
    let stamp = String::from_utf8_lossy(&stamp.stdout).trim().to_string();
    let active = format!("{dir}/models/weights.bin");
    let (mut out, mut pgn) = (format!("{dir}/models/weights-{stamp}.bin"), format!("{dir}/data/games.pgn.zst"));
    let mut evals = Vec::new();
    let mut activate = true;
    let (mut teacher, mut depth, mut lambda) = (None, 3, 0.7f32);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let v = args.next().unwrap_or_else(|| panic!("missing value for {a}"));
        match a.as_str() {
            "--games" => games = v.parse().expect("--games N"),
            "--epochs" => epochs = v.parse().expect("--epochs E"),
            "--hidden" => hidden = v.parse().expect("--hidden H"),
            "--min-elo" => min_elo = v.parse().expect("--min-elo R"),
            "--teacher" => teacher = Some(v),
            "--depth" => depth = v.parse().expect("--depth D"),
            "--lambda" => lambda = v.parse().expect("--lambda L"),
            "--out" => { out = v; activate = false } // explicit output: leave the active net alone
            "--pgn" => pgn = v,
            "--eval" => evals.push(v),
            _ => panic!("unknown argument {a}"),
        }
    }

    let t0 = Instant::now();
    let (mut d, n_games) = load(&pgn, games, min_elo, teacher.is_some());
    println!("parsed {n_games} games -> {} positions in {:.1}s", d.y.len(),
             t0.elapsed().as_secs_f64());
    if let Some(t) = &teacher {
        // key the cache by the teacher's bytes: weights.bin holds different nets over time
        let mut h = std::hash::DefaultHasher::new();
        std::hash::Hash::hash(&std::fs::read(t).expect("read teacher"), &mut h);
        let name = format!("{:016x}", std::hash::Hasher::finish(&h));
        let cache = format!("{dir}/data/labels-{name}-d{depth}-n{}.bin", d.y.len());
        distill(&mut d, t, depth, lambda, &cache);
        println!("distilled labels: teacher {t} depth {depth} lambda {lambda}");
    }
    // split by game, not by position: positions of one game in both sets would leak the label
    let (va, mut tr): (Vec<usize>, Vec<usize>) = (0..d.y.len()).partition(|&p| d.gid[p] % 20 == 0);
    let base = va.iter().map(|&p| (d.y[p] as f64).powi(2)).sum::<f64>() / va.len() as f64;
    println!("train {}  val {}  baseline predict-0 val mse {base:.4}", tr.len(), va.len());

    if !evals.is_empty() {
        for path in &evals {
            let net = Net::load(path).expect("load weights");
            println!("{path}: val mse {:.4}", mse(&net, &d, &va));
            sign_checks(&net);
        }
        return;
    }

    let mut rng = StdRng::seed_from_u64(0);
    let mut net = Net::zeros(N_FEATURES, hidden, 32);
    let fan_in = [N_FEATURES, N_FEATURES, hidden, hidden, 32, 32];
    for (arr, n) in net.arrays_mut().into_iter().zip(fan_in) {
        let b = 1.0 / (n as f32).sqrt(); // torch.nn.Linear default init bound
        arr.iter_mut().for_each(|x| *x = rng.random_range(-b..b));
    }
    let (mut m, mut v) = (Net::zeros(N_FEATURES, hidden, 32), Net::zeros(N_FEATURES, hidden, 32));
    let (mut best, mut t) = (f64::INFINITY, 0);
    for ep in 1..=epochs {
        let te = Instant::now();
        tr.shuffle(&mut rng);
        let mut train_loss = 0.0;
        for b in tr.chunks(BATCH) {
            let scale = 1.0 / b.len() as f32;
            let (g, loss) = b.par_chunks(64).map(|c| {
                let mut g = Net::zeros(N_FEATURES, hidden, 32);
                let loss: f64 = c.iter().map(|&p| (net.backprop(d.x(p), d.y[p], scale, &mut g) as f64 - d.y[p] as f64).powi(2)).sum();
                (g, loss)
            }).reduce_with(|(mut g, l), (h, k)| { add(&mut g, &h); (g, l + k) }).unwrap();
            train_loss += loss;
            t += 1;
            adam(&mut net, &mut m, &mut v, &g, t, LR * 0.5f32.powi(ep as i32 - 1));
        }
        let val = mse(&net, &d, &va);
        println!("epoch {ep}  train loss {:.4}  val mse {val:.4}  (baseline predict-0: {base:.4})  {:.1}s",
                 train_loss / tr.len() as f64, te.elapsed().as_secs_f64());
        if val < best {
            best = val;
            net.save(&out).expect("save weights"); // early stopping: file always holds the best-val epoch
            println!("  saved {out}");
        }
    }
    println!("best val mse {best:.4}  total {:.1}s", t0.elapsed().as_secs_f64());
    if activate {
        std::fs::copy(&out, &active).expect("activate weights");
        println!("active: {active} <- {out}");
    }
}
