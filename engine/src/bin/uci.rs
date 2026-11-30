//! UCI front end. Options: Level (1-6), Seed, Weights (default models/weights.bin, then ../models/weights.bin).
use engine::{nn::Net, search::{hash, Searcher, LEVELS}};
use shakmaty::{fen::Fen, uci::UciMove, CastlingMode, Chess, Color, Position};
use std::io::{self, BufRead, Write};
use std::time::Duration;

fn main() {
    let mut level = LEVELS.len();
    let mut seed = 0u64;
    let mut weights: Option<String> = None;
    let mut searcher: Option<Searcher> = None;
    let mut pos = Chess::default();
    let mut history: Vec<u64> = Vec::new();
    for line in io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.first().copied() {
            Some("uci") => {
                println!("id name chess-agent\nid author chess-agent");
                println!("option name Level type spin default {0} min 1 max {0}", LEVELS.len());
                println!("option name Seed type spin default 0 min 0 max 2147483647");
                println!("option name Weights type string default models/weights.bin");
                println!("uciok");
            }
            Some("setoption") => {
                let name = t.iter().position(|&w| w == "name").map(|i| t[i + 1].to_ascii_lowercase());
                let value = t.iter().position(|&w| w == "value").map(|i| t[i + 1..].join(" "));
                match (name.as_deref(), value) {
                    (Some("level"), Some(v)) => level = v.parse::<usize>().unwrap_or(LEVELS.len()).clamp(1, LEVELS.len()),
                    (Some("seed"), Some(v)) => {
                        seed = v.parse().unwrap_or(0);
                        if let Some(s) = searcher.as_mut() { s.seed(seed) }
                    }
                    (Some("weights"), Some(v)) => {
                        weights = Some(v);
                        searcher = None;
                    }
                    _ => println!("info string unknown option: {line}"),
                }
            }
            Some("isready") => {
                if searcher.is_none() { searcher = Some(load(weights.as_deref(), seed)) }
                println!("readyok");
            }
            Some("ucinewgame") => {
                if let Some(s) = searcher.as_mut() { s.clear() }
            }
            Some("position") => match parse_position(&t) {
                Some((p, h)) => (pos, history) = (p, h),
                None => println!("info string bad position: {line}"),
            },
            Some("go") => {
                let s = searcher.get_or_insert_with(|| load(weights.as_deref(), seed));
                let arg = |k: &str| t.iter().position(|&w| w == k).and_then(|i| t.get(i + 1)?.parse::<u64>().ok());
                let (clock, inc) = if pos.turn() == Color::White { ("wtime", "winc") } else { ("btime", "binc") };
                // with a clock: spend ~1/30 of what is left plus most of the increment (never more than the level's own time)
                let time = arg("movetime").or_else(|| arg(clock).map(|c| c / 30 + arg(inc).unwrap_or(0) * 4 / 5))
                    .map(Duration::from_millis);
                if pos.legal_moves().is_empty() {
                    println!("bestmove 0000");
                } else {
                    s.verbose = true;
                    let m = s.go(&pos, &history, level, arg("depth").map(|d| d as u32), time);
                    println!("bestmove {}", m.to_uci(CastlingMode::Standard));
                }
            }
            Some("quit") => break,
            _ => {} // "stop" etc.: search is synchronous, nothing to interrupt
        }
        io::stdout().flush().ok();
    }
}

fn load(path: Option<&str>, seed: u64) -> Searcher {
    let candidates = match path {
        Some(p) => vec![p.to_string()],
        None => vec!["models/weights.bin".to_string(), "../models/weights.bin".to_string()],
    };
    for p in &candidates {
        if let Ok(net) = Net::load(p) {
            return Searcher::new(net, seed);
        }
    }
    eprintln!("error: cannot load weights from {candidates:?} (set `setoption name Weights value <path>`)");
    println!("info string error: cannot load weights from {candidates:?}");
    std::process::exit(1);
}

/// `position startpos|fen <fen> [moves m1 m2 ...]` -> position + hashes of all earlier positions.
fn parse_position(t: &[&str]) -> Option<(Chess, Vec<u64>)> {
    let moves_at = t.iter().position(|&w| w == "moves").unwrap_or(t.len());
    let mut pos: Chess = match t.get(1)? {
        &"startpos" => Chess::default(),
        &"fen" => t[2..moves_at].join(" ").parse::<Fen>().ok()?.into_position(CastlingMode::Standard).ok()?,
        _ => return None,
    };
    let mut history = Vec::new();
    for mv in t.iter().skip(moves_at + 1) {
        let m = mv.parse::<UciMove>().ok()?.to_move(&pos).ok()?;
        history.push(hash(&pos));
        pos.play_unchecked(m);
    }
    Some((pos, history))
}
