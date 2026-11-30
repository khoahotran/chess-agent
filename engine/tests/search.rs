// Search behaviour: legal moves, mates, draws, and the top level vs a random mover.
use engine::{nn::Net, search::{hash, Searcher, LEVELS, MATE}};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use rayon::prelude::*;
use shakmaty::{fen::Fen, uci::UciMove, CastlingMode, Chess, Color, Position};

fn searcher(seed: u64) -> Searcher {
    Searcher::new(Net::load(concat!(env!("CARGO_MANIFEST_DIR"), "/../models/weights.bin")).unwrap(), seed)
}

fn fen(s: &str) -> Chess {
    s.parse::<Fen>().unwrap().into_position(CastlingMode::Standard).unwrap()
}

/// Plays UCI moves from `pos`, returning the final position and the hashes of the positions before it.
fn play(mut pos: Chess, moves: &str) -> (Chess, Vec<u64>) {
    let mut hist = Vec::new();
    for m in moves.split_whitespace() {
        let m = m.parse::<UciMove>().unwrap().to_move(&pos).unwrap();
        hist.push(hash(&pos));
        pos.play_unchecked(m);
    }
    (pos, hist)
}

#[test]
fn bestmove_always_legal() {
    let mut s = searcher(1);
    let mut rng = StdRng::seed_from_u64(7);
    let mut checked = 0;
    for game in 0..20 {
        let mut pos = Chess::default();
        for _ in 0..rng.random_range(0..120) {
            let moves = pos.legal_moves();
            if moves.is_empty() { break }
            pos.play_unchecked(moves[rng.random_range(0..moves.len())]);
        }
        if pos.legal_moves().is_empty() { continue }
        for level in [1, 3, 6] {
            let m = s.go(&pos, &[], level, Some(3), None);
            assert!(pos.is_legal(m), "game {game} level {level}: illegal {m:?}");
            checked += 1;
        }
    }
    assert!(checked > 40);
}

#[test]
fn finds_mate_in_one() {
    let (pos, hist) = play(Chess::default(), "f2f3 e7e5 g2g4");
    let (m, score) = searcher(0).search(&pos, &hist, 3, None, 0.0);
    assert_eq!(m.to_uci(CastlingMode::Standard).to_string(), "d8h4");
    assert_eq!(score, MATE - 1.0);
}

#[test]
fn finds_mate_in_two() {
    // smothered mate: 1.Qg8+ Rxg8 2.Nf7# (unique, checked with python-chess)
    let (m, score) = searcher(0).search(&fen("r6k/6pp/7N/8/2Q5/8/5PPP/6K1 w - - 0 1"), &[], 5, None, 0.0);
    assert_eq!(m.to_uci(CastlingMode::Standard).to_string(), "c4g8");
    assert_eq!(score, MATE - 3.0);
}

#[test]
fn draws_score_zero() {
    let mut s = searcher(0);
    // insufficient material
    assert_eq!(s.search(&fen("8/8/8/4k3/8/8/8/4K1N1 w - - 0 1"), &[], 4, None, 0.0).1, 0.0);
    // 50-move rule: a queen up, but every non-mating move hits halfmove 100
    let (_, won) = s.search(&fen("7k/8/8/8/8/8/8/K5Q1 w - - 0 80"), &[], 3, None, 0.0);
    let (_, fifty) = s.search(&fen("7k/8/8/8/8/8/8/K5Q1 w - - 99 80"), &[], 3, None, 0.0);
    assert!(won > 0.3 && fifty == 0.0, "won {won} fifty {fifty}");
}

#[test]
fn repetition_is_a_draw() {
    // white (knight vs queen) is lost, but Nf3 repeats the position after 1.Nf3 Kg8 2.Ng1 Kh8
    let start = fen("7k/8/8/8/8/8/q7/6NK w - - 0 1");
    let mut s = searcher(0);
    let (_, lost) = s.search(&start, &[], 3, None, 0.0);
    let (pos, hist) = play(start, "g1f3 h8g8 f3g1 g8h8");
    s.clear();
    let (m, score) = s.search(&pos, &hist, 3, None, 0.0);
    assert!(lost < -0.3, "lost {lost}");
    assert_eq!((m.to_uci(CastlingMode::Standard).to_string(), score), ("g1f3".to_string(), 0.0));
}

#[test]
fn stalemate_is_not_a_win() {
    // Qc7 stalemates (the net may like it); Qc8# is the only mate
    let (m, score) = searcher(0).search(&fen("k7/8/1K6/8/8/8/8/2Q5 w - - 0 1"), &[], 3, None, 0.0);
    assert_eq!((m.to_uci(CastlingMode::Standard).to_string(), score), ("c1c8".to_string(), MATE - 1.0));
}

/// Top level vs a uniformly random mover, 10 games alternating colours: must win all.
#[test]
#[ignore]
fn top_level_beats_random() {
    let results: Vec<(usize, bool, String)> = (0..10).into_par_iter().map(|g| {
        let mut s = searcher(g as u64);
        let mut rng = StdRng::seed_from_u64(100 + g as u64);
        let agent = if g % 2 == 0 { Color::White } else { Color::Black };
        let mut pos = Chess::default();
        let mut hist: Vec<u64> = Vec::new();
        let mut reps = std::collections::HashMap::new();
        while hist.len() < 400 && !pos.is_game_over() && pos.halfmoves() < 100 {
            let h = hash(&pos);
            *reps.entry(h).or_insert(0) += 1;
            if reps[&h] >= 3 { break }
            let moves = pos.legal_moves();
            let m = if pos.turn() == agent { s.go(&pos, &hist, LEVELS.len(), None, None) } else { moves[rng.random_range(0..moves.len())] };
            assert!(pos.is_legal(m));
            hist.push(h);
            pos.play_unchecked(m);
        }
        let won = pos.is_checkmate() && pos.turn() != agent;
        (g, won, format!("{} plies, final {}", hist.len(), Fen::from_position(&pos, shakmaty::EnPassantMode::Legal)))
    }).collect();
    for r in &results { println!("game {} agent {} won {}: {}", r.0, if r.0 % 2 == 0 { "white" } else { "black" }, r.1, r.2) }
    assert_eq!(results.iter().filter(|r| r.1).count(), 10);
}
