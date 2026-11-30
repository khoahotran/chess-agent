// Rust features + forward pass must match the Python reference (fixture written from agent.py).
use engine::{features::features, nn::Net};
use shakmaty::{fen::Fen, CastlingMode, Chess};

#[test]
fn matches_python() {
    let net = Net::load(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/parity_weights.bin")).unwrap();
    let text = include_str!("parity.tsv");
    for line in text.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        let pos: Chess = cols[0].parse::<Fen>().unwrap().into_position(CastlingMode::Standard).unwrap();
        let mut f = features(&pos);
        f.sort();
        let want: Vec<usize> = cols[2].split(' ').map(|s| s.parse().unwrap()).collect();
        assert_eq!(f, want, "features differ: {}", cols[0]);
        let v: f32 = cols[1].parse().unwrap();
        assert!((net.eval(&f) - v).abs() < 1e-4, "eval differs: {}", cols[0]);
    }
}
