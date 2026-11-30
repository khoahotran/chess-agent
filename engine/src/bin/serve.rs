//! Web server for the browser board: `serve [port] [weights]` (default 8000, models/weights.bin), serves web/.
//! POST / {"moves": ["e2e4", ...], "level": 1-6} -> {"agent": "e7e5"|null, "fen": "...", "status": "..."},
//! status = "" (game on) | checkmate | stalemate | insufficient | repetition | fifty.
//! Stateless: the full move list is replayed each time, so repetition and 50-move draws are detected.
use engine::{nn::Net, search::{hash, Searcher, LEVELS}};
use shakmaty::{fen::Fen, uci::UciMove, CastlingMode, Chess, EnPassantMode, Outcome, Position};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

// embedded, so the binary runs from any directory
const FILES: [(&str, &str, &str); 8] = [
    ("/", "text/html; charset=utf-8", include_str!("../../../web/index.html")),
    ("/app.js", "text/javascript; charset=utf-8", include_str!("../../../web/app.js")),
    ("/style.css", "text/css; charset=utf-8", include_str!("../../../web/style.css")),
    ("/vendor/chessground.min.js", "text/javascript; charset=utf-8", include_str!("../../../web/vendor/chessground.min.js")),
    ("/vendor/chess.js", "text/javascript; charset=utf-8", include_str!("../../../web/vendor/chess.js")),
    ("/vendor/chessground.base.css", "text/css; charset=utf-8", include_str!("../../../web/vendor/chessground.base.css")),
    ("/vendor/chessground.brown.css", "text/css; charset=utf-8", include_str!("../../../web/vendor/chessground.brown.css")),
    ("/vendor/chessground.cburnett.css", "text/css; charset=utf-8", include_str!("../../../web/vendor/chessground.cburnett.css")),
];


fn main() {
    let port = std::env::args().nth(1).unwrap_or("8000".into());
    let net = match std::env::args().nth(2) {
        Some(p) => Net::load(&p).unwrap_or_else(|e| panic!("cannot load {p}: {e}")),
        None => ["models/weights.bin", "../models/weights.bin"].iter().find_map(|p| Net::load(p).ok())
            .expect("models/weights.bin not found (run from chess-agent/ or engine/)"),
    };
    // thread per connection: static files never wait behind a 2 s engine move
    let searcher: &'static Mutex<Searcher> = Box::leak(Box::new(Mutex::new(Searcher::new(net, 0))));
    let listener = TcpListener::bind(format!("127.0.0.1:{port}")).expect("cannot bind port");
    println!("open http://localhost:{port}");
    // TODO: unbounded threads, fine on 127.0.0.1 with one page as the client; add a pool before exposing it
    for stream in listener.incoming().flatten() {
        std::thread::spawn(move || serve(stream, searcher));
    }
}

fn serve(stream: TcpStream, searcher: &Mutex<Searcher>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut reader = BufReader::new((&stream).take(80 * 1024)); // headers + the 64 KB body cap
    let mut first = String::new();
    let mut len = 0usize;
    if reader.read_line(&mut first).is_err() { return }
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).is_err() || h.trim().is_empty() { break }
        if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") { len = v.trim().parse().unwrap_or(0) }
    }
    let path = first.split_whitespace().nth(1).unwrap_or("/").split('?').next().unwrap_or("/");
    let (code, ctype, body) = if first.starts_with("POST") {
        let mut buf = vec![0; len.min(64 * 1024)];
        let req = (len <= 64 * 1024 && reader.read_exact(&mut buf).is_ok()).then(|| String::from_utf8_lossy(&buf).into_owned());
        match req.and_then(|b| handle(&b, &mut lock(searcher))) {
            Some(json) => ("200 OK", "application/json", json),
            None => ("400 Bad Request", "application/json", r#"{"error": "illegal move"}"#.to_string()),
        }
    } else {
        match FILES.iter().find(|f| f.0 == path || (f.0 == "/" && path == "/index.html")) {
            Some(&(_, ctype, body)) => ("200 OK", ctype, body.to_string()),
            None => ("404 Not Found", "text/plain", "not found".to_string()),
        }
    };
    let mut out = &stream;
    let _ = write!(out, "HTTP/1.1 {code}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
}

// a panic in one request must not take the searcher down for the rest
fn lock(m: &Mutex<Searcher>) -> MutexGuard<'_, Searcher> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Replay the "moves" list, rejecting any illegal move: (position, hashes of the positions before it).
fn replay(body: &str) -> Option<(Chess, Vec<u64>)> {
    // TODO: hand-parsed JSON (only this page talks to us, two flat fields per call); switch to serde_json if the API grows
    let list = body.split("\"moves\"").nth(1)?.split('[').nth(1)?.split(']').next()?;
    let mut pos = Chess::default();
    let mut history = Vec::new();
    for mv in list.split(',').map(|m| m.trim().trim_matches('"')).filter(|m| !m.is_empty()) {
        let m = mv.parse::<UciMove>().ok()?.to_move(&pos).ok()?;
        history.push(hash(&pos));
        pos.play_unchecked(m);
    }
    Some((pos, history))
}

/// Replay the moves, then answer with the engine's move.
fn handle(body: &str, searcher: &mut Searcher) -> Option<String> {
    let level: usize = body.split("\"level\"").nth(1)?.trim_start_matches([':', ' ']).split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()?;
    if !(1..=LEVELS.len()).contains(&level) { return None }
    let (mut pos, mut history) = replay(body)?;
    let mut agent = "null".to_string();
    if status(&pos, &history).is_empty() {
        let m = searcher.go(&pos, &history, level, None, None);
        agent = format!("\"{}\"", m.to_uci(CastlingMode::Standard));
        history.push(hash(&pos));
        pos.play_unchecked(m);
    }
    let fen = Fen::from_position(&pos, EnPassantMode::Legal);
    Some(format!(r#"{{"agent": {agent}, "fen": "{fen}", "status": "{}"}}"#, status(&pos, &history)))
}

fn status(pos: &Chess, history: &[u64]) -> &'static str {
    let h = hash(pos);
    match pos.outcome() {
        Outcome::Known(shakmaty::KnownOutcome::Decisive { .. }) => "checkmate", // the side to move lost
        Outcome::Known(_) if pos.is_stalemate() => "stalemate",
        Outcome::Known(_) => "insufficient",
        _ if history.iter().filter(|&&x| x == h).count() >= 2 => "repetition",
        _ if pos.halfmoves() >= 100 => "fifty",
        _ => "",
    }
}
