//! Input encoding: 772 binary features, always from the side to move's view.
//! index = (base + role - 1) * 64 + square, base 0 for the side to move and 6 for the opponent,
//! square ranks flipped (sq ^ 56) when black is to move; 768..771 = castling rights
//! (us kingside, us queenside, them kingside, them queenside). Must match agent.py `features`.
use shakmaty::{Board, Castles, Chess, Color, Position, Role, CastlingSide};

pub const N_FEATURES: usize = 12 * 64 + 4;

pub fn features(pos: &Chess) -> Vec<usize> {
    features_from_board(pos.board(), pos.turn(), pos.castles())
}

/// Same encoding from raw parts, so boards shakmaty rejects as `Chess` (e.g. side not to move in check) still evaluate.
pub fn features_from_board(board: &Board, us: Color, castles: &Castles) -> Vec<usize> {
    let flip = if us == Color::Black { 56 } else { 0 };
    let mut idx = Vec::with_capacity(36);
    for (base, color) in [(0, us), (6, !us)] {
        for role in Role::ALL {
            for sq in board.by_piece(role.of(color)) {
                idx.push((base + role as usize - 1) * 64 + (u32::from(sq) as usize ^ flip));
            }
        }
    }
    for (i, (color, side)) in [(us, CastlingSide::KingSide), (us, CastlingSide::QueenSide),
                               (!us, CastlingSide::KingSide), (!us, CastlingSide::QueenSide)].into_iter().enumerate() {
        if castles.has(color, side) {
            idx.push(768 + i);
        }
    }
    idx
}
