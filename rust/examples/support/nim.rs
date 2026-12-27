#![allow(dead_code)]
use anemone::{Admission, Budget, Objective, ProvenOutcome, Search, Selection, Side};
use atomheart::nim::{Nim, Player, State, Winner};

pub fn side(player: &Player) -> Side {
    match player {
        Player::White => Side::Max,
        Player::Black => Side::Min,
    }
}
pub fn outcome(winner: &Winner) -> ProvenOutcome {
    ProvenOutcome::Win(side(&winner.0))
}
pub fn terminal(_: &State, winner: &Winner) -> f64 {
    if winner.0 == Player::White { 1.0 } else { -1.0 }
}
pub fn objective() -> Objective<Player, Winner> {
    Objective::Minimax {
        turn: side,
        outcome,
    }
}
pub fn search(stones: u64, turn: Player) -> Search<Nim> {
    let mut search =
        Search::with_objective(Nim, State::new(stones, turn), terminal, objective()).unwrap();
    evaluate(&mut search);
    search
}
pub fn evaluate(search: &mut Search<Nim>) {
    search.evaluate_pending(|_, _| 0.0).unwrap();
}
pub fn step(search: &mut Search<Nim>) {
    search
        .advance(
            Selection::Uniform,
            Budget {
                max_edges: usize::MAX,
                admission: Admission::Complete,
            },
        )
        .unwrap();
    evaluate(search);
}
pub fn solve(search: &mut Search<Nim>) {
    while !search
        .node(search.root())
        .unwrap()
        .effective_value()
        .unwrap()
        .is_exact()
    {
        step(search);
    }
}
