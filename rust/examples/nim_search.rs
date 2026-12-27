//! `cargo +1.99.0 run --manifest-path rust/Cargo.toml --example nim_search`
#[path = "support/nim.rs"]
mod nim;
use atomheart::nim::Player;

fn main() {
    println!("Nim: scores stay in White's perspective; either player may start.");
    for turn in [Player::White, Player::Black] {
        for stones in [4, 5, 7] {
            let mut search = nim::search(stones, turn);
            nim::solve(&mut search);
            let rec = search.recommendation().unwrap().unwrap();
            println!(
                "{turn:?}, {stones} stones: take {}, score {}, {:?}; {:?}",
                rec.action,
                rec.value.score.get(),
                rec.value.certainty,
                search
                    .node(search.root())
                    .unwrap()
                    .proven_outcome()
                    .unwrap()
            );
        }
    }
}
