//! Snapshot bytes belong to the caller; this example requires no filesystem.
#[path = "support/nim.rs"]
mod nim;
use anemone::{Limits, Search, recovery::RecoveryProfile};
use atomheart::nim::{Nim, Player};

fn main() {
    let mut live = nim::search(12, Player::Black);
    nim::step(&mut live);
    let bytes = live.snapshot("nim-white-score-v1").unwrap();
    let mut restored = Search::restore(
        Nim,
        &bytes,
        RecoveryProfile {
            id: "nim-white-score-v1",
            terminal_score: nim::terminal,
            objective: nim::objective(),
        },
        Limits::default(),
    )
    .unwrap();
    assert!(restored.node(live.root()).is_err());
    let restored_nodes = restored.node_count();
    let mut steps = 0;
    while !live
        .node(live.root())
        .unwrap()
        .effective_value()
        .unwrap()
        .is_exact()
    {
        nim::step(&mut live);
        nim::step(&mut restored);
        steps += 1;
        assert_eq!(
            live.snapshot("nim-white-score-v1").unwrap(),
            restored.snapshot("nim-white-score-v1").unwrap()
        );
    }
    let rec = restored.recommendation().unwrap().unwrap();
    println!(
        "Restored {restored_nodes} nodes from {} bytes; {steps} subsequent expansions match uninterrupted search ({} nodes).",
        bytes.len(),
        restored.node_count()
    );
    println!(
        "Fresh handles; Black takes {}, {:?}, score {} in White's perspective.",
        rec.action,
        rec.value.certainty,
        rec.value.score.get()
    );
}
