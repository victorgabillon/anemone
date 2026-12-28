//! Four learning/search interactions, then save/restore and two matched interactions.
#[path = "support/learning.rs"]
mod learning;
#[path = "support/morpion.rs"]
mod morpion;
use atomheart::morpion::Variant;
use std::{error::Error, fs::OpenOptions, io::Write, path::PathBuf};

fn describe(round: &learning::Round) {
    println!(
        "  generation {}: selected node {} at depth {}; predicted {} new, trained {} observations, reevaluated {} ({} priorities changed)",
        round.generation,
        round.selected,
        round.depth,
        round.predicted_new,
        round.samples,
        round.reevaluated,
        round.changed_priorities
    );
    println!(
        "    sample MSE {:.4} -> {:.4}; root {:.4} -> {:.4}; attained {} moves; graph {}/{}",
        round.loss_before,
        round.loss_after,
        round.root_before,
        round.root_after,
        round.record.len(),
        round.nodes,
        round.edges
    );
}
fn main() -> Result<(), Box<dyn Error>> {
    let output = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::temp_dir().join(format!("anemone-learning-{}", std::process::id()))
        });
    std::fs::create_dir_all(&output)?;
    println!(
        "Learning from actual remaining rollout returns, not optimal-value labels. No performance-improvement claim."
    );
    for (name, variant) in [("5T", Variant::Touching5T), ("5D", Variant::Disjoint5D)] {
        println!("{name}: complete openings, one natural continuation, alternating Linoo");
        let mut live = learning::fresh(variant);
        let mut model = learning::LinearModel::default();
        let mut best = Vec::new();
        for _ in 0..4 {
            let round = learning::round(&mut live, &mut model, variant);
            describe(&round);
            if round.record.len() > best.len() {
                best = round.record;
            }
        }
        let bytes = learning::save(&live, model);
        let path = output.join(format!("learning-{name}.snapshot"));
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?
            .write_all(&bytes)?;
        let old = live.root();
        let (mut resumed, mut resumed_model) = learning::restore(&std::fs::read(&path)?)?;
        assert!(resumed.node(old).is_err());
        for _ in 0..2 {
            let a = learning::round(&mut live, &mut model, variant);
            let b = learning::round(&mut resumed, &mut resumed_model, variant);
            assert_eq!(a, b);
            assert_eq!(
                learning::save(&live, model),
                learning::save(&resumed, resumed_model)
            );
            describe(&a);
            if a.record.len() > best.len() {
                best = a.record;
            }
        }
        let (before, after) = learning::selection_control(variant);
        println!(
            "  Controlled reevaluation changed next selected parent: {before} -> {after} (same stream/rank)."
        );
        println!(
            "  Restored {} bytes from {}; two further learning/search interactions match exactly.",
            bytes.len(),
            path.display()
        );
        let record_path = output.join(format!("record-{name}.json"));
        let record = serde_json::json!({
            "variant": name,
            "achieved_moves": best.len(),
            "physical_actions": best.iter().map(|a| a.tuple()).collect::<Vec<_>>()
        });
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&record_path)?
            .write_all(serde_json::to_string_pretty(&record)?.as_bytes())?;
        println!(
            "  Independently replayed record: {} achieved moves in {}",
            best.len(),
            record_path.display()
        );
    }
    Ok(())
}
