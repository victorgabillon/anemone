//! Emit a bounded controlled Morpion transcript; no Python runtime dependency.
#[path = "support/controlled_search.rs"]
mod controlled;
#[path = "support/nim.rs"]
mod nim;
#[path = "support/controlled_references.rs"]
mod references;
#[path = "support/mod.rs"]
mod table;
fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        format!(
            "{}/../specs/fixtures/controlled-morpion-v1.json",
            env!("CARGO_MANIFEST_DIR")
        )
    });
    let fixture: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let results: Vec<_> = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| controlled::run(case, false))
        .collect();
    let reference_results =
        serde_json::json!({"integer":references::integer(),"nim":references::nim()});
    let output = if std::env::args().nth(2).as_deref() == Some("--summary") {
        results.iter().map(controlled::summary).collect()
    } else {
        results
    };
    let reference_output = if std::env::args().nth(2).as_deref() == Some("--summary") {
        references::summary(&reference_results)
    } else {
        reference_results
    };
    println!(
        "{}",
        serde_json::json!({"profile":"morpion-universal-v1","cases":output,"parallel":controlled::parallel(&fixture["parallel"]),"references":reference_output})
    );
}
