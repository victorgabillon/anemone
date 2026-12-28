//! Full controlled evaluator-lifecycle transcript, using the R8 adapters.
#[path = "support/controlled_search.rs"]
mod controlled;
#[path = "support/dynamic_evaluation.rs"]
mod dynamic;
#[path = "support/mod.rs"]
mod table;
fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        format!(
            "{}/../specs/fixtures/dynamic-evaluation-v1.json",
            env!("CARGO_MANIFEST_DIR")
        )
    });
    let fixture: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let summary = std::env::args().nth(2).as_deref() == Some("--summary");
    let cases: Vec<_> = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let result = controlled::run(c, false);
            if summary {
                controlled::summary(&result)
            } else {
                result
            }
        })
        .collect();
    // Keep the existing table adapter available to the shared R8 helper.
    let _parallel = controlled::parallel as fn(&serde_json::Value) -> serde_json::Value;
    println!(
        "{}",
        serde_json::json!({"profile":"dynamic-evaluation-v1","cases":cases,"diamond":dynamic::diamond()})
    );
}
