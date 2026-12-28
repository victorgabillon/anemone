#[path = "support/trace.rs"]
mod trace;
use trace::assert_close;
#[path = "../examples/support/controlled_search.rs"]
mod controlled;
#[path = "../examples/support/dynamic_evaluation.rs"]
mod dynamic;
#[path = "../examples/support/mod.rs"]
mod table;
#[test]
fn lifecycle_and_settled_continuation() {
    let f: serde_json::Value = serde_json::from_str(include_str!(
        "../../specs/fixtures/dynamic-evaluation-v1.json"
    ))
    .unwrap();
    assert_close(&f["diamond"], &dynamic::diamond(), "diamond");
    for c in f["cases"].as_array().unwrap() {
        let live = controlled::run(c, false);
        assert_close(&c["expected"], &controlled::summary(&live), "summary");
        assert_eq!(live, controlled::run(c, true));
    }
    let _parallel = controlled::parallel as fn(&serde_json::Value) -> serde_json::Value;
}
