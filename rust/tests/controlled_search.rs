#[path = "../examples/support/controlled_search.rs"]
mod controlled;
#[path = "../examples/support/nim.rs"]
mod nim;
#[path = "../examples/support/controlled_references.rs"]
mod references;
#[path = "../examples/support/mod.rs"]
mod table;
use serde_json::Value;

#[path = "support/trace.rs"]
mod trace;
use trace::assert_close;

#[test]
fn shared_controlled_morpion_and_cold_continuation() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../specs/fixtures/controlled-morpion-v1.json"
    ))
    .unwrap();
    assert_close(
        &fixture["parallel"]["expected"],
        &controlled::parallel(&fixture["parallel"]),
        "parallel",
    );
    assert_close(
        &fixture["references"],
        &references::summary(
            &serde_json::json!({"integer":references::integer(),"nim":references::nim()}),
        ),
        "references",
    );
    for case in fixture["cases"].as_array().unwrap() {
        let live = controlled::run(case, false);
        assert_close(
            &case["expected"],
            &controlled::summary(&live),
            case["name"].as_str().unwrap(),
        );
        assert_close(&live, &controlled::run(case, true), "restored");
    }
}

#[test]
fn rooted_action_profile_in_both_variants() {
    use atomheart::morpion::{State, Symmetry, Variant};
    for variant in [Variant::Touching5T, Variant::Disjoint5D] {
        let mut state = State::initial(variant);
        for _ in 0..6 {
            state = state.play_reference(state.reference_actions()[0]).unwrap();
        }
        let canonical = state.canonicalize().state;
        for symmetry in Symmetry::ALL {
            let transformed = state.transformed(symmetry);
            assert_eq!(transformed.legal_actions(), transformed.reference_actions());
            assert_eq!(
                transformed.canonicalize().state.identity(),
                canonical.identity()
            );
            let actions = canonical.representatives();
            assert!(actions.windows(2).all(|a| a[0] < a[1]));
        }
    }
}
