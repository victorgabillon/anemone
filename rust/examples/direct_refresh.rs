//! Refresh a direct estimate while retaining a proved tree, without Python.
use anemone::{Admission, Budget, EstimatePolicy, ReevaluationScope, Search, Selection};
use atomheart::integer_reduction::{IntegerReduction, State};

fn main() {
    let mut search = Search::new(IntegerReduction, State::new(2).unwrap(), |_, _| 1.0).unwrap();
    search.evaluate_pending(|_, _| 9.0).unwrap();
    search
        .advance(
            Selection::Uniform,
            Budget {
                max_edges: 2,
                admission: Admission::Complete,
            },
        )
        .unwrap();
    let root = search.root();
    assert!(
        search
            .request_reevaluation(ReevaluationScope::Nodes(&[root]), 1)
            .unwrap()
            .is_none()
    );
    search.set_evaluator_for_future().unwrap();
    let batch = search
        .request_reevaluation_with_policy(
            ReevaluationScope::Nodes(&[root]),
            1,
            EstimatePolicy::RefreshEstimatedDirect,
        )
        .unwrap()
        .unwrap();
    search.apply(batch.response([-3.0]).unwrap()).unwrap();
    let node = search.node(root).unwrap();
    println!(
        "direct={:?}, tree={:?}, effective={:?}; prediction revision={}, generation={:?}",
        node.direct_value(),
        node.tree_value(),
        node.effective_value(),
        node.prediction_revision(),
        node.evaluator_generation()
    );
}
