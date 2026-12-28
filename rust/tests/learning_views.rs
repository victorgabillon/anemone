#[path = "../examples/support/mod.rs"]
mod support;
use anemone::{Admission, Budget, ReevaluationScope, Selection};
use std::cell::Cell;

#[test]
fn borrowed_inputs_and_local_observations_preserve_parallel_edges() {
    let mut s = support::search(&support::fixture("parallel"));
    let input = s.pending_inputs().next().unwrap();
    assert!(std::ptr::eq(
        input.state,
        s.node(input.ticket.node()).unwrap().state()
    ));
    assert_eq!(input.depth, 0);
    support::exact(&mut s);
    s.advance(
        Selection::Uniform,
        Budget {
            max_edges: 100,
            admission: Admission::Complete,
        },
    )
    .unwrap();
    assert_eq!(s.pending_inputs().len(), 1); // parallel actions share one state
    // Feature windows may be bounded independently of the atomic output vector.
    let batch = s.pending_evaluation_ref().unwrap();
    let mut scores = Vec::with_capacity(batch.tickets.len());
    for chunk in batch.tickets.chunks(1) {
        scores.extend(
            chunk
                .iter()
                .map(|t| s.node(t.node()).unwrap().state().estimate),
        );
    }
    let response = batch.response(scores).unwrap();
    s.apply(response).unwrap();
    let root = s.root();
    let children: Vec<_> = s.child_edges(root).unwrap().collect();
    assert_eq!(children.len(), 2);
    assert_eq!(children[0].child, children[1].child);
    assert_ne!(children[0].action, children[1].action);
    let x = children[0].child;
    assert_eq!(
        s.parent_edges(x)
            .unwrap()
            .map(|e| e.parent)
            .collect::<Vec<_>>(),
        [root, root]
    );
    let other = support::search(&support::fixture("parallel"));
    assert!(s.parent_edges(other.root()).is_err());
    assert!(s.child_edges(other.root()).is_err());
    // Selected learning observations use O(k) checked lookup and borrow real nodes.
    let selected = [root, x];
    let observed: Vec<_> = selected.iter().map(|h| s.node(*h).unwrap()).collect();
    assert_eq!(observed[1].incoming_count(), 2);
    assert_eq!(observed[1].evaluator_generation(), Some(0));
    s.set_evaluator_for_future().unwrap();
    s.request_reevaluation(ReevaluationScope::Nodes(&[x]), 1)
        .unwrap()
        .unwrap();
    s.evaluate_pending(|_, _| -1.0).unwrap();
    assert_eq!(s.node(x).unwrap().prediction_revision(), 2);
    assert_eq!(
        s.node(root).unwrap().effective_value().unwrap().score.get(),
        -1.0
    );
}

#[test]
fn response_consumes_at_most_the_required_scores_plus_one() {
    let mut s = support::search(&support::fixture("parallel"));
    let count = Cell::new(0);
    let infinite = std::iter::repeat(0.0).inspect(|_| count.set(count.get() + 1));
    assert!(
        s.pending_evaluation_ref()
            .unwrap()
            .response(infinite)
            .is_err()
    );
    assert_eq!(count.get(), 2);
    assert!(s.node(s.root()).unwrap().direct_value().is_none());
    support::exact(&mut s);
    assert!(s.pending_evaluation_ref().is_none());
    assert_eq!(s.pending_inputs().len(), 0);
}
