use super::*;
use atomheart::integer_reduction::{IntegerReduction, State};

fn search() -> Search<IntegerReduction> {
    let mut s = Search::new(IntegerReduction, State::new(12).unwrap(), |_, _| 1.0).unwrap();
    s.evaluate_pending(|s, _| s.value() as f64).unwrap();
    for _ in 0..2 {
        s.advance(
            Selection::Uniform,
            Budget {
                max_edges: 100,
                admission: Admission::Complete,
            },
        )
        .unwrap();
        s.evaluate_pending(|s, _| s.value() as f64).unwrap();
    }
    s.configure_linoo(
        DepthPolicy::AlternatingByStep,
        randomness::RandomStreams::seeded([1; 32]),
    )
    .unwrap();
    s
}

#[test]
fn bounded_work_future_activation_and_unchanged_patch() {
    let mut s = search();
    let h = s.find(1, 11).unwrap();
    let old = s.node(h).unwrap().direct_value().unwrap();
    let updates = s.frontier_updates();
    RECOMPUTATIONS.with(|c| c.set(0));
    // Capacity for request identities is irrelevant when no request is pending.
    let next = s.next_batch;
    s.next_batch = u64::MAX;
    s.set_evaluator_for_future().unwrap();
    s.next_batch = next;
    assert_eq!(RECOMPUTATIONS.with(|c| c.get()), 0);
    assert_eq!(s.frontier_updates(), updates);
    assert_eq!(s.node(h).unwrap().evaluator_generation(), Some(0));
    let batch = s
        .request_reevaluation(ReevaluationScope::Nodes(&[h, h]), 1)
        .unwrap()
        .unwrap();
    assert_eq!(batch.tickets.len(), 1);
    assert_eq!(RECOMPUTATIONS.with(|c| c.get()), 0);
    s.apply(batch.response([old.score.get()]).unwrap()).unwrap();
    assert_eq!(RECOMPUTATIONS.with(|c| c.get()), 2); // selected node plus its root
    assert_eq!(s.frontier_updates(), updates);
    assert_eq!(s.node(h).unwrap().evaluator_generation(), Some(1));
}

#[test]
fn stale_revision_and_exhaustion_refuse_without_mutation() {
    let mut s = search();
    let h = s.find(1, 11).unwrap();
    let batch = s
        .request_reevaluation(ReevaluationScope::Nodes(&[h]), 1)
        .unwrap()
        .unwrap();
    let before = s.node(h).unwrap().direct_value();
    // Only a private fault can mutate a revision during an exclusive public batch.
    s.nodes[h.id.0 as usize].prediction_revision += 1;
    assert_eq!(
        s.apply(batch.response([123.0]).unwrap()),
        Err(SearchError::InvalidPrediction)
    );
    assert_eq!(s.node(h).unwrap().direct_value(), before);
    s.pending = None;
    s.nodes[h.id.0 as usize].prediction_revision = u64::MAX;
    assert_eq!(
        s.request_reevaluation(ReevaluationScope::Nodes(&[h]), 1),
        Err(SearchError::Capacity)
    );
    assert!(s.pending.is_none());
}

#[test]
fn direct_policy_protects_incomplete_tree_proof_even_if_effective_is_estimated() {
    let mut s = search();
    let h = s.find(1, 11).unwrap();
    let n = &mut s.nodes[h.id.0 as usize];
    // Discriminating consumer slot combination, including a proof hidden by an
    // estimate. Current native minimax promotes winning proofs immediately.
    n.outgoing.clear();
    n.tree = Some(Value {
        score: Score::new(1.0).unwrap(),
        certainty: Certainty::Forced,
    });
    n.effective = Some(Value {
        score: Score::new(9.0).unwrap(),
        certainty: Certainty::Estimate,
    });
    assert!(!EstimatePolicy::RefreshEstimatedDirect.permits(n));
    assert!(EstimatePolicy::ProtectExactEffective.permits(n));
    n.outgoing.resize(n.actions.len(), EdgeId(0));
    assert!(EstimatePolicy::RefreshEstimatedDirect.permits(n));
    n.direct = n.tree;
    assert!(!EstimatePolicy::RefreshEstimatedDirect.permits(n));
}
