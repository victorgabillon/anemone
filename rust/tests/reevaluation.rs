#[path = "../examples/support/mod.rs"]
mod support;
use anemone::{
    Admission, Budget, DepthPolicy, EstimatePolicy, ReevaluationScope as Scope, Search,
    SearchError, Selection, randomness::RandomStreams,
};
use serde_json::{Value as J, json};
use std::collections::BTreeMap;
use valanga::{Certainty, Score, Value};

fn fixture() -> J {
    json!({"nodes":[
        {"id":"root","estimate":0,"children":[["A","a"],["B","b"]]},
        {"id":"a","estimate":3,"children":[["X","x"],["X2","x"],["U","u"]]},
        {"id":"b","estimate":2,"children":[["X","x"]]},
        {"id":"x","estimate":5,"children":[["T","t"]]},
        {"id":"u","estimate":1,"children":[["T","t"]]},
        {"id":"t","terminal":7}
    ]})
}
fn open(s: &mut Search<support::TableGame>, depth: u32, name: &str) {
    s.advance(
        Selection::Node(s.find(depth, name.into()).unwrap()),
        Budget {
            max_edges: 100,
            admission: Admission::Complete,
        },
    )
    .unwrap();
    support::exact(s);
}
fn graph() -> Search<support::TableGame> {
    let mut s = support::search(&fixture());
    support::exact(&mut s);
    for (depth, name) in [(0, "root"), (1, "a"), (1, "b")] {
        open(&mut s, depth, name);
    }
    s.configure_linoo(
        DepthPolicy::AlternatingByStep,
        RandomStreams::seeded([2; 32]),
    )
    .unwrap();
    s
}
fn snapshot(s: &Search<support::TableGame>) -> J {
    json!(
        s.nodes()
            .map(|(h, n)| json!([
                h.index(),
                n.direct_value().map(|v| v.score.get()),
                n.tree_value().map(|v| v.score.get()),
                n.effective_value().map(|v| v.score.get()),
                n.prediction_revision(),
                n.evaluator_generation(),
                n.pv_revision(),
                n.opening_complete(),
                n.incoming_count()
            ]))
            .collect::<Vec<_>>()
    )
}

// Independent, full bottom-up max oracle. It uses public topology/direct inputs,
// never cached child tree/effective values or the production propagation routine.
fn oracle(s: &Search<support::TableGame>) {
    let mut nodes: Vec<_> = s.nodes().collect();
    nodes.sort_by_key(|(_, n)| std::cmp::Reverse(n.depth()));
    let mut values = BTreeMap::<_, Value>::new();
    for (h, n) in nodes {
        let children: Vec<_> = s
            .edges()
            .filter(|e| e.parent == h)
            .map(|e| values[&e.child])
            .collect();
        let tree = children
            .iter()
            .max_by(|a, b| {
                a.score
                    .get()
                    .total_cmp(&b.score.get())
                    .then(a.is_exact().cmp(&b.is_exact()))
            })
            .map(|best| Value {
                score: best.score,
                certainty: if n.opening_complete() && children.iter().all(|v| v.is_exact()) {
                    Certainty::Forced
                } else {
                    Certainty::Estimate
                },
            });
        let direct = n.direct_value().unwrap();
        let effective = match tree {
            Some(t) if n.opening_complete() || t.score.get() >= direct.score.get() => t,
            _ => direct,
        };
        assert_eq!(n.tree_value(), tree);
        assert_eq!(n.effective_value(), Some(effective));
        values.insert(h, effective);
    }
}
#[test]
fn shared_increases_decreases_and_equal_score_certainty_match_full_oracle() {
    let mut s = graph();
    let x = s.find(2, "x".into()).unwrap();
    assert_eq!(s.node(x).unwrap().incoming_count(), 3);
    for score in [0.0, 10.0, -5.0, 7.0] {
        let before = snapshot(&s);
        s.set_evaluator_for_future().unwrap();
        assert_eq!(snapshot(&s), before);
        let batch = s
            .request_reevaluation(Scope::Nodes(&[x, x]), 2)
            .unwrap()
            .unwrap();
        assert_eq!(batch.tickets.len(), 1);
        s.apply(batch.response([score]).unwrap()).unwrap();
        oracle(&s);
        assert_eq!(
            s.node(s.find(1, "b".into()).unwrap())
                .unwrap()
                .effective_value()
                .unwrap()
                .score,
            Score::new(score).unwrap()
        );
    }
    open(&mut s, 2, "x"); // score stays 7; certainty and both parents' PVs change
    oracle(&s);
    assert_eq!(
        s.node(x).unwrap().effective_value().unwrap().certainty,
        Certainty::Forced
    );
    let before = snapshot(&s);
    assert!(
        s.request_reevaluation(Scope::Nodes(&[x]), 1)
            .unwrap()
            .is_none()
    );
    assert_eq!(snapshot(&s), before);
    open(&mut s, 2, "u");
    oracle(&s);
    assert_eq!(
        s.node(s.root())
            .unwrap()
            .effective_value()
            .unwrap()
            .certainty,
        Certainty::Forced
    );
}
#[test]
fn scope_order_deduplication_bounds_and_provenance() {
    for (scope, names) in [
        (Scope::RootChildren, vec!["a", "b"]),
        (Scope::PrincipalVariation, vec!["a", "x"]),
        (Scope::Frontier, vec!["x", "u"]),
        (Scope::Leaves, vec!["x", "u"]),
        (Scope::All, vec!["root", "a", "b"]),
    ] {
        let mut s = graph();
        s.set_evaluator_for_future().unwrap();
        let batch = s.request_reevaluation(scope, names.len()).unwrap().unwrap();
        assert_eq!(
            batch
                .tickets
                .iter()
                .map(|t| s.node(t.node()).unwrap().state().name.as_str())
                .collect::<Vec<_>>(),
            names
        );
        for t in &batch.tickets {
            assert_eq!(t.generation(), 1);
            assert_eq!(t.revision(), 1);
        }
        let before = snapshot(&s);
        assert_eq!(
            s.request_reevaluation(Scope::All, 1),
            Err(SearchError::AwaitingEvaluation)
        );
        assert_eq!(snapshot(&s), before);
        s.apply(batch.response(vec![-2.0; names.len()]).unwrap())
            .unwrap();
        oracle(&s);
    }
    let mut s = graph();
    let other = graph();
    assert_eq!(
        s.request_reevaluation(Scope::Nodes(&[s.root(), other.root()]), 1),
        Err(SearchError::ForeignNode)
    );
    assert!(s.request_reevaluation(Scope::All, 0).unwrap().is_none());
}
#[test]
fn selected_responses_are_atomic_retryable_and_obsolete_work_is_reissued() {
    let mut s = graph();
    s.set_evaluator_for_future().unwrap();
    let old = s
        .request_reevaluation(Scope::RootChildren, 2)
        .unwrap()
        .unwrap();
    s.set_evaluator_for_future().unwrap();
    let batch = s.pending_evaluation().unwrap();
    assert_eq!(
        s.apply(old.response([1.0, 2.0]).unwrap()),
        Err(SearchError::InvalidPrediction)
    );
    let good = batch.response([4.0, 6.0]).unwrap();
    let mut bads = Vec::new();
    let mut bad = good.clone();
    bad.predictions.reverse();
    bads.push(bad);
    let mut bad = good.clone();
    bad.predictions.pop();
    bads.push(bad);
    let mut bad = good.clone();
    bad.predictions[1] = bad.predictions[0].clone();
    bads.push(bad);
    for f in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad = good.clone();
        bad.predictions[1].score = f;
        bads.push(bad);
    }
    let other = support::search(&fixture());
    let mut bad = good.clone();
    bad.predictions[0].ticket = other.pending_evaluation().unwrap().tickets[0];
    bads.push(bad);
    let before = snapshot(&s);
    for bad in bads {
        assert_eq!(s.apply(bad), Err(SearchError::InvalidPrediction));
        assert_eq!(snapshot(&s), before);
        assert_eq!(s.pending_evaluation(), Some(batch.clone()));
    }
    s.apply(good.clone()).unwrap();
    oracle(&s);
    assert_eq!(s.apply(good), Err(SearchError::NoPendingEvaluation));
}

#[test]
fn reevaluation_and_generation_survive_settled_recovery() {
    use anemone::{Limits, Objective, recovery::RecoveryProfile};
    use atomheart::integer_reduction::{IntegerReduction, State};
    let profile = || RecoveryProfile {
        id: "reevaluation-test-v1",
        terminal_score: |_: &State, _: &atomheart::integer_reduction::ReachedOne| 1.0,
        objective: Objective::Maximize,
    };
    let mut live = Search::new(IntegerReduction, State::new(12).unwrap(), |_, _| 1.0).unwrap();
    live.evaluate_pending(|s, _| s.value() as f64).unwrap();
    live.configure_linoo(
        DepthPolicy::AlternatingByStep,
        RandomStreams::seeded([4; 32]),
    )
    .unwrap();
    live.advance(
        Selection::Linoo,
        Budget {
            max_edges: 100,
            admission: Admission::Complete,
        },
    )
    .unwrap();
    live.evaluate_pending(|s, _| s.value() as f64).unwrap();
    live.set_evaluator_for_future().unwrap();
    let batch = live
        .request_reevaluation(Scope::RootChildren, 2)
        .unwrap()
        .unwrap();
    assert!(live.snapshot("reevaluation-test-v1").is_err());
    live.apply(batch.response([0.0, 20.0]).unwrap()).unwrap();
    let old_handle = live.root();
    let mut restored = Search::restore(
        IntegerReduction,
        &live.snapshot("reevaluation-test-v1").unwrap(),
        profile(),
        Limits::default(),
    )
    .unwrap();
    assert!(restored.node(old_handle).is_err());
    for round in 0..3 {
        for s in [&mut live, &mut restored] {
            s.set_evaluator_for_future().unwrap();
            if let Some(batch) = s.request_reevaluation(Scope::Frontier, 2).unwrap() {
                let scores = batch
                    .tickets
                    .iter()
                    .map(|t| s.node(t.node()).unwrap().state().value() as f64 - round as f64)
                    .collect::<Vec<_>>();
                s.apply(batch.response(scores).unwrap()).unwrap();
            }
            s.advance(
                Selection::Linoo,
                Budget {
                    max_edges: 100,
                    admission: Admission::Complete,
                },
            )
            .unwrap();
            s.evaluate_pending(|s, _| s.value() as f64).unwrap();
        }
        assert_eq!(
            live.snapshot("reevaluation-test-v1").unwrap(),
            restored.snapshot("reevaluation-test-v1").unwrap()
        );
    }
}

#[test]
fn explicit_direct_refresh_preserves_complete_tree_proofs_and_shared_parents() {
    let mut s = graph();
    open(&mut s, 2, "x");
    let x = s.find(2, "x".into()).unwrap();
    let proof = s.node(x).unwrap().tree_value();
    let old = snapshot(&s);
    assert!(
        s.request_reevaluation(Scope::Nodes(&[x]), 1)
            .unwrap()
            .is_none()
    );
    assert_eq!(
        s.patch_estimates(0, &[(x, -3.0)]),
        Err(SearchError::ExactValue)
    );
    assert_eq!(old, snapshot(&s));
    let old_revision = s.node(x).unwrap().prediction_revision();
    s.set_evaluator_for_future().unwrap();
    for score in [-3.0, 100.0, 100.0] {
        let batch = s
            .request_reevaluation_with_policy(
                Scope::Nodes(&[x, x]),
                1,
                EstimatePolicy::RefreshEstimatedDirect,
            )
            .unwrap()
            .unwrap();
        assert_eq!(batch.tickets.len(), 1);
        s.apply(batch.response([score]).unwrap()).unwrap();
        assert_eq!(
            s.node(x).unwrap().direct_value().unwrap().score.get(),
            score
        );
        assert_eq!(s.node(x).unwrap().tree_value(), proof);
        assert_eq!(s.node(x).unwrap().effective_value(), proof);
        assert_eq!(s.node(x).unwrap().evaluator_generation(), Some(1));
        for (i, (_, node)) in s.nodes().enumerate() {
            // Every parent's tree/effective value and PV stays proved and unchanged.
            for slot in [2, 3, 6] {
                assert_eq!(snapshot(&s)[i][slot], old[i][slot]);
            }
            if i == x.index() as usize {
                continue;
            }
            assert_eq!(node.prediction_revision(), old[i][4].as_u64().unwrap());
        }
        oracle(&s);
    }
    assert_eq!(s.node(x).unwrap().prediction_revision(), old_revision + 3);
    let terminal = s.find(3, "t".into()).unwrap();
    assert_eq!(
        s.patch_estimates_with_policy(
            1,
            &[(x, 0.0), (terminal, 0.0)],
            EstimatePolicy::RefreshEstimatedDirect
        ),
        Err(SearchError::ExactValue)
    );
    assert_eq!(
        s.node(x).unwrap().direct_value().unwrap().score.get(),
        100.0
    );
}

#[test]
fn direct_refresh_and_provenance_survive_cold_restore() {
    use anemone::{Limits, Objective, recovery::RecoveryProfile};
    use atomheart::integer_reduction::{IntegerReduction, State};
    let mut s = Search::new(IntegerReduction, State::new(2).unwrap(), |_, _| 1.0).unwrap();
    s.evaluate_pending(|_, _| 9.0).unwrap();
    s.advance(
        Selection::Uniform,
        Budget {
            max_edges: 2,
            admission: Admission::Complete,
        },
    )
    .unwrap();
    let root = s.root();
    s.set_evaluator_for_future().unwrap();
    s.patch_estimates_with_policy(1, &[(root, -3.0)], EstimatePolicy::RefreshEstimatedDirect)
        .unwrap();
    let bytes = s.snapshot("direct-v1").unwrap();
    let mut cold = Search::restore(
        IntegerReduction,
        &bytes,
        RecoveryProfile {
            id: "direct-v1",
            terminal_score: |_, _| 1.0,
            objective: Objective::Maximize,
        },
        Limits::default(),
    )
    .unwrap();
    assert!(cold.node(root).is_err());
    for owner in [&mut s, &mut cold] {
        let batch = owner
            .request_reevaluation_with_policy(
                Scope::Nodes(&[owner.root()]),
                1,
                EstimatePolicy::RefreshEstimatedDirect,
            )
            .unwrap()
            .unwrap();
        owner.apply(batch.response([-3.0]).unwrap()).unwrap();
        let n = owner.node(owner.root()).unwrap();
        assert_eq!(n.direct_value().unwrap().score.get(), -3.0);
        assert_eq!(n.tree_value().unwrap().score.get(), 1.0);
        assert_eq!(n.effective_value().unwrap().certainty, Certainty::Forced);
    }
    assert_eq!(
        s.snapshot("direct-v1").unwrap(),
        cold.snapshot("direct-v1").unwrap()
    );
}
