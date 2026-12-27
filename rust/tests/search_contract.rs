#[path = "../examples/support/mod.rs"]
mod support;
use anemone::{
    Admission, Budget, EvaluationResponse, FinishReason, Limits, Search, SearchError, Selection,
    Step,
};
use atomheart::integer_reduction::{IntegerReduction, State};
use serde_json::json;
use valanga::{Certainty, Game, Solo, Status, Transition};

fn budget(max_edges: usize, admission: Admission) -> Budget {
    Budget {
        max_edges,
        admission,
    }
}
fn open(search: &mut Search<support::TableGame>, depth: u32, name: &str) {
    let node = search.find(depth, name.into()).unwrap();
    search
        .advance(Selection::Node(node), budget(100, Admission::Complete))
        .unwrap();
    support::exact(search);
}
fn snapshot(search: &Search<support::TableGame>) -> serde_json::Value {
    json!({
        "nodes": search.nodes().map(|(h,n)| json!([h.index(),n.state().name,n.depth(),n.direct_value().map(|v| v.score.get()),n.effective_value().map(|v| (v.score.get(),format!("{:?}",v.certainty))),n.opening_complete(),n.incoming_count(),n.outgoing_count(),n.pv_revision(),n.evaluator_generation()])).collect::<Vec<_>>(),
        "edges": search.edges().map(|e| json!([e.parent.index(), e.child.index(), e.action])).collect::<Vec<_>>(),
        "depth": search.uniform_depth()
    })
}

#[test]
fn malformed_batches_are_atomic_retryable_and_one_use() {
    let mut search = support::search(&support::fixture("seven"));
    support::exact(&mut search);
    search
        .advance(Selection::Uniform, budget(2, Admission::Complete))
        .unwrap();
    let batch = search.pending_evaluation().unwrap();
    let good = batch.response([9.0, 5.0]).unwrap();
    assert!(batch.response([1.0]).is_err());
    assert!(batch.response([1.0, 2.0, 3.0]).is_err());
    let mut invalid = Vec::new();
    let mut bad = good.clone();
    bad.predictions.pop();
    invalid.push(bad);
    let mut bad = good.clone();
    bad.predictions.push(bad.predictions[0].clone());
    invalid.push(bad);
    let mut bad = good.clone();
    bad.predictions.reverse();
    invalid.push(bad);
    let mut bad = good.clone();
    bad.predictions[1].ticket = bad.predictions[0].ticket;
    invalid.push(bad);
    invalid.push(EvaluationResponse {
        batch_id: batch.id() + 1,
        predictions: good.predictions.clone(),
    });
    for score in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad = good.clone();
        bad.predictions[1].score = score;
        invalid.push(bad);
    }
    let other = support::search(&support::fixture("seven"));
    let mut bad = good.clone();
    bad.predictions[0].ticket = other.pending_evaluation().unwrap().tickets[0];
    invalid.push(bad);
    let before = snapshot(&search);
    for bad in invalid {
        assert_eq!(search.apply(bad), Err(SearchError::InvalidPrediction));
        assert_eq!(snapshot(&search), before);
        assert_eq!(search.pending_evaluation().unwrap(), batch);
        assert!(matches!(
            search.recommendation(),
            Err(SearchError::AwaitingEvaluation)
        ));
        assert!(matches!(
            search.advance(Selection::Uniform, budget(2, Admission::Complete)),
            Err(SearchError::AwaitingEvaluation)
        ));
    }
    search.apply(good.clone()).unwrap();
    assert_eq!(search.apply(good), Err(SearchError::NoPendingEvaluation));
}

#[test]
fn evaluator_changes_reissue_requests_and_preserve_existing_provenance() {
    let mut search = support::search(&support::fixture("seven"));
    support::exact(&mut search);
    search
        .advance(Selection::Uniform, budget(2, Admission::Complete))
        .unwrap();
    let old = search.pending_evaluation().unwrap();
    assert_eq!(search.set_evaluator_for_future().unwrap(), 1);
    assert_eq!(
        search.apply(old.response([9.0, 5.0]).unwrap()),
        Err(SearchError::InvalidPrediction)
    );
    assert_eq!(
        search.node(search.root()).unwrap().evaluator_generation(),
        Some(0)
    );
    support::exact(&mut search);
    let a = search.find(1, "a".into()).unwrap();
    assert_eq!(search.node(a).unwrap().evaluator_generation(), Some(1));
    assert_eq!(
        search.patch_estimates(0, &[(a, 2.0)]),
        Err(SearchError::StaleEvaluator)
    );
    let before = snapshot(&search);
    let b = search.find(1, "b".into()).unwrap();
    assert_eq!(
        search.patch_estimates(1, &[(a, 2.0), (b, f64::NAN)]),
        Err(SearchError::InvalidPrediction)
    );
    assert_eq!(
        search.patch_estimates(1, &[(a, 2.0), (a, 3.0)]),
        Err(SearchError::DuplicateNode)
    );
    let other = support::search(&support::fixture("seven"));
    assert_eq!(
        search.patch_estimates(1, &[(other.root(), 2.0)]),
        Err(SearchError::ForeignNode)
    );
    assert_eq!(snapshot(&search), before);
    search.patch_estimates(1, &[(a, 2.0)]).unwrap();
    assert_eq!(search.recommendation().unwrap().unwrap().action, "B");
}

#[test]
fn admission_capacity_and_retry_do_not_consume_selection() {
    let fixture = support::fixture("seven");
    let mut search = support::search(&fixture);
    support::exact(&mut search);
    let before = snapshot(&search);
    for limit in [0, 1] {
        assert!(matches!(
            search.advance(Selection::Uniform, budget(limit, Admission::Complete)),
            Err(SearchError::InitialBatchRefused)
        ));
        assert_eq!(snapshot(&search), before);
    }
    let mut control = support::search(&fixture);
    support::exact(&mut control);
    for depth in 0..2 {
        for s in [&mut search, &mut control] {
            s.advance(Selection::Uniform, budget(10, Admission::Complete))
                .unwrap();
            support::exact(s);
            assert_eq!(s.uniform_depth(), depth + 1);
        }
        assert_eq!(snapshot(&search), snapshot(&control));
    }
    let game = support::TableGame::from_fixture(&fixture);
    let root = game.position("root");
    let mut limited = Search::with_limits(
        game,
        root,
        |s, _| s.terminal.unwrap(),
        Limits {
            nodes: 2,
            edges: 10,
        },
    )
    .unwrap();
    support::exact(&mut limited);
    let before = snapshot(&limited);
    assert!(matches!(
        limited.advance(Selection::Uniform, budget(2, Admission::Complete)),
        Err(SearchError::Capacity)
    ));
    assert_eq!(snapshot(&limited), before);
    let game = support::TableGame::from_fixture(&fixture);
    let root = game.position("root");
    let mut limited = Search::with_limits(
        game,
        root,
        |s, _| s.terminal.unwrap(),
        Limits {
            nodes: 10,
            edges: 1,
        },
    )
    .unwrap();
    support::exact(&mut limited);
    assert!(matches!(
        limited.advance(Selection::Uniform, budget(2, Admission::Complete)),
        Err(SearchError::Capacity)
    ));
    assert_eq!(limited.edge_count(), 0);
}

#[test]
fn incomplete_opening_can_drop_on_completion() {
    let f = json!({"nodes":[{"id":"root","estimate":9,"children":[["A","a"],["B","b"]]},{"id":"a","terminal":3},{"id":"b","terminal":6}]});
    let mut s = support::search(&f);
    support::exact(&mut s);
    s.advance(Selection::Node(s.root()), budget(1, Admission::TrimFromEnd))
        .unwrap();
    let root = s.node(s.root()).unwrap();
    assert!(!root.opening_complete());
    assert_eq!(root.tree_value().unwrap().score.get(), 6.0);
    assert_eq!(root.effective_value().unwrap().score.get(), 9.0);
    s.advance(Selection::Node(s.root()), budget(1, Admission::Complete))
        .unwrap();
    assert_eq!(
        s.node(s.root())
            .unwrap()
            .effective_value()
            .unwrap()
            .score
            .get(),
        6.0
    );
    assert_eq!(
        s.node(s.root())
            .unwrap()
            .effective_value()
            .unwrap()
            .certainty,
        Certainty::Forced
    );
    assert!(matches!(
        s.advance(Selection::Uniform, budget(10, Admission::Complete))
            .unwrap(),
        Step::Finished(FinishReason::ExactRoot)
    ));
    assert_eq!(
        s.patch_estimates(0, &[(s.root(), 99.0)]),
        Err(SearchError::ExactValue)
    );
}

#[test]
fn parallel_edges_propagate_value_and_equal_score_certainty() {
    let f = support::fixture("parallel");
    let mut s = support::search(&f);
    support::exact(&mut s);
    open(&mut s, 0, "root");
    let x = s.find(1, "x".into()).unwrap();
    assert_eq!(s.node(x).unwrap().incoming_count(), 2);
    assert_eq!((s.node_count(), s.edge_count()), (2, 2));
    assert_eq!(s.recommendation().unwrap().unwrap().action, "a");
    s.patch_estimates(0, &[(x, 1.0)]).unwrap();
    assert_eq!(
        s.node(s.root())
            .unwrap()
            .effective_value()
            .unwrap()
            .score
            .get(),
        1.0
    );
    open(&mut s, 1, "x");
    assert_eq!(
        s.node(s.root())
            .unwrap()
            .effective_value()
            .unwrap()
            .certainty,
        Certainty::Forced
    );
    assert_eq!(s.principal_variation(s.root()).unwrap(), ["a", "end"]);
}

#[test]
fn pv_only_change_reaches_ancestor_and_exact_ties_choose_creation_order() {
    let f = json!({"nodes":[{"id":"root","estimate":0,"children":[["A","a"]]},{"id":"a","estimate":0,"children":[["X","x"],["Y","y"]]},{"id":"x","estimate":5,"children":[["end","end"]]},{"id":"y","estimate":5,"children":[["end","end"]]},{"id":"end","terminal":5}]});
    let mut s = support::search(&f);
    support::exact(&mut s);
    open(&mut s, 0, "root");
    open(&mut s, 1, "a");
    let before = s.node(s.root()).unwrap().effective_value();
    let revision = s.node(s.root()).unwrap().pv_revision();
    assert_eq!(s.principal_variation(s.root()).unwrap(), ["A", "X"]);
    open(&mut s, 2, "y");
    assert_eq!(s.node(s.root()).unwrap().effective_value(), before);
    assert!(s.node(s.root()).unwrap().pv_revision() > revision);
    assert_eq!(s.principal_variation(s.root()).unwrap(), ["A", "Y", "end"]);
    open(&mut s, 2, "x");
    assert_eq!(s.principal_variation(s.root()).unwrap(), ["A", "X", "end"]);
    assert!(
        s.node(s.root())
            .unwrap()
            .effective_value()
            .unwrap()
            .is_exact()
    );
}

#[test]
fn terminal_root_and_integer_parallel_actions() {
    let mut terminal = Search::new(IntegerReduction, State::new(1).unwrap(), |_, _| 0.0).unwrap();
    assert!(terminal.pending_evaluation().is_none());
    assert!(terminal.recommendation().unwrap().is_none());
    assert!(matches!(
        terminal
            .advance(Selection::Uniform, budget(2, Admission::Complete))
            .unwrap(),
        Step::Finished(FinishReason::TerminalRoot)
    ));
    let mut s = Search::new(IntegerReduction, State::new(2).unwrap(), |_, _| 0.0).unwrap();
    s.evaluate_pending(|_, _| -1.0).unwrap();
    s.advance(Selection::Uniform, budget(2, Admission::Complete))
        .unwrap();
    let edges: Vec<_> = s.edges().collect();
    assert_eq!(edges.len(), 2);
    assert_eq!(edges[0].child, edges[1].child);
    assert_eq!(s.node_count(), 2);
}

struct FaultGame {
    fail: bool,
}
impl Game for FaultGame {
    type State = u8;
    type Action = u8;
    type Key = u8;
    type Player = Solo;
    type Outcome = ();
    type Error = &'static str;
    fn identity(&self, s: &u8) -> u8 {
        *s
    }
    fn status(&self, s: &u8) -> Status<Solo, ()> {
        if *s == 1 {
            Status::Terminal(())
        } else {
            Status::Active(Solo)
        }
    }
    fn legal_actions(&self, s: &u8, out: &mut Vec<u8>) -> Result<(), Self::Error> {
        out.clear();
        if *s != 1 {
            out.extend([0, 1]);
        }
        Ok(())
    }
    fn transition(&self, _: &u8, a: &u8) -> Result<Transition<u8>, Self::Error> {
        if *a == 1 && self.fail {
            Err("second transition failed")
        } else {
            Ok(Transition { state: *a })
        }
    }
}

#[test]
fn staged_game_errors_and_layered_identity() {
    let mut bad = Search::new(FaultGame { fail: true }, 0, |_, _| 0.0).unwrap();
    bad.evaluate_pending(|_, _| 0.0).unwrap();
    assert!(matches!(
        bad.advance(Selection::Uniform, budget(2, Admission::Complete)),
        Err(SearchError::Game("second transition failed"))
    ));
    assert_eq!(
        (bad.node_count(), bad.edge_count(), bad.uniform_depth()),
        (1, 0, 0)
    );
    let mut s = Search::new(FaultGame { fail: false }, 0, |_, _| 0.0).unwrap();
    s.evaluate_pending(|_, _| 0.0).unwrap();
    s.advance(Selection::Uniform, budget(2, Admission::Complete))
        .unwrap();
    s.evaluate_pending(|_, _| 0.0).unwrap();
    assert_ne!(s.find(0, 0), s.find(1, 0));
    assert_eq!(s.node_count(), 3);
}

#[test]
fn ordinary_uniform_trim_advances_past_partial_layer() {
    let mut s = support::search(&support::fixture("seven"));
    support::exact(&mut s);
    s.advance(Selection::Uniform, budget(2, Admission::TrimFromEnd))
        .unwrap();
    support::exact(&mut s);
    s.advance(Selection::Uniform, budget(2, Admission::TrimFromEnd))
        .unwrap();
    assert_eq!(s.uniform_depth(), 2);
    assert_eq!(s.edge_count(), 4);
    assert!(matches!(
        s.advance(Selection::Uniform, budget(2, Admission::TrimFromEnd))
            .unwrap(),
        Step::Finished(FinishReason::NoEligibleOpening)
    ));
    assert!(
        !s.node(s.find(1, "b".into()).unwrap())
            .unwrap()
            .opening_complete()
    );
}

#[test]
fn native_driver_matches_external_responses_across_paused_batches() {
    let fixture = support::fixture("seven");
    let mut native = support::search(&fixture);
    let mut external = support::search(&fixture);
    for phase in 0..3 {
        support::exact(&mut native);
        if let Some(batch) = external.pending_evaluation() {
            let scores: Vec<_> = batch
                .tickets
                .iter()
                .map(|t| external.node(t.node()).unwrap().state().estimate)
                .collect();
            // The caller can hold the owned request while the graph is suspended.
            let response = batch.response(scores).unwrap();
            external.apply(response).unwrap();
        }
        assert_eq!(snapshot(&native), snapshot(&external));
        if phase < 2 {
            for search in [&mut native, &mut external] {
                search
                    .advance(Selection::Uniform, budget(100, Admission::Complete))
                    .unwrap();
            }
        }
    }
}

#[test]
fn malformed_game_states_and_terminal_scores_are_refused() {
    for fixture in [
        json!({"nodes":[{"id":"root","estimate":0,"children":[]}]}),
        json!({"nodes":[{"id":"root","terminal":0,"children":[["bad","root"]]}]}),
        json!({"nodes":[{"id":"root","estimate":0,"children":[["same","end"],["same","end"]]},{"id":"end","terminal":0}]}),
    ] {
        let game = support::TableGame::from_fixture(&fixture);
        let root = game.position("root");
        assert!(matches!(
            Search::new(game, root, |s, _| s.terminal.unwrap()),
            Err(SearchError::InvalidGame(_))
        ));
    }
    assert!(matches!(
        Search::new(IntegerReduction, State::new(1).unwrap(), |_, _| {
            f64::INFINITY
        }),
        Err(SearchError::InvalidPrediction)
    ));
}
