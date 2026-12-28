#[path = "../examples/support/mod.rs"]
mod support;
use anemone::{
    Admission, Budget, CandidateSource, DepthPolicy, Limits, Objective, RolloutBudget,
    RolloutConfig, RolloutStop, Search, SearchError, Selection,
    randomness::{RandomDraw, RandomStream, RandomStreams},
    recovery::{RecoveryError, RecoveryProfile},
};
use atomheart::integer_reduction::{IntegerReduction, ReachedOne, State};
use serde_json::json;

fn streams() -> RandomStreams {
    RandomStreams::seeded([17; 32])
}
fn terminal(_: &State, _: &ReachedOne) -> f64 {
    1.0
}
fn profile() -> RecoveryProfile<valanga::Solo, ReachedOne, State> {
    RecoveryProfile {
        id: "integer-stochastic-v1",
        terminal_score: terminal,
        objective: Objective::Maximize,
    }
}
fn integer() -> Search<IntegerReduction> {
    let mut s = Search::new(IntegerReduction, State::new(32).unwrap(), terminal).unwrap();
    s.evaluate_pending(|s, _| s.value() as f64).unwrap();
    s.configure_linoo(DepthPolicy::AlternatingByStep, streams())
        .unwrap();
    s
}
fn settle(s: &mut Search<IntegerReduction>) {
    s.evaluate_pending(|s, _| s.value() as f64).unwrap();
}
fn restored(s: &Search<IntegerReduction>) -> Search<IntegerReduction> {
    Search::restore(
        IntegerReduction,
        &s.snapshot(profile().id).unwrap(),
        profile(),
        Limits::default(),
    )
    .unwrap()
}
fn budget() -> RolloutBudget {
    RolloutBudget {
        max_edges: 100,
        max_new_nodes: None,
    }
}
fn open<G: valanga::Game>(s: &mut Search<G>, selection: Selection)
where
    G::Error: std::fmt::Debug,
{
    s.advance(
        selection,
        Budget {
            max_edges: 100,
            admission: Admission::Complete,
        },
    )
    .unwrap();
}
fn graph() -> Search<support::TableGame> {
    let f = json!({"nodes":[
        {"id":"root","estimate":0,"children":[["A","a"],["B","b"]]},
        {"id":"a","estimate":1,"children":[["x1","x"],["x2","x"]]},
        {"id":"b","estimate":2,"children":[["x3","x"]]},
        {"id":"x","estimate":4,"children":[["T","t"]]},
        {"id":"t","terminal":7}
    ]});
    let mut s = support::search(&f);
    support::exact(&mut s);
    s.configure_linoo(DepthPolicy::AlternatingByStep, streams())
        .unwrap();
    s
}

#[test]
fn refusal_preserves_graph_selector_rng_and_retry_matches_control() {
    let mut s = integer();
    let mut control = restored(&s);
    let before = s.snapshot(profile().id).unwrap();
    assert_eq!(
        s.advance(
            Selection::Linoo,
            Budget {
                max_edges: 1,
                admission: Admission::Complete
            }
        )
        .unwrap_err(),
        SearchError::InitialBatchRefused
    );
    assert_eq!(s.snapshot(profile().id).unwrap(), before);
    assert_eq!(
        s.advance_rollouts(Selection::Linoo, RolloutConfig::default(), budget(), || {
            true
        })
        .unwrap_err(),
        SearchError::InitialResourceRefused
    );
    assert_eq!(s.snapshot(profile().id).unwrap(), before);
    assert_eq!(
        s.advance_rollouts(
            Selection::Linoo,
            RolloutConfig::default(),
            RolloutBudget {
                max_new_nodes: Some(1),
                ..budget()
            },
            || false
        )
        .unwrap_err(),
        SearchError::InitialBatchRefused
    );
    assert_eq!(s.snapshot(profile().id).unwrap(), before);
    for _ in 0..5 {
        open(&mut s, Selection::Linoo);
        open(&mut control, Selection::Linoo);
        settle(&mut s);
        settle(&mut control);
        assert_eq!(
            s.snapshot(profile().id).unwrap(),
            control.snapshot(profile().id).unwrap()
        );
    }
    assert!(s.last_linoo_selection().unwrap().step >= 5);
}

#[test]
fn incremental_patches_decreases_opening_counts_and_all_parents() {
    let mut s = graph();
    open(&mut s, Selection::Uniform);
    support::exact(&mut s);
    let a = s.find(1, "a".into()).unwrap();
    let b = s.find(1, "b".into()).unwrap();
    open(&mut s, Selection::Node(a));
    support::exact(&mut s);
    open(&mut s, Selection::Node(b));
    support::exact(&mut s);
    let x = s.find(2, "x".into()).unwrap();
    assert_eq!(s.node(x).unwrap().incoming_count(), 3);
    for score in [12.0, -5.0, 9.0] {
        let before = s.frontier_updates();
        s.patch_estimates(0, &[(x, score)]).unwrap();
        assert_eq!(
            s.frontier_updates() - before,
            1,
            "only x remains a frontier candidate"
        );
        for id in [s.root(), a, b] {
            let n = s.node(id).unwrap();
            assert_eq!(n.effective_value().unwrap().score.get(), score);
            assert_eq!(
                n.effective_candidate().unwrap().source,
                CandidateSource::TreeChild
            );
        }
    }
    open(&mut s, Selection::Linoo);
    support::exact(&mut s);
    assert!(
        s.node(s.root())
            .unwrap()
            .effective_value()
            .unwrap()
            .is_exact()
    );
    assert_eq!(
        s.linoo_depth_counts()
            .map(|(_, c)| c.frontier)
            .sum::<usize>(),
        0
    );
    assert_eq!(
        s.linoo_depth_counts()
            .map(|(_, c)| c.terminal)
            .sum::<usize>(),
        1
    );
    assert_eq!(s.principal_variation(s.root()).unwrap(), ["A", "x1", "T"]);
}

#[test]
fn allocation_zero_finite_zero_natural_and_parallel_transpositions() {
    for count in [0, 1, 2, 20] {
        let mut s = graph();
        let r = s
            .advance_rollouts(
                Selection::Linoo,
                RolloutConfig {
                    count,
                    max_extra_steps: Some(0),
                    ..Default::default()
                },
                budget(),
                || false,
            )
            .unwrap()
            .report;
        assert_eq!(r.paths.len(), count.min(2));
        assert_eq!(r.progress.new_edges, 2);
        assert!(
            r.paths
                .iter()
                .all(|p| p.stop == RolloutStop::StepLimit && p.extra_steps == 0)
        );
        support::exact(&mut s);
    }
    let mut s = graph();
    open(&mut s, Selection::Uniform);
    support::exact(&mut s);
    let result = s
        .advance_rollouts(
            Selection::Uniform,
            RolloutConfig {
                count: 20,
                ..Default::default()
            },
            budget(),
            || false,
        )
        .unwrap();
    assert_eq!(result.report.initial_progress.new_edges, 3);
    assert_eq!(result.report.initial_progress.new_nodes, 1);
    assert_eq!(result.report.paths.len(), 3);
    assert_eq!(
        result
            .report
            .paths
            .iter()
            .filter(|p| p.initial.created_node)
            .count(),
        1
    );
    assert_eq!(
        result
            .report
            .paths
            .iter()
            .map(|p| p.new_edges)
            .sum::<usize>(),
        1
    );
    assert_eq!(
        result
            .report
            .paths
            .iter()
            .map(|p| p.traversals)
            .sum::<usize>(),
        2
    );
    for p in &result.report.paths {
        assert_eq!(p.stop, RolloutStop::Terminal);
        assert_eq!(p.terminal_value.unwrap().score.get(), 7.0);
    }
    support::exact(&mut s);
    for (depth, name) in [(0, "root"), (1, "a"), (1, "b"), (2, "x")] {
        assert!(
            s.node(s.find(depth, name.into()).unwrap())
                .unwrap()
                .effective_value()
                .unwrap()
                .is_exact()
        );
    }
}

#[test]
fn every_allocated_path_reports_interruption_and_prefix_is_evaluated() {
    let mut s = graph();
    let mut calls = 0;
    let r = s
        .advance_rollouts(
            Selection::Linoo,
            RolloutConfig {
                count: 2,
                ..Default::default()
            },
            budget(),
            || {
                calls += 1;
                calls >= 3
            },
        )
        .unwrap()
        .report;
    assert_eq!(r.paths.len(), 2);
    assert_eq!(r.progress.new_edges, 3);
    assert!(r.paths.iter().all(|p| p.stop == RolloutStop::Resource));
    assert_eq!(r.paths.iter().map(|p| p.extra_steps).sum::<usize>(), 1);
    assert!(s.pending_evaluation().is_some());
    support::exact(&mut s);
    assert_eq!(
        s.node(s.root())
            .unwrap()
            .effective_value()
            .unwrap()
            .score
            .get(),
        4.0
    );
    // At simultaneous cancellation and node exhaustion, cancellation wins.
    let mut s = graph();
    let mut calls = 0;
    let r = s
        .advance_rollouts(
            Selection::Linoo,
            RolloutConfig {
                count: 2,
                ..Default::default()
            },
            RolloutBudget {
                max_new_nodes: Some(2),
                ..budget()
            },
            || {
                calls += 1;
                calls > 1
            },
        )
        .unwrap()
        .report;
    assert!(r.paths.iter().all(|p| p.stop == RolloutStop::Resource));
    assert_eq!(s.random_streams().unwrap().continuation.draws_consumed(), 0);
}

#[test]
fn passive_k64_observation_is_not_a_horizon_or_an_extra_random_draw() {
    let rows: Vec<_> = (0..=70)
        .map(|depth| {
            let id = if depth == 0 {
                "root".to_string()
            } else {
                format!("n{depth}")
            };
            if depth == 70 {
                json!({"id": id, "terminal": 7})
            } else {
                json!({"id": id, "estimate": 0, "children": [["next", format!("n{}", depth + 1)]]})
            }
        })
        .collect();
    let fixture = json!({"nodes": rows});
    let run = |retain_edges| {
        let mut s = support::search(&fixture);
        support::exact(&mut s);
        s.configure_linoo(DepthPolicy::AlternatingByStep, streams())
            .unwrap();
        let report = s
            .advance_rollouts(
                Selection::Linoo,
                RolloutConfig {
                    retain_edges,
                    ..Default::default()
                },
                budget(),
                || false,
            )
            .unwrap()
            .report;
        assert_eq!(report.selected_direct.unwrap().score.get(), 0.0);
        assert_eq!(report.paths.len(), 1);
        let path = &report.paths[0];
        assert_eq!(path.stop, RolloutStop::Terminal);
        assert_eq!(path.extra_steps, 69);
        assert_eq!(path.created_nodes, 70);
        let k64 = path.k64.unwrap();
        assert_eq!(k64.depth, 65);
        assert!(!k64.terminal);
        assert_eq!(s.node(k64.node).unwrap().state().name, "n65");
        assert_eq!(
            s.random_streams().unwrap().continuation.draws_consumed(),
            69
        );
        (
            path.k64,
            s.random_streams().unwrap().allocation.draws_consumed(),
        )
    };
    // Trace retention has no effect on passive status or random consumption.
    let full = run(true);
    let compact = run(false);
    assert_eq!(full.0.unwrap().depth, compact.0.unwrap().depth);
    assert_eq!(full.1, compact.1);
}

#[test]
fn branch_exhaustion_consumes_choice_node_exhaustion_does_not() {
    for (nodes, stop, draws) in [
        (None, RolloutStop::BranchBudget, 1),
        (Some(2), RolloutStop::NodeBudget, 0),
    ] {
        let mut s = graph();
        let r = s
            .advance_rollouts(
                Selection::Linoo,
                RolloutConfig::default(),
                RolloutBudget {
                    max_edges: 2,
                    max_new_nodes: nodes,
                },
                || false,
            )
            .unwrap()
            .report;
        assert_eq!(r.paths[0].stop, stop);
        assert_eq!(
            s.random_streams().unwrap().continuation.draws_consumed(),
            draws
        );
        assert_eq!(r.progress.new_edges, 2);
        support::exact(&mut s);
    }
}

#[test]
fn fully_opened_parents_do_not_receive_empty_allocation_reports() {
    let mut s = graph();
    open(&mut s, Selection::Uniform);
    support::exact(&mut s);
    let a = s.find(1, "a".into()).unwrap();
    open(&mut s, Selection::Node(a));
    support::exact(&mut s);
    let r = s
        .advance_rollouts(
            Selection::Uniform,
            RolloutConfig {
                max_extra_steps: Some(0),
                ..Default::default()
            },
            budget(),
            || false,
        )
        .unwrap()
        .report;
    assert_eq!(r.allocations.len(), 1);
    assert_eq!(s.node(r.allocations[0].parent).unwrap().state().name, "b");
    assert_eq!(r.paths[0].allocation_index, 0);
}

#[test]
fn optional_collision_stop_precedes_the_next_choice() {
    let mut s = graph();
    open(&mut s, Selection::Uniform);
    support::exact(&mut s);
    let a = s.find(1, "a".into()).unwrap();
    open(&mut s, Selection::Node(a));
    support::exact(&mut s);
    let b = s.find(1, "b".into()).unwrap();
    let r = s
        .advance_rollouts(
            Selection::Node(b),
            RolloutConfig {
                stop_on_existing_node: true,
                ..Default::default()
            },
            budget(),
            || false,
        )
        .unwrap()
        .report;
    assert_eq!(r.paths[0].stop, RolloutStop::ExistingNode);
    assert_eq!(r.paths[0].extra_steps, 0);
    assert!(!r.paths[0].initial.created_node);
    assert_eq!(s.random_streams().unwrap().continuation.draws_consumed(), 0);
}

#[test]
fn invalid_post_admission_tape_keeps_a_settleable_prefix() {
    let mut s = graph();
    let mut rng = streams();
    rng.continuation = RandomStream::tape(vec![]).unwrap();
    s.configure_linoo(DepthPolicy::AlternatingByStep, rng)
        .unwrap();
    assert!(matches!(
        s.advance_rollouts(Selection::Linoo, RolloutConfig::default(), budget(), || {
            false
        }),
        Err(SearchError::Random(
            anemone::randomness::RandomError::Exhausted
        ))
    ));
    assert_eq!(s.edge_count(), 2);
    assert_eq!(s.last_linoo_selection().unwrap().step, 1);
    assert!(s.pending_evaluation().is_some());
    support::exact(&mut s);
    assert_eq!(
        s.node(s.root())
            .unwrap()
            .effective_value()
            .unwrap()
            .score
            .get(),
        2.0
    );
}

#[test]
fn initially_terminal_paths_precede_zero_horizon_and_resource_checks() {
    let mut s = graph();
    open(&mut s, Selection::Uniform);
    support::exact(&mut s);
    let a = s.find(1, "a".into()).unwrap();
    open(&mut s, Selection::Node(a));
    support::exact(&mut s);
    let x = s.find(2, "x".into()).unwrap();
    let mut calls = 0;
    let r = s
        .advance_rollouts(
            Selection::Node(x),
            RolloutConfig {
                max_extra_steps: Some(0),
                ..Default::default()
            },
            budget(),
            || {
                calls += 1;
                calls > 1
            },
        )
        .unwrap()
        .report;
    assert_eq!(calls, 1);
    assert_eq!(r.paths.len(), 1);
    assert_eq!(r.paths[0].stop, RolloutStop::Terminal);
    assert_eq!(r.paths[0].extra_steps, 0);
    assert!(r.paths[0].terminal_value.is_some());
}

#[test]
fn seeded_and_taped_snapshots_continue_across_multiple_rollouts() {
    for taped in [false, true] {
        let mut live = integer();
        if taped {
            let mut rng = streams();
            rng.selection = RandomStream::tape(vec![RandomDraw::Unit(0.25); 100]).unwrap();
            live.configure_linoo(DepthPolicy::AlternatingByStep, rng)
                .unwrap();
        }
        let config = RolloutConfig {
            max_extra_steps: Some(2),
            ..Default::default()
        };
        live.advance_rollouts(Selection::Linoo, config, budget(), || false)
            .unwrap();
        assert!(matches!(
            live.snapshot(profile().id),
            Err(RecoveryError::Search(SearchError::AwaitingEvaluation))
        ));
        settle(&mut live);
        let mut resumed = restored(&live);
        assert!(matches!(
            resumed.node(live.last_linoo_selection().unwrap().node),
            Err(SearchError::ForeignNode)
        ));
        assert!(
            resumed
                .node(resumed.last_linoo_selection().unwrap().node)
                .is_ok()
        );
        for _ in 0..6 {
            let a = live
                .advance_rollouts(Selection::Linoo, config, budget(), || false)
                .unwrap()
                .report;
            let b = resumed
                .advance_rollouts(Selection::Linoo, config, budget(), || false)
                .unwrap()
                .report;
            assert_eq!(a.progress, b.progress);
            assert_eq!(
                a.paths
                    .iter()
                    .map(|p| (p.endpoint.index(), p.stop, p.extra_steps))
                    .collect::<Vec<_>>(),
                b.paths
                    .iter()
                    .map(|p| (p.endpoint.index(), p.stop, p.extra_steps))
                    .collect::<Vec<_>>()
            );
            settle(&mut live);
            settle(&mut resumed);
            assert_eq!(
                live.snapshot(profile().id).unwrap(),
                resumed.snapshot(profile().id).unwrap()
            );
        }
    }
}

#[test]
fn streams_are_independent_and_malformed_stochastic_snapshots_do_not_panic() {
    let mut a = streams();
    let mut b = streams();
    for _ in 0..50 {
        a.continuation.below(3).unwrap();
        a.allocation.below(7).unwrap();
    }
    for _ in 0..20 {
        assert_eq!(a.selection.unit().unwrap(), b.selection.unit().unwrap());
    }
    let mut s = integer();
    open(&mut s, Selection::Linoo);
    settle(&mut s);
    let bytes = s.snapshot(profile().id).unwrap();
    for end in 0..bytes.len() {
        assert!(
            Search::restore(
                IntegerReduction,
                &bytes[..end],
                profile(),
                Limits::default()
            )
            .is_err()
        );
    }
    for index in 0..bytes.len() {
        let mut changed = bytes.clone();
        changed[index] ^= 255;
        let _ = Search::restore(IntegerReduction, &changed, profile(), Limits::default());
    }
}
