//! A bounded demonstration of the B2 search policy, without learning or Bootstrap.
#[path = "support/morpion.rs"]
mod morpion;
use anemone::{
    DepthPolicy, Limits, NodeHandle, RolloutBudget, RolloutConfig, RolloutOutcome, RolloutReport,
    Search, Selection, randomness::RandomStreams,
};
use atomheart::morpion::{Action, ActionMode, CoordinateMode, Morpion, State, Variant};
use std::collections::BTreeMap;

fn step(search: &mut Search<Morpion>) -> RolloutReport {
    let report = search
        .advance_rollouts(
            Selection::Linoo,
            RolloutConfig::default(), // one continuation, no horizon, traverse shared nodes
            RolloutBudget {
                max_edges: 1024,
                max_new_nodes: Some(1024),
            },
            || false,
        )
        .unwrap()
        .report;
    morpion::evaluate(search);
    report
}

// Inspection only: reconstruct a root prefix, then retain the actual rollout.
// No graph-wide walk is needed by Linoo or continuation themselves.
fn witness(search: &Search<Morpion>, path: &RolloutOutcome, variant: Variant) -> Vec<Action> {
    let mut incoming = BTreeMap::new();
    for edge in search.edges() {
        incoming
            .entry(edge.child)
            .or_insert((edge.parent, *edge.action));
    }
    let mut node = path.initial.parent;
    let mut actions = Vec::new();
    while node != search.root() {
        let (parent, action) = incoming[&node];
        actions.push(action);
        node = parent;
    }
    actions.reverse();
    for edge in std::iter::once(&path.initial).chain(&path.edges) {
        actions.push(search.node(edge.parent).unwrap().actions()[edge.action_index]);
    }
    let mut physical = State::initial(variant);
    let canonical = physical.canonicalize();
    let mut frame = canonical.to_canonical;
    let mut stored = canonical.state;
    let mut original = Vec::new();
    for action in actions {
        let mapped = frame.inverse().action(action);
        // Independent, slow rule implementation checks every record move.
        physical = physical.play_reference(mapped).unwrap();
        original.push(mapped);
        let transition = search
            .game()
            .transition_with_witness(&stored, &action)
            .unwrap();
        frame = frame.then(transition.to_child);
        stored = transition.state;
        assert_eq!(physical.transformed(frame).identity(), stored.identity());
    }
    assert_eq!(
        stored.identity(),
        search.node(path.endpoint).unwrap().state().identity()
    );
    if let Some(value) = path.terminal_value {
        assert!(physical.reference_actions().is_empty());
        assert_eq!(physical.move_count() as f64, value.score.get());
    }
    original
}

fn describe(
    search: &Search<Morpion>,
    report: &RolloutReport,
    variant: Variant,
    best: &mut Vec<Action>,
) {
    let selected = search.last_linoo_selection().unwrap();
    println!(
        "  step {} depth {} ({:?}), rank {}/{}: +{} nodes/+{} edges; graph {}/{}",
        selected.step,
        selected.depth,
        selected.policy,
        selected.rank,
        selected.candidate_count,
        report.progress.new_nodes,
        report.progress.new_edges,
        search.node_count(),
        search.edge_count()
    );
    for path in &report.paths {
        let record = witness(search, path, variant);
        println!(
            "    rollout: {} extra moves, {:?}, {} existing-edge traversals; terminal score {:?}; legal witness {} moves",
            path.extra_steps,
            path.stop,
            path.traversals,
            path.terminal_value.map(|v| v.score.get()),
            record.len()
        );
        if path.terminal_value.is_some() && record.len() > best.len() {
            *best = record;
        }
    }
}

fn compare_paths(a: &RolloutReport, b: &RolloutReport) {
    assert_eq!(a.progress, b.progress);
    assert_eq!(a.paths.len(), b.paths.len());
    for (a, b) in a.paths.iter().zip(&b.paths) {
        assert_eq!(
            (a.endpoint.index(), a.stop, a.extra_steps),
            (b.endpoint.index(), b.stop, b.extra_steps)
        );
        assert!(
            a.edges
                .iter()
                .map(|e| (e.parent.index(), e.child.index(), e.action_index))
                .eq(b
                    .edges
                    .iter()
                    .map(|e| (e.parent.index(), e.child.index(), e.action_index)))
        );
    }
}

fn main() {
    println!(
        "B2 policy demonstration: canonical representative actions, alternating Linoo, natural rollouts."
    );
    println!(
        "Fixed native streams; line-count heuristic; six steps per variant. No learning or Python-seed compatibility."
    );
    for variant in [Variant::Touching5T, Variant::Disjoint5D] {
        println!("{variant:?}");
        let game = Morpion::new(CoordinateMode::Canonical, ActionMode::Representatives);
        let mut live = Search::new(game, State::initial(variant), morpion::terminal).unwrap();
        morpion::evaluate(&mut live);
        live.configure_linoo(
            DepthPolicy::AlternatingByStep,
            RandomStreams::seeded([17; 32]),
        )
        .unwrap();
        let mut best = Vec::new();
        for _ in 0..3 {
            let report = step(&mut live);
            describe(&live, &report, variant, &mut best);
        }
        let bytes = live.snapshot(morpion::PROFILE).unwrap();
        let old: NodeHandle = live.root();
        let mut resumed =
            Search::restore(game, &bytes, morpion::profile(), Limits::default()).unwrap();
        assert!(resumed.node(old).is_err());
        for _ in 0..3 {
            let a = step(&mut live);
            let b = step(&mut resumed);
            compare_paths(&a, &b);
            assert_eq!(
                live.snapshot(morpion::PROFILE).unwrap(),
                resumed.snapshot(morpion::PROFILE).unwrap()
            );
            describe(&live, &a, variant, &mut best);
        }
        let shared = live.nodes().filter(|(_, n)| n.incoming_count() > 1).count();
        println!(
            "  Restored {} bytes; three subsequent stochastic expansions and all stream positions match.",
            bytes.len()
        );
        println!(
            "  {} shared nodes; {} non-tree edges; best terminal witness (original coordinates): {:?}",
            shared,
            live.edge_count() + 1 - live.node_count(),
            best.iter().map(|a| a.tuple()).collect::<Vec<_>>()
        );
    }
}
