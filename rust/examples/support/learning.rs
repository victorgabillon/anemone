//! Educational application: actual rollout targets, a tiny learner, native search.
use anemone::{
    Admission, Budget, DepthPolicy, Limits, NodeHandle, ReevaluationScope, RolloutBudget,
    RolloutConfig, RolloutOutcome, RolloutStop, Search, Selection, randomness::RandomStreams,
};
use atomheart::morpion::{Action, ActionMode, CoordinateMode, Morpion, State, Variant};
use std::error::Error;

const MAX_SAMPLES: usize = 8;
const REFRESH_LIMIT: usize = 32;
const INPUT_WINDOW: usize = 16;
const MAGIC: &[u8; 8] = b"LEARN01\0";

/// Features belong to this educational evaluator, using borrowed Atomheart data.
/// Raw mobility is deliberately distinct from search's representative action count.
pub fn features(state: &State) -> [f64; 3] {
    [
        1.0,
        state.move_count() as f64 / 64.0,
        state.legal_actions().len() as f64 / 32.0,
    ]
}
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LinearModel {
    pub weights: [f64; 3],
}
#[derive(Debug, Clone, Copy)]
pub struct Sample {
    pub features: [f64; 3],
    /// Actual remaining moves on a retained natural-terminal continuation.
    pub remaining: f64,
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}
impl LinearModel {
    pub fn predict(&self, state: &State) -> f64 {
        state.move_count() as f64 + dot(self.weights, features(state))
    }
    pub fn loss(&self, samples: &[Sample]) -> f64 {
        samples
            .iter()
            .map(|s| (dot(self.weights, s.features) - s.remaining).powi(2))
            .sum::<f64>()
            / samples.len() as f64
    }
    /// Eight deterministic gradient steps on mean squared achieved remaining return.
    /// A feature-norm bound controls the step size; no randomness or ML framework.
    pub fn fit(&mut self, samples: &[Sample]) -> (f64, f64) {
        assert!(!samples.is_empty());
        let before = self.loss(samples);
        let mean_norm = samples
            .iter()
            .map(|s| dot(s.features, s.features))
            .sum::<f64>()
            / samples.len() as f64;
        let rate = 0.25 / mean_norm.max(1.0);
        for _ in 0..8 {
            let mut gradient = [0.0; 3];
            for sample in samples {
                let error = dot(self.weights, sample.features) - sample.remaining;
                for (g, x) in gradient.iter_mut().zip(sample.features) {
                    *g += 2.0 * error * x / samples.len() as f64;
                }
            }
            for (w, g) in self.weights.iter_mut().zip(gradient) {
                *w -= rate * g;
            }
        }
        let after = self.loss(samples);
        assert!(after.is_finite() && after <= before + 1e-10);
        (before, after)
    }
}

pub fn fresh(variant: Variant) -> Search<Morpion> {
    let game = Morpion::new(CoordinateMode::Canonical, ActionMode::Representatives);
    let mut search = Search::new(game, State::initial(variant), crate::morpion::terminal).unwrap();
    search
        .evaluate_pending(|s, _| LinearModel::default().predict(s))
        .unwrap();
    search
        .configure_linoo(
            DepthPolicy::AlternatingByStep,
            RandomStreams::seeded([17; 32]),
        )
        .unwrap();
    search
}

/// Caller-owned bounded feature windows; complete ordered outputs apply atomically.
pub fn evaluate(search: &mut Search<Morpion>, model: &LinearModel) -> usize {
    let Some(batch) = search.pending_evaluation_ref() else {
        return 0;
    };
    let count = batch.tickets.len();
    let mut scores = Vec::with_capacity(count);
    for window in batch.tickets.chunks(INPUT_WINDOW) {
        scores.extend(
            window
                .iter()
                .map(|ticket| model.predict(search.node(ticket.node()).unwrap().state())),
        );
    }
    let response = batch.response(scores).unwrap();
    search.apply(response).unwrap();
    count
}

/// Reconstruct only a root prefix, then replay the ACTUAL rollout, never its PV.
/// All geometry transforms and independent legal checks come from Atomheart.
pub fn witness(search: &Search<Morpion>, path: &RolloutOutcome, variant: Variant) -> Vec<Action> {
    let mut prefix = Vec::new();
    let mut child = path.initial.parent;
    while child != search.root() {
        let edge = search.parent_edges(child).unwrap().next().unwrap();
        prefix.push(*edge.action);
        child = edge.parent;
    }
    prefix.reverse();
    prefix.extend(
        std::iter::once(&path.initial)
            .chain(&path.edges)
            .map(|e| search.node(e.parent).unwrap().actions()[e.action_index]),
    );
    let mut physical = State::initial(variant);
    let canonical = physical.canonicalize();
    let mut frame = canonical.to_canonical;
    let mut stored = canonical.state;
    let mut record = Vec::new();
    for action in prefix {
        let raw = frame.inverse().action(action);
        physical = physical.play_reference(raw).unwrap();
        record.push(raw);
        let transition = search
            .game()
            .transition_with_witness(&stored, &action)
            .unwrap();
        frame = frame.then(transition.to_child);
        stored = transition.state;
        assert_eq!(physical.transformed(frame).identity(), stored.identity());
    }
    assert_eq!(path.stop, RolloutStop::Terminal);
    assert!(physical.reference_actions().is_empty());
    assert_eq!(
        stored.identity(),
        search.node(path.endpoint).unwrap().state().identity()
    );
    assert_eq!(
        physical.move_count() as f64,
        path.terminal_value.unwrap().score.get()
    );
    record
}

#[derive(Debug, PartialEq)]
pub struct Round {
    pub generation: u64,
    pub selected: u32,
    pub depth: u32,
    pub predicted_new: usize,
    pub reevaluated: usize,
    pub samples: usize,
    pub loss_before: f64,
    pub loss_after: f64,
    pub root_before: f64,
    pub root_after: f64,
    pub changed_priorities: usize,
    pub nodes: usize,
    pub edges: usize,
    pub record: Vec<Action>,
}

pub fn round(search: &mut Search<Morpion>, model: &mut LinearModel, variant: Variant) -> Round {
    let report = search
        .advance_rollouts(
            Selection::Linoo,
            RolloutConfig::default(),
            RolloutBudget {
                max_edges: 2048,
                max_new_nodes: Some(2048),
            },
            || false,
        )
        .unwrap()
        .report;
    assert_eq!(report.paths.len(), 1);
    for allocation in &report.allocations {
        assert!(search.node(allocation.parent).unwrap().opening_complete());
    }
    let predicted_new = evaluate(search, model);
    let selected = search.last_linoo_selection().unwrap();
    let path = &report.paths[0];
    let record = witness(search, path, variant);
    let achieved = path.terminal_value.unwrap().score.get();
    let path_nodes: Vec<_> = std::iter::once(path.initial.parent)
        .chain(std::iter::once(path.initial.child))
        .chain(path.edges.iter().map(|e| e.child))
        .filter(|h| !search.node(*h).unwrap().state().is_terminal())
        .collect();
    let stride = path_nodes.len().div_ceil(MAX_SAMPLES).max(1);
    let samples: Vec<_> = path_nodes
        .iter()
        .step_by(stride)
        .take(MAX_SAMPLES)
        .map(|h| {
            let node = search.node(*h).unwrap();
            Sample {
                features: features(node.state()),
                remaining: achieved - node.state().move_count() as f64,
            }
        })
        .collect();
    let root_before = search
        .node(search.root())
        .unwrap()
        .effective_value()
        .unwrap()
        .score
        .get();
    let (loss_before, loss_after) = model.fit(&samples);
    let generation = search.set_evaluator_for_future().unwrap();
    assert_eq!(
        root_before,
        search
            .node(search.root())
            .unwrap()
            .effective_value()
            .unwrap()
            .score
            .get()
    );
    let batch = search
        .request_reevaluation(ReevaluationScope::Frontier, REFRESH_LIMIT)
        .unwrap()
        .unwrap();
    let old: Vec<_> = batch
        .tickets
        .iter()
        .map(|t| {
            (
                t.node(),
                search.node(t.node()).unwrap().effective_candidate(),
            )
        })
        .collect();
    let reevaluated = evaluate(search, model);
    let changed_priorities = old
        .iter()
        .filter(|(h, v)| search.node(*h).unwrap().effective_candidate() != *v)
        .count();
    Round {
        generation,
        selected: selected.node.index(),
        depth: selected.depth,
        predicted_new,
        reevaluated,
        samples: samples.len(),
        loss_before,
        loss_after,
        root_before,
        root_after: search
            .node(search.root())
            .unwrap()
            .effective_value()
            .unwrap()
            .score
            .get(),
        changed_priorities,
        nodes: search.node_count(),
        edges: search.edge_count(),
        record,
    }
}

/// Small example-owned envelope: model coefficients + generation + native snapshot.
/// This is not a generic application durability or model-authentication format.
pub fn save(search: &Search<Morpion>, model: LinearModel) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    out.extend(search.evaluator_generation().to_le_bytes());
    for weight in model.weights {
        assert!(weight.is_finite());
        out.extend(weight.to_le_bytes());
    }
    out.extend(search.snapshot(crate::morpion::PROFILE).unwrap());
    out
}
pub fn restore(bytes: &[u8]) -> Result<(Search<Morpion>, LinearModel), Box<dyn Error>> {
    if bytes.len() < 40 || &bytes[..8] != MAGIC {
        return Err("invalid learning example envelope".into());
    }
    let generation = u64::from_le_bytes(bytes[8..16].try_into()?);
    let mut weights = [0.0; 3];
    for (weight, part) in weights.iter_mut().zip(bytes[16..40].as_chunks::<8>().0) {
        *weight = f64::from_le_bytes(*part);
        if !weight.is_finite() {
            return Err("nonfinite model weight".into());
        }
    }
    let game = Morpion::new(CoordinateMode::Canonical, ActionMode::Representatives);
    let search = Search::restore(
        game,
        &bytes[40..],
        crate::morpion::profile(),
        Limits::default(),
    )?;
    if search.evaluator_generation() != generation {
        return Err("model/graph generation mismatch".into());
    }
    Ok((search, LinearModel { weights }))
}

/// Causal control: identical graph/streams, rotated child predictions, changed parent.
/// The deliberately supplied scores are a test intervention, not fitted targets.
pub fn selection_control(variant: Variant) -> (u32, u32) {
    let mut changed = fresh(variant);
    changed
        .advance(
            Selection::Node(changed.root()),
            Budget {
                max_edges: 2048,
                admission: Admission::Complete,
            },
        )
        .unwrap();
    changed.evaluate_pending(|_, _| 1.0).unwrap();
    let (mut original, _) = restore(&save(&changed, LinearModel::default())).unwrap();
    original
        .advance(
            Selection::Linoo,
            Budget {
                max_edges: 2048,
                admission: Admission::Complete,
            },
        )
        .unwrap();
    let before = original.last_linoo_selection().unwrap();
    let handles: Vec<NodeHandle> = changed
        .child_edges(changed.root())
        .unwrap()
        .map(|e| e.child)
        .collect();
    assert!(handles.len() > 1);
    changed.set_evaluator_for_future().unwrap();
    let batch = changed
        .request_reevaluation(ReevaluationScope::Nodes(&handles), handles.len())
        .unwrap()
        .unwrap();
    let n = handles.len();
    // Initial ties are in creation order; rotate that exact ranking by one.
    let scores = (0..n).map(|i| 100.0 + (n - ((i + n - 1) % n)) as f64);
    changed.apply(batch.response(scores).unwrap()).unwrap();
    changed
        .advance(
            Selection::Linoo,
            Budget {
                max_edges: 2048,
                admission: Admission::Complete,
            },
        )
        .unwrap();
    let after = changed.last_linoo_selection().unwrap();
    assert_eq!((before.depth, before.rank), (after.depth, after.rank));
    assert_ne!(before.node.index(), after.node.index());
    (before.node.index(), after.node.index())
}
