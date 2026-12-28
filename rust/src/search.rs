mod observations;
pub use observations::EvaluationInput;
mod evaluation;
pub use evaluation::{EstimatePolicy, ReevaluationScope};
mod linoo;
pub mod randomness;
pub mod recovery;
mod rollout;
use crate::{Objective, ProvenOutcome, Side};
pub use linoo::{CandidateSource, CandidateValue, DepthCounts, DepthPolicy, LinooReport};
use linoo::{Proposal, Stochastic};
use randomness::RandomError;
pub use rollout::*;
use std::{
    cmp::{Ordering, Reverse},
    collections::{BTreeSet, HashMap},
    error::Error,
    fmt,
    sync::atomic::{AtomicU64, Ordering as AtomicOrdering},
};
use valanga::{Certainty, Game, Score, Status, Value};

static NEXT_GRAPH: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct NodeId(u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EdgeId(u32);

/// A checked external handle. IDs from another search are never accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct NodeHandle {
    graph: u64,
    id: NodeId,
}
impl NodeHandle {
    pub fn index(self) -> u32 {
        self.id.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    /// Python TreeBranchLimit: take the last instructions, in reverse order.
    TrimFromEnd,
    /// Preserve proposal order; refuse the entire batch if it does not fit.
    Complete,
}

#[derive(Debug, Clone, Copy)]
pub struct Budget {
    pub max_edges: usize,
    pub admission: Admission,
}

#[derive(Debug, Clone, Copy)]
pub enum Selection {
    /// Python Uniform's whole-depth proposal, objective priority then creation order.
    Uniform,
    /// Explicit node opening; useful to drive a controlled mathematical fixture.
    Node(NodeHandle),
    /// Configured single-agent depth/Zipf policy, with transactional selection.
    Linoo,
}

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub nodes: u32,
    pub edges: u32,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            nodes: u32::MAX,
            edges: u32::MAX,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Progress {
    pub new_nodes: usize,
    pub new_edges: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    TerminalRoot,
    ExactRoot,
    Budget,
    NoEligibleOpening,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ticket {
    node: NodeHandle,
    revision: u64,
    generation: u64,
}
impl Ticket {
    pub fn node(self) -> NodeHandle {
        self.node
    }
    pub fn generation(self) -> u64 {
        self.generation
    }
    /// Direct-prediction revision observed when this request was issued.
    pub fn revision(self) -> u64 {
        self.revision
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvaluationBatch {
    id: u64,
    pub tickets: Vec<Ticket>,
}
impl EvaluationBatch {
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn response(
        &self,
        scores: impl IntoIterator<Item = f64>,
    ) -> Result<EvaluationResponse, ResponseLengthError> {
        let mut scores = scores.into_iter();
        let mut predictions = Vec::with_capacity(self.tickets.len());
        for &ticket in &self.tickets {
            predictions.push(Prediction {
                ticket,
                score: scores.next().ok_or(ResponseLengthError)?,
            });
        }
        if scores.next().is_some() {
            return Err(ResponseLengthError);
        }
        Ok(EvaluationResponse {
            batch_id: self.id,
            predictions,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResponseLengthError;
impl fmt::Display for ResponseLengthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("one score per ordered ticket is required")
    }
}
impl Error for ResponseLengthError {}

#[derive(Debug, Clone)]
pub struct Prediction {
    pub ticket: Ticket,
    pub score: f64,
}
#[derive(Debug, Clone)]
pub struct EvaluationResponse {
    pub batch_id: u64,
    pub predictions: Vec<Prediction>,
}

#[derive(Debug, Clone)]
pub enum Step {
    NeedEvaluation(EvaluationBatch),
    Settled(Progress),
    Finished(FinishReason),
}

#[derive(Debug, PartialEq, Eq)]
pub enum SearchError<E> {
    Game(E),
    Capacity,
    InvalidGame(&'static str),
    ForeignNode,
    AwaitingEvaluation,
    NoPendingEvaluation,
    InvalidPrediction,
    StaleEvaluator,
    ExactValue,
    DuplicateNode,
    InitialBatchRefused,
    InitialResourceRefused,
    UnsupportedPolicy,
    UnconfiguredPolicy,
    Random(RandomError),
}
impl<E: fmt::Debug> fmt::Display for SearchError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "search error: {self:?}")
    }
}
impl<E: Error + 'static> Error for SearchError<E> {}

pub struct Node<G: Game> {
    state: G::State,
    status: Status<G::Player, G::Outcome>,
    depth: u32,
    actions: Vec<G::Action>,
    branches: Vec<Option<EdgeId>>,
    outgoing: Vec<EdgeId>,
    incoming: Vec<EdgeId>,
    direct: Option<Value>,
    tree: Option<Value>,
    effective: Option<Value>,
    outcome: Option<ProvenOutcome>,
    best: Option<EdgeId>,
    best_child_pv_revision: u64,
    pv_revision: u64,
    prediction_revision: u64,
    evaluator_generation: Option<u64>,
}
impl<G: Game> Node<G> {
    /// Proven winner/draw evidence, separate from the numeric value.
    pub fn proven_outcome(&self) -> Option<ProvenOutcome> {
        self.outcome
    }
    /// Legal actions in the stable game order, including already opened actions.
    pub fn actions(&self) -> &[G::Action] {
        &self.actions
    }
    pub fn state(&self) -> &G::State {
        &self.state
    }
    pub fn status(&self) -> &Status<G::Player, G::Outcome> {
        &self.status
    }
    pub fn depth(&self) -> u32 {
        self.depth
    }
    pub fn direct_value(&self) -> Option<Value> {
        self.direct
    }
    pub fn tree_value(&self) -> Option<Value> {
        self.tree
    }
    pub fn effective_value(&self) -> Option<Value> {
        self.effective
    }
    pub fn evaluator_generation(&self) -> Option<u64> {
        self.evaluator_generation
    }
    /// Revision of the direct prediction, independent of backup/PV changes.
    pub fn prediction_revision(&self) -> u64 {
        self.prediction_revision
    }
    pub fn opening_complete(&self) -> bool {
        self.outgoing.len() == self.actions.len()
    }
    pub fn incoming_count(&self) -> usize {
        self.incoming.len()
    }
    pub fn outgoing_count(&self) -> usize {
        self.outgoing.len()
    }
    /// Equality-change token, not a monotone counter; wraps after `u64::MAX`.
    pub fn pv_revision(&self) -> u64 {
        self.pv_revision
    }
}

struct Edge {
    parent: NodeId,
    child: NodeId,
    action: usize,
}
pub struct EdgeView<'a, A> {
    pub parent: NodeHandle,
    pub child: NodeHandle,
    pub action: &'a A,
}
pub struct Recommendation<'a, A> {
    pub action: &'a A,
    pub child: NodeHandle,
    pub value: Value,
}
struct Pending {
    batch: EvaluationBatch,
    dirty: Vec<NodeId>,
    progress: Progress,
}

struct Opening {
    parents: Vec<NodeId>,
    instructions: Vec<(NodeId, usize)>,
    linoo: Option<Proposal>,
    uniform: bool,
}
struct Mutation {
    requests: Vec<NodeId>,
    dirty: Vec<NodeId>,
    progress: Progress,
    first_edge: usize,
}
impl Mutation {
    fn absorb(&mut self, other: Self) {
        self.requests.extend(other.requests);
        self.dirty.extend(other.dirty);
        self.progress.new_nodes += other.progress.new_nodes;
        self.progress.new_edges += other.progress.new_edges;
    }
}

/// One graph owner; no state clones, reference-counted nodes or neural dependency.
pub struct Search<G: Game> {
    game: G,
    terminal_score: fn(&G::State, &G::Outcome) -> f64,
    objective: Objective<G::Player, G::Outcome>,
    graph: u64,
    nodes: Vec<Node<G>>,
    edges: Vec<Edge>,
    lookup: HashMap<(u32, G::Key), NodeId>,
    layers: Vec<Vec<NodeId>>,
    uniform_depth: usize,
    generation: u64,
    next_batch: u64,
    pending: Option<Pending>,
    limits: Limits,
    stochastic: Option<Stochastic>,
}

impl<G: Game> Search<G> {
    pub fn new(
        game: G,
        root: G::State,
        terminal_score: fn(&G::State, &G::Outcome) -> f64,
    ) -> Result<Self, SearchError<G::Error>> {
        Self::with_limits(game, root, terminal_score, Limits::default())
    }

    pub fn with_limits(
        game: G,
        root: G::State,
        terminal_score: fn(&G::State, &G::Outcome) -> f64,
        limits: Limits,
    ) -> Result<Self, SearchError<G::Error>> {
        Self::with_objective_and_limits(game, root, terminal_score, Objective::Maximize, limits)
    }

    pub fn with_objective(
        game: G,
        root: G::State,
        terminal_score: fn(&G::State, &G::Outcome) -> f64,
        objective: Objective<G::Player, G::Outcome>,
    ) -> Result<Self, SearchError<G::Error>> {
        Self::with_objective_and_limits(game, root, terminal_score, objective, Limits::default())
    }

    pub fn with_objective_and_limits(
        game: G,
        root: G::State,
        terminal_score: fn(&G::State, &G::Outcome) -> f64,
        objective: Objective<G::Player, G::Outcome>,
        limits: Limits,
    ) -> Result<Self, SearchError<G::Error>> {
        if limits.nodes == 0 {
            return Err(SearchError::Capacity);
        }
        let graph = NEXT_GRAPH
            .try_update(AtomicOrdering::Relaxed, AtomicOrdering::Relaxed, |n| {
                n.checked_add(1)
            })
            .map_err(|_| SearchError::Capacity)?;
        let key = game.identity(&root);
        let node = Self::make_node(&game, terminal_score, objective, root, 0)?;
        let unresolved = node.direct.is_none();
        let mut search = Self {
            game,
            terminal_score,
            objective,
            graph,
            nodes: vec![node],
            edges: vec![],
            lookup: HashMap::from([((0, key), NodeId(0))]),
            layers: vec![vec![NodeId(0)]],
            uniform_depth: 0,
            generation: 0,
            next_batch: 1,
            pending: None,
            limits,
            stochastic: None,
        };
        if unresolved {
            search.set_pending(vec![NodeId(0)], vec![NodeId(0)], Progress::default());
        }
        Ok(search)
    }

    fn make_node(
        game: &G,
        terminal_score: fn(&G::State, &G::Outcome) -> f64,
        objective: Objective<G::Player, G::Outcome>,
        state: G::State,
        depth: u32,
    ) -> Result<Node<G>, SearchError<G::Error>> {
        let status = game.status(&state);
        let mut actions = Vec::new();
        game.legal_actions(&state, &mut actions)
            .map_err(SearchError::Game)?;
        if actions.iter().collect::<BTreeSet<_>>().len() != actions.len() {
            return Err(SearchError::InvalidGame("duplicate legal action"));
        }
        let direct = match &status {
            Status::Terminal(outcome) => {
                if !actions.is_empty() {
                    return Err(SearchError::InvalidGame("terminal state has actions"));
                }
                Some(Value {
                    score: Score::new(terminal_score(&state, outcome))
                        .map_err(|_| SearchError::InvalidPrediction)?,
                    certainty: Certainty::Terminal,
                })
            }
            Status::Active(_) => {
                if actions.is_empty() {
                    return Err(SearchError::InvalidGame("active state has no actions"));
                }
                None
            }
        };
        let outcome = match &status {
            Status::Terminal(result) => objective.proof(result),
            _ => None,
        };
        Ok(Node {
            outcome,
            state,
            status,
            depth,
            branches: vec![None; actions.len()],
            actions,
            outgoing: vec![],
            incoming: vec![],
            direct,
            tree: None,
            effective: direct,
            best: None,
            best_child_pv_revision: 0,
            pv_revision: 0,
            prediction_revision: 0,
            evaluator_generation: None,
        })
    }

    fn handle(&self, id: NodeId) -> NodeHandle {
        NodeHandle {
            graph: self.graph,
            id,
        }
    }
    fn checked(&self, handle: NodeHandle) -> Result<NodeId, SearchError<G::Error>> {
        if handle.graph != self.graph || handle.id.0 as usize >= self.nodes.len() {
            return Err(SearchError::ForeignNode);
        }
        Ok(handle.id)
    }
    pub fn root(&self) -> NodeHandle {
        self.handle(NodeId(0))
    }
    pub fn node(&self, handle: NodeHandle) -> Result<&Node<G>, SearchError<G::Error>> {
        Ok(&self.nodes[self.checked(handle)?.0 as usize])
    }
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
    /// Configured graph capacity, including the limits retained by a snapshot.
    pub fn capacity_limits(&self) -> Limits {
        self.limits
    }
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }
    pub fn uniform_depth(&self) -> usize {
        self.uniform_depth
    }
    pub fn evaluator_generation(&self) -> u64 {
        self.generation
    }
    pub fn game(&self) -> &G {
        &self.game
    }
    pub fn find(&self, depth: u32, key: G::Key) -> Option<NodeHandle> {
        self.lookup.get(&(depth, key)).map(|&id| self.handle(id))
    }
    pub fn nodes(&self) -> impl Iterator<Item = (NodeHandle, &Node<G>)> {
        self.nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (self.handle(NodeId(i as u32)), n))
    }
    pub fn edges(&self) -> impl Iterator<Item = EdgeView<'_, G::Action>> {
        self.edges.iter().map(|e| self.edge_view(e))
    }
    fn edge_view(&self, edge: &Edge) -> EdgeView<'_, G::Action> {
        EdgeView {
            parent: self.handle(edge.parent),
            child: self.handle(edge.child),
            action: &self.nodes[edge.parent.0 as usize].actions[edge.action],
        }
    }
    pub fn pending_evaluation(&self) -> Option<EvaluationBatch> {
        self.pending.as_ref().map(|p| p.batch.clone())
    }

    fn set_pending(&mut self, requests: Vec<NodeId>, dirty: Vec<NodeId>, progress: Progress) {
        let tickets = requests
            .into_iter()
            .map(|id| Ticket {
                node: self.handle(id),
                revision: self.nodes[id.0 as usize].prediction_revision,
                generation: self.generation,
            })
            .collect();
        let batch = EvaluationBatch {
            id: self.next_batch,
            tickets,
        };
        self.next_batch += 1; // capacity checked before every caller mutates topology
        self.pending = Some(Pending {
            batch,
            dirty,
            progress,
        });
    }

    /// Native callback adapter; the callback supplies raw profile scores in order.
    pub fn evaluate_pending(
        &mut self,
        mut evaluate: impl FnMut(&G::State, u32) -> f64,
    ) -> Result<Option<Progress>, SearchError<G::Error>> {
        let Some(batch) = self.pending_evaluation_ref() else {
            return Ok(None);
        };
        let response = batch
            .response(
                self.pending_inputs()
                    .map(|input| evaluate(input.state, input.depth)),
            )
            .map_err(|_| SearchError::InvalidPrediction)?;
        self.apply(response).map(Some)
    }

    /// Atomic validation precedes all writes. Invalid responses remain retryable.
    pub fn apply(
        &mut self,
        response: EvaluationResponse,
    ) -> Result<Progress, SearchError<G::Error>> {
        let pending = self
            .pending
            .as_ref()
            .ok_or(SearchError::NoPendingEvaluation)?;
        if response.batch_id != pending.batch.id
            || response.predictions.len() != pending.batch.tickets.len()
        {
            return Err(SearchError::InvalidPrediction);
        }
        let mut staged = Vec::with_capacity(response.predictions.len());
        for (prediction, expected) in response.predictions.iter().zip(&pending.batch.tickets) {
            if prediction.ticket != *expected
                || expected.generation != self.generation
                || self.nodes[expected.node.id.0 as usize].prediction_revision != expected.revision
            {
                return Err(SearchError::InvalidPrediction);
            }
            if expected.revision == u64::MAX {
                return Err(SearchError::Capacity);
            }
            staged.push((
                expected.node.id,
                Score::new(prediction.score).map_err(|_| SearchError::InvalidPrediction)?,
            ));
        }
        for (id, score) in staged {
            self.install_estimate(id, score);
        }
        let pending = self.pending.take().expect("validated pending batch");
        self.propagate(pending.dirty);
        Ok(pending.progress)
    }

    fn install_estimate(&mut self, id: NodeId, score: Score) {
        let node = &mut self.nodes[id.0 as usize];
        node.direct = Some(Value {
            score,
            certainty: Certainty::Estimate,
        });
        node.prediction_revision += 1;
        node.evaluator_generation = Some(self.generation);
    }

    /// Existing values retain provenance. Pending unresolved requests are reissued.
    pub fn set_evaluator_for_future(&mut self) -> Result<u64, SearchError<G::Error>> {
        let generation = self
            .generation
            .checked_add(1)
            .ok_or(SearchError::Capacity)?;
        if self.pending.is_some() && self.next_batch == u64::MAX {
            return Err(SearchError::Capacity);
        }
        self.generation = generation;
        if let Some(pending) = self.pending.take() {
            let requests = pending.batch.tickets.iter().map(|t| t.node.id).collect();
            self.set_pending(requests, pending.dirty, pending.progress);
        }
        Ok(generation)
    }

    /// Explicit estimate patch, not a way to revoke terminal or forced evidence.
    pub fn patch_estimates(
        &mut self,
        generation: u64,
        updates: &[(NodeHandle, f64)],
    ) -> Result<(), SearchError<G::Error>> {
        self.patch_estimates_with_policy(generation, updates, EstimatePolicy::ProtectExactEffective)
    }

    /// Refresh direct predictions under an explicit proof-preserving consumer policy.
    /// Equal scores still advance the direct prediction revision and generation.
    pub fn patch_estimates_with_policy(
        &mut self,
        generation: u64,
        updates: &[(NodeHandle, f64)],
        policy: EstimatePolicy,
    ) -> Result<(), SearchError<G::Error>> {
        if self.pending.is_some() {
            return Err(SearchError::AwaitingEvaluation);
        }
        if generation != self.generation {
            return Err(SearchError::StaleEvaluator);
        }
        let mut seen = BTreeSet::new();
        let mut staged = Vec::with_capacity(updates.len());
        for &(handle, score) in updates {
            let id = self.checked(handle)?;
            if !seen.insert(id) {
                return Err(SearchError::DuplicateNode);
            }
            let node = &self.nodes[id.0 as usize];
            if !policy.permits(node) {
                return Err(SearchError::ExactValue);
            }
            if node.prediction_revision == u64::MAX {
                return Err(SearchError::Capacity);
            }
            staged.push((
                id,
                Score::new(score).map_err(|_| SearchError::InvalidPrediction)?,
            ));
        }
        for &(id, score) in &staged {
            self.install_estimate(id, score);
        }
        self.propagate(staged.iter().map(|(id, _)| *id).collect());
        Ok(())
    }

    fn step_finished(
        &self,
        selection: Selection,
    ) -> Result<Option<FinishReason>, SearchError<G::Error>> {
        if let Selection::Node(handle) = selection {
            self.checked(handle)?;
        }
        if self.pending.is_some() {
            return Err(SearchError::AwaitingEvaluation);
        }
        if matches!(self.nodes[0].status, Status::Terminal(_)) {
            return Ok(Some(FinishReason::TerminalRoot));
        }
        if self.nodes[0].effective.is_some_and(Value::is_exact) {
            return Ok(Some(FinishReason::ExactRoot));
        }
        Ok(None)
    }
    fn opening_proposal(
        &self,
        selection: Selection,
        budget: Budget,
    ) -> Result<Opening, SearchError<G::Error>> {
        let linoo = if matches!(selection, Selection::Linoo) {
            self.propose_linoo()?
        } else {
            None
        };
        let mut parents = match selection {
            Selection::Node(handle) => vec![handle.id],
            Selection::Uniform => self
                .layers
                .get(self.uniform_depth)
                .cloned()
                .unwrap_or_default(),
            Selection::Linoo => linoo
                .as_ref()
                .map(|p| vec![p.report.node.id])
                .unwrap_or_default(),
        };
        parents.retain(|id| {
            !self.nodes[id.0 as usize]
                .effective
                .is_some_and(Value::is_exact)
        });
        if matches!(selection, Selection::Uniform) {
            let root_side = match &self.nodes[0].status {
                Status::Active(player) => self.objective.side(player),
                _ => Side::Max,
            };
            parents.sort_by(|a, b| {
                let order = self.nodes[a.0 as usize]
                    .effective
                    .unwrap()
                    .score
                    .get()
                    .total_cmp(&self.nodes[b.0 as usize].effective.unwrap().score.get());
                if matches!(self.objective, Objective::Minimax { .. }) && root_side == Side::Max {
                    order.reverse()
                } else {
                    order
                }
            });
        }
        let mut instructions = Vec::new();
        for &parent in &parents {
            for (action, branch) in self.nodes[parent.0 as usize].branches.iter().enumerate() {
                if branch.is_none() {
                    instructions.push((parent, action));
                }
            }
        }
        match budget.admission {
            Admission::Complete if instructions.len() > budget.max_edges => {
                return Err(SearchError::InitialBatchRefused);
            }
            Admission::TrimFromEnd => {
                instructions.reverse();
                instructions.truncate(budget.max_edges);
            }
            _ => {}
        }
        Ok(Opening {
            instructions,
            parents,
            linoo,
            uniform: matches!(selection, Selection::Uniform),
        })
    }
    pub fn advance(
        &mut self,
        selection: Selection,
        budget: Budget,
    ) -> Result<Step, SearchError<G::Error>> {
        if let Some(reason) = self.step_finished(selection)? {
            return Ok(Step::Finished(reason));
        }
        if budget.max_edges == 0 && budget.admission == Admission::TrimFromEnd {
            return Ok(Step::Finished(FinishReason::Budget));
        }
        let opening = self.opening_proposal(selection, budget)?;
        if opening.instructions.is_empty() {
            return Ok(Step::Finished(FinishReason::NoEligibleOpening));
        }
        let mutation = self.materialize(opening.instructions)?;
        self.commit_linoo(opening.linoo);
        if opening.uniform {
            self.uniform_depth += 1;
        }
        Ok(self.settle(mutation))
    }
    fn settle(&mut self, mutation: Mutation) -> Step {
        if mutation.requests.is_empty() {
            self.propagate(mutation.dirty);
            Step::Settled(mutation.progress)
        } else {
            self.set_pending(mutation.requests, mutation.dirty, mutation.progress);
            Step::NeedEvaluation(self.pending_evaluation().unwrap())
        }
    }

    fn materialize(
        &mut self,
        instructions: Vec<(NodeId, usize)>,
    ) -> Result<Mutation, SearchError<G::Error>> {
        if self
            .edges
            .len()
            .checked_add(instructions.len())
            .is_none_or(|n| n > self.limits.edges as usize)
            || self.next_batch == u64::MAX
        {
            return Err(SearchError::Capacity);
        }

        // Stage every fallible transition before mutating graph or selector state.
        // Only new states are retained; existing transpositions discard the result.
        let first_edge = self.edges.len();
        let mut fresh = Vec::new();
        let mut keys = HashMap::new();
        let mut plan = Vec::with_capacity(instructions.len());
        for (parent, action) in instructions {
            let parent_node = &self.nodes[parent.0 as usize];
            let depth = parent_node
                .depth
                .checked_add(1)
                .ok_or(SearchError::Capacity)?;
            let state = self
                .game
                .transition(&parent_node.state, &parent_node.actions[action])
                .map_err(SearchError::Game)?
                .state;
            let key = (depth, self.game.identity(&state));
            let child = if let Some(&id) = self.lookup.get(&key).or_else(|| keys.get(&key)) {
                id
            } else {
                let index = self
                    .nodes
                    .len()
                    .checked_add(fresh.len())
                    .ok_or(SearchError::Capacity)?;
                if index >= self.limits.nodes as usize {
                    return Err(SearchError::Capacity);
                }
                let id = NodeId(u32::try_from(index).map_err(|_| SearchError::Capacity)?);
                fresh.push(Self::make_node(
                    &self.game,
                    self.terminal_score,
                    self.objective,
                    state,
                    depth,
                )?);
                keys.insert(key, id);
                id
            };
            plan.push(Edge {
                parent,
                child,
                action,
            });
        }
        let progress = Progress {
            new_nodes: fresh.len(),
            new_edges: plan.len(),
        };
        let mut requests = Vec::new();
        let mut dirty = Vec::new();
        for node in fresh {
            let id = NodeId(self.nodes.len() as u32);
            if node.direct.is_none() {
                requests.push(id);
            }
            let depth = node.depth as usize;
            if self.layers.len() <= depth {
                self.layers.resize_with(depth + 1, Vec::new);
            }
            self.layers[depth].push(id);
            dirty.push(id);
            self.nodes.push(node);
        }
        self.lookup.extend(keys);
        for edge in plan {
            let id = EdgeId(self.edges.len() as u32);
            let parent = &mut self.nodes[edge.parent.0 as usize];
            parent.branches[edge.action] = Some(id);
            parent.outgoing.push(id);
            self.nodes[edge.child.0 as usize].incoming.push(id);
            dirty.push(edge.parent);
            self.edges.push(edge);
        }
        Ok(Mutation {
            requests,
            dirty,
            progress,
            first_edge,
        })
    }

    fn preferred(&self, left: EdgeId, right: EdgeId) -> Ordering {
        let (l, r) = (&self.edges[left.0 as usize], &self.edges[right.0 as usize]);
        let (ln, rn) = (
            &self.nodes[l.child.0 as usize],
            &self.nodes[r.child.0 as usize],
        );
        let side = match &self.nodes[l.parent.0 as usize].status {
            Status::Active(player) => self.objective.side(player),
            Status::Terminal(_) => Side::Max,
        };
        self.objective
            .compare(
                ln.effective.unwrap(),
                ln.outcome,
                rn.effective.unwrap(),
                rn.outcome,
                side,
            )
            .then_with(|| r.child.cmp(&l.child))
            .then_with(|| {
                self.nodes[r.parent.0 as usize].actions[r.action]
                    .cmp(&self.nodes[l.parent.0 as usize].actions[l.action])
            })
    }

    fn recompute(&mut self, id: NodeId) -> bool {
        #[cfg(test)]
        evaluation::RECOMPUTATIONS.with(|count| count.set(count.get() + 1));
        let node = &self.nodes[id.0 as usize];
        let best = node
            .outgoing
            .iter()
            .copied()
            .max_by(|&a, &b| self.preferred(a, b));
        let side = match &node.status {
            Status::Active(player) => self.objective.side(player),
            _ => Side::Max,
        };
        let selected_proof =
            best.and_then(|e| self.nodes[self.edges[e.0 as usize].child.0 as usize].outcome);
        let tree = best.map(|edge| {
            let score = self.nodes[self.edges[edge.0 as usize].child.0 as usize]
                .effective
                .unwrap()
                .score;
            let exact = selected_proof == Some(ProvenOutcome::Win(side))
                || (node.opening_complete()
                    && node.outgoing.iter().all(|e| {
                        self.nodes[self.edges[e.0 as usize].child.0 as usize]
                            .effective
                            .unwrap()
                            .is_exact()
                    }));
            Value {
                score,
                certainty: if exact {
                    Certainty::Forced
                } else {
                    Certainty::Estimate
                },
            }
        });
        let tree_proof = tree.filter(|v| v.is_exact()).and(selected_proof);
        let effective = match (node.direct, tree) {
            (Some(direct), Some(backed))
                if !node.opening_complete()
                    && self
                        .objective
                        .compare(direct, None, backed, tree_proof, side)
                        == Ordering::Greater =>
            {
                Some(direct)
            }
            (_, Some(backed)) => Some(backed),
            (direct, None) => direct,
        };
        let outcome = if matches!(node.status, Status::Terminal(_)) {
            node.outcome
        } else if effective.is_some_and(Value::is_exact) {
            tree_proof
        } else {
            None
        };
        let child_revision = best.map_or(0, |e| {
            self.nodes[self.edges[e.0 as usize].child.0 as usize].pv_revision
        });
        let pv_changed = best != node.best || child_revision != node.best_child_pv_revision;
        let changed = effective != node.effective
            || tree != node.tree
            || outcome != node.outcome
            || pv_changed;
        let node = &mut self.nodes[id.0 as usize];
        node.outcome = outcome;
        node.tree = tree;
        node.effective = effective;
        node.best = best;
        node.best_child_pv_revision = child_revision;
        if pv_changed {
            // Every changed child schedules every parent in this settled pass.
            // Equality tokens may therefore wrap: a parent cannot miss 2^64
            // changes between observations, and no arithmetic exhaustion exists.
            node.pv_revision = node.pv_revision.wrapping_add(1);
        }
        changed
    }

    fn propagate(&mut self, seeds: Vec<NodeId>) {
        let mut dirty = BTreeSet::new();
        for id in seeds {
            dirty.insert((Reverse(self.nodes[id.0 as usize].depth), id));
            for edge in &self.nodes[id.0 as usize].incoming {
                let parent = self.edges[edge.0 as usize].parent;
                dirty.insert((Reverse(self.nodes[parent.0 as usize].depth), parent));
            }
        }
        while let Some((_, id)) = dirty.pop_first() {
            let changed = self.recompute(id);
            self.sync_frontier(id);
            if changed {
                for edge in &self.nodes[id.0 as usize].incoming {
                    let parent = self.edges[edge.0 as usize].parent;
                    dirty.insert((Reverse(self.nodes[parent.0 as usize].depth), parent));
                }
            }
        }
    }

    pub fn recommendation(
        &self,
    ) -> Result<Option<Recommendation<'_, G::Action>>, SearchError<G::Error>> {
        if self.pending.is_some() {
            return Err(SearchError::AwaitingEvaluation);
        }
        Ok(self.nodes[0].best.map(|id| {
            let view = self.edge_view(&self.edges[id.0 as usize]);
            Recommendation {
                action: view.action,
                child: view.child,
                value: self.nodes[0].effective.unwrap(),
            }
        }))
    }

    /// Child-backed best path; an incomplete node's direct estimate may be higher.
    pub fn principal_variation(
        &self,
        start: NodeHandle,
    ) -> Result<Vec<&G::Action>, SearchError<G::Error>> {
        if self.pending.is_some() {
            return Err(SearchError::AwaitingEvaluation);
        }
        let mut id = self.checked(start)?;
        let mut result = Vec::new();
        while let Some(best) = self.nodes[id.0 as usize].best {
            let edge = &self.edges[best.0 as usize];
            result.push(&self.nodes[id.0 as usize].actions[edge.action]);
            id = edge.child;
        }
        Ok(result)
    }
}
