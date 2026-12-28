//! Bounded Integer Bootstrap consumer over the existing generic search engine.
//! Atomheart owns integer moves; this recipe adds accumulated steps to state
//! identity and maximizes their negative terminal total. Python owns prediction,
//! depth scaling, training, acceptance, and the optional recommendation RNG.
use anemone::recovery::RecoveryProfile;
use anemone::{
    Admission, Budget, EvaluationBatch, Limits, NodeHandle, Objective, Search, Selection,
};
use atomheart::integer_reduction::{Action, IllegalAction, IntegerReduction, ReachedOne, State};
use serde_json::{Value as J, json};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use valanga::{Game, Solo, StateCodec, Status, Transition};

const PROFILE: &str = "integer-total-steps-v1:deterministic-best-v1";
const MAGIC: &[u8; 8] = b"ANINT001";
const MAX_SNAPSHOT: usize = 4 * 1024 * 1024;
const LIMITS: Limits = Limits {
    nodes: 512,
    edges: 256,
};
static EPOCH: AtomicU64 = AtomicU64::new(1);

fn error(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}
fn fresh_epoch(session: &str) -> Result<String, String> {
    if session.is_empty() || session.len() > 128 {
        return Err("invalid session namespace".into());
    }
    Ok(format!(
        "integer:{}:{}",
        session,
        EPOCH.fetch_add(1, Ordering::Relaxed)
    ))
}

#[derive(Debug, Clone, Copy)]
struct Position {
    inner: State,
    steps: u64,
}
struct GameWithSteps;
impl Game for GameWithSteps {
    type State = Position;
    type Action = Action;
    type Key = (u64, u64);
    type Player = Solo;
    type Outcome = ReachedOne;
    type Error = IllegalAction;
    fn identity(&self, state: &Position) -> Self::Key {
        (state.inner.value(), state.steps)
    }
    fn legal_actions(&self, state: &Position, out: &mut Vec<Action>) -> Result<(), IllegalAction> {
        IntegerReduction.legal_actions(&state.inner, out)
    }
    fn status(&self, state: &Position) -> Status<Solo, ReachedOne> {
        IntegerReduction.status(&state.inner)
    }
    fn transition(
        &self,
        state: &Position,
        action: &Action,
    ) -> Result<Transition<Position>, IllegalAction> {
        Ok(Transition {
            state: Position {
                inner: IntegerReduction.transition(&state.inner, action)?.state,
                steps: state.steps.checked_add(1).ok_or(IllegalAction)?,
            },
        })
    }
}
impl StateCodec for GameWithSteps {
    type DecodeError = IllegalAction;
    fn codec_id(&self) -> &'static str {
        "atomheart/integer-reduction/value-total-steps/u64/v1"
    }
    fn encode_state(&self, state: &Position) -> Vec<u8> {
        self.encode_identity(&self.identity(state))
    }
    fn decode_state(&self, bytes: &[u8]) -> Result<Position, IllegalAction> {
        if bytes.len() != 16 {
            return Err(IllegalAction);
        }
        Ok(Position {
            inner: State::new(u64::from_le_bytes(
                bytes[..8].try_into().map_err(|_| IllegalAction)?,
            ))?,
            steps: u64::from_le_bytes(bytes[8..].try_into().map_err(|_| IllegalAction)?),
        })
    }
    fn encode_identity(&self, &(value, steps): &Self::Key) -> Vec<u8> {
        [value.to_le_bytes(), steps.to_le_bytes()].concat()
    }
    fn encode_action(&self, action: &Action) -> Vec<u8> {
        IntegerReduction.encode_action(action)
    }
}
fn terminal(state: &Position, _: &ReachedOne) -> f64 {
    -(state.steps as f64)
}

pub struct Request {
    pub token: String,
    pub nodes: Vec<u32>,
    pub states: Vec<(u64, u64)>,
    pub depths: Vec<u32>,
    pub generation: u64,
}

pub struct Session {
    search: Search<GameWithSteps>,
    epoch: String,
    issued: Option<(String, EvaluationBatch)>,
    next_request: u64,
    // Python stamps terminal births with its current evaluator generation even
    // though no prediction occurs. This immutable consumer annotation preserves
    // that export convention without changing core terminal prediction semantics.
    terminal_generations: BTreeMap<u32, u64>,
}
impl Session {
    pub fn new(root: u64, steps: u64, session: &str) -> Result<Self, String> {
        let search = Search::with_limits(
            GameWithSteps,
            Position {
                inner: State::new(root).map_err(error)?,
                steps,
            },
            terminal,
            LIMITS,
        )
        .map_err(error)?;
        let mut result = Self {
            search,
            epoch: fresh_epoch(session)?,
            issued: None,
            next_request: 0,
            terminal_generations: BTreeMap::new(),
        };
        result.record_terminal_births(0);
        Ok(result)
    }
    fn settled(&self) -> Result<(), String> {
        if self.search.pending_evaluation_ref().is_some() {
            return Err("unresolved Integer evaluation".into());
        }
        Ok(())
    }
    fn handle(&self, id: u32) -> Result<NodeHandle, String> {
        // Slice-backed nth does not visit preceding graph nodes.
        self.search
            .nodes()
            .nth(id as usize)
            .map(|(h, _)| h)
            .ok_or_else(|| "unknown Integer node".into())
    }
    fn record_terminal_births(&mut self, start: usize) {
        for (h, node) in self.search.nodes().skip(start) {
            if matches!(node.status(), Status::Terminal(_)) {
                self.terminal_generations
                    .insert(h.index(), self.search.evaluator_generation());
            }
        }
    }
    pub fn request(&mut self) -> Result<Option<Request>, String> {
        let Some(batch) = self.search.pending_evaluation() else {
            return Ok(None);
        };
        let token = if let Some((token, _)) = &self.issued {
            token.clone()
        } else {
            let nonce = self.next_request;
            self.next_request = nonce.checked_add(1).ok_or("request identity exhausted")?;
            format!(
                "{}:{}:{}:{}",
                self.epoch,
                batch.id(),
                self.search.evaluator_generation(),
                nonce
            )
        };
        let inputs = self.search.pending_inputs();
        let mut nodes = Vec::with_capacity(inputs.len());
        let mut states = Vec::with_capacity(inputs.len());
        let mut depths = Vec::with_capacity(inputs.len());
        for input in inputs {
            nodes.push(input.ticket.node().index());
            states.push((input.state.inner.value(), input.state.steps));
            depths.push(input.depth);
        }
        self.issued = Some((token.clone(), batch));
        Ok(Some(Request {
            token,
            nodes,
            states,
            depths,
            generation: self.search.evaluator_generation(),
        }))
    }
    /// Values are already depth-scaled binary64 operands; never scale twice.
    pub fn apply(&mut self, token: &str, scores: &[f64], nodes: &[u32]) -> Result<(), String> {
        let (expected, batch) = self.issued.as_ref().ok_or("no issued Integer request")?;
        if token != expected
            || scores.len() != nodes.len()
            || nodes
                .iter()
                .copied()
                .ne(batch.tickets.iter().map(|t| t.node().index()))
        {
            return Err("stale or malformed Integer response".into());
        }
        let response = batch.response(scores.iter().copied()).map_err(error)?;
        self.search.apply(response).map_err(error)?;
        self.issued = None;
        Ok(())
    }
    pub fn advance(&mut self) -> Result<J, String> {
        self.settled()?;
        let root = self.search.node(self.search.root()).map_err(error)?;
        if root.effective_value().is_some_and(|v| v.is_exact()) {
            return Err("Integer graph is already solved".into());
        }
        let nodes = self.search.node_count();
        let edges = self.search.edge_count();
        // Match Python TreeBranchLimit: reverse the complete Uniform proposal,
        // including parent order, within the remaining TOTAL 256-edge budget.
        self.search
            .advance(
                Selection::Uniform,
                Budget {
                    max_edges: 256_usize.saturating_sub(edges),
                    admission: Admission::TrimFromEnd,
                },
            )
            .map_err(error)?;
        self.record_terminal_births(nodes);
        Ok(
            json!({"new_nodes":self.search.node_count()-nodes, "new_edges":self.search.edge_count()-edges}),
        )
    }
    pub fn switch(&mut self) -> Result<u64, String> {
        self.settled()?;
        self.search.set_evaluator_for_future().map_err(error)
    }
    pub fn patch(
        &mut self,
        epoch: &str,
        generation: u64,
        nodes: &[u32],
        scores: &[f64],
    ) -> Result<(), String> {
        if epoch != self.epoch
            || nodes.is_empty()
            || nodes.len() > 512
            || nodes.len() != scores.len()
        {
            return Err("stale or malformed Integer patch".into());
        }
        let updates = nodes
            .iter()
            .zip(scores)
            .map(|(&id, &score)| Ok((self.handle(id)?, score)))
            .collect::<Result<Vec<_>, String>>()?;
        // Core validates the complete batch before writes, rejects exact effective
        // values, and propagates through every affected parent, including decreases.
        self.search
            .patch_estimates(generation, &updates)
            .map_err(error)
    }
    pub fn source(&self) -> Result<J, String> {
        self.settled()?;
        Ok(
            json!({"epoch":self.epoch,"generation":self.search.evaluator_generation(),"nodes":self.search.node_count(),"edges":self.search.edge_count()}),
        )
    }
    pub fn observe(&self, limit: usize) -> Result<J, String> {
        let source = self.source()?;
        if !(1..=512).contains(&limit) || self.search.node_count() > limit {
            return Err("Integer observation population exceeds bound".into());
        }
        let value = |v: Option<valanga::Value>| {
            v.map(|v|json!({"score":v.score.get(),"certainty":format!("{:?}",v.certainty).to_lowercase()}))
        };
        let edge = |e: anemone::EdgeView<'_, Action>| json!({"parent":e.parent.index(),"action":e.action.to_string(),"child":e.child.index()});
        let mut ordered = self.search.nodes().collect::<Vec<_>>();
        ordered.sort_by_key(|(h, n)| (n.depth(), h.index()));
        let nodes = ordered.into_iter().map(|(h,n)|{
            let source = if n.tree_value().is_some() && n.tree_value()==n.effective_value() {"tree_child"} else if n.effective_value().is_some() {"direct_self"} else {"none"};
            json!({"id":h.index(),"depth":n.depth(),"state":[n.state().inner.value(),n.state().steps],"direct":value(n.direct_value()),"tree":value(n.tree_value()),"effective":value(n.effective_value()),"effective_source":source,"terminal":matches!(n.status(),Status::Terminal(_)),"complete":n.opening_complete(),"prediction_revision":n.prediction_revision(),"direct_generation":n.evaluator_generation().or_else(||self.terminal_generations.get(&h.index()).copied()),"engine_generation":n.evaluator_generation(),"outgoing":self.search.child_edges(h).unwrap().map(edge).collect::<Vec<_>>(),"incoming":self.search.parent_edges(h).unwrap().map(edge).collect::<Vec<_>>()})
        }).collect::<Vec<_>>();
        Ok(json!({"source":source,"nodes":nodes}))
    }
    pub fn recommendation(&self) -> Result<String, String> {
        self.search
            .recommendation()
            .map_err(error)?
            .map(|r| r.action.to_string())
            .ok_or_else(|| "no child-backed Integer recommendation".into())
    }
    /// Deterministic complete continuation bytes; graph epoch/request nonce are
    /// public-handle fencing, not persistent scientific or search identities.
    pub fn snapshot(&self) -> Result<Vec<u8>, String> {
        let graph = self.search.snapshot(PROFILE).map_err(error)?;
        let metadata = serde_json::to_vec(&json!({"profile":PROFILE,"terminal_generations":self.terminal_generations.iter().map(|(&id,&generation)|[id as u64,generation]).collect::<Vec<_>>()})).map_err(error)?;
        if metadata.len() > 16384 || 12 + metadata.len() + graph.len() > MAX_SNAPSHOT {
            return Err("Integer snapshot exceeds bound".into());
        }
        let mut bytes = Vec::with_capacity(12 + metadata.len() + graph.len());
        bytes.extend(MAGIC);
        bytes.extend((metadata.len() as u32).to_le_bytes());
        bytes.extend(metadata);
        bytes.extend(graph);
        Ok(bytes)
    }
    pub fn restore(bytes: &[u8], session: &str) -> Result<Self, String> {
        if bytes.len() > MAX_SNAPSHOT || !bytes.starts_with(MAGIC) {
            return Err("invalid Integer snapshot envelope".into());
        }
        let length = u32::from_le_bytes(
            bytes
                .get(8..12)
                .ok_or("truncated Integer snapshot")?
                .try_into()
                .unwrap(),
        ) as usize;
        if length > 16384 {
            return Err("oversized Integer metadata".into());
        }
        let metadata: J = serde_json::from_slice(
            bytes
                .get(12..12 + length)
                .ok_or("truncated Integer metadata")?,
        )
        .map_err(error)?;
        if metadata["profile"] != PROFILE {
            return Err("incompatible Integer profile".into());
        }
        let search = Search::restore(
            GameWithSteps,
            &bytes[12 + length..],
            RecoveryProfile {
                id: PROFILE,
                terminal_score: terminal,
                objective: Objective::Maximize,
            },
            LIMITS,
        )
        .map_err(error)?;
        let stored = search.capacity_limits();
        if stored.nodes != LIMITS.nodes || stored.edges != LIMITS.edges {
            return Err("incompatible Integer capacities".into());
        }
        let annotations: Vec<(u32, u64)> =
            serde_json::from_value(metadata["terminal_generations"].clone()).map_err(error)?;
        let terminal_generations = annotations.iter().copied().collect::<BTreeMap<_, _>>();
        let terminals = search
            .nodes()
            .filter(|(_, n)| matches!(n.status(), Status::Terminal(_)))
            .map(|(h, _)| h.index())
            .collect::<Vec<_>>();
        if terminal_generations.len() != annotations.len()
            || terminal_generations.keys().copied().ne(terminals)
            || terminal_generations
                .values()
                .any(|&g| g > search.evaluator_generation())
        {
            return Err("invalid Integer terminal birth generations".into());
        }
        Ok(Self {
            search,
            epoch: fresh_epoch(session)?,
            issued: None,
            next_request: 0,
            terminal_generations,
        })
    }
}
