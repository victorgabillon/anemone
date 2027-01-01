//! Optional Morpion consumer. Core search, rules and numerical models keep their owners.
#[path = "morpion_entity_features.rs"]
mod entity;
#[path = "morpion_features.rs"]
mod features;
#[path = "evaluation_frames.rs"]
mod frames;
use anemone::randomness::{RandomDraw, RandomStream, RandomStreams};
use anemone::recovery::RecoveryProfile;
use anemone::{
    CandidateSource, DepthPolicy, EstimatePolicy, EvaluationBatch, Limits, Objective,
    ReevaluationScope, RolloutBudget, RolloutConfig, RolloutStop, Search, Selection,
};
use atomheart::morpion::{
    Action, ActionMode, CoordinateMode, Finished, Identity, Line, Morpion, MorpionError, State,
    Symmetry, Variant,
};
use serde_json::{Value as J, json};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use valanga::{Game, Solo, StateCodec, Status, Transition};

const PROFILE: &str = "native-consumer-v1";
static EPOCH: AtomicU64 = AtomicU64::new(1);
#[cfg(test)]
thread_local! {
    // Test-local work observation; absent from the optional production bridge.
    pub(crate) static OBSERVATION_ROWS: Cell<usize> = const { Cell::new(0) };
}
fn fresh_epoch(session: &str) -> Result<String, String> {
    if session.is_empty() || session.len() > 128 {
        return Err("invalid session namespace".into());
    }
    Ok(format!(
        "{}:{}",
        session,
        EPOCH.fetch_add(1, Ordering::Relaxed)
    ))
}
fn policy(name: &str) -> Result<EstimatePolicy, String> {
    match name {
        "effective" => Ok(EstimatePolicy::ProtectExactEffective),
        "estimated_direct" => Ok(EstimatePolicy::RefreshEstimatedDirect),
        _ => Err("unknown refresh policy".into()),
    }
}
fn policy_name(policy: EstimatePolicy) -> &'static str {
    match policy {
        EstimatePolicy::ProtectExactEffective => "effective",
        EstimatePolicy::RefreshEstimatedDirect => "estimated_direct",
    }
}
fn err(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}
fn terminal(_: &State, end: &Finished) -> f64 {
    end.moves as f64
}
const MAX_SNAPSHOT: usize = 256 * 1024 * 1024;
const ENVELOPE: &[u8; 8] = b"ANMCNS02";
fn capacities(config: &J) -> Result<(Limits, usize), String> {
    let bounded = |name: &str, default: u64, max: u64| -> Result<u64, String> {
        let n = if config[name].is_null() {
            default
        } else {
            config[name].as_u64().ok_or("invalid capacity")?
        };
        if n == 0 || n > max {
            return Err("capacity outside supported bounds".into());
        }
        Ok(n)
    };
    Ok((
        Limits {
            nodes: bounded("max_nodes", 10000, 100000)? as u32,
            edges: bounded("max_edges", 30000, 1000000)? as u32,
        },
        bounded("max_snapshot_bytes", 16 * 1024 * 1024, MAX_SNAPSHOT as u64)? as usize,
    ))
}

fn token_capacity(config: &J) -> Result<usize, String> {
    match config["max_tokens"].as_u64() {
        None if config["max_tokens"].is_null() => Ok(1536),
        Some(n) if (1..=1536).contains(&n) => Ok(n as usize),
        _ => Err("token capacity must be an integer in [1,1536]".into()),
    }
}

/// Timing stays in this optional game wrapper, never in the game/search libraries.
pub struct MeasuredGame {
    inner: Morpion,
    transition_s: Cell<f64>,
    legal_s: Cell<f64>,
    identity_s: Cell<f64>,
}
impl MeasuredGame {
    fn new() -> Self {
        Self {
            inner: Morpion::new(CoordinateMode::Canonical, ActionMode::Representatives),
            transition_s: Cell::new(0.0),
            legal_s: Cell::new(0.0),
            identity_s: Cell::new(0.0),
        }
    }
}
impl Game for MeasuredGame {
    type State = State;
    type Action = Action;
    type Key = Identity;
    type Player = Solo;
    type Outcome = Finished;
    type Error = MorpionError;
    fn identity(&self, s: &State) -> Identity {
        let t = Instant::now();
        let r = self.inner.identity(s);
        self.identity_s
            .set(self.identity_s.get() + t.elapsed().as_secs_f64());
        r
    }
    fn legal_actions(&self, s: &State, out: &mut Vec<Action>) -> Result<(), MorpionError> {
        let t = Instant::now();
        let r = self.inner.legal_actions(s, out);
        self.legal_s
            .set(self.legal_s.get() + t.elapsed().as_secs_f64());
        r
    }
    fn status(&self, s: &State) -> Status<Solo, Finished> {
        self.inner.status(s)
    }
    fn transition(&self, s: &State, a: &Action) -> Result<Transition<State>, MorpionError> {
        let t = Instant::now();
        let r = self.inner.transition(s, a);
        self.transition_s
            .set(self.transition_s.get() + t.elapsed().as_secs_f64());
        r
    }
}
impl StateCodec for MeasuredGame {
    type DecodeError = MorpionError;
    fn codec_id(&self) -> &'static str {
        self.inner.codec_id()
    }
    fn encode_state(&self, s: &State) -> Vec<u8> {
        self.inner.encode_state(s)
    }
    fn decode_state(&self, b: &[u8]) -> Result<State, MorpionError> {
        self.inner.decode_state(b)
    }
    fn encode_identity(&self, k: &Identity) -> Vec<u8> {
        self.inner.encode_identity(k)
    }
    fn encode_action(&self, a: &Action) -> Vec<u8> {
        self.inner.encode_action(a)
    }
}

pub struct Request {
    pub token: String,
    pub rows: usize,
    pub columns: usize,
    pub data: Vec<f32>,
    pub nodes: Vec<u32>,
    pub depths: Vec<u32>,
    pub geometry: Option<J>,
    pub entity_offsets: Option<Vec<usize>>,
    pub relations: Vec<i64>,
    pub relation_offsets: Vec<usize>,
}
pub struct Session {
    search: Search<MeasuredGame>,
    frames: frames::Frames,
    root_frame: Symmetry,
    contract: String,
    subset: String,
    epoch: String,
    issued: Option<(String, EvaluationBatch)>,
    next_request: u64,
    observation_revision: u64,
    refresh_policy: EstimatePolicy,
    all_children: bool,
    max_tokens: usize,
    limits: Limits,
    max_snapshot_bytes: usize,
    search_s: f64,
    apply_s: f64,
    frame_s: f64,
    features_s: f64,
}
impl Session {
    pub fn new(config: &J) -> Result<Self, String> {
        let variant = match config["variant"].as_str() {
            Some("5T") => Variant::Touching5T,
            Some("5D") => Variant::Disjoint5D,
            _ => return Err("variant must be 5T or 5D".into()),
        };
        let raw = if config["root"].is_object() {
            let points: Vec<(i32, i32)> =
                serde_json::from_value(config["root"]["points"].clone()).map_err(err)?;
            let lines: Vec<(i32, i32, i32, i32)> =
                serde_json::from_value(config["root"]["lines"].clone()).map_err(err)?;
            let lines = lines
                .into_iter()
                .map(|(x, y, xx, yy)| Line::new((x, y), (xx, yy)))
                .collect::<Result<Vec<_>, _>>()
                .map_err(err)?;
            State::from_geometry(variant, points, lines).map_err(err)?
        } else {
            State::initial(variant)
        };
        let canonical = raw.canonicalize();
        let subset = config["subset"]
            .as_str()
            .ok_or("missing subset")?
            .to_string();
        if !matches!(
            subset.as_str(),
            "geometry" | "entity25" | "entity25_relations"
        ) {
            features::subset(&subset, &[0.0; 41]).ok_or("unknown subset")?;
        }
        let contract = config["contract"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or("missing contract")?
            .to_string();
        let (limits, max_snapshot_bytes) = capacities(config)?;
        let search = Search::with_limits(MeasuredGame::new(), canonical.state, terminal, limits)
            .map_err(err)?;
        Ok(Self {
            search,
            frames: frames::Frames::with_root_frame(canonical.to_canonical.inverse()),
            root_frame: canonical.to_canonical.inverse(),
            contract,
            subset,
            epoch: fresh_epoch(config["session"].as_str().ok_or("missing session")?)?,
            issued: None,
            next_request: 0,
            observation_revision: 0,
            limits,
            max_snapshot_bytes,
            refresh_policy: policy(config["refresh_policy"].as_str().unwrap_or("effective"))?,
            max_tokens: token_capacity(config)?,
            all_children: match config["opening"].as_str().unwrap_or("selective_natural") {
                "all_children" => true,
                "selective_natural" => false,
                _ => return Err("unknown opening policy".into()),
            },
            search_s: 0.0,
            apply_s: 0.0,
            frame_s: 0.0,
            features_s: 0.0,
        })
    }
    pub fn configure(&mut self, draws: &J) -> Result<(), String> {
        self.invalidate_observation()?;
        let stream = |name: &str| -> Result<RandomStream, String> {
            let events = draws[name]
                .as_array()
                .ok_or("missing tape")?
                .iter()
                .map(|x| match x["kind"].as_str() {
                    Some("unit") => Ok(RandomDraw::Unit(x["value"].as_f64().ok_or("unit value")?)),
                    Some("below") => Ok(RandomDraw::Below {
                        bound: x["bound"].as_u64().ok_or("bound")? as usize,
                        value: x["value"].as_u64().ok_or("integer value")? as usize,
                    }),
                    _ => Err("unknown draw"),
                })
                .collect::<Result<Vec<_>, &str>>()
                .map_err(err)?;
            RandomStream::tape(events).map_err(err)
        };
        let seed_bytes = |seed: u64| {
            let mut bytes = [0u8; 32];
            for chunk in bytes.as_chunks_mut::<8>().0 {
                chunk.copy_from_slice(&seed.to_le_bytes());
            }
            bytes
        };
        let streams = if draws.is_null() {
            RandomStreams::seeded([23; 32])
        } else if let Some(seeds) = draws.get("seeds") {
            let seeded = |name: &str, domain: u64| -> Result<RandomStream, String> {
                let seed = seeds[name]
                    .as_u64()
                    .ok_or("each independent seed must be an unsigned integer")?;
                Ok(RandomStream::seeded(seed_bytes(seed), domain))
            };
            RandomStreams {
                selection: seeded("selection", 0)?,
                allocation: seeded("allocation", 1)?,
                continuation: seeded("continuation", 2)?,
            }
        } else if let Some(seed) = draws.get("seed") {
            let seed = seed.as_u64().ok_or("seed must be an unsigned integer")?;
            RandomStreams::seeded(seed_bytes(seed))
        } else {
            RandomStreams {
                selection: stream("selection")?,
                allocation: stream("allocation")?,
                continuation: stream("continuation")?,
            }
        };
        self.search
            .configure_linoo(DepthPolicy::AlternatingByStep, streams)
            .map_err(err)
    }
    pub fn request(&mut self) -> Result<Option<Request>, String> {
        let Some(batch) = self.search.pending_evaluation() else {
            return Ok(None);
        };
        if batch.tickets.len() > 4096 {
            return Err("request exceeds 4096 rows".into());
        }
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
        let t = Instant::now();
        self.frames.update(&self.search);
        self.frame_s += t.elapsed().as_secs_f64();
        let mut data = Vec::new();
        let mut nodes = Vec::new();
        let mut depths = Vec::new();
        let mut geometry = Vec::new();
        let native_entities = matches!(self.subset.as_str(), "entity25" | "entity25_relations");
        let mut entity_offsets = vec![0];
        let mut relations = Vec::new();
        let mut relation_offsets = vec![0];
        for ticket in &batch.tickets {
            let t = Instant::now();
            let state = self.frames.state(&self.search, ticket.node());
            self.frame_s += t.elapsed().as_secs_f64();
            let t = Instant::now();
            if native_entities {
                let encoded = entity::extract(&state, self.max_tokens)?;
                let related = self.subset == "entity25_relations";
                let bytes = (data.len() + encoded.entities.len()) * 4
                    + (relations.len() + if related { encoded.relations.len() } else { 0 }) * 8;
                if bytes > 16 * 1024 * 1024 {
                    return Err("prepared entity buffer exceeds 16 MiB".into());
                }
                data.extend(encoded.entities);
                entity_offsets.push(data.len() / entity::WIDTH);
                if related {
                    relations.extend(encoded.relations);
                }
                relation_offsets.push(relations.len() / 3);
            } else if self.subset == "geometry" {
                geometry.push(json!({"variant": match state.variant() { Variant::Touching5T => "5T", Variant::Disjoint5D => "5D" }, "points": state.points(), "lines": state.played_lines().iter().map(|l|l.tuple()).collect::<Vec<_>>()}));
            } else {
                data.extend(
                    features::subset(&self.subset, &features::extract(&state))
                        .ok_or("unknown subset")?,
                );
            }
            self.features_s += t.elapsed().as_secs_f64();
            nodes.push(ticket.node().index());
            depths.push(self.search.node(ticket.node()).map_err(err)?.depth());
        }
        let rows = batch.tickets.len();
        let columns = if native_entities {
            entity::WIDTH
        } else {
            data.len() / rows
        };
        self.issued = Some((token.clone(), batch));
        Ok(Some(Request {
            token,
            rows,
            columns,
            data,
            nodes,
            depths,
            geometry: (self.subset == "geometry").then(|| json!(geometry)),
            entity_offsets: native_entities.then_some(entity_offsets),
            relations,
            relation_offsets,
        }))
    }
    pub fn apply(&mut self, token: &str, scores: &[f32], nodes: &[u32]) -> Result<(), String> {
        self.invalidate_observation()?;
        let (expected, batch) = self.issued.as_ref().ok_or("no issued request")?;
        if token != expected
            || nodes
                .iter()
                .copied()
                .ne(batch.tickets.iter().map(|t| t.node().index()))
            || scores.len() != batch.tickets.len()
            || scores.iter().any(|s| !s.is_finite())
        {
            return Err("stale token or malformed scores".into());
        }
        let scaled = batch.tickets.iter().zip(scores).map(|(t, s)| {
            (1.0_f64 / 0.99999999_f64).powf(f64::from(self.search.node(t.node()).unwrap().depth()))
                * f64::from(*s)
        });
        let response = batch.response(scaled).map_err(err)?;
        let t = Instant::now();
        self.search.apply(response).map_err(err)?;
        self.apply_s += t.elapsed().as_secs_f64();
        self.issued = None;
        Ok(())
    }
    /// Abandon only an issued response. Materialized work still needs evaluation;
    /// the next request has a new token and keeps the original pending population.
    pub fn cancel_inference(&mut self) {
        self.issued = None;
    }
    pub fn advance(&mut self) -> Result<J, String> {
        self.advance_until(None)
    }
    pub fn advance_until(&mut self, stop_after: Option<usize>) -> Result<J, String> {
        self.advance_with_resources(stop_after, None, None, || None)
    }
    /// Application-owned resources are observed before admission and each further
    /// decision. Accepted prefixes settle through the ordinary evaluation protocol.
    pub fn advance_with_resources(
        &mut self,
        stop_after: Option<usize>,
        max_new_nodes: Option<usize>,
        max_edges: Option<usize>,
        mut resource_stop: impl FnMut() -> Option<String>,
    ) -> Result<J, String> {
        self.invalidate_observation()?;
        let t = Instant::now();
        let mut calls = 0;
        let mut resource_reason = None;
        let remaining_nodes = self.limits.nodes as usize - self.search.node_count();
        let remaining_edges = self.limits.edges as usize - self.search.edge_count();
        // Every newly created node may require one external prediction. This is
        // an explicit transport capacity, not an artificial rollout horizon.
        let node_budget = max_new_nodes
            .unwrap_or(remaining_nodes)
            .min(remaining_nodes);
        let evaluation_limited = node_budget > 4096;
        let r = self
            .search
            .advance_rollouts(
                Selection::Linoo,
                RolloutConfig {
                    count: if self.all_children { 0 } else { 1 },
                    retain_edges: false,
                    ..RolloutConfig::default()
                },
                RolloutBudget {
                    max_edges: max_edges.unwrap_or(remaining_edges).min(remaining_edges),
                    max_new_nodes: Some(node_budget.min(4096)),
                },
                || {
                    let reason = resource_stop().or_else(|| {
                        stop_after
                            .is_some_and(|n| calls >= n)
                            .then(|| "controlled_stop_after".to_string())
                    });
                    calls += 1;
                    let stopped = reason.is_some();
                    if stopped {
                        resource_reason = reason;
                    }
                    stopped
                },
            )
            .map_err(err)?;
        self.search_s += t.elapsed().as_secs_f64();
        let selected = self
            .search
            .last_linoo_selection()
            .filter(|_| !r.report.allocations.is_empty());
        let selection = selected.map(|s| {
            json!({
                "parent_id": s.node.index().to_string(), "parent_depth": s.depth,
                "ordinal": s.step, "parity": if s.step % 2 == 1 { "odd" } else { "even" },
                "rank": s.rank, "frontier_count": s.candidate_count,
                "direct_value": r.report.selected_direct.map(|v| v.score.get()),
                "effective_value": s.candidate.value.score.get(),
                "value_source": match s.candidate.source {
                    CandidateSource::Direct => "direct_self",
                    CandidateSource::TreeChild => "tree_child",
                },
            })
        });
        self.frames.update(&self.search);
        let allocations: Vec<_> = r.report.allocations.iter().map(|a| {
            let projected: Vec<_> = self.frames.actions(
                &self.search,
                a.parent,
                a.candidates.iter().map(|edge| {
                    self.search.node(edge.parent).unwrap().actions()[edge.action_index]
                }),
            ).into_iter().map(|action| action.tuple()).collect();
            json!({
                "parent_id": a.parent.index().to_string(),
                "candidate_actions": &projected,
                "candidate_children": a.candidates.iter().map(|e| e.child.index().to_string()).collect::<Vec<_>>(),
                "selected_actions": a.selected.iter().map(|&i| projected[i]).collect::<Vec<_>>(),
            })
        }).collect();
        let paths: Vec<_> = r.report.paths.iter().map(|p| {
            let endpoint = self.search.node(p.endpoint).unwrap();
            let initial_index = r.report.allocations[p.allocation_index].candidates.iter()
                .position(|edge| *edge == p.initial).unwrap();
            let (stop, reason) = match p.stop {
                RolloutStop::Terminal => ("terminal", None),
                RolloutStop::StepLimit => ("max_extra_steps", None),
                RolloutStop::ExistingNode => ("existing_node", None),
                RolloutStop::BranchBudget => ("branch_budget_exhausted", None),
                RolloutStop::NodeBudget => (
                    "resource_interrupted",
                    Some(if evaluation_limited { "evaluation_window_capacity" } else { "unique_node_capacity" }),
                ),
                RolloutStop::Resource => ("resource_interrupted", resource_reason.as_deref()),
            };
            json!({
                "allocation_index": p.allocation_index,
                "initial_action": allocations[p.allocation_index]["candidate_actions"][initial_index],
                "initial_child_id": p.initial.child.index().to_string(),
                "extra_decisions": p.extra_steps, "created_node_count": p.created_nodes,
                "extra_edge_count": p.new_edges, "traversal_count": p.traversals,
                "endpoint_id": p.endpoint.index().to_string(), "endpoint_depth": endpoint.depth(),
                "is_terminal": matches!(endpoint.status(), Status::Terminal(_)),
                "stop_reason": stop, "resource_stop_reason": reason,
                "k64": p.k64.map(|k| json!({"node_id": k.node.index().to_string(), "depth": k.depth, "is_terminal": k.terminal})),
            })
        }).collect();
        Ok(json!({
            "selected": self.search.last_linoo_selection().map(|s| [s.node.index() as u64, s.depth as u64, s.rank as u64]),
            "nodes": self.search.node_count(), "edges": self.search.edge_count(),
            "new_nodes": r.report.progress.new_nodes,
            "paths": r.report.paths.iter().map(|p| json!([p.extra_steps,p.traversals,format!("{:?}",p.stop)])).collect::<Vec<_>>(),
            "scientific": {
                "selection": selection,
                "requested_initial_count": r.report.initial_progress.new_edges,
                "executed_initial_count": r.report.initial_progress.new_edges,
                "created_node_count": r.report.progress.new_nodes,
                "extra_edge_count": r.report.progress.new_edges - r.report.initial_progress.new_edges,
                "traversal_count": r.report.paths.iter().map(|p| p.traversals).sum::<usize>(),
                "allocations": allocations, "paths": paths,
            },
        }))
    }
    pub fn replace_inputs(
        &mut self,
        contract: &str,
        subset: &str,
        max_tokens: usize,
    ) -> Result<(), String> {
        if !matches!(subset, "geometry" | "entity25" | "entity25_relations") {
            features::subset(subset, &[0.0; 41]).ok_or("unknown subset")?;
        }
        if max_tokens == 0 || max_tokens > 1536 {
            return Err("invalid entity token bound".into());
        }
        self.replace(contract)?;
        self.subset = subset.to_string();
        self.max_tokens = max_tokens;
        Ok(())
    }
    pub fn replace(&mut self, contract: &str) -> Result<(), String> {
        self.invalidate_observation()?;
        if contract.is_empty() {
            return Err("empty model contract".into());
        }
        self.search.set_evaluator_for_future().map_err(err)?;
        self.contract = contract.to_string();
        self.issued = None;
        Ok(())
    }
    pub fn refresh(&mut self, epoch: &str, ids: &[u32], limit: usize) -> Result<(), String> {
        self.invalidate_observation()?;
        if epoch != self.epoch {
            return Err("stale graph epoch".into());
        }
        if ids.len() > 4096 || limit > 4096 {
            return Err("oversized refresh".into());
        }
        let handles = ids
            .iter()
            .map(|id| {
                self.search
                    .nodes()
                    .nth(*id as usize)
                    .map(|(h, _)| h)
                    .ok_or("unknown node")
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.search
            .request_reevaluation_with_policy(
                ReevaluationScope::Nodes(&handles),
                limit,
                self.refresh_policy,
            )
            .map_err(err)?;
        Ok(())
    }
    /// Apply application-accepted direct values, already depth-scaled and blended.
    /// Scientific observation identity and EMA remain with the Python consumer.
    pub fn patch(
        &mut self,
        epoch: &str,
        generation: u64,
        ids: &[u32],
        scores: &[f64],
    ) -> Result<(), String> {
        self.invalidate_observation()?;
        if epoch != self.epoch || ids.len() > 4096 || ids.len() != scores.len() {
            return Err("stale graph epoch or malformed direct patch".into());
        }
        let updates = ids
            .iter()
            .zip(scores)
            .map(|(&id, &score)| {
                self.search
                    .nodes()
                    .nth(id as usize)
                    .map(|(h, _)| (h, score))
                    .ok_or("unknown node")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let started = Instant::now();
        self.search
            .patch_estimates_with_policy(generation, &updates, self.refresh_policy)
            .map_err(err)?;
        self.apply_s += started.elapsed().as_secs_f64();
        Ok(())
    }
    pub fn eligible(&self) -> J {
        let nodes: Vec<u32> = self
            .search
            .nodes()
            .filter(|(_, n)| {
                self.refresh_policy.permits(n)
                    && (self.refresh_policy == EstimatePolicy::RefreshEstimatedDirect
                        || !n.opening_complete())
            })
            .map(|(h, _)| h.index())
            .collect();
        json!({"epoch": self.epoch, "nodes": nodes})
    }
    fn invalidate_observation(&mut self) -> Result<(), String> {
        self.observation_revision = self
            .observation_revision
            .checked_add(1)
            .ok_or("observation revision exhausted")?;
        Ok(())
    }

    /// A settled source fence, not a scientific acceptance or prediction identity.
    /// Rollouts finish synchronously; admitted work is unsettled until evaluation
    /// and backup complete. Even an equal direct write invalidates this fence.
    pub fn source(&self) -> Result<J, String> {
        if self.search.pending_evaluation_ref().is_some() {
            return Err("observation requires settled evaluation and backup".into());
        }
        Ok(json!({
            "epoch": self.epoch, "revision": self.observation_revision,
            "root": self.search.root().index(), "nodes": self.search.node_count(),
            "edges": self.search.edge_count(), "generation": self.search.evaluator_generation(),
            "order": "creation_id",
        }))
    }

    fn observation_fence(&self, epoch: &str, revision: u64) -> Result<J, String> {
        if epoch != self.epoch || revision != self.observation_revision {
            return Err("stale observation source".into());
        }
        self.source()
    }

    /// Bounded direct-slot receipts in creation order, with no geometry or JSON.
    /// Each 26-byte little-endian row is id:u32, depth:u32, score:f64,
    /// certainty:u8 (0 absent, 1 estimate, 2 forced, 3 terminal), terminal:u8,
    /// prediction_revision:u64. The observation fence includes equal writes.
    pub fn direct_page(
        &self,
        epoch: &str,
        revision: u64,
        start: usize,
        limit: usize,
    ) -> Result<Vec<u8>, String> {
        self.observation_fence(epoch, revision)?;
        if !(1..=4096).contains(&limit) || start > self.search.node_count() {
            return Err("invalid direct page bounds".into());
        }
        let count = limit.min(self.search.node_count() - start);
        let mut bytes = Vec::with_capacity(count * 26);
        for (handle, node) in self.search.nodes().skip(start).take(count) {
            let (score, certainty) = match node.direct_value() {
                None => (0.0, 0),
                Some(value) => (
                    value.score.get(),
                    match value.certainty {
                        valanga::Certainty::Estimate => 1,
                        valanga::Certainty::Forced => 2,
                        valanga::Certainty::Terminal => 3,
                    },
                ),
            };
            bytes.extend_from_slice(&handle.index().to_le_bytes());
            bytes.extend_from_slice(&node.depth().to_le_bytes());
            bytes.extend_from_slice(&score.to_le_bytes());
            bytes.push(certainty);
            bytes.push(u8::from(node.state().is_terminal()));
            bytes.extend_from_slice(&node.prediction_revision().to_le_bytes());
        }
        Ok(bytes)
    }

    /// Bounded creation-order page. State materialization is explicitly optional.
    #[allow(clippy::too_many_arguments)] // Explicit bounded transport options.
    pub fn observation_page(
        &mut self,
        epoch: &str,
        revision: u64,
        start: usize,
        limit: usize,
        include_state: bool,
        physical_frame: bool,
        include_pv: bool,
        include_edges: bool,
    ) -> Result<J, String> {
        self.observation_fence(epoch, revision)?;
        if !(1..=4096).contains(&limit) || start > self.search.node_count() {
            return Err("invalid observation page bounds".into());
        }
        let end = start.saturating_add(limit).min(self.search.node_count());
        let ids = (start..end).map(|id| id as u32).collect::<Vec<_>>();
        let mut page = self.observation_nodes(
            epoch,
            revision,
            &ids,
            include_state,
            physical_frame,
            include_pv,
            include_edges,
        )?;
        page["next"] = if end < self.search.node_count() {
            json!(end)
        } else {
            J::Null
        };
        Ok(page)
    }

    /// Selected IDs retain caller order; duplicates and unknown IDs are refused.
    /// This projects the owned graph, never a cached or reconstructed second graph.
    #[allow(clippy::too_many_arguments)] // Explicit bounded transport options.
    pub fn observation_nodes(
        &mut self,
        epoch: &str,
        revision: u64,
        ids: &[u32],
        include_state: bool,
        physical_frame: bool,
        include_pv: bool,
        include_edges: bool,
    ) -> Result<J, String> {
        let source = self.observation_fence(epoch, revision)?;
        if ids.len() > 4096 || (physical_frame && !include_state) {
            return Err("invalid observation request bounds or frame options".into());
        }
        let unique: std::collections::BTreeSet<_> = ids.iter().copied().collect();
        if unique.len() != ids.len()
            || ids
                .iter()
                .any(|&id| id as usize >= self.search.node_count())
        {
            return Err("duplicate or unknown observation node".into());
        }
        let value = |v: Option<valanga::Value>| {
            v.map(|v| json!({"score":v.score.get(), "certainty":format!("{:?}",v.certainty).to_lowercase()}))
        };
        let geometry = |state: &State| {
            json!({
                "variant": match state.variant() { Variant::Touching5T => "5T", Variant::Disjoint5D => "5D" },
                "points": state.points(),
                "lines": state.played_lines().iter().map(|line| line.tuple()).collect::<Vec<_>>(),
            })
        };
        if physical_frame {
            self.frames.update(&self.search);
        }
        let mut rows = Vec::with_capacity(ids.len());
        let mut bytes = 1024;
        for &id in ids {
            #[cfg(test)]
            OBSERVATION_ROWS.with(|rows| rows.set(rows.get() + 1));
            // nodes() is Map<Enumerate<slice::Iter>>: nth delegates to the
            // slice iterator's constant-time indexing, without visiting siblings.
            let (handle, node) = self.search.nodes().nth(id as usize).unwrap();
            let effective_source = match node.effective_value() {
                None => "none",
                Some(v) if node.tree_value() == Some(v) => "tree",
                Some(_) => "direct",
            };
            let mut row = json!({
                "id": id, "depth": node.depth(),
                "direct": value(node.direct_value()), "tree": value(node.tree_value()),
                "effective": value(node.effective_value()), "effective_source": effective_source,
                "complete": node.opening_complete(), "opening_complete": node.opening_complete(),
                "terminal": node.state().is_terminal(),
                "outcome": node.proven_outcome().map(|outcome| format!("{outcome:?}")),
                "prediction_revision": node.prediction_revision(),
                "evaluator_generation": node.evaluator_generation(), "pv_revision": node.pv_revision(),
            });
            if include_edges {
                row["outgoing"] = json!([]);
                row["incoming"] = json!([]);
                // Bound adjacency as well as node count: one unusually shared node
                // must not turn a selected query into an unbounded transport payload.
                let mut adjacency_bytes = 0;
                let edges = self
                    .search
                    .child_edges(handle)
                    .map_err(err)?
                    .map(|e| ("outgoing", e))
                    .chain(
                        self.search
                            .parent_edges(handle)
                            .map_err(err)?
                            .map(|e| ("incoming", e)),
                    );
                for (name, edge) in edges {
                    let item = json!({"parent":edge.parent.index(), "action":edge.action.tuple(), "child":edge.child.index()});
                    adjacency_bytes += item.to_string().len();
                    if bytes + adjacency_bytes > 16 * 1024 * 1024 {
                        return Err("observation exceeds 16 MiB; use smaller windows".into());
                    }
                    row[name].as_array_mut().unwrap().push(item);
                }
            }
            if include_pv {
                let actions = self.search.principal_variation(handle).map_err(err)?;
                if actions.len() > 4096 {
                    return Err("observation principal variation exceeds 4096 edges".into());
                }
                let mut current = handle;
                let mut path = Vec::with_capacity(actions.len());
                for action in actions {
                    let edge = self
                        .search
                        .child_edges(current)
                        .map_err(err)?
                        .find(|edge| edge.action == action)
                        .ok_or("invalid principal variation")?;
                    path.push(json!({"parent":edge.parent.index(), "action":action.tuple(), "child":edge.child.index()}));
                    current = edge.child;
                }
                row["best"] = path.first().cloned().unwrap_or(J::Null);
                row["pv"] = json!(path);
            }
            if include_state {
                row["state"] = geometry(node.state());
                if physical_frame {
                    let started = Instant::now();
                    row["physical_state"] = geometry(&self.frames.state(&self.search, handle));
                    self.frame_s += started.elapsed().as_secs_f64();
                }
            }
            // Count the whole row once (the edge check above bounds its construction).
            bytes += row.to_string().len();
            if bytes > 16 * 1024 * 1024 {
                return Err("observation exceeds 16 MiB; use smaller windows".into());
            }
            rows.push(row);
        }
        Ok(json!({"source":source, "nodes":rows}))
    }

    pub fn observe(&self) -> J {
        let value = |v: Option<valanga::Value>| {
            v.map(|v| json!([v.score.get(), format!("{:?}", v.certainty).to_lowercase()]))
        };
        json!({"nodes":self.search.nodes().map(|(h,n)| {
            #[cfg(test)]
            OBSERVATION_ROWS.with(|rows| rows.set(rows.get() + 1));
            json!({"id":h.index(),"depth":n.depth(),"points":n.state().points(),"lines":n.state().played_lines().iter().map(|l|l.tuple()).collect::<Vec<_>>(),"direct":value(n.direct_value()),"tree":value(n.tree_value()),"effective":value(n.effective_value()),"complete":n.opening_complete() || n.state().is_terminal(),"terminal":n.state().is_terminal(),"parents":self.search.parent_edges(h).unwrap().map(|e|e.parent.index()).collect::<Vec<_>>() })
        }).collect::<Vec<_>>(),"edges":self.search.edges().map(|e|json!([e.parent.index(),e.action.tuple(),e.child.index()])).collect::<Vec<_>>()})
    }
    pub fn recommendation(&self) -> Result<J, String> {
        Ok(self
            .search
            .recommendation()
            .map_err(err)?
            .map(|r| {
                json!({
                    "action": self.root_frame.action(*r.action).tuple(),
                    "canonical_action": r.action.tuple(), "child": r.child.index(),
                    "score": r.value.score.get(), "certainty": format!("{:?}",r.value.certainty),
                })
            })
            .unwrap_or(J::Null))
    }
    pub fn metrics(&self) -> J {
        let g = self.search.game();
        json!({"advance_s":self.search_s,"apply_backup_s":self.apply_s,"frames_s":self.frame_s,"features_s":self.features_s,"transition_s":g.transition_s.get(),"legal_s":g.legal_s.get(),"identity_s":g.identity_s.get(),"nodes":self.search.node_count(),"edges":self.search.edge_count(),"generation":self.search.evaluator_generation()})
    }
    pub fn snapshot(&self) -> Result<Vec<u8>, String> {
        let metadata = serde_json::to_vec(&json!({"version":2,"contract":self.contract,"subset":self.subset,"root_frame":self.root_frame.index(),"refresh_policy":policy_name(self.refresh_policy),"all_children":self.all_children,"max_tokens":self.max_tokens,"max_nodes":self.limits.nodes,"max_edges":self.limits.edges,"max_snapshot_bytes":self.max_snapshot_bytes})).map_err(err)?;
        if metadata.len() > 16384 || 12 + metadata.len() > self.max_snapshot_bytes {
            return Err("snapshot exceeds configured capacity".into());
        }
        let mut bytes = Vec::with_capacity(12 + metadata.len());
        bytes.extend(ENVELOPE);
        bytes.extend((metadata.len() as u32).to_le_bytes());
        bytes.extend(metadata);
        self.search
            .snapshot_into(PROFILE, &mut bytes, self.max_snapshot_bytes)
            .map_err(err)?;
        Ok(bytes)
    }
    pub fn restore(bytes: &[u8], contract: &str, session: &str) -> Result<Self, String> {
        if bytes.len() > MAX_SNAPSHOT {
            return Err("oversized snapshot".into());
        }
        let (j, graph): (J, std::borrow::Cow<'_, [u8]>) = if bytes.starts_with(ENVELOPE) {
            let raw = bytes.get(8..12).ok_or("truncated envelope")?;
            let length = u32::from_le_bytes(raw.try_into().unwrap()) as usize;
            if length > 16384 {
                return Err("oversized snapshot metadata".into());
            }
            let data = bytes.get(12..12 + length).ok_or("truncated metadata")?;
            let j: J = serde_json::from_slice(data).map_err(err)?;
            if j["version"] != 2 {
                return Err("unsupported envelope version".into());
            }
            (j, std::borrow::Cow::Borrowed(&bytes[12 + length..]))
        } else {
            if bytes.len() > 16 * 1024 * 1024 {
                return Err("oversized legacy snapshot".into());
            }
            let j: J = serde_json::from_slice(bytes).map_err(err)?;
            if j["version"] != 1 {
                return Err("unsupported legacy envelope".into());
            }
            let graph: Vec<u8> = serde_json::from_value(j["graph"].clone()).map_err(err)?;
            (j, std::borrow::Cow::Owned(graph))
        };
        if j["contract"] != contract {
            return Err("snapshot model/numerical contract mismatch".into());
        }
        let (limits, max_snapshot_bytes) = capacities(&j)?;
        if bytes.len() > max_snapshot_bytes {
            return Err("snapshot exceeds configured capacity".into());
        }
        let root_frame = Symmetry::from_index(
            j["root_frame"]
                .as_u64()
                .and_then(|n| u8::try_from(n).ok())
                .ok_or("invalid frame")?,
        )
        .map_err(err)?;
        let subset = j["subset"].as_str().ok_or("subset")?.to_string();
        if !matches!(
            subset.as_str(),
            "geometry" | "entity25" | "entity25_relations"
        ) {
            features::subset(&subset, &[0.0; 41]).ok_or("unknown subset")?;
        }
        let search = Search::restore(
            MeasuredGame::new(),
            &graph,
            RecoveryProfile {
                id: PROFILE,
                terminal_score: terminal,
                objective: Objective::Maximize,
            },
            limits,
        )
        .map_err(err)?;
        let stored = search.capacity_limits();
        if stored.nodes != limits.nodes || stored.edges != limits.edges {
            return Err("snapshot capacities disagree with consumer envelope".into());
        }
        Ok(Self {
            search,
            frames: frames::Frames::with_root_frame(root_frame),
            root_frame,
            contract: contract.to_string(),
            subset,
            epoch: fresh_epoch(session)?,
            issued: None,
            next_request: 0,
            observation_revision: 0,
            limits,
            max_snapshot_bytes,
            refresh_policy: policy(j["refresh_policy"].as_str().unwrap_or("effective"))?,
            all_children: j["all_children"].as_bool().unwrap_or(false),
            max_tokens: token_capacity(&j)?,
            search_s: 0.0,
            apply_s: 0.0,
            frame_s: 0.0,
            features_s: 0.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anemone::{Admission, Budget, NodeHandle};
    use std::collections::BTreeSet;

    fn resolve(s: &mut Session, score: f32) {
        if let Some(r) = s.request().unwrap() {
            s.apply(&r.token, &vec![score; r.rows], &r.nodes).unwrap();
        }
    }
    fn open(s: &mut Session, node: NodeHandle) {
        s.search
            .advance(
                Selection::Node(node),
                Budget {
                    max_edges: 100,
                    admission: Admission::Complete,
                },
            )
            .unwrap();
        resolve(s, 1.0);
    }
    #[test]
    fn consumer_refresh_reaches_every_shared_parent_in_both_directions() {
        for variant in ["5T", "5D"] {
            let mut s = Session::new(&json!({"variant":variant,"subset":"handcrafted_41","contract":"fixture","session":"shared-test"})).unwrap();
            resolve(&mut s, 1.0);
            let root = s.search.root();
            open(&mut s, root);
            let children: Vec<_> = s
                .search
                .child_edges(root)
                .unwrap()
                .map(|e| e.child)
                .collect();
            for child in children {
                open(&mut s, child);
            }
            let (shared, parents) = s
                .search
                .nodes()
                .filter_map(|(h, _)| {
                    let parents: BTreeSet<_> = s
                        .search
                        .parent_edges(h)
                        .unwrap()
                        .map(|e| e.parent)
                        .collect();
                    (parents.len() > 1).then_some((h, parents))
                })
                .next()
                .expect("actual shared position");
            let source = s.source().unwrap();
            let observed = s
                .observation_nodes(
                    source["epoch"].as_str().unwrap(),
                    source["revision"].as_u64().unwrap(),
                    &[shared.index()],
                    false,
                    false,
                    false,
                    true,
                )
                .unwrap();
            let incoming = observed["nodes"][0]["incoming"].as_array().unwrap();
            assert_eq!(
                incoming.len(),
                s.search.node(shared).unwrap().incoming_count()
            );
            assert_eq!(
                incoming
                    .iter()
                    .map(|edge| edge["parent"].as_u64().unwrap() as u32)
                    .collect::<Vec<_>>(),
                s.search
                    .parent_edges(shared)
                    .unwrap()
                    .map(|edge| edge.parent.index())
                    .collect::<Vec<_>>()
            );
            let epoch = s.epoch.clone();
            s.replace("replacement").unwrap();
            s.refresh(&epoch, &[shared.index()], 1).unwrap();
            resolve(&mut s, 999.0);
            for parent in &parents {
                assert!(
                    s.search
                        .node(*parent)
                        .unwrap()
                        .effective_value()
                        .unwrap()
                        .score
                        .get()
                        > 998.0
                );
            }
            s.refresh(&epoch, &[shared.index()], 1).unwrap();
            resolve(&mut s, -999.0);
            for parent in &parents {
                assert!(
                    s.search
                        .node(*parent)
                        .unwrap()
                        .effective_value()
                        .unwrap()
                        .score
                        .get()
                        < 2.0
                );
            }
            let restored =
                Session::restore(&s.snapshot().unwrap(), "replacement", "restored-shared").unwrap();
            assert_eq!(s.observe(), restored.observe());
        }
    }
    #[test]
    fn consumer_seeded_input_rebinding_and_restore() {
        for variant in ["5T", "5D"] {
            let mut s = Session::new(&json!({"variant":variant,"subset":"handcrafted_41","contract":"seed-model","session":"seeded-inputs","opening":"all_children"})).unwrap();
            resolve(&mut s, 1.0);
            s.configure(&json!({"seed": 917})).unwrap();
            s.advance().unwrap();
            resolve(&mut s, 1.0);
            let before = s.observe();
            s.replace_inputs("candidate20", "handcrafted_20_core", 1536)
                .unwrap();
            assert_eq!(before, s.observe());
            assert!(s.request().unwrap().is_none());
            s.advance().unwrap();
            let request = s.request().unwrap().unwrap();
            assert_eq!(request.columns, 20);
            let binding = (
                s.contract.clone(),
                s.subset.clone(),
                s.search.evaluator_generation(),
            );
            assert!(s.replace_inputs("invalid", "handcrafted_41", 1537).is_err());
            assert_eq!(
                binding,
                (
                    s.contract.clone(),
                    s.subset.clone(),
                    s.search.evaluator_generation()
                )
            );
            s.apply(&request.token, &vec![0.25; request.rows], &request.nodes)
                .unwrap();
            let mut restored =
                Session::restore(&s.snapshot().unwrap(), "candidate20", "cold-inputs").unwrap();
            assert_ne!(
                s.source().unwrap()["epoch"],
                restored.source().unwrap()["epoch"]
            );
            for _ in 0..2 {
                assert_eq!(s.advance().unwrap(), restored.advance().unwrap());
                resolve(&mut s, 0.25);
                resolve(&mut restored, 0.25);
                assert_eq!(s.observe(), restored.observe());
            }
        }
    }

    #[test]
    fn consumer_scientific_rollout_resources_and_independent_seeds() {
        for variant in ["5T", "5D"] {
            let mut s = Session::new(&json!({
                "variant": variant, "subset": "handcrafted_41",
                "contract": "scientific-model", "session": "scientific",
                "opening": "selective_natural", "max_nodes": 1000,
            }))
            .unwrap();
            resolve(&mut s, 0.25);
            s.configure(&json!({"seeds": {
                "selection": 7, "allocation": 29, "continuation": 11,
            }}))
            .unwrap();
            let before = s.snapshot().unwrap();
            assert_eq!(
                s.advance_with_resources(None, Some(1), None, || None)
                    .unwrap_err(),
                "InitialBatchRefused"
            );
            assert_eq!(s.snapshot().unwrap(), before);
            assert_eq!(
                s.advance_with_resources(None, None, Some(0), || None)
                    .unwrap_err(),
                "InitialBatchRefused"
            );
            assert_eq!(s.snapshot().unwrap(), before);
            assert_eq!(
                s.advance_with_resources(None, None, None, || Some("cancelled".into()))
                    .unwrap_err(),
                "InitialResourceRefused"
            );
            assert_eq!(s.snapshot().unwrap(), before);

            let mut calls = 0;
            let report = s
                .advance_with_resources(None, None, None, || {
                    calls += 1;
                    (calls > 1).then(|| "original_deadline".to_string())
                })
                .unwrap();
            let scientific = &report["scientific"];
            let selection = &scientific["selection"];
            assert_eq!(selection["ordinal"], 1);
            assert_eq!(selection["parity"], "odd");
            assert_eq!(selection["parent_id"], "0");
            assert_eq!(selection["direct_value"], 0.25);
            assert_eq!(selection["effective_value"], 0.25);
            assert_eq!(selection["value_source"], "direct_self");
            assert_eq!(
                scientific["requested_initial_count"],
                scientific["executed_initial_count"]
            );
            assert!(scientific["executed_initial_count"].as_u64().unwrap() > 1);
            let paths = scientific["paths"].as_array().unwrap();
            assert_eq!(paths.len(), 1);
            assert_eq!(paths[0]["extra_decisions"], 0);
            assert_eq!(paths[0]["created_node_count"], 1);
            assert_eq!(paths[0]["stop_reason"], "resource_interrupted");
            assert_eq!(paths[0]["resource_stop_reason"], "original_deadline");
            assert_eq!(paths[0]["endpoint_depth"], 1);
            assert!(paths[0]["k64"].is_null());
            assert!(s.search.pending_evaluation().is_some());
            assert_eq!(
                s.search
                    .random_streams()
                    .unwrap()
                    .continuation
                    .draws_consumed(),
                0
            );
            resolve(&mut s, 0.25);
            let mut cold = Session::restore(
                &s.snapshot().unwrap(),
                "scientific-model",
                "cold-scientific",
            )
            .unwrap();
            // Same saved independent streams, without reseeding after restoration.
            assert_eq!(s.advance().unwrap(), cold.advance().unwrap());
            resolve(&mut s, 0.25);
            resolve(&mut cold, 0.25);
            assert_eq!(s.observe(), cold.observe());
        }
    }
}
