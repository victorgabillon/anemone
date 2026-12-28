//! Selective ALL_CHILDREN opening, uniform allocation, then sequential continuation.
use super::randomness::uniform_allocation;
use super::*;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RolloutConfig {
    /// Maximum distinct initial actions allocated per selected parent.
    pub count: usize,
    /// Decisions after the initial edge; None continues to a natural/resource stop.
    pub max_extra_steps: Option<usize>,
    /// Stop on initial shared children or new transposition edges.
    pub stop_on_existing_node: bool,
    /// Retain the continuation trace in outcomes without affecting decisions.
    pub retain_edges: bool,
}
impl Default for RolloutConfig {
    fn default() -> Self {
        Self {
            count: 1,
            max_extra_steps: None,
            stop_on_existing_node: false,
            retain_edges: true,
        }
    }
}
#[derive(Debug, Clone, Copy)]
pub struct RolloutBudget {
    /// New edges in this call, including the complete initial batch.
    pub max_edges: usize,
    /// New nodes in this call; initial admission reserves one per unopened action.
    pub max_new_nodes: Option<usize>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RolloutStop {
    Terminal,
    StepLimit,
    ExistingNode,
    BranchBudget,
    NodeBudget,
    Resource,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathEdge {
    pub parent: NodeHandle,
    pub child: NodeHandle,
    pub action_index: usize,
    pub materialized: bool,
    pub created_node: bool,
}
/// A passive observation after 64 continuation decisions, never a stop rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RolloutHorizonObservation {
    pub node: NodeHandle,
    pub depth: u32,
    pub terminal: bool,
}
#[derive(Debug, Clone, PartialEq)]
pub struct RolloutOutcome {
    /// Parent allocation entry in RolloutReport::allocations.
    pub allocation_index: usize,
    pub initial: PathEdge,
    pub endpoint: NodeHandle,
    pub stop: RolloutStop,
    pub extra_steps: usize,
    pub new_edges: usize,
    pub traversals: usize,
    /// Actual creations on this path, including the initial child when new.
    pub created_nodes: usize,
    pub terminal_value: Option<Value>,
    pub endpoint_value: Option<Value>,
    pub edges: Vec<PathEdge>,
    pub k64: Option<RolloutHorizonObservation>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocationReport {
    pub parent: NodeHandle,
    pub candidates: Vec<PathEdge>,
    /// Indices into candidates, in actual execution order.
    pub selected: Vec<usize>,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RolloutReport {
    /// Selected parent's direct value captured before opening or backup.
    pub selected_direct: Option<Value>,
    pub initial_progress: Progress,
    pub progress: Progress,
    pub allocations: Vec<AllocationReport>,
    pub paths: Vec<RolloutOutcome>,
}
#[derive(Debug, Clone)]
pub struct RolloutStep {
    pub step: Step,
    pub report: RolloutReport,
}

impl<G: Game> Search<G> {
    fn path_edge(&self, id: EdgeId, materialized: bool) -> PathEdge {
        let edge = &self.edges[id.0 as usize];
        PathEdge {
            parent: self.handle(edge.parent),
            child: self.handle(edge.child),
            action_index: edge.action,
            materialized,
            created_node: materialized
                && self.nodes[edge.child.0 as usize].incoming.first() == Some(&id),
        }
    }
    /// Complete initial admission is atomic. Accepted interruption preserves the
    /// materialized prefix and returns its evaluation tickets for normal backup.
    /// The callback is observed once before admission, then before each decision.
    pub fn advance_rollouts(
        &mut self,
        selection: Selection,
        config: RolloutConfig,
        budget: RolloutBudget,
        mut resource_stop: impl FnMut() -> bool,
    ) -> Result<RolloutStep, SearchError<G::Error>> {
        if let Some(reason) = self.step_finished(selection)? {
            return Ok(RolloutStep {
                step: Step::Finished(reason),
                report: RolloutReport::default(),
            });
        }
        if self.stochastic.is_none() {
            return Err(SearchError::UnconfiguredPolicy);
        }
        let opening = self.opening_proposal(
            selection,
            Budget {
                max_edges: budget.max_edges,
                admission: Admission::Complete,
            },
        )?;
        if opening.instructions.is_empty() {
            return Ok(RolloutStep {
                step: Step::Finished(FinishReason::NoEligibleOpening),
                report: RolloutReport::default(),
            });
        }
        if resource_stop() {
            return Err(SearchError::InitialResourceRefused);
        }
        if budget
            .max_new_nodes
            .is_some_and(|n| opening.instructions.len() > n)
            || opening.instructions.len() > self.limits.nodes as usize - self.nodes.len()
        {
            return Err(SearchError::InitialBatchRefused);
        }
        let selected_direct = opening
            .linoo
            .as_ref()
            .and_then(|proposal| self.nodes[proposal.report.node.id.0 as usize].direct);
        let mut mutation = self.materialize(opening.instructions)?;
        self.commit_linoo(opening.linoo);
        if opening.uniform {
            self.uniform_depth += 1;
        }
        let mut report = RolloutReport {
            selected_direct,
            initial_progress: mutation.progress,
            ..RolloutReport::default()
        };
        // All parents are allocated before any continuation observes graph changes.
        let run = (|| {
            let mut by_parent: BTreeMap<NodeId, Vec<PathEdge>> = BTreeMap::new();
            for index in mutation.first_edge..self.edges.len() {
                let edge = self.path_edge(EdgeId(index as u32), true);
                by_parent.entry(edge.parent.id).or_default().push(edge);
            }
            for parent in opening.parents {
                let Some(candidates) = by_parent.remove(&parent) else {
                    continue;
                };
                let selected = uniform_allocation(
                    candidates.len(),
                    config.count,
                    &mut self.stochastic.as_mut().unwrap().random.allocation,
                )
                .map_err(SearchError::Random)?;
                report.allocations.push(AllocationReport {
                    parent: self.handle(parent),
                    candidates,
                    selected,
                });
            }
            for (index, allocation) in report.allocations.iter().enumerate() {
                for &selected in &allocation.selected {
                    let initial = allocation.candidates[selected];
                    let outcome = self.continue_path(
                        index,
                        initial,
                        config,
                        budget,
                        &mut resource_stop,
                        &mut mutation,
                    )?;
                    report.paths.push(outcome);
                }
            }
            Ok(())
        })();
        report.progress = mutation.progress;
        let step = self.settle(mutation);
        // A bad game/tape after admission is not a retryable refused batch. Its
        // prefix is still finalized through the ordinary evaluation protocol.
        run?;
        Ok(RolloutStep { step, report })
    }
    fn continue_path(
        &mut self,
        allocation_index: usize,
        initial: PathEdge,
        config: RolloutConfig,
        budget: RolloutBudget,
        resource_stop: &mut impl FnMut() -> bool,
        mutation: &mut Mutation,
    ) -> Result<RolloutOutcome, SearchError<G::Error>> {
        let mut current = initial.child.id;
        let mut steps = 0;
        let mut new_edges = 0;
        let mut traversals = 0;
        let mut edges = Vec::new();
        let mut k64 = None;
        let created_before = mutation.progress.new_nodes;
        let stop = loop {
            let node = &self.nodes[current.0 as usize];
            if matches!(node.status, Status::Terminal(_)) {
                break RolloutStop::Terminal;
            }
            if config.max_extra_steps.is_some_and(|limit| steps >= limit) {
                break RolloutStop::StepLimit;
            }
            if steps == 0 && config.stop_on_existing_node && !initial.created_node {
                break RolloutStop::ExistingNode;
            }
            if resource_stop() {
                break RolloutStop::Resource;
            }
            if self.nodes.len() >= self.limits.nodes as usize
                || budget
                    .max_new_nodes
                    .is_some_and(|n| mutation.progress.new_nodes >= n)
            {
                break RolloutStop::NodeBudget;
            }
            let action = continuation_action(
                &node.branches,
                &mut self.stochastic.as_mut().unwrap().random.continuation,
            )
            .map_err(SearchError::Random)?
            .expect("active nodes have legal actions");
            let path = if let Some(edge) = node.branches[action] {
                traversals += 1;
                self.path_edge(edge, false)
            } else {
                if mutation.progress.new_edges >= budget.max_edges
                    || self.edges.len() >= self.limits.edges as usize
                {
                    break RolloutStop::BranchBudget;
                }
                let extra = self.materialize(vec![(current, action)])?;
                let path = self.path_edge(EdgeId(extra.first_edge as u32), true);
                mutation.absorb(extra);
                new_edges += 1;
                path
            };
            steps += 1;
            current = path.child.id;
            if steps == 64 {
                let observed = &self.nodes[current.0 as usize];
                k64 = Some(RolloutHorizonObservation {
                    node: self.handle(current),
                    depth: observed.depth,
                    terminal: matches!(observed.status, Status::Terminal(_)),
                });
            }
            if config.retain_edges {
                edges.push(path);
            }
            // Python's optional collision stop applies to new transposition
            // edges, not explicit traversal of an existing edge.
            if config.stop_on_existing_node && path.materialized && !path.created_node {
                break RolloutStop::ExistingNode;
            }
        };
        let node = &self.nodes[current.0 as usize];
        Ok(RolloutOutcome {
            allocation_index,
            initial,
            endpoint: self.handle(current),
            stop,
            extra_steps: steps,
            new_edges,
            traversals,
            created_nodes: mutation.progress.new_nodes - created_before
                + usize::from(initial.created_node),
            terminal_value: if matches!(node.status, Status::Terminal(_)) {
                node.direct
            } else {
                None
            },
            endpoint_value: node.effective,
            edges,
            k64,
        })
    }
}

/// Select by the game's stable legal-action order; opened edges are a fallback.
pub(super) fn continuation_action(
    branches: &[Option<EdgeId>],
    rng: &mut randomness::RandomStream,
) -> Result<Option<usize>, RandomError> {
    if branches.is_empty() {
        return Ok(None);
    }
    let openable = branches.iter().filter(|b| b.is_none()).count();
    let chosen = rng.below(if openable == 0 {
        branches.len()
    } else {
        openable
    })?;
    Ok(Some(if openable == 0 {
        chosen
    } else {
        branches
            .iter()
            .enumerate()
            .filter(|(_, b)| b.is_none())
            .nth(chosen)
            .unwrap()
            .0
    }))
}
