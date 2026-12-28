//! Incremental single-agent frontier: no graph-wide indexing during selection.
use super::randomness::{RandomError, RandomStream, RandomStreams};
use super::*;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthPolicy {
    InverseDepth,
    OpenedCountDepthIndex,
    AlternatingByStep,
}
impl DepthPolicy {
    pub fn effective(self, step: u64) -> Self {
        match self {
            Self::AlternatingByStep if step % 2 == 1 => Self::InverseDepth,
            Self::AlternatingByStep => Self::OpenedCountDepthIndex,
            x => x,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateSource {
    Direct,
    TreeChild,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandidateValue {
    pub value: Value,
    pub source: CandidateSource,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinooReport {
    pub node: NodeHandle,
    pub depth: u32,
    pub step: u64,
    pub policy: DepthPolicy,
    pub rank: usize,
    pub candidate_count: usize,
    pub candidate: CandidateValue,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Class {
    Terminal,
    Opened,
    Exact,
    Missing,
    Frontier,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DepthCounts {
    pub terminal: usize,
    pub opened: usize,
    pub exact: usize,
    pub missing: usize,
    pub frontier: usize,
}
impl DepthCounts {
    fn count(&mut self, class: Class) -> &mut usize {
        match class {
            Class::Terminal => &mut self.terminal,
            Class::Opened => &mut self.opened,
            Class::Exact => &mut self.exact,
            Class::Missing => &mut self.missing,
            Class::Frontier => &mut self.frontier,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Candidate {
    pub id: NodeId,
    pub candidate: CandidateValue,
}
fn order(a: &Candidate, b: &Candidate) -> Ordering {
    b.candidate
        .value
        .score
        .get()
        .total_cmp(&a.candidate.value.score.get())
        .then(a.id.cmp(&b.id))
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Membership {
    pub depth: u32,
    pub class: Class,
    pub candidate: Option<Candidate>,
}
#[derive(Default)]
struct Depth {
    counts: DepthCounts,
    candidates: Vec<Candidate>,
}
#[derive(Default)]
pub(super) struct Frontier {
    members: Vec<Option<Membership>>,
    depths: BTreeMap<u32, Depth>,
    active: BTreeSet<u32>,
    harmonic: Vec<f64>,
    totals: Vec<f64>,
    sum: PositiveSum,
    pub updates: u64,
}
impl Frontier {
    pub fn update(&mut self, id: NodeId, member: Membership) {
        self.members
            .resize(self.members.len().max(id.0 as usize + 1), None);
        if self.members[id.0 as usize] == Some(member) {
            return;
        }
        if let Some(old) = self.members[id.0 as usize] {
            let depth = self.depths.get_mut(&old.depth).unwrap();
            *depth.counts.count(old.class) -= 1;
            if old.class == Class::Frontier {
                let old = old.candidate.unwrap();
                let pos = depth
                    .candidates
                    .binary_search_by(|c| order(c, &old))
                    .unwrap();
                depth.candidates.remove(pos);
            }
            if depth.candidates.is_empty() {
                self.active.remove(&old.depth);
            }
        }
        let depth = self.depths.entry(member.depth).or_default();
        *depth.counts.count(member.class) += 1;
        if member.class == Class::Frontier {
            let candidate = member.candidate.unwrap();
            let pos = depth
                .candidates
                .binary_search_by(|c| order(c, &candidate))
                .unwrap_err();
            depth.candidates.insert(pos, candidate);
            self.active.insert(member.depth);
            while self.harmonic.len() < depth.candidates.len() {
                let next = self.harmonic.last().copied().unwrap_or(0.0)
                    + 1.0 / (self.harmonic.len() + 1) as f64;
                self.harmonic.push(next);
                self.sum.add(1.0 / self.harmonic.len() as f64);
                self.totals.push(self.sum.total());
            }
        }
        self.members[id.0 as usize] = Some(member);
        self.updates = self.updates.wrapping_add(1);
    }
    pub fn choose(
        &self,
        policy: DepthPolicy,
        step: u64,
        rng: &mut RandomStream,
        graph: u64,
    ) -> Result<Option<LinooReport>, RandomError> {
        let Some(&first) = self.active.first() else {
            return Ok(None);
        };
        let policy = policy.effective(step);
        let depth = match policy {
            DepthPolicy::OpenedCountDepthIndex => *self
                .active
                .iter()
                .min_by_key(|d| {
                    (
                        self.depths[d].counts.opened as u128 * (u128::from(**d) + 1),
                        **d,
                    )
                })
                .unwrap(),
            DepthPolicy::InverseDepth if self.active.len() == 1 => first,
            DepthPolicy::InverseDepth => {
                let mut sum = PositiveSum::default();
                for d in &self.active {
                    sum.add(1.0 / (f64::from(*d) + 1.0));
                }
                let total = sum.total();
                let threshold = rng.unit()? * total;
                let mut cumulative = 0.0;
                let mut selected = *self.active.last().unwrap();
                for d in &self.active {
                    cumulative += 1.0 / (f64::from(*d) + 1.0);
                    if threshold < cumulative {
                        selected = *d;
                        break;
                    }
                }
                selected
            }
            DepthPolicy::AlternatingByStep => unreachable!("resolved policy"),
        };
        let candidates = &self.depths[&depth].candidates;
        let threshold = rng.unit()? * self.totals[candidates.len() - 1];
        let index = self.harmonic[..candidates.len()]
            .partition_point(|weight| *weight <= threshold)
            .min(candidates.len() - 1);
        let selected = candidates[index];
        Ok(Some(LinooReport {
            node: NodeHandle {
                graph,
                id: selected.id,
            },
            depth,
            step,
            policy,
            rank: index + 1,
            candidate_count: candidates.len(),
            candidate: selected.candidate,
        }))
    }
    pub(super) fn candidates(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.active.iter().flat_map(|depth| {
            self.depths[depth]
                .candidates
                .iter()
                .map(|candidate| candidate.id)
        })
    }
    pub fn counts(&self) -> impl Iterator<Item = (u32, DepthCounts)> + '_ {
        self.depths.iter().map(|(d, s)| (*d, s.counts))
    }
}
pub(super) struct Stochastic {
    pub policy: DepthPolicy,
    pub step: u64,
    pub random: RandomStreams,
    pub latest: Option<LinooReport>,
    pub frontier: Frontier,
}
pub(super) struct Proposal {
    pub report: LinooReport,
    pub random: RandomStream,
}

impl<G: Game> Node<G> {
    pub fn effective_candidate(&self) -> Option<CandidateValue> {
        self.effective.map(|value| CandidateValue {
            value,
            source: if self.tree == Some(value) {
                CandidateSource::TreeChild
            } else {
                CandidateSource::Direct
            },
        })
    }
    fn membership(&self, id: NodeId) -> Membership {
        let class = if matches!(self.status, Status::Terminal(_)) {
            Class::Terminal
        } else if self.opening_complete() {
            Class::Opened
        } else if self.effective.is_some_and(Value::is_exact) {
            Class::Exact
        } else if self.effective.is_none() {
            Class::Missing
        } else {
            Class::Frontier
        };
        Membership {
            depth: self.depth,
            class,
            candidate: if class == Class::Frontier {
                self.effective_candidate()
                    .map(|candidate| Candidate { id, candidate })
            } else {
                None
            },
        }
    }
}
impl<G: Game> Search<G> {
    /// Explicitly initialize/reset the stochastic policy. Does one initial scan.
    pub fn configure_linoo(
        &mut self,
        policy: DepthPolicy,
        random: RandomStreams,
    ) -> Result<(), SearchError<G::Error>> {
        if self.pending.is_some() {
            return Err(SearchError::AwaitingEvaluation);
        }
        if !matches!(self.objective, Objective::Maximize) {
            return Err(SearchError::UnsupportedPolicy);
        }
        self.stochastic = Some(Stochastic {
            policy,
            step: 0,
            random,
            latest: None,
            frontier: Frontier::default(),
        });
        self.rebuild_frontier();
        Ok(())
    }
    pub fn last_linoo_selection(&self) -> Option<LinooReport> {
        self.stochastic.as_ref().and_then(|s| s.latest)
    }
    pub fn random_streams(&self) -> Option<&RandomStreams> {
        self.stochastic.as_ref().map(|s| &s.random)
    }
    pub fn linoo_depth_counts(&self) -> impl Iterator<Item = (u32, DepthCounts)> + '_ {
        self.stochastic.iter().flat_map(|s| s.frontier.counts())
    }
    /// Changed frontier records, not graph visits; useful for bounded profiling.
    pub fn frontier_updates(&self) -> u64 {
        self.stochastic.as_ref().map_or(0, |s| s.frontier.updates)
    }
    pub(super) fn rebuild_frontier(&mut self) {
        if let Some(stochastic) = &mut self.stochastic {
            stochastic.frontier = Frontier::default();
            for (i, node) in self.nodes.iter().enumerate() {
                let id = NodeId(i as u32);
                stochastic.frontier.update(id, node.membership(id));
            }
        }
    }
    pub(super) fn sync_frontier(&mut self, id: NodeId) {
        if let Some(stochastic) = &mut self.stochastic {
            stochastic
                .frontier
                .update(id, self.nodes[id.0 as usize].membership(id));
        }
    }
    pub(super) fn propose_linoo(&self) -> Result<Option<Proposal>, SearchError<G::Error>> {
        let state = self
            .stochastic
            .as_ref()
            .ok_or(SearchError::UnconfiguredPolicy)?;
        let step = state.step.checked_add(1).ok_or(SearchError::Capacity)?;
        let mut random = state.random.selection.clone();
        Ok(state
            .frontier
            .choose(state.policy, step, &mut random, self.graph)
            .map_err(SearchError::Random)?
            .map(|report| Proposal { report, random }))
    }
    pub(super) fn commit_linoo(&mut self, proposal: Option<Proposal>) {
        if let Some(proposal) = proposal {
            let state = self.stochastic.as_mut().unwrap();
            state.step = proposal.report.step;
            state.latest = Some(proposal.report);
            state.random.selection = proposal.random;
        }
    }
}

// Neumaier summation for finite positive weights, matching the Python 3.14
// numerical profile. Selection cumulative thresholds deliberately remain naive.
#[derive(Default)]
struct PositiveSum {
    high: f64,
    correction: f64,
}
impl PositiveSum {
    fn add(&mut self, value: f64) {
        let next = self.high + value;
        self.correction += if self.high >= value {
            (self.high - next) + value
        } else {
            (value - next) + self.high
        };
        self.high = next;
    }
    fn total(&self) -> f64 {
        self.high + self.correction
    }
}

#[cfg(test)]
mod tests;
