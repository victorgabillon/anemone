//! Selected reevaluation uses the same atomic ticket protocol as new positions.
use super::*;

/// Which prediction slots a consumer may refresh. Neither policy revokes proofs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EstimatePolicy {
    /// Historical native behavior: skip every effective exact value.
    ProtectExactEffective,
    /// Chipiron model-write contract: refresh estimated direct slots, including
    /// beneath complete exact trees; protect direct and incomplete-tree proofs.
    RefreshEstimatedDirect,
}
impl EstimatePolicy {
    /// Test a borrowed node using the same eligibility rule as requests and patches.
    pub fn permits<G: Game>(self, node: &Node<G>) -> bool {
        match self {
            Self::ProtectExactEffective => !node.effective.is_some_and(Value::is_exact),
            Self::RefreshEstimatedDirect => {
                node.direct.is_some_and(|v| !v.is_exact())
                    && (node.opening_complete() || !node.tree.is_some_and(Value::is_exact))
            }
        }
    }
}

/// Stable request populations; eligibility is determined by the selected policy.
/// Limits count unique eligible nodes, not edges or examined candidates.
#[derive(Debug, Clone, Copy)]
pub enum ReevaluationScope<'a> {
    /// Caller order; all supplied handles are validated, duplicates retain first position.
    Nodes(&'a [NodeHandle]),
    /// Existing root edges in insertion order, deduplicating parallel children.
    RootChildren,
    /// Current best path below the root, in path order.
    PrincipalVariation,
    /// Configured Linoo frontier, depth ascending then priority/creation order.
    /// This is distinct from Python's recursive branch-frontier refresh scope.
    Frontier,
    /// No outgoing edges; depth then creation order. May examine the whole graph.
    Leaves,
    /// Depth then creation order. May examine the whole graph.
    All,
}

impl<G: Game> Search<G> {
    /// Request up to `limit` unique nonexact predictions without changing values.
    ///
    /// Returns `None` for an empty population. Only one batch may be outstanding;
    /// expansion, patches and snapshots wait for it. `set_evaluator_for_future`
    /// reissues outstanding requests under the new generation. Invalid responses
    /// leave the batch retryable; accepted responses use existing all-parent backup.
    ///
    /// Explicit nodes/root children/PV access only their selected structures.
    /// Frontier uses the existing Linoo index, requiring it to be configured.
    /// All/Leaves deliberately scan in layer order until the limit is reached.
    pub fn request_reevaluation(
        &mut self,
        scope: ReevaluationScope<'_>,
        limit: usize,
    ) -> Result<Option<EvaluationBatch>, SearchError<G::Error>> {
        self.request_reevaluation_with_policy(scope, limit, EstimatePolicy::ProtectExactEffective)
    }

    /// Explicit direct-slot policy, using the same ordered atomic request protocol.
    /// Complete-tree refresh changes prediction provenance even if search values,
    /// proofs and the principal variation stay unchanged. EMA remains caller-owned.
    pub fn request_reevaluation_with_policy(
        &mut self,
        scope: ReevaluationScope<'_>,
        limit: usize,
        policy: EstimatePolicy,
    ) -> Result<Option<EvaluationBatch>, SearchError<G::Error>> {
        if self.pending.is_some() {
            return Err(SearchError::AwaitingEvaluation);
        }
        // Validate the entire explicit input, even an invalid tail beyond the limit.
        if let ReevaluationScope::Nodes(handles) = scope {
            for &handle in handles {
                self.checked(handle)?;
            }
        }
        if matches!(scope, ReevaluationScope::Frontier) && self.stochastic.is_none() {
            return Err(SearchError::UnconfiguredPolicy);
        }
        if limit == 0 {
            return Ok(None);
        }
        let mut seen = BTreeSet::new();
        let mut requests = Vec::new();
        let mut take = |id: NodeId| {
            let node = &self.nodes[id.0 as usize];
            if policy.permits(node) && seen.insert(id) {
                requests.push(id);
            }
            requests.len() == limit
        };
        match scope {
            ReevaluationScope::Nodes(handles) => {
                for handle in handles {
                    if take(handle.id) {
                        break;
                    }
                }
            }
            ReevaluationScope::RootChildren => {
                for edge in &self.nodes[0].outgoing {
                    if take(self.edges[edge.0 as usize].child) {
                        break;
                    }
                }
            }
            ReevaluationScope::PrincipalVariation => {
                let mut id = NodeId(0);
                while let Some(edge) = self.nodes[id.0 as usize].best {
                    id = self.edges[edge.0 as usize].child;
                    if take(id) {
                        break;
                    }
                }
            }
            ReevaluationScope::Frontier => {
                for id in self.stochastic.as_ref().unwrap().frontier.candidates() {
                    if take(id) {
                        break;
                    }
                }
            }
            ReevaluationScope::Leaves | ReevaluationScope::All => {
                for &id in self.layers.iter().flatten() {
                    if matches!(scope, ReevaluationScope::Leaves)
                        && !self.nodes[id.0 as usize].outgoing.is_empty()
                    {
                        continue;
                    }
                    if take(id) {
                        break;
                    }
                }
            }
        }
        if requests.is_empty() {
            return Ok(None);
        }
        if self.next_batch == u64::MAX
            || requests
                .iter()
                .any(|id| self.nodes[id.0 as usize].prediction_revision == u64::MAX)
        {
            return Err(SearchError::Capacity);
        }
        self.set_pending(requests.clone(), requests, Progress::default());
        Ok(self.pending_evaluation())
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static RECOMPUTATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
#[path = "evaluation_tests.rs"]
mod tests;
