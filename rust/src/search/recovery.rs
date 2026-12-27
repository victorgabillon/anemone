//! Versioned settled graph snapshots; no filesystem or application durability.
use super::*;
use valanga::StateCodec;

const MAGIC: &[u8; 8] = b"ANEMONE\0";
const VERSION: u32 = 2;

/// The profile ID binds the supplied terminal scorer and objective callbacks.
/// Change it when their mathematical meaning changes; function addresses are not
/// portable identities. The objective kind is independently checked in the file.
pub struct RecoveryProfile<P, O, S> {
    pub id: &'static str,
    pub terminal_score: fn(&S, &O) -> f64,
    pub objective: Objective<P, O>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum RecoveryError<E, D> {
    Search(SearchError<E>),
    Decode(D),
    Invalid(&'static str),
}
impl<E: fmt::Debug, D: fmt::Debug> fmt::Display for RecoveryError<E, D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "recovery error: {self:?}")
    }
}
impl<E: Error + 'static, D: Error + 'static> Error for RecoveryError<E, D> {}

type ResultFor<G, T> = Result<T, RecoveryError<<G as Game>::Error, <G as StateCodec>::DecodeError>>;

struct Writer(Vec<u8>);
impl Writer {
    fn u8(&mut self, n: u8) {
        self.0.push(n);
    }
    fn u32(&mut self, n: u32) {
        self.0.extend(n.to_le_bytes());
    }
    fn u64(&mut self, n: u64) {
        self.0.extend(n.to_le_bytes());
    }
    fn bytes(&mut self, bytes: &[u8]) {
        self.u64(bytes.len() as u64);
        self.0.extend(bytes);
    }
    fn value(&mut self, value: Option<Value>) {
        match value {
            None => self.u8(0),
            Some(v) => {
                self.u8(match v.certainty {
                    Certainty::Estimate => 1,
                    Certainty::Terminal => 2,
                    Certainty::Forced => 3,
                });
                self.u64(v.score.get().to_bits());
            }
        }
    }
    fn proof(&mut self, proof: Option<ProvenOutcome>) {
        self.u8(match proof {
            None => 0,
            Some(ProvenOutcome::Win(Side::Max)) => 1,
            Some(ProvenOutcome::Win(Side::Min)) => 2,
            Some(ProvenOutcome::Draw) => 3,
        });
    }
}
struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8], &'static str> {
        if count > self.0.len() {
            return Err("truncated snapshot");
        }
        let (head, tail) = self.0.split_at(count);
        self.0 = tail;
        Ok(head)
    }
    fn u8(&mut self) -> Result<u8, &'static str> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, &'static str> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, &'static str> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn count(&mut self) -> Result<usize, &'static str> {
        usize::try_from(self.u64()?).map_err(|_| "oversized count")
    }
    fn bytes(&mut self) -> Result<&'a [u8], &'static str> {
        let len = self.count()?;
        self.take(len)
    }
    fn value(&mut self) -> Result<Option<Value>, &'static str> {
        let certainty = match self.u8()? {
            0 => return Ok(None),
            1 => Certainty::Estimate,
            2 => Certainty::Terminal,
            3 => Certainty::Forced,
            _ => return Err("invalid certainty"),
        };
        let raw = f64::from_bits(self.u64()?);
        let score = Score::new(raw).map_err(|_| "nonfinite value")?;
        if score.get().to_bits() != raw.to_bits() {
            return Err("noncanonical score");
        }
        Ok(Some(Value { score, certainty }))
    }
    fn proof(&mut self) -> Result<Option<ProvenOutcome>, &'static str> {
        Ok(match self.u8()? {
            0 => None,
            1 => Some(ProvenOutcome::Win(Side::Max)),
            2 => Some(ProvenOutcome::Win(Side::Min)),
            3 => Some(ProvenOutcome::Draw),
            _ => return Err("invalid proof"),
        })
    }
}

fn policy_tag(policy: DepthPolicy) -> u8 {
    match policy {
        DepthPolicy::InverseDepth => 0,
        DepthPolicy::OpenedCountDepthIndex => 1,
        DepthPolicy::AlternatingByStep => 2,
    }
}
impl Writer {
    fn random(&mut self, rng: &randomness::RandomStream) {
        use randomness::{RandomDraw, RandomKind};
        self.u64(rng.draws);
        match &rng.kind {
            RandomKind::ChaCha(rng) => {
                self.u8(0);
                self.0.extend(rng.get_seed());
                self.u64(rng.get_stream());
                let position = rng.get_word_pos();
                self.u64(position as u64);
                self.u64((position >> 64) as u64);
            }
            RandomKind::Tape(draws) => {
                self.u8(1);
                self.u64(draws.len() as u64);
                for draw in draws {
                    match *draw {
                        RandomDraw::Unit(x) => {
                            self.u8(0);
                            self.u64(x.to_bits());
                        }
                        RandomDraw::Below { bound, value } => {
                            self.u8(1);
                            self.u64(bound as u64);
                            self.u64(value as u64);
                        }
                    }
                }
            }
        }
    }
    fn stochastic(&mut self, state: Option<&Stochastic>) {
        let Some(state) = state else {
            self.u8(0);
            return;
        };
        self.u8(1);
        self.u8(policy_tag(state.policy));
        self.u64(state.step);
        self.random(&state.random.selection);
        self.random(&state.random.allocation);
        self.random(&state.random.continuation);
        let Some(report) = state.latest else {
            self.u8(0);
            return;
        };
        self.u8(1);
        self.u32(report.node.id.0);
        self.u32(report.depth);
        self.u64(report.step);
        self.u8(policy_tag(report.policy));
        self.u64(report.rank as u64);
        self.u64(report.candidate_count as u64);
        self.value(Some(report.candidate.value));
        self.u8(match report.candidate.source {
            CandidateSource::Direct => 0,
            CandidateSource::TreeChild => 1,
        });
    }
}
impl Reader<'_> {
    fn policy(&mut self) -> Result<DepthPolicy, &'static str> {
        match self.u8()? {
            0 => Ok(DepthPolicy::InverseDepth),
            1 => Ok(DepthPolicy::OpenedCountDepthIndex),
            2 => Ok(DepthPolicy::AlternatingByStep),
            _ => Err("invalid depth policy"),
        }
    }
    fn random(&mut self) -> Result<randomness::RandomStream, &'static str> {
        use randomness::{RandomDraw, RandomKind, RandomStream};
        let consumed = self.u64()?;
        let mut rng = match self.u8()? {
            0 => {
                let seed = self.take(32)?.try_into().unwrap();
                let stream = self.u64()?;
                let position = u128::from(self.u64()?) | (u128::from(self.u64()?) << 64);
                if position >= 1u128 << 68 {
                    return Err("invalid random position");
                }
                let mut rng = RandomStream::seeded(seed, stream);
                if let RandomKind::ChaCha(inner) = &mut rng.kind {
                    inner.set_word_pos(position);
                }
                rng
            }
            1 => {
                let count = self.count()?;
                if count > self.0.len() / 9 || consumed > count as u64 {
                    return Err("invalid random tape length/cursor");
                }
                let mut draws = Vec::with_capacity(count);
                for _ in 0..count {
                    draws.push(match self.u8()? {
                        0 => RandomDraw::Unit(f64::from_bits(self.u64()?)),
                        1 => RandomDraw::Below {
                            bound: self.count()?,
                            value: self.count()?,
                        },
                        _ => return Err("invalid random draw tag"),
                    });
                }
                RandomStream::tape(draws).map_err(|_| "invalid random tape")?
            }
            _ => return Err("invalid random profile"),
        };
        rng.draws = consumed;
        Ok(rng)
    }
    fn stochastic(&mut self) -> Result<Option<Stochastic>, &'static str> {
        match self.u8()? {
            0 => return Ok(None),
            1 => {}
            _ => return Err("invalid stochastic tag"),
        }
        let policy = self.policy()?;
        let step = self.u64()?;
        let random = randomness::RandomStreams {
            selection: self.random()?,
            allocation: self.random()?,
            continuation: self.random()?,
        };
        let latest = match self.u8()? {
            0 if step == 0 => None,
            1 if step > 0 => {
                let node = NodeHandle {
                    graph: 0,
                    id: NodeId(self.u32()?),
                };
                let depth = self.u32()?;
                let report_step = self.u64()?;
                let report_policy = self.policy()?;
                let rank = self.count()?;
                let candidate_count = self.count()?;
                let value = self.value()?.ok_or("missing candidate value")?;
                let source = match self.u8()? {
                    0 => CandidateSource::Direct,
                    1 => CandidateSource::TreeChild,
                    _ => return Err("invalid candidate source"),
                };
                if rank == 0
                    || rank > candidate_count
                    || value.is_exact()
                    || report_step != step
                    || report_policy != policy.effective(step)
                {
                    return Err("invalid selection report");
                }
                Some(LinooReport {
                    node,
                    depth,
                    step,
                    policy: report_policy,
                    rank,
                    candidate_count,
                    candidate: CandidateValue { value, source },
                })
            }
            _ => return Err("invalid selector counter/report"),
        };
        Ok(Some(Stochastic {
            policy,
            step,
            random,
            latest,
            frontier: linoo::Frontier::default(),
        }))
    }
}

impl<G: StateCodec> Search<G> {
    /// Capture only a settled graph. Caller owns any file write/publication policy.
    pub fn snapshot(&self, profile_id: &str) -> ResultFor<G, Vec<u8>> {
        if self.pending.is_some() {
            return Err(RecoveryError::Search(SearchError::AwaitingEvaluation));
        }
        if profile_id.is_empty() {
            return Err(RecoveryError::Invalid("empty evaluation profile"));
        }
        let mut w = Writer(MAGIC.to_vec());
        w.u32(VERSION);
        w.bytes(self.game.codec_id().as_bytes());
        w.bytes(profile_id.as_bytes());
        w.u8(self.objective.tag());
        w.u32(self.limits.nodes);
        w.u32(self.limits.edges);
        w.u64(self.uniform_depth as u64);
        w.u64(self.generation);
        w.u64(self.next_batch);
        w.stochastic(self.stochastic.as_ref());
        w.u64(self.nodes.len() as u64);
        w.u64(self.edges.len() as u64);
        for n in &self.nodes {
            w.bytes(&self.game.encode_state(&n.state));
            w.bytes(&self.game.encode_identity(&self.game.identity(&n.state)));
            w.u32(n.depth);
            w.u64(n.actions.len() as u64);
            for action in &n.actions {
                w.bytes(&self.game.encode_action(action));
            }
            w.value(n.direct);
            w.value(n.tree);
            w.value(n.effective);
            w.proof(n.outcome);
            w.u64(n.best.map_or(u64::MAX, |e| u64::from(e.0)));
            w.u64(n.best_child_pv_revision);
            w.u64(n.pv_revision);
            w.u64(n.prediction_revision);
            match n.evaluator_generation {
                None => w.u8(0),
                Some(g) => {
                    w.u8(1);
                    w.u64(g);
                }
            }
        }
        for e in &self.edges {
            w.u32(e.parent.0);
            w.u32(e.child.0);
            w.u64(e.action as u64);
        }
        Ok(w.0)
    }

    /// Validate into a new owner. Old handles and tickets cannot address it.
    /// `limits` caps restoration allocations; stored capacity is also preserved.
    pub fn restore(
        game: G,
        bytes: &[u8],
        profile: RecoveryProfile<G::Player, G::Outcome, G::State>,
        limits: Limits,
    ) -> ResultFor<G, Self> {
        use RecoveryError::{Invalid, Search as SearchFailure};
        let mut r = Reader(bytes);
        if r.take(8).map_err(Invalid)? != MAGIC {
            return Err(Invalid("unsupported snapshot magic"));
        }
        let version = r.u32().map_err(Invalid)?;
        if version != 1 && version != VERSION {
            return Err(Invalid("unsupported snapshot version"));
        }
        if r.bytes().map_err(Invalid)? != game.codec_id().as_bytes() {
            return Err(Invalid("incompatible game codec"));
        }
        if profile.id.is_empty() || r.bytes().map_err(Invalid)? != profile.id.as_bytes() {
            return Err(Invalid("incompatible evaluation profile"));
        }
        if r.u8().map_err(Invalid)? != profile.objective.tag() {
            return Err(Invalid("incompatible objective"));
        }
        let stored_limits = Limits {
            nodes: r.u32().map_err(Invalid)?,
            edges: r.u32().map_err(Invalid)?,
        };
        let uniform_depth = r.count().map_err(Invalid)?;
        let generation = r.u64().map_err(Invalid)?;
        let next_batch = r.u64().map_err(Invalid)?;
        let stochastic = if version == 1 {
            None
        } else {
            r.stochastic().map_err(Invalid)?
        };
        if stochastic.is_some() && !matches!(profile.objective, Objective::Maximize) {
            return Err(Invalid("incompatible Linoo objective"));
        }
        let count = r.count().map_err(Invalid)?;
        let edge_count = r.count().map_err(Invalid)?;
        if count == 0
            || count > limits.nodes as usize
            || count > stored_limits.nodes as usize
            || edge_count > limits.edges as usize
            || edge_count > stored_limits.edges as usize
            || count > r.0.len() / 64
            || edge_count > r.0.len() / 16
            || next_batch == 0
        {
            return Err(Invalid("invalid capacity or counters"));
        }
        let graph = NEXT_GRAPH
            .try_update(AtomicOrdering::Relaxed, AtomicOrdering::Relaxed, |n| {
                n.checked_add(1)
            })
            .map_err(|_| SearchFailure(SearchError::Capacity))?;
        let mut search = Self {
            game,
            terminal_score: profile.terminal_score,
            objective: profile.objective,
            graph,
            nodes: Vec::with_capacity(count),
            edges: Vec::with_capacity(edge_count),
            lookup: HashMap::new(),
            layers: Vec::new(),
            uniform_depth,
            generation,
            next_batch,
            pending: None,
            limits: stored_limits,
            stochastic,
        };
        for index in 0..count {
            let encoded = r.bytes().map_err(Invalid)?;
            let state = search
                .game
                .decode_state(encoded)
                .map_err(RecoveryError::Decode)?;
            if search.game.encode_state(&state) != encoded {
                return Err(Invalid("noncanonical state"));
            }
            let key = search.game.identity(&state);
            if r.bytes().map_err(Invalid)? != search.game.encode_identity(&key) {
                return Err(Invalid("incompatible exact identity"));
            }
            let depth = r.u32().map_err(Invalid)?;
            if depth as usize >= count || (index == 0) != (depth == 0) {
                return Err(Invalid("invalid node depth"));
            }
            let mut node = Self::make_node(
                &search.game,
                profile.terminal_score,
                profile.objective,
                state,
                depth,
            )
            .map_err(SearchFailure)?;
            if r.count().map_err(Invalid)? != node.actions.len() {
                return Err(Invalid("changed legal actions"));
            }
            for action in &node.actions {
                if r.bytes().map_err(Invalid)? != search.game.encode_action(action) {
                    return Err(Invalid("changed action order or identity"));
                }
            }
            let direct = r.value().map_err(Invalid)?;
            match node.status {
                Status::Terminal(_) if node.direct != direct => {
                    return Err(Invalid("changed terminal value"));
                }
                Status::Active(_)
                    if !direct.is_some_and(|v| v.certainty == Certainty::Estimate) =>
                {
                    return Err(Invalid("nonterminal direct evidence"));
                }
                _ => {}
            }
            node.direct = direct;
            node.tree = r.value().map_err(Invalid)?;
            node.effective = r.value().map_err(Invalid)?;
            let proof = r.proof().map_err(Invalid)?;
            if matches!(node.status, Status::Terminal(_)) && proof != node.outcome {
                return Err(Invalid("changed terminal outcome"));
            }
            node.outcome = proof;
            let best = r.u64().map_err(Invalid)?;
            node.best = if best == u64::MAX {
                None
            } else if best < edge_count as u64 {
                Some(EdgeId(best as u32))
            } else {
                return Err(Invalid("invalid best edge"));
            };
            node.best_child_pv_revision = r.u64().map_err(Invalid)?;
            node.pv_revision = r.u64().map_err(Invalid)?;
            node.prediction_revision = r.u64().map_err(Invalid)?;
            node.evaluator_generation = match r.u8().map_err(Invalid)? {
                0 => None,
                1 => Some(r.u64().map_err(Invalid)?),
                _ => return Err(Invalid("invalid evaluator generation")),
            };
            if node.effective.is_none() || node.evaluator_generation.is_some_and(|g| g > generation)
            {
                return Err(Invalid("unsettled value or invalid provenance"));
            }
            match node.status {
                Status::Terminal(_)
                    if node.prediction_revision != 0 || node.evaluator_generation.is_some() =>
                {
                    return Err(Invalid("terminal prediction provenance"));
                }
                Status::Active(_)
                    if node.prediction_revision == 0 || node.evaluator_generation.is_none() =>
                {
                    return Err(Invalid("missing estimate provenance"));
                }
                _ => {}
            }
            let id = NodeId(index as u32);
            if search.lookup.insert((depth, key), id).is_some() {
                return Err(Invalid("duplicate depth-qualified identity"));
            }
            search
                .layers
                .resize_with(search.layers.len().max(depth as usize + 1), Vec::new);
            search.layers[depth as usize].push(id);
            search.nodes.push(node);
        }
        if uniform_depth > search.layers.len() {
            return Err(Invalid("invalid selector cursor"));
        }
        for index in 0..edge_count {
            let parent = r.u32().map_err(Invalid)? as usize;
            let child = r.u32().map_err(Invalid)? as usize;
            let action = r.count().map_err(Invalid)?;
            if parent >= count
                || child >= count
                || action >= search.nodes[parent].actions.len()
                || search.nodes[child].depth != search.nodes[parent].depth + 1
                || search.nodes[parent].branches[action].is_some()
            {
                return Err(Invalid("invalid edge"));
            }
            let next = search
                .game
                .transition(
                    &search.nodes[parent].state,
                    &search.nodes[parent].actions[action],
                )
                .map_err(|e| SearchFailure(SearchError::Game(e)))?
                .state;
            if search.game.identity(&next) != search.game.identity(&search.nodes[child].state) {
                return Err(Invalid("edge successor identity mismatch"));
            }
            let id = EdgeId(index as u32);
            search.nodes[parent].branches[action] = Some(id);
            search.nodes[parent].outgoing.push(id);
            search.nodes[child].incoming.push(id);
            search.edges.push(Edge {
                parent: NodeId(parent as u32),
                child: NodeId(child as u32),
                action,
            });
        }
        if !r.0.is_empty() {
            return Err(Invalid("trailing snapshot data"));
        }
        if search.nodes.iter().skip(1).any(|n| n.incoming.is_empty()) {
            return Err(Invalid("unreachable node"));
        }
        // Validate cached values, proofs, best edges and child PV revisions by an
        // independent traversal of the restored topology, never trusting caches.
        for depth in (0..search.layers.len()).rev() {
            for i in 0..search.layers[depth].len() {
                let id = search.layers[depth][i];
                if search.recompute(id) {
                    return Err(Invalid(
                        "inconsistent backup, evidence or principal variation",
                    ));
                }
            }
        }
        if let Some(state) = &mut search.stochastic
            && let Some(latest) = &mut state.latest
        {
            let node = search
                .nodes
                .get(latest.node.id.0 as usize)
                .ok_or(Invalid("invalid selector node"))?;
            if latest.depth != node.depth {
                return Err(Invalid("invalid selector depth"));
            }
            latest.node.graph = search.graph;
        }
        search.rebuild_frontier();
        Ok(search)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use atomheart::integer_reduction::{IntegerReduction, ReachedOne, State};

    fn terminal(_: &State, _: &ReachedOne) -> f64 {
        1.0
    }

    #[test]
    fn v1_nonstochastic_snapshots_remain_readable() {
        let mut live = Search::new(IntegerReduction, State::new(8).unwrap(), terminal).unwrap();
        live.evaluate_pending(|_, _| 0.0).unwrap();
        let v2 = live.snapshot("legacy-integer").unwrap();
        let mut reader = Reader(&v2);
        reader.take(12).unwrap();
        reader.bytes().unwrap();
        reader.bytes().unwrap();
        reader.take(1 + 8 + 24).unwrap(); // objective, capacities, three cursors
        let offset = v2.len() - reader.0.len();
        assert_eq!(reader.u8().unwrap(), 0);
        // v1 is exactly this layout without the stochastic presence byte.
        let mut v1 = v2.clone();
        v1.remove(offset);
        v1[8..12].copy_from_slice(&1u32.to_le_bytes());
        let restored = Search::restore(
            IntegerReduction,
            &v1,
            RecoveryProfile {
                id: "legacy-integer",
                terminal_score: terminal,
                objective: Objective::Maximize,
            },
            Limits::default(),
        )
        .unwrap();
        assert_eq!(restored.snapshot("legacy-integer").unwrap(), v2);
        assert!(restored.random_streams().is_none());
    }

    #[test]
    fn random_profiles_validate_and_restore_tape_cursors_and_word_boundaries() {
        use randomness::{RandomDraw, RandomStream};
        for consumed in [0, 1, 7, 31, 32, 33, 65] {
            let mut rng = RandomStream::seeded([5; 32], 2);
            for _ in 0..consumed {
                rng.below(3).unwrap();
            }
            let mut writer = Writer(Vec::new());
            writer.random(&rng);
            let mut restored = Reader(&writer.0).random().unwrap();
            for bound in [1, 2, 3, 7, 31, 255] {
                assert_eq!(rng.below(bound), restored.below(bound));
                assert_eq!(rng.unit(), restored.unit());
            }
        }
        let mut tape = RandomStream::tape(vec![
            RandomDraw::Unit(0.5),
            RandomDraw::Below { bound: 3, value: 2 },
        ])
        .unwrap();
        tape.unit().unwrap();
        let mut writer = Writer(Vec::new());
        writer.random(&tape);
        let mut restored = Reader(&writer.0).random().unwrap();
        assert_eq!(restored.below(3).unwrap(), 2);
        let mut invalid = writer.0.clone();
        invalid[..8].copy_from_slice(&3u64.to_le_bytes());
        assert!(Reader(&invalid).random().is_err());
        invalid = writer.0.clone();
        invalid[8] = 99;
        assert!(Reader(&invalid).random().is_err());
        let mut rng = Writer(Vec::new());
        rng.random(&RandomStream::seeded([0; 32], 0));
        let last = rng.0.len() - 1;
        rng.0[last] = 255;
        assert!(Reader(&rng.0).random().is_err());
    }

    #[test]
    fn restored_pv_token_wraps_and_continues_without_overflow() {
        let mut live = Search::new(IntegerReduction, State::new(8).unwrap(), terminal).unwrap();
        live.evaluate_pending(|_, _| 0.0).unwrap();
        live.advance(
            Selection::Uniform,
            Budget {
                max_edges: 2,
                admission: Admission::Complete,
            },
        )
        .unwrap();
        live.evaluate_pending(|_, _| 0.0).unwrap();
        live.nodes[0].pv_revision = u64::MAX - 1;
        let bytes = live.snapshot("integer-one-v1").unwrap();
        let mut restored = Search::restore(
            IntegerReduction,
            &bytes,
            RecoveryProfile {
                id: "integer-one-v1",
                terminal_score: terminal,
                objective: Objective::Maximize,
            },
            Limits::default(),
        )
        .unwrap();
        let four = restored.find(1, 4).unwrap();
        let seven = restored.find(1, 7).unwrap();
        restored.patch_estimates(0, &[(four, 1.0)]).unwrap();
        assert_eq!(
            restored.node(restored.root()).unwrap().pv_revision(),
            u64::MAX
        );
        restored.patch_estimates(0, &[(seven, 2.0)]).unwrap();
        assert_eq!(restored.node(restored.root()).unwrap().pv_revision(), 0);
        assert_eq!(restored.recommendation().unwrap().unwrap().child, seven);
    }
}
