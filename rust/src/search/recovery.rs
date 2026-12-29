//! Versioned settled graph snapshots; no filesystem or application durability.
use super::*;
use std::{collections::HashSet, mem::size_of};
use valanga::StateCodec;

const MAGIC: &[u8; 8] = b"ANEMONE\0";
const VERSION: u32 = 3;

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

struct Writer(Vec<u8>, usize, Option<&'static str>);
impl Writer {
    fn new(bytes: Vec<u8>, limit: usize) -> Self {
        let error = (bytes.len() > limit).then_some("snapshot exceeds byte limit");
        Self(bytes, limit, error)
    }
    fn append(&mut self, bytes: &[u8]) {
        if self.2.is_some() {
            return;
        }
        let Some(length) = self
            .0
            .len()
            .checked_add(bytes.len())
            .filter(|&n| n <= self.1)
        else {
            self.2 = Some("snapshot exceeds byte limit");
            return;
        };
        if length > self.0.capacity() {
            let capacity = length
                .max(self.0.capacity().saturating_mul(2))
                .max(256)
                .min(self.1);
            if self.0.try_reserve_exact(capacity - self.0.len()).is_err() {
                self.2 = Some("snapshot allocation failed");
                return;
            }
        }
        self.0.extend_from_slice(bytes);
    }
    fn u8(&mut self, n: u8) {
        self.append(&[n]);
    }
    fn u32(&mut self, n: u32) {
        self.append(&n.to_le_bytes());
    }
    fn u64(&mut self, n: u64) {
        self.append(&n.to_le_bytes());
    }
    fn bytes(&mut self, bytes: &[u8]) {
        self.u64(bytes.len() as u64);
        self.append(bytes);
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

/// First-use IDs depend only on node/action order, never randomized hash order.
/// Keys own each distinct encoding once; no per-node ID inventory is retained.
#[derive(Default)]
struct ActionWriter {
    ids: HashMap<Vec<u8>, u32>,
    key_capacity: usize,
}
impl ActionWriter {
    fn write(&mut self, bytes: Vec<u8>, writer: &mut Writer) {
        if writer.2.is_some() {
            return;
        }
        if let Some(&id) = self.ids.get(&bytes) {
            writer.u8(0);
            writer.u32(id);
            return;
        }
        let Ok(id) = u32::try_from(self.ids.len()) else {
            writer.2 = Some("action dictionary exceeds u32 IDs");
            return;
        };
        // Give the temporary dictionary its own allowance of at most the output
        // budget. The conservative metadata charge includes spare hash buckets;
        // allocator overhead is not a process-RSS guarantee.
        let capacity = if self.ids.len() == self.ids.capacity() {
            self.ids.capacity().saturating_mul(2).saturating_add(3)
        } else {
            self.ids.capacity()
        };
        let keys = self.key_capacity.saturating_add(bytes.capacity());
        let metadata = capacity.saturating_mul(2 * size_of::<(Vec<u8>, u32)>());
        if keys.saturating_add(metadata) > writer.1 {
            writer.2 = Some("action dictionary exceeds byte allowance");
            return;
        }
        if self.ids.try_reserve(1).is_err() {
            writer.2 = Some("action dictionary allocation failed");
            return;
        }
        writer.u8(1);
        writer.bytes(&bytes);
        if writer.2.is_none() {
            self.key_capacity = keys;
            self.ids.insert(bytes, id);
        }
    }
}

#[derive(Default)]
struct ActionReader<'a> {
    entries: Vec<&'a [u8]>,
    unique: HashSet<&'a [u8]>,
}
impl<'a> ActionReader<'a> {
    fn read(&mut self, reader: &mut Reader<'a>) -> Result<&'a [u8], &'static str> {
        match reader.u8()? {
            0 => self
                .entries
                .get(reader.u32()? as usize)
                .copied()
                .ok_or("invalid action dictionary reference"),
            1 => {
                let bytes = reader.bytes()?;
                if self.entries.len() > u32::MAX as usize || self.unique.contains(bytes) {
                    return Err("noncanonical action dictionary definition");
                }
                self.entries
                    .try_reserve(1)
                    .map_err(|_| "action dictionary allocation failed")?;
                self.unique
                    .try_reserve(1)
                    .map_err(|_| "action dictionary allocation failed")?;
                self.unique.insert(bytes);
                self.entries.push(bytes);
                Ok(bytes)
            }
            _ => Err("invalid action dictionary tag"),
        }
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
        if self.2.is_some() {
            return;
        }
        self.u64(rng.draws);
        match &rng.kind {
            RandomKind::ChaCha(rng) => {
                self.u8(0);
                self.append(&rng.get_seed());
                self.u64(rng.get_stream());
                let position = rng.get_word_pos();
                self.u64(position as u64);
                self.u64((position >> 64) as u64);
            }
            RandomKind::Tape(draws) => {
                self.u8(1);
                self.u64(draws.len() as u64);
                for draw in draws {
                    if self.2.is_some() {
                        return;
                    }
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
        let mut bytes = Vec::new();
        self.snapshot_into(profile_id, &mut bytes, usize::MAX)?;
        Ok(bytes)
    }

    /// Append a settled snapshot without making an intermediate graph-byte copy.
    /// `max_total_bytes` includes the caller's existing prefix. On error the
    /// prefix is preserved exactly; the graph and its RNG streams never change.
    /// The temporary action dictionary receives the same byte allowance, apart
    /// from allocator overhead; game encoders retain ownership of their payloads.
    pub fn snapshot_into(
        &self,
        profile_id: &str,
        bytes: &mut Vec<u8>,
        max_total_bytes: usize,
    ) -> ResultFor<G, ()> {
        if self.pending.is_some() {
            return Err(RecoveryError::Search(SearchError::AwaitingEvaluation));
        }
        if profile_id.is_empty() {
            return Err(RecoveryError::Invalid("empty evaluation profile"));
        }
        let prefix = bytes.len();
        let mut w = Writer::new(std::mem::take(bytes), max_total_bytes);
        self.write_snapshot(profile_id, &mut w, VERSION);
        let error = w.2;
        if error.is_some() {
            w.0.truncate(prefix);
        }
        *bytes = w.0;
        match error {
            Some(error) => Err(RecoveryError::Invalid(error)),
            None => Ok(()),
        }
    }

    fn write_snapshot(&self, profile_id: &str, w: &mut Writer, version: u32) {
        w.append(MAGIC);
        w.u32(version);
        w.bytes(self.game.codec_id().as_bytes());
        w.bytes(profile_id.as_bytes());
        w.u8(self.objective.tag());
        w.u32(self.limits.nodes);
        w.u32(self.limits.edges);
        w.u64(self.uniform_depth as u64);
        w.u64(self.generation);
        w.u64(self.next_batch);
        if version >= 2 {
            w.stochastic(self.stochastic.as_ref());
        }
        w.u64(self.nodes.len() as u64);
        w.u64(self.edges.len() as u64);
        let mut actions = ActionWriter::default();
        for n in &self.nodes {
            if w.2.is_some() {
                return;
            }
            let state = self.game.encode_state(&n.state);
            let identity = self.game.encode_identity(&self.game.identity(&n.state));
            w.bytes(&state);
            if version >= 3 && identity == state {
                w.u8(0);
            } else {
                if version >= 3 {
                    w.u8(1);
                }
                w.bytes(&identity);
            }
            w.u32(n.depth);
            w.u64(n.actions.len() as u64);
            for action in &n.actions {
                if w.2.is_some() {
                    return;
                }
                let encoded = self.game.encode_action(action);
                if version >= 3 {
                    actions.write(encoded, w);
                } else {
                    w.bytes(&encoded);
                }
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
            if w.2.is_some() {
                return;
            }
            w.u32(e.parent.0);
            w.u32(e.child.0);
            w.u64(e.action as u64);
        }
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
        if !(1..=VERSION).contains(&version) {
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
        let mut actions = ActionReader::default();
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
            let identity = if version < 3 {
                r.bytes().map_err(Invalid)?
            } else {
                match r.u8().map_err(Invalid)? {
                    0 => encoded,
                    1 => {
                        let identity = r.bytes().map_err(Invalid)?;
                        if identity == encoded {
                            return Err(Invalid("noncanonical exact identity alias"));
                        }
                        identity
                    }
                    _ => return Err(Invalid("invalid exact identity tag")),
                }
            };
            if identity != search.game.encode_identity(&key) {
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
                let encoded = if version < 3 {
                    r.bytes().map_err(Invalid)?
                } else {
                    actions.read(&mut r).map_err(Invalid)?
                };
                if encoded != search.game.encode_action(action) {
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
    fn v1_and_v2_nonstochastic_snapshots_remain_readable() {
        let mut live = Search::new(IntegerReduction, State::new(8).unwrap(), terminal).unwrap();
        live.evaluate_pending(|_, _| 0.0).unwrap();
        for _ in 0..2 {
            live.advance(
                Selection::Uniform,
                Budget {
                    max_edges: 100,
                    admission: Admission::Complete,
                },
            )
            .unwrap();
            live.evaluate_pending(|s, _| s.value() as f64).unwrap();
        }
        let current = live.snapshot("legacy-integer").unwrap();
        for version in [1, 2] {
            let mut writer = Writer::new(Vec::new(), usize::MAX);
            live.write_snapshot("legacy-integer", &mut writer, version);
            let restored = Search::restore(
                IntegerReduction,
                &writer.0,
                RecoveryProfile {
                    id: "legacy-integer",
                    terminal_score: terminal,
                    objective: Objective::Maximize,
                },
                Limits::default(),
            )
            .unwrap();
            assert_eq!(restored.snapshot("legacy-integer").unwrap(), current);
            assert!(restored.random_streams().is_none());
        }
    }

    #[test]
    fn action_dictionary_is_exact_ordered_and_rejects_malformed_entries() {
        let mut writer = Writer::new(Vec::new(), usize::MAX);
        let mut dictionary = ActionWriter::default();
        for bytes in [b"a".as_slice(), b"b", b"a", b"", b""] {
            dictionary.write(bytes.to_vec(), &mut writer);
        }
        assert_eq!(dictionary.ids.len(), 3);
        let mut reader = Reader(&writer.0);
        let mut dictionary = ActionReader::default();
        for expected in [b"a".as_slice(), b"b", b"a", b"", b""] {
            assert_eq!(dictionary.read(&mut reader).unwrap(), expected);
        }
        assert!(reader.0.is_empty());
        for bytes in [
            vec![0, 0, 0, 0, 0],
            vec![2],
            vec![1],
            vec![1, 255, 255, 255, 255, 255, 255, 255, 255],
        ] {
            assert!(ActionReader::default().read(&mut Reader(&bytes)).is_err());
        }
        let mut duplicate = Writer::new(Vec::new(), usize::MAX);
        for _ in 0..2 {
            duplicate.u8(1);
            duplicate.bytes(b"same");
        }
        let mut reader = Reader(&duplicate.0);
        let mut dictionary = ActionReader::default();
        dictionary.read(&mut reader).unwrap();
        assert!(dictionary.read(&mut reader).is_err());
    }

    #[test]
    fn v2_seeded_and_taped_graphs_continue_with_current_reader() {
        use randomness::{RandomDraw, RandomStream, RandomStreams};
        let taped = RandomStreams {
            selection: RandomStream::tape(vec![RandomDraw::Unit(0.25); 32]).unwrap(),
            allocation: RandomStream::tape(Vec::new()).unwrap(),
            continuation: RandomStream::tape(Vec::new()).unwrap(),
        };
        for streams in [RandomStreams::seeded([17; 32]), taped] {
            let mut live =
                Search::new(IntegerReduction, State::new(32).unwrap(), terminal).unwrap();
            live.evaluate_pending(|s, _| s.value() as f64).unwrap();
            live.configure_linoo(DepthPolicy::AlternatingByStep, streams)
                .unwrap();
            let step = |search: &mut Search<IntegerReduction>| {
                search
                    .advance(
                        Selection::Linoo,
                        Budget {
                            max_edges: 100,
                            admission: Admission::Complete,
                        },
                    )
                    .unwrap();
                search.evaluate_pending(|s, _| s.value() as f64).unwrap();
            };
            step(&mut live);
            let before = live.snapshot("legacy-linoo").unwrap();
            let mut prefix = b"envelope".to_vec();
            assert!(
                live.snapshot_into("legacy-linoo", &mut prefix, before.len())
                    .is_err()
            );
            assert_eq!(prefix, b"envelope");
            assert_eq!(live.snapshot("legacy-linoo").unwrap(), before);
            let mut writer = Writer::new(Vec::new(), usize::MAX);
            live.write_snapshot("legacy-linoo", &mut writer, 2);
            let mut restored = Search::restore(
                IntegerReduction,
                &writer.0,
                RecoveryProfile {
                    id: "legacy-linoo",
                    terminal_score: terminal,
                    objective: Objective::Maximize,
                },
                Limits::default(),
            )
            .unwrap();
            for _ in 0..3 {
                step(&mut live);
                step(&mut restored);
                assert_eq!(
                    live.snapshot("legacy-linoo").unwrap(),
                    restored.snapshot("legacy-linoo").unwrap()
                );
            }
        }
    }

    #[test]
    fn morpion_aliases_and_dictionary_reduce_wire_bytes_without_changing_continuation() {
        use atomheart::morpion::{ActionMode, CoordinateMode, Finished, Morpion, State, Variant};
        fn terminal(_: &State, outcome: &Finished) -> f64 {
            outcome.moves as f64
        }
        for variant in [Variant::Touching5T, Variant::Disjoint5D] {
            let game = || Morpion::new(CoordinateMode::Canonical, ActionMode::Raw);
            let mut live = Search::new(game(), State::initial(variant), terminal).unwrap();
            live.evaluate_pending(|s, _| s.move_count() as f64).unwrap();
            live.advance(
                Selection::Uniform,
                Budget {
                    max_edges: 100,
                    admission: Admission::Complete,
                },
            )
            .unwrap();
            live.evaluate_pending(|s, _| s.move_count() as f64).unwrap();
            let mut legacy = Writer::new(Vec::new(), usize::MAX);
            live.write_snapshot("morpion-lines-v1", &mut legacy, 2);
            let current = live.snapshot("morpion-lines-v1").unwrap();
            assert!(current.len() < legacy.0.len());
            let mut restored = Search::restore(
                game(),
                &legacy.0,
                RecoveryProfile {
                    id: "morpion-lines-v1",
                    terminal_score: terminal,
                    objective: Objective::Maximize,
                },
                Limits::default(),
            )
            .unwrap();
            assert_eq!(restored.snapshot("morpion-lines-v1").unwrap(), current);
            for _ in 0..3 {
                for search in [&mut live, &mut restored] {
                    let handle = search
                        .nodes()
                        .find(|(_, n)| !n.opening_complete())
                        .unwrap()
                        .0;
                    search
                        .advance(
                            Selection::Node(handle),
                            Budget {
                                max_edges: 100,
                                admission: Admission::Complete,
                            },
                        )
                        .unwrap();
                    search
                        .evaluate_pending(|s, _| s.move_count() as f64)
                        .unwrap();
                }
                assert_eq!(
                    live.snapshot("morpion-lines-v1").unwrap(),
                    restored.snapshot("morpion-lines-v1").unwrap()
                );
            }
        }
    }

    #[test]
    fn random_profiles_validate_and_restore_tape_cursors_and_word_boundaries() {
        use randomness::{RandomDraw, RandomStream};
        for consumed in [0, 1, 7, 31, 32, 33, 65] {
            let mut rng = RandomStream::seeded([5; 32], 2);
            for _ in 0..consumed {
                rng.below(3).unwrap();
            }
            let mut writer = Writer::new(Vec::new(), usize::MAX);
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
        let mut writer = Writer::new(Vec::new(), usize::MAX);
        writer.random(&tape);
        let mut restored = Reader(&writer.0).random().unwrap();
        assert_eq!(restored.below(3).unwrap(), 2);
        let mut invalid = writer.0.clone();
        invalid[..8].copy_from_slice(&3u64.to_le_bytes());
        assert!(Reader(&invalid).random().is_err());
        invalid = writer.0.clone();
        invalid[8] = 99;
        assert!(Reader(&invalid).random().is_err());
        let mut rng = Writer::new(Vec::new(), usize::MAX);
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
