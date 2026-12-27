//! Fixed-perspective ordering. Proven outcomes are evidence, not score thresholds.
use std::cmp::Ordering;
use valanga::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Max,
    Min,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProvenOutcome {
    Win(Side),
    Draw,
}

/// The callbacks map game-specific players/outcomes into one fixed perspective.
/// They must be deterministic and remain unchanged during a search. Draws project
/// to zero against estimates, matching the shared default Python ordering profile.
pub enum Objective<P, O> {
    Maximize,
    Minimax {
        turn: fn(&P) -> Side,
        outcome: fn(&O) -> ProvenOutcome,
    },
}
impl<P, O> Copy for Objective<P, O> {}
impl<P, O> Clone for Objective<P, O> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P, O> Objective<P, O> {
    pub(crate) fn tag(self) -> u8 {
        match self {
            Self::Maximize => 0,
            Self::Minimax { .. } => 1,
        }
    }
    pub(crate) fn side(self, player: &P) -> Side {
        match self {
            Self::Maximize => Side::Max,
            Self::Minimax { turn, .. } => turn(player),
        }
    }
    pub(crate) fn proof(self, result: &O) -> Option<ProvenOutcome> {
        match self {
            Self::Maximize => None,
            Self::Minimax { outcome, .. } => Some(outcome(result)),
        }
    }
    pub(crate) fn compare(
        self,
        a: Value,
        ap: Option<ProvenOutcome>,
        b: Value,
        bp: Option<ProvenOutcome>,
        side: Side,
    ) -> Ordering {
        if matches!(self, Self::Maximize) {
            return a.compare_max(b);
        }
        let scores = |a: f64, b: f64| match side {
            Side::Max => a.total_cmp(&b),
            Side::Min => b.total_cmp(&a),
        };
        let rank = |p| match p {
            ProvenOutcome::Win(winner) if winner == side => 2,
            ProvenOutcome::Draw => 1,
            _ => 0,
        };
        let exact_vs_estimate = |p, estimate: f64| match rank(p) {
            2 => Ordering::Greater,
            0 => Ordering::Less,
            _ => scores(0.0, estimate),
        };
        match (ap, bp) {
            (Some(a_proof), Some(b_proof)) => rank(a_proof)
                .cmp(&rank(b_proof))
                .then_with(|| scores(a.score.get(), b.score.get())),
            (Some(proof), None) => exact_vs_estimate(proof, b.score.get()),
            (None, Some(proof)) => exact_vs_estimate(proof, a.score.get()).reverse(),
            (None, None) => scores(a.score.get(), b.score.get()),
        }
    }
}
