//! Deterministic max/minimax search over an owned layered DAG.
//!
//! The engine yields ordered evaluation tickets. Native heuristics use the same
//! protocol as external evaluators. See the `first_search` example and ../specs.
mod search;
pub use search::*;

mod objective;
pub use objective::{Objective, ProvenOutcome, Side};
