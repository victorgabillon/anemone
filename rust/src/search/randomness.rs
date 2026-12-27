//! Versioned scientific randomness: independent streams and checked decision tapes.
//! Seed equality with Python is not a trajectory compatibility contract.
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use std::{collections::BTreeSet, error::Error, fmt};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RandomDraw {
    Unit(f64),
    Below { bound: usize, value: usize },
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RandomError {
    Exhausted,
    UnexpectedDraw,
    InvalidBound,
    InvalidDraw,
}
impl fmt::Display for RandomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "random decision error: {self:?}")
    }
}
impl Error for RandomError {}

#[derive(Debug, Clone)]
pub(super) enum RandomKind {
    ChaCha(Box<ChaCha8Rng>),
    Tape(Vec<RandomDraw>),
}
#[derive(Debug, Clone)]
pub struct RandomStream {
    pub(super) kind: RandomKind,
    pub(super) draws: u64,
}
impl RandomStream {
    pub fn seeded(seed: [u8; 32], stream: u64) -> Self {
        let mut rng = ChaCha8Rng::from_seed(seed);
        rng.set_stream(stream);
        Self {
            kind: RandomKind::ChaCha(Box::new(rng)),
            draws: 0,
        }
    }
    pub fn tape(draws: Vec<RandomDraw>) -> Result<Self, RandomError> {
        for draw in &draws {
            match *draw {
                RandomDraw::Unit(x) if !x.is_finite() || !(0.0..1.0).contains(&x) => {
                    return Err(RandomError::InvalidDraw);
                }
                RandomDraw::Below { bound, value } if bound == 0 || value >= bound => {
                    return Err(RandomError::InvalidDraw);
                }
                _ => {}
            }
        }
        Ok(Self {
            kind: RandomKind::Tape(draws),
            draws: 0,
        })
    }
    pub fn draws_consumed(&self) -> u64 {
        self.draws
    }
    pub fn unit(&mut self) -> Result<f64, RandomError> {
        let next = self.draws.checked_add(1).ok_or(RandomError::Exhausted)?;
        let result = match &mut self.kind {
            RandomKind::ChaCha(rng) => (rng.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0),
            RandomKind::Tape(tape) => match tape
                .get(self.draws as usize)
                .ok_or(RandomError::Exhausted)?
            {
                RandomDraw::Unit(x) => *x,
                _ => return Err(RandomError::UnexpectedDraw),
            },
        };
        self.draws = next;
        Ok(result)
    }
    /// Unbiased uniform integer; a singleton still consumes one logical draw.
    pub fn below(&mut self, bound: usize) -> Result<usize, RandomError> {
        if bound == 0 {
            return Err(RandomError::InvalidBound);
        }
        let next = self.draws.checked_add(1).ok_or(RandomError::Exhausted)?;
        let result = match &mut self.kind {
            RandomKind::ChaCha(rng) => {
                let n = bound as u64;
                let bits = 64 - n.leading_zeros();
                loop {
                    let value = rng.next_u64() >> (64 - bits);
                    if value < n {
                        break value as usize;
                    }
                }
            }
            RandomKind::Tape(tape) => match tape
                .get(self.draws as usize)
                .ok_or(RandomError::Exhausted)?
            {
                RandomDraw::Below {
                    bound: expected,
                    value,
                } if *expected == bound => *value,
                _ => return Err(RandomError::UnexpectedDraw),
            },
        };
        self.draws = next;
        Ok(result)
    }
}

#[derive(Debug, Clone)]
pub struct RandomStreams {
    pub selection: RandomStream,
    pub allocation: RandomStream,
    pub continuation: RandomStream,
}
impl RandomStreams {
    pub fn seeded(seed: [u8; 32]) -> Self {
        Self {
            selection: RandomStream::seeded(seed, 0),
            allocation: RandomStream::seeded(seed, 1),
            continuation: RandomStream::seeded(seed, 2),
        }
    }
}

/// CPython 3.14 sample population order, then its execution-order shuffle.
/// Identical `Below` decisions therefore give identical allocated index order.
pub fn uniform_allocation(
    n: usize,
    count: usize,
    rng: &mut RandomStream,
) -> Result<Vec<usize>, RandomError> {
    let k = count.min(n);
    let mut result = Vec::with_capacity(k);
    let mut setsize = 21usize;
    if k > 5 {
        let target = k.saturating_mul(3);
        let mut power = 4usize;
        while power < target {
            power = power.saturating_mul(4);
        }
        setsize = setsize.saturating_add(power);
    }
    if n <= setsize {
        let mut pool: Vec<_> = (0..n).collect();
        for i in 0..k {
            let j = rng.below(n - i)?;
            result.push(pool[j]);
            pool[j] = pool[n - i - 1];
        }
    } else {
        let mut selected = BTreeSet::new();
        while result.len() < k {
            let j = rng.below(n)?;
            if selected.insert(j) {
                result.push(j);
            }
        }
    }
    for i in (1..result.len()).rev() {
        let j = rng.below(i + 1)?;
        result.swap(i, j);
    }
    Ok(result)
}
