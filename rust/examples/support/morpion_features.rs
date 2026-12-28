//! Optional consumer recipe: Chipiron's morpion_handcrafted_v1, in the supplied frame.
//! This is not a game/search trait or a symmetry-invariant evaluator promise.
use atomheart::morpion::{State, Variant};
use std::collections::{BTreeMap, BTreeSet};

type Point = (i64, i64);
const DIRECTIONS: [Point; 4] = [(1, 0), (0, 1), (1, 1), (1, -1)];
pub const CORE5: &[usize] = &[0, 7, 12, 27, 38];
pub const CORE10: &[usize] = &[0, 1, 6, 7, 8, 9, 10, 11, 27, 38];
pub const CORE20: &[usize] = &[
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 27, 38,
];

pub fn subset(name: &str, values: &[f64; 41]) -> Option<Vec<f32>> {
    let indices = match name {
        "handcrafted_5_core" => CORE5,
        "handcrafted_10_core" => CORE10,
        "handcrafted_20_core" => CORE20,
        "handcrafted_41" => return Some(values.iter().map(|&v| v as f32).collect()),
        _ => return None,
    };
    Some(indices.iter().map(|&i| values[i] as f32).collect())
}
fn point(p: (i32, i32)) -> Point {
    (i64::from(p.0), i64::from(p.1))
}
fn along(p: Point, d: Point, n: i64) -> Point {
    (p.0 + n * d.0, p.1 + n * d.1)
}
fn segment(a: Point, b: Point) -> (Point, Point) {
    if a < b { (a, b) } else { (b, a) }
}
fn neighbors(p: Point) -> impl Iterator<Item = Point> {
    (-1..=1).flat_map(move |dx| {
        (-1..=1).filter_map(move |dy| (dx != 0 || dy != 0).then_some((p.0 + dx, p.1 + dy)))
    })
}

/// Binary64 arithmetic followed by explicit binary32 subset conversion.
/// Uses raw legal actions, never symmetry representatives. No retained cache.
pub fn extract(state: &State) -> [f64; 41] {
    let points: BTreeSet<_> = state.points().iter().copied().map(point).collect();
    let mut usage: BTreeMap<(Point, usize), u8> = BTreeMap::new();
    let mut used = BTreeSet::new();
    for line in state.played_lines() {
        let ps = line.points().map(point);
        for (i, p) in ps.iter().enumerate() {
            *usage
                .entry((*p, usize::from(line.direction().index())))
                .or_default() |= if i == 0 || i == 4 { 1 } else { 2 };
        }
        for pair in ps.windows(2) {
            used.insert(segment(pair[0], pair[1]));
        }
    }
    let mut out = [0.0; 41];
    out[0] = state.move_count() as f64;
    out[1] = points.len() as f64;
    out[2] = used.len() as f64;
    if !points.is_empty() {
        out[3] = (points.iter().map(|p| p.0).max().unwrap()
            - points.iter().map(|p| p.0).min().unwrap()
            + 1) as f64;
        out[4] = (points.iter().map(|p| p.1).max().unwrap()
            - points.iter().map(|p| p.1).min().unwrap()
            + 1) as f64;
        out[5] = out[3] * out[4];
        out[6] = out[1] / out[5];
    }
    let mut playable: BTreeMap<Point, usize> = BTreeMap::new();
    for action in state.legal_actions() {
        out[7] += 1.0;
        out[8 + usize::from(action.direction().index())] += 1.0;
        let p = along(
            point(action.start()),
            DIRECTIONS[usize::from(action.direction().index())],
            i64::from(action.missing_index()),
        );
        *playable.entry(p).or_default() += 1;
    }
    out[12] = playable.len() as f64;
    if !playable.is_empty() {
        out[13] = out[7] / out[12];
        out[14] = *playable.values().max().unwrap() as f64;
    }
    for &count in playable.values() {
        out[14 + count.min(3)] += 1.0;
    }
    for p in &points {
        let u: [u8; 4] = std::array::from_fn(|d| *usage.get(&(*p, d)).unwrap_or(&0));
        for &v in &u {
            out[18 + usize::from(v)] += 1.0;
        }
        out[22] += f64::from(u.contains(&3));
        out[23] += f64::from(u.iter().filter(|&&v| v != 0).count() >= 2);
    }
    let frontier: BTreeSet<_> = points
        .iter()
        .flat_map(|&p| neighbors(p))
        .filter(|p| !points.contains(p))
        .collect();
    let mut missing_candidates = BTreeSet::new();
    let mut legal_missing = BTreeSet::new();
    for (d, direction) in DIRECTIONS.into_iter().enumerate() {
        let mut occupancy: BTreeMap<Point, u8> = BTreeMap::new();
        for &p in &points {
            for i in 0..5 {
                *occupancy.entry(along(p, direction, -i)).or_default() += 1;
            }
        }
        for (start, count) in occupancy {
            if count != 3 && count != 4 {
                continue;
            }
            let ps: [Point; 5] = std::array::from_fn(|i| along(start, direction, i as i64));
            let missing: Vec<_> = ps.iter().copied().filter(|p| !points.contains(p)).collect();
            missing_candidates.extend(&missing);
            let overlap = ps.windows(2).any(|p| used.contains(&segment(p[0], p[1])));
            let parallel = ps.iter().enumerate().all(|(i, p)| {
                let have = *usage.get(&(*p, d)).unwrap_or(&0);
                if state.variant() == Variant::Disjoint5D {
                    have == 0
                } else {
                    have == 0 || (have & 2 == 0 && (i == 0 || i == 4))
                }
            });
            let index = if count == 4 { 24 } else { 28 };
            out[index] += 1.0;
            out[index + 1] += f64::from(!overlap);
            out[index + 2] += f64::from(parallel);
            out[index + 3] += f64::from(!overlap && parallel);
            if count == 4 && !overlap && parallel {
                out[32 + d] += 1.0;
                legal_missing.insert(missing[0]);
            }
        }
    }
    out[36] = frontier.len() as f64;
    out[37] = frontier.intersection(&missing_candidates).count() as f64;
    out[38] = frontier.intersection(&legal_missing).count() as f64;
    let mut remaining = points;
    while let Some(p) = remaining.pop_first() {
        out[39] += 1.0;
        let mut size = 0;
        let mut pending = vec![p];
        while let Some(p) = pending.pop() {
            size += 1;
            for q in neighbors(p) {
                if remaining.remove(&q) {
                    pending.push(q);
                }
            }
        }
        out[40] = out[40].max(size as f64);
    }
    out
}
