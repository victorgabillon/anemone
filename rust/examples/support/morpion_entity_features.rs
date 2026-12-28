//! Optional Chipiron recipe: entity tokens v1 and directed relations v1.
//! The caller supplies the first-discovery physical frame. No canonicalization,
//! model, padding, graph cache or latent-window feature belongs in this encoder.
use atomheart::morpion::{Action, State};
use std::collections::{BTreeMap, BTreeSet};

type Point = (i32, i32);
type Segment = (Point, Point);
pub const WIDTH: usize = 25;

pub struct Features {
    /// Row-major float32 tokens, with validity at column 24.
    pub entities: Vec<f32>,
    /// Sorted unique (source entity, destination entity, relation type) triples.
    pub relations: Vec<i64>,
}

fn segment(a: Point, b: Point) -> Segment {
    if a < b { (a, b) } else { (b, a) }
}
fn blank(kind: usize) -> [f64; WIDTH] {
    let mut row = [0.0; WIDTH];
    row[kind] = 1.0;
    row[24] = 1.0;
    row
}
fn push(entities: &mut Vec<f32>, row: [f64; WIDTH], maximum: usize) -> Option<i64> {
    let index = entities.len() / WIDTH;
    if index >= maximum {
        return None;
    }
    entities.extend(row.map(|x| x as f32));
    Some(index as i64)
}

/// Preserve the production converter's binary64 arithmetic, ordering and legacy
/// tail truncation, then round each feature once to binary32. All legal actions
/// are used; a search's symmetry-reduced branch inventory is not an input.
pub fn extract(state: &State, max_tokens: usize) -> Result<Features, String> {
    if max_tokens == 0 {
        return Err("entity token capacity must be positive".into());
    }
    let occupied: BTreeSet<_> = state.points().iter().copied().collect();
    let mut usage: BTreeMap<Point, [u8; 4]> = BTreeMap::new();
    let mut segments = BTreeSet::new();
    for line in state.played_lines() {
        let points = line.points();
        for (i, &point) in points.iter().enumerate() {
            usage.entry(point).or_default()[usize::from(line.direction().index())] |=
                if i == 0 || i == 4 { 1 } else { 2 };
        }
        for pair in points.windows(2) {
            segments.insert(segment(pair[0], pair[1]));
        }
    }
    // Every played-line endpoint is occupied in a validated Atomheart state.
    let (center_x, center_y, scale) = if occupied.is_empty() {
        (0.0, 0.0, 1.0)
    } else {
        let min_x = f64::from(occupied.iter().map(|p| p.0).min().unwrap());
        let max_x = f64::from(occupied.iter().map(|p| p.0).max().unwrap());
        let min_y = f64::from(occupied.iter().map(|p| p.1).min().unwrap());
        let max_y = f64::from(occupied.iter().map(|p| p.1).max().unwrap());
        (
            (min_x + max_x) * 0.5,
            (min_y + max_y) * 0.5,
            (max_x - min_x).max(max_y - min_y).max(1.0),
        )
    };
    let point_xy = |p: Point| {
        (
            (f64::from(p.0) - center_x) / scale,
            (f64::from(p.1) - center_y) / scale,
        )
    };
    let candidates: BTreeSet<_> = state
        .legal_actions()
        .iter()
        .map(|a| a.missing_point())
        .collect();
    let mut entities = Vec::new();
    let mut dots = BTreeMap::new();
    let mut edges = BTreeMap::new();
    let mut moves: BTreeMap<Action, i64> = BTreeMap::new();
    let mut global = blank(0);
    global[20] = occupied.len() as f64;
    global[21] = state.move_count() as f64;
    global[22] = state.legal_actions().len() as f64;
    global[23] = segments.len() as f64;
    push(&mut entities, global, max_tokens);
    for &point in occupied.iter().chain(candidates.difference(&occupied)) {
        let mut row = blank(1);
        (row[4], row[5]) = point_xy(point);
        row[10] = f64::from(occupied.contains(&point));
        row[11] = f64::from(candidates.contains(&point));
        for (index, value) in usage.get(&point).unwrap_or(&[0; 4]).iter().enumerate() {
            row[13 + index] = f64::from(*value);
        }
        if let Some(index) = push(&mut entities, row, max_tokens) {
            dots.insert(point, index);
        }
    }
    for &(a, b) in &segments {
        let mut row = blank(2);
        row[4] = ((f64::from(a.0) + f64::from(b.0)) * 0.5 - center_x) / scale;
        row[5] = ((f64::from(a.1) + f64::from(b.1)) * 0.5 - center_y) / scale;
        let direction = match (
            i64::from(b.0) - i64::from(a.0),
            i64::from(b.1) - i64::from(a.1),
        ) {
            (1, 0) => 0,
            (0, 1) => 1,
            (1, 1) => 2,
            (1, -1) => 3,
            _ => return Err("invalid unit segment in native state".into()),
        };
        row[6 + direction] = 1.0;
        row[12] = 1.0;
        if let Some(index) = push(&mut entities, row, max_tokens) {
            edges.insert((a, b), index);
        }
    }
    for &action in state.legal_actions() {
        let mut row = blank(3);
        (row[4], row[5]) = point_xy(action.missing_point());
        row[6 + usize::from(action.direction().index())] = 1.0;
        row[11] = 1.0;
        row[17] = 1.0;
        row[18] = f64::from(action.missing_index());
        row[19] = f64::from(action.missing_index()) / 4.0;
        if let Some(index) = push(&mut entities, row, max_tokens) {
            moves.insert(action, index);
        }
    }
    let mut relations = BTreeSet::new();
    let mut by_new_dot: BTreeMap<Point, Vec<i64>> = BTreeMap::new();
    for (action, &index) in &moves {
        let points = action.points();
        for (slot, point) in points.iter().enumerate() {
            if let Some(&dot) = dots.get(point) {
                relations.insert((index, dot, 1 + slot as i64));
                relations.insert((dot, index, 6 + slot as i64));
            }
        }
        for pair in points.windows(2) {
            if let Some(&edge) = edges.get(&segment(pair[0], pair[1])) {
                relations.insert((index, edge, 13));
                relations.insert((edge, index, 14));
            }
        }
        by_new_dot
            .entry(action.missing_point())
            .or_default()
            .push(index);
    }
    for (&(a, b), &edge) in &edges {
        for point in [a, b] {
            if let Some(&dot) = dots.get(&point) {
                relations.insert((edge, dot, 11));
                relations.insert((dot, edge, 12));
            }
        }
    }
    for indices in by_new_dot.values() {
        for &source in indices {
            for &destination in indices {
                if source != destination {
                    relations.insert((source, destination, 15));
                }
            }
        }
    }
    Ok(Features {
        entities,
        relations: relations
            .into_iter()
            .flat_map(|(a, b, t)| [a, b, t])
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use atomheart::morpion::{Symmetry, Variant};

    #[test]
    fn initial_layout_and_directed_relations() {
        for variant in [Variant::Touching5T, Variant::Disjoint5D] {
            let result = extract(&State::initial(variant), 1536).unwrap();
            assert_eq!(result.entities.len(), 93 * WIDTH);
            assert_eq!(&result.entities[20..24], &[36.0, 0.0, 28.0, 0.0]);
            assert!(
                result
                    .entities
                    .as_chunks::<WIDTH>()
                    .0
                    .iter()
                    .all(|row| row[24] == 1.0)
            );
            assert_eq!(result.relations.len(), 280 * 3);
            let triples: Vec<_> = result.relations.as_chunks::<3>().0.iter().collect();
            assert!(triples.windows(2).all(|p| p[0] < p[1]));
            assert!(
                triples
                    .iter()
                    .all(|t| t[0] < 93 && t[1] < 93 && (1..=15).contains(&t[2]))
            );
        }
    }

    #[test]
    fn truncation_keeps_prefix_and_only_surviving_relations() {
        for variant in [Variant::Touching5T, Variant::Disjoint5D] {
            let mut state = State::initial(variant);
            for _ in 0..5 {
                state = state.play(state.legal_actions()[0]).unwrap();
            }
            for symmetry in Symmetry::ALL {
                let physical = state.transformed(symmetry);
                let full = extract(&physical, 1536).unwrap();
                for maximum in [1, 10, 37, 65, 80, 100, 1536] {
                    let result = extract(&physical, maximum).unwrap();
                    let count = maximum.min(full.entities.len() / WIDTH);
                    assert_eq!(result.entities, full.entities[..count * WIDTH]);
                    let expected: Vec<_> = full
                        .relations
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .filter(|t| t[0] < count as i64 && t[1] < count as i64)
                        .flatten()
                        .copied()
                        .collect();
                    assert_eq!(result.relations, expected);
                }
            }
        }
    }

    #[test]
    fn empty_geometry_and_invalid_capacity() {
        let state = State::from_geometry(Variant::Touching5T, [], []).unwrap();
        let result = extract(&state, 1).unwrap();
        assert_eq!(result.entities.len(), WIDTH);
        assert_eq!(result.entities[0], 1.0);
        assert!(result.relations.is_empty());
        assert!(extract(&state, 0).is_err());
    }
}
