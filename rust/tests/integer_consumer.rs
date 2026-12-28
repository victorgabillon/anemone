//! Independent small integer paths and shared-position proof witnesses.
#[path = "../examples/support/integer_session.rs"]
mod session;
use serde_json::{Value as J, json};
use session::Session;

fn settle(s: &mut Session, raw: impl Fn((u64, u64)) -> f64) {
    if let Some(request) = s.request().unwrap() {
        let scores = request
            .states
            .iter()
            .zip(&request.depths)
            .map(|(&state, &depth)| (1.0_f64 / 0.99999999).powf(f64::from(depth)) * raw(state))
            .collect::<Vec<_>>();
        s.apply(&request.token, &scores, &request.nodes).unwrap();
        assert_eq!(s.source().unwrap()["generation"], request.generation);
    }
}
fn grow(s: &mut Session, steps: usize, raw: f64) {
    for _ in 0..steps {
        s.advance().unwrap();
        settle(s, |_| raw);
    }
}
fn observed(s: &Session) -> Vec<J> {
    s.observe(512).unwrap()["nodes"].as_array().unwrap().clone()
}
fn id(rows: &[J], state: [u64; 2]) -> u32 {
    rows.iter().find(|r| r["state"] == json!(state)).unwrap()["id"]
        .as_u64()
        .unwrap() as u32
}
fn score(row: &J) -> f64 {
    row["effective"]["score"].as_f64().unwrap()
}

#[test]
fn offset_objective_and_parallel_actions_preserve_uniform_order() {
    let mut s = Session::new(4, 7, "offset").unwrap();
    assert!(s.source().is_err());
    settle(&mut s, |(_, steps)| -(steps as f64));
    for _ in 0..3 {
        s.advance().unwrap();
        settle(&mut s, |(_, steps)| -(steps as f64));
    }
    let rows = observed(&s);
    assert_eq!(
        rows.iter().map(|r| r["state"].clone()).collect::<Vec<_>>(),
        json!([[4, 7], [2, 8], [3, 8], [2, 9], [1, 9], [1, 10]])
            .as_array()
            .unwrap()
            .clone()
    );
    for (row, target) in rows.iter().zip([-9., -9., -10., -10., -9., -10.]) {
        assert_eq!(score(row), target);
        assert_eq!(row["direct_generation"], 0);
        assert_ne!(row["effective"]["certainty"], "estimate");
    }
    let parallel = rows[1]["outgoing"].as_array().unwrap();
    assert_eq!(parallel.len(), 2);
    assert_eq!(parallel[0]["action"], "half");
    assert_eq!(parallel[1]["action"], "dec1");
    assert_eq!(parallel[0]["child"], parallel[1]["child"]);
    assert_eq!(rows[4]["incoming"].as_array().unwrap().len(), 2);
    assert_eq!(s.recommendation().unwrap(), "half");
    assert!(s.observe(5).is_err());
}

#[test]
fn uniform_twelve_has_independent_expected_state_and_proof_order() {
    let mut s = Session::new(12, 0, "order").unwrap();
    settle(&mut s, |_| 20.);
    grow(&mut s, 4, 20.);
    let rows = observed(&s);
    assert_eq!(
        rows.iter().map(|r| r["state"].clone()).collect::<Vec<_>>(),
        json!([
            [12, 0],
            [6, 1],
            [11, 1],
            [10, 2],
            [3, 2],
            [5, 2],
            [4, 3],
            [2, 3],
            [5, 3],
            [9, 3],
            [8, 4],
            [4, 4],
            [1, 4],
            [2, 4],
            [3, 4]
        ])
        .as_array()
        .unwrap()
        .clone()
    );
    assert_eq!(
        rows.iter()
            .filter(|r| r["effective"]["certainty"] != "estimate")
            .map(|r| r["state"].clone())
            .collect::<Vec<_>>(),
        json!([[3, 2], [2, 3], [1, 4]]).as_array().unwrap().clone()
    );
    assert_eq!(rows[0]["outgoing"][0]["action"], "half");
    assert_eq!(rows[0]["outgoing"][1]["action"], "dec1");
}

#[test]
fn decreases_and_atomic_exact_refusal_reach_all_shared_parents() {
    let mut s = Session::new(12, 0, "decrease").unwrap();
    settle(&mut s, |_| 20.);
    grow(&mut s, 5, 20.);
    let rows = observed(&s);
    let source = s.source().unwrap();
    let epoch = source["epoch"].as_str().unwrap();
    let frontier = rows
        .iter()
        .filter(|r| {
            r["outgoing"].as_array().unwrap().is_empty()
                && r["effective"]["certainty"] == "estimate"
        })
        .collect::<Vec<_>>();
    let ids = frontier
        .iter()
        .map(|r| r["id"].as_u64().unwrap() as u32)
        .collect::<Vec<_>>();
    let values = frontier
        .iter()
        .map(|r| {
            if r["state"] == json!([2, 5]) {
                40.
            } else {
                -50.
            }
        })
        .collect::<Vec<_>>();
    s.patch(epoch, 0, &ids, &values).unwrap();
    let shared = id(&rows, [2, 5]);
    let before = observed(&s);
    assert_eq!(score(&before[0]), 40.);
    let generation = s.switch().unwrap();
    assert_eq!(observed(&s), before);
    let saved = s.snapshot().unwrap();
    assert!(
        s.patch(
            epoch,
            generation,
            &[shared, id(&rows, [2, 3])],
            &[-6., 100.]
        )
        .is_err()
    );
    assert_eq!(s.snapshot().unwrap(), saved);
    assert!(
        s.patch(epoch, generation, &[shared, shared], &[-6., -6.])
            .is_err()
    );
    assert_eq!(s.snapshot().unwrap(), saved);
    assert!(s.patch(epoch, generation, &[shared], &[f64::NAN]).is_err());
    assert_eq!(s.snapshot().unwrap(), saved);
    s.patch(epoch, generation, &[shared], &[-6.]).unwrap();
    let after = observed(&s);
    assert_eq!(score(&after[0]), -4.);
    for state in [[3, 4], [4, 4]] {
        let row = after.iter().find(|r| r["state"] == json!(state)).unwrap();
        assert_eq!(score(row), -6.);
    }
    for row in &before {
        if row["effective"]["certainty"] != "estimate" {
            assert_eq!(after.iter().find(|r| r["id"] == row["id"]).unwrap(), row);
        }
    }
    grow(&mut s, 1, -30.);
    let continued = observed(&s);
    for row in &continued[after.len()..] {
        assert_eq!(row["direct_generation"], generation);
    }
    assert_eq!(s.recommendation().unwrap(), "half");
}

#[test]
fn native_snapshot_continuation_rejects_stale_handles_and_bad_annotations() {
    let mut warm = Session::new(12, 0, "warm").unwrap();
    settle(&mut warm, |_| 20.);
    grow(&mut warm, 2, 20.);
    let bytes = warm.snapshot().unwrap();
    let epoch = warm.source().unwrap()["epoch"]
        .as_str()
        .unwrap()
        .to_string();
    let mut cold = Session::restore(&bytes, "cold").unwrap();
    assert_eq!(cold.snapshot().unwrap(), bytes);
    assert!(cold.patch(&epoch, 0, &[0], &[1.]).is_err());
    for _ in 0..2 {
        assert_eq!(warm.advance().unwrap(), cold.advance().unwrap());
        assert!(cold.snapshot().is_err());
        settle(&mut warm, |_| 20.);
        settle(&mut cold, |_| 20.);
        assert_eq!(warm.snapshot().unwrap(), cold.snapshot().unwrap());
    }
    let mut terminal = Session::new(1, 7, "terminal").unwrap();
    assert!(terminal.request().unwrap().is_none());
    let bytes = terminal.snapshot().unwrap();
    let length = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    for annotation in [json!([]), json!([[0, 1]]), json!([[0, 0], [0, 0]])] {
        let mut metadata: J = serde_json::from_slice(&bytes[12..12 + length]).unwrap();
        metadata["terminal_generations"] = annotation;
        let metadata = serde_json::to_vec(&metadata).unwrap();
        let mut bad = bytes[..8].to_vec();
        bad.extend((metadata.len() as u32).to_le_bytes());
        bad.extend(metadata);
        bad.extend(&bytes[12 + length..]);
        assert!(Session::restore(&bad, "malformed").is_err());
    }
}
