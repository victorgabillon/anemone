//! Bounded transport observations retain one graph and its write identities.
#[allow(dead_code)]
#[path = "../examples/support/neural_session.rs"]
mod session;
use serde_json::{Value as J, json};
use session::Session;

fn assert_selected_work(actual: &J, expected: &J, selected: usize) {
    assert_eq!(actual, expected, "selected observation output changed");
    assert!(
        session::OBSERVATION_ROWS.get() <= selected,
        "selected observation materialized unrequested rows"
    );
}

fn check_selected_work(s: &mut Session) {
    let source = s.source().unwrap();
    let epoch = source["epoch"].as_str().unwrap();
    let revision = source["revision"].as_u64().unwrap();
    let count = source["nodes"].as_u64().unwrap() as usize;
    let ids = [2, 0, 1];
    assert!(count > ids.len());
    let before = s.snapshot().unwrap();
    let full = s
        .observation_page(epoch, revision, 0, count, false, false, false, false)
        .unwrap();
    let expected = json!({
        "source": source,
        "nodes": ids.map(|id| full["nodes"][id].clone()),
    });
    session::OBSERVATION_ROWS.set(0);
    let selected = s
        .observation_nodes(
            epoch,
            revision,
            &ids.map(|id| id as u32),
            false,
            false,
            false,
            false,
        )
        .unwrap();
    assert_selected_work(&selected, &expected, ids.len());
    assert_eq!(session::OBSERVATION_ROWS.get(), ids.len());

    // A caller can discard a full legacy observation while returning identical
    // selected rows. The very same guard must detect that realistic bypass.
    session::OBSERVATION_ROWS.set(0);
    let _discarded = s.observe();
    let bypassed = s
        .observation_nodes(
            epoch,
            revision,
            &ids.map(|id| id as u32),
            false,
            false,
            false,
            false,
        )
        .unwrap();
    assert_eq!(session::OBSERVATION_ROWS.get(), count + ids.len());
    let failure = std::panic::catch_unwind(|| {
        assert_selected_work(&bypassed, &expected, ids.len());
    })
    .expect_err("full-work bypass escaped the selected observation guard");
    let message = failure
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| failure.downcast_ref::<&str>().copied());
    assert_eq!(
        message,
        Some("selected observation materialized unrequested rows")
    );
    assert_eq!(s.source().unwrap(), source);
    assert_eq!(s.snapshot().unwrap(), before);
}

#[test]
fn selected_observation_work_guard_detects_full_work_bypass() {
    for variant in ["5T", "5D"] {
        let mut s = owner(variant);
        settle(&mut s);
        s.configure(&J::Null).unwrap();
        s.advance().unwrap();
        settle(&mut s);
        check_selected_work(&mut s);
        let mut cold = Session::restore(&s.snapshot().unwrap(), "fixture", "cold-work").unwrap();
        check_selected_work(&mut cold);
    }
}

fn owner(variant: &str) -> Session {
    Session::new(&json!({"variant":variant,"subset":"geometry","contract":"fixture","session":"observations","opening":"all_children","refresh_policy":"estimated_direct"})).unwrap()
}
fn settle(s: &mut Session) {
    if let Some(r) = s.request().unwrap() {
        s.apply(&r.token, &vec![1.0; r.rows], &r.nodes).unwrap();
    }
}
fn rows(s: &mut Session, ids: &[u32], states: bool, pv: bool) -> J {
    let source = s.source().unwrap();
    s.observation_nodes(
        source["epoch"].as_str().unwrap(),
        source["revision"].as_u64().unwrap(),
        ids,
        states,
        states,
        pv,
        true,
    )
    .unwrap()
}
#[test]
fn bounded_pages_and_selected_order_match_owned_graph() {
    for variant in ["5T", "5D"] {
        let mut s = owner(variant);
        assert!(s.source().is_err());
        settle(&mut s);
        s.configure(&J::Null).unwrap();
        s.advance().unwrap();
        assert!(s.source().is_err());
        settle(&mut s);
        let source = s.source().unwrap();
        let epoch = source["epoch"].as_str().unwrap();
        let rev = source["revision"].as_u64().unwrap();
        let mut start = 0;
        let mut page_ids = Vec::new();
        loop {
            let page = s
                .observation_page(epoch, rev, start, 3, false, false, false, true)
                .unwrap();
            for row in page["nodes"].as_array().unwrap() {
                assert!(row.get("state").is_none());
                assert!(row.get("physical_state").is_none());
                assert!(row.get("pv").is_none());
                page_ids.push(row["id"].as_u64().unwrap());
            }
            let Some(next) = page["next"].as_u64() else {
                break;
            };
            start = next as usize;
        }
        assert_eq!(
            page_ids,
            (0..source["nodes"].as_u64().unwrap()).collect::<Vec<_>>()
        );
        let selected = rows(&mut s, &[2, 0, 1], true, true);
        let old = s.observe();
        for (row, id) in selected["nodes"].as_array().unwrap().iter().zip([2, 0, 1]) {
            assert_eq!(row["id"], id);
            assert_eq!(row["state"]["points"], old["nodes"][id]["points"]);
            assert_eq!(row["state"]["lines"], old["nodes"][id]["lines"]);
            assert_eq!(row["direct"]["score"], old["nodes"][id]["direct"][0]);
            assert_eq!(
                row["outgoing"].as_array().unwrap().len(),
                old["edges"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|e| e[0] == id)
                    .count()
            );
            assert_eq!(
                row["incoming"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|e| e["parent"].clone())
                    .collect::<Vec<_>>(),
                old["nodes"][id]["parents"].as_array().unwrap().clone()
            );
        }
        assert!(
            s.observation_nodes(epoch, rev, &[0, 0], false, false, false, true)
                .is_err()
        );
        assert!(
            s.observation_nodes(epoch, rev, &[u32::MAX], false, false, false, true)
                .is_err()
        );
        assert!(
            s.observation_page(epoch, rev, 0, 4097, false, false, false, true)
                .is_err()
        );
        assert!(
            s.observation_page(epoch, rev, 0, 0, false, false, false, true)
                .is_err()
        );
        assert!(
            s.observation_nodes(epoch, rev, &[0], false, true, false, true)
                .is_err()
        );
        assert_eq!(s.source().unwrap(), source);
    }
}
#[test]
fn equal_writes_activation_and_cold_restore_have_distinct_tokens() {
    let mut s = owner("5T");
    settle(&mut s);
    let before = rows(&mut s, &[0], false, false);
    let epoch = before["source"]["epoch"].as_str().unwrap();
    let rev = before["source"]["revision"].as_u64().unwrap();
    let generation = before["source"]["generation"].as_u64().unwrap();
    s.patch(epoch, generation, &[0], &[1.0]).unwrap();
    assert!(
        s.observation_nodes(epoch, rev, &[0], false, false, false, true)
            .is_err()
    );
    let after = rows(&mut s, &[0], false, false);
    assert_eq!(after["nodes"][0]["direct"], before["nodes"][0]["direct"]);
    assert_eq!(
        after["nodes"][0]["prediction_revision"].as_u64().unwrap(),
        before["nodes"][0]["prediction_revision"].as_u64().unwrap() + 1
    );
    s.replace("replacement").unwrap();
    let switched = rows(&mut s, &[0], false, false);
    assert_eq!(switched["nodes"], after["nodes"]);
    assert_ne!(
        switched["source"]["generation"],
        after["source"]["generation"]
    );
    let mut cold = Session::restore(&s.snapshot().unwrap(), "replacement", "cold").unwrap();
    let restored = rows(&mut cold, &[0], false, false);
    assert_eq!(restored["nodes"], switched["nodes"]);
    assert_ne!(restored["source"]["epoch"], switched["source"]["epoch"]);
    assert!(
        cold.observation_nodes(
            switched["source"]["epoch"].as_str().unwrap(),
            switched["source"]["revision"].as_u64().unwrap(),
            &[0],
            false,
            false,
            false,
            true
        )
        .is_err()
    );
    s.configure(&J::Null).unwrap();
    cold.configure(&J::Null).unwrap();
    for _ in 0..3 {
        assert_eq!(s.advance().unwrap(), cold.advance().unwrap());
        settle(&mut s);
        settle(&mut cold);
        assert_eq!(
            rows(&mut s, &[0, 1, 2], true, true)["nodes"],
            rows(&mut cold, &[0, 1, 2], true, true)["nodes"]
        );
    }
}

#[test]
fn direct_buffers_match_json_slots_and_refuse_stale_or_unbounded_reads() {
    for variant in ["5T", "5D"] {
        let mut s = owner(variant);
        assert!(s.direct_page("pending", 0, 0, 1).is_err());
        settle(&mut s);
        s.configure(&J::Null).unwrap();
        s.advance().unwrap();
        settle(&mut s);
        let source = s.source().unwrap();
        let epoch = source["epoch"].as_str().unwrap();
        let revision = source["revision"].as_u64().unwrap();
        let count = source["nodes"].as_u64().unwrap() as usize;
        for start in (0..count).step_by(7) {
            let bytes = s.direct_page(epoch, revision, start, 7).unwrap();
            let expected = s
                .observation_page(epoch, revision, start, 7, false, false, false, false)
                .unwrap();
            assert_eq!(
                bytes.len(),
                expected["nodes"].as_array().unwrap().len() * 26
            );
            for (record, row) in bytes
                .as_chunks::<26>()
                .0
                .iter()
                .zip(expected["nodes"].as_array().unwrap())
            {
                assert_eq!(
                    u32::from_le_bytes(record[0..4].try_into().unwrap()),
                    row["id"].as_u64().unwrap() as u32
                );
                assert_eq!(
                    u32::from_le_bytes(record[4..8].try_into().unwrap()),
                    row["depth"].as_u64().unwrap() as u32
                );
                if row["direct"].is_null() {
                    assert_eq!(record[16], 0);
                } else {
                    assert_eq!(
                        f64::from_le_bytes(record[8..16].try_into().unwrap()),
                        row["direct"]["score"].as_f64().unwrap()
                    );
                    assert_eq!(
                        record[16],
                        match row["direct"]["certainty"].as_str().unwrap() {
                            "estimate" => 1,
                            "forced" => 2,
                            "terminal" => 3,
                            _ => panic!("unknown certainty"),
                        }
                    );
                }
                assert_eq!(record[17] != 0, row["terminal"].as_bool().unwrap());
                assert_eq!(
                    u64::from_le_bytes(record[18..26].try_into().unwrap()),
                    row["prediction_revision"].as_u64().unwrap()
                );
            }
        }
        assert!(s.direct_page(epoch, revision, count, 1).unwrap().is_empty());
        assert!(s.direct_page(epoch, revision, count + 1, 1).is_err());
        assert!(s.direct_page(epoch, revision, 0, 0).is_err());
        assert!(s.direct_page(epoch, revision, 0, 4097).is_err());
        s.patch(epoch, source["generation"].as_u64().unwrap(), &[0], &[1.0])
            .unwrap();
        assert!(s.direct_page(epoch, revision, 0, 1).is_err());
    }
}
#[test]
fn terminal_direct_values_are_birth_evidence_without_prediction_writes() {
    let mut s = Session::new(&json!({"variant":"5T","root":{"points":[],"lines":[]},"subset":"geometry","contract":"fixture","session":"terminal"})).unwrap();
    let observed = rows(&mut s, &[0], true, true);
    let row = &observed["nodes"][0];
    assert_eq!(row["terminal"], true);
    assert_eq!(row["direct"]["certainty"], "terminal");
    assert_eq!(row["prediction_revision"], 0);
    assert!(row["evaluator_generation"].is_null());
    assert_eq!(row["pv"], json!([]));
}

#[test]
fn refusal_fences_the_source_without_fabricating_direct_writes() {
    let mut s = owner("5D");
    settle(&mut s);
    s.configure(&J::Null).unwrap();
    let before = rows(&mut s, &[0], false, false);
    assert!(s.advance_until(Some(0)).is_err());
    let after = rows(&mut s, &[0], false, false);
    assert_eq!(after["nodes"], before["nodes"]);
    assert_ne!(after["source"]["revision"], before["source"]["revision"]);
    assert!(
        s.observation_nodes(
            before["source"]["epoch"].as_str().unwrap(),
            before["source"]["revision"].as_u64().unwrap(),
            &[0],
            false,
            false,
            false,
            true
        )
        .is_err()
    );
}

#[test]
fn scalar_observations_omit_adjacency_without_changing_slots() {
    let mut s = owner("5T");
    settle(&mut s);
    s.configure(&J::Null).unwrap();
    s.advance().unwrap();
    settle(&mut s);
    let source = s.source().unwrap();
    let epoch = source["epoch"].as_str().unwrap();
    let revision = source["revision"].as_u64().unwrap();
    let full = s
        .observation_page(epoch, revision, 0, 3, false, false, false, true)
        .unwrap();
    let scalar = s
        .observation_page(epoch, revision, 0, 3, false, false, false, false)
        .unwrap();
    for (full, scalar) in full["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .zip(scalar["nodes"].as_array().unwrap())
    {
        let mut expected = full.clone();
        expected.as_object_mut().unwrap().remove("incoming");
        expected.as_object_mut().unwrap().remove("outgoing");
        assert_eq!(&expected, scalar);
        assert!(scalar.get("state").is_none());
    }
    let pv = s
        .observation_nodes(epoch, revision, &[0], false, false, true, false)
        .unwrap();
    assert!(pv["nodes"][0].get("outgoing").is_none());
    assert!(!pv["nodes"][0]["pv"].as_array().unwrap().is_empty());
    assert_eq!(source, s.source().unwrap());
}
