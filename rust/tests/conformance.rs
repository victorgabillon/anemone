#[path = "../examples/support/mod.rs"]
mod support;
use anemone::{Admission, Budget, Selection};
use valanga::Certainty;

#[test]
fn exact_seven_positions() {
    let fixture = support::fixture("seven");
    let mut search = support::search(&fixture);
    support::exact(&mut search);
    for (name, expected) in fixture["open_nodes"]
        .as_array()
        .unwrap()
        .iter()
        .zip(fixture["expected"].as_array().unwrap())
    {
        let name = name.as_str().unwrap();
        let node = search
            .find(if name == "root" { 0 } else { 1 }, name.to_owned())
            .unwrap();
        search
            .advance(
                Selection::Node(node),
                Budget {
                    max_edges: 2,
                    admission: Admission::Complete,
                },
            )
            .unwrap();
        support::exact(&mut search);
        let actual = search.recommendation().unwrap().unwrap();
        assert_eq!(*actual.action, expected["action"].as_str().unwrap());
        assert_eq!(
            actual.value.score.get(),
            expected["score"].as_f64().unwrap()
        );
        assert_eq!(actual.value.is_exact(), expected["certainty"] == "forced");
    }
    assert_eq!(
        search.principal_variation(search.root()).unwrap(),
        ["B", "b1"]
    );
}

#[test]
fn python_uniform_order_and_numeric_profile() {
    let fixture = support::fixture("uniform");
    for case in fixture["cases"].as_array().unwrap() {
        let mut search = support::search(&fixture);
        support::python_profile(&mut search);
        let budget = case["budget"].as_u64().unwrap() as usize;
        while search.edge_count() < budget {
            search
                .advance(
                    Selection::Uniform,
                    Budget {
                        max_edges: budget - search.edge_count(),
                        admission: Admission::TrimFromEnd,
                    },
                )
                .unwrap();
            support::python_profile(&mut search);
        }
        let actual = search.recommendation().unwrap().unwrap();
        assert_eq!(*actual.action, case["action"].as_str().unwrap());
        assert!((actual.value.score.get() - case["score"].as_f64().unwrap()).abs() < 1e-14);
        assert_eq!(
            actual.value.certainty == Certainty::Forced,
            case["certainty"] == "forced"
        );
        let edges: Vec<_> = search
            .edges()
            .map(|e| {
                vec![
                    search.node(e.parent).unwrap().state().name.clone(),
                    e.action.clone(),
                    search.node(e.child).unwrap().state().name.clone(),
                ]
            })
            .collect();
        assert_eq!(serde_json::to_value(edges).unwrap(), case["edges"]);
    }
}

#[test]
fn diamond_updates_every_parent() {
    let fixture = support::fixture("diamond");
    let mut search = support::search(&fixture);
    support::exact(&mut search);
    for (depth, name) in [(0, "root"), (1, "a"), (1, "b")] {
        let node = search.find(depth, name.into()).unwrap();
        search
            .advance(
                Selection::Node(node),
                Budget {
                    max_edges: 2,
                    admission: Admission::Complete,
                },
            )
            .unwrap();
        support::exact(&mut search);
    }
    let x = search.find(2, "x".into()).unwrap();
    assert_eq!(search.node(x).unwrap().incoming_count(), 2);
    for patch in fixture["patches"].as_array().unwrap() {
        search
            .patch_estimates(0, &[(x, patch["score"].as_f64().unwrap())])
            .unwrap();
        for (depth, name) in [(0, "root"), (1, "a"), (1, "b")] {
            let node = search
                .node(search.find(depth, name.into()).unwrap())
                .unwrap();
            assert_eq!(
                node.effective_value().unwrap().score.get(),
                patch[name].as_f64().unwrap()
            );
        }
    }
}

#[test]
fn complete_uniform_shared_batches_refuse_then_retry() {
    let fixture = support::fixture("uniform");
    let mut search = support::search(&fixture);
    support::python_profile(&mut search);
    for batch in fixture["complete_batches"].as_array().unwrap() {
        let capacity = batch["capacity"].as_u64().unwrap() as usize;
        let before = (
            search.node_count(),
            search.edge_count(),
            search.uniform_depth(),
        );
        assert_eq!(
            search
                .advance(
                    Selection::Uniform,
                    Budget {
                        max_edges: capacity - 1,
                        admission: Admission::Complete,
                    }
                )
                .unwrap_err(),
            anemone::SearchError::InitialBatchRefused
        );
        assert_eq!(
            before,
            (
                search.node_count(),
                search.edge_count(),
                search.uniform_depth()
            )
        );
        search
            .advance(
                Selection::Uniform,
                Budget {
                    max_edges: capacity,
                    admission: Admission::Complete,
                },
            )
            .unwrap();
        support::python_profile(&mut search);
        let edges: Vec<_> = search
            .edges()
            .skip(before.1)
            .map(|e| {
                vec![
                    search.node(e.parent).unwrap().state().name.clone(),
                    e.action.clone(),
                    search.node(e.child).unwrap().state().name.clone(),
                ]
            })
            .collect();
        assert_eq!(serde_json::to_value(edges).unwrap(), batch["edges"]);
        let rec = search.recommendation().unwrap().unwrap();
        assert_eq!(*rec.action, batch["action"].as_str().unwrap());
        assert!((rec.value.score.get() - batch["score"].as_f64().unwrap()).abs() < 1e-14);
        assert_eq!(rec.value.is_exact(), batch["certainty"] == "forced");
    }
}
