//! R9 adds evaluator changes to the existing shared diamond, not another engine.
use anemone::{Admission, Budget, ReevaluationScope, Selection};
use serde_json::{Value as J, json};

pub fn diamond() -> J {
    let fixture = crate::table::fixture("diamond");
    let mut s = crate::table::search(&fixture);
    crate::table::exact(&mut s);
    for (depth, name) in [(0, "root"), (1, "a"), (1, "b")] {
        let h = s.find(depth, name.into()).unwrap();
        s.advance(
            Selection::Node(h),
            Budget {
                max_edges: 100,
                admission: Admission::Complete,
            },
        )
        .unwrap();
        crate::table::exact(&mut s);
    }
    let x = s.find(2, "x".into()).unwrap();
    let mut phases = Vec::new();
    for score in [7.0, 1.0] {
        let before = capture(&s);
        s.set_evaluator_for_future().unwrap();
        assert_eq!(capture(&s), before);
        let batch = s
            .request_reevaluation(ReevaluationScope::Nodes(&[x, x]), 2)
            .unwrap()
            .unwrap();
        assert_eq!(batch.tickets.len(), 1);
        s.apply(batch.response([score]).unwrap()).unwrap();
        phases.push(json!({"generation":s.evaluator_generation(),"graph":capture(&s),"recommendation":s.recommendation().unwrap().unwrap().action}));
    }
    json!(phases)
}
fn capture(s: &anemone::Search<crate::table::TableGame>) -> J {
    json!(s.nodes().map(|(h,n)| json!({
        "state":[n.depth(),n.state().name],
        "direct":crate::controlled::value(n.direct_value()),
        "tree":crate::controlled::value(n.tree_value()),
        "effective":crate::controlled::value(n.effective_value()),
        "generation":n.evaluator_generation(),
        "complete":n.opening_complete(),
        "parents":s.edges().filter(|e|e.child==h).map(|e|s.node(e.parent).unwrap().state().name.clone()).collect::<Vec<_>>(),
        "children":s.edges().filter(|e|e.parent==h).map(|e|json!([e.action,s.node(e.child).unwrap().state().name])).collect::<Vec<_>>()
    })).collect::<Vec<_>>())
}
