//! Deliberately slow independent full recomputation; never calls engine backup.
#[path = "../examples/support/mod.rs"]
mod support;
use anemone::{Admission, Budget, Search, Selection};
use serde_json::json;
use std::collections::BTreeMap;

fn assert_oracle(search: &Search<support::TableGame>) {
    let mut order: Vec<_> = search.nodes().collect();
    order.sort_by_key(|(h, n)| (std::cmp::Reverse(n.depth()), h.index()));
    let mut values = BTreeMap::<u32, (f64, bool, Vec<String>)>::new();
    for (id, node) in order {
        let mut children: Vec<_> = search.edges().filter(|e| e.parent == id).collect();
        children.sort_by(|l, r| {
            let a = &values[&l.child.index()];
            let b = &values[&r.child.index()];
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| l.child.index().cmp(&r.child.index()))
                .then_with(|| l.action.cmp(r.action))
        });
        let direct = node.direct_value().unwrap();
        let mut expected = (direct.score.get(), direct.is_exact(), Vec::new());
        if let Some(best) = children.first() {
            let child = &values[&best.child.index()];
            let exact =
                node.opening_complete() && children.iter().all(|e| values[&e.child.index()].1);
            let backed = child.0;
            if node.opening_complete() || backed >= direct.score.get() {
                expected.0 = backed;
                expected.1 = exact;
            }
            expected.2.push(best.action.clone());
            expected.2.extend(child.2.iter().cloned());
            assert_eq!(node.tree_value().unwrap().score.get(), backed);
            assert_eq!(node.tree_value().unwrap().is_exact(), exact);
        }
        let actual = node.effective_value().unwrap();
        assert_eq!(
            (actual.score.get(), actual.is_exact()),
            (expected.0, expected.1)
        );
        assert_eq!(
            search
                .principal_variation(id)
                .unwrap()
                .into_iter()
                .cloned()
                .collect::<Vec<_>>(),
            expected.2
        );
        values.insert(id.index(), expected);
    }
}

#[test]
fn generated_dags_match_full_recomputation_after_expansion_and_signed_patches() {
    for seed in 0..24 {
        let name = |depth, index| {
            if depth == 0 && index == 0 {
                "root".to_owned()
            } else {
                format!("d{depth}n{index}")
            }
        };
        let mut nodes = Vec::new();
        for depth in 0..=4 {
            for index in 0..4 {
                if depth == 4 {
                    nodes.push(json!({"id":name(depth,index),"terminal":(index+seed)%7-3}));
                } else {
                    let children: Vec<_> = (0..3)
                        .map(|a| {
                            json!([format!("a{a}"), name(depth + 1, (index * 3 + a + seed) % 4)])
                        })
                        .collect();
                    nodes.push(json!({"id":name(depth,index),"estimate":(index*seed+depth)%9-4,"children":children}));
                }
            }
        }
        let mut search = support::search(&json!({"nodes":nodes}));
        support::exact(&mut search);
        assert_oracle(&search);
        for _ in 0..4 {
            search
                .advance(
                    Selection::Uniform,
                    Budget {
                        max_edges: 100,
                        admission: Admission::Complete,
                    },
                )
                .unwrap();
            support::exact(&mut search);
            assert_oracle(&search);
            let patchable: Vec<_> = search
                .nodes()
                .filter(|(_, n)| !n.effective_value().unwrap().is_exact())
                .map(|(h, _)| h)
                .collect();
            for value in [11.0, -11.0] {
                let updates: Vec<_> = patchable.iter().take(3).map(|&h| (h, value)).collect();
                search
                    .patch_estimates(search.evaluator_generation(), &updates)
                    .unwrap();
                assert_oracle(&search);
            }
        }
    }
}
