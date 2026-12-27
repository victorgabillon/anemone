//! Run: cargo +1.99.0 run --manifest-path rust/Cargo.toml --offline --example first_search
mod support;
use anemone::{Admission, Budget, Search, Selection};
use atomheart::integer_reduction::{IntegerReduction, State};

fn main() {
    let fixture = support::fixture("seven");
    let mut search = support::search(&fixture);
    support::exact(&mut search);
    println!("Exact fixture: explicit node openings (not Uniform)");
    for (depth, name) in [(0, "root"), (1, "a"), (1, "b")] {
        let node = search.find(depth, name.to_owned()).unwrap();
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
        let recommendation = search.recommendation().unwrap().unwrap();
        println!(
            "opened {name}: action={}, value={}, certainty={:?}",
            recommendation.action,
            recommendation.value.score.get(),
            recommendation.value.certainty
        );
    }
    let mut integers = Search::new(IntegerReduction, State::new(2).unwrap(), |_, _| 0.0).unwrap();
    integers
        .evaluate_pending(|s, _| -(s.value() as f64))
        .unwrap();
    integers
        .advance(
            Selection::Uniform,
            Budget {
                max_edges: 2,
                admission: Admission::TrimFromEnd,
            },
        )
        .unwrap();
    println!(
        "Integer 2: {} nodes, {} action edges; shared terminal successor",
        integers.node_count(),
        integers.edge_count()
    );
    for edge in integers.edges() {
        println!("  {} -> node {}", edge.action, edge.child.index());
    }
}
