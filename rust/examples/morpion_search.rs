//! Two shallow deterministic layers, canonical replay and native recovery.
#[path = "support/morpion.rs"]
mod morpion;
use anemone::{Limits, Search, Selection};
use atomheart::morpion::{ActionMode, CoordinateMode, Morpion, State, Variant};

fn main() {
    for variant in [Variant::Touching5T, Variant::Disjoint5D] {
        let mut live = morpion::search(variant, CoordinateMode::Canonical);
        morpion::expand(&mut live, Selection::Uniform);
        morpion::expand(&mut live, Selection::Uniform);
        let root = live.node(live.root()).unwrap();
        let rec = live.recommendation().unwrap().unwrap();
        let physical = morpion::replay(&live, State::initial(variant));
        println!(
            "{variant:?}: 28 raw root edges, {} canonical nodes, {} edges; action {:?}, score {}, {:?}; replayed {} moves.",
            live.node_count(),
            live.edge_count(),
            rec.action.tuple(),
            root.effective_value().unwrap().score.get(),
            rec.value.certainty,
            physical.move_count()
        );
        let bytes = live.snapshot(morpion::PROFILE).unwrap();
        let mut restored = Search::restore(
            Morpion::new(CoordinateMode::Canonical, ActionMode::Raw),
            &bytes,
            morpion::profile(),
            Limits::default(),
        )
        .unwrap();
        assert!(restored.node(live.root()).is_err());
        for _ in 0..3 {
            morpion::expand_one(&mut live);
            morpion::expand_one(&mut restored);
            assert_eq!(
                live.snapshot(morpion::PROFILE).unwrap(),
                restored.snapshot(morpion::PROFILE).unwrap()
            );
        }
        println!(
            "  Restored {} bytes; three subsequent node expansions match uninterrupted search.",
            bytes.len()
        );
    }
}
