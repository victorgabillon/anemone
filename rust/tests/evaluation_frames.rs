#[path = "../examples/support/morpion_features.rs"]
mod features;
#[path = "../examples/support/evaluation_frames.rs"]
mod frames;
use anemone::recovery::RecoveryProfile;
use anemone::{Admission, Budget, Limits, NodeHandle, Objective, Search, Selection};
use atomheart::morpion::{ActionMode, CoordinateMode, Finished, Morpion, State, Variant};

fn terminal(_: &State, end: &Finished) -> f64 {
    end.moves as f64
}
fn open(s: &mut Search<Morpion>, h: NodeHandle) {
    s.advance(
        Selection::Node(h),
        Budget {
            max_edges: 100,
            admission: Admission::Complete,
        },
    )
    .unwrap();
    s.evaluate_pending(|state, _| state.move_count() as f64)
        .unwrap();
}
fn physical(s: &Search<Morpion>, f: &mut frames::Frames) -> Vec<State> {
    s.nodes().map(|(h, _)| f.state(s, h)).collect()
}

#[test]
fn first_frames_survive_shared_parents_and_cold_continuation() {
    for variant in [Variant::Touching5T, Variant::Disjoint5D] {
        let game = Morpion::new(CoordinateMode::Canonical, ActionMode::Representatives);
        let mut s = Search::new(game, State::initial(variant), terminal).unwrap();
        s.evaluate_pending(|_, _| 0.0).unwrap();
        let root = s.root();
        open(&mut s, root);
        let mut f = frames::Frames::default();
        f.update(&s);
        let first = s
            .child_edges(root)
            .unwrap()
            .find(|e| e.action.tuple() == (0, -3, -5, 0))
            .unwrap();
        let raw = State::initial(variant).play(*first.action).unwrap();
        assert_eq!(f.state(&s, first.child).identity(), raw.identity());
        // The known orientation counterexample must actually require a witness.
        if variant == Variant::Touching5T {
            assert_ne!(
                features::extract(&raw),
                features::extract(s.node(first.child).unwrap().state())
            );
        }
        let children: Vec<_> = s.child_edges(root).unwrap().map(|e| e.child).collect();
        for child in children {
            let before = physical(&s, &mut f);
            open(&mut s, child);
            f.update(&s);
            for (old, new) in before.iter().zip(physical(&s, &mut f)) {
                assert_eq!(old.identity(), new.identity());
            }
        }
        assert!(s.nodes().any(|(h, _)| {
            s.parent_edges(h)
                .unwrap()
                .map(|e| e.parent)
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                > 1
        }));
        let bytes = s.snapshot("frames-v1").unwrap();
        let mut restored = Search::restore(
            game,
            &bytes,
            RecoveryProfile {
                id: "frames-v1",
                terminal_score: terminal,
                objective: Objective::Maximize,
            },
            Limits::default(),
        )
        .unwrap();
        let mut rf = frames::Frames::default();
        rf.update(&restored);
        assert!(restored.node(root).is_err());
        let target = s.nodes().find(|(_, n)| !n.opening_complete()).unwrap().0;
        let rh = restored
            .nodes()
            .find(|(h, _)| h.index() == target.index())
            .unwrap()
            .0;
        open(&mut s, target);
        open(&mut restored, rh);
        f.update(&s);
        rf.update(&restored);
        for (a, b) in physical(&s, &mut f)
            .iter()
            .zip(physical(&restored, &mut rf))
        {
            assert_eq!(a.identity(), b.identity());
            assert_eq!(
                features::subset("handcrafted_41", &features::extract(a)),
                features::subset("handcrafted_41", &features::extract(&b))
            );
        }
        assert_eq!(
            s.snapshot("frames-v1").unwrap(),
            restored.snapshot("frames-v1").unwrap()
        );
    }
}
