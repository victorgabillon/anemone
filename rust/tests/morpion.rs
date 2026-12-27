#[path = "../examples/support/morpion.rs"]
mod morpion;
use anemone::{Limits, Search, Selection};
use atomheart::morpion::{ActionMode, CoordinateMode, Morpion, State, Symmetry, Variant};
use std::collections::BTreeSet;
use valanga::{Game, StateCodec};

#[test]
fn complete_representative_layers_match_independent_depth_three_targets() {
    for (variant, expected) in [
        (Variant::Touching5T, [(1, 0), (5, 4), (61, 98), (489, 1317)]),
        (Variant::Disjoint5D, [(1, 0), (5, 4), (60, 97), (464, 1268)]),
    ] {
        let mut search = Search::new(
            Morpion::new(CoordinateMode::Canonical, ActionMode::Representatives),
            State::initial(variant),
            morpion::terminal,
        )
        .unwrap();
        morpion::evaluate(&mut search);
        for (depth, counts) in expected.into_iter().enumerate() {
            if depth != 0 {
                morpion::expand(&mut search, Selection::Uniform);
            }
            assert_eq!((search.node_count(), search.edge_count()), counts);
        }
        verify_edges(&search);
    }
}

fn verify_edges(search: &Search<Morpion>) {
    for edge in search.edges() {
        let parent = search.node(edge.parent).unwrap();
        let child = search.node(edge.child).unwrap();
        let concrete = parent.state().play(*edge.action).unwrap();
        let mapped = search
            .game()
            .transition_with_witness(parent.state(), edge.action)
            .unwrap();
        assert_eq!(mapped.state.identity(), child.state().identity());
        assert_eq!(
            concrete.transformed(mapped.to_child).identity(),
            child.state().identity()
        );
        assert_eq!(child.depth(), parent.depth() + 1);
        assert_eq!(
            search.find(child.depth(), child.state().identity()),
            Some(edge.child)
        );
    }
    for (handle, node) in search.nodes() {
        assert_eq!(
            node.incoming_count(),
            search.edges().filter(|e| e.child == handle).count()
        );
    }
}

#[test]
fn raw_and_canonical_graphs_preserve_counts_parallel_edges_and_every_parent_witness() {
    for (variant, exact, canonical, sequences) in [
        (Variant::Touching5T, 382, 56, 748),
        (Variant::Disjoint5D, 374, 55, 740),
    ] {
        for coordinates in [CoordinateMode::Raw, CoordinateMode::Canonical] {
            let mut search = morpion::search(variant, coordinates);
            morpion::expand(&mut search, Selection::Uniform);
            let children: BTreeSet<_> = search.edges().map(|e| e.child.index()).collect();
            assert_eq!(search.edge_count(), 28);
            assert_eq!(
                children.len(),
                if coordinates == CoordinateMode::Raw {
                    28
                } else {
                    4
                }
            );
            morpion::expand(&mut search, Selection::Uniform);
            let second = search.nodes().filter(|(_, n)| n.depth() == 2).count();
            if coordinates == CoordinateMode::Raw {
                assert_eq!(second, exact);
                assert_eq!(search.edge_count(), 28 + sequences);
            } else {
                assert_eq!(second, canonical);
                assert_eq!(search.node_count(), 1 + 4 + canonical);
                let mut incoming: Vec<_> = search
                    .nodes()
                    .filter(|(_, n)| n.depth() == 1)
                    .map(|(_, n)| n.incoming_count())
                    .collect();
                incoming.sort_unstable();
                assert_eq!(incoming, [4, 8, 8, 8]);
                let replay = morpion::replay(&search, State::initial(variant));
                assert_eq!(replay.move_count(), 2);
            }
            verify_edges(&search);
            assert_eq!(
                search
                    .node(search.root())
                    .unwrap()
                    .effective_value()
                    .unwrap()
                    .score
                    .get(),
                2.0
            );
        }
    }
}

#[test]
fn interior_frame_replay_and_settled_continuation_work_in_both_action_modes() {
    for variant in [Variant::Touching5T, Variant::Disjoint5D] {
        let mut interior = State::initial(variant);
        for i in 0..8 {
            interior = interior
                .play(interior.legal_actions()[i % interior.legal_actions().len()])
                .unwrap();
        }
        for symmetry in Symmetry::ALL {
            let physical = interior.transformed(symmetry);
            for actions in [ActionMode::Raw, ActionMode::Representatives] {
                let game = Morpion::new(CoordinateMode::Canonical, actions);
                let mut live =
                    Search::new(game, physical.canonicalize().state, morpion::terminal).unwrap();
                morpion::evaluate(&mut live);
                morpion::expand(&mut live, Selection::Uniform);
                morpion::replay(&live, physical.clone());
                verify_edges(&live);
                let bytes = live.snapshot(morpion::PROFILE).unwrap();
                let mut restored = Search::restore(
                    Morpion::new(CoordinateMode::Canonical, actions),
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
                    assert_eq!(
                        live.principal_variation(live.root()).unwrap(),
                        restored.principal_variation(restored.root()).unwrap()
                    );
                    morpion::replay(&restored, physical.clone());
                }
                verify_edges(&restored);
                assert!(
                    Search::restore(
                        Morpion::new(CoordinateMode::Raw, actions),
                        &bytes,
                        morpion::profile(),
                        Limits::default()
                    )
                    .is_err()
                );
            }
        }
    }
}

#[test]
fn terminal_geometry_and_codec_modes_are_explicit() {
    for variant in [Variant::Touching5T, Variant::Disjoint5D] {
        let state = State::from_geometry(variant, [], []).unwrap();
        let game = Morpion::new(CoordinateMode::Canonical, ActionMode::Raw);
        let search = Search::new(game, state, morpion::terminal).unwrap();
        assert!(search.pending_evaluation().is_none());
        assert!(search.recommendation().unwrap().is_none());
        assert!(
            search
                .node(search.root())
                .unwrap()
                .effective_value()
                .unwrap()
                .is_exact()
        );
        let bytes = search.snapshot(morpion::PROFILE).unwrap();
        let restored = Search::restore(
            Morpion::new(CoordinateMode::Canonical, ActionMode::Raw),
            &bytes,
            morpion::profile(),
            Limits::default(),
        )
        .unwrap();
        assert_eq!(restored.snapshot(morpion::PROFILE).unwrap(), bytes);
        assert!(
            Search::restore(
                Morpion::new(CoordinateMode::Canonical, ActionMode::Representatives),
                &bytes,
                morpion::profile(),
                Limits::default()
            )
            .is_err()
        );
        let state = State::initial(variant);
        assert_eq!(
            search
                .game()
                .decode_state(&search.game().encode_state(&state))
                .unwrap()
                .identity(),
            search.game().identity(&state)
        );
    }
}
