#![allow(dead_code)]
use anemone::{Admission, Budget, Objective, Search, Selection, recovery::RecoveryProfile};
use atomheart::morpion::{ActionMode, CoordinateMode, Finished, Morpion, State, Variant};
use valanga::Solo;

pub const PROFILE: &str = "morpion-lines-v1";

pub fn terminal(_: &State, outcome: &Finished) -> f64 {
    outcome.moves as f64
}
pub fn profile() -> RecoveryProfile<Solo, Finished, State> {
    RecoveryProfile {
        id: PROFILE,
        terminal_score: terminal,
        objective: Objective::Maximize,
    }
}
pub fn search(variant: Variant, coordinates: CoordinateMode) -> Search<Morpion> {
    let mut search = Search::new(
        Morpion::new(coordinates, ActionMode::Raw),
        State::initial(variant),
        terminal,
    )
    .unwrap();
    evaluate(&mut search);
    search
}
pub fn evaluate(search: &mut Search<Morpion>) {
    search
        .evaluate_pending(|state, _| state.move_count() as f64)
        .unwrap();
}
pub fn expand(search: &mut Search<Morpion>, selection: Selection) {
    search
        .advance(
            selection,
            Budget {
                max_edges: 2_000,
                admission: Admission::Complete,
            },
        )
        .unwrap();
    evaluate(search);
}
pub fn expand_one(search: &mut Search<Morpion>) {
    let handle = search
        .nodes()
        .find(|(_, node)| !node.opening_complete() && !node.effective_value().unwrap().is_exact())
        .map(|(handle, _)| handle)
        .unwrap();
    expand(search, Selection::Node(handle));
}

/// Replay canonical-frame PV actions in the caller's original coordinates.
/// The game supplies every edge's witness; Anemone has no geometry dependency.
pub fn replay(search: &Search<Morpion>, mut physical: State) -> State {
    let canonical = physical.canonicalize();
    let mut frame = canonical.to_canonical;
    let mut stored = canonical.state;
    assert_eq!(
        stored.identity(),
        search.node(search.root()).unwrap().state().identity()
    );
    for action in search.principal_variation(search.root()).unwrap() {
        physical = physical.play(frame.inverse().action(*action)).unwrap();
        let mapped = search
            .game()
            .transition_with_witness(&stored, action)
            .unwrap();
        frame = frame.then(mapped.to_child);
        stored = mapped.state;
        assert_eq!(physical.transformed(frame).identity(), stored.identity());
    }
    physical
}
