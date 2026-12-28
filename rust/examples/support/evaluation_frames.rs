//! Reconstruct Python first-discovery frames from retained canonical graph witnesses.
//! One optional byte-sized map per node; never key predictions by D4 identity alone.
use anemone::{NodeHandle, Search};
use atomheart::morpion::{Action, MorpionError, State, Symmetry};
use valanga::Game;

pub struct Frames {
    root: Option<NodeHandle>,
    maps: Vec<Option<Symmetry>>,
    root_frame: Symmetry,
}
impl Default for Frames {
    fn default() -> Self {
        Self::with_root_frame(Symmetry::IDENTITY)
    }
}
impl Frames {
    pub fn with_root_frame(root_frame: Symmetry) -> Self {
        Self {
            root_frame,
            root: None,
            maps: Vec::new(),
        }
    }
    pub fn update<G: Game<State = State, Action = Action, Error = MorpionError>>(
        &mut self,
        search: &Search<G>,
    ) {
        if self.root != Some(search.root()) {
            self.root = Some(search.root());
            self.maps.clear();
            self.maps.push(Some(self.root_frame));
        }
        self.maps.resize(search.node_count(), None);
    }
    pub fn state<G: Game<State = State, Action = Action, Error = MorpionError>>(
        &mut self,
        search: &Search<G>,
        h: NodeHandle,
    ) -> State {
        assert_eq!(self.root, Some(search.root()));
        // After cold restore, resolve only this discovery chain. An iterative
        // walk also avoids recursion proportional to game depth.
        let mut missing = Vec::new();
        let mut current = h;
        while self.maps[current.index() as usize].is_none() {
            missing.push(current);
            current = search.parent_edges(current).unwrap().next().unwrap().parent;
        }
        for h in missing.into_iter().rev() {
            let node = search.node(h).unwrap();
            // First incoming edge created this node; later transpositions never replace it.
            let edge = search.parent_edges(h).unwrap().next().unwrap();
            let parent = search
                .node(edge.parent)
                .unwrap()
                .state()
                .transformed(self.maps[edge.parent.index() as usize].unwrap());
            let raw = Self::project_action(
                &parent,
                search.node(edge.parent).unwrap().state(),
                *edge.action,
            );
            let child = parent.play(raw).unwrap();
            let canonical = child.canonicalize();
            assert_eq!(canonical.state.identity(), node.state().identity());
            self.maps[h.index() as usize] = Some(canonical.to_canonical.inverse());
        }
        search
            .node(h)
            .unwrap()
            .state()
            .transformed(self.maps[h.index() as usize].unwrap())
    }
    /// Project actions to the representatives used by this physical discovery
    /// state, preserving their actual search order. Resolve symmetries once per
    /// parent, without changing search decisions or retaining another inventory.
    #[allow(dead_code)] // Shared neural example needs states, not scientific action reports.
    pub fn actions<G: Game<State = State, Action = Action, Error = MorpionError>>(
        &mut self,
        search: &Search<G>,
        parent: NodeHandle,
        actions: impl IntoIterator<Item = Action>,
    ) -> Vec<Action> {
        let physical = self.state(search, parent);
        let projections = Self::projections(&physical, search.node(parent).unwrap().state());
        actions
            .into_iter()
            .map(|action| {
                projections
                    .iter()
                    .map(|s| s.inverse().action(action))
                    .min()
                    .unwrap()
            })
            .collect()
    }
    fn project_action(physical: &State, canonical: &State, action: Action) -> Action {
        Self::projections(physical, canonical)
            .into_iter()
            .map(|s| s.inverse().action(action))
            .min()
            .unwrap()
    }
    fn projections(physical: &State, canonical: &State) -> Vec<Symmetry> {
        let identity = canonical.identity();
        Symmetry::ALL
            .into_iter()
            .filter(|s| physical.transformed(*s).identity() == identity)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anemone::{Admission, Budget, Selection};
    use atomheart::morpion::{ActionMode, CoordinateMode, Morpion, Variant};

    #[test]
    fn one_frame_does_not_reconstruct_siblings() {
        let game = Morpion::new(CoordinateMode::Canonical, ActionMode::Representatives);
        let mut search = Search::new(game, State::initial(Variant::Touching5T), |_, end| {
            end.moves as f64
        })
        .unwrap();
        search.evaluate_pending(|_, _| 0.0).unwrap();
        search
            .advance(
                Selection::Node(search.root()),
                Budget {
                    max_edges: 100,
                    admission: Admission::Complete,
                },
            )
            .unwrap();
        search.evaluate_pending(|_, _| 0.0).unwrap();
        assert!(search.node_count() > 3);
        let child = search
            .child_edges(search.root())
            .unwrap()
            .last()
            .unwrap()
            .child;
        let mut frames = Frames::default();
        frames.update(&search);
        assert_eq!(frames.maps.iter().flatten().count(), 1);
        let first = frames.state(&search, child);
        assert_eq!(frames.maps.iter().flatten().count(), 2);
        assert_eq!(first, frames.state(&search, child));
        assert_eq!(frames.maps.iter().flatten().count(), 2);
    }

    #[test]
    fn projected_actions_are_physical_representatives_in_both_variants() {
        for variant in [Variant::Touching5T, Variant::Disjoint5D] {
            let physical_root = State::initial(variant);
            let canonical = physical_root.canonicalize();
            let game = Morpion::new(CoordinateMode::Canonical, ActionMode::Representatives);
            let mut search = Search::new(game, canonical.state, |_, end| end.moves as f64).unwrap();
            search.evaluate_pending(|_, _| 0.0).unwrap();
            search
                .advance(
                    Selection::Node(search.root()),
                    Budget {
                        max_edges: 100,
                        admission: Admission::Complete,
                    },
                )
                .unwrap();
            search.evaluate_pending(|_, _| 0.0).unwrap();
            let child = search
                .child_edges(search.root())
                .unwrap()
                .last()
                .unwrap()
                .child;
            let mut frames = Frames::with_root_frame(canonical.to_canonical.inverse());
            frames.update(&search);
            let physical = frames.state(&search, child);
            let legal = physical.representatives();
            assert!(!legal.is_empty());
            let actions = search.node(child).unwrap().actions();
            let projected = frames.actions(&search, child, actions.iter().copied());
            for (action, projected) in actions.iter().zip(projected) {
                assert!(legal.contains(&projected));
                assert!(physical.is_legal_reference(projected));
                assert_eq!(
                    physical
                        .play(projected)
                        .unwrap()
                        .canonicalize()
                        .state
                        .identity(),
                    search
                        .game()
                        .transition(search.node(child).unwrap().state(), action)
                        .unwrap()
                        .state
                        .identity()
                );
            }
        }
    }
}
