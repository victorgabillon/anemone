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
            let identity = search.node(edge.parent).unwrap().state().identity();
            let raw = Symmetry::ALL
                .into_iter()
                .filter(|s| parent.transformed(*s).identity() == identity)
                .map(|s| s.inverse().action(*edge.action))
                .min()
                .unwrap();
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
}
