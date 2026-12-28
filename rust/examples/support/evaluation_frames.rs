//! Reconstruct Python first-discovery frames from retained canonical graph witnesses.
//! One byte per node, application-owned; never key predictions by D4 identity alone.
use anemone::{NodeHandle, Search};
use atomheart::morpion::{Action, MorpionError, State, Symmetry};
use valanga::Game;

pub struct Frames {
    root: Option<NodeHandle>,
    maps: Vec<Symmetry>,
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
            self.maps.push(self.root_frame);
        }
        for (h, node) in search.nodes().skip(self.maps.len()) {
            // First incoming edge created this node; later transpositions never replace it.
            let edge = search.parent_edges(h).unwrap().next().unwrap();
            let parent = search
                .node(edge.parent)
                .unwrap()
                .state()
                .transformed(self.maps[edge.parent.index() as usize]);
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
            let map = canonical.to_canonical.inverse();
            assert_eq!(h.index() as usize, self.maps.len());
            self.maps.push(map);
        }
    }
    pub fn state<G: Game<State = State, Action = Action, Error = MorpionError>>(
        &self,
        search: &Search<G>,
        h: NodeHandle,
    ) -> State {
        assert_eq!(self.root, Some(search.root()));
        search
            .node(h)
            .unwrap()
            .state()
            .transformed(self.maps[h.index() as usize])
    }
}
