//! Borrowed inputs and local adjacency; model/training policy stays with the caller.
use super::*;

pub struct EvaluationInput<'a, S> {
    pub ticket: Ticket,
    pub state: &'a S,
    pub depth: u32,
}

impl<G: Game> Search<G> {
    /// Borrow the outstanding ticket list without cloning it.
    pub fn pending_evaluation_ref(&self) -> Option<&EvaluationBatch> {
        self.pending.as_ref().map(|pending| &pending.batch)
    }

    /// Ordered borrowed state inputs, empty when settled. No feature/state clones.
    pub fn pending_inputs(&self) -> impl ExactSizeIterator<Item = EvaluationInput<'_, G::State>> {
        let tickets = self
            .pending_evaluation_ref()
            .map(|b| b.tickets.as_slice())
            .unwrap_or(&[]);
        tickets.iter().map(|&ticket| {
            let node = &self.nodes[ticket.node.id.0 as usize];
            EvaluationInput {
                ticket,
                state: &node.state,
                depth: node.depth,
            }
        })
    }

    /// Local outgoing edges in insertion order, including parallel actions.
    pub fn child_edges(
        &self,
        parent: NodeHandle,
    ) -> Result<impl ExactSizeIterator<Item = EdgeView<'_, G::Action>>, SearchError<G::Error>> {
        let node = &self.nodes[self.checked(parent)?.0 as usize];
        Ok(node
            .outgoing
            .iter()
            .map(|id| self.edge_view(&self.edges[id.0 as usize])))
    }

    /// Local incoming edges in insertion order; a parent can occur more than once.
    pub fn parent_edges(
        &self,
        child: NodeHandle,
    ) -> Result<impl ExactSizeIterator<Item = EdgeView<'_, G::Action>>, SearchError<G::Error>> {
        let node = &self.nodes[self.checked(child)?.0 as usize];
        Ok(node
            .incoming
            .iter()
            .map(|id| self.edge_view(&self.edges[id.0 as usize])))
    }
}
