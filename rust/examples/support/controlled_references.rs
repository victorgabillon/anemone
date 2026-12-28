//! Explicit reference schedules, not additional search implementations.
use anemone::{Admission, Budget, Search, Selection};
use atomheart::{
    integer_reduction::{IntegerReduction, State as IntegerState},
    nim::Player,
};
use serde_json::{Value as J, json};

pub fn integer() -> J {
    let mut search =
        Search::new(IntegerReduction, IntegerState::new(4).unwrap(), |_, _| 1.0).unwrap();
    search.evaluate_pending(|_, _| 0.0).unwrap();
    let mut history = Vec::new();
    for _ in 0..3 {
        search
            .advance(
                Selection::Uniform,
                Budget {
                    max_edges: 100,
                    admission: Admission::Complete,
                },
            )
            .unwrap();
        search.evaluate_pending(|_, _| 0.0).unwrap();
        history.push(json!(search.nodes().map(|(h,n)|json!({"state":[n.depth(),n.state().value()],"terminal":n.state().value()==1,"complete":n.opening_complete() || n.state().value()==1,"direct":super::controlled::value(n.direct_value()),"tree":super::controlled::value(n.tree_value()),"effective":super::controlled::value(n.effective_value()),"children":search.edges().filter(|e|e.parent==h).map(|e|json!([e.action.to_string(),[search.node(e.child).unwrap().depth(),search.node(e.child).unwrap().state().value()]])).collect::<Vec<_>>()})).collect::<Vec<_>>()));
    }
    json!(history)
}
pub fn nim() -> J {
    let mut cases = Vec::new();
    for turn in [Player::White, Player::Black] {
        for stones in [4, 5] {
            let mut search = crate::nim::search(stones, turn);
            let mut history = Vec::new();
            let state_key = |n: &anemone::Node<atomheart::nim::Nim>| {
                (
                    n.depth(),
                    n.state().stones(),
                    if n.state().turn() == Player::White {
                        "white"
                    } else {
                        "black"
                    },
                )
            };
            for _ in 0..32 {
                if search
                    .node(search.root())
                    .unwrap()
                    .effective_value()
                    .unwrap()
                    .is_exact()
                {
                    break;
                }
                let selected = search
                    .nodes()
                    .filter(|(_, n)| {
                        !n.opening_complete() && !n.effective_value().unwrap().is_exact()
                    })
                    .min_by_key(|(_, n)| state_key(n))
                    .unwrap()
                    .0;
                search
                    .advance(
                        Selection::Node(selected),
                        Budget {
                            max_edges: 100,
                            admission: Admission::Complete,
                        },
                    )
                    .unwrap();
                crate::nim::evaluate(&mut search);
                history.push(json!({"selected":state_key(search.node(selected).unwrap()),"nodes":search.nodes().map(|(h,n)|json!({"state":state_key(n),"complete":n.opening_complete() || n.state().stones()==0,"direct":super::controlled::value(n.direct_value()),"tree":super::controlled::value(n.tree_value()),"effective":super::controlled::value(n.effective_value()),"children":search.edges().filter(|e|e.parent==h).map(|e|json!([e.action.amount(),state_key(search.node(e.child).unwrap())])).collect::<Vec<_>>()})).collect::<Vec<_>>()}));
            }
            cases.push(json!({"turn":if turn==Player::White {"white"} else {"black"},"stones":stones,"steps":history}));
        }
    }
    json!(cases)
}

pub fn summary(result: &J) -> J {
    json!({"integer":result["integer"],"nim":result["nim"].as_array().unwrap().iter().map(|case|json!({"turn":case["turn"],"stones":case["stones"],"steps":case["steps"].as_array().unwrap().iter().map(|row|json!({"selected":row["selected"],"root":row["nodes"][0]["effective"],"nodes":row["nodes"].as_array().unwrap().len(),"edges":row["nodes"].as_array().unwrap().iter().map(|n|n["children"].as_array().unwrap().len()).sum::<usize>()})).collect::<Vec<_>>()})).collect::<Vec<_>>()})
}
