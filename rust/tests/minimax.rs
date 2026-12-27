#[path = "../examples/support/nim.rs"]
mod nim;
use anemone::{Admission, Budget, ProvenOutcome, SearchError, Selection};
use atomheart::nim::{Action, Player};
use valanga::Certainty;

#[test]
fn shared_uniform_objective_order_and_stable_ties() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../specs/fixtures/nim-minimax-v1.json")).unwrap();
    let ordering = &fixture["uniform_ordering"];
    for case in ordering["cases"].as_array().unwrap() {
        let player = if case["turn"] == "white" {
            Player::White
        } else {
            Player::Black
        };
        for admission in [Admission::Complete, Admission::TrimFromEnd] {
            let mut search = nim::search(
                ordering["stones"].as_str().unwrap().parse().unwrap(),
                player,
            );
            nim::step(&mut search);
            let patches: Vec<_> = ordering["estimates"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| {
                    let stones = row["stones"].as_str().unwrap().parse().unwrap();
                    (
                        search.find(1, (stones, player.other())).unwrap(),
                        row["score"].as_f64().unwrap(),
                    )
                })
                .collect();
            search.patch_estimates(0, &patches).unwrap();
            search
                .advance(
                    Selection::Uniform,
                    Budget {
                        max_edges: 9,
                        admission,
                    },
                )
                .unwrap();
            nim::evaluate(&mut search);
            let mut expected: Vec<_> = case["complete_parent_stones"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|n| {
                    let stones: u64 = n.as_str().unwrap().parse().unwrap();
                    (1..=3).map(move |action| (stones, action))
                })
                .collect();
            if admission == Admission::TrimFromEnd {
                expected.reverse();
            }
            let actual: Vec<_> = search
                .edges()
                .skip(3)
                .map(|edge| {
                    (
                        search.node(edge.parent).unwrap().state().stones(),
                        edge.action.amount(),
                    )
                })
                .collect();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn nim_shared_oracle_both_starters_and_optimal_sets() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../specs/fixtures/nim-minimax-v1.json")).unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let n: u64 = case["stones"].as_str().unwrap().parse().unwrap();
        let player = if case["turn"] == "white" {
            Player::White
        } else {
            Player::Black
        };
        let mut search = nim::search(n, player);
        nim::solve(&mut search);
        let winner = if n.is_multiple_of(4) {
            player.other()
        } else {
            player
        };
        assert_eq!(
            case["winner"],
            if winner == Player::White {
                "white"
            } else {
                "black"
            }
        );
        let root = search.node(search.root()).unwrap();
        assert_eq!(
            root.proven_outcome(),
            Some(ProvenOutcome::Win(nim::side(&winner)))
        );
        let value = root.effective_value().unwrap();
        assert_eq!(
            value.score.get(),
            if winner == Player::White { 1.0 } else { -1.0 }
        );
        if n == 0 {
            assert_eq!(value.certainty, Certainty::Terminal);
            assert!(search.recommendation().unwrap().is_none());
            continue;
        }
        assert_eq!(value.certainty, Certainty::Forced);
        let mut optimal: Vec<_> = search
            .edges()
            .filter(|e| {
                e.parent == search.root()
                    && search.node(e.child).unwrap().proven_outcome() == root.proven_outcome()
            })
            .map(|e| e.action.amount())
            .collect();
        optimal.sort();
        let oracle: Vec<u64> = if n.is_multiple_of(4) {
            (1..=3.min(n)).collect()
        } else {
            vec![n % 4]
        };
        assert_eq!(optimal, oracle);
        assert_eq!(
            serde_json::to_value(&optimal).unwrap(),
            case["optimal_actions"]
        );
        assert!(optimal.contains(&search.recommendation().unwrap().unwrap().action.amount()));
        let mut control = nim::search(n, player);
        nim::solve(&mut control);
        assert_eq!(
            search.principal_variation(search.root()).unwrap(),
            control.principal_variation(control.root()).unwrap()
        );
    }
}

#[test]
fn one_winning_action_proves_both_players_before_complete_expansion() {
    for player in [Player::White, Player::Black] {
        let mut search = nim::search(3, player);
        search
            .patch_estimates(
                0,
                &[(
                    search.root(),
                    if player == Player::White { 1e9 } else { -1e9 },
                )],
            )
            .unwrap();
        search
            .advance(
                Selection::Node(search.root()),
                Budget {
                    max_edges: 1,
                    admission: Admission::TrimFromEnd,
                },
            )
            .unwrap();
        let root = search.node(search.root()).unwrap();
        assert!(!root.opening_complete());
        assert_eq!(root.effective_value().unwrap().certainty, Certainty::Forced);
        assert_eq!(
            root.proven_outcome(),
            Some(ProvenOutcome::Win(nim::side(&player)))
        );
        assert_eq!(
            *search.recommendation().unwrap().unwrap().action,
            Action::Take3
        );
        assert_eq!(
            search.principal_variation(search.root()).unwrap(),
            [&Action::Take3]
        );
        assert_eq!(
            search.patch_estimates(0, &[(search.root(), 0.0)]),
            Err(SearchError::ExactValue)
        );
    }
}

#[test]
fn losing_proof_needs_complete_opening_and_all_children_exact() {
    for player in [Player::White, Player::Black] {
        let mut search = nim::search(4, player);
        search
            .advance(
                Selection::Node(search.root()),
                Budget {
                    max_edges: 1,
                    admission: Admission::TrimFromEnd,
                },
            )
            .unwrap();
        nim::evaluate(&mut search);
        let child = search.find(1, (1, player.other())).unwrap();
        search
            .advance(
                Selection::Node(child),
                Budget {
                    max_edges: 1,
                    admission: Admission::Complete,
                },
            )
            .unwrap();
        assert_eq!(
            search
                .node(child)
                .unwrap()
                .effective_value()
                .unwrap()
                .certainty,
            Certainty::Forced
        );
        assert!(
            !search
                .node(search.root())
                .unwrap()
                .effective_value()
                .unwrap()
                .is_exact()
        );
        assert_eq!(search.node(search.root()).unwrap().proven_outcome(), None);
        search
            .advance(
                Selection::Node(search.root()),
                Budget {
                    max_edges: 2,
                    admission: Admission::Complete,
                },
            )
            .unwrap();
        nim::evaluate(&mut search);
        assert!(
            !search
                .node(search.root())
                .unwrap()
                .effective_value()
                .unwrap()
                .is_exact()
        );
        for stones in [2, 3] {
            let node = search.find(1, (stones, player.other())).unwrap();
            search
                .advance(
                    Selection::Node(node),
                    Budget {
                        max_edges: 3,
                        admission: Admission::Complete,
                    },
                )
                .unwrap();
            nim::evaluate(&mut search);
        }
        assert_eq!(
            search.node(search.root()).unwrap().proven_outcome(),
            Some(ProvenOutcome::Win(nim::side(&player.other())))
        );
    }
}

#[test]
fn shared_positions_propagate_increases_decreases_and_minimizing_pv() {
    let mut search = nim::search(10, Player::White);
    nim::step(&mut search);
    nim::step(&mut search);
    let revision = search.node(search.root()).unwrap().pv_revision();
    let previous = search.principal_variation(search.root()).unwrap().len();
    let tail = search.find(2, (8, Player::White)).unwrap();
    search
        .advance(
            Selection::Node(tail),
            Budget {
                max_edges: 3,
                admission: Admission::Complete,
            },
        )
        .unwrap();
    nim::evaluate(&mut search);
    assert_eq!(
        search
            .node(search.root())
            .unwrap()
            .effective_value()
            .unwrap()
            .score
            .get(),
        0.0
    );
    assert!(search.node(search.root()).unwrap().pv_revision() > revision);
    assert!(search.principal_variation(search.root()).unwrap().len() > previous);
    let shared = search.find(2, (6, Player::White)).unwrap();
    assert_eq!(search.node(shared).unwrap().incoming_count(), 3);
    for (score, expected) in [(7.0, 0.0), (-7.0, -7.0), (0.0, 0.0)] {
        search.patch_estimates(0, &[(shared, score)]).unwrap();
        for stones in [7, 8, 9] {
            let parent = search
                .node(search.find(1, (stones, Player::Black)).unwrap())
                .unwrap();
            assert_eq!(parent.effective_value().unwrap().score.get(), expected);
        }
        assert_eq!(
            search
                .node(search.root())
                .unwrap()
                .effective_value()
                .unwrap()
                .score
                .get(),
            expected
        );
    }
}

#[test]
fn equal_score_certainty_change_is_not_discarded() {
    for player in [Player::White, Player::Black] {
        let mut search = nim::search(3, player);
        let score = if player == Player::White { 1.0 } else { -1.0 };
        search
            .patch_estimates(0, &[(search.root(), score)])
            .unwrap();
        search
            .advance(
                Selection::Node(search.root()),
                Budget {
                    max_edges: 1,
                    admission: Admission::TrimFromEnd,
                },
            )
            .unwrap();
        let value = search
            .node(search.root())
            .unwrap()
            .effective_value()
            .unwrap();
        assert_eq!(value.score.get(), score);
        assert_eq!(value.certainty, Certainty::Forced);
    }
}
