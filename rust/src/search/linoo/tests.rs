use super::*;
use crate::search::randomness::{RandomDraw, uniform_allocation};
use crate::search::rollout::continuation_action;
use atomheart::nim::{Action, Nim, Player, State, Winner};
use serde_json::Value as Json;

fn fixture() -> Json {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../specs/fixtures/python-r4-policies.json"
    )))
    .unwrap()
}

fn policy(name: &str) -> DepthPolicy {
    match name {
        "inverse_depth" => DepthPolicy::InverseDepth,
        "opened_count_depth_index" => DepthPolicy::OpenedCountDepthIndex,
        "alternating_by_step" => DepthPolicy::AlternatingByStep,
        _ => panic!("unknown fixture policy {name}"),
    }
}

fn source(name: &str) -> CandidateSource {
    match name {
        "direct_self" => CandidateSource::Direct,
        "tree_child" => CandidateSource::TreeChild,
        _ => panic!("unknown fixture candidate source {name}"),
    }
}

fn value(score: f64, exact: bool) -> Value {
    Value {
        score: Score::new(score).unwrap(),
        certainty: if exact {
            Certainty::Forced
        } else {
            Certainty::Estimate
        },
    }
}

fn tape(draws: &Json) -> RandomStream {
    RandomStream::tape(
        draws
            .as_array()
            .unwrap()
            .iter()
            .map(|draw| match draw["kind"].as_str().unwrap() {
                "unit" => RandomDraw::Unit(draw["value"].as_f64().unwrap()),
                "below" => RandomDraw::Below {
                    bound: draw["bound"].as_u64().unwrap() as usize,
                    value: draw["value"].as_u64().unwrap() as usize,
                },
                kind => panic!("unknown fixture draw {kind}"),
            })
            .collect(),
    )
    .unwrap()
}

// Deliberately fake topology: only node classification and candidate reporting
// consume these nodes. Search backup and game transitions are tested elsewhere.
fn fixture_node(row: &Json) -> Node<Nim> {
    let exact = row["exact"].as_bool().unwrap_or(false);
    let terminal = row["terminal"].as_bool().unwrap_or(false);
    let opened = row["opened"].as_bool().unwrap_or(false);
    let direct = row["direct"].as_f64().map(|score| value(score, exact));
    let tree = row["tree"].as_f64().map(|score| value(score, exact));
    let effective = match (direct, tree) {
        (Some(direct), Some(tree)) if direct.score.get() > tree.score.get() => Some(direct),
        (_, Some(tree)) => Some(tree),
        (direct, None) => direct,
    };
    let actions = if terminal {
        vec![]
    } else {
        vec![Action::Take1]
    };
    let outgoing = if opened && !terminal {
        vec![EdgeId(0)]
    } else {
        vec![]
    };
    Node {
        state: State::new(u64::from(!terminal), Player::White),
        status: if terminal {
            Status::Terminal(Winner(Player::Black))
        } else {
            Status::Active(Player::White)
        },
        depth: row["depth"].as_u64().unwrap() as u32,
        branches: actions
            .iter()
            .map(|_| opened.then_some(EdgeId(0)))
            .collect(),
        actions,
        outgoing,
        incoming: vec![],
        direct,
        tree,
        effective,
        outcome: None,
        best: None,
        best_child_pv_revision: 0,
        pv_revision: 0,
        prediction_revision: 0,
        evaluator_generation: None,
    }
}

#[test]
fn python_linoo_fixtures_classification_populations_and_decisions() {
    let fixture = fixture();
    let cases = fixture["cases"]["linoo"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let mut frontier = Frontier::default();
        let mut nodes = BTreeMap::new();
        for row in case["nodes"].as_array().unwrap() {
            let id = NodeId(row["id"].as_u64().unwrap() as u32);
            let node = fixture_node(row);
            let expected_class = if row["terminal"] == true {
                Class::Terminal
            } else if row["opened"] == true {
                Class::Opened
            } else if row["exact"] == true {
                Class::Exact
            } else if row["direct"].is_null() && row["tree"].is_null() {
                Class::Missing
            } else {
                Class::Frontier
            };
            let membership = node.membership(id);
            assert_eq!(membership.class, expected_class, "{name}: {id:?}");
            frontier.update(id, membership);
            nodes.insert(id, node);
        }
        let populations = case["expected"]["populations"].as_array().unwrap();
        assert_eq!(frontier.active.len(), populations.len(), "{name}");
        for population in populations {
            let depth = population["depth"].as_u64().unwrap() as u32;
            let actual = &frontier.depths[&depth].candidates;
            let expected = population["candidates"].as_array().unwrap();
            assert_eq!(actual.len(), expected.len(), "{name}: depth {depth}");
            for (candidate, expected) in actual.iter().zip(expected) {
                assert_eq!(candidate.id.0 as u64, expected["node"].as_u64().unwrap());
                assert_eq!(
                    candidate.candidate.value.score.get(),
                    expected["candidate"].as_f64().unwrap(),
                    "{name}"
                );
                assert_eq!(
                    candidate.candidate.value.score.get(),
                    expected["priority"].as_f64().unwrap()
                );
                assert_eq!(
                    candidate.candidate.source,
                    source(expected["source"].as_str().unwrap())
                );
                assert_eq!(
                    nodes[&candidate.id].direct.map(|v| v.score.get()),
                    expected["direct"].as_f64()
                );
                assert_eq!(
                    nodes[&candidate.id].effective_candidate(),
                    Some(candidate.candidate)
                );
            }
        }
        let mut rng = tape(&case["expected"]["draws"]);
        for expected in case["expected"]["selections"].as_array().unwrap() {
            let report = frontier
                .choose(
                    policy(case["policy"].as_str().unwrap()),
                    expected["step"].as_u64().unwrap(),
                    &mut rng,
                    73,
                )
                .unwrap()
                .unwrap();
            assert_eq!(report.node.graph, 73);
            assert_eq!(
                report.node.index() as u64,
                expected["node"].as_u64().unwrap(),
                "{name}"
            );
            assert_eq!(u64::from(report.depth), expected["depth"].as_u64().unwrap());
            assert_eq!(report.step, expected["step"].as_u64().unwrap());
            assert_eq!(
                report.policy,
                policy(expected["effective_policy"].as_str().unwrap())
            );
            assert_eq!(report.rank as u64, expected["rank"].as_u64().unwrap());
            assert_eq!(
                report.candidate_count as u64,
                expected["ranked_count"].as_u64().unwrap()
            );
            assert_eq!(
                report.candidate.value.score.get(),
                expected["candidate"].as_f64().unwrap()
            );
            assert_eq!(
                report.candidate.source,
                source(expected["source"].as_str().unwrap())
            );
            assert_eq!(
                nodes[&report.node.id].direct.map(|v| v.score.get()),
                expected["direct"].as_f64()
            );
            assert_eq!(
                rng.draws_consumed(),
                expected["draws_consumed"].as_u64().unwrap(),
                "{name}"
            );
            let rows = expected["rows"].as_array().unwrap();
            assert_eq!(frontier.depths.len(), rows.len());
            for row in rows {
                let depth = row["depth"].as_u64().unwrap() as u32;
                let counts = frontier.depths[&depth].counts;
                assert_eq!(counts.opened as u64, row["opened_count"].as_u64().unwrap());
                assert_eq!(
                    counts.frontier as u64,
                    row["frontier_count"].as_u64().unwrap()
                );
                assert_eq!(
                    counts.terminal as u64,
                    row["terminal_count"].as_u64().unwrap()
                );
                assert_eq!(counts.exact as u64, row["exact_count"].as_u64().unwrap());
                assert_eq!(
                    counts.missing as u64,
                    row["uncached_terminal_candidates"].as_u64().unwrap()
                );
                assert_eq!(
                    counts.opened
                        + counts.frontier
                        + counts.terminal
                        + counts.exact
                        + counts.missing,
                    row["total_nodes"].as_u64().unwrap() as usize
                );
                assert_eq!(
                    frontier.active.contains(&depth),
                    row["active"].as_bool().unwrap()
                );
                if row["selected"] == true {
                    assert_eq!(depth, report.depth);
                    assert_eq!(
                        (counts.opened as u64) * (u64::from(depth) + 1),
                        expected["depth_index"].as_u64().unwrap()
                    );
                }
            }
        }
        assert_eq!(
            rng.draws_consumed() as usize,
            case["expected"]["draws"].as_array().unwrap().len()
        );
        assert_eq!(rng.unit(), Err(RandomError::Exhausted));
    }
}

#[test]
fn python_allocation_fixtures_order_and_draw_consumption() {
    let fixture = fixture();
    let cases = fixture["cases"]["allocation"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let candidates = case["candidates"].as_array().unwrap();
        let mut rng = tape(&case["expected"]["draws"]);
        let selected = uniform_allocation(
            candidates.len(),
            case["count"].as_u64().unwrap() as usize,
            &mut rng,
        )
        .unwrap();
        let labels: Vec<_> = selected
            .into_iter()
            .map(|i| candidates[i].clone())
            .collect();
        assert_eq!(
            labels,
            *case["expected"]["selected"].as_array().unwrap(),
            "{}",
            case["name"]
        );
        assert_eq!(
            rng.draws_consumed() as usize,
            case["expected"]["draws"].as_array().unwrap().len()
        );
        assert_eq!(rng.below(1), Err(RandomError::Exhausted));
    }
}

#[test]
fn python_continuation_fixture_uses_actual_choice_helper() {
    let fixture = fixture();
    let cases = fixture["cases"]["continuation"].as_array().unwrap();
    assert_eq!(cases.len(), 1);
    for case in cases {
        let mut rng = tape(&case["expected"]["draws"]);
        let mut selected = Vec::new();
        for context in case["contexts"].as_array().unwrap() {
            let legal = context["legal"].as_array().unwrap();
            let opened = context["opened"].as_array().unwrap();
            let branches: Vec<_> = legal
                .iter()
                .enumerate()
                .map(|(i, label)| opened.contains(label).then_some(EdgeId(i as u32)))
                .collect();
            let openable: Vec<_> = legal
                .iter()
                .zip(&branches)
                .filter_map(|(label, branch)| branch.is_none().then_some(label.clone()))
                .collect();
            assert_eq!(openable, *context["openable"].as_array().unwrap());
            selected.push(
                continuation_action(&branches, &mut rng)
                    .unwrap()
                    .map_or(Json::Null, |i| legal[i].clone()),
            );
        }
        assert_eq!(selected, *case["expected"]["selected"].as_array().unwrap());
        assert_eq!(
            rng.draws_consumed() as usize,
            case["expected"]["draws"].as_array().unwrap().len()
        );
        assert_eq!(rng.below(1), Err(RandomError::Exhausted));
    }
}

#[derive(Clone, Copy)]
struct Record {
    id: u32,
    depth: u32,
    class: Class,
    score: f64,
    source: CandidateSource,
}

impl Record {
    fn candidate(self) -> CandidateValue {
        CandidateValue {
            value: value(self.score, false),
            source: self.source,
        }
    }

    fn membership(self) -> Membership {
        Membership {
            depth: self.depth,
            class: self.class,
            candidate: (self.class == Class::Frontier).then_some(Candidate {
                id: NodeId(self.id),
                candidate: self.candidate(),
            }),
        }
    }
}

// Error-free partial expansion, independent of the frontier's cached sums.
fn precise_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    for mut x in values {
        let mut next = Vec::new();
        for mut y in partials {
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let high = x + y;
            let low = y - (high - x);
            if low != 0.0 {
                next.push(low);
            }
            x = high;
        }
        next.push(x);
        partials = next;
    }
    partials.into_iter().rev().sum()
}

fn scan_choose(
    records: &[Record],
    policy: DepthPolicy,
    step: u64,
    draws: [f64; 2],
) -> (Option<LinooReport>, u64) {
    let mut depths: Vec<_> = records
        .iter()
        .filter(|r| r.class == Class::Frontier)
        .map(|r| r.depth)
        .collect();
    depths.sort_unstable();
    depths.dedup();
    if depths.is_empty() {
        return (None, 0);
    }
    let policy = match (policy, step % 2) {
        (DepthPolicy::AlternatingByStep, 1) => DepthPolicy::InverseDepth,
        (DepthPolicy::AlternatingByStep, _) => DepthPolicy::OpenedCountDepthIndex,
        (policy, _) => policy,
    };
    let mut consumed = 0;
    let depth = if policy == DepthPolicy::OpenedCountDepthIndex {
        *depths
            .iter()
            .min_by_key(|&&depth| {
                let opened = records
                    .iter()
                    .filter(|r| r.depth == depth && r.class == Class::Opened)
                    .count();
                (opened as u128 * (u128::from(depth) + 1), depth)
            })
            .unwrap()
    } else if depths.len() == 1 {
        depths[0]
    } else {
        let weights: Vec<_> = depths.iter().map(|&d| 1.0 / (f64::from(d) + 1.0)).collect();
        let threshold = draws[consumed] * precise_sum(weights.iter().copied());
        consumed += 1;
        let mut cumulative = 0.0;
        let mut chosen = *depths.last().unwrap();
        for (&depth, weight) in depths.iter().zip(weights) {
            cumulative += weight;
            if threshold < cumulative {
                chosen = depth;
                break;
            }
        }
        chosen
    };
    let mut candidates: Vec<_> = records
        .iter()
        .filter(|r| r.depth == depth && r.class == Class::Frontier)
        .collect();
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
    let threshold =
        draws[consumed] * precise_sum((1..=candidates.len()).map(|rank| 1.0 / rank as f64));
    consumed += 1;
    let mut cumulative = 0.0;
    let mut index = candidates.len() - 1;
    for i in 0..candidates.len() {
        cumulative += 1.0 / (i + 1) as f64;
        if threshold < cumulative {
            index = i;
            break;
        }
    }
    let selected = candidates[index];
    (
        Some(LinooReport {
            node: NodeHandle {
                graph: 91,
                id: NodeId(selected.id),
            },
            depth,
            step,
            policy,
            rank: index + 1,
            candidate_count: candidates.len(),
            candidate: selected.candidate(),
        }),
        consumed as u64,
    )
}

fn assert_scan_parity(frontier: &Frontier, records: &[Record], step: u64) {
    let mut active = Vec::new();
    for (&depth, actual) in &frontier.depths {
        let mut counts = DepthCounts::default();
        let mut candidates: Vec<_> = records
            .iter()
            .filter(|r| r.depth == depth && r.class == Class::Frontier)
            .collect();
        candidates.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
        let expected: Vec<_> = candidates
            .iter()
            .map(|r| Candidate {
                id: NodeId(r.id),
                candidate: r.candidate(),
            })
            .collect();
        assert_eq!(actual.candidates, expected, "step {step}, depth {depth}");
        if !expected.is_empty() {
            active.push(depth);
        }
        for record in records.iter().filter(|r| r.depth == depth) {
            match record.class {
                Class::Terminal => counts.terminal += 1,
                Class::Opened => counts.opened += 1,
                Class::Exact => counts.exact += 1,
                Class::Missing => counts.missing += 1,
                Class::Frontier => counts.frontier += 1,
            }
        }
        assert_eq!(actual.counts, counts, "step {step}, depth {depth}");
    }
    assert_eq!(frontier.active.iter().copied().collect::<Vec<_>>(), active);
    for policy in [
        DepthPolicy::InverseDepth,
        DepthPolicy::OpenedCountDepthIndex,
        DepthPolicy::AlternatingByStep,
    ] {
        for draws in [
            [0.0, 0.0],
            [0.48, 0.5],
            [0.75, 0.25],
            [0.9999999999999999, 0.9999999999999999],
        ] {
            let (expected, consumed) = scan_choose(records, policy, step, draws);
            let mut rng =
                RandomStream::tape(draws.into_iter().map(RandomDraw::Unit).collect()).unwrap();
            assert_eq!(
                frontier.choose(policy, step, &mut rng, 91).unwrap(),
                expected,
                "step {step}, {policy:?}, {draws:?}"
            );
            assert_eq!(rng.draws_consumed(), consumed);
        }
    }
}

#[test]
fn incremental_frontier_matches_recomputed_scan_through_membership_changes() {
    let mut frontier = Frontier::default();
    let mut records = Vec::new();
    let mut step = 1;
    assert_scan_parity(&frontier, &records, step);
    for id in (0..48).rev() {
        let record = Record {
            id,
            depth: id % 6,
            class: Class::Frontier,
            score: f64::from(id % 9),
            source: CandidateSource::Direct,
        };
        frontier.update(NodeId(id), record.membership());
        records.push(record);
        assert_scan_parity(&frontier, &records, step);
        step += 1;
    }
    for phase in 0..6 {
        for index in 0..records.len() {
            let record = &mut records[index];
            match phase {
                0 => record.score -= 20.0,
                1 => record.class = Class::Exact,
                2 => record.class = Class::Opened,
                3 => {
                    record.class = Class::Frontier;
                    record.source = CandidateSource::TreeChild;
                }
                4 => {
                    record.class = if record.id % 2 == 0 {
                        Class::Missing
                    } else {
                        Class::Terminal
                    }
                }
                5 => {
                    record.class = Class::Frontier;
                    record.depth /= 2;
                    record.score = -f64::from(record.id % 5);
                    record.source = CandidateSource::Direct;
                }
                _ => unreachable!(),
            }
            frontier.update(NodeId(record.id), record.membership());
            let updates = frontier.updates;
            frontier.update(NodeId(record.id), record.membership());
            assert_eq!(frontier.updates, updates, "identical membership is a no-op");
            assert_scan_parity(&frontier, &records, step);
            step += 1;
        }
    }
    assert_eq!(frontier.updates, 48 * 7);
}

#[test]
fn python_compensated_harmonic_boundary_selects_second_rank() {
    let mut frontier = Frontier::default();
    for id in 0..4 {
        let record = Record {
            id,
            depth: 0,
            class: Class::Frontier,
            score: 4.0 - f64::from(id),
            source: CandidateSource::Direct,
        };
        frontier.update(NodeId(id), record.membership());
    }
    let mut rng = RandomStream::tape(vec![RandomDraw::Unit(0.48)]).unwrap();
    let report = frontier
        .choose(DepthPolicy::InverseDepth, 1, &mut rng, 91)
        .unwrap()
        .unwrap();
    assert_eq!(report.rank, 2);
    assert_eq!(report.node.index(), 1);
    assert_eq!(rng.draws_consumed(), 1);
}
