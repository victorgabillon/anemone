//! Source-only conformance adapter over native search and Atomheart geometry.
use anemone::{
    CandidateSource, DepthPolicy, EdgeView, Limits, NodeHandle, Objective, RolloutBudget,
    RolloutConfig, Search, Selection,
    randomness::{RandomDraw, RandomStream, RandomStreams},
    recovery::RecoveryProfile,
};
use atomheart::morpion::{Action, ActionMode, CoordinateMode, Finished, Morpion, State, Variant};
use serde_json::{Value as J, json};
use std::collections::{BTreeMap, BTreeSet};
use valanga::{Certainty, Solo, Value};

const PROFILE: &str = "controlled-morpion-lines-v1";
fn terminal(_: &State, outcome: &Finished) -> f64 {
    outcome.moves as f64
}
fn profile() -> RecoveryProfile<Solo, Finished, State> {
    RecoveryProfile {
        id: PROFILE,
        terminal_score: terminal,
        objective: Objective::Maximize,
    }
}
fn key(search: &Search<Morpion>, handle: NodeHandle) -> J {
    let node = search.node(handle).unwrap();
    json!([
        node.depth(),
        node.state()
            .played_lines()
            .iter()
            .map(|x| x.tuple())
            .collect::<Vec<_>>(),
        node.state().points()
    ])
}
pub fn value(v: Option<Value>) -> J {
    v.map_or(J::Null, |v| {
        let certainty = match v.certainty {
            Certainty::Estimate => "estimate",
            Certainty::Terminal => "terminal",
            Certainty::Forced => "forced",
        };
        json!({"score": v.score.get(), "certainty": certainty})
    })
}
fn source(s: CandidateSource) -> &'static str {
    match s {
        CandidateSource::Direct => "direct",
        CandidateSource::TreeChild => "tree_child",
    }
}
fn streams(case: &J) -> RandomStreams {
    let get = |name| {
        RandomStream::tape(
            case["draws"][name]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| {
                    if x["kind"] == "unit" {
                        RandomDraw::Unit(x["value"].as_f64().unwrap())
                    } else {
                        assert_eq!(x["kind"], "below");
                        RandomDraw::Below {
                            bound: x["bound"].as_u64().unwrap() as usize,
                            value: x["value"].as_u64().unwrap() as usize,
                        }
                    }
                })
                .collect(),
        )
        .unwrap()
    };
    RandomStreams {
        selection: get("selection"),
        allocation: get("allocation"),
        continuation: get("continuation"),
    }
}
fn cursors(search: &Search<Morpion>) -> J {
    let r = search.random_streams().unwrap();
    json!({"selection":r.selection.draws_consumed(),"allocation":r.allocation.draws_consumed(),"continuation":r.continuation.draws_consumed()})
}
fn populations(search: &Search<Morpion>) -> J {
    let mut groups = BTreeMap::<u32, Vec<_>>::new();
    for (h, n) in search.nodes() {
        if !n.state().is_terminal()
            && !n.opening_complete()
            && n.effective_value().is_some_and(|v| !v.is_exact())
        {
            groups.entry(n.depth()).or_default().push((h, n));
        }
    }
    let rows: Vec<_> = groups
        .into_iter()
        .map(|(depth, mut rows)| {
            rows.sort_by(|(a, x), (b, y)| {
                y.effective_value()
                    .unwrap()
                    .score
                    .get()
                    .total_cmp(&x.effective_value().unwrap().score.get())
                    .then(a.cmp(b))
            });
            let candidates: Vec<_> = rows
                .iter()
                .map(|(h, n)| {
                    let c = n.effective_candidate().unwrap();
                    json!({
                        "state": key(search, *h),
                        "priority": c.value.score.get(),
                        "source": source(c.source)
                    })
                })
                .collect();
            json!({"depth": depth, "candidates": candidates})
        })
        .collect();
    json!(rows)
}

type Outgoing<'a> = BTreeMap<NodeHandle, Vec<EdgeView<'a, Action>>>;

fn unique_pv(search: &Search<Morpion>, start: NodeHandle, outgoing: &Outgoing<'_>) -> J {
    let mut current = start;
    let mut unique = true;
    let mut result = Vec::new();
    for a in search.principal_variation(start).unwrap() {
        let edges = outgoing.get(&current).map(Vec::as_slice).unwrap_or(&[]);
        let best = edges
            .iter()
            .map(|e| search.node(e.child).unwrap().effective_value().unwrap())
            .max_by(|a, b| {
                a.score
                    .get()
                    .total_cmp(&b.score.get())
                    .then(a.is_exact().cmp(&b.is_exact()))
            })
            .unwrap();
        let optimal: Vec<_> = edges
            .iter()
            .filter(|e| {
                let v = search.node(e.child).unwrap().effective_value().unwrap();
                v.score == best.score && v.is_exact() == best.is_exact()
            })
            .collect();
        assert!(optimal.iter().any(|e| e.action == a));
        unique &= optimal.len() == 1;
        result.push(a.tuple());
        current = edges.iter().find(|e| e.action == a).unwrap().child;
    }
    if unique { json!(result) } else { J::Null }
}
fn witness(search: &Search<Morpion>, path: &anemone::RolloutOutcome, variant: Variant) -> J {
    let mut prefix = Vec::new();
    let mut node = path.initial.parent;
    while node != search.root() {
        let parent = search.edges().find(|e| e.child == node).unwrap().parent;
        let e = search
            .edges()
            .filter(|e| e.child == node && e.parent == parent)
            .min_by_key(|e| e.action.tuple())
            .unwrap();
        prefix.push((e.parent, *e.action));
        node = e.parent;
    }
    prefix.reverse();
    prefix.push((
        path.initial.parent,
        search.node(path.initial.parent).unwrap().actions()[path.initial.action_index],
    ));
    prefix.extend(path.edges.iter().map(|e| {
        (
            e.parent,
            search.node(e.parent).unwrap().actions()[e.action_index],
        )
    }));
    let mut physical = State::initial(variant);
    let canonical = physical.canonicalize();
    let mut frame = canonical.to_canonical;
    let mut stored = canonical.state;
    let mut record = Vec::new();
    for (parent, a) in prefix {
        assert_eq!(
            stored.identity(),
            search.node(parent).unwrap().state().identity()
        );
        physical = physical.play_reference(frame.inverse().action(a)).unwrap();
        record.push(a.tuple());
        let transition = search.game().transition_with_witness(&stored, &a).unwrap();
        frame = frame.then(transition.to_child);
        stored = transition.state;
        assert_eq!(physical.transformed(frame).identity(), stored.identity());
    }
    assert!(physical.reference_actions().is_empty());
    assert_eq!(
        stored.identity(),
        search.node(path.endpoint).unwrap().state().identity()
    );
    json!(record)
}
fn capture(search: &Search<Morpion>) -> J {
    // Borrow adjacency once for this observation; never retain an engine index.
    let mut outgoing = Outgoing::new();
    let mut incoming = BTreeMap::<NodeHandle, Vec<NodeHandle>>::new();
    for edge in search.edges() {
        let parents = incoming.entry(edge.child).or_default();
        if !parents.contains(&edge.parent) {
            parents.push(edge.parent);
        }
        outgoing.entry(edge.parent).or_default().push(edge);
    }
    let rows: Vec<_> = search
        .nodes()
        .map(|(h, n)| {
            let edges = outgoing.get(&h).map(Vec::as_slice).unwrap_or(&[]);
            let best = edges
                .iter()
                .map(|e| search.node(e.child).unwrap().effective_value().unwrap())
                .max_by(|a, b| {
                    a.score
                        .get()
                        .total_cmp(&b.score.get())
                        .then(a.is_exact().cmp(&b.is_exact()))
                });
            let mut optimal: Vec<_> = edges
                .iter()
                .filter(|e| {
                    let v = search.node(e.child).unwrap().effective_value().unwrap();
                    best.is_some_and(|b| b.score == v.score && b.is_exact() == v.is_exact())
                })
                .map(|e| e.action.tuple())
                .collect();
            optimal.sort();
            // Both path tie policies must choose an optimal edge. Equal-valued path
            // length preferences are deliberately not silently unified.
            if let Some(first) = search.principal_variation(h).unwrap().first() {
                assert!(optimal.contains(&first.tuple()));
            }
            let parents: Vec<_> = incoming
                .get(&h)
                .into_iter()
                .flatten()
                .map(|p| key(search, *p))
                .collect();
            for e in edges {
                let next = search
                    .game()
                    .transition_with_witness(n.state(), e.action)
                    .unwrap();
                assert_eq!(
                    next.state.identity(),
                    search.node(e.child).unwrap().state().identity()
                );
            }
            let children: Vec<_> = edges
                .iter()
                .map(|e| json!({"action": e.action.tuple(), "state": key(search, e.child)}))
                .collect();
            json!({
                "state": key(search, h),
                "terminal": n.state().is_terminal(),
                "complete": n.opening_complete() || n.state().is_terminal(),
                "direct": value(n.direct_value()),
                "tree": value(n.tree_value()),
                "effective": value(n.effective_value()),
                "source": n.effective_candidate().map(|c| source(c.source)).unwrap_or("none"),
                "legal": n.actions().iter().map(|a| a.tuple()).collect::<Vec<_>>(),
                "children": children,
                "parents": parents,
                "optimal": optimal,
                "unique_pv": unique_pv(search, h, &outgoing)
            })
        })
        .collect();
    json!({"nodes":rows,"edges":search.edge_count()})
}
fn evaluate(
    search: &mut Search<Morpion>,
    offset: f64,
    provider: &mut impl FnMut(&Search<Morpion>, &anemone::EvaluationBatch, f64) -> Vec<f64>,
    timing: &mut Timings,
) -> J {
    let Some(batch) = search.pending_evaluation() else {
        return json!([]);
    };
    let scores = provider(search, &batch, offset);
    assert_eq!(scores.len(), batch.tickets.len());
    let predictions: Vec<_> = batch
        .tickets
        .iter()
        .zip(&scores)
        .map(|(t, score)| json!([key(search, t.node()), score]))
        .collect();
    let response = batch
        .response(batch.tickets.iter().zip(scores).map(|(t, score)| {
            let n = search.node(t.node()).unwrap();
            (1.0_f64 / 0.99999999_f64).powf(n.depth() as f64) * score
        }))
        .unwrap();
    let start = std::time::Instant::now();
    search.apply(response).unwrap();
    timing.apply += start.elapsed().as_secs_f64();
    json!(predictions)
}

pub fn run(case: &J, restore: bool) -> J {
    run_with(
        case,
        restore,
        &mut |search, batch, offset| {
            batch
                .tickets
                .iter()
                .map(|t| search.node(t.node()).unwrap().state().move_count() as f64 + offset)
                .collect()
        },
        &mut Timings::default(),
    )
}

/// Optional source-only probes; the ordinary engine has no timing overhead.
#[derive(Default)]
pub struct Timings {
    pub search: f64,
    pub apply: f64,
    pub snapshot: f64,
    pub restore: f64,
}

pub fn run_with(
    case: &J,
    restore: bool,
    provider: &mut impl FnMut(&Search<Morpion>, &anemone::EvaluationBatch, f64) -> Vec<f64>,
    timing: &mut Timings,
) -> J {
    let variant = if case["variant"] == "5T" {
        Variant::Touching5T
    } else {
        assert_eq!(case["variant"], "5D");
        Variant::Disjoint5D
    };
    let game = Morpion::new(CoordinateMode::Canonical, ActionMode::Representatives);
    let mut search = Search::new(game, State::initial(variant), terminal).unwrap();
    let mut offset = 0.0;
    evaluate(&mut search, offset, provider, timing);
    search
        .configure_linoo(DepthPolicy::AlternatingByStep, streams(case))
        .unwrap();
    let mut trace = Vec::new();
    for step in 0..case["steps"].as_u64().unwrap() {
        let population = populations(&search);
        let mut opened: BTreeSet<_> = search.edges().map(|e| (e.parent, *e.action)).collect();
        let started = std::time::Instant::now();
        let result = search
            .advance_rollouts(
                Selection::Linoo,
                RolloutConfig::default(),
                RolloutBudget {
                    max_edges: 10000,
                    max_new_nodes: Some(10000),
                },
                || false,
            )
            .unwrap_or_else(|error| {
                panic!(
                    "case {} step {}: randomness/population {error}; cursors {}",
                    case["name"],
                    step + 1,
                    cursors(&search)
                )
            });
        timing.search += started.elapsed().as_secs_f64();
        let selected = search.last_linoo_selection().unwrap();
        let mut initial = Vec::new();
        for allocation in &result.report.allocations {
            for e in &allocation.candidates {
                let a = search.node(e.parent).unwrap().actions()[e.action_index];
                initial.push(json!({"action":a.tuple(),"state":key(&search,e.child),"created":e.created_node}));
                opened.insert((e.parent, a));
            }
        }
        let mut choices = Vec::new();
        let mut paths = Vec::new();
        for path in &result.report.paths {
            for e in &path.edges {
                let n = search.node(e.parent).unwrap();
                let a = n.actions()[e.action_index];
                let openable: Vec<_> = n
                    .actions()
                    .iter()
                    .filter(|a| !opened.contains(&(e.parent, **a)))
                    .map(|a| a.tuple())
                    .collect();
                choices.push(json!({"state":key(&search,e.parent),"legal":n.actions().iter().map(|a|a.tuple()).collect::<Vec<_>>(),"openable":openable,"action":a.tuple(),"child":key(&search,e.child),"materialized":e.materialized}));
                opened.insert((e.parent, a));
            }
            let end = search.node(path.endpoint).unwrap();
            assert!(end.state().reference_actions().is_empty());
            assert_eq!(path.stop, anemone::RolloutStop::Terminal);
            let a = search.node(path.initial.parent).unwrap().actions()[path.initial.action_index];
            paths.push(json!({"initial":a.tuple(),"endpoint":key(&search,path.endpoint),"stop":"terminal","extra":path.extra_steps,"traversals":path.traversals,"terminal":path.terminal_value.unwrap().score.get(),"witness":witness(&search,path,variant)}));
        }
        let predictions = evaluate(&mut search, offset, provider, timing);
        let mut row = json!({"population":population,"selection":{"state":key(&search,selected.node),"depth":selected.depth,"step":selected.step,"rank":selected.rank,"count":selected.candidate_count,"priority":selected.candidate.value.score.get(),"source":source(selected.candidate.source)},"initial":initial,"allocations":result.report.allocations.iter().map(|a|json!({"parent":key(&search,a.parent),"candidates":a.candidates.iter().map(|e|search.node(e.parent).unwrap().actions()[e.action_index].tuple()).collect::<Vec<_>>(),"selected":a.selected.iter().map(|i|{let e=&a.candidates[*i];search.node(e.parent).unwrap().actions()[e.action_index].tuple()}).collect::<Vec<_>>()})).collect::<Vec<_>>(),"choices":choices,"paths":paths,"predictions":predictions,"graph":capture(&search),"draws":cursors(&search)});
        if case["patches"] == true && step == case["patch_step"].as_u64().unwrap_or(0) {
            let target = search
                .nodes()
                .find(|(h, n)| {
                    *h != selected.node
                        && !n.state().is_terminal()
                        && !n.opening_complete()
                        && (case["patch_shared"] != true
                            || search
                                .edges()
                                .filter(|e| e.child == *h)
                                .map(|e| e.parent)
                                .collect::<BTreeSet<_>>()
                                .len()
                                > 1)
                        && n.effective_value().is_some_and(|v| !v.is_exact())
                })
                .unwrap()
                .0;
            let mut patches = Vec::new();
            for score in [100.0, -100.0] {
                search
                    .patch_estimates(search.evaluator_generation(), &[(target, score)])
                    .unwrap();
                patches.push(json!({"state":key(&search,target),"score":score,"graph":capture(&search),"population":populations(&search)}));
            }
            row["patches"] = json!(patches);
        }
        if case["refresh"] == true {
            let before = capture(&search);
            let before_origins = origins(&search);
            offset = if step == 0 { 100.0 } else { -100.0 };
            search.set_evaluator_for_future().unwrap();
            assert_eq!(capture(&search), before);
            assert_eq!(origins(&search), before_origins);
            let mut eligible: Vec<_> = search
                .nodes()
                .filter(|(_, n)| !n.opening_complete() && !n.effective_value().unwrap().is_exact())
                .map(|(h, _)| h)
                .collect();
            if case["refresh_shared"] == true {
                eligible.sort_by_key(|h| {
                    search
                        .parent_edges(*h)
                        .unwrap()
                        .map(|e| e.parent)
                        .collect::<BTreeSet<_>>()
                        .len()
                        <= 1
                });
            }
            let mut targets: Vec<_> = eligible.into_iter().take(2).collect();
            targets.push(targets[0]);
            search
                .request_reevaluation(anemone::ReevaluationScope::Nodes(&targets), 2)
                .unwrap()
                .unwrap();
            let requests = evaluate(&mut search, offset, provider, timing);
            row["refresh"] = json!({
                "generation": search.evaluator_generation(),
                "before_origins": before_origins,
                "requests": requests,
                "graph": capture(&search),
                "population": populations(&search),
                "origins": origins(&search)
            });
        }
        trace.push(row);
        if restore && step == case["restore_after"].as_u64().unwrap() {
            let started = std::time::Instant::now();
            let bytes = search.snapshot(PROFILE).unwrap();
            timing.snapshot += started.elapsed().as_secs_f64();
            let old = search.root();
            let started = std::time::Instant::now();
            search = Search::restore(game, &bytes, profile(), Limits::default()).unwrap();
            timing.restore += started.elapsed().as_secs_f64();
            assert!(search.node(old).is_err());
            assert_eq!(search.snapshot(PROFILE).unwrap(), bytes);
        }
    }
    let consumed = cursors(&search);
    for stream in ["selection", "allocation", "continuation"] {
        assert_eq!(
            consumed[stream].as_u64().unwrap() as usize,
            case["draws"][stream].as_array().unwrap().len(),
            "unused {stream} input"
        );
    }
    json!({"name":case["name"],"steps":trace,"draws":case["draws"]})
}

fn origins(search: &Search<Morpion>) -> J {
    json!(
        search
            .nodes()
            .map(|(h, n)| json!([key(search, h), n.evaluator_generation()]))
            .collect::<Vec<_>>()
    )
}

fn graph_check(graph: &J) -> String {
    // Regression checksum only. State identity and dynamic comparisons use full geometry.
    let payload: Vec<_> = graph["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| {
            json!([
                n["state"],
                n["terminal"],
                n["complete"],
                n["legal"],
                n["children"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|e| json!([e["action"], e["state"]]))
                    .collect::<Vec<_>>(),
                n["parents"],
                [
                    n["direct"]["certainty"].clone(),
                    n["tree"]["certainty"].clone(),
                    n["effective"]["certainty"].clone()
                ],
                n["source"],
                n["optimal"],
                n["unique_pv"]
            ])
        })
        .collect();
    let mut hash = 14695981039346656037_u64;
    for byte in serde_json::to_vec(&payload).unwrap() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(1099511628211);
    }
    format!("{hash:016x}")
}
pub fn summary(result: &J) -> J {
    json!(result["steps"].as_array().unwrap().iter().map(|row| {
        let mut selection=row["selection"].clone();selection.as_object_mut().unwrap().remove("state");
        json!({"selection":selection,"selected_lines":row["selection"]["state"][1],"initial_actions":row["initial"].as_array().unwrap().iter().map(|x|x["action"].clone()).collect::<Vec<_>>(),"paths":row["paths"].as_array().unwrap().iter().map(|p|json!({"initial":p["initial"],"stop":p["stop"],"extra":p["extra"],"traversals":p["traversals"],"terminal":p["terminal"]})).collect::<Vec<_>>(),"nodes":row["graph"]["nodes"].as_array().unwrap().len(),"edges":row["graph"]["edges"],"root":row["graph"]["nodes"][0]["effective"],"draws":row["draws"],"graph_check":graph_check(&row["graph"]),"patches":row["patches"].as_array().map(|ps|ps.iter().map(|p|json!({"root":p["graph"]["nodes"][0]["effective"],"graph_check":graph_check(&p["graph"])})).collect::<Vec<_>>()).unwrap_or_default()})
    }).collect::<Vec<_>>())
}

pub fn parallel(fixture: &J) -> J {
    let mut search = crate::table::search(fixture);
    crate::table::python_profile(&mut search);
    search
        .configure_linoo(DepthPolicy::AlternatingByStep, streams(fixture))
        .unwrap();
    let mut rows = Vec::new();
    for _ in 0..2 {
        let report = search
            .advance_rollouts(
                Selection::Uniform,
                RolloutConfig::default(),
                RolloutBudget {
                    max_edges: 100,
                    max_new_nodes: Some(100),
                },
                || false,
            )
            .unwrap()
            .report;
        crate::table::python_profile(&mut search);
        let name = |h| search.node(h).unwrap().state().name.clone();
        rows.push(json!({
            "allocations":report.allocations.iter().map(|a|json!({"parent":name(a.parent),"candidates":a.candidates.iter().map(|e|search.node(e.parent).unwrap().actions()[e.action_index].clone()).collect::<Vec<_>>(),"selected":a.selected.iter().map(|i|{let e=&a.candidates[*i];search.node(e.parent).unwrap().actions()[e.action_index].clone()}).collect::<Vec<_>>()})).collect::<Vec<_>>(),
            "paths":report.paths.iter().map(|p|json!({"parent":name(p.initial.parent),"initial":search.node(p.initial.parent).unwrap().actions()[p.initial.action_index],"end":name(p.endpoint),"stop":"terminal","traversals":p.traversals,"edges":p.edges.iter().map(|e|json!([name(e.parent),search.node(e.parent).unwrap().actions()[e.action_index],name(e.child),e.materialized])).collect::<Vec<_>>()})).collect::<Vec<_>>(),
            "graph":search.nodes().map(|(h,n)|json!({"state":[n.depth(),n.state().name],"complete":n.opening_complete() || n.state().terminal.is_some(),"direct":value(n.direct_value()),"tree":value(n.tree_value()),"effective":value(n.effective_value()),"children":search.edges().filter(|e|e.parent==h).map(|e|json!([e.action,name(e.child)])).collect::<Vec<_>>()})).collect::<Vec<_>>(),
            "draws":{"selection":search.random_streams().unwrap().selection.draws_consumed(),"allocation":search.random_streams().unwrap().allocation.draws_consumed(),"continuation":search.random_streams().unwrap().continuation.draws_consumed()}
        }));
    }
    json!(rows)
}
