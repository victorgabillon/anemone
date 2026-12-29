#[path = "../examples/support/nim.rs"]
mod nim;
use anemone::{
    Admission, Budget, Limits, Objective, Search, SearchError, Selection,
    recovery::{RecoveryError, RecoveryProfile},
};
use atomheart::{
    integer_reduction::{IntegerReduction, ReachedOne, State},
    nim::{Nim, Player},
};
use valanga::StateCodec;

fn profile() -> RecoveryProfile<Player, atomheart::nim::Winner, atomheart::nim::State> {
    RecoveryProfile {
        id: "nim-white-score-v1",
        terminal_score: nim::terminal,
        objective: nim::objective(),
    }
}
fn restore(bytes: &[u8]) -> Search<Nim> {
    Search::restore(Nim, bytes, profile(), Limits::default()).unwrap()
}

#[test]
fn nim_restore_matches_multiple_expansions_for_both_players_and_generations() {
    for player in [Player::White, Player::Black] {
        let mut live = nim::search(12, player);
        nim::step(&mut live);
        nim::step(&mut live);
        let patch = live.find(2, (8, player)).unwrap();
        live.set_evaluator_for_future().unwrap();
        live.patch_estimates(1, &[(patch, 0.25)]).unwrap();
        let bytes = live.snapshot(profile().id).unwrap();
        let mut resumed = restore(&bytes);
        assert_eq!(resumed.snapshot(profile().id).unwrap(), bytes);
        assert!(matches!(
            resumed.node(live.root()),
            Err(SearchError::ForeignNode)
        ));
        assert_eq!(resumed.evaluator_generation(), 1);
        let mut steps = 0;
        while !live
            .node(live.root())
            .unwrap()
            .effective_value()
            .unwrap()
            .is_exact()
        {
            nim::step(&mut live);
            nim::step(&mut resumed);
            steps += 1;
            assert_eq!(
                live.snapshot(profile().id).unwrap(),
                resumed.snapshot(profile().id).unwrap()
            );
            assert_eq!(
                live.principal_variation(live.root()).unwrap(),
                resumed.principal_variation(resumed.root()).unwrap()
            );
        }
        assert!(steps >= 3);
        assert!(matches!(
            resumed.advance(
                Selection::Node(live.root()),
                Budget {
                    max_edges: 1,
                    admission: Admission::Complete
                }
            ),
            Err(SearchError::ForeignNode)
        ));
    }
}

fn integer_terminal(_: &State, _: &ReachedOne) -> f64 {
    1.0
}
fn integer_profile() -> RecoveryProfile<valanga::Solo, ReachedOne, State> {
    RecoveryProfile {
        id: "integer-terminal-one-v1",
        terminal_score: integer_terminal,
        objective: Objective::Maximize,
    }
}
fn integer_step(search: &mut Search<IntegerReduction>) {
    search
        .advance(
            Selection::Uniform,
            Budget {
                max_edges: 10000,
                admission: Admission::Complete,
            },
        )
        .unwrap();
    search.evaluate_pending(|s, _| s.value() as f64).unwrap();
}
#[test]
fn integer_parallel_edges_incoming_parents_and_layered_identity_survive() {
    let mut live = Search::new(IntegerReduction, State::new(8).unwrap(), integer_terminal).unwrap();
    live.evaluate_pending(|s, _| s.value() as f64).unwrap();
    integer_step(&mut live);
    let mut resumed = Search::restore(
        IntegerReduction,
        &live.snapshot(integer_profile().id).unwrap(),
        integer_profile(),
        Limits::default(),
    )
    .unwrap();
    for _ in 0..6 {
        integer_step(&mut live);
        integer_step(&mut resumed);
        assert_eq!(
            live.snapshot(integer_profile().id).unwrap(),
            resumed.snapshot(integer_profile().id).unwrap()
        );
    }
    assert!(live.find(2, 2).is_some() && live.find(6, 2).is_some());
    let parent = live.find(2, 2).unwrap();
    let children: Vec<_> = live
        .edges()
        .filter(|e| e.parent == parent)
        .map(|e| e.child)
        .collect();
    assert_eq!(children.len(), 2);
    assert_eq!(children[0], children[1]);
    assert!(
        resumed
            .node(resumed.find(3, 1).unwrap())
            .unwrap()
            .incoming_count()
            >= 2
    );
    let final_bytes = live.snapshot(integer_profile().id).unwrap();
    let final_restore = Search::restore(
        IntegerReduction,
        &final_bytes,
        integer_profile(),
        Limits::default(),
    )
    .unwrap();
    assert_eq!(
        final_restore.snapshot(integer_profile().id).unwrap(),
        final_bytes
    );
}

#[test]
fn pending_capture_foreign_tickets_and_incompatible_profiles_are_rejected() {
    let mut live = Search::with_objective(
        Nim,
        atomheart::nim::State::new(9, Player::White),
        nim::terminal,
        nim::objective(),
    )
    .unwrap();
    let old_batch = live.pending_evaluation().unwrap();
    assert!(matches!(
        live.snapshot(profile().id),
        Err(RecoveryError::Search(SearchError::AwaitingEvaluation))
    ));
    nim::evaluate(&mut live);
    let bytes = live.snapshot(profile().id).unwrap();
    let mut resumed = restore(&bytes);
    resumed
        .advance(
            Selection::Uniform,
            Budget {
                max_edges: 3,
                admission: Admission::Complete,
            },
        )
        .unwrap();
    assert_eq!(
        resumed.apply(old_batch.response([0.0]).unwrap()),
        Err(SearchError::InvalidPrediction)
    );
    nim::evaluate(&mut resumed);
    let mut wrong = profile();
    wrong.id = "different-score-v1";
    assert!(matches!(
        Search::restore(Nim, &bytes, wrong, Limits::default()),
        Err(RecoveryError::Invalid("incompatible evaluation profile"))
    ));
    let mut wrong = profile();
    wrong.objective = Objective::Maximize;
    assert!(matches!(
        Search::restore(Nim, &bytes, wrong, Limits::default()),
        Err(RecoveryError::Invalid("incompatible objective"))
    ));
    assert!(
        Search::restore(
            IntegerReduction,
            &bytes,
            integer_profile(),
            Limits::default()
        )
        .is_err()
    );
    assert!(Search::restore(Nim, &bytes, profile(), Limits { nodes: 0, edges: 0 }).is_err());
}

#[test]
fn malformed_bytes_never_panic_and_structural_corruption_is_rejected() {
    let mut live = nim::search(8, Player::White);
    nim::step(&mut live);
    nim::step(&mut live);
    let bytes = live.snapshot(profile().id).unwrap();
    for end in 0..bytes.len() {
        assert!(
            Search::restore(Nim, &bytes[..end], profile(), Limits::default()).is_err(),
            "prefix {end}"
        );
    }
    for index in 0..bytes.len() {
        let mut changed = bytes.clone();
        changed[index] ^= 0xff;
        // Some altered finite estimates/counters can describe a different valid
        // history. A snapshot validates structure, not cryptographic authenticity.
        let _ = Search::restore(Nim, &changed, profile(), Limits::default());
    }
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(Search::restore(Nim, &extra, profile(), Limits::default()).is_err());
    let mut version = bytes.clone();
    version[8] = 99;
    assert!(Search::restore(Nim, &version, profile(), Limits::default()).is_err());
    // Last edge's action ordinal, child, and parent must all be validated.
    for offset in [1, 8, 12, 16] {
        let mut bad = bytes.clone();
        let index = bad.len() - offset;
        bad[index] = 255;
        assert!(Search::restore(Nim, &bad, profile(), Limits::default()).is_err());
    }
    // The root state is followed by the version-3 exact-key alias tag.
    let state = Nim.encode_state(&atomheart::nim::State::new(8, Player::White));
    let offset = bytes.windows(state.len()).position(|w| w == state).unwrap();
    let mut bad = bytes.clone();
    assert_eq!(bad[offset + state.len()], 0);
    bad[offset + state.len()] = 255;
    assert!(Search::restore(Nim, &bad, profile(), Limits::default()).is_err());
    // Encoding equal bytes as a distinct key blob is noncanonical, too.
    let tag = offset + state.len();
    let mut redundant = bytes[..tag].to_vec();
    redundant.push(1);
    redundant.extend_from_slice(&(state.len() as u64).to_le_bytes());
    redundant.extend_from_slice(&state);
    redundant.extend_from_slice(&bytes[tag + 1..]);
    assert!(matches!(
        Search::restore(Nim, &redundant, profile(), Limits::default()),
        Err(RecoveryError::Invalid("noncanonical exact identity alias"))
    ));
}

#[test]
fn bounded_snapshot_append_preserves_prefix_and_refusal_state() {
    let mut live = nim::search(12, Player::Black);
    nim::step(&mut live);
    let snapshot = live.snapshot(profile().id).unwrap();
    let prefix = b"application envelope".to_vec();
    let mut output = prefix.clone();
    live.snapshot_into(profile().id, &mut output, prefix.len() + snapshot.len())
        .unwrap();
    assert_eq!(&output[..prefix.len()], prefix);
    assert_eq!(&output[prefix.len()..], snapshot);
    for limit in [
        0,
        prefix.len() - 1,
        prefix.len(),
        prefix.len() + snapshot.len() - 1,
    ] {
        let mut output = prefix.clone();
        assert!(
            live.snapshot_into(profile().id, &mut output, limit)
                .is_err()
        );
        assert_eq!(output, prefix);
        assert_eq!(live.snapshot(profile().id).unwrap(), snapshot);
    }
    let mut output = prefix.clone();
    assert!(live.snapshot_into("", &mut output, usize::MAX).is_err());
    assert_eq!(output, prefix);
    live.advance(
        Selection::Uniform,
        Budget {
            max_edges: 100,
            admission: Admission::Complete,
        },
    )
    .unwrap();
    assert!(matches!(
        live.snapshot_into(profile().id, &mut output, usize::MAX),
        Err(RecoveryError::Search(SearchError::AwaitingEvaluation))
    ));
    assert_eq!(output, prefix);
}
