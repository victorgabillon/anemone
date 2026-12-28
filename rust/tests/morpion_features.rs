#[path = "../examples/support/morpion_features.rs"]
mod features;
use atomheart::morpion::{ActionMode, CoordinateMode, Line, Morpion, State, Symmetry, Variant};
use serde_json::Value as J;
use valanga::StateCodec;

fn state(c: &J) -> State {
    let variant = if c["variant"] == "5T" {
        Variant::Touching5T
    } else {
        Variant::Disjoint5D
    };
    let points = c["points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (p[0].as_i64().unwrap() as i32, p[1].as_i64().unwrap() as i32));
    let lines = c["lines"].as_array().unwrap().iter().map(|p| {
        Line::new(
            (p[0].as_i64().unwrap() as i32, p[1].as_i64().unwrap() as i32),
            (p[2].as_i64().unwrap() as i32, p[3].as_i64().unwrap() as i32),
        )
        .unwrap()
    });
    State::from_geometry(variant, points, lines).unwrap()
}
#[test]
fn actual_chipiron_features_all_frames_subsets_and_codecs() {
    let fixture: J = serde_json::from_str(include_str!(
        "../../specs/fixtures/morpion-features-v1.json"
    ))
    .unwrap();
    for c in fixture["cases"].as_array().unwrap() {
        let base = state(c);
        for (i, symmetry) in Symmetry::ALL.into_iter().enumerate() {
            let s = base.transformed(symmetry);
            assert_eq!(s.legal_actions(), s.reference_actions());
            let actual = features::extract(&s);
            for (j, &v) in actual.iter().enumerate() {
                let expected = c["features"][i][j].as_f64().unwrap();
                assert!(
                    (v - expected).abs() <= 1e-12,
                    "{} symmetry {i} feature {j}: {v} != {expected}",
                    c["name"]
                );
                assert_eq!(
                    (v as f32).to_bits(),
                    c["float32_bits"][i][j].as_u64().unwrap() as u32
                );
            }
            for (name, indices) in fixture["subsets"].as_object().unwrap() {
                let expected: Vec<_> = indices
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| actual[x.as_u64().unwrap() as usize] as f32)
                    .collect();
                assert_eq!(features::subset(name, &actual).unwrap(), expected);
            }
            for mode in [CoordinateMode::Raw, CoordinateMode::Canonical] {
                let s = if mode == CoordinateMode::Raw {
                    s.clone()
                } else {
                    s.canonicalize().state
                };
                let game = Morpion::new(mode, ActionMode::Representatives);
                let restored = game.decode_state(&game.encode_state(&s)).unwrap();
                assert_eq!(features::extract(&s), features::extract(&restored));
                if let Some(&a) = s.legal_actions().first() {
                    assert_eq!(
                        features::extract(&s.play(a).unwrap()),
                        features::extract(&restored.play(a).unwrap())
                    );
                }
            }
        }
    }
}

#[test]
fn transpositions_and_equal_dots_do_not_erase_line_usage() {
    for variant in [Variant::Touching5T, Variant::Disjoint5D] {
        let root = State::initial(variant);
        let a = root.legal_actions()[0];
        let first = root.play(a).unwrap();
        let b = *root
            .legal_actions()
            .iter()
            .find(|&&b| b != a && first.play(b).is_ok() && root.play(b).unwrap().play(a).is_ok())
            .unwrap();
        let ab = first.play(b).unwrap();
        let ba = root.play(b).unwrap().play(a).unwrap();
        assert_eq!(ab.identity(), ba.identity());
        assert_eq!(features::extract(&ab), features::extract(&ba));
        let dots_only = State::from_geometry(variant, first.points().iter().copied(), []).unwrap();
        assert_eq!(first.points(), dots_only.points());
        assert_ne!(first.identity(), dots_only.identity());
        assert_ne!(features::extract(&first), features::extract(&dots_only));
    }
}
