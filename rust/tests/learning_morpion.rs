#[path = "../examples/support/learning.rs"]
mod learning;
#[path = "../examples/support/morpion.rs"]
mod morpion;
use atomheart::morpion::{State, Variant};

#[test]
fn four_learning_interactions_and_two_after_recovery_in_both_variants() {
    for variant in [Variant::Touching5T, Variant::Disjoint5D] {
        let mut search = learning::fresh(variant);
        let mut model = learning::LinearModel::default();
        for generation in 1..=4 {
            let round = learning::round(&mut search, &mut model, variant);
            assert_eq!(round.generation, generation);
            assert!(round.samples <= 8 && round.reevaluated <= 32);
            assert!(round.changed_priorities > 0);
        }
        let bytes = learning::save(&search, model);
        for bad in [&bytes[..20], &[0; 40][..]] {
            assert!(learning::restore(bad).is_err());
        }
        let mut bad = bytes.clone();
        bad[8..16].copy_from_slice(&99_u64.to_le_bytes());
        assert!(learning::restore(&bad).is_err());
        let mut bad = bytes.clone();
        bad[16..24].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(learning::restore(&bad).is_err());
        let (mut restored, mut other) = learning::restore(&bytes).unwrap();
        assert!(restored.node(search.root()).is_err());
        for _ in 0..2 {
            assert_eq!(
                learning::round(&mut search, &mut model, variant),
                learning::round(&mut restored, &mut other, variant)
            );
            assert_eq!(
                learning::save(&search, model),
                learning::save(&restored, other)
            );
        }
        learning::selection_control(variant);
    }
}
#[test]
fn actual_geometry_features_and_independent_linear_fit_control() {
    let state = State::initial(Variant::Touching5T);
    assert_eq!(
        learning::features(&state),
        [1.0, 0.0, state.reference_actions().len() as f64 / 32.0]
    );
    let samples = [learning::Sample {
        features: [1.0, 0.0, 0.0],
        remaining: 4.0,
    }];
    let mut model = learning::LinearModel::default();
    model.fit(&samples);
    // One-dimensional update w += 0.5*(4-w), eight times.
    assert_eq!(model.weights, [4.0 * (1.0 - 0.5_f64.powi(8)), 0.0, 0.0]);
}
