use milp_core::problem::{builder, column, objective};
use milp_core::{proof, raw, scale};
use milp_exact::number;
use milp_search as mip_search;

use crate::{exact, model, outcome};

#[test]
fn unscales_events_and_level_outcomes_by_objective_id_slot() {
    // Unused ObjectiveId(0): Minimize, sigma = 2, const = 10.
    // Active level 0 -> ObjectiveId(1): Maximize, sigma = 5, const = 100.
    let rescale = scale::Rescale::new(
        vec![number::Rational::one()],
        vec![
            scale::ObjectiveRescale::new(
                raw::RawSense::Minimize,
                number::Rational::from(2),
                number::Rational::from(10),
            ),
            scale::ObjectiveRescale::new(
                raw::RawSense::Maximize,
                number::Rational::from(5),
                number::Rational::from(100),
            ),
        ],
    );
    let senses = [model::Sense::Maximize, model::Sense::Minimize];
    let level_to_objective = [1_usize, 0_usize];
    let expected_o1 = exact::Rational::from_number(number::Rational::from(102));
    let expected_o0 = exact::Rational::from_number(number::Rational::from(15));

    let ev = mip_search::SearchEvent::DualBoundImproved {
        level: objective::LevelId::new(0),
        bound: number::Rational::from(-10),
        cumulative_sub_ticks: 0,
    };
    let translated = super::translate_event(&ev, Some(&rescale), &senses, &level_to_objective)
        .unwrap()
        .unwrap();
    assert!(matches!(
        translated,
        outcome::ProgressEvent::DualBoundImproved { dual_bound, .. } if dual_bound == expected_o1
    ));

    let ev_second = mip_search::SearchEvent::DualBoundImproved {
        level: objective::LevelId::new(1),
        bound: number::Rational::from(10),
        cumulative_sub_ticks: 0,
    };
    let translated_second =
        super::translate_event(&ev_second, Some(&rescale), &senses, &level_to_objective)
            .unwrap()
            .unwrap();
    assert!(matches!(
        translated_second,
        outcome::ProgressEvent::DualBoundImproved { dual_bound, .. } if dual_bound == expected_o0
    ));

    // Direct check with unused ObjectiveId(0) (only level 0 -> ObjectiveId(1)).
    assert_eq!(
        super::unscale_objective(
            &number::Rational::from(-10),
            0,
            &[model::Sense::Maximize],
            Some(&rescale),
            &[1_usize],
        )
        .unwrap(),
        expected_o1
    );
}

#[test]
fn unscale_objective_and_ray_fail_loudly_on_rescale_errors() {
    let bad_scale = scale::Rescale::new(
        vec![number::Rational::one()],
        vec![scale::ObjectiveRescale::new(
            raw::RawSense::Maximize,
            number::Rational::zero(),
            number::Rational::from(10),
        )],
    );
    let val = number::Rational::from(3);
    let senses = [model::Sense::Maximize];

    assert!(matches!(
        super::unscale_objective(&val, 0, &senses, Some(&bad_scale), &[0]),
        Err(outcome::SolveError::InvalidOptions { .. })
    ));
    assert!(matches!(
        super::unscale_objective(&val, 0, &senses, Some(&bad_scale), &[5]),
        Err(outcome::SolveError::InvalidOptions { .. })
    ));
    assert!(matches!(
        super::unscale_objective(&val, 1, &senses, Some(&bad_scale), &[0]),
        Err(outcome::SolveError::InvalidOptions { .. })
    ));
    // None-rescale branch also fails loudly when level_index >= senses.len().
    assert!(matches!(
        super::unscale_objective(&val, 1, &senses, None, &[0]),
        Err(outcome::SolveError::InvalidOptions { .. })
    ));
    let ev = mip_search::SearchEvent::DualBoundImproved {
        level: objective::LevelId::new(0),
        bound: val,
        cumulative_sub_ticks: 0,
    };
    assert!(matches!(
        super::translate_event(&ev, Some(&bad_scale), &senses, &[0]),
        Err(outcome::SolveError::InvalidOptions { .. })
    ));

    let mut mb = builder::Builder::new();
    let x = mb.add_continuous(0, 10).unwrap();
    let y = mb.add_continuous(0, 10).unwrap();
    mb.objective(vec![(x, 1), (y, 1)]).unwrap();
    let prob_plain = mb.build().unwrap();
    let prob_zero = prob_plain.clone().with_rescale(scale::Rescale::new(
        vec![number::Rational::zero(), number::Rational::one()],
        vec![scale::ObjectiveRescale::new(
            raw::RawSense::Minimize,
            number::Rational::one(),
            number::Rational::zero(),
        )],
    ));
    let ray = proof::Ray::new(vec![(x, 1)]);
    assert!(matches!(
        super::translate_ray(Some(&ray), &prob_zero, None),
        Err(outcome::SolveError::InvalidOptions { .. })
    ));
    let oob_ray = proof::Ray::new(vec![(column::Id::new(9), 1)]);
    assert!(matches!(
        super::translate_ray(Some(&oob_ray), &prob_zero, None),
        Err(outcome::SolveError::InvalidOptions { .. })
    ));
    // None-rescale branch rejects out-of-range columns even when step == 0.
    let oob_zero_ray = proof::Ray::new(vec![(column::Id::new(9), 0)]);
    assert!(matches!(
        super::translate_ray(Some(&oob_zero_ray), &prob_plain, None),
        Err(outcome::SolveError::InvalidOptions { .. })
    ));
    // Rescaled branch rejects duplicate column entries instead of overwriting.
    let dup_ray = proof::Ray::new(vec![(x, 1), (x, 2)]);
    assert!(matches!(
        super::translate_ray(Some(&dup_ray), &prob_zero, None),
        Err(outcome::SolveError::InvalidOptions { detail }) if detail.contains("duplicate")
    ));
}

#[test]
fn translate_ray_returns_none_for_unrepresentable_coprime_ray() {
    let mut mb = builder::Builder::new();
    let x = mb.add_continuous(0, 10).unwrap();
    let y = mb.add_continuous(0, 10).unwrap();
    mb.objective(vec![(x, 1), (y, 1)]).unwrap();

    // Unscaled ray becomes [1, 2^128], which is coprime and exceeds i128::MAX.
    let pow64 = number::Rational::from(1_i128 << 64);
    let pow128 = &pow64 * &pow64;
    let inv_pow128 = number::Rational::one().checked_div(&pow128).unwrap();
    let prob = mb.build().unwrap().with_rescale(scale::Rescale::new(
        vec![number::Rational::one(), inv_pow128],
        vec![scale::ObjectiveRescale::new(
            raw::RawSense::Minimize,
            number::Rational::one(),
            number::Rational::zero(),
        )],
    ));
    let ray = proof::Ray::new(vec![(x, 1), (y, 1)]);

    assert_eq!(super::translate_ray(Some(&ray), &prob, None).unwrap(), None);
}
