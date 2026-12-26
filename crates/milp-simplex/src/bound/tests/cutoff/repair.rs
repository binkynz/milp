//! Bounds of multipliers stepped along their own grids, against the parent module's oracle.

use std::cmp::Ordering;

use proptest::prelude::*;
use proptest::strategy::ValueTree as _;

use milp_core::clock;
use milp_exact::value;

use crate::bound::{self, tests};
use crate::model::{column, row};
use crate::{session, slot, solve};

// LPs whose columns mostly have no upper side, at costs that keep them bounded, so a basic
// column's reduced cost must not round below zero.
fn open_above() -> impl Strategy<Value = super::Lp> {
    super::lp().prop_map(|mut lp| {
        for column in &mut lp.columns {
            if column.open == column::Steering::NONE {
                column.upper = super::OPEN;
                column.open = column::Steering::of(
                    column::SideRole::from_steering(false),
                    column::SideRole::from_steering(true),
                );
            }
        }
        for cost in &mut lp.costs {
            *cost = cost.abs();
        }
        lp
    })
}

fn clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
}

fn corrections(clock: &clock::DetClock) -> u64 {
    clock.family_count(clock::CounterFamily::Correction384)
        + clock.family_count(clock::CounterFamily::CorrectionWide)
}

// Reads the repaired bound of `lp`'s optimum where its rounded multipliers give none, and checks a
// stepped one against the oracle and the corrected bound; whether it was stepped.
fn check(lp: &super::Lp) -> bool {
    let mut engine = lp.session();
    let mut clk = clock();
    let repaired = {
        let solve::Outcome::Optimal(view) = engine.solve(super::request(None)).unwrap() else {
            return false;
        };
        if view.safe_direct().unwrap().is_some() {
            return false;
        }
        view.safe_repaired_with_clock(&mut clk).unwrap()
    };
    let mut other = lp.session();
    let solve::Outcome::Optimal(view) = other.solve(super::request(None)).unwrap() else {
        panic!("expected the same optimum");
    };
    let corrected = view.safe().unwrap();

    let Some(cert) = engine.bound_certificate().unwrap() else {
        // No steps were found, so the correction ran as it would have alone.
        assert_eq!(
            repaired.map(|safe| safe.value()),
            corrected.map(|safe| safe.value())
        );
        return false;
    };
    assert!(clk.spent_sub_ticks() > 0);
    assert_eq!(corrections(&clk), 0);
    assert_eq!(repaired, Some(cert.safe_bound()));
    let evaluated = engine
        .proof()
        .optimum_direct(engine.model(), engine.scaling(), engine.state());
    let evaluated = evaluated.unwrap().unwrap();
    let _ = lp.check_bound(&engine, &cert, |column| {
        evaluated.reduced(slot::Var::from(column)).unwrap()
    });

    if let Some(corrected) = corrected {
        let corrected = corrected.value().approximate();
        let given = cert.safe_bound().value().approximate();
        // Both stepped and corrected bounds move scaled duals by a few ULPs, so include the cost
        // scale when large cost terms cancel to a bound near zero.
        let cost_scale = lp
            .costs
            .iter()
            .fold(0.0_f64, |most, &cost| most.max((cost as f64).abs()));
        assert!(
            (corrected - given).abs() <= 1e-6 * (1.0 + corrected.abs()) + 1e-11 * cost_scale,
            "corrected={corrected} given={given} cost_scale={cost_scale}"
        );
    }
    true
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(256))]

    #[test]
    fn every_stepped_bound_is_proved_by_its_dyadic_multipliers(lp in open_above()) {
        check(&lp);
    }
}

// The property above says nothing if no LP needs steps, so a fixed sample counts them.
#[test]
fn sampled_lps_with_open_columns_are_stepped_without_a_correction() {
    let mut runner = proptest::test_runner::TestRunner::deterministic();
    let stepped = (0..400)
        .filter(|_| check(&open_above().new_tree(&mut runner).unwrap().current()))
        .count();
    assert!(stepped >= 40, "{stepped} of 400");
}

fn read(
    mut engine: session::Session,
    bound: impl Fn(&solve::solution::View<'_>, &mut clock::DetClock) -> Option<bound::Safe>,
) -> (Option<value::Value>, u64) {
    let mut clk = clock();
    let solve::Outcome::Optimal(view) = engine.solve(super::request(None)).unwrap() else {
        panic!("expected an optimum");
    };
    let value = bound(&view, &mut clk).map(|safe| safe.value());
    (value, corrections(&clk))
}

// A column open both ways needs its reduced cost at zero exactly, which only the correction gives.
#[test]
fn a_column_free_on_both_sides_is_still_corrected() {
    let stepped = read(tests::torn(), |view, clk| {
        view.safe_repaired_with_clock(clk).unwrap()
    });
    let corrected = read(tests::torn(), |view, clk| {
        view.safe_with_clock(clk).unwrap()
    });
    assert_eq!(stepped, corrected);
    assert!(stepped.0.is_some() && stepped.1 > 0);
    assert_ne!(stepped.0.unwrap().sign(), Ordering::Greater);
}

// Large cost terms cancel to an exact optimum of zero, so the small ULP difference between the
// stepped and corrected bounds exceeds a tolerance scaled only by the bound itself.
#[test]
fn a_cancelled_scaled_optimum_agrees_with_its_corrected_bound() {
    let steering = column::Steering::of(column::SideRole::Owned, column::SideRole::Steering);
    let below = column::Steering::of(column::SideRole::Steering, column::SideRole::Owned);
    let lp = super::Lp {
        columns: vec![
            super::Column {
                lower: 1,
                upper: super::OPEN,
                open: steering,
            },
            super::Column {
                lower: -super::OPEN,
                upper: -5,
                open: below,
            },
            super::Column {
                lower: -3,
                upper: super::OPEN,
                open: steering,
            },
            super::Column {
                lower: 4,
                upper: super::OPEN,
                open: steering,
            },
            super::Column {
                lower: -super::OPEN,
                upper: -1,
                open: below,
            },
            super::Column {
                lower: 0,
                upper: super::OPEN,
                open: steering,
            },
            super::Column {
                lower: 2,
                upper: super::OPEN,
                open: steering,
            },
            super::Column {
                lower: -super::OPEN,
                upper: 0,
                open: below,
            },
        ],
        rows: vec![
            (vec![0, 0, 0, 0, 0, 0, 0, 0], row::Range::AtLeast(0)),
            (vec![0, 0, 3, 0, -5, 0, 0, 0], row::Range::AtMost(3)),
            (vec![0, 0, 0, 2, 0, 0, 0, 0], row::Range::AtLeast(8)),
            (vec![1, 1, 3, 1, 2, -2, 2, 0], row::Range::Equal(10)),
            (vec![0, 0, 3, 0, 3, 0, 0, 0], row::Range::AtLeast(-7)),
            (vec![-2, 0, -3, -4, -2, 2, 2, 0], row::Range::AtLeast(3)),
            (vec![1, -2, -1, 0, -3, 4, 2, -1], row::Range::AtMost(36)),
            (vec![-2, 2, -1, -4, 3, -5, -2, 1], row::Range::AtMost(-53)),
            (vec![-4, -1, -3, 4, 3, -3, -1, 0], row::Range::Equal(2)),
            (vec![0, 0, 1, -2, 0, 2, 0, 0], row::Range::AtLeast(-8)),
            (vec![-1, -2, 0, 0, -3, 1, -5, 0], row::Range::Equal(-28)),
            (vec![0, 0, 0, 0, 0, 0, 0, 0], row::Range::AtLeast(0)),
        ],
        costs: vec![
            67_108_864,
            134_217_728,
            117_440_512,
            83_886_080,
            83_886_080,
            0,
            50_331_648,
            0,
        ],
        tightened: Vec::new(),
        witness: vec![2, -5, -1, 4, -1, 1, 8, 0],
    };
    assert!(check(&lp));
}
