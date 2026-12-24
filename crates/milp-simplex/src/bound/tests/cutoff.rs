//! Cutoff certificates against an oracle that rebuilds the LP from its written data in exact
//! fractions and never reads the engine's matrix, boxes or evaluation.

use std::cmp::Ordering;
use std::sync::Arc;

use proptest::prelude::*;

use milp_core::clock;
use milp_exact::integer::Integer as _;
use milp_exact::{integer, value, vast};

use crate::model::{builder, column, fixture, objective, row};
use crate::{bound, cert, policy, session, slot, solve};

type Fraction = integer::Fraction<vast::Vast>;

const OPEN: i64 = 1 << 20;

// A column's box, with the sides that only steer.
#[derive(Clone, Copy, Debug)]
struct Column {
    lower: i64,
    upper: i64,
    open: column::Steering,
}

#[derive(Clone, Debug)]
struct Lp {
    columns: Vec<Column>,
    rows: Vec<(Vec<i64>, row::Range)>,
    costs: Vec<i64>,
    // Boxes tightened after the build: (column, side, value).
    tightened: Vec<(usize, bound::Side, i64)>,
    // A point that meets every row and every tightened box.
    witness: Vec<i64>,
}

fn whole(value: i64) -> Fraction {
    Fraction::integer(vast::Vast::from_i128(i128::from(value)))
}

fn sign(value: Fraction) -> Ordering {
    value.numerator().signum()
}

fn multiplier(multiplier: bound::Multiplier) -> Fraction {
    let numerator = vast::Vast::from_i128(i128::from(multiplier.numerator()));
    let shift = u32::from(multiplier.exponent().unsigned_abs());
    if multiplier.exponent() >= 0 {
        let denominator = vast::Vast::ONE.checked_shl(shift).unwrap();
        Fraction::new(numerator, denominator).unwrap()
    } else {
        Fraction::integer(numerator.checked_shl(shift).unwrap())
    }
}

fn dot(weights: &[i64], point: &[i64]) -> i64 {
    weights.iter().zip(point).map(|(a, x)| a * x).sum()
}

fn column_id(slot: usize) -> column::Id {
    column::Id::new(u32::try_from(slot).unwrap())
}

fn terms(coefficients: &[i64]) -> crate::model::term::Terms {
    fixture::terms(
        coefficients
            .iter()
            .enumerate()
            .filter(|&(_, &value)| value != 0)
            .map(|(slot, &value)| (column_id(slot), value)),
    )
}

// The least of weight · bound over a range, none when it is at a side that does not exist.
fn least(weight: Fraction, (lower, upper): (Option<i64>, Option<i64>)) -> Option<Fraction> {
    match sign(weight) {
        Ordering::Equal => Some(Fraction::ZERO),
        Ordering::Greater => weight.scaled(lower?),
        Ordering::Less => weight.scaled(upper?),
    }
}

impl Lp {
    fn session(&self) -> session::Session {
        let mut build = builder::Builder::new();
        for column in &self.columns {
            build
                .steered(fixture::bounds(column.lower, column.upper), column.open)
                .unwrap();
        }
        for (coefficients, range) in &self.rows {
            build.row(terms(coefficients), *range).unwrap();
        }
        let (build, _) = build.objective(terms(&self.costs)).unwrap();
        let mut engine =
            session::Session::new(Arc::new(build.build()), policy::SimplexPolicy::default());
        for &(slot, side, value) in &self.tightened {
            assert_ne!(
                engine.tighten(column_id(slot), side, value).unwrap(),
                bound::Tightened::Empty
            );
        }
        engine
    }

    fn optimum(&self) -> f64 {
        match self.session().solve(request(None)).unwrap() {
            solve::Outcome::Optimal(view) => view.objective().unwrap(),
            other => panic!("expected an optimum, got {other:?}"),
        }
    }

    // A cutoff that many parts of the way down from the optimum to the least cost over the boxes,
    // open columns left out.
    fn cutoff(&self, optimum: f64, share: f64) -> i64 {
        let corner: i64 = self
            .columns
            .iter()
            .zip(&self.costs)
            .filter(|(column, _)| !column.open.any())
            .map(|(column, &cost)| (cost * column.lower).min(cost * column.upper))
            .sum();
        (optimum - 1e-6 * optimum.abs() - share * (optimum - corner as f64).max(0.0)).ceil() as i64
            - 1
    }

    // The column's box as built, open sides missing.
    fn built(&self, slot: usize) -> (Option<i64>, Option<i64>) {
        let column = self.columns.get(slot).unwrap();
        (
            (!column.open.lower.is_steering()).then_some(column.lower),
            (!column.open.upper.is_steering()).then_some(column.upper),
        )
    }

    // The column's box after the tightenings.
    fn stood(&self, slot: usize) -> (Option<i64>, Option<i64>) {
        let (mut lower, mut upper) = self.built(slot);
        for &(at, side, value) in &self.tightened {
            if at == slot {
                match side {
                    bound::Side::Lower => lower = Some(lower.map_or(value, |now| now.max(value))),
                    bound::Side::Upper => upper = Some(upper.map_or(value, |now| now.min(value))),
                }
            }
        }
        (lower, upper)
    }

    // The row's written sides, each narrowed to what the built boxes alone imply.
    fn sides(&self, (coefficients, range): &(Vec<i64>, row::Range)) -> (Option<i64>, Option<i64>) {
        let reach = |flip: i64| {
            coefficients
                .iter()
                .enumerate()
                .filter(|&(_, &value)| value != 0)
                .try_fold(0_i64, |total, (slot, &value)| {
                    let (lower, upper) = self.built(slot);
                    let at = if value * flip > 0 { lower } else { upper };
                    Some(total + value * at?)
                })
        };
        let (lower, upper) = range.bounds();
        let (least, most) = (reach(1), reach(-1));
        (
            lower.max(least),
            match (upper, most) {
                (Some(own), Some(most)) => Some(own.min(most)),
                (own, most) => own.or(most),
            },
        )
    }

    // The bound `cert`'s multipliers prove by weak duality and the reduced costs c − Aᵀ y; panics
    // where a term rests on a side the LP does not have.
    fn proved(&self, cert: &cert::Cutoff) -> (Fraction, Vec<Fraction>) {
        let mut reduced: Vec<Fraction> = self.costs.iter().map(|&cost| whole(cost)).collect();
        let mut total = Fraction::ZERO;
        let mut last = None;
        for &(id, listed) in cert.multipliers() {
            assert!(last < Some(id), "rows out of order");
            last = Some(id);
            let y = multiplier(listed);
            assert_ne!(sign(y), Ordering::Equal);
            let written = self.rows.get(id.get() as usize).unwrap();
            total = total
                .checked_add(least(y, self.sides(written)).expect("a row side that exists"))
                .unwrap();
            for (cost, &value) in reduced.iter_mut().zip(&written.0) {
                *cost = cost.checked_sub(y.scaled(value).unwrap()).unwrap();
            }
        }
        for (slot, &cost) in reduced.iter().enumerate() {
            total = total
                .checked_add(least(cost, self.stood(slot)).expect("a column side that exists"))
                .unwrap();
        }
        (total, reduced)
    }

    // Checks the certificate behind `safe`, or that a corrected bound has none; whether it had one.
    fn check(&self, engine: &session::Session, safe: bound::Safe, cutoff: i64) -> bool {
        let corrected = engine.correction().is_some() || engine.wide_correction().is_some();
        let Some(cert) = engine.cutoff_certificate() else {
            assert!(corrected, "a direct bound without its certificate");
            return false;
        };
        assert!(!corrected);
        assert_eq!((cert.cutoff(), cert.safe_bound()), (cutoff, safe));
        assert_eq!(cert.objective(), engine.active_objective());
        engine.confirm(cert.binding()).unwrap();
        assert!(engine.verify_cutoff(&cert).unwrap());

        let (total, reduced) = self.proved(&cert);
        assert_eq!(total, super::rational(&safe.value()));
        let excess = total.checked_sub(whole(cutoff)).unwrap();
        assert_eq!(sign(excess), Ordering::Greater);
        let evaluated = engine.proof().last(engine.binding()).unwrap();
        for (slot, &cost) in reduced.iter().enumerate() {
            let kept = evaluated.reduced(slot::Var::from(column_id(slot))).unwrap();
            assert_eq!(cost, super::rational(&kept), "column {slot}");
        }
        // A point of the LP costs at least what the proof says every one does.
        let spare = whole(dot(&self.costs, &self.witness))
            .checked_sub(total)
            .unwrap();
        assert_ne!(sign(spare), Ordering::Less);
        true
    }
}

fn request(cutoff: Option<i64>) -> solve::Request {
    solve::Request::new(solve::Budget::new(solve::Pivots::new(1_000))).with_cutoff(cutoff)
}

// Unit columns in a path, one of every two neighbours chosen, at costs 1 to 7 times `scale`.
fn path(columns: usize, scale: i64) -> Lp {
    let unit = Column {
        lower: 0,
        upper: 1,
        open: column::Steering::NONE,
    };
    Lp {
        columns: vec![unit; columns],
        rows: (1..columns)
            .map(|at| {
                let mut coefficients = vec![0; columns];
                for slot in [at - 1, at] {
                    *coefficients.get_mut(slot).unwrap() = 1;
                }
                (coefficients, row::Range::AtLeast(1))
            })
            .collect(),
        costs: (0..7)
            .cycle()
            .map(|cost| (3 * cost % 7 + 1) * scale)
            .take(columns)
            .collect(),
        tightened: Vec::new(),
        witness: vec![1; columns],
    }
}

// Ends `engine` at `cutoff`, which its solve must reach.
fn cut_off(engine: &mut session::Session, cutoff: i64) -> bound::Safe {
    match engine.solve(request(Some(cutoff))).unwrap() {
        solve::Outcome::Cutoff(safe) => safe,
        other => panic!("expected a cutoff, got {other:?}"),
    }
}

// A path long enough for a cutoff check to come due, stopped below its optimum.
fn stopped_below() -> (Lp, session::Session, i64) {
    let lp = path(40, 1);
    let mut engine = lp.session();
    let cutoff = lp.cutoff(lp.optimum(), 0.5);
    let _ = cut_off(&mut engine, cutoff);
    (lp, engine, cutoff)
}

#[test]
fn a_cutoff_certificate_proves_its_bound_from_the_written_rows() {
    for columns in [40, 80, 160] {
        for scale in [1, 1 << 10, 1 << 20, 1 << 30] {
            let lp = path(columns, scale);
            let optimum = lp.optimum();
            for share in [0.5, 0.7] {
                let cutoff = lp.cutoff(optimum, share);
                let mut engine = lp.session();
                let safe = cut_off(&mut engine, cutoff);
                assert!(lp.check(&engine, safe, cutoff), "{columns} {scale}");
            }
        }
    }
}

// The proof is a Farkas proof once the objective stands as a row held to the cutoff.
#[test]
fn a_cutoff_certificate_with_the_objective_as_a_row_is_a_farkas_proof() {
    let (lp, engine, cutoff) = stopped_below();
    let cert = engine.cutoff_certificate().unwrap();

    let mut held = lp.clone();
    held.rows
        .push((lp.costs.clone(), row::Range::AtMost(cutoff)));
    let objective = row::Id::new(u32::try_from(lp.rows.len()).unwrap());
    let held = held.session();
    let farkas = |weight: i64| {
        let mut multipliers = cert.multipliers().to_vec();
        multipliers.push((objective, bound::Multiplier::new(weight, 0)));
        let margin = cert
            .safe_bound()
            .value()
            .checked_sub(value::Value::from_i128(i128::from(cutoff)))
            .unwrap();
        cert::Farkas::new(multipliers, margin, held.binding())
    };

    assert!(held.verify(&farkas(-1)).unwrap());
    assert!(!held.verify(&farkas(1)).unwrap());
}

#[test]
fn the_boxes_alone_prove_a_cutoff_below_their_least_cost() {
    let mut lp = path(3, 1);
    lp.tightened = vec![(1, bound::Side::Lower, 1)];
    let engine = lp.session();
    let least = lp.costs.get(1).copied().unwrap();
    let boxes = |cutoff| {
        let safe = bound::Safe::new(value::Value::from_i128(i128::from(least)), engine.binding());
        cert::Cutoff::new(Vec::new(), (engine.active_objective(), cutoff), safe)
    };

    assert!(engine.verify_cutoff(&boxes(least - 1)).unwrap());
    assert!(!engine.verify_cutoff(&boxes(least)).unwrap());
}

#[test]
fn a_solve_that_ends_without_a_cutoff_has_no_certificate() {
    assert_eq!(path(40, 1).session().cutoff_certificate(), None);

    // Each of these follows a cutoff, whose proof must not outlive it.
    let ends: [fn(&mut session::Session); 4] = [
        |engine| {
            let outcome = engine.solve(request(Some(i64::MAX))).unwrap();
            assert!(matches!(outcome, solve::Outcome::Optimal(_)));
        },
        |engine| {
            let outcome = engine.solve(request(None)).unwrap();
            assert!(matches!(outcome, solve::Outcome::Optimal(_)));
        },
        |engine| {
            let cancel = clock::CancelToken::new();
            cancel.cancel();
            let outcome = engine
                .solve_with_cancel(request(Some(5)), Some(&cancel))
                .unwrap();
            assert!(matches!(outcome, solve::Outcome::Unsolved(_)));
        },
        |engine| {
            for slot in 0..2 {
                let _ = engine
                    .tighten(column_id(slot), bound::Side::Upper, 0)
                    .unwrap();
            }
            let outcome = engine.solve(request(Some(5))).unwrap();
            assert!(matches!(outcome, solve::Outcome::Infeasible(_)));
        },
    ];
    for end in ends {
        let (_, mut engine, _) = stopped_below();
        assert!(engine.cutoff_certificate().is_some());
        end(&mut engine);
        assert_eq!(engine.cutoff_certificate(), None);
    }
}

// A solve stopped on its budget is no cutoff, even once its bound is read past the one it had.
#[test]
fn a_stopped_solve_has_no_certificate() {
    let mut engine = path(40, 1).session();
    let stop = solve::Request::new(solve::Budget::new(solve::Pivots::new(5)));
    let outcome = engine.solve(stop.with_bound(solve::Bound::Each)).unwrap();
    assert!(matches!(outcome, solve::Outcome::Unsolved(_)));
    assert!(engine.bound().unwrap().is_some());
    assert_eq!(engine.cutoff_certificate(), None);
}

#[test]
fn a_change_leaves_the_certificate_stale() {
    let changes: [fn(&mut session::Session); 4] = [
        |engine| {
            let _ = engine.tighten(column_id(0), bound::Side::Upper, 0).unwrap();
        },
        |engine| {
            engine
                .append_row(terms(&[1, 1]), row::Range::AtMost(1))
                .unwrap();
        },
        |engine| {
            let _ = engine.deactivate(&[row::Id::new(0)]).unwrap();
        },
        |engine| {
            engine.replace_objective(terms(&[1; 40])).unwrap();
        },
    ];
    for change in changes {
        let (_, mut engine, _) = stopped_below();
        let cert = engine.cutoff_certificate().unwrap();
        change(&mut engine);
        assert_eq!(engine.cutoff_certificate(), None);
        assert_eq!(
            engine.verify_cutoff(&cert),
            Err(cert::ConfirmationError::Stale)
        );
    }
}

#[test]
fn a_resumed_hold_leaves_no_certificate() {
    let (_, mut engine, _) = stopped_below();
    let hold = engine.hold();
    assert!(engine.cutoff_certificate().is_some());
    engine.resume(&hold).unwrap();
    assert_eq!(engine.cutoff_certificate(), None);
}

// 3w + x = 0 with w open both ways at cost 1 beside the path: w's multiplier is 1/3, which only
// the correction reaches.
#[test]
fn a_corrected_bound_cuts_off_without_a_dyadic_certificate() {
    let mut lp = path(40, 1);
    lp.columns.push(Column {
        lower: -OPEN,
        upper: OPEN,
        open: column::Steering::BOTH,
    });
    lp.costs.push(1);
    let mut coefficients = vec![0; 41];
    *coefficients.first_mut().unwrap() = 1;
    *coefficients.last_mut().unwrap() = 3;
    lp.rows.push((coefficients, row::Range::Equal(0)));

    let mut engine = lp.session();
    let safe = cut_off(&mut engine, lp.cutoff(lp.optimum(), 0.5));
    let correction = engine.correction().unwrap();
    assert!(!correction.1.multipliers().is_empty());
    assert_eq!(correction.0, safe.binding());
    assert_eq!(engine.cutoff_certificate(), None);
}

#[test]
fn a_tampered_certificate_is_rejected() {
    let (_, engine, cutoff) = stopped_below();
    let cert = engine.cutoff_certificate().unwrap();
    let (rows, objective, safe) = (
        cert.multipliers().to_vec(),
        cert.objective(),
        cert.safe_bound(),
    );
    let raised = safe.value().checked_add(value::Value::from_i128(1));
    let raised = bound::Safe::new(raised.unwrap(), cert.binding());
    let past = i64::try_from(safe.value().ceil().unwrap()).unwrap();
    let doubled = rows
        .iter()
        .map(|&(row, y)| (row, bound::Multiplier::new(y.numerator(), y.exponent() - 1)))
        .collect();

    for forged in [
        cert::Cutoff::new(rows.clone(), (objective, cutoff), raised),
        cert::Cutoff::new(rows.clone(), (objective, past), safe),
        cert::Cutoff::new(rows, (objective::Id::new(1), cutoff), safe),
        cert::Cutoff::new(Vec::new(), (objective, cutoff), safe),
        cert::Cutoff::new(doubled, (objective, cutoff), safe),
    ] {
        assert!(!engine.verify_cutoff(&forged).unwrap(), "{forged:?}");
    }
    assert!(engine.verify_cutoff(&cert).unwrap());
}

fn column() -> impl Strategy<Value = (Column, i64)> {
    let role = |open| column::SideRole::from_steering(open);
    (-6_i64..=6, 0_i64..=6, 0_i64..=6, 0_u8..60).prop_map(move |(lower, below, above, open)| {
        let (no_lower, no_upper) = (open == 0 || open == 2, open == 1 || open == 2);
        let column = Column {
            lower: if no_lower { -OPEN } else { lower },
            upper: if no_upper {
                OPEN
            } else {
                lower + below + above
            },
            open: column::Steering::of(role(no_lower), role(no_upper)),
        };
        (column, lower + below)
    })
}

// LPs of enough rows for a cutoff check to come due, each range and tightened box around the
// witness, so every one is feasible.
fn lp() -> impl Strategy<Value = Lp> {
    let scale = prop_oneof![Just(1_i64), Just(1 << 12), Just(1 << 24)];
    (8_usize..=16, scale).prop_flat_map(|(columns, scale)| {
        let coefficients = |limit: i64| prop::collection::vec(-limit..=limit, columns);
        let side = prop_oneof![Just(bound::Side::Lower), Just(bound::Side::Upper)];
        (
            prop::collection::vec(column(), columns),
            prop::collection::vec((coefficients(5), 0_u8..5, 0_i64..=2, 0_i64..=2), 12..=24),
            coefficients(9),
            prop::collection::vec((0..columns, side, 0_i64..=2), 0..=2),
        )
            .prop_map(move |(columns, rows, costs, tightened)| {
                let (columns, witness): (Vec<Column>, Vec<i64>) = columns.into_iter().unzip();
                let rows = rows
                    .into_iter()
                    .map(|(coefficients, kind, below, above)| {
                        let at = dot(&coefficients, &witness);
                        let range = match kind {
                            0 | 1 => row::Range::AtLeast(at - below),
                            2 => row::Range::AtMost(at + above),
                            3 => row::Range::Equal(at),
                            _ => fixture::between(at - below, at + above + 1),
                        };
                        (coefficients, range)
                    })
                    .collect();
                let mut boxes: Vec<(i64, i64)> = columns
                    .iter()
                    .map(|column| (column.lower, column.upper))
                    .collect();
                // The engine takes only values that do not widen a box.
                let tightened = tightened
                    .into_iter()
                    .map(|(slot, side, slack)| {
                        let at = witness.get(slot).unwrap();
                        let (lower, upper) = boxes.get_mut(slot).unwrap();
                        let value = match side {
                            bound::Side::Lower => {
                                *lower = (*lower).max(at - slack);
                                *lower
                            }
                            bound::Side::Upper => {
                                *upper = (*upper).min(at + slack);
                                *upper
                            }
                        };
                        (slot, side, value)
                    })
                    .collect();
                Lp {
                    columns,
                    rows,
                    costs: costs.into_iter().map(|cost| cost * scale).collect(),
                    tightened,
                    witness,
                }
            })
    })
}

// What `lp` ends on under `cutoff` in chunks of `pivots`: the bound of a cutoff, with its
// certificate.
fn ended(lp: &Lp, cutoff: i64, pivots: u32) -> (Option<bound::Safe>, Option<cert::Cutoff>) {
    let mut engine = lp.session();
    let chunk = solve::Request::new(solve::Budget::new(solve::Pivots::new(pivots)));
    loop {
        let safe = match engine.solve(chunk.with_cutoff(Some(cutoff))).unwrap() {
            solve::Outcome::Cutoff(safe) => Some(safe),
            solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Budget,
                ..
            }) => {
                assert_eq!(engine.cutoff_certificate(), None);
                continue;
            }
            _ => None,
        };
        return (safe, engine.cutoff_certificate());
    }
}

// Solves `lp` under a cutoff `share` of the way below its optimum and checks the certificate;
// whether there was one.
fn check_below(lp: &Lp, share: f64) -> bool {
    let mut engine = lp.session();
    let optimum = match engine.solve(request(None)).unwrap() {
        solve::Outcome::Optimal(view) => view.objective().unwrap(),
        // An open column can leave the LP without an optimum.
        _ => {
            assert_eq!(engine.cutoff_certificate(), None);
            return false;
        }
    };
    assert_eq!(engine.cutoff_certificate(), None);

    let cutoff = lp.cutoff(optimum, share);
    let mut engine = lp.session();
    let checked = match engine.solve(request(Some(cutoff))).unwrap() {
        solve::Outcome::Cutoff(safe) => lp.check(&engine, safe, cutoff),
        _ => {
            assert_eq!(engine.cutoff_certificate(), None);
            false
        }
    };
    let once = ended(lp, cutoff, 1_000);
    assert_eq!(once.1, engine.cutoff_certificate());
    assert_eq!(once, ended(lp, cutoff, 1_000));
    checked
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(256))]

    #[test]
    fn every_cutoff_certificate_proves_its_bound_exactly(lp in lp(), share in 0.0_f64..1.0) {
        check_below(&lp, share);
    }
}

// The property above says nothing if its LPs are never cut off, so a fixed sample counts them.
#[test]
fn sampled_lps_are_cut_off_with_certificates() {
    use proptest::strategy::ValueTree as _;

    let mut runner = proptest::test_runner::TestRunner::deterministic();
    let certified = (0..200)
        .filter(|_| check_below(&lp().new_tree(&mut runner).unwrap().current(), 0.5))
        .count();
    assert!(certified >= 50, "{certified} of 200");
}

// A solve cut into chunks ends on the certificate of the uncut one.
#[test]
fn a_chunked_solve_ends_on_the_same_certificate() {
    let (lp, engine, cutoff) = stopped_below();
    let once = (
        engine.cutoff_certificate().map(|cert| cert.safe_bound()),
        engine.cutoff_certificate(),
    );
    assert!(once.0.is_some());
    for pivots in [1, 3, 7, 1_000] {
        assert_eq!(ended(&lp, cutoff, pivots), once, "{pivots}");
    }
}
