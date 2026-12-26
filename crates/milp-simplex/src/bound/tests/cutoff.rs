//! Dual bound and cutoff certificates against an oracle that rebuilds the LP from its written data
//! in exact fractions and never reads the engine's matrix, boxes or evaluation.

use std::cmp::Ordering;
use std::sync::Arc;

use proptest::prelude::*;

use milp_core::clock;
use milp_exact::integer::Integer as _;
use milp_exact::{integer, value, vast};

use crate::model::{builder, column, fixture, objective, row};
use crate::{bound, cert, policy, session, slot, solve};

mod repair;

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
    fn proved(&self, cert: &cert::DualBound) -> (Fraction, Vec<Fraction>) {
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

        let evaluated = engine.proof().last(engine.binding()).unwrap();
        let total = self.check_bound(engine, cert.dual_bound(), |column| {
            evaluated.reduced(slot::Var::from(column)).unwrap()
        });
        let excess = total.checked_sub(whole(cutoff)).unwrap();
        assert_eq!(sign(excess), Ordering::Greater);
        true
    }

    // Checks that `cert` proves its bound from the written data, with the reduced costs `kept`, and
    // that the witness costs no less; the bound.
    fn check_bound(
        &self,
        engine: &session::Session,
        cert: &cert::DualBound,
        kept: impl Fn(column::Id) -> value::Value,
    ) -> Fraction {
        assert_eq!(cert.objective(), engine.active_objective());
        assert_eq!(engine.verify_bound(cert), Ok(true));
        let (total, reduced) = self.proved(cert);
        assert_eq!(total, super::rational(&cert.safe_bound().value()));
        for (slot, &cost) in reduced.iter().enumerate() {
            let kept = super::rational(&kept(column_id(slot)));
            assert_eq!(cost, kept, "column {slot}");
        }
        let spare = whole(dot(&self.costs, &self.witness))
            .checked_sub(total)
            .unwrap();
        assert_ne!(sign(spare), Ordering::Less);
        total
    }
}

// A cutoff certificate as claimed, whether it holds or not.
fn forged(
    multipliers: Vec<(row::Id, bound::Multiplier)>,
    (objective, cutoff): (objective::Id, i64),
    safe: bound::Safe,
) -> cert::Cutoff {
    cert::Cutoff::new(cert::DualBound::new(multipliers, objective, safe), cutoff)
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
        forged(Vec::new(), (engine.active_objective(), cutoff), safe)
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
            let outcome = engine.solve(request(Some(i64::MAX))).unwrap();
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

    for forgery in [
        forged(rows.clone(), (objective, cutoff), raised),
        forged(rows.clone(), (objective, past), safe),
        forged(rows, (objective::Id::new(1), cutoff), safe),
        forged(Vec::new(), (objective, cutoff), safe),
        forged(doubled, (objective, cutoff), safe),
    ] {
        assert!(!engine.verify_cutoff(&forgery).unwrap(), "{forgery:?}");
    }
    assert!(engine.verify_cutoff(&cert).unwrap());
}

// A verifier that read one entry per row would accept lists whose sum proves something else.
#[test]
fn a_list_that_repeats_or_reorders_rows_proves_nothing() {
    let (lp, engine, cutoff) = stopped_below();
    let cert = engine.cutoff_certificate().unwrap();
    let rows = cert.multipliers().to_vec();
    let (&first, &last) = (rows.first().unwrap(), rows.last().unwrap());
    assert!(first.0 < last.0);

    let repeated: Vec<_> = std::iter::once(first).chain(rows.clone()).collect();
    let reversed: Vec<_> = rows.iter().rev().copied().collect();
    let mut unknown = rows.clone();
    unknown.push((
        row::Id::new(u32::try_from(lp.rows.len()).unwrap()),
        bound::Multiplier::new(1, 0),
    ));
    for listed in [repeated, reversed, unknown] {
        let forgery = forged(listed, (cert.objective(), cutoff), cert.safe_bound());
        assert_eq!(engine.verify_cutoff(&forgery), Ok(false), "{forgery:?}");
    }

    // x0 + x1 ≥ 1 (row 0) against x0 + x1 ≤ 0 (row 2), leaving row 1 (x1 + x2 ≥ 1) unused so we
    // can test inserting a zero multiplier into an otherwise valid Farkas proof.
    let mut torn = path(3, 1);
    torn.rows.push((vec![1, 1, 0], row::Range::AtMost(0)));
    let mut engine = torn.session();
    let farkas = match engine.solve(request(None)).unwrap() {
        solve::Outcome::Infeasible(farkas) => farkas,
        other => panic!("expected no feasible point, got {other:?}"),
    };
    assert_eq!(engine.verify(&farkas), Ok(true));
    let rows = farkas.multipliers();
    let (&first, &last) = (rows.first().unwrap(), rows.last().unwrap());
    assert_eq!((first.0, last.0), (row::Id::new(0), row::Id::new(2)));
    let valid = cert::Farkas::new(vec![first, last], farkas.margin(), farkas.binding());
    assert_eq!(engine.verify(&valid), Ok(true));
    let unknown = (row::Id::new(3), last.1);
    let zero_middle = (row::Id::new(1), bound::Multiplier::new(0, 0));
    for listed in [
        vec![first, first, last],
        vec![last, first],
        vec![first, last, unknown],
        vec![first, zero_middle, last],
    ] {
        let forgery = cert::Farkas::new(listed, farkas.margin(), farkas.binding());
        assert_eq!(engine.verify(&forgery), Ok(false), "{forgery:?}");
    }
}

// x ≤ 3 has no lower side while x is open below: a multiplier resting there proves nothing, even
// beside boxes that prove the bound without it.
#[test]
fn a_list_that_leans_on_a_steering_side_proves_nothing() {
    let mut lp = path(3, 1);
    lp.columns.push(Column {
        lower: -OPEN,
        upper: 5,
        open: column::Steering::of(column::SideRole::Steering, column::SideRole::Owned),
    });
    lp.costs.push(0);
    lp.rows
        .iter_mut()
        .for_each(|(coefficients, _)| coefficients.push(0));
    lp.rows.push((vec![0, 0, 0, 1], row::Range::AtMost(3)));
    let engine = lp.session();
    let claim = |multipliers| {
        let safe = bound::Safe::new(value::Value::from_i128(0), engine.binding());
        forged(multipliers, (engine.active_objective(), -1), safe)
    };
    let open = (row::Id::new(2), bound::Multiplier::new(1, 0));
    let zero = (row::Id::new(0), bound::Multiplier::new(0, 0));

    assert_eq!(engine.verify_cutoff(&claim(Vec::new())), Ok(true));
    assert_eq!(engine.verify_cutoff(&claim(vec![open])), Ok(false));
    assert_eq!(engine.verify_cutoff(&claim(vec![zero])), Ok(false));
}

// Solves `lp` to its optimum, reads its bound with `read` and checks the certificate behind it;
// whether there was one.
fn check_optimum(lp: &Lp, cutoff: Option<i64>, read: Read) -> bool {
    let mut engine = lp.session();
    if cutoff.is_some() {
        let _ = engine.solve(request(None)).unwrap();
    }
    let (safe, corrected, reduced) = match engine.solve(request(cutoff)).unwrap() {
        solve::Outcome::Optimal(view) => {
            let safe = read(&view);
            let corrected = view.safe_correction().unwrap().is_some()
                || view.safe_wide_correction().unwrap().is_some();
            let reduced: Vec<_> = (0..lp.columns.len())
                .map(|slot| view.safe_reduced_cost(column_id(slot)).unwrap())
                .collect();
            (safe, corrected, reduced)
        }
        _ => {
            assert_eq!(engine.bound_certificate(), Ok(None));
            return false;
        }
    };
    assert_eq!(engine.cutoff_certificate(), None);
    let Some(cert) = engine.bound_certificate().unwrap() else {
        assert!(corrected || safe.is_none(), "a direct bound without proof");
        return false;
    };
    assert!(!corrected);
    assert_eq!(Some(cert.safe_bound()), safe);
    let _ = lp.check_bound(&engine, &cert, |column| {
        let slot = usize::try_from(column.get()).unwrap();
        reduced.get(slot).unwrap().unwrap().value()
    });
    true
}

type Read = fn(&solve::solution::View<'_>) -> Option<bound::Safe>;

const READS: [Read; 2] = [
    |view| view.safe().unwrap(),
    |view| {
        let direct = view.safe_direct().unwrap();
        direct.or_else(|| view.safe().unwrap())
    },
];

// A cutoff is looked at after a pivot, so a solve that starts at its optimum passes one and still
// ends optimal.
#[test]
fn an_optimum_past_its_cutoff_has_the_certificate_the_cutoff_would() {
    for scale in [1, 1 << 10, 1 << 30] {
        let lp = path(6, scale);
        let cutoff = lp.cutoff(lp.optimum(), 0.0);
        for read in READS {
            assert!(check_optimum(&lp, Some(cutoff), read), "{scale}");
        }
        let mut engine = lp.session();
        let _ = engine.solve(request(None)).unwrap();
        let solve::Outcome::Optimal(view) = engine.solve(request(Some(cutoff))).unwrap() else {
            panic!("expected an optimum");
        };
        assert!(view.safe().unwrap().unwrap().exceeds(cutoff));
        let cert = engine.bound_certificate().unwrap().unwrap();
        let past = cert::Cutoff::new(cert, cutoff);
        assert_eq!(engine.verify_cutoff(&past), Ok(true));
    }
}

// Asking runs no evaluation: before a view reads the bound there is nothing to hand out, and the
// next solve finds the counts it would have.
#[test]
fn asking_for_a_certificate_changes_no_count() {
    let run = |ask: bool, read: bool| {
        let mut engine = path(40, 1).session();
        let solve::Outcome::Optimal(view) = engine.solve(request(None)).unwrap() else {
            panic!("expected an optimum");
        };
        if read {
            assert!(view.safe().unwrap().is_some());
        }
        if ask {
            assert_eq!(engine.bound_certificate().unwrap().is_some(), read);
        }
        let stood = engine.counters();
        let _ = engine.tighten(column_id(3), bound::Side::Upper, 0).unwrap();
        let _ = engine.solve(request(None)).unwrap();
        (stood, engine.counters(), engine.diagnostics())
    };
    for read in [false, true] {
        assert_eq!(run(true, read), run(false, read));
    }
}

#[test]
fn only_a_standing_optimum_has_a_bound_certificate() {
    let stood = || {
        let mut engine = path(40, 1).session();
        assert_eq!(engine.bound_certificate(), Ok(None));
        let solve::Outcome::Optimal(view) = engine.solve(request(None)).unwrap() else {
            panic!("expected an optimum");
        };
        let _ = view.safe().unwrap().unwrap();
        engine
    };
    // Each leaves the optimum, and all but the last also what its proof was bound to.
    let changes: [fn(&mut session::Session); 5] = [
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
        |engine| {
            let mark = engine.mark();
            engine.undo(mark).unwrap();
        },
    ];
    for (at, change) in changes.into_iter().enumerate() {
        let mut engine = stood();
        let cert = engine.bound_certificate().unwrap().unwrap();
        change(&mut engine);
        assert_eq!(engine.bound_certificate(), Ok(None), "{at}");
        let verified = match at {
            4 => Ok(true),
            _ => Err(cert::ConfirmationError::Stale),
        };
        assert_eq!(engine.verify_bound(&cert), verified, "{at}");
    }

    // A resumed optimum has its bound to be read again.
    let mut engine = stood();
    let hold = engine.hold();
    engine.resume(&hold).unwrap();
    assert_eq!(engine.bound_certificate(), Ok(None));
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

    #[test]
    fn every_bound_certificate_proves_its_bound_exactly(lp in lp()) {
        for read in READS {
            check_optimum(&lp, None, read);
        }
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

    let mut runner = proptest::test_runner::TestRunner::deterministic();
    let [safe, direct] = READS;
    let certified = (0..200)
        .filter(|_| {
            let lp = lp().new_tree(&mut runner).unwrap().current();
            let proved = check_optimum(&lp, None, safe);
            assert_eq!(proved, check_optimum(&lp, None, direct));
            proved
        })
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
