//! Presolve reduction, recovery, digest-stamp, and basis-recovery tests.

use milp_core::clock::{
    BudgetCap, CancelToken, CounterFamily, DetClock, FamilyWeights, Ops, StopCap, Work,
};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::Key;
use milp_exact::value::Value;
use proptest::prelude::*;

use super::{Outcome, run as run_presolve};
use crate::cert::OptimalityCertificate;
use crate::counter::{RunControl, StopKind};
use crate::engine::state::{Partition, Status};
use crate::error::{CertFailure, Error};
use crate::model::Model;
use crate::slot::{LpCol, LpRow, Position, logical_col, structural_col};

fn key<K: Key>(index: usize) -> K {
    K::try_from_usize(index).expect("small index")
}

/// Small exact simplex solver producing certified reference answers.
mod reference {
    use milp_core::domain::Endpoint;
    use milp_core::index::IndexVec;
    use milp_exact::value::Value;

    use crate::cert::{FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate};
    use crate::model::Model;
    use crate::slot::{LpCol, LpRow};

    pub(super) fn int(value: i64) -> Value {
        Value::from_i64(value)
    }

    fn add(a: Value, b: Value) -> Value {
        a.checked_add(&b).expect("add")
    }

    fn mul(a: Value, b: Value) -> Value {
        a.checked_mul(&b).expect("mul")
    }

    fn neg(a: Value) -> Value {
        a.checked_neg().expect("neg")
    }

    /// Certified answer from the reference solver.
    pub(super) enum Solved {
        Optimal(OptimalityCertificate),
        Infeasible(FarkasCertificate),
        Unbounded(UnboundedRayCertificate),
    }

    /// Equality-form constraint `coeffs * z = rhs` before artificials, tagged with its source row.
    struct Line {
        coeffs: Vec<Value>,
        slack: i64,
        rhs: Value,
        source: Option<LpRow>,
    }

    /// Dense exact tableau using the smallest-index rule, so it always terminates.
    struct Tableau {
        rows: Vec<Vec<Value>>,
        cost: Vec<Value>,
        basis: Vec<usize>,
    }

    impl Tableau {
        fn pivot(&mut self, row: usize, col: usize) {
            let pivot_row: Vec<Value> = {
                let line = self.rows.get_mut(row).expect("row");
                let pivot = *line.get(col).expect("col");
                for cell in line.iter_mut() {
                    *cell = cell.checked_div(&pivot).expect("div");
                }
                line.clone()
            };
            let others = self
                .rows
                .iter_mut()
                .enumerate()
                .filter(|(idx, _)| *idx != row)
                .map(|(_, line)| line);
            for line in others.chain(std::iter::once(&mut self.cost)) {
                let factor = *line.get(col).expect("col");
                if factor.is_zero() {
                    continue;
                }
                for (cell, p) in line.iter_mut().zip(&pivot_row) {
                    *cell = add(*cell, neg(mul(factor, *p)));
                }
            }
            *self.basis.get_mut(row).expect("row") = col;
        }

        /// Minimizes over the first `usable` columns, returning an unbounded column if one exists.
        fn minimize(&mut self, usable: usize) -> Option<usize> {
            loop {
                let col = self.cost.iter().take(usable).position(Value::is_negative)?;
                let mut best: Option<(Value, usize, usize)> = None;
                for (idx, (line, &basic)) in self.rows.iter().zip(&self.basis).enumerate() {
                    let entry = *line.get(col).expect("col");
                    if entry <= Value::ZERO {
                        continue;
                    }
                    let ratio = line.last().expect("rhs").checked_div(&entry).expect("div");
                    if best.is_none_or(|(r, b, _)| (ratio, basic) < (r, b)) {
                        best = Some((ratio, basic, idx));
                    }
                }
                let Some((_, _, row)) = best else {
                    return Some(col);
                };
                self.pivot(row, col);
            }
        }

        fn values(&self, width: usize) -> Vec<Value> {
            let mut z = vec![Value::ZERO; width];
            for (line, &basic) in self.rows.iter().zip(&self.basis) {
                if let Some(slot) = z.get_mut(basic) {
                    *slot = *line.last().expect("rhs");
                }
            }
            z
        }
    }

    /// Affine map `x[col] = shift + sum(sign * z[j])` onto nonnegative variables.
    struct Standard {
        shift: Vec<Value>,
        parts: Vec<Vec<(usize, i64)>>,
        lines: Vec<Line>,
        width: usize,
    }

    impl Standard {
        fn new(model: &Model) -> Standard {
            let mut shift = Vec::new();
            let mut parts: Vec<Vec<(usize, i64)>> = Vec::new();
            let mut boxes = Vec::new();
            let mut width = 0;
            for (_, interval) in model.bounds().iter() {
                match (*interval.lower(), *interval.upper()) {
                    (Endpoint::Finite(lo), hi) => {
                        if let Endpoint::Finite(hi) = hi {
                            boxes.push((width, int(hi - lo)));
                        }
                        shift.push(int(lo));
                        parts.push(vec![(width, 1)]);
                        width += 1;
                    }
                    (Endpoint::Unbounded, Endpoint::Finite(hi)) => {
                        shift.push(int(hi));
                        parts.push(vec![(width, -1)]);
                        width += 1;
                    }
                    (Endpoint::Unbounded, Endpoint::Unbounded) => {
                        shift.push(Value::ZERO);
                        parts.push(vec![(width, 1), (width + 1, -1)]);
                        width += 2;
                    }
                }
            }
            let mut lines = Vec::new();
            for (col, span) in boxes {
                let mut coeffs = vec![Value::ZERO; width];
                *coeffs.get_mut(col).expect("col") = Value::ONE;
                lines.push(Line {
                    coeffs,
                    slack: 1,
                    rhs: span,
                    source: None,
                });
            }
            for (row, interval) in model.row_bounds().iter() {
                let (cols, row_coeffs) = model.row(row).expect("row");
                let mut coeffs = vec![Value::ZERO; width];
                let mut base = Value::ZERO;
                for (col, &a) in cols.iter().zip(row_coeffs) {
                    base = add(base, mul(int(a), *shift.get(col.index()).expect("col")));
                    for &(j, sign) in parts.get(col.index()).expect("col") {
                        *coeffs.get_mut(j).expect("col") = int(a * sign);
                    }
                }
                for (endpoint, slack) in [(*interval.lower(), -1), (*interval.upper(), 1)] {
                    if let Endpoint::Finite(value) = endpoint {
                        lines.push(Line {
                            coeffs: coeffs.clone(),
                            slack,
                            rhs: add(int(value), neg(base)),
                            source: Some(row),
                        });
                    }
                }
            }
            Standard {
                shift,
                parts,
                lines,
                width,
            }
        }

        fn map(&self, z: &[Value], with_shift: bool) -> IndexVec<LpCol, Value> {
            IndexVec::try_from_iter(self.shift.iter().zip(&self.parts).map(|(&shift, parts)| {
                let base = if with_shift { shift } else { Value::ZERO };
                parts.iter().fold(base, |acc, &(col, sign)| {
                    add(acc, mul(int(sign), *z.get(col).expect("col")))
                })
            }))
            .expect("mapped")
        }
    }

    /// Solves `model` exactly and certifies the answer on it.
    pub(super) fn solve_exact(model: &Model) -> Solved {
        let standard = Standard::new(model);
        let count = standard.lines.len();
        let usable = standard.width + count;
        let mut flips = Vec::new();
        let mut rows = Vec::new();
        let mut cost = vec![Value::ZERO; usable + count + 1];
        for (idx, line) in standard.lines.iter().enumerate() {
            let flip = if line.rhs.is_negative() { -1 } else { 1 };
            let mut cells = line.coeffs.clone();
            cells.resize(usable + count, Value::ZERO);
            *cells.get_mut(standard.width + idx).expect("slack") = int(line.slack);
            cells.push(line.rhs);
            for cell in &mut cells {
                *cell = mul(*cell, int(flip));
            }
            for (total, &cell) in cost.iter_mut().zip(&cells) {
                *total = add(*total, neg(cell));
            }
            *cells.get_mut(usable + idx).expect("artificial") = Value::ONE;
            rows.push(cells);
            flips.push(flip);
        }
        let mut tableau = Tableau {
            rows,
            cost,
            basis: (usable..usable + count).collect(),
        };
        let duals = |tableau: &Tableau, artificial_cost: Value| {
            let mut dual: IndexVec<LpRow, Value> = IndexVec::new();
            dual.fill(model.row_count(), Value::ZERO);
            let reduced = tableau.cost.iter().skip(usable);
            for ((line, &flip), &d) in standard.lines.iter().zip(&flips).zip(reduced) {
                if let Some(row) = line.source {
                    let slot = dual.get_mut(row).expect("row");
                    *slot = add(*slot, mul(int(flip), add(artificial_cost, neg(d))));
                }
            }
            dual
        };

        assert!(tableau.minimize(usable).is_none(), "phase one is bounded");
        if !tableau.cost.last().expect("objective").is_zero() {
            let y: Vec<(LpRow, Value)> = duals(&tableau, Value::ONE)
                .iter()
                .map(|(r, &v)| (r, v))
                .collect();
            return Solved::Infeasible(FarkasCertificate::verify(model, &y).expect("farkas"));
        }
        for idx in 0..count {
            if *tableau.basis.get(idx).expect("basis") >= usable {
                let line = tableau.rows.get(idx).expect("row");
                if let Some(col) = line.iter().take(usable).position(|cell| !cell.is_zero()) {
                    tableau.pivot(idx, col);
                }
            }
        }

        let mut cost = vec![Value::ZERO; usable + count + 1];
        for (col, parts) in model.bounds().keys().zip(&standard.parts) {
            for &(j, sign) in parts {
                *cost.get_mut(j).expect("col") =
                    int(sign * model.min_obj_coeff(col).expect("cost"));
            }
        }
        let raw = cost.clone();
        for (line, &basic) in tableau.rows.iter().zip(&tableau.basis) {
            let c = *raw.get(basic).expect("basic");
            for (total, &cell) in cost.iter_mut().zip(line) {
                *total = add(*total, neg(mul(c, cell)));
            }
        }
        tableau.cost = cost;
        let ray_col = tableau.minimize(usable);
        let primal = standard.map(&tableau.values(usable), true);
        let Some(col) = ray_col else {
            let dual = duals(&tableau, Value::ZERO);
            return Solved::Optimal(
                OptimalityCertificate::verify(model, primal, dual).expect("optimal"),
            );
        };
        let mut ray = vec![Value::ZERO; usable];
        *ray.get_mut(col).expect("col") = Value::ONE;
        for (line, &basic) in tableau.rows.iter().zip(&tableau.basis) {
            if let Some(slot) = ray.get_mut(basic) {
                *slot = neg(*line.get(col).expect("col"));
            }
        }
        let direction: Vec<(LpCol, Value)> = standard
            .map(&ray, false)
            .iter()
            .map(|(v, &d)| (v, d))
            .collect();
        let cert = UnboundedRayCertificate::verify(model, &primal, &direction).expect("ray");
        Solved::Unbounded(cert)
    }
}

use self::reference::{Solved, int, solve_exact};

/// `None` is an unbounded endpoint.
type Bounds = (Option<i64>, Option<i64>);

fn interval((lo, hi): Bounds) -> Interval<i64> {
    let end = |value: Option<i64>| value.map_or(Endpoint::Unbounded, Endpoint::Finite);
    Interval::new(end(lo), end(hi)).expect("ordered bounds")
}

/// Builds a model from `(bounds, cost)` columns and `(bounds, entries)` rows.
fn model(
    sense: ObjSense,
    offset: i64,
    cols: &[(Bounds, i64)],
    rows: &[(Bounds, &[(usize, i64)])],
) -> Model {
    let mut builder = Model::builder().with_sense(sense);
    builder.set_obj_offset(offset).expect("offset");
    for &(bounds, cost) in cols {
        let _ = builder.add_var(interval(bounds), cost).expect("col");
    }
    for &(bounds, entries) in rows {
        let entries: Vec<(LpCol, i64)> = entries.iter().map(|&(v, a)| (key(v), a)).collect();
        let _ = builder
            .add_row_with_entries(interval(bounds), &entries)
            .expect("row");
    }
    builder.build().expect("model")
}

fn new_clock() -> DetClock {
    DetClock::new(WorkerId::new(0), FamilyWeights::default())
}

fn run(lp: &Model) -> Outcome {
    let mut clock = new_clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = run_presolve(lp, &mut control).expect("presolve");
    assert!(control.elapsed() > Work::new(0), "presolve charges work");
    outcome
}

/// Presolves, solves any reduced model exactly, recovers, and checks against the reference.
fn check(lp: &Model) -> Outcome {
    let outcome = run(lp);
    let recovered = match &outcome {
        Outcome::Reduced(reduced) => {
            assert!(reduced.model().var_count() >= 1);
            let postsolve = reduced.postsolve();
            match solve_exact(reduced.model()) {
                Solved::Optimal(cert) => {
                    let lifted = postsolve.recover_optimal(lp, &cert).expect("optimal");
                    assert_eq!(lifted.objective(), cert.objective());
                    Outcome::Optimal(lifted)
                }
                Solved::Infeasible(cert) => Outcome::Infeasible(
                    postsolve.recover_infeasible(lp, &cert).expect("infeasible"),
                ),
                Solved::Unbounded(ray) => {
                    Outcome::Unbounded(postsolve.recover_unbounded(lp, &ray).expect("unbounded"))
                }
            }
        }
        Outcome::Optimal(_)
        | Outcome::Infeasible(_)
        | Outcome::Unbounded(_)
        | Outcome::Stopped(_) => outcome.clone(),
    };
    match (recovered, solve_exact(lp)) {
        (Outcome::Optimal(cert), Solved::Optimal(ref_cert)) => {
            cert.reverify(lp).expect("reverify");
            assert_eq!(cert.objective(), ref_cert.objective());
        }
        (Outcome::Infeasible(cert), Solved::Infeasible(_)) => {
            cert.reverify(lp).expect("reverify");
        }
        (Outcome::Unbounded(cert), Solved::Unbounded(_)) => {
            cert.reverify(lp).expect("reverify");
        }
        (got, _) => panic!("status disagrees with the reference: {got:?}"),
    }
    outcome
}

fn optimal(outcome: Outcome) -> OptimalityCertificate {
    match outcome {
        Outcome::Optimal(cert) => cert,
        other @ (Outcome::Reduced(_)
        | Outcome::Infeasible(_)
        | Outcome::Unbounded(_)
        | Outcome::Stopped(_)) => panic!("expected optimal, got {other:?}"),
    }
}

fn reduced_shape(outcome: &Outcome) -> (usize, usize) {
    match outcome {
        Outcome::Reduced(reduced) => (reduced.model().var_count(), reduced.model().row_count()),
        other @ (Outcome::Optimal(_)
        | Outcome::Infeasible(_)
        | Outcome::Unbounded(_)
        | Outcome::Stopped(_)) => panic!("expected a reduced model, got {other:?}"),
    }
}

const MIN: ObjSense = ObjSense::Minimize;
const MAX: ObjSense = ObjSense::Maximize;
const FREE: Bounds = (None, None);
const NONNEG: Bounds = (Some(0), None);

/// Two rows over two free-ish variables that no reduction applies to.
const CORE: [(Bounds, &[(usize, i64)]); 2] = [
    ((Some(-4), Some(4)), &[(0, 1), (1, 2)]),
    ((Some(-3), Some(5)), &[(0, 3), (1, -1)]),
];

#[test]
fn irreducible_model_passes_through_unchanged() {
    let lp = model(MIN, 3, &[(FREE, 1), (FREE, 1)], &CORE);
    let outcome = check(&lp);
    assert_eq!(reduced_shape(&outcome), (2, 2));
    let Outcome::Reduced(reduced) = outcome else {
        return;
    };
    let (inner, postsolve) = reduced.into_parts();
    assert_eq!(format!("{inner:?}"), format!("{lp:?}"));

    // A certificate from a differently shaped model is refused.
    let other = model(MIN, 0, &[(NONNEG, 1)], &[]);
    let Solved::Optimal(cert) = solve_exact(&other) else {
        panic!("bounded model");
    };
    assert_eq!(
        postsolve.recover_optimal(&lp, &cert),
        Err(Error::DimensionMismatch)
    );
    assert_eq!(
        postsolve.recover_optimal(&other, &cert),
        Err(Error::DimensionMismatch)
    );
}

#[test]
fn postsolve_rejects_same_shape_model_with_mismatched_digest() {
    let lp = model(MIN, 3, &[(FREE, 1), (FREE, 1)], &CORE);
    let Outcome::Reduced(reduced) = run(&lp) else {
        panic!("expected reduced");
    };
    let (_, postsolve) = reduced.into_parts();
    let perturbed = model(MIN, 4, &[(FREE, 1), (FREE, 1)], &CORE);
    let Solved::Optimal(cert) = solve_exact(&lp) else {
        panic!("expected optimal");
    };
    assert_eq!(
        postsolve.recover_optimal(&perturbed, &cert),
        Err(Error::InvalidCertificate {
            reason: CertFailure::ModelDigestMismatch,
        })
    );
}

#[test]
fn recover_basis_preserves_bijection_and_removed_structure() {
    let rows: [(Bounds, &[(usize, i64)]); 3] = [
        ((Some(-4), Some(4)), &[(0, 1), (1, 2), (2, 5)]),
        ((Some(-3), Some(5)), &[(0, 3), (1, -1), (2, -2)]),
        ((Some(-10), Some(10)), &[(0, 0), (1, 0), (2, 1)]),
    ];
    let cols = [(FREE, 1), (FREE, 1), ((Some(2), Some(2)), 7)];
    let lp = model(MIN, 0, &cols, &rows);
    let Outcome::Reduced(reduced) = run(&lp) else {
        panic!("expected reduced");
    };
    assert_eq!(reduced.model().var_count(), 2);
    assert_eq!(reduced.model().row_count(), 2);
    let mut red_part =
        Partition::new_logical(reduced.model().bounds().as_slice().iter().copied(), 2, 2)
            .expect("reduced partition");
    let _ = red_part
        .pivot(
            Position::new(0),
            structural_col(LpCol::new(1)),
            Status::AtUpper,
        )
        .expect("pivot");
    let recovered = reduced
        .postsolve()
        .recover_basis(&lp, &red_part)
        .expect("recover basis");
    recovered.verify().expect("valid bijection");
    assert_eq!(
        recovered.status(structural_col(LpCol::new(2))),
        Some(Status::Fixed)
    );
    assert!(recovered.is_basic(structural_col(LpCol::new(1))));
    assert!(recovered.is_basic(logical_col(3, LpRow::new(2)).expect("logical")));
}

#[test]
fn empty_rows_drop_or_prove_infeasibility() {
    let empty: &[(usize, i64)] = &[];
    let rows = [CORE[0], CORE[1], ((Some(-1), Some(0)), empty)];
    let lp = model(MIN, 0, &[(FREE, 1), (FREE, 1)], &rows);
    assert_eq!(reduced_shape(&check(&lp)), (2, 2));

    for bounds in [(Some(1), None), (None, Some(-1))] {
        let rows = [CORE[0], (bounds, empty)];
        let lp = model(MIN, 0, &[(FREE, 1), (FREE, 1)], &rows);
        assert!(matches!(check(&lp), Outcome::Infeasible(_)));
    }
}

#[test]
fn fixed_variables_shift_rows_and_offset() {
    let rows: [(Bounds, &[(usize, i64)]); 2] = [
        ((Some(-4), Some(4)), &[(0, 1), (1, 2), (2, 5)]),
        ((Some(-3), Some(5)), &[(0, 3), (1, -1), (2, -2)]),
    ];
    for sense in [MIN, MAX] {
        let cols = [(FREE, 1), (FREE, 1), ((Some(2), Some(2)), 7)];
        let lp = model(sense, -5, &cols, &rows);
        let outcome = check(&lp);
        assert_eq!(reduced_shape(&outcome), (2, 2));
        let Outcome::Reduced(reduced) = outcome else {
            return;
        };
        assert_eq!(reduced.model().obj_offset(), 9);
        let bounds = reduced.model().row_bounds();
        assert_eq!(
            bounds.get(LpRow::new(0)),
            Some(&interval((Some(-14), Some(-6))))
        );
        assert_eq!(
            bounds.get(LpRow::new(1)),
            Some(&interval((Some(1), Some(9))))
        );
    }
}

#[test]
fn overflowing_substitution_keeps_the_fixed_column() {
    let big = i64::MAX;
    let rows: [(Bounds, &[(usize, i64)]); 2] = [
        ((Some(-4), Some(4)), &[(0, 1), (1, 2), (2, 3)]),
        ((Some(-3), Some(5)), &[(0, 3), (1, -1)]),
    ];
    let lp = model(
        MIN,
        0,
        &[(FREE, 1), (FREE, 1), ((Some(big), Some(big)), 0)],
        &rows,
    );
    assert_eq!(reduced_shape(&check(&lp)), (3, 2));
    // The objective offset alone can also refuse the substitution.
    let lp = model(
        MIN,
        big,
        &[(FREE, 1), (FREE, 1), ((Some(1), Some(1)), 1)],
        &CORE,
    );
    assert_eq!(reduced_shape(&check(&lp)), (3, 2));
    // With no rows left the answer is certified directly, whatever the offset.
    let lp = model(MIN, big, &[((Some(1), Some(1)), big)], &[]);
    let _ = optimal(check(&lp));
}

#[test]
fn empty_columns_fix_to_their_best_bound() {
    for (sense, low, high) in [(MIN, -2, 6), (MAX, 6, -2)] {
        let cols = [
            ((Some(-2), Some(6)), 3),
            ((Some(-2), Some(6)), -3),
            ((Some(4), None), 0),
        ];
        let cert = optimal(check(&model(sense, 11, &cols, &[])));
        let x: Vec<milp_exact::value::Value> = cert
            .primal()
            .as_slice()
            .iter()
            .map(|v| v.as_value().expect("small"))
            .collect();
        assert_eq!(x, [int(low), int(high), int(4)]);
        assert_eq!(cert.objective(), int(11 + 3 * low - 3 * high));
    }
}

#[test]
fn unbounded_empty_column_needs_a_feasible_rest() {
    // Everything else resolves, so the ray is certified directly.
    let singleton: [(Bounds, &[(usize, i64)]); 1] = [((Some(4), Some(8)), &[(0, 2)])];
    for (sense, cost) in [(MIN, -1), (MAX, 1)] {
        let lp = model(sense, 1, &[(FREE, 0), (NONNEG, cost)], &singleton);
        assert!(matches!(check(&lp), Outcome::Unbounded(_)));
    }
    // Rows remain, so the column stays until their feasibility is known.
    let lp = model(MIN, 0, &[(FREE, 1), (FREE, 1), (NONNEG, -1)], &CORE);
    assert_eq!(reduced_shape(&check(&lp)), (3, 2));
    // An infeasible row beats the improving column.
    let bad: [(Bounds, &[(usize, i64)]); 1] = [((Some(9), None), &[(0, 1)])];
    let lp = model(MIN, 0, &[((Some(0), Some(1)), 1), (NONNEG, -1)], &bad);
    assert!(matches!(check(&lp), Outcome::Infeasible(_)));
}

#[test]
fn singleton_rows_become_exact_bounds() {
    // 6 <= -3x <= 12 pins x to [-4, -2]; each sense puts the row dual on a different side.
    let rows: [(Bounds, &[(usize, i64)]); 1] = [((Some(6), Some(12)), &[(0, -3)])];
    let cert = optimal(check(&model(MIN, 0, &[(FREE, 5)], &rows)));
    assert_eq!(cert.objective(), int(-20));
    assert!(cert.dual().get(LpRow::new(0)).expect("row").is_negative());
    let cert = optimal(check(&model(MAX, 0, &[(FREE, 5)], &rows)));
    assert_eq!(cert.objective(), int(-10));
}

#[test]
fn fractional_singleton_rows_are_never_rounded() {
    // 2x >= 3 has optimum x = 3/2, which no integer bound represents.
    let rows: [(Bounds, &[(usize, i64)]); 1] = [((Some(3), None), &[(0, 2)])];
    let lp = model(MIN, 0, &[(NONNEG, 1)], &rows);
    let outcome = check(&lp);
    assert_eq!(reduced_shape(&outcome), (1, 1));
    let Solved::Optimal(cert) = solve_exact(&lp) else {
        panic!("bounded model");
    };
    assert_eq!(cert.objective(), int(3).checked_div(&int(2)).expect("half"));
    // 1 <= 3x <= 2 over an integer box is feasible even though no integer satisfies it.
    let rows: [(Bounds, &[(usize, i64)]); 1] = [((Some(1), Some(2)), &[(0, 3)])];
    let lp = model(MIN, 0, &[((Some(0), Some(1)), 1)], &rows);
    assert_eq!(reduced_shape(&check(&lp)), (1, 1));
}

#[test]
fn redundant_and_forcing_rows_are_removed() {
    let unit: Bounds = (Some(0), Some(1));
    let redundant: [(Bounds, &[(usize, i64)]); 1] = [((Some(-1), Some(2)), &[(0, 1), (1, 1)])];
    let cert = optimal(check(&model(MIN, 0, &[(unit, -1), (unit, -2)], &redundant)));
    assert_eq!(cert.objective(), int(-3));
    assert!(cert.dual().get(LpRow::new(0)).expect("row").is_zero());

    // x0 - x1 <= -1 forces (0, 1) and x0 - x1 >= 1 forces (1, 0), against the costs.
    let upper: [(Bounds, &[(usize, i64)]); 1] = [((None, Some(-1)), &[(0, 1), (1, -1)])];
    let cert = optimal(check(&model(MIN, 0, &[(unit, -4), (unit, 3)], &upper)));
    assert_eq!(cert.objective(), int(3));
    assert_eq!(
        cert.dual().get(LpRow::new(0)),
        Some(&crate::cert::CertValue::Small(int(-4)))
    );
    let lower: [(Bounds, &[(usize, i64)]); 1] = [((Some(1), None), &[(0, 1), (1, -1)])];
    let cert = optimal(check(&model(MAX, 0, &[(unit, -4), (unit, 3)], &lower)));
    assert_eq!(cert.objective(), int(-4));

    let bad: [(Bounds, &[(usize, i64)]); 1] = [((Some(3), None), &[(0, 1), (1, 1)])];
    let lp = model(MIN, 0, &[(unit, -4), (unit, 3)], &bad);
    assert!(matches!(check(&lp), Outcome::Infeasible(_)));
}

#[test]
fn dual_fixing_respects_row_directions() {
    // x2 only relaxes both rows as it falls, and costs money, so it sits at its lower bound.
    let rows: [(Bounds, &[(usize, i64)]); 2] = [
        ((None, Some(4)), &[(0, 1), (1, -2), (2, 3)]),
        ((Some(-3), None), &[(0, 3), (1, 1), (2, -1)]),
    ];
    let cols = [
        ((Some(-9), Some(9)), -1),
        ((Some(-9), Some(9)), 1),
        ((Some(-1), None), 2),
    ];
    let outcome = check(&model(MIN, 0, &cols, &rows));
    assert_eq!(reduced_shape(&outcome), (2, 2));
}

#[test]
fn infeasibility_lifts_through_earlier_reductions() {
    // x0 >= 3 and x1 >= 3 from singleton rows contradict x0 + x1 <= 5.
    let rows: [(Bounds, &[(usize, i64)]); 3] = [
        ((Some(3), None), &[(0, 1)]),
        ((None, Some(-6)), &[(1, -2)]),
        ((None, Some(5)), &[(0, 1), (1, 1)]),
    ];
    let lp = model(MIN, 0, &[(FREE, 1), (FREE, 0)], &rows);
    let Outcome::Infeasible(cert) = check(&lp) else {
        panic!("expected infeasible");
    };
    assert_eq!(cert.multipliers().len(), 3);
}

#[test]
fn stop_limits_are_honored() {
    let lp = model(MIN, 0, &[(FREE, 1), (FREE, 1)], &CORE);
    for cap in [0, 1] {
        let cap = Work::new(cap);
        let mut clock = new_clock();
        let mut control = RunControl::new(&mut clock).with_budget(BudgetCap::new(cap));
        let outcome = run_presolve(&lp, &mut control).expect("presolve");
        assert!(matches!(outcome, Outcome::Stopped(StopKind::BudgetLimit)));
        let mut clock = new_clock();
        let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(cap));
        let outcome = run_presolve(&lp, &mut control).expect("presolve");
        assert!(matches!(outcome, Outcome::Stopped(StopKind::WorkLimit)));
    }
    let token = CancelToken::new();
    token.cancel();
    let mut clock = new_clock();
    let mut control = RunControl::new(&mut clock).with_cancel(&token);
    let outcome = run_presolve(&lp, &mut control).expect("presolve");
    assert!(matches!(outcome, Outcome::Stopped(StopKind::Cancelled)));
}

/// Runs `lp` under every hard stop up to its full cost.
///
/// Each run must either stop having overshot by at most one visit of `visit_ops`, or
/// complete with the unlimited outcome.
fn sweep_stops(lp: &Model, visit_ops: u64) {
    let visit = new_clock()
        .record(CounterFamily::Scan, Ops::new(visit_ops))
        .get();
    let run_with = |cap: u64| {
        let mut clock = new_clock();
        let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(Work::new(cap)));
        let outcome = run_presolve(lp, &mut control).expect("presolve");
        (outcome, control.elapsed().get())
    };
    let (full, total) = run_with(u64::MAX);
    let mut stops = 0;
    for cap in 0..=total {
        let (outcome, spent) = run_with(cap);
        if matches!(outcome, Outcome::Stopped(StopKind::WorkLimit)) {
            stops += 1;
            assert!(
                (cap..=cap + visit).contains(&spent),
                "cap {cap} spent {spent}"
            );
        } else {
            assert_eq!(spent, total);
            assert_eq!(format!("{outcome:?}"), format!("{full:?}"));
        }
    }
    assert!(stops > 0);
}

#[test]
fn every_stop_cap_halts_within_one_scan_or_completes() {
    // Nothing reduces; the widest row or column has two entries, so a scan is three ops.
    let lp = model(MIN, 0, &[(FREE, 1), (FREE, 1), (NONNEG, -1)], &CORE);
    sweep_stops(&lp, 3);

    // The fixed column is substituted, so the output model is built item by item.
    let rows: [(Bounds, &[(usize, i64)]); 2] = [
        ((Some(-4), Some(4)), &[(0, 1), (1, 2), (2, 5)]),
        ((Some(-3), Some(5)), &[(0, 3), (1, -1)]),
    ];
    let cols = [(FREE, 1), (FREE, 1), ((Some(2), Some(2)), 7)];
    sweep_stops(&model(MIN, 0, &cols, &rows), 4);

    // Everything resolves: a two-entry forcing row also requeues two one-entry columns.
    let unit: Bounds = (Some(0), Some(1));
    let forcing: [(Bounds, &[(usize, i64)]); 1] = [((None, Some(-1)), &[(0, 1), (1, -1)])];
    sweep_stops(&model(MIN, 0, &[(unit, -4), (unit, 3)], &forcing), 7);
}

#[test]
fn requeued_columns_are_charged() {
    // Forcing x0 + x1 >= 2 moves two columns; the same row made redundant moves none.
    let unit: Bounds = (Some(0), Some(1));
    let cost = |floor: i64| {
        let rows: [(Bounds, &[(usize, i64)]); 1] = [((Some(floor), None), &[(0, 1), (1, 1)])];
        let fixing = [(unit, 1), (unit, 1)];
        let lp = model(MIN, 0, &fixing, &rows);
        let mut clock = new_clock();
        let mut control = RunControl::new(&mut clock);
        let _ = run_presolve(&lp, &mut control).expect("presolve");
        control.elapsed()
    };
    // The redundant row still visits and fixes both columns; forcing skips those visits
    // but pays for the same two moves, so it costs one row visit and two moves in all.
    assert!(cost(2) < cost(0));
    let scan = |ops: u64| new_clock().record(CounterFamily::Scan, Ops::new(ops)).get();
    let check_work = new_clock()
        .record(CounterFamily::Correction384, Ops::new(4))
        .get();
    assert_eq!(cost(2).get(), scan(3) + 2 * scan(2) + check_work);
}

#[test]
fn full_elimination_resolves_directly() {
    // Substitution, a singleton, forcing, and dual fixing together leave nothing over.
    let unit: Bounds = (Some(0), Some(1));
    let cols = [((Some(3), Some(3)), 2), (FREE, 1), (unit, -1), (unit, 5)];
    let rows: [(Bounds, &[(usize, i64)]); 2] = [
        ((Some(5), None), &[(0, 1), (1, 1)]),
        ((Some(2), None), &[(2, 1), (3, 1)]),
    ];
    let cert = optimal(run(&model(MIN, 7, &cols, &rows)));
    assert_eq!(cert.primal().as_slice(), [int(3), int(2), int(1), int(1)]);
    assert_eq!(cert.objective(), int(7 + 6 + 2 - 1 + 5));
    let _ = check(&model(MIN, 7, &cols, &rows));
    let _ = check(&model(MAX, 7, &cols, &rows));
}

#[test]
fn certificates_outside_the_exact_range_fall_back_to_the_input_model() {
    // Each row pins the next variable to zero, so every variable settles, but each row
    // dual compounds the one after it by a ratio of coprime 63-bit coefficients.
    let count = 14_usize;
    let unit: Bounds = (Some(0), Some(1));
    let cols = vec![(unit, i64::MAX); count];
    let entries: Vec<Vec<(usize, i64)>> = (0..count)
        .map(|idx| {
            let odd = i64::MAX - 2 * i64::try_from(idx).expect("small index");
            let own = (idx, odd);
            let previous = idx.checked_sub(1).map(|prev| (prev, 1 - odd));
            previous.into_iter().chain([own]).collect()
        })
        .collect();
    let rows: Vec<(Bounds, &[(usize, i64)])> = entries
        .iter()
        .map(|row| ((None, Some(0)), row.as_slice()))
        .collect();
    let lp = model(MAX, 0, &cols, &rows);
    #[cfg(not(feature = "bigint"))]
    {
        let Outcome::Reduced(reduced) = run(&lp) else {
            panic!("expected the untouched model");
        };
        assert_eq!(format!("{:?}", reduced.model()), format!("{lp:?}"));
    }
    #[cfg(feature = "bigint")]
    {
        let cert = optimal(run(&lp));
        assert_eq!(cert.objective(), Value::ZERO);
        cert.reverify(&lp).expect("reverify wide certificate");
    }

    // A shorter chain stays in range and is certified.
    let lp = model(
        MAX,
        0,
        &[(unit, i64::MAX); 2],
        rows.get(..2).expect("two rows"),
    );
    assert_eq!(optimal(run(&lp)).objective(), Value::ZERO);
}

fn bounds_strategy(reach: i64) -> impl Strategy<Value = Bounds> {
    (-reach..=reach, 0..=reach, 0_u8..8).prop_map(|(lo, span, kind)| match kind {
        0 => FREE,
        1 | 2 => (Some(lo), None),
        3 | 4 => (None, Some(lo)),
        5 => (Some(lo), Some(lo)),
        _ => (Some(lo), Some(lo + span)),
    })
}

proptest! {
    #[test]
    fn presolve_preserves_status_and_objective(
        maximize in any::<bool>(),
        offset in -20_i64..=20,
        cols in prop::collection::vec((bounds_strategy(4), -3_i64..=3), 1..6),
        rows in prop::collection::vec(
            (bounds_strategy(9), prop::collection::btree_map(0_usize..6, -3_i64..=3, 0..4)),
            0..6,
        ),
    ) {
        let rows: Vec<(Bounds, Vec<(usize, i64)>)> = rows
            .into_iter()
            .map(|(bounds, entries)| {
                (bounds, entries.into_iter().filter(|&(v, _)| v < cols.len()).collect())
            })
            .collect();
        let views: Vec<(Bounds, &[(usize, i64)])> =
            rows.iter().map(|(bounds, entries)| (*bounds, entries.as_slice())).collect();
        let lp = model(if maximize { MAX } else { MIN }, offset, &cols, &views);
        let outcome = check(&lp);
        prop_assert_eq!(format!("{outcome:?}"), format!("{:?}", run(&lp)));
    }
}

#[test]
fn implied_bound_tightening_on_mixed_exact_and_fractional_singleton_row() {
    // 6 <= 3x <= 11 has exact lower bound x >= 2 and fractional upper bound x <= 11/3.
    let rows: [(Bounds, &[(usize, i64)]); 1] = [((Some(6), Some(11)), &[(0, 3)])];
    for sense in [MIN, MAX] {
        let lp = model(sense, 4, &[(NONNEG, 1)], &rows);
        let outcome = check(&lp);
        let Outcome::Reduced(reduced) = outcome else {
            panic!("expected reduced model keeping fractional upper bound");
        };
        assert_eq!(
            reduced.model().var_bounds(LpCol::new(0)),
            Some(&interval((Some(2), None)))
        );
    }
    // Negative coefficient on ranged row: -11 <= -3x <= -6 tightens x >= 2 exactly.
    let neg_rows: [(Bounds, &[(usize, i64)]); 1] = [((Some(-11), Some(-6)), &[(0, -3)])];
    let lp = model(MIN, 0, &[(NONNEG, 2)], &neg_rows);
    let outcome = check(&lp);
    let Outcome::Reduced(reduced) = outcome else {
        panic!("expected reduced model");
    };
    assert_eq!(
        reduced.model().var_bounds(LpCol::new(0)),
        Some(&interval((Some(2), None)))
    );
}

#[test]
fn implied_bound_tightening_on_bounded_and_ranged_rows_recovers_exact_certificates() {
    // Row 0 tightens x0 <= 10 (and x1 <= 10), keeping both rows active in the core.
    let rows: [(Bounds, &[(usize, i64)]); 2] = [
        ((Some(2), Some(10)), &[(0, 1), (1, 1)]),
        ((Some(-5), Some(12)), &[(0, 2), (1, -1)]),
    ];
    let cols = [((Some(0), Some(100)), -3), ((Some(0), Some(100)), -1)];
    for sense in [MIN, MAX] {
        let lp = model(sense, 5, &cols, &rows);
        let outcome = check(&lp);
        let Outcome::Reduced(reduced) = outcome else {
            panic!("expected reduced");
        };
        assert_eq!(
            reduced.model().var_bounds(LpCol::new(0)),
            Some(&interval((Some(0), Some(10))))
        );
    }

    // Free variable bounded by a ranged row with a negative coefficient.
    let free_rows: [(Bounds, &[(usize, i64)]); 2] = [
        ((Some(2), Some(8)), &[(0, -2), (1, 2)]),
        ((Some(-4), Some(6)), &[(0, 1), (1, 3)]),
    ];
    let free_cols = [(FREE, -1), ((Some(0), Some(4)), 2)];
    let _ = check(&model(MIN, 0, &free_cols, &free_rows));
    let _ = check(&model(MAX, 0, &free_cols, &free_rows));

    // Implied-bound tightening exposing exact infeasibility lifts cleanly through Farkas.
    let infeas_rows: [(Bounds, &[(usize, i64)]); 2] = [
        ((None, Some(6)), &[(0, 1), (1, 1)]),
        ((Some(7), None), &[(0, 1)]),
    ];
    let infeas = model(
        MIN,
        0,
        &[((Some(0), Some(50)), 1), ((Some(0), Some(50)), 1)],
        &infeas_rows,
    );
    assert!(matches!(check(&infeas), Outcome::Infeasible(_)));
}

#[test]
fn dual_bound_fixing_uses_singleton_columns_and_preserves_certificates() {
    // Row 0 is an equality; x1 (singleton, >= 0, cost 1) bounds y0 <= 1,
    // so rc_0 = 5 - y0 - y1 >= 4 > 0 fixes x0 = 0 even though row 0 is an equality.
    let rows: [(Bounds, &[(usize, i64)]); 2] = [
        ((Some(4), Some(4)), &[(0, 1), (1, 1)]),
        ((None, Some(3)), &[(0, 1), (2, 1)]),
    ];
    let cols = [(NONNEG, 5), (NONNEG, 1), ((Some(0), Some(10)), 2)];
    for sense in [MIN, MAX] {
        let lp = model(sense, 2, &cols, &rows);
        let outcome = check(&lp);
        // x0 is dual-bound fixed to 0 via x1's singleton-column bound, collapsing both rows.
        assert!(
            matches!(outcome, Outcome::Optimal(_) | Outcome::Reduced(_)),
            "unexpected outcome: {outcome:?}"
        );
        if let Outcome::Reduced(reduced) = outcome {
            assert!(reduced.model().var_count() < 3);
        }
    }

    // Fractional ratio from singleton column (c1 / a01 = 1/3) fixes x0 = 0 directly.
    // The extra term `-x3` (`x3 >= 0`) keeps `x1` unbounded above during row propagation.
    let frac_rows: [(Bounds, &[(usize, i64)]); 2] = [
        ((Some(6), Some(6)), &[(0, 1), (1, 3), (3, -1)]),
        ((None, Some(4)), &[(0, 2), (2, 1)]),
    ];
    let frac_cols = [
        (NONNEG, 2),
        (NONNEG, 1),
        ((Some(-5), Some(5)), 0),
        (NONNEG, 1),
    ];
    let frac_outcome = check(&model(MIN, 0, &frac_cols, &frac_rows));
    assert_eq!(reduced_shape(&frac_outcome).0, 2);

    // Upper-bound dual fixing via negative coefficient and rc_hi <= 0.
    let upper_rows: [(Bounds, &[(usize, i64)]); 2] = [
        ((Some(2), Some(2)), &[(0, -1), (1, 1)]),
        ((None, Some(5)), &[(0, -1), (2, 1)]),
    ];
    let upper_cols = [
        ((Some(0), Some(4)), -5),
        (NONNEG, 1),
        ((Some(0), Some(10)), 1),
    ];
    assert!(matches!(
        check(&model(MIN, 0, &upper_cols, &upper_rows)),
        Outcome::Optimal(_)
    ));
    let _ = check(&model(MAX, 0, &upper_cols, &upper_rows));

    // Dual-infeasible singleton column must never cause an unsound variable fixing.
    let dual_bad_rows: [(Bounds, &[(usize, i64)]); 1] = [((None, Some(5)), &[(0, 1), (1, 1)])];
    let dual_bad = model(MIN, 0, [(NONNEG, 5), (FREE, 2)].as_slice(), &dual_bad_rows);
    assert!(matches!(check(&dual_bad), Outcome::Unbounded(_)));

    // Infeasible LP with equality row and singleton column lifts Farkas cleanly.
    let inf_rows: [(Bounds, &[(usize, i64)]); 2] = [
        ((Some(4), Some(4)), &[(0, 1), (1, 1)]),
        ((None, Some(-1)), &[(0, 1)]),
    ];
    let inf_lp = model(MIN, 0, &[(NONNEG, 5), (NONNEG, 1)], &inf_rows);
    assert!(matches!(check(&inf_lp), Outcome::Infeasible(_)));
}

#[test]
fn singleton_column_and_implied_free_reduction_preserve_all_outcomes_and_basis() {
    // Free singleton column x0 in equality, inequality, and ranged rows (MIN and MAX).
    let eq_rows: [(Bounds, &[(usize, i64)]); 3] = [
        ((Some(5), Some(5)), &[(0, 1), (1, 1), (2, 2)]),
        ((Some(-4), Some(4)), &[(1, 1), (2, 2)]),
        ((Some(-3), Some(5)), &[(1, 3), (2, -1)]),
    ];
    let eq_cols = [(FREE, 3), (FREE, 1), (FREE, 2)];
    for sense in [MIN, MAX] {
        let lp = model(sense, -2, &eq_cols, &eq_rows);
        let outcome = check(&lp);
        assert_eq!(reduced_shape(&outcome), (2, 2));
        if let Outcome::Reduced(reduced) = outcome {
            let red_part =
                Partition::new_logical(reduced.model().bounds().as_slice().iter().copied(), 2, 2)
                    .expect("reduced partition");
            let recovered = reduced
                .postsolve()
                .recover_basis(&lp, &red_part)
                .expect("recover basis");
            recovered.verify().expect("valid bijection");
            assert!(recovered.is_basic(structural_col(LpCol::new(0))));
        }
    }

    // Implied-free bounded singleton column with negative coefficient on a ranged row.
    let imp_rows: [(Bounds, &[(usize, i64)]); 1] = [((Some(2), Some(8)), &[(0, -1), (1, 1)])];
    let imp_cols = [((Some(-10), Some(10)), 2), ((Some(0), Some(4)), 1)];
    for sense in [MIN, MAX] {
        let outcome = check(&model(sense, 3, &imp_cols, &imp_rows));
        assert!(matches!(outcome, Outcome::Optimal(_)));
    }

    // Chained singleton-column eliminations require pre-seeded dual replay and reverse primal lift.
    let chain_rows: [(Bounds, &[(usize, i64)]); 2] = [
        ((Some(5), Some(5)), &[(0, 1), (1, 1)]),
        ((None, Some(4)), &[(1, 1), (2, 1)]),
    ];
    let chain_cols = [(FREE, 10), (FREE, 3), ((Some(0), Some(3)), 1)];
    assert!(matches!(
        check(&model(MIN, 1, &chain_cols, &chain_rows)),
        Outcome::Optimal(_)
    ));
    let _ = check(&model(MAX, 1, &chain_cols, &chain_rows));

    // Interleaved ImpliedBound + SingletonCol on the same inequality row.
    let inter_rows: [(Bounds, &[(usize, i64)]); 1] = [((None, Some(5)), &[(0, 1), (1, 1)])];
    let inter_cols = [((Some(0), Some(10)), -2), ((Some(0), Some(10)), -5)];
    assert!(matches!(
        check(&model(MIN, 0, &inter_cols, &inter_rows)),
        Outcome::Optimal(_)
    ));
    let _ = check(&model(MAX, 0, &inter_cols, &inter_rows));

    // Implied-equal bound tightening fixes x0 = 5 directly and preserves optimality.
    let eq_fix_rows: [(Bounds, &[(usize, i64)]); 2] = [
        ((Some(5), None), &[(0, 1), (1, 1)]),
        ((None, Some(5)), &[(0, 1), (2, -1)]),
    ];
    let eq_fix_cols = [
        ((Some(0), Some(10)), 1),
        ((Some(-10), Some(0)), 2),
        ((Some(0), Some(10)), 3),
    ];
    assert!(matches!(
        check(&model(MIN, 0, &eq_fix_cols, &eq_fix_rows)),
        Outcome::Optimal(_)
    ));
    assert!(matches!(
        check(&model(MAX, 0, &eq_fix_cols, &eq_fix_rows)),
        Outcome::Optimal(_)
    ));

    // Unbounded ray lifted through ImpliedBound tightening.
    let unb_ib_rows: [(Bounds, &[(usize, i64)]); 1] = [((Some(4), None), &[(0, 1), (1, 2)])];
    let unb_ib_cols = [((Some(0), Some(2)), -1), (NONNEG, -3)];
    assert!(matches!(
        check(&model(MIN, 0, &unb_ib_cols, &unb_ib_rows)),
        Outcome::Unbounded(_)
    ));

    // Unbounded ray lifted cleanly through a free singleton column.
    let unb_rows: [(Bounds, &[(usize, i64)]); 1] = [((None, Some(10)), &[(0, 1), (1, 1)])];
    let unb_cols = [(FREE, 0), (NONNEG, -1)];
    assert!(matches!(
        check(&model(MIN, 0, &unb_cols, &unb_rows)),
        Outcome::Unbounded(_)
    ));
    let unb_max_cols = [(FREE, 0), (NONNEG, 1)];
    assert!(matches!(
        check(&model(MAX, 0, &unb_max_cols, &unb_rows)),
        Outcome::Unbounded(_)
    ));

    // Infeasible LP with an eliminated free singleton column still lifts Farkas cleanly.
    let inf_valid: [(Bounds, &[(usize, i64)]); 2] = [
        ((Some(5), Some(5)), &[(0, 1), (1, 1)]),
        ((Some(4), None), &[(1, 1)]),
    ];
    let inf_cols = [(FREE, 2), ((Some(0), Some(2)), 1)];
    assert!(matches!(
        check(&model(MIN, 0, &inf_cols, &inf_valid)),
        Outcome::Infeasible(_)
    ));
}

#[test]
fn singleton_col_refuses_overflowing_objective_substitution() {
    let big = i64::MAX;
    let rows: [(Bounds, &[(usize, i64)]); 3] = [
        ((Some(2), Some(2)), &[(0, 1), (1, 1), (2, 1)]),
        ((Some(-4), Some(4)), &[(1, 1), (2, 2)]),
        ((Some(-3), Some(5)), &[(1, 3), (2, -1)]),
    ];
    let cols = [(FREE, big), (FREE, 1), (FREE, 1)];
    let lp = model(MIN, 1, &cols, &rows);
    assert_eq!(reduced_shape(&check(&lp)), (3, 3));
}
