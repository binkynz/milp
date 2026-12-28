//! Integration and property tests for hyper-sparse triangular solves and exact LP presolve.
#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers outside `#[test]` functions fail loudly"
)]

use milp_core::index::Key;

fn key<K: Key>(index: usize) -> K {
    K::try_from_usize(index).expect("small index")
}

/// Sparse triangular solves checked against the dense ones.
mod hypersparse {
    use std::collections::BTreeMap;

    use milp_core::index::IndexVec;
    use milp_core::sparse::Scattered;
    use milp_simplex::Error;
    use milp_simplex::factor::Factorization;
    use milp_simplex::policy::SimplexPolicy;
    use milp_simplex::slot::{Position, Row};
    use proptest::prelude::*;

    use super::key;

    const ZERO_TOL: f64 = 1e-14;

    /// Asserts both sparse solves match the dense ones on `support`, with clean and stale scratch.
    ///
    /// Returns the output supports `(ftran, btran)`.
    fn assert_sparse_matches_dense(
        factor: &Factorization,
        support: &[(usize, f64)],
    ) -> (usize, usize) {
        let clean = assert_sparse_with_scratch(factor, support, 0.0);
        for stale in [7.5, f64::NAN] {
            assert_eq!(clean, assert_sparse_with_scratch(factor, support, stale));
        }
        clean
    }

    fn assert_sparse_with_scratch(
        factor: &Factorization,
        support: &[(usize, f64)],
        scratch: f64,
    ) -> (usize, usize) {
        let dim = factor.dim();
        let dim_u32 = u32::try_from(dim).expect("dim");
        let mut work: IndexVec<Position, f64> = IndexVec::new();
        work.fill(dim, scratch);

        let mut rhs: IndexVec<Row, f64> = IndexVec::new();
        rhs.fill(dim, 0.0);
        let mut sparse_rhs: Scattered<Row> = Scattered::new(dim_u32);
        let mut dual_rhs: IndexVec<Position, f64> = IndexVec::new();
        dual_rhs.fill(dim, 0.0);
        let mut sparse_dual: Scattered<Position> = Scattered::new(dim_u32);
        for &(idx, val) in support {
            *rhs.get_mut(key(idx)).expect("row") = val;
            sparse_rhs.set(key(idx), val).expect("row");
            *dual_rhs.get_mut(key(idx)).expect("pos") = val;
            sparse_dual.set(key(idx), val).expect("pos");
        }

        let mut x: Scattered<Position> = Scattered::new(dim_u32);
        x.set(Position::new(0), 3.0).expect("stale entry");
        factor
            .ftran_sparse(&sparse_rhs, &mut x, &mut work, ZERO_TOL)
            .expect("ftran_sparse");
        for (pos, &expected) in factor.ftran(&rhs).expect("ftran").iter() {
            let got = x.get(pos).expect("in range");
            assert!(
                (got - expected).abs() <= 1e-9 * milp_core::util::f64_max(expected.abs(), 1.0),
                "ftran {pos:?}: {got} vs {expected}"
            );
        }
        assert!(scratch != 0.0 || work.iter().all(|(_, &v)| v == 0.0));

        work.fill(dim, scratch);
        let mut y: Scattered<Row> = Scattered::new(dim_u32);
        y.set(Row::new(0), 3.0).expect("stale entry");
        factor
            .btran_sparse(&sparse_dual, &mut y, &mut work, ZERO_TOL)
            .expect("btran_sparse");
        for (row, &expected) in factor.btran(&dual_rhs).expect("btran").iter() {
            let got = y.get(row).expect("in range");
            assert!(
                (got - expected).abs() <= 1e-9 * milp_core::util::f64_max(expected.abs(), 1.0),
                "btran {row:?}: {got} vs {expected}"
            );
        }
        assert!(scratch != 0.0 || work.iter().all(|(_, &v)| v == 0.0));
        (x.touched_count(), y.touched_count())
    }

    /// Diagonally dominant matrix with its columns rotated by `rotate` so permutations matter.
    fn dominant_factor(dim: usize, off: &[(usize, usize, i8)], rotate: usize) -> Factorization {
        let mut entries: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        for &(r, c, v) in off {
            let (r, c) = (r % dim, c % dim);
            if r != c && v != 0 {
                let _ = entries.insert((r, c), f64::from(v));
            }
        }
        let mut diag = vec![2.0_f64; dim];
        for (&(r, _), v) in &entries {
            *diag.get_mut(r).expect("row") += v.abs();
        }
        for (idx, d) in diag.into_iter().enumerate() {
            let _ = entries.insert((idx, idx), d);
        }
        let triplets: Vec<(Row, Position, f64)> = entries
            .into_iter()
            .map(|((r, c), v)| (key(r), key((c + rotate) % dim), v))
            .collect();
        Factorization::from_triplets(dim, &triplets, &SimplexPolicy::default()).expect("lu")
    }

    /// Replaces the column at `leaving` with a sparse dominant one, returning whether it applied.
    fn replace_column(
        factor: &mut Factorization,
        leaving: usize,
        rotate: usize,
        spike: &[(usize, i8)],
    ) -> bool {
        let dim = factor.dim();
        let policy = SimplexPolicy::default();
        let mut dense: IndexVec<Row, f64> = IndexVec::new();
        dense.fill(dim, 0.0);
        for &(r, v) in spike {
            *dense.get_mut(key(r % dim)).expect("row") = f64::from(v);
        }
        *dense.get_mut(key(leaving)).expect("row") = 40.0;
        factor
            .update(
                key((leaving + rotate) % dim),
                &dense,
                policy.pivot_tol().get(),
                policy.zero_tol().get(),
            )
            .is_ok()
    }

    #[test]
    fn sparse_solves_touch_only_the_reach() {
        // Bidiagonal chains of length 4: a unit vector reaches at most its own chain.
        let dim = 200;
        let off: Vec<(usize, usize, i8)> = (0..dim)
            .filter(|idx| idx % 4 != 3)
            .map(|idx| (idx + 1, idx, 1))
            .collect();
        let factor = dominant_factor(dim, &off, 17);
        for idx in [0, 1, 50, 99, 199] {
            let (x_nnz, y_nnz) = assert_sparse_matches_dense(&factor, &[(idx, 2.5)]);
            assert!((1..=4).contains(&x_nnz), "{x_nnz}");
            assert!((1..=4).contains(&y_nnz), "{y_nnz}");
        }
    }

    #[test]
    fn sparse_solves_handle_empty_dense_and_long_chain_inputs() {
        let factor = dominant_factor(60, &[], 7);
        assert_eq!(assert_sparse_matches_dense(&factor, &[]), (0, 0));
        let all: Vec<(usize, f64)> = (0..60).map(|idx| (idx, 1.5)).collect();
        assert_eq!(assert_sparse_matches_dense(&factor, &all), (60, 60));

        // The short chain fits under the density limit; the long one crosses it mid-search.
        for (dim, len) in [(600, 50), (300, 299)] {
            let off: Vec<(usize, usize, i8)> = (0..len).map(|idx| (idx + 1, idx, 1)).collect();
            let chain = dominant_factor(dim, &off, 0);
            for idx in [0, len / 2, len] {
                let _ = assert_sparse_matches_dense(&chain, &[(idx, 1.0)]);
            }
        }
    }

    #[test]
    fn sparse_solves_follow_row_etas() {
        let dim = 120;
        let off: Vec<(usize, usize, i8)> = (0..dim - 1)
            .filter(|idx| idx % 3 != 2)
            .flat_map(|idx| [(idx, idx + 1, 1), (idx + 1, idx, -1)])
            .collect();
        let mut factor = dominant_factor(dim, &off, 5);
        for leaving in [3, 40, 41, 77, 3] {
            assert!(replace_column(
                &mut factor,
                leaving,
                5,
                &[(leaving + 1, 2), (leaving + 9, -3)]
            ));
            for idx in 0..dim {
                let _ = assert_sparse_matches_dense(&factor, &[(idx, 1.0)]);
            }
        }
        assert_eq!(factor.eta_count(), 5);
        assert!(factor.etas().iter().any(|eta| !eta.is_empty()));
    }

    #[test]
    fn sparse_solves_reject_bad_input_and_leave_buffers_clean() {
        let factor = dominant_factor(40, &[(1, 0, 1)], 0);
        let mut work: IndexVec<Position, f64> = IndexVec::new();
        work.fill(40, 0.0);
        let mut out: Scattered<Position> = Scattered::new(40);
        let mut rhs: Scattered<Row> = Scattered::new(40);
        rhs.set(Row::new(3), f64::INFINITY).expect("set");
        let err = factor
            .ftran_sparse(&rhs, &mut out, &mut work, ZERO_TOL)
            .expect_err("non-finite input");
        assert!(matches!(
            err,
            Error::NumericalFailure {
                stage: "ftran_input"
            }
        ));

        // Overflow inside the solve is caught on output.
        rhs.clear();
        rhs.set(Row::new(0), f64::MAX).expect("set");
        rhs.set(Row::new(1), -f64::MAX).expect("set");
        let err = factor
            .ftran_sparse(&rhs, &mut out, &mut work, ZERO_TOL)
            .expect_err("non-finite output");
        assert!(matches!(
            err,
            Error::NumericalFailure {
                stage: "ftran_output"
            }
        ));
        assert_eq!(out.touched_count(), 0);
        assert!(work.iter().all(|(_, &v)| v == 0.0));
        let mut wrong: Scattered<Position> = Scattered::new(39);
        let err = factor
            .ftran_sparse(&rhs, &mut wrong, &mut work, ZERO_TOL)
            .expect_err("length mismatch");
        assert_eq!(err, Error::DimensionMismatch);
        assert!(work.iter().all(|(_, &v)| v == 0.0));
    }

    #[test]
    fn btran_sparse_errors_leave_buffers_clean() {
        // Column 0 meets rows 1 to 9, so those rows overflow row 0 of the transposed solve.
        // The ten seeds exceed the density limit at dimension 40 but not at 200.
        let off: Vec<(usize, usize, i8)> = (1..10).map(|row| (row, 0, 1)).collect();
        for dim in [40_u32, 200] {
            let len = usize::try_from(dim).expect("dim");
            let factor = dominant_factor(len, &off, 0);
            let mut infinite: Scattered<Position> = Scattered::new(dim);
            infinite.set(Position::new(3), f64::INFINITY).expect("set");
            let mut overflowing: Scattered<Position> = Scattered::new(dim);
            for idx in 0..10 {
                let val = if idx == 0 { f64::MAX } else { -f64::MAX };
                overflowing.set(Position::new(idx), val).expect("set");
            }
            for (rhs, expected) in [(infinite, "btran_input"), (overflowing, "btran_output")] {
                let mut work: IndexVec<Position, f64> = IndexVec::new();
                work.fill(len, f64::NAN);
                let mut out: Scattered<Row> = Scattered::new(dim);
                out.set(Row::new(5), 3.0).expect("stale entry");
                let err = factor
                    .btran_sparse(&rhs, &mut out, &mut work, ZERO_TOL)
                    .expect_err("non-finite solve");
                assert_eq!(err, Error::NumericalFailure { stage: expected });
                assert_eq!(out.touched_count(), 0);
                assert!(work.iter().all(|(_, &v)| v == 0.0));
            }
        }
    }

    #[test]
    fn btran_sparse_resumes_densely_when_the_reach_fills_mid_pass() {
        // A tridiagonal matrix has no singleton to peel, so `L` keeps a chain. Seeds near its
        // end reach little of `U^T` and then fill `L^T` in one step at a time.
        let dim = 200;
        let off: Vec<(usize, usize, i8)> = (1..dim)
            .flat_map(|idx| [(idx - 1, idx, 3), (idx, idx - 1, -3)])
            .collect();
        for rotate in [0, 31] {
            let factor = dominant_factor(dim, &off, rotate);
            for idx in 0..dim {
                let _ = assert_sparse_matches_dense(&factor, &[(idx, 1.0)]);
            }
        }
    }

    #[test]
    fn sparse_solves_resume_densely_when_etas_fill_the_reach() {
        // Row `hub` of `U` meets 30 columns. Replacing its column turns that row into an eta
        // whose transpose spreads one entry over all of them, past the density limit of 20.
        let dim = 200;
        let off: Vec<(usize, usize, i8)> = (0..30).map(|idx| (100, 3 * idx, 1)).collect();
        for rotate in [0, 9] {
            let mut factor = dominant_factor(dim, &off, rotate);
            for leaving in [100, 0, 3, 100] {
                assert!(replace_column(
                    &mut factor,
                    leaving,
                    rotate,
                    &[(6, 2), (101, -3)]
                ));
                for idx in 0..dim {
                    let _ = assert_sparse_matches_dense(&factor, &[(idx, 1.0)]);
                }
            }
        }
    }

    proptest! {
        #[test]
        fn sparse_solves_match_dense_solves(
            dim in 1_usize..90,
            off in prop::collection::vec((0_usize..90, 0_usize..90, -3_i8..=3), 0..140),
            rotate in 0_usize..90,
            updates in prop::collection::vec(
                (0_usize..90, prop::collection::vec((0_usize..90, -3_i8..=3), 0..5)),
                0..6,
            ),
            support in prop::collection::btree_map(0_usize..90, -9_i8..=9, 0..6),
        ) {
            let mut factor = dominant_factor(dim, &off, rotate);
            let rhs: BTreeMap<usize, f64> =
                support.iter().map(|(&idx, &v)| (idx % dim, f64::from(v))).collect();
            let rhs: Vec<(usize, f64)> = rhs.into_iter().collect();
            let _ = assert_sparse_matches_dense(&factor, &rhs);
            for (leaving, spike) in &updates {
                if !replace_column(&mut factor, leaving % dim, rotate, spike) {
                    break;
                }
                let _ = assert_sparse_matches_dense(&factor, &rhs);
            }
        }
    }
}

/// Small exact simplex solver producing certified reference answers.
mod reference {
    use milp_core::domain::Endpoint;
    use milp_core::index::IndexVec;
    use milp_exact::value::Value;
    use milp_simplex::cert::{FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate};
    use milp_simplex::model::Model;
    use milp_simplex::slot::{Row, Var};

    #[expect(
        clippy::redundant_pub_crate,
        reason = "helper is called by sibling test module"
    )]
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
    #[expect(
        clippy::redundant_pub_crate,
        reason = "enum is matched by sibling test module"
    )]
    pub(super) enum Solved {
        Optimal(OptimalityCertificate),
        Infeasible(FarkasCertificate),
        Unbounded(IndexVec<Var, Value>, UnboundedRayCertificate),
    }

    /// Equality-form constraint `coeffs * z = rhs` before artificials, tagged with its source row.
    struct Line {
        coeffs: Vec<Value>,
        slack: i64,
        rhs: Value,
        source: Option<Row>,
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

    /// Affine map `x[var] = shift + sum(sign * z[col])` onto nonnegative variables.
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
                let (vars, row_coeffs) = model.row(row).expect("row");
                let mut coeffs = vec![Value::ZERO; width];
                let mut base = Value::ZERO;
                for (var, &a) in vars.iter().zip(row_coeffs) {
                    base = add(base, mul(int(a), *shift.get(var.index()).expect("var")));
                    for &(col, sign) in parts.get(var.index()).expect("var") {
                        *coeffs.get_mut(col).expect("col") = int(a * sign);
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

        fn map(&self, z: &[Value], with_shift: bool) -> IndexVec<Var, Value> {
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
    #[expect(
        clippy::redundant_pub_crate,
        reason = "helper is called by sibling test module"
    )]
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
            let mut dual: IndexVec<Row, Value> = IndexVec::new();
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
            let y: Vec<(Row, Value)> = duals(&tableau, Value::ONE)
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
        for (var, parts) in model.bounds().keys().zip(&standard.parts) {
            for &(col, sign) in parts {
                *cost.get_mut(col).expect("col") =
                    int(sign * model.min_obj_coeff(var).expect("cost"));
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
        let direction: Vec<(Var, Value)> = standard
            .map(&ray, false)
            .iter()
            .map(|(v, &d)| (v, d))
            .collect();
        let cert = UnboundedRayCertificate::verify(model, &primal, &direction).expect("ray");
        Solved::Unbounded(primal, cert)
    }
}

/// Presolve reductions and recovery checked against the reference solver.
mod reductions {
    use milp_core::clock::{
        BudgetCap, CancelToken, CounterFamily, DetClock, FamilyWeights, Ops, StopCap, Work,
    };
    use milp_core::coord::WorkerId;
    use milp_core::domain::{Endpoint, Interval, ObjSense};
    use milp_exact::value::Value;
    use milp_simplex::Error;
    use milp_simplex::cert::OptimalityCertificate;
    use milp_simplex::counter::{RunControl, StopKind};
    use milp_simplex::model::Model;
    use milp_simplex::presolve::{self, Outcome};
    use milp_simplex::slot::{Row, Var};
    use proptest::prelude::*;

    use super::key;
    use super::reference::{Solved, int, solve_exact};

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
            let _ = builder.add_var(interval(bounds), cost).expect("var");
        }
        for &(bounds, entries) in rows {
            let entries: Vec<(Var, i64)> = entries.iter().map(|&(v, a)| (key(v), a)).collect();
            let _ = builder
                .add_row_with_entries(interval(bounds), &entries)
                .expect("row");
        }
        builder.build().expect("model")
    }

    fn run(model: &Model) -> Outcome {
        let mut clock = DetClock::new(WorkerId::new(0), FamilyWeights::default());
        let mut control = RunControl::new(&mut clock);
        let outcome = presolve::run(model, &mut control).expect("presolve");
        assert!(control.elapsed() > Work::new(0), "presolve charges work");
        outcome
    }

    /// Presolves, solves any reduced model exactly, recovers, and checks against the reference.
    fn check(model: &Model) -> Outcome {
        let outcome = run(model);
        let recovered = match &outcome {
            Outcome::Reduced(reduced) => {
                assert!(reduced.model().var_count() >= 1);
                let postsolve = reduced.postsolve();
                match solve_exact(reduced.model()) {
                    Solved::Optimal(cert) => {
                        let lifted = postsolve.recover_optimal(model, &cert).expect("optimal");
                        assert_eq!(lifted.objective(), cert.objective());
                        Outcome::Optimal(lifted)
                    }
                    Solved::Infeasible(cert) => Outcome::Infeasible(
                        postsolve
                            .recover_infeasible(model, &cert)
                            .expect("infeasible"),
                    ),
                    Solved::Unbounded(base, ray) => Outcome::Unbounded(
                        postsolve
                            .recover_unbounded(model, &base, &ray)
                            .expect("unbounded"),
                    ),
                }
            }
            other @ (Outcome::Optimal(_)
            | Outcome::Infeasible(_)
            | Outcome::Unbounded(_)
            | Outcome::Stopped(_)
            | _) => other.clone(),
        };
        match (recovered, solve_exact(model)) {
            (Outcome::Optimal(cert), Solved::Optimal(reference)) => {
                cert.reverify(model).expect("reverify");
                assert_eq!(cert.objective(), reference.objective());
            }
            (Outcome::Infeasible(cert), Solved::Infeasible(_)) => {
                cert.reverify(model).expect("reverify");
            }
            (Outcome::Unbounded(cert), Solved::Unbounded(base, _)) => {
                cert.reverify(model, &base).expect("reverify");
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
            | Outcome::Stopped(_)
            | _) => panic!("expected optimal, got {other:?}"),
        }
    }

    fn reduced_shape(outcome: &Outcome) -> (usize, usize) {
        match outcome {
            Outcome::Reduced(reduced) => (reduced.model().var_count(), reduced.model().row_count()),
            other @ (Outcome::Optimal(_)
            | Outcome::Infeasible(_)
            | Outcome::Unbounded(_)
            | Outcome::Stopped(_)
            | _) => panic!("expected a reduced model, got {other:?}"),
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
                bounds.get(Row::new(0)),
                Some(&interval((Some(-14), Some(-6))))
            );
            assert_eq!(bounds.get(Row::new(1)), Some(&interval((Some(1), Some(9)))));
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
            let x: Vec<Value> = cert.primal().as_slice().to_vec();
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
        assert!(cert.dual().get(Row::new(0)).expect("row").is_negative());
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
        assert!(cert.dual().get(Row::new(0)).expect("row").is_zero());

        // x0 - x1 <= -1 forces (0, 1) and x0 - x1 >= 1 forces (1, 0), against the costs.
        let upper: [(Bounds, &[(usize, i64)]); 1] = [((None, Some(-1)), &[(0, 1), (1, -1)])];
        let cert = optimal(check(&model(MIN, 0, &[(unit, -4), (unit, 3)], &upper)));
        assert_eq!(cert.objective(), int(3));
        assert_eq!(cert.dual().get(Row::new(0)), Some(&int(-4)));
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

    fn new_clock() -> DetClock {
        DetClock::new(WorkerId::new(0), FamilyWeights::default())
    }

    #[test]
    fn stop_limits_are_honored() {
        let lp = model(MIN, 0, &[(FREE, 1), (FREE, 1)], &CORE);
        for cap in [0, 1] {
            let cap = Work::new(cap);
            let mut clock = new_clock();
            let mut control = RunControl::new(&mut clock).with_budget(BudgetCap::new(cap));
            let outcome = presolve::run(&lp, &mut control).expect("presolve");
            assert!(matches!(outcome, Outcome::Stopped(StopKind::BudgetLimit)));
            let mut clock = new_clock();
            let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(cap));
            let outcome = presolve::run(&lp, &mut control).expect("presolve");
            assert!(matches!(outcome, Outcome::Stopped(StopKind::WorkLimit)));
        }
        let token = CancelToken::new();
        token.cancel();
        let mut clock = new_clock();
        let mut control = RunControl::new(&mut clock).with_cancel(&token);
        let outcome = presolve::run(&lp, &mut control).expect("presolve");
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
            let outcome = presolve::run(lp, &mut control).expect("presolve");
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
            let _ = presolve::run(&lp, &mut control).expect("presolve");
            control.elapsed()
        };
        // The redundant row still visits and fixes both columns; forcing skips those visits
        // but pays for the same two moves, so it costs one row visit and two moves in all.
        assert!(cost(2) < cost(0));
        let scan = |ops: u64| new_clock().record(CounterFamily::Scan, Ops::new(ops)).get();
        let check = new_clock()
            .record(CounterFamily::CorrectionWide, Ops::new(4))
            .get();
        assert_eq!(cost(2).get(), scan(3) + 2 * scan(2) + check);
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
        let Outcome::Reduced(reduced) = run(&lp) else {
            panic!("expected the untouched model");
        };
        assert_eq!(format!("{:?}", reduced.model()), format!("{lp:?}"));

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
}
