//! Repricing a carried iterate and measuring its residuals in the same walk over the matrix.

use milp_core::util;

use crate::basis::{inverse, maintenance, recompute};
use crate::{policy, scale, session, state};

const SITE: session::InvariantError = session::InvariantError {
    at: &"recompute::reprice_carried",
};

impl recompute::Recompute {
    /// [`recompute::Recompute::reprice`] that also measures the carried `x`: the walk over the columns that
    /// yields `d` sums `[A -I] x` before any nonbasic flips. An iterate beyond tolerance, or too
    /// large for one, is left unflipped for the rebuild it needs.
    pub(crate) fn reprice_carried(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        let tolerance = tolerances.acceptance.residual;
        self.pass_over(scaling, state);
        let largest = self.solve_duals(inverse, state)?;

        let rows = scaling.rows() as usize;
        self.rows.clear();
        self.rows.set_lost();
        self.comp.resize(rows, 0.0);
        self.comp.fill(0.0);
        let sums = self.rows.values_mut().get_mut(..rows).ok_or(SITE)?;
        let dual = state.load_duals_summing(&self.duals, scaling, (sums, &mut self.comp))?;

        let (mut primal, mut widest): (f64, f64) = (0.0, 0.0);
        let values = state.primal().values();
        let (structural, logical) = values
            .split_at_checked(scaling.structurals() as usize)
            .ok_or(SITE)?;
        for &value in structural {
            widest = recompute::Recompute::larger(widest, value);
        }
        for ((&sum, &comp), &value) in self.rows.values().iter().zip(&self.comp).zip(logical) {
            let (mut sum, mut comp) = (sum, comp);
            util::neumaier_add(&mut sum, &mut comp, -value);
            widest = recompute::Recompute::larger(widest, value);
            primal = recompute::Recompute::larger(primal, sum + comp);
        }
        self.rows.clear();

        let residual = within(primal, tolerance * (1.0 + widest * scaling.largest()))
            .and(within(dual, tolerance * (1.0 + largest)));
        if residual == maintenance::Residual::Within {
            self.flip_infeasible(state, tolerances)?;
        }
        Ok(residual)
    }
}

// No residual is within a limit that overflowed.
fn within(residual: f64, limit: f64) -> maintenance::Residual {
    if limit.is_finite() {
        maintenance::Residual::of(residual, limit)
    } else {
        maintenance::Residual::Beyond
    }
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use super::*;
    use crate::basis::{inverse, recompute};
    use crate::model::{builder, fixture};
    use crate::sparse::scattered;
    use crate::state::partition;
    use crate::{policy, scale, slot, state};

    fn make_model(
        rows: u32,
        cols: u32,
        triples: &[(u32, u32, i64)],
    ) -> (scale::Scaling, state::State) {
        let mut b = builder::Builder::new();
        let mut vars = Vec::new();
        for _ in 0..cols {
            vars.push(b.column(fixture::bounds(0, 10)).unwrap());
        }
        for r in 0..rows {
            let mut terms = Vec::new();
            for &(row, col, coeff) in triples {
                if row == r {
                    terms.push((*vars.get(col as usize).unwrap(), coeff));
                }
            }
            b.row(fixture::terms(terms), fixture::between(-100, 100))
                .unwrap();
        }
        let obj = vars.iter().map(|&v| (v, 1));
        let (b, _) = b.objective(fixture::terms(obj)).unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let st = state::State::slack(&model, &scaling);
        (scaling, st)
    }

    #[test]
    fn a_limit_that_overflowed_holds_nothing() {
        assert_eq!(within(1.0, 1.0), maintenance::Residual::Within);
        assert_eq!(within(1.0, 0.5), maintenance::Residual::Beyond);
        for (residual, limit) in [(0.0, f64::INFINITY), (0.0, f64::NAN), (f64::NAN, 1.0)] {
            assert_eq!(within(residual, limit), maintenance::Residual::Beyond);
        }
    }

    #[test]
    fn load_by_rows_rejects_dirty_or_lost_vector() {
        let (scaling, mut st) = make_model(2, 2, &[(0, 0, 1), (1, 1, 1)]);
        let mut dirty = scattered::Scattered::new(2);
        dirty.add_sparse(slot::Row::from_slot(0), 1.0).unwrap();
        assert_eq!(dirty.pattern(), scattered::Pattern::Dirty);
        assert!(st.load_duals_by_rows(&dirty, &scaling).is_err());

        let mut lost = scattered::Scattered::new(2);
        lost.add(slot::Row::from_slot(0), 1.0, scattered::Mode::Dense)
            .unwrap();
        lost.add(slot::Row::from_slot(1), 1.0, scattered::Mode::Dense)
            .unwrap();
        lost.tidy_dense();
        assert_eq!(lost.pattern(), scattered::Pattern::Tidy);
        assert_eq!(lost.tracking(), scattered::Index::Lost);
        assert!(st.load_duals_by_rows(&lost, &scaling).is_err());
    }

    #[test]
    fn load_by_rows_matches_column_walk_on_cancelling_mixed_magnitudes_and_edge_cases() {
        // 3+ rows hitting column 0 with cancelling magnitudes 1e16, 1.0, -1e16.
        let (scaling, mut st) = make_model(4, 2, &[(0, 0, 1), (1, 0, 1), (2, 0, 1), (3, 1, 1)]);
        let mut solved = scattered::Scattered::new(4);
        solved.add_sparse(slot::Row::from_slot(0), 1.0e16).unwrap();
        solved.add_sparse(slot::Row::from_slot(1), 1.0).unwrap();
        solved.add_sparse(slot::Row::from_slot(2), -1.0e16).unwrap();
        solved.tidy();

        let mut by_col = st.clone();
        let all = partition::scope::ColumnScope::All;
        let r_row = st.load_duals_by_rows(&solved, &scaling).unwrap();
        let r_col = by_col.load_duals_scoped(&solved, &scaling, all).unwrap();
        assert_eq!(r_row.to_bits(), r_col.to_bits());
        let bits = |s: &state::State| -> Vec<u64> {
            s.price()
                .reduced_slice()
                .iter()
                .map(|d| d.to_bits())
                .collect()
        };
        assert_eq!(bits(&st), bits(&by_col));

        // `-0.0` and sub-tolerance entries dropped by `tidy` leave an empty `y`.
        let mut empty = scattered::Scattered::new(4);
        empty.add_sparse(slot::Row::from_slot(0), -0.0).unwrap();
        empty.add_sparse(slot::Row::from_slot(1), 1.0e-300).unwrap();
        empty.tidy();
        assert_eq!(empty.count(), 0);
        let mut empty_col = st.clone();
        assert_eq!(
            st.load_duals_by_rows(&empty, &scaling).unwrap().to_bits(),
            empty_col
                .load_duals_scoped(&empty, &scaling, all)
                .unwrap()
                .to_bits()
        );
        assert_eq!(bits(&st), bits(&empty_col));

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut y = scattered::Scattered::new(4);
            y.add_sparse(slot::Row::from_slot(0), bad).unwrap();
            y.tidy();
            let mut bad_col = st.clone();
            assert!(st.load_duals_by_rows(&y, &scaling).unwrap().is_nan());
            assert!(
                bad_col
                    .load_duals_scoped(&y, &scaling, all)
                    .unwrap()
                    .is_nan()
            );
            assert_eq!(bits(&st), bits(&bad_col));
        }
    }

    #[test]
    fn sparse_dual_entries_handles_zero_one_and_half_nonzeros_boundaries() {
        let all = partition::scope::ColumnScope::All;
        // nonzeros == 0: empty y uses sparse path (0 <= 0).
        let (sc0, _st0) = make_model(2, 2, &[]);
        assert_eq!(sc0.by_column().nonzeros(), 0);
        let mut rec0 = recompute::Recompute::new(2);
        rec0.duals.clear();
        assert_eq!(rec0.sparse_dual_entries(&sc0, all).unwrap(), Some(0));

        // nonzeros == 1: limit = 0; empty y -> Some(0), 1 entry -> None.
        let (sc1, _st1) = make_model(2, 2, &[(0, 0, 1)]);
        assert_eq!(sc1.by_column().nonzeros(), 1);
        let mut rec1 = recompute::Recompute::new(2);
        rec1.duals.clear();
        assert_eq!(rec1.sparse_dual_entries(&sc1, all).unwrap(), Some(0));
        rec1.duals.add_sparse(slot::Row::from_slot(0), 1.0).unwrap();
        rec1.duals.tidy();
        assert_eq!(rec1.sparse_dual_entries(&sc1, all).unwrap(), None);

        // nonzeros == 6: limit = 3. Row 0 has len 2 -> count(1) + len(2) == 3 (fits);
        // adding row 1 with len 1 -> count(2) + len(3) == 5 > 3 (falls back).
        let (sc6, _st6) = make_model(
            3,
            3,
            &[
                (0, 0, 1),
                (0, 1, 1),
                (1, 0, 1),
                (2, 0, 1),
                (2, 1, 1),
                (2, 2, 1),
            ],
        );
        assert_eq!(sc6.by_column().nonzeros(), 6);
        let mut rec6 = recompute::Recompute::new(3);
        rec6.duals.add_sparse(slot::Row::from_slot(0), 1.0).unwrap();
        rec6.duals.tidy();
        assert_eq!(rec6.sparse_dual_entries(&sc6, all).unwrap(), Some(3));
        rec6.duals.add_sparse(slot::Row::from_slot(1), 1.0).unwrap();
        rec6.duals.tidy();
        assert_eq!(rec6.sparse_dual_entries(&sc6, all).unwrap(), None);
        // Full dense vector (`Pattern::Tidy`, `Index::Lost`) falls back to None.
        rec6.duals
            .add(slot::Row::from_slot(2), 1.0, scattered::Mode::Dense)
            .unwrap();
        rec6.duals.tidy_dense();
        assert_eq!(rec6.duals.pattern(), scattered::Pattern::Tidy);
        assert_eq!(rec6.duals.tracking(), scattered::Index::Lost);
        assert_eq!(rec6.sparse_dual_entries(&sc6, all).unwrap(), None);
    }

    #[test]
    fn primal_residual_and_refine_primals_charge_only_nonzero_columns() {
        let triples = [(0, 0, 1), (1, 0, 1), (0, 1, 1), (2, 2, 1)];
        let (scaling, mut st) = make_model(3, 3, &triples);
        let policy = policy::SimplexPolicy::default();
        let mut inv = inverse::Inverse::new(&scaling, policy);
        inv.refactor(&mut st, &scaling, None).unwrap();
        let vars = u64::from(st.partition().vars());

        // Only x0 (length 2) is nonzero; x1 (len 1) and x2 (len 1) are zero.
        let x0 = slot::Var::from_slot(0);
        st.primal_mut().set(x0, 1.0).unwrap();
        let mut rec = recompute::Recompute::new(3);
        let _ = rec
            .primal_residual(&scaling, &st, policy.acceptance.residual)
            .unwrap();
        assert_eq!(rec.take_passed(), vars + 2);

        // With x0 = 1.0 left inconsistent against basic slack s0 = 0, iteration 1 accumulates
        // nonzero x0 (vars + 2) and updates s0 and s1; iteration 2 accumulates nonzero x0
        // (vars + 2) and observes zero residual, stopping cleanly.
        let mut rec_ref = recompute::Recompute::new(3);
        rec_ref.refine_primals(&mut inv, &scaling, &mut st).unwrap();
        assert_eq!(rec_ref.take_passed(), 2 * (vars + 2));
    }
}
