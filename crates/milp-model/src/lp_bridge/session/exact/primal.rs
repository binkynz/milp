//! Exact rational basis vertex reconstruction for [`session::LpSession`].

use num_traits::One as _;

use milp_core::clock;
use milp_exact::{linear, number};
use milp_lp::reconstruct as lp_reconstruct;
use milp_simplex::bound;
use milp_simplex::session::snapshot as simplex_snapshot;

use crate::kernel::model;
use crate::lp_bridge::session;

/// Packed column basis partition state stored in one contiguous vector.
#[derive(Clone, Copy)]
enum ColState {
    Basic(u32),
    Fixed(i64),
}

impl session::LpSession {
    /// Reconstructs the exact rational primal vertex of the current simplex basis in canonical
    /// model column order.
    ///
    /// Nonbasic columns rest exactly on the live box side recorded by the basis, and every
    /// nonbasic row (base, cardinality, or active dynamic cut) holds with equality at its live
    /// side. Those tight rows form the square system `B_N x_B = b_N - A_N x_N` over the basic
    /// structural columns, which is solved exactly by p-adic lifting with a sparse Markowitz
    /// fallback bounded by `factor_limit`. The returned point is the exact vertex of the basis;
    /// it is not checked against bounds or constraints here, so callers must verify it before
    /// accepting it as a primal candidate.
    ///
    /// All work is charged to `clock`: one [`clock::CounterFamily::Scan`] unit per column, row,
    /// and tight-row nonzero touched, plus [`clock::CounterFamily::Factorisation`] units for the
    /// exact solve in proportion to the lifting steps or elimination word operations performed.
    pub(crate) fn exact_primal_vertex(
        &self,
        km: &model::Model,
        factor_limit: linear::Limit,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Option<Vec<number::Rational>> {
        if clock::CancelToken::any_cancelled(cancel) {
            return None;
        }
        let iterate = self.simplex.iterate()?;
        let eng_model = self.simplex.model();
        let num_eng_cols = usize::try_from(eng_model.columns()).ok()?;
        let num_rows = usize::try_from(eng_model.rows()).ok()?;
        let num_cols = km.num_cols();
        if self.lowered.col_map.len() != num_cols || num_eng_cols != num_cols {
            return None;
        }

        let mut col_states: Vec<ColState> = Vec::with_capacity(num_cols);
        let mut basic_count = 0_usize;
        for &sid in &self.lowered.col_map {
            match iterate.status(sid)? {
                simplex_snapshot::Status::Basic => {
                    let b_u32 = u32::try_from(basic_count).ok()?;
                    basic_count = basic_count.saturating_add(1);
                    col_states.push(ColState::Basic(b_u32));
                }
                simplex_snapshot::Status::Lower => {
                    let bounds = self.simplex.bounds(bound::Target::Column(sid))?;
                    col_states.push(ColState::Fixed(bounds.lower()));
                }
                simplex_snapshot::Status::Upper => {
                    let bounds = self.simplex.bounds(bound::Target::Column(sid))?;
                    col_states.push(ColState::Fixed(bounds.upper()));
                }
            }
        }

        let row_sources = self.row_sources(num_rows);
        let mut system = lp_reconstruct::DirectLinearSystem::with_capacity(basic_count);
        let mut tight_nnz = 0_usize;
        let mut pending_scan = u64::try_from(num_cols.saturating_add(num_rows)).unwrap_or(u64::MAX);
        let mut scratch_terms: Vec<(usize, i64)> = Vec::new();
        for (r_idx, source) in row_sources.iter().enumerate() {
            let r_u32 = u32::try_from(r_idx).ok()?;
            let eng_row = eng_model.row_id(r_u32)?;
            let status = iterate.row_status(eng_row)?;
            if status == simplex_snapshot::Status::Basic {
                continue;
            }
            if self.simplex.row_deactivated(eng_row) || system.row_count() >= basic_count {
                clock.record(clock::CounterFamily::Scan, pending_scan.max(1));
                return None;
            }
            let bounds = self.simplex.bounds(bound::Target::Row(eng_row))?;
            let side_value = if status == simplex_snapshot::Status::Lower {
                bounds.lower()
            } else {
                bounds.upper()
            };
            let mut rhs = lp_reconstruct::RhsAcc::new(i128::from(side_value));
            scratch_terms.clear();
            let row_nnz = match (*source)? {
                super::RowSource::Linear(slot) => {
                    let terms = km.linear_terms(slot as usize);
                    for t in terms {
                        if t.coeff == 0 {
                            continue;
                        }
                        match *col_states.get(t.column.slot())? {
                            ColState::Basic(b_idx) => scratch_terms.push((b_idx as usize, t.coeff)),
                            ColState::Fixed(value) => rhs.sub_prod(t.coeff, value),
                        }
                    }
                    terms.len()
                }
                super::RowSource::Card(slot) => {
                    let cols = km.cardinality_columns(slot as usize);
                    for col in cols {
                        match *col_states.get(col.slot())? {
                            ColState::Basic(b_idx) => scratch_terms.push((b_idx as usize, 1)),
                            ColState::Fixed(value) => rhs.sub_prod(1, value),
                        }
                    }
                    cols.len()
                }
                super::RowSource::Dynamic(d_idx) => {
                    let cut = self.cuts.cuts.get(d_idx as usize)?;
                    for &(col, coeff) in &cut.terms {
                        if coeff == 0 {
                            continue;
                        }
                        match *col_states.get(col.slot())? {
                            ColState::Basic(b_idx) => scratch_terms.push((b_idx as usize, coeff)),
                            ColState::Fixed(value) => rhs.sub_prod(coeff, value),
                        }
                    }
                    cut.terms.len()
                }
            };
            tight_nnz = tight_nnz.saturating_add(row_nnz);
            pending_scan = pending_scan.saturating_add(u64::try_from(row_nnz).unwrap_or(u64::MAX));
            system.push_row(&scratch_terms, rhs.into_bigint());
        }
        clock.record(clock::CounterFamily::Scan, pending_scan.max(1));
        if system.row_count() != basic_count || clock::CancelToken::any_cancelled(cancel) {
            return None;
        }

        let base_ops = u64::try_from(basic_count.saturating_add(tight_nnz))
            .unwrap_or(u64::MAX)
            .max(1);
        let (numerators, common_den) = if basic_count == 0 {
            (Vec::new(), num_bigint::BigInt::one())
        } else {
            super::solve_square_linear_metered(
                &system,
                basic_count,
                base_ops,
                factor_limit,
                cancel,
                clock,
            )?
        };

        let mut values = Vec::with_capacity(num_cols);
        let mut numer_iter = numerators.into_iter().enumerate();
        for state in col_states {
            match state {
                ColState::Fixed(v) => values.push(number::Rational::from(i128::from(v))),
                ColState::Basic(b_idx) => {
                    let (expected_idx, numer) = numer_iter.next()?;
                    debug_assert_eq!(expected_idx, b_idx as usize);
                    values.push(lp_reconstruct::rational_from_scaled_numerator(
                        numer,
                        &common_den,
                    )?);
                }
            }
        }

        Some(values)
    }
}
