//! Exact rational basis vertex reconstruction for continuous LP completion.

use num_traits::Zero as _;

use milp_core::{clock, domain, util};
use milp_exact::{linear, number};
use milp_lp::reconstruct;
use milp_simplex::session as simplex_session;

use crate::kernel::model;
use crate::lp_bridge::{completion, session};

/// Reconstructs exact continuous variable values from the tight basis rows of `basis_snap`.
pub(crate) fn reconstruct_basis_rationals(
    ctx: &completion::CompletionAttemptCtx<'_>,
    basis_snap: &simplex_session::snapshot::Snapshot,
    dixon_limit: linear::Limit,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<Vec<number::Rational>> {
    let vertex = Vertex::read(ctx, basis_snap)?;
    let system = vertex.tight_rows(ctx, basis_snap)?;
    let basic = vertex.basic_count;
    if basic == 0 && system.row_count() == 0 {
        return vertex.values(|_| None);
    }
    if system.row_count() < basic {
        return None;
    }

    let base_ops = util::sat_u64(basic.saturating_add(system.nnz())).max(1);
    if system.row_count() == basic {
        let (numerators, common_den) = session::exact::solve_square_linear_metered(
            &system,
            basic,
            base_ops,
            dixon_limit,
            cancel,
            clock,
        )?;
        // Basic columns are numbered in column order, so the numerators come out in turn.
        let mut numerators = numerators.into_iter().enumerate();
        return vertex.values(|b_idx| {
            let (expected_idx, numer) = numerators.next()?;
            debug_assert_eq!(expected_idx, b_idx);
            reconstruct::rational_from_scaled_numerator(numer, &common_den)
        });
    }

    let Some(solved) = linear::solve_rational_scaled_with(
        system.into_rational_equations(),
        linear::DixonPolicy::AlwaysFirst,
        dixon_limit,
        cancel.map(clock::CancelToken::as_atomic),
    ) else {
        session::exact::record_factorisation_failure(clock, dixon_limit, base_ops);
        return None;
    };
    let (numerators, common_den) = solved.solution;
    clock.record(
        clock::CounterFamily::Factorisation,
        session::exact::scaled_solve_ops(solved.markowitz_ops, &common_den, base_ops),
    );
    if common_den.is_zero() {
        return None;
    }
    vertex.values(|b_idx| {
        reconstruct::rational_from_scaled_numerator(numerators.get(&b_idx)?.clone(), &common_den)
    })
}

/// Continuous columns of a basis: nonbasic ones at their resting value, basic ones numbered in
/// column order.
struct Vertex {
    cols: Vec<Position>,
    basic_count: usize,
}

#[derive(Clone, Copy)]
enum Position {
    Basic(usize),
    Fixed(i64),
}

impl Vertex {
    /// Returns `None` when a nonbasic column rests on an open side it has no value for.
    fn read(
        ctx: &completion::CompletionAttemptCtx<'_>,
        basis_snap: &simplex_session::snapshot::Snapshot,
    ) -> Option<Self> {
        let cont_cols = &ctx.fixing.cont_cols;
        let mut cols = Vec::with_capacity(cont_cols.len());
        let mut basic_count = 0_usize;
        for (&orig_slot, &sid) in cont_cols.iter().zip(ctx.s_cols) {
            let spec = ctx.km.columns().get(orig_slot)?;
            let (rests_on, other) = match basis_snap.status(sid)? {
                simplex_session::snapshot::Status::Basic => {
                    cols.push(Position::Basic(basic_count));
                    basic_count = basic_count.saturating_add(1);
                    continue;
                }
                simplex_session::snapshot::Status::Lower => (spec.lower, spec.upper),
                simplex_session::snapshot::Status::Upper => (spec.upper, spec.lower),
            };
            let value = match rests_on {
                domain::Endpoint::Finite(v) => v,
                domain::Endpoint::Free if other.is_free() => 0,
                domain::Endpoint::Free => return None,
            };
            cols.push(Position::Fixed(value));
        }
        Some(Self { cols, basic_count })
    }

    /// Nonbasic rows restricted to the basic columns, holding with equality at their tight side.
    fn tight_rows(
        &self,
        ctx: &completion::CompletionAttemptCtx<'_>,
        basis_snap: &simplex_session::snapshot::Snapshot,
    ) -> Option<reconstruct::DirectLinearSystem> {
        let mut system = reconstruct::DirectLinearSystem::with_capacity(self.basic_count);
        let mut row_terms: Vec<(usize, i64)> = Vec::new();
        for (r_idx, r) in ctx.reduced_rows.iter().enumerate() {
            let r_u32 = u32::try_from(r_idx).ok()?;
            let Some(status) = basis_snap.row_status_at(r_u32) else {
                continue;
            };
            if status == simplex_session::snapshot::Status::Basic {
                continue;
            }
            let (lo, hi) = clipped_row_bounds(&r.terms, ctx.km, &ctx.fixing.cont_cols, r.range);
            let side = if status == simplex_session::snapshot::Status::Lower {
                lo?
            } else {
                hi?
            };
            let mut rhs = reconstruct::RhsAcc::new(side);
            row_terms.clear();
            for &(c_idx, coeff) in &r.terms {
                match *self.cols.get(c_idx)? {
                    Position::Fixed(value) => rhs.sub_prod(coeff, value),
                    Position::Basic(b_idx) => row_terms.push((b_idx, coeff)),
                }
            }
            system.push_row(&row_terms, rhs.into_bigint());
        }
        Some(system)
    }

    /// Values in column order, taking basic ones from `basic_value`.
    fn values(
        &self,
        mut basic_value: impl FnMut(usize) -> Option<number::Rational>,
    ) -> Option<Vec<number::Rational>> {
        self.cols
            .iter()
            .map(|&position| match position {
                Position::Fixed(value) => Some(completion::integer_rational(value)),
                Position::Basic(b_idx) => basic_value(b_idx),
            })
            .collect()
    }
}

fn clipped_row_bounds(
    terms: &[(usize, i64)],
    km: &model::Model,
    cont_cols: &[usize],
    range: domain::Range,
) -> (Option<i128>, Option<i128>) {
    let mut act_lo: Option<i128> = Some(0);
    let mut act_hi: Option<i128> = Some(0);
    for &(c_idx, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Some(spec) = cont_cols
            .get(c_idx)
            .and_then(|&orig_slot| km.columns().get(orig_slot))
        else {
            act_lo = None;
            act_hi = None;
            break;
        };
        let col_lo = match spec.lower {
            domain::Endpoint::Finite(v) => Some(v),
            domain::Endpoint::Free => None,
        };
        let col_hi = match spec.upper {
            domain::Endpoint::Finite(v) => Some(v),
            domain::Endpoint::Free => None,
        };
        let (min_end, max_end) = if coeff > 0 {
            (col_lo, col_hi)
        } else {
            (col_hi, col_lo)
        };
        act_lo = match (act_lo, min_end) {
            (Some(acc), Some(v)) => i128::from(coeff)
                .checked_mul(i128::from(v))
                .and_then(|t| acc.checked_add(t)),
            _ => None,
        };
        act_hi = match (act_hi, max_end) {
            (Some(acc), Some(v)) => i128::from(coeff)
                .checked_mul(i128::from(v))
                .and_then(|t| acc.checked_add(t)),
            _ => None,
        };
    }

    let (req_lo, req_hi) = range.bounds();
    let eff_lo = match (req_lo.map(i128::from), act_lo) {
        (Some(r), Some(a)) => Some(r.max(a)),
        (Some(r), None) => Some(r),
        (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    let eff_hi = match (req_hi.map(i128::from), act_hi) {
        (Some(r), Some(a)) => Some(r.min(a)),
        (Some(r), None) => Some(r),
        (None, Some(a)) => Some(a),
        (None, None) => None,
    };

    (eff_lo, eff_hi)
}
