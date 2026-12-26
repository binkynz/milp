//! Reduced-LP row reduction and single simplex/reconstruction attempt execution for exact
//! continuous completion.

use std::sync::Arc;

use milp_core::problem::constraint;
use milp_core::{clock, domain, invariant};
use milp_exact::linear;
use milp_simplex::{policy as simplex_policy, session as simplex_session, solve};

use crate::kernel::model;
use crate::lp_bridge::{completion_working, fault, verify};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RetryPolicy {
    Done,
    RetryStrict,
}

enum ReduceRowOutcome {
    Active(super::ReducedRow),
    Trivial,
    Infeasible,
    Undecided,
}

fn reduce_constraint_row(
    terms: &[model::CsrTerm],
    range: domain::Range,
    fixing: &super::Fixing,
) -> ReduceRowOutcome {
    let mut rhs_shift = 0_i128;
    let mut r_terms = Vec::new();
    for term in terms {
        match fixing.fixed(term.column) {
            Some(fv) => {
                let Some(delta) = i128::from(term.coeff).checked_mul(i128::from(fv)) else {
                    return ReduceRowOutcome::Undecided;
                };
                let Some(next) = rhs_shift.checked_add(delta) else {
                    return ReduceRowOutcome::Undecided;
                };
                rhs_shift = next;
            }
            None => {
                if let Some(c_idx) = fixing.cont_index(term.column) {
                    r_terms.push((c_idx, term.coeff));
                }
            }
        }
    }

    let (lo, hi) = range.bounds();
    let rem_lo = match lo {
        Some(l) => match i128::from(l).checked_sub(rhs_shift) {
            Some(v) => Some(v),
            None => return ReduceRowOutcome::Undecided,
        },
        None => None,
    };
    let rem_hi = match hi {
        Some(h) => match i128::from(h).checked_sub(rhs_shift) {
            Some(v) => Some(v),
            None => return ReduceRowOutcome::Undecided,
        },
        None => None,
    };
    if r_terms.is_empty() {
        if let Some(l) = rem_lo
            && l > 0
        {
            return ReduceRowOutcome::Infeasible;
        }
        if let Some(h) = rem_hi
            && h < 0
        {
            return ReduceRowOutcome::Infeasible;
        }
        return ReduceRowOutcome::Trivial;
    }
    let Ok(reduced_range) = range_from_i128(rem_lo, rem_hi) else {
        return ReduceRowOutcome::Undecided;
    };

    ReduceRowOutcome::Active(super::ReducedRow {
        terms: r_terms,
        range: reduced_range,
    })
}

/// Reduces every linear row and decided indicator payload to the continuous columns, returning the
/// active rows and the terms scanned. Fails with the completion status when a row settles it.
pub(super) fn reduce_rows(
    km: &model::Model,
    fixing: &super::Fixing,
) -> Result<(Vec<super::ReducedRow>, usize), super::CompletionStatus> {
    let mut rows: Vec<super::ReducedRow> = Vec::new();
    let mut scan_ops = 0_usize;
    for (row_slot, row_spec) in km.linear_rows().iter().enumerate() {
        let terms = km.linear_terms(row_slot);
        scan_ops = scan_ops.saturating_add(terms.len().max(1));
        match reduce_constraint_row(terms, row_spec.range, fixing) {
            ReduceRowOutcome::Active(row) => rows.push(row),
            ReduceRowOutcome::Trivial => {}
            ReduceRowOutcome::Infeasible => return Err(super::CompletionStatus::Infeasible),
            ReduceRowOutcome::Undecided => return Err(super::CompletionStatus::Undecided),
        }
    }
    for (ind_slot, ind) in km.indicators().iter().enumerate() {
        let literal = fixing.fixed(ind.literal).or_else(|| {
            let spec = km.columns().get(ind.literal.slot())?;
            spec.lower
                .finite()
                .filter(|&lo| spec.upper.finite() == Some(lo))
        });
        let Some(literal) = literal else {
            continue;
        };
        let must_hold = ind.active_on.matches_i64(literal);
        let decides = match ind.mode {
            constraint::IndicatorMode::If => must_hold,
            constraint::IndicatorMode::OnlyIf => !must_hold,
            constraint::IndicatorMode::Iff => true,
            _ => false,
        };
        if !decides {
            continue;
        }
        let terms = km.indicator_terms(ind_slot);
        scan_ops = scan_ops.saturating_add(terms.len().max(1));
        // When every payload column is fixed, `!payload_holds` is decidable before spawning
        // simplex; continuous-payload negations remain guarded by exact post-solve verification
        // (`verify_indicators_and_cardinalities_exact`).
        match (reduce_constraint_row(terms, ind.range, fixing), must_hold) {
            (ReduceRowOutcome::Undecided, _) => return Err(super::CompletionStatus::Undecided),
            (ReduceRowOutcome::Active(row), true) => rows.push(row),
            (ReduceRowOutcome::Infeasible, true) | (ReduceRowOutcome::Trivial, false) => {
                return Err(super::CompletionStatus::Infeasible);
            }
            (ReduceRowOutcome::Trivial, true)
            | (ReduceRowOutcome::Infeasible | ReduceRowOutcome::Active(_), false) => {}
        }
    }
    Ok((rows, scan_ops))
}

pub(super) fn run_completion_attempt(
    ctx: &super::CompletionAttemptCtx<'_>,
    simplex_pol: simplex_policy::SimplexPolicy,
    warm: Option<&super::ColdCompletionBasis>,
    resume: &mut Option<super::ColdCompletionBasis>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<(super::CompletionStatus, RetryPolicy), invariant::Error> {
    let mut sess = simplex_session::Session::new(Arc::clone(ctx.sm), simplex_pol);
    if let Some(basis) = warm {
        // A basis that no longer fits only costs warmth: the session keeps its own start.
        let _ = fault::took(sess.load(&basis.snapshot))?;
    }
    let sreq = solve::Request::new(
        solve::Budget::new(solve::Pivots::new(ctx.solve_pivots)).with_work(ctx.budget.work_cap),
    )
    .with_bound(simplex_policy::BoundEvaluationPolicy::SteeringOnly);

    let solved = sess
        .solve_with_clock(sreq, cancel, clock)
        .map_err(|error| match error {
            solve::Error::Invariant(fault) => fault.into(),
            _ => invariant::Error::new(&"completion::solve"),
        })?;
    let basis_snap = match solved {
        solve::Outcome::Optimal(_) => sess.basis(simplex_session::snapshot::Weights::Drop),
        solve::Outcome::Infeasible(_) => {
            return Ok((super::CompletionStatus::Infeasible, RetryPolicy::Done));
        }
        solve::Outcome::Unsolved(u) if matches!(u.cause, solve::Cause::Numerical(_)) => {
            return Ok((super::CompletionStatus::Undecided, RetryPolicy::RetryStrict));
        }
        solve::Outcome::Unsolved(u) if matches!(u.cause, solve::Cause::Budget) => {
            *resume = Some(super::ColdCompletionBasis {
                model: Arc::clone(ctx.sm),
                snapshot: sess.basis(simplex_session::snapshot::Weights::Keep),
            });
            return Ok((super::CompletionStatus::Undecided, RetryPolicy::Done));
        }
        _ => return Ok((super::CompletionStatus::Undecided, RetryPolicy::Done)),
    };

    if clock.is_frame_expired() {
        return Ok((super::CompletionStatus::Undecided, RetryPolicy::Done));
    }
    let elapsed_sub = clock.spent_sub_ticks().saturating_sub(ctx.start_sub);
    let rem_sub = ctx.budget.work_cap.sub_ticks().saturating_sub(elapsed_sub);
    if rem_sub == 0 {
        return Ok((super::CompletionStatus::Undecided, RetryPolicy::Done));
    }
    let factor_rate = u64::from(clock.weights().rate(clock::CounterFamily::Factorisation)).max(1);
    let dixon_limit = linear::Limit::Steps((rem_sub / factor_rate).max(1));
    let Some(cont_rationals) = completion_working::reconstruct::reconstruct_basis_rationals(
        ctx,
        &basis_snap,
        dixon_limit,
        cancel,
        clock,
    ) else {
        let retry = if clock::CancelToken::any_cancelled(cancel) {
            RetryPolicy::Done
        } else {
            RetryPolicy::RetryStrict
        };
        return Ok((super::CompletionStatus::Undecided, retry));
    };

    let Some(full_values) = ctx
        .fixing
        .assemble(|c_idx| cont_rationals.get(c_idx).cloned())
    else {
        return Ok((super::CompletionStatus::Undecided, RetryPolicy::RetryStrict));
    };

    clock.record_scan(ctx.km.total_nnz().div_ceil(8).max(1));
    Ok(
        match verify::verify_exact_rational_candidate(ctx.km, &full_values, clock) {
            Ok(())
                if super::verify_indicators_and_cardinalities_exact(
                    ctx.km,
                    &full_values,
                    clock,
                ) =>
            {
                (
                    super::CompletionStatus::OptimalExact {
                        values: full_values,
                    },
                    RetryPolicy::Done,
                )
            }
            Ok(()) | Err(_) => (super::CompletionStatus::Undecided, RetryPolicy::RetryStrict),
        },
    )
}

pub(super) fn zero_continuous_candidate(km: &model::Model, cont_cols: &[usize]) -> Vec<i64> {
    cont_cols
        .iter()
        .map(|&orig_slot| {
            let Some(spec) = km.columns().get(orig_slot) else {
                return 0;
            };
            match (spec.lower.finite(), spec.upper.finite()) {
                (Some(lo), Some(hi)) => 0_i64.clamp(lo, hi.max(lo)),
                (Some(lo), None) => 0_i64.max(lo),
                (None, Some(hi)) => 0_i64.min(hi),
                (None, None) => 0,
            }
        })
        .collect()
}

pub(super) fn reduced_rows_satisfied_by_i64(
    reduced_rows: &[super::ReducedRow],
    cont_vals: &[i64],
) -> Result<bool, invariant::Error> {
    for row in reduced_rows {
        let mut act = 0_i128;
        for &(c_idx, coeff) in &row.terms {
            let v = cont_vals
                .get(c_idx)
                .copied()
                .ok_or_else(|| invariant::Error::new(&"completion::cont_val_oob"))?;
            let Some(prod) = i128::from(coeff).checked_mul(i128::from(v)) else {
                return Ok(false);
            };
            let Some(next) = act.checked_add(prod) else {
                return Ok(false);
            };
            act = next;
        }
        let (lo, hi) = row.range.bounds();
        if let Some(l) = lo
            && act < i128::from(l)
        {
            return Ok(false);
        }
        if let Some(h) = hi
            && act > i128::from(h)
        {
            return Ok(false);
        }
    }

    Ok(true)
}

fn range_from_i128(lo: Option<i128>, hi: Option<i128>) -> Result<domain::Range, ()> {
    match (lo, hi) {
        (Some(l), Some(h)) => {
            let l64 = i64::try_from(l).map_err(|_| ())?;
            let h64 = i64::try_from(h).map_err(|_| ())?;
            domain::Range::between(l64, h64).map_err(|_| ())
        }
        (Some(l), None) => {
            let l64 = i64::try_from(l).map_err(|_| ())?;
            Ok(domain::Range::AtLeast(l64))
        }
        (None, Some(h)) => {
            let h64 = i64::try_from(h).map_err(|_| ())?;
            Ok(domain::Range::AtMost(h64))
        }
        (None, None) => Err(()),
    }
}
