//! Exact continuous LP completion via Dixon/Markowitz rational reconstruction
//! and non-dropping auxiliary LP settlement synchronization.

use std::sync::{Arc, atomic::AtomicBool};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero as _;

use milp_core::{clock, domain, problem};
use milp_exact::{linear, number, value};
use milp_simplex::{
    model as simplex_model, policy as simplex_policy, session as simplex_session, solve,
};

use crate::kernel::model;
use crate::lp_bridge::verify;
use crate::policy;

pub(crate) use super::completion_working::{
    CompletionCutoff, WorkingCompletionOptions, certify_lp_vertex_within, complete_on_working_lp,
    complete_on_working_lp_with_cutoff,
};
pub use super::completion_working::{
    SettleDecision, certify_lp_vertex, settle_primary_or_adopt_aux,
};

/// Request fixing a subset of discrete variables to compute exact continuous completion.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct CompletionRequest<'a> {
    /// Lowered kernel MIP model.
    pub model: &'a model::Model,
    /// Fixed integer/discrete `(column, value)` assignments.
    pub fixed: &'a [(problem::column::Id, i64)],
    /// Active objective level index.
    pub objective_slot: usize,
    /// LP bridge policy configuring dual simplex relaxation behavior.
    pub policy: &'a policy::LpBridgePolicy,
}

impl<'a> CompletionRequest<'a> {
    /// Creates a continuous completion request targeting objective level `0`.
    #[must_use]
    pub const fn new(
        model: &'a model::Model,
        fixed: &'a [(problem::column::Id, i64)],
        policy: &'a policy::LpBridgePolicy,
    ) -> Self {
        Self {
            model,
            fixed,
            objective_slot: 0,
            policy,
        }
    }

    /// Sets the target lexicographic objective level slot.
    #[must_use]
    pub const fn with_objective(mut self, objective_slot: usize) -> Self {
        self.objective_slot = objective_slot;
        self
    }
}

/// Verification status of an exact continuous completion result.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompletionStatus {
    /// Continuous completion solved, basis reconstructed exactly in rationals,
    /// and verified against all linear, indicator, and cardinality constraints.
    OptimalExact {
        /// Exact rational values in canonical model column order.
        values: Vec<number::Rational>,
    },
    /// Fixed assignment makes the continuous subproblem infeasible.
    Infeasible,
    /// Continuous solve hit budget, singularity, or verification limit without proving infeasibility.
    Undecided,
}

/// Computes an exact rational continuous completion given `request.fixed`, charging all
/// reduced-LP construction, simplex pivots, and exact reconstruction to `clock` under the policy
/// node budget (`node_work_cap` and `max_node_pivots`).
///
/// Equivalent to [`solve_exact_completion_metered`] with the policy caps; the frame it pushes
/// nests inside any frame the caller already holds.
#[must_use]
pub fn solve_exact_completion(
    request: &CompletionRequest<'_>,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> CompletionStatus {
    solve_exact_completion_metered(
        request,
        request.policy.node_work_cap.as_cap(),
        request.policy.max_node_pivots.get(),
        cancel,
        clock,
    )
}

/// Computes an exact rational continuous completion given `request.fixed` while
/// honestly charging reduced-LP construction, simplex pivots, and exact basis
/// reconstruction onto `clock`, bounded by `work_cap` and `pivot_cap`.
#[must_use]
pub fn solve_exact_completion_metered(
    request: &CompletionRequest<'_>,
    work_cap: clock::QuantizedCap,
    pivot_cap: u32,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> CompletionStatus {
    solve_exact_completion_resumable(
        request,
        CompletionBudget {
            work_cap,
            pivot_cap,
        },
        None,
        cancel,
        clock,
    )
    .status
}

/// Reduced completion LP and the basis a budget-stopped [`solve_exact_completion_resumable`]
/// reached on it; the same fixing resumes on that LP from that basis.
#[derive(Clone, Debug)]
pub(crate) struct ColdCompletionBasis {
    model: Arc<simplex_model::Model>,
    snapshot: simplex_session::snapshot::Snapshot,
}

/// Result of [`solve_exact_completion_resumable`].
#[derive(Clone, Debug)]
pub(crate) struct ColdCompletion {
    /// Exact completion verdict.
    pub(crate) status: CompletionStatus,
    /// Basis reached when the simplex stopped on its work or pivot budget.
    pub(crate) resume_basis: Option<ColdCompletionBasis>,
}

/// [`solve_exact_completion_metered`] that starts from `warm` (a basis an earlier budget-stopped
/// run on the same fixing reached) and returns the basis it reaches when it stops on its budget.
pub(crate) fn solve_exact_completion_resumable(
    request: &CompletionRequest<'_>,
    budget: CompletionBudget,
    warm: Option<&ColdCompletionBasis>,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> ColdCompletion {
    let mut frame = clock.push_frame(budget.work_cap);
    let mut resume_basis = None;
    let status = solve_completion_inner(
        request,
        budget,
        warm,
        &mut resume_basis,
        cancel,
        frame.clock_mut(),
    );
    let _ = frame.finish();

    ColdCompletion {
        status,
        resume_basis,
    }
}

/// Work and pivot caps of one reduced-LP completion.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct CompletionBudget {
    pub(crate) work_cap: clock::QuantizedCap,
    pub(crate) pivot_cap: u32,
}

pub(super) struct ReducedRow {
    pub(super) terms: Vec<(usize, i64)>,
    pub(super) range: domain::Range,
}

fn solve_completion_inner(
    request: &CompletionRequest<'_>,
    budget: CompletionBudget,
    warm: Option<&ColdCompletionBasis>,
    resume: &mut Option<ColdCompletionBasis>,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> CompletionStatus {
    if clock::CancelToken::flag_cancelled(cancel) || clock.is_frame_expired() {
        return CompletionStatus::Undecided;
    }

    let km = request.model;
    let num_cols = km.num_cols();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(
            num_cols
                .saturating_add(request.fixed.len())
                .div_ceil(16)
                .max(1),
        )
        .unwrap_or(1),
    );
    let mut fixed_vals: Vec<Option<i64>> = vec![None; num_cols];

    for &(col, val) in request.fixed {
        let Some(slot) = fixed_vals.get_mut(col.slot()) else {
            return CompletionStatus::Undecided;
        };
        if let Some(prev) = *slot
            && prev != val
        {
            return CompletionStatus::Infeasible;
        }
        *slot = Some(val);
    }

    let mut cont_cols: Vec<usize> = Vec::new();
    let mut col_to_cont: Vec<Option<usize>> = vec![None; num_cols];
    for (slot, (spec, &maybe_fixed)) in km.columns().iter().zip(fixed_vals.iter()).enumerate() {
        if let (domain::Endpoint::Finite(lo), domain::Endpoint::Finite(hi)) =
            (spec.lower, spec.upper)
            && lo > hi
        {
            return CompletionStatus::Infeasible;
        }
        match maybe_fixed {
            Some(v) => {
                if let domain::Endpoint::Finite(lo) = spec.lower
                    && v < lo
                {
                    return CompletionStatus::Infeasible;
                }
                if let domain::Endpoint::Finite(hi) = spec.upper
                    && v > hi
                {
                    return CompletionStatus::Infeasible;
                }
            }
            None => {
                let c_slot = cont_cols.len();
                if let Some(cell) = col_to_cont.get_mut(slot) {
                    *cell = Some(c_slot);
                }
                cont_cols.push(slot);
            }
        }
    }

    // Fast path when every column is already fixed.
    if cont_cols.is_empty() {
        let rats = fixed_vals
            .iter()
            .map(|v| {
                number::Rational::from_value(value::Value::from_i128(i128::from(v.unwrap_or(0))))
            })
            .collect::<Vec<_>>();
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(km.total_nnz().div_ceil(8).max(1)).unwrap_or(1),
        );
        return match verify::verify_exact_rational_candidate(km, &rats, clock) {
            Ok(()) if verify_indicators_and_cardinalities_exact(km, &rats, clock) => {
                CompletionStatus::OptimalExact { values: rats }
            }
            Ok(()) | Err(_) => CompletionStatus::Infeasible,
        };
    }

    // Build reduced continuous simplex LP over unfixed columns, including active indicator payloads.
    let mut reduced_rows: Vec<ReducedRow> = Vec::new();
    let mut row_scan_ops = 0_usize;
    for (row_slot, row_spec) in km.linear_rows().iter().enumerate() {
        let terms = km.linear_terms(row_slot);
        row_scan_ops = row_scan_ops.saturating_add(terms.len().max(1));
        match reduce_constraint_row(terms, row_spec.range, &fixed_vals, &col_to_cont) {
            ReduceRowOutcome::Active(row) => reduced_rows.push(row),
            ReduceRowOutcome::Trivial => {}
            ReduceRowOutcome::Infeasible => return CompletionStatus::Infeasible,
            ReduceRowOutcome::Undecided => return CompletionStatus::Undecided,
        }
    }
    for (ind_slot, ind) in km.indicators().iter().enumerate() {
        let lit_fixed = fixed_vals
            .get(ind.literal.slot())
            .copied()
            .flatten()
            .or_else(|| {
                km.columns().get(ind.literal.slot()).and_then(|spec| {
                    match (spec.lower.finite(), spec.upper.finite()) {
                        (Some(lo), Some(hi)) if lo == hi => Some(lo),
                        _ => None,
                    }
                })
            });
        let Some(lit_v) = lit_fixed else {
            continue;
        };
        let active = ind.active_on.matches_i64(lit_v);
        match (ind.mode, active) {
            (problem::constraint::IndicatorMode::If, true)
            | (problem::constraint::IndicatorMode::Iff, true) => {
                let terms = km.indicator_terms(ind_slot);
                row_scan_ops = row_scan_ops.saturating_add(terms.len().max(1));
                match reduce_constraint_row(terms, ind.range, &fixed_vals, &col_to_cont) {
                    ReduceRowOutcome::Active(row) => reduced_rows.push(row),
                    ReduceRowOutcome::Trivial => {}
                    ReduceRowOutcome::Infeasible => return CompletionStatus::Infeasible,
                    ReduceRowOutcome::Undecided => return CompletionStatus::Undecided,
                }
            }
            (problem::constraint::IndicatorMode::Iff, false)
            | (problem::constraint::IndicatorMode::OnlyIf, false) => {
                let terms = km.indicator_terms(ind_slot);
                row_scan_ops = row_scan_ops.saturating_add(terms.len().max(1));
                // When every payload column is fixed, `!payload_holds` is decidable before
                // spawning simplex; continuous-payload negations remain guarded by exact
                // post-solve verification (`verify_indicators_and_cardinalities_exact`).
                match reduce_constraint_row(terms, ind.range, &fixed_vals, &col_to_cont) {
                    ReduceRowOutcome::Trivial => return CompletionStatus::Infeasible,
                    ReduceRowOutcome::Infeasible | ReduceRowOutcome::Active(_) => {}
                    ReduceRowOutcome::Undecided => return CompletionStatus::Undecided,
                }
            }
            _ => {}
        }
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(row_scan_ops.div_ceil(8).max(1)).unwrap_or(1),
    );

    // Fast FeasibilityOnly check before spawning a simplex session when continuous costs are zero.
    let mut cont_costs = vec![0_i128; cont_cols.len()];
    let mut cost_overflow = false;
    for term in km.level_terms(request.objective_slot) {
        if let Some(c_idx) = col_to_cont.get(term.column.slot()).copied().flatten()
            && let Some(acc) = cont_costs.get_mut(c_idx)
        {
            match acc.checked_add(i128::from(term.coeff)) {
                Some(next) => *acc = next,
                None => {
                    cost_overflow = true;
                    break;
                }
            }
        }
    }
    if !cost_overflow && cont_costs.iter().all(|&c| c == 0) {
        let zero_cand = zero_continuous_candidate(km, &cont_cols);
        if reduced_rows_satisfied_by_i64(&reduced_rows, &zero_cand) {
            let mut full_values = Vec::with_capacity(num_cols);
            for (slot, &mv) in fixed_vals.iter().enumerate() {
                let val = match mv {
                    Some(v) => v,
                    None => col_to_cont
                        .get(slot)
                        .copied()
                        .flatten()
                        .and_then(|c_idx| zero_cand.get(c_idx).copied())
                        .unwrap_or(0),
                };
                full_values.push(number::Rational::from_value(value::Value::from_i128(
                    i128::from(val),
                )));
            }
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(km.total_nnz().div_ceil(8).max(1)).unwrap_or(1),
            );
            if verify::verify_exact_rational_candidate(km, &full_values, clock).is_ok()
                && verify_indicators_and_cardinalities_exact(km, &full_values, clock)
            {
                return CompletionStatus::OptimalExact {
                    values: full_values,
                };
            }
        }
    }

    if clock.is_frame_expired() {
        return CompletionStatus::Undecided;
    }

    let mut sb = simplex_model::builder::Builder::new();
    let mut s_cols = Vec::with_capacity(cont_cols.len());
    for &orig_slot in &cont_cols {
        let Some(&spec) = km.columns().get(orig_slot) else {
            return CompletionStatus::Undecided;
        };
        let Ok(bounds) = domain::Bounds::steered(spec.lower, spec.upper) else {
            return CompletionStatus::Undecided;
        };
        let lo_role = if spec.lower.is_free() {
            simplex_model::column::SideRole::Steering
        } else {
            simplex_model::column::SideRole::Owned
        };
        let hi_role = if spec.upper.is_free() {
            simplex_model::column::SideRole::Steering
        } else {
            simplex_model::column::SideRole::Owned
        };
        let Ok(sid) = sb.steered(
            bounds,
            simplex_model::column::Steering::of(lo_role, hi_role),
        ) else {
            return CompletionStatus::Undecided;
        };
        s_cols.push(sid);
    }

    let obj_pairs = km
        .level_terms(request.objective_slot)
        .iter()
        .filter_map(|t| {
            col_to_cont
                .get(t.column.slot())
                .copied()
                .flatten()
                .and_then(|c_idx| s_cols.get(c_idx).copied().map(|sid| (sid, t.coeff)))
        });
    let Ok(obj_terms) = simplex_model::term::Terms::from_values(obj_pairs) else {
        return CompletionStatus::Undecided;
    };
    let Ok((mut ob, _)) = sb.objective(obj_terms) else {
        return CompletionStatus::Undecided;
    };

    let mut simplex_nnz = 0_usize;
    for row in &reduced_rows {
        let pairs = row
            .terms
            .iter()
            .filter_map(|&(c_idx, c)| s_cols.get(c_idx).copied().map(|sid| (sid, c)));
        let Ok(terms) = simplex_model::term::Terms::from_values(pairs) else {
            return CompletionStatus::Undecided;
        };
        if terms.is_empty() {
            continue;
        }
        simplex_nnz = simplex_nnz.saturating_add(row.terms.len());
        if ob.row(terms, row.range).is_err() {
            return CompletionStatus::Undecided;
        }
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(
            cont_cols
                .len()
                .saturating_add(simplex_nnz)
                .div_ceil(8)
                .max(1),
        )
        .unwrap_or(1),
    );
    if clock.is_frame_expired() {
        return CompletionStatus::Undecided;
    }

    // The same fixing rebuilds the same reduced LP; a resumed run reuses the built one, which
    // its basis is bound to.
    let sm = match warm {
        Some(basis) => Arc::clone(&basis.model),
        None => Arc::new(ob.build()),
    };
    let mut primary_pol = request.policy.to_simplex_policy();
    primary_pol.crash = simplex_policy::Crash::Auto;
    primary_pol.bound = simplex_policy::BoundEvaluationPolicy::SteeringOnly;

    let solve_pivots = budget
        .pivot_cap
        .min(request.policy.max_node_pivots.get())
        .max(1);
    let solve_work = budget.work_cap;
    let start_sub = clock.spent_sub_ticks();
    let attempt_ctx = CompletionAttemptCtx {
        km,
        sm: &sm,
        cont_cols: &cont_cols,
        col_to_cont: &col_to_cont,
        fixed_vals: &fixed_vals,
        reduced_rows: &reduced_rows,
        s_cols: &s_cols,
        solve_pivots,
        solve_work,
        start_sub,
        budget,
    };

    let (first_status, retry) =
        run_completion_attempt(&attempt_ctx, primary_pol, warm, resume, cancel, clock);
    if retry == RetryPolicy::RetryStrict
        && !clock::CancelToken::flag_cancelled(cancel)
        && !clock.is_frame_expired()
    {
        let mut strict_pol = primary_pol;
        strict_pol.crash = simplex_policy::Crash::Off;
        strict_pol.perturbation.mode = simplex_policy::Perturbation::Off;
        strict_pol.numerical.feasibility.primal = 1.0e-12;
        strict_pol.numerical.feasibility.dual = 1.0e-12;

        let (second_status, _) =
            run_completion_attempt(&attempt_ctx, strict_pol, None, resume, cancel, clock);
        return second_status;
    }

    first_status
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RetryPolicy {
    Done,
    RetryStrict,
}

enum ReduceRowOutcome {
    Active(ReducedRow),
    Trivial,
    Infeasible,
    Undecided,
}

fn reduce_constraint_row(
    terms: &[model::CsrTerm],
    range: domain::Range,
    fixed_vals: &[Option<i64>],
    col_to_cont: &[Option<usize>],
) -> ReduceRowOutcome {
    let mut rhs_shift = 0_i128;
    let mut r_terms = Vec::new();
    for term in terms {
        match fixed_vals.get(term.column.slot()).copied().flatten() {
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
                if let Some(c_idx) = col_to_cont.get(term.column.slot()).copied().flatten() {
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

    ReduceRowOutcome::Active(ReducedRow {
        terms: r_terms,
        range: reduced_range,
    })
}

pub(super) struct CompletionAttemptCtx<'a> {
    pub(super) km: &'a model::Model,
    sm: &'a Arc<simplex_model::Model>,
    pub(super) cont_cols: &'a [usize],
    col_to_cont: &'a [Option<usize>],
    fixed_vals: &'a [Option<i64>],
    pub(super) reduced_rows: &'a [ReducedRow],
    pub(super) s_cols: &'a [simplex_model::column::Id],
    solve_pivots: u32,
    solve_work: clock::QuantizedCap,
    start_sub: u64,
    budget: CompletionBudget,
}

fn run_completion_attempt(
    ctx: &CompletionAttemptCtx<'_>,
    simplex_pol: simplex_policy::SimplexPolicy,
    warm: Option<&ColdCompletionBasis>,
    resume: &mut Option<ColdCompletionBasis>,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> (CompletionStatus, RetryPolicy) {
    let mut sess = simplex_session::Session::new(Arc::clone(ctx.sm), simplex_pol);
    if let Some(basis) = warm {
        // A basis that no longer fits only costs warmth: the session keeps its own start.
        let _ = sess.load(&basis.snapshot);
    }
    let sreq = solve::Request::new(
        solve::Budget::new(solve::Pivots::new(ctx.solve_pivots)).with_work(ctx.solve_work),
    )
    .with_bound(simplex_policy::BoundEvaluationPolicy::SteeringOnly);

    let basis_snap = match sess.solve_with_clock(sreq, cancel, clock) {
        Ok(solve::Outcome::Optimal(_)) => sess.basis(simplex_session::snapshot::Weights::Drop),
        Ok(solve::Outcome::Infeasible(_)) => {
            return (CompletionStatus::Infeasible, RetryPolicy::Done);
        }
        Ok(solve::Outcome::Unsolved(u)) if matches!(u.cause, solve::Cause::Numerical(_)) => {
            return (CompletionStatus::Undecided, RetryPolicy::RetryStrict);
        }
        Ok(solve::Outcome::Unsolved(u)) if matches!(u.cause, solve::Cause::Budget) => {
            *resume = Some(ColdCompletionBasis {
                model: Arc::clone(ctx.sm),
                snapshot: sess.basis(simplex_session::snapshot::Weights::Keep),
            });
            return (CompletionStatus::Undecided, RetryPolicy::Done);
        }
        Ok(solve::Outcome::Cutoff(_) | solve::Outcome::Unsolved(_)) | Ok(_) | Err(_) => {
            return (CompletionStatus::Undecided, RetryPolicy::Done);
        }
    };

    if clock.is_frame_expired() {
        return (CompletionStatus::Undecided, RetryPolicy::Done);
    }
    let elapsed_sub = clock.spent_sub_ticks().saturating_sub(ctx.start_sub);
    let rem_sub = ctx.budget.work_cap.sub_ticks().saturating_sub(elapsed_sub);
    if rem_sub == 0 {
        return (CompletionStatus::Undecided, RetryPolicy::Done);
    }
    let factor_rate = u64::from(clock.weights().rate(clock::CounterFamily::Factorisation)).max(1);
    let dixon_limit = linear::Limit::Steps((rem_sub / factor_rate).max(1));
    let Some(cont_rationals) = super::completion_working::reconstruct_basis_rationals(
        ctx,
        &basis_snap,
        dixon_limit,
        cancel,
        clock,
    ) else {
        let retry = if clock::CancelToken::flag_cancelled(cancel) {
            RetryPolicy::Done
        } else {
            RetryPolicy::RetryStrict
        };
        return (CompletionStatus::Undecided, retry);
    };

    let mut full_values: Vec<number::Rational> = Vec::with_capacity(ctx.km.num_cols());
    for (slot, &mv) in ctx.fixed_vals.iter().enumerate() {
        match mv {
            Some(v) => full_values.push(number::Rational::from_value(value::Value::from_i128(
                i128::from(v),
            ))),
            None => {
                let Some(c_idx) = ctx.col_to_cont.get(slot).copied().flatten() else {
                    return (CompletionStatus::Undecided, RetryPolicy::RetryStrict);
                };
                let Some(val) = cont_rationals.get(c_idx).cloned() else {
                    return (CompletionStatus::Undecided, RetryPolicy::RetryStrict);
                };
                full_values.push(val);
            }
        }
    }

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ctx.km.total_nnz().div_ceil(8).max(1)).unwrap_or(1),
    );
    match verify::verify_exact_rational_candidate(ctx.km, &full_values, clock) {
        Ok(()) if verify_indicators_and_cardinalities_exact(ctx.km, &full_values, clock) => (
            CompletionStatus::OptimalExact {
                values: full_values,
            },
            RetryPolicy::Done,
        ),
        Ok(()) | Err(_) => (CompletionStatus::Undecided, RetryPolicy::RetryStrict),
    }
}

pub(super) fn verify_indicators_and_cardinalities_exact(
    km: &model::Model,
    values: &[number::Rational],
    clock: &mut clock::DetClock,
) -> bool {
    let touched = km
        .indicators()
        .iter()
        .enumerate()
        .map(|(slot, _)| km.indicator_terms(slot).len().saturating_add(1))
        .chain(
            km.cardinalities()
                .iter()
                .enumerate()
                .map(|(slot, _)| km.cardinality_columns(slot).len().saturating_add(1)),
        )
        .fold(0_usize, usize::saturating_add);
    if touched > 0 {
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(touched).unwrap_or(u64::MAX),
        );
    }
    for (slot, ind) in km.indicators().iter().enumerate() {
        let Some(lit_val) = values.get(ind.literal.slot()) else {
            return false;
        };
        let active_target = ind.active_on.value();
        let lit_active = lit_val.as_i128() == Some(i128::from(active_target));
        let lit_inactive = lit_val.as_i128() == Some(i128::from(ind.active_on.other().value()));
        if !lit_active && !lit_inactive {
            return false;
        }

        let mut act = BigRational::zero();
        for term in km.indicator_terms(slot) {
            let Some(val) = values.get(term.column.slot()) else {
                return false;
            };
            act += val.to_big_rational() * BigInt::from(term.coeff);
        }
        let (lo, hi) = ind.range.bounds();
        let payload_holds = lo.is_none_or(|l| act >= BigRational::from_integer(BigInt::from(l)))
            && hi.is_none_or(|u| act <= BigRational::from_integer(BigInt::from(u)));

        let holds = match ind.mode {
            problem::constraint::IndicatorMode::If => !lit_active || payload_holds,
            problem::constraint::IndicatorMode::OnlyIf => !payload_holds || lit_active,
            problem::constraint::IndicatorMode::Iff => lit_active == payload_holds,
            _ => false,
        };
        if !holds {
            return false;
        }
    }

    for (slot, card) in km.cardinalities().iter().enumerate() {
        let mut ones: i128 = 0;
        for col in km.cardinality_columns(slot) {
            let Some(val) = values.get(col.slot()) else {
                return false;
            };
            let Some(int_v) = val.as_i128() else {
                return false;
            };
            if int_v != 0 && int_v != 1 {
                return false;
            }
            ones = ones.saturating_add(int_v);
        }
        let rhs = i128::from(card.rhs);
        let holds = match card.sense {
            problem::constraint::CardinalitySense::AtMost => ones <= rhs,
            problem::constraint::CardinalitySense::AtLeast => ones >= rhs,
            problem::constraint::CardinalitySense::Equal => ones == rhs,
        };
        if !holds {
            return false;
        }
    }

    true
}

fn zero_continuous_candidate(km: &model::Model, cont_cols: &[usize]) -> Vec<i64> {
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

fn reduced_rows_satisfied_by_i64(reduced_rows: &[ReducedRow], cont_vals: &[i64]) -> bool {
    for row in reduced_rows {
        let mut act = 0_i128;
        for &(c_idx, coeff) in &row.terms {
            let v = cont_vals.get(c_idx).copied().unwrap_or(0);
            let Some(prod) = i128::from(coeff).checked_mul(i128::from(v)) else {
                return false;
            };
            let Some(next) = act.checked_add(prod) else {
                return false;
            };
            act = next;
        }
        let (lo, hi) = row.range.bounds();
        if let Some(l) = lo
            && act < i128::from(l)
        {
            return false;
        }
        if let Some(h) = hi
            && act > i128::from(h)
        {
            return false;
        }
    }

    true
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

#[cfg(test)]
mod tests;
