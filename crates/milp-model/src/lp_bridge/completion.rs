//! Exact continuous LP completion via Dixon/Markowitz rational reconstruction
//! and non-dropping auxiliary LP settlement synchronization.

use std::sync::Arc;

use milp_core::{clock, domain, invariant, problem, util};
use milp_exact::{number, value};
use milp_simplex::{model as simplex_model, policy as simplex_policy, session as simplex_session};

use crate::kernel::model;
use crate::lp_bridge::verify;
use crate::policy;

mod attempt;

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
    cancel: Option<&clock::CancelToken>,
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
    cancel: Option<&clock::CancelToken>,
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
pub struct ColdCompletionBasis {
    model: Arc<simplex_model::Model>,
    snapshot: simplex_session::snapshot::Snapshot,
}

/// Result of [`solve_exact_completion_resumable`].
#[derive(Clone, Debug)]
pub struct ColdCompletion {
    /// Exact completion verdict.
    pub status: CompletionStatus,
    /// Basis reached when the simplex stopped on its work or pivot budget.
    pub resume_basis: Option<ColdCompletionBasis>,
}

/// [`solve_exact_completion_metered`] that starts from `warm` (a basis an earlier budget-stopped
/// run on the same fixing reached) and returns the basis it reaches when it stops on its budget.
///
/// An engine fault is logged and reported as undecided, which proves nothing about the fixing;
/// [`try_solve_exact_completion_resumable`] returns it.
pub fn solve_exact_completion_resumable(
    request: &CompletionRequest<'_>,
    budget: CompletionBudget,
    warm: Option<&ColdCompletionBasis>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> ColdCompletion {
    try_solve_exact_completion_resumable(request, budget, warm, cancel, clock).unwrap_or(
        ColdCompletion {
            status: CompletionStatus::Undecided,
            resume_basis: None,
        },
    )
}

/// [`solve_exact_completion_resumable`] that fails when an engine invariant breaks.
pub fn try_solve_exact_completion_resumable(
    request: &CompletionRequest<'_>,
    budget: CompletionBudget,
    warm: Option<&ColdCompletionBasis>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<ColdCompletion, invariant::Error> {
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

    Ok(ColdCompletion {
        status: status?,
        resume_basis,
    })
}

/// Work and pivot caps of one reduced-LP completion.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct CompletionBudget {
    /// Deterministic work cap for the completion attempt.
    pub work_cap: clock::QuantizedCap,
    /// Simplex pivot limit for the completion attempt.
    pub pivot_cap: u32,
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
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<CompletionStatus, invariant::Error> {
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(CompletionStatus::Undecided);
    }

    let km = request.model;
    if request.objective_slot > 0 && request.objective_slot >= km.levels().len() {
        return Ok(CompletionStatus::Undecided);
    }
    clock.record_scan(
        km.num_cols()
            .saturating_add(request.fixed.len())
            .div_ceil(16)
            .max(1),
    );
    let fixing = match Fixing::new(km, request.fixed) {
        Ok(fixing) => fixing,
        Err(status) => return Ok(status),
    };
    if fixing.cont_cols.is_empty() {
        return Ok(verify_fixed_point(km, &fixing, clock));
    }

    let (reduced_rows, row_scan_ops) = match attempt::reduce_rows(km, &fixing) {
        Ok(reduced) => reduced,
        Err(status) => return Ok(status),
    };
    clock.record_scan(row_scan_ops.div_ceil(8).max(1));

    if fixing.costs_nothing(km.level_terms(request.objective_slot))
        && let Some(values) = try_zero_point(km, &fixing, &reduced_rows, clock)?
    {
        return Ok(CompletionStatus::OptimalExact { values });
    }
    if clock.is_frame_expired() {
        return Ok(CompletionStatus::Undecided);
    }

    let Some(reduced) = ReducedModel::build(request, &fixing, &reduced_rows) else {
        return Ok(CompletionStatus::Undecided);
    };
    clock.record_scan(
        fixing
            .cont_cols
            .len()
            .saturating_add(reduced.nnz)
            .div_ceil(8)
            .max(1),
    );
    if clock.is_frame_expired() {
        return Ok(CompletionStatus::Undecided);
    }

    // The same fixing rebuilds the same reduced LP; a resumed run reuses the built one, which
    // its basis is bound to.
    let sm = match warm {
        Some(basis) => Arc::clone(&basis.model),
        None => Arc::new(reduced.builder.build()),
    };
    let mut primary_pol = request.policy.to_simplex_policy();
    primary_pol.dispatch.crash = simplex_policy::Crash::Auto;
    primary_pol.bound = simplex_policy::BoundEvaluationPolicy::SteeringOnly;

    let attempt_ctx = CompletionAttemptCtx {
        km,
        sm: &sm,
        fixing: &fixing,
        reduced_rows: &reduced_rows,
        s_cols: &reduced.cols,
        solve_pivots: budget
            .pivot_cap
            .min(request.policy.max_node_pivots.get())
            .max(1),
        start_sub: clock.spent_sub_ticks(),
        budget,
    };

    let (first_status, retry) =
        attempt::run_completion_attempt(&attempt_ctx, primary_pol, warm, resume, cancel, clock)?;
    if retry == attempt::RetryPolicy::RetryStrict
        && !clock::CancelToken::any_cancelled(cancel)
        && !clock.is_frame_expired()
    {
        let mut strict_pol = primary_pol;
        strict_pol.dispatch.crash = simplex_policy::Crash::Off;
        strict_pol.perturbation.mode = simplex_policy::Perturbation::Off;
        strict_pol.numerical.feasibility.primal = 1.0e-12;
        strict_pol.numerical.feasibility.dual = 1.0e-12;

        let (second_status, _) =
            attempt::run_completion_attempt(&attempt_ctx, strict_pol, None, resume, cancel, clock)?;
        return Ok(second_status);
    }

    Ok(first_status)
}

/// Columns split into fixed values and the continuous columns left to the reduced LP.
pub(super) struct Fixing {
    /// Fixed value of every model column.
    fixed_vals: Vec<Option<i64>>,
    /// Model slot of every continuous column.
    pub(super) cont_cols: Vec<usize>,
    /// Continuous index of every unfixed model column.
    col_to_cont: Vec<Option<usize>>,
}

impl Fixing {
    /// Fails with the completion status when the fixing itself settles the request.
    fn new(
        km: &model::Model,
        fixed: &[(problem::column::Id, i64)],
    ) -> Result<Self, CompletionStatus> {
        let mut fixed_vals: Vec<Option<i64>> = vec![None; km.num_cols()];
        for &(col, val) in fixed {
            let Some(slot) = fixed_vals.get_mut(col.slot()) else {
                return Err(CompletionStatus::Undecided);
            };
            if slot.is_some_and(|prev| prev != val) {
                return Err(CompletionStatus::Infeasible);
            }
            *slot = Some(val);
        }

        let mut cont_cols: Vec<usize> = Vec::new();
        let mut col_to_cont: Vec<Option<usize>> = vec![None; km.num_cols()];
        for (slot, (spec, &fixed)) in km.columns().iter().zip(&fixed_vals).enumerate() {
            let (lo, hi) = (spec.lower.finite(), spec.upper.finite());
            let empty = lo.zip(hi).is_some_and(|(lo, hi)| lo > hi);
            let outside =
                fixed.is_some_and(|v| lo.is_some_and(|lo| v < lo) || hi.is_some_and(|hi| v > hi));
            if empty || outside {
                return Err(CompletionStatus::Infeasible);
            }
            if fixed.is_none() {
                if let Some(cell) = col_to_cont.get_mut(slot) {
                    *cell = Some(cont_cols.len());
                }
                cont_cols.push(slot);
            }
        }
        Ok(Self {
            fixed_vals,
            cont_cols,
            col_to_cont,
        })
    }

    fn fixed(&self, col: problem::column::Id) -> Option<i64> {
        self.fixed_vals.get(col.slot()).copied().flatten()
    }

    fn cont_index(&self, col: problem::column::Id) -> Option<usize> {
        self.col_to_cont.get(col.slot()).copied().flatten()
    }

    /// Whether every continuous column has zero combined cost over `terms`.
    fn costs_nothing(&self, terms: &[model::CsrTerm]) -> bool {
        let mut costs = vec![0_i128; self.cont_cols.len()];
        for term in terms {
            let Some(cost) = self
                .cont_index(term.column)
                .and_then(|c_idx| costs.get_mut(c_idx))
            else {
                continue;
            };
            match cost.checked_add(i128::from(term.coeff)) {
                Some(next) => *cost = next,
                None => return false,
            }
        }
        costs.iter().all(|&c| c == 0)
    }

    /// Full assignment taking continuous values from `cont_value`, or `None` when one is missing.
    fn assemble(
        &self,
        mut cont_value: impl FnMut(usize) -> Option<number::Rational>,
    ) -> Option<Vec<number::Rational>> {
        self.fixed_vals
            .iter()
            .zip(&self.col_to_cont)
            .map(|(&fixed, &c_idx)| match fixed {
                Some(v) => Some(integer_rational(v)),
                None => cont_value(c_idx?),
            })
            .collect()
    }
}

pub(super) fn integer_rational(v: i64) -> number::Rational {
    number::Rational::from_value(value::Value::from_i128(i128::from(v)))
}

/// Settles a request that fixes every column.
fn verify_fixed_point(
    km: &model::Model,
    fixing: &Fixing,
    clock: &mut clock::DetClock,
) -> CompletionStatus {
    let values = fixing
        .fixed_vals
        .iter()
        .map(|v| integer_rational(v.unwrap_or(0)))
        .collect::<Vec<_>>();
    clock.record_scan(km.total_nnz().div_ceil(8).max(1));
    match verify::verify_exact_rational_candidate(km, &values, clock) {
        Ok(()) => CompletionStatus::OptimalExact { values },
        Err(verify::VerifyError::RationalCandidateInvalid) => CompletionStatus::Infeasible,
        Err(_) => CompletionStatus::Undecided,
    }
}

/// Tries the continuous point nearest zero, which is optimal when no continuous column costs
/// anything.
fn try_zero_point(
    km: &model::Model,
    fixing: &Fixing,
    reduced_rows: &[ReducedRow],
    clock: &mut clock::DetClock,
) -> Result<Option<Vec<number::Rational>>, invariant::Error> {
    let point = attempt::zero_continuous_candidate(km, &fixing.cont_cols);
    if !attempt::reduced_rows_satisfied_by_i64(reduced_rows, &point)? {
        return Ok(None);
    }
    let Some(values) = fixing.assemble(|c_idx| point.get(c_idx).copied().map(integer_rational))
    else {
        return Ok(None);
    };
    clock.record_scan(km.total_nnz().div_ceil(8).max(1));
    let verified = verify::verify_exact_rational_candidate(km, &values, clock).is_ok()
        && verify_indicators_and_cardinalities_exact(km, &values, clock);
    Ok(verified.then_some(values))
}

/// Simplex model over the continuous columns, ready to build.
struct ReducedModel {
    builder: simplex_model::builder::Builder<simplex_model::builder::Objectives>,
    cols: Vec<simplex_model::column::Id>,
    nnz: usize,
}

impl ReducedModel {
    fn build(
        request: &CompletionRequest<'_>,
        fixing: &Fixing,
        reduced_rows: &[ReducedRow],
    ) -> Option<Self> {
        let km = request.model;
        let role = |side: domain::Endpoint| {
            if side.is_free() {
                simplex_model::column::SideRole::Steering
            } else {
                simplex_model::column::SideRole::Owned
            }
        };
        let mut columns = simplex_model::builder::Builder::new();
        let mut cols = Vec::with_capacity(fixing.cont_cols.len());
        for &orig_slot in &fixing.cont_cols {
            let spec = km.columns().get(orig_slot)?;
            let bounds = domain::Bounds::steered(spec.lower, spec.upper).ok()?;
            let steering = simplex_model::column::Steering::of(role(spec.lower), role(spec.upper));
            cols.push(columns.steered(bounds, steering).ok()?);
        }

        let costs = km
            .level_terms(request.objective_slot)
            .iter()
            .filter_map(|t| {
                let &sid = cols.get(fixing.cont_index(t.column)?)?;
                Some((sid, t.coeff))
            });
        let costs = simplex_model::term::Terms::from_values(costs).ok()?;
        let (mut builder, _) = columns.objective(costs).ok()?;

        let mut nnz = 0_usize;
        for row in reduced_rows {
            let pairs = row
                .terms
                .iter()
                .filter_map(|&(c_idx, c)| cols.get(c_idx).map(|&sid| (sid, c)));
            let terms = simplex_model::term::Terms::from_values(pairs).ok()?;
            if terms.is_empty() {
                continue;
            }
            nnz = nnz.saturating_add(row.terms.len());
            builder.row(terms, row.range).ok()?;
        }
        Some(Self { builder, cols, nnz })
    }
}

pub(super) struct CompletionAttemptCtx<'a> {
    pub(super) km: &'a model::Model,
    sm: &'a Arc<simplex_model::Model>,
    pub(super) fixing: &'a Fixing,
    pub(super) reduced_rows: &'a [ReducedRow],
    pub(super) s_cols: &'a [simplex_model::column::Id],
    solve_pivots: u32,
    start_sub: u64,
    budget: CompletionBudget,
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
        clock.record(clock::CounterFamily::Propagation, util::sat_u64(touched));
    }

    verify::check_indicators_and_cardinalities_exact(km, values).valid
}

#[cfg(test)]
mod tests;
