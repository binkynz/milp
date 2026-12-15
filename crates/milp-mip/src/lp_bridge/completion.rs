//! Exact continuous LP completion via Dixon/Markowitz rational reconstruction
//! and non-dropping auxiliary LP settlement synchronization.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero as _;

use milp_core::{clock, domain, problem};
use milp_exact::{linear, number, value};
use milp_simplex::{
    model as simplex_model, policy as simplex_policy, session as simplex_session, solve,
};

use crate::kernel::model;
use crate::lp_bridge::{basis, session, verify};
use crate::policy;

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

/// Certifies the vertex of `lp`'s current basis as an exact candidate when it is integral on
/// every integer column of `km`.
///
/// This is the acceptance path for an LP-integral search node: the node LP's own basis is
/// optimal for the continuous subproblem with the integer columns held at their vertex values,
/// so its exact vertex is the completion and no second LP is built or solved. The vertex is
/// reconstructed exactly from the basis by solving its tight rows, checked
/// for exact integrality, and then verified against every bound, linear row, indicator, and
/// cardinality of `km`. Every step is charged to `clock` in proportion to the columns, rows,
/// and nonzeros it touches; the exact solve is bounded by the policy `node_work_cap`.
///
/// Returns [`CompletionStatus::Undecided`] when the basis vertex is not exactly integral or does
/// not verify (for example when float rounding placed an integer column a hair off its value),
/// leaving the caller free to fall back to a fixed-integer re-solve.
#[must_use]
pub fn certify_lp_vertex(
    lp: &session::LpSession,
    km: &model::Model,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> CompletionStatus {
    certify_lp_vertex_within(lp, km, lp.policy().node_work_cap, cancel, clock)
}

/// [`certify_lp_vertex`] with the exact solve bounded by `work` instead of the policy
/// `node_work_cap`, for callers whose LP is the whole solve rather than one node.
pub(crate) fn certify_lp_vertex_within(
    lp: &session::LpSession,
    km: &model::Model,
    work: policy::DetBudget,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> CompletionStatus {
    let factor_rate = u64::from(clock.weights().rate(clock::CounterFamily::Factorisation)).max(1);
    let factor_limit = linear::Limit::Steps((work.sub_ticks() / factor_rate).max(1));
    let Some(values) = lp.exact_primal_vertex(km, factor_limit, cancel, clock) else {
        return CompletionStatus::Undecided;
    };
    let integral = km.columns().iter().zip(values.iter()).all(|(spec, q)| {
        spec.integrality != problem::column::Integrality::Integer || q.is_integer()
    });
    if !integral {
        return CompletionStatus::Undecided;
    }
    match verify::verify_exact_rational_candidate(km, &values, clock) {
        Ok(()) if verify_indicators_and_cardinalities_exact(km, &values, clock) => {
            CompletionStatus::OptimalExact { values }
        }
        Ok(()) | Err(_) => CompletionStatus::Undecided,
    }
}

/// Optional cutoff target passed to [`complete_on_working_lp_with_cutoff`] so fixed-integer
/// completion exits early when dual bounds prove no better solution exists in the subproblem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompletionCutoff<'a> {
    /// Conservative integer cutoff on the un-offset active objective (`LpRequest::cutoff`).
    pub(crate) lp_cutoff: Option<i64>,
    /// Canonical objective upper bound (`incumbent_bound` with problem offset already applied).
    pub(crate) canonical_bound: &'a number::Rational,
    /// Constant problem objective offset added to raw LP safe bounds before comparison.
    pub(crate) offset: i128,
    /// True when exact ties at `canonical_bound` also dominate (last level with empty tie list).
    pub(crate) ties_prune: bool,
}

impl CompletionCutoff<'_> {
    #[must_use]
    pub(crate) fn dominates_raw_lp_bound(&self, raw_lp_bound: &number::Rational) -> bool {
        let shifted = raw_lp_bound.clone() + number::Rational::from(self.offset);
        if shifted > *self.canonical_bound {
            return true;
        }
        self.ties_prune && shifted == *self.canonical_bound
    }
}

/// Configuration options for [`complete_on_working_lp_with_cutoff`].
#[derive(Clone, Copy)]
pub(crate) struct WorkingCompletionOptions<'a> {
    /// Deterministic work cap for the restore-bounded completion frame.
    pub(crate) work: policy::DetBudget,
    /// Optional saved basis from an earlier budget-stopped completion attempt.
    pub(crate) warm: Option<&'a basis::BasisState>,
    /// Optional objective cutoff enabling early dominance pruning before vertex certification.
    pub(crate) cutoff: Option<&'a CompletionCutoff<'a>>,
}

/// Result of a fixed-integer completion run on the working LP by
/// [`complete_on_working_lp`] or [`complete_on_working_lp_with_cutoff`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct WorkingCompletion {
    /// Exact completion verdict.
    pub(crate) status: CompletionStatus,
    /// Basis reached when the fixed-integer LP stopped on its work or pivot budget, so a later
    /// attempt resumes from it instead of restarting from the node basis.
    pub(crate) resume_basis: Option<basis::BasisState>,
    /// True when the fixed-integer LP hit a safe objective cutoff or extracted a safe dual
    /// lower bound already dominated by the caller's cutoff target before vertex certification.
    pub(crate) cutoff_dominated: bool,
}

impl WorkingCompletion {
    const fn undecided() -> Self {
        Self {
            status: CompletionStatus::Undecided,
            resume_basis: None,
            cutoff_dominated: false,
        }
    }
}

/// Completes the continuous columns for the integer assignment `fixed` on the existing working
/// LP `lp`, warm-started from its current basis (or from `warm` when an earlier attempt left a
/// resumable completion basis).
///
/// The integer columns are fixed by tightening their live bounds on the reversible trail, the
/// working LP is re-solved with dual simplex under the policy node pivot cap, and the resulting
/// basis vertex is certified exactly by [`certify_lp_vertex`]. All work (bound scans, pivots,
/// exact reconstruction, and restoring the session) is charged to `clock` inside a frame capped
/// by `work` and nested in the caller's frame; the re-solve stops short of the frame by the
/// priced restore, so a stopped attempt overruns `work` by at most one simplex poll. On return
/// the trail is rewound and the pre-call basis restored from a hot-start hold, and the cached
/// reduced costs of the node solve are put back, so the session is left as the caller handed it
/// over. The session's hold slot is single: callers must not keep a hold of their own across
/// this call.
///
/// When the re-solve stops on its budget the reached basis is returned in
/// [`WorkingCompletion::resume_basis`]; a numerical stop or an unverifiable vertex yields
/// [`CompletionStatus::Undecided`] without a resume basis.
pub(crate) fn complete_on_working_lp(
    lp: &mut session::LpSession,
    km: &model::Model,
    fixed: &[(problem::column::Id, i64)],
    work: policy::DetBudget,
    warm: Option<&basis::BasisState>,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> Result<WorkingCompletion, session::SessionError> {
    complete_on_working_lp_with_cutoff(
        lp,
        km,
        fixed,
        WorkingCompletionOptions {
            work,
            warm,
            cutoff: None,
        },
        cancel,
        clock,
    )
}

/// Variant of [`complete_on_working_lp`] that accepts an optional [`CompletionCutoff`], exiting
/// early with [`WorkingCompletion::cutoff_dominated`] before vertex certification when dual
/// bounds prove the fixed-integer subproblem cannot beat the incumbent.
pub(crate) fn complete_on_working_lp_with_cutoff(
    lp: &mut session::LpSession,
    km: &model::Model,
    fixed: &[(problem::column::Id, i64)],
    options: WorkingCompletionOptions<'_>,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> Result<WorkingCompletion, session::SessionError> {
    if clock::CancelToken::flag_cancelled(cancel) {
        return Ok(WorkingCompletion::undecided());
    }
    let mut frame = clock.push_frame(options.work.as_cap());
    let clk = frame.clock_mut();
    let hold = lp.hold();
    let restore_sub = lp.restore_charge_sub_ticks(clk.weights());
    let mark = lp.mark();
    let saved_reduced_costs = lp.take_reduced_costs();
    let attempt = fix_and_resolve(
        lp,
        km,
        fixed,
        FixResolveOptions {
            warm: options.warm,
            cutoff: options.cutoff,
            restore_sub,
        },
        cancel,
        clk,
    );

    lp.undo(mark)?;
    lp.resume(&hold)?;
    lp.restore_reduced_costs(saved_reduced_costs);
    lp.settle_owed(clk);
    let _ = frame.finish();

    attempt
}

struct FixResolveOptions<'a> {
    warm: Option<&'a basis::BasisState>,
    cutoff: Option<&'a CompletionCutoff<'a>>,
    restore_sub: u64,
}

fn fix_and_resolve(
    lp: &mut session::LpSession,
    km: &model::Model,
    fixed: &[(problem::column::Id, i64)],
    options: FixResolveOptions<'_>,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> Result<WorkingCompletion, session::SessionError> {
    if let Some(state) = options.warm {
        // A stale or incompatible saved basis only costs warmth: the current basis stays loaded.
        let _ = lp.load_basis_or_adapt(state);
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(fixed.len().saturating_mul(2).max(1)).unwrap_or(u64::MAX),
    );
    for &(col, value) in fixed {
        let Some(live) = lp.column_bounds(col) else {
            return Ok(WorkingCompletion::undecided());
        };
        if value < live.lower() || value > live.upper() {
            return Ok(WorkingCompletion {
                status: CompletionStatus::Infeasible,
                resume_basis: None,
                cutoff_dominated: false,
            });
        }
        if live.lower() < value {
            let _ = lp.tighten_column(col, domain::Side::Lower, value)?;
        }
        if live.upper() > value {
            let _ = lp.tighten_column(col, domain::Side::Upper, value)?;
        }
    }
    // The hold and load copies are owed now; the re-solve gets what the frame has left after
    // them and the priced restore.
    lp.settle_owed(clock);
    let solve_sub = clock
        .frame_budget_remaining_sub_ticks()
        .unwrap_or(u64::MAX)
        .saturating_sub(options.restore_sub);
    let lp_policy = lp.policy();
    let (bound_mode, lp_cutoff) = match options.cutoff {
        Some(cutoff) => (policy::BoundEvalMode::Direct, cutoff.lp_cutoff),
        None => (policy::BoundEvalMode::SteeringOnly, None),
    };
    let request = session::LpRequest::from_policy(&lp_policy)
        .with_budget(
            lp_policy.max_node_pivots,
            policy::DetBudget::from_sub_ticks(solve_sub),
        )
        .with_bound_mode(bound_mode)
        .with_cutoff(lp_cutoff)
        .with_capture_primal(policy::Switch::Off);
    let outcome = {
        let mut solve_frame = clock.push_frame_sub_ticks(solve_sub);
        lp.solve(request, cancel, solve_frame.clock_mut())?
    };
    match outcome {
        session::LpOutcome::Cutoff { .. } => Ok(WorkingCompletion {
            status: CompletionStatus::Undecided,
            resume_basis: None,
            cutoff_dominated: true,
        }),
        session::LpOutcome::Optimal { safe_bound, .. } => {
            if let (Some(cutoff), Some(sb)) = (options.cutoff, safe_bound)
                && cutoff.dominates_raw_lp_bound(&number::Rational::from_value(sb.value()))
            {
                return Ok(WorkingCompletion {
                    status: CompletionStatus::Undecided,
                    resume_basis: None,
                    cutoff_dominated: true,
                });
            }
            Ok(WorkingCompletion {
                status: certify_lp_vertex(lp, km, cancel, clock),
                resume_basis: None,
                cutoff_dominated: false,
            })
        }
        session::LpOutcome::Infeasible { verified: true, .. } => Ok(WorkingCompletion {
            status: CompletionStatus::Infeasible,
            resume_basis: None,
            cutoff_dominated: false,
        }),
        outcome @ session::LpOutcome::Unsolved { .. } if outcome.is_budget_pause() => {
            Ok(WorkingCompletion {
                status: CompletionStatus::Undecided,
                resume_basis: Some(lp.capture_basis(basis::CaptureWeights::Include)),
                cutoff_dominated: false,
            })
        }
        session::LpOutcome::Infeasible { .. } | session::LpOutcome::Unsolved { .. } => {
            Ok(WorkingCompletion::undecided())
        }
    }
}

/// Work and pivot caps of one reduced-LP completion.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct CompletionBudget {
    pub(crate) work_cap: clock::QuantizedCap,
    pub(crate) pivot_cap: u32,
}

struct ReducedRow {
    terms: Vec<(usize, i64)>,
    range: domain::Range,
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

struct CompletionAttemptCtx<'a> {
    km: &'a model::Model,
    sm: &'a Arc<simplex_model::Model>,
    cont_cols: &'a [usize],
    col_to_cont: &'a [Option<usize>],
    fixed_vals: &'a [Option<i64>],
    reduced_rows: &'a [ReducedRow],
    s_cols: &'a [simplex_model::column::Id],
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
    let Some(cont_rationals) =
        reconstruct_basis_rationals(ctx, &basis_snap, dixon_limit, cancel, clock)
    else {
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

fn verify_indicators_and_cardinalities_exact(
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

/// Result of synchronizing primary LP settlement against an optional already
/// settled auxiliary relaxation outcome.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum SettleDecision {
    /// Primary LP reached a proven optimum.
    PrimaryOptimal {
        /// Floating-point objective value.
        objective_approx: f64,
        /// Exact safe dual bound if reconstructed.
        safe_bound: Option<milp_simplex::bound::Safe>,
        /// Primary basis snapshot.
        basis: basis::BasisState,
    },
    /// Primary LP proved dual infeasibility.
    PrimaryInfeasible {
        /// Exact Farkas proof check verdict.
        verified: bool,
    },
    /// Primary LP proved an exact objective cutoff exceedence.
    PrimaryCutoff {
        /// Safe lower bound witnessing cutoff.
        safe_bound: milp_simplex::bound::Safe,
    },
    /// Primary settle exhausted partial pivots/work without finishing, so the
    /// settled [`basis::AuxSettlement`] was preserved without dropping optimality.
    AdoptedAux(basis::AuxSettlement),
    /// Neither primary settle nor any valid auxiliary settlement closed cleanly.
    Unsolved(solve::Cause),
}

/// Synchronizes a settled auxiliary LP result onto `primary`, preserving the
/// proven auxiliary outcome cleanly whenever primary settle exhausts its budget
/// (`Unsolved`) rather than dropping settled work.
pub fn settle_primary_or_adopt_aux(
    primary: &mut session::LpSession,
    settle_pivots: policy::PositiveCount,
    settle_work: policy::DetBudget,
    aux: Option<basis::AuxSettlement>,
    adopt_policy: policy::Switch,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> Result<SettleDecision, session::SessionError> {
    if let Some(ref settled) = aux {
        let _ = primary.load_basis(&settled.basis);
    }

    let req = session::LpRequest::from_policy(&primary.policy())
        .with_budget(settle_pivots, settle_work)
        .with_bound_mode(policy::BoundEvalMode::Direct);
    let outcome = primary.solve(req, cancel, clock)?;

    match outcome {
        session::LpOutcome::Optimal {
            objective_approx,
            safe_bound,
            ..
        } => {
            let b = primary.capture_basis(basis::CaptureWeights::Include);
            Ok(SettleDecision::PrimaryOptimal {
                objective_approx,
                safe_bound,
                basis: b,
            })
        }
        session::LpOutcome::Infeasible { verified, .. } => {
            Ok(SettleDecision::PrimaryInfeasible { verified })
        }
        session::LpOutcome::Cutoff { safe_bound } => {
            Ok(SettleDecision::PrimaryCutoff { safe_bound })
        }
        session::LpOutcome::Unsolved { cause, .. } => {
            if let Some(settled) = aux
                && adopt_policy.is_on()
                && !matches!(cause, solve::Cause::Cancelled)
            {
                return Ok(SettleDecision::AdoptedAux(settled));
            }

            Ok(SettleDecision::Unsolved(cause))
        }
    }
}

fn reconstruct_basis_rationals(
    ctx: &CompletionAttemptCtx<'_>,
    basis_snap: &simplex_session::snapshot::Snapshot,
    dixon_limit: linear::Limit,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> Option<Vec<number::Rational>> {
    let km = ctx.km;
    let cont_cols = ctx.cont_cols;
    let reduced_rows = ctx.reduced_rows;
    let s_cols = ctx.s_cols;
    let mut fixed: Vec<Option<i64>> = Vec::with_capacity(cont_cols.len());
    let mut basic_slot: Vec<Option<usize>> = vec![None; cont_cols.len()];
    let mut basic_cols: Vec<usize> = Vec::new();

    for (c_idx, (&orig_slot, &sid)) in cont_cols.iter().zip(s_cols.iter()).enumerate() {
        let spec = km.columns().get(orig_slot)?;
        let st = basis_snap.status(sid)?;
        let val = match st {
            simplex_session::snapshot::Status::Basic => {
                let b_idx = basic_cols.len();
                if let Some(slot) = basic_slot.get_mut(c_idx) {
                    *slot = Some(b_idx);
                }
                basic_cols.push(c_idx);
                None
            }
            simplex_session::snapshot::Status::Lower => match spec.lower {
                domain::Endpoint::Finite(v) => Some(v),
                domain::Endpoint::Free => {
                    if spec.upper.is_free() {
                        Some(0)
                    } else {
                        None
                    }
                }
            },
            simplex_session::snapshot::Status::Upper => match spec.upper {
                domain::Endpoint::Finite(v) => Some(v),
                domain::Endpoint::Free => {
                    if spec.lower.is_free() {
                        Some(0)
                    } else {
                        None
                    }
                }
            },
        };
        if st != simplex_session::snapshot::Status::Basic && val.is_none() {
            return None;
        }
        fixed.push(val);
    }

    let mut system = session::DirectLinearSystem::with_capacity(basic_cols.len());
    let mut row_terms: Vec<(usize, i64)> = Vec::new();
    for (r_idx, r) in reduced_rows.iter().enumerate() {
        let Ok(raw_r_u32) = u32::try_from(r_idx) else {
            return None;
        };
        let Some(row_st) = basis_snap.row_status_at(raw_r_u32) else {
            continue;
        };
        if row_st == simplex_session::snapshot::Status::Basic {
            continue;
        }
        let (lo, hi) = clipped_row_bounds(&r.terms, km, cont_cols, r.range);
        let rhs_i128 = match row_st {
            simplex_session::snapshot::Status::Lower => lo?,
            simplex_session::snapshot::Status::Upper => hi?,
            simplex_session::snapshot::Status::Basic => return None,
        };
        let mut rhs = session::RhsAcc::new(rhs_i128);
        row_terms.clear();
        for &(c_idx, coeff) in &r.terms {
            match fixed.get(c_idx).copied().flatten() {
                Some(fv) => rhs.sub_prod(coeff, fv),
                None => {
                    let b_idx = basic_slot.get(c_idx).copied().flatten()?;
                    row_terms.push((b_idx, coeff));
                }
            }
        }
        system.push_row(&row_terms, rhs.into_bigint());
    }

    if basic_cols.is_empty() && system.row_count() == 0 {
        let vals = fixed
            .into_iter()
            .map(|v| {
                number::Rational::from_value(value::Value::from_i128(i128::from(v.unwrap_or(0))))
            })
            .collect();
        return Some(vals);
    }

    if system.row_count() < basic_cols.len() {
        return None;
    }

    let eq_nnz = system.nnz();
    let base_ops = u64::try_from(basic_cols.len().saturating_add(eq_nnz))
        .unwrap_or(u64::MAX)
        .max(1);
    let record_failure = |clock: &mut clock::DetClock| {
        let fallback_ops = match dixon_limit {
            linear::Limit::Steps(cap) => base_ops.min(cap).max(1),
            linear::Limit::Unlimited | _ => base_ops,
        };
        clock.record(clock::CounterFamily::Factorisation, fallback_ops);
    };
    let record_success = |clock: &mut clock::DetClock, markowitz_ops: u64, common_den: &BigInt| {
        let lift_steps = (common_den.bits() / 60).max(1);
        let dixon_ops = lift_steps.saturating_mul(base_ops);
        clock.record(
            clock::CounterFamily::Factorisation,
            markowitz_ops.max(dixon_ops),
        );
    };

    let mut out = Vec::with_capacity(cont_cols.len());
    if system.row_count() == basic_cols.len() {
        let Some(solved) = system.solve(
            basic_cols.len(),
            linear::DixonPolicy::AlwaysFirst,
            dixon_limit,
            cancel,
        ) else {
            record_failure(clock);
            return None;
        };
        let (numerators, common_den) = solved.solution;
        record_success(clock, solved.markowitz_ops, &common_den);
        if common_den.is_zero() || numerators.len() != basic_cols.len() {
            return None;
        }
        let mut numer_iter = numerators.into_iter().enumerate();
        for (c_idx, &mv) in fixed.iter().enumerate() {
            match mv {
                Some(v) => out.push(number::Rational::from_value(value::Value::from_i128(
                    i128::from(v),
                ))),
                None => {
                    let b_idx = basic_slot.get(c_idx).copied().flatten()?;
                    let (expected_idx, numer) = numer_iter.next()?;
                    debug_assert_eq!(expected_idx, b_idx);
                    out.push(session::rational_from_scaled_numerator(numer, &common_den)?);
                }
            }
        }
    } else {
        let eqs = system.into_rational_equations();
        let Some(solved) = linear::solve_rational_scaled_with(
            eqs,
            linear::DixonPolicy::AlwaysFirst,
            dixon_limit,
            cancel,
        ) else {
            record_failure(clock);
            return None;
        };
        let (numer_map, common_den) = solved.solution;
        record_success(clock, solved.markowitz_ops, &common_den);
        if common_den.is_zero() {
            return None;
        }
        for (c_idx, &mv) in fixed.iter().enumerate() {
            match mv {
                Some(v) => out.push(number::Rational::from_value(value::Value::from_i128(
                    i128::from(v),
                ))),
                None => {
                    let b_idx = basic_slot.get(c_idx).copied().flatten()?;
                    let numer = numer_map.get(&b_idx)?.clone();
                    out.push(session::rational_from_scaled_numerator(numer, &common_den)?);
                }
            }
        }
    }

    Some(out)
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
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{self, builder, column, constraint, objective, scalar};
    use milp_exact::number;

    use crate::kernel::model;
    use crate::lp_bridge::{basis, completion, session};
    use crate::policy;

    #[test]
    fn exact_completion_recovers_fractional_continuous_optimum_and_charges_its_work() {
        let mut mb = builder::Builder::new();
        let x_int = mb.add_binary().unwrap();
        let y_cont = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        // When x_int = 1, 2*y_cont >= 3 - x_int = 2 => y_cont = 1 (actually 3*y_cont >= 2 => y_cont = 2/3)
        mb.add_linear_domain(
            vec![(x_int, 1), (y_cont, 3)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x_int, 1), (y_cont, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = completion::CompletionRequest {
            model: &km,
            fixed: &[(x_int, 1)],
            objective_slot: 0,
            policy: &lp_pol,
        };
        let status = completion::solve_exact_completion(&req, None, &mut clk);
        assert!(clk.spent_sub_ticks() > 0);
        match status {
            completion::CompletionStatus::OptimalExact { values } => {
                // 3 * y_cont >= 2 => y_cont = 2/3
                assert_eq!(values.len(), 2);
                let expected = number::Rational::new(2, 3).unwrap();
                assert_eq!(values.get(1), Some(&expected));
            }
            other => panic!("expected OptimalExact, got {other:?}"),
        }
    }

    #[test]
    fn settle_primary_never_drops_settled_aux_optimal_on_primary_budget_exhaustion() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 2), (x1, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut aux_sess = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut primary_sess = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

        let aux_req = session::LpRequest::from_policy(&lp_pol);
        let aux_out = aux_sess.solve(aux_req, None, &mut clk).unwrap();
        let aux_settlement = aux_sess
            .build_aux_settlement(&aux_out, clk.spent_sub_ticks())
            .unwrap();

        // Force zero work cap (`DetBudget::ZERO`) on primary settle to simulate partial budget stop.
        let decision = completion::settle_primary_or_adopt_aux(
            &mut primary_sess,
            policy::PositiveCount::const_new(1),
            policy::DetBudget::ZERO,
            Some(aux_settlement.clone()),
            policy::Switch::On,
            None,
            &mut clk,
        )
        .unwrap();

        match decision {
            completion::SettleDecision::AdoptedAux(adopted) => {
                assert_eq!(adopted.outcome, aux_settlement.outcome);
                assert!(matches!(
                    adopted.outcome,
                    basis::SettledOutcome::Optimal { .. }
                ));
            }
            completion::SettleDecision::PrimaryOptimal { .. } => {
                // If warm-started basis immediately solved in 0 work, PrimaryOptimal is also sound.
            }
            other => panic!("expected AdoptedAux (or immediate PrimaryOptimal), got {other:?}"),
        }
    }

    #[test]
    fn metered_completion_charges_clock_and_uses_feasibility_fast_path() {
        let mut mb = builder::Builder::new();
        let x_int = mb.add_binary().unwrap();
        let z_cont = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x_int, 2), (z_cont, -1)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        // Zero cost on z_cont -> FeasibilityOnly fast path when x_int=0 (z=0 is feasible).
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x_int, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob_zero_cost = mb.build().unwrap();
        let km_zero = model::Model::from_problem(&prob_zero_cost).unwrap();
        let lp_pol = policy::LpBridgePolicy::default();

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let fixed_zero = [(x_int, 0)];
        let req_zero = completion::CompletionRequest::new(&km_zero, &fixed_zero, &lp_pol);
        let status_zero = completion::solve_exact_completion_metered(
            &req_zero,
            clock::QuantizedCap::from_ticks(64),
            1_024,
            None,
            &mut clk,
        );
        assert!(matches!(
            status_zero,
            completion::CompletionStatus::OptimalExact { .. }
        ));
        assert!(clk.spent_sub_ticks() > 0);
        assert_eq!(clk.family_count(clock::CounterFamily::Engine), 0);

        // Now give continuous column nonzero cost so simplex LP completion runs and charges Engine/Factorisation.
        let mut mb2 = builder::Builder::new();
        let x2 = mb2.add_binary().unwrap();
        let y2 = mb2
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb2.add_linear_domain(
            vec![(x2, 1), (y2, 3)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb2.add_level(
            objective::Sense::Minimize,
            vec![(x2, 1), (y2, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob_priced = mb2.build().unwrap();
        let km_priced = model::Model::from_problem(&prob_priced).unwrap();
        let mut clk2 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let fixed_priced = [(x2, 1)];
        let req_priced = completion::CompletionRequest::new(&km_priced, &fixed_priced, &lp_pol);
        let status_priced = completion::solve_exact_completion_metered(
            &req_priced,
            clock::QuantizedCap::from_ticks(64),
            1_024,
            None,
            &mut clk2,
        );
        let expected = number::Rational::new(2, 3).unwrap();
        match status_priced {
            completion::CompletionStatus::OptimalExact { values } => {
                assert_eq!(values.get(1), Some(&expected));
            }
            other => panic!("expected OptimalExact, got {other:?}"),
        }
        assert!(clk2.spent_sub_ticks() > 0);
        assert!(
            clk2.family_count(clock::CounterFamily::Engine) > 0
                || clk2.family_count(clock::CounterFamily::Factorisation) > 0
        );
    }

    #[test]
    fn feasibility_only_fast_path_falls_through_to_simplex_when_zero_point_is_infeasible() {
        let mut mb = builder::Builder::new();
        let x_int = mb.add_binary().unwrap();
        let z_cont = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        // Zero-cost continuous variable must still solve via simplex when z=0 is infeasible (z >= 3).
        mb.add_linear_domain(
            vec![(x_int, 1), (z_cont, 2)],
            domain::Range::AtLeast(6),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x_int, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        let lp_pol = policy::LpBridgePolicy::default();

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let fixed = [(x_int, 1)];
        let req = completion::CompletionRequest::new(&km, &fixed, &lp_pol);
        let status = completion::solve_exact_completion_metered(
            &req,
            clock::QuantizedCap::from_ticks(64),
            1_024,
            None,
            &mut clk,
        );
        match status {
            completion::CompletionStatus::OptimalExact { values } => {
                // 2 * z_cont >= 5 => z_cont = 5/2.
                assert_eq!(values.get(1), Some(&number::Rational::new(5, 2).unwrap()));
            }
            other => panic!("expected OptimalExact via simplex fallback, got {other:?}"),
        }
    }

    #[test]
    fn metered_completion_retains_optimal_when_solve_finishes_near_frame_limit() {
        let mut mb = builder::Builder::new();
        let x = mb.add_binary().unwrap();
        let y = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x, 1), (y, 3)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1), (y, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        let lp_pol = policy::LpBridgePolicy::default();

        // Measure exact work needed to solve, then re-run with a tight frame that expires during
        // upkeep/flush right as Optimal is reached.
        let mut probe_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let fixed = [(x, 1)];
        let req = completion::CompletionRequest::new(&km, &fixed, &lp_pol);
        let probe_status = completion::solve_exact_completion_metered(
            &req,
            clock::QuantizedCap::from_ticks(64),
            1_024,
            None,
            &mut probe_clk,
        );
        assert!(matches!(
            probe_status,
            completion::CompletionStatus::OptimalExact { .. }
        ));
        let tight_cap = clock::QuantizedCap::from_sub_ticks(probe_clk.spent_sub_ticks());
        let mut tight_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut outer = tight_clk.push_frame(tight_cap);
        let tight_status = completion::solve_exact_completion_metered(
            &req,
            tight_cap,
            1_024,
            None,
            outer.clock_mut(),
        );
        let _ = outer.finish();
        match tight_status {
            completion::CompletionStatus::OptimalExact { values } => {
                assert_eq!(values.get(1), Some(&number::Rational::new(2, 3).unwrap()));
            }
            other => panic!("expected OptimalExact with exact tight cap, got {other:?}"),
        }
    }

    #[test]
    fn completion_enforces_active_indicator_payloads_on_continuous_columns() {
        let mut mb = builder::Builder::new();
        let z_bin = mb.add_binary().unwrap();
        let y = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_indicator(
            z_bin,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::If,
            vec![(y, 1_i64)],
            scalar::LinearRange::ge(5_i64),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(z_bin, 1), (y, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        let lp_pol = policy::LpBridgePolicy::default();

        // Active indicator forces y >= 5 -> optimal completion is y = 5 (not y = 0).
        let fixed_on = [(z_bin, 1)];
        let req_on = completion::CompletionRequest::new(&km, &fixed_on, &lp_pol);
        let mut clk_on =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        match completion::solve_exact_completion_metered(
            &req_on,
            clock::QuantizedCap::from_ticks(128),
            1_024,
            None,
            &mut clk_on,
        ) {
            completion::CompletionStatus::OptimalExact { values } => {
                assert_eq!(values.get(1), Some(&number::Rational::from(5_i64)));
            }
            other => panic!("expected OptimalExact y=5 when indicator active, got {other:?}"),
        }

        // Inactive indicator leaves y >= 0 -> optimal completion is y = 0.
        let fixed_off = [(z_bin, 0)];
        let req_off = completion::CompletionRequest::new(&km, &fixed_off, &lp_pol);
        let mut clk_off =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        match completion::solve_exact_completion_metered(
            &req_off,
            clock::QuantizedCap::from_ticks(128),
            1_024,
            None,
            &mut clk_off,
        ) {
            completion::CompletionStatus::OptimalExact { values } => {
                assert_eq!(values.get(1), Some(&number::Rational::from(0_i64)));
            }
            other => panic!("expected OptimalExact y=0 when indicator inactive, got {other:?}"),
        }
    }

    #[test]
    fn completion_handles_inactive_iff_indicators_without_invalid_completions() {
        // Inactive Iff with fixed payload that satisfies the range must report Infeasible.
        let mut mb_fixed = builder::Builder::new();
        let z_lit = mb_fixed.add_binary().unwrap();
        let x_int = mb_fixed.add_binary().unwrap();
        let y_cont = mb_fixed
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb_fixed
            .add_indicator(
                z_lit,
                constraint::ActiveOn::One,
                constraint::IndicatorMode::Iff,
                vec![(x_int, 1_i64)],
                scalar::LinearRange::le(0_i64),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        mb_fixed
            .add_level(
                objective::Sense::Minimize,
                vec![(y_cont, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let km_fixed = model::Model::from_problem(&mb_fixed.build().unwrap()).unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let fixed_bad = [(z_lit, 0), (x_int, 0)];
        let req_bad = completion::CompletionRequest::new(&km_fixed, &fixed_bad, &lp_pol);
        let mut clk_bad =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        assert_eq!(
            completion::solve_exact_completion_metered(
                &req_bad,
                clock::QuantizedCap::from_ticks(64),
                1_024,
                None,
                &mut clk_bad,
            ),
            completion::CompletionStatus::Infeasible
        );

        // Inactive Iff over continuous y >= 5 when LP minimizes y -> y = 0 violates y >= 5
        // (satisfies !payload_holds), whereas y >= 5 when LP maximizes y -> Undecided, never invalid.
        let mut mb_cont = builder::Builder::new();
        let z_c = mb_cont.add_binary().unwrap();
        let y_c = mb_cont
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb_cont
            .add_indicator(
                z_c,
                constraint::ActiveOn::One,
                constraint::IndicatorMode::Iff,
                vec![(y_c, 1_i64)],
                scalar::LinearRange::ge(5_i64),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        mb_cont
            .add_level(
                objective::Sense::Minimize,
                vec![(y_c, -1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let km_cont = model::Model::from_problem(&mb_cont.build().unwrap()).unwrap();
        let fixed_off = [(z_c, 0)];
        let req_cont = completion::CompletionRequest::new(&km_cont, &fixed_off, &lp_pol);
        let mut clk_cont =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let status = completion::solve_exact_completion_metered(
            &req_cont,
            clock::QuantizedCap::from_ticks(64),
            1_024,
            None,
            &mut clk_cont,
        );
        assert!(
            !matches!(status, completion::CompletionStatus::OptimalExact { .. }),
            "inactive Iff must never return invalid OptimalExact when continuous payload holds: {status:?}"
        );
    }

    /// `n` blocks with `x_i` binary and `y_i, z_i` continuous: `y_i + 2 x_i - z_i <= 3/2` scaled
    /// to integers (`2 y_i + 4 x_i - 2 z_i <= 3`), minimizing `x_i - y_i + 5 z_i`. The LP optimum
    /// has `x_i = 0, y_i = 3/2`; fixing `x_i = 1` forces one basis change per block
    /// (`y_i` leaves at zero, `z_i = 1/2` enters).
    fn fixed_pivot_blocks(n: usize) -> (problem::Problem, Vec<column::Id>) {
        let mut mb = builder::Builder::new();
        let mut obj = Vec::new();
        let mut xs = Vec::new();
        for _ in 0..n {
            let x = mb.add_binary().unwrap();
            let y = mb.add_continuous(0_i64, 10_i64).unwrap();
            let z = mb.add_continuous(0_i64, 10_i64).unwrap();
            mb.add_linear_domain(
                vec![(y, 2), (x, 4), (z, -2)],
                domain::Range::AtMost(3),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            obj.extend([(x, 1), (y, -1), (z, 5)]);
            xs.push(x);
        }
        mb.add_level(
            objective::Sense::Minimize,
            obj,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();

        (mb.build().unwrap(), xs)
    }

    fn solved_working_lp(
        prob: &problem::Problem,
        lp_pol: policy::LpBridgePolicy,
        clk: &mut clock::DetClock,
    ) -> (model::Model, session::LpSession) {
        let km = model::Model::from_problem(prob).unwrap();
        let mut lp = session::LpSession::from_kernel_model(&km, lp_pol).unwrap();
        let req = session::LpRequest::from_policy(&lp_pol).with_budget(
            policy::PositiveCount::const_new(10_000),
            policy::LpBridgePolicy::default().node_work_cap,
        );
        assert!(matches!(
            lp.solve(req, None, clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));

        (km, lp)
    }

    #[test]
    fn working_lp_completion_charges_its_pivots_and_restores_the_node_lp() {
        let (prob, xs) = fixed_pivot_blocks(3);
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let (km, mut lp) = solved_working_lp(&prob, lp_pol, &mut clk);
        let node_basis = lp.capture_basis(basis::CaptureWeights::Omit);

        let fixed: Vec<(column::Id, i64)> = xs.iter().map(|&x| (x, 1)).collect();
        let spent_before = clk.spent_sub_ticks();
        let engine_before = clk.family_count(clock::CounterFamily::Engine);
        let pivots_before = lp.counters().pivots;
        let done = completion::complete_on_working_lp(
            &mut lp,
            &km,
            &fixed,
            lp_pol.node_work_cap,
            None,
            None,
            &mut clk,
        )
        .unwrap();
        let half = number::Rational::new(1, 2).unwrap();
        match done.status {
            completion::CompletionStatus::OptimalExact { values } => {
                for block in values.chunks(3) {
                    assert_eq!(block.first(), Some(&number::Rational::from(1_i128)));
                    assert_eq!(block.get(1), Some(&number::Rational::from(0_i128)));
                    assert_eq!(block.get(2), Some(&half));
                }
            }
            other => panic!("expected exact working-LP completion, got {other:?}"),
        }
        assert!(done.resume_basis.is_none());
        // The fixed-integer re-solve pivots on the working LP and every pivot is charged.
        assert!(lp.counters().pivots > pivots_before);
        assert!(clk.family_count(clock::CounterFamily::Engine) > engine_before);
        assert!(clk.spent_sub_ticks() > spent_before);
        // The node LP's bounds and basis are restored for the caller.
        for &x in &xs {
            let b = lp.column_bounds(x).unwrap();
            assert_eq!((b.lower(), b.upper()), (0, 1));
        }
        assert_eq!(
            lp.capture_basis(basis::CaptureWeights::Omit).snapshot,
            node_basis.snapshot
        );
    }

    #[test]
    fn interrupted_working_lp_completion_resumes_from_its_saved_basis() {
        let blocks = 4_usize;
        let (prob, xs) = fixed_pivot_blocks(blocks);
        let short_slice = policy::LpBridgePolicy {
            max_node_pivots: policy::PositiveCount::const_new(2),
            ..policy::LpBridgePolicy::default()
        };
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let (km, mut lp) = solved_working_lp(&prob, short_slice, &mut clk);
        let fixed: Vec<(column::Id, i64)> = xs.iter().map(|&x| (x, 1)).collect();

        // A two-pivot slice spends its budget re-entering from the node basis, so restarting from
        // the node basis on every attempt never finishes the four basis changes.
        for _ in 0..blocks.saturating_mul(2) {
            let cold = completion::complete_on_working_lp(
                &mut lp,
                &km,
                &fixed,
                short_slice.node_work_cap,
                None,
                None,
                &mut clk,
            )
            .unwrap();
            assert_eq!(cold.status, completion::CompletionStatus::Undecided);
            assert!(cold.resume_basis.is_some());
        }

        // Resuming from the saved completion basis finishes after about one attempt per pivot.
        let mut warm: Option<basis::BasisState> = None;
        let mut attempts = 0_usize;
        let finished = loop {
            attempts = attempts.saturating_add(1);
            assert!(
                attempts <= blocks.saturating_mul(2),
                "resumed completion must finish"
            );
            let done = completion::complete_on_working_lp(
                &mut lp,
                &km,
                &fixed,
                short_slice.node_work_cap,
                warm.as_ref(),
                None,
                &mut clk,
            )
            .unwrap();
            match done.status {
                completion::CompletionStatus::OptimalExact { values } => break values,
                completion::CompletionStatus::Undecided => {
                    assert!(done.resume_basis.is_some());
                    warm = done.resume_basis;
                }
                completion::CompletionStatus::Infeasible => panic!("completion is feasible"),
            }
        };
        assert!(attempts > 1);
        assert_eq!(finished.get(2), Some(&number::Rational::new(1, 2).unwrap()));
    }

    #[test]
    fn paused_cold_completion_resumes_to_the_uncapped_vertex_across_ladder() {
        for blocks in [2_usize, 4, 8] {
            let (prob, xs) = fixed_pivot_blocks(blocks);
            let km = model::Model::from_problem(&prob).unwrap();
            let lp_pol = policy::LpBridgePolicy::default();
            let fixed: Vec<(column::Id, i64)> = xs.iter().map(|&x| (x, 1)).collect();
            let req = completion::CompletionRequest::new(&km, &fixed, &lp_pol);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let uncapped = completion::solve_exact_completion_resumable(
                &req,
                completion::CompletionBudget {
                    work_cap: clock::QuantizedCap::UNBOUNDED,
                    pivot_cap: u32::MAX,
                },
                None,
                None,
                &mut clk,
            );
            let completion::CompletionStatus::OptimalExact { values: want } = uncapped.status
            else {
                panic!("blocks={blocks}: uncapped completion must certify");
            };

            // Two pivots per call (the first re-enters from the loaded basis): every call but
            // the last pauses with a basis to resume from.
            let mut warm = None;
            let mut calls = 0_usize;
            let got = loop {
                calls = calls.saturating_add(1);
                assert!(
                    calls <= blocks.saturating_mul(4),
                    "blocks={blocks}: no progress"
                );
                let done = completion::solve_exact_completion_resumable(
                    &req,
                    completion::CompletionBudget {
                        work_cap: clock::QuantizedCap::UNBOUNDED,
                        pivot_cap: 2,
                    },
                    warm.as_ref(),
                    None,
                    &mut clk,
                );
                match done.status {
                    completion::CompletionStatus::OptimalExact { values } => break values,
                    completion::CompletionStatus::Undecided => {
                        assert!(done.resume_basis.is_some(), "blocks={blocks}");
                        warm = done.resume_basis;
                    }
                    completion::CompletionStatus::Infeasible => panic!("completion is feasible"),
                }
            };
            assert!(calls > 1, "blocks={blocks}: a one-pivot call never paused");
            assert_eq!(got, want, "blocks={blocks}");
        }
    }
}
