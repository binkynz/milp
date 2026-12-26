//! Primal simplex unperturbed polish, residual acceptance checks, and model-unit retries.
//!
//! Coordinates removal of anti-degeneracy perturbations, shared basis verification
//! (`residual`, `solve_error`, singular backtracking), Phase I vs Phase II re-entry on post-polish
//! infeasibilities, strict-tolerance settlement, and unscaled reduced-cost verification.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

use milp_core::clock;
use milp_core::index::Key as _;

use crate::basis::{self, inverse, lifecycle, unscaled, verification};
use crate::factor::policy as factor_policy;
use crate::primal::{perturbation, phase, pricing};
use crate::state::{domain, partition};
use crate::{counter, model, scale, session, solve, state};

/// Adapter exposing primal pricing state to [`basis::BasisPricing`] during factorisation/verify.
pub(crate) struct PricingAdapter<'p> {
    pricing: &'p mut pricing::Pricing,
    vars: u32,
}

impl<'p> PricingAdapter<'p> {
    pub(crate) fn new(pricing: &'p mut pricing::Pricing, vars: u32) -> PricingAdapter<'p> {
        PricingAdapter { pricing, vars }
    }
}

impl basis::BasisPricing for PricingAdapter<'_> {
    fn invalidate(&mut self) {
        self.pricing.invalidate_shortlist(self.vars);
    }

    fn refactor_boundary(&mut self) {
        self.pricing.invalidate_shortlist(self.vars);
    }

    fn weight_slice(&self) -> (&[f64], basis::maintenance::WeightTag) {
        (&[][..], basis::maintenance::WeightTag::Unweighed)
    }

    fn restore_weights(
        &mut self,
        _values: &[f64],
        _tag: basis::maintenance::WeightTag,
    ) -> Result<(), session::InvariantError> {
        self.pricing.mark_weights_for_reset();
        self.pricing.invalidate_shortlist(self.vars);
        Ok(())
    }

    fn reset_position(
        &mut self,
        _position: crate::slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.pricing.invalidate_shortlist(self.vars);
        Ok(())
    }
}

/// Action to take when a Phase II pricing sweep finds no improving nonbasic candidates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PhaseTwoVerdict {
    /// Continue pivoting cleanly (either perturbation restored, basis repaired, or Phase I re-entered).
    Continue,
    /// Basis is verified feasible and optimal in scaled space under unperturbed bounds and costs.
    Optimal,
    /// Solve stopped with a numerical trouble code.
    Trouble(solve::Trouble),
    /// Cooperative cancellation fired during polish refactorisation.
    Cancelled,
}

/// Dual optimality verification scope at terminal Phase II checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DualCheckScope {
    Working,
    RetryUnscaled,
}

/// Environment passed into primal terminal Phase II acceptance verification.
pub(crate) struct VerifyContext<'a> {
    pub(crate) model: &'a model::Model,
    pub(crate) scaling: &'a scale::Scaling,
    pub(crate) counters: &'a mut counter::Counters,
    pub(crate) budget: &'a mut basis::work::Budget,
    pub(crate) allowance: domain::Allowance,
    pub(crate) scope: partition::scope::ColumnScope<'a>,
    pub(crate) dual_scope: DualCheckScope,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Unperturbs, verifies residuals via [`basis::Basis::rebuild`], checks Phase I feasibility and
/// unperturbed dual optimality before confirming Phase II optimality.
pub(crate) fn verify_phase2_optimum(
    basis: &mut basis::Basis,
    state: &mut state::State,
    phase: &mut phase::PhaseState,
    pricing: &mut pricing::Pricing,
    perturbation: &mut perturbation::Perturbation,
    (ctx, clock): (VerifyContext<'_>, &mut clock::DetClock),
) -> Result<PhaseTwoVerdict, session::InvariantError> {
    let vars = state.partition().vars();
    let restored = perturbation.restore(basis, ctx.scaling, state, clock)?;
    let need_verify = restored
        || basis.inverse().updates() > 0
        || !matches!(
            basis.trust().standing(),
            basis::maintenance::Standing::Verified(_)
        );
    if need_verify {
        let mut adapter = PricingAdapter::new(pricing, vars);
        let env = basis::verify::VerifyEnv {
            state,
            scaling: ctx.scaling,
            counters: ctx.counters,
            cancel: ctx.cancel,
        };
        let verified = basis.verify_primal_scoped(
            env,
            &mut adapter,
            ctx.budget,
            factor_policy::Reason::PossiblyOptimal,
            ctx.scope,
        )?;
        match verified {
            basis::verify::Verified::Cancelled => return Ok(PhaseTwoVerdict::Cancelled),
            basis::verify::Verified::Trouble(trouble) => {
                return Ok(PhaseTwoVerdict::Trouble(trouble));
            }
            basis::verify::Verified::Trusted(moved) => {
                if moved != basis::verify::Moved::Kept {
                    pricing.mark_weights_for_reset();
                }
            }
            basis::verify::Verified::Carried => {}
        }

        // Under the strict allowance a vertex has already failed its exact check, and the next one is
        // held to the same rows: rounding left in x_B would fail it whatever its basis.
        if restored || matches!(ctx.allowance, domain::Allowance::Strict(_)) {
            basis.refine_primals(ctx.scaling, state)?;
        }
        if restored {
            basis.recompute_duals_scoped(state, ctx.scaling, ctx.scope)?;
        }
        if phase.rebuild_from_primal(ctx.model, state, ctx.allowance)? {
            phase.price_phase1(basis, ctx.scaling, state, ctx.scope)?;
            pricing.invalidate_shortlist(vars);
            return Ok(PhaseTwoVerdict::Continue);
        }
        let dual_tol = basis.tolerances().numerical.feasibility.dual;
        let structurals = ctx.scaling.structurals();
        let retry_guard = (ctx.dual_scope == DualCheckScope::RetryUnscaled)
            .then(|| unscaled::RetryDualGuard::new(state, ctx.scaling));
        let (improving, scan_ops) = has_improving_dual(
            state,
            (ctx.scope, structurals),
            dual_tol,
            retry_guard,
            Some(ctx.scaling),
        )?;
        pricing.record_external_scans(scan_ops, clock);
        if improving {
            pricing.invalidate_shortlist(vars);
            return Ok(PhaseTwoVerdict::Continue);
        }
    }

    basis.recovery_mut().begin(state.partition());
    Ok(PhaseTwoVerdict::Optimal)
}

/// Checks whether any allowed non-fixed nonbasic variable still violates dual optimality beyond `dual_tol`,
/// returning `(improving, vars_scanned)`. With `rounded`, the phase-two reduced costs that are only
/// rounding are passed over, as pricing passes over them.
pub(crate) fn has_improving_dual(
    state: &state::State,
    (scope, structurals): (partition::scope::ColumnScope<'_>, u32),
    dual_tol: f64,
    retry_guard: Option<unscaled::RetryDualGuard<'_>>,
    rounded: Option<&scale::Scaling>,
) -> Result<(bool, u64), session::InvariantError> {
    let missing = session::InvariantError {
        at: &"primal_acceptance::has_improving_dual",
    };
    let sides = state.partition().side_slice();
    let reduced = state.price().reduced_slice();
    let primals = state.primal().values();
    let domain = state.domain();
    let (fixed, fixed_count) = domain.fixed_bitmap();
    let vars = state.partition().vars();
    if sides.len() < vars as usize || reduced.len() < vars as usize || primals.len() < vars as usize
    {
        return Err(missing);
    }
    let scope_len = scope.candidate_len(vars, structurals);
    let mut scanned = 0_u64;
    for pos in 0..scope_len {
        scanned = scanned.saturating_add(1);
        let var = scope.candidate_var(pos, structurals).ok_or(missing)?;
        if !scope.allows(var, structurals) {
            continue;
        }
        let slot = u32::try_from(var.slot()).map_err(|_| missing)?;
        let side = *sides.get(var.slot()).ok_or(missing)?;
        if side == 0 {
            continue;
        }
        if fixed_count > 0 && fixed.contains(slot) {
            continue;
        }
        let d = *reduced.get(var.slot()).ok_or(missing)?;
        if !d.is_finite() {
            return Err(missing);
        }
        let x = *primals.get(slot as usize).ok_or(missing)?;
        let viol = if domain.is_free_interior(var, x) {
            d.abs()
        } else {
            -f64::from(side) * d
        };
        let improves = if viol > dual_tol {
            true
        } else if let Some(guard) = retry_guard {
            let col_tol = guard.effective_tolerance(var, dual_tol);
            viol > col_tol && guard.is_acting(state, var, viol)?
        } else {
            false
        };
        if !improves {
            continue;
        }
        let (is_rounding, read) = match rounded {
            Some(scaling) => pricing::rounding::is_rounding(state, scaling, var)?,
            None => (false, 0),
        };
        scanned = scanned.saturating_add(read);
        if !is_rounding {
            return Ok((true, scanned));
        }
    }
    Ok((false, scanned))
}

/// Verifies model-unit reduced costs once scaled vertex checks pass (sharing [`unscaled::Unscaled`]).
pub(crate) fn check_unscaled(
    basis: &basis::Basis,
    state: &mut state::State,
    scaling: &scale::Scaling,
    lifecycle: &lifecycle::Lifecycle,
    unscaled: &mut unscaled::Unscaled,
) -> Result<unscaled::Ruling, session::InvariantError> {
    let tolerance = basis.tolerances().numerical.feasibility.dual;
    let ruling = lifecycle.check(
        unscaled,
        (state, scaling),
        tolerance,
        verification::CarryOrigin::Full,
    )?;
    if let unscaled::Ruling::Retry(_) = ruling
        && !basis
            .tolerances()
            .numerical
            .pivoting
            .schedule
            .steps
            .is_empty()
        && basis.inverse().status() == inverse::Status::Unfactored
    {
        return Ok(unscaled::Ruling::Recheck);
    }
    Ok(ruling)
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::index::Key as _;

    use crate::model::{builder, fixture, row};
    use crate::primal::{acceptance, perturbation, phase, pricing};
    use crate::state::{domain, partition};
    use crate::{basis, counter, policy, scale, slot, solve, state};

    // The largest row error of the vertex the check leaves of a dense square system.
    fn row_error(allowance: domain::Allowance) -> f64 {
        const ROWS: u32 = 12;
        let mut b = builder::Builder::new();
        let columns: Vec<_> = (0..ROWS)
            .map(|_| {
                b.column(fixture::bounds(-1_000_000_000, 1_000_000_000))
                    .unwrap()
            })
            .collect();
        let mut seed = 1_i64;
        let mut lines = Vec::new();
        for _ in 0..ROWS {
            let line: Vec<i64> = (0..ROWS)
                .map(|_| {
                    seed = (seed * 48_271) % 2_147_483_647;
                    seed % 1_999 - 999
                })
                .collect();
            let terms = fixture::terms(columns.iter().copied().zip(line.iter().copied()));
            b.row(terms, row::Range::Equal(1)).unwrap();
            lines.push(line);
        }
        let first = columns.first().copied();
        let (b, _) = b
            .objective(fixture::terms(first.map(|column| (column, 1))))
            .unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let settings = policy::SimplexPolicy::default();
        let mut st = state::State::slack(&model, &scaling);
        let vars = st.partition().vars();
        let mut bs = basis::Basis::new(&scaling, settings);
        let mut pr = pricing::Pricing::new(vars, policy::PrimalPricing::Auto);
        let mut cnt = counter::Counters::default();
        let mut refactor = |bs: &mut basis::Basis, st: &mut state::State| {
            let mut adapter = acceptance::PricingAdapter::new(&mut pr, vars);
            let done = bs.refactor(st, &scaling, &mut cnt, &mut adapter, None, None);
            assert!(done.unwrap().is_some());
        };
        refactor(&mut bs, &mut st);
        for &column in &columns {
            let var: slot::Var = column.into();
            bs.ftran_column(&scaling, var).unwrap();
            let entries = bs.workspace().column().entries();
            let (position, _) = entries
                .filter(|&(at, _)| st.partition().basic_at(at).unwrap().slot() >= columns.len())
                .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                .unwrap();
            st.placement()
                .pivot(
                    position,
                    var,
                    bs.workspace().column(),
                    partition::Status::Lower,
                )
                .unwrap();
            let _ = bs.primal_exchange(position, var).unwrap();
        }
        refactor(&mut bs, &mut st);
        let mut ph = phase::PhaseState::new(scaling.rows());
        ph.set_phase_ii();
        let ctx = acceptance::VerifyContext {
            model: &model,
            scaling: &scaling,
            counters: &mut cnt,
            budget: &mut basis::work::Budget::new(solve::Pivots::new(100), basis::work::Work::NONE),
            allowance,
            scope: partition::scope::ColumnScope::All,
            dual_scope: acceptance::DualCheckScope::Working,
            cancel: None,
        };
        let mut clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let verdict = acceptance::verify_phase2_optimum(
            &mut bs,
            &mut st,
            &mut ph,
            &mut pr,
            &mut perturbation::Perturbation::new(settings.perturbation),
            (ctx, &mut clock),
        );
        assert_eq!(verdict, Ok(acceptance::PhaseTwoVerdict::Optimal));

        let x: Vec<f64> = columns
            .iter()
            .map(|&column| {
                let var: slot::Var = column.into();
                st.primal().value(var).unwrap() * scaling.column_factor(var)
            })
            .collect();
        lines
            .iter()
            .map(|line| {
                let mut error = -1.0;
                for (&a, &x) in line.iter().zip(&x) {
                    error = f64::mul_add(a as f64, x, error);
                }
                error.abs()
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn a_strict_allowance_refines_the_vertex_it_is_about_to_check() {
        let loose = row_error(domain::Allowance::Loose(1e-7));
        let strict = row_error(domain::Allowance::Strict(1e-7));
        assert!(strict < loose, "{strict:e} against {loose:e}");
    }
}
