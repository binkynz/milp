//! Dual-bound polish eligibility and execution helpers separated from node relaxation solves.

use std::sync::atomic::AtomicBool;

use milp_core::clock;
use milp_exact::number;
use milp_model::kernel::cert_policy;
use milp_model::lp_bridge::session;
use milp_model::policy;

use crate::branch::state;

const DUAL_POLISH_GAP_INV_TOL: i128 = 10_000_000;

/// Returns `true` when `!Vipr`, `incumbent` exists, and `0 < inc - node_lb <= 1e-7 * max(1, |inc|)`.
#[must_use]
pub(crate) fn should_polish_dual_bound(
    certified: policy::CertifiedMode,
    incumbent: Option<&number::Rational>,
    node_lb: Option<&number::Rational>,
) -> bool {
    if cert_policy::CertificationPolicy::from_mode(certified).emit_vipr_certificate {
        return false;
    }
    let (Some(inc), Some(lb)) = (incumbent, node_lb) else {
        return false;
    };
    let gap = inc.clone() - lb;
    if !gap.is_positive() {
        return false;
    }
    let scale = inc.abs().max(number::Rational::one());

    (gap * number::Rational::from(DUAL_POLISH_GAP_INV_TOL)) <= scale
}

/// Request parameters governing [`polish_optimal_dual_bound`].
pub(crate) struct DualPolishRequest<'a> {
    pub(crate) ctx: &'a state::LevelContext,
    pub(crate) certified: policy::CertifiedMode,
    pub(crate) incumbent: Option<&'a number::Rational>,
    pub(crate) raw_lp_bound: Option<&'a number::Rational>,
    pub(crate) current_lb: Option<&'a number::Rational>,
    pub(crate) cancel: Option<&'a AtomicBool>,
}

/// Outcome of an exact dual basis polish attempt on an optimal LP relaxation.
pub(crate) struct DualPolishOutcome {
    pub(crate) polished_lb: Option<number::Rational>,
    pub(crate) spent_sub_ticks: u64,
}

impl DualPolishOutcome {
    /// Raises `node_lb` monotonically when polishing produced a tighter valid bound.
    pub(crate) fn apply_monotone(&self, node_lb: &mut Option<number::Rational>) {
        if let Some(lb) = &self.polished_lb
            && node_lb.as_ref().is_none_or(|cur| lb > cur)
        {
            *node_lb = Some(lb.clone());
        }
    }
}

/// Runs [`session::LpSession::exact_dual_polish`] when [`should_polish_dual_bound`] holds and
/// lifts any recovered raw bound via `req.ctx.objective`.
pub(crate) fn polish_optimal_dual_bound(
    lp: &mut session::LpSession,
    req: DualPolishRequest<'_>,
    clock: &mut clock::DetClock,
) -> DualPolishOutcome {
    let _ = req.raw_lp_bound;
    if !should_polish_dual_bound(req.certified, req.incumbent, req.current_lb) {
        return DualPolishOutcome {
            polished_lb: None,
            spent_sub_ticks: 0,
        };
    }
    let before = clock.spent_sub_ticks();
    let polished_raw = lp.exact_dual_polish(
        &req.ctx.problems.kernel_model,
        lp.policy().node_work_cap,
        clock,
        req.cancel,
    );
    let spent_sub_ticks = clock.spent_sub_ticks().saturating_sub(before);
    let polished_lb = polished_raw
        .as_ref()
        .map(|raw| req.ctx.objective.snap_rational_to_lattice(raw));

    DualPolishOutcome {
        polished_lb,
        spent_sub_ticks,
    }
}
