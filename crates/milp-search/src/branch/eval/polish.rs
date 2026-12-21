//! Dual-bound polish eligibility check separated from node relaxation execution.

use milp_exact::number;
use milp_model::kernel::cert_policy;
use milp_model::policy;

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
