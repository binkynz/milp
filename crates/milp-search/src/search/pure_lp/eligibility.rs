//! Eligibility checks for the pure-LP fast path.

use milp_core::{domain, problem, space};
use milp_model::kernel::cert_policy;
use milp_model::policy;

/// Returns `true` when `problem` has at least one objective level, no indicators, cardinalities,
/// or lazy callbacks, no active tie-break entries, no certification requirement, and no unfixed
/// integer columns.
pub(crate) fn is_pure_lp_eligible(
    problem: &problem::Problem,
    mip_policy: &policy::MipPolicy,
    active_holds: &[space::hold::Hold],
) -> bool {
    if !cert_policy::CertificationPolicy::from_policy(mip_policy.cert).allow_uncertified_fast_path {
        return false;
    }
    if problem.objectives().levels().count() == 0 {
        return false;
    }
    if !problem.families().is_empty() || !problem.tie().entries().is_empty() {
        return false;
    }
    if !active_holds.is_empty() {
        return false;
    }
    let all_linear = problem
        .constraints()
        .iter()
        .all(|(_, item)| item.as_linear().is_some());
    if !all_linear {
        return false;
    }

    problem.columns().iter().all(|(_, col)| {
        col.integrality() != problem::column::Integrality::Integer
            || col.finite().is_some_and(domain::Bounds::is_fixed)
    })
}
