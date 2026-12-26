//! Work budgets of the root: unit conversion, caps, and shares used by every root stage, and the
//! LP work marks of the opening burst and the parallel rounds.

use std::sync::Arc;

use milp_core::clock;
use milp_heur as heur;
use milp_model::kernel::model;
use milp_model::policy;

use crate as search;

/// Root LP work (in ticks) after which the parallel rounds start.
pub(super) const ROUNDS_START_TICKS: u64 = 2_048;
/// Opening LP work (in ticks) of a single thread before the steering heuristics run.
pub(super) const SINGLE_THREAD_BURST_TICKS: u64 = 4_096;
/// LP work (in ticks) of the first parallel round; later rounds double it.
pub(super) const ROUND_LP_BASE_TICKS: u64 = 512;
/// Doublings of [`ROUND_LP_BASE_TICKS`] after which the round cap stays the same.
const ROUND_LP_MAX_DOUBLINGS: u32 = 3;

/// Sub-ticks of `ticks` whole ticks, rounded up to the next work-limit bucket.
pub(crate) const fn ticks(ticks: u64) -> u64 {
    policy::DetBudget::from_ticks(ticks).sub_ticks()
}

/// `work` limited by `cap`, where `None` is no limit.
pub(crate) fn capped(work: u64, cap: Option<u64>) -> u64 {
    cap.map_or(work, |cap| work.min(cap))
}

/// `per_mille` thousandths of `work`.
pub(crate) fn share(work: u64, per_mille: u64) -> u64 {
    let share = u128::from(work) * u128::from(per_mille) / 1_000;
    u64::try_from(share).unwrap_or(u64::MAX)
}

/// The root stage cap in sub-ticks; a cap of zero still leaves one.
pub(crate) fn stage_cap(root_stage_cap: Option<policy::DetBudget>) -> Option<u64> {
    root_stage_cap.map(|cap| cap.sub_ticks().max(1))
}

/// LP work (in sub-ticks) one worker may use in parallel round `round_idx`.
pub(super) fn round_lp_cap(round_idx: u32, root_stage_cap: Option<policy::DetBudget>) -> u64 {
    let round = ROUND_LP_BASE_TICKS << round_idx.min(ROUND_LP_MAX_DOUBLINGS);
    capped(ticks(round), stage_cap(root_stage_cap))
}

/// Work (in sub-ticks) one propagating rule pays before its first step: a copy of the settled root
/// snapshot when that applies and is cheaper, otherwise a fresh propagator and trail.
pub(super) fn rule_setup(
    weights: &clock::FamilyWeights,
    km: &model::Model,
    active_slot: usize,
    root_prop: Option<&Arc<heur::RootPropagationSnapshot>>,
) -> u64 {
    let fresh = search::root::schedule::lp_role_setup_sub_ticks(weights, km);
    root_prop
        .filter(|snapshot| snapshot.matches(km, active_slot))
        .map_or(fresh, |snapshot| {
            weights
                .charge_for(clock::CounterFamily::Scan, snapshot.clone_ops())
                .min(fresh)
        })
}

#[cfg(test)]
mod tests {
    use milp_model::policy;

    #[test]
    fn round_lp_cap_doubles_up_to_a_limit_and_respects_the_root_stage_cap() {
        let expected = [512_u64, 1_024, 2_048, 4_096, 4_096, 4_096];
        for (round, exp_ticks) in (0_u32..).zip(expected) {
            assert_eq!(super::round_lp_cap(round, None), super::ticks(exp_ticks));
            let capped = |cap| super::round_lp_cap(round, Some(policy::DetBudget::from_ticks(cap)));
            assert_eq!(capped(768), super::ticks(exp_ticks.min(768)));
            assert_eq!(capped(0), 1);
        }
    }

    #[test]
    fn a_share_never_overflows_and_a_missing_cap_never_limits() {
        assert_eq!(super::share(1_999, 500), 999);
        assert_eq!(super::share(u64::MAX, 1_000), u64::MAX);
        assert_eq!(super::share(u64::MAX, 2_000), u64::MAX);
        assert_eq!(super::share(7, 0), 0);
        assert_eq!(super::capped(9, None), 9);
        assert_eq!(super::capped(9, Some(4)), 4);
        assert_eq!(super::stage_cap(None), None);
        assert_eq!(super::stage_cap(Some(policy::DetBudget::ZERO)), Some(1));
    }

    #[test]
    fn a_single_thread_burst_outlasts_the_start_of_the_parallel_rounds() {
        const { assert!(super::SINGLE_THREAD_BURST_TICKS > super::ROUNDS_START_TICKS) };
    }
}
