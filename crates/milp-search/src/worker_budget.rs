//! Deterministic water-filling stop-cap allocation and exact per-worker planned cap helpers
//! shared by parallel root rounds (`par_root`) and parallel Stage-4 heuristics (`root`).

use milp_core::clock;
use milp_core::util;
use milp_model::kernel::model;
use milp_model::lp_bridge::session;
use milp_model::policy;
use milp_simplex::solve as simplex_solve;

use crate as search;

/// Allocates finite `global_rem` across workers in canonical `WorkerId` order via water-filling.
///
/// - When `global_rem` is `None`, returns `None` (every worker runs without an outer stop cap).
/// - When `global_rem` is `Some(rem)`:
///   - Idle (`0`-cap) workers always receive `0` and never absorb slack or surplus.
///   - When `sum(planned_caps) <= rem`, every active worker keeps its exact `planned_cap` plus an
///     equal share of `rem - sum(planned_caps)`, assigning the remainder sub-ticks deterministically
///     to the earliest active workers in canonical `WorkerId` order so workers are not choked below
///     frame and verification headroom when global slack exists.
///   - When `sum(planned_caps) > rem`, each worker with `planned_cap <= share` receives its exact
///     `planned_cap`, and remaining budget is divided evenly among workers needing more, assigning
///     the `rem % k` remainder sub-ticks deterministically to the earliest unsatisfied workers in
///     canonical `WorkerId` order.
///   - Guarantees `sum(alloc) <= rem` and monotonicity in `rem`.
pub(crate) fn water_fill_stop_caps(
    planned_caps: &[u64],
    global_rem: Option<u64>,
) -> Option<Vec<u64>> {
    let mut rem = global_rem?;
    let n = planned_caps.len();
    let mut alloc = vec![0_u64; n];
    if n == 0 || rem == 0 {
        return Some(alloc);
    }

    let mut total_planned = 0_u128;
    let mut active: Vec<usize> = Vec::with_capacity(n);
    for (idx, &cap) in planned_caps.iter().enumerate() {
        if cap > 0 {
            total_planned = total_planned.saturating_add(u128::from(cap));
            active.push(idx);
        }
    }
    if active.is_empty() {
        return Some(alloc);
    }

    if total_planned <= u128::from(rem) {
        let used = u64::try_from(total_planned).unwrap_or(u64::MAX);
        let surplus = rem.saturating_sub(used);
        alloc.copy_from_slice(planned_caps);
        if surplus > 0 {
            let k = util::sat_u64(active.len());
            let base = surplus / k;
            let extra = surplus % k;
            for (rank, idx) in active.into_iter().enumerate() {
                let bonus = u64::from(util::sat_u64(rank) < extra);
                if let Some(slot) = alloc.get_mut(idx) {
                    *slot = slot.saturating_add(base).saturating_add(bonus);
                }
            }
        }
        return Some(alloc);
    }

    while !active.is_empty() && rem > 0 {
        let count = util::sat_u64(active.len());
        let share = rem / count;
        let mut settled_any = false;
        let mut next_active = Vec::with_capacity(active.len());

        for idx in active {
            let cap = planned_caps.get(idx).copied().unwrap_or(0);
            if cap <= share {
                if let Some(slot) = alloc.get_mut(idx) {
                    *slot = cap;
                }
                rem = rem.saturating_sub(cap);
                settled_any = true;
            } else {
                next_active.push(idx);
            }
        }

        if !settled_any {
            let k = util::sat_u64(next_active.len());
            let base = rem / k;
            let extra = rem % k;
            for (rank, idx) in next_active.into_iter().enumerate() {
                let bonus = u64::from(util::sat_u64(rank) < extra);
                let cap = planned_caps.get(idx).copied().unwrap_or(0);
                let grant = base.saturating_add(bonus).min(cap);
                if let Some(slot) = alloc.get_mut(idx) {
                    *slot = grant;
                }
            }
            break;
        }
        active = next_active;
    }

    Some(alloc)
}

/// Stop caps of the next wave of a batch whose results count only up to the first stopped worker:
/// the longest run of leading workers whose whole plans fit into `global_rem` together, or the
/// first worker alone with all that remains.
///
/// The caller plans the following wave from the work this one really spent. A worker is therefore
/// stopped only once the workers before it left too little work, as the same roles would be on
/// one thread, although plans are far larger than what is usually spent.
pub(crate) fn next_wave_stop_caps(
    planned_caps: &[u64],
    global_rem: Option<u64>,
) -> Vec<Option<u64>> {
    let mut planned = 0_u128;
    let fitting = planned_caps
        .iter()
        .take_while(|&&cap| {
            planned = planned.saturating_add(u128::from(cap));
            global_rem.is_none_or(|rem| planned <= u128::from(rem))
        })
        .count();
    let wave = planned_caps.get(..fitting.max(1)).unwrap_or(planned_caps);

    match water_fill_stop_caps(wave, global_rem) {
        Some(caps) => caps.into_iter().map(Some).collect(),
        None => vec![None; wave.len()],
    }
}

/// Returns `true` when an LP outcome could have been altered by an expired stop frame.
///
/// Covers `Cause::Budget` directly and `Cause::Numerical(_)` (or any future non-cancelled
/// `Unsolved` cause), because warm-dual retries and `Method::Auto` complementary engine fallbacks
/// are suppressed when `clock.is_frame_expired()` is `true`.
pub(crate) const fn lp_outcome_may_be_stop_affected(out: &session::LpOutcome) -> bool {
    matches!(
        out,
        session::LpOutcome::Unsolved { cause, .. }
            if !matches!(cause, simplex_solve::Cause::Cancelled)
    )
}

/// Returns `true` when a bounded frame `(planned_cap, stop_cap)` exited due to `stop_cap`
/// tightening `planned_cap`, rather than natural completion or `planned_cap` expiry.
///
/// Pass [`lp_outcome_may_be_stop_affected`] for LP solve outcomes (so `Cause::Budget` and
/// `Cause::Numerical(_)` are both guarded while settled outcomes and `Cause::Cancelled` are
/// excluded), and `true` for heuristic stage calls that do not report a typed exit cause.
pub(crate) const fn frame_stopped_by_stop_cap(
    planned_cap: u64,
    stop_cap: Option<u64>,
    frame_expired: bool,
    exited_on_budget: bool,
) -> bool {
    match stop_cap {
        Some(cap) => cap < planned_cap && frame_expired && exited_on_budget,
        None => false,
    }
}

/// Planning budget cap (in sub-ticks) for the parallel root `AuxLp` worker.
pub(crate) fn aux_lp_budget_sub_ticks(
    worker_stage_budget_sub_ticks: u64,
    root_lp_sub_ticks: u64,
    nnz: usize,
) -> u64 {
    let nnz_seed = clock::DetClock::work_units_to_sub_ticks(
        u64::try_from(nnz.max(1)).unwrap_or(1).saturating_mul(64),
    );
    let scaled_cap = root_lp_sub_ticks.max(nnz_seed).max(1);
    worker_stage_budget_sub_ticks.min(scaled_cap).max(1)
}

/// Planning budget (in sub-ticks) for a parallel root `DiveWorker`, or `0` when disabled.
pub(crate) fn dive_worker_budget_sub_ticks(
    anchor_sub_ticks: u64,
    round_index: u32,
    dive_share: policy::RootRoleShare,
    has_incumbent: bool,
    setup_sub: u64,
) -> u64 {
    let role_cap = if has_incumbent {
        dive_share.cap_with_incumbent.sub_ticks()
    } else {
        dive_share.cap_without_incumbent.sub_ticks()
    };
    if dive_share.weight_per_mille.get() == 0 || role_cap == 0 {
        return 0;
    }
    let shift = if round_index > 2 { 2 } else { round_index };
    let role_share = dive_share.share_sub_ticks(anchor_sub_ticks, has_incumbent);
    let base = (role_share >> shift).max(1);
    base.saturating_add(setup_sub)
}

/// Stage cap (in sub-ticks) applied to a `DiveWorker` budget, honoring `root_stage_cap` while
/// preserving `0` for disabled workers.
pub(crate) const fn dive_worker_stage_cap(
    dive_budget: u64,
    root_stage_cap: Option<policy::DetBudget>,
) -> u64 {
    if dive_budget == 0 {
        return 0;
    }
    let capped = match root_stage_cap {
        Some(cap) => {
            let c = cap.sub_ticks();
            let c_nz = if c == 0 { 1 } else { c };
            if dive_budget < c_nz {
                dive_budget
            } else {
                c_nz
            }
        }
        None => dive_budget,
    };
    if capped == 0 { 1 } else { capped }
}

/// Inputs defining a parallel root worker's exact planned frame cap.
#[derive(Clone, Copy)]
pub(crate) struct ParRootCapSpec {
    pub(crate) worker_stage_budget_sub_ticks: u64,
    pub(crate) root_lp_sub_ticks: u64,
    pub(crate) nnz: usize,
    pub(crate) round_index: u32,
    pub(crate) dive_share: policy::RootRoleShare,
    pub(crate) has_incumbent: bool,
    pub(crate) dive_setup_sub_ticks: u64,
    pub(crate) root_stage_cap: Option<policy::DetBudget>,
}

/// Exact planned frame cap (in sub-ticks) for one parallel root worker role.
///
/// Matches the frame cap pushed by `root_tasks::run_root_worker_task` bit-for-bit; returns `0`
/// for disabled `DiveWorker`s so water-filling redistributes their unused budget.
pub(crate) fn par_root_worker_planned_cap(role: search::RootTaskRole, spec: ParRootCapSpec) -> u64 {
    match role {
        search::RootTaskRole::CutLoop => spec.worker_stage_budget_sub_ticks.max(1),
        search::RootTaskRole::AuxLp => {
            let aux_cap = aux_lp_budget_sub_ticks(
                spec.worker_stage_budget_sub_ticks,
                spec.root_lp_sub_ticks,
                spec.nnz,
            );
            aux_cap.min(spec.worker_stage_budget_sub_ticks).max(1)
        }
        search::RootTaskRole::DiveWorker => {
            let anchor = spec
                .root_lp_sub_ticks
                .max(spec.worker_stage_budget_sub_ticks);
            let dive_budget = dive_worker_budget_sub_ticks(
                anchor,
                spec.round_index,
                spec.dive_share,
                spec.has_incumbent,
                spec.dive_setup_sub_ticks,
            );
            dive_worker_stage_cap(dive_budget, spec.root_stage_cap)
        }
    }
}

/// Exact planned frame caps of one parallel root round in canonical `WorkerId` order.
pub(crate) fn par_root_planned_caps(
    roles: &[search::RootTaskRole],
    spec: ParRootCapSpec,
) -> Vec<u64> {
    roles
        .iter()
        .map(|&role| par_root_worker_planned_cap(role, spec))
        .collect()
}

/// Completion headroom granted to a single Stage-4 role.
pub(crate) const fn stage4_role_worker_comp(
    uses_completion_headroom: bool,
    no_root_stage_cap: bool,
    comp_headroom: u64,
) -> u64 {
    if no_root_stage_cap && uses_completion_headroom {
        comp_headroom
    } else {
        0
    }
}

/// Model-size candidate verification reserve (in sub-ticks) added to each active Stage-4 worker's
/// planned cap so verified incumbents produced near a role cap keep verification headroom when
/// global slack exists. Depends solely on model size and clock weights (never on global remaining).
pub(crate) fn stage4_verify_reserve_sub_ticks(
    weights: &clock::FamilyWeights,
    km: &model::Model,
) -> u64 {
    let scan_ops = km
        .total_nnz()
        .saturating_add(km.num_cols())
        .saturating_add(km.num_linear())
        .saturating_add(km.num_indicators())
        .saturating_add(km.num_cardinalities())
        .saturating_mul(4)
        .max(1);
    let need = weights.charge_for(clock::CounterFamily::Scan, util::sat_u64(scan_ops));

    // Granted on top of the role budgets, so no share of them caps it.
    clock::ReservePolicy::NEED
        .reserve_for_verify(u64::MAX, need)
        .max(1)
}

/// Exact planned caps (role budgets + completion headroom + verification reserve) for each
/// Stage-4 worker in canonical `WorkerId` order. Workers assigned zero roles receive `0`.
pub(crate) fn stage4_worker_planned_caps(
    num_workers: usize,
    role_budgets: &[(u64, bool)],
    no_root_stage_cap: bool,
    comp_headroom: u64,
    verify_reserve_sub_ticks: u64,
) -> Vec<u64> {
    let workers = num_workers.max(1);
    let mut planned = Vec::with_capacity(workers);
    for wid_idx in 0..workers {
        let mut total = 0_u64;
        let mut has_role = false;
        for &(budget_sub_ticks, uses_comp) in role_budgets.iter().skip(wid_idx).step_by(workers) {
            has_role = true;
            let search_budget = budget_sub_ticks.max(1);
            let worker_comp = stage4_role_worker_comp(uses_comp, no_root_stage_cap, comp_headroom);
            total = total.saturating_add(search_budget.saturating_add(worker_comp));
        }
        if has_role {
            total = total.saturating_add(verify_reserve_sub_ticks);
        }
        planned.push(total);
    }
    planned
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_exact::value;
    use milp_model::lp_bridge::session;
    use milp_model::policy;
    use milp_simplex::solve as simplex_solve;

    use crate as search;

    #[test]
    fn water_fill_redistributes_unused_cut_loop_and_aux_budget_to_dive_workers() {
        // CutLoop and AuxLp finish at 0.73M while two DiveWorkers want 4M each; global_rem = 8.36M.
        let planned = [730_000_u64, 730_000, 4_000_000, 4_000_000];
        let rem = 8_360_000_u64;
        let alloc = super::water_fill_stop_caps(&planned, Some(rem)).expect("finite");
        assert_eq!(alloc, vec![730_000, 730_000, 3_450_000, 3_450_000]);
        assert!(alloc.iter().copied().sum::<u64>() <= rem);

        // Remainder ticks distribute deterministically in canonical WorkerId order.
        let odd = super::water_fill_stop_caps(&[10, 100, 100, 100], Some(102)).expect("odd");
        assert_eq!(odd, vec![10, 31, 31, 30]);
        assert_eq!(odd.iter().copied().sum::<u64>(), 102);

        // Idle (0-cap) workers never absorb slack.
        let idle = super::water_fill_stop_caps(&[1_000, 0, 2_000, 0], Some(2_500)).expect("idle");
        assert_eq!(idle, vec![1_000, 0, 1_500, 0]);
        assert_eq!(idle.iter().copied().sum::<u64>(), 2_500);

        // Tighter-than-worker-count budget respects sum(alloc) <= rem strictly.
        let tiny = super::water_fill_stop_caps(&[500, 500, 500, 500], Some(2)).expect("tiny");
        assert_eq!(tiny, vec![1, 1, 0, 0]);
        assert_eq!(tiny.iter().copied().sum::<u64>(), 2);

        // Unlimited budget produces None.
        assert_eq!(super::water_fill_stop_caps(&planned, None), None);
    }

    #[test]
    fn next_wave_takes_leading_workers_whose_plans_fit_together() {
        let planned = [1_100_u64, 900, 2_500, 1_200];
        assert_eq!(super::next_wave_stop_caps(&planned, None), vec![None; 4]);
        assert!(super::next_wave_stop_caps(&[], Some(10)).is_empty());
        for (rem, members) in [
            (0_u64, 1_usize),
            (1_099, 1),
            (1_100, 1),
            (1_999, 1),
            (2_000, 2),
            (4_600, 3),
            (5_700, 4),
            (9_001, 4),
        ] {
            let caps = super::next_wave_stop_caps(&planned, Some(rem));
            assert_eq!(caps.len(), members, "rem={rem}");
            assert_eq!(caps.iter().flatten().sum::<u64>(), rem);
            // Only a lone first worker may get less than its plan.
            assert!(
                members == 1
                    || caps
                        .iter()
                        .flatten()
                        .zip(&planned)
                        .all(|(cap, plan)| cap >= plan),
                "rem={rem}"
            );
        }
        // Sums exceeding u64::MAX must not saturate into fitting together.
        assert_eq!(
            super::next_wave_stop_caps(&[u64::MAX, u64::MAX], Some(u64::MAX)),
            vec![Some(u64::MAX)]
        );
    }

    #[test]
    fn water_fill_is_monotone_and_prefix_deterministic_across_worker_counts() {
        let base_caps = [
            730_000_u64,
            730_000,
            4_000_000,
            4_000_000,
            150_000,
            5_000_000,
            0,
            3_000_000,
        ];
        for t in [1_usize, 2, 4, 8] {
            let caps = base_caps.get(..t).unwrap_or(&base_caps);
            let total_planned: u64 = caps.iter().copied().sum();
            let l1 = (total_planned / 3).max(1);
            let l2 = (total_planned * 2 / 3).max(l1.saturating_add(1));
            let a1 = super::water_fill_stop_caps(caps, Some(l1)).expect("a1");
            let a2 = super::water_fill_stop_caps(caps, Some(l2)).expect("a2");
            let a_full = super::water_fill_stop_caps(caps, Some(total_planned)).expect("full");
            let a_over = super::water_fill_stop_caps(caps, Some(total_planned.saturating_add(500)))
                .expect("over");

            assert!(a1.iter().copied().sum::<u64>() <= l1, "t={t}");
            assert!(a2.iter().copied().sum::<u64>() <= l2, "t={t}");
            assert_eq!(a_full, caps, "t={t}");
            assert_eq!(
                a_over.iter().copied().sum::<u64>(),
                total_planned.saturating_add(500),
                "t={t}"
            );
            for idx in 0..t {
                let v1 = a1.get(idx).copied().unwrap_or(0);
                let v2 = a2.get(idx).copied().unwrap_or(0);
                let vf = a_full.get(idx).copied().unwrap_or(0);
                let vo = a_over.get(idx).copied().unwrap_or(0);
                let cap = caps.get(idx).copied().unwrap_or(0);
                assert!(
                    v1 <= v2 && v2 <= vf && vf <= vo,
                    "t={t} idx={idx}: {v1} <= {v2} <= {vf} <= {vo}"
                );
                if cap == 0 {
                    assert_eq!(vo, 0, "idle worker {idx} must never absorb surplus");
                }
            }
            assert_eq!(super::water_fill_stop_caps(caps, None), None);
        }

        // Exhaustive single-unit monotonicity check on small skewed caps (tight + surplus).
        let small = [1_u64, 4, 0, 7];
        let mut prev = super::water_fill_stop_caps(&small, Some(0)).expect("0");
        for rem in 1..=25_u64 {
            let cur = super::water_fill_stop_caps(&small, Some(rem)).expect("rem");
            assert!(cur.iter().copied().sum::<u64>() <= rem);
            assert_eq!(cur.get(2).copied(), Some(0));
            for (p, c) in prev.iter().zip(cur.iter()) {
                assert!(p <= c, "rem={rem}: {prev:?} -> {cur:?}");
            }
            prev = cur;
        }
    }

    #[test]
    fn water_fill_distributes_surplus_evenly_without_clamping_active_workers() {
        // Surplus beyond sum(planned_caps) distributes evenly across active workers in canonical
        // WorkerId order, keeping idle (0-cap) workers at 0 and guaranteeing sum(alloc) == rem.
        let alloc = super::water_fill_stop_caps(&[100, 0, 200, 300], Some(1_600)).expect("surplus");
        assert_eq!(alloc, vec![434, 0, 533, 633]);
        assert_eq!(alloc.iter().copied().sum::<u64>(), 1_600);
        // Exact 1002 surplus across 3 active workers: 334, 334, 334.
        let exact =
            super::water_fill_stop_caps(&[100, 0, 200, 300], Some(1_602)).expect("exact surplus");
        assert_eq!(exact, vec![434, 0, 534, 634]);
        assert_eq!(exact.iter().copied().sum::<u64>(), 1_602);

        // Odd surplus assigns remainder sub-ticks to the earliest active workers.
        let odd = super::water_fill_stop_caps(&[10, 0, 20, 30], Some(65)).expect("odd surplus");
        assert_eq!(odd, vec![12, 0, 22, 31]);
        assert_eq!(odd.iter().copied().sum::<u64>(), 65);

        // All-idle workers stay at 0 even with surplus.
        let all_idle = super::water_fill_stop_caps(&[0, 0, 0], Some(500)).expect("all idle");
        assert_eq!(all_idle, vec![0, 0, 0]);

        // Sums exceeding u64::MAX still enter the tight water-fill path safely.
        let huge = [u64::MAX / 2 + 10, u64::MAX / 2 + 10];
        let tight = super::water_fill_stop_caps(&huge, Some(100)).expect("huge tight");
        assert_eq!(tight, vec![50, 50]);
    }

    #[test]
    fn frame_stopped_by_stop_cap_distinguishes_early_stop_from_natural_completion() {
        // Unlimited never reports stopped.
        assert!(!super::frame_stopped_by_stop_cap(100, None, true, true));
        // Stop cap >= planned cap never reports stopped (identical to Unlimited).
        assert!(!super::frame_stopped_by_stop_cap(
            100,
            Some(100),
            true,
            true
        ));
        assert!(!super::frame_stopped_by_stop_cap(
            100,
            Some(200),
            true,
            true
        ));
        // Tighter stop cap that did not expire never reports stopped.
        assert!(!super::frame_stopped_by_stop_cap(
            100,
            Some(50),
            false,
            true
        ));
        // Tighter stop cap that expired on a natural/non-budget LP outcome never reports stopped.
        assert!(!super::frame_stopped_by_stop_cap(
            100,
            Some(50),
            true,
            false
        ));
        // Tighter stop cap that expired on a budget exit reports stopped.
        assert!(super::frame_stopped_by_stop_cap(100, Some(50), true, true));
    }

    #[test]
    fn numerical_unsolved_on_expired_tighter_stop_frame_reports_stopped() {
        let budget = session::LpOutcome::Unsolved {
            cause: simplex_solve::Cause::Budget,
            bound: None,
        };
        let cancelled = session::LpOutcome::Unsolved {
            cause: simplex_solve::Cause::Cancelled,
            bound: None,
        };
        let optimal = session::LpOutcome::Optimal {
            objective_approx: 0.0,
            safe_bound: None,
            primal_dual_verified: true,
            primal: Vec::new(),
        };
        let infeasible = session::LpOutcome::Infeasible {
            verified: true,
            margin: value::Value::from_i128(1),
        };

        assert!(super::lp_outcome_may_be_stop_affected(&budget));
        assert!(super::frame_stopped_by_stop_cap(
            100,
            Some(50),
            true,
            super::lp_outcome_may_be_stop_affected(&budget)
        ));

        for trouble in [
            simplex_solve::Trouble::Singular,
            simplex_solve::Trouble::PivotInstability,
            simplex_solve::Trouble::Residual,
            simplex_solve::Trouble::Cleanup,
            simplex_solve::Trouble::Certificate,
            simplex_solve::Trouble::Vertex,
            simplex_solve::Trouble::Dual,
        ] {
            let num = session::LpOutcome::Unsolved {
                cause: simplex_solve::Cause::Numerical(trouble),
                bound: None,
            };
            assert!(
                super::lp_outcome_may_be_stop_affected(&num),
                "trouble={trouble:?}"
            );
            assert!(
                super::frame_stopped_by_stop_cap(
                    100,
                    Some(50),
                    true,
                    super::lp_outcome_may_be_stop_affected(&num)
                ),
                "trouble={trouble:?} must report stopped when stop_cap < frame_cap && frame_expired"
            );
            assert!(
                !super::frame_stopped_by_stop_cap(
                    100,
                    Some(100),
                    true,
                    super::lp_outcome_may_be_stop_affected(&num)
                ),
                "trouble={trouble:?} must not report stopped when stop_cap >= frame_cap"
            );
            assert!(
                !super::frame_stopped_by_stop_cap(
                    100,
                    Some(50),
                    false,
                    super::lp_outcome_may_be_stop_affected(&num)
                ),
                "trouble={trouble:?} must not report stopped when frame did not expire"
            );
        }

        for unaffected in [&cancelled, &optimal, &infeasible] {
            assert!(!super::lp_outcome_may_be_stop_affected(unaffected));
            assert!(!super::frame_stopped_by_stop_cap(
                100,
                Some(50),
                true,
                super::lp_outcome_may_be_stop_affected(unaffected)
            ));
        }
    }

    #[test]
    fn par_root_and_stage4_planned_caps_match_roles_and_respect_zero_weights() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let roles = policy::RootRolePolicy::default();
        let spec = super::ParRootCapSpec {
            worker_stage_budget_sub_ticks: wu(50_000),
            root_lp_sub_ticks: wu(4_000),
            nnz: 10,
            round_index: 0,
            dive_share: roles.dive_fractional,
            has_incumbent: false,
            dive_setup_sub_ticks: wu(1_000),
            root_stage_cap: None,
        };
        assert_eq!(
            super::par_root_worker_planned_cap(search::RootTaskRole::CutLoop, spec),
            wu(50_000)
        );
        assert_eq!(
            super::par_root_worker_planned_cap(search::RootTaskRole::AuxLp, spec),
            wu(4_000)
        );
        let dive_cap = super::par_root_worker_planned_cap(search::RootTaskRole::DiveWorker, spec);
        assert_eq!(dive_cap, wu(50_000 * 180 / 1_000).saturating_add(wu(1_000)));

        let mut disabled = spec;
        disabled.dive_share = policy::RootRoleShare::new(0, 1_000, 1_000);
        assert_eq!(
            super::par_root_worker_planned_cap(search::RootTaskRole::DiveWorker, disabled),
            0
        );
        let planned = super::par_root_planned_caps(
            &[
                search::RootTaskRole::CutLoop,
                search::RootTaskRole::AuxLp,
                search::RootTaskRole::DiveWorker,
                search::RootTaskRole::DiveWorker,
            ],
            disabled,
        );
        assert_eq!(planned, vec![wu(50_000), wu(4_000), 0, 0]);
        let wf = super::water_fill_stop_caps(&planned, Some(wu(10_000))).expect("wf");
        assert_eq!(wf, vec![wu(6_000), wu(4_000), 0, 0]);

        // Stage-4 planned caps include completion headroom only when enabled and reserve verify
        // headroom only for workers that actually hold roles.
        let s4 = super::stage4_worker_planned_caps(4, &[(100, true), (200, false)], true, 50, 20);
        assert_eq!(s4, vec![170, 220, 0, 0]);
    }

    #[test]
    fn dive_worker_budget_scales_with_root_roles_and_respects_zero_weight() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let roles = policy::RootRolePolicy::default();
        let large_anchor = wu(20_000);
        let r0 =
            super::dive_worker_budget_sub_ticks(large_anchor, 0, roles.dive_fractional, false, 0);
        let r1 =
            super::dive_worker_budget_sub_ticks(large_anchor, 1, roles.dive_fractional, false, 0);
        let r2 =
            super::dive_worker_budget_sub_ticks(large_anchor, 2, roles.dive_fractional, false, 0);
        assert_eq!(r0, wu(20_000 * 180 / 1_000));
        assert_eq!(r1, r0 >> 1);
        assert_eq!(r2, r0 >> 2);

        let zero_share = policy::RootRoleShare::new(0, 1_000, 1_000);
        assert_eq!(
            super::dive_worker_budget_sub_ticks(large_anchor, 0, zero_share, false, wu(100)),
            0
        );

        let zero_cap_share = policy::RootRoleShare::new(180, 0, 0);
        assert_eq!(
            super::dive_worker_budget_sub_ticks(large_anchor, 0, zero_cap_share, false, wu(100)),
            0
        );

        let huge_anchor = policy::DetBudget::from_ticks(100_000).sub_ticks();
        let cap = roles.dive_fractional.cap_without_incumbent.sub_ticks();
        for round in 0..=4_u32 {
            let shift = round.min(2);
            assert_eq!(
                super::dive_worker_budget_sub_ticks(
                    huge_anchor,
                    round,
                    roles.dive_fractional,
                    false,
                    0
                ),
                cap >> shift
            );
        }

        let setup_sub = wu(300_000);
        let r0_with_setup = super::dive_worker_budget_sub_ticks(
            huge_anchor,
            0,
            roles.dive_fractional,
            false,
            setup_sub,
        );
        assert!(r0_with_setup > policy::DetBudget::from_ticks(512).sub_ticks());
        assert_eq!(
            super::dive_worker_stage_cap(r0_with_setup, None),
            r0_with_setup
        );
        let explicit_cap = policy::DetBudget::from_ticks(640);
        assert_eq!(
            super::dive_worker_stage_cap(r0_with_setup, Some(explicit_cap)),
            explicit_cap.sub_ticks()
        );
        assert_eq!(super::dive_worker_stage_cap(0, Some(explicit_cap)), 0);
    }

    #[test]
    fn aux_lp_budget_scales_with_root_lp_and_model_nnz_without_fixed_wall() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        assert_eq!(
            super::aux_lp_budget_sub_ticks(wu(10_000), wu(4_000), 10),
            wu(4_000)
        );
        assert_eq!(
            super::aux_lp_budget_sub_ticks(wu(64), wu(4_000), 10),
            wu(64)
        );
        assert_eq!(
            super::aux_lp_budget_sub_ticks(wu(50_000), 0, 100),
            wu(6_400)
        );
    }
}
