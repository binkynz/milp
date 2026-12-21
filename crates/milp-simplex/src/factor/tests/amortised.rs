//! Tests for amortised refactorisation triggering, verify-cost scaling, and warmup continuity.

use milp_core::index::Key as _;

use super::harness;
use crate::factor::{self, policy as factor_policy, route};
use crate::policy;
use crate::slot;
use crate::sparse::scattered;

// Updates whose solves each see the factor `growth` entries larger than the update before, four
// solves an update, after a factorisation that cost `cost`. Returns the update that asked for a
// rebuild and why.
fn first_rebuild(
    trigger: policy::RefactorTrigger,
    cost: u64,
    growth: usize,
) -> Option<(u32, factor_policy::Reason)> {
    let mut policy = factor_policy::Policy::new(trigger, 100);
    policy.restart(1_000, cost);
    for update in 1..=1_000_u32 {
        for _ in 0..4 {
            policy.solved(1_000 + growth * (update as usize - 1));
        }
        if let Some(reason) = policy.updated(1.0, 1.0, 0) {
            return Some((update, reason));
        }
    }
    None
}

// The update after which (weighted cost + solves) / updates first rises, by brute force in
// floats.
fn lowest(cost: u64, growth: usize) -> u32 {
    let average = |updates: u32| {
        let solves: f64 = (1..=updates)
            .map(|update| 4.0 * (growth * (update as usize - 1)) as f64)
            .sum();
        ((cost * policy::AMORTISED_COST) as f64 + solves) / f64::from(updates)
    };
    (2..)
        .find(|&updates| average(updates) >= average(updates - 1))
        .unwrap()
}

// Each solve with an update costs its growth in entries; the trigger rebuilds once the work per
// update stops falling, never before the update floor and never past the limit.
#[test]
fn the_amortised_trigger_rebuilds_where_the_work_per_update_is_lowest() {
    for (cost, growth) in [(2_000, 10), (10_000, 10), (5_000, 40), (50, 1), (1, 50)] {
        let expected = lowest(cost, growth).max(policy::UPDATE_LIMIT_MIN);
        assert_eq!(
            first_rebuild(policy::RefactorTrigger::Amortised, cost, growth),
            Some((expected, factor_policy::Reason::Amortised)),
            "cost {cost}, growth {growth}"
        );
        assert_eq!(
            first_rebuild(policy::RefactorTrigger::UpdateLimit, cost, growth),
            Some((
                policy::RefactorTrigger::UpdateLimit.limit(0),
                factor_policy::Reason::UpdateLimit
            ))
        );
    }
    // A factor that does not grow costs its solves nothing more, so only the limit rebuilds it.
    assert_eq!(
        first_rebuild(policy::RefactorTrigger::Amortised, 1_000, 0),
        Some((
            policy::RefactorTrigger::UpdateLimit.limit(0),
            factor_policy::Reason::UpdateLimit
        ))
    );
    // A dear factorisation is amortised over more updates than the scaled limit allows.
    assert_eq!(
        first_rebuild(policy::RefactorTrigger::Amortised, 10_000_000_000, 1),
        Some((
            policy::RefactorTrigger::UpdateLimit.limit(0),
            factor_policy::Reason::UpdateLimit
        ))
    );
}

#[test]
fn only_the_amortised_trigger_raises_the_limit_with_the_rows() {
    for rows in [1, 100, 399, 400, 1_000, 4_000, 1_000_000] {
        assert_eq!(
            policy::RefactorTrigger::UpdateLimit.limit(rows),
            policy::RefactorTrigger::UpdateLimit.limit(0)
        );
        let scaled = (rows / 24).clamp(policy::RefactorTrigger::UpdateLimit.limit(0), 400);
        assert_eq!(
            policy::RefactorTrigger::Amortised.limit(rows),
            scaled,
            "{rows}"
        );
    }
    assert_eq!(policy::RefactorTrigger::Amortised.limit(6_000), 250);

    let mut policy = factor_policy::Policy::new(policy::RefactorTrigger::Amortised, 100);
    assert_eq!(
        policy.limit(),
        policy::RefactorTrigger::UpdateLimit.limit(0)
    );
    policy.begin(7_200);
    assert_eq!(policy.limit(), 300);
    policy.halve();
    assert_eq!(policy.limit(), 150);
    policy.begin(7_200);
    assert_eq!(policy.limit(), 300);
}

// A dense block, so that an update grows the factor and the amortised account moves.
fn dense() -> harness::Problem {
    harness::small(
        &[(0, 1), (0, 1), (0, 1), (0, 1)],
        &[
            &[(0, 4), (1, 1), (2, 1), (3, 1)],
            &[(0, 1), (1, 4), (2, 1), (3, 1)],
            &[(0, 1), (1, 1), (2, 4), (3, 1)],
            &[(0, 1), (1, 1), (2, 1), (3, 4)],
        ],
    )
}

// The account counts the pivots' own solves only: a tableau read or a sample leaves the policy
// as it was, a debug check's solves are put back, and a path solve moves it.
#[test]
fn only_the_paths_solves_move_the_amortised_account() {
    let problem = dense();
    let mut basic = problem.slack();
    let mut factor = factor::Factor::new(
        problem.rows,
        problem.structurals,
        policy::Hypersparsity::On,
        policy::RefactorTrigger::Amortised,
        policy::DenseBump::default(),
    );
    factor.factorise(&mut basic, &problem.matrix).unwrap();
    for column in 0..2 {
        let mut alpha = scattered::Scattered::new(problem.rows);
        factor
            .ftran(
                &problem.column(problem.var(column)),
                &mut alpha,
                route::Purpose::Entering,
            )
            .unwrap();
        factor.update(slot::Position::from_slot(column)).unwrap();
    }

    let mut unit = scattered::Scattered::new(problem.rows);
    unit.add(slot::Position::from_slot(0), 1.0, scattered::Mode::Sparse)
        .unwrap();
    let mut rho = scattered::Scattered::new(problem.rows);
    let before = factor.schedule.policy;
    for purpose in [route::Purpose::Tableau, route::Purpose::Sample] {
        factor.btran(&unit, &mut rho, purpose).unwrap();
        assert_eq!(factor.schedule.policy, before, "{purpose:?}");
    }
    let observed = factor.observed();
    factor.btran(&unit, &mut rho, route::Purpose::Unit).unwrap();
    assert_ne!(factor.schedule.policy, before);
    factor.restore(observed);
    assert_eq!(factor.schedule.policy, before);
}

#[test]
fn amortised_verify_cost_scales_refactor_interval_smoothly_across_ladder() {
    let lu_cost = 2_000_u64;
    let growth = 20_usize;
    let mut prev_rebuild = 0_u32;
    for verify_mult in [0_u64, 1, 4, 16, 32] {
        let verify_cost = lu_cost.saturating_mul(verify_mult);
        let mut policy = factor_policy::Policy::new(policy::RefactorTrigger::Amortised, 4_800);
        policy.begin(4_800);
        policy.restart_with_verify(1_000, lu_cost, verify_cost);
        let mut rebuilt_at = None;
        for update in 1..=policy.limit() {
            for _ in 0..4 {
                policy.solved(1_000 + growth * (update as usize - 1));
            }
            if let Some(reason) = policy.updated(1.0, 1.0, 1_000 + growth * (update as usize)) {
                rebuilt_at = Some((update, reason));
                break;
            }
        }
        let (update, _) = rebuilt_at.expect("expected rebuild within limit");
        assert!(
            update >= prev_rebuild,
            "verify_mult={verify_mult} update={update} < prev={prev_rebuild}"
        );
        prev_rebuild = update;
    }
    assert!(prev_rebuild > policy::UPDATE_LIMIT_MIN);
}

#[test]
fn factor_policy_amortised_warmup_continuity() {
    let sizes = [8_u32, 25, 100, 300];

    // 1. Across synthetic basis sizes m in {8, 25, 100, 300}, amortized trigger respects the
    //    UPDATE_LIMIT_MIN floor (naturally clamped by hard_cap) with no discontinuities at
    //    m = 24 or m = 100.
    for hard_cap in [8_u32, 100_u32] {
        let mut prev_trigger: Option<u32> = None;
        for m in sizes {
            let mut pol = factor_policy::Policy::new(policy::RefactorTrigger::Amortised, m);
            pol.begin(m);
            if hard_cap < pol.limit() {
                pol.set_limit(hard_cap);
            }
            let lu_cost = 350_u64;
            let growth = 20_usize;
            pol.restart(1_000, lu_cost);
            let mut triggered_at = None;
            for update in 1..=pol.limit() {
                for _ in 0..4 {
                    pol.solved(1_000 + growth * (update as usize - 1));
                }
                if let Some(reason) = pol.updated(1.0, 1.0, 1_000) {
                    triggered_at = Some((update, reason));
                    break;
                }
            }
            let (update, reason) = triggered_at.expect("expected trigger within limit");
            assert_eq!(update, policy::UPDATE_LIMIT_MIN.min(hard_cap));
            if hard_cap < policy::UPDATE_LIMIT_MIN {
                assert_eq!(reason, factor_policy::Reason::UpdateLimit);
            }
            if let Some(prev) = prev_trigger {
                assert_eq!(update, prev, "no discontinuity across m={m}");
            }
            prev_trigger = Some(update);
        }
    }

    // 2. Safety triggers (SmallDiagonal, FillGrowth > 2.0) never get skipped before warmup floor.
    let mut diag_pol = factor_policy::Policy::new(policy::RefactorTrigger::Amortised, 100);
    diag_pol.begin(100);
    diag_pol.restart(1_000, 10_000);
    assert_eq!(
        diag_pol.updated(1e-12, 1.0, 1_000),
        Some(factor_policy::Reason::SmallDiagonal)
    );

    let mut fill_pol = factor_policy::Policy::new(policy::RefactorTrigger::Amortised, 100);
    fill_pol.begin(100);
    fill_pol.restart(1_000, 10_000);
    assert_eq!(
        fill_pol.updated(1.0, 1.0, 2_001),
        Some(factor_policy::Reason::FillGrowth)
    );
}
