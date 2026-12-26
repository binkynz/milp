//! Unit tests for the settling solve of the primary root LP.

use std::sync::Arc;

use milp_core::problem::builder;
use milp_core::{clock, domain};
use milp_model::lp_bridge::{completion_working, direct, session};
use milp_model::policy;

use crate::par_root;
use crate::par_root::tests::fixtures;

#[test]
fn primary_infeasible_requires_verified_farkas() {
    assert!(matches!(
        super::settle_primary_infeasible_outcome(true),
        Some(par_root::ParRootOutcome::Infeasible)
    ));
    assert!(super::settle_primary_infeasible_outcome(false).is_none());
}

#[test]
fn settle_cap_ignores_global_remaining_and_preserves_prefix_determinism() {
    // `settle_cap_from_policy` depends only on `root_stage_cap`, never on global remaining.
    let unlim_cap = super::settle_cap_from_policy(None);
    assert_eq!(unlim_cap, policy::DetBudget::from_sub_ticks(u64::MAX / 4));
    let stage_cap = policy::DetBudget::from_ticks(512);
    assert_eq!(super::settle_cap_from_policy(Some(stage_cap)), stage_cap);

    let mut mb = builder::Builder::new();
    let (x, y) = (
        fixtures::add_real(&mut mb, 0, 10),
        fixtures::add_real(&mut mb, 0, 10),
    );
    fixtures::add_row(&mut mb, vec![(x, 1), (y, 1)], domain::Range::AtLeast(3));
    let ctx = fixtures::context(fixtures::minimize(mb, vec![(x, 2), (y, 3)]));
    let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lo"));

    let run_settle = |global_rem: Option<u64>| {
        let pol = policy::MipPolicy::default();
        let mut lp = session::LpSession::from_lowered(Arc::clone(&lowered), pol.lp_bridge);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
        let settle_cap = super::settle_cap_from_policy(pol.search.budgets.root_stage_cap);
        let dec = clk
            .run_with_stop(global_rem, clock::ZeroStop::FloorToOne, |active_clk| {
                completion_working::settle_primary_or_adopt_aux(
                    &mut lp,
                    policy::PositiveCount::const_new(64),
                    settle_cap,
                    None,
                    pol.lp_bridge.aux_settle_adopt_settled,
                    None,
                    active_clk,
                )
            })
            .value
            .expect("settle");
        (dec, clk.spent_sub_ticks())
    };

    let (dec_unlim, spent_unlim) = run_settle(None);
    assert!(matches!(
        dec_unlim,
        completion_working::SettleDecision::PrimaryOptimal { .. }
    ));
    let l2 = spent_unlim.saturating_mul(2).max(1);
    let (dec_l2, spent_l2) = run_settle(Some(l2));
    assert_eq!(dec_l2, dec_unlim);
    assert_eq!(spent_l2, spent_unlim);

    let (dec_l1, _spent_l1) = run_settle(Some(1));
    assert!(matches!(
        dec_l1,
        completion_working::SettleDecision::Unsolved(milp_simplex::solve::Cause::Budget)
    ));
}
