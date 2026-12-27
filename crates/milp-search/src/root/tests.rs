use milp_core::problem::{builder, objective};
use milp_core::{clock, domain, exec};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{lp_cost, metrics};
use milp_model::policy;

use super::budgets;
use super::schedule;
use crate as search;
use crate::epoch;

struct NoopObserver;

impl search::SearchObserver for NoopObserver {
    fn on_event(&mut self, _event: &search::SearchEvent) {}
}

fn dummy_incumbent(obj: i64, n_cols: usize) -> search::IncumbentRecord {
    let rat = number::Rational::from(obj);
    crate::test_support::incumbent(
        heur::PrimalCandidate {
            values: vec![number::Rational::zero(); n_cols],
            objective: rat.clone(),
            source: heur::CandidateSource::Rounding,
            rule: None,
        },
        vec![rat],
    )
}

#[test]
fn par_root_resume_executes_carried_deferred_walk_after_lp_settles() {
    let mut mb = builder::Builder::new();
    let origin =
        milp_core::problem::constraint::Origin::Model(milp_core::problem::constraint::Tag::new(0));
    let vars: Vec<_> = (0..18).map(|_| mb.add_binary().expect("bin")).collect();
    for i in 0..18_usize {
        let u = vars.get(i).copied().unwrap();
        let v = vars.get((i + 1) % 18).copied().unwrap();
        let w = vars.get((i + 2) % 18).copied().unwrap();
        mb.add_linear_domain(
            vec![(u, 1), (v, 1), (w, 1)],
            domain::Range::AtLeast(1),
            origin,
        )
        .expect("cover");
    }
    // LP-feasible, integer-infeasible parity constraint: 2(x0 + x1 + x2) == 3.
    let x0 = vars.first().copied().unwrap();
    let x1 = vars.get(1).copied().unwrap();
    let x2 = vars.get(2).copied().unwrap();
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 2), (x2, 2)],
        domain::Range::Equal(3),
        origin,
    )
    .expect("parity");
    mb.add_level(
        objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1_i64)),
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = std::sync::Arc::new(mb.build().expect("prob"));
    let bundle =
        crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::clone(&prob)).expect("b");
    let ctx =
        std::sync::Arc::new(crate::branch::state::LevelContext::new(bundle, 0, None).unwrap());
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let deferred_plan = crate::before_lp::DeferredWalkPlan {
        stage_plan: crate::before_lp::PreLpStagePlan {
            stage: crate::before_lp::PreLpStage::WalkRepair,
            limit_sub_ticks: wu(16_384),
        },
        remaining_slack_sub_ticks: wu(16_384),
    };
    let mut mip_policy = policy::MipPolicy::default();
    mip_policy.cuts.enabled = policy::Switch::Off;
    mip_policy.search.before_lp_gate.enabled = policy::Switch::Off;
    let mut cut_pool = milp_cuts::pool::CutPool::with_capacity(16);
    let mut fixings = crate::branch::reduced_costs::GlobalFixingTable::new();
    let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
    let mut global_metrics = milp_model::kernel::metrics::Metrics::new();
    let mut heur_scheduler = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
    let mut heur_delta = heur::scheduler::SchedulerDelta::new();
    let mut obs = NoopObserver;
    let susp_in = Box::new(super::SuspendedRootStage {
        point: super::types::RootResumePoint::ParRoot {
            before_lp_fixings: Vec::new(),
            lowered: None,
            root_basis: None,
            root_lb: None,
            root_heur_spent: 0,
            deferred_walk: Some(deferred_plan),
        },
        incumbent: None,
        completion: milp_heur::verify::CompletionAccount::default(),
        candidate_ray: None,
    });
    let _out = super::run_root_stage(
        super::RootStageRequest {
            ctx: &ctx,
            mip_policy: &mip_policy,
            execution: &exec::Execution::Inline,
            carried_incumbent: None,
            exact_held: &[],
            held_levels: milp_core::proof::HeldLevels::AllEarlier,
            cancel: None,
            state: super::types::RootStageResume {
                warm_basis: None,
                resume: Some(susp_in),
                prior_root_lp_sub_ticks: 0,
                prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
            },
            schedule: super::types::RootStageSchedule {
                cut_schedule: super::RootCutSchedule::RunInStage3,
                pre_lp_cap: None,
            },
        },
        super::RootStageTargets {
            cut_pool: &mut cut_pool,
            fixings: &mut fixings,
            global_clock: &mut global_clock,
            global_metrics: &mut global_metrics,
            heur_scheduler: &mut heur_scheduler,
            heur_delta: &mut heur_delta,
            observer: &mut obs,
        },
    )
    .expect("resumed ParRoot with deferred_walk ok");
    assert!(
        heur_scheduler
            .account(heur::RuleFamily::FeasibilityJump)
            .calls
            > 0,
        "resuming RootResumePoint::ParRoot must run carried deferred_walk"
    );
}

#[test]
fn root_stage_cap_bounds_pre_cut_and_stage4_floors_continuously() {
    let one_tick = policy::DetBudget::from_ticks(1).sub_ticks();
    let four_ticks = policy::DetBudget::from_ticks(4).sub_ticks();
    let high_lp = clock::DetClock::work_units_to_sub_ticks(512_000);
    let weights = clock::FamilyWeights::default();

    for cap in [one_tick / 2, one_tick, four_ticks] {
        for n in [16_usize, 512, 16_384] {
            let km = chain_model(n);
            let pre_cap = budgets::pre_cut_heur_cap_sub(&km, weights, Some(cap));
            assert!(
                pre_cap <= cap.max(1),
                "pre-cut {pre_cap} > cap {cap} at n={n}"
            );
        }
        let budgets = budgets::compute_stage4_budgets(high_lp, Some(cap));
        assert!(budgets.base_phase_cap <= cap);
        assert!(budgets.min_stage_floor <= cap);
        assert!(budgets.w_ref <= cap);
    }
}

#[test]
fn smooth_gap_scale_tapers_continuously_below_one_percent() {
    let lb = number::Rational::from(1_000_i64);
    let gaps_and_expected = [
        (1_000_i64, 0.0_f64),
        (1_002_i64, (2.0 / 1_002.0) / 0.05),
        (1_005_i64, (5.0 / 1_005.0) / 0.05),
        (1_010_i64, (10.0 / 1_010.0) / 0.05),
        (1_050_i64, 0.20 + 0.80 * (((50.0 / 1_050.0) - 0.01) / 0.24)),
        (1_250_i64, 0.20 + 0.80 * (((250.0 / 1_250.0) - 0.01) / 0.24)),
        (1_400_i64, 1.0),
        (1_500_i64, 1.0),
    ];

    let mut prev = -1.0_f64;
    for (ub, expected) in gaps_and_expected {
        let inc = dummy_incumbent(ub, 1);
        let scale = super::budgets::smooth_gap_scale_from_ratio(super::budgets::rel_gap_ratio(
            Some(&lb),
            Some(&inc),
        ));
        assert!(
            (scale - expected).abs() < 1e-6,
            "ub={ub}: expected scale {expected}, got {scale}"
        );
        assert!(scale >= prev, "scale must be non-decreasing");
        prev = scale;
    }
}

#[test]
fn minimal_root_init_skips_heavy_stage4_and_small_gap_tapers_stage4() {
    let mut mb = builder::Builder::new();
    let tag = milp_core::problem::constraint::Tag::new(0);
    let mut vars = Vec::with_capacity(6);
    for _ in 0..6 {
        vars.push(mb.add_binary().unwrap());
    }
    for i in 0..6 {
        let u = vars.get(i).copied().unwrap();
        let v = vars.get((i + 1) % 6).copied().unwrap();
        mb.add_linear_domain(
            vec![(u, 1), (v, 1)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
    }
    let terms: Vec<_> = vars.iter().map(|&v| (v, 100)).collect();
    mb.add_level(
        objective::Sense::Minimize,
        terms,
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let mut init_policy = policy::MipPolicy::default();
    init_policy.cuts.enabled = policy::Switch::Off;
    init_policy.search.par_root.enabled = policy::Switch::Off;
    init_policy.search.budgets.root_stage_cap = Some(policy::DetBudget::from_ticks(1));

    let mut obs = NoopObserver;
    let default_ablation = milp_model::ablation::AblationOverrides::default();
    let out = super::super::levels::solve_all_levels_with_ablation(
        super::super::levels::LevelsSolveRequest {
            problem: &prob,
            mip_policy: &init_policy,
            level_overrides: &[],
            ablation: &default_ablation,
            execution: &exec::Execution::Inline,
            warm_starts: &[],
            cancel: None,
        },
        &mut obs,
    )
    .expect("solve succeeds");
    assert_eq!(out.status, search::SolveStatus::Optimal);
    let root_heur_sub = out
        .metrics
        .phase_sub_ticks(milp_model::kernel::metrics::Phase::RootHeuristics);
    let sub_mip_sub = out
        .metrics
        .phase_sub_ticks(milp_model::kernel::metrics::Phase::SubMip);
    assert_eq!(sub_mip_sub, 0, "minimal root_init must not launch sub-MIPs");
    assert!(
        root_heur_sub <= policy::DetBudget::from_ticks(2).sub_ticks(),
        "root_heur_sub {root_heur_sub} exceeded bounded root_init cap"
    );
}

/// The stage-4 anchors track the measured root LP linearly from tiny to huge, with no
/// plateau: rungs straddle 2^31 sub-ticks, where a hidden ceiling would show.
#[test]
fn compute_stage4_budgets_track_the_root_lp_without_floor_or_ceiling() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let ladder = [
        wu(1_000),
        wu(64_000),
        wu(2_000_000),
        (1_u64 << 31) - 1,
        1_u64 << 31,
        (1_u64 << 31) + 1,
        wu(8_900_000),
        wu(64_000_000),
    ];
    let mut prev: Option<(u64, budgets::Stage4Budgets)> = None;
    for root_lp in ladder {
        let b = budgets::compute_stage4_budgets(root_lp, None);
        assert_eq!(b.w_ref, root_lp);
        assert_eq!(b.base_phase_cap, root_lp.saturating_mul(4));
        assert_eq!(b.min_stage_floor, root_lp / 2);
        if let Some((prev_lp, prev_b)) = prev {
            assert!(
                b.base_phase_cap > prev_b.base_phase_cap,
                "plateau at {root_lp}"
            );
            // Continuous: the anchor grows no faster than its input.
            assert!(
                u128::from(b.base_phase_cap) * u128::from(prev_lp)
                    <= u128::from(prev_b.base_phase_cap) * u128::from(root_lp)
            );
        }
        prev = Some((root_lp, b));
    }
}

#[test]
fn effective_stage4_phase_cap_accounts_for_half_prior_heur_without_incumbent() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    for lp in [wu(64_000), wu(2_000_000), wu(8_000_000)] {
        let budgets = budgets::compute_stage4_budgets(lp, None);
        let prior = wu(4_700_000);
        let absent = budgets::effective_stage4_phase_cap(&budgets, 1.0, false, prior, None);
        assert_eq!(absent, budgets.base_phase_cap.saturating_sub(prior / 2));
        let present = budgets::effective_stage4_phase_cap(&budgets, 1.0, true, prior, None);
        assert_eq!(present, budgets.base_phase_cap.saturating_sub(prior));
        let clipped =
            budgets::effective_stage4_phase_cap(&budgets, 1.0, false, prior, Some(wu(500_000)));
        assert_eq!(clipped, wu(500_000).min(absent));
    }
}

/// With an incumbent the roles behind the lead sub-MIP stop at two and a half root LPs, not
/// four, whatever quality the incumbent has; without one every role keeps the full cap.
#[test]
fn trailing_roles_stop_before_the_full_cap_once_an_incumbent_exists() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let trailing = [
        schedule::Stage4PassKind::Constructive,
        schedule::Stage4PassKind::Jump,
        schedule::Stage4PassKind::DiveFractional,
        schedule::Stage4PassKind::Pump,
        schedule::Stage4PassKind::DiveSecondary,
        schedule::Stage4PassKind::CrossoverDins,
    ];
    for lp in [wu(2_000), wu(500_000), wu(8_000_000)] {
        let b = budgets::compute_stage4_budgets(lp, None);
        for scale in [0.05, 0.2, 0.6, 1.0] {
            let cap = |kind, present, spent, stage_cap| {
                budgets::stage4_role_phase_cap(kind, &b, scale, present, spent, stage_cap)
            };
            let full = budgets::effective_stage4_phase_cap(&b, scale, true, 0, None);
            assert_eq!(cap(schedule::Stage4PassKind::LnsRens, true, 0, None), full);
            for kind in trailing {
                let present = cap(kind, true, 0, None);
                assert!(present <= full && present <= lp / 2 * 5);
                assert!(
                    present >= (full / 8 * 5).saturating_sub(1),
                    "{kind:?} at scale {scale}"
                );
                assert_eq!(cap(kind, true, present, None), 0);
                assert!(cap(kind, true, 0, Some(lp / 8)) <= lp / 8);
                assert_eq!(
                    cap(kind, false, lp, None),
                    budgets::effective_stage4_phase_cap(&b, scale, false, lp, None)
                );
            }
        }
    }
}

/// The stage-4 reference is the larger of this epoch's root LP work and the carried cold
/// root solve, rescaled by the nonzero ratio when the model changed.
#[test]
fn root_lp_reference_keeps_the_carried_cold_solve_across_restarts() {
    let km = chain_model(64);
    let nnz = km.total_nnz();
    let mut m = metrics::Metrics::new();
    let cold = 9_000_000_000_u64;
    m.record_phase(metrics::Phase::RootLp, 500_000_000);
    assert_eq!(budgets::root_lp_reference_sub(&m, &km, 0), 500_000_000);
    m.merge_lp_cost(lp_cost::LpCostRecord::measured_anchored(cold, cold, nnz));
    assert_eq!(budgets::root_lp_reference_sub(&m, &km, 0), cold);
    assert_eq!(
        budgets::root_lp_reference_sub(&m, &km, cold),
        cold.saturating_add(500_000_000)
    );
    let mut halved = metrics::Metrics::new();
    halved.merge_lp_cost(lp_cost::LpCostRecord::measured_anchored(
        cold,
        cold,
        nnz.saturating_mul(2),
    ));
    assert_eq!(budgets::root_lp_reference_sub(&halved, &km, 0), cold / 2);
}

/// Pass-0 rounding is priced as setup plus one sweep per polarity mode on the model: it
/// grows with the model across a ladder, never faster than the model.
/// The closing lock-fixing pass is sized by the model and runs only where it costs a small part of
/// the root LP.
#[test]
fn deep_lock_fixing_runs_only_beside_a_costly_root_lp() {
    let gate = policy::BeforeLpGatePolicy::default();
    let mut prev = 0;
    for n in [64, 512, 4_096] {
        let km = chain_model(n);
        let share = |w_ref| budgets::deep_lock_fixing_share(&gate, &km, w_ref);
        let full = share(u64::MAX);
        assert!(full > prev);
        prev = full;
        assert_eq!(share(4 * full), full);
        assert_eq!(share(4 * full - 1), 0);
        assert_eq!(share(0), 0);
    }
}

#[test]
fn closing_lock_fixing_pass_has_its_own_mask_bit() {
    for incumbent in [
        schedule::IncumbentPresence::Absent,
        schedule::IncumbentPresence::Present,
    ] {
        for role in schedule::stage4_role_order(incumbent) {
            assert_eq!(
                role.kind.mask_bit() & super::stage_heuristics::DEEP_LOCK_FIXING_BIT,
                0
            );
        }
    }
}

#[test]
fn rounding_price_scales_with_model_size_without_plateau() {
    let weights = clock::FamilyWeights::default();
    let mut prev: Option<(usize, u64)> = None;
    for n in [20_usize, 2_500, 25_000, 250_000] {
        let km = chain_model(n);
        let price = budgets::rounding_price_sub(&km, weights);
        let costs = epoch::TreeRuleCosts::for_model(&km, weights);
        assert_eq!(price, costs.sweep_call_sub_ticks(3), "n={n}");
        assert_eq!(budgets::pre_cut_heur_cap_sub(&km, weights, None), price);
        if let Some((prev_n, prev_price)) = prev {
            assert!(price > prev_price, "plateau at n={n}");
            assert!(
                u128::from(price) * u128::try_from(prev_n).unwrap()
                    <= u128::from(prev_price) * u128::try_from(n).unwrap() * 2
            );
        }
        prev = Some((n, price));
    }
}

#[test]
fn resumable_root_cuts_persist_lp_session_and_controller_without_re_solve_on_resume() {
    let mut mb = builder::Builder::new();
    let tag = milp_core::problem::constraint::Tag::new(0);
    let vars: Vec<_> = (0..5).map(|_| mb.add_binary().unwrap()).collect();
    for i in 0..5 {
        let u = vars.get(i).copied().unwrap();
        let v = vars.get((i + 1) % 5).copied().unwrap();
        mb.add_linear_domain(
            vec![(u, 1), (v, 1)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
    }
    mb.add_level(
        objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1_i64)),
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = std::sync::Arc::new(mb.build().unwrap());
    let bundle =
        crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::clone(&prob)).unwrap();
    let ctx =
        std::sync::Arc::new(crate::branch::state::LevelContext::new(bundle, 0, None).unwrap());
    let mut mip_policy = policy::MipPolicy::default();
    mip_policy.search.par_root.enabled = policy::Switch::Off;
    mip_policy.search.before_lp_gate.enabled = policy::Switch::Off;
    let execution = exec::Execution::Inline;

    // Slice 1: RootInit defers to RootCuts while persisting solved LpSession.
    // Heuristics stay off until Slice 3 so Slice 1 does not already close the 5-cycle at obj 3.
    let mut init_pol = mip_policy;
    init_pol.heur.enabled = policy::Switch::Off;
    let mut cut_pool = milp_cuts::pool::CutPool::with_capacity(64);
    let mut fixings = crate::branch::reduced_costs::GlobalFixingTable::new();
    let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
    let mut global_metrics = milp_model::kernel::metrics::Metrics::new();
    let mut heur_scheduler = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
    let mut heur_delta = heur::scheduler::SchedulerDelta::new();
    let mut obs = NoopObserver;

    let out1 = super::run_root_stage(
        super::RootStageRequest {
            ctx: &ctx,
            mip_policy: &init_pol,
            execution: &execution,
            carried_incumbent: None,
            exact_held: &[],
            held_levels: milp_core::proof::HeldLevels::AllEarlier,
            cancel: None,
            state: super::types::RootStageResume {
                warm_basis: None,
                resume: None,
                prior_root_lp_sub_ticks: 0,
                prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
            },
            schedule: super::types::RootStageSchedule {
                cut_schedule: super::RootCutSchedule::DeferToNextSlice,
                pre_lp_cap: mip_policy.search.budgets.root_stage_cap,
            },
        },
        super::RootStageTargets {
            cut_pool: &mut cut_pool,
            fixings: &mut fixings,
            global_clock: &mut global_clock,
            global_metrics: &mut global_metrics,
            heur_scheduler: &mut heur_scheduler,
            heur_delta: &mut heur_delta,
            observer: &mut obs,
        },
    )
    .expect("RootInit ok");
    let root_lp_after_init =
        global_metrics.phase_sub_ticks(milp_model::kernel::metrics::Phase::RootLp);
    assert!(root_lp_after_init > 0);
    let super::RootStageOutcome::Stopped {
        suspended: Some(susp1),
        ..
    } = out1
    else {
        panic!("expected Stopped with SuspendedRootStage after DeferToNextSlice");
    };
    assert!(matches!(
        susp1.point,
        super::types::RootResumePoint::RootCuts {
            cut_session: Some(ref sess),
            ..
        } if sess.cut_loop_state.is_none()
    ));

    // Slice 2: tight work_limit stops right inside RootCuts and persists CutLoopController.
    let mut tight_pol = mip_policy;
    tight_pol.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(
        global_clock.cumulative_sub_ticks().saturating_add(1),
    ));
    let out2 = super::run_root_stage(
        super::RootStageRequest {
            ctx: &ctx,
            mip_policy: &tight_pol,
            execution: &execution,
            carried_incumbent: None,
            exact_held: &[],
            held_levels: milp_core::proof::HeldLevels::AllEarlier,
            cancel: None,
            state: super::types::RootStageResume {
                warm_basis: None,
                resume: Some(susp1),
                prior_root_lp_sub_ticks: root_lp_after_init,
                prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
            },
            schedule: super::types::RootStageSchedule {
                cut_schedule: super::RootCutSchedule::RunInStage3Resumable,
                pre_lp_cap: tight_pol.search.budgets.root_stage_cap,
            },
        },
        super::RootStageTargets {
            cut_pool: &mut cut_pool,
            fixings: &mut fixings,
            global_clock: &mut global_clock,
            global_metrics: &mut global_metrics,
            heur_scheduler: &mut heur_scheduler,
            heur_delta: &mut heur_delta,
            observer: &mut obs,
        },
    )
    .expect("Resumed tight RootCuts ok");
    let root_lp_after_tight =
        global_metrics.phase_sub_ticks(milp_model::kernel::metrics::Phase::RootLp);
    assert_eq!(
        root_lp_after_tight, root_lp_after_init,
        "resuming RootCuts with persisted LpSession must not re-solve initial RootLp"
    );
    let super::RootStageOutcome::Stopped {
        suspended: Some(susp2),
        ..
    } = out2
    else {
        panic!("expected Stopped mid-RootCuts under tight work_limit");
    };
    assert!(matches!(
        susp2.point,
        super::types::RootResumePoint::RootCuts {
            cut_session: Some(ref sess),
            ..
        } if sess.cut_loop_state.is_some()
    ));

    // Slice 3: unlimited resume completes RootCuts and closes 5-cycle at Node 0.
    let out3 = super::run_root_stage(
        super::RootStageRequest {
            ctx: &ctx,
            mip_policy: &mip_policy,
            execution: &execution,
            carried_incumbent: None,
            exact_held: &[],
            held_levels: milp_core::proof::HeldLevels::AllEarlier,
            cancel: None,
            state: super::types::RootStageResume {
                warm_basis: None,
                resume: Some(susp2),
                prior_root_lp_sub_ticks: root_lp_after_tight,
                prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
            },
            schedule: super::types::RootStageSchedule {
                cut_schedule: super::RootCutSchedule::RunInStage3Resumable,
                pre_lp_cap: mip_policy.search.budgets.root_stage_cap,
            },
        },
        super::RootStageTargets {
            cut_pool: &mut cut_pool,
            fixings: &mut fixings,
            global_clock: &mut global_clock,
            global_metrics: &mut global_metrics,
            heur_scheduler: &mut heur_scheduler,
            heur_delta: &mut heur_delta,
            observer: &mut obs,
        },
    )
    .expect("Resumed completion ok");
    assert!(matches!(out3, super::RootStageOutcome::Optimal { .. }));
}

#[test]
fn opening_root_lp_cutoff_proves_root_without_resolve_in_deferred_cuts() {
    let mut mb = builder::Builder::new();
    let tag = milp_core::problem::constraint::Tag::new(0);
    let vars: Vec<_> = (0..5).map(|_| mb.add_binary().unwrap()).collect();
    for i in 0..5 {
        let u = vars.get(i).copied().unwrap();
        let v = vars.get((i + 1) % 5).copied().unwrap();
        mb.add_linear_domain(
            vec![(u, 1), (v, 1)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
    }
    mb.add_level(
        objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1_i64)),
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = std::sync::Arc::new(mb.build().unwrap());
    let bundle =
        crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::clone(&prob)).unwrap();
    let ctx =
        std::sync::Arc::new(crate::branch::state::LevelContext::new(bundle, 0, None).unwrap());
    let mut mip_policy = policy::MipPolicy::default();
    mip_policy.search.par_root.enabled = policy::Switch::Off;
    mip_policy.search.before_lp_gate.enabled = policy::Switch::Off;
    let execution = exec::Execution::Inline;
    let optimal_inc = crate::test_support::incumbent(
        heur::PrimalCandidate {
            values: vec![
                number::Rational::from(1_i64),
                number::Rational::from(0_i64),
                number::Rational::from(1_i64),
                number::Rational::from(0_i64),
                number::Rational::from(1_i64),
            ],
            objective: number::Rational::from(3_i64),
            source: heur::CandidateSource::Rounding,
            rule: None,
        },
        vec![number::Rational::from(3_i64)],
    );

    let mut cut_pool = milp_cuts::pool::CutPool::with_capacity(64);
    let mut fixings = crate::branch::reduced_costs::GlobalFixingTable::new();
    let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
    let mut global_metrics = milp_model::kernel::metrics::Metrics::new();
    let mut heur_scheduler = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
    let mut heur_delta = heur::scheduler::SchedulerDelta::new();
    let mut obs = NoopObserver;

    // Slice 1: opening root LP stops at safe_lp_cutoff = 2 (bound 2.5 -> ceil 3), leaving no
    // primal point while deferring RootCuts.
    let out1 = super::run_root_stage(
        super::RootStageRequest {
            ctx: &ctx,
            mip_policy: &mip_policy,
            execution: &execution,
            carried_incumbent: Some(optimal_inc),
            exact_held: &[],
            held_levels: milp_core::proof::HeldLevels::AllEarlier,
            cancel: None,
            state: super::types::RootStageResume {
                warm_basis: None,
                resume: None,
                prior_root_lp_sub_ticks: 0,
                prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
            },
            schedule: super::types::RootStageSchedule {
                cut_schedule: super::RootCutSchedule::DeferToNextSlice,
                pre_lp_cap: mip_policy.search.budgets.root_stage_cap,
            },
        },
        super::RootStageTargets {
            cut_pool: &mut cut_pool,
            fixings: &mut fixings,
            global_clock: &mut global_clock,
            global_metrics: &mut global_metrics,
            heur_scheduler: &mut heur_scheduler,
            heur_delta: &mut heur_delta,
            observer: &mut obs,
        },
    )
    .expect("RootInit cutoff ok");
    let root_lp_after_init =
        global_metrics.phase_sub_ticks(milp_model::kernel::metrics::Phase::RootLp);
    let lp_solves_after_init = global_metrics.lp_solves();
    let super::RootStageOutcome::Stopped {
        suspended: Some(susp1),
        ..
    } = out1
    else {
        panic!("expected Stopped with SuspendedRootStage after DeferToNextSlice");
    };
    assert!(matches!(
        susp1.point,
        super::types::RootResumePoint::RootCuts {
            ref root_lb,
            ref lp_primals,
            ..
        } if root_lb.as_ref() == Some(&number::Rational::from(3_i64)) && lp_primals.is_none()
    ));

    // Slice 2: deferred RootCuts sees the exact bound already meets the incumbent and returns
    // Optimal without re-solving the root LP.
    let out2 = super::run_root_stage(
        super::RootStageRequest {
            ctx: &ctx,
            mip_policy: &mip_policy,
            execution: &execution,
            carried_incumbent: None,
            exact_held: &[],
            held_levels: milp_core::proof::HeldLevels::AllEarlier,
            cancel: None,
            state: super::types::RootStageResume {
                warm_basis: None,
                resume: Some(susp1),
                prior_root_lp_sub_ticks: root_lp_after_init,
                prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
            },
            schedule: super::types::RootStageSchedule {
                cut_schedule: super::RootCutSchedule::RunInStage3Resumable,
                pre_lp_cap: mip_policy.search.budgets.root_stage_cap,
            },
        },
        super::RootStageTargets {
            cut_pool: &mut cut_pool,
            fixings: &mut fixings,
            global_clock: &mut global_clock,
            global_metrics: &mut global_metrics,
            heur_scheduler: &mut heur_scheduler,
            heur_delta: &mut heur_delta,
            observer: &mut obs,
        },
    )
    .expect("Resumed cutoff ok");
    let super::RootStageOutcome::Optimal { dual_bound, .. } = out2 else {
        panic!("expected Optimal without running cut loop");
    };
    assert_eq!(dual_bound, number::Rational::from(3_i64));
    assert_eq!(
        global_metrics.phase_sub_ticks(milp_model::kernel::metrics::Phase::RootLp),
        root_lp_after_init,
        "deferred RootCuts must not spend RootLp work on a proven root"
    );
    assert_eq!(
        global_metrics.lp_solves(),
        lp_solves_after_init,
        "deferred RootCuts must not re-solve a proven root"
    );
}

#[test]
fn stage4_pass0_runs_when_positive_gap_is_below_one_percent() {
    let mut mb = builder::Builder::new();
    let tag = milp_core::problem::constraint::Tag::new(0);
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    for &(u, v) in &[(x0, x1), (x1, x2), (x2, x0)] {
        mb.add_linear_domain(
            vec![(u, 1), (v, 1)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
    }
    // Fractional LP relaxation is 100_000 + 301.5; warm start (0, 1, 1) gives 100_403 (< 0.11% gap),
    // while integer optimum (1, 1, 0) gives 100_401. Pass 0 must still run below 1% gap.
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 200), (x1, 201), (x2, 202)],
        100_000_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let mut mip_policy = policy::MipPolicy::default();
    mip_policy.cuts.enabled = policy::Switch::Off;
    mip_policy.search.par_root.enabled = policy::Switch::Off;
    let warm = vec![vec![
        number::Rational::from(0_i64),
        number::Rational::from(1_i64),
        number::Rational::from(1_i64),
    ]];
    let mut obs = NoopObserver;
    let default_ablation = milp_model::ablation::AblationOverrides::default();
    let out = super::super::levels::solve_all_levels_with_ablation(
        super::super::levels::LevelsSolveRequest {
            problem: &prob,
            mip_policy: &mip_policy,
            level_overrides: &[],
            ablation: &default_ablation,
            execution: &exec::Execution::Inline,
            warm_starts: &warm,
            cancel: None,
        },
        &mut obs,
    )
    .expect("solve succeeds");
    assert_eq!(out.status, search::SolveStatus::Optimal);
    let inc = out.incumbent.expect("optimal incumbent");
    assert_eq!(
        inc.rank_objectives.first().cloned(),
        Some(number::Rational::from(100_401_i64))
    );
}

#[test]
fn stage4_pass0_groups_rounding_and_constructive_rules_first() {
    assert_eq!(
        schedule::stage4_pass0_rules(schedule::IncumbentPresence::Present),
        &[heur::RuleFamily::Rounding, heur::RuleFamily::SetCover,]
    );
    // The LP-guided shift runs in the fractional dive role, ahead of the dive.
    assert_eq!(
        schedule::DIVE_FRACTIONAL_RULES.first(),
        Some(&heur::RuleFamily::Shift)
    );
    // Without an incumbent, fix-and-propagate, implication-graph, and rapid constructive
    // rules keep running after the root LP.
    let without = schedule::stage4_pass0_rules(schedule::IncumbentPresence::Absent);
    assert_eq!(without.first(), Some(&heur::RuleFamily::Rounding));
    for rule in [
        heur::RuleFamily::LockFixing,
        heur::RuleFamily::DepGraph,
        heur::RuleFamily::RapidClique,
    ] {
        assert!(
            without.contains(&rule),
            "{rule:?} must run without an incumbent"
        );
    }
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let w_ref = wu(1_048_576);
    let phase_cap = wu(10_000_000);
    assert_eq!(
        schedule::stage4_rens_cap(phase_cap, w_ref, false),
        w_ref / 4
    );
    // Without an incumbent RENS takes half the phase, however large.
    for phase in [wu(2_000_000), phase_cap, wu(64_000_000)] {
        assert_eq!(schedule::stage4_rens_cap(phase, w_ref, true), phase / 2);
    }
}

fn chain_model(n: usize) -> milp_model::kernel::model::Model {
    let mut b = builder::Builder::new();
    let cols: Vec<_> = (0..n).filter_map(|_| b.add_binary().ok()).collect();
    for pair in cols.windows(2) {
        if let [x, y] = pair {
            let _ = b.add_linear(
                [(*x, 1_i64), (*y, 1_i64)],
                milp_core::problem::scalar::LinearRange::le(1_i64),
                milp_core::problem::constraint::Origin::Model(
                    milp_core::problem::constraint::Tag::new(0),
                ),
            );
        }
    }
    let terms: Vec<_> = cols.iter().map(|c| (*c, -1_i64)).collect();
    let _ = b.add_level(
        objective::Sense::Minimize,
        terms,
        0_i64,
        objective::HoldRule::Exact,
    );
    let prob = b.build().expect("problem");
    milp_model::kernel::model::Model::from_problem(&prob).expect("model")
}

/// Root sub-MIP admission follows the priced useful-call cost with no fixed floor: across
/// root-LP, model-size, incumbent and rule-count (K = 1, 2, 3) ladders, an LNS role is admitted
/// exactly when the phase left at its turn affords its cheapest rule's useful call, its grant
/// covers that call, admissions never shrink as the root LP grows, and the batch fits the phase.
#[test]
fn root_lns_admission_is_priced_and_continuous_across_ladders() {
    let weights = clock::FamilyWeights::default();
    let roles = policy::RootRolePolicy::default();
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let sched = heur::scheduler::HeurScheduler::default();
    let mut prev_setup = 0_u64;
    for n in [16_usize, 256, 4_096] {
        let km = chain_model(n);
        let setup = milp_heur::scheduler::LnsCostPrior::for_model(&weights, &km, 0).setup_sub_ticks;
        assert!(
            setup > prev_setup,
            "setup grows with the model ({n} columns)"
        );
        prev_setup = setup;
        for (incumbent, k) in [
            (schedule::IncumbentPresence::Absent, 1),
            (schedule::IncumbentPresence::Present, 3),
        ] {
            let order = schedule::stage4_role_order(incumbent);
            let mut prev_admitted = 0_usize;
            for w in [
                2_048_u64,
                8_192,
                32_768,
                65_536,
                131_072,
                262_144,
                1 << 20,
                1 << 22,
            ] {
                let w_ref = wu(w);
                let phase_cap = w_ref.saturating_mul(4);
                let prior = milp_heur::scheduler::LnsCostPrior::for_model(&weights, &km, w_ref);
                let batch =
                    schedule::stage4_concurrent_roles(schedule::Stage4ConcurrentRoleInput {
                        order: &order,
                        roles: &roles,
                        incumbent,
                        completed_mask: schedule::Stage4PassKind::Constructive.mask_bit(),
                        lns_cap: policy::SubMipPolicy::default().submip_work_cap.sub_ticks(),
                        pool_len: 2,
                        phase_cap,
                        rem_phase: phase_cap,
                        rem_trailing: phase_cap,
                        w_ref,
                        lns_cost: schedule::LnsRoleCost {
                            sched: &sched,
                            prior,
                            submip: &policy::SubMipPolicy::default(),
                        },
                        setup_sub: 0,
                    });
                let total: u64 = batch.iter().map(|r| r.budget_sub_ticks).sum();
                assert!(total <= phase_cap);
                let mut rem = phase_cap;
                let mut admitted = 0_usize;
                let submip_default = policy::SubMipPolicy::default();
                for role in order.iter().filter(|r| r.kind.runs_concurrently()) {
                    let Some(rules) =
                        schedule::stage4_role_rules(role.kind, incumbent, 2, &submip_default)
                    else {
                        continue;
                    };
                    let got = batch.iter().find(|b| b.kind == role.kind);
                    if role.kind.is_lns() {
                        if role.kind == schedule::Stage4PassKind::LnsRens {
                            assert_eq!(rules.len(), k);
                        }
                        let need = schedule::lns_useful_need_sub_ticks(
                            &sched,
                            prior,
                            rules,
                            &submip_default,
                        );
                        assert_eq!(got.is_some(), need <= rem, "n={n} w={w} K={k}");
                        if let Some(g) = got {
                            assert!(g.budget_sub_ticks >= need);
                            admitted += 1;
                        }
                    }
                    rem = rem.saturating_sub(got.map_or(0, |g| g.budget_sub_ticks));
                }
                assert!(admitted >= prev_admitted, "n={n} w={w} K={k}");
                prev_admitted = admitted;
            }
            assert_eq!(prev_admitted, 1, "the largest root LP admits the LNS role");
        }
    }
}

#[test]
fn root_lns_need_is_capped_at_submip_work_cap_across_large_root_lp_ladder() {
    let weights = clock::FamilyWeights::default();
    let roles = policy::RootRolePolicy::default();
    let submip = policy::SubMipPolicy::default();
    let cap = submip.submip_work_cap.sub_ticks();
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let sched = heur::scheduler::HeurScheduler::default();

    for n in [16_usize, 256, 4_096] {
        let km = chain_model(n);
        for &root_lp_wu in &[500_000_u64, 1_500_000, 4_000_000, 12_000_000] {
            let w_ref = wu(root_lp_wu);
            let prior = heur::scheduler::LnsCostPrior::for_model(&weights, &km, w_ref);
            for (incumbent, k) in [
                (schedule::IncumbentPresence::Absent, 1_usize),
                (schedule::IncumbentPresence::Present, 3_usize),
            ] {
                let order = schedule::stage4_role_order(incumbent);
                let rules = schedule::stage4_role_rules(
                    schedule::Stage4PassKind::LnsRens,
                    incumbent,
                    2,
                    &submip,
                )
                .expect("LnsRens rules");
                assert_eq!(rules.len(), k);
                let need = schedule::lns_useful_need_sub_ticks(&sched, prior, rules, &submip);
                assert!(
                    need <= cap,
                    "uncapped need leaked above submip_work_cap on n={n} root_lp={root_lp_wu}"
                );
                if root_lp_wu >= 1_500_000 {
                    assert_eq!(need, cap);
                    if let Some(cd_rules) = schedule::stage4_role_rules(
                        schedule::Stage4PassKind::CrossoverDins,
                        incumbent,
                        2,
                        &submip,
                    ) {
                        assert_eq!(cd_rules.len(), 2);
                        assert_eq!(
                            schedule::lns_useful_need_sub_ticks(&sched, prior, cd_rules, &submip),
                            cap
                        );
                    }
                    assert!(budgets::should_dispatch_parallel_stage4(
                        incumbent.is_present(),
                        wu(3_000_000),
                        need,
                    ));
                    let too_tight_rem = cap.saturating_sub(1);
                    let masked_for_lns = schedule::Stage4PassKind::Constructive.mask_bit()
                        | schedule::Stage4PassKind::Jump.mask_bit()
                        | schedule::Stage4PassKind::DiveFractional.mask_bit()
                        | schedule::Stage4PassKind::Pump.mask_bit()
                        | schedule::Stage4PassKind::DiveSecondary.mask_bit();
                    let rejected_batch =
                        schedule::stage4_concurrent_roles(schedule::Stage4ConcurrentRoleInput {
                            order: &order,
                            roles: &roles,
                            incumbent,
                            completed_mask: masked_for_lns,
                            lns_cap: cap,
                            pool_len: 2,
                            phase_cap: w_ref.saturating_mul(4),
                            rem_phase: too_tight_rem,
                            rem_trailing: too_tight_rem,
                            w_ref,
                            lns_cost: schedule::LnsRoleCost {
                                sched: &sched,
                                prior,
                                submip: &submip,
                            },
                            setup_sub: 0,
                        });
                    assert!(
                        !rejected_batch
                            .iter()
                            .any(|r| r.kind == schedule::Stage4PassKind::LnsRens)
                    );
                    let admitted_rem = wu(3_000_000);
                    let batch =
                        schedule::stage4_concurrent_roles(schedule::Stage4ConcurrentRoleInput {
                            order: &order,
                            roles: &roles,
                            incumbent,
                            completed_mask: masked_for_lns,
                            lns_cap: cap,
                            pool_len: 2,
                            phase_cap: w_ref.saturating_mul(4),
                            rem_phase: admitted_rem,
                            rem_trailing: admitted_rem,
                            w_ref,
                            lns_cost: schedule::LnsRoleCost {
                                sched: &sched,
                                prior,
                                submip: &submip,
                            },
                            setup_sub: 0,
                        });
                    let lns_role = batch
                        .iter()
                        .find(|r| r.kind == schedule::Stage4PassKind::LnsRens)
                        .expect("capped need fits 3M WU phase budget");
                    assert!(lns_role.budget_sub_ticks >= need);
                    assert!(lns_role.budget_sub_ticks <= admitted_rem);
                }
            }
        }
    }

    // Measured ExpiredBeforeRoot sample (2 * cap) also caps at submip_work_cap, while
    // submip.enabled == Off / submip_work_cap == 0 suppresses LNS roles cleanly without
    // blocking other Stage-4 roles or parallel dispatch.
    let km = chain_model(256);
    let prior = heur::scheduler::LnsCostPrior::for_model(&weights, &km, wu(4_000_000));
    let mut sched_exp = heur::scheduler::HeurScheduler::default();
    sched_exp.record_submip_reach(
        heur::RuleFamily::Rens,
        cap,
        heur::submip::SubMipReach::ExpiredBeforeRoot,
    );
    let rules = [heur::RuleFamily::Rens];
    assert_eq!(
        schedule::lns_useful_need_sub_ticks(&sched_exp, prior, &rules, &submip),
        cap
    );

    let mut disabled_submip = policy::SubMipPolicy::default();
    disabled_submip.enabled = policy::Switch::Off;
    disabled_submip.submip_work_cap = policy::DetBudget::ZERO;
    assert!(
        schedule::stage4_role_rules(
            schedule::Stage4PassKind::LnsRens,
            schedule::IncumbentPresence::Present,
            2,
            &disabled_submip,
        )
        .is_none()
    );
    assert_eq!(
        schedule::lns_useful_need_sub_ticks(&sched_exp, prior, &rules, &disabled_submip),
        0
    );
    assert!(budgets::should_dispatch_parallel_stage4(
        true,
        wu(100_000),
        0
    ));
    let order_present = schedule::stage4_role_order(schedule::IncumbentPresence::Present);
    let batch_disabled = schedule::stage4_concurrent_roles(schedule::Stage4ConcurrentRoleInput {
        order: &order_present,
        roles: &roles,
        incumbent: schedule::IncumbentPresence::Present,
        completed_mask: schedule::Stage4PassKind::Constructive.mask_bit(),
        lns_cap: 0,
        pool_len: 2,
        phase_cap: wu(16_000_000),
        rem_phase: wu(16_000_000),
        rem_trailing: wu(16_000_000),
        w_ref: wu(4_000_000),
        lns_cost: schedule::LnsRoleCost {
            sched: &sched_exp,
            prior,
            submip: &disabled_submip,
        },
        setup_sub: 0,
    });
    assert!(!batch_disabled.iter().any(|r| r.kind.is_lns()));
    assert!(batch_disabled.iter().any(|r| !r.kind.is_lns()));
}

/// The LP-guided roles (dives and pump) receive the priced model setup on top of their
/// policy share and every other role is unchanged; the setup grows with model size across
/// a ladder, so large models keep the same search allowance after paying their setup.
#[test]
fn lp_role_setup_is_added_only_to_lp_guided_roles_and_scales_with_model() {
    let weights = clock::FamilyWeights::default();
    let roles = policy::RootRolePolicy::default();
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let mut prev_setup = 0_u64;
    for n in [16_usize, 256, 4_096] {
        let km = chain_model(n);
        let setup = super::schedule::lp_role_setup_sub_ticks(&weights, &km);
        assert!(
            setup > prev_setup,
            "setup must grow with the model ({n} columns)"
        );
        prev_setup = setup;
        for incumbent in [
            schedule::IncumbentPresence::Absent,
            schedule::IncumbentPresence::Present,
        ] {
            for kind in [
                schedule::Stage4PassKind::Constructive,
                schedule::Stage4PassKind::Jump,
                schedule::Stage4PassKind::LnsRens,
                schedule::Stage4PassKind::DiveFractional,
                schedule::Stage4PassKind::Pump,
                schedule::Stage4PassKind::DiveSecondary,
                schedule::Stage4PassKind::CrossoverDins,
            ] {
                let share = |setup_sub| {
                    schedule::stage4_role_share(schedule::Stage4ShareInput {
                        roles: &roles,
                        kind,
                        incumbent,
                        phase_cap: wu(1_048_576),
                        w_ref: wu(262_144),
                        lns_cap: policy::SubMipPolicy::default().submip_work_cap.sub_ticks(),
                        setup_sub,
                    })
                };
                let lp_guided = matches!(
                    kind,
                    schedule::Stage4PassKind::DiveFractional
                        | schedule::Stage4PassKind::Pump
                        | schedule::Stage4PassKind::DiveSecondary
                );
                let added = share(setup).saturating_sub(share(0));
                assert_eq!(added, if lp_guided { setup } else { 0 }, "{kind:?}");
            }
        }
    }
}

fn concurrent_roles(
    incumbent: schedule::IncumbentPresence,
    phase_cap: u64,
    w_ref: u64,
) -> Vec<schedule::Stage4WorkerRole> {
    concurrent_roles_with_trailing(incumbent, phase_cap, w_ref, phase_cap)
}

fn concurrent_roles_with_trailing(
    incumbent: schedule::IncumbentPresence,
    phase_cap: u64,
    w_ref: u64,
    rem_trailing: u64,
) -> Vec<schedule::Stage4WorkerRole> {
    let roles = policy::RootRolePolicy::default();
    let order = schedule::stage4_role_order(incumbent);
    schedule::stage4_concurrent_roles(schedule::Stage4ConcurrentRoleInput {
        order: &order,
        roles: &roles,
        incumbent,
        completed_mask: schedule::Stage4PassKind::Constructive.mask_bit(),
        lns_cap: policy::SubMipPolicy::default().submip_work_cap.sub_ticks(),
        pool_len: 1,
        phase_cap,
        rem_phase: phase_cap,
        rem_trailing,
        w_ref,
        lns_cost: schedule::LnsRoleCost {
            sched: &heur::scheduler::HeurScheduler::default(),
            prior: ZERO_LNS_PRIOR,
            submip: &policy::SubMipPolicy::default(),
        },
        setup_sub: 0,
    })
}

/// The concurrent batch holds back the roles behind the lead sub-MIP, never the sub-MIP itself.
#[test]
fn concurrent_trailing_roles_share_what_the_trailing_cap_leaves() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let present = schedule::IncumbentPresence::Present;
    let phase_cap = wu(4_000_000);
    let w_ref = wu(1_000_000);
    let is_rens = |r: &schedule::Stage4WorkerRole| r.kind == schedule::Stage4PassKind::LnsRens;
    let full = concurrent_roles(present, phase_cap, w_ref);
    let rens = full.iter().find(|r| is_rens(r)).expect("rens role");

    for rem_trailing in [0, wu(1), rens.budget_sub_ticks, wu(600_000), phase_cap] {
        let batch = concurrent_roles_with_trailing(present, phase_cap, w_ref, rem_trailing);
        assert_eq!(batch.iter().find(|r| is_rens(r)), Some(rens));
        let trailing: u64 = batch
            .iter()
            .filter(|r| !is_rens(r))
            .map(|r| r.budget_sub_ticks)
            .sum();
        assert!(trailing <= rem_trailing.saturating_sub(rens.budget_sub_ticks));
    }
    assert_eq!(
        concurrent_roles_with_trailing(present, phase_cap, w_ref, phase_cap),
        full
    );
}

#[test]
fn discovery_rens_keeps_completion_headroom_for_its_plunge() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let phase_cap = wu(8_388_608);
    for (incumbent, expected) in [
        (schedule::IncumbentPresence::Absent, true),
        (schedule::IncumbentPresence::Present, false),
    ] {
        let roles = concurrent_roles(incumbent, phase_cap, wu(2_097_152));
        let rens = roles
            .iter()
            .find(|r| r.kind == schedule::Stage4PassKind::LnsRens)
            .expect("rens role");
        assert_eq!(rens.uses_completion_headroom(), expected, "{incumbent:?}");
        let pump = roles
            .iter()
            .find(|r| r.kind == schedule::Stage4PassKind::Pump)
            .expect("pump role");
        assert!(!pump.uses_completion_headroom());
    }
}

const ZERO_LNS_PRIOR: milp_heur::scheduler::LnsCostPrior = milp_heur::scheduler::LnsCostPrior {
    setup_sub_ticks: 0,
    lp_sub_ticks: 0,
    dive_sub_ticks: 0,
};

#[test]
fn stage4_role_shares_are_independent_of_worker_count_and_cover_every_role_once() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let roles_policy = policy::RootRolePolicy::default();
    for incumbent in [
        schedule::IncumbentPresence::Absent,
        schedule::IncumbentPresence::Present,
    ] {
        let mut prev_total = 0_u64;
        for phase_cap in [wu(65_536), wu(500_000), wu(2_097_152), wu(12_000_000)] {
            let w_ref = phase_cap / 4;
            let roles = concurrent_roles(incumbent, phase_cap, w_ref);
            assert!(!roles.is_empty());
            let total: u64 = roles.iter().map(|r| r.budget_sub_ticks).sum();
            assert!(
                total <= phase_cap,
                "role shares {total} exceed anchor {phase_cap}"
            );
            assert!(total >= prev_total, "role shares must grow with the anchor");
            prev_total = total;
            for role in &roles {
                assert!(role.kind.runs_concurrently());
                let sequential = schedule::stage4_role_share(schedule::Stage4ShareInput {
                    roles: &roles_policy,
                    kind: role.kind,
                    incumbent,
                    phase_cap,
                    w_ref,
                    lns_cap: policy::SubMipPolicy::default().submip_work_cap.sub_ticks(),
                    setup_sub: 0,
                });
                assert_eq!(
                    role.budget_sub_ticks,
                    sequential.min(phase_cap),
                    "a concurrent role must get its main-thread share"
                );
            }
            for num_workers in [1_usize, 2, 3, 4, 8] {
                let mut seen = vec![0_u32; roles.len()];
                for w in 0..num_workers {
                    let wid = clock::WorkerId::new(u16::try_from(w).unwrap_or(0));
                    for idx in schedule::stage4_worker_role_indices(
                        wid,
                        num_workers.min(roles.len()),
                        roles.len(),
                    ) {
                        if let Some(slot) = seen.get_mut(idx) {
                            *slot += 1;
                        }
                    }
                }
                assert!(
                    seen.iter().all(|&c| c == 1),
                    "every role must run exactly once with {num_workers} workers"
                );
            }
        }
        // Sequential-only roles remain for the main thread after the concurrent batch.
        assert!(schedule::stage4_role_order(incumbent).iter().any(
            |r| !r.kind.runs_concurrently() && r.kind != schedule::Stage4PassKind::Constructive
        ));
    }

    let absent = concurrent_roles(
        schedule::IncumbentPresence::Absent,
        wu(8_388_608),
        wu(2_097_152),
    );
    let kinds: Vec<_> = absent.iter().map(|r| r.kind).collect();
    assert_eq!(
        kinds,
        [
            schedule::Stage4PassKind::DiveFractional,
            schedule::Stage4PassKind::Pump,
            schedule::Stage4PassKind::LnsRens,
            schedule::Stage4PassKind::Jump,
        ]
    );
    assert_eq!(
        absent.last().map(|r| r.rules),
        Some(&[heur::RuleFamily::FeasibilityJump][..])
    );
    let present = concurrent_roles(
        schedule::IncumbentPresence::Present,
        wu(8_388_608),
        wu(2_097_152),
    );
    assert_eq!(
        present.first().map(|r| r.kind),
        Some(schedule::Stage4PassKind::LnsRens)
    );
    assert!(
        present
            .iter()
            .any(|r| r.rules == schedule::CUTOFF_JUMP_RULES)
    );
}

#[test]
fn stage4_concurrent_batch_never_exceeds_the_remaining_phase_budget() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let roles = policy::RootRolePolicy::default();
    for incumbent in [
        schedule::IncumbentPresence::Absent,
        schedule::IncumbentPresence::Present,
    ] {
        let order = schedule::stage4_role_order(incumbent);
        let phase_cap = wu(8_388_608);
        let full: u64 = concurrent_roles(incumbent, phase_cap, wu(2_097_152))
            .iter()
            .map(|r| r.budget_sub_ticks)
            .sum();
        // Ladder of remaining budgets from ample down to tighter than one role's share.
        for rem_phase in [full, full / 2, full / 4, full / 16] {
            let batch = schedule::stage4_concurrent_roles(schedule::Stage4ConcurrentRoleInput {
                order: &order,
                roles: &roles,
                incumbent,
                completed_mask: schedule::Stage4PassKind::Constructive.mask_bit(),
                lns_cap: policy::SubMipPolicy::default().submip_work_cap.sub_ticks(),
                pool_len: 1,
                phase_cap,
                rem_phase,
                rem_trailing: rem_phase,
                w_ref: wu(2_097_152),
                lns_cost: schedule::LnsRoleCost {
                    sched: &heur::scheduler::HeurScheduler::default(),
                    prior: ZERO_LNS_PRIOR,
                    submip: &policy::SubMipPolicy::default(),
                },
                setup_sub: 0,
            });
            assert!(!batch.is_empty());
            let total: u64 = batch.iter().map(|r| r.budget_sub_ticks).sum();
            assert!(
                total <= rem_phase,
                "batch {total} exceeds remaining phase {rem_phase} ({incumbent:?})"
            );
        }
    }
}

#[test]
fn root_role_policy_shares_respect_weights_and_incumbent_caps() {
    let roles = policy::RootRolePolicy::default();
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let small = wu(100_000);
    assert_eq!(
        roles.jump.share_sub_ticks(small, false),
        small * u64::from(roles.jump.weight_per_mille.get()) / 1_000
    );
    let huge = wu(1_000_000_000);
    assert_eq!(
        roles.pump.share_sub_ticks(huge, false),
        roles.pump.cap_without_incumbent.sub_ticks()
    );
    assert_eq!(
        roles.pump.share_sub_ticks(huge, true),
        roles.pump.cap_with_incumbent.sub_ticks()
    );
    assert!(
        roles.pump.cap_with_incumbent.sub_ticks() < roles.pump.cap_without_incumbent.sub_ticks()
    );

    let lp_comp_cap = budgets::root_completion_cap_sub(&policy::LpBridgePolicy::default());
    let mut prev_comp = 0_u64;
    for phase_ticks in [0_u64, 512, 2_048, 8_192, 65_536] {
        let comp = budgets::stage4_completion_cap_sub(
            policy::DetBudget::from_ticks(phase_ticks).sub_ticks(),
            lp_comp_cap,
        );
        assert!(comp >= prev_comp);
        assert!(comp <= lp_comp_cap);
        prev_comp = comp;
    }

    // Disabling `heur.submip` with `submip_work_cap == 0` must not collapse LP completion
    // headroom (governed by `lp_bridge`, not `submip`).
    let mut mip_no_submip = policy::MipPolicy::default();
    mip_no_submip.heur.submip.enabled = policy::Switch::Off;
    mip_no_submip.heur.submip.submip_work_cap = policy::DetBudget::ZERO;
    assert_eq!(mip_no_submip.validate(), Ok(()));
    assert_eq!(
        budgets::root_completion_cap_sub(&mip_no_submip.lp_bridge),
        lp_comp_cap
    );
    assert!(lp_comp_cap > 0);

    // Concurrent Stage-4 per-role completion headroom never exceeds `rem_stage4_comp` in
    // aggregate across completion-eligible roles and drops to 0 when `rem_stage4_comp == 0`.
    let phase_cap = wu(8_388_608);
    let concurrent = concurrent_roles(
        schedule::IncumbentPresence::Present,
        phase_cap,
        wu(2_097_152),
    );
    let comp_eligible = u64::try_from(
        concurrent
            .iter()
            .filter(|r| r.uses_completion_headroom())
            .count(),
    )
    .unwrap_or(0);
    assert!(comp_eligible > 0);
    let sibling_cap = policy::LpBridgePolicy::default().node_work_cap.sub_ticks();
    for rem_comp in [0_u64, lp_comp_cap / 4, lp_comp_cap] {
        let per_role =
            budgets::parallel_stage4_per_role_comp(&concurrent, sibling_cap, rem_comp, true, true);
        assert!(per_role.saturating_mul(comp_eligible) <= rem_comp);
    }
    assert_eq!(
        budgets::parallel_stage4_per_role_comp(&concurrent, sibling_cap, 0, true, true),
        0
    );
}

#[test]
fn stage4_suspends_resumably_on_work_limit_under_resumable_schedule() {
    let mut mb = builder::Builder::new();
    let tag = milp_core::problem::constraint::Tag::new(0);
    let vars: Vec<_> = (0..6).map(|_| mb.add_binary().unwrap()).collect();
    for i in 0..6 {
        let u = vars.get(i).copied().unwrap();
        let v = vars.get((i + 1) % 6).copied().unwrap();
        mb.add_linear_domain(
            vec![(u, 1), (v, 1)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
    }
    mb.add_level(
        objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1_i64)),
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = std::sync::Arc::new(mb.build().unwrap());
    let bundle =
        crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::clone(&prob)).unwrap();
    let ctx =
        std::sync::Arc::new(crate::branch::state::LevelContext::new(bundle, 0, None).unwrap());
    let mut mip_policy = policy::MipPolicy::default();
    mip_policy.cuts.enabled = policy::Switch::Off;
    mip_policy.search.par_root.enabled = policy::Switch::Off;
    mip_policy.search.before_lp_gate.enabled = policy::Switch::Off;

    let mut cut_pool = milp_cuts::pool::CutPool::with_capacity(16);
    let mut fixings = crate::branch::reduced_costs::GlobalFixingTable::new();
    let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
    let mut global_metrics = milp_model::kernel::metrics::Metrics::new();
    let mut heur_scheduler = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
    let mut heur_delta = heur::scheduler::SchedulerDelta::new();
    let mut obs = NoopObserver;

    // First slice completes RootLp and hits WorkLimit inside Stage 4.
    let mut tight_pol = mip_policy;
    tight_pol.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(1));
    let lowered = std::sync::Arc::new(
        milp_model::lp_bridge::direct::lower_kernel_model(&ctx.problems.kernel_model).unwrap(),
    );
    let root_node =
        crate::branch::store::StoredNode::root(milp_core::space::node::NodeId::new(0, 0), 0);
    let susp_in = Box::new(super::SuspendedRootStage {
        point: super::types::RootResumePoint::Stage4 {
            before_lp_fixings: Vec::new(),
            lowered,
            final_root_node: Box::new(root_node),
            final_primals: Some(vec![0.5; 6]),
            root_basis: None,
            root_lb: Some(number::Rational::from(3_i64)),
            root_rc_raw: None,
            zero_root_flags: false,
            root_heur_spent: 0,
            stage4_completed_mask: 0,
            stage_used: 0,
            stage4_comp_used: 0,
            parallel_pass_done: false,
            primary_lp: None,
        },
        incumbent: None,
        completion: milp_heur::verify::CompletionAccount::default(),
        candidate_ray: None,
    });
    let out = super::run_root_stage(
        super::RootStageRequest {
            ctx: &ctx,
            mip_policy: &tight_pol,
            execution: &exec::Execution::Inline,
            carried_incumbent: None,
            exact_held: &[],
            held_levels: milp_core::proof::HeldLevels::AllEarlier,
            cancel: None,
            state: super::types::RootStageResume {
                warm_basis: None,
                resume: Some(susp_in),
                prior_root_lp_sub_ticks: 0,
                prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
            },
            schedule: super::types::RootStageSchedule {
                cut_schedule: super::RootCutSchedule::RunInStage3Resumable,
                pre_lp_cap: tight_pol.search.budgets.root_stage_cap,
            },
        },
        super::RootStageTargets {
            cut_pool: &mut cut_pool,
            fixings: &mut fixings,
            global_clock: &mut global_clock,
            global_metrics: &mut global_metrics,
            heur_scheduler: &mut heur_scheduler,
            heur_delta: &mut heur_delta,
            observer: &mut obs,
        },
    )
    .expect("Stage 4 tight stop ok");
    assert!(matches!(
        out,
        super::RootStageOutcome::Stopped {
            suspended: Some(ref susp),
            ..
        } if matches!(susp.point, super::types::RootResumePoint::Stage4 { .. })
    ));
}

#[test]
fn stage4_dispatches_identically_under_single_and_double_work_budget() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let min_lns = wu(32_768);
    assert!(budgets::should_dispatch_parallel_stage4(
        false,
        wu(1_000),
        min_lns
    ));
    assert!(!budgets::should_dispatch_parallel_stage4(
        true,
        wu(1_000),
        min_lns
    ));
    assert!(budgets::should_dispatch_parallel_stage4(
        true, min_lns, min_lns
    ));

    // 5-cycle binary problem: LP relaxation lower bound is 5/2 while integer optimum is 3,
    // ensuring Pass 0 never closes the gap before Stage 4 parallel worker dispatch.
    let mut mb = builder::Builder::new();
    let tag = milp_core::problem::constraint::Tag::new(0);
    let vars: Vec<_> = (0..5).map(|_| mb.add_binary().unwrap()).collect();
    for i in 0..5 {
        let u = vars.get(i).copied().unwrap();
        let v = vars.get((i + 1) % 5).copied().unwrap();
        mb.add_linear_domain(
            vec![(u, 1), (v, 1)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
    }
    mb.add_level(
        objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1_i64)),
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = std::sync::Arc::new(mb.build().unwrap());
    let bundle =
        crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::clone(&prob)).unwrap();
    let ctx =
        std::sync::Arc::new(crate::branch::state::LevelContext::new(bundle, 0, None).unwrap());
    let lowered = std::sync::Arc::new(
        milp_model::lp_bridge::direct::lower_kernel_model(&ctx.problems.kernel_model).unwrap(),
    );
    let wcount = exec::WorkerCount::new(2).expect("2 workers");
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(wcount)).expect("pool");
    let execution = exec::Execution::Pool {
        pool,
        workers: wcount,
    };

    let run_with_limit = |limit_sub: u64| {
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.cuts.enabled = policy::Switch::Off;
        mip_policy.search.par_root.enabled = policy::Switch::Off;
        mip_policy.search.before_lp_gate.enabled = policy::Switch::Off;
        mip_policy.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(limit_sub));

        let mut cut_pool = milp_cuts::pool::CutPool::with_capacity(16);
        let mut fixings = crate::branch::reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut global_metrics = milp_model::kernel::metrics::Metrics::new();
        let mut heur_scheduler = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut heur_delta = heur::scheduler::SchedulerDelta::new();
        let mut obs = NoopObserver;

        let root_node =
            crate::branch::store::StoredNode::root(milp_core::space::node::NodeId::new(0, 0), 0);
        let susp_in = Box::new(super::SuspendedRootStage {
            point: super::types::RootResumePoint::Stage4 {
                before_lp_fixings: Vec::new(),
                lowered: std::sync::Arc::clone(&lowered),
                final_root_node: Box::new(root_node),
                final_primals: Some(vec![0.5; 5]),
                root_basis: None,
                root_lb: Some(number::Rational::new(5, 2).expect("rat")),
                root_rc_raw: None,
                zero_root_flags: false,
                root_heur_spent: 0,
                stage4_completed_mask: 0,
                stage_used: 0,
                stage4_comp_used: 0,
                parallel_pass_done: false,
                primary_lp: None,
            },
            incumbent: None,
            completion: milp_heur::verify::CompletionAccount::default(),
            candidate_ray: None,
        });
        let outcome = super::run_root_stage(
            super::RootStageRequest {
                ctx: &ctx,
                mip_policy: &mip_policy,
                execution: &execution,
                carried_incumbent: None,
                exact_held: &[],
                held_levels: milp_core::proof::HeldLevels::AllEarlier,
                cancel: None,
                state: super::types::RootStageResume {
                    warm_basis: None,
                    resume: Some(susp_in),
                    prior_root_lp_sub_ticks: wu(50_000),
                    prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
                },
                schedule: super::types::RootStageSchedule {
                    cut_schedule: super::RootCutSchedule::RunInStage3Resumable,
                    pre_lp_cap: mip_policy.search.budgets.root_stage_cap,
                },
            },
            super::RootStageTargets {
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut obs,
            },
        )
        .expect("Stage 4 dispatch run ok");

        (
            outcome,
            global_clock.cumulative_sub_ticks(),
            global_metrics.phase_sub_ticks(milp_model::kernel::metrics::Phase::RootHeuristics),
            heur_scheduler,
        )
    };

    // L = 40,960 WU vs 2L = 81,920 WU must dispatch identically before L.
    let budget_l = wu(40_960);
    let (out_l, work_l, heur_l, sched_l) = run_with_limit(budget_l);
    let (out_2l, work_2l, heur_2l, sched_2l) = run_with_limit(budget_l.saturating_mul(2));

    assert!(
        matches!(out_l, super::RootStageOutcome::ReadyForTree(_)),
        "expected ReadyForTree under L before exhaustion"
    );
    assert!(
        matches!(out_2l, super::RootStageOutcome::ReadyForTree(_)),
        "expected ReadyForTree under 2L"
    );
    assert_eq!(work_l, work_2l);
    assert_eq!(heur_l, heur_2l);
    assert_eq!(sched_l, sched_2l);
}

#[test]
fn parallel_stage4_four_workers_respect_per_worker_stop_frames_without_overrun() {
    let mut mb = builder::Builder::new();
    let origin =
        milp_core::problem::constraint::Origin::Model(milp_core::problem::constraint::Tag::new(0));
    // Sized so Pass 0 finishes well below `limit_l` while the 4-worker parallel wave runs and stops.
    let num_groups = 120_usize;
    let group_size = 8_usize;
    let num_vars = num_groups * group_size;
    let vars: Vec<_> = (0..num_vars)
        .map(|_| mb.add_binary().expect("bin"))
        .collect();
    for g in 0..num_groups {
        let terms: Vec<_> = (0..group_size)
            .filter_map(|j| vars.get(g * group_size + j).copied().map(|v| (v, 1_i64)))
            .collect();
        mb.add_linear_domain(terms, domain::Range::Equal(1), origin)
            .expect("assign");
    }
    mb.add_level(
        objective::Sense::Minimize,
        vars.iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(1 + (i % 7)).unwrap_or(1))),
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = std::sync::Arc::new(mb.build().expect("prob"));
    let bundle =
        crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::clone(&prob)).expect("b");
    let ctx =
        std::sync::Arc::new(crate::branch::state::LevelContext::new(bundle, 0, None).unwrap());
    let lowered = std::sync::Arc::new(
        milp_model::lp_bridge::direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"),
    );
    let wcount = exec::WorkerCount::new(4).expect("4 workers");
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(wcount)).expect("pool");
    let execution = exec::Execution::Pool {
        pool,
        workers: wcount,
    };

    let wu = clock::DetClock::work_units_to_sub_ticks;
    let run_case = |limit_wu: u64| {
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.cuts.enabled = policy::Switch::Off;
        mip_policy.search.par_root.enabled = policy::Switch::Off;
        mip_policy.search.before_lp_gate.enabled = policy::Switch::Off;
        mip_policy.execution.workers = policy::WorkerCount::const_clamped(4);
        mip_policy.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(wu(limit_wu)));

        let mut cut_pool = milp_cuts::pool::CutPool::with_capacity(16);
        let mut fixings = crate::branch::reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut global_metrics = milp_model::kernel::metrics::Metrics::new();
        let mut heur_scheduler = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut heur_delta = heur::scheduler::SchedulerDelta::new();

        #[derive(Default)]
        struct IncLog(Vec<(number::Rational, u64)>);
        impl search::SearchObserver for IncLog {
            fn on_event(&mut self, ev: &search::SearchEvent) {
                if let search::SearchEvent::IncumbentAccepted {
                    objective,
                    cumulative_sub_ticks,
                    ..
                } = ev
                {
                    self.0.push((objective.clone(), *cumulative_sub_ticks));
                }
            }
        }
        let mut obs = IncLog::default();
        let root_node =
            crate::branch::store::StoredNode::root(milp_core::space::node::NodeId::new(0, 0), 0);
        let susp_in = Box::new(super::SuspendedRootStage {
            point: super::types::RootResumePoint::Stage4 {
                before_lp_fixings: Vec::new(),
                lowered: std::sync::Arc::clone(&lowered),
                final_root_node: Box::new(root_node),
                final_primals: Some(vec![0.125; num_vars]),
                root_basis: None,
                root_lb: Some(
                    number::Rational::new(i128::try_from(num_groups).expect("small"), 1)
                        .expect("rat"),
                ),
                root_rc_raw: None,
                zero_root_flags: false,
                root_heur_spent: 0,
                stage4_completed_mask: 0,
                stage_used: 0,
                stage4_comp_used: 0,
                parallel_pass_done: false,
                primary_lp: None,
            },
            incumbent: None,
            completion: milp_heur::verify::CompletionAccount::default(),
            candidate_ray: None,
        });
        let out = super::run_root_stage(
            super::RootStageRequest {
                ctx: &ctx,
                mip_policy: &mip_policy,
                execution: &execution,
                carried_incumbent: None,
                exact_held: &[],
                held_levels: milp_core::proof::HeldLevels::AllEarlier,
                cancel: None,
                state: super::types::RootStageResume {
                    warm_basis: None,
                    resume: Some(susp_in),
                    prior_root_lp_sub_ticks: wu(40_000),
                    prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
                },
                schedule: super::types::RootStageSchedule {
                    cut_schedule: super::RootCutSchedule::RunInStage3Resumable,
                    pre_lp_cap: mip_policy.search.budgets.root_stage_cap,
                },
            },
            super::RootStageTargets {
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut obs,
            },
        )
        .expect("stage4 run");
        (out, global_clock.cumulative_sub_ticks(), obs.0)
    };

    let limit_l = 4_096_u64;
    let (out_l, spent_l, inc_l) = run_case(limit_l);
    let (_out_2l, _spent_2l, inc_2l) = run_case(limit_l * 2);

    match out_l {
        super::RootStageOutcome::Stopped {
            reason: clock::StopReason::WorkLimit,
            incumbent,
            suspended: Some(susp),
            ..
        } => {
            assert_eq!(
                inc_l.last().map(|(obj, _)| obj),
                incumbent.as_ref().map(|i| &i.point.objective),
                "adopted Stage 4 incumbent must match the last IncumbentAccepted event"
            );
            let p0_stamp = inc_l
                .first()
                .map(|(_, stamp)| *stamp)
                .expect("Pass 0 must complete and emit an incumbent below limit_l");
            assert!(
                p0_stamp < wu(limit_l),
                "Pass 0 must finish well below limit_l ({p0_stamp} >= {})",
                wu(limit_l)
            );
            let expected_mask = schedule::Stage4PassKind::Constructive.mask_bit();
            assert!(
                matches!(
                    susp.point,
                    super::types::RootResumePoint::Stage4 {
                        stage4_completed_mask,
                        parallel_pass_done: false,
                        stage_used,
                        ..
                    } if stage4_completed_mask == expected_mask && stage_used > p0_stamp
                ),
                "resumable Stage 4 stopped during the 4-worker wave must preserve only completed Pass 0, advance stage_used past Pass 0, and keep parallel roles incomplete"
            );
        }
        _ => {
            panic!("tight limit in 4-worker Stage 4 must stop with WorkLimit")
        }
    }
    let max_allowed = wu(limit_l).saturating_add(wu(limit_l));
    assert!(
        spent_l <= max_allowed,
        "4-worker Stage 4 overran budget: spent {spent_l} > {max_allowed}"
    );
    assert!(
        inc_2l.starts_with(&inc_l),
        "Stage 4 L incumbent timestamps must be an exact prefix of 2*L"
    );
    assert!(
        inc_2l.len() > inc_l.len(),
        "2*L must make progress beyond L so prefix determinism covers the parallel wave"
    );
}

struct ExpensiveLazyCheck {
    support: Vec<milp_core::problem::column::Id>,
    charge_units: u64,
}
impl milp_core::space::lazy::LazyFamily for ExpensiveLazyCheck {
    fn id(&self) -> milp_core::space::lazy::Id {
        milp_core::space::lazy::Id::new(0)
    }
    fn capabilities(&self) -> milp_core::space::lazy::Capabilities {
        milp_core::space::lazy::Capabilities::IntegralOnly
    }
    fn support(&self) -> &[milp_core::problem::column::Id] {
        &self.support
    }
    fn owned(&self) -> &[milp_core::problem::column::Id] {
        &[]
    }
    fn check(
        &self,
        _pt: &milp_core::space::Point,
        meter: &mut milp_core::space::lazy::Meter,
    ) -> milp_core::space::lazy::Verdict {
        meter.charge(self.charge_units);
        milp_core::space::lazy::Verdict::Holds
    }
    fn complete(
        &self,
        pt: &milp_core::space::Point,
        _meter: &mut milp_core::space::lazy::Meter,
    ) -> Option<milp_core::space::Point> {
        Some(pt.clone())
    }
    fn separate(
        &self,
        _point: &milp_core::space::Relaxed,
        _out: &mut Vec<milp_core::problem::constraint::LinearConstraint>,
        _meter: &mut milp_core::space::lazy::Meter,
    ) {
    }
    fn locks(
        &self,
        _column: milp_core::problem::column::Id,
    ) -> Option<milp_core::space::lazy::Locks> {
        None
    }
}

const ROUNDING_ONLY: &[heur::RuleFamily] = &[heur::RuleFamily::Rounding];

/// Two-worker Stage-4 batch over a model whose candidate verification costs twenty reserves.
struct LazyRoundingBatch {
    ctx: std::sync::Arc<crate::branch::state::LevelContext>,
    lowered: std::sync::Arc<milp_model::lp_bridge::direct::LoweredModel>,
    execution: exec::Execution,
    verify_reserve: u64,
    lazy_cost_sub: u64,
}

struct BatchRun {
    spend: super::parallel::Stage4ParallelSpend,
    objective: Option<number::Rational>,
    clock_sub: u64,
    incumbents: Vec<(number::Rational, u64)>,
}

#[derive(Default)]
struct IncumbentLog(Vec<(number::Rational, u64)>);

impl search::SearchObserver for IncumbentLog {
    fn on_event(&mut self, ev: &search::SearchEvent) {
        if let search::SearchEvent::IncumbentAccepted {
            objective,
            cumulative_sub_ticks,
            ..
        } = ev
        {
            self.0.push((objective.clone(), *cumulative_sub_ticks));
        }
    }
}

fn rounding_role(budget_sub_ticks: u64) -> schedule::Stage4WorkerRole {
    schedule::Stage4WorkerRole {
        kind: schedule::Stage4PassKind::Constructive,
        rules: ROUNDING_ONLY,
        budget_sub_ticks,
    }
}

impl LazyRoundingBatch {
    fn new() -> Self {
        let mut mb = builder::Builder::new();
        let origin = milp_core::problem::constraint::Origin::Model(
            milp_core::problem::constraint::Tag::new(0),
        );
        let vars: Vec<_> = (0..4).map(|_| mb.add_binary().expect("bin")).collect();
        let terms: Vec<_> = vars.iter().map(|&v| (v, 1_i64)).collect();
        mb.add_linear_domain(terms, domain::Range::Equal(1), origin)
            .expect("eq");
        mb.add_level(
            objective::Sense::Minimize,
            vars.iter()
                .enumerate()
                .map(|(i, &v)| (v, i64::try_from(i + 1).unwrap_or(1))),
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let base_prob = mb.build().expect("prob");
        let base_bundle =
            crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::new(base_prob.clone()))
                .expect("base bundle");
        let weights = policy::MipPolicy::default().execution.family_weights();
        let verify_reserve = crate::worker_budget::stage4_verify_reserve_sub_ticks(
            &weights,
            &base_bundle.kernel_model,
        );
        let lazy_charge_units = verify_reserve.max(1).saturating_mul(20);
        let fam = std::sync::Arc::new(ExpensiveLazyCheck {
            support: vars,
            charge_units: lazy_charge_units,
        });
        let prob = std::sync::Arc::new(
            base_prob
                .with_families(milp_core::space::lazy::Families::new(vec![fam]))
                .expect("with lazy"),
        );
        let bundle = crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::clone(&prob))
            .expect("bundle");
        let ctx =
            std::sync::Arc::new(crate::branch::state::LevelContext::new(bundle, 0, None).unwrap());
        let lowered = std::sync::Arc::new(
            milp_model::lp_bridge::direct::lower_kernel_model(&ctx.problems.kernel_model)
                .expect("low"),
        );
        let lazy_cost_sub =
            weights.charge_for(clock::CounterFamily::Propagation, lazy_charge_units);
        let workers = exec::WorkerCount::new(2).expect("2 workers");
        let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(workers)).expect("pool");

        Self {
            ctx,
            lowered,
            execution: exec::Execution::Pool { pool, workers },
            verify_reserve,
            lazy_cost_sub,
        }
    }

    fn planned_caps(&self, roles: &[schedule::Stage4WorkerRole]) -> Vec<u64> {
        let role_budgets: Vec<(u64, bool)> = roles
            .iter()
            .map(|r| (r.budget_sub_ticks, r.uses_completion_headroom()))
            .collect();
        crate::worker_budget::stage4_worker_planned_caps(
            2,
            &role_budgets,
            false,
            0,
            self.verify_reserve,
        )
    }

    fn run(&self, roles: &[schedule::Stage4WorkerRole], limit_sub: Option<u64>) -> BatchRun {
        let w_ref = clock::DetClock::work_units_to_sub_ticks(200);
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.execution.workers = policy::WorkerCount::const_clamped(2);
        mip_policy.execution.work_limit = limit_sub.map(policy::DetBudget::from_sub_ticks);
        let mut suite = heur::suite::HeurSuite::new(mip_policy.heur, mip_policy.lp_bridge);
        let mut heur_scheduler = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut heur_delta = heur::scheduler::SchedulerDelta::new();
        let mut best = None;
        let mut verified = Vec::new();
        let mut obs = IncumbentLog::default();
        let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut global_metrics = milp_model::kernel::metrics::Metrics::new();
        let primals = vec![1.0, 0.0, 0.0, 0.0];
        let spend = super::parallel::run_parallel_stage4_workers(
            super::parallel::Stage4ParallelContext {
                ctx: &self.ctx,
                mip_policy: &mip_policy,
                execution: &self.execution,
                exact_held: &[],
                cancel: None,
                relax: super::parallel::Stage4Relaxation {
                    lowered: &self.lowered,
                    warm_basis: None,
                    final_primals: Some(&primals),
                    root_lb: None,
                    best_incumbent: None,
                },
                plan: super::parallel::Stage4WorkPlan {
                    pool_entries: &[],
                    roles,
                    w_ref,
                    rem_stage4_comp: 0,
                    remaining_root_cap: Some(w_ref),
                },
            },
            super::heur_pass::RootIncumbentTargets {
                suite: &mut suite,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                best: &mut best,
                verified: &mut verified,
                observer: &mut obs,
            },
            (&mut global_clock, &mut global_metrics),
        )
        .expect("parallel stage4");

        BatchRun {
            spend,
            objective: best.map(|b| b.point.objective),
            clock_sub: global_clock.cumulative_sub_ticks(),
            incumbents: obs.0,
        }
    }
}

#[test]
fn parallel_stage4_surplus_budget_avoids_false_work_limit_when_verify_exceeds_reserve() {
    let batch = LazyRoundingBatch::new();
    let roles = [rounding_role(clock::DetClock::work_units_to_sub_ticks(200)); 2];
    let total_planned: u64 = batch.planned_caps(&roles).iter().copied().sum();
    assert!(
        batch.lazy_cost_sub > batch.verify_reserve,
        "test setup must make candidate verification exceed stage4_verify_reserve_sub_ticks"
    );
    // Finite global_rem strictly exceeds sum(planned_caps) and leaves generous room for the
    // lazy check on both workers.
    let finite_limit = total_planned.saturating_add(batch.lazy_cost_sub.saturating_mul(16));

    let unlim = batch.run(&roles, None);
    let fin = batch.run(&roles, Some(finite_limit));

    assert!(
        unlim.spend.total_spent_sub_ticks > total_planned,
        "test must overrun planned_caps ({} <= {total_planned})",
        unlim.spend.total_spent_sub_ticks
    );
    assert!(unlim.objective.is_some(), "expected feasible incumbent");
    assert!(!unlim.spend.hit_global_stop);
    assert!(
        !fin.spend.hit_global_stop,
        "finite global_rem > sum(planned_caps) with surplus headroom must not report false WorkLimit"
    );
    assert_eq!(fin.objective, unlim.objective);
    assert_eq!(
        fin.spend.total_spent_sub_ticks,
        unlim.spend.total_spent_sub_ticks
    );
    assert_eq!(fin.clock_sub, unlim.clock_sub);
}

#[test]
fn parallel_stage4_fills_stop_caps_in_schedule_order_like_the_serial_loop() {
    let batch = LazyRoundingBatch::new();
    // Each worker affords its verification once, but an even split affords it for neither.
    let budget = batch.lazy_cost_sub.saturating_add(batch.lazy_cost_sub / 2);
    let roles = [rounding_role(budget); 2];
    let planned = batch.planned_caps(&roles);
    let limit = planned
        .first()
        .copied()
        .expect("first cap")
        .saturating_add(batch.verify_reserve);

    let tight = batch.run(&roles, Some(limit));
    let roomy = batch.run(&roles, Some(limit.saturating_mul(8)));
    assert!(tight.spend.hit_global_stop && !roomy.spend.hit_global_stop);
    assert!(tight.objective.is_some());
    assert_eq!(tight.incumbents, roomy.incumbents);
}

#[test]
fn parallel_stage4_keeps_points_of_workers_ahead_of_a_stopped_one() {
    let batch = LazyRoundingBatch::new();
    let budget = batch.lazy_cost_sub.saturating_add(batch.lazy_cost_sub / 2);
    let roles = [rounding_role(budget); 2];
    let unlim = batch.run(&roles, None);
    let single_spend = unlim.clock_sub / 2;
    assert!(single_spend > 0 && unlim.objective.is_some());

    // First worker finishes cleanly and second worker genuinely exhausts actual_rem.
    let keep_limit = single_spend.saturating_add(single_spend / 2);
    let kept = batch.run(&roles, Some(keep_limit));
    let kept_roomy = batch.run(&roles, Some(keep_limit.saturating_mul(8)));
    assert!(kept.spend.hit_global_stop && !kept_roomy.spend.hit_global_stop);
    assert!(kept.objective.is_some());
    assert_eq!(kept.incumbents.len(), 1);
    assert!(
        kept_roomy.incumbents.starts_with(&kept.incumbents),
        "kept {:?} roomy {:?}",
        kept.incumbents,
        kept_roomy.incumbents
    );

    // First worker genuinely stops before verification completes; nothing behind it is emitted.
    let drop_limit = single_spend / 2;
    let dropped = batch.run(&roles, Some(drop_limit));
    let dropped_roomy = batch.run(&roles, Some(drop_limit.saturating_mul(8)));
    assert!(dropped.spend.hit_global_stop && !dropped_roomy.spend.hit_global_stop);
    assert_eq!(dropped.objective, None);
    assert!(dropped.incumbents.is_empty());
    assert!(dropped_roomy.incumbents.starts_with(&dropped.incumbents));
}

#[test]
fn parallel_stage4_waves_retry_starved_worker_for_exact_l_vs_2l_prefix() {
    struct FakeWorker {
        worker: clock::WorkerId,
        spent: u64,
        stopped: bool,
        event: Option<usize>,
    }

    let run_case = |planned: &[u64], spends: &[u64], limit: u64| {
        let workers = exec::WorkerCount::new(u16::try_from(planned.len()).expect("u16"))
            .expect("worker count");
        let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(workers)).expect("pool");
        let execution = exec::Execution::Pool { pool, workers };
        let spends_arc: std::sync::Arc<[u64]> = std::sync::Arc::from(spends);
        let batch = super::parallel::run_stage4_waves(
            &execution,
            None,
            planned,
            Some(limit),
            std::sync::Arc::new(move |wid: clock::WorkerId, stop_cap: Option<u64>| {
                let idx = wid.index();
                let real_spend = spends_arc.get(idx).copied().unwrap_or(0);
                let (spent, stopped) = match stop_cap {
                    Some(cap) if real_spend > cap => (cap, true),
                    _ => (real_spend, false),
                };
                Ok(FakeWorker {
                    worker: wid,
                    spent,
                    stopped,
                    event: (!stopped).then_some(idx),
                })
            }),
            |w| (w.worker, w.spent, w.stopped),
        )
        .expect("waves ok");
        let mut events = Vec::new();
        let mut elapsed = 0_u64;
        let mut stopped = false;
        for w in &batch.outputs {
            stopped |= w.stopped;
            elapsed = elapsed.saturating_add(w.spent);
            if !stopped
                && elapsed < limit
                && let Some(ev) = w.event
            {
                events.push((ev, elapsed));
            }
        }
        (events, batch.all_ran, elapsed)
    };

    // 3-worker counterexample: planned=[100,100,100], s=[20,20,140] at L=200 vs 2L=400.
    // Without lone retry on the starved worker, 2L splits [134,133,133] and stops w2 at 133<140,
    // dropping C2 even though L=200 ran [w0,w1] then [w2] with 160 and emitted [C0,C1,C2].
    let (ev_3_l, all_3_l, spent_3_l) = run_case(&[100, 100, 100], &[20, 20, 140], 200);
    let (ev_3_2l, all_3_2l, spent_3_2l) = run_case(&[100, 100, 100], &[20, 20, 140], 400);
    assert!(all_3_l && all_3_2l);
    assert_eq!(spent_3_l, 180);
    assert_eq!(spent_3_2l, 180);
    assert_eq!(ev_3_l, vec![(0, 20), (1, 40), (2, 180)]);
    assert!(
        ev_3_2l.starts_with(&ev_3_l),
        "3-worker L={ev_3_l:?} must be prefix of 2L={ev_3_2l:?}"
    );
    assert_eq!(ev_3_2l, ev_3_l);

    // 4-worker counterexample: planned=[100;4], s=[10,10,10,260] at L=300 vs 2L=600.
    // Without lone retry on the starved worker, 2L splits [150;4] and stops w3 at 150<260,
    // dropping C3 even though L=300 ran [w0,w1,w2] then [w3] with 270 and emitted [C0,C1,C2,C3].
    let (ev_4_l, all_4_l, spent_4_l) = run_case(&[100; 4], &[10, 10, 10, 260], 300);
    let (ev_4_2l, all_4_2l, spent_4_2l) = run_case(&[100; 4], &[10, 10, 10, 260], 600);
    assert!(all_4_l && all_4_2l);
    assert_eq!(spent_4_l, 290);
    assert_eq!(spent_4_2l, 290);
    assert_eq!(ev_4_l, vec![(0, 10), (1, 20), (2, 30), (3, 290)]);
    assert!(
        ev_4_2l.starts_with(&ev_4_l),
        "4-worker L={ev_4_l:?} must be prefix of 2L={ev_4_2l:?}"
    );
    assert_eq!(ev_4_2l, ev_4_l);
}

#[test]
fn apply_before_lp_fixings_records_origin_reports_conflict_and_invalid_column() {
    let mut mb = builder::Builder::new();
    let x = mb.add_integer(0, 10).unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    // Valid fixing records Exact origin and updates trail bounds.
    let mut tr = crate::branch::test_helpers::trail_from_problem(&prob).unwrap();
    let ok =
        super::budgets::apply_before_lp_fixings_to_trail(&mut tr, &[(x, domain::Side::Lower, 4)])
            .unwrap();
    assert!(ok);
    assert_eq!(tr.bounds(x), Some(domain::Bounds::new(4, 10).unwrap()));
    assert_eq!(
        tr.origin_of(x, domain::Side::Lower),
        crate::branch::trail::BoxOrigin::Exact
    );

    // Contradictory fixing returns Ok(false).
    let mut tr_conflict = crate::branch::test_helpers::trail_from_problem(&prob).unwrap();
    let ok_conflict = super::budgets::apply_before_lp_fixings_to_trail(
        &mut tr_conflict,
        &[(x, domain::Side::Lower, 7), (x, domain::Side::Upper, 3)],
    )
    .unwrap();
    assert!(!ok_conflict);

    // Invalid column returns typed BranchError::InvalidDomainBound.
    let invalid_col = milp_core::problem::column::Id::new(99);
    let mut tr_err = crate::branch::test_helpers::trail_from_problem(&prob).unwrap();
    let err = super::budgets::apply_before_lp_fixings_to_trail(
        &mut tr_err,
        &[(invalid_col, domain::Side::Lower, 1)],
    )
    .unwrap_err();
    assert_eq!(
        err,
        crate::branch::BranchError::InvalidDomainBound {
            col: invalid_col,
            lower: 1,
            upper: 1,
        }
    );
}
