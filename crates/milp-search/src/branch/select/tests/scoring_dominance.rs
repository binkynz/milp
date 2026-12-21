use milp_core::clock;
use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::node as space_node;
use milp_exact::number;
use milp_model::kernel::structure;
use milp_model::policy;

use super::super::probe_eval;
use super::super::scoring;
use crate::branch::{self, probe, pseudocost, select, state, strong_cache, test_helpers};

#[test]
fn near_best_tie_break_pre_incumbent_conditioning_and_mode_purity_hold() {
    let mut sel = select::ReliabilitySelector::new(5);
    let pol = policy::BranchPolicy::default();
    let metrics = milp_model::kernel::metrics::Metrics::new();

    // Near-best tie-breaking (default alpha = 0.98) breaks `(1000^2 >= 0.98 * 1005^2)` via LockTable + scores.
    let mut lock_mb = milp_core::problem::builder::Builder::new();
    let _l0 = lock_mb.add_binary().unwrap();
    let l1 = lock_mb.add_binary().unwrap();
    let l2 = lock_mb.add_binary().unwrap();
    lock_mb
        .add_linear_domain(
            vec![(l1, 1), (l2, 1)],
            domain::Range::Equal(1),
            milp_core::problem::constraint::Origin::Model(
                milp_core::problem::constraint::Tag::new(0),
            ),
        )
        .unwrap();
    let lock_prob = lock_mb.build().unwrap();
    let lock_km = milp_model::kernel::model::Model::from_problem(&lock_prob).unwrap();
    let mut lock_clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let extracted_struct = structure::Structure::extract_from_model(&lock_km, &mut lock_clk);
    let candidates = [
        super::make_test_cand(column::Id::new(0), 0.5, 0, 0),
        super::make_test_cand(column::Id::new(1), 0.5, 800_000, 800_000),
        super::make_test_cand(column::Id::new(2), 0.5, 1_000_000, 1_000_000),
    ];
    for (idx, mean) in [(0_u32, 1_005_000_u64), (1, 1_000_000), (2, 400_000)] {
        let col = column::Id::new(idx);
        sel.table_mut()
            .record_observation(col, branch::BranchDirection::Down, mean, 0);
        sel.table_mut()
            .record_observation(col, branch::BranchDirection::Up, mean, 0);
    }
    let cand_refs: Vec<&branch::BranchCandidate> = candidates.iter().collect();
    let lock_win = scoring::select_near_best_candidate(
        &cand_refs,
        &[],
        probe_eval::CandidateSelectionEnv {
            table: sel.table(),
            steering: sel.steering(),
            scoring: &pol.scoring,
            inc_presence: select::IncumbentPresence::Present,
            primal_urgency: 1.0,
            pseudo_cap: None,
            lock_table: Some(&extracted_struct.locks),
        },
    )
    .unwrap();
    assert_eq!(lock_win.cand.col, column::Id::new(1));

    // Large-scale gains via `ReliabilitySelector::select_branch` must NOT compress against cap=100.
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let mut big_sel = select::ReliabilitySelector::new(6);
    big_sel.record_observation_f64(column::Id::new(0), branch::BranchDirection::Down, 10_000.0);
    big_sel.record_observation_f64(column::Id::new(0), branch::BranchDirection::Up, 10_000.0);
    big_sel.record_observation_f64(column::Id::new(1), branch::BranchDirection::Down, 100_000.0);
    big_sel.record_observation_f64(column::Id::new(1), branch::BranchDirection::Up, 100_000.0);
    let big_cands = [
        super::make_test_cand(column::Id::new(0), 0.5, 1_000_000, 1_000_000),
        super::make_test_cand(column::Id::new(1), 0.5, 0, 0),
    ];
    let big_step = big_sel
        .select_branch(
            branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 1,
                policy: &pol,
                candidates: &big_cands,
                metrics: &metrics,
            },
            &mut clk,
        )
        .unwrap();
    assert_eq!(big_step.selected_col, column::Id::new(1));

    // Pre-incumbent `Fathomed` arm must strictly beat high finite `Optimal` gain (> 2*cap).
    let cap = sel.pseudo_cutoff_cap(1.0, None);
    assert_eq!(sel.pseudo_cutoff_cap(10.0, Some(20)), None);
    let mk_probe = |col, down, up| probe::StrongProbeOutcome {
        col,
        floor_val: 0,
        ceil_val: 1,
        down,
        up,
        combined_score: 0.0,
        combined_score_ppm: 1,
        work_sub_ticks: 100,
    };
    let mk_opt = |g| probe::ProbeArmOutcome::Optimal {
        objective_approx: 1.0 + g,
        safe_bound: None,
        gain: g,
    };
    let ctx_absent = probe_eval::ProbeEvalContext {
        parent_obj: 1.0,
        pseudo_cap: cap,
        inc_presence: select::IncumbentPresence::Absent,
        primal_urgency: 1.0,
        scoring: &pol.scoring,
    };
    let tables = (sel.table(), sel.steering());
    let fathomed_arm = probe::ProbeArmOutcome::Infeasible {
        exact_bounds_only: true,
    };
    let f_down = strong_cache::CachedArmOutcome::from_probe_arm(&fathomed_arm);
    let opt_400 = strong_cache::CachedArmOutcome::from_probe_arm(&mk_opt(400.0));
    let opt_200 = strong_cache::CachedArmOutcome::from_probe_arm(&mk_opt(200.0));
    let ev_fathomed = probe_eval::evaluate_probe_arms(
        candidates.first().unwrap(),
        (0, 1),
        (&f_down, &opt_200),
        (None, None),
        tables,
        ctx_absent,
    );
    let ev_400 = probe_eval::evaluate_probe_arms(
        candidates.get(1).unwrap(),
        (0, 1),
        (&opt_400, &opt_200),
        (None, None),
        tables,
        ctx_absent,
    );
    assert!(ev_fathomed.conditioned_score > ev_400.conditioned_score);

    // Symmetric smooth pseudo-cutoff: (1000, 1000) > (500, 500) unprobed, big-M (1e9, 0.01) < balanced (5, 5).
    let p_big_m = mk_probe(column::Id::new(0), mk_opt(1e9), mk_opt(0.01));
    let p_bal = mk_probe(column::Id::new(1), mk_opt(5.0), mk_opt(5.0));
    let ev_big_m = probe_eval::evaluate_probe_arms(
        candidates.first().unwrap(),
        (0, 1),
        (
            &strong_cache::CachedArmOutcome::from_probe_arm(&p_big_m.down),
            &strong_cache::CachedArmOutcome::from_probe_arm(&p_big_m.up),
        ),
        (None, None),
        tables,
        ctx_absent,
    );
    let ev_bal = probe_eval::evaluate_probe_arms(
        candidates.get(1).unwrap(),
        (0, 1),
        (
            &strong_cache::CachedArmOutcome::from_probe_arm(&p_bal.down),
            &strong_cache::CachedArmOutcome::from_probe_arm(&p_bal.up),
        ),
        (None, None),
        tables,
        ctx_absent,
    );
    assert!(ev_bal.conditioned_score > ev_big_m.conditioned_score);

    let mut sym_sel = select::ReliabilitySelector::new(7);
    let c_probed = super::make_test_cand(column::Id::new(0), 0.5, 0, 0);
    let c_unprobed = super::make_test_cand(column::Id::new(1), 0.5, 0, 0);
    sym_sel.table_mut().record_observation(
        c_unprobed.col,
        branch::BranchDirection::Down,
        1_000_000_000,
        0,
    );
    sym_sel.table_mut().record_observation(
        c_unprobed.col,
        branch::BranchDirection::Up,
        1_000_000_000,
        0,
    );
    let opt_1000 = strong_cache::CachedArmOutcome::from_probe_arm(&mk_opt(1000.0));
    let probed_eval = probe_eval::evaluate_probe_arms(
        &c_probed,
        (0, 1),
        (&opt_1000, &opt_1000),
        (None, None),
        (sym_sel.table(), sym_sel.steering()),
        ctx_absent,
    );
    let winner = scoring::select_near_best_candidate(
        &[&c_probed, &c_unprobed],
        &[probed_eval],
        probe_eval::CandidateSelectionEnv {
            table: sym_sel.table(),
            steering: sym_sel.steering(),
            scoring: &pol.scoring,
            inc_presence: select::IncumbentPresence::Absent,
            primal_urgency: 1.0,
            pseudo_cap: cap,
            lock_table: None,
        },
    )
    .unwrap();
    assert_eq!(winner.cand.col, c_probed.col);

    // Small-scale scores (`5e-10` vs `1e-12`) must not collapse to tie_score via unscaled eps.
    let mut small_sel = select::ReliabilitySelector::new(13);
    let c_hi = super::make_test_cand(column::Id::new(0), 0.5, 0, 0);
    let c_lo = super::make_test_cand(column::Id::new(1), 0.5, 1_000_000, 1_000_000);
    small_sel.record_observation_f64(c_hi.col, branch::BranchDirection::Down, 4.5e-5);
    small_sel.record_observation_f64(c_hi.col, branch::BranchDirection::Up, 4.5e-5);
    small_sel.record_observation_f64(c_lo.col, branch::BranchDirection::Down, 1e-6);
    small_sel.record_observation_f64(c_lo.col, branch::BranchDirection::Up, 1e-6);
    let small_step = small_sel
        .select_branch(
            branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 1,
                policy: &pol,
                candidates: &[c_hi, c_lo],
                metrics: &metrics,
            },
            &mut clk,
        )
        .unwrap();
    assert_eq!(small_step.selected_col, column::Id::new(0));

    // HybridBranchMode::Pseudocost stays pure: ignores fractionality and inference nudges.
    let mut pure_pol = pol;
    pure_pol.scoring.mode = policy::HybridBranchMode::Pseudocost;
    let pure_hi = super::make_test_cand(column::Id::new(0), 0.1, 0, 0);
    let pure_lo = super::make_test_cand(column::Id::new(1), 0.5, 1_000_000, 1_000_000);
    let mut pure_sel = select::ReliabilitySelector::new(19);
    pure_sel.record_observation_f64(pure_hi.col, branch::BranchDirection::Down, 10.0);
    pure_sel.record_observation_f64(pure_hi.col, branch::BranchDirection::Up, 1.0);
    pure_sel.record_observation_f64(pure_lo.col, branch::BranchDirection::Down, 1.0);
    pure_sel.record_observation_f64(pure_lo.col, branch::BranchDirection::Up, 1.0);
    let pure_step = pure_sel
        .select_branch(
            branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 1,
                policy: &pure_pol,
                candidates: &[pure_hi, pure_lo],
                metrics: &metrics,
            },
            &mut clk,
        )
        .unwrap();
    assert_eq!(pure_step.selected_col, column::Id::new(0));
}

#[test]
fn sync_regime_steers_branch_scoring_between_absent_and_tight_gap() {
    let pol = policy::BranchPolicy::default();
    let metrics = milp_model::kernel::metrics::Metrics::new();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    // Candidate 0 has high conflict score; Candidate 1 has high inference gain.
    let c_conf = super::make_test_cand(column::Id::new(0), 0.5, 900_000, 100_000);
    let c_infer = super::make_test_cand(column::Id::new(1), 0.5, 100_000, 900_000);

    let mut sel = select::ReliabilitySelector::new(7);
    // Equal observed pseudocosts so hybrid conflict vs inference weights decide the winner.
    for col in [c_conf.col, c_infer.col] {
        for dir in [branch::BranchDirection::Down, branch::BranchDirection::Up] {
            sel.record_observation_f64(col, dir, 1.0);
            sel.table_mut().record_observation(col, dir, 1_000_000, 1);
        }
    }

    // Tight gap -> higher dual_weight -> favors conflict-heavy candidate 0.
    let r_tight = milp_model::kernel::regime::SearchRegime::from_f64_bounds_and_metrics(
        Some(101.0),
        Some(0),
        Some(100.0),
        &metrics,
        0,
        milp_model::kernel::regime::RegimeConfig::default(),
    );
    sel.sync_regime(r_tight);
    let step_tight = sel
        .select_branch(
            branch::BranchInput {
                node_id: space_node::NodeId::new(0, 1),
                depth: 1,
                policy: &pol,
                candidates: &[c_conf.clone(), c_infer.clone()],
                metrics: &metrics,
            },
            &mut clk,
        )
        .unwrap();
    assert_eq!(step_tight.selected_col, c_conf.col);

    // Wide gap with equal conflict vs inference policy weights -> higher primal_weight -> favors inference-heavy candidate 1.
    let mut equal_pol = pol;
    equal_pol.scoring.conflict_weight_per_mille = policy::PerMille::const_clamped(200);
    equal_pol.scoring.inference_weight_per_mille = policy::PerMille::const_clamped(200);
    let r_wide = milp_model::kernel::regime::SearchRegime::from_f64_bounds_and_metrics(
        Some(10_000.0),
        Some(0),
        Some(100.0),
        &metrics,
        0,
        milp_model::kernel::regime::RegimeConfig::default(),
    );
    sel.sync_regime(r_wide);
    let step_wide = sel
        .select_branch(
            branch::BranchInput {
                node_id: space_node::NodeId::new(0, 2),
                depth: 1,
                policy: &equal_pol,
                candidates: &[c_conf, c_infer.clone()],
                metrics: &metrics,
            },
            &mut clk,
        )
        .unwrap();
    assert_eq!(step_wide.selected_col, c_infer.col);
}

#[test]
fn exact_sb_dominance_tie_pruning_and_disjunctive_lifting_across_ladder() {
    use milp_core::problem::objective;
    use milp_model::lp_bridge::session;

    // Helper proving fractional/lattice dominance and TiePruning without LP noise.
    let mut mb_grid = milp_core::problem::builder::Builder::new();
    let gx0 = mb_grid.add_binary().unwrap();
    let gx1 = mb_grid.add_binary().unwrap();
    let obj_id = mb_grid.objective(vec![(gx0, 2), (gx1, 2)]).unwrap();
    mb_grid
        .level(objective::Level::new(
            obj_id,
            0_i128,
            Some(2_i128),
            objective::HoldRule::exact(),
            None,
            objective::Position::Last,
        ))
        .unwrap();
    let grid_prob = mb_grid.build().unwrap();
    let obj_grid = state::ObjectiveState::from_problem(&grid_prob, 0);
    assert_eq!(obj_grid.objective_grid, Some(2));
    let lp_ctx = select::LpSelectContext::new(0.0, None, 0).with_objective(obj_grid);
    let mut proof_bounds = select::StrongBranchProofBounds::default();
    let cand = super::make_test_cand(column::Id::new(0), 0.5, 0, 0);
    // Raw rational 5/2 snaps to 4 on even integer grid.
    let arm_5_2 = strong_cache::CachedArmOutcome::Optimal {
        objective_approx: 2.5,
        safe_bound: Some(number::Rational::new(5, 2).unwrap()),
        gain: 2.5,
    };
    let arm_4 = strong_cache::CachedArmOutcome::Optimal {
        objective_approx: 4.0,
        safe_bound: Some(number::Rational::from(4_i64)),
        gain: 4.0,
    };
    let mut ev_allowed = probe_eval::EvaluatedProbe {
        col: cand.col,
        floor_val: 0,
        ceil_val: 1,
        down: arm_5_2.clone(),
        up: arm_4.clone(),
        conditioned_score: 1.0,
    };
    let inc_4 = number::Rational::from(4_i64);
    probe_eval::apply_arm_dominance_and_lift(
        &mut ev_allowed,
        &lp_ctx,
        Some(select::DominanceTarget {
            incumbent: &inc_4,
            tie_pruning: select::TiePruning::Allowed,
        }),
        &mut proof_bounds,
    );
    assert!(ev_allowed.down.is_fathomed());
    assert!(ev_allowed.up.is_fathomed());
    assert_eq!(proof_bounds.lifted_node_lb, Some(inc_4.clone()));

    let mut ev_forbidden = probe_eval::EvaluatedProbe {
        col: cand.col,
        floor_val: 0,
        ceil_val: 1,
        down: arm_5_2,
        up: arm_4,
        conditioned_score: 1.0,
    };
    let mut pb_forbid = select::StrongBranchProofBounds::default();
    probe_eval::apply_arm_dominance_and_lift(
        &mut ev_forbidden,
        &lp_ctx,
        Some(select::DominanceTarget {
            incumbent: &inc_4,
            tie_pruning: select::TiePruning::Forbidden,
        }),
        &mut pb_forbid,
    );
    assert!(!ev_forbidden.down.is_fathomed());
    assert!(!ev_forbidden.up.is_fathomed());
    assert_eq!(pb_forbid.lifted_node_lb, Some(inc_4));

    // Single-arm fractional cutoff promotes `TightenedResolve`, two-arm cutoff promotes `PruneNode`.
    let mut mb = milp_core::problem::builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let c_cont = mb.add_continuous(0_i64, 10_i64).unwrap();
    mb.add_linear_domain(
        vec![(x0, 2), (c_cont, 2)],
        domain::Range::AtLeast(3),
        milp_core::problem::constraint::Origin::Model(milp_core::problem::constraint::Tag::new(0)),
    )
    .unwrap();
    let p_obj_id = mb.objective(vec![(x0, 2), (c_cont, 2)]).unwrap();
    mb.level(objective::Level::new(
        p_obj_id,
        0_i128,
        None,
        objective::HoldRule::exact(),
        None,
        objective::Position::Last,
    ))
    .unwrap();
    let prob = mb.build().unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let session::LpOutcome::Optimal {
        objective_approx: obj_p,
        ..
    } = lp
        .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
        .unwrap()
    else {
        panic!("expected Optimal");
    };
    let mut tr = test_helpers::trail_from_problem(&prob).unwrap();
    let mut sel_sb = select::ReliabilitySelector::new(7);
    let pol = policy::BranchPolicy::default();
    let metrics = milp_model::kernel::metrics::Metrics::new();
    // LP minimum is 3; down arm x0=0 gives 3, up arm x0=1 gives 3 (equal at obj=3).
    // With incumbent = 5/2 (< 3) and NO integer lp_cutoff, both arms are cutoff by rational DominanceTarget.
    let inc_frac = number::Rational::new(5, 2).unwrap();
    let cand0 = super::make_test_cand(x0, 0.5, 0, 0);
    let mut rt_prune = select::LpSelectRuntime {
        lp: &mut lp,
        trail: &mut tr,
        learn_ctx: None,
        dominance: Some(select::DominanceTarget {
            incumbent: &inc_frac,
            tie_pruning: select::TiePruning::Allowed,
        }),
        proof_bounds: select::StrongBranchProofBounds::default(),
    };
    let prune_out = sel_sb
        .select_with_lp_with_learning(
            branch::BranchInput {
                node_id: space_node::NodeId::new(0, 10),
                depth: 0,
                policy: &pol,
                candidates: &[cand0],
                metrics: &metrics,
            },
            select::LpSelectContext::new(obj_p, None, 0),
            &mut rt_prune,
            None,
            &mut clk,
        )
        .unwrap();
    assert_eq!(
        prune_out,
        select::LpSelectOutcome::PruneNode {
            reason: branch::PruneReason::ObjectiveCutoff
        }
    );

    // Single-arm fractional cutoff promotes `TightenedResolve` when down=2 < 7/2 and up=5 >= 7/2.
    let mut mb_single = milp_core::problem::builder::Builder::new();
    let sx0 = mb_single.add_binary().unwrap();
    let sc = mb_single.add_continuous(0_i64, 10_i64).unwrap();
    mb_single
        .add_linear_domain(
            vec![(sc, 1)],
            domain::Range::AtLeast(2),
            milp_core::problem::constraint::Origin::Model(
                milp_core::problem::constraint::Tag::new(0),
            ),
        )
        .unwrap();
    mb_single
        .add_level(
            objective::Sense::Minimize,
            vec![(sx0, 3), (sc, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let p_single = mb_single.build().unwrap();
    let mut lp_single = session::LpSession::from_problem(&p_single, lp_pol).unwrap();
    let mut tr_single = test_helpers::trail_from_problem(&p_single).unwrap();
    let mut sel_single = select::ReliabilitySelector::new(7);
    let inc_single = number::Rational::new(7, 2).unwrap();
    let mut rt_single = select::LpSelectRuntime {
        lp: &mut lp_single,
        trail: &mut tr_single,
        learn_ctx: None,
        dominance: Some(select::DominanceTarget {
            incumbent: &inc_single,
            tie_pruning: select::TiePruning::Allowed,
        }),
        proof_bounds: select::StrongBranchProofBounds::default(),
    };
    let single_out = sel_single
        .select_with_lp_with_learning(
            branch::BranchInput {
                node_id: space_node::NodeId::new(0, 11),
                depth: 0,
                policy: &pol,
                candidates: &[super::make_test_cand(sx0, 0.5, 0, 0)],
                metrics: &metrics,
            },
            select::LpSelectContext::new(2.0, None, 0),
            &mut rt_single,
            None,
            &mut clk,
        )
        .unwrap();
    assert_eq!(
        single_out,
        select::LpSelectOutcome::TightenedResolve(vec![branch::DomainBoundChange::new(
            sx0,
            domain::Side::Upper,
            0
        )])
    );
    assert_eq!(
        rt_single.proof_bounds.lifted_node_lb,
        Some(number::Rational::from(2_i64))
    );

    // Disjunctive lifting across candidate count ladder (n = 2, 4, 8): probing candidate 0 yields
    // lifted_node_lb even when another unprobed candidate with huge prior wins selection.
    for n_cands in [2_usize, 4, 8] {
        let mut mb_l = milp_core::problem::builder::Builder::new();
        let mut xs = Vec::with_capacity(n_cands);
        for _ in 0..n_cands {
            xs.push(mb_l.add_binary().unwrap());
        }
        let x_first = *xs.first().unwrap();
        let x_last = *xs.last().unwrap();
        let c_var = mb_l.add_continuous(0_i64, 10_i64).unwrap();
        // Root LP has sum(x_i) >= 1 and 2*x_first + 2*c_var >= 3 -> LP min on x_first alone is 3 > 0!
        mb_l.add_linear_domain(
            vec![(x_first, 2), (c_var, 2)],
            domain::Range::AtLeast(3),
            milp_core::problem::constraint::Origin::Model(
                milp_core::problem::constraint::Tag::new(0),
            ),
        )
        .unwrap();
        let half_sum: Vec<(column::Id, i64)> = xs.iter().map(|&c| (c, 2)).collect();
        mb_l.add_linear_domain(
            half_sum,
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(
                milp_core::problem::constraint::Tag::new(1),
            ),
        )
        .unwrap();
        let l_obj_id = mb_l.objective(vec![(x_first, 2), (c_var, 2)]).unwrap();
        mb_l.level(objective::Level::new(
            l_obj_id,
            0_i128,
            None,
            objective::HoldRule::exact(),
            None,
            objective::Position::Last,
        ))
        .unwrap();
        let p_l = mb_l.build().unwrap();
        let mut lp_l = session::LpSession::from_problem(&p_l, lp_pol).unwrap();
        let session::LpOutcome::Optimal {
            objective_approx: obj_l,
            ..
        } = lp_l
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
            .unwrap()
        else {
            panic!("expected Optimal");
        };
        let mut tr_l = test_helpers::trail_from_problem(&p_l).unwrap();
        let mut sel_l = select::ReliabilitySelector::new(7);
        let mut pol_l = policy::BranchPolicy::default();
        pol_l.probe.lookahead_cap = policy::PositiveCount::const_new(1);
        // Make x_last reliable with giant pseudocost so x_first is probed once (lifted LB = 3)
        // while x_last (unprobed) wins selection.
        for _ in 0..pol_l.scoring.reliability_threshold.get() {
            sel_l.table_mut().record_observation(
                x_last,
                branch::BranchDirection::Down,
                500_000_000,
                1,
            );
            sel_l.table_mut().record_observation(
                x_last,
                branch::BranchDirection::Up,
                500_000_000,
                1,
            );
        }
        let cands_l: Vec<branch::BranchCandidate> = xs
            .iter()
            .map(|&col| super::make_test_cand(col, 0.5, 0, 0))
            .collect();
        let mut rt_l = select::LpSelectRuntime {
            lp: &mut lp_l,
            trail: &mut tr_l,
            learn_ctx: None,
            dominance: None,
            proof_bounds: select::StrongBranchProofBounds::default(),
        };
        let out_l = sel_l
            .select_with_lp_with_learning(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 20),
                    depth: 0,
                    policy: &pol_l,
                    candidates: &cands_l,
                    metrics: &metrics,
                },
                select::LpSelectContext::new(obj_l, None, 0),
                &mut rt_l,
                None,
                &mut clk,
            )
            .unwrap();
        assert!(matches!(out_l, select::LpSelectOutcome::Branch(_)));
        assert_eq!(
            rt_l.proof_bounds.lifted_node_lb,
            Some(number::Rational::from(3_i64))
        );
    }
}

#[test]
fn select_near_best_from_ranked_matches_full_candidate_selection_across_modes() {
    for num_extra in [0_usize, 3, 12] {
        let n_cols = 5 + num_extra;
        let mut mb = milp_core::problem::builder::Builder::new();
        let mut cols = Vec::with_capacity(n_cols);
        for _ in 0..n_cols {
            cols.push(mb.add_binary().unwrap());
        }
        // Give col[4] (low pseudocost, below band) the highest lock count so `max_lock`
        // depends on candidates outside the near-best band, and fix col[0] on the trail.
        for r in 0..4 {
            mb.add_linear_domain(
                vec![
                    (*cols.get(4).unwrap(), 1),
                    (*cols.get(1 + (r % 2)).unwrap(), 1),
                ],
                domain::Range::Equal(1),
                milp_core::problem::constraint::Origin::Model(
                    milp_core::problem::constraint::Tag::new(r as u32),
                ),
            )
            .unwrap();
        }
        let prob = mb.build().unwrap();
        let km = milp_model::kernel::model::Model::from_problem(&prob).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let extracted_struct = structure::Structure::extract_from_model(&km, &mut clk);

        let mut trail = crate::branch::test_helpers::trail_from_problem(&prob).unwrap();
        let _ = trail
            .tighten(
                *cols.first().unwrap(),
                domain::Side::Lower,
                1,
                milp_model::kernel::trail::TrailReason::Decision,
                crate::branch::trail::BoxOrigin::Exact,
                false,
            )
            .unwrap();

        let mut sel = select::ReliabilitySelector::new(7);
        let mut pol = policy::BranchPolicy::default();
        let gains = [20.0_f64, 10.05, 10.00, 9.95, 1.0];
        for (idx, &col) in cols.iter().enumerate() {
            let g = gains.get(idx).copied().unwrap_or(0.25);
            sel.record_observation_f64(col, branch::BranchDirection::Down, g);
            sel.record_observation_f64(col, branch::BranchDirection::Up, g);
            if idx % 2 == 1 {
                sel.record_conflict_bumps(&[(col, (idx + 1) as f64)]);
            }
            if idx % 3 == 2 {
                sel.record_inference_bump(col, (idx + 2) as f64);
            }
        }

        let candidates: Vec<branch::BranchCandidate> = cols
            .iter()
            .enumerate()
            .map(|(idx, &col)| {
                super::make_test_cand(
                    col,
                    0.5,
                    ((idx * 173_000) % 900_000) as u64,
                    ((idx * 251_000) % 900_000) as u64,
                )
            })
            .collect();

        let opt_arm = |gain| {
            strong_cache::CachedArmOutcome::from_probe_arm(&probe::ProbeArmOutcome::Optimal {
                objective_approx: 1.0 + gain,
                safe_bound: None,
                gain,
            })
        };

        for mode in [
            policy::HybridBranchMode::ReliabilityConflictInference,
            policy::HybridBranchMode::Pseudocost,
        ] {
            pol.scoring.mode = mode;
            for inc_presence in [
                select::IncumbentPresence::Absent,
                select::IncumbentPresence::Present,
            ] {
                for pseudo_cap in [None, Some(10.0)] {
                    let global_priors = pseudocost::scoring::resolved_global_priors(
                        sel.table(),
                        Some(sel.steering()),
                    );
                    let mut ranked_all: Vec<select::RankedCandidate<'_>> = candidates
                        .iter()
                        .map(|c| {
                            let entry = sel.table().entry(c.col);
                            let st_col = sel.steering().column(c.col);
                            let (score, origin) = scoring::score_unprobed_conditioned(
                                c,
                                entry,
                                st_col,
                                probe_eval::UnprobedScoreEnv {
                                    global_priors,
                                    steering: sel.steering(),
                                    scoring: &pol.scoring,
                                    inc_presence,
                                    primal_urgency: 0.8,
                                    pseudo_cap,
                                },
                            );
                            select::RankedCandidate {
                                cand: c,
                                score,
                                origin,
                                reliability: select::CandidateReliability::Reliable,
                            }
                        })
                        .collect();
                    ranked_all.sort_by(|a, b| {
                        b.score
                            .total_cmp(&a.score)
                            .then_with(|| a.cand.col.cmp(&b.cand.col))
                    });
                    let open_eligible: Vec<&branch::BranchCandidate> = candidates
                        .iter()
                        .filter(|c| trail.bounds(c.col).is_some_and(|b| !b.is_fixed()))
                        .collect();

                    // Case A: no cached probes (`probed_scores` empty).
                    let env_a = probe_eval::CandidateSelectionEnv {
                        table: sel.table(),
                        steering: sel.steering(),
                        scoring: &pol.scoring,
                        inc_presence,
                        primal_urgency: 0.8,
                        pseudo_cap,
                        lock_table: Some(&extracted_struct.locks),
                    };
                    let env_b = probe_eval::CandidateSelectionEnv {
                        table: sel.table(),
                        steering: sel.steering(),
                        scoring: &pol.scoring,
                        inc_presence,
                        primal_urgency: 0.8,
                        pseudo_cap,
                        lock_table: Some(&extracted_struct.locks),
                    };
                    let fast_empty =
                        scoring::select_near_best_from_ranked(&ranked_all, &[], &trail, env_a)
                            .unwrap();
                    let ref_empty =
                        scoring::select_near_best_candidate(&open_eligible, &[], env_b).unwrap();
                    assert_eq!(fast_empty.cand.col, ref_empty.cand.col);
                    assert_eq!(
                        fast_empty.raw_score.to_bits(),
                        ref_empty.raw_score.to_bits()
                    );
                    assert_eq!(
                        fast_empty.tie_score.to_bits(),
                        ref_empty.tie_score.to_bits()
                    );
                    assert_eq!(fast_empty.origin, ref_empty.origin);
                    assert_eq!(fast_empty.probe_idx, ref_empty.probe_idx);

                    // Case B: cached probes lift col[4] and drop col[1].
                    let eval_ctx = probe_eval::ProbeEvalContext {
                        parent_obj: 1.0,
                        pseudo_cap,
                        inc_presence,
                        primal_urgency: 0.8,
                        scoring: &pol.scoring,
                    };
                    let cached_probes = vec![
                        probe_eval::evaluate_probe_arms(
                            candidates.get(4).unwrap(),
                            (0, 1),
                            (&opt_arm(15.0), &opt_arm(15.0)),
                            (None, None),
                            (sel.table(), sel.steering()),
                            eval_ctx,
                        ),
                        probe_eval::evaluate_probe_arms(
                            candidates.get(1).unwrap(),
                            (0, 1),
                            (&opt_arm(0.1), &opt_arm(0.1)),
                            (None, None),
                            (sel.table(), sel.steering()),
                            eval_ctx,
                        ),
                    ];
                    let env_ca = probe_eval::CandidateSelectionEnv {
                        table: sel.table(),
                        steering: sel.steering(),
                        scoring: &pol.scoring,
                        inc_presence,
                        primal_urgency: 0.8,
                        pseudo_cap,
                        lock_table: Some(&extracted_struct.locks),
                    };
                    let env_cb = probe_eval::CandidateSelectionEnv {
                        table: sel.table(),
                        steering: sel.steering(),
                        scoring: &pol.scoring,
                        inc_presence,
                        primal_urgency: 0.8,
                        pseudo_cap,
                        lock_table: Some(&extracted_struct.locks),
                    };
                    let fast_cached = scoring::select_near_best_from_ranked(
                        &ranked_all,
                        &cached_probes,
                        &trail,
                        env_ca,
                    )
                    .unwrap();
                    let ref_cached =
                        scoring::select_near_best_candidate(&open_eligible, &cached_probes, env_cb)
                            .unwrap();
                    assert_eq!(fast_cached.cand.col, ref_cached.cand.col);
                    assert_eq!(
                        fast_cached.raw_score.to_bits(),
                        ref_cached.raw_score.to_bits()
                    );
                    assert_eq!(
                        fast_cached.tie_score.to_bits(),
                        ref_cached.tie_score.to_bits()
                    );
                    assert_eq!(fast_cached.origin, ref_cached.origin);
                    assert_eq!(fast_cached.probe_idx, ref_cached.probe_idx);
                }
            }
        }
    }
}
