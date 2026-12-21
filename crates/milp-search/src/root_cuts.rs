//! Coordinated Node 0 cutting-plane loop with regime-aware tail-off and safe deferred purge.

use milp_core::{clock, space};
use milp_cuts::control::{self as scheduler, round};
use milp_cuts::pool;
use milp_cuts::settings;
use milp_exact::number;
use milp_model::kernel::{cert_policy, metrics};
use milp_model::lp_bridge::{basis, session, verify};
use milp_model::policy;

use crate as search;
use crate::branch::{reduced_costs, state, store, trail};

mod aging;
pub(crate) mod io;
pub(crate) mod phase;
mod prepare;
pub(crate) mod purge;
mod resolve_step;
mod separate_step;

const MAX_ROOT_LP_SEED_WU: u64 = 524_288;
const RESUME_ROOT_LP_FALLBACK_WU: u64 = 4_096;
const FRESH_ROOT_LP_FALLBACK_WU: u64 = 1_024;

pub(super) struct CutLoopCtx<'a> {
    pub(super) ctx: &'a state::LevelContext,
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) cert_pol: cert_policy::CertificationPolicy,
    pub(super) initial_incumbent: Option<&'a search::IncumbentRecord>,
    pub(super) exact_held: &'a [number::Rational],
    pub(super) has_frac_lazy: bool,
    pub(super) initial_nnz: usize,
    pub(super) max_lp_seed: u64,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

pub(super) struct CutLoopMut<'a> {
    pub(super) lp: &'a mut session::LpSession,
    pub(super) root_trail: &'a mut trail::BranchTrail,
    pub(super) cut_pool: &'a mut pool::CutPool,
    pub(super) fixings: &'a mut reduced_costs::GlobalFixingTable,
    pub(super) global_clock: &'a mut clock::GlobalClock,
    pub(super) det_clock: &'a mut clock::DetClock,
    pub(super) delta: &'a mut metrics::MetricsDelta,
    pub(super) node_allocator: &'a mut store::NodeAllocator,
}

/// Persistent Stage 3 cutting-plane loop state conserved across `TreeQuantum` slices.
pub(crate) struct ResumableRootCutLoopState {
    pub(crate) root_node: store::StoredNode,
    pub(crate) last_primals: Option<Vec<f64>>,
    pub(crate) controller: scheduler::CutLoopController,
    pub(crate) counters: phase::RootCutCounters,
    pub(crate) sync_phase: phase::RootCutSyncPhase,
    pub(crate) best_reduced_costs: Option<verify::RawReducedCostBundle>,
    pub(crate) ledger: phase::AppliedCutLedger,
}

/// Frontier handoff payload returned inside [`RootCutLoopOutcome::ReadyForBranch`].
pub(crate) struct BranchReadyState {
    pub(crate) root_node: store::StoredNode,
    pub(crate) primals: Option<Vec<f64>>,
    pub(crate) basis: Option<basis::BasisState>,
    pub(crate) reduced_costs: Option<verify::RawReducedCostBundle>,
    pub(crate) cuts_applied: usize,
    pub(crate) zero_root_flags_on_branch_entry: bool,
    pub(crate) discovered_incumbent: Option<search::IncumbentRecord>,
}

/// Status returned by [`run_root_cut_loop`] upon stopping or proving root closure.
pub(crate) enum RootCutLoopOutcome {
    /// Cut rounds finished and root relaxation remains fractional or unsettled for branching.
    ReadyForBranch(Box<BranchReadyState>),
    /// Root cuts + LP proved relaxation infeasibility.
    Infeasible,
    /// Root relaxation yielded a verified integral optimal solution with zero optimality gap.
    Optimal {
        incumbent: search::IncumbentRecord,
        dual_bound: number::Rational,
        reduced_costs: Option<Box<verify::RawReducedCostBundle>>,
    },
    /// Deterministic budget or external cancellation terminated root cutting cleanly.
    Stopped {
        reason: clock::StopReason,
        best_dual_bound: Option<number::Rational>,
        state: Option<Box<ResumableRootCutLoopState>>,
    },
}

fn attach_resume_state(
    outcome: RootCutLoopOutcome,
    resumable: bool,
    state: Box<ResumableRootCutLoopState>,
) -> RootCutLoopOutcome {
    match outcome {
        RootCutLoopOutcome::Stopped {
            reason,
            best_dual_bound,
            state: None,
        } => RootCutLoopOutcome::Stopped {
            reason,
            best_dual_bound,
            state: resumable.then_some(state),
        },
        other => other,
    }
}

/// Executes coordinated root cutting-plane separation rounds using [`scheduler::CutLoopController`],
/// fractional lazy callbacks, reduced-cost fixing, and safe post-purge re-solving, optionally
/// persisting and resuming [`ResumableRootCutLoopState`] across quantum slices.
pub(crate) fn run_root_cut_loop(
    req_in: io::RootCutLoopRequest<'_>,
    targets: io::RootCutLoopTargets<'_>,
) -> Result<RootCutLoopOutcome, search::SearchError> {
    let ctx = req_in.ctx;
    let mip_policy = req_in.mip_policy;
    let resumable = req_in.resumable;
    let observer = targets.observer;

    let prob = &ctx.problems.problem;
    let orig_prob = &ctx.problems.original_problem;
    let active_level = ctx.objective.active_level;

    let cert_pol = cert_policy::CertificationPolicy::from_policy(mip_policy.cert);
    if mip_policy.cuts.enabled.is_off()
        || cert_pol.require_certified_cuts
        || mip_policy.cuts.root_rounds.get() == 0
        || mip_policy.search.cut_loop.adaptive_root_pass_base.get() == 0
    {
        let root_node = req_in
            .resume_state
            .map_or(req_in.initial_node, |st| st.root_node);
        return Ok(RootCutLoopOutcome::ReadyForBranch(Box::new(
            BranchReadyState {
                root_node,
                primals: None,
                basis: Some(targets.lp.capture_basis(basis::CaptureWeights::from(
                    mip_policy.search.lex_hold.carry_warm_basis,
                ))),
                reduced_costs: None,
                cuts_applied: 0,
                zero_root_flags_on_branch_entry: mip_policy
                    .search
                    .cut_loop
                    .zero_root_flags_on_branch_entry
                    .is_on(),
                discovered_incumbent: None,
            },
        )));
    }

    let cut_settings = settings::CutSettings::from_policy(mip_policy.cuts);
    let initial_rows = prob.constraints().linear_count().max(1);
    let initial_nnz = ctx.problems.kernel_model.total_nnz().max(1);
    let max_lp_seed = clock::DetClock::work_units_to_sub_ticks(MAX_ROOT_LP_SEED_WU);
    let mut state = match req_in.resume_state {
        Some(existing) => existing,
        None => {
            let max_rounds = aging::compute_regime_round_cap(
                prob,
                &mip_policy.search.cut_loop,
                mip_policy.cuts.root_rounds.get(),
            );
            let measured_lp =
                aging::measured_root_lp_sub_ticks(req_in.root_lp_sub_ticks, targets.det_clock);
            let mut sync_phase = phase::RootCutSyncPhase::Steady;
            let root_lp_seed = if measured_lp > 0 {
                measured_lp.min(max_lp_seed).max(1)
            } else if req_in.initial_primals.is_some() {
                clock::DetClock::work_units_to_sub_ticks(RESUME_ROOT_LP_FALLBACK_WU)
            } else {
                sync_phase = phase::RootCutSyncPhase::NeedsInitialReseed;
                clock::DetClock::work_units_to_sub_ticks(FRESH_ROOT_LP_FALLBACK_WU)
            };
            let mut controller = scheduler::CutLoopController::new(
                mip_policy.cuts,
                scheduler::ContextMode::Root,
                initial_rows,
                prob.columns().len().max(1),
                root_lp_seed,
                req_in.initial_node.bound.lower.clone(),
            )
            .with_max_rounds(max_rounds);
            controller.anchor_total_work(measured_lp);

            Box::new(ResumableRootCutLoopState {
                root_node: req_in.initial_node,
                last_primals: req_in.initial_primals,
                controller,
                counters: phase::RootCutCounters {
                    max_rounds,
                    rounds_done: 0,
                    applied_refs_total: 0,
                    lazy_rounds_done: 0,
                },
                sync_phase,
                best_reduced_costs: None,
                ledger: phase::AppliedCutLedger::default(),
            })
        }
    };

    let round_driver = round::CutRound::new(mip_policy.cuts);
    let has_frac_lazy = orig_prob
        .families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);

    let lctx = CutLoopCtx {
        ctx,
        mip_policy,
        cert_pol,
        initial_incumbent: req_in.initial_incumbent,
        exact_held: req_in.exact_held,
        has_frac_lazy,
        initial_nnz,
        max_lp_seed,
        cancel: req_in.cancel,
    };
    let mut muts = CutLoopMut {
        lp: targets.lp,
        root_trail: targets.root_trail,
        cut_pool: targets.cut_pool,
        fixings: targets.fixings,
        global_clock: targets.global_clock,
        det_clock: targets.det_clock,
        delta: targets.delta,
        node_allocator: targets.node_allocator,
    };

    while state.counters.rounds_done < state.counters.max_rounds {
        let round_idx = state.counters.rounds_done;
        let check = purge::flush_clock_and_check(
            muts.det_clock,
            muts.global_clock,
            lctx.mip_policy,
            lctx.cancel,
        );
        if let clock::CheckOutcome::Stop(reason) = check {
            let best_dual_bound = state.root_node.bound.lower.clone();
            return Ok(RootCutLoopOutcome::Stopped {
                reason,
                best_dual_bound,
                state: resumable.then_some(state),
            });
        }
        search::report_dual_bound(
            observer,
            active_level,
            state.root_node.bound.lower.as_ref(),
            lctx.initial_incumbent.map(|i| &i.point.objective),
            muts.global_clock.cumulative_sub_ticks(),
        );
        let budget = state.controller.next_round_budget();
        if budget.cuts_remaining == 0 || budget.work_remaining == 0 {
            break;
        }

        // Honor deferred post-purge cleanup cleanly before applying the next pass when enabled.
        match prepare::deferred_purge_step(&lctx, &mut muts, &mut state)? {
            prepare::StepFlow::Continue => {}
            prepare::StepFlow::Break => break,
            prepare::StepFlow::Return(outcome) => {
                return Ok(attach_resume_state(outcome, resumable, state));
            }
        }

        // Ensure we have current LP primal iterate before separation, bounding the solve
        // strictly by the hard global remaining budget when set.
        match prepare::ensure_lp_primals_step(&lctx, &mut muts, &mut state)? {
            prepare::StepFlow::Continue => {}
            prepare::StepFlow::Break => break,
            prepare::StepFlow::Return(outcome) => {
                return Ok(attach_resume_state(outcome, resumable, state));
            }
        }

        let Some(lp_primals) = state.last_primals.clone() else {
            break;
        };

        let (added_this_round, nnz_this_round, sep_work_spent) =
            match separate_step::separate_and_apply_round(
                &lctx,
                &mut muts,
                &mut state,
                &lp_primals,
                separate_step::SepRoundParams {
                    round_driver: &round_driver,
                    cut_settings,
                    ablation: req_in.ablation,
                    budget,
                    round_idx,
                },
            )? {
                separate_step::SepRoundOutcome::Continue {
                    added_this_round,
                    nnz_this_round,
                    work_spent,
                } => (added_this_round, nnz_this_round, work_spent),
                separate_step::SepRoundOutcome::EarlyReturn(outcome) => {
                    return Ok(attach_resume_state(outcome, resumable, state));
                }
            };

        if added_this_round == 0 {
            let _ = state.controller.record_round_with_roi_work(
                0,
                0,
                (
                    sep_work_spent,
                    sep_work_spent.saturating_add(state.sync_phase.pending_purge_lp_work()),
                ),
                state.root_node.bound.lower.as_ref(),
                lctx.initial_incumbent.map(|i| &i.point.objective),
                clock::CancelToken::any_cancelled(lctx.cancel),
            );
            state.sync_phase = phase::RootCutSyncPhase::Steady;
            state.counters.rounds_done = state.counters.rounds_done.saturating_add(1);
            break;
        }

        match resolve_step::resolve_after_cuts_step(
            &lctx,
            &mut muts,
            &mut state,
            added_this_round,
            nnz_this_round,
            sep_work_spent,
        )? {
            prepare::StepFlow::Continue => {}
            prepare::StepFlow::Break => break,
            prepare::StepFlow::Return(outcome) => {
                return Ok(attach_resume_state(outcome, resumable, state));
            }
        }

        if lctx
            .mip_policy
            .search
            .cut_loop
            .defer_purge_to_next_round
            .is_on()
            && !matches!(
                state.sync_phase,
                phase::RootCutSyncPhase::NeedsInitialReseed
            )
        {
            state.sync_phase = phase::RootCutSyncPhase::PendingPurge { lp_work: 0 };
        }
    }

    // Explicit end-of-root purge of Basic/stale root cuts before transitioning to B&B:
    // preserves the 0-pivot basis when only Basic rows were dropped without compaction, and
    // invokes resolve_after_purge cleanly only when non-basic cuts or compaction require it.
    match purge::purge_basic_and_slack_root_cuts_at_exit(
        purge::PurgeResolveEnv {
            ctx: lctx.ctx,
            mip_policy: lctx.mip_policy,
            initial_incumbent: lctx.initial_incumbent,
            has_frac_lazy: lctx.has_frac_lazy,
        },
        muts.lp,
        muts.root_trail,
        muts.cut_pool,
        &mut state,
        (muts.det_clock, muts.global_clock, muts.delta, lctx.cancel),
    )? {
        purge::ExitPurgeOutcome::EarlyReturn(outcome) => {
            return Ok(attach_resume_state(outcome, resumable, state));
        }
        purge::ExitPurgeOutcome::Continue => {}
    }

    Ok(RootCutLoopOutcome::ReadyForBranch(Box::new(
        BranchReadyState {
            root_node: state.root_node,
            primals: state.last_primals,
            basis: Some(muts.lp.capture_basis(basis::CaptureWeights::from(
                lctx.mip_policy.search.lex_hold.carry_warm_basis,
            ))),
            reduced_costs: state.best_reduced_costs,
            cuts_applied: state.counters.applied_refs_total,
            zero_root_flags_on_branch_entry: lctx
                .mip_policy
                .search
                .cut_loop
                .zero_root_flags_on_branch_entry
                .is_on(),
            discovered_incumbent: None,
        },
    )))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain, row_origin};
    use milp_cuts::pool;
    use milp_model::kernel::{cut, cut_proof};
    use milp_model::lp_bridge::{basis, session};
    use milp_model::policy;

    use super::aging;
    use super::phase;
    use super::purge;

    fn sample_cut(
        prob_val: milp_core::space::validity::Validity,
        terms: Vec<(milp_core::problem::column::Id, i64)>,
        upper: i64,
    ) -> cut::Cut {
        let proof = cut_proof::CutProof::combined(
            prob_val,
            cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
        );
        cut::Cut::new(cut::SeparatorSlot::Mir, terms, upper, proof).expect("cut")
    }

    #[test]
    fn root_lp_seed_ignores_heuristic_lp_work_on_the_clock() {
        for heur_lp in [1_u64, 1_000, 1_000_000] {
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            clk.record(clock::CounterFamily::Engine, heur_lp);
            let on_clock = aging::lp_sub_ticks_from_clock(&clk);
            assert!(on_clock > 0);
            for root_lp in [1_u64, 1_000, 1_000_000] {
                assert_eq!(
                    aging::measured_root_lp_sub_ticks(Some(root_lp), &clk),
                    root_lp
                );
            }
            assert_eq!(aging::measured_root_lp_sub_ticks(None, &clk), on_clock);
        }
    }

    #[test]
    fn lp_deactivation_parks_cuts_in_pool_and_never_evicts_applied_rows() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = mb.build().expect("prob");
        let mip = policy::MipPolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, mip.lp_bridge).expect("lp");
        let mut cut_pool = pool::CutPool::with_capacity(16);

        let c_interior = sample_cut(prob.validity(), vec![(x0, 1)], 1);
        let c_tail = sample_cut(prob.validity(), vec![(x1, 1)], 1);
        let ref_interior = cut_pool.insert(c_interior.clone()).expect("ins1").row_ref;
        let ref_tail = cut_pool.insert(c_tail.clone()).expect("ins2").row_ref;

        let mark0 = lp.dynamic_cut_mark();
        let id0 = lp
            .append_integer_row(
                c_interior.terms(),
                domain::Range::AtMost(c_interior.upper()),
            )
            .expect("app0");
        let mark1 = lp.dynamic_cut_mark();
        let id1 = lp
            .append_integer_row(c_tail.terms(), domain::Range::AtMost(c_tail.upper()))
            .expect("app1");

        let mut applied_dyn_rows: BTreeMap<basis::DynamicRowId, row_origin::RowRef> =
            BTreeMap::from([(id0, ref_interior), (id1, ref_tail)]);
        let mut applied_order = vec![(mark0, id0, ref_interior), (mark1, id1, ref_tail)];
        // Interior cut is stale (>= 4), active cut blocks tail? No, mark tail stale at 4 and
        // keep interior at 0 first, then verify tail is deactivated at lp_age=4 yet parked in pool.
        let mut slack_streaks: BTreeMap<row_origin::RowRef, u32> =
            BTreeMap::from([(ref_interior, 0), (ref_tail, 4)]);

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let (deactivated, _) = aging::deactivate_stale_cuts_and_age_pool(
            &mip,
            &mut lp,
            &mut cut_pool,
            &mut applied_dyn_rows,
            &mut applied_order,
            &mut slack_streaks,
            &mut clk,
        )
        .expect("deactivate");
        assert!(clk.spent_sub_ticks() > 0);
        assert_eq!(deactivated, 1);
        assert!(
            cut_pool.entry(ref_tail).is_some(),
            "deactivated cut must stay parked in pool"
        );
        assert!(cut_pool.entry(ref_interior).is_some());

        // Interior stale cut (`streak = 10`) is deactivated while live `ref_tail` (`streak = 0`)
        // remains active in `applied_dyn_rows`, parked cleanly in `cut_pool`, and is never evicted.
        let id2 = lp
            .append_integer_row(c_tail.terms(), domain::Range::AtMost(c_tail.upper()))
            .expect("app2");
        applied_dyn_rows.insert(id2, ref_tail);
        applied_order.push((lp.dynamic_cut_mark(), id2, ref_tail));
        slack_streaks.insert(ref_interior, 10);
        slack_streaks.insert(ref_tail, 0);

        let (deact_int, _) = aging::deactivate_stale_cuts_and_age_pool(
            &mip,
            &mut lp,
            &mut cut_pool,
            &mut applied_dyn_rows,
            &mut applied_order,
            &mut slack_streaks,
            &mut clk,
        )
        .expect("interior deactivate");
        assert_eq!(deact_int, 1);
        assert!(applied_dyn_rows.values().any(|&r| r == ref_tail));
        assert!(
            cut_pool.entry(ref_interior).is_some(),
            "deactivated interior cut stays parked in pool"
        );

        for _ in 0..10 {
            let _ = aging::deactivate_stale_cuts_and_age_pool(
                &mip,
                &mut lp,
                &mut cut_pool,
                &mut applied_dyn_rows,
                &mut applied_order,
                &mut slack_streaks,
                &mut clk,
            )
            .expect("age");
            assert!(
                cut_pool.entry(ref_tail).is_some(),
                "CutPool entry in applied_dyn_rows must never be evicted"
            );
        }
    }

    #[test]
    fn deactivate_stale_root_cuts_preserves_live_pool_entries_and_separates_ages() {
        use std::sync::Arc;

        use milp_core::space::{node, validity};
        use milp_model::kernel::model;
        use milp_model::lp_bridge::direct;

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let tag = constraint::Tag::new(0);
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        let lowered = Arc::new(direct::lower_kernel_model(&km).unwrap());
        let mip_policy = policy::MipPolicy::default();
        let mut lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);

        let make_cut = |col: milp_core::problem::column::Id, upper: i64| {
            let proof = cut_proof::CutProof::combined(
                validity::Validity::below(node::NodeId::new(0, 0)),
                cut_proof::CombinedProof::new(
                    vec![(
                        cut_proof::RowPremise::problem(
                            constraint::Id::new(0),
                            domain::Side::Upper,
                            1,
                            1,
                        ),
                        1,
                    )],
                    Vec::new(),
                    1,
                    cut_proof::RoundMode::Exact,
                ),
            );
            cut::Cut::new(cut::SeparatorSlot::Mir, vec![(col, 1)], upper, proof).expect("cut")
        };

        let mut cut_pool = pool::CutPool::with_capacity(16);
        let c0 = make_cut(x0, 1);
        let c1 = make_cut(x1, 1);
        let r0 = cut_pool.insert(c0.clone()).expect("s0").row_ref;
        let r1 = cut_pool.insert(c1.clone()).expect("s1").row_ref;

        let m0 = lp.dynamic_cut_mark();
        let d0 = lp
            .append_integer_row(c0.terms(), domain::Range::AtMost(c0.upper()))
            .expect("d0");
        lp.set_dynamic_cut_ref(d0, r0);
        let m1 = lp.dynamic_cut_mark();
        let d1 = lp
            .append_integer_row(c1.terms(), domain::Range::AtMost(c1.upper()))
            .expect("d1");
        lp.set_dynamic_cut_ref(d1, r1);

        let mut applied_dyn_rows: BTreeMap<basis::DynamicRowId, row_origin::RowRef> =
            BTreeMap::new();
        applied_dyn_rows.insert(d0, r0);
        applied_dyn_rows.insert(d1, r1);
        let mut applied_order = vec![(m0, d0, r0), (m1, d1, r1)];
        let mut slack_streaks = BTreeMap::new();
        slack_streaks.insert(r0, 3);
        slack_streaks.insert(r1, 0);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

        for _ in 0..10 {
            let (deact, _) = aging::deactivate_stale_cuts_and_age_pool(
                &mip_policy,
                &mut lp,
                &mut cut_pool,
                &mut applied_dyn_rows,
                &mut applied_order,
                &mut slack_streaks,
                &mut clk,
            )
            .expect("age ok");
            assert_eq!(deact, 0);
            assert!(cut_pool.entry(r0).is_some());
            assert!(cut_pool.entry(r1).is_some());
        }

        slack_streaks.insert(r1, 3);
        let (deact_3, _) = aging::deactivate_stale_cuts_and_age_pool(
            &mip_policy,
            &mut lp,
            &mut cut_pool,
            &mut applied_dyn_rows,
            &mut applied_order,
            &mut slack_streaks,
            &mut clk,
        )
        .expect("streak 3 ok");
        assert_eq!(deact_3, 0, "lp_age = 4 must retain streak-3 cut in LP");

        slack_streaks.insert(r1, 4);
        let (deact_4, _) = aging::deactivate_stale_cuts_and_age_pool(
            &mip_policy,
            &mut lp,
            &mut cut_pool,
            &mut applied_dyn_rows,
            &mut applied_order,
            &mut slack_streaks,
            &mut clk,
        )
        .expect("streak 4 ok");
        assert_eq!(deact_4, 1);
        assert_eq!(applied_dyn_rows.len(), 1);
        assert!(cut_pool.entry(r1).is_some());

        slack_streaks.insert(r0, 4);
        let (deact_r0, _) = aging::deactivate_stale_cuts_and_age_pool(
            &mip_policy,
            &mut lp,
            &mut cut_pool,
            &mut applied_dyn_rows,
            &mut applied_order,
            &mut slack_streaks,
            &mut clk,
        )
        .expect("r0 streak 4 ok");
        assert_eq!(deact_r0, 1);
        assert!(applied_dyn_rows.is_empty());
        assert!(cut_pool.entry(r1).is_some());
    }

    #[test]
    fn resync_applied_order_retains_surviving_ids_on_length_mismatch() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = mb.build().expect("prob");
        let mip = policy::MipPolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, mip.lp_bridge).expect("lp");
        let mut cut_pool = pool::CutPool::with_capacity(16);

        let c_global = sample_cut(prob.validity(), vec![(x0, 1)], 1);
        let c_local = sample_cut(prob.validity(), vec![(x1, 1)], 1);
        let r_local = cut_pool.insert(c_local.clone()).expect("ins").row_ref;

        let _global_id = lp
            .append_global_integer_row(c_global.terms(), domain::Range::AtMost(c_global.upper()))
            .expect("global");
        let mark_local = lp.dynamic_cut_mark();
        let local_id = lp
            .append_integer_row(c_local.terms(), domain::Range::AtMost(c_local.upper()))
            .expect("local");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let _ = lp
            .solve(
                session::LpRequest::from_policy(&mip.lp_bridge),
                None,
                &mut clk,
            )
            .expect("solve");

        // live_ids has length 2 (global + local), whereas applied_order has length 1 (local only).
        let mut applied_dyn_rows = BTreeMap::from([(local_id, r_local)]);
        let mut applied_order = vec![(mark_local, local_id, r_local)];

        aging::resync_applied_order_after_compaction(
            &lp,
            &cut_pool,
            &mut applied_dyn_rows,
            &mut applied_order,
            &mut clk,
        );
        assert_eq!(applied_order.len(), 1);
        assert_eq!(applied_dyn_rows.get(&local_id), Some(&r_local));
    }

    #[test]
    fn oversize_efficacy_mult_scales_proportionally() {
        use milp_cuts::exact;
        use milp_cuts::pool::select as pool_select;
        use milp_cuts::settings;

        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 100).expect("x0");
        let x1 = mb.add_integer(0, 100).expect("x1");
        let r0 = mb
            .add_linear_domain(
                vec![(x0, 1), (x1, 1)],
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = mb.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let base_cfg = settings::CutSettings::from_policy(policy::CutsPolicy::default());
        let eff_floor = base_cfg.structural.min_efficacy.approximate();
        assert!((eff_floor - 1e-4).abs() < 1e-12);

        let proof = cut_proof::CutProof::combined(
            prob.validity(),
            cut_proof::CombinedProof::new(
                vec![(
                    cut_proof::RowPremise::problem(r0, domain::Side::Lower, 1, 1),
                    1,
                )],
                Vec::new(),
                1,
                cut_proof::RoundMode::Exact,
            ),
        );

        let mut cut_pool = pool::CutPool::with_capacity(16);
        for k in 0..4_i64 {
            let c = sample_cut(prob.validity(), vec![(x0, k + 1), (x1, 1)], k + 2);
            let _ = cut_pool.insert(c).expect("pool insert");
        }

        // Sweep oversize_efficacy_mult in {1, 10, 50} and verify threshold strictly equals
        // mult * eff_floor (no collapse to 0.05 -> 1.0 or 0.001 rounding cliff).
        for mult in [1_u32, 10, 50] {
            let mut cut_loop = policy::CutLoopPolicy::default();
            cut_loop.oversize_pool_trigger = policy::PositiveCount::const_new(4);
            cut_loop.oversize_efficacy_mult = policy::PositiveCount::const_new(mult);
            let eff_cfg = phase::apply_oversize_pool_filtering(base_cfg, cut_pool.len(), &cut_loop);
            let expected_floor = f64::from(mult) * eff_floor;
            let actual_floor = eff_cfg.structural.min_efficacy.approximate();
            assert!(
                (actual_floor - expected_floor).abs() < 1e-9,
                "mult={mult}: expected {expected_floor}, got {actual_floor}"
            );

            // Construct cuts straddling `expected_floor` using `x0 <= 1` with norm = 1.
            // At point = [1.0 + expected_floor * 0.9, 0.0], efficacy is 0.9 * expected_floor (rejected).
            // At point = [1.0 + expected_floor * 1.1, 0.0], efficacy is 1.1 * expected_floor (accepted).
            let cand_cut = cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x0, 1)], 1, proof.clone())
                .expect("cand");

            let below_pt = [1.0 + expected_floor * 0.9, 0.0];
            let below_sel = pool_select::select_cuts(
                &pool_select::SelectionRequest::new(
                    &prob, &col_sides, &below_pt, None, &eff_cfg, 8, 1_024,
                ),
                vec![cand_cut.clone()],
            );
            assert!(
                below_sel.accepted.is_empty(),
                "mult={mult}: cut with 0.9 * mult * eff_floor must be rejected"
            );

            let above_pt = [1.0 + expected_floor * 1.1, 0.0];
            let above_sel = pool_select::select_cuts(
                &pool_select::SelectionRequest::new(
                    &prob, &col_sides, &above_pt, None, &eff_cfg, 8, 1_024,
                ),
                vec![cand_cut],
            );
            assert_eq!(
                above_sel.accepted.len(),
                1,
                "mult={mult}: cut with 1.1 * mult * eff_floor must be accepted"
            );
        }
    }

    #[test]
    fn end_of_root_purge_drops_basic_cuts_to_dormant_preserving_basis() {
        use std::sync::Arc;

        use milp_model::kernel::metrics;

        use crate::branch::{state, store};

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("r0");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 3), (x1, 5)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let mut lp =
            session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).expect("lp");
        let root_trail =
            crate::branch::test_helpers::trail_from_problem(&ctx.problems.problem).expect("trail");
        let mut cut_pool = pool::CutPool::with_capacity(16);

        // Slack cut `x0 + x1 <= 2` (will be Basic at optimal point [0.5, 0.0]) and
        // tight active cut `-x0 <= -1` (i.e. `x0 >= 1`, binding at optimal point [1.0, 0.0]).
        let basic_cut = sample_cut(prob.validity(), vec![(x0, 1), (x1, 1)], 2);
        let tight_cut = sample_cut(prob.validity(), vec![(x0, -1)], -1);
        let r_basic = cut_pool.insert(basic_cut.clone()).expect("ins_b").row_ref;
        let r_tight = cut_pool.insert(tight_cut.clone()).expect("ins_t").row_ref;
        cut_pool.mark_active(r_basic);
        cut_pool.mark_active(r_tight);

        let m_basic = lp.dynamic_cut_mark();
        let d_basic = lp
            .append_integer_row(basic_cut.terms(), domain::Range::AtMost(basic_cut.upper()))
            .expect("d_basic");
        lp.set_dynamic_cut_ref(d_basic, r_basic);
        let m_tight = lp.dynamic_cut_mark();
        let d_tight = lp
            .append_integer_row(tight_cut.terms(), domain::Range::AtMost(tight_cut.upper()))
            .expect("d_tight");
        lp.set_dynamic_cut_ref(d_tight, r_tight);

        let mut det_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut global_clock = clock::GlobalClock::new(clock::FamilyWeights::default());
        let mut delta = metrics::MetricsDelta::default();
        let session::LpOutcome::Optimal { primal, .. } = lp
            .solve(
                session::LpRequest::from_policy(&mip.lp_bridge),
                None,
                &mut det_clock,
            )
            .expect("solve")
        else {
            panic!("expected optimal");
        };

        let mut root_state = super::ResumableRootCutLoopState {
            root_node: store::StoredNode::root(milp_core::space::node::NodeId::new(0, 0), 0),
            last_primals: Some(primal),
            controller: milp_cuts::control::CutLoopController::new(
                mip.cuts,
                milp_cuts::control::ContextMode::Root,
                1,
                2,
                1_000,
                None,
            ),
            counters: super::phase::RootCutCounters {
                max_rounds: 4,
                rounds_done: 1,
                applied_refs_total: 2,
                lazy_rounds_done: 0,
            },
            sync_phase: super::phase::RootCutSyncPhase::Steady,
            best_reduced_costs: None,
            ledger: super::phase::AppliedCutLedger {
                applied_dyn_rows: BTreeMap::from([(d_basic, r_basic), (d_tight, r_tight)]),
                applied_order: vec![(m_basic, d_basic, r_basic), (m_tight, d_tight, r_tight)],
                slack_streaks: BTreeMap::from([(r_basic, 1), (r_tight, 0)]),
            },
        };

        let lp_solves_before = delta.lp_solves;
        let outcome = purge::purge_basic_and_slack_root_cuts_at_exit(
            super::purge::PurgeResolveEnv {
                ctx: &ctx,
                mip_policy: &mip,
                initial_incumbent: None,
                has_frac_lazy: false,
            },
            &mut lp,
            &root_trail,
            &mut cut_pool,
            &mut root_state,
            (&mut det_clock, &mut global_clock, &mut delta, None),
        )
        .expect("exit purge");
        assert!(matches!(outcome, purge::ExitPurgeOutcome::Continue));
        // Only Basic cut was deactivated without compaction -> 0 extra LP solves!
        assert_eq!(delta.lp_solves, lp_solves_before);
        assert_eq!(
            cut_pool.entry(r_basic).map(|e| e.state()),
            Some(pool::PoolEntryState::Dormant)
        );
        assert_eq!(
            cut_pool.entry(r_tight).map(|e| e.state()),
            Some(pool::PoolEntryState::ActiveInLp)
        );
        assert_eq!(lp.dynamic_cut_count(), 1);
    }

    #[test]
    fn purge_infeasible_requires_verified_farkas() {
        assert!(matches!(
            purge::classify_purge_infeasible(true),
            purge::PurgeResolveResult::StopOrClose(super::RootCutLoopOutcome::Infeasible)
        ));
        assert!(matches!(
            purge::classify_purge_infeasible(false),
            purge::PurgeResolveResult::StopCutting
        ));
    }

    #[test]
    fn root_face_fixings_stamp_depth_zero_and_propagate_trail_errors() {
        use std::sync::Arc;

        use crate::branch::{reduced_costs, state, trail};

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, mip.lp_bridge).expect("lp");
        let mut root_trail = trail::BranchTrail::from_model(&ctx.problems.kernel_model);
        let mut fixings = reduced_costs::GlobalFixingTable::default();
        let mut deltas = Vec::new();
        let cutoff_val = ctx
            .objective
            .base_validity
            .join(ctx.objective.cutoff_validity())
            .expect("cutoff validity");

        // Valid root face fixing stamps explicit depth 0 so depth-1 branches never collide.
        let conflict = super::resolve_step::apply_root_face_fixings(
            ctx.objective.active_level,
            cutoff_val,
            &[(x0, domain::Side::Upper, 0)],
            &mut root_trail,
            &mut lp,
            &mut fixings,
            &mut deltas,
        )
        .expect("valid fixing");
        assert!(!conflict);
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas.first().and_then(|d| d.depth), Some(0));

        let mut branch_deltas = deltas.clone();
        branch_deltas.push(
            trail::PendingBoundDelta::new(x1, domain::Side::Lower, 1, trail::BoxOrigin::Exact)
                .with_depth(1),
        );
        assert_eq!(
            trail::binary_decision_at_depth(&branch_deltas, 1).map(|(_, c, _, _)| c),
            Some(x1)
        );

        // Invalid column id returns Err rather than false Optimal.
        let bad_col = milp_core::problem::column::Id::new(99);
        let err = super::resolve_step::apply_root_face_fixings(
            ctx.objective.active_level,
            cutoff_val,
            &[(bad_col, domain::Side::Upper, 0)],
            &mut root_trail,
            &mut lp,
            &mut fixings,
            &mut deltas,
        );
        assert!(err.is_err(), "trail error must propagate loudly");
    }

    #[test]
    fn root_face_fixings_rejects_lp_box_desync_on_tightened_empty() {
        use std::sync::Arc;

        use milp_simplex::bound;

        use crate::branch::{reduced_costs, state, trail};

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, mip.lp_bridge).expect("lp");
        let mut root_trail = trail::BranchTrail::from_model(&ctx.problems.kernel_model);
        let mut fixings = reduced_costs::GlobalFixingTable::default();
        let mut deltas = Vec::new();
        let cutoff_val = ctx
            .objective
            .base_validity
            .join(ctx.objective.cutoff_validity())
            .expect("cutoff validity");

        // Desync the LP box relative to `root_trail`: LP fixes x0 >= 1 while trail keeps [0, 1].
        assert_eq!(
            lp.tighten_column(x0, domain::Side::Lower, 1).expect("lp"),
            bound::Tightened::Applied
        );
        let res = super::resolve_step::apply_root_face_fixings(
            ctx.objective.active_level,
            cutoff_val,
            &[(x0, domain::Side::Upper, 0)],
            &mut root_trail,
            &mut lp,
            &mut fixings,
            &mut deltas,
        );
        assert!(
            matches!(res, Err(crate::SearchError::Invariant { .. })),
            "expected loud invariant error on Tightened::Empty, got {res:?}"
        );
        assert!(deltas.is_empty());
    }

    #[test]
    fn reapply_trail_fixings_rejects_lp_box_desync_on_tightened_empty() {
        use std::sync::Arc;

        use milp_model::kernel::trail as kernel_trail;
        use milp_simplex::bound;

        use crate::branch::{state, trail};

        for (trail_side, trail_val, lp_side, lp_val) in [
            (domain::Side::Upper, 0_i64, domain::Side::Lower, 1_i64),
            (domain::Side::Lower, 1_i64, domain::Side::Upper, 0_i64),
        ] {
            let mut mb = builder::Builder::new();
            let x0 = mb.add_binary().expect("x0");
            mb.add_level(
                objective::Sense::Minimize,
                vec![(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = Arc::new(mb.build().expect("prob"));
            let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
            let ctx = state::LevelContext::new(bundle, 0, None);
            let mip = policy::MipPolicy::default();
            let mut lp = session::LpSession::from_problem(&prob, mip.lp_bridge).expect("lp");
            let mut root_trail = trail::BranchTrail::from_model(&ctx.problems.kernel_model);

            assert_eq!(
                root_trail
                    .tighten(
                        x0,
                        trail_side,
                        trail_val,
                        kernel_trail::TrailReason::ObjectiveCutoff {
                            level: ctx.objective.active_level,
                        },
                        trail::BoxOrigin::Exact,
                        false,
                    )
                    .expect("trail"),
                kernel_trail::TightenOutcome::Tightened
            );
            assert_eq!(
                lp.tighten_column(x0, lp_side, lp_val).expect("lp"),
                bound::Tightened::Applied
            );

            let res = aging::reapply_trail_fixings_to_lp(&prob, &root_trail, &mut lp);
            assert!(
                matches!(res, Err(crate::SearchError::Invariant { .. })),
                "expected loud invariant error on Tightened::Empty for {trail_side:?}, got {res:?}"
            );
        }
    }

    #[test]
    fn separate_step_preserves_cutoff_reach_and_does_not_widen_across_lex_levels() {
        use std::sync::Arc;

        use milp_core::space::validity;
        use milp_model::kernel::trail as kernel_trail;

        use crate::branch::{reduced_costs, state, trail};

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        let x2 = mb.add_binary().expect("x2");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("lvl0");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("lvl1");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mut root_trail = trail::BranchTrail::from_model(&ctx.problems.kernel_model);

        // Entry 0: prior to any ObjectiveCutoff -> AllLevels.
        root_trail
            .tighten(
                x0,
                domain::Side::Upper,
                0,
                kernel_trail::TrailReason::Clause {
                    id: kernel_trail::ClauseId::new(0),
                },
                trail::BoxOrigin::Exact,
                false,
            )
            .expect("x0");
        // Entry 1: ObjectiveCutoff at level 0 -> Level(0).
        root_trail
            .tighten(
                x1,
                domain::Side::Upper,
                0,
                kernel_trail::TrailReason::ObjectiveCutoff {
                    level: ctx.objective.active_level,
                },
                trail::BoxOrigin::Exact,
                false,
            )
            .expect("x1");
        // Entry 2: subsequent propagation after ObjectiveCutoff -> must stay Level(0).
        root_trail
            .tighten(
                x2,
                domain::Side::Lower,
                1,
                kernel_trail::TrailReason::Clause {
                    id: kernel_trail::ClauseId::new(1),
                },
                trail::BoxOrigin::Exact,
                false,
            )
            .expect("x2");

        let promoted = super::separate_step::promote_root_trail_fixings(
            &prob,
            root_trail.kernel().entries(),
            ctx.objective.base_validity,
            ctx.objective.cutoff_validity(),
        );
        assert_eq!(promoted.len(), 3);
        let lvl0_reach = validity::Reach::Level(ctx.objective.active_level);
        assert_eq!(
            promoted.first().map(|f| f.validity.reach()),
            Some(validity::Reach::AllLevels)
        );
        assert_eq!(
            promoted.get(1).map(|f| f.validity.reach()),
            Some(lvl0_reach)
        );
        assert_eq!(
            promoted.get(2).map(|f| f.validity.reach()),
            Some(lvl0_reach)
        );

        let mut table = reduced_costs::GlobalFixingTable::default();
        let cutoff_val = ctx
            .objective
            .base_validity
            .join(ctx.objective.cutoff_validity())
            .expect("cutoff");
        let _ = table.merge_fixings(&[reduced_costs::GlobalFixing::new(
            x1,
            domain::Side::Upper,
            0,
            cutoff_val,
        )]);
        let _ = table.merge_fixings(&promoted);
        let lvl1 = objective::LevelId::new(1);
        assert!(
            table
                .active_slice(lvl1, None)
                .iter()
                .all(|f| f.column == x0),
            "cutoff-dependent fixings must not leak into level 1"
        );
    }

    #[test]
    fn resync_applied_order_does_not_bind_dropped_cut_to_renumbered_row() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        let x2 = mb.add_binary().expect("x2");
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2), (x2, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = mb.build().expect("prob");
        let mip = policy::MipPolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, mip.lp_bridge).expect("lp");
        let mut cut_pool = pool::CutPool::with_capacity(16);

        let c_global = sample_cut(prob.validity(), vec![(x0, 1)], 1);
        let c1 = sample_cut(prob.validity(), vec![(x1, 1)], 1);
        let c2 = sample_cut(prob.validity(), vec![(x2, 1)], 1);
        let r1 = cut_pool.insert(c1.clone()).expect("ins1").row_ref;
        let r2 = cut_pool.insert(c2.clone()).expect("ins2").row_ref;

        // Untracked global row ensures live_ids.len() != applied_order.len().
        let _global_id = lp
            .append_global_integer_row(c_global.terms(), domain::Range::AtMost(c_global.upper()))
            .expect("global");
        let d1 = lp
            .append_integer_row(c1.terms(), domain::Range::AtMost(c1.upper()))
            .expect("d1");
        let d2 = lp
            .append_integer_row(c2.terms(), domain::Range::AtMost(c2.upper()))
            .expect("d2");
        lp.deactivate_dynamic_cuts(&[d1]).expect("deactivate");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let _ = lp
            .solve(
                session::LpRequest::from_policy(&mip.lp_bridge),
                None,
                &mut clk,
            )
            .expect("solve");

        // Simulate stale pre-compaction IDs: `r1` was dropped while `d2` now holds `c2`/`r2`.
        let mut applied_dyn_rows = BTreeMap::from([(d2, r1), (d1, r2)]);
        let mut applied_order = vec![(0, d2, r1), (1, d1, r2)];
        aging::resync_applied_order_after_compaction(
            &lp,
            &cut_pool,
            &mut applied_dyn_rows,
            &mut applied_order,
            &mut clk,
        );

        assert_eq!(applied_order.len(), 1);
        assert_eq!(applied_order.first().map(|&(_, _, r)| r), Some(r2));
        assert_eq!(applied_order.first().map(|&(_, id, _)| id), Some(d2));
        assert_eq!(applied_dyn_rows.get(&d2), Some(&r2));
        assert!(applied_dyn_rows.values().all(|&r| r != r1));
    }

    struct FracLazyRow {
        x0: milp_core::problem::column::Id,
        x1: milp_core::problem::column::Id,
        support: [milp_core::problem::column::Id; 2],
    }

    impl milp_core::space::lazy::LazyFamily for FracLazyRow {
        fn id(&self) -> milp_core::space::lazy::Id {
            milp_core::space::lazy::Id::new(0)
        }

        fn capabilities(&self) -> milp_core::space::lazy::Capabilities {
            milp_core::space::lazy::Capabilities::Fractional
        }

        fn support(&self) -> &[milp_core::problem::column::Id] {
            &self.support
        }

        fn owned(&self) -> &[milp_core::problem::column::Id] {
            &[]
        }

        fn check(
            &self,
            _point: &milp_core::space::Point,
            _meter: &mut milp_core::space::lazy::Meter,
        ) -> milp_core::space::lazy::Verdict {
            milp_core::space::lazy::Verdict::Holds
        }

        fn complete(
            &self,
            point: &milp_core::space::Point,
            _meter: &mut milp_core::space::lazy::Meter,
        ) -> Option<milp_core::space::Point> {
            Some(point.clone())
        }

        fn separate(
            &self,
            _point: &milp_core::space::Relaxed,
            out: &mut Vec<constraint::LinearConstraint>,
            meter: &mut milp_core::space::lazy::Meter,
        ) {
            meter.charge(1);
            out.push(constraint::LinearConstraint::new(
                vec![(self.x0, 1), (self.x1, 1)],
                domain::Range::AtLeast(2),
            ));
        }

        fn locks(
            &self,
            _column: milp_core::problem::column::Id,
        ) -> Option<milp_core::space::lazy::Locks> {
            None
        }
    }

    #[test]
    fn separate_step_attributes_lazy_apply_ticks_to_root_cuts() {
        use milp_cuts::control::{self as scheduler, round};
        use milp_cuts::settings;
        use milp_model::kernel::{cert_policy, metrics};

        use crate::branch::{reduced_costs, state, store, trail};

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let fam = std::sync::Arc::new(FracLazyRow {
            x0,
            x1,
            support: [x0, x1],
        });
        let prob = std::sync::Arc::new(
            mb.build()
                .expect("prob")
                .with_families(milp_core::space::lazy::Families::new(vec![fam]))
                .expect("families"),
        );
        let bundle = state::ProblemBundle::unreduced(std::sync::Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mut mip = policy::MipPolicy::default();
        mip.cuts.enabled = policy::Switch::Off;
        let mut lp = session::LpSession::from_problem(&prob, mip.lp_bridge).expect("lp");
        let mut root_trail = trail::BranchTrail::from_model(&ctx.problems.kernel_model);
        let mut cut_pool = pool::CutPool::with_capacity(16);
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip.execution.family_weights());
        let mut det_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
        let mut delta = metrics::MetricsDelta::new();
        let mut node_allocator = store::NodeAllocator::new(0, 1);
        let root_node = store::StoredNode::root(node_allocator.next_id(), 0);
        let mut state = super::ResumableRootCutLoopState {
            root_node,
            last_primals: Some(vec![0.5, 0.5]),
            controller: scheduler::CutLoopController::new(
                mip.cuts,
                scheduler::ContextMode::Root,
                1,
                2,
                1_000,
                None,
            ),
            counters: phase::RootCutCounters {
                max_rounds: 4,
                rounds_done: 0,
                applied_refs_total: 0,
                lazy_rounds_done: 0,
            },
            sync_phase: phase::RootCutSyncPhase::Steady,
            best_reduced_costs: None,
            ledger: phase::AppliedCutLedger::default(),
        };
        let lctx = super::CutLoopCtx {
            ctx: &ctx,
            mip_policy: &mip,
            cert_pol: cert_policy::CertificationPolicy::from_policy(mip.cert),
            initial_incumbent: None,
            exact_held: &[],
            has_frac_lazy: true,
            initial_nnz: 2,
            max_lp_seed: 100,
            cancel: None,
        };
        let mut muts = super::CutLoopMut {
            lp: &mut lp,
            root_trail: &mut root_trail,
            cut_pool: &mut cut_pool,
            fixings: &mut fixings,
            global_clock: &mut global_clock,
            det_clock: &mut det_clock,
            delta: &mut delta,
            node_allocator: &mut node_allocator,
        };
        let round_driver = round::CutRound::new(mip.cuts);
        let cut_settings = settings::CutSettings::from_policy(mip.cuts);
        let ablation = milp_model::ablation::AblationOverrides::default();
        let budget = scheduler::RoundBudget::new(10, 100, 10_000);

        let out = super::separate_step::separate_and_apply_round(
            &lctx,
            &mut muts,
            &mut state,
            &[0.5, 0.5],
            super::separate_step::SepRoundParams {
                round_driver: &round_driver,
                cut_settings,
                ablation: &ablation,
                budget,
                round_idx: 0,
            },
        )
        .expect("separate_step");
        assert!(matches!(
            out,
            super::separate_step::SepRoundOutcome::Continue {
                added_this_round: 1,
                ..
            }
        ));
        assert_eq!(
            delta
                .phase_sub_ticks
                .get(metrics::Phase::RootCuts.index())
                .copied(),
            Some(det_clock.spent_sub_ticks())
        );
    }
}
