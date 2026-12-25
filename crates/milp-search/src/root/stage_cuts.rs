//! Stage 3 of Node 0: coordinated root cutting planes and post-cut dual polishing.

use std::sync::Arc;

use milp_core::{clock, domain, problem};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, direct, session, verify};

use super::budgets;
use super::heur_pass;
use super::stage_par_root;
use crate::branch::store;
use crate::{self as search, root_cuts};

pub(super) struct Stage4ResumeState {
    pub(super) root_heur_spent: u64,
    pub(super) completed_mask: u8,
    pub(super) stage_used: u64,
    pub(super) comp_used: u64,
    pub(super) parallel_done: bool,
}

pub(super) struct Stage4Entry {
    pub(super) before_lp_fixings: Vec<(problem::column::Id, domain::Side, i64)>,
    pub(super) lowered: Arc<direct::LoweredModel>,
    pub(super) final_root_node: store::StoredNode,
    pub(super) final_primals: Option<Vec<f64>>,
    pub(super) root_basis: Option<basis::BasisState>,
    pub(super) root_lb: Option<number::Rational>,
    pub(super) root_rc_raw: Option<verify::RawReducedCostBundle>,
    pub(super) zero_root_flags: bool,
    pub(super) suite_driver: Box<heur::suite::HeurSuite>,
    pub(super) warm_heur_basis: Option<basis::BasisState>,
    pub(super) primary_lp_opt: Option<Box<session::LpSession>>,
    pub(super) resume: Stage4ResumeState,
}

pub(super) enum CutsStageOutcome {
    ContinueToHeuristics(Box<Stage4Entry>),
    EarlyReturn(Box<super::RootStageOutcome>),
}

pub(super) fn run_stage_cuts(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    entry: stage_par_root::Stage3Entry,
    resumed_into_cuts: bool,
    resumed_cut_state: Option<Box<root_cuts::ResumableRootCutLoopState>>,
    node_allocator: &mut store::NodeAllocator,
) -> Result<CutsStageOutcome, search::SearchError> {
    let ctx = rctx.ctx;
    let mip_policy = rctx.mip_policy;
    let prob = &ctx.problems.problem;
    let km = &ctx.problems.kernel_model;
    let active_level = ctx.objective.active_level;

    let stage_par_root::Stage3Entry {
        before_lp_fixings,
        lowered,
        mut primary_lp,
        mut root_trail,
        lp_primals,
        steering_primals,
        mut root_basis,
        mut root_lb,
        mut root_rc_raw,
        root_node,
        suite_driver,
        root_heur_spent,
    } = entry;

    let warm_heur_basis = root_basis.clone();
    // Stage 3: Coordinated Root Cutting Planes.
    let mut cut_delta = metrics::MetricsDelta::new();
    let initial_cut_primals = if primary_lp.tableau(prob).is_some() {
        lp_primals.clone()
    } else {
        None
    };
    let use_resumable_cuts = resumed_into_cuts
        || rctx.schedule.cut_schedule == super::RootCutSchedule::RunInStage3Resumable;
    let epoch_root_lp = rctx
        .prior_root_lp_sub_ticks
        .saturating_add(rmut.global_metrics.phase_sub_ticks(metrics::Phase::RootLp));
    let total_root_lp_sub_ticks = rmut
        .global_metrics
        .lp_cost()
        .effective_resolve_sub_ticks(km.total_nnz())
        .map_or(epoch_root_lp, |eff| eff.max(epoch_root_lp));
    let cuts_out = root_cuts::run_root_cut_loop(
        root_cuts::io::RootCutLoopRequest {
            ctx,
            mip_policy,
            initial_node: root_node,
            initial_primals: initial_cut_primals,
            initial_incumbent: rmut.best_incumbent.as_ref(),
            exact_held: rctx.exact_held,
            root_lp_sub_ticks: (total_root_lp_sub_ticks > 0).then_some(total_root_lp_sub_ticks),
            resumable: use_resumable_cuts,
            resume_state: resumed_cut_state,
            ablation: rmut.heur_scheduler.ablation_overrides(),
            cancel: rctx.cancel,
        },
        root_cuts::io::RootCutLoopTargets {
            lp: &mut primary_lp,
            root_trail: &mut root_trail,
            cut_pool: rmut.cut_pool,
            fixings: rmut.fixings,
            global_clock: rmut.global_clock,
            det_clock: rmut.main_clk,
            delta: &mut cut_delta,
            node_allocator,
            observer: &mut *rmut.observer,
        },
    )?;
    rmut.global_clock.absorb(rmut.main_clk);
    rmut.global_metrics.merge_delta(&cut_delta);

    let cuts_out = root_cuts::face_fixing::settle_under_cutoff(
        cuts_out,
        &root_trail,
        rmut.best_incumbent.as_ref(),
    );
    let (final_root_node, final_primals, zero_root_flags) = match cuts_out {
        root_cuts::RootCutLoopOutcome::Infeasible => {
            return Ok(CutsStageOutcome::EarlyReturn(Box::new(
                super::RootStageOutcome::Infeasible,
            )));
        }
        root_cuts::RootCutLoopOutcome::Optimal {
            incumbent,
            dual_bound,
            reduced_costs,
        } => {
            if let Some(rc_box) = reduced_costs {
                root_rc_raw = Some(*rc_box);
            }
            let dual_bound = dual_bound.min(incumbent.point.objective.clone());
            let incumbent = incumbent.succeeding(rmut.best_incumbent.as_ref());
            rmut.observer
                .on_event(&search::SearchEvent::IncumbentAccepted {
                    level: active_level,
                    objective: incumbent.point.objective.clone(),
                    source: incumbent.point.source,
                    cumulative_sub_ticks: rmut.global_clock.cumulative_sub_ticks(),
                });
            return Ok(CutsStageOutcome::EarlyReturn(Box::new(
                super::RootStageOutcome::Optimal {
                    incumbent,
                    dual_bound,
                    root_reduced_costs: heur_pass::build_safe_reduced_cost_table(
                        ctx,
                        root_rc_raw.as_ref(),
                        rmut.fixings,
                        &before_lp_fixings,
                    ),
                },
            )));
        }
        root_cuts::RootCutLoopOutcome::Stopped {
            reason,
            best_dual_bound,
            state: mut cut_state,
        } => {
            let mut suite_driver = suite_driver;
            let merged_lb = root_cuts::face_fixing::cap_at_incumbent(
                budgets::merge_best_bound(root_lb, best_dual_bound),
                rmut.best_incumbent.as_ref(),
            );
            if let Some(ref mut st) = cut_state {
                st.root_node.bound.lower = merged_lb.clone();
            }
            let cut_basis = primary_lp.capture_basis(basis::CaptureWeights::from(
                mip_policy.search.lex_hold.carry_warm_basis,
            ));
            let updated_primals = primary_lp
                .primal_iterate()
                .or_else(|| cut_state.as_ref().and_then(|st| st.last_primals.clone()))
                .or(lp_primals);
            if let Some(rc) = primary_lp.take_reduced_costs() {
                root_rc_raw = Some(rc);
            } else if let Some(rc) = cut_state
                .as_ref()
                .and_then(|st| st.best_reduced_costs.clone())
            {
                root_rc_raw = Some(rc);
            }
            let rc_table = heur_pass::build_safe_reduced_cost_table(
                ctx,
                root_rc_raw.as_ref(),
                rmut.fixings,
                &before_lp_fixings,
            );
            let suspended = Some(Box::new(super::SuspendedRootStage {
                point: super::types::RootResumePoint::RootCuts {
                    before_lp_fixings,
                    lowered,
                    lp_primals: updated_primals,
                    steering_primals,
                    root_basis: Some(cut_basis),
                    root_lb: merged_lb.clone(),
                    root_rc_raw,
                    root_heur_spent,
                    cut_session: Some(Box::new(super::types::ResumableRootCutSession {
                        primary_lp,
                        root_trail,
                        cut_loop_state: cut_state,
                    })),
                },
                incumbent: rmut.best_incumbent.clone(),
                completion: suite_driver.take_completion_account(),
                candidate_ray: rmut.candidate_ray.clone(),
            }));
            return Ok(CutsStageOutcome::EarlyReturn(Box::new(
                super::RootStageOutcome::Stopped {
                    reason,
                    best_dual_bound: merged_lb,
                    incumbent: rmut.best_incumbent.clone(),
                    root_reduced_costs: rc_table,
                    suspended,
                    candidate_ray: rmut.candidate_ray.clone(),
                },
            )));
        }
        root_cuts::RootCutLoopOutcome::ReadyForBranch(branch_ready) => {
            if let Some(inc) = branch_ready.discovered_incumbent {
                budgets::record_verified_incumbent(rmut.verified_incumbents, inc.clone());
                if budgets::is_better_incumbent(ctx, &inc, rmut.best_incumbent.as_ref()) {
                    rmut.observer
                        .on_event(&search::SearchEvent::IncumbentAccepted {
                            level: active_level,
                            objective: inc.point.objective.clone(),
                            source: inc.point.source,
                            cumulative_sub_ticks: rmut.global_clock.cumulative_sub_ticks(),
                        });
                    search::adopt_incumbent(rmut.best_incumbent, inc);
                }
                if let Some(ref inc_fin) = *rmut.best_incumbent
                    && let Some(ref ray) = *rmut.candidate_ray
                    && let Some(orig_ray) = heur_pass::try_certify_unbounded_at_incumbent(
                        ctx,
                        active_level,
                        Some(ray),
                        inc_fin,
                        rctx.held_levels,
                        (mip_policy, rctx.cancel),
                        (rmut.main_clk, rmut.global_clock),
                    )?
                {
                    return Ok(CutsStageOutcome::EarlyReturn(Box::new(
                        super::RootStageOutcome::Unbounded {
                            ray: Some(orig_ray),
                            incumbent: Some(inc_fin.clone()),
                        },
                    )));
                }
            }
            if branch_ready.reduced_costs.is_some() {
                root_rc_raw = branch_ready.reduced_costs;
            }
            let zero_flags = branch_ready.zero_root_flags_on_branch_entry;
            if branch_ready.cuts_applied > 0 {
                let cut_metric = metrics::MetricsDelta {
                    cuts_applied: branch_ready.cuts_applied as u64,
                    ..metrics::MetricsDelta::new()
                };
                rmut.global_metrics.merge_delta(&cut_metric);
            }
            if let Some(ref b) = branch_ready.root_node.bound.lower
                && root_lb.as_ref().is_none_or(|old| *b > *old)
            {
                root_lb = Some(b.clone());
            }
            if branch_ready.basis.is_some() {
                root_basis = branch_ready.basis;
            }
            let mut final_node = branch_ready.root_node;
            let mut polish_delta3 = metrics::MetricsDelta::new();
            root_cuts::purge::polish_root_lp_dual_bound(
                ctx,
                mip_policy,
                &mut primary_lp,
                rmut.best_incumbent.as_ref().map(|i| &i.point.objective),
                &mut root_lb,
                (rmut.main_clk, rmut.global_clock, &mut polish_delta3),
                rctx.cancel,
            );
            rmut.global_metrics.merge_delta(&polish_delta3);
            if matches!(
                search::check_budget(mip_policy, rmut.global_clock, rctx.cancel),
                clock::CheckOutcome::Continue
            ) {
                search::report_dual_bound(
                    rmut.observer,
                    active_level,
                    root_lb.as_ref(),
                    rmut.best_incumbent.as_ref().map(|i| &i.point.objective),
                    rmut.global_clock.cumulative_sub_ticks(),
                );
            }
            root_lb =
                root_cuts::face_fixing::cap_at_incumbent(root_lb, rmut.best_incumbent.as_ref());
            final_node.bound.lower.clone_from(&root_lb);
            (
                final_node,
                branch_ready.primals.or(lp_primals).or(steering_primals),
                zero_flags,
            )
        }
    };

    Ok(CutsStageOutcome::ContinueToHeuristics(Box::new(
        Stage4Entry {
            before_lp_fixings,
            lowered,
            final_root_node,
            final_primals,
            root_basis,
            root_lb,
            root_rc_raw,
            zero_root_flags,
            suite_driver,
            warm_heur_basis,
            primary_lp_opt: Some(primary_lp),
            resume: Stage4ResumeState {
                root_heur_spent,
                completed_mask: 0,
                stage_used: 0,
                comp_used: 0,
                parallel_done: false,
            },
        },
    )))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain, exec, proof};
    use milp_exact::{number, value};
    use milp_heur as heur;
    use milp_model::kernel::{lp_cost, metrics};
    use milp_model::lp_bridge::{direct, verify};
    use milp_model::policy;

    use crate as search;
    use crate::branch::{reduced_costs, state};

    struct NoopObserver;

    impl search::SearchObserver for NoopObserver {
        fn on_event(&mut self, _event: &search::SearchEvent) {}
    }

    /// Weighted vertex cover of a 5-cycle plus a costly spare column: LP bound 5, optimum 6, and
    /// the spare column prices out at 40.
    fn context() -> Arc<state::LevelContext> {
        let mut mb = builder::Builder::new();
        let vars: Vec<_> = (0..5).map(|_| mb.add_binary().expect("var")).collect();
        let spare = mb.add_binary().expect("spare");
        for (i, &u) in vars.iter().enumerate() {
            let v = *vars.get((i + 1) % 5).expect("next");
            mb.add_linear_domain(
                vec![(u, 1), (v, 1), (spare, 1)],
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("row");
        }
        let mut terms: Vec<_> = vars.iter().map(|&v| (v, 2_i64)).collect();
        terms.push((spare, 45));
        mb.add_level(
            objective::Sense::Minimize,
            terms,
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("level");
        let bundle = state::ProblemBundle::unreduced(Arc::new(mb.build().expect("problem")))
            .expect("bundle");

        Arc::new(state::LevelContext::new(bundle, 0, None).expect("context"))
    }

    fn cover(picked: &[usize], objective: i64) -> search::IncumbentRecord {
        crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: (0..6_usize)
                    .map(|i| number::Rational::from(i64::from(picked.contains(&i))))
                    .collect(),
                objective: number::Rational::from(objective),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![number::Rational::from(objective)],
        )
    }

    struct Run {
        outcome: super::super::RootStageOutcome,
        fixings: Vec<reduced_costs::GlobalFixing>,
        spent: u64,
        pivots: u64,
    }

    /// Enters the cut stage at its checkpoint with proven reduced costs and `carried`.
    fn run(
        lp_bound: i128,
        carried: Option<search::IncumbentRecord>,
        edit: impl FnOnce(&mut policy::MipPolicy),
    ) -> Run {
        let ctx = context();
        let mut mip = policy::MipPolicy::default();
        mip.search.par_root.enabled = policy::Switch::Off;
        edit(&mut mip);
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lowered"));
        let raw = verify::RawReducedCostBundle {
            lp_bound: value::Value::from_i128(lp_bound),
            entries: vec![verify::RawReducedCost {
                column: milp_core::problem::column::Id::new(5),
                anchor_side: domain::Side::Lower,
                session_lower: 0,
                session_upper: 1,
                abs_rc: verify::ReducedCostMagnitude::from_rational(number::Rational::from(40_i64)),
            }],
        };
        let mut cut_pool = milp_cuts::pool::CutPool::with_capacity(64);
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip.execution.family_weights());
        let mut global_metrics = metrics::Metrics::new();
        let mut heur_scheduler = heur::scheduler::HeurScheduler::from_heur_policy(&mip.heur);
        let mut heur_delta = heur::scheduler::SchedulerDelta::new();
        let outcome = super::super::run_root_stage(
            super::super::RootStageRequest {
                ctx: &ctx,
                mip_policy: &mip,
                execution: &exec::Execution::Inline,
                carried_incumbent: carried,
                exact_held: &[],
                held_levels: proof::HeldLevels::AllEarlier,
                cancel: None,
                state: super::super::types::RootStageResume {
                    warm_basis: None,
                    resume: Some(Box::new(super::super::SuspendedRootStage {
                        point: super::super::types::RootResumePoint::RootCuts {
                            before_lp_fixings: Vec::new(),
                            lowered,
                            lp_primals: None,
                            steering_primals: None,
                            root_basis: None,
                            root_lb: None,
                            root_rc_raw: Some(raw),
                            root_heur_spent: 0,
                            cut_session: None,
                        },
                        incumbent: None,
                        completion: heur::verify::CompletionAccount::default(),
                        candidate_ray: None,
                    })),
                    prior_root_lp_sub_ticks: 0,
                    prior_lp_cost: lp_cost::LpCostRecord::default(),
                },
                schedule: super::super::types::RootStageSchedule {
                    cut_schedule: super::super::RootCutSchedule::RunInStage3Resumable,
                    pre_lp_cap: mip.search.budgets.root_stage_cap,
                },
            },
            super::super::RootStageTargets {
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut NoopObserver,
            },
        )
        .expect("root stage");

        Run {
            outcome,
            fixings: fixings.active_slice(ctx.objective.active_level, None),
            spent: global_clock.cumulative_sub_ticks(),
            pivots: global_metrics.simplex_pivots(),
        }
    }

    fn optimum(run: &Run) -> (number::Rational, number::Rational) {
        let super::super::RootStageOutcome::Optimal {
            incumbent,
            dual_bound,
            ..
        } = &run.outcome
        else {
            panic!("expected a closed root");
        };
        (incumbent.point.objective.clone(), dual_bound.clone())
    }

    #[test]
    fn a_root_bound_past_the_strict_cutoff_returns_the_incumbent_as_optimal() {
        let six = number::Rational::from(6_i64);
        let closed = run(5, Some(cover(&[0, 2, 3], 6)), |_| {});
        assert_eq!(optimum(&closed), (six.clone(), six));
    }

    #[test]
    fn a_settled_root_is_identical_under_twice_the_budget() {
        let full = run(5, Some(cover(&[5], 45)), |_| {});
        let limited = |limit: u64| {
            run(5, Some(cover(&[5], 45)), |mip| {
                mip.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(limit));
            })
        };
        let limit = full.spent.saturating_add(1);
        for other in [
            limited(limit),
            limited(limit),
            limited(limit.saturating_mul(2)),
        ] {
            assert_eq!(optimum(&other), optimum(&full));
            assert_eq!(other.fixings, full.fixings);
            assert_eq!((other.spent, other.pivots), (full.spent, full.pivots));
        }
    }
}
