//! Stage rule selection, readiness gating, and [`heur::PrimalHeuristic`] dispatch
//! helpers backing [`super::suite::HeurSuite`].

use milp_core::{clock, space};
use milp_model::kernel::{regime, structure, trail};
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;

use crate::{self as heur, adapter, dive, pool, scheduler, suite, verify};

/// Retained LP, warm-start, dual-bound, and completion context owned by
/// [`suite::HeurSuite`].
#[derive(Clone, Debug, Default)]
pub(super) struct HeurLpContext {
    pub(super) warm_basis: Option<basis::BasisState>,
    pub(super) lowered: Option<std::sync::Arc<direct::LoweredModel>>,
    pub(super) shared_model: Option<std::sync::Arc<milp_model::kernel::model::Model>>,
    pub(super) root_prop: Option<std::sync::Arc<heur::RootPropagationSnapshot>>,
    pub(super) root_point: Option<Vec<f64>>,
    pub(super) pre_lp_seed: Option<Vec<i64>>,
    pub(super) root_row_duals: Option<Vec<f64>>,
    pub(super) lp_cost_hint_sub_ticks: Option<u64>,
    pub(super) dual_bound: Option<f64>,
    pub(super) completion: verify::CompletionAccount,
}

pub(super) struct StageSelectionInput {
    pub(super) stage: heur::ExecutionStage,
    pub(super) has_incumbent: bool,
    pub(super) has_local_inc: bool,
    pub(super) regime: regime::SearchRegime,
    pub(super) has_lp: bool,
    pub(super) node_lp_sub: u64,
    pub(super) root_lp_sub: u64,
    pub(super) lns_prior: scheduler::LnsCostPrior,
    pub(super) nnz: usize,
}

pub(super) struct SuiteTreeCostModel<'a> {
    pub(super) std_cost: u64,
    pub(super) lns_prior: scheduler::LnsCostPrior,
    pub(super) scheduler: &'a scheduler::HeurScheduler,
    pub(super) submip: &'a policy::SubMipPolicy,
}

impl scheduler::TreeCostModel for SuiteTreeCostModel<'_> {
    fn min_useful_sub_ticks(&self, _rule: heur::RuleFamily) -> u64 {
        self.std_cost
    }

    fn lns_need_sub_ticks(&self, rule: heur::RuleFamily) -> u64 {
        scheduler::capped_lns_useful(
            self.scheduler
                .lns_useful_cost_sub_ticks(rule, self.lns_prior),
            self.submip,
        )
    }
}

pub(super) struct RuleDispatchSpec<'a> {
    pub(super) rule: heur::RuleFamily,
    pub(super) budget: policy::DetBudget,
    pub(super) heur_policy: &'a policy::HeurPolicy,
    pub(super) lp_policy: policy::LpBridgePolicy,
    pub(super) defer_completion: bool,
    pub(super) incumbent_state: regime::IncumbentState,
    pub(super) use_live_lp: bool,
}

pub(super) struct DispatchShared<'a> {
    pub(super) pool: &'a pool::CandidatePool,
    pub(super) shared_model: Option<&'a std::sync::Arc<milp_model::kernel::model::Model>>,
    pub(super) root_prop: Option<&'a std::sync::Arc<heur::RootPropagationSnapshot>>,
    pub(super) warm_basis: Option<&'a basis::BasisState>,
    pub(super) lowered: Option<&'a std::sync::Arc<direct::LoweredModel>>,
    pub(super) root_point: Option<&'a [f64]>,
    pub(super) pseudocosts: Option<&'a dyn milp_model::kernel::pseudocost::PseudocostView>,
    pub(super) local_boxes: Option<&'a [trail::ColBox]>,
    pub(super) pre_lp_seed: Option<&'a [i64]>,
    pub(super) live_lp: Option<&'a mut session::LpSession>,
    pub(super) root_row_duals: Option<&'a [f64]>,
    pub(super) lp_cost_hint_sub_ticks: Option<u64>,
}

pub(super) fn dispatch_heuristic<H: heur::PrimalHeuristic>(
    heuristic: &mut H,
    ctx: &mut heur::HeurContext<'_>,
    clock: &mut clock::DetClock,
) -> Result<heur::HeurExecResult, heur::HeurError> {
    heuristic.execute(ctx, clock)
}

pub(super) fn dispatch_rule_in_frame(
    spec: RuleDispatchSpec<'_>,
    req: &suite::SuiteStageRequest<'_>,
    st: &structure::Structure,
    shared: DispatchShared<'_>,
    clock: &mut clock::DetClock,
) -> Result<(heur::HeurExecResult, u64, u64), heur::HeurError> {
    let mark = adapter::context::HeurClockMark::start(clock);
    let mut frame = clock.push_frame(spec.budget.as_cap());
    let mut rule_adapter = adapter::RuleAdapter::new(spec.rule, spec.lp_policy);
    let input = heur::HeurRunInput::new(
        req.stage,
        req.model,
        req.relaxation,
        shared.pool.best().map(|b| b.candidate.values.as_slice()),
        spec.heur_policy,
        spec.budget,
    );
    let mut ctx = heur::HeurContext::with_shared(
        input,
        shared.pool,
        st,
        adapter::context::SharedLpArtifacts {
            lp: adapter::context::LpRelaxationRefs {
                shared_model: shared.shared_model,
                root_prop: shared.root_prop,
                warm_basis: shared.warm_basis,
                lowered: shared.lowered,
                root_point: shared.root_point,
                root_row_duals: (spec.use_live_lp && req.relaxation.is_some())
                    .then_some(shared.root_row_duals)
                    .flatten(),
                pseudocosts: shared.pseudocosts,
            },
            hints: adapter::context::LpDomainHints {
                local_boxes: shared.local_boxes,
                pre_lp_seed: shared.pre_lp_seed,
                lp_cost_hint_sub_ticks: shared.lp_cost_hint_sub_ticks,
            },
            live_lp: shared.live_lp,
            defer_completion: spec.defer_completion,
            active_slot: req.active_slot,
            incumbent_state: spec.incumbent_state,
        },
        adapter::context::RunControl {
            cancel: req.cancel,
            sub_presolver: req.sub_presolver,
            sub_solver: req.sub_solver,
        },
    );
    let res = dispatch_heuristic(&mut rule_adapter, &mut ctx, frame.clock_mut())?;
    let _ = frame.finish();
    let (spent, lp_sub) = mark.finish(clock);
    Ok((res, spent, lp_sub))
}

pub(super) fn select_rules_for_stage(
    scheduler: &scheduler::HeurScheduler,
    pool: &pool::CandidatePool,
    heur_policy: &policy::HeurPolicy,
    sel: StageSelectionInput,
) -> Vec<heur::RuleFamily> {
    let mut out = Vec::new();
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let std_cost = wu(u64::try_from(sel.nnz.max(1)).unwrap_or(1).max(1_024));

    match sel.stage {
        heur::ExecutionStage::PreLp => {
            out.extend_from_slice(&[
                heur::RuleFamily::Rounding,
                heur::RuleFamily::LockFixing,
                heur::RuleFamily::DepGraph,
                heur::RuleFamily::RapidClique,
                heur::RuleFamily::Shift,
                heur::RuleFamily::IntervalSweep,
                heur::RuleFamily::SetCover,
                heur::RuleFamily::FeasibilityJump,
            ]);
        }
        heur::ExecutionStage::Root => {
            if sel.has_lp {
                out.push(heur::RuleFamily::Rounding);
            }
            if sel.has_incumbent {
                out.extend_from_slice(&[
                    heur::RuleFamily::LockFixing,
                    heur::RuleFamily::Shift,
                    heur::RuleFamily::DepGraph,
                    heur::RuleFamily::RapidClique,
                    heur::RuleFamily::SetCover,
                    heur::RuleFamily::FeasibilityPump,
                ]);
                if let Some(arm) = scheduler.select_dive_arm(false, u8::MAX) {
                    out.push(heur::RuleFamily::Dive(arm));
                }
                out.extend_from_slice(&[heur::RuleFamily::CutoffJump, heur::RuleFamily::Rins]);
                if pool.entries().len() >= 2 {
                    out.push(heur::RuleFamily::Crossover);
                }
                out.extend_from_slice(&[heur::RuleFamily::Dins, heur::RuleFamily::LocalBranching]);
            } else {
                out.extend_from_slice(&[
                    heur::RuleFamily::LockFixing,
                    heur::RuleFamily::FeasibilityJump,
                    heur::RuleFamily::FeasibilityPump,
                ]);
                if let Some(arm) = scheduler.select_dive_arm(false, u8::MAX) {
                    out.push(heur::RuleFamily::Dive(arm));
                }
                if sel.has_lp {
                    out.push(heur::RuleFamily::Rens);
                }
                out.extend_from_slice(&[
                    heur::RuleFamily::Shift,
                    heur::RuleFamily::DepGraph,
                    heur::RuleFamily::RapidClique,
                    heur::RuleFamily::SetCover,
                ]);
            }
        }
        heur::ExecutionStage::Tree => {
            let cost_model = SuiteTreeCostModel {
                std_cost,
                lns_prior: sel.lns_prior,
                scheduler,
                submip: &heur_policy.submip,
            };
            let frac_freshness = if sel.has_lp && (!sel.has_incumbent || sel.has_local_inc) {
                scheduler::SnapshotFreshness::Fresh
            } else {
                scheduler::SnapshotFreshness::Stale
            };
            let std_pick = scheduler.select_best_tree_rule(&scheduler::TreeSelectionRequest {
                class_filter: Some(heur::LnsClass::Standard),
                node_lp_sub_ticks: sel.node_lp_sub,
                root_lp_sub_ticks: sel.root_lp_sub,
                frac_snapshot_freshness: frac_freshness,
                regime: &sel.regime,
                heur_policy,
                cost_model: &cost_model,
                incumbent_pool_len: pool.entries().len(),
            });
            if let Some(planned) = std_pick {
                out.push(planned.rule);
            }
            if !sel.has_incumbent || sel.has_local_inc {
                let lns_pick = scheduler.select_best_tree_rule(&scheduler::TreeSelectionRequest {
                    class_filter: Some(heur::LnsClass::Lns),
                    node_lp_sub_ticks: sel.node_lp_sub,
                    root_lp_sub_ticks: sel.root_lp_sub,
                    frac_snapshot_freshness: frac_freshness,
                    regime: &sel.regime,
                    heur_policy,
                    cost_model: &cost_model,
                    incumbent_pool_len: pool.entries().len(),
                });
                if let Some(planned) = lns_pick {
                    out.push(planned.rule);
                }
            }
        }
        heur::ExecutionStage::Polish => {
            if sel.has_incumbent {
                out.push(heur::RuleFamily::Polish);
            }
        }
    }

    out
}

pub(super) fn rule_inputs_ready(
    scheduler: &scheduler::HeurScheduler,
    pool: &pool::CandidatePool,
    heur_policy: &policy::HeurPolicy,
    rule: heur::RuleFamily,
    relaxation: Option<&space::Relaxed>,
) -> bool {
    if !scheduler.is_rule_enabled(rule) {
        return false;
    }
    let sub = &heur_policy.submip;
    match rule {
        heur::RuleFamily::FeasibilityPump => {
            heur_policy.dive_and_pump.feasibility_pump_enabled.is_on()
        }
        heur::RuleFamily::Rens => {
            sub.enabled.is_on() && sub.rens_enabled.is_on() && relaxation.is_some()
        }
        heur::RuleFamily::Rins => {
            sub.enabled.is_on()
                && sub.rins_enabled.is_on()
                && relaxation.is_some()
                && pool.best().is_some()
        }
        heur::RuleFamily::Crossover => {
            sub.enabled.is_on() && sub.crossover_enabled.is_on() && pool.entries().len() >= 2
        }
        heur::RuleFamily::Dins => {
            sub.enabled.is_on()
                && sub.dins_enabled.is_on()
                && relaxation.is_some()
                && pool.best().is_some()
        }
        heur::RuleFamily::LocalBranching | heur::RuleFamily::Proximity => {
            sub.enabled.is_on() && sub.local_branching_enabled.is_on() && pool.best().is_some()
        }
        heur::RuleFamily::Polish => sub.enabled.is_on() && pool.best().is_some(),
        _ => true,
    }
}

pub(super) fn root_point_hint<'a>(
    hints: dive::DiveHints<'a>,
    cached: Option<&'a [f64]>,
) -> Option<&'a [f64]> {
    hints.root_point.or(cached)
}
