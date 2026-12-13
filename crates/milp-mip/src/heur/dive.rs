//! Eight-arm LP-guided diving heuristic with [`ledger::DiveBandit`] scoring,
//! `SteeringOnly` relaxation solving, and backtrack propagation LP sync.
//!
//! Covers all eight canonical diving rules (`Fractional`, `Coefficient`,
//! `VectorLength`, `Linesearch`, `Guided`, `BasisRoom`, `Conflict`, `Pseudocost`),
//! keeping depth/pivot caps smooth with model dimension, fixing `BasisRoom`
//! headroom scoring, and feeding propagated implications into the incremental LP
//! relaxation along alternate backtrack branches.
//!
//! Follows Berthold (2006), *Primal Heuristics for Mixed Integer Programs*,
//! Diploma thesis, TU Berlin, and Hendel (2022), *Adaptive Large Neighborhood
//! Search for Mixed Integer Programming*, Mathematical Programming Computation.

use std::cmp::Ordering;
use std::sync::Arc;

use milp_core::{clock, domain, problem, space};
use milp_simplex::bound;

use crate::heur::{interval_sweep, ledger, row_eval, suite, verify};
use crate::kernel::{model, propagation, structure, trail};
use crate::lp_bridge::{basis, direct, session};
use crate::{branch, heur, policy};

/// Fewest LP re-solves a dive plans for; also the tree scheduler's smallest useful dive.
pub(crate) const MIN_USEFUL_LP_STEPS: usize = 4;

/// Steps a dive plans its fixing batches over: `dive_max_depth`, or `64` when unset.
#[must_use]
pub(crate) fn planning_depth(heur_policy: &policy::HeurPolicy) -> usize {
    heur_policy
        .dive_and_pump
        .dive_max_depth
        .map_or(64_usize, policy::PositiveCount::as_usize)
}

/// LP steps of the smallest useful dive: [`MIN_USEFUL_LP_STEPS`] bounded by [`planning_depth`].
#[must_use]
pub(crate) fn min_useful_lp_steps(heur_policy: &policy::HeurPolicy) -> u64 {
    u64::try_from(MIN_USEFUL_LP_STEPS.min(planning_depth(heur_policy).max(1))).unwrap_or(1)
}

/// Depth-stopping policy for diving rounds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DiveDepthMode {
    /// Enforce [`policy::DiveAndPumpPolicy::dive_max_depth`] when `Some`, otherwise clock-bounded.
    #[default]
    PolicyBounded,
    /// Allow diving rounds to progress until integrality or [`clock::DetClock`] expiry,
    /// using [`policy::DiveAndPumpPolicy::dive_max_depth`] (or `64`) only for target batch sizing.
    ClockBounded,
}

/// Tuning parameters controlling [`run_dive`] depth, backtracks, and tail repair.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiveConfig {
    /// Explicit depth-stopping policy (`PolicyBounded` by default, honoring `dive_max_depth`).
    #[deprecated(note = "governed by DiveAndPumpPolicy::dive_max_depth and DetClock")]
    pub depth_mode: DiveDepthMode,
    /// Optional explicit backtrack count cap (`None` scales continuously with [`clock::DetClock`] budget).
    #[deprecated(note = "governed by DetClock budget in run_dive")]
    pub max_backtracks: Option<usize>,
    /// Optional explicit cap on variables fixed per dive round (`0` scales linearly
    /// with unfixed fractional count).
    #[deprecated(note = "governed by fractional count and DetClock budget in run_dive")]
    pub fix_batch_cap: usize,
    /// Optional local rule frame budget used to reserve continuous LP completion headroom.
    pub(crate) frame_budget_sub_ticks: Option<u64>,
    /// Optional reference LP solve cost in sub-ticks for scaling dive LP budgets.
    pub(crate) lp_cost_hint_sub_ticks: Option<u64>,
}

impl DiveConfig {
    #[must_use]
    pub(crate) const fn with_frame_budget(mut self, sub_ticks: Option<u64>) -> Self {
        self.frame_budget_sub_ticks = sub_ticks;
        self
    }

    #[must_use]
    pub(crate) const fn with_lp_cost_hint(mut self, sub_ticks: Option<u64>) -> Self {
        self.lp_cost_hint_sub_ticks = sub_ticks;
        self
    }
}

impl Default for DiveConfig {
    #[allow(deprecated)]
    fn default() -> Self {
        Self {
            depth_mode: DiveDepthMode::PolicyBounded,
            max_backtracks: None,
            fix_batch_cap: 0,
            frame_budget_sub_ticks: None,
            lp_cost_hint_sub_ticks: None,
        }
    }
}

/// Optional root LP reference and pseudocost snapshot passed to [`run_dive_with_hints`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default)]
pub struct DiveHints<'a> {
    /// Optional root LP relaxation coordinates used to orient `DiveArm::Linesearch`.
    pub root_point: Option<&'a [f64]>,
    /// Optional shared branching pseudocost table snapshot seeding initial dive pseudocosts.
    pub pseudocosts: Option<&'a branch::PseudocostTable>,
}

impl<'a> DiveHints<'a> {
    /// Creates empty dive hints.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            root_point: None,
            pseudocosts: None,
        }
    }

    /// Attaches a root LP reference vector for `DiveArm::Linesearch`.
    #[must_use]
    pub const fn with_root_point(mut self, root_point: Option<&'a [f64]>) -> Self {
        self.root_point = root_point;
        self
    }

    /// Attaches a [`branch::PseudocostTable`] snapshot for initial dive pseudocosts.
    #[must_use]
    pub const fn with_pseudocosts(
        mut self,
        pseudocosts: Option<&'a branch::PseudocostTable>,
    ) -> Self {
        self.pseudocosts = pseudocosts;
        self
    }
}

/// Bundled request parameters for [`run_dive`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct DiveRequest<'a> {
    /// Target diving arm rule (`Fractional`, ..., `Pseudocost`).
    pub arm: ledger::DiveArm,
    /// Optional root/node LP relaxation vector in working column order.
    pub relaxation: Option<&'a space::Relaxed>,
    /// Optional best incumbent coordinate vector for `Linesearch` and `Guided` arms.
    pub incumbent_f64: Option<&'a [f64]>,
    /// Heuristic suite policy governing depth and LP bound exactness.
    pub heur_policy: &'a policy::HeurPolicy,
    /// LP bridge policy controlling simplex tolerances and budgets.
    pub lp_policy: &'a policy::LpBridgePolicy,
    /// Optional warm LP basis matching `km` to accelerate dive re-optimization.
    pub warm_basis: Option<&'a basis::BasisState>,
    /// Optional shared lowered LP model avoiding redundant simplex lowering.
    pub lowered: Option<&'a Arc<direct::LoweredModel>>,
    /// Backtrack and batch configuration.
    pub cfg: DiveConfig,
}

pub(crate) struct DiveSuiteOpts<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) hints: DiveHints<'a>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
}

/// Runs a single LP-guided dive under `req.arm`, bounded smoothly by
/// `req.heur_policy.dive_and_pump` and `clock`'s active frame budget.
pub fn run_dive(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: DiveRequest<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    run_dive_with_hints(km, st_opt, req, DiveHints::default(), cancel, clock)
}

/// Runs a single LP-guided dive under `req.arm` with optional `root_point` and
/// [`branch::PseudocostTable`] hints, bounded smoothly by `req.heur_policy` and
/// `clock`'s active frame budget.
pub fn run_dive_with_hints(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: DiveRequest<'_>,
    hints: DiveHints<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let opts = DiveSuiteOpts {
        shared_model: None,
        hints,
        local_boxes: None,
        defer_completion: false,
        active_slot: 0,
    };
    match run_dive_in_suite(km, st_opt, req, opts, cancel, clock)? {
        verify::RuleOutcome::Candidate(c) => Ok(Some(c)),
        verify::RuleOutcome::PendingSkeletons(_) | verify::RuleOutcome::None => Ok(None),
    }
}

/// Runs a single LP-guided dive reusing a caller-owned `Arc<model::Model>` without
/// cloning the working model for propagation.
pub fn run_dive_shared(
    km: &Arc<model::Model>,
    st_opt: Option<&structure::Structure>,
    req: DiveRequest<'_>,
    hints: DiveHints<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let opts = DiveSuiteOpts {
        shared_model: Some(km),
        hints,
        local_boxes: None,
        defer_completion: false,
        active_slot: 0,
    };
    match run_dive_in_suite(km, st_opt, req, opts, cancel, clock)? {
        verify::RuleOutcome::Candidate(c) => Ok(Some(c)),
        verify::RuleOutcome::PendingSkeletons(_) | verify::RuleOutcome::None => Ok(None),
    }
}

pub(crate) fn run_dive_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: DiveRequest<'_>,
    opts: DiveSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    run_dive_with_live_lp(km, st_opt, req, opts, None, cancel, clock)
}

pub(crate) fn run_dive_with_live_lp(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: DiveRequest<'_>,
    opts: DiveSuiteOpts<'_>,
    live_lp: Option<&mut session::LpSession>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::RuleOutcome::None);
    }

    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(verify::RuleOutcome::None);
            }
            &owned_st
        }
    };

    if km.num_cols() == 0 {
        return Ok(verify::RuleOutcome::None);
    }

    if let Some(live) = live_lp {
        let live_mark = live.mark();
        let live_hold = live.hold();
        let res = run_dive_with_session(
            km,
            st,
            req,
            opts,
            DiveLpHandle {
                session: live,
                ownership: DiveLpOwnership::Live,
            },
            cancel,
            clock,
        );
        let _ = live.undo(live_mark);
        let _ = live.resume(&live_hold);
        return res;
    }

    let mut owned = match req.lowered {
        Some(lowered) => session::LpSession::from_lowered(Arc::clone(lowered), *req.lp_policy),
        None => session::LpSession::from_kernel_model(km, *req.lp_policy)?,
    };
    run_dive_with_session(
        km,
        st,
        req,
        opts,
        DiveLpHandle {
            session: &mut owned,
            ownership: DiveLpOwnership::Owned,
        },
        cancel,
        clock,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiveLpOwnership {
    Live,
    Owned,
}

struct DiveLpHandle<'a> {
    session: &'a mut session::LpSession,
    ownership: DiveLpOwnership,
}

fn run_dive_with_session(
    km: &model::Model,
    st: &structure::Structure,
    req: DiveRequest<'_>,
    opts: DiveSuiteOpts<'_>,
    lp_handle: DiveLpHandle<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    let lp = lp_handle.session;
    let frame_start = clock.spent_sub_ticks();
    let arm = req.arm;
    let heur_policy = req.heur_policy;
    let lp_policy = req.lp_policy;
    let cfg = req.cfg;
    let relaxation = req.relaxation;
    let incumbent_f64 = req.incumbent_f64;
    let hints = opts.hints;

    let slot = ledger::RuleFamily::Dive(arm).slot();
    let ncols = km.num_cols();

    if opts.active_slot > 0 {
        lp.activate_objective(opts.active_slot)?;
    }
    if lp_handle.ownership == DiveLpOwnership::Owned
        && let Some(basis_state) = req.warm_basis
    {
        let _ = lp.load_basis_or_adapt(basis_state);
    }
    let dive_pivots = u32::try_from(ncols).unwrap_or(u32::MAX).max(512);
    let pivots_cap = lp_policy.max_node_pivots.get().min(dive_pivots);
    let frame_wu = cfg.frame_budget_sub_ticks.map_or_else(
        || clock::DetClock::sub_ticks_to_work_units(lp_policy.node_work_cap.sub_ticks()),
        clock::DetClock::sub_ticks_to_work_units,
    );
    let hint_wu = cfg
        .lp_cost_hint_sub_ticks
        .map_or(0, |h| {
            clock::DetClock::sub_ticks_to_work_units(h.saturating_mul(2))
        })
        .min((frame_wu / 2).max(32_768));
    let step_wu = (frame_wu / 4).max(32_768).max(hint_wu);
    let dive_work_cap =
        policy::DetBudget::from_sub_ticks(clock::DetClock::work_units_to_sub_ticks(step_wu))
            .min(lp_policy.node_work_cap);
    let lp_cutoff =
        incumbent_f64.and_then(|inc| cutoff_from_incumbent(km, opts.active_slot, inc, clock));
    let dive_bound_mode = match heur_policy.dive_and_pump.dive_lp_bound_mode {
        policy::BoundEvalMode::Asked => policy::BoundEvalMode::SteeringOnly,
        mode => mode,
    };
    let req_template = session::LpRequest::from_policy(lp_policy)
        .with_bound_mode(dive_bound_mode)
        .with_cutoff(lp_cutoff)
        .with_budget(
            policy::PositiveCount::new(pivots_cap, "dive_pivots")
                .unwrap_or(lp_policy.max_node_pivots),
            dive_work_cap,
        );

    let obj_coeffs = verify::objective_coeffs_f64_at(km, opts.active_slot);
    let obj_i64 = verify::objective_coeffs_i64_at(km, opts.active_slot);
    // Two dense objective vectors, each an `ncols` fill plus one scatter per level term.
    clock.record(
        clock::CounterFamily::Scan,
        verify::objective_coeffs_ops(km, opts.active_slot).saturating_mul(2),
    );
    if !verify::setup_fits_frame(
        clock,
        verify::propagation_setup_ops(km, opts.shared_model, opts.local_boxes),
    ) {
        return Ok(verify::RuleOutcome::None);
    }
    let km_arc = verify::shared_or_cloned_model(km, opts.shared_model, clock);
    let mut prop = propagation::Propagation::new(Arc::clone(&km_arc));
    clock.record(clock::CounterFamily::Scan, prop.setup_ops());
    let Some(mut cur_trail) = verify::trail_from_model_and_boxes(km, opts.local_boxes) else {
        return Ok(verify::RuleOutcome::None);
    };
    clock.record(
        clock::CounterFamily::Scan,
        verify::trail_setup_ops(km, opts.local_boxes),
    );
    let level_id = km
        .levels()
        .get(opts.active_slot)
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    if relaxation.is_none() || opts.local_boxes.is_some() {
        let init_prop_cap = verify::initial_propagation_cap_sub_ticks(clock, km);
        let mut pframe = clock.push_frame_sub_ticks(init_prop_cap.max(1));
        let init_out = prop.propagate(&mut cur_trail, st, level_id, None, pframe.clock_mut());
        let _ = pframe.finish();
        match init_out {
            propagation::PropagateOutcome::Consistent { .. } => {}
            propagation::PropagateOutcome::BudgetExpired { .. } => {
                if !verify::setup_fits_frame(
                    clock,
                    verify::propagation_setup_ops(km, Some(&km_arc), opts.local_boxes),
                ) {
                    return Ok(verify::RuleOutcome::None);
                }
                let Some(fresh) = verify::trail_from_model_and_boxes(km, opts.local_boxes) else {
                    return Ok(verify::RuleOutcome::None);
                };
                clock.record(
                    clock::CounterFamily::Scan,
                    verify::trail_setup_ops(km, opts.local_boxes),
                );
                cur_trail = fresh;
                prop = propagation::Propagation::new(Arc::clone(&km_arc));
                clock.record(clock::CounterFamily::Scan, prop.setup_ops());
            }
            propagation::PropagateOutcome::Conflict { .. } => {
                return Ok(verify::RuleOutcome::None);
            }
        }
    }

    let mut synced_lp_len = 0_usize;
    if !sync_dive_trail_into_lp(&cur_trail, &mut synced_lp_len, lp, clock)? {
        return Ok(verify::RuleOutcome::None);
    }

    let (mut cur_primal, mut cur_obj) = if let Some(rel) = relaxation {
        let primal: Vec<f64> = km
            .columns()
            .iter()
            .map(|spec| rel.value(spec.id).unwrap_or(0.0))
            .collect();
        let obj = obj_dot(&obj_coeffs, &primal);
        // One relaxation lookup per column plus one objective product per column.
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(ncols.saturating_mul(2)).unwrap_or(u64::MAX),
        );
        (primal, obj)
    } else {
        match lp.solve(
            req_template,
            cancel.map(clock::CancelToken::as_atomic),
            clock,
        )? {
            session::LpOutcome::Optimal {
                objective_approx,
                primal,
                ..
            } => {
                let obj = if objective_approx.is_finite() {
                    objective_approx
                } else {
                    clock.record(
                        clock::CounterFamily::Scan,
                        u64::try_from(obj_coeffs.len().div_ceil(8).max(1)).unwrap_or(1),
                    );
                    obj_dot(&obj_coeffs, &primal)
                };
                if lp_cutoff.is_some_and(|cut| obj > (cut as f64) + 1e-6) {
                    return Ok(verify::RuleOutcome::None);
                }
                (primal, obj)
            }
            _ => return Ok(verify::RuleOutcome::None),
        }
    };

    let initial_primal = cur_primal.clone();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(initial_primal.len()).unwrap_or(u64::MAX),
    );
    let (mut up_pseudocosts, mut down_pseudocosts) =
        seed_dive_pseudocosts(km, hints.pseudocosts, clock);
    let has_seeded_pseudocosts = hints.pseudocosts.is_some();
    let policy_depth = planning_depth(heur_policy);
    #[allow(deprecated)]
    let explicit_max_depth = match cfg.depth_mode {
        DiveDepthMode::PolicyBounded => heur_policy
            .dive_and_pump
            .dive_max_depth
            .map(policy::PositiveCount::as_usize),
        DiveDepthMode::ClockBounded => None,
    };
    #[allow(deprecated)]
    let explicit_batch_cap = if cfg.fix_batch_cap > 0 {
        cfg.fix_batch_cap.max(1)
    } else {
        ncols.max(1)
    };
    let mut batch_cap = explicit_batch_cap;
    #[allow(deprecated)]
    let mut backtracks_left = cfg.max_backtracks;
    let mixed_split = (!opts.defer_completion)
        .then(|| {
            suite::split_mixed_integer_frame_budget_with_hint(
                km,
                lp_policy,
                cfg.frame_budget_sub_ticks,
                cfg.lp_cost_hint_sub_ticks,
            )
        })
        .flatten();
    let search_rem = mixed_split.map(|(search_cap, _)| {
        search_cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start))
    });
    let search_budget_cap = search_rem.unwrap_or_else(|| {
        cfg.frame_budget_sub_ticks.map_or_else(
            || lp_policy.node_work_cap.sub_ticks(),
            |total| total.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start)),
        )
    });
    let lp_step_est = cfg
        .lp_cost_hint_sub_ticks
        .unwrap_or_else(|| {
            (dive_work_cap.sub_ticks() / 8).max(clock::DetClock::work_units_to_sub_ticks(4_096))
        })
        .max(1);
    let mut early_outcome: Option<verify::RuleOutcome> = None;
    let target = verify::CompletionTarget::new(
        heur::CandidateSource::Diving,
        slot,
        opts.defer_completion,
        opts.active_slot,
    );

    if search_rem != Some(0) {
        let search_start = clock.spent_sub_ticks();
        let backtrack_work_cap = if incumbent_f64.is_none() {
            search_budget_cap / 2
        } else {
            search_budget_cap / 4
        };
        let mut backtrack_work_used = 0_u64;
        let mut search_frame = clock.push_frame_sub_ticks(search_rem.unwrap_or(u64::MAX / 4));
        let s_clk = search_frame.clock_mut();
        let mut open_cols = open_integer_columns(km, &cur_trail, s_clk);

        for depth in 0_usize.. {
            if let Some(limit) = explicit_max_depth
                && depth >= limit
            {
                break;
            }
            if s_clk.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }

            let ray_ref = hints
                .root_point
                .or_else(|| (depth > 0).then_some(initial_primal.as_slice()));
            let score_ctx = BranchScoreInput {
                km,
                st,
                arm,
                cur_trail: &cur_trail,
                primal: &cur_primal,
                root_point: ray_ref,
                incumbent: incumbent_f64,
                obj_coeffs: &obj_coeffs,
                up_pc: &up_pseudocosts,
                down_pc: &down_pseudocosts,
                has_seeded_pseudocosts,
            };
            let mut choices = collect_branch_candidates(&score_ctx, &mut open_cols, s_clk);
            if choices.is_empty() {
                break;
            }

            let frac_count = choices.len();
            let rem_search_sub = search_budget_cap
                .saturating_sub(s_clk.spent_sub_ticks().saturating_sub(search_start));
            let rem_lp_steps =
                usize::try_from((rem_search_sub / lp_step_est).max(1)).unwrap_or(policy_depth);
            let min_steps = MIN_USEFUL_LP_STEPS.min(policy_depth.max(1));
            let target_steps = rem_lp_steps.clamp(min_steps, policy_depth.max(1));
            let sqrt_cap = ((frac_count as f64).sqrt().round().max(0.0) as usize)
                .saturating_mul(2)
                .max(1);
            let batch_div = if incumbent_f64.is_none() {
                target_steps.min(16)
            } else {
                target_steps.min(32)
            }
            .max(4);
            let depth_scaled = (frac_count / target_steps).max(1);
            let mut cur_batch = (frac_count / batch_div)
                .max(depth_scaled)
                .min(sqrt_cap)
                .clamp(1, batch_cap.min(frac_count).max(1));
            order_top_choices(&mut choices, cur_batch);

            let mut step_ok = false;
            loop {
                if s_clk.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
                    break;
                }

                let lp_mark = lp.mark();
                let t_mark = cur_trail.mark();
                let p_mark = prop.mark();
                let prev_synced = synced_lp_len;

                let mut push_ok = true;
                let mut batch_prev = Vec::with_capacity(cur_batch);
                for choice in choices.iter().take(cur_batch) {
                    let Some(spec) = km.columns().get(choice.col) else {
                        push_ok = false;
                        break;
                    };
                    let outcome = cur_trail.push_decision(trail::Literal {
                        column: spec.id,
                        side: choice.primary_side,
                        value: choice.primary_val,
                    });
                    if outcome == Ok(trail::TightenOutcome::Conflict) {
                        push_ok = false;
                        break;
                    }
                    let prev_x = cur_primal.get(choice.col).copied().unwrap_or(0.0);
                    batch_prev.push((choice.col, choice.primary_side, choice.primary_val, prev_x));
                }

                let s_clk_rem = search_budget_cap
                    .saturating_sub(s_clk.spent_sub_ticks().saturating_sub(search_start));
                if push_ok
                    && propagate_dive_step(
                        &mut prop,
                        &mut cur_trail,
                        st,
                        level_id,
                        s_clk_rem,
                        s_clk,
                    )
                    && sync_dive_trail_into_lp(&cur_trail, &mut synced_lp_len, lp, s_clk)?
                {
                    match lp.solve(
                        req_template,
                        cancel.map(clock::CancelToken::as_atomic),
                        s_clk,
                    )? {
                        session::LpOutcome::Optimal {
                            objective_approx,
                            primal,
                            ..
                        } => {
                            let next_obj = if objective_approx.is_finite() {
                                objective_approx
                            } else {
                                s_clk.record(
                                    clock::CounterFamily::Scan,
                                    u64::try_from(obj_coeffs.len().div_ceil(8).max(1)).unwrap_or(1),
                                );
                                obj_dot(&obj_coeffs, &primal)
                            };
                            if lp_cutoff.is_none_or(|cut| next_obj <= (cut as f64) + 1e-6) {
                                let delta_obj = (next_obj - cur_obj).max(0.0);
                                let per_var_gain = delta_obj / (batch_prev.len().max(1) as f64);
                                for &(col, side, branch_val, prev_x) in &batch_prev {
                                    update_dive_pseudocost(
                                        col,
                                        side,
                                        branch_val,
                                        prev_x,
                                        per_var_gain,
                                        &mut up_pseudocosts,
                                        &mut down_pseudocosts,
                                    );
                                }
                                cur_obj = next_obj;
                                cur_primal = primal;
                                if cur_batch == batch_cap && batch_cap < explicit_batch_cap {
                                    batch_cap = batch_cap.saturating_add(1).min(explicit_batch_cap);
                                }
                                step_ok = true;
                                break;
                            }
                        }
                        session::LpOutcome::Unsolved { .. } => {
                            let mut tail_ctx = TailCompleteInput {
                                km,
                                st,
                                level_id,
                                cur_trail: &cur_trail,
                                prop: &mut prop,
                                primal: &cur_primal,
                                obj_i64: &obj_i64,
                                lp_policy,
                                target,
                                sweep_cap: None,
                                cancel,
                            };
                            if let Some(found) = try_unsolved_step_tail(
                                &mut tail_ctx,
                                cfg.lp_cost_hint_sub_ticks,
                                lp_cutoff,
                                cur_obj,
                                s_clk,
                            )? {
                                early_outcome = Some(found);
                            }
                        }
                        session::LpOutcome::Infeasible { .. }
                        | session::LpOutcome::Cutoff { .. } => {}
                    }
                }

                cur_trail.rollback_to(t_mark);
                prop.rollback_to(p_mark);
                lp.undo(lp_mark)?;
                synced_lp_len = prev_synced.min(cur_trail.entries().len());
                if early_outcome.is_some() {
                    break;
                }

                if cur_batch > 1 {
                    cur_batch = (cur_batch / 2).max(1);
                    batch_cap = batch_cap.min(cur_batch);
                    continue;
                }

                // Single-variable primary branch failed: spend a backtrack on alternate value if budget allows.
                if backtracks_left == Some(0)
                    || backtrack_work_used >= backtrack_work_cap
                    || s_clk.is_frame_expired()
                {
                    break;
                }
                let Some(top) = choices.first().copied() else {
                    break;
                };
                if top.alt_side == top.primary_side && top.alt_val == top.primary_val {
                    break;
                }
                let Some(spec) = km.columns().get(top.col) else {
                    break;
                };
                if let Some(rem) = backtracks_left.as_mut() {
                    *rem = rem.saturating_sub(1);
                }

                let bt_start_sub = s_clk.spent_sub_ticks();
                let alt_lp_mark = lp.mark();
                let alt_t_mark = cur_trail.mark();
                let alt_p_mark = prop.mark();
                let alt_prev_synced = synced_lp_len;
                let prev_x = cur_primal.get(top.col).copied().unwrap_or(0.0);

                let alt_res = cur_trail.push_decision(trail::Literal {
                    column: spec.id,
                    side: top.alt_side,
                    value: top.alt_val,
                });
                let alt_push_ok = alt_res != Ok(trail::TightenOutcome::Conflict);

                let alt_clk_rem = search_budget_cap
                    .saturating_sub(s_clk.spent_sub_ticks().saturating_sub(search_start));
                if alt_push_ok
                    && propagate_dive_step(
                        &mut prop,
                        &mut cur_trail,
                        st,
                        level_id,
                        alt_clk_rem,
                        s_clk,
                    )
                    && sync_dive_trail_into_lp(&cur_trail, &mut synced_lp_len, lp, s_clk)?
                {
                    match lp.solve(
                        req_template,
                        cancel.map(clock::CancelToken::as_atomic),
                        s_clk,
                    )? {
                        session::LpOutcome::Optimal {
                            objective_approx,
                            primal,
                            ..
                        } => {
                            let next_obj = if objective_approx.is_finite() {
                                objective_approx
                            } else {
                                s_clk.record(
                                    clock::CounterFamily::Scan,
                                    u64::try_from(obj_coeffs.len().div_ceil(8).max(1)).unwrap_or(1),
                                );
                                obj_dot(&obj_coeffs, &primal)
                            };
                            if lp_cutoff.is_none_or(|cut| next_obj <= (cut as f64) + 1e-6) {
                                let delta_obj = (next_obj - cur_obj).max(0.0);
                                update_dive_pseudocost(
                                    top.col,
                                    top.alt_side,
                                    top.alt_val,
                                    prev_x,
                                    delta_obj,
                                    &mut up_pseudocosts,
                                    &mut down_pseudocosts,
                                );
                                cur_obj = next_obj;
                                cur_primal = primal;
                                step_ok = true;
                                break;
                            }
                        }
                        session::LpOutcome::Unsolved { .. } => {
                            let mut tail_ctx = TailCompleteInput {
                                km,
                                st,
                                level_id,
                                cur_trail: &cur_trail,
                                prop: &mut prop,
                                primal: &cur_primal,
                                obj_i64: &obj_i64,
                                lp_policy,
                                target,
                                sweep_cap: None,
                                cancel,
                            };
                            if let Some(found) = try_unsolved_step_tail(
                                &mut tail_ctx,
                                cfg.lp_cost_hint_sub_ticks,
                                lp_cutoff,
                                cur_obj,
                                s_clk,
                            )? {
                                early_outcome = Some(found);
                            }
                        }
                        session::LpOutcome::Infeasible { .. }
                        | session::LpOutcome::Cutoff { .. } => {}
                    }
                }

                cur_trail.rollback_to(alt_t_mark);
                prop.rollback_to(alt_p_mark);
                lp.undo(alt_lp_mark)?;
                synced_lp_len = alt_prev_synced.min(cur_trail.entries().len());
                backtrack_work_used = backtrack_work_used
                    .saturating_add(s_clk.spent_sub_ticks().saturating_sub(bt_start_sub));
                break;
            }

            if early_outcome.is_some() || !step_ok {
                break;
            }
        }

        let _ = search_frame.finish();
    }

    if let Some(found) = early_outcome {
        return Ok(found);
    }

    let mut outcome = verify::RuleOutcome::None;
    if (!clock.is_frame_expired() || opts.defer_completion)
        && !clock::CancelToken::any_cancelled(cancel)
        && lp_cutoff.is_none_or(|cut| cur_obj <= (cut as f64) + 1e-6)
    {
        let sweep_cap = mixed_split.and_then(|(_, reserve)| {
            cfg.frame_budget_sub_ticks.map(|total| {
                let rem = total.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start));
                if opts.defer_completion {
                    rem
                } else {
                    rem.saturating_sub(reserve)
                }
            })
        });
        let mut tail_ctx = TailCompleteInput {
            km,
            st,
            level_id,
            cur_trail: &cur_trail,
            prop: &mut prop,
            primal: &cur_primal,
            obj_i64: &obj_i64,
            lp_policy,
            target,
            sweep_cap,
            cancel,
        };
        outcome = tail_complete(&mut tail_ctx, clock)?;
    }

    Ok(outcome)
}

/// Replays trail entries past `synced_len` into the LP bounds, charging one Node op
/// per entry replayed (a bound lookup plus an optional tighten, like other trail replay).
fn sync_dive_trail_into_lp(
    trail_state: &trail::Trail,
    synced_len: &mut usize,
    lp: &mut session::LpSession,
    clock: &mut clock::DetClock,
) -> Result<bool, heur::HeurError> {
    let entries = trail_state.entries();
    let start = (*synced_len).min(entries.len());
    let mut replayed = 0_u64;
    let synced = replay_trail_entries(entries.get(start..).unwrap_or(&[]), lp, &mut replayed);
    if replayed > 0 {
        clock.record(clock::CounterFamily::Node, replayed);
    }
    if synced? {
        *synced_len = entries.len();
        return Ok(true);
    }

    Ok(false)
}

fn replay_trail_entries(
    entries: &[trail::TrailEntry],
    lp: &mut session::LpSession,
    replayed: &mut u64,
) -> Result<bool, heur::HeurError> {
    for entry in entries {
        *replayed = replayed.saturating_add(1);
        if let Some(cur) = lp.column_bounds(entry.column) {
            match entry.side {
                domain::Side::Lower => {
                    if entry.applied > cur.upper() {
                        return Ok(false);
                    }
                    if entry.applied <= cur.lower() {
                        continue;
                    }
                }
                domain::Side::Upper => {
                    if entry.applied < cur.lower() {
                        return Ok(false);
                    }
                    if entry.applied >= cur.upper() {
                        continue;
                    }
                }
            }
        }
        if lp.tighten_column(entry.column, entry.side, entry.applied)? == bound::Tightened::Empty {
            return Ok(false);
        }
    }

    Ok(true)
}

fn propagate_dive_step(
    prop: &mut propagation::Propagation,
    cur_trail: &mut trail::Trail,
    st: &structure::Structure,
    level_id: problem::objective::LevelId,
    s_clk_rem: u64,
    s_clk: &mut clock::DetClock,
) -> bool {
    let step_prop_cap = (s_clk_rem / 16).max(1);
    let mut pframe = s_clk.push_frame_sub_ticks(step_prop_cap);
    let prop_out = prop.propagate(cur_trail, st, level_id, None, pframe.clock_mut());
    let _ = pframe.finish();
    if s_clk.is_frame_expired() {
        return false;
    }

    match prop_out {
        propagation::PropagateOutcome::Consistent { .. } => true,
        propagation::PropagateOutcome::BudgetExpired { .. } => {
            prop.sync_from_trail(cur_trail);
            true
        }
        propagation::PropagateOutcome::Conflict { .. } => false,
    }
}

fn cutoff_from_incumbent(
    km: &model::Model,
    active_slot: usize,
    inc: &[f64],
    clock: &mut clock::DetClock,
) -> Option<i64> {
    if inc.len() != km.num_cols() {
        return None;
    }
    let level0 = km.levels().get(active_slot)?;
    let terms = km.level_terms(active_slot);
    if terms.is_empty() {
        return None;
    }
    let term_scan_ops = u64::try_from(terms.len().div_ceil(8).max(1)).unwrap_or(1);
    clock.record(clock::CounterFamily::Scan, term_scan_ops);
    let cols = km.columns();
    let all_int_obj = terms.iter().all(|t| {
        cols.get(t.column.slot())
            .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
    });
    let can_prune_ties = level0.position == problem::objective::Position::Last;
    if all_int_obj {
        let mut sum_i128 = Some(0_i128);
        for t in terms {
            let x = inc.get(t.column.slot()).copied().unwrap_or(f64::NAN);
            if !x.is_finite() {
                return None;
            }
            let rx = x.round();
            if (x - rx).abs() > 1e-6 || rx < ((i64::MIN / 2) as f64) || rx > ((i64::MAX / 2) as f64)
            {
                sum_i128 = None;
                break;
            }
            let xi = verify::round_f64_in_box(
                domain::Endpoint::Finite(i64::MIN / 2),
                domain::Endpoint::Finite(i64::MAX / 2),
                rx,
            );
            sum_i128 = sum_i128.and_then(|acc| {
                i128::from(t.coeff)
                    .checked_mul(i128::from(xi))
                    .and_then(|prod| acc.checked_add(prod))
            });
        }
        clock.record(clock::CounterFamily::Scan, term_scan_ops);
        if let Some(exact) = sum_i128 {
            let cut = if can_prune_ties {
                let step = level0
                    .grid
                    .filter(|&g| {
                        g > 0
                            && exact % g == 0
                            && terms.iter().all(|t| i128::from(t.coeff) % g == 0)
                    })
                    .unwrap_or(1);
                exact.checked_sub(step)?
            } else {
                exact
            };

            return i64::try_from(cut).ok();
        }
    }

    clock.record(clock::CounterFamily::Scan, term_scan_ops);
    let mut sum_f64 = 0.0_f64;
    for t in terms {
        let x = inc.get(t.column.slot()).copied().unwrap_or(f64::NAN);
        if !x.is_finite() {
            return None;
        }
        sum_f64 += (t.coeff as f64) * x;
    }
    if !sum_f64.is_finite() {
        return None;
    }
    let ceil_f = sum_f64.ceil();
    if ceil_f < ((i64::MIN / 4) as f64) || ceil_f > ((i64::MAX / 4) as f64) {
        return None;
    }
    let base = verify::round_f64_in_box(
        domain::Endpoint::Finite(i64::MIN / 4),
        domain::Endpoint::Finite(i64::MAX / 4),
        ceil_f,
    );
    let cut = if can_prune_ties && all_int_obj {
        base.checked_sub(1)?
    } else {
        base
    };

    Some(cut)
}

fn obj_dot(obj_coeffs: &[f64], primal: &[f64]) -> f64 {
    obj_coeffs
        .iter()
        .zip(primal.iter())
        .map(|(&c, &x)| if x.is_finite() { c * x } else { 0.0 })
        .sum()
}

fn seed_dive_pseudocosts(
    km: &model::Model,
    table: Option<&branch::PseudocostTable>,
    clock: &mut clock::DetClock,
) -> (Vec<f64>, Vec<f64>) {
    const PPM_SCALE: f64 = 1_000_000.0;
    let ncols = km.num_cols();
    let mut up_pc = vec![1.0_f64; ncols];
    let mut down_pc = vec![1.0_f64; ncols];
    // Two dense `ncols` prior fills.
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.saturating_mul(2).max(1)).unwrap_or(u64::MAX),
    );

    let Some(pc_table) = table else {
        return (up_pc, down_pc);
    };

    // Each column costs one ordered-table descent over at most `ncols` keys (a
    // comparison per level of the binary search depth) plus the two dense stores.
    let per_col_ops = 1_u64.saturating_add(u64::from(usize::BITS - ncols.leading_zeros()));
    let mut scan_ops = 0_u64;
    for (c, spec) in km.columns().iter().enumerate() {
        scan_ops = scan_ops.saturating_add(per_col_ops);
        if c.is_multiple_of(64) && c > 0 {
            clock.record(clock::CounterFamily::Scan, scan_ops);
            scan_ops = 0;
            if clock.is_frame_expired() {
                break;
            }
        }
        let Some(entry) = pc_table.entry(spec.id) else {
            continue;
        };
        let up_v = if entry.up_obs > 0 {
            (entry.up_ema_ppm as f64) / PPM_SCALE
        } else if entry.down_obs > 0 {
            (entry.down_ema_ppm as f64) / PPM_SCALE
        } else {
            1.0
        };
        let dn_v = if entry.down_obs > 0 {
            (entry.down_ema_ppm as f64) / PPM_SCALE
        } else if entry.up_obs > 0 {
            (entry.up_ema_ppm as f64) / PPM_SCALE
        } else {
            1.0
        };
        if let Some(slot) = up_pc.get_mut(c) {
            *slot = up_v;
        }
        if let Some(slot) = down_pc.get_mut(c) {
            *slot = dn_v;
        }
    }
    if scan_ops > 0 {
        clock.record(clock::CounterFamily::Scan, scan_ops);
    }

    (up_pc, down_pc)
}

fn update_dive_pseudocost(
    col: usize,
    side: domain::Side,
    branch_val: i64,
    prev_x: f64,
    obj_gain: f64,
    up_pseudocosts: &mut [f64],
    down_pseudocosts: &mut [f64],
) {
    let frac = ((branch_val as f64) - prev_x).abs().max(1e-3);
    let est_deg = obj_gain.max(0.0) / frac;
    match side {
        domain::Side::Lower => {
            if let Some(up) = up_pseudocosts.get_mut(col) {
                *up = (*up) * 0.5 + est_deg * 0.5;
            }
        }
        domain::Side::Upper => {
            if let Some(dn) = down_pseudocosts.get_mut(col) {
                *dn = (*dn) * 0.5 + est_deg * 0.5;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BranchChoice {
    score: f64,
    col: usize,
    primary_side: domain::Side,
    primary_val: i64,
    alt_side: domain::Side,
    alt_val: i64,
}

fn cmp_branch_choice(a: &BranchChoice, b: &BranchChoice) -> Ordering {
    a.score.total_cmp(&b.score).then_with(|| a.col.cmp(&b.col))
}

fn order_top_choices(choices: &mut [BranchChoice], count: usize) {
    let take_n = count.min(choices.len());
    if take_n <= 1 {
        if let Some((min_idx, _)) = choices
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| cmp_branch_choice(a, b))
            && min_idx != 0
        {
            choices.swap(0, min_idx);
        }
        return;
    }
    if take_n < choices.len() {
        choices.select_nth_unstable_by(take_n - 1, cmp_branch_choice);
    }
    if let Some(prefix) = choices.get_mut(..take_n) {
        prefix.sort_by(cmp_branch_choice);
    }
}

struct BranchScoreInput<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    arm: ledger::DiveArm,
    cur_trail: &'a trail::Trail,
    primal: &'a [f64],
    root_point: Option<&'a [f64]>,
    incumbent: Option<&'a [f64]>,
    obj_coeffs: &'a [f64],
    up_pc: &'a [f64],
    down_pc: &'a [f64],
    has_seeded_pseudocosts: bool,
}

/// Integer columns still open (`lower < upper`) in `cur_trail`, in column order, for one Scan op
/// per column. A dive only tightens its committed trail, so [`collect_branch_candidates`] compacts
/// this list instead of rescanning every column per step.
fn open_integer_columns(
    km: &model::Model,
    cur_trail: &trail::Trail,
    clock: &mut clock::DetClock,
) -> Vec<usize> {
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().max(1)).unwrap_or(u64::MAX),
    );
    km.columns()
        .iter()
        .enumerate()
        .filter(|(_, spec)| {
            spec.integrality == problem::column::Integrality::Integer
                && is_open_in(cur_trail, spec.id)
        })
        .map(|(c, _)| c)
        .collect()
}

fn is_open_in(cur_trail: &trail::Trail, col: problem::column::Id) -> bool {
    cur_trail.box_of(col).is_some_and(|cbox| {
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        lo < hi
    })
}

/// Scores the fractional columns of `open`, first dropping those the trail has since fixed, for
/// one Scan op per open column plus one per candidate.
fn collect_branch_candidates(
    inp: &BranchScoreInput<'_>,
    open: &mut Vec<usize>,
    clock: &mut clock::DetClock,
) -> Vec<BranchChoice> {
    let mut choices = Vec::new();
    let inspected = open.len();
    let columns = inp.km.columns();

    open.retain(|&c| {
        columns
            .get(c)
            .is_some_and(|spec| is_open_in(inp.cur_trail, spec.id))
    });
    for &c in open.iter() {
        let Some(spec) = columns.get(c) else {
            continue;
        };
        let x = inp.primal.get(c).copied().unwrap_or(0.0);
        let Some(cbox) = inp.cur_trail.box_of(spec.id) else {
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        let nearest = verify::round_f64_in_box(cbox.lower, cbox.upper, x);
        let frac = (x - (nearest as f64)).abs();
        if frac <= 1e-6 {
            continue;
        }

        let (fl, ce) = if cbox.lower.finite().is_some() && cbox.upper.finite().is_some() {
            branch::probe::split_bounds_around_lp(x, lo, hi)
        } else {
            let raw_fl = verify::round_f64_in_box(cbox.lower, cbox.upper, x.floor());
            let raw_ce = verify::round_f64_in_box(cbox.lower, cbox.upper, x.ceil());
            if raw_fl < raw_ce {
                (raw_fl, raw_ce)
            } else if cbox.lower.finite().is_none_or(|l| raw_ce > l) {
                (raw_ce.saturating_sub(1), raw_ce)
            } else {
                (raw_fl, raw_fl.saturating_add(1))
            }
        };
        let locks = inp.st.locks.get(spec.id);
        let obj_c = inp.obj_coeffs.get(c).copied().unwrap_or(0.0);
        let deg = inp.km.col_linear_entries(spec.id).len().max(1) as f64;
        let down_frac = (x - (fl as f64)).clamp(1e-6, 1.0);
        let up_frac = ((ce as f64) - x).clamp(1e-6, 1.0);
        let closer_up = x - (fl as f64) > 0.5;

        let (score, prefer_up) = match inp.arm {
            ledger::DiveArm::Fractional => (frac, closer_up),
            ledger::DiveArm::Coefficient => {
                let lock_w = f64::from(locks.down.min(locks.up)) + 1.0;
                let s = (obj_c.abs() + 1.0) * lock_w * frac;
                (
                    s,
                    locks.up < locks.down || (locks.up == locks.down && obj_c < 0.0),
                )
            }
            ledger::DiveArm::VectorLength => {
                let s = deg * (obj_c.abs() + 1.0) * frac;
                (s, locks.up < locks.down)
            }
            ledger::DiveArm::Linesearch => {
                if let Some(r_val) = inp.root_point.and_then(|rp| rp.get(c).copied()) {
                    let diff = x - r_val;
                    if diff > 1e-6 {
                        (up_frac / diff, true)
                    } else if diff < -1e-6 {
                        (down_frac / (-diff), false)
                    } else {
                        // Prefer variables actively moving along the root-to-LP ray first,
                        // falling back seamlessly to fractionality when no coordinate moved.
                        (1e9 + frac, closer_up)
                    }
                } else if let Some(inc_x) = inp.incumbent.and_then(|inc| inc.get(c).copied())
                    && (x - inc_x).abs() > 1e-6
                {
                    let ray = (x - inc_x).abs();
                    (frac / ray.max(0.05), inc_x >= x)
                } else {
                    (frac, closer_up)
                }
            }
            ledger::DiveArm::Guided => {
                if let Some(inc_x) = inp.incumbent.and_then(|inc| inc.get(c).copied()) {
                    ((x - inc_x).abs(), inc_x >= x)
                } else if inp.has_seeded_pseudocosts {
                    let du = inp.up_pc.get(c).copied().unwrap_or(1.0) * up_frac;
                    let dd = inp.down_pc.get(c).copied().unwrap_or(1.0) * down_frac;
                    (du.min(dd), du < dd)
                } else {
                    (frac, closer_up)
                }
            }
            ledger::DiveArm::BasisRoom => {
                let span = (hi - lo).max(1) as f64;
                let margin = (x - (lo as f64)).min((hi as f64) - x) / span;
                let lock_pen = f64::from(locks.down.min(locks.up)) + 1.0;
                let s = lock_pen * (1.0 - margin) * (1.0 + obj_c.abs() * 0.01);
                (
                    s,
                    locks.up < locks.down || (locks.up == locks.down && obj_c < 0.0),
                )
            }
            ledger::DiveArm::Conflict => {
                let conf_deg = inp.st.cliques.cliques_of(spec.id).len()
                    + inp.st.implications.edges_of(spec.id).len()
                    + inp.km.col_cardinality_slots(spec.id).len();
                let s = frac / ((conf_deg as f64) + 1.0);
                (s, x - (fl as f64) >= 0.5)
            }
            ledger::DiveArm::Pseudocost => {
                let du = inp.up_pc.get(c).copied().unwrap_or(1.0) * up_frac;
                let dd = inp.down_pc.get(c).copied().unwrap_or(1.0) * down_frac;
                (du.min(dd), du < dd)
            }
        };

        let (primary_side, primary_val, alt_side, alt_val) = if prefer_up {
            (domain::Side::Lower, ce, domain::Side::Upper, fl)
        } else {
            (domain::Side::Upper, fl, domain::Side::Lower, ce)
        };
        choices.push(BranchChoice {
            score,
            col: c,
            primary_side,
            primary_val,
            alt_side,
            alt_val,
        });
    }
    // One op per open column inspected (box and fractionality test) plus one per fractional
    // candidate scored and pushed.
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(inspected.saturating_add(choices.len()).max(1)).unwrap_or(u64::MAX),
    );

    choices
}

struct TailCompleteInput<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    level_id: problem::objective::LevelId,
    cur_trail: &'a trail::Trail,
    prop: &'a mut propagation::Propagation,
    primal: &'a [f64],
    obj_i64: &'a [i64],
    lp_policy: &'a policy::LpBridgePolicy,
    target: verify::CompletionTarget,
    sweep_cap: Option<u64>,
    cancel: Option<&'a clock::CancelToken>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TailStepOutcome {
    Consistent,
    Conflict,
    BudgetExpired,
}

struct TailDecision {
    t_mark: trail::TrailMark,
    p_mark: propagation::Checkpoint,
    col: usize,
    alt_val: i64,
    order_idx: usize,
}

struct TailPropCtx<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    level_id: problem::objective::LevelId,
    work_trail: &'a mut trail::Trail,
    prop: &'a mut propagation::Propagation,
}

fn try_fix_and_propagate_tail(
    ctx: &mut TailPropCtx<'_>,
    col_id: problem::column::Id,
    val: i64,
    frame: &mut clock::ClockFrame<'_>,
) -> TailStepOutcome {
    if ctx
        .work_trail
        .push_decision(trail::Literal::lower(col_id, val))
        == Ok(trail::TightenOutcome::Conflict)
        || ctx.work_trail.propagate(
            trail::Literal::upper(col_id, val),
            trail::TrailReason::Decision,
        ) == Ok(trail::TightenOutcome::Conflict)
    {
        return TailStepOutcome::Conflict;
    }

    match ctx.prop.propagate(
        ctx.work_trail,
        ctx.st,
        ctx.level_id,
        None,
        frame.clock_mut(),
    ) {
        propagation::PropagateOutcome::Consistent { .. } => TailStepOutcome::Consistent,
        propagation::PropagateOutcome::Conflict { .. } => TailStepOutcome::Conflict,
        propagation::PropagateOutcome::BudgetExpired { .. } => TailStepOutcome::BudgetExpired,
    }
}

fn backtrack_tail_decisions(
    ctx: &mut TailPropCtx<'_>,
    decisions: &mut Vec<TailDecision>,
    pframe: &mut clock::ClockFrame<'_>,
) -> Option<usize> {
    while !pframe.is_expired() {
        let prev = decisions.pop()?;
        ctx.work_trail.rollback_to(prev.t_mark);
        ctx.prop.rollback_to(prev.p_mark);
        let prev_spec = ctx.km.columns().get(prev.col)?;
        let rec_t_mark = ctx.work_trail.mark();
        let rec_p_mark = ctx.prop.mark();
        match try_fix_and_propagate_tail(ctx, prev_spec.id, prev.alt_val, pframe) {
            TailStepOutcome::Consistent => {
                return Some(prev.order_idx.saturating_add(1));
            }
            TailStepOutcome::BudgetExpired => {
                ctx.work_trail.rollback_to(rec_t_mark);
                ctx.prop.rollback_to(rec_p_mark);
                return None;
            }
            TailStepOutcome::Conflict => {
                ctx.work_trail.rollback_to(rec_t_mark);
                ctx.prop.rollback_to(rec_p_mark);
            }
        }
    }

    None
}

fn tail_propagated_round(
    ctx: &mut TailPropCtx<'_>,
    primal: &[f64],
    avail_sub_ticks: u64,
    cancel: Option<&clock::CancelToken>,
    frame: &mut clock::ClockFrame<'_>,
) {
    let ncols = ctx.km.num_cols();
    let mut order: Vec<(f64, usize)> = Vec::new();
    for (c, spec) in ctx.km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        let Some(cbox) = ctx.work_trail.box_of(spec.id) else {
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        if lo >= hi {
            continue;
        }
        let rx = primal.get(c).copied().unwrap_or(0.0);
        let rounded = verify::round_f64_in_box(cbox.lower, cbox.upper, rx);
        let frac = if rx.is_finite() {
            (rx - (rounded as f64)).abs()
        } else {
            0.5
        };
        order.push((frac, c));
    }
    // One op per column inspected plus one per candidate pushed.
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.saturating_add(order.len()).max(1)).unwrap_or(u64::MAX),
    );
    if order.is_empty() {
        return;
    }
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    // Comparison sort: `len * ceil(log2 len)` comparisons.
    let order_len = u64::try_from(order.len()).unwrap_or(u64::MAX);
    frame.record(
        clock::CounterFamily::Scan,
        order_len.saturating_mul(u64::from(usize::BITS - order.len().leading_zeros())),
    );

    let nnz = u64::try_from(ctx.km.total_nnz().max(1)).unwrap_or(1);
    let max_sub = clock::DetClock::work_units_to_sub_ticks(262_144);
    let nnz_sub = clock::DetClock::work_units_to_sub_ticks((nnz / 2).clamp(1_024, 262_144));
    let rem_cap = (avail_sub_ticks / 4).min(max_sub).max(1);
    let prop_cap = nnz_sub.min(rem_cap).max(1);
    let mut pframe = frame.push_frame_sub_ticks(prop_cap);

    let mut decisions: Vec<TailDecision> = Vec::new();
    let mut idx = 0_usize;

    while idx < order.len() {
        if pframe.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let Some(&(_, c)) = order.get(idx) else {
            break;
        };
        let Some(spec) = ctx.km.columns().get(c) else {
            idx = idx.saturating_add(1);
            continue;
        };
        let Some(cbox) = ctx.work_trail.box_of(spec.id) else {
            idx = idx.saturating_add(1);
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        if lo > hi {
            if let Some(next_idx) = backtrack_tail_decisions(ctx, &mut decisions, &mut pframe) {
                idx = next_idx;
                continue;
            }
            break;
        }
        if lo == hi {
            idx = idx.saturating_add(1);
            continue;
        }

        let rx = primal.get(c).copied().unwrap_or(0.0);
        let primary = verify::round_f64_in_box(cbox.lower, cbox.upper, rx).clamp(lo, hi);
        let alt_raw = if rx >= primary as f64 {
            primary.saturating_add(1)
        } else {
            primary.saturating_sub(1)
        }
        .clamp(lo, hi);
        let alt = if alt_raw == primary {
            if primary > lo {
                primary.saturating_sub(1)
            } else {
                primary.saturating_add(1)
            }
            .clamp(lo, hi)
        } else {
            alt_raw
        };

        let t_mark = ctx.work_trail.mark();
        let p_mark = ctx.prop.mark();
        match try_fix_and_propagate_tail(ctx, spec.id, primary, &mut pframe) {
            TailStepOutcome::Consistent => {
                if alt != primary {
                    decisions.push(TailDecision {
                        t_mark,
                        p_mark,
                        col: c,
                        alt_val: alt,
                        order_idx: idx,
                    });
                }
                idx = idx.saturating_add(1);
            }
            TailStepOutcome::BudgetExpired => {
                ctx.work_trail.rollback_to(t_mark);
                ctx.prop.rollback_to(p_mark);
                break;
            }
            TailStepOutcome::Conflict => {
                ctx.work_trail.rollback_to(t_mark);
                ctx.prop.rollback_to(p_mark);
                if pframe.is_expired() {
                    break;
                }
                if alt != primary {
                    let alt_t_mark = ctx.work_trail.mark();
                    let alt_p_mark = ctx.prop.mark();
                    match try_fix_and_propagate_tail(ctx, spec.id, alt, &mut pframe) {
                        TailStepOutcome::Consistent => {
                            idx = idx.saturating_add(1);
                            continue;
                        }
                        TailStepOutcome::BudgetExpired => {
                            ctx.work_trail.rollback_to(alt_t_mark);
                            ctx.prop.rollback_to(alt_p_mark);
                            break;
                        }
                        TailStepOutcome::Conflict => {
                            ctx.work_trail.rollback_to(alt_t_mark);
                            ctx.prop.rollback_to(alt_p_mark);
                        }
                    }
                }
                if let Some(next_idx) = backtrack_tail_decisions(ctx, &mut decisions, &mut pframe) {
                    idx = next_idx;
                    continue;
                }
                break;
            }
        }
    }

    let _ = pframe.finish();
}

fn round_values_from_trail(
    km: &model::Model,
    trail_state: &trail::Trail,
    primal: &[f64],
    clock: &mut clock::DetClock,
) -> Vec<i64> {
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(8).max(1)).unwrap_or(1),
    );
    km.columns()
        .iter()
        .enumerate()
        .map(|(c, spec)| {
            let cbox = trail_state.box_of(spec.id).unwrap_or(trail::ColBox {
                lower: spec.lower,
                upper: spec.upper,
                integrality: spec.integrality,
            });
            if let Some(fv) = cbox.fixed_value() {
                fv
            } else {
                let rx = primal.get(c).copied().unwrap_or(0.0);
                verify::round_f64_in_box(cbox.lower, cbox.upper, rx)
            }
        })
        .collect()
}

fn tail_complete(
    inp: &mut TailCompleteInput<'_>,
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    let vals = if inp.sweep_cap != Some(0) {
        let mut frame = clock.push_frame_sub_ticks(inp.sweep_cap.unwrap_or(u64::MAX / 4));
        let mut work_trail = inp.cur_trail.clone();
        let mut prop_ctx = TailPropCtx {
            km: inp.km,
            st: inp.st,
            level_id: inp.level_id,
            work_trail: &mut work_trail,
            prop: inp.prop,
        };
        let avail_sub_ticks = inp
            .sweep_cap
            .unwrap_or_else(|| inp.lp_policy.node_work_cap.sub_ticks());
        tail_propagated_round(
            &mut prop_ctx,
            inp.primal,
            avail_sub_ticks,
            inp.cancel,
            &mut frame,
        );
        let mut rounded =
            round_values_from_trail(inp.km, &work_trail, inp.primal, frame.clock_mut());
        if !frame.is_expired()
            && let Some(mut inc) = row_eval::IncrementalRows::from_model_widened_continuous(
                inp.km, &rounded, &mut frame,
            )
            && !inc.is_all_satisfied()
        {
            let _ = interval_sweep::sweep_in_place(
                inp.km,
                inp.cur_trail.boxes(),
                &mut rounded,
                &mut inc,
                inp.obj_i64,
                2,
                &mut frame,
            );
        }
        let expired = frame.is_expired();
        let _ = frame.finish();
        if expired && inp.sweep_cap.is_none() && !inp.target.defer_completion {
            return Ok(verify::RuleOutcome::None);
        }
        rounded
    } else {
        round_values_from_trail(inp.km, inp.cur_trail, inp.primal, clock)
    };

    if clock.is_frame_expired() && !inp.target.defer_completion {
        return Ok(verify::RuleOutcome::None);
    }

    verify::complete_or_defer_i64(inp.km, &vals, inp.lp_policy, inp.target, inp.cancel, clock)
}

fn try_tail_on_unsolved(
    inp: &mut TailCompleteInput<'_>,
    clock: &mut clock::DetClock,
) -> Result<Option<verify::RuleOutcome>, heur::HeurError> {
    match tail_complete(inp, clock)? {
        verify::RuleOutcome::Candidate(cand) => Ok(Some(verify::RuleOutcome::Candidate(cand))),
        verify::RuleOutcome::PendingSkeletons(list) if !list.is_empty() => {
            Ok(Some(verify::RuleOutcome::PendingSkeletons(list)))
        }
        verify::RuleOutcome::PendingSkeletons(_) | verify::RuleOutcome::None => Ok(None),
    }
}

fn try_unsolved_step_tail(
    inp: &mut TailCompleteInput<'_>,
    lp_cost_hint_sub_ticks: Option<u64>,
    lp_cutoff: Option<i64>,
    cur_obj: f64,
    clock: &mut clock::DetClock,
) -> Result<Option<verify::RuleOutcome>, heur::HeurError> {
    if clock.is_frame_expired()
        || clock::CancelToken::any_cancelled(inp.cancel)
        || lp_cutoff.is_some_and(|cut| cur_obj > (cut as f64) + 1e-6)
    {
        return Ok(None);
    }

    let min_cap = clock::DetClock::work_units_to_sub_ticks(8_192);
    let max_cap = clock::DetClock::work_units_to_sub_ticks(262_144);
    let nnz_u64 = u64::try_from(inp.km.total_nnz().max(1)).unwrap_or(1);
    let nnz_cap = clock::DetClock::work_units_to_sub_ticks(nnz_u64.saturating_mul(8));
    let hint_cap = lp_cost_hint_sub_ticks.map_or(0, |h| h.saturating_mul(4));
    let tail_cap = nnz_cap.max(hint_cap).clamp(min_cap, max_cap);
    inp.sweep_cap = Some(tail_cap);

    try_tail_on_unsolved(inp, clock)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};
    use milp_exact::number;

    use crate::heur::ledger;
    use crate::kernel::{model, structure, trail};
    use crate::{branch, policy};

    #[test]
    fn all_eight_dive_arms_execute_cleanly_on_mixed_knapsack() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let cont = b.add_continuous(0_i64, 5_i64).expect("cont");

        b.add_linear(
            [(x0, 2_i64), (x1, 3_i64), (x2, 4_i64), (cont, 1_i64)],
            problem::scalar::LinearRange::ge(5_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("pack");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 3_i64), (x1, 4_i64), (x2, 5_i64), (cont, 10_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();

        let mut solved_any = false;
        for arm in ledger::DiveArm::ALL {
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(500_000));
            let res = super::run_dive(
                &km,
                None,
                super::DiveRequest {
                    arm,
                    relaxation: None,
                    incumbent_f64: None,
                    heur_policy: &heur_pol,
                    lp_policy: &lp_pol,
                    warm_basis: None,
                    lowered: None,
                    cfg: super::DiveConfig::default(),
                },
                None,
                frame.clock_mut(),
            )
            .expect("ok");
            let _ = frame.finish();
            if res.is_some() {
                solved_any = true;
            }
        }
        assert!(solved_any);
    }

    #[test]
    fn dive_hints_seed_pseudocosts_and_orient_linesearch_ray() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 5_i64), (x2, 9_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let cur_trail = trail::Trail::from_model(&km);

        let mut pc_table = branch::PseudocostTable::new(1);
        let scoring = policy::BranchScoringPolicy::default();
        pc_table.record_observation(x0, branch::BranchDirection::Up, 2_000_000, 100, scoring);
        pc_table.record_observation(x0, branch::BranchDirection::Down, 500_000, 100, scoring);
        pc_table.record_observation(x1, branch::BranchDirection::Up, 4_000_000, 100, scoring);

        let (up_pc, down_pc) = super::seed_dive_pseudocosts(&km, Some(&pc_table), &mut clk);
        assert!((up_pc.first().copied().unwrap_or(0.0) - 2.0).abs() <= 1e-9);
        assert!((down_pc.first().copied().unwrap_or(0.0) - 0.5).abs() <= 1e-9);
        assert!((up_pc.get(1).copied().unwrap_or(0.0) - 4.0).abs() <= 1e-9);
        // Unobserved x2 keeps unit prior.
        assert!((up_pc.get(2).copied().unwrap_or(0.0) - 1.0).abs() <= 1e-9);

        // Without incumbent or root_point, Linesearch falls back to fractionality (not constant 1.0).
        let primal = [0.4, 0.1, 0.3];
        let obj_coeffs = [1.0, 5.0, 9.0];
        let mut open = super::open_integer_columns(&km, &cur_trail, &mut clk);
        let mut no_ray_choices = super::collect_branch_candidates(
            &super::BranchScoreInput {
                km: &km,
                st: &st,
                arm: ledger::DiveArm::Linesearch,
                cur_trail: &cur_trail,
                primal: &primal,
                root_point: None,
                incumbent: None,
                obj_coeffs: &obj_coeffs,
                up_pc: &up_pc,
                down_pc: &down_pc,
                has_seeded_pseudocosts: true,
            },
            &mut open,
            &mut clk,
        );
        super::order_top_choices(&mut no_ray_choices, 1);
        assert_eq!(no_ray_choices.first().map(|c| c.col), Some(1));

        // With root_point moving x0 up (0.1 -> 0.8), x0 has smaller ray step than x2 (0.25 -> 0.3).
        let root_p = [0.1, 0.1, 0.25];
        let primal_ray = [0.8, 0.1, 0.3];
        let mut ray_choices = super::collect_branch_candidates(
            &super::BranchScoreInput {
                km: &km,
                st: &st,
                arm: ledger::DiveArm::Linesearch,
                cur_trail: &cur_trail,
                primal: &primal_ray,
                root_point: Some(&root_p),
                incumbent: None,
                obj_coeffs: &obj_coeffs,
                up_pc: &up_pc,
                down_pc: &down_pc,
                has_seeded_pseudocosts: true,
            },
            &mut open,
            &mut clk,
        );
        super::order_top_choices(&mut ray_choices, 1);
        assert_eq!(
            ray_choices
                .first()
                .map(|c| (c.col, c.primary_side, c.primary_val)),
            Some((0, domain::Side::Lower, 1))
        );

        // Verify run_dive_with_hints solves cleanly with both hints attached.
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(500_000));
        let res = super::run_dive_with_hints(
            &km,
            Some(&st),
            super::DiveRequest {
                arm: ledger::DiveArm::Linesearch,
                relaxation: None,
                incumbent_f64: None,
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::DiveConfig::default(),
            },
            super::DiveHints::new()
                .with_root_point(Some(&root_p))
                .with_pseudocosts(Some(&pc_table)),
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }

    #[test]
    fn dive_batch_scaling_solves_large_fractional_model_within_depth_cap() {
        let n = 160_usize;
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
        for pair in vars.chunks_exact(2) {
            if let (Some(&x0), Some(&x1)) = (pair.first(), pair.get(1)) {
                b.add_linear(
                    [(x0, 1_i64), (x1, 1_i64)],
                    problem::scalar::LinearRange::ge(1_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                )
                .expect("pair");
            }
        }
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from((i % 3) + 1).unwrap_or(1)))
            .collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut heur_pol = policy::HeurPolicy::default();
        heur_pol.dive_and_pump.dive_max_depth = Some(policy::PositiveCount::const_new(16));
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000_000));
        let rel = milp_core::space::Relaxed::new(vec![0.5; n]);
        let res = super::run_dive(
            &km,
            None,
            super::DiveRequest {
                arm: ledger::DiveArm::Fractional,
                relaxation: Some(&rel),
                incumbent_f64: None,
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                #[allow(deprecated)]
                cfg: super::DiveConfig {
                    depth_mode: super::DiveDepthMode::PolicyBounded,
                    ..super::DiveConfig::default()
                },
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }

    #[test]
    fn dive_reserves_completion_budget_on_mixed_integer_model() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(x0, 2_i64), (x1, 1_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let budget = clock::DetClock::work_units_to_sub_ticks(32_768);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
        let rel = milp_core::space::Relaxed::new(vec![0.5, 0.5, 1.5]);
        let res = super::run_dive(
            &km,
            None,
            super::DiveRequest {
                arm: ledger::DiveArm::Fractional,
                relaxation: Some(&rel),
                incumbent_f64: None,
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::DiveConfig::default().with_frame_budget(Some(budget)),
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(
            res.is_some(),
            "dive with frame budget reserve must complete continuous columns"
        );
    }

    #[test]
    fn dive_general_integer_tightens_one_bound_and_reaches_outside_floor_ceil() {
        // x in [0, 10] integer, y in [0, 10] continuous.
        // Constraints: x + y >= 6, y <= 4, x <= 2 -> only feasible integer is x = 2, y = 4?
        // Better: make LP relaxation sit at x = 5.4 while x must be <= 2:
        // x + 2*y >= 10, x - 3*y <= -6 -> at LP: x = 18/5 = 3.6, y = 3.2; if obj min -x + 10*y:
        // Let's construct directly with relaxation seed [5.4, 1.0] where x in [0, 10],
        // 2*x + z <= 10 (z >= 0) -> x <= 5; and 3*x + z >= 12 -> wait: x=2, z=6 => 2*2+6=10, 3*2+6=12.
        // Force x <= 2 via: x <= 2 + 10*b, b in {0,1}, and b == 0 forced by b <= 0? Too trivial.
        // Force via LP relaxation seed x = 5.4 with row x + 2*z >= 10 and x - z <= 0 and z <= 2:
        // x <= z <= 2, x + 2z >= 10 infeasible. Use x + 2*z >= 6, x <= z, z <= 2 -> x=2, z=2.
        // With LP seed [5.4, 2.0] and relaxation: Some(&rel), Dive's first step from cur_primal=[5.4, 2.0]
        // rounds down: Upper = 5 (NOT Lower = 5, Upper = 5!), solves LP -> x = 2.0, z = 2.0!
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0, 10).expect("x");
        let z = b.add_continuous(0, 2).expect("z");
        b.add_linear(
            [(x, 1_i64), (z, 2_i64)],
            problem::scalar::LinearRange::ge(6_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("ge");
        b.add_linear(
            [(x, 1_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("le");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x, -1_i64), (z, 10_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(500_000));
        let rel = milp_core::space::Relaxed::new(vec![5.4, 2.0]);
        let res = super::run_dive(
            &km,
            None,
            super::DiveRequest {
                arm: ledger::DiveArm::Fractional,
                relaxation: Some(&rel),
                incumbent_f64: None,
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::DiveConfig::default(),
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok")
        .expect("must find x=2 outside [5, 6]");
        let _ = frame.finish();
        assert_eq!(res.values.first(), Some(&number::Rational::from(2_i64)));
    }

    #[test]
    fn dive_cutoff_from_incumbent_prunes_non_improving_dive() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 3_i64), (x1, 5_i64)],
            10_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");

        // Optimal linear part is 3 (at [1, 0], total obj = 13 with offset 10).
        // Cutoff is in simplex linear units (without offset): 3 - 1 = 2.
        let inc = [1.0, 0.0];
        let mut cutoff_clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        assert_eq!(
            super::cutoff_from_incumbent(&km, 0, &inc, &mut cutoff_clk),
            Some(2)
        );

        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(500_000));
        // With incumbent [1.0, 0.0], root LP >= 3 > cutoff 2, so LP solve cuts off immediately.
        let res = super::run_dive(
            &km,
            None,
            super::DiveRequest {
                arm: ledger::DiveArm::Fractional,
                relaxation: None,
                incumbent_f64: Some(&inc),
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::DiveConfig::default(),
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_none());
    }

    #[test]
    fn dive_cutoff_preserves_lex_ties_and_handles_continuous_objectives() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let cont = b.add_continuous(0_i64, 10_i64).expect("cont");
        b.add_linear(
            [(x0, 1_i64), (cont, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 4_i64), (cont, 2_i64)],
            5_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj1");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");

        // Level 0 has Position::First and a continuous variable: ties are preserved, and
        // `Model::from_problem` normalizes (4, 2) by GCD 2 to (2, 1), so at [0.0, 2.25]
        // the simplex objective is 2*0 + 1*2.25 = 2.25 and rounds up to ceil(2.25) = 3.
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        assert_eq!(
            super::cutoff_from_incumbent(&km, 0, &[0.0, 2.25], &mut clk),
            Some(3)
        );
        assert_eq!(super::cutoff_from_incumbent(&km, 0, &[0.0], &mut clk), None);
    }

    #[test]
    fn collect_branch_candidates_charges_scan_per_column_and_candidate_instead_of_polish() {
        let n = 64_usize;
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
        b.add_linear(
            vars.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::ge(8_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let cur_trail = trail::Trail::from_model(&km);
        let primal = vec![0.5; n];
        let obj_coeffs = vec![1.0; n];
        let up_pc = vec![1.0; n];
        let down_pc = vec![1.0; n];

        let mut open = super::open_integer_columns(&km, &cur_trail, &mut clk);
        let before_polish = clk.family_count(clock::CounterFamily::Polish);
        let before_scan = clk.family_count(clock::CounterFamily::Scan);
        let choices = super::collect_branch_candidates(
            &super::BranchScoreInput {
                km: &km,
                st: &st,
                arm: ledger::DiveArm::Fractional,
                cur_trail: &cur_trail,
                primal: &primal,
                root_point: None,
                incumbent: Some(&primal),
                obj_coeffs: &obj_coeffs,
                up_pc: &up_pc,
                down_pc: &down_pc,
                has_seeded_pseudocosts: false,
            },
            &mut open,
            &mut clk,
        );
        assert_eq!(choices.len(), n);
        assert_eq!(
            clk.family_count(clock::CounterFamily::Polish),
            before_polish
        );
        assert_eq!(
            clk.family_count(clock::CounterFamily::Scan) - before_scan,
            u64::try_from(n.saturating_add(choices.len())).unwrap_or(u64::MAX)
        );
    }

    #[test]
    fn collect_branch_candidates_charges_only_columns_still_open_across_scaling_ladder() {
        for n in [16_usize, 64, 256] {
            let mut b = problem::builder::Builder::new();
            let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
            b.add_linear(
                vars.iter().map(|&c| (c, 1_i64)),
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("cov");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut clk);
            let mut cur_trail = trail::Trail::from_model(&km);
            let primal = vec![0.5; n];
            let ones = vec![1.0; n];
            let mut open = super::open_integer_columns(&km, &cur_trail, &mut clk);
            assert_eq!(open.len(), n);

            // Fix the first three quarters, as a dive committing decisions would.
            let fixed = n / 4 * 3;
            for spec in km.columns().iter().take(fixed) {
                let outcome = cur_trail.push_decision(trail::Literal {
                    column: spec.id,
                    side: domain::Side::Upper,
                    value: 0,
                });
                assert_eq!(outcome, Ok(trail::TightenOutcome::Tightened));
            }
            let inp = super::BranchScoreInput {
                km: &km,
                st: &st,
                arm: ledger::DiveArm::Fractional,
                cur_trail: &cur_trail,
                primal: &primal,
                root_point: None,
                incumbent: None,
                obj_coeffs: &ones,
                up_pc: &ones,
                down_pc: &ones,
                has_seeded_pseudocosts: false,
            };
            let scan = |c: &clock::DetClock| c.family_count(clock::CounterFamily::Scan);

            // The first step after the fixes still inspects the stale list once and compacts it.
            let before = scan(&clk);
            let first = super::collect_branch_candidates(&inp, &mut open, &mut clk);
            assert_eq!(first.len(), n - fixed);
            assert_eq!(open.len(), n - fixed);
            let n_u64 = u64::try_from(n).unwrap_or(u64::MAX);
            let open_u64 = u64::try_from(n - fixed).unwrap_or(u64::MAX);
            assert_eq!(scan(&clk) - before, n_u64 + open_u64);

            // Later steps pay for the open columns only, never the full column count.
            let before = scan(&clk);
            let second = super::collect_branch_candidates(&inp, &mut open, &mut clk);
            assert_eq!(second.len(), n - fixed);
            assert_eq!(scan(&clk) - before, 2 * open_u64);
        }
    }

    #[test]
    fn dive_batches_fractional_fixes_above_32_even_when_incumbent_present() {
        let n = 48_usize;
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
        for pair in vars.chunks_exact(2) {
            if let (Some(&x0), Some(&x1)) = (pair.first(), pair.get(1)) {
                b.add_linear(
                    [(x0, 1_i64), (x1, 1_i64)],
                    problem::scalar::LinearRange::ge(1_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                )
                .expect("pair");
            }
        }
        let obj: Vec<_> = vars.iter().map(|&c| (c, 1_i64)).collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut heur_pol = policy::HeurPolicy::default();
        heur_pol.dive_and_pump.dive_max_depth = Some(policy::PositiveCount::const_new(12));
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000_000));
        let rel = milp_core::space::Relaxed::new(vec![0.5; n]);
        let inc = vec![1.0; n];
        let res = super::run_dive(
            &km,
            None,
            super::DiveRequest {
                arm: ledger::DiveArm::Fractional,
                relaxation: Some(&rel),
                incumbent_f64: Some(&inc),
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                #[allow(deprecated)]
                cfg: super::DiveConfig {
                    depth_mode: super::DiveDepthMode::PolicyBounded,
                    ..super::DiveConfig::default()
                },
            },
            None,
            frame.clock_mut(),
        )
        .expect("dive ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }

    #[test]
    fn tail_complete_propagated_rounding_backtracks_on_empty_domain() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        // x0 = 1 forces x1 <= 0 and x1 >= 1 (empty domain), so rounding x0=0.8 -> 1
        // must backtrack to x0=0 via tail_propagated_round.
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("pack");
        b.add_linear(
            [(x1, 1_i64), (x0, -1_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("impl");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("cov");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64), (x2, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let cur_trail = trail::Trail::from_model(&km);
        let mut prop =
            crate::kernel::propagation::Propagation::new(std::sync::Arc::new(km.clone()));
        let lp_pol = policy::LpBridgePolicy::default();
        let primal = [0.8_f64, 0.3_f64, 0.6_f64];
        let obj_i64 = [1_i64, 1_i64, 2_i64];
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
        let mut inp = super::TailCompleteInput {
            km: &km,
            st: &st,
            level_id: problem::objective::LevelId::new(0),
            cur_trail: &cur_trail,
            prop: &mut prop,
            primal: &primal,
            obj_i64: &obj_i64,
            lp_policy: &lp_pol,
            target: crate::heur::verify::CompletionTarget::new(
                crate::heur::CandidateSource::Diving,
                ledger::RuleFamily::Dive(ledger::DiveArm::Fractional).slot(),
                false,
                0,
            ),
            sweep_cap: None,
            cancel: None,
        };
        let out = super::tail_complete(&mut inp, frame.clock_mut()).expect("tail_complete ok");
        let _ = frame.finish();
        assert!(matches!(
            out,
            crate::heur::verify::RuleOutcome::Candidate(_)
        ));
    }

    #[test]
    fn dive_deferred_completion_emits_skeleton_with_tail_headroom_and_active_slot() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(x0, 2_i64), (x1, 1_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64), (x1, 3_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl1");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let budget = clock::DetClock::work_units_to_sub_ticks(8_192);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
        let rel = milp_core::space::Relaxed::new(vec![0.4, 0.7, 1.5]);
        let out = super::run_dive_in_suite(
            &km,
            None,
            super::DiveRequest {
                arm: ledger::DiveArm::Fractional,
                relaxation: Some(&rel),
                incumbent_f64: None,
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::DiveConfig::default().with_frame_budget(Some(budget)),
            },
            super::DiveSuiteOpts {
                shared_model: None,
                hints: super::DiveHints::default(),
                local_boxes: None,
                defer_completion: true,
                active_slot: 1,
            },
            None,
            frame.clock_mut(),
        )
        .expect("dive_in_suite ok");
        let _ = frame.finish();
        let crate::heur::verify::RuleOutcome::PendingSkeletons(skels) = out else {
            panic!("expected PendingSkeletons under defer_completion=true, got {out:?}");
        };
        let first = skels.first().expect("skeleton");
        assert_eq!(first.active_slot, 1);
    }

    #[test]
    fn live_lp_dive_restores_bounds_and_basis_state_via_mark_undo_and_hold() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_linear(
            [(x0, 2_i64), (x1, 3_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 2_i64), (z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64), (x1, 3_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl1");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let lp_pol = policy::LpBridgePolicy::default();
        let heur_pol = policy::HeurPolicy::default();
        let mut live_lp =
            crate::lp_bridge::session::LpSession::from_kernel_model(&km, lp_pol).expect("live_lp");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let root_req = crate::lp_bridge::session::LpRequest::from_policy(&lp_pol)
            .with_bound_mode(policy::BoundEvalMode::SteeringOnly);
        let root_out = live_lp
            .solve(root_req, None, frame.clock_mut())
            .expect("root solve ok");
        assert!(matches!(
            root_out,
            crate::lp_bridge::session::LpOutcome::Optimal { .. }
        ));
        let orig_primal = live_lp.primal_iterate().expect("primal");
        let orig_bounds: Vec<_> = [x0, x1, z]
            .iter()
            .map(|&cid| live_lp.column_bounds(cid))
            .collect();

        let out = super::run_dive_with_live_lp(
            &km,
            None,
            super::DiveRequest {
                arm: ledger::DiveArm::Fractional,
                relaxation: None,
                incumbent_f64: None,
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::DiveConfig::default()
                    .with_frame_budget(Some(clock::DetClock::work_units_to_sub_ticks(65_536)))
                    .with_lp_cost_hint(Some(clock::DetClock::work_units_to_sub_ticks(4_096))),
            },
            super::DiveSuiteOpts {
                shared_model: None,
                hints: super::DiveHints::default(),
                local_boxes: None,
                defer_completion: false,
                active_slot: 1,
            },
            Some(&mut live_lp),
            None,
            frame.clock_mut(),
        )
        .expect("live_lp dive ok");
        let _ = frame.finish();
        assert!(matches!(
            out,
            crate::heur::verify::RuleOutcome::Candidate(_)
        ));

        // Verify live_lp bounds and active objective slot 0 were restored cleanly.
        let after_bounds: Vec<_> = [x0, x1, z]
            .iter()
            .map(|&cid| live_lp.column_bounds(cid))
            .collect();
        assert_eq!(after_bounds, orig_bounds);
        assert_eq!(live_lp.primal_iterate(), Some(orig_primal));
        let mut re_clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let re_out = live_lp
            .solve(root_req, None, &mut re_clk)
            .expect("re-solve on restored live_lp ok");
        assert!(matches!(
            re_out,
            crate::lp_bridge::session::LpOutcome::Optimal { .. }
        ));
    }

    #[test]
    fn dive_config_default_honors_some_dive_max_depth_and_allows_none() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..12).map(|_| b.add_binary().expect("bin")).collect();
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        for group in vars.chunks_exact(4) {
            for i in 0..4 {
                for j in (i + 1)..4 {
                    if let (Some(&u), Some(&v)) = (group.get(i), group.get(j)) {
                        b.add_linear(
                            vec![(u, 1_i64), (v, 1_i64)],
                            problem::scalar::LinearRange::le(1_i64),
                            tag,
                        )
                        .expect("clique");
                    }
                }
            }
        }
        let obj: Vec<_> = vars.iter().map(|&c| (c, -1_i64)).collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let rel = milp_core::space::Relaxed::new(vec![0.5; 12]);
        let lp_pol = policy::LpBridgePolicy::default();

        let mut bounded_pol = policy::HeurPolicy::default();
        bounded_pol.dive_and_pump.dive_max_depth = Some(policy::PositiveCount::const_new(1));
        let mut clk_bounded =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame_bounded = clk_bounded.push_frame(clock::QuantizedCap::from_ticks(1_000_000));
        let _ = super::run_dive(
            &km,
            None,
            super::DiveRequest {
                arm: ledger::DiveArm::Fractional,
                relaxation: Some(&rel),
                incumbent_f64: None,
                heur_policy: &bounded_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                #[allow(deprecated)]
                cfg: super::DiveConfig {
                    fix_batch_cap: 1,
                    ..super::DiveConfig::default()
                },
            },
            None,
            frame_bounded.clock_mut(),
        )
        .expect("bounded dive ok");
        let _ = frame_bounded.finish();
        let bounded_engine_ops = clk_bounded.family_count(clock::CounterFamily::Engine);

        let mut unbounded_pol = policy::HeurPolicy::default();
        unbounded_pol.dive_and_pump.dive_max_depth = None;
        let mut clk_unbounded =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame_unbounded =
            clk_unbounded.push_frame(clock::QuantizedCap::from_ticks(1_000_000));
        let cand = super::run_dive(
            &km,
            None,
            super::DiveRequest {
                arm: ledger::DiveArm::Fractional,
                relaxation: Some(&rel),
                incumbent_f64: None,
                heur_policy: &unbounded_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                #[allow(deprecated)]
                cfg: super::DiveConfig {
                    fix_batch_cap: 1,
                    ..super::DiveConfig::default()
                },
            },
            None,
            frame_unbounded.clock_mut(),
        )
        .expect("unbounded dive ok");
        let _ = frame_unbounded.finish();
        assert!(cand.is_some());
        assert!(
            clk_unbounded.family_count(clock::CounterFamily::Engine) > bounded_engine_ops,
            "dive_max_depth=None must progress deeper than dive_max_depth=Some(1)"
        );
    }
}
