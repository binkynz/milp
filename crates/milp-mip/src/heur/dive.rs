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

use crate::heur::{interval_sweep, ledger, row_eval, verify};
use crate::kernel::{model, propagation, structure, trail};
use crate::lp_bridge::{basis, direct, session};
use crate::{branch, heur, policy};

/// Tuning parameters controlling [`run_dive`] depth, backtracks, and tail repair.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiveConfig {
    /// Maximum backtracking flips allowed per dive arm invocation.
    pub max_backtracks: usize,
    /// Optional explicit cap on variables fixed per dive round (`0` scales linearly
    /// with unfixed fractional count).
    pub fix_batch_cap: usize,
}

impl Default for DiveConfig {
    fn default() -> Self {
        Self {
            max_backtracks: 3,
            fix_batch_cap: 0,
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
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(None);
    }

    let arm = req.arm;
    let heur_policy = req.heur_policy;
    let lp_policy = req.lp_policy;
    let cfg = req.cfg;
    let relaxation = req.relaxation;
    let incumbent_f64 = req.incumbent_f64;

    let slot = ledger::RuleFamily::Dive(arm).slot();
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(None);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(None);
    }

    let mut lp = match req.lowered {
        Some(lowered) => session::LpSession::from_lowered(Arc::clone(lowered), *lp_policy),
        None => session::LpSession::from_kernel_model(km, *lp_policy)?,
    };
    if let Some(basis_state) = req.warm_basis {
        let _ = lp.load_basis_or_adapt(basis_state);
    }
    let pivots_cap = lp_policy.max_node_pivots.get().min(
        u32::try_from(ncols)
            .unwrap_or(u32::MAX)
            .saturating_mul(2)
            .max(64),
    );
    let dive_work_cap = if lp_policy.node_work_cap.sub_ticks() < 134_217_728 {
        policy::DetBudget::from_ticks(2_048)
    } else {
        lp_policy.node_work_cap
    };
    let req_template = session::LpRequest::from_policy(lp_policy)
        .with_bound_mode(heur_policy.dive_and_pump.dive_lp_bound_mode)
        .with_budget(
            policy::PositiveCount::new(pivots_cap, "dive_pivots")
                .unwrap_or(lp_policy.max_node_pivots),
            dive_work_cap,
        );

    let obj_coeffs = verify::objective_coeffs_f64(km);
    let obj_i64 = verify::objective_coeffs_i64(km);
    let km_arc = Arc::new(km.clone());
    let mut prop = propagation::Propagation::new(Arc::clone(&km_arc));
    let mut cur_trail = trail::Trail::from_model(km);
    let level_id = km
        .levels()
        .first()
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    let init_prop_cap = u64::try_from(ncols.clamp(512, 4_096))
        .unwrap_or(512)
        .saturating_mul(2_048);
    let mut pframe = clock.push_frame_sub_ticks(init_prop_cap.max(1));
    let init_out = prop.propagate(&mut cur_trail, st, level_id, None, pframe.clock_mut());
    let _ = pframe.finish();
    match init_out {
        propagation::PropagateOutcome::Consistent { .. } => {}
        propagation::PropagateOutcome::BudgetExpired { .. } => {
            cur_trail = trail::Trail::from_model(km);
        }
        propagation::PropagateOutcome::Conflict { .. } => {
            return Ok(None);
        }
    }

    let mut synced_lp_len = 0_usize;
    verify::sync_trail_into_lp(&cur_trail, &mut synced_lp_len, &mut lp)?;

    let (mut cur_primal, mut cur_obj) = if let Some(rel) = relaxation {
        let primal: Vec<f64> = km
            .columns()
            .iter()
            .map(|spec| rel.value(spec.id).unwrap_or(0.0))
            .collect();
        let obj = obj_dot(&obj_coeffs, &primal);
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
                    obj_dot(&obj_coeffs, &primal)
                };
                (primal, obj)
            }
            _ => return Ok(None),
        }
    };

    let initial_primal = cur_primal.clone();
    let (mut up_pseudocosts, mut down_pseudocosts) = seed_dive_pseudocosts(km, hints.pseudocosts);
    let has_seeded_pseudocosts = hints.pseudocosts.is_some();
    let max_depth = usize::try_from(heur_policy.dive_and_pump.dive_max_depth.get())
        .unwrap_or(64)
        .max(1);
    let depth_target = max_depth;
    let linear_batch_bound = (ncols / 4).max(1);
    let explicit_batch_cap = if cfg.fix_batch_cap > 0 {
        cfg.fix_batch_cap.min(linear_batch_bound).max(1)
    } else {
        linear_batch_bound
    };
    let mut batch_cap = explicit_batch_cap;
    let mut backtracks_left = if incumbent_f64.is_none() {
        cfg.max_backtracks.max(8)
    } else {
        cfg.max_backtracks
    };
    let mut best_cand: Option<heur::PrimalCandidate> = None;

    for depth in 0..max_depth {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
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
        let mut choices = collect_branch_candidates(&score_ctx, clock);
        if choices.is_empty() {
            let tail_ctx = TailCompleteInput {
                km,
                cur_trail: &cur_trail,
                primal: &cur_primal,
                obj_i64: &obj_i64,
                lp_policy,
                slot,
                cancel,
            };
            if let Some(cand) = tail_complete(&tail_ctx, clock)? {
                best_cand = Some(cand);
            }
            break;
        }

        let frac_count = choices.len();
        let scaled_batch = (frac_count / depth_target).max(1);
        let mut cur_batch = scaled_batch.min(batch_cap).min(frac_count).max(1);
        order_top_choices(&mut choices, cur_batch);

        let mut step_ok = false;
        loop {
            if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }

            let lp_mark = lp.mark();
            let t_mark = cur_trail.mark();
            let prev_synced = synced_lp_len;

            let mut push_ok = true;
            let mut batch_prev = Vec::with_capacity(cur_batch);
            for choice in choices.iter().take(cur_batch) {
                let Some(spec) = km.columns().get(choice.col) else {
                    push_ok = false;
                    break;
                };
                let (lo_side, hi_side) = (
                    cur_trail.push_decision(trail::Literal {
                        column: spec.id,
                        side: domain::Side::Lower,
                        value: choice.primary,
                    }),
                    cur_trail.push_decision(trail::Literal {
                        column: spec.id,
                        side: domain::Side::Upper,
                        value: choice.primary,
                    }),
                );
                if lo_side == Ok(trail::TightenOutcome::Conflict)
                    || hi_side == Ok(trail::TightenOutcome::Conflict)
                {
                    push_ok = false;
                    break;
                }
                let prev_x = cur_primal.get(choice.col).copied().unwrap_or(0.0);
                batch_prev.push((choice.col, choice.primary, prev_x));
            }

            if push_ok
                && matches!(
                    prop.propagate(&mut cur_trail, st, level_id, None, clock),
                    propagation::PropagateOutcome::Consistent { .. }
                )
            {
                verify::sync_trail_into_lp(&cur_trail, &mut synced_lp_len, &mut lp)?;
                if let session::LpOutcome::Optimal {
                    objective_approx,
                    primal,
                    ..
                } = lp.solve(
                    req_template,
                    cancel.map(clock::CancelToken::as_atomic),
                    clock,
                )? {
                    let next_obj = if objective_approx.is_finite() {
                        objective_approx
                    } else {
                        obj_dot(&obj_coeffs, &primal)
                    };
                    let delta_obj = (next_obj - cur_obj).max(0.0);
                    let per_var_gain = delta_obj / (batch_prev.len().max(1) as f64);
                    for &(col, branch_val, prev_x) in &batch_prev {
                        update_dive_pseudocost(
                            col,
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

            cur_trail.rollback_to(t_mark);
            prop.sync_from_trail(&cur_trail);
            lp.undo(lp_mark)?;
            synced_lp_len = prev_synced.min(cur_trail.entries().len());

            if cur_batch > 1 {
                cur_batch = (cur_batch / 2).max(1);
                batch_cap = batch_cap.min(cur_batch);
                continue;
            }

            // Single-variable primary branch failed: spend a backtrack on alternate value if budget allows.
            if backtracks_left == 0 || clock.is_frame_expired() {
                break;
            }
            let Some(top) = choices.first().copied() else {
                break;
            };
            if top.alt == top.primary {
                break;
            }
            let Some(spec) = km.columns().get(top.col) else {
                break;
            };
            backtracks_left = backtracks_left.saturating_sub(1);

            let alt_lp_mark = lp.mark();
            let alt_t_mark = cur_trail.mark();
            let alt_prev_synced = synced_lp_len;
            let prev_x = cur_primal.get(top.col).copied().unwrap_or(0.0);

            let (lo_side, hi_side) = (
                cur_trail.push_decision(trail::Literal {
                    column: spec.id,
                    side: domain::Side::Lower,
                    value: top.alt,
                }),
                cur_trail.push_decision(trail::Literal {
                    column: spec.id,
                    side: domain::Side::Upper,
                    value: top.alt,
                }),
            );
            let alt_push_ok = lo_side != Ok(trail::TightenOutcome::Conflict)
                && hi_side != Ok(trail::TightenOutcome::Conflict);

            if alt_push_ok
                && matches!(
                    prop.propagate(&mut cur_trail, st, level_id, None, clock),
                    propagation::PropagateOutcome::Consistent { .. }
                )
            {
                verify::sync_trail_into_lp(&cur_trail, &mut synced_lp_len, &mut lp)?;
                if let session::LpOutcome::Optimal {
                    objective_approx,
                    primal,
                    ..
                } = lp.solve(
                    req_template,
                    cancel.map(clock::CancelToken::as_atomic),
                    clock,
                )? {
                    let next_obj = if objective_approx.is_finite() {
                        objective_approx
                    } else {
                        obj_dot(&obj_coeffs, &primal)
                    };
                    let delta_obj = (next_obj - cur_obj).max(0.0);
                    update_dive_pseudocost(
                        top.col,
                        top.alt,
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

            cur_trail.rollback_to(alt_t_mark);
            prop.sync_from_trail(&cur_trail);
            lp.undo(alt_lp_mark)?;
            synced_lp_len = alt_prev_synced.min(cur_trail.entries().len());
            break;
        }

        if !step_ok {
            break;
        }
    }

    if best_cand.is_none() && !clock.is_frame_expired() {
        let tail_ctx = TailCompleteInput {
            km,
            cur_trail: &cur_trail,
            primal: &cur_primal,
            obj_i64: &obj_i64,
            lp_policy,
            slot,
            cancel,
        };
        if let Some(cand) = tail_complete(&tail_ctx, clock)? {
            best_cand = Some(cand);
        }
    }

    Ok(best_cand)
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
) -> (Vec<f64>, Vec<f64>) {
    const PPM_SCALE: f64 = 1_000_000.0;
    let ncols = km.num_cols();
    let mut up_pc = vec![1.0_f64; ncols];
    let mut down_pc = vec![1.0_f64; ncols];

    let Some(pc_table) = table else {
        return (up_pc, down_pc);
    };

    for (c, spec) in km.columns().iter().enumerate() {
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

    (up_pc, down_pc)
}

fn update_dive_pseudocost(
    col: usize,
    branch_val: i64,
    prev_x: f64,
    obj_gain: f64,
    up_pseudocosts: &mut [f64],
    down_pseudocosts: &mut [f64],
) {
    let frac = ((branch_val as f64) - prev_x).abs().max(1e-3);
    let est_deg = obj_gain.max(0.0) / frac;
    if (branch_val as f64) >= prev_x {
        if let Some(up) = up_pseudocosts.get_mut(col) {
            *up = (*up) * 0.5 + est_deg * 0.5;
        }
    } else if let Some(dn) = down_pseudocosts.get_mut(col) {
        *dn = (*dn) * 0.5 + est_deg * 0.5;
    }
}

#[derive(Clone, Copy, Debug)]
struct BranchChoice {
    score: f64,
    col: usize,
    primary: i64,
    alt: i64,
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

fn collect_branch_candidates(
    inp: &BranchScoreInput<'_>,
    clock: &mut clock::DetClock,
) -> Vec<BranchChoice> {
    let mut choices = Vec::new();

    for (c, spec) in inp.km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        clock.record(clock::CounterFamily::Polish, 1);
        let x = inp.primal.get(c).copied().unwrap_or(0.0);
        let Some(cbox) = inp.cur_trail.box_of(spec.id) else {
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        if lo >= hi {
            continue;
        }
        let nearest = verify::round_f64_in_box(cbox.lower, cbox.upper, x);
        let frac = (x - (nearest as f64)).abs();
        if frac <= 1e-6 {
            continue;
        }

        let fl = verify::round_f64_in_box(cbox.lower, cbox.upper, x.floor());
        let ce = verify::round_f64_in_box(cbox.lower, cbox.upper, x.ceil());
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

        let (primary, alt) = if prefer_up { (ce, fl) } else { (fl, ce) };
        let primary_clamped = verify::clamp_i64_to_box(cbox.lower, cbox.upper, primary);
        let alt_clamped = verify::clamp_i64_to_box(cbox.lower, cbox.upper, alt);
        choices.push(BranchChoice {
            score,
            col: c,
            primary: primary_clamped,
            alt: alt_clamped,
        });
    }

    choices
}

struct TailCompleteInput<'a> {
    km: &'a model::Model,
    cur_trail: &'a trail::Trail,
    primal: &'a [f64],
    obj_i64: &'a [i64],
    lp_policy: &'a policy::LpBridgePolicy,
    slot: policy::HeuristicSlot,
    cancel: Option<&'a clock::CancelToken>,
}

fn tail_complete(
    inp: &TailCompleteInput<'_>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let mut vals: Vec<i64> = inp
        .km
        .columns()
        .iter()
        .enumerate()
        .map(|(c, spec)| {
            let cbox = inp.cur_trail.box_of(spec.id).unwrap_or(trail::ColBox {
                lower: spec.lower,
                upper: spec.upper,
                integrality: spec.integrality,
            });
            let rx = inp.primal.get(c).copied().unwrap_or(0.0);
            verify::round_f64_in_box(cbox.lower, cbox.upper, rx)
        })
        .collect();

    let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
    if let Some(mut inc) =
        row_eval::IncrementalRows::from_model_widened_continuous(inp.km, &vals, &mut frame)
        && !inc.is_all_satisfied()
    {
        let _ = interval_sweep::sweep_in_place(
            inp.km,
            inp.cur_trail.boxes(),
            &mut vals,
            &mut inc,
            inp.obj_i64,
            2,
            &mut frame,
        );
    }
    let expired = frame.is_expired();
    let _ = frame.finish();
    if expired {
        return Ok(None);
    }

    verify::complete_and_verify_i64(
        inp.km,
        &vals,
        inp.lp_policy,
        heur::CandidateSource::Diving,
        inp.slot,
        inp.cancel,
        clock,
    )
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};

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

        let (up_pc, down_pc) = super::seed_dive_pseudocosts(&km, Some(&pc_table));
        assert!((up_pc.first().copied().unwrap_or(0.0) - 2.0).abs() <= 1e-9);
        assert!((down_pc.first().copied().unwrap_or(0.0) - 0.5).abs() <= 1e-9);
        assert!((up_pc.get(1).copied().unwrap_or(0.0) - 4.0).abs() <= 1e-9);
        // Unobserved x2 keeps unit prior.
        assert!((up_pc.get(2).copied().unwrap_or(0.0) - 1.0).abs() <= 1e-9);

        // Without incumbent or root_point, Linesearch falls back to fractionality (not constant 1.0).
        let primal = [0.4, 0.1, 0.3];
        let obj_coeffs = [1.0, 5.0, 9.0];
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
            &mut clk,
        );
        super::order_top_choices(&mut ray_choices, 1);
        assert_eq!(
            ray_choices.first().map(|c| (c.col, c.primary)),
            Some((0, 1))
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
        heur_pol.dive_and_pump.dive_max_depth = policy::PositiveCount::const_new(16);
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
                cfg: super::DiveConfig::default(),
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }
}
