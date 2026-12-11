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

use std::sync::Arc;

use milp_core::{clock, domain, problem, space};

use crate::heur::{interval_sweep, ledger, row_eval, verify};
use crate::kernel::{model, propagation, structure, trail};
use crate::lp_bridge::{basis, direct, session};
use crate::{heur, policy};

/// Tuning parameters controlling [`run_dive`] depth, backtracks, and tail repair.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiveConfig {
    /// Maximum backtracking flips allowed per dive arm invocation.
    pub max_backtracks: usize,
    /// Step size dividing `col_count` into multi-fix dive rounds when huge.
    pub fix_batch_cap: usize,
}

impl Default for DiveConfig {
    fn default() -> Self {
        Self {
            max_backtracks: 3,
            fix_batch_cap: 1,
        }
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

    let mut cur_primal = if let Some(rel) = relaxation {
        km.columns()
            .iter()
            .map(|spec| rel.value(spec.id).unwrap_or(0.0))
            .collect()
    } else {
        match lp.solve(
            req_template,
            cancel.map(clock::CancelToken::as_atomic),
            clock,
        )? {
            session::LpOutcome::Optimal { primal, .. } => primal,
            _ => return Ok(None),
        }
    };

    let mut up_pseudocosts = vec![1.0_f64; ncols];
    let mut down_pseudocosts = vec![1.0_f64; ncols];
    let max_depth = usize::try_from(heur_policy.dive_and_pump.dive_max_depth.get()).unwrap_or(64);
    let mut backtracks_left = cfg.max_backtracks;
    let mut best_cand: Option<heur::PrimalCandidate> = None;

    for _depth in 0..max_depth.max(1) {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }

        let score_ctx = BranchScoreInput {
            km,
            st,
            arm,
            cur_trail: &cur_trail,
            primal: &cur_primal,
            incumbent: incumbent_f64,
            obj_coeffs: &obj_coeffs,
            up_pc: &up_pseudocosts,
            down_pc: &down_pseudocosts,
        };
        let Some((col, primary_val, alt_val)) = select_branch_column(&score_ctx, clock) else {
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
        };

        let Some(spec) = km.columns().get(col) else {
            break;
        };
        let prev_x = cur_primal.get(col).copied().unwrap_or(0.0);
        let obj_c = obj_coeffs.get(col).copied().unwrap_or(0.0);

        let mut step_ok = false;
        let candidates = [(primary_val, true), (alt_val, false)];
        for (try_idx, &(branch_val, _is_primary)) in candidates.iter().enumerate() {
            if try_idx > 0 {
                if backtracks_left == 0 || clock.is_frame_expired() {
                    break;
                }
                backtracks_left = backtracks_left.saturating_sub(1);
            }

            let lp_mark = lp.mark();
            let t_mark = cur_trail.mark();
            let prev_synced = synced_lp_len;

            let (lo_side, hi_side) = (
                cur_trail.push_decision(trail::Literal {
                    column: spec.id,
                    side: domain::Side::Lower,
                    value: branch_val,
                }),
                cur_trail.push_decision(trail::Literal {
                    column: spec.id,
                    side: domain::Side::Upper,
                    value: branch_val,
                }),
            );
            let push_ok = lo_side != Ok(trail::TightenOutcome::Conflict)
                && hi_side != Ok(trail::TightenOutcome::Conflict);

            if push_ok
                && matches!(
                    prop.propagate(&mut cur_trail, st, level_id, None, clock),
                    propagation::PropagateOutcome::Consistent { .. }
                )
            {
                verify::sync_trail_into_lp(&cur_trail, &mut synced_lp_len, &mut lp)?;
                match lp.solve(
                    req_template,
                    cancel.map(clock::CancelToken::as_atomic),
                    clock,
                )? {
                    session::LpOutcome::Optimal { primal, .. } => {
                        let frac = ((branch_val as f64) - prev_x).abs().max(1e-3);
                        let est_deg = obj_c.abs() / frac;
                        if branch_val as f64 >= prev_x {
                            if let Some(up) = up_pseudocosts.get_mut(col) {
                                *up = (*up) * 0.5 + est_deg * 0.5;
                            }
                        } else if let Some(dn) = down_pseudocosts.get_mut(col) {
                            *dn = (*dn) * 0.5 + est_deg * 0.5;
                        }
                        cur_primal = primal;
                        step_ok = true;
                        break;
                    }
                    _ => {
                        cur_trail.rollback_to(t_mark);
                        prop.sync_from_trail(&cur_trail);
                        lp.undo(lp_mark)?;
                        synced_lp_len = prev_synced.min(cur_trail.entries().len());
                    }
                }
            } else {
                cur_trail.rollback_to(t_mark);
                prop.sync_from_trail(&cur_trail);
                lp.undo(lp_mark)?;
                synced_lp_len = prev_synced.min(cur_trail.entries().len());
            }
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

struct BranchScoreInput<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    arm: ledger::DiveArm,
    cur_trail: &'a trail::Trail,
    primal: &'a [f64],
    incumbent: Option<&'a [f64]>,
    obj_coeffs: &'a [f64],
    up_pc: &'a [f64],
    down_pc: &'a [f64],
}

fn select_branch_column(
    inp: &BranchScoreInput<'_>,
    clock: &mut clock::DetClock,
) -> Option<(usize, i64, i64)> {
    let mut best: Option<(f64, usize, i64, i64)> = None;

    for (c, spec) in inp.km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        clock.record(clock::CounterFamily::Polish, 1);
        let x = inp.primal.get(c).copied().unwrap_or(0.0);
        let cbox = inp.cur_trail.box_of(spec.id)?;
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

        let (score, prefer_up) = match inp.arm {
            ledger::DiveArm::Fractional => (frac, x - (fl as f64) > 0.5),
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
                let inc_x = inp
                    .incumbent
                    .and_then(|inc| inc.get(c).copied())
                    .unwrap_or(nearest as f64);
                let ray = (x - inc_x).abs();
                let s = frac / ray.max(0.05);
                (s, inc_x >= x)
            }
            ledger::DiveArm::Guided => {
                let inc_x = inp
                    .incumbent
                    .and_then(|inc| inc.get(c).copied())
                    .unwrap_or(nearest as f64);
                let s = (x - inc_x).abs();
                (s, inc_x >= x)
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
        if best.is_none_or(|(bs, _, _, _)| score.total_cmp(&bs).is_lt()) {
            best = Some((score, c, primary_clamped, alt_clamped));
        }
    }

    best.map(|(_, c, p, a)| (c, p, a))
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
    use crate::kernel::model;
    use crate::policy;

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
}
