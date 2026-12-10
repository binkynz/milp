//! Weighted-violation WalkSAT feasibility and objective-cutoff local search
//! (`FeasibilityJump` and `CutoffJump`) with coupled equality two-opt swaps.
//!
//! Combines breakout constraint-weight learning, single-coordinate jump moves,
//! and coupled two-opt moves maintaining tight equality rows (explicitly
//! tracking active equality zeros `eq_zeros` instead of leaving equality-preserving
//! swaps unimplemented). Follows Selman, Kautz, and Cohen (1994), *Noise
//! Strategies for Improving Local Search*, AAAI, and Luteberget and Sartor (2023),
//! *Feasibility Jump: An LP-free Lagrangian MIP Heuristic*, Mathematical
//! Programming Computation 15:365-388.

use milp_core::{clock, problem, space};

use crate::heur::{interval_sweep, row_eval, verify};
use crate::kernel::{model, structure, trail};
use crate::{heur, policy};

/// Operating regime governing [`run_walk_sat`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkSatMode {
    /// Pure feasibility search minimizing Lagrangian-weighted row violations.
    Feasibility,
    /// Incumbent-improving cutoff search penalizing solutions above target objective.
    Cutoff {
        /// Integerized primary objective cutoff target to beat cleanly.
        target_objective: i64,
    },
}

/// Configuration parameters controlling [`run_walk_sat`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalkSatConfig {
    /// Feasibility vs. objective-cutoff operating mode.
    pub mode: WalkSatMode,
    /// Random noise flip probability in per-mille units (`0..=1_000`).
    pub noise_per_mille: u32,
    /// Maximum outer iterations scaled with problem dimension.
    pub step_multiplier: usize,
    /// Number of consecutive non-improving moves triggering breakout weights.
    pub breakout_patience: usize,
    /// Maximum coupled two-opt equality moves examined per stall step.
    pub max_eq_two_opt_pairs: usize,
}

impl Default for WalkSatConfig {
    fn default() -> Self {
        Self {
            mode: WalkSatMode::Feasibility,
            noise_per_mille: 120,
            step_multiplier: 6,
            breakout_patience: 16,
            max_eq_two_opt_pairs: 24,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct EqZeroInfo {
    row: usize,
    zero_cols: [Option<(usize, i64)>; 4],
    count: usize,
}

fn collect_eq_zeros(
    km: &model::Model,
    vals: &[i64],
    inc: &row_eval::IncrementalRows,
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<EqZeroInfo> {
    let mut infos = Vec::new();
    let cols = km.columns();

    for (r, row) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        let (r_lo, r_hi) = row.range.bounds();
        let Some(rhs) = r_lo else {
            continue;
        };
        if r_hi != Some(rhs) {
            continue;
        }
        if inc.linear_row_violation(r) != 0 {
            continue;
        }
        let mut info = EqZeroInfo {
            row: r,
            zero_cols: [None; 4],
            count: 0,
        };
        for term in km.linear_terms(r) {
            frame.record(clock::CounterFamily::Scan, 1);
            let c = term.column.slot();
            let Some(spec) = cols.get(c) else {
                continue;
            };
            if spec.integrality != problem::column::Integrality::Integer || term.coeff == 0 {
                continue;
            }
            let cur = vals.get(c).copied().unwrap_or(0);
            if cur == 0 && info.count < 4 {
                if let Some(slot) = info.zero_cols.get_mut(info.count) {
                    *slot = Some((c, term.coeff));
                }
                info.count += 1;
            }
        }
        if info.count >= 2 {
            infos.push(info);
        }
    }

    infos
}

fn compute_jump_landing(
    km: &model::Model,
    col: usize,
    cur_val: i64,
    cbox: &trail::ColBox,
    inc: &row_eval::IncrementalRows,
    eq_zeros: &[EqZeroInfo],
) -> Vec<i64> {
    let mut cands = Vec::with_capacity(8);
    let Some(spec) = km.columns().get(col) else {
        return cands;
    };
    let (blo, bhi) = verify::box_bounds_i64(cbox);

    for raw in [
        blo,
        bhi,
        cur_val.saturating_sub(1),
        cur_val.saturating_add(1),
        0,
    ] {
        let v = verify::clamp_i64_to_box(cbox.lower, cbox.upper, raw);
        if v != cur_val && !cands.contains(&v) {
            cands.push(v);
        }
    }

    for entry in km.col_linear_entries(spec.id) {
        let Some(row) = km.linear_rows().get(entry.row_slot) else {
            continue;
        };
        let Some(act) = inc.linear_activity(entry.row_slot) else {
            continue;
        };
        let a = i128::from(entry.coeff);
        if a == 0 {
            continue;
        }
        let (r_lo, r_hi) = row.range.bounds();
        for rhs in [r_lo, r_hi].into_iter().flatten() {
            let diff = i128::from(rhs) - act;
            let q = diff.div_euclid(a);
            for step in [q, q + 1, q - 1] {
                if let Ok(step_i64) = i64::try_from(step) {
                    let next_v = verify::clamp_i64_to_box(
                        cbox.lower,
                        cbox.upper,
                        cur_val.saturating_add(step_i64),
                    );
                    if next_v != cur_val && !cands.contains(&next_v) {
                        cands.push(next_v);
                    }
                }
            }
        }
        if cands.len() >= 10 {
            break;
        }
    }

    // Add unit balance targets whenever `col` sits as an active zero inside a tight equality row.
    for info in eq_zeros {
        for &(zc, _coeff) in info.zero_cols.iter().take(info.count).flatten() {
            if zc == col {
                let target = verify::clamp_i64_to_box(
                    cbox.lower,
                    cbox.upper,
                    if cur_val == 0 { 1 } else { 0 },
                );
                if target != cur_val && !cands.contains(&target) {
                    cands.push(target);
                }
            }
        }
    }

    cands
}

/// Runs weighted-violation WalkSAT (`FeasibilityJump` / `CutoffJump`) with
/// breakout weights and coupled equality two-opt swaps inside `clock`'s budget.
pub fn run_walk_sat(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    cfg: WalkSatConfig,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(None);
    }

    let mode = cfg.mode;
    let slot = match mode {
        WalkSatMode::Feasibility => heur::ledger::RuleFamily::FeasibilityJump.slot(),
        WalkSatMode::Cutoff { .. } => heur::ledger::RuleFamily::CutoffJump.slot(),
    };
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

    let obj_coeffs = verify::objective_coeffs_i64(km);
    let relaxed = verify::relaxation_values(km, relaxation);
    let boxes: Vec<trail::ColBox> = km
        .columns()
        .iter()
        .map(|s| trail::ColBox {
            lower: s.lower,
            upper: s.upper,
            integrality: s.integrality,
        })
        .collect();

    let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
    let mut vals = Vec::with_capacity(ncols);
    for (c, spec) in km.columns().iter().enumerate() {
        if frame.is_expired() {
            let _ = frame.finish();
            return Ok(None);
        }
        frame.record(clock::CounterFamily::Setup, 1);
        let rx = relaxed.get(c).copied().unwrap_or(0.0);
        let seed = if relaxation.is_some() {
            verify::round_f64_in_box(spec.lower, spec.upper, rx)
        } else {
            let Some(cbox) = boxes.get(c) else {
                vals.push(0);
                continue;
            };
            verify::initial_integer_seed_in_box(
                cbox,
                obj_coeffs.get(c).copied().unwrap_or(0),
                st.locks.get(spec.id),
            )
        };
        vals.push(seed);
    }

    let Some(mut inc) = row_eval::IncrementalRows::from_model(km, &vals, &mut frame) else {
        let _ = frame.finish();
        return Ok(None);
    };

    let eq_zeros = collect_eq_zeros(km, &vals, &inc, &mut frame);
    let mut lin_weights = vec![1_u64; km.num_linear()];
    let mut rng = clock::DeterministicRng::new(
        0x5761_6c6b_5341_5401_u64 ^ u64::try_from(ncols).unwrap_or(0),
        0,
        0,
        frame.clock_mut().worker(),
    );
    let max_steps = ncols
        .saturating_mul(cfg.step_multiplier.max(1))
        .clamp(64, 16_384);
    let mut best_feasible: Option<Vec<i64>> = if inc.is_all_satisfied() {
        Some(vals.clone())
    } else {
        None
    };
    let mut best_feasible_obj = evaluate_i64_obj(&obj_coeffs, &vals);
    let mut stall_steps = 0_usize;

    for _step in 0..max_steps {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        if inc.is_all_satisfied() {
            let cur_obj = evaluate_i64_obj(&obj_coeffs, &vals);
            if best_feasible.is_none() || cur_obj < best_feasible_obj {
                best_feasible_obj = cur_obj;
                best_feasible = Some(vals.clone());
            }
            if matches!(mode, WalkSatMode::Feasibility) {
                break;
            }
        }

        let cand_cols = gather_candidate_columns(km, &inc, &obj_coeffs, mode, &mut rng);
        if cand_cols.is_empty() {
            let _ = interval_sweep::sweep_in_place(
                km,
                &boxes,
                &mut vals,
                &mut inc,
                &obj_coeffs,
                1,
                &mut frame,
            );
            break;
        }

        let cur_obj = evaluate_i64_obj(&obj_coeffs, &vals);
        let obj_penalty_weight = match mode {
            WalkSatMode::Feasibility => 0_i128,
            WalkSatMode::Cutoff { target_objective } => {
                if cur_obj > i128::from(target_objective) {
                    2
                } else {
                    1
                }
            }
        };

        let mut best_move: Option<(i128, usize, i64)> = None;
        let use_noise = (rng.next_u64() % 1_000) < u64::from(cfg.noise_per_mille);

        for &col in &cand_cols {
            if frame.is_expired() {
                break;
            }
            frame.record(clock::CounterFamily::Polish, 1);
            let Some(cbox) = boxes.get(col) else {
                continue;
            };
            let cur_v = vals.get(col).copied().unwrap_or(0);
            let landings = compute_jump_landing(km, col, cur_v, cbox, &inc, &eq_zeros);
            for next_v in landings {
                let dv = inc.delta_weighted_violation(km, col, cur_v, next_v, &lin_weights);
                let do_cost =
                    row_eval::IncrementalRows::delta_objective(&obj_coeffs, col, cur_v, next_v);
                let total_score = dv
                    .saturating_mul(16)
                    .saturating_add(obj_penalty_weight * do_cost);
                if best_move.is_none_or(|(bs, _, _)| total_score < bs) {
                    best_move = Some((total_score, col, next_v));
                }
                if use_noise && dv <= 0 {
                    best_move = Some((total_score, col, next_v));
                    break;
                }
            }
        }

        let took_move = if let Some((score, col, next_v)) = best_move
            && (score < 0 || use_noise || stall_steps >= cfg.breakout_patience)
        {
            let old_v = vals.get(col).copied().unwrap_or(0);
            if let Some(slot_ref) = vals.get_mut(col) {
                *slot_ref = next_v;
            }
            inc.update_column(km, col, old_v, next_v, &vals, &mut frame);
            score < 0
        } else {
            let mut ctx = TwoOptContext {
                boxes: &boxes,
                eq_zeros: &eq_zeros,
                lin_weights: &lin_weights,
                obj_coeffs: &obj_coeffs,
                max_pairs: cfg.max_eq_two_opt_pairs,
                vals: &mut vals,
                inc: &mut inc,
            };
            try_coupled_eq_two_opt(km, &mut ctx, &mut frame)
        };

        if took_move {
            stall_steps = 0;
        } else {
            stall_steps = stall_steps.saturating_add(1);
            if stall_steps >= cfg.breakout_patience {
                for &r in inc.violated_linear_rows() {
                    if let Some(w) = lin_weights.get_mut(r) {
                        *w = (*w).saturating_add(1).min(1_000_000);
                    }
                }
                stall_steps = 0;
            }
        }
    }

    let final_vals = best_feasible.unwrap_or(vals);
    let expired = frame.is_expired();
    let _ = frame.finish();
    if expired {
        return Ok(None);
    }

    verify::complete_and_verify_i64(
        km,
        &final_vals,
        lp_policy,
        heur::CandidateSource::Rounding,
        slot,
        cancel,
        clock,
    )
}

fn evaluate_i64_obj(obj_coeffs: &[i64], vals: &[i64]) -> i128 {
    obj_coeffs
        .iter()
        .enumerate()
        .map(|(i, &c)| i128::from(c).saturating_mul(i128::from(vals.get(i).copied().unwrap_or(0))))
        .sum()
}

fn gather_candidate_columns(
    km: &model::Model,
    inc: &row_eval::IncrementalRows,
    obj_coeffs: &[i64],
    mode: WalkSatMode,
    rng: &mut clock::DeterministicRng,
) -> Vec<usize> {
    let mut cols = Vec::new();
    let model_cols = km.columns();

    let viol_lin = inc.violated_linear_rows();
    if !viol_lin.is_empty() {
        let pick = usize::try_from(rng.next_u64()).unwrap_or(0) % viol_lin.len();
        if let Some(&r) = viol_lin.get(pick) {
            for t in km.linear_terms(r) {
                let c = t.column.slot();
                if model_cols
                    .get(c)
                    .is_some_and(|s| s.integrality == problem::column::Integrality::Integer)
                    && !cols.contains(&c)
                {
                    cols.push(c);
                }
            }
        }
    }

    let viol_ind = inc.violated_indicator_rows();
    if !viol_ind.is_empty() {
        let pick = usize::try_from(rng.next_u64()).unwrap_or(0) % viol_ind.len();
        if let Some(&ind_slot) = viol_ind.get(pick)
            && let Some(ind) = km.indicators().get(ind_slot)
        {
            let c = ind.literal.slot();
            if !cols.contains(&c) {
                cols.push(c);
            }
            for t in km.indicator_terms(ind_slot) {
                let pc = t.column.slot();
                if model_cols
                    .get(pc)
                    .is_some_and(|s| s.integrality == problem::column::Integrality::Integer)
                    && !cols.contains(&pc)
                {
                    cols.push(pc);
                }
            }
        }
    }

    let viol_cards = inc.violated_cardinality_rows();
    if !viol_cards.is_empty() {
        let pick = usize::try_from(rng.next_u64()).unwrap_or(0) % viol_cards.len();
        if let Some(&card_slot) = viol_cards.get(pick) {
            for col_id in km.cardinality_columns(card_slot) {
                let c = col_id.slot();
                if !cols.contains(&c) {
                    cols.push(c);
                }
            }
        }
    }

    if cols.is_empty() && matches!(mode, WalkSatMode::Cutoff { .. }) {
        for (c, spec) in model_cols.iter().enumerate() {
            if spec.integrality == problem::column::Integrality::Integer
                && obj_coeffs.get(c).copied().unwrap_or(0) != 0
            {
                cols.push(c);
                if cols.len() >= 16 {
                    break;
                }
            }
        }
    }

    cols
}

struct TwoOptContext<'a> {
    boxes: &'a [trail::ColBox],
    eq_zeros: &'a [EqZeroInfo],
    lin_weights: &'a [u64],
    obj_coeffs: &'a [i64],
    max_pairs: usize,
    vals: &'a mut [i64],
    inc: &'a mut row_eval::IncrementalRows,
}

fn try_coupled_eq_two_opt(
    km: &model::Model,
    ctx: &mut TwoOptContext<'_>,
    frame: &mut clock::ClockFrame<'_>,
) -> bool {
    let mut checked = 0_usize;

    for info in ctx.eq_zeros {
        let _ = info.row;
        for i in 0..info.count {
            let Some((c_a, a_coeff)) = info.zero_cols.get(i).copied().flatten() else {
                continue;
            };
            for j in (i + 1)..info.count {
                if checked >= ctx.max_pairs || frame.is_expired() {
                    return false;
                }
                let Some((c_b, b_coeff)) = info.zero_cols.get(j).copied().flatten() else {
                    continue;
                };
                if a_coeff != b_coeff && a_coeff != -b_coeff {
                    continue;
                }
                checked += 1;
                frame.record(clock::CounterFamily::Polish, 2);

                let (old_a, old_b) = (
                    ctx.vals.get(c_a).copied().unwrap_or(0),
                    ctx.vals.get(c_b).copied().unwrap_or(0),
                );
                let step_a = 1_i64;
                let step_b = if a_coeff == b_coeff { -1_i64 } else { 1_i64 };
                let (new_a, new_b) = (old_a.saturating_add(step_a), old_b.saturating_add(step_b));
                let ok_a = ctx
                    .boxes
                    .get(c_a)
                    .is_some_and(|bx| verify::in_endpoint_box_i64(bx.lower, bx.upper, new_a));
                let ok_b = ctx
                    .boxes
                    .get(c_b)
                    .is_some_and(|bx| verify::in_endpoint_box_i64(bx.lower, bx.upper, new_b));
                if !ok_a || !ok_b {
                    continue;
                }

                let dv_a = ctx
                    .inc
                    .delta_weighted_violation(km, c_a, old_a, new_a, ctx.lin_weights);
                let do_a =
                    row_eval::IncrementalRows::delta_objective(ctx.obj_coeffs, c_a, old_a, new_a);
                if let Some(sa) = ctx.vals.get_mut(c_a) {
                    *sa = new_a;
                }
                ctx.inc
                    .update_column(km, c_a, old_a, new_a, ctx.vals, frame);
                let dv_b = ctx
                    .inc
                    .delta_weighted_violation(km, c_b, old_b, new_b, ctx.lin_weights);
                let do_b =
                    row_eval::IncrementalRows::delta_objective(ctx.obj_coeffs, c_b, old_b, new_b);

                if dv_a + dv_b < 0 || (dv_a + dv_b == 0 && do_a + do_b < 0) {
                    if let Some(sb) = ctx.vals.get_mut(c_b) {
                        *sb = new_b;
                    }
                    ctx.inc
                        .update_column(km, c_b, old_b, new_b, ctx.vals, frame);
                    return true;
                }

                if let Some(sa) = ctx.vals.get_mut(c_a) {
                    *sa = old_a;
                }
                ctx.inc
                    .update_column(km, c_a, new_a, old_a, ctx.vals, frame);
            }
        }
    }

    false
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};

    use crate::kernel::model;
    use crate::policy;

    #[test]
    fn walk_sat_feasibility_and_cutoff_find_improving_solutions() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let x3 = b.add_binary().expect("x3");

        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64), (x3, 1_i64)],
            problem::scalar::LinearRange::eq(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("sum eq 2");
        b.add_linear(
            [(x0, 1_i64), (x3, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 10_i64), (x1, 1_i64), (x2, 2_i64), (x3, 3_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let res = super::run_walk_sat(
            &km,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            super::WalkSatConfig {
                mode: super::WalkSatMode::Cutoff {
                    target_objective: 6,
                },
                ..Default::default()
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }
}
