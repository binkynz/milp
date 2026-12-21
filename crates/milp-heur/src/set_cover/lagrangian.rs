//! Dual-greedy multiplier initialization and Lagrangian reduced-cost updates for set cover.

use std::collections::BTreeSet;

use milp_core::clock;

use super::{cover_model, greedy};

pub(super) fn initialize_multipliers(model: &cover_model::CoverModel) -> (Vec<f64>, Vec<f64>) {
    let m_cov = model.cover_rows.len();
    let m_pack = model.pack_rows.len();
    let mut lambda = vec![0.0_f64; m_cov];
    let mu = vec![0.0_f64; m_pack];

    // Balas-Carrera dual-greedy initialization (tightest rows first).
    let mut rem_c: Vec<f64> = model.costs.iter().map(|&c| c.max(0.0)).collect();
    let mut row_order: Vec<usize> = (0..m_cov).collect();
    row_order.sort_by(|&a, &b| {
        let la = model.cover_rows.get(a).map_or(0, |r| r.terms.len());
        let lb = model.cover_rows.get(b).map_or(0, |r| r.terms.len());
        la.cmp(&lb).then_with(|| a.cmp(&b))
    });
    for r_idx in row_order {
        let Some(r_spec) = model.cover_rows.get(r_idx) else {
            continue;
        };
        let mut min_u = f64::INFINITY;
        for &t in &r_spec.terms {
            if !t.sense_one || t.weight <= 0 {
                continue;
            }
            let c_rem = rem_c.get(t.col).copied().unwrap_or(0.0);
            let deg = (model
                .col_cover_rows
                .get(t.col)
                .map_or(1_usize, Vec::len)
                .max(1)) as f64;
            let ratio = c_rem / ((t.weight as f64) * deg);
            if ratio < min_u {
                min_u = ratio;
            }
        }
        if min_u.is_finite() && min_u > 0.0 {
            if let Some(lslot) = lambda.get_mut(r_idx) {
                *lslot = min_u;
            }
            for &t in &r_spec.terms {
                if t.sense_one
                    && let Some(rslot) = rem_c.get_mut(t.col)
                {
                    *rslot = (*rslot - min_u * (t.weight as f64)).max(0.0);
                }
            }
        }
    }

    (lambda, mu)
}

pub(super) fn compute_reduced_costs(
    model: &cover_model::CoverModel,
    lambda: &[f64],
    mu: &[f64],
    rc_out: &mut [f64],
    frame: &mut clock::ClockFrame<'_>,
) {
    let mut ops = 0_u64;
    for (col, slot) in rc_out.iter_mut().enumerate() {
        let mut rc = model.costs.get(col).copied().unwrap_or(0.0);
        if let Some(c_adj) = model.col_cover_rows.get(col) {
            ops = ops.saturating_add(u64::try_from(c_adj.len()).unwrap_or(0));
            for &occ in c_adj {
                let lam = lambda.get(occ.row).copied().unwrap_or(0.0);
                if occ.sense_one {
                    rc -= (occ.weight as f64) * lam;
                } else {
                    rc += (occ.weight as f64) * lam;
                }
            }
        }
        if let Some(p_adj) = model.col_pack_rows.get(col) {
            ops = ops.saturating_add(u64::try_from(p_adj.len()).unwrap_or(0));
            for &(p_idx, weight) in p_adj {
                rc += (weight as f64) * mu.get(p_idx).copied().unwrap_or(0.0);
            }
        }
        *slot = rc;
    }
    frame.record(
        clock::CounterFamily::Scan,
        ops.saturating_add(u64::try_from(rc_out.len()).unwrap_or(0))
            .div_ceil(8)
            .max(1),
    );
}

pub(super) fn lagrangian_lb(
    model: &cover_model::CoverModel,
    lambda: &[f64],
    mu: &[f64],
    rc_buf: &mut [f64],
    frame: &mut clock::ClockFrame<'_>,
) -> f64 {
    compute_reduced_costs(model, lambda, mu, rc_buf, frame);
    let mut z_l = 0.0_f64;
    let mut ops = 0_u64;
    for (i, r) in model.cover_rows.iter().enumerate() {
        let mut neg_sum = 0_i128;
        ops = ops.saturating_add(u64::try_from(r.terms.len().saturating_add(1)).unwrap_or(1));
        for &t in &r.terms {
            if !t.sense_one {
                neg_sum = neg_sum.saturating_add(i128::from(t.weight));
            }
        }
        let eff_rhs = (i128::from(r.rhs).saturating_sub(neg_sum)) as f64;
        z_l += lambda.get(i).copied().unwrap_or(0.0) * eff_rhs;
    }
    ops = ops.saturating_add(
        u64::try_from(model.pack_rows.len().saturating_add(rc_buf.len())).unwrap_or(0),
    );
    frame.record(clock::CounterFamily::Scan, ops.div_ceil(8).max(1));
    for (p, pr) in model.pack_rows.iter().enumerate() {
        z_l -= mu.get(p).copied().unwrap_or(0.0) * (pr.cap as f64);
    }
    for &r_c in rc_buf.iter() {
        if r_c < 0.0 {
            z_l += r_c;
        }
    }

    z_l
}

pub(super) fn run_lagrangian_cover_search(
    model: &cover_model::CoverModel,
    rng: &mut clock::DeterministicRng,
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&clock::CancelToken>,
) -> Vec<greedy::CoverSolution> {
    let n_cov = model.cover_cols.len();
    let m_cov = model.cover_rows.len();
    let m_pack = model.pack_rows.len();

    let mut seen = BTreeSet::new();
    let mut pool: Vec<greedy::CoverSolution> = Vec::new();
    let mut best_ub: Option<f64> = None;

    let mut record_sol = |sol: greedy::CoverSolution,
                          pool: &mut Vec<greedy::CoverSolution>,
                          ub: &mut Option<f64>| {
        if sol.cover_violations == 0 && sol.pack_violations == 0 {
            *ub = Some(ub.map_or(sol.orig_obj, |b| b.min(sol.orig_obj)));
        }
        if seen.insert(sol.selected.clone()) {
            pool.push(sol);
            pool.sort_by(|a, b| {
                a.cover_violations
                    .cmp(&b.cover_violations)
                    .then_with(|| a.pack_violations.cmp(&b.pack_violations))
                    .then_with(|| a.orig_obj.total_cmp(&b.orig_obj))
                    .then_with(|| a.selected.cmp(&b.selected))
            });
        }
    };

    let (mut lambda, mut mu) = initialize_multipliers(model);
    let init_mult_ops = model
        .cover_rows
        .iter()
        .map(|r| r.terms.len().max(1))
        .sum::<usize>()
        .saturating_mul(2)
        .saturating_add(model.cover_rows.len().saturating_mul(4));
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(init_mult_ops.div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut rc = model.costs.clone();
    let has_dual_guidance = model
        .cover_row_duals
        .iter()
        .chain(&model.pack_row_duals)
        .any(|&d| d > 1e-9);
    let row_weights: Option<Vec<f64>> = has_dual_guidance.then(|| {
        let (sum_d, cnt_d) = model
            .cover_row_duals
            .iter()
            .filter(|&&d| d > 1e-9)
            .fold((0.0_f64, 0_usize), |(s, c), &d| (s + d, c + 1));
        let mean_dual = if cnt_d > 0 {
            (sum_d / (cnt_d as f64)).max(1e-6)
        } else {
            1.0
        };
        model
            .cover_row_duals
            .iter()
            .map(|&d| (1.0 + (d / mean_dual)).clamp(1.0, 16.0))
            .collect()
    });

    let sol0 = greedy::run_greedy_and_prune(model, &rc, row_weights.as_deref(), frame, cancel);
    record_sol(sol0, &mut pool, &mut best_ub);

    if has_dual_guidance && !frame.is_expired() && !clock::CancelToken::any_cancelled(cancel) {
        let mut lp_rc = vec![0.0_f64; n_cov];
        compute_reduced_costs(
            model,
            &model.cover_row_duals,
            &model.pack_row_duals,
            &mut lp_rc,
            frame,
        );
        let sol_lp =
            greedy::run_greedy_and_prune(model, &lp_rc, row_weights.as_deref(), frame, cancel);
        record_sol(sol_lp, &mut pool, &mut best_ub);

        let z_bc = lagrangian_lb(model, &lambda, &mu, &mut rc, frame);
        let z_lp = lagrangian_lb(
            model,
            &model.cover_row_duals,
            &model.pack_row_duals,
            &mut lp_rc,
            frame,
        );
        if z_lp > z_bc {
            lambda.clone_from(&model.cover_row_duals);
            mu.clone_from(&model.pack_row_duals);
        }
    }

    let cost_scale = model.costs.iter().map(|c| c.abs()).fold(1.0_f64, f64::max);
    let mut best_lb = f64::NEG_INFINITY;
    let mut best_lambda = lambda.clone();
    let mut best_mu = mu.clone();
    let mut step_scale = 1.0_f64;
    let mut no_lb_improve = 0_usize;

    let mut cov_grad = vec![0.0_f64; m_cov];
    let mut pack_grad = vec![0.0_f64; m_pack];
    let mut last_greedy_sub = frame.elapsed_sub_ticks();
    let mut greedy_cooldown_sub = clock::DetClock::work_units_to_sub_ticks(
        u64::try_from(n_cov.saturating_add(m_cov).saturating_add(m_pack))
            .unwrap_or(1)
            .saturating_mul(2)
            .max(16),
    );

    for step in 0_usize.. {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        compute_reduced_costs(model, &lambda, &mu, &mut rc, frame);

        let mut z_l = 0.0_f64;
        for (i, r) in model.cover_rows.iter().enumerate() {
            let mut neg_sum = 0_i128;
            for &t in &r.terms {
                if !t.sense_one {
                    neg_sum = neg_sum.saturating_add(i128::from(t.weight));
                }
            }
            let eff_rhs = (i128::from(r.rhs).saturating_sub(neg_sum)) as f64;
            z_l += lambda.get(i).copied().unwrap_or(0.0) * eff_rhs;
            if let Some(slot) = cov_grad.get_mut(i) {
                *slot = eff_rhs;
            }
        }
        for (p, pr) in model.pack_rows.iter().enumerate() {
            let cap_f = pr.cap as f64;
            z_l -= mu.get(p).copied().unwrap_or(0.0) * cap_f;
            if let Some(slot) = pack_grad.get_mut(p) {
                *slot = -cap_f;
            }
        }
        for (col, &r_c) in rc.iter().enumerate() {
            if r_c < 0.0 {
                z_l += r_c;
                if let Some(c_adj) = model.col_cover_rows.get(col) {
                    for &occ in c_adj {
                        if let Some(g) = cov_grad.get_mut(occ.row) {
                            if occ.sense_one {
                                *g -= occ.weight as f64;
                            } else {
                                *g += occ.weight as f64;
                            }
                        }
                    }
                }
                if let Some(p_adj) = model.col_pack_rows.get(col) {
                    for &(p_idx, weight) in p_adj {
                        if let Some(g) = pack_grad.get_mut(p_idx) {
                            *g += weight as f64;
                        }
                    }
                }
            }
        }
        frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(n_cov.saturating_add(m_cov).saturating_add(m_pack)).unwrap_or(1),
        );

        let improved_lb = z_l > best_lb + 1e-6 * (1.0 + best_lb.abs());
        if improved_lb {
            best_lb = z_l;
            best_lambda.clone_from(&lambda);
            best_mu.clone_from(&mu);
            no_lb_improve = 0;
        } else {
            no_lb_improve = no_lb_improve.saturating_add(1);
            if no_lb_improve >= 8 {
                step_scale *= 0.5;
                no_lb_improve = 0;
                if step_scale <= 1e-4 {
                    break;
                }
            }
        }

        let greedy_due = step == 0
            || improved_lb
            || frame.elapsed_sub_ticks().saturating_sub(last_greedy_sub) >= greedy_cooldown_sub;
        if greedy_due {
            let t0 = frame.elapsed_sub_ticks();
            let sol =
                greedy::run_greedy_and_prune(model, &rc, row_weights.as_deref(), frame, cancel);
            let greedy_cost = frame.elapsed_sub_ticks().saturating_sub(t0);
            greedy_cooldown_sub = greedy_cost.saturating_mul(2).max(1);
            last_greedy_sub = frame.elapsed_sub_ticks();
            record_sol(sol, &mut pool, &mut best_ub);
        }

        let norm2: f64 = cov_grad
            .iter()
            .zip(&lambda)
            .map(|(&g, &l)| if g < 0.0 && l <= 0.0 { 0.0 } else { g * g })
            .sum::<f64>()
            + pack_grad
                .iter()
                .zip(&mu)
                .map(|(&g, &m)| if g < 0.0 && m <= 0.0 { 0.0 } else { g * g })
                .sum::<f64>();
        if norm2 <= 1e-12 {
            break;
        }
        let target_gap = best_ub
            .map(|ub| (ub - z_l).max(cost_scale.max(1.0)))
            .unwrap_or_else(|| {
                if cost_scale.is_finite() {
                    cost_scale.max(1.0)
                } else {
                    1.0
                }
            });
        let alpha = (step_scale * target_gap / norm2).min(cost_scale * 4.0);
        for (l, &g) in lambda.iter_mut().zip(&cov_grad) {
            *l = (*l + alpha * g).max(0.0);
        }
        for (m, &g) in mu.iter_mut().zip(&pack_grad) {
            *m = (*m + alpha * g).max(0.0);
        }
    }

    let pert_wu = u64::try_from(n_cov.saturating_add(m_cov).saturating_add(m_pack))
        .unwrap_or(1)
        .saturating_mul(64)
        .max(256);
    let pert_budget_sub = clock::DetClock::work_units_to_sub_ticks(pert_wu);
    let mut pert_frame = frame.push_frame_sub_ticks(pert_budget_sub);
    let mut pert_rc = vec![0.0_f64; n_cov];
    for _ in 0_usize.. {
        if pert_frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let prev_len = pool.len();
        compute_reduced_costs(model, &best_lambda, &best_mu, &mut pert_rc, &mut pert_frame);
        for slot in &mut pert_rc {
            let jit = 0.9 + 0.2 * rng.next_f64();
            *slot *= jit;
        }
        pert_frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(n_cov.div_ceil(8).max(1)).unwrap_or(1),
        );
        let sol = greedy::run_greedy_and_prune(
            model,
            &pert_rc,
            row_weights.as_deref(),
            &mut pert_frame,
            cancel,
        );
        record_sol(sol, &mut pool, &mut best_ub);
        if pool.len() == prev_len && best_ub.is_some() {
            break;
        }
    }
    let _ = pert_frame.finish();

    pool
}
