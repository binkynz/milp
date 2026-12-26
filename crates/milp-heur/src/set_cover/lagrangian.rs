//! Dual-greedy multiplier initialization and Lagrangian reduced-cost updates for set cover.

use std::collections::BTreeSet;

use milp_core::clock;

use super::{cover_model, greedy};

fn initialize_multipliers(model: &cover_model::CoverModel) -> (Vec<f64>, Vec<f64>) {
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

fn compute_reduced_costs(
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

fn lagrangian_lb(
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
        ops = ops.saturating_add(u64::try_from(r.terms.len().saturating_add(1)).unwrap_or(1));
        z_l += lambda.get(i).copied().unwrap_or(0.0) * effective_rhs(r);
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

/// Right-hand side of a cover row once its complemented terms count as constants.
fn effective_rhs(row: &cover_model::CoverRow) -> f64 {
    i128::from(row.rhs).saturating_sub(row.complemented_weight()) as f64
}

/// Runs greedy covers along a subgradient ascent and then on jittered costs around its best
/// multipliers. Returns the distinct solutions, best first.
pub(super) fn run_lagrangian_cover_search(
    model: &cover_model::CoverModel,
    rng: &mut clock::DeterministicRng,
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&clock::CancelToken>,
) -> Vec<greedy::CoverSolution> {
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

    let mut search = CoverSearch {
        model,
        row_weights: dual_row_weights(model),
        cancel,
        pool: SolutionPool::default(),
    };
    search.run_greedy(&model.costs, frame);
    if search.row_weights.is_some() && !search.is_stopped(frame) {
        search.try_lp_duals(&mut lambda, &mut mu, frame);
    }
    let best = search.ascend(lambda, mu, frame);
    search.perturb(&best, rng, frame);

    search.pool.solutions
}

/// Greedy row weights that favor rows with a large LP dual; `None` without any positive dual.
fn dual_row_weights(model: &cover_model::CoverModel) -> Option<Vec<f64>> {
    model
        .cover_row_duals
        .iter()
        .chain(&model.pack_row_duals)
        .any(|&d| d > 1e-9)
        .then(|| {
            let (sum, count) = model
                .cover_row_duals
                .iter()
                .filter(|&&d| d > 1e-9)
                .fold((0.0_f64, 0_usize), |(s, c), &d| (s + d, c + 1));
            let mean_dual = if count > 0 {
                (sum / (count as f64)).max(1e-6)
            } else {
                1.0
            };
            model
                .cover_row_duals
                .iter()
                .map(|&d| (1.0 + (d / mean_dual)).clamp(1.0, 16.0))
                .collect()
        })
}

/// Distinct greedy solutions, fewest violations and then cheapest first.
#[derive(Default)]
struct SolutionPool {
    seen: BTreeSet<Vec<bool>>,
    solutions: Vec<greedy::CoverSolution>,
    /// Cost of the cheapest feasible solution.
    best_ub: Option<f64>,
}

impl SolutionPool {
    fn record(&mut self, sol: greedy::CoverSolution) {
        if sol.cover_violations == 0 && sol.pack_violations == 0 {
            self.best_ub = Some(self.best_ub.map_or(sol.orig_obj, |b| b.min(sol.orig_obj)));
        }
        if !self.seen.insert(sol.selected.clone()) {
            return;
        }
        self.solutions.push(sol);
        self.solutions.sort_by(|a, b| {
            a.cover_violations
                .cmp(&b.cover_violations)
                .then_with(|| a.pack_violations.cmp(&b.pack_violations))
                .then_with(|| a.orig_obj.total_cmp(&b.orig_obj))
                .then_with(|| a.selected.cmp(&b.selected))
        });
    }
}

/// Multipliers with the best Lagrangian bound of an ascent, and its step size.
struct BestBound {
    value: f64,
    lambda: Vec<f64>,
    mu: Vec<f64>,
    step_scale: f64,
    /// Steps since the bound or the step size last changed.
    stalled: usize,
}

impl BestBound {
    /// Notes the bound at `lambda` and `mu` and halves the step size after eight steps without a
    /// better one. Returns `true` on an improvement.
    fn observe(&mut self, bound: f64, lambda: &Vec<f64>, mu: &Vec<f64>) -> bool {
        if bound > self.value + 1e-6 * (1.0 + self.value.abs()) {
            self.value = bound;
            self.lambda.clone_from(lambda);
            self.mu.clone_from(mu);
            self.stalled = 0;
            return true;
        }
        self.stalled = self.stalled.saturating_add(1);
        if self.stalled >= 8 {
            self.step_scale *= 0.5;
            self.stalled = 0;
        }

        false
    }
}

struct CoverSearch<'a> {
    model: &'a cover_model::CoverModel,
    row_weights: Option<Vec<f64>>,
    cancel: Option<&'a clock::CancelToken>,
    pool: SolutionPool,
}

impl CoverSearch<'_> {
    fn is_stopped(&self, frame: &clock::ClockFrame<'_>) -> bool {
        frame.is_expired() || clock::CancelToken::any_cancelled(self.cancel)
    }

    /// Rows and columns of the cover model.
    fn size(&self) -> usize {
        self.model
            .cover_cols
            .len()
            .saturating_add(self.model.cover_rows.len())
            .saturating_add(self.model.pack_rows.len())
    }

    fn run_greedy(&mut self, rc: &[f64], frame: &mut clock::ClockFrame<'_>) {
        let weights = self.row_weights.as_deref();
        let sol = greedy::run_greedy_and_prune(self.model, rc, weights, frame, self.cancel);
        self.pool.record(sol);
    }

    /// Runs a greedy cover on the reduced costs of the LP duals, and starts the ascent from those
    /// duals if they give the better bound.
    fn try_lp_duals(
        &mut self,
        lambda: &mut Vec<f64>,
        mu: &mut Vec<f64>,
        frame: &mut clock::ClockFrame<'_>,
    ) {
        let model = self.model;
        let (cover_duals, pack_duals) = (&model.cover_row_duals, &model.pack_row_duals);
        let mut rc = vec![0.0_f64; model.cover_cols.len()];
        compute_reduced_costs(model, cover_duals, pack_duals, &mut rc, frame);
        self.run_greedy(&rc, frame);

        let start_bound = lagrangian_lb(model, lambda, mu, &mut rc, frame);
        let dual_bound = lagrangian_lb(model, cover_duals, pack_duals, &mut rc, frame);
        if dual_bound > start_bound {
            lambda.clone_from(cover_duals);
            mu.clone_from(pack_duals);
        }
    }

    /// Subgradient ascent on the Lagrangian bound, with a greedy cover at every improvement and
    /// whenever twice the work of the last one has passed.
    fn ascend(
        &mut self,
        mut lambda: Vec<f64>,
        mut mu: Vec<f64>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> BestBound {
        let model = self.model;
        let size = u64::try_from(self.size()).unwrap_or(1);
        let cost_scale = model.costs.iter().map(|c| c.abs()).fold(1.0_f64, f64::max);
        let mut best = BestBound {
            value: f64::NEG_INFINITY,
            lambda: lambda.clone(),
            mu: mu.clone(),
            step_scale: 1.0,
            stalled: 0,
        };
        let mut rc = vec![0.0_f64; model.cover_cols.len()];
        let mut cov_grad = vec![0.0_f64; model.cover_rows.len()];
        let mut pack_grad = vec![0.0_f64; model.pack_rows.len()];
        let mut last_greedy_sub = frame.elapsed_sub_ticks();
        let mut greedy_cooldown_sub =
            clock::DetClock::work_units_to_sub_ticks(size.saturating_mul(2).max(16));

        for step in 0_usize.. {
            if self.is_stopped(frame) {
                break;
            }
            compute_reduced_costs(model, &lambda, &mu, &mut rc, frame);
            let bound = bound_and_gradient(model, &lambda, &mu, &rc, &mut cov_grad, &mut pack_grad);
            frame.record(clock::CounterFamily::Polish, size);

            let improved = best.observe(bound, &lambda, &mu);
            if best.step_scale <= 1e-4 {
                break;
            }
            let begun = frame.elapsed_sub_ticks();
            if step == 0 || improved || begun.saturating_sub(last_greedy_sub) >= greedy_cooldown_sub
            {
                self.run_greedy(&rc, frame);
                last_greedy_sub = frame.elapsed_sub_ticks();
                greedy_cooldown_sub = last_greedy_sub
                    .saturating_sub(begun)
                    .saturating_mul(2)
                    .max(1);
            }

            let norm2 = projected_norm2(&cov_grad, &lambda) + projected_norm2(&pack_grad, &mu);
            if norm2 <= 1e-12 {
                break;
            }
            let least_gap = cost_scale.max(1.0);
            let target_gap = match self.pool.best_ub {
                Some(ub) => (ub - bound).max(least_gap),
                None if cost_scale.is_finite() => least_gap,
                None => 1.0,
            };
            let alpha = (best.step_scale * target_gap / norm2).min(cost_scale * 4.0);
            step_along(&mut lambda, &cov_grad, alpha);
            step_along(&mut mu, &pack_grad, alpha);
        }

        best
    }

    /// Runs greedy covers on jittered reduced costs of the best multipliers until one adds nothing
    /// new to a pool with a feasible solution.
    fn perturb(
        &mut self,
        best: &BestBound,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) {
        let model = self.model;
        let n_cov = model.cover_cols.len();
        let budget_wu = u64::try_from(self.size())
            .unwrap_or(1)
            .saturating_mul(64)
            .max(256);
        let mut frame =
            frame.push_frame_sub_ticks(clock::DetClock::work_units_to_sub_ticks(budget_wu));
        let mut rc = vec![0.0_f64; n_cov];
        while !self.is_stopped(&frame) {
            let known = self.pool.solutions.len();
            compute_reduced_costs(model, &best.lambda, &best.mu, &mut rc, &mut frame);
            for slot in &mut rc {
                *slot *= 0.9 + 0.2 * rng.next_f64();
            }
            frame.record(
                clock::CounterFamily::Polish,
                u64::try_from(n_cov.div_ceil(8).max(1)).unwrap_or(1),
            );
            self.run_greedy(&rc, &mut frame);
            if self.pool.solutions.len() == known && self.pool.best_ub.is_some() {
                break;
            }
        }
        let _ = frame.finish();
    }
}

/// Lagrangian bound at the multipliers whose reduced costs are `rc`, and its subgradient.
fn bound_and_gradient(
    model: &cover_model::CoverModel,
    lambda: &[f64],
    mu: &[f64],
    rc: &[f64],
    cov_grad: &mut [f64],
    pack_grad: &mut [f64],
) -> f64 {
    let mut bound = 0.0_f64;
    for (i, (row, grad)) in model.cover_rows.iter().zip(cov_grad.iter_mut()).enumerate() {
        *grad = effective_rhs(row);
        bound += lambda.get(i).copied().unwrap_or(0.0) * *grad;
    }
    for (p, (row, grad)) in model.pack_rows.iter().zip(pack_grad.iter_mut()).enumerate() {
        let cap = row.cap as f64;
        bound -= mu.get(p).copied().unwrap_or(0.0) * cap;
        *grad = -cap;
    }
    for (col, &r_c) in rc.iter().enumerate() {
        if r_c >= 0.0 || r_c.is_nan() {
            continue;
        }
        bound += r_c;
        for occ in model.cover_occurrences(col) {
            if let Some(grad) = cov_grad.get_mut(occ.row) {
                *grad -= occ.signed_weight() as f64;
            }
        }
        for &(p_idx, weight) in model.pack_occurrences(col) {
            if let Some(grad) = pack_grad.get_mut(p_idx) {
                *grad += weight as f64;
            }
        }
    }

    bound
}

/// Squared norm of the gradient without the components that push a zero multiplier below zero.
fn projected_norm2(grad: &[f64], multipliers: &[f64]) -> f64 {
    grad.iter()
        .zip(multipliers)
        .map(|(&g, &m)| if g < 0.0 && m <= 0.0 { 0.0 } else { g * g })
        .sum()
}

fn step_along(multipliers: &mut [f64], grad: &[f64], alpha: f64) {
    for (m, &g) in multipliers.iter_mut().zip(grad) {
        *m = (*m + alpha * g).max(0.0);
    }
}
