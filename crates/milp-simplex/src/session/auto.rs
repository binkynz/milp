//! Continuous analytical engine dispatch for [`policy::Method::Auto`].
//!
//! Computes a smooth deterministic work-unit cost comparison across Dual simplex, Primal simplex,
//! and Column Sifting using problem dimensions, sparsity, initial feasibility violations, and
//! warm-start basis state without matrix-shape blacklists or hard size cutoffs.

use milp_core::clock;
use milp_core::index::Key as _;

use crate::primal::phase as primal_phase;
use crate::session::driver;
use crate::sifting::working_set;
use crate::{basis as shared_basis, model, policy, session, slot, state};

/// Whether the current solve starts from a fresh cold slack/crash basis or a warm/prior state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BasisWarmth {
    /// Fresh unfactored initial solve without prior basis history.
    Cold,
    /// Warm-loaded basis, hold/resume, or prior solve in the same session.
    Warm,
}

/// Selects the simplex execution engine for the next [`session::Session::solve`] call.
pub(super) fn select_engine(
    model: &model::Model,
    state: &state::State,
    basis: &shared_basis::Basis,
    settings: &policy::SimplexPolicy,
    (continuation, last_engine, terminal_engine, warmth): (
        driver::Continuation,
        session::ActiveEngine,
        session::ActiveEngine,
        BasisWarmth,
    ),
    clock: &mut clock::DetClock,
) -> Result<session::ActiveEngine, session::InvariantError> {
    match settings.dispatch.method {
        policy::Method::Dual => Ok(session::ActiveEngine::Dual),
        policy::Method::Primal => Ok(session::ActiveEngine::Primal),
        policy::Method::Sifting => Ok(session::ActiveEngine::Sifting),
        policy::Method::Auto => {
            if continuation == driver::Continuation::Continuing {
                return Ok(last_engine);
            }
            if settings.dispatch.warm_method == policy::WarmMethod::PreferDualOnWarm
                && warmth == BasisWarmth::Warm
            {
                return Ok(session::ActiveEngine::Dual);
            }
            if basis.inverse().status() == shared_basis::inverse::Status::Factored {
                return select_factored(model, state, basis, terminal_engine, clock);
            }
            select_cold(model, state, basis, settings, clock)
        }
    }
}

/// Dimension- and sparsity-only summary used for `O(1)` cold sifting break-even gating and
/// exact feasibility-blended decision in [`Self::should_sift`].
struct ColdSiftShape {
    m: f64,
    n: f64,
    s_scan: f64,
    r_w: f64,
    col_chain: f64,
    ln_rw: f64,
    lu_op: f64,
    lu_primal_extra: f64,
    price_dir: f64,
    r_out: f64,
    sub_price: f64,
}

impl ColdSiftShape {
    fn from_model(model: &model::Model, sifting: &policy::SiftingPolicy) -> Option<Self> {
        let rows = model.rows();
        let cols = model.columns();
        if rows == 0 || cols == 0 {
            return None;
        }
        let m = f64::from(rows);
        let n = f64::from(cols);
        let nnz = (model.nonzeros() as f64).max(1.0);
        let s_scan = n + nnz;

        let seed = working_set::SeedBuilder::new(rows, cols, sifting.seed_multiplier);
        let w = (seed.target() as f64).max(1.0);
        let r_w = n / w;
        if r_w <= 1.05 {
            return None;
        }

        let avg_row = (nnz / m).max(1.0);
        let avg_col = (nnz / n).max(1.0);
        let ln_rw = r_w.ln().max(0.0);

        let row_press = avg_row / (avg_row + 25.0);
        let col_chain = avg_col / (avg_col + 3.5);
        let b_nnz = m * avg_col;
        let basis_fill = (b_nnz / (b_nnz + 900.0)).powi(2);
        let comp_w = ((r_w - 1.0).max(0.0) / (r_w + 2.5)).powf(1.5);

        let lu_op = 2.5 * avg_col * (1.0 + 0.3 * (m + 2.0).ln());
        let rho = 1.0 + 0.35 * (m + 1.0).ln() + 0.14 * m.sqrt() * col_chain * row_press;
        // Primal sifting Phase I pivots pay `O(m * basis_fill * rho)` FTRAN/BTRAN/edge-weight fill
        // per pivot inside the basis inverse compared to zero-fill dual-feasible subproblems.
        let lu_primal_extra = 0.16 * m * basis_fill * rho;
        let row_term = (0.35 + 0.50 * basis_fill * rho) * avg_row;
        let n_sweep = 0.25 * n * row_press * basis_fill * comp_w;
        let price_dir = (row_term + n_sweep).min(s_scan);
        let r_out = 2.0 + 0.55 * ln_rw;
        let sub_price = price_dir.min(price_dir / r_w + rho * (avg_row / r_w));

        Some(Self {
            m,
            n,
            s_scan,
            r_w,
            col_chain,
            ln_rw,
            lu_op,
            lu_primal_extra,
            price_dir,
            r_out,
            sub_price,
        })
    }

    fn exceeds_break_even_upper_bound(&self, sifting: &policy::SiftingPolicy) -> bool {
        if sifting.setup_overhead + self.r_out <= 0.0 {
            return true;
        }
        let piv_dir_max = self.m * (0.65 + 2.2 * self.col_chain * self.ln_rw + 0.6);
        let est_work_direct_max = (piv_dir_max * (self.lu_op + self.price_dir)) / self.s_scan;
        let piv_sift_min = piv_dir_max * (1.0 + 0.10 * self.ln_rw);
        let est_work_sub_min = (piv_sift_min * (self.lu_op + self.sub_price)) / self.s_scan;
        let denom_min = sifting.setup_overhead + self.r_out + est_work_sub_min;
        denom_min > 0.0 && (est_work_direct_max / denom_min) > sifting.break_even_ratio
    }

    fn should_sift(
        &self,
        sifting: &policy::SiftingPolicy,
        (init_primal, init_dual, nonzero_rest): (u64, u64, u64),
        any_col_steered: bool,
    ) -> bool {
        let p_frac = (init_primal as f64 / self.m).min(1.0);
        let d_frac = (init_dual as f64 / self.n).min(1.0);
        let nz_frac = (nonzero_rest as f64 / self.n).min(1.0);
        // Non-zero excluded structural bounds inject large fixed row activities into `DualSub`,
        // inflating outer rounds and Phase I recovery work smoothly with `(nz_frac)^2`.
        let nz_pen = 1.0 + 3.0 * nz_frac * nz_frac;

        // Smooth feasibility blend: when nearly all primal rows start feasible (`p_frac -> 0`) while
        // dual violations exist (`d_frac > 0`), direct dual with bounded ratio steps converges
        // cleanly at lower pivot cost, whereas increasing primal infeasibilities shifts smoothly back
        // to full pivot pressure with zero step discontinuity across `init_primal`.
        let primal_feas_weight = 1.0 / (1.0 + (p_frac / 0.04).powi(2));
        let dual_viol_weight = d_frac / (d_frac + 1e-3);
        let dual_easy = 1.0 - 0.75 * primal_feas_weight * dual_viol_weight;
        let piv_dir = self.m
            * (0.65 + 2.2 * p_frac * self.col_chain * self.ln_rw + 0.6 * d_frac.sqrt())
            * dual_easy;
        let est_work_direct = (piv_dir * (self.lu_op + self.price_dir)) / self.s_scan;

        let sift_d0_pen = 1.0 / dual_easy;
        // Any steered/free structural column forces the Phase-I basis-fill cost scaling with
        // `p_frac`, while two-sided boxed models only pay `dual_viol_weight`.
        let primal_mode_weight = if any_col_steered {
            1.0
        } else {
            dual_viol_weight
        };
        let p_sq = p_frac * p_frac;
        let phase1_weight = primal_mode_weight * (p_sq / (p_sq + 0.12 * 0.12));
        let primal_sub_penalty = 1.0 + 2.2 * dual_viol_weight.max(phase1_weight);
        let lu_sub = self.lu_op + phase1_weight * self.lu_primal_extra;
        let piv_sift = piv_dir
            * sift_d0_pen
            * primal_sub_penalty
            * nz_pen
            * (1.0 + 0.10 * self.ln_rw + 2.5 * p_frac / self.r_w);
        let est_work_sub = (piv_sift * (lu_sub + self.sub_price)) / self.s_scan;
        let est_work_sift = self.r_out * nz_pen + est_work_sub;
        let denom = sifting.setup_overhead + est_work_sift;
        let req_ratio = sifting.break_even_ratio * (1.0 + phase1_weight);

        denom > 0.0 && (est_work_direct / denom) > req_ratio
    }

    fn should_fallback_to_primal(&self, sifting: &policy::SiftingPolicy) -> bool {
        let piv_dir = self.m * (0.65 + 2.2 * self.col_chain * self.ln_rw);
        let est_work_direct = (piv_dir * (self.lu_op + self.price_dir)) / self.s_scan;
        let piv_primal = piv_dir * 3.2 * (1.0 + 0.10 * self.ln_rw + 2.5 / self.r_w);
        let est_work_sub =
            (piv_primal * (self.lu_op + self.lu_primal_extra + self.sub_price)) / self.s_scan;
        let denom = sifting.setup_overhead + self.r_out + est_work_sub;
        denom > 0.0 && (est_work_direct / denom) > 2.0 * sifting.break_even_ratio
    }
}

/// Evaluates whether an extreme-wide LP benefits from restarting via in-place primal sifting after
/// a `DualSub` structural or numerical bailout rather than diverting straight to direct dual.
pub(crate) fn should_fallback_to_primal_sifting(
    model: &model::Model,
    sifting: &policy::SiftingPolicy,
) -> bool {
    ColdSiftShape::from_model(model, sifting)
        .is_some_and(|shape| shape.should_fallback_to_primal(sifting))
}

/// Reads the entry of `var` in a dense per-variable slice.
fn entry<T: Copy>(
    values: &[T],
    var: slot::Var,
    at: &'static &'static str,
) -> Result<T, session::InvariantError> {
    values
        .get(var.slot())
        .copied()
        .ok_or(session::InvariantError { at })
}

fn select_factored(
    model: &model::Model,
    state: &state::State,
    basis: &shared_basis::Basis,
    terminal_engine: session::ActiveEngine,
    clock: &mut clock::DetClock,
) -> Result<session::ActiveEngine, session::InvariantError> {
    let rows = model.rows();
    let cols = model.columns();
    let vars = state.partition().vars();
    let tolerances = basis.tolerances();
    let primal_tol = tolerances.numerical.feasibility.primal;
    let dual_tol = tolerances.numerical.feasibility.dual;

    let allowance = crate::state::domain::Allowance::Loose(primal_tol);
    let mut primal_infeas: u64 = u64::from(state.moved().has_nonbasics());
    for r_slot in 0..rows {
        let pos = milp_core::index::Key::from_slot(r_slot);
        let basic = state.partition().basic_at(pos)?;
        if primal_phase::classify_variable(model, state, basic, allowance)?
            != primal_phase::ViolateState::Feasible
        {
            primal_infeas = primal_infeas.saturating_add(1);
        }
    }

    let mut dual_infeas: u64 = 0;
    let sides = state.partition().side_slice();
    let reduced = state.price().reduced_slice();
    let domain = state.domain();
    let (fixed, fixed_count) = domain.fixed_bitmap();
    let primals = state.primal().values();
    for v_slot in 0..vars {
        let var = slot::Var::from_slot(v_slot);
        let side = entry(sides, var, &"auto::factored_side")?;
        if side == 0 {
            continue;
        }
        if fixed_count > 0 && fixed.contains(v_slot) {
            continue;
        }
        let d = entry(reduced, var, &"auto::factored_reduced")?;
        let x = entry(primals, var, &"auto::factored_primal")?;
        let viol = if domain.is_free_interior(var, x) {
            d.abs()
        } else {
            -f64::from(side) * d
        };
        if !d.is_finite() || viol > dual_tol {
            dual_infeas = dual_infeas.saturating_add(1);
        }
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::from(rows).saturating_add(u64::from(vars)),
    );

    if primal_infeas == 0 && dual_infeas > 0 {
        return Ok(session::ActiveEngine::Primal);
    }
    if dual_infeas == 0 && primal_infeas > 0 {
        return Ok(session::ActiveEngine::Dual);
    }
    if primal_infeas == 0 && dual_infeas == 0 {
        return Ok(terminal_engine);
    }

    let rows_f = f64::from(rows) + 1.0;
    let cols_f = f64::from(cols) + 1.0;
    let s_dual = (1.0 + dual_infeas as f64) * (1.0 + rows_f / cols_f);
    let s_primal = (1.0 + primal_infeas as f64) * (1.0 + cols_f / rows_f);
    Ok(if s_primal < s_dual {
        session::ActiveEngine::Primal
    } else {
        session::ActiveEngine::Dual
    })
}

fn select_cold(
    model: &model::Model,
    state: &state::State,
    basis: &shared_basis::Basis,
    settings: &policy::SimplexPolicy,
    clock: &mut clock::DetClock,
) -> Result<session::ActiveEngine, session::InvariantError> {
    let Some(sift_shape) = ColdSiftShape::from_model(model, &settings.sifting)
        .filter(|shape| shape.exceeds_break_even_upper_bound(&settings.sifting))
    else {
        return Ok(session::ActiveEngine::Dual);
    };

    let rows = model.rows();
    let cols = model.columns();
    let dual_tol = basis.tolerances().numerical.feasibility.dual;

    let mut init_primal: u64 = 0;
    for r_slot in 0..rows {
        let row_id = milp_core::index::Key::from_slot(r_slot);
        let var = slot::Var::from_slot(cols.saturating_add(r_slot));
        if state.partition().is_basic(var)? {
            let range = model.ranges().get(row_id).ok_or(session::InvariantError {
                at: &"auto::cold_range",
            })?;
            let bounds = range.bounds();
            let st = range.steering();
            if (!st.lower.is_steering() && bounds.lower() > 0)
                || (!st.upper.is_steering() && bounds.upper() < 0)
            {
                init_primal = init_primal.saturating_add(1);
            }
        }
    }

    let mut init_dual: u64 = 0;
    let mut nonzero_rest: u64 = 0;
    let mut any_col_steered = false;
    let sides = state.partition().side_slice();
    for c_slot in 0..cols {
        let var = slot::Var::from_slot(c_slot);
        let steering = model.steering_of(var);
        if steering.any() {
            any_col_steered = true;
        }
        let side = entry(sides, var, &"auto::cold_side")?;
        if side == 0 {
            continue;
        }
        let is_free = steering.lower.is_steering() && steering.upper.is_steering();
        if !is_free {
            let bounds = state.domain().bounds(var)?;
            let rest_val = if side > 0 {
                if steering.lower.is_steering() {
                    0
                } else {
                    bounds.lower()
                }
            } else if steering.upper.is_steering() {
                0
            } else {
                bounds.upper()
            };
            if rest_val != 0 {
                nonzero_rest = nonzero_rest.saturating_add(1);
            }
        }
        let cost = state.costs().working(var)?;
        let viol = if is_free {
            cost.abs()
        } else {
            -f64::from(side) * cost
        };
        if viol > dual_tol {
            init_dual = init_dual.saturating_add(1);
        }
    }

    clock.record(
        clock::CounterFamily::Scan,
        u64::from(rows).saturating_add(u64::from(cols)),
    );

    Ok(
        if sift_shape.should_sift(
            &settings.sifting,
            (init_primal, init_dual, nonzero_rest),
            any_col_steered,
        ) {
            session::ActiveEngine::Sifting
        } else {
            session::ActiveEngine::Dual
        },
    )
}

/// Evaluates the `O(1)` upper bound guarding cold sifting candidate scans and direct wide
/// primal complement retries.
pub(super) fn exceeds_sift_upper_bound(
    model: &model::Model,
    sifting: &policy::SiftingPolicy,
) -> bool {
    ColdSiftShape::from_model(model, sifting)
        .is_some_and(|shape| shape.exceeds_break_even_upper_bound(sifting))
}

#[cfg(test)]
pub(crate) mod tests {
    use crate::{model, policy};

    /// Evaluates the `O(1)` upper bound guarding cold sifting candidate scans.
    pub(crate) fn can_sift_cold_upper_bound(
        model: &model::Model,
        settings: &policy::SimplexPolicy,
    ) -> bool {
        super::exceeds_sift_upper_bound(model, &settings.sifting)
    }

    /// Evaluates whether `EstWorkDirect / (setup_overhead + EstWorkSift) > break_even_ratio` in
    /// normalized full-scan work units (`S_scan = n + nnz`), with zero hard dimension cutoffs.
    pub(crate) fn should_sift_cold(
        model: &model::Model,
        settings: &policy::SimplexPolicy,
        (init_primal, init_dual): (u64, u64),
    ) -> bool {
        should_sift_cold_with_nonzero(model, settings, (init_primal, init_dual, 0))
    }

    /// Evaluates [`should_sift_cold`] with an explicit count of non-zero nonbasic structural bounds.
    pub(crate) fn should_sift_cold_with_nonzero(
        model: &model::Model,
        settings: &policy::SimplexPolicy,
        counts: (u64, u64, u64),
    ) -> bool {
        super::ColdSiftShape::from_model(model, &settings.sifting)
            .is_some_and(|shape| shape.should_sift(&settings.sifting, counts, false))
    }

    /// Evaluates [`should_sift_cold`] when structural steering disqualifies `DualSub`.
    pub(crate) fn should_sift_cold_steered(
        model: &model::Model,
        settings: &policy::SimplexPolicy,
        counts: (u64, u64, u64),
    ) -> bool {
        super::ColdSiftShape::from_model(model, &settings.sifting)
            .is_some_and(|shape| shape.should_sift(&settings.sifting, counts, true))
    }
}
