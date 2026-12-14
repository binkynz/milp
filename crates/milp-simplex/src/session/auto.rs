//! Continuous analytical engine dispatch for [`policy::Method::Auto`].
//!
//! Computes a smooth deterministic work-unit cost comparison across Dual simplex, Primal simplex,
//! and Column Sifting using problem dimensions, sparsity, initial feasibility violations, and
//! warm-start basis state without matrix-shape blacklists or hard size cutoffs.

use milp_core::clock;

use crate::index::Key as _;
use crate::primal::phase as primal_phase;
use crate::session::solve::run as solve_run;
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
pub(crate) fn select_engine(
    model: &model::Model,
    state: &state::State,
    basis: &shared_basis::Basis,
    settings: &policy::SimplexPolicy,
    (continuation, last_engine, terminal_engine, warmth): (
        solve_run::Continuation,
        session::ActiveEngine,
        session::ActiveEngine,
        BasisWarmth,
    ),
    clock: &mut clock::DetClock,
) -> Result<session::ActiveEngine, session::InvariantError> {
    match settings.method {
        policy::Method::Dual => Ok(session::ActiveEngine::Dual),
        policy::Method::Primal => Ok(session::ActiveEngine::Primal),
        policy::Method::Sifting => Ok(session::ActiveEngine::Sifting),
        policy::Method::Auto => {
            if continuation == solve_run::Continuation::Continuing {
                return Ok(last_engine);
            }
            if settings.warm_method == policy::WarmMethod::PreferDualOnWarm
                && warmth == BasisWarmth::Warm
            {
                return Ok(session::ActiveEngine::Dual);
            }
            if basis.inverse().status() == shared_basis::inverse::Status::Factored {
                return select_factored(model, state, basis, terminal_engine, clock);
            }
            Ok(select_cold(model, state, basis, settings, clock))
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
    price_dir: f64,
    r_out: f64,
    sub_price: f64,
}

impl ColdSiftShape {
    fn from_model(model: &model::Model, settings: &policy::SimplexPolicy) -> Option<Self> {
        let rows = model.rows();
        let cols = model.columns();
        if rows == 0 || cols == 0 {
            return None;
        }
        let m = f64::from(rows);
        let n = f64::from(cols);
        let nnz = (model.nonzeros() as f64).max(1.0);
        let s_scan = n + nnz;

        let seed = working_set::SeedBuilder::new(rows, cols, settings.sifting.seed_multiplier);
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
            price_dir,
            r_out,
            sub_price,
        })
    }

    fn exceeds_break_even_upper_bound(&self, settings: &policy::SimplexPolicy) -> bool {
        if settings.sifting.setup_overhead + self.r_out <= 0.0 {
            return true;
        }
        let piv_dir_max = self.m * (0.65 + 2.2 * self.col_chain * self.ln_rw + 0.6);
        let est_work_direct_max = (piv_dir_max * (self.lu_op + self.price_dir)) / self.s_scan;
        let piv_sift_min = piv_dir_max * (1.0 + 0.10 * self.ln_rw);
        let est_work_sub_min = (piv_sift_min * (self.lu_op + self.sub_price)) / self.s_scan;
        let denom_min = settings.sifting.setup_overhead + self.r_out + est_work_sub_min;
        denom_min > 0.0 && (est_work_direct_max / denom_min) > settings.sifting.break_even_ratio
    }

    fn should_sift(
        &self,
        settings: &policy::SimplexPolicy,
        (init_primal, init_dual): (u64, u64),
    ) -> bool {
        let p_frac = (init_primal as f64 / self.m).min(1.0);
        let d_frac = (init_dual as f64 / self.n).min(1.0);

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
        let piv_sift = piv_dir * sift_d0_pen * (1.0 + 0.10 * self.ln_rw + 2.5 * p_frac / self.r_w);
        let est_work_sub = (piv_sift * (self.lu_op + self.sub_price)) / self.s_scan;
        let est_work_sift = self.r_out + est_work_sub;
        let denom = settings.sifting.setup_overhead + est_work_sift;

        denom > 0.0 && (est_work_direct / denom) > settings.sifting.break_even_ratio
    }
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
        let pos = crate::index::Key::from_slot(r_slot);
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
        let side = sides.get(v_slot as usize).copied().unwrap_or(0);
        if side == 0 {
            continue;
        }
        if fixed_count > 0 && fixed.contains(v_slot) {
            continue;
        }
        let var = slot::Var::from_slot(v_slot);
        let d = reduced.get(v_slot as usize).copied().unwrap_or(0.0);
        let x = primals.get(v_slot as usize).copied().unwrap_or(0.0);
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
) -> session::ActiveEngine {
    let sift_shape = ColdSiftShape::from_model(model, settings)
        .filter(|shape| shape.exceeds_break_even_upper_bound(settings));
    let may_primal = tall_primal_favored(model);
    if sift_shape.is_none() && !may_primal {
        return session::ActiveEngine::Dual;
    }

    let rows = model.rows();
    let cols = model.columns();
    let dual_tol = basis.tolerances().numerical.feasibility.dual;

    let mut init_primal: u64 = 0;
    for r_slot in 0..rows {
        let row_id = crate::index::Key::from_slot(r_slot);
        let var = slot::Var::from_slot(cols.saturating_add(r_slot));
        if state.partition().is_basic(var).unwrap_or(false)
            && let Some(range) = model.ranges().get(row_id)
        {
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
    let sides = state.partition().side_slice();
    for c_slot in 0..cols {
        let side = sides.get(c_slot as usize).copied().unwrap_or(1);
        if side == 0 {
            continue;
        }
        let var = slot::Var::from_slot(c_slot);
        let cost = state.costs().working(var).unwrap_or(0.0);
        let steering = model.steering_of(var);
        let viol = if steering.lower.is_steering() && steering.upper.is_steering() {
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

    if sift_shape.is_some_and(|shape| shape.should_sift(settings, (init_primal, init_dual))) {
        return session::ActiveEngine::Sifting;
    }
    if may_primal && init_primal == 0 && init_dual > 0 {
        return session::ActiveEngine::Primal;
    }
    session::ActiveEngine::Dual
}

#[cfg(test)]
/// Evaluates the `O(1)` upper bound guarding cold sifting candidate scans.
pub(crate) fn can_sift_cold_upper_bound(
    model: &model::Model,
    settings: &policy::SimplexPolicy,
) -> bool {
    ColdSiftShape::from_model(model, settings)
        .is_some_and(|shape| shape.exceeds_break_even_upper_bound(settings))
}

#[cfg(test)]
/// Evaluates whether `EstWorkDirect / (setup_overhead + EstWorkSift) > break_even_ratio` in
/// normalized full-scan work units (`S_scan = n + nnz`), with zero hard dimension cutoffs.
pub(crate) fn should_sift_cold(
    model: &model::Model,
    settings: &policy::SimplexPolicy,
    counts: (u64, u64),
) -> bool {
    ColdSiftShape::from_model(model, settings)
        .is_some_and(|shape| shape.should_sift(settings, counts))
}

/// Evaluates continuously whether a tall matrix structure favors cold Primal simplex when initially
/// primal-feasible, without any dimension cliff or `Scan` work cost when rejected.
pub(crate) fn tall_primal_favored(model: &model::Model) -> bool {
    if model.rows() == 0 || model.columns() == 0 {
        return false;
    }
    let rows = f64::from(model.rows()) + 1.0;
    let cols = f64::from(model.columns()) + 1.0;
    let avg_col = (model.nonzeros() as f64 / cols).max(1.0);
    let b_nnz = rows * avg_col;
    let aspect = cols / rows;
    let primal_cost = 2.5 * aspect * aspect * (1.0 + b_nnz / 800.0);
    let dual_cost = 1.0 + 1.0 / aspect;
    primal_cost < dual_cost
}
