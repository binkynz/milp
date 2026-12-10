//! Cutting-plane selection, efficacy and incumbent scoring, 64-bit orthogonal diversity
//! filtering, and two-pass numerical tightening.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, TU Berlin.
//! - Gerard Cornuéjols (2008). Valid inequalities for mixed integer linear programs. Mathematical
//!   Programming 112(1):3-44.

use std::cmp::Ordering;

use milp_core::problem::{self, column};

use crate::cuts::{cut, exact, settings};

const INCUMBENT_PENALTY_FACTOR: f64 = 0.1;
const INCUMBENT_SLICE_TOL: f64 = 1e-6;
const RAMP_START_COLS: usize = 2_000;
const RAMP_HALF_COLS: f64 = 8_000.0;
const MAX_ORTHO_BOOST_PER_MILLE: f64 = 660.0;
const MAX_EFFICACY_MULT: f64 = 50.0;

fn smooth_column_scale(col_count: usize) -> f64 {
    let excess = col_count.saturating_sub(RAMP_START_COLS) as f64;
    if excess <= 0.0 {
        0.0
    } else {
        excess / (excess + RAMP_HALF_COLS)
    }
}

/// Computes continuous orthogonality and efficacy acceptance thresholds smoothly scaled by column
/// count with zero discrete size cliffs.
#[must_use]
pub fn effective_thresholds(
    col_count: usize,
    base_ortho_per_mille: u32,
    base_min_eff: f64,
) -> (f64, f64) {
    let t = smooth_column_scale(col_count);
    let base_pm = f64::from(base_ortho_per_mille);
    let target_pm = base_pm.max(MAX_ORTHO_BOOST_PER_MILLE);
    let ortho = (base_pm + (target_pm - base_pm) * t) / 1_000.0;
    let eff = base_min_eff * (1.0 + (MAX_EFFICACY_MULT - 1.0) * t);

    (ortho, eff)
}

/// Scored cut candidate paired with effective efficacy and canonical tie-breaker index.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SelectedCuts {
    /// Accepted cuts ordered by selection priority.
    pub accepted: Vec<cut::Cut>,
    /// Total nonzeros consumed across accepted cuts.
    pub total_nnz: usize,
    /// Number of candidate cuts filtered out by efficacy, orthogonality, dynamism, or budgets.
    pub rejected_count: usize,
}

/// Relaxation and budget parameters bundled for [`select_cuts`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct SelectionRequest<'a> {
    /// Canonical formulation being separated.
    pub problem: &'a problem::Problem,
    /// Current exact column bound authorities.
    pub col_sides: &'a [exact::BoundSides],
    /// Current fractional LP primal point.
    pub point: &'a [f64],
    /// Optional known primal incumbent for near-incumbent scoring penalty.
    pub incumbent: Option<&'a [f64]>,
    /// Active cutting-plane thresholds, dynamism limits, and tightening triggers.
    pub settings: &'a settings::CutSettings,
    /// Remaining accepted cut count allowance.
    pub cuts_budget: usize,
    /// Remaining nonzero allowance across accepted cuts.
    pub nnz_budget: usize,
}

impl<'a> SelectionRequest<'a> {
    /// Creates a [`SelectionRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::Problem,
        col_sides: &'a [exact::BoundSides],
        point: &'a [f64],
        incumbent: Option<&'a [f64]>,
        settings: &'a settings::CutSettings,
        cuts_budget: usize,
        nnz_budget: usize,
    ) -> Self {
        Self {
            problem,
            col_sides,
            point,
            incumbent,
            settings,
            cuts_budget,
            nnz_budget,
        }
    }
}

/// Filters and selects up to `req.cuts_budget` / `req.nnz_budget` mutually orthogonal cuts from
/// `candidates` in deterministic order.
#[must_use]
pub fn select_cuts(req: &SelectionRequest<'_>, candidates: Vec<cut::Cut>) -> SelectedCuts {
    let problem = req.problem;
    let col_sides = req.col_sides;
    let point = req.point;
    let incumbent = req.incumbent;
    let cfg = req.settings;
    let cuts_budget = req.cuts_budget;
    let nnz_budget = req.nnz_budget;
    if cuts_budget == 0 || nnz_budget == 0 || candidates.is_empty() {
        return SelectedCuts {
            accepted: Vec::new(),
            total_nnz: 0,
            rejected_count: candidates.len(),
        };
    }

    let col_count = problem.columns().len();
    let max_dyn = u128::from(cfg.mir.max_dynamism.max(1));
    let wide_dyn_guard = u128::from(cfg.policy.wide_dynamism_guard.get());
    let tighten_trigger = cfg.policy.tighten_pass_trigger_coeff.get();

    // Smoothly ramp orthogonality and efficacy floors over column count with zero step cliffs.
    let (base_ortho, eff_floor) = effective_thresholds(
        col_count,
        cfg.policy.min_ortho_per_mille.get(),
        cfg.knapsack.min_efficacy.approximate(),
    );

    let mut prepared: Vec<(f64, usize, cut::Cut)> = Vec::with_capacity(candidates.len());
    let mut rejected_count = 0_usize;

    for (idx, mut cand) in candidates.into_iter().enumerate() {
        if cand.max_abs_coeff() >= tighten_trigger {
            let proof = cand.proof().clone();
            let deriv_terms: Vec<(column::Id, i128)> = cand
                .terms()
                .iter()
                .map(|&(c, a)| (c, i128::from(a)))
                .collect();
            if let Some(deriv) = exact::Derivation::new(deriv_terms, i128::from(cand.upper()))
                && let Some(repaired) = deriv.into_cut_bounded_dynamism(
                    cand.slot(),
                    problem,
                    col_sides,
                    proof,
                    wide_dyn_guard.min(max_dyn),
                )
            {
                cand = repaired;
            }
        }

        if !cand.dynamism().is_some_and(|d| d <= max_dyn) {
            rejected_count = rejected_count.saturating_add(1);
            continue;
        }
        let raw_eff = cand.efficacy(point);
        if !raw_eff.is_finite() || raw_eff < eff_floor {
            rejected_count = rejected_count.saturating_add(1);
            continue;
        }

        // Penalize cuts that sit tightly against or cut near a known incumbent primal point.
        let adj_eff = if let Some(inc) = incumbent {
            let slack = (cand.upper() as f64) - cand.activity(inc);
            if slack <= INCUMBENT_SLICE_TOL {
                raw_eff * INCUMBENT_PENALTY_FACTOR
            } else {
                raw_eff
            }
        } else {
            raw_eff
        };

        prepared.push((adj_eff, idx, cand));
    }

    prepared.sort_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| left.2.support().cmp(&right.2.support()))
            .then_with(|| left.2.hash().digest.cmp(&right.2.hash().digest))
            .then_with(|| left.1.cmp(&right.1))
    });

    let mut accepted: Vec<cut::Cut> = Vec::new();
    let mut total_nnz = 0_usize;
    let max_sim = (1.0 - base_ortho).clamp(0.0, 1.0);

    for (_, _, cand) in prepared {
        if accepted.len() >= cuts_budget {
            rejected_count = rejected_count.saturating_add(1);
            continue;
        }
        let nnz = cand.support();
        if total_nnz.saturating_add(nnz) > nnz_budget && !accepted.is_empty() {
            rejected_count = rejected_count.saturating_add(1);
            continue;
        }
        let orthogonal = accepted.iter().all(|prev| {
            // Fast 64-bit hash-mask pre-check skips dot-product entirely when column masks are disjoint.
            if (prev.hash().mask & cand.hash().mask) == 0 {
                return true;
            }
            cand.parallelism(prev) <= max_sim
        });
        if !orthogonal {
            rejected_count = rejected_count.saturating_add(1);
            continue;
        }
        total_nnz = total_nnz.saturating_add(nnz);
        accepted.push(cand);
    }

    SelectedCuts {
        accepted,
        total_nnz,
        rejected_count,
    }
}

/// Deterministic comparison order used across candidate pool cuts.
#[must_use]
pub fn compare_scored_cuts(
    left_eff: f64,
    left: &cut::Cut,
    right_eff: f64,
    right: &cut::Cut,
) -> Ordering {
    right_eff
        .total_cmp(&left_eff)
        .then_with(|| left.support().cmp(&right.support()))
        .then_with(|| left.hash().digest.cmp(&right.hash().digest))
}

#[cfg(test)]
mod tests {
    use crate::cuts::pool_select;

    #[test]
    fn column_threshold_adaptation_is_smooth_and_monotone_without_cliffs() {
        let base_eff = 1e-4;
        let (o_low, e_low) = pool_select::effective_thresholds(9_999, 500, base_eff);
        let (o_hi, e_hi) = pool_select::effective_thresholds(10_001, 500, base_eff);

        assert!(o_hi >= o_low && (o_hi - o_low) < 1e-4);
        assert!(e_hi >= e_low && (e_hi / e_low) < 1.001);

        let ladder = [100_usize, 2_000, 5_000, 10_000, 25_000, 100_000];
        let mut prev_o = 0.0_f64;
        let mut prev_e = 0.0_f64;
        for cols in ladder {
            let (o, e) = pool_select::effective_thresholds(cols, 500, base_eff);
            assert!(o >= prev_o && e >= prev_e);
            prev_o = o;
            prev_e = e;
        }
    }
}
