//! Warm-started dual-simplex projection LP driver for the feasibility pump.
//!
//! Uses `lp_bridge::direct::lower_kernel_model` paired with persistent
//! [`simplex_session::Session`] objective replacement so feasibility-pump
//! L1-distance projection LPs preserve their simplex basis, factorization, and
//! steepest-edge weights across pump rounds while honoring [`clock::DetClock`].

use std::sync::Arc;

use milp_core::{clock, domain, problem};
use milp_simplex::{model as simplex_model, session as simplex_session, solve};

use crate::heur::verify;
use crate::kernel::model;
use crate::lp_bridge::{basis, direct};
use crate::{heur, policy};

/// Scale factor multiplying fractional projection coefficients into `i64`
/// objective terms (`10_000` provides smooth sub-percent EMA blending).
const PROJ_WEIGHT_SCALE: f64 = 10_000.0;

/// Persistent warm-started dual-simplex projection LP engine.
pub struct ProjectionLp {
    lowered: Arc<direct::LoweredModel>,
    simplex: simplex_session::Session,
    lp_policy: policy::LpBridgePolicy,
}

impl ProjectionLp {
    /// Lowers `km` once and initializes a persistent dual simplex session.
    pub fn new(
        km: &model::Model,
        lp_policy: policy::LpBridgePolicy,
    ) -> Result<Self, heur::HeurError> {
        let lowered = Arc::new(direct::lower_kernel_model(km)?);

        Ok(Self::from_lowered(lowered, lp_policy))
    }

    /// Initializes a persistent dual simplex session reusing a pre-lowered LP model.
    #[must_use]
    pub fn from_lowered(
        lowered: Arc<direct::LoweredModel>,
        lp_policy: policy::LpBridgePolicy,
    ) -> Self {
        let simplex = simplex_session::Session::new(
            Arc::clone(&lowered.simplex_model),
            lp_policy.to_simplex_policy(),
        );

        Self {
            lowered,
            simplex,
            lp_policy,
        }
    }

    /// Attempts to install `state` onto the underlying projection simplex session.
    pub fn load_basis(&mut self, state: &basis::BasisState) {
        let _ = state.apply(&mut self.simplex);
    }

    /// Attempts to install or adapt `state` onto the underlying projection simplex session.
    pub fn load_basis_or_adapt(&mut self, state: &basis::BasisState) {
        let _ = basis::apply_or_adapt(state, &self.lowered, &mut self.simplex);
    }

    /// Captures a reversible simplex trail mark before fixing Stage-A columns.
    pub fn mark(&self) -> simplex_session::trail::Mark {
        self.simplex.mark()
    }

    /// Rewinds simplex column bounds back to `mark`.
    pub fn undo(&mut self, mark: simplex_session::trail::Mark) {
        let _ = self.simplex.undo(mark);
    }

    /// Fixes MIP column `col` permanently within the current mark scope.
    pub fn fix_column(&mut self, col: problem::column::Id, val: i64) {
        if let Some(&sid) = self.lowered.col_map.get(col.slot()) {
            let _ = self.simplex.tighten(sid, domain::Side::Lower, val);
            let _ = self.simplex.tighten(sid, domain::Side::Upper, val);
        }
    }

    /// Solves the original primary relaxation LP once to obtain a warm starting iterate.
    pub fn solve_original(
        &mut self,
        max_pivots: u32,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<Vec<f64>>, heur::HeurError> {
        let req = solve::Request::new(
            solve::Budget::new(solve::Pivots::new(max_pivots.max(1))).with_work(
                self.lp_policy
                    .node_work_cap
                    .as_cap()
                    .max(clock::QuantizedCap::from_sub_ticks(1_073_741_824)),
            ),
        )
        .with_bound(solve::Bound::SteeringOnly);

        let cancel_flag = cancel.map(clock::CancelToken::as_atomic);
        let out = self
            .simplex
            .solve_with_clock(req, cancel_flag, clock)
            .map_err(direct::DirectError::from)?;

        Ok(extract_primal(&self.lowered.col_map, out))
    }

    /// Replaces the active objective with a convex blend `(1 - alpha) * L1_dist(x, target)`
    /// plus `alpha * normalized_orig_obj` over `active_cols` and solves warm-started.
    pub fn solve_projection(
        &mut self,
        proj: ProjectionObjective<'_>,
        max_pivots: u32,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<Vec<f64>>, heur::HeurError> {
        let alpha = (f64::from(proj.alpha_ppm.min(1_000)) / 1_000.0).clamp(0.0, 1.0);
        let dist_w = 1.0 - alpha;
        let safe_norm = if proj.obj_norm > 1e-9 {
            proj.obj_norm
        } else {
            1.0
        };
        let obj_lo = domain::Endpoint::Finite(-1_000_000_000);
        let obj_hi = domain::Endpoint::Finite(1_000_000_000);

        let mut terms: Vec<(simplex_model::column::Id, i64)> =
            Vec::with_capacity(self.lowered.col_map.len());

        for (col_slot, spec) in proj.km.columns().iter().enumerate() {
            let Some(&sid) = self.lowered.col_map.get(col_slot) else {
                continue;
            };
            let orig_c = proj.obj_coeffs.get(col_slot).copied().unwrap_or(0.0);
            let mut coeff_f = alpha * (orig_c / safe_norm) * PROJ_WEIGHT_SCALE;

            let is_active_int = spec.integrality == problem::column::Integrality::Integer
                && proj.active_mask.get(col_slot).copied().unwrap_or(false);
            if is_active_int {
                let t_v = proj.target.get(col_slot).copied().unwrap_or(0);
                let dir = match (spec.lower.finite(), spec.upper.finite()) {
                    (Some(lo), Some(hi)) if lo >= hi => 0.0,
                    (Some(lo), _) if t_v <= lo => 1.0,
                    (_, Some(hi)) if t_v >= hi => -1.0,
                    _ => {
                        let lp_v = proj.prev_lp.get(col_slot).copied().unwrap_or(t_v as f64);
                        if lp_v > (t_v as f64) + 1e-6 {
                            1.0
                        } else if lp_v < (t_v as f64) - 1e-6 {
                            -1.0
                        } else {
                            0.0
                        }
                    }
                };
                coeff_f += dist_w * dir * PROJ_WEIGHT_SCALE;
            }

            let clamped = verify::round_f64_in_box(obj_lo, obj_hi, coeff_f);
            if clamped != 0 {
                terms.push((sid, clamped));
            }
        }

        let simplex_terms =
            simplex_model::term::Terms::from_values(terms).map_err(direct::DirectError::from)?;
        if self.simplex.replace_objective(simplex_terms).is_err() {
            return Ok(None);
        }

        let req = solve::Request::new(
            solve::Budget::new(solve::Pivots::new(max_pivots.max(1))).with_work(
                self.lp_policy
                    .node_work_cap
                    .as_cap()
                    .max(clock::QuantizedCap::from_sub_ticks(1_073_741_824)),
            ),
        )
        .with_bound(solve::Bound::SteeringOnly);

        let cancel_flag = cancel.map(clock::CancelToken::as_atomic);
        let out = self
            .simplex
            .solve_with_clock(req, cancel_flag, clock)
            .map_err(direct::DirectError::from)?;

        Ok(extract_primal(&self.lowered.col_map, out))
    }
}

/// Parameters describing one weighted L1-plus-objective projection LP solve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct ProjectionObjective<'a> {
    /// Canonical working kernel model.
    pub km: &'a model::Model,
    /// Current rounded integer target vector.
    pub target: &'a [i64],
    /// Previous LP relaxation iterate used to orient interior integer variables.
    pub prev_lp: &'a [f64],
    /// Boolean mask indicating which integer columns participate in the projection norm.
    pub active_mask: &'a [bool],
    /// Blending weight on the normalized original objective in per-mille units (`0..=1_000`).
    pub alpha_ppm: u32,
    /// Dense original objective coefficients for level 0.
    pub obj_coeffs: &'a [f64],
    /// Euclidean norm of `obj_coeffs` for normalization.
    pub obj_norm: f64,
}

fn extract_primal(
    col_map: &[simplex_model::column::Id],
    out: solve::Outcome<'_>,
) -> Option<Vec<f64>> {
    match out {
        solve::Outcome::Optimal(view) => Some(
            col_map
                .iter()
                .map(|&sid| view.value(sid).unwrap_or(0.0))
                .collect(),
        ),
        solve::Outcome::Infeasible(_)
        | solve::Outcome::Cutoff(_)
        | solve::Outcome::Unsolved(_)
        | _ => None,
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};

    use crate::kernel::model;
    use crate::policy;

    #[test]
    fn projection_lp_warm_replaces_objective_deterministically() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 5_i64), (x1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut lp =
            super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp init");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let orig = lp
            .solve_original(64, None, &mut clk)
            .expect("orig")
            .expect("opt");
        let proj = lp
            .solve_projection(
                super::ProjectionObjective {
                    km: &km,
                    target: &[1, 0],
                    prev_lp: &orig,
                    active_mask: &[true, true],
                    alpha_ppm: 0,
                    obj_coeffs: &[5.0, 1.0],
                    obj_norm: 5.1,
                },
                64,
                None,
                &mut clk,
            )
            .expect("proj")
            .expect("proj opt");
        assert!(proj.first().copied().unwrap_or(0.0) >= 0.9);
    }
}
