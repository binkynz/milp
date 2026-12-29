//! Independent exact verification of [`LpOutcome`] certificates against both the compiled
//! simplex [`WorkingView`] and the unscaled [`milp_core::raw::RawProblem`].

use milp_core::check::{self, Requirement};
use milp_core::coord::{LpCol, OrigCol, OrigRow};
use milp_core::domain::ObjSense;
use milp_core::index::IndexVec;
use milp_core::proof::{DualBound, Farkas, Ray};
use milp_exact::Rational;
use milp_simplex::{
    CertValue, FarkasCertificate, LpOutcome, OptimalityCertificate, UnboundedRayCertificate,
    WorkingView,
};

use super::{Instance, VerifiedOutcome};

impl Instance {
    /// Independently verifies `outcome` against both the compiled simplex [`WorkingView`] and
    /// the original unscaled [`milp_core::raw::RawProblem`].
    ///
    /// # Panics
    ///
    /// Panics immediately with diagnostic context if any certificate check or unscaling step fails.
    #[must_use]
    pub fn verify(&self, outcome: &LpOutcome) -> VerifiedOutcome {
        let view = WorkingView::from_model(&self.model);
        match outcome {
            LpOutcome::Optimal(cert) => self.verify_optimal(view, cert),
            LpOutcome::Infeasible(cert) => self.verify_infeasible(view, cert),
            LpOutcome::Unbounded(cert) => self.verify_unbounded(view, cert),
            LpOutcome::DualInfeasible => VerifiedOutcome::DualInfeasible,
            LpOutcome::Stopped {
                kind, dual_bound, ..
            } => {
                let bound = dual_bound.as_ref().map(|b| self.unscale_objective(b));
                let without_offset = bound.as_ref().map(|b| b - &self.raw_obj_offset);
                VerifiedOutcome::Stopped {
                    kind: *kind,
                    dual_bound: bound,
                    dual_bound_without_offset: without_offset,
                }
            }
        }
    }

    fn must<T, E: std::fmt::Display>(result: Result<T, E>, context: &str) -> T {
        match result {
            Ok(value) => value,
            Err(err) => panic!("{context}: {err}"),
        }
    }

    fn verify_optimal(
        &self,
        view: WorkingView<'_>,
        cert: &OptimalityCertificate,
    ) -> VerifiedOutcome {
        Self::must(
            cert.verify_against(view),
            "scaled optimality certificate failed",
        );
        let orig_primal = self.unscale_primal(cert.primal());
        let orig_obj = self.unscale_objective(cert.objective());

        let checked = Self::must(
            check::primal(&self.raw, &orig_primal, Requirement::Relaxed),
            "raw primal check error",
        );
        let obj_values = Self::must(checked, "raw primal check rejected");
        let checked_obj = obj_values
            .first()
            .expect("raw primal check returned no objective value");
        assert_eq!(
            *checked_obj, orig_obj,
            "raw objective mismatch: evaluated {checked_obj}, certificate {orig_obj}"
        );

        let multipliers = self.map_and_unscale_rows(
            cert.dual()
                .iter()
                .filter(|(_, val)| !val.is_zero())
                .map(|(row, val)| (row.get(), val)),
            true,
        );
        let dual_bound = Self::must(
            DualBound::new(0, orig_obj.clone(), multipliers),
            "invalid raw dual bound certificate",
        );
        let checked_dual = Self::must(check::dual(&self.raw, &dual_bound), "raw dual check error");
        let implied = Self::must(checked_dual, "raw dual check rejected");

        VerifiedOutcome::Optimal {
            objective_without_offset: &orig_obj - &self.raw_obj_offset,
            objective: orig_obj,
            dual_bound: implied,
        }
    }

    fn verify_infeasible(
        &self,
        view: WorkingView<'_>,
        cert: &FarkasCertificate,
    ) -> VerifiedOutcome {
        Self::must(
            cert.verify_against(view),
            "scaled Farkas certificate failed",
        );
        let multipliers = self.map_and_unscale_rows(
            cert.dual_ray()
                .iter()
                .filter(|(_, val)| !val.is_zero())
                .map(|(row, val)| (row.get(), val)),
            false,
        );
        let farkas = Self::must(Farkas::new(multipliers), "invalid raw Farkas certificate");
        let checked = Self::must(check::farkas(&self.raw, &farkas), "raw Farkas check error");
        let margin = Self::must(checked, "raw Farkas check rejected");
        VerifiedOutcome::Infeasible { margin }
    }

    fn verify_unbounded(
        &self,
        view: WorkingView<'_>,
        cert: &UnboundedRayCertificate,
    ) -> VerifiedOutcome {
        Self::must(
            cert.verify_against(view),
            "scaled unbounded ray certificate failed",
        );
        let orig_base = self.unscale_primal(cert.base_point());
        let base_checked = Self::must(
            check::primal(&self.raw, &orig_base, Requirement::Relaxed),
            "raw unbounded base check error",
        );
        drop(Self::must(base_checked, "raw unbounded base rejected"));

        let mut entries = Vec::with_capacity(cert.ray().len());
        for (lp_col, step) in cert.ray() {
            if step.is_zero() {
                continue;
            }
            let orig_col = OrigCol::new(lp_col.get());
            let orig_step = Self::must(
                self.scaled
                    .factors
                    .unscale_value(orig_col, &step.to_rational()),
                "unscaling ray entry",
            );
            entries.push((orig_col, orig_step));
        }
        entries.sort_unstable_by_key(|&(col, _)| col);
        let ray = Self::must(Ray::new(entries), "invalid raw ray certificate");
        let checked = Self::must(check::ray(&self.raw, 0, &ray), "raw ray check error");
        let rate = Self::must(checked, "raw ray check rejected");
        VerifiedOutcome::Unbounded { rate }
    }

    fn unscale_primal(&self, primal: &IndexVec<LpCol, CertValue>) -> IndexVec<OrigCol, Rational> {
        let scaled_point: IndexVec<OrigCol, Rational> = Self::must(
            IndexVec::try_from_iter(primal.iter().map(|(_, val)| val.to_rational())),
            "primal vector capacity error",
        );
        Self::must(
            self.scaled.factors.unscale_solution(&scaled_point),
            "unscaling primal vector",
        )
    }

    fn unscale_objective(&self, value: &CertValue) -> Rational {
        Self::must(
            self.scaled
                .factors
                .unscale_objective(0, &value.to_rational()),
            "unscaling objective value",
        )
    }

    fn map_and_unscale_rows<'a>(
        &self,
        entries: impl Iterator<Item = (u32, &'a CertValue)>,
        is_dual: bool,
    ) -> Vec<(OrigRow, Rational)> {
        let mut mapped = Vec::new();
        for (lp_row_idx, val) in entries {
            let grid_row = OrigRow::new(lp_row_idx);
            let constraint = self
                .scaled
                .problem
                .rows()
                .get(grid_row)
                .unwrap_or_else(|| panic!("scaled row {grid_row} missing from grid problem"));
            let raw_row = constraint
                .origin
                .as_orig_row()
                .unwrap_or_else(|| panic!("scaled row {grid_row} has non-original origin"));
            let raw_val = val.to_rational();
            let unscaled = if is_dual {
                let oriented = match self.sense {
                    ObjSense::Minimize => raw_val,
                    ObjSense::Maximize => -raw_val,
                };
                Self::must(
                    self.scaled.factors.unscale_dual(0, raw_row, &oriented),
                    "unscaling dual multiplier",
                )
            } else {
                Self::must(
                    self.scaled.factors.unscale_farkas(raw_row, &raw_val),
                    "unscaling Farkas multiplier",
                )
            };
            if !unscaled.is_zero() {
                mapped.push((raw_row, unscaled));
            }
        }
        mapped.sort_unstable_by_key(|&(row, _)| row);
        mapped
    }
}
