//! Presolve and postsolve hook traits decoupling auxiliary sub-MIP solving from presolve.

use milp_core::space::coord;
use milp_core::{clock, invariant, problem};
use milp_exact::number;
use milp_model::kernel::{model, structure};
use milp_model::policy;

use crate as heur;

/// Read-only postsolve mapping produced by [`SubPresolver`] for uncrushing sub-MIP solutions
/// and adapting warm LP bases back onto the projected sub-model column space.
pub trait SubPostsolve: Send + Sync {
    /// Returns the projected sub-model column corresponding to a reduced column, if unmerged.
    fn unmerged_original_column(&self, col: coord::PresolvedCol) -> Option<coord::OrigCol>;
    /// Uncrushes an integer point from reduced space back to the projected sub-model space.
    fn try_uncrush_int(&self, values: &[i64]) -> Option<Vec<i64>>;
    /// Uncrushes an exact rational point from reduced space back to the projected sub-model space.
    fn uncrush_rational(&self, values: &[number::Rational]) -> Option<Vec<number::Rational>>;
}

/// Identity [`SubPostsolve`] mapping used when sub-MIP presolve is bypassed or unchanged.
#[derive(Clone, Copy, Debug, Default)]
pub struct IdentitySubPostsolve;

impl SubPostsolve for IdentitySubPostsolve {
    fn unmerged_original_column(&self, col: coord::PresolvedCol) -> Option<coord::OrigCol> {
        Some(col.id().into())
    }

    fn try_uncrush_int(&self, values: &[i64]) -> Option<Vec<i64>> {
        Some(values.to_vec())
    }

    fn uncrush_rational(&self, values: &[number::Rational]) -> Option<Vec<number::Rational>> {
        Some(values.to_vec())
    }
}

/// Result returned by [`SubPresolver::reduce_sub_model`].
#[non_exhaustive]
pub enum SubPresolveOutcome {
    /// Presolve proved the projected sub-model infeasible.
    Infeasible,
    /// Presolve reduced the sub-model strictly.
    Reduced {
        /// Reduced sub-model problem.
        problem: problem::Problem,
        /// Postsolve mapping back to the projected sub-model coordinates.
        postsolve: Box<dyn SubPostsolve>,
        /// Extracted structural tables for the reduced model.
        structure: structure::Structure,
    },
    /// Presolve stopped early with a partial reduction.
    Stopped {
        /// Partially reduced sub-model problem.
        problem: problem::Problem,
        /// Postsolve mapping back to the projected sub-model coordinates.
        postsolve: Box<dyn SubPostsolve>,
        /// Extracted structural tables for the partially reduced model.
        structure: structure::Structure,
    },
    /// Presolve left the sub-model unchanged.
    Unchanged {
        /// Postsolve mapping back to the projected sub-model coordinates.
        postsolve: Box<dyn SubPostsolve>,
        /// Extracted structural tables for the unchanged model.
        structure: structure::Structure,
    },
    /// Presolve hit a non-invariant limitation and was skipped.
    Skipped,
}

/// Narrow hook allowing `heur::submip` to invoke presolve without a direct module dependency.
pub trait SubPresolver: Send + Sync {
    /// Runs bounded presolve on `sub_prob` using `pol` and returns the reduced model and postsolve.
    fn reduce_sub_model(
        &self,
        sub_prob: &problem::Problem,
        pol: policy::PresolvePolicy,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<SubPresolveOutcome, invariant::Error>;
}

/// Presolver and optional sequential inline runner hooks for [`run_submip_with_presolver`].
#[derive(Clone, Copy)]
pub struct SubSolveHooks<'a> {
    /// Presolver invoked on the projected sub-problem.
    pub presolver: &'a dyn SubPresolver,
    /// Optional sequential inline runner executing the sub-MIP.
    pub runner: Option<&'a dyn heur::submip::SubSolveRunner>,
}

/// Runs an auxiliary sub-MIP with caller-supplied [`SubSolveHooks`].
pub fn run_submip_with_presolver(
    km: &model::Model,
    spec: &heur::submip::SubMipSpec,
    hooks: SubSolveHooks<'_>,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let out = heur::submip::run_submip_with_extras(
        km,
        spec,
        heur::submip::SubMipExtraInput::with_presolver(
            None,
            heur::submip::SubMipSearchMode::Optimality,
            Some(hooks.presolver),
        )
        .with_sub_solver(hooks.runner),
        heur_policy,
        lp_policy,
        cancel,
        clock,
    )?;

    Ok(out.candidate)
}
