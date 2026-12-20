//! Presolve and postsolve hook traits decoupling auxiliary sub-MIP solving from presolve.

use milp_core::{clock, invariant, problem};
use milp_exact::number;
use milp_model::kernel::{model, structure};
use milp_model::policy;

use crate::heur;

/// Read-only postsolve mapping produced by [`SubPresolver`] for uncrushing sub-MIP solutions
/// and adapting warm LP bases back onto the projected sub-model column space.
pub trait SubPostsolve: Send + Sync {
    /// Returns the projected sub-model column corresponding to a reduced column, if unmerged.
    fn unmerged_original_column(&self, col: problem::column::Id) -> Option<problem::column::Id>;
    /// Uncrushes an integer point from reduced space back to the projected sub-model space.
    fn try_uncrush_int(&self, values: &[i64]) -> Option<Vec<i64>>;
    /// Uncrushes an exact rational point from reduced space back to the projected sub-model space.
    fn uncrush_rational(&self, values: &[number::Rational]) -> Option<Vec<number::Rational>>;
}

/// Identity [`SubPostsolve`] mapping used when sub-MIP presolve is bypassed or unchanged.
#[derive(Clone, Copy, Debug, Default)]
pub struct IdentitySubPostsolve;

impl SubPostsolve for IdentitySubPostsolve {
    fn unmerged_original_column(&self, col: problem::column::Id) -> Option<problem::column::Id> {
        Some(col)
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

/// Outcome of running an optional [`SubPresolver`] on a projected sub-model.
pub(crate) enum ResolvedSubModel {
    Infeasible,
    Ready(
        Box<model::Model>,
        Box<dyn SubPostsolve>,
        structure::Structure,
    ),
}

/// Runs `sub_presolver` (when supplied) under `presolve_cap` sub-ticks and builds the
/// corresponding kernel model, postsolve adapter, and structural tables.
pub(crate) fn resolve_sub_model(
    sub_prob: &problem::Problem,
    sub_presolver: Option<&dyn SubPresolver>,
    sub_presolve_pol: policy::PresolvePolicy,
    presolve_cap: u64,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<ResolvedSubModel, heur::HeurError> {
    let presolve_res = if let Some(sp) = sub_presolver {
        let mut pframe = clock.push_frame_sub_ticks(presolve_cap);
        let res = sp.reduce_sub_model(sub_prob, sub_presolve_pol, cancel, pframe.clock_mut());
        let _ = pframe.finish();
        res
    } else {
        Ok(SubPresolveOutcome::Skipped)
    };

    match presolve_res {
        Ok(SubPresolveOutcome::Infeasible) => Ok(ResolvedSubModel::Infeasible),
        Ok(SubPresolveOutcome::Reduced {
            problem,
            postsolve,
            structure: st,
        }) => Ok(ResolvedSubModel::Ready(
            Box::new(model::Model::from_problem(&problem)?),
            postsolve,
            st,
        )),
        Ok(SubPresolveOutcome::Stopped {
            problem,
            postsolve,
            structure: st,
        }) => {
            if problem.columns().len() <= sub_prob.columns().len() {
                Ok(ResolvedSubModel::Ready(
                    Box::new(model::Model::from_problem(&problem)?),
                    postsolve,
                    st,
                ))
            } else {
                let sub_km = model::Model::from_problem(sub_prob)?;
                let st = structure::Structure::extract_from_model(&sub_km, clock);
                Ok(ResolvedSubModel::Ready(
                    Box::new(sub_km),
                    Box::new(IdentitySubPostsolve),
                    st,
                ))
            }
        }
        Ok(SubPresolveOutcome::Unchanged {
            postsolve,
            structure: st,
        }) => Ok(ResolvedSubModel::Ready(
            Box::new(model::Model::from_problem(sub_prob)?),
            postsolve,
            st,
        )),
        Err(inv) => Err(heur::HeurError::Invariant(inv)),
        Ok(SubPresolveOutcome::Skipped) => {
            let sub_km = model::Model::from_problem(sub_prob)?;
            let st = structure::Structure::extract_from_model(&sub_km, clock);
            Ok(ResolvedSubModel::Ready(
                Box::new(sub_km),
                Box::new(IdentitySubPostsolve),
                st,
            ))
        }
    }
}

/// Runs an auxiliary sub-MIP with a caller-supplied [`SubPresolver`].
pub fn run_submip_with_presolver(
    km: &model::Model,
    spec: &heur::submip::SubMipSpec,
    sub_presolver: &dyn SubPresolver,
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
            Some(sub_presolver),
        ),
        heur_policy,
        lp_policy,
        cancel,
        clock,
    )?;

    Ok(out.candidate)
}
