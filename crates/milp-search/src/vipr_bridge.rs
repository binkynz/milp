//! Proof-certificate emission and multi-level status combination helpers.
//!
//! Ensures exact leaf/root certificate generation charges its deterministic sub-ticks into the
//! caller's [`clock::GlobalClock`] and maps proof-byte budget exhaustion to
//! [`search::ViprStatus::BudgetCapped`] rather than aborting the solve.

#[cfg(feature = "vipr")]
use milp_cert as cert;
#[cfg(feature = "vipr")]
use milp_core::clock;
use milp_core::problem;
#[cfg(feature = "vipr")]
use milp_model::kernel::cert_policy;
use milp_model::{ablation, policy};
use milp_sym as symmetry;

use crate as search;

/// Applies symmetry ablation overrides onto a base policy and every per-level override.
#[must_use]
pub(crate) fn apply_symmetry_ablation(
    base: &policy::MipPolicy,
    overrides: &[(problem::objective::LevelId, policy::MipPolicy)],
    ablation_ov: &ablation::AblationOverrides,
) -> (
    policy::MipPolicy,
    Vec<(problem::objective::LevelId, policy::MipPolicy)>,
) {
    let mut base_policy = *base;
    base_policy.symmetry = symmetry::apply_ablation_policy(base_policy.symmetry, ablation_ov);
    let eff_overrides = overrides
        .iter()
        .map(|(id, p)| {
            let mut copy = *p;
            copy.symmetry = symmetry::apply_ablation_policy(copy.symmetry, ablation_ov);
            (*id, copy)
        })
        .collect();
    (base_policy, eff_overrides)
}

/// Combines certificate statuses across lexicographic levels conservatively.
///
/// Any [`search::ViprStatus::BudgetCapped`] dominates; otherwise any
/// [`search::ViprStatus::NotProven`] dominates [`search::ViprStatus::Certified`].
#[must_use]
pub(crate) const fn combine_vipr_status(
    prev: search::ViprStatus,
    next: search::ViprStatus,
) -> search::ViprStatus {
    match (prev, next) {
        (search::ViprStatus::NotRequested, other) | (other, search::ViprStatus::NotRequested) => {
            other
        }
        (search::ViprStatus::BudgetCapped, _) | (_, search::ViprStatus::BudgetCapped) => {
            search::ViprStatus::BudgetCapped
        }
        (search::ViprStatus::NotProven, _) | (_, search::ViprStatus::NotProven) => {
            search::ViprStatus::NotProven
        }
        (search::ViprStatus::Certified, search::ViprStatus::Certified) => {
            search::ViprStatus::Certified
        }
    }
}

/// Stateful VIPR recorder carried across barrier epochs and quantum slices so proof-byte budget
/// exhaustion persists deterministically as [`search::ViprStatus::BudgetCapped`].
#[cfg(feature = "vipr")]
pub(crate) enum TreeViprState {
    Active(Box<cert::ViprRecorder>),
    BudgetCapped,
}

#[cfg(feature = "vipr")]
impl TreeViprState {
    pub(crate) fn as_active(&self) -> Option<&cert::ViprRecorder> {
        match self {
            Self::Active(rec) => Some(rec),
            Self::BudgetCapped => None,
        }
    }

    pub(crate) fn as_active_mut(&mut self) -> Option<&mut cert::ViprRecorder> {
        match self {
            Self::Active(rec) => Some(rec),
            Self::BudgetCapped => None,
        }
    }
}

/// Initializes an optional [`TreeViprState`] when VIPR certification is active.
#[cfg(feature = "vipr")]
pub(crate) fn init_tree_vipr_state(
    cert_pol: cert_policy::CertificationPolicy,
    prob: &problem::Problem,
    active_level: problem::objective::LevelId,
    mip_policy: &policy::MipPolicy,
) -> Result<Option<TreeViprState>, search::SearchError> {
    if !cert_pol.emit_vipr_certificate {
        return Ok(None);
    }
    Ok(Some(TreeViprState::Active(Box::new(
        cert::ViprRecorder::new(
            prob,
            active_level,
            mip_policy,
            cert::DEFAULT_PROOF_CAP_BYTES,
        )?,
    ))))
}

/// Returns the stopped certificate status for a tree-search VIPR state.
#[cfg(feature = "vipr")]
#[must_use]
pub(crate) const fn stopped_vipr_status(state: Option<&TreeViprState>) -> search::ViprStatus {
    match state {
        Some(TreeViprState::BudgetCapped) => search::ViprStatus::BudgetCapped,
        Some(TreeViprState::Active(_)) => search::ViprStatus::NotProven,
        None => search::ViprStatus::NotRequested,
    }
}

/// Records or updates the certificate status and optional emitted proof for `lvl_id` in order,
/// preserving any earlier [`search::ViprStatus::BudgetCapped`] on that level.
#[cfg(feature = "vipr")]
pub(crate) fn record_level_vipr(
    entries: &mut Vec<(
        problem::objective::LevelId,
        search::ViprStatus,
        Option<cert::EmittedProof>,
    )>,
    lvl_id: problem::objective::LevelId,
    status: search::ViprStatus,
    proof: Option<cert::EmittedProof>,
) {
    if let Some(last) = entries.last_mut()
        && last.0 == lvl_id
    {
        if last.1 != search::ViprStatus::BudgetCapped {
            last.1 = status;
        }
        if proof.is_some() {
            last.2 = proof;
        }
    } else {
        entries.push((lvl_id, status, proof));
    }
}

/// Emits an early root VIPR 1.0 proof claim when `rec` is `Some`, or returns `NotRequested`.
#[cfg(feature = "vipr")]
pub(crate) fn emit_root_vipr_opt(
    rec: Option<&mut cert::ViprRecorder>,
    prob: &problem::Problem,
    active_level: problem::objective::LevelId,
    mip_policy: &policy::MipPolicy,
    incumbent: Option<&search::IncumbentRecord>,
    global_clock: &mut clock::GlobalClock,
) -> Result<(Option<cert::EmittedProof>, search::ViprStatus), search::SearchError> {
    match rec {
        Some(r) => emit_root_vipr_claim(r, prob, active_level, mip_policy, incumbent, global_clock),
        None => Ok((None, search::ViprStatus::NotRequested)),
    }
}

/// Emits an early root VIPR 1.0 proof claim into `rec` (`Infeasible` or `Optimal` at Node 0).
#[cfg(feature = "vipr")]
pub(crate) fn emit_root_vipr_claim(
    rec: &mut cert::ViprRecorder,
    prob: &problem::Problem,
    active_level: problem::objective::LevelId,
    mip_policy: &policy::MipPolicy,
    incumbent: Option<&search::IncumbentRecord>,
    global_clock: &mut clock::GlobalClock,
) -> Result<(Option<cert::EmittedProof>, search::ViprStatus), search::SearchError> {
    let cached_model = cert::leaf::CachedLeafModel::from_problem(prob)?;
    let mut clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let claim_res = cert::leaf::derive_exact_root_claim_cached_into_dag(
        rec.dag_mut(),
        prob,
        active_level,
        &mip_policy.lp_bridge,
        None,
        Some(&cached_model),
        &mut clk,
    );
    global_clock.merge_deltas([clk.take_delta()]);
    let claim = match claim_res {
        Ok(claim) => claim,
        Err(cert::ViprError::ProofCapExceeded { .. }) => {
            return Ok((None, search::ViprStatus::BudgetCapped));
        }
        Err(err) => return Err(search::SearchError::from(err)),
    };

    let inc_vals = incumbent.map(|i| i.point.values.as_slice());
    let inc_act = incumbent.map(|i| &i.point.objective);
    let emitted = match rec.finish_and_emit(inc_vals, inc_act, Some(&claim)) {
        Ok(emitted) => emitted,
        Err(cert::ViprError::ProofCapExceeded { .. }) => {
            return Ok((None, search::ViprStatus::BudgetCapped));
        }
        Err(err) => return Err(search::SearchError::from(err)),
    };
    let status = if emitted.proven {
        search::ViprStatus::Certified
    } else {
        search::ViprStatus::NotProven
    };

    Ok((Some(emitted), status))
}

/// Finalizes a [`TreeViprState`] after tree termination, preserving [`search::ViprStatus::BudgetCapped`].
#[cfg(feature = "vipr")]
pub(crate) fn finalize_tree_vipr_state(
    state: Option<&mut TreeViprState>,
    prob: &problem::Problem,
    active_level: problem::objective::LevelId,
    mip_policy: &policy::MipPolicy,
    final_status: search::SolveStatus,
    incumbent: Option<&search::IncumbentRecord>,
    global_clock: &mut clock::GlobalClock,
) -> Result<(Option<cert::EmittedProof>, search::ViprStatus), search::SearchError> {
    match state {
        Some(TreeViprState::Active(rec)) => finalize_tree_vipr(
            rec,
            prob,
            active_level,
            mip_policy,
            final_status,
            incumbent,
            global_clock,
        ),
        Some(TreeViprState::BudgetCapped) => Ok((None, search::ViprStatus::BudgetCapped)),
        None => Ok((None, search::ViprStatus::NotRequested)),
    }
}

/// Stitches worker-local epoch fragments into `rec`, returning `Ok(true)` when proof-byte budget
/// exhaustion caps the certificate instead of aborting the solve.
#[cfg(feature = "vipr")]
pub(crate) fn stitch_epoch_fragments(
    rec: Option<&mut cert::ViprRecorder>,
    fragments: Vec<cert::stitch::WorkerProofFragment>,
) -> Result<bool, search::SearchError> {
    let Some(rec) = rec else {
        return Ok(false);
    };
    if fragments.is_empty() {
        return Ok(false);
    }
    match rec.stitch_fragments(fragments) {
        Ok(()) => Ok(false),
        Err(cert::ViprError::ProofCapExceeded { .. }) => Ok(true),
        Err(err) => Err(search::SearchError::from(err)),
    }
}

/// Closes any open frontier/dominated leaves recorded in `rec` and emits the tree VIPR 1.0 proof.
#[cfg(feature = "vipr")]
pub(crate) fn finalize_tree_vipr(
    rec: &mut cert::ViprRecorder,
    prob: &problem::Problem,
    active_level: problem::objective::LevelId,
    mip_policy: &policy::MipPolicy,
    final_status: search::SolveStatus,
    incumbent: Option<&search::IncumbentRecord>,
    global_clock: &mut clock::GlobalClock,
) -> Result<(Option<cert::EmittedProof>, search::ViprStatus), search::SearchError> {
    if !matches!(
        final_status,
        search::SolveStatus::Optimal | search::SolveStatus::Infeasible
    ) {
        return Ok((None, search::ViprStatus::NotProven));
    }

    let open_ids = rec.open_leaf_ids();
    let mut cached_model: Option<cert::leaf::CachedLeafModel> = None;
    for open_id in open_ids {
        if let Some(active_bounds) = rec.node_bounds(open_id).cloned() {
            if cached_model.is_none() {
                cached_model = Some(cert::leaf::CachedLeafModel::from_problem(prob)?);
            }
            let mut leaf_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
            let req = cert::leaf::LeafDerivRequest {
                problem: prob,
                active_level,
                lp_policy: &mip_policy.lp_bridge,
                hint: None,
                cached_model: cached_model.as_ref(),
            };
            let claim_res = cert::leaf::derive_exact_leaf_with_hint_cached_into_dag(
                rec.dag_mut(),
                &active_bounds,
                &req,
                &mut leaf_clk,
            );
            global_clock.merge_deltas([leaf_clk.take_delta()]);
            let claim = match claim_res {
                Ok(claim) => claim,
                Err(cert::ViprError::ProofCapExceeded { .. }) => {
                    return Ok((None, search::ViprStatus::BudgetCapped));
                }
                Err(err) => return Err(search::SearchError::from(err)),
            };
            match rec.record_leaf(open_id, claim) {
                Ok(()) => {}
                Err(cert::ViprError::ProofCapExceeded { .. }) => {
                    return Ok((None, search::ViprStatus::BudgetCapped));
                }
                Err(err) => return Err(search::SearchError::from(err)),
            }
        }
    }

    let inc_vals = incumbent.map(|i| i.point.values.as_slice());
    let inc_act = incumbent.map(|i| &i.point.objective);
    let emitted = match rec.finish_and_emit(inc_vals, inc_act, None) {
        Ok(emitted) => emitted,
        Err(cert::ViprError::ProofCapExceeded { .. }) => {
            return Ok((None, search::ViprStatus::BudgetCapped));
        }
        Err(err) => return Err(search::SearchError::from(err)),
    };
    let status = if emitted.proven {
        search::ViprStatus::Certified
    } else {
        search::ViprStatus::NotProven
    };

    Ok((Some(emitted), status))
}

#[cfg(test)]
mod tests {

    #[test]
    fn combine_vipr_status_preserves_budget_capped_and_not_proven() {
        assert_eq!(
            super::combine_vipr_status(
                crate::ViprStatus::NotRequested,
                crate::ViprStatus::Certified
            ),
            crate::ViprStatus::Certified
        );
        assert_eq!(
            super::combine_vipr_status(
                crate::ViprStatus::BudgetCapped,
                crate::ViprStatus::Certified
            ),
            crate::ViprStatus::BudgetCapped
        );
        assert_eq!(
            super::combine_vipr_status(crate::ViprStatus::Certified, crate::ViprStatus::NotProven),
            crate::ViprStatus::NotProven
        );
        assert_eq!(
            super::combine_vipr_status(
                crate::ViprStatus::NotProven,
                crate::ViprStatus::BudgetCapped
            ),
            crate::ViprStatus::BudgetCapped
        );
    }

    #[cfg(feature = "vipr")]
    #[test]
    fn record_level_vipr_updates_in_place_and_keeps_budget_capped() {
        use milp_core::problem::objective;

        let mut entries = Vec::new();
        let l0 = objective::LevelId::new(0);
        let l1 = objective::LevelId::new(1);
        super::record_level_vipr(&mut entries, l0, crate::ViprStatus::NotProven, None);
        super::record_level_vipr(&mut entries, l0, crate::ViprStatus::Certified, None);
        assert_eq!(entries.len(), 1);
        assert_eq!(
            entries.first().map(|e| e.1),
            Some(crate::ViprStatus::Certified)
        );

        super::record_level_vipr(&mut entries, l1, crate::ViprStatus::BudgetCapped, None);
        super::record_level_vipr(&mut entries, l1, crate::ViprStatus::NotProven, None);
        assert_eq!(entries.len(), 2);
        assert_eq!(
            entries.get(1).map(|e| e.1),
            Some(crate::ViprStatus::BudgetCapped)
        );
    }
}
