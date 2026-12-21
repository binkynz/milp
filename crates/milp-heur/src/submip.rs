//! Auxiliary sub-MIP projection, lifting, exact verification, and runner dispatch.
//!
//! Lowers arbitrary LNS sub-problems (variable fixings, extra linear Hamming or
//! objective cutoff rows, and optional Hamming proximity objectives) into
//! compact child [`problem::Problem`] instances, delegates solving strictly to a
//! caller-supplied sequential inline [`SubSolveRunner`], and validates every
//! candidate against the full original model before returning.
//!
//! Follows Danna, Rothberg, and Le Pape (2005), *Exploring Relaxation Induced
//! Neighborhoods to Improve MIP Solutions*, Mathematical Programming 102(1):71-90.

use num_traits::Zero as _;

use milp_core::{clock, domain, problem};
use milp_exact::number;
use milp_model::kernel::model;
use milp_model::policy;

pub use self::runner::{
    SubMipExtraInput, SubMipOutcome, SubMipReach, SubMipSearchMode, SubSolveRequest,
    SubSolveRunner, WarmBasisHint,
};
use crate::{self as heur, verify};

mod build;
mod runner;

#[cfg(test)]
mod tests;

/// Additional linear constraint inserted into an auxiliary sub-MIP.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubMipExtraRow {
    /// Original-column sparse terms `(col, coeff)`.
    pub terms: Vec<(problem::column::Id, i64)>,
    /// Exact shifted right-hand activity range.
    pub range: domain::Range,
}

/// Early-stopping policy once an auxiliary sub-MIP discovers an accepted candidate.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SubMipStopMode {
    /// Halt immediately after finding the first accepted improving candidate.
    StopOnFirst,
    /// Continue searching within budget to sharpen candidate objective quality.
    ContinueImproving,
}

/// Complete specification of an LNS or polishing auxiliary sub-MIP.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SubMipSpec {
    /// Integer columns pinned to exact integer values inside the child sub-MIP.
    pub fixed_integers: Vec<(problem::column::Id, i64)>,
    /// Optional domain bound tightenings applied to unfixed integer columns inside the child sub-MIP.
    pub tightened_bounds: Vec<(problem::column::Id, domain::Side, i64)>,
    /// Additional Hamming, distance, or objective-cutoff rows in original column IDs.
    pub extra_rows: Vec<SubMipExtraRow>,
    /// Optional replacement objective terms (used by `Proximity` Hamming search).
    pub override_objective: Option<Vec<(problem::column::Id, i64)>>,
    /// Optional exact strict-improvement cutoff evaluated on the original objective.
    pub cutoff_objective_upper: Option<number::Rational>,
    /// Heuristic source tag applied to verified candidates.
    pub source: heur::CandidateSource,
    /// Heuristic rule identity credited with sub-MIP work and outcomes.
    pub rule: Option<heur::RuleFamily>,
    /// Zero-based active lexicographic objective level slot (`0` for primary objective).
    pub active_slot: usize,
    /// Early-stopping behavior once an accepted candidate is discovered.
    pub stop_mode: SubMipStopMode,
}

impl SubMipSpec {
    /// Constructs a [`SubMipSpec`] with pinned integer values and standard defaults.
    #[must_use]
    pub fn from_fixed(
        fixed_integers: Vec<(problem::column::Id, i64)>,
        source: heur::CandidateSource,
        rule: Option<heur::RuleFamily>,
    ) -> Self {
        Self {
            fixed_integers,
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: None,
            source,
            rule,
            active_slot: 0,
            stop_mode: SubMipStopMode::ContinueImproving,
        }
    }
}

/// Projected auxiliary sub-problem linking reduced columns back to the original kernel model.
pub struct ProjectedSubModel {
    sub_prob: problem::Problem,
    fixed_dense: Vec<Option<i64>>,
    new_to_old: Vec<usize>,
}

impl ProjectedSubModel {
    /// Projects `km` under `spec` and `extra_cols` within `frame`, returning `Ok(None)` when
    /// infeasible or budget-expired.
    pub fn build(
        km: &model::Model,
        spec: &SubMipSpec,
        extra_cols: &[problem::column::Column],
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<Option<Self>, heur::HeurError> {
        build::build_sub_model(km, spec, extra_cols, frame)
    }

    /// Returns the projected sub-problem formulation.
    #[must_use]
    pub const fn sub_prob(&self) -> &problem::Problem {
        &self.sub_prob
    }

    /// Returns the recommended bounded presolve sub-tick cap for this projected sub-problem.
    #[must_use]
    pub fn presolve_cap_sub_ticks(&self, total_cap_sub_ticks: u64) -> u64 {
        let (sub_nnz, _) = problem_total_nnz(&self.sub_prob);
        submip_presolve_cap_sub_ticks(total_cap_sub_ticks, sub_nnz)
    }

    /// Returns whether `spec.cutoff_objective_upper` is strictly enforced on a pure-integer
    /// final objective level so no equal-objective tie can remain feasible in `sub_prob`.
    #[must_use]
    pub fn is_cutoff_exact_strict(&self, orig_km: &model::Model, spec: &SubMipSpec) -> bool {
        if spec.override_objective.is_some() || spec.cutoff_objective_upper.is_none() {
            return false;
        }
        let Some(orig_lvl) = orig_km.levels().get(spec.active_slot) else {
            return false;
        };
        if orig_lvl.position != problem::objective::Position::Last {
            return false;
        }
        let orig_terms = orig_km.level_terms(spec.active_slot);
        orig_terms.iter().all(|t| {
            orig_km
                .columns()
                .get(t.column.slot())
                .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
        }) && build::compute_cutoff_bound_i64(orig_km, &self.fixed_dense, spec).is_some()
    }

    /// Maps a point in projected sub-problem coordinates back to `orig_km` and verifies
    /// feasibility, integrality, and `spec.cutoff_objective_upper`.
    pub fn verify_projected_point(
        &self,
        orig_km: &model::Model,
        proj_rats: &[number::Rational],
        spec: &SubMipSpec,
        lp_policy: &policy::LpBridgePolicy,
        cancel: Option<&clock::CancelToken>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
        let (cand, _, _) =
            map_proj_to_orig_and_verify(orig_km, self, proj_rats, spec, lp_policy, cancel, frame)?;
        Ok(cand)
    }
}

fn problem_total_nnz(prob: &problem::Problem) -> (usize, usize) {
    prob.constraints()
        .iter()
        .map(|(_, c)| match c.kind() {
            problem::constraint::ConstraintKind::Linear(lin) => lin.terms().len(),
            problem::constraint::ConstraintKind::Indicator(ind) => {
                ind.terms().len().saturating_add(1)
            }
            problem::constraint::ConstraintKind::Cardinality(card) => card.columns().len(),
            _ => 0,
        })
        .fold((0_usize, 0_usize), |(nnz, rows), len| {
            (nnz.saturating_add(len), rows.saturating_add(1))
        })
}

fn submip_presolve_cap_sub_ticks(submip_work_cap_sub_ticks: u64, nnz: usize) -> u64 {
    let nnz_wu = u64::try_from(nnz.max(1))
        .unwrap_or(u64::MAX)
        .saturating_mul(8)
        .clamp(32_768, 524_288);
    let nnz_cap = clock::DetClock::work_units_to_sub_ticks(nnz_wu);
    let budget_cap = submip_work_cap_sub_ticks / 4;

    nnz_cap.min(budget_cap)
}

/// Runs a bounded auxiliary sub-MIP on `km` matching `spec` when a runner is attached via
/// [`run_submip_with_extras`]. With no runner, returns `Ok(None)`.
pub fn run_submip(
    km: &model::Model,
    spec: &SubMipSpec,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let out = run_submip_with_extras(
        km,
        spec,
        SubMipExtraInput::default(),
        heur_policy,
        lp_policy,
        cancel,
        clock,
    )?;

    Ok(out.candidate)
}

/// Dispatches an auxiliary sub-MIP described by `spec` and `extras` to `extras.sub_solver`.
///
/// Returns `Ok(SubMipOutcome::default())` (`SubMipReach::NotRun`) when the frame is expired,
/// cancelled, sub-MIP heuristics are disabled, or `extras.sub_solver` is `None`.
pub fn run_submip_with_extras(
    km: &model::Model,
    spec: &SubMipSpec,
    extras: SubMipExtraInput<'_>,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<SubMipOutcome, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(SubMipOutcome::default());
    }
    if heur_policy.submip.enabled == policy::Switch::Off {
        return Ok(SubMipOutcome::default());
    }
    let Some(runner) = extras.sub_solver else {
        return Ok(SubMipOutcome::default());
    };
    let nested = SubMipExtraInput {
        sub_solver: None,
        ..extras
    };
    runner.solve_submip(
        SubSolveRequest {
            km,
            spec,
            extras: nested,
            heur_policy,
            lp_policy,
        },
        cancel,
        clock,
    )
}

fn accepts_active_cutoff(
    orig_km: &model::Model,
    spec: &SubMipSpec,
    values: &[number::Rational],
) -> bool {
    let Some(ref cutoff) = spec.cutoff_objective_upper else {
        return true;
    };
    let cand_active_obj = verify::evaluate_level_objective_exact(orig_km, spec.active_slot, values);
    let is_last_level = orig_km
        .levels()
        .get(spec.active_slot)
        .is_some_and(|lvl| lvl.position == problem::objective::Position::Last);
    if is_last_level {
        cand_active_obj < *cutoff
    } else {
        cand_active_obj <= *cutoff
    }
}

fn evaluate_override_objective(
    orig_km: &model::Model,
    proj: &ProjectedSubModel,
    proj_rats: &[number::Rational],
    cand_values: &[number::Rational],
    ovr: &[(problem::column::Id, i64)],
) -> number::Rational {
    let mut acc = num_rational::BigRational::zero();
    for &(col, coeff) in ovr {
        if coeff == 0 {
            continue;
        }
        let val_opt = if col.slot() < orig_km.num_cols() {
            cand_values.get(col.slot())
        } else {
            proj.new_to_old
                .iter()
                .position(|&oc| oc == col.slot())
                .and_then(|pc| proj_rats.get(pc))
        };
        if let Some(v) = val_opt {
            acc += v.to_big_rational() * num_bigint::BigInt::from(coeff);
        }
    }

    number::Rational::from_big(acc)
}

fn map_proj_to_orig_and_verify(
    orig_km: &model::Model,
    proj: &ProjectedSubModel,
    proj_rats: &[number::Rational],
    spec: &SubMipSpec,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<
    (
        Option<heur::PrimalCandidate>,
        Option<number::Rational>,
        bool,
    ),
    heur::HeurError,
> {
    let ncols = orig_km.num_cols();
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.saturating_mul(3).div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut orig_rats = vec![number::Rational::zero(); ncols];
    for (old_c, slot_ref) in orig_rats.iter_mut().enumerate() {
        if let Some(fv) = proj.fixed_dense.get(old_c).copied().flatten() {
            *slot_ref = number::Rational::from(fv);
        }
    }
    for (sub_c, &old_c) in proj.new_to_old.iter().enumerate() {
        if let (Some(slot_ref), Some(r)) = (orig_rats.get_mut(old_c), proj_rats.get(sub_c)) {
            *slot_ref = r.clone();
        }
    }

    let mut orig_vals = vec![0_i64; ncols];
    let mut all_ints_exact = true;
    for (c, (cs, r)) in orig_km.columns().iter().zip(orig_rats.iter()).enumerate() {
        if cs.integrality != problem::column::Integrality::Integer {
            continue;
        }
        let val = if let Some(iv) = r.as_i128().and_then(|v| i64::try_from(v).ok()) {
            if !verify::in_endpoint_box_i64(cs.lower, cs.upper, iv) {
                all_ints_exact = false;
            }
            verify::clamp_i64_to_box(cs.lower, cs.upper, iv)
        } else {
            all_ints_exact = false;
            let f = verify::rational_to_f64(r).unwrap_or(0.0);
            verify::round_f64_in_box(cs.lower, cs.upper, f)
        };
        if let Some(slot_ref) = orig_vals.get_mut(c) {
            *slot_ref = val;
        }
    }

    if all_ints_exact
        && spec.override_objective.is_none()
        && verify::has_continuous_columns(orig_km)
    {
        let target = verify::completion_stage::CompletionTarget::new(
            spec.source,
            spec.rule,
            false,
            spec.active_slot,
        );
        if let Some(cand) = verify::check::verify_rational_candidate_at(
            orig_km,
            None,
            orig_rats,
            target,
            frame.clock_mut(),
        )? && accepts_active_cutoff(orig_km, spec, &cand.values)
        {
            return Ok((Some(cand), None, false));
        }
    }

    let engine_before = frame.clock_mut().family_count(clock::CounterFamily::Engine);
    let fact_before = frame
        .clock_mut()
        .family_count(clock::CounterFamily::Factorisation);
    let cand_opt = verify::complete_and_verify_target(
        orig_km,
        &orig_vals,
        lp_policy,
        verify::completion_stage::CompletionTarget::new(
            spec.source,
            spec.rule,
            false,
            spec.active_slot,
        ),
        cancel,
        frame.clock_mut(),
    )?;
    let solved_lp = frame.clock_mut().family_count(clock::CounterFamily::Engine) > engine_before
        || frame
            .clock_mut()
            .family_count(clock::CounterFamily::Factorisation)
            > fact_before;

    let Some(cand) = cand_opt else {
        return Ok((None, None, solved_lp));
    };
    if !accepts_active_cutoff(orig_km, spec, &cand.values) {
        return Ok((None, None, solved_lp));
    }

    let ovr_obj = spec
        .override_objective
        .as_ref()
        .map(|ovr| evaluate_override_objective(orig_km, proj, proj_rats, &cand.values, ovr));

    Ok((Some(cand), ovr_obj, solved_lp))
}
