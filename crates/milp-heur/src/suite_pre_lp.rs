//! Pre-LP lock-fixing follow-up sub-MIP execution helper.

use milp_core::{clock, problem};
use milp_model::kernel::model;
use milp_model::policy;

use crate::{self as heur, adapter, scheduler, submip, suite};

/// Minimum useful budget for a pre-LP partial-fixing sub-MIP on `km` (scaled from setup cost).
pub(super) fn lock_fixing_submip_min_sub(km: &model::Model) -> u64 {
    scheduler::LnsCostPrior::for_model(&clock::FamilyWeights::default(), km, 0)
        .setup_sub_ticks
        .saturating_mul(2)
        .max(clock::DetClock::work_units_to_sub_ticks(4_096))
}

/// Budget of the pre-LP partial-fixing sub-MIP that follows a lock-fixing rule fixing at
/// least half of its free integers, or `None` when that sub-MIP does not run.
pub(super) fn lock_fixing_submip_budget(
    heur_policy: &policy::HeurPolicy,
    req: &suite::SuiteStageRequest<'_>,
    rule: heur::RuleFamily,
    partial: Option<&adapter::context::LockFixingPartialFixing>,
    search_spent: u64,
) -> Option<u64> {
    let pf = partial?;
    if req.stage != heur::ExecutionStage::PreLp
        || rule != heur::RuleFamily::LockFixing
        || pf.free_integers == 0
        || pf.fixed.is_empty()
        || pf.fixed.len().saturating_mul(2) < pf.free_integers
        || heur_policy.submip.enabled != policy::Switch::On
    {
        return None;
    }
    let raw = adapter::context::pre_lp_fixing_submip_cap_sub(req.model, &heur_policy.submip);
    let avail = req
        .stage_budget_sub_ticks
        .map_or(raw, |cap| raw.min(cap.saturating_sub(search_spent)));
    let gate = lock_fixing_submip_min_sub(req.model);

    (avail >= gate).then_some(avail)
}

#[inline(never)]
pub(super) fn run_pre_lp_fixing_submip(
    req: &suite::SuiteStageRequest<'_>,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    fixed: &[(problem::column::Id, i64)],
    cap_sub_ticks: u64,
    clock: &mut clock::DetClock,
) -> Result<(submip::SubMipOutcome, u64, u64), heur::HeurError> {
    let fix_mark = adapter::context::HeurClockMark::start(clock);
    let mut fix_frame = clock.push_frame_sub_ticks(cap_sub_ticks);
    let fix_heur_policy = adapter::context::cap_submip_policy(*heur_policy, cap_sub_ticks);
    let mut fspec = submip::SubMipSpec::from_fixed(
        fixed.to_vec(),
        heur::CandidateSource::Rens,
        Some(heur::RuleFamily::LockFixing),
    );
    fspec.active_slot = req.active_slot;
    fspec.stop_mode = submip::SubMipStopMode::StopOnFirst;
    let sub_out = submip::run_submip_with_extras(
        req.model,
        &fspec,
        submip::SubMipExtraInput::with_presolver(
            None,
            submip::SubMipSearchMode::Optimality,
            req.sub_presolver,
        )
        .with_sub_solver(req.sub_solver),
        &fix_heur_policy,
        lp_policy,
        req.cancel,
        fix_frame.clock_mut(),
    )?;
    let _ = fix_frame.finish();
    let (spent, lp_sub) = fix_mark.finish(clock);

    Ok((sub_out, spent, lp_sub))
}
