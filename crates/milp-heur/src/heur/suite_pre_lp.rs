//! Pre-LP lock-fixing follow-up sub-MIP execution helper.

use milp_core::{clock, problem};
use milp_model::policy;

use crate::heur::{self, adapter, neighborhood, submip, suite};

#[inline(never)]
pub(super) fn run_pre_lp_fixing_submip(
    req: &suite::SuiteStageRequest<'_>,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    fixed: &[(problem::column::Id, i64)],
    cap_sub_ticks: u64,
    clock: &mut clock::DetClock,
) -> Result<(submip::SubMipOutcome, u64, u64), heur::HeurError> {
    let fix_mark = adapter::HeurClockMark::start(clock);
    let mut fix_frame = clock.push_frame_sub_ticks(cap_sub_ticks);
    let fix_heur_policy = adapter::cap_submip_policy(*heur_policy, cap_sub_ticks);
    let mut fspec = submip::SubMipSpec::from_fixed(
        fixed.to_vec(),
        heur::CandidateSource::Rens,
        Some(heur::RuleFamily::LockFixing),
    );
    fspec.active_slot = req.active_slot;
    fspec.stop_mode = neighborhood::SubMipStopMode::StopOnFirst;
    let sub_out = submip::run_submip_with_extras(
        req.model,
        &fspec,
        submip::SubMipExtraInput::with_presolver(
            None,
            submip::SubMipSearchMode::Optimality,
            req.sub_presolver,
        ),
        &fix_heur_policy,
        lp_policy,
        req.cancel,
        fix_frame.clock_mut(),
    )?;
    let _ = fix_frame.finish();
    let (spent, lp_sub) = fix_mark.finish(clock);

    Ok((sub_out, spent, lp_sub))
}
