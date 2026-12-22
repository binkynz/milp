//! Working-LP objective switching, metering, and undo error precedence for skeleton completion.

use milp_core::{clock, problem};
use milp_model::kernel::model;
use milp_model::lp_bridge::{basis, completion_working, session};
use milp_model::policy;
use milp_simplex::session::trail as simplex_trail;

use crate as heur;

pub(super) struct WorkingSolveInput<'a> {
    pub(super) km: &'a model::Model,
    pub(super) active_slot: usize,
    pub(super) fixed: &'a [(problem::column::Id, i64)],
    pub(super) budget: policy::DetBudget,
    pub(super) warm: Option<&'a basis::BasisState>,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

/// Completes fixed integers on `lp`, temporarily switching objective when `km` has multiple
/// levels and `lp.active_objective_slot()` does not already match `input.active_slot`.
pub(super) fn run_on_working_lp(
    lp: &mut session::LpSession,
    input: WorkingSolveInput<'_>,
    clk: &mut clock::DetClock,
) -> Result<completion_working::WorkingCompletion, heur::HeurError> {
    let mut obj_mark = None;
    if input.km.levels().len() > 1 && lp.active_objective_slot() != Some(input.active_slot) {
        let mark = lp.mark();
        lp.activate_objective(input.active_slot)?;
        clk.record(
            clock::CounterFamily::Setup,
            u64::try_from(input.km.num_cols().div_ceil(8).max(1)).unwrap_or(1),
        );
        obj_mark = Some(mark);
    }
    let done_res = completion_working::complete_on_working_lp(
        lp,
        input.km,
        input.fixed,
        input.budget,
        input.warm,
        input.cancel,
        clk,
    );
    finish_with_obj_mark(lp, obj_mark, done_res, clk)
}

fn finish_with_obj_mark(
    lp: &mut session::LpSession,
    obj_mark: Option<simplex_trail::Mark>,
    res: Result<completion_working::WorkingCompletion, session::SessionError>,
    clk: &mut clock::DetClock,
) -> Result<completion_working::WorkingCompletion, heur::HeurError> {
    match (res, obj_mark) {
        (Ok(done), Some(mark)) => {
            lp.undo(mark)?;
            clk.record(clock::CounterFamily::Setup, 1);
            Ok(done)
        }
        (Err(err), Some(mark)) => {
            if let Err(undo_err) = lp.undo(mark)
                && matches!(
                    undo_err,
                    session::SessionError::Trail {
                        error: simplex_trail::Error::Invariant(_)
                            | simplex_trail::Error::Stale { .. }
                            | simplex_trail::Error::Foreign { .. },
                    }
                )
            {
                return Err(undo_err.into());
            }
            Err(err.into())
        }
        (res, None) => res.map_err(Into::into),
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};
    use milp_model::kernel::model;
    use milp_model::lp_bridge::{completion, completion_working, session};
    use milp_model::policy;
    use milp_simplex::session::trail as simplex_trail;

    fn two_level_model() -> model::Model {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 5).expect("x0");
        let c0 = b.add_continuous(0, 5).expect("c0");
        b.add_linear(
            [(x0, 1_i64), (c0, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("r0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(c0, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l1");
        model::Model::from_problem(&b.build().expect("prob")).expect("km")
    }

    #[test]
    fn run_on_working_lp_meters_real_objective_switch_only() {
        let km = two_level_model();
        let x0 = km.columns().first().expect("x0").id;
        let mut lp = session::LpSession::from_kernel_model(&km, policy::LpBridgePolicy::default())
            .expect("lp");
        let budget = policy::DetBudget::from_ticks(100_000);
        let fixed = [(x0, 1_i64)];

        // Slot 0 is already active: no objective-switch Setup work beyond completion itself.
        let mut clk_same =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let same_res = super::run_on_working_lp(
            &mut lp,
            super::WorkingSolveInput {
                km: &km,
                active_slot: 0,
                fixed: &fixed,
                budget,
                warm: None,
                cancel: None,
            },
            &mut clk_same,
        )
        .expect("same slot ok");
        assert!(matches!(
            same_res.status,
            completion::CompletionStatus::OptimalExact { .. }
        ));
        let same_setup = clk_same.family_count(clock::CounterFamily::Setup);

        // Slot 1 switches objective and restores it: charges Setup for both switch and undo.
        let mut clk_switch =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let switch_res = super::run_on_working_lp(
            &mut lp,
            super::WorkingSolveInput {
                km: &km,
                active_slot: 1,
                fixed: &fixed,
                budget,
                warm: None,
                cancel: None,
            },
            &mut clk_switch,
        )
        .expect("switch slot ok");
        assert!(matches!(
            switch_res.status,
            completion::CompletionStatus::OptimalExact { .. }
        ));
        let switch_setup = clk_switch.family_count(clock::CounterFamily::Setup);
        assert!(
            switch_setup >= same_setup.saturating_add(2),
            "expected switch+undo Setup charge (switch={switch_setup}, same={same_setup})"
        );
        assert_eq!(lp.active_objective_slot(), Some(0));

        // When slot 1 is already active, run_on_working_lp skips both switch and undo.
        lp.activate_objective(1).expect("pre-switch");
        let mut clk_pre =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let pre_res = super::run_on_working_lp(
            &mut lp,
            super::WorkingSolveInput {
                km: &km,
                active_slot: 1,
                fixed: &fixed,
                budget,
                warm: None,
                cancel: None,
            },
            &mut clk_pre,
        )
        .expect("already active slot 1 ok");
        assert!(matches!(
            pre_res.status,
            completion::CompletionStatus::OptimalExact { .. }
        ));
        assert_eq!(lp.active_objective_slot(), Some(1));
        assert_eq!(
            clk_pre.family_count(clock::CounterFamily::Setup),
            same_setup
        );
    }

    #[test]
    fn finish_with_obj_mark_escalates_fatal_undo_and_preserves_original_err_otherwise() {
        let km = two_level_model();
        let mut lp1 = session::LpSession::from_kernel_model(&km, policy::LpBridgePolicy::default())
            .expect("lp1");
        let lp2 = session::LpSession::from_kernel_model(&km, policy::LpBridgePolicy::default())
            .expect("lp2");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

        let orig = session::SessionError::UnknownColumn { slot: 99 };
        let res_foreign =
            super::finish_with_obj_mark(&mut lp1, Some(lp2.mark()), Err(orig.clone()), &mut clk);
        assert!(matches!(
            res_foreign,
            Err(crate::HeurError::LpSession(session::SessionError::Trail {
                error: simplex_trail::Error::Foreign { .. }
            }))
        ));

        let valid_mark = lp1.mark();
        lp1.activate_objective(1).expect("switch");
        let res_ok_undo =
            super::finish_with_obj_mark(&mut lp1, Some(valid_mark), Err(orig), &mut clk);
        assert!(matches!(
            res_ok_undo,
            Err(crate::HeurError::LpSession(
                session::SessionError::UnknownColumn { slot: 99 }
            ))
        ));

        let res_none = super::finish_with_obj_mark(
            &mut lp1,
            None,
            Ok(completion_working::WorkingCompletion {
                status: completion::CompletionStatus::Undecided,
                resume_basis: None,
                cutoff_dominated: false,
            }),
            &mut clk,
        );
        assert!(res_none.is_ok());
    }
}
