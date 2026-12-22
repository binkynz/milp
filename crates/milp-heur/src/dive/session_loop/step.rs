//! Single diving LP step evaluation, atomic rollback, and basis-error filtering.

use milp_core::{clock, problem};
use milp_model::kernel::{model, propagation, structure, trail, trail_scope};
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;
use milp_simplex::session::{snapshot as simplex_snapshot, trail as simplex_trail};

use super::super::branch;
use super::super::tail;
use crate as heur;

pub(super) enum DiveStepOutcome {
    Accept(f64, Vec<f64>),
    Early(crate::verify::completion_stage::RuleOutcome),
    Reject,
}

pub(super) struct DiveLpStepEnv<'a> {
    pub(super) km: &'a model::Model,
    pub(super) st: &'a structure::Structure,
    pub(super) level_id: problem::objective::LevelId,
    pub(super) req_template: session::LpRequest,
    pub(super) obj_coeffs: &'a [f64],
    pub(super) obj_i64: &'a [i64],
    pub(super) lp_policy: &'a policy::LpBridgePolicy,
    pub(super) target: crate::verify::completion_stage::CompletionTarget,
    pub(super) lp_cost_hint_sub_ticks: Option<u64>,
    pub(super) lp_cutoff: Option<i64>,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

pub(super) struct DiveLpStepCtx<'a> {
    pub(super) env: &'a DiveLpStepEnv<'a>,
    pub(super) cur_obj: f64,
    pub(super) cur_primal: &'a [f64],
    pub(super) lp: &'a mut session::LpSession,
    pub(super) synced_lp_len: &'a mut usize,
    pub(super) clk_rem: u64,
}

pub(super) fn eval_dive_lp_step(
    step: &mut DiveLpStepCtx<'_>,
    tr_ref: &mut trail::Trail,
    prop_ref: &mut propagation::Propagation,
    s_clk: &mut clock::DetClock,
) -> Result<DiveStepOutcome, heur::HeurError> {
    let env = step.env;
    let ok =
        branch::propagate_dive_step(prop_ref, tr_ref, env.st, env.level_id, step.clk_rem, s_clk)?
            && branch::sync_dive_trail_into_lp(tr_ref, step.synced_lp_len, step.lp, s_clk)?;
    if !ok {
        return Ok(DiveStepOutcome::Reject);
    }
    match step.lp.solve(env.req_template, env.cancel, s_clk)? {
        session::LpOutcome::Optimal {
            objective_approx,
            primal,
            ..
        } => {
            let next_obj = if objective_approx.is_finite() {
                objective_approx
            } else {
                s_clk.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(env.obj_coeffs.len().div_ceil(8).max(1)).unwrap_or(1),
                );
                branch::obj_dot(env.obj_coeffs, &primal)
            };
            if env
                .lp_cutoff
                .is_none_or(|cut| next_obj <= (cut as f64) + 1e-6)
            {
                Ok(DiveStepOutcome::Accept(next_obj, primal))
            } else {
                Ok(DiveStepOutcome::Reject)
            }
        }
        session::LpOutcome::Unsolved { .. } => {
            let mut tail_ctx = tail::TailCompleteInput {
                km: env.km,
                st: env.st,
                level_id: env.level_id,
                cur_trail: tr_ref,
                prop: prop_ref,
                primal: step.cur_primal,
                obj_i64: env.obj_i64,
                lp_policy: env.lp_policy,
                target: env.target,
                sweep_cap: None,
                cancel: env.cancel,
            };
            Ok(
                match tail::try_unsolved_step_tail(
                    &mut tail_ctx,
                    env.lp_cost_hint_sub_ticks,
                    env.lp_cutoff,
                    step.cur_obj,
                    s_clk,
                )? {
                    Some(found) => DiveStepOutcome::Early(found),
                    None => DiveStepOutcome::Reject,
                },
            )
        }
        session::LpOutcome::Infeasible { .. } | session::LpOutcome::Cutoff { .. } => {
            Ok(DiveStepOutcome::Reject)
        }
    }
}

pub(super) fn finish_dive_lp_step(
    lp: &mut session::LpSession,
    lp_mark: simplex_trail::Mark,
    scope: trail_scope::PropagationScope<'_>,
    s_clk: &mut clock::DetClock,
    res: Result<DiveStepOutcome, heur::HeurError>,
) -> Result<DiveStepOutcome, heur::HeurError> {
    match res {
        Ok(DiveStepOutcome::Accept(next_obj, primal)) => {
            scope.commit();
            Ok(DiveStepOutcome::Accept(next_obj, primal))
        }
        Ok(other) => {
            scope.rollback_and_record(s_clk);
            lp.undo(lp_mark)?;
            Ok(other)
        }
        Err(err) => {
            scope.rollback_and_record(s_clk);
            if let Err(undo_err) = lp.undo(lp_mark)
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
            Err(err)
        }
    }
}

pub(super) fn ignore_non_invariant_basis_error(
    err: session::SessionError,
) -> Result<(), heur::HeurError> {
    match err {
        session::SessionError::Basis {
            error:
                basis::BridgeBasisError::RestoreFailed {
                    error:
                        simplex_snapshot::Error::Foreign
                        | simplex_snapshot::Error::Rows { .. }
                        | simplex_snapshot::Error::Statuses { .. }
                        | simplex_snapshot::Error::Basics { .. }
                        | simplex_snapshot::Error::Weights { .. }
                        | simplex_snapshot::Error::Weight { .. },
                },
        } => Ok(()),
        other => Err(other.into()),
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, invariant, problem};
    use milp_model::kernel::{model, propagation, trail, trail_scope};
    use milp_model::lp_bridge::{basis, session};
    use milp_model::policy;
    use milp_simplex::session::{snapshot as simplex_snapshot, trail as simplex_trail};

    fn single_int_model() -> model::Model {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        b.add_linear(
            [(x0, 1_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("r0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        model::Model::from_problem(&b.build().expect("prob")).expect("km")
    }

    #[test]
    fn ignore_non_invariant_basis_error_allowlists_compat_variants_only() {
        for snap_err in [
            simplex_snapshot::Error::Foreign,
            simplex_snapshot::Error::Rows {
                snapshot: 2,
                engine: 1,
            },
            simplex_snapshot::Error::Statuses { given: 1, model: 2 },
            simplex_snapshot::Error::Basics { basic: 1, rows: 2 },
            simplex_snapshot::Error::Weights { given: 1, rows: 2 },
            simplex_snapshot::Error::Weight { at: 0 },
        ] {
            let err = session::SessionError::Basis {
                error: basis::BridgeBasisError::RestoreFailed { error: snap_err },
            };
            super::ignore_non_invariant_basis_error(err).expect("compat variant ignored");
        }

        let other = session::SessionError::UnknownColumn { slot: 3 };
        assert!(super::ignore_non_invariant_basis_error(other).is_err());
    }

    #[test]
    fn finish_dive_lp_step_unwinds_lp_and_trail_on_early_error() {
        let km = single_int_model();
        let x0 = km.columns().first().expect("x0").id;
        let mut lp = session::LpSession::from_kernel_model(&km, policy::LpBridgePolicy::default())
            .expect("lp");
        let mut cur_trail = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(std::sync::Arc::new(km.clone()));
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let lp_mark = lp.mark();
        let mut scope = trail_scope::PropagationScope::new(&mut cur_trail, &mut prop);
        let _ = scope
            .trail_mut()
            .push_decision(trail::Literal::lower(x0, 4))
            .expect("push");
        let _ = lp
            .tighten_column(x0, domain::Side::Lower, 4)
            .expect("tighten lp");

        let res = super::finish_dive_lp_step(
            &mut lp,
            lp_mark,
            scope,
            &mut clk,
            Err(crate::HeurError::Invariant(invariant::Error::new(
                &"test::dive_early_err",
            ))),
        );
        assert!(matches!(res, Err(crate::HeurError::Invariant(_))));
        assert_eq!(
            lp.column_bounds(x0),
            Some(domain::Bounds::new(0, 10).expect("root bounds"))
        );
        assert_eq!(cur_trail.entries().len(), 0);
        assert_eq!(
            cur_trail.box_of(x0).map(|bx| (bx.lower, bx.upper)),
            Some((domain::Endpoint::Finite(0), domain::Endpoint::Finite(10)))
        );
    }

    #[test]
    fn finish_dive_lp_step_escalates_fatal_lp_undo_error_and_rolls_back_trail() {
        let km = single_int_model();
        let x0 = km.columns().first().expect("x0").id;
        let mut lp1 = session::LpSession::from_kernel_model(&km, policy::LpBridgePolicy::default())
            .expect("lp1");
        let lp2 = session::LpSession::from_kernel_model(&km, policy::LpBridgePolicy::default())
            .expect("lp2");
        let foreign_mark = lp2.mark();

        let mut cur_trail = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(std::sync::Arc::new(km.clone()));
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut scope = trail_scope::PropagationScope::new(&mut cur_trail, &mut prop);
        let _ = scope
            .trail_mut()
            .push_decision(trail::Literal::lower(x0, 5))
            .expect("push");

        let res = super::finish_dive_lp_step(
            &mut lp1,
            foreign_mark,
            scope,
            &mut clk,
            Err(crate::HeurError::Invariant(invariant::Error::new(
                &"test::dive_step_err",
            ))),
        );
        assert!(matches!(
            res,
            Err(crate::HeurError::LpSession(session::SessionError::Trail {
                error: simplex_trail::Error::Foreign { .. }
            }))
        ));
        assert_eq!(cur_trail.entries().len(), 0);
        assert_eq!(
            cur_trail.box_of(x0).map(|bx| (bx.lower, bx.upper)),
            Some((domain::Endpoint::Finite(0), domain::Endpoint::Finite(10)))
        );
    }
}
