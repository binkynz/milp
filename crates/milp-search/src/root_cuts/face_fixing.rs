//! Exact reduced-cost fixing of the root box from a proven LP bound and the incumbent cutoff.

use milp_core::{clock, domain, invariant, problem, space, util};
use milp_exact::number;
use milp_model::kernel::{cert_policy, trail as kernel_trail};
use milp_model::lp_bridge::{session, verify};
use milp_model::policy;
use milp_simplex::bound;

use crate as search;
use crate::branch::{reduced_costs, state, trail};

/// What [`fix_root_face`] did to the root box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FaceFixing {
    /// No bound moved, or fixing does not apply here.
    Unchanged,
    /// At least one bound moved.
    Tightened,
    /// No point of the root box passes the cutoff, so the incumbent is optimal.
    Closed,
}

/// Proven root bound and incumbent that [`fix_root_face`] fixes against.
pub(crate) struct FaceFixingRequest<'a> {
    pub(crate) ctx: &'a state::LevelContext,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    /// Exact LP bound with the reduced costs of the same dual proof.
    pub(crate) raw: &'a verify::RawReducedCostBundle,
    pub(crate) incumbent: Option<&'a search::IncumbentRecord>,
    /// Fractional lazy rows keep a crossing LP bound from closing the root.
    pub(crate) has_frac_lazy: bool,
}

/// Root state that receives the fixings.
pub(crate) struct FaceFixingMuts<'a> {
    pub(crate) lp: &'a mut session::LpSession,
    pub(crate) root_trail: &'a mut trail::BranchTrail,
    pub(crate) fixings: &'a mut reduced_costs::GlobalFixingTable,
    pub(crate) deltas: &'a mut Vec<trail::PendingBoundDelta>,
}

/// Tightens the root box to the points that pass the incumbent cutoff.
///
/// The cutoff is strict wherever ties cannot matter, so the box may drop the incumbent itself:
/// callers must read an empty box as "the incumbent is optimal". Does nothing without an
/// incumbent, with root fixing off, or while a proof log is written.
pub(crate) fn fix_root_face(
    req: &FaceFixingRequest<'_>,
    muts: FaceFixingMuts<'_>,
    clock: &mut clock::DetClock,
) -> Result<FaceFixing, search::SearchError> {
    let objective = &req.ctx.objective;
    let cert_pol = cert_policy::CertificationPolicy::from_policy(req.mip_policy.cert);
    if req.mip_policy.cuts.root_fixing.is_off() || cert_pol.emit_vipr_certificate {
        return Ok(FaceFixing::Unchanged);
    }
    let Some(inc) = req.incumbent else {
        return Ok(FaceFixing::Unchanged);
    };
    let Some(cutoff_validity) = objective.base_validity.join(objective.cutoff_validity()) else {
        return Ok(FaceFixing::Unchanged);
    };
    let prob = &req.ctx.problems.problem;
    let existing = muts.fixings.active_slice(objective.active_level, None);
    let table = reduced_costs::SafeReducedCostTable::from_root_outcome(
        objective.active_level,
        cutoff_validity,
        objective.offset,
        prob,
        req.raw,
        &existing,
    );
    // Table build: two column-bound sweeps, the existing-fixing overlay, and one pass over the
    // anchored reduced costs.
    clock.record_scan(
        prob.columns()
            .len()
            .saturating_mul(2)
            .saturating_add(existing.len())
            .saturating_add(req.raw.entries.len()),
    );
    let Some(table) = table else {
        return Ok(FaceFixing::Unchanged);
    };
    let cutoff = if req.has_frac_lazy {
        inc.point.objective.clone()
    } else {
        objective.strict_rc_cutoff(prob, &inc.point.objective)
    };
    if !req.has_frac_lazy && table.bound_exceeds(&cutoff) {
        return Ok(FaceFixing::Closed);
    }
    let face_fixings = table.cutoff_fixings(&cutoff);
    // Objective-cutoff propagation: one exact gap-over-reduced-cost test per anchored entry, then
    // one trail tightening per fixing.
    clock.record(
        clock::CounterFamily::Propagation,
        util::sat_u64(req.raw.entries.len().saturating_add(face_fixings.len())),
    );

    apply_root_face_fixings(objective.active_level, cutoff_validity, &face_fixings, muts)
}

/// Reads a cut-loop outcome reached inside a box shaped by the incumbent cutoff.
///
/// Such a box holds every better point but maybe not the incumbent: an infeasible one proves the
/// incumbent optimal, and a bound above the incumbent only proves the incumbent's value.
pub(crate) fn settle_under_cutoff(
    outcome: super::RootCutLoopOutcome,
    root_trail: &trail::BranchTrail,
    incumbent: Option<&search::IncumbentRecord>,
) -> super::RootCutLoopOutcome {
    match (outcome, incumbent) {
        (super::RootCutLoopOutcome::Infeasible, Some(inc))
            if root_trail.kernel().entries().iter().any(|entry| {
                matches!(
                    entry.reason,
                    kernel_trail::TrailReason::ObjectiveCutoff { .. }
                )
            }) =>
        {
            super::RootCutLoopOutcome::Optimal {
                incumbent: inc.clone(),
                dual_bound: inc.point.objective.clone(),
                reduced_costs: None,
            }
        }
        (other, _) => other,
    }
}

/// Lowers `bound` to the incumbent value, the most a box without the incumbent can prove.
pub(crate) fn cap_at_incumbent(
    bound: Option<number::Rational>,
    incumbent: Option<&search::IncumbentRecord>,
) -> Option<number::Rational> {
    match (bound, incumbent) {
        (Some(lb), Some(inc)) if lb > inc.point.objective => Some(inc.point.objective.clone()),
        (lb, _) => lb,
    }
}

pub(super) fn apply_root_face_fixings(
    active_level: problem::objective::LevelId,
    cutoff_validity: space::validity::Validity,
    face_fixings: &[(problem::column::Id, domain::Side, i64)],
    muts: FaceFixingMuts<'_>,
) -> Result<FaceFixing, search::SearchError> {
    let mut rc_fixings = Vec::new();
    for &(col, side, val) in face_fixings {
        match muts.root_trail.tighten(
            col,
            side,
            val,
            kernel_trail::TrailReason::ObjectiveCutoff {
                level: active_level,
            },
            trail::BoxOrigin::Exact,
            false,
        ) {
            Ok(kernel_trail::TightenOutcome::Tightened) => {
                match muts.lp.tighten_column(col, side, val)? {
                    bound::Tightened::Applied | bound::Tightened::Unchanged => {}
                    bound::Tightened::Empty => {
                        return Err(search::SearchError::Invariant {
                            detail: invariant::Error::new(
                                &"root_cuts::apply_root_face_fixings::lp_box_desync",
                            ),
                        });
                    }
                }
                rc_fixings.push(reduced_costs::GlobalFixing::new(
                    col,
                    side,
                    val,
                    cutoff_validity,
                ));
                muts.deltas.push(
                    trail::PendingBoundDelta::new(col, side, val, trail::BoxOrigin::Exact)
                        .with_depth(0),
                );
            }
            Ok(kernel_trail::TightenOutcome::Unchanged) => {}
            Ok(kernel_trail::TightenOutcome::Conflict) => return Ok(FaceFixing::Closed),
            Err(err) => {
                return Err(search::SearchError::Model {
                    detail: err.to_string(),
                });
            }
        }
    }
    if rc_fixings.is_empty() {
        return Ok(FaceFixing::Unchanged);
    }
    // Updated entry count is informational; all face fixings are merged.
    let _ = muts.fixings.merge_fixings(&rc_fixings);

    Ok(FaceFixing::Tightened)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{self, builder, constraint, metadata, objective};
    use milp_core::{clock, domain, space};
    use milp_exact::{number, value};
    use milp_heur as heur;
    use milp_model::lp_bridge::{session, verify};
    use milp_model::policy;

    use crate as search;
    use crate::branch::{reduced_costs, state, trail};

    /// Shape of the objective in [`context`].
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Shape {
        Last,
        Earlier,
        Tied,
        Fractional,
    }

    /// `min 2 x0 + 10 x1` over `x0 + x1 >= 1`: the LP bound is 2 and `x1` prices out at 8.
    fn context(shape: Shape) -> (state::LevelContext, problem::column::Id) {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        let mut terms = vec![(x0, 2), (x1, 10)];
        if shape == Shape::Fractional {
            let y = mb
                .add_column(
                    problem::column::Column::bounded(
                        0,
                        1,
                        problem::column::Integrality::Continuous,
                    )
                    .expect("column"),
                )
                .expect("y");
            terms.push((y, 1));
        }
        mb.add_level(
            objective::Sense::Minimize,
            terms,
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("level");
        if shape == Shape::Earlier {
            mb.add_level(
                objective::Sense::Minimize,
                vec![(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("second level");
        }
        if shape == Shape::Tied {
            mb.tie(metadata::TieEntry::new(
                metadata::TieCoordinate::new(0),
                x0,
                1,
            ))
            .expect("tie");
        }
        let prob = Arc::new(mb.build().expect("problem"));
        let bundle = state::ProblemBundle::unreduced(prob).expect("bundle");

        (
            state::LevelContext::new(bundle, 0, None).expect("context"),
            x1,
        )
    }

    fn bundle(x1: problem::column::Id) -> verify::RawReducedCostBundle {
        verify::RawReducedCostBundle {
            lp_bound: value::Value::from_i128(2),
            entries: vec![verify::RawReducedCost {
                column: x1,
                anchor_side: domain::Side::Lower,
                session_lower: 0,
                session_upper: 1,
                abs_rc: verify::ReducedCostMagnitude::from_rational(number::Rational::from(8_i64)),
            }],
        }
    }

    fn incumbent(objective: i64) -> search::IncumbentRecord {
        crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: vec![number::Rational::from(0_i64), number::Rational::from(1_i64)],
                objective: number::Rational::from(objective),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![number::Rational::from(objective)],
        )
    }

    struct Fixed {
        result: super::FaceFixing,
        table: reduced_costs::GlobalFixingTable,
        deltas: Vec<trail::PendingBoundDelta>,
        root_trail: trail::BranchTrail,
        spent: u64,
    }

    fn fix(
        (ctx, x1): &(state::LevelContext, problem::column::Id),
        objective: Option<i64>,
        has_frac_lazy: bool,
        edit: impl FnOnce(&mut policy::MipPolicy),
    ) -> Fixed {
        let mut mip = policy::MipPolicy::default();
        edit(&mut mip);
        let mut lp =
            session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).expect("lp");
        let mut root_trail = trail::BranchTrail::from_model(&ctx.problems.kernel_model);
        let mut table = reduced_costs::GlobalFixingTable::new();
        let mut deltas = Vec::new();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
        let result = super::fix_root_face(
            &super::FaceFixingRequest {
                ctx,
                mip_policy: &mip,
                raw: &bundle(*x1),
                incumbent: objective.map(incumbent).as_ref(),
                has_frac_lazy,
            },
            super::FaceFixingMuts {
                lp: &mut lp,
                root_trail: &mut root_trail,
                fixings: &mut table,
                deltas: &mut deltas,
            },
            &mut clk,
        )
        .expect("fix");

        Fixed {
            result,
            table,
            deltas,
            root_trail,
            spent: clk.spent_sub_ticks(),
        }
    }

    #[test]
    fn a_strict_integral_cutoff_finds_the_fixing_a_tied_one_misses() {
        // Incumbent 10 leaves a gap of exactly 8, so only the strict cutoff 9 forces `x1 = 0`.
        let model = context(Shape::Last);
        let (ctx, x1) = &model;
        let fixed = fix(&model, Some(10), false, |_| {});
        assert_eq!(fixed.result, super::FaceFixing::Tightened);
        assert!(fixed.spent > 0);
        let [entry] = fixed.table.active_slice(ctx.objective.active_level, None)[..] else {
            panic!("expected one fixing");
        };
        assert_eq!(
            (entry.column, entry.side, entry.value),
            (*x1, domain::Side::Upper, 0)
        );
        assert_eq!(
            entry.validity.reach(),
            space::validity::Reach::Level(ctx.objective.active_level)
        );
        let [ref delta] = fixed.deltas[..] else {
            panic!("expected one delta");
        };
        assert_eq!((delta.column, delta.value, delta.depth), (*x1, 0, Some(0)));
    }

    #[test]
    fn ties_survive_wherever_they_can_still_matter() {
        for shape in [Shape::Earlier, Shape::Tied, Shape::Fractional] {
            let model = context(shape);
            let tied = fix(&model, Some(10), false, |_| {});
            assert_eq!(tied.result, super::FaceFixing::Unchanged);
            assert!(tied.deltas.is_empty());
            // A gap below 8 excludes `x1 = 1` even from the ties.
            let better = fix(&model, Some(9), false, |_| {});
            assert_eq!(better.result, super::FaceFixing::Tightened);
        }
        let lazy = fix(&context(Shape::Last), Some(10), true, |_| {});
        assert_eq!(lazy.result, super::FaceFixing::Unchanged);
    }

    #[test]
    fn a_bound_past_the_strict_cutoff_closes_the_root() {
        let model = context(Shape::Last);
        let closed = fix(&model, Some(2), false, |_| {});
        assert_eq!(closed.result, super::FaceFixing::Closed);
        assert!(closed.deltas.is_empty());
        assert_ne!(
            fix(&model, Some(2), true, |_| {}).result,
            super::FaceFixing::Closed
        );
        assert_ne!(
            fix(&context(Shape::Earlier), Some(2), false, |_| {}).result,
            super::FaceFixing::Closed
        );
    }

    #[test]
    fn fixing_needs_an_incumbent_the_switch_and_no_proof_log() {
        let model = context(Shape::Last);
        for fixed in [
            fix(&model, None, false, |_| {}),
            fix(&model, Some(2), false, |mip| {
                mip.cuts.root_fixing = policy::Switch::Off;
            }),
            fix(&model, Some(2), false, |mip| {
                mip.cert.mode = policy::CertifiedMode::Vipr;
            }),
        ] {
            assert_eq!(fixed.result, super::FaceFixing::Unchanged);
            assert!(fixed.deltas.is_empty());
            assert_eq!(fixed.spent, 0);
        }
    }

    #[test]
    fn a_table_from_a_strict_box_claims_nothing_about_ties() {
        let (ctx, x1) = context(Shape::Last);
        let level = ctx.objective.active_level;
        let table = |existing: &[reduced_costs::GlobalFixing]| {
            reduced_costs::SafeReducedCostTable::from_root_outcome(
                level,
                ctx.objective.base_validity,
                0,
                &ctx.problems.problem,
                &bundle(x1),
                existing,
            )
            .expect("table")
        };
        let x0 = problem::column::Id::new(0);
        let cutoff_fixing = reduced_costs::GlobalFixing::new(
            x0,
            domain::Side::Lower,
            1,
            ctx.objective.cutoff_validity(),
        );
        let global_fixing = reduced_costs::GlobalFixing::new(
            x0,
            domain::Side::Lower,
            1,
            ctx.objective.base_validity,
        );
        let value = number::Rational::from(9_i64);
        let expected = vec![(x1, domain::Side::Upper, 0)];
        assert_eq!(table(&[]).exact_optimal_face_fixings(&value), expected);
        assert_eq!(
            table(&[global_fixing]).exact_optimal_face_fixings(&value),
            expected
        );
        let strict = table(&[cutoff_fixing]);
        assert!(strict.exact_optimal_face_fixings(&value).is_empty());
        assert_eq!(strict.cutoff_fixings(&value), expected);
    }

    #[test]
    fn an_empty_box_proves_the_incumbent_only_after_a_cutoff_fixing() {
        let model = context(Shape::Last);
        let fixed = fix(&model, Some(10), false, |_| {});
        let inc = incumbent(10);
        let settle = |trail: &trail::BranchTrail, inc| {
            super::settle_under_cutoff(super::super::RootCutLoopOutcome::Infeasible, trail, inc)
        };
        let super::super::RootCutLoopOutcome::Optimal {
            incumbent: kept,
            dual_bound,
            ..
        } = settle(&fixed.root_trail, Some(&inc))
        else {
            panic!("expected the incumbent as optimal");
        };
        assert_eq!(kept.point.objective, number::Rational::from(10_i64));
        assert_eq!(dual_bound, number::Rational::from(10_i64));

        let untouched = trail::BranchTrail::from_model(&model.0.problems.kernel_model);
        for outcome in [
            settle(&untouched, Some(&inc)),
            settle(&fixed.root_trail, None),
        ] {
            assert!(matches!(
                outcome,
                super::super::RootCutLoopOutcome::Infeasible
            ));
        }

        let above = Some(number::Rational::from(12_i64));
        assert_eq!(
            super::cap_at_incumbent(above.clone(), Some(&inc)),
            Some(number::Rational::from(10_i64))
        );
        assert_eq!(super::cap_at_incumbent(above.clone(), None), above);
    }
}
