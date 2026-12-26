//! Stage 5 of Node 0: final root gap closure checks and frontier handoff to tree search.

use milp_core::{domain, problem, row_origin, space};
use milp_cuts::pool;
use milp_model::lp_bridge::session;
use milp_model::policy;

use super::heur_pass;
use super::stage_cuts;
use crate as search;
use crate::branch::{reduced_costs, store, trail};

pub(super) fn run_stage_handoff(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    entry: stage_cuts::Stage4Entry,
) -> Result<super::RootStageOutcome, search::SearchError> {
    let ctx = rctx.ctx;
    let mip_policy = rctx.mip_policy;
    let active_level = ctx.objective.active_level;

    let stage_cuts::Stage4Entry {
        before_lp_fixings,
        lowered,
        mut final_root_node,
        final_primals,
        root_basis,
        root_lb,
        root_rc_raw,
        zero_root_flags,
        mut suite_driver,
        warm_heur_basis: _,
        primary_lp_opt,
        resume: _,
    } = entry;

    if let Some(ref inc) = *rmut.best_incumbent
        && let Some(ref ray) = *rmut.candidate_ray
        && let Some(orig_ray) = heur_pass::try_certify_unbounded_at_incumbent(
            ctx,
            active_level,
            Some(ray),
            inc,
            rctx.held_levels,
            (mip_policy, rctx.cancel),
            (rmut.main_clk, rmut.global_clock),
        )?
    {
        return Ok(super::RootStageOutcome::Unbounded {
            ray: Some(orig_ray),
            incumbent: Some(inc.clone()),
        });
    }

    // Check root gap closure after root heuristics without clearing wide-gap carried incumbents.
    if let (Some(lb), Some(inc)) = (&root_lb, rmut.best_incumbent.as_ref())
        && *lb >= inc.point.objective
        && !rctx.has_frac_lazy
    {
        return Ok(super::RootStageOutcome::Optimal {
            dual_bound: inc.point.objective.clone(),
            incumbent: inc.clone(),
            root_reduced_costs: heur_pass::build_safe_reduced_cost_table(
                ctx,
                root_rc_raw.as_ref(),
                rmut.fixings,
                &before_lp_fixings,
            ),
        });
    }

    let safe_rc_table = heur_pass::build_safe_reduced_cost_table(
        ctx,
        root_rc_raw.as_ref(),
        rmut.fixings,
        &before_lp_fixings,
    );

    final_root_node.bound.lower = root_lb.clone();
    final_root_node.payload.basis = root_basis.clone();
    for &(column, side, value) in &before_lp_fixings {
        final_root_node.payload.deltas.push(
            trail::PendingBoundDelta::new(column, side, value, trail::BoxOrigin::Exact)
                .with_depth(0),
        );
    }
    let root_deltas: Vec<(problem::column::Id, domain::Side, i64)> = final_root_node
        .payload
        .deltas
        .iter()
        .map(|d| (d.column, d.side, d.value))
        .collect();
    if rmut.cut_pool.is_empty() && !before_lp_fixings.is_empty() {
        let promoted: Vec<reduced_costs::GlobalFixing> = before_lp_fixings
            .into_iter()
            .map(|(column, side, value)| {
                reduced_costs::GlobalFixing::new(column, side, value, ctx.objective.base_validity)
            })
            .collect();
        let _ = rmut.fixings.merge_fixings(&promoted);
    }

    let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
    frontier.set_incumbent_present(if rmut.best_incumbent.is_some() {
        policy::Switch::On
    } else {
        policy::Switch::Off
    });
    frontier.push(final_root_node);

    let initial_worker0_lp = primary_lp_opt.map(|lp| {
        let worker_cuts = live_cut_records(&lp, rmut.cut_pool);
        (lp, worker_cuts)
    });

    let root_cuts: Vec<(row_origin::StampedPoolRef, milp_model::kernel::cut::Cut)> =
        initial_worker0_lp
            .as_ref()
            .map(|(_, recs)| {
                recs.iter()
                    .filter(|r| !r.deactivated)
                    .filter_map(|r| {
                        rmut.cut_pool
                            .entry(r.stamped.row_ref)
                            .filter(|e| {
                                e.generation() == r.stamped.generation
                                    && e.cut().validity().region()
                                        == space::validity::Region::Global
                            })
                            .map(|e| (r.stamped, e.cut().clone()))
                    })
                    .collect()
            })
            .unwrap_or_default();

    Ok(super::RootStageOutcome::ReadyForTree(Box::new(
        super::RootReadyState {
            model: super::types::RootModelState {
                lowered,
                root_basis,
                root_primals: final_primals,
                root_reduced_costs: safe_rc_table,
            },
            frontier,
            bounds: super::types::RootPrimalDual {
                best_dual_bound: root_lb,
                incumbent: rmut.best_incumbent.take(),
                verified_incumbents: std::mem::take(rmut.verified_incumbents),
                candidate_ray: rmut.candidate_ray.take(),
            },
            handoff: super::types::RootTreeHandoff {
                zero_root_flags,
                root_deltas,
                root_cuts,
                initial_worker0_lp,
            },
            completion: suite_driver.take_completion_account(),
        },
    )))
}

/// Stamps each pooled cut row of `lp` with its pool entry's current generation.
///
/// The row keeps no generation of its own, so a row whose slot was replaced or tightened since it
/// was added is recognised by its content and left out.
fn live_cut_records(
    lp: &session::LpSession,
    cut_pool: &pool::CutPool,
) -> Vec<pool::WorkerCutRecord> {
    lp.active_dynamic_cut_rows()
        .into_iter()
        .filter_map(|row| {
            let entry = cut_pool.entry(row.row_ref?).filter(|entry| {
                entry.cut().terms() == row.terms
                    && domain::Range::AtMost(entry.cut().upper()).bounds() == row.range.bounds()
            })?;

            Some(pool::WorkerCutRecord::active(
                row_origin::StampedPoolRef::new(entry.row_ref(), entry.generation()),
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{self, builder, column, constraint, objective};
    use milp_core::space::validity;
    use milp_core::{domain, row_origin};
    use milp_cuts::pool;
    use milp_model::kernel::{cut, cut_proof};
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    fn upper_cut(prob: &problem::Problem, col: column::Id, upper: i64) -> cut::Cut {
        let proof = cut_proof::CutProof::combined(
            validity::ValidityGuard::from_authorized(prob.validity(), false),
            cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
        );
        cut::Cut::new(cut::SeparatorSlot::Mir, vec![(col, 1)], upper, proof).expect("cut")
    }

    #[test]
    fn a_row_whose_pool_slot_was_replaced_is_not_stamped() {
        let mut b = builder::Builder::new();
        let cols: Vec<_> = (0..3)
            .map(|_| {
                let col = column::Column::bounded(0, 9, column::Integrality::Integer);
                b.add_column(col.expect("col")).expect("add")
            })
            .collect();
        b.add_linear_domain(
            cols.iter().map(|&c| (c, 1)).collect::<Vec<_>>(),
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            objective::Sense::Minimize,
            cols.iter().map(|&c| (c, 1)).collect::<Vec<_>>(),
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let mut lp =
            session::LpSession::from_problem(&prob, policy::LpBridgePolicy::default()).expect("lp");
        let mut cuts = pool::CutPool::with_capacity(cols.len());
        let stamped: Vec<row_origin::StampedPoolRef> = cols
            .iter()
            .map(|&col| {
                let stamped = cuts.insert(upper_cut(&prob, col, 5)).expect("insert");
                let row = lp
                    .append_integer_row(&[(col, 1)], domain::Range::AtMost(5))
                    .expect("append");
                lp.set_dynamic_cut_ref(row, stamped.row_ref);
                stamped
            })
            .collect();
        let records = |cuts: &pool::CutPool| -> Vec<_> {
            super::live_cut_records(&lp, cuts)
                .into_iter()
                .map(|record| record.stamped)
                .collect()
        };
        assert_eq!(records(&cuts), stamped);

        let &[first, second, third] = stamped.as_slice() else {
            unreachable!("three cuts");
        };
        cuts.remove(second.row_ref).expect("evict");
        let reused = cuts
            .insert(upper_cut(&prob, *cols.first().expect("col"), 3))
            .expect("reuse");
        assert_eq!(reused.row_ref, second.row_ref);

        assert_eq!(records(&cuts), [first, third]);
    }
}
