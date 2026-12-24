//! Tight-tolerance basis polishing ladder and deterministic basis conditioning estimation.
//!
//! Escalates through [`simplex_policy::Polish::LADDER`] using in-session save/restore hooks,
//! verifying each candidate optimum in exact arithmetic before accepting it.

use milp_core::clock;
use milp_simplex::{
    cert as simplex_cert, model as simplex_model, policy as simplex_policy,
    session as simplex_session, solve as simplex_solve,
};

use crate::recession;
use crate::reconstruct;

/// Default per-rung simplex pivot ceiling for tight-tolerance polishing and restart fallbacks.
const POLISH_PIVOTS: u32 = 200_000;

/// Exhausted budget passed when a caller's finite pivot or work budget is spent so polishing
/// refuses to run instead of interpreting `None` as unlimited.
pub(crate) const ZERO_BUDGET: simplex_solve::Budget =
    simplex_solve::Budget::new(simplex_solve::Pivots::new(0)).with_work(clock::QuantizedCap::ZERO);

/// Inputs bundled for basis verification and tight-tolerance polishing fallback.
pub(crate) struct PolishContext<'a> {
    /// Scaled-space verification target.
    pub target: reconstruct::VerifyTarget<'a>,
    /// Optional mirror view used to check unbounded recession rays on open sides.
    pub mirror: Option<&'a crate::MirrorView<'a>>,
    /// Optional remaining pivot and deterministic work budget.
    pub budget: Option<simplex_solve::Budget>,
}

/// Exact verified result of reconstructing or polishing an optimal simplex basis.
pub(crate) enum VerifiedBasis {
    /// Certified improving recession ray proving primal unboundedness.
    Unbounded {
        /// Original-space exact integer ray.
        ray: crate::LpRay,
    },
    /// Exact primal-dual basis verified on `basis_snap`.
    Optimal {
        /// Unreduced verified primal and dual witnesses.
        reconstructed: Box<reconstruct::DeferredBasis>,
        /// Winning simplex basis snapshot.
        basis_snap: simplex_session::snapshot::Snapshot,
        /// Extra simplex pivots spent during polishing.
        extra_pivots: u64,
    },
    /// Stopped before exact verification succeeded.
    Unsolved {
        /// Reason polishing stopped.
        reason: crate::StopReason,
    },
}

/// Result of in-session polishing for a zero-cost feasibility surrogate session.
pub(crate) enum FeasPolishOutcome {
    /// Exact primal feasible basis verified.
    Optimal {
        /// Extra simplex pivots spent during polishing.
        pivots: u64,
    },
    /// Proven primal infeasible with exact Farkas certificate.
    Infeasible {
        /// Certified Farkas dual ray.
        farkas: simplex_cert::Farkas,
        /// Extra simplex pivots spent during polishing.
        pivots: u64,
    },
    /// Stopped before feasibility or infeasibility could be verified.
    Stopped {
        /// Reason polishing stopped.
        reason: crate::StopReason,
        /// Extra simplex pivots spent during polishing.
        pivots: u64,
    },
}

/// Estimates basis matrix dynamic range `max |a_ij| / min |a_ij|` over the active basic columns
/// and nonbasic rows, returning `None` when no factored iterate is available or the basis has no
/// non-zero entries.
#[must_use]
pub(crate) fn estimated_kappa(
    rows: &[crate::MirrorRow],
    col_ids: &[simplex_model::column::Id],
    row_ids: &[Option<simplex_model::row::Id>],
    sess: &simplex_session::Session,
) -> Option<f64> {
    let iterate = sess.iterate()?;
    let mut basic_col = vec![false; col_ids.len()];
    let mut any_basic = false;
    for (idx, &cid) in col_ids.iter().enumerate() {
        if iterate.status(cid) == Some(simplex_session::snapshot::Status::Basic)
            && let Some(slot) = basic_col.get_mut(idx)
        {
            *slot = true;
            any_basic = true;
        }
    }
    if !any_basic {
        return None;
    }

    let mut min_abs = f64::INFINITY;
    let mut max_abs = 0.0_f64;
    for (row, opt_rid) in rows.iter().zip(row_ids) {
        let Some(rid) = opt_rid else {
            continue;
        };
        if iterate.row_status(*rid) == Some(simplex_session::snapshot::Status::Basic) {
            continue;
        }
        for &(c_idx, coeff) in &row.terms {
            if coeff == 0 {
                continue;
            }
            if !basic_col.get(c_idx).copied().unwrap_or(false) {
                continue;
            }
            let mag = (coeff as f64).abs();
            if mag < min_abs {
                min_abs = mag;
            }
            if mag > max_abs {
                max_abs = mag;
            }
        }
    }

    if !min_abs.is_finite() || min_abs <= 0.0 || max_abs <= 0.0 {
        return None;
    }
    let ratio = max_abs / min_abs;
    ratio.is_finite().then_some(ratio.max(1.0))
}

/// Verifies an optimal simplex iterate and, if floating-point tolerances left an exact primal or
/// dual violation, escalates through [`simplex_policy::Polish::LADDER`] until exact verification
/// succeeds or budget expires.
pub(crate) fn verify_or_polish_optimal(
    ctx: &PolishContext<'_>,
    sess: &mut simplex_session::Session,
    cancel: Option<&clock::CancelToken>,
    work_clock: &mut clock::DetClock,
) -> Result<VerifiedBasis, crate::LpError> {
    match verify_optimal(&ctx.target, sess, cancel) {
        Some(verified) => Ok(verified),
        None => polish_optimal(ctx, sess, cancel, work_clock),
    }
}

/// Verifies the standing optimal basis in exact arithmetic without touching the session.
#[must_use]
pub(crate) fn verify_optimal(
    target: &reconstruct::VerifyTarget<'_>,
    sess: &simplex_session::Session,
    cancel: Option<&clock::CancelToken>,
) -> Option<VerifiedBasis> {
    let basis_snap = sess.basis(simplex_session::snapshot::Weights::Drop);
    let reconstructed = reconstruct::reconstruct_basis_deferred(target, sess, &basis_snap, cancel)?;

    Some(VerifiedBasis::Optimal {
        reconstructed: Box::new(reconstructed),
        basis_snap,
        extra_pivots: 0,
    })
}

/// Escalates an optimal basis that failed [`verify_optimal`] through
/// [`simplex_policy::Polish::LADDER`] until exact verification succeeds or budget expires.
pub(crate) fn polish_optimal(
    ctx: &PolishContext<'_>,
    sess: &mut simplex_session::Session,
    cancel: Option<&clock::CancelToken>,
    work_clock: &mut clock::DetClock,
) -> Result<VerifiedBasis, crate::LpError> {
    if clock::CancelToken::any_cancelled(cancel) {
        return Ok(VerifiedBasis::Unsolved {
            reason: crate::StopReason::Cancelled,
        });
    }
    let start_sub = work_clock.spent_sub_ticks();
    if let Some(b) = ctx.budget {
        let work_empty = b.work != clock::QuantizedCap::UNBOUNDED && b.work.sub_ticks() == 0;
        if b.pivots.get() == 0 || work_empty {
            return Ok(VerifiedBasis::Unsolved {
                reason: crate::StopReason::WorkLimit,
            });
        }
    }

    let mut backup = sess.begin_polish();
    let mut winning_snap: Option<simplex_session::snapshot::Snapshot> = None;
    let outcome = sess
        .refine_primals_with_clock(work_clock)
        .map_err(crate::map_simplex_invariant_err)
        .and_then(|_| {
            run_polish_ladder(
                ctx,
                sess,
                &mut backup,
                &mut winning_snap,
                cancel,
                start_sub,
                work_clock,
            )
        });
    let restored = sess
        .finish_polish(backup, winning_snap.as_ref(), work_clock)
        .map_err(crate::map_simplex_snapshot_err);
    let verified = outcome?;
    restored?;
    Ok(verified)
}

fn run_polish_ladder(
    ctx: &PolishContext<'_>,
    sess: &mut simplex_session::Session,
    backup: &mut simplex_session::PolishBackup,
    winning_snap: &mut Option<simplex_session::snapshot::Snapshot>,
    cancel: Option<&clock::CancelToken>,
    start_sub: u64,
    work_clock: &mut clock::DetClock,
) -> Result<VerifiedBasis, crate::LpError> {
    let has_free_side = ctx
        .target
        .prime_bounds
        .iter()
        .any(|&(lo, hi)| lo.is_none() || hi.is_none());

    let mut extra_pivots = 0_u64;
    for (rung_idx, pass) in simplex_policy::Polish::LADDER.into_iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) {
            return Ok(VerifiedBasis::Unsolved {
                reason: crate::StopReason::Cancelled,
            });
        }
        let Some(pass_budget) = next_polish_budget(ctx.budget, extra_pivots, start_sub, work_clock)
        else {
            return Ok(VerifiedBasis::Unsolved {
                reason: crate::StopReason::WorkLimit,
            });
        };
        let source = if rung_idx == 0 {
            simplex_session::PolishBasisSource::Live
        } else {
            simplex_session::PolishBasisSource::RestoreInitial
        };
        let applied = sess
            .apply_polish_step(pass, backup, source)
            .map_err(crate::map_simplex_snapshot_err);
        if crate::recoverable(applied)?.is_none() {
            continue;
        }
        let before_pivots = sess.counters().pivots;
        let req = simplex_solve::Request::new(pass_budget)
            .with_bound(simplex_policy::BoundEvaluationPolicy::Asked);
        let outcome = sess
            .solve_with_clock(req, cancel, work_clock)
            .map_err(crate::map_simplex_solve_err)?;
        let mut keep_optimal = false;
        let mut unbounded_ray = None;
        let mut stop_reason = None;
        match outcome {
            simplex_solve::Outcome::Optimal(view) => {
                let check_ray = has_free_side || view.row_ray_candidates().next().is_some();
                let confirmed_free_ray = if check_ray
                    && view.vertex_confirmation()
                        == simplex_solve::solution::VertexConfirmation::Confirmed
                    && let Some(mirror) = ctx.mirror
                {
                    recession::extract_unbounded_ray_mirror(mirror, &view)?
                } else {
                    None
                };
                unbounded_ray = confirmed_free_ray;
                keep_optimal = true;
            }
            simplex_solve::Outcome::Unsolved(unsolved) => match unsolved.cause {
                simplex_solve::Cause::Cancelled => stop_reason = Some(crate::StopReason::Cancelled),
                simplex_solve::Cause::Budget => stop_reason = Some(crate::StopReason::WorkLimit),
                _ => {}
            },
            _ => {}
        }
        extra_pivots =
            extra_pivots.saturating_add(sess.counters().pivots.saturating_sub(before_pivots));
        if let Some(reason) = stop_reason {
            return Ok(VerifiedBasis::Unsolved { reason });
        }
        if keep_optimal {
            let keep_snap = sess.basis(simplex_session::snapshot::Weights::Keep);
            if let Some(reconstructed) =
                reconstruct::reconstruct_basis_deferred(&ctx.target, sess, &keep_snap, cancel)
            {
                *winning_snap = Some(keep_snap.clone());
                if let Some(ray) = unbounded_ray {
                    return Ok(VerifiedBasis::Unbounded { ray });
                }
                return Ok(VerifiedBasis::Optimal {
                    reconstructed: Box::new(reconstructed),
                    basis_snap: keep_snap,
                    extra_pivots,
                });
            }
        }
    }

    Ok(VerifiedBasis::Unsolved {
        reason: crate::StopReason::Aborted,
    })
}

/// Polishes a surrogate zero-cost feasibility session across [`simplex_policy::Polish::LADDER`],
/// restoring the session's pre-polish policy and basis cleanly on exit.
pub(crate) fn polish_feasibility_session(
    target: &reconstruct::VerifyTarget<'_>,
    sess: &mut simplex_session::Session,
    cancel: Option<&clock::CancelToken>,
    budget: Option<simplex_solve::Budget>,
    work_clock: &mut clock::DetClock,
) -> Result<FeasPolishOutcome, crate::LpError> {
    if clock::CancelToken::any_cancelled(cancel) {
        return Ok(FeasPolishOutcome::Stopped {
            reason: crate::StopReason::Cancelled,
            pivots: 0,
        });
    }
    let start_sub = work_clock.spent_sub_ticks();
    if next_polish_budget(budget, 0, start_sub, work_clock).is_none() {
        return Ok(FeasPolishOutcome::Stopped {
            reason: crate::StopReason::WorkLimit,
            pivots: 0,
        });
    }

    let mut backup = sess.begin_polish();
    let mut winning_snap: Option<simplex_session::snapshot::Snapshot> = None;
    let mut spent_pivots = 0_u64;
    let mut final_outcome: Option<FeasPolishOutcome> = None;
    let mut sound = sess
        .refine_primals_with_clock(work_clock)
        .map(|_| ())
        .map_err(crate::map_simplex_invariant_err);

    if sound.is_ok() {
        for (rung_idx, pass) in simplex_policy::Polish::LADDER.into_iter().enumerate() {
            if clock::CancelToken::any_cancelled(cancel) {
                final_outcome = Some(FeasPolishOutcome::Stopped {
                    reason: crate::StopReason::Cancelled,
                    pivots: spent_pivots,
                });
                break;
            }
            let Some(pass_budget) = next_polish_budget(budget, spent_pivots, start_sub, work_clock)
            else {
                final_outcome = Some(FeasPolishOutcome::Stopped {
                    reason: crate::StopReason::WorkLimit,
                    pivots: spent_pivots,
                });
                break;
            };
            let source = if rung_idx == 0 {
                simplex_session::PolishBasisSource::Live
            } else {
                simplex_session::PolishBasisSource::RestoreInitial
            };
            let applied = sess
                .apply_polish_step(pass, &mut backup, source)
                .map_err(crate::map_simplex_snapshot_err);
            match crate::recoverable(applied) {
                Ok(Some(())) => {}
                Ok(None) => continue,
                Err(fault) => {
                    sound = Err(fault);
                    break;
                }
            }
            let before_pivots = sess.counters().pivots;
            let pass_req = simplex_solve::Request::new(pass_budget)
                .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
            let p_out = sess.solve_with_clock(pass_req, cancel, work_clock);
            let mut stop_loop = false;
            let mut solved_optimal = false;
            match p_out {
                Ok(simplex_solve::Outcome::Infeasible(farkas)) => {
                    final_outcome = Some(FeasPolishOutcome::Infeasible { farkas, pivots: 0 });
                    stop_loop = true;
                }
                Ok(simplex_solve::Outcome::Optimal(pv)) => {
                    solved_optimal = pv.vertex_confirmation()
                        == simplex_solve::solution::VertexConfirmation::Confirmed;
                }
                Ok(simplex_solve::Outcome::Unsolved(unsolved)) => match unsolved.cause {
                    simplex_solve::Cause::Cancelled => {
                        final_outcome = Some(FeasPolishOutcome::Stopped {
                            reason: crate::StopReason::Cancelled,
                            pivots: 0,
                        });
                        stop_loop = true;
                    }
                    simplex_solve::Cause::Budget => {
                        final_outcome = Some(FeasPolishOutcome::Stopped {
                            reason: crate::StopReason::WorkLimit,
                            pivots: 0,
                        });
                        stop_loop = true;
                    }
                    _ => {}
                },
                Err(fault) => {
                    sound = Err(crate::map_simplex_solve_err(fault));
                    break;
                }
                _ => {}
            }
            let delta = sess.counters().pivots.saturating_sub(before_pivots);
            spent_pivots = spent_pivots.saturating_add(delta);

            if let Some(
                FeasPolishOutcome::Infeasible { pivots, .. }
                | FeasPolishOutcome::Stopped { pivots, .. },
            ) = &mut final_outcome
            {
                *pivots = spent_pivots;
            }
            if stop_loop {
                break;
            }
            if solved_optimal {
                let p_snap = sess.basis(simplex_session::snapshot::Weights::Keep);
                if reconstruct::reconstruct_basis_deferred(target, sess, &p_snap, cancel).is_some()
                {
                    winning_snap = Some(p_snap);
                    final_outcome = Some(FeasPolishOutcome::Optimal {
                        pivots: spent_pivots,
                    });
                    break;
                }
            }
        }
    }

    let restored = sess
        .finish_polish(backup, winning_snap.as_ref(), work_clock)
        .map_err(crate::map_simplex_snapshot_err);
    sound?;
    restored?;
    Ok(final_outcome.unwrap_or(FeasPolishOutcome::Stopped {
        reason: crate::StopReason::Aborted,
        pivots: spent_pivots,
    }))
}

fn next_polish_budget(
    budget: Option<simplex_solve::Budget>,
    spent_pivots: u64,
    start_sub: u64,
    work_clock: &clock::DetClock,
) -> Option<simplex_solve::Budget> {
    let Some(b) = budget else {
        return Some(simplex_solve::Budget::new(simplex_solve::Pivots::new(
            POLISH_PIVOTS,
        )));
    };
    let rem_pivots = u64::from(b.pivots.get())
        .saturating_sub(spent_pivots)
        .min(u64::from(POLISH_PIVOTS));
    let piv_u32 = u32::try_from(rem_pivots).ok().filter(|&p| p > 0)?;
    let mut next = simplex_solve::Budget::new(simplex_solve::Pivots::new(piv_u32));
    if b.work != clock::QuantizedCap::UNBOUNDED {
        let used = work_clock.spent_sub_ticks().saturating_sub(start_sub);
        let rem_sub = b.work.sub_ticks().saturating_sub(used);
        if rem_sub == 0 {
            return None;
        }
        next = next.with_work(clock::QuantizedCap::from_sub_ticks(rem_sub));
    }
    Some(next)
}

#[cfg(test)]
mod tests {
    use milp_core::clock;

    #[test]
    fn zero_budget_refuses_to_run_polish_whereas_none_is_capped_unlimited() {
        let clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        assert!(super::next_polish_budget(Some(super::ZERO_BUDGET), 0, 0, &clk).is_none());
        assert!(super::next_polish_budget(None, 0, 0, &clk).is_some());
    }
}
