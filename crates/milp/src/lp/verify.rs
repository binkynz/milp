//! Exact primal-dual basis reconstruction, fast integer-scaled verification, and
//! tight-tolerance basis polishing for `milp::lp`.
//!
//! Solves `B x_B = b` and `B^T y_N = c_B` via p-adic lifting and sparse Markowitz fallback
//! (`Applegate, Cook, Dash, Espinoza 2007`), verifying primal and dual feasibility in `i128` or
//! common-denominator `BigInt` arithmetic before accepting an iterate or triggering polishing.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Zero as _};

use milp_core::clock;
use milp_exact::{linear, number};
use milp_simplex::{
    bound as simplex_bound, cert as simplex_cert, model as simplex_model, policy as simplex_policy,
    session as simplex_session, solve as simplex_solve,
};

use crate::lp::verify_exact as ve;
use crate::{lp, outcome};

const POLISH_PIVOTS: u32 = 20_000;

/// Immutable scaled-space problem view verified against simplex basis snapshots.
pub(crate) struct VerifyTarget<'a> {
    pub(crate) prime_bounds: &'a [(Option<i64>, Option<i64>)],
    pub(crate) rows: &'a [lp::session::MirrorRow],
    pub(crate) col_ids: &'a [simplex_model::column::Id],
    pub(crate) row_ids: &'a [Option<simplex_model::row::Id>],
    pub(crate) costs_min: &'a [i64],
    pub(crate) need_duals: ve::NeedDuals,
}

/// Inputs bundled for basis verification and tight-tolerance polishing fallback.
pub(crate) struct PolishContext<'a> {
    pub(crate) target: VerifyTarget<'a>,
    pub(crate) mirror: Option<&'a lp::session::MirrorView<'a>>,
    pub(crate) budget: Option<simplex_solve::Budget>,
}

/// Reconstructed exact primal-dual basis payload returned on verification success.
pub(crate) struct ReconstructedBasis {
    pub(crate) primal: ve::PrimalCheck,
    pub(crate) duals_min: Vec<number::Rational>,
    pub(crate) reduced_costs_min: Vec<number::Rational>,
}

/// Exact verified result of reconstructing or polishing an optimal simplex basis.
pub(crate) enum VerifiedBasis {
    Unbounded {
        ray: lp::LpRay,
    },
    Optimal {
        reconstructed: Box<ReconstructedBasis>,
        basis_snap: simplex_session::snapshot::Snapshot,
        extra_pivots: u64,
    },
    Unsolved {
        reason: outcome::StopReason,
    },
}

#[derive(Clone, Copy)]
enum MatrixCollect {
    WithBasic,
    RhsOnly,
}

struct NonbasicRhs {
    rhs: Vec<BigInt>,
    basic_rows: Vec<Vec<(u32, i64)>>,
}

/// Reconstructs and verifies exact primal and dual basis solutions (`B x_B = rhs`, `B^T y_N = c_B`).
pub(crate) fn reconstruct_basis_exact(
    target: &VerifyTarget<'_>,
    sess: &simplex_session::Session,
    basis_snap: &simplex_session::snapshot::Snapshot,
    cancel: Option<&AtomicBool>,
) -> Option<ReconstructedBasis> {
    if target.col_ids.len() != target.prime_bounds.len()
        || target.costs_min.len() != target.prime_bounds.len()
        || target.rows.len() != target.row_ids.len()
    {
        return None;
    }

    let mut cols = Vec::with_capacity(target.col_ids.len());
    let mut col_statuses = Vec::with_capacity(target.col_ids.len());
    for (&sid, &(lo_opt, hi_opt)) in target.col_ids.iter().zip(target.prime_bounds) {
        let b = sess.bounds(simplex_bound::Target::Column(sid))?;
        let st = basis_snap.status(sid)?;
        cols.push(ve::ActiveCol {
            lower: b.lower(),
            upper: b.upper(),
            free_lower: lo_opt.is_none(),
            free_upper: hi_opt.is_none(),
        });
        col_statuses.push(st);
    }

    let mut rows_info = Vec::with_capacity(target.rows.len());
    let mut row_statuses = Vec::with_capacity(target.rows.len());
    for (row, opt_rid) in target.rows.iter().zip(target.row_ids) {
        let mut info = ve::make_row_info(row, &cols)?;
        let st = match opt_rid {
            Some(rid) => {
                if let Some(steering) = sess.model().steering(simplex_bound::Target::Row(*rid)) {
                    info.free_lower |= steering.lower.is_steering();
                    info.free_upper |= steering.upper.is_steering();
                }
                let rb = sess.bounds(simplex_bound::Target::Row(*rid))?;
                if !info.free_lower {
                    info.box_lower = rb.lower();
                }
                if !info.free_upper {
                    info.box_upper = rb.upper();
                }
                basis_snap.row_status_at(rid.get())?
            }
            None => simplex_session::snapshot::Status::Basic,
        };
        rows_info.push(info);
        row_statuses.push(st);
    }

    let mut col_to_basic = vec![u32::MAX; cols.len()];
    let mut basic_cols = Vec::new();
    let mut singly_steered = false;
    let mut doubly_steered_nonzero = false;

    for (c_idx, (col, &status)) in cols.iter().zip(&col_statuses).enumerate() {
        match status {
            simplex_session::snapshot::Status::Basic => {
                let b_slot = u32::try_from(basic_cols.len()).ok()?;
                let c_slot = u32::try_from(c_idx).ok()?;
                if let Some(dst) = col_to_basic.get_mut(c_idx) {
                    *dst = b_slot;
                }
                basic_cols.push(c_slot);
            }
            simplex_session::snapshot::Status::Lower if col.free_lower => {
                if !col.free_upper {
                    singly_steered = true;
                } else if col.lower != 0 {
                    doubly_steered_nonzero = true;
                }
            }
            simplex_session::snapshot::Status::Upper if col.free_upper => {
                if !col.free_lower {
                    singly_steered = true;
                } else if col.upper != 0 {
                    doubly_steered_nonzero = true;
                }
            }
            simplex_session::snapshot::Status::Lower | simplex_session::snapshot::Status::Upper => {
            }
        }
    }

    let mut nonbasic_rows = Vec::new();
    for (r_idx, &status) in row_statuses.iter().enumerate() {
        if status != simplex_session::snapshot::Status::Basic {
            nonbasic_rows.push(u32::try_from(r_idx).ok()?);
        }
    }

    let initial_steering = if singly_steered {
        ve::SteeringMode::AllowSteered
    } else {
        ve::SteeringMode::ExactOnly
    };
    let nonbasic_vals = ve::collect_nonbasic_vals(&cols, &col_statuses, initial_steering)?;

    let ctx = ve::EvalContext {
        cols: &cols,
        rows: &rows_info,
        costs_min: target.costs_min,
        col_statuses: &col_statuses,
        row_statuses: &row_statuses,
        col_to_basic: &col_to_basic,
        nonbasic_rows: &nonbasic_rows,
        need_duals: target.need_duals,
    };

    let k = basic_cols.len();
    if k != nonbasic_rows.len() {
        return reconstruct_rational_fallback(&ctx, &nonbasic_vals, cancel);
    }

    if k == 0 {
        let one = BigInt::one();
        let (duals_min, reduced_costs_min) = ve::verify_duals_fast(&ctx, &[], &one)??;
        let primal = ve::verify_primals_fast(&ctx, &nonbasic_vals, &[], &one).or_else(|| {
            if singly_steered || !doubly_steered_nonzero {
                return None;
            }
            let steered =
                ve::collect_nonbasic_vals(&cols, &col_statuses, ve::SteeringMode::AllowSteered)?;
            ve::verify_primals_fast(&ctx, &steered, &[], &one)
        })?;
        return Some(ReconstructedBasis {
            primal,
            duals_min,
            reduced_costs_min,
        });
    }

    let NonbasicRhs {
        rhs: primal_rhs,
        basic_rows: primal_rows,
    } = build_nonbasic_rhs(
        &rows_info,
        &nonbasic_rows,
        &row_statuses,
        &col_to_basic,
        &nonbasic_vals,
        MatrixCollect::WithBasic,
    )?;
    let dual_rhs: Vec<BigInt> = basic_cols
        .iter()
        .map(|&c_slot| {
            let cost = usize::try_from(c_slot)
                .ok()
                .and_then(|i| target.costs_min.get(i).copied())
                .unwrap_or(0);
            BigInt::from(cost)
        })
        .collect();

    let pair = linear::solve_pair_i64_scaled(
        k,
        &primal_rows,
        &primal_rhs,
        &dual_rhs,
        linear::Limit::Unlimited,
        cancel,
    )?;
    let ((mut x_b_nums, mut x_den), (mut y_n_nums, mut y_den)) = pair.solution;
    ve::normalize_positive_den(&mut x_b_nums, &mut x_den);
    ve::normalize_positive_den(&mut y_n_nums, &mut y_den);

    let (duals_min, reduced_costs_min) = ve::verify_duals_fast(&ctx, &y_n_nums, &y_den)??;

    if let Some(primal) = ve::verify_primals_fast(&ctx, &nonbasic_vals, &x_b_nums, &x_den) {
        return Some(ReconstructedBasis {
            primal,
            duals_min,
            reduced_costs_min,
        });
    }

    if !singly_steered && doubly_steered_nonzero {
        let steered_vals =
            ve::collect_nonbasic_vals(&cols, &col_statuses, ve::SteeringMode::AllowSteered)?;
        let NonbasicRhs {
            rhs: steered_rhs, ..
        } = build_nonbasic_rhs(
            &rows_info,
            &nonbasic_rows,
            &row_statuses,
            &col_to_basic,
            &steered_vals,
            MatrixCollect::RhsOnly,
        )?;
        let solved = linear::solve_i64_scaled(
            k,
            &primal_rows,
            &steered_rhs,
            linear::Limit::Unlimited,
            cancel,
        )?;
        let (mut x2_nums, mut x2_den) = solved.solution;
        ve::normalize_positive_den(&mut x2_nums, &mut x2_den);
        if let Some(primal) = ve::verify_primals_fast(&ctx, &steered_vals, &x2_nums, &x2_den) {
            return Some(ReconstructedBasis {
                primal,
                duals_min,
                reduced_costs_min,
            });
        }
    }

    None
}

fn reconstruct_rational_fallback(
    ctx: &ve::EvalContext<'_>,
    nonbasic_vals: &[i64],
    cancel: Option<&AtomicBool>,
) -> Option<ReconstructedBasis> {
    let basic_count = ctx.col_to_basic.iter().filter(|&&b| b != u32::MAX).count();
    if basic_count == 0 && ctx.nonbasic_rows.is_empty() {
        let one = BigInt::one();
        let (duals_min, reduced_costs_min) = ve::verify_duals_fast(ctx, &[], &one)??;
        let primal = ve::verify_primals_fast(ctx, nonbasic_vals, &[], &one)?;
        return Some(ReconstructedBasis {
            primal,
            duals_min,
            reduced_costs_min,
        });
    }
    if ctx.nonbasic_rows.len() < basic_count {
        return None;
    }

    let mut eqs: Vec<(BTreeMap<usize, BigRational>, BigRational)> =
        Vec::with_capacity(ctx.nonbasic_rows.len());
    for &r_slot in ctx.nonbasic_rows {
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        let status = *ctx.row_statuses.get(r_idx)?;
        let side = ve::nonbasic_row_side(row, status)?;
        let mut rhs = BigRational::from_integer(BigInt::from(side));
        let mut map = BTreeMap::new();
        for &(c_idx, coeff) in row.terms {
            let &b_slot = ctx.col_to_basic.get(c_idx)?;
            if b_slot == u32::MAX {
                let &nb_val = nonbasic_vals.get(c_idx)?;
                if nb_val != 0 {
                    rhs -= BigRational::from_integer(BigInt::from(coeff) * BigInt::from(nb_val));
                }
            } else {
                let b_idx = usize::try_from(b_slot).ok()?;
                map.insert(b_idx, BigRational::from_integer(BigInt::from(coeff)));
            }
        }
        eqs.push((map, rhs));
    }

    let solved = linear::solve_rational_scaled_with(
        eqs,
        linear::DixonPolicy::AlwaysFirst,
        linear::Limit::Unlimited,
        cancel,
    )?;
    let (numer_map, mut common_den) = solved.solution;
    if common_den.is_zero() {
        return None;
    }
    let mut x_b_nums = Vec::with_capacity(basic_count);
    for b_idx in 0..basic_count {
        x_b_nums.push(numer_map.get(&b_idx)?.clone());
    }
    ve::normalize_positive_den(&mut x_b_nums, &mut common_den);
    let primal = ve::verify_primals_fast(ctx, nonbasic_vals, &x_b_nums, &common_den)?;

    Some(ReconstructedBasis {
        primal,
        duals_min: Vec::new(),
        reduced_costs_min: Vec::new(),
    })
}

fn build_nonbasic_rhs(
    rows: &[ve::RowInfo<'_>],
    nonbasic_rows: &[u32],
    row_statuses: &[simplex_session::snapshot::Status],
    col_to_basic: &[u32],
    nonbasic_vals: &[i64],
    collect: MatrixCollect,
) -> Option<NonbasicRhs> {
    let want_basic = matches!(collect, MatrixCollect::WithBasic);
    let mut primal_rhs = Vec::with_capacity(nonbasic_rows.len());
    let mut primal_rows = if want_basic {
        Vec::with_capacity(nonbasic_rows.len())
    } else {
        Vec::new()
    };

    for &r_slot in nonbasic_rows {
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = rows.get(r_idx)?;
        let status = *row_statuses.get(r_idx)?;
        let side = ve::nonbasic_row_side(row, status)?;
        let mut rhs_small = Some(i128::from(side));
        let mut rhs_big: Option<BigInt> = None;
        let mut b_terms = Vec::new();

        for &(c_idx, coeff) in row.terms {
            let &b_slot = col_to_basic.get(c_idx)?;
            if b_slot != u32::MAX {
                if want_basic {
                    b_terms.push((b_slot, coeff));
                }
                continue;
            }
            let &nb_val = nonbasic_vals.get(c_idx)?;
            if nb_val == 0 {
                continue;
            }
            if let Some(acc) = rhs_small {
                if let Some(prod) = i128::from(coeff).checked_mul(i128::from(nb_val))
                    && let Some(next) = acc.checked_sub(prod)
                {
                    rhs_small = Some(next);
                    continue;
                }
                rhs_big = Some(BigInt::from(acc) - BigInt::from(coeff) * BigInt::from(nb_val));
                rhs_small = None;
            } else if let Some(ref mut big) = rhs_big {
                *big -= BigInt::from(coeff) * BigInt::from(nb_val);
            }
        }

        if want_basic {
            primal_rows.push(b_terms);
        }
        primal_rhs.push(match (rhs_small, rhs_big) {
            (Some(s), _) => BigInt::from(s),
            (None, Some(b)) => b,
            (None, None) => return None,
        });
    }

    Some(NonbasicRhs {
        rhs: primal_rhs,
        basic_rows: primal_rows,
    })
}

/// Verifies an optimal simplex iterate and, if floating-point tolerances left an exact primal or
/// dual violation, runs tight-tolerance polishing passes until exact verification passes.
pub(crate) fn verify_or_polish_optimal(
    ctx: &PolishContext<'_>,
    sess: &mut simplex_session::Session,
    cancel: Option<&AtomicBool>,
    work_clock: &mut clock::DetClock,
) -> Result<VerifiedBasis, lp::LpError> {
    let init_snap = sess.basis(simplex_session::snapshot::Weights::Drop);
    if let Some(reconstructed) = reconstruct_basis_exact(&ctx.target, sess, &init_snap, cancel) {
        return Ok(VerifiedBasis::Optimal {
            reconstructed: Box::new(reconstructed),
            basis_snap: init_snap,
            extra_pivots: 0,
        });
    }

    if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
        return Ok(VerifiedBasis::Unsolved {
            reason: outcome::StopReason::Cancelled,
        });
    }
    let start_sub = work_clock.spent_sub_ticks();
    if let Some(b) = ctx.budget {
        let work_empty = b.work != clock::QuantizedCap::UNBOUNDED && b.work.sub_ticks() == 0;
        if b.pivots.get() == 0 || work_empty {
            return Ok(VerifiedBasis::Unsolved {
                reason: outcome::StopReason::WorkLimit,
            });
        }
    }

    let mut backup = sess.begin_polish();
    let _ = sess.refine_primals_with_clock(work_clock);
    let mut winning_snap: Option<simplex_session::snapshot::Snapshot> = None;
    let outcome = run_polish_ladder(
        ctx,
        sess,
        &mut backup,
        &mut winning_snap,
        cancel,
        start_sub,
        work_clock,
    );
    sess.finish_polish(backup, winning_snap.as_ref(), work_clock)
        .map_err(lp::map_simplex_snapshot_err)?;
    outcome
}

fn run_polish_ladder(
    ctx: &PolishContext<'_>,
    sess: &mut simplex_session::Session,
    backup: &mut simplex_session::PolishBackup,
    winning_snap: &mut Option<simplex_session::snapshot::Snapshot>,
    cancel: Option<&AtomicBool>,
    start_sub: u64,
    work_clock: &mut clock::DetClock,
) -> Result<VerifiedBasis, lp::LpError> {
    let has_free_side = ctx
        .target
        .prime_bounds
        .iter()
        .any(|&(lo, hi)| lo.is_none() || hi.is_none());

    let mut extra_pivots = 0_u64;
    for (rung_idx, pass) in simplex_policy::Polish::LADDER.into_iter().enumerate() {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return Ok(VerifiedBasis::Unsolved {
                reason: outcome::StopReason::Cancelled,
            });
        }
        let Some(pass_budget) = next_polish_budget(ctx.budget, extra_pivots, start_sub, work_clock)
        else {
            return Ok(VerifiedBasis::Unsolved {
                reason: outcome::StopReason::WorkLimit,
            });
        };
        let source = if rung_idx == 0 {
            simplex_session::PolishBasisSource::Live
        } else {
            simplex_session::PolishBasisSource::RestoreInitial
        };
        if sess.apply_polish_step(pass, backup, source).is_err() {
            continue;
        }
        let before_pivots = sess.counters().pivots;
        let req = simplex_solve::Request::new(pass_budget)
            .with_bound(simplex_policy::BoundEvaluationPolicy::Asked);
        let outcome = sess.solve_with_clock(req, cancel, work_clock);
        let mut keep_optimal = false;
        let mut unbounded_ray = None;
        let mut stop_reason = None;
        match outcome {
            Ok(simplex_solve::Outcome::Optimal(view)) => {
                let check_ray = has_free_side || view.row_ray_candidates().next().is_some();
                let confirmed_free_ray = if check_ray
                    && view.vertex_confirmation()
                        == simplex_solve::solution::VertexConfirmation::Confirmed
                    && let Some(mirror) = ctx.mirror
                {
                    lp::session::extract_unbounded_ray_mirror(mirror, &view)
                } else {
                    None
                };
                let _ = view;
                unbounded_ray = confirmed_free_ray;
                keep_optimal = true;
            }
            Ok(simplex_solve::Outcome::Unsolved(unsolved)) => match unsolved.cause {
                simplex_solve::Cause::Cancelled => {
                    stop_reason = Some(outcome::StopReason::Cancelled);
                }
                simplex_solve::Cause::Budget => {
                    stop_reason = Some(outcome::StopReason::WorkLimit);
                }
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
                reconstruct_basis_exact(&ctx.target, sess, &keep_snap, cancel)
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
        reason: outcome::StopReason::Aborted,
    })
}

/// Result of in-session polishing for a feasibility surrogate session.
pub(crate) enum FeasPolishOutcome {
    Optimal {
        pivots: u64,
    },
    Infeasible {
        farkas: simplex_cert::Farkas,
        pivots: u64,
    },
    Stopped {
        reason: outcome::StopReason,
        pivots: u64,
    },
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

/// Polishes a surrogate zero-cost feasibility session across [`simplex_policy::Polish::LADDER`]
/// using [`simplex_session::Session::begin_polish`] / `apply_polish_step` / `finish_polish`,
/// restoring `sess`'s pre-polish policy and basis cleanly on exit.
pub(crate) fn polish_feasibility_session(
    target: &VerifyTarget<'_>,
    sess: &mut simplex_session::Session,
    cancel: Option<&AtomicBool>,
    budget: Option<simplex_solve::Budget>,
    work_clock: &mut clock::DetClock,
) -> Result<FeasPolishOutcome, lp::LpError> {
    if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
        return Ok(FeasPolishOutcome::Stopped {
            reason: outcome::StopReason::Cancelled,
            pivots: 0,
        });
    }
    let start_sub = work_clock.spent_sub_ticks();
    if next_polish_budget(budget, 0, start_sub, work_clock).is_none() {
        return Ok(FeasPolishOutcome::Stopped {
            reason: outcome::StopReason::WorkLimit,
            pivots: 0,
        });
    }

    let mut backup = sess.begin_polish();
    let _ = sess.refine_primals_with_clock(work_clock);
    let mut winning_snap: Option<simplex_session::snapshot::Snapshot> = None;
    let mut spent_pivots = 0_u64;
    let mut final_outcome: Option<FeasPolishOutcome> = None;

    for (rung_idx, pass) in simplex_policy::Polish::LADDER.into_iter().enumerate() {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            final_outcome = Some(FeasPolishOutcome::Stopped {
                reason: outcome::StopReason::Cancelled,
                pivots: spent_pivots,
            });
            break;
        }
        let Some(pass_budget) = next_polish_budget(budget, spent_pivots, start_sub, work_clock)
        else {
            final_outcome = Some(FeasPolishOutcome::Stopped {
                reason: outcome::StopReason::WorkLimit,
                pivots: spent_pivots,
            });
            break;
        };
        let source = if rung_idx == 0 {
            simplex_session::PolishBasisSource::Live
        } else {
            simplex_session::PolishBasisSource::RestoreInitial
        };
        if sess.apply_polish_step(pass, &mut backup, source).is_err() {
            continue;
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
                let confirmed = pv.vertex_confirmation()
                    == simplex_solve::solution::VertexConfirmation::Confirmed;
                let _ = pv;
                solved_optimal = confirmed;
            }
            Ok(simplex_solve::Outcome::Unsolved(unsolved)) => match unsolved.cause {
                simplex_solve::Cause::Cancelled => {
                    final_outcome = Some(FeasPolishOutcome::Stopped {
                        reason: outcome::StopReason::Cancelled,
                        pivots: 0,
                    });
                    stop_loop = true;
                }
                simplex_solve::Cause::Budget => {
                    final_outcome = Some(FeasPolishOutcome::Stopped {
                        reason: outcome::StopReason::WorkLimit,
                        pivots: 0,
                    });
                    stop_loop = true;
                }
                _ => {}
            },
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
            if reconstruct_basis_exact(target, sess, &p_snap, cancel).is_some() {
                winning_snap = Some(p_snap);
                final_outcome = Some(FeasPolishOutcome::Optimal {
                    pivots: spent_pivots,
                });
                break;
            }
        }
    }

    sess.finish_polish(backup, winning_snap.as_ref(), work_clock)
        .map_err(lp::map_simplex_snapshot_err)?;
    Ok(final_outcome.unwrap_or(FeasPolishOutcome::Stopped {
        reason: outcome::StopReason::Aborted,
        pivots: spent_pivots,
    }))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_exact::number;
    use milp_simplex::{
        model as simplex_model, policy as simplex_policy, session as simplex_session,
        solve as simplex_solve,
    };

    use super as verify;
    use crate::lp;
    use crate::lp::verify_exact as ve;

    #[test]
    fn in_session_polish_repairs_unverified_basis_and_counts_pivots() {
        let mut b = simplex_model::builder::Builder::new();
        let x0 = b
            .column(simplex_model::column::Bounds::new(0, 10).expect("x0 bounds"))
            .expect("x0");
        let x1 = b
            .column(simplex_model::column::Bounds::new(0, 10).expect("x1 bounds"))
            .expect("x1");
        let r0 = b
            .row(
                simplex_model::term::Terms::from_values([(x0, 1), (x1, 2)]).expect("r0 terms"),
                simplex_model::row::Range::AtLeast(4),
            )
            .expect("r0");
        let r1 = b
            .row(
                simplex_model::term::Terms::from_values([(x0, 2), (x1, 1)]).expect("r1 terms"),
                simplex_model::row::Range::AtLeast(4),
            )
            .expect("r1");
        let (b, _) = b
            .objective(
                simplex_model::term::Terms::from_values([(x0, 3), (x1, 2)]).expect("obj terms"),
            )
            .expect("obj");
        let model = Arc::new(b.build());
        let base_policy = simplex_policy::SimplexPolicy::default();
        let mut sess = simplex_session::Session::new(model, base_policy);

        // Start from a 0-pivot unverified slack basis (`reconstruct_basis_exact` rejects it)
        // so `verify_or_polish_optimal` must polish in-session to optimality.
        let prime_bounds = vec![(Some(0), Some(10)), (Some(0), Some(10))];
        let rows = vec![
            lp::session::MirrorRow {
                terms: vec![(0, 1), (1, 2)],
                range: Some(simplex_model::row::Range::AtLeast(4)),
                scale: number::Rational::one(),
            },
            lp::session::MirrorRow {
                terms: vec![(0, 2), (1, 1)],
                range: Some(simplex_model::row::Range::AtLeast(4)),
                scale: number::Rational::one(),
            },
        ];
        let col_ids = vec![x0, x1];
        let row_ids = vec![Some(r0), Some(r1)];
        let costs_min = vec![3_i64, 2];
        let ctx = verify::PolishContext {
            target: verify::VerifyTarget {
                prime_bounds: &prime_bounds,
                rows: &rows,
                col_ids: &col_ids,
                row_ids: &row_ids,
                costs_min: &costs_min,
                need_duals: ve::NeedDuals::Yes,
            },
            mirror: None,
            budget: Some(simplex_solve::Budget::new(simplex_solve::Pivots::new(
                10_000,
            ))),
        };
        let mut work_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let before_pivots = sess.counters().pivots;
        let verified = verify::verify_or_polish_optimal(&ctx, &mut sess, None, &mut work_clock)
            .expect("polish succeeds");
        let verify::VerifiedBasis::Optimal {
            reconstructed,
            extra_pivots,
            ..
        } = verified
        else {
            panic!("expected VerifiedBasis::Optimal");
        };
        assert_eq!(
            extra_pivots,
            sess.counters().pivots.saturating_sub(before_pivots)
        );
        assert!(extra_pivots > 0);
        // Min 3*x0 + 2*x1 s.t. x0 + 2*x1 >= 4, 2*x0 + x1 >= 4, x0,x1 in [0,10]:
        // unique optimum is x0 = 4/3, x1 = 4/3, obj = 20/3.
        let obj = match reconstructed.primal {
            ve::PrimalCheck::Exact { objective_min, .. } => objective_min,
            ve::PrimalCheck::Scaled {
                objective_min_num,
                common_den,
                ..
            } => ve::rational_from_owned_big_pair(objective_min_num, &common_den),
        };
        assert_eq!(
            obj,
            number::Rational::new(20, 3).expect("20/3"),
            "unexpected polished optimum {obj}"
        );
        assert_eq!(sess.policy(), base_policy);

        // Also verify Equilibrated session under a zero-pivot budget restores `base_policy` and
        // initial basis on WorkLimit without running `refine_primals_with_clock`.
        let eq_policy = simplex_policy::SimplexPolicy {
            scaling: simplex_policy::ScalingPolicy {
                mode: simplex_policy::Scaling::Equilibrated,
                ..simplex_policy::ScalingPolicy::default()
            },
            ..base_policy
        };
        let mut eq_sess = simplex_session::Session::new(Arc::new(sess.model().clone()), eq_policy);
        let eq_init = eq_sess.basis(simplex_session::snapshot::Weights::Drop);
        let zero_ctx = verify::PolishContext {
            target: ctx.target,
            mirror: None,
            budget: Some(simplex_solve::Budget::new(simplex_solve::Pivots::new(0))),
        };
        let mut zero_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let zero_out =
            verify::verify_or_polish_optimal(&zero_ctx, &mut eq_sess, None, &mut zero_clk)
                .expect("zero budget returns Unsolved");
        assert!(matches!(
            zero_out,
            verify::VerifiedBasis::Unsolved {
                reason: crate::outcome::StopReason::WorkLimit,
            }
        ));
        assert_eq!(zero_clk.spent_sub_ticks(), 0);
        assert_eq!(eq_sess.policy(), eq_policy);
        assert_eq!(
            eq_sess.basis(simplex_session::snapshot::Weights::Drop),
            eq_init
        );
    }
}
