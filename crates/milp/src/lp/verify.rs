//! Exact primal-dual basis reconstruction, fast integer-scaled verification, and
//! tight-tolerance basis polishing for `milp::lp`.
//!
//! Solves `B x_B = b` and `B^T y_N = c_B` via p-adic lifting and sparse Markowitz fallback
//! (`Applegate, Cook, Dash, Espinoza 2007`), verifying primal and dual feasibility in `i128` or
//! common-denominator `BigInt` arithmetic before accepting an iterate or triggering polishing.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Zero as _};

use milp_core::clock;
use milp_exact::{linear, number};
use milp_simplex::{
    bound as simplex_bound, model as simplex_model, policy as simplex_policy,
    session as simplex_session, solve as simplex_solve,
};

use crate::lp;
use crate::lp::verify_exact as ve;

const POLISH_PIVOTS: u32 = 20_000;
const POLISH_PRIMAL_TOL: f64 = 1.0e-12;
const POLISH_STRICT_PRIMAL_TOL: f64 = 1.0e-13;
const POLISH_STRICT_DUAL_TOL: f64 = 1.0e-12;
const POLISH_MODERATE_DUAL_TOL: f64 = 1.0e-8;
const POLISH_RELAXED_DUAL_TOL: f64 = 1.0e-7;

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
    pub(crate) base_policy: simplex_policy::SimplexPolicy,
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
        extra_pivots: u64,
    },
    Optimal {
        reconstructed: Box<ReconstructedBasis>,
        basis_snap: simplex_session::basis::Snapshot,
        extra_pivots: u64,
    },
}

#[derive(Clone, Copy)]
enum WarmMode {
    Warm,
    Fresh,
}

#[derive(Clone, Copy)]
struct PolishPass {
    perturbation: simplex_policy::Perturbation,
    scaling: Option<simplex_policy::Scaling>,
    primal: f64,
    dual: f64,
    warm: WarmMode,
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
    basis_snap: &simplex_session::basis::Snapshot,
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
                let rb = sess.bounds(simplex_bound::Target::Row(*rid))?;
                info.box_lower = rb.lower();
                info.box_upper = rb.upper();
                basis_snap.row_status_at(rid.get())?
            }
            None => simplex_session::basis::Status::Basic,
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
            simplex_session::basis::Status::Basic => {
                let b_slot = u32::try_from(basic_cols.len()).ok()?;
                let c_slot = u32::try_from(c_idx).ok()?;
                if let Some(dst) = col_to_basic.get_mut(c_idx) {
                    *dst = b_slot;
                }
                basic_cols.push(c_slot);
            }
            simplex_session::basis::Status::Lower if col.free_lower => {
                if !col.free_upper {
                    singly_steered = true;
                } else if col.lower != 0 {
                    doubly_steered_nonzero = true;
                }
            }
            simplex_session::basis::Status::Upper if col.free_upper => {
                if !col.free_lower {
                    singly_steered = true;
                } else if col.upper != 0 {
                    doubly_steered_nonzero = true;
                }
            }
            simplex_session::basis::Status::Lower | simplex_session::basis::Status::Upper => {}
        }
    }

    let mut nonbasic_rows = Vec::new();
    for (r_idx, &status) in row_statuses.iter().enumerate() {
        if status != simplex_session::basis::Status::Basic {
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
    row_statuses: &[simplex_session::basis::Status],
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
    let init_snap = sess.basis(simplex_session::basis::Weights::Drop);
    if let Some(reconstructed) = reconstruct_basis_exact(&ctx.target, sess, &init_snap, cancel) {
        return Ok(VerifiedBasis::Optimal {
            reconstructed: Box::new(reconstructed),
            basis_snap: init_snap,
            extra_pivots: 0,
        });
    }

    let snap_with_weights = sess.basis(simplex_session::basis::Weights::Keep);
    let model = Arc::new(sess.model().clone());
    let has_free_side = ctx
        .target
        .prime_bounds
        .iter()
        .any(|&(lo, hi)| lo.is_none() || hi.is_none());
    let passes = [
        PolishPass {
            perturbation: simplex_policy::Perturbation::Off,
            scaling: None,
            primal: POLISH_PRIMAL_TOL,
            dual: POLISH_STRICT_DUAL_TOL,
            warm: WarmMode::Warm,
        },
        PolishPass {
            perturbation: simplex_policy::Perturbation::On,
            scaling: None,
            primal: POLISH_STRICT_PRIMAL_TOL,
            dual: POLISH_MODERATE_DUAL_TOL,
            warm: WarmMode::Warm,
        },
        PolishPass {
            perturbation: simplex_policy::Perturbation::On,
            scaling: Some(simplex_policy::Scaling::BoxRow),
            primal: POLISH_PRIMAL_TOL,
            dual: POLISH_MODERATE_DUAL_TOL,
            warm: WarmMode::Warm,
        },
        PolishPass {
            perturbation: simplex_policy::Perturbation::On,
            scaling: None,
            primal: POLISH_PRIMAL_TOL,
            dual: POLISH_RELAXED_DUAL_TOL,
            warm: WarmMode::Fresh,
        },
    ];

    let mut extra_pivots = 0_u64;
    for pass in passes {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            break;
        }
        let mut tight = ctx.base_policy;
        tight.perturbation.mode = pass.perturbation;
        if let Some(scaling) = pass.scaling {
            tight.scaling.mode = scaling;
        }
        tight.numerical.feasibility.primal = pass.primal;
        tight.numerical.feasibility.dual = pass.dual;

        let mut polish_sess = simplex_session::Session::new(Arc::clone(&model), tight);
        if matches!(pass.warm, WarmMode::Warm) && polish_sess.load(&snap_with_weights).is_err() {
            continue;
        }
        let req = simplex_solve::Request::new(simplex_solve::Budget::new(
            simplex_solve::Pivots::new(POLISH_PIVOTS),
        ))
        .with_bound(simplex_policy::BoundEvaluationPolicy::Asked);
        let outcome = polish_sess.solve_with_clock(req, cancel, work_clock);
        if let Ok(simplex_solve::Outcome::Optimal(view)) = outcome {
            if has_free_side
                && let Some(mirror) = ctx.mirror
                && let Some(ray) = lp::session::extract_unbounded_ray_mirror(mirror, &view)
            {
                let _ = view;
                extra_pivots = extra_pivots.saturating_add(polish_sess.counters().pivots);
                return Ok(VerifiedBasis::Unbounded { ray, extra_pivots });
            }
            let _ = view;
            extra_pivots = extra_pivots.saturating_add(polish_sess.counters().pivots);
            let keep_snap = polish_sess.basis(simplex_session::basis::Weights::Keep);
            if let Some(reconstructed) =
                reconstruct_basis_exact(&ctx.target, &polish_sess, &keep_snap, cancel)
            {
                let _ = sess.load(&keep_snap);
                return Ok(VerifiedBasis::Optimal {
                    reconstructed: Box::new(reconstructed),
                    basis_snap: keep_snap,
                    extra_pivots,
                });
            }
        } else {
            extra_pivots = extra_pivots.saturating_add(polish_sess.counters().pivots);
        }
    }

    Err(lp::LpError::Simplex {
        detail: String::from("exact basis rational reconstruction failed verification"),
    })
}
