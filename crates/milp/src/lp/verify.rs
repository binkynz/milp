//! Exact primal basis reconstruction, exact feasibility verification, and tight-tolerance
//! basis polishing for `milp::lp`.

// Technique: Applegate, Cook, Dash, Espinoza (2007) exact rational basis reconstruction with
// multi-pass tight-tolerance simplex polishing.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero as _;

use milp_core::{clock, domain};
use milp_exact::{linear, number};
use milp_simplex::{
    bound as simplex_bound, model as simplex_model, policy as simplex_policy,
    session as simplex_session, solve as simplex_solve,
};

use crate::lp;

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
}

/// Inputs bundled for basis verification and tight-tolerance polishing fallback.
pub(crate) struct PolishContext<'a> {
    pub(crate) target: VerifyTarget<'a>,
    pub(crate) mirror: Option<&'a lp::session::MirrorView<'a>>,
    pub(crate) base_policy: simplex_policy::SimplexPolicy,
}

/// Exact verified result of reconstructing or polishing an optimal simplex basis.
pub(crate) enum VerifiedBasis {
    Unbounded {
        ray: lp::LpRay,
        extra_pivots: u64,
    },
    Optimal {
        scaled_primals: Vec<number::Rational>,
        basis_snap: simplex_session::basis::Snapshot,
        extracted: Option<lp::session::ExtractedView>,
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

/// Reconstructs exact rational scaled-space primals from `basis_snap` by solving `B x_B = rhs`.
pub(crate) fn reconstruct_exact_primals(
    target: &VerifyTarget<'_>,
    sess: &simplex_session::Session,
    basis_snap: &simplex_session::basis::Snapshot,
) -> Option<Vec<number::Rational>> {
    let num_vars = target.prime_bounds.len();
    let mut fixed: Vec<Option<i64>> = Vec::with_capacity(num_vars);
    let mut basic_slot: Vec<Option<usize>> = vec![None; num_vars];
    let mut basic_cols: Vec<usize> = Vec::new();

    for (c_idx, &sid) in target.col_ids.iter().enumerate() {
        let st = basis_snap.status(sid)?;
        let val = match st {
            simplex_session::basis::Status::Basic => {
                let b_idx = basic_cols.len();
                if let Some(slot) = basic_slot.get_mut(c_idx) {
                    *slot = Some(b_idx);
                }
                basic_cols.push(c_idx);
                None
            }
            simplex_session::basis::Status::Lower => {
                let b = sess.bounds(simplex_bound::Target::Column(sid))?;
                Some(b.lower())
            }
            simplex_session::basis::Status::Upper => {
                let b = sess.bounds(simplex_bound::Target::Column(sid))?;
                Some(b.upper())
            }
        };
        fixed.push(val);
    }

    let mut eqs: Vec<(BTreeMap<usize, BigRational>, BigRational)> = Vec::new();
    for (row, opt_rid) in target.rows.iter().zip(target.row_ids) {
        let Some(rid) = opt_rid else {
            continue;
        };
        let Some(row_st) = basis_snap.row_status_at(rid.get()) else {
            continue;
        };
        if row_st == simplex_session::basis::Status::Basic {
            continue;
        }
        let row_bounds = sess.bounds(simplex_bound::Target::Row(*rid))?;
        let rhs_i128 = match row_st {
            simplex_session::basis::Status::Lower => i128::from(row_bounds.lower()),
            simplex_session::basis::Status::Upper => i128::from(row_bounds.upper()),
            simplex_session::basis::Status::Basic => return None,
        };
        let mut rhs = BigRational::from_integer(BigInt::from(rhs_i128));
        let mut map = BTreeMap::new();
        for &(c_idx, coeff) in &row.terms {
            match fixed.get(c_idx).copied().flatten() {
                Some(fv) => {
                    rhs -= BigRational::from_integer(BigInt::from(coeff) * BigInt::from(fv));
                }
                None => {
                    let b_idx = basic_slot.get(c_idx).copied().flatten()?;
                    map.insert(b_idx, BigRational::from_integer(BigInt::from(coeff)));
                }
            }
        }
        eqs.push((map, rhs));
    }

    if basic_cols.is_empty() && eqs.is_empty() {
        return Some(
            fixed
                .into_iter()
                .map(|v| number::Rational::from(i128::from(v.unwrap_or(0))))
                .collect(),
        );
    }
    if eqs.len() < basic_cols.len() {
        return None;
    }

    let solved = linear::solve_rational_scaled_with(
        eqs,
        linear::DixonPolicy::AlwaysFirst,
        linear::Limit::Unlimited,
        None,
    )?;
    let (numer_map, common_den) = solved.solution;
    if common_den.is_zero() {
        return None;
    }

    let mut out = Vec::with_capacity(num_vars);
    for (c_idx, &mv) in fixed.iter().enumerate() {
        match mv {
            Some(v) => out.push(number::Rational::from(i128::from(v))),
            None => {
                let b_idx = basic_slot.get(c_idx).copied().flatten()?;
                let numer = numer_map.get(&b_idx)?.clone();
                let rat = number::Rational::from_bigint_parts(numer, common_den.clone()).ok()?;
                out.push(rat);
            }
        }
    }

    Some(out)
}

/// Checks exact scaled-space variable bounds and linear constraint rows against `scaled_primals`.
pub(crate) fn verify_scaled_primals(
    prime_bounds: &[(Option<i64>, Option<i64>)],
    rows: &[lp::session::MirrorRow],
    scaled_primals: &[number::Rational],
) -> bool {
    if prime_bounds.len() != scaled_primals.len() {
        return false;
    }

    let primals_big: Vec<BigRational> = scaled_primals
        .iter()
        .map(number::Rational::to_big_rational)
        .collect();

    for (&(lo, hi), x) in prime_bounds.iter().zip(&primals_big) {
        if let Some(l) = lo
            && *x < BigRational::from_integer(BigInt::from(l))
        {
            return false;
        }
        if let Some(u) = hi
            && *x > BigRational::from_integer(BigInt::from(u))
        {
            return false;
        }
    }

    for row in rows {
        let Some(range) = row.range else {
            continue;
        };
        let mut act = BigRational::zero();
        for &(c_idx, coeff) in &row.terms {
            let Some(x) = primals_big.get(c_idx) else {
                return false;
            };
            if coeff != 0 && !x.is_zero() {
                act += x * BigRational::from_integer(BigInt::from(coeff));
            }
        }
        let ok = match range {
            domain::Range::Equal(v) => act == BigRational::from_integer(BigInt::from(v)),
            domain::Range::AtLeast(v) => act >= BigRational::from_integer(BigInt::from(v)),
            domain::Range::AtMost(v) => act <= BigRational::from_integer(BigInt::from(v)),
            domain::Range::Between(b) => {
                act >= BigRational::from_integer(BigInt::from(b.lower()))
                    && act <= BigRational::from_integer(BigInt::from(b.upper()))
            }
        };
        if !ok {
            return false;
        }
    }

    true
}

/// Verifies an optimal simplex iterate and, if floating-point tolerances left an exact primal or
/// row violation, runs tight-tolerance polishing passes until exact verification passes.
pub(crate) fn verify_or_polish_optimal(
    ctx: &PolishContext<'_>,
    sess: &mut simplex_session::Session,
    initial_extracted: Option<lp::session::ExtractedView>,
    cancel: Option<&AtomicBool>,
    work_clock: &mut clock::DetClock,
) -> Result<VerifiedBasis, lp::LpError> {
    if let Some(lp::session::ExtractedView::Unbounded(ray)) = initial_extracted {
        return Ok(VerifiedBasis::Unbounded {
            ray,
            extra_pivots: 0,
        });
    }

    let init_snap = sess.basis(simplex_session::basis::Weights::Drop);
    if let Some(scaled_primals) = reconstruct_exact_primals(&ctx.target, sess, &init_snap)
        && verify_scaled_primals(ctx.target.prime_bounds, ctx.target.rows, &scaled_primals)
    {
        return Ok(VerifiedBasis::Optimal {
            scaled_primals,
            basis_snap: init_snap,
            extracted: initial_extracted,
            extra_pivots: 0,
        });
    }

    let snap_with_weights = sess.basis(simplex_session::basis::Weights::Keep);
    let model = Arc::new(sess.model().clone());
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
            dual: POLISH_STRICT_DUAL_TOL,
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
            let extracted = match ctx.mirror {
                Some(mirror) => Some(lp::session::extract_from_view(mirror, &view)?),
                None => None,
            };
            let _ = view;
            extra_pivots = extra_pivots.saturating_add(polish_sess.counters().pivots);
            let keep_snap = polish_sess.basis(simplex_session::basis::Weights::Keep);
            if let Some(lp::session::ExtractedView::Unbounded(ray)) = extracted {
                return Ok(VerifiedBasis::Unbounded { ray, extra_pivots });
            }
            if let Some(scaled_primals) =
                reconstruct_exact_primals(&ctx.target, &polish_sess, &keep_snap)
                && verify_scaled_primals(ctx.target.prime_bounds, ctx.target.rows, &scaled_primals)
            {
                let _ = sess.load(&keep_snap);
                return Ok(VerifiedBasis::Optimal {
                    scaled_primals,
                    basis_snap: keep_snap,
                    extracted,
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
