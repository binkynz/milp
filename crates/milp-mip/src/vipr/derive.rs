//! Generic Farkas, crossed-bound, unreachable-row, and dual-bound derivation primitives.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use milp_core::model::{problem, row};
use milp_exact::{dixon, number};
use milp_lp::basis as lp_basis;

use crate::vipr::{self, basis, dag};

/// Derives a Farkas contradiction step into any [`basis::ProofSink`] from exact `(row_id, multiplier)`
/// pairs and an active column-bound table.
pub fn derive_farkas_with<S, B>(
    basis: &basis::ProblemBasis,
    problem: &problem::MipProblem,
    active: &B,
    row_multipliers: &[(row::Id, number::Rational)],
    sink: &mut S,
) -> Result<S::Ref, vipr::ViprError>
where
    S: basis::ProofSink,
    B: basis::BoundTable<S::Ref>,
{
    let mut combined_col_coeffs: BTreeMap<usize, BigRational> = BTreeMap::new();
    let mut terms: Vec<(S::Ref, BigRational)> = Vec::new();
    let mut rhs = BigRational::zero();

    for (row_id, mult_rat) in row_multipliers {
        let mult = mult_rat.to_big_rational();
        if mult.is_zero() {
            continue;
        }
        let r_slot = row_id.slot();
        let row_def = problem
            .rows()
            .get(*row_id)
            .ok_or(vipr::ViprError::UnknownReference)?;
        let (step, row_rhs) = basis.pick_row_axiom(r_slot, &mult)?;
        for &(col_id, coeff) in row_def.terms() {
            let c_big = BigRational::from_integer(BigInt::from(coeff));
            *combined_col_coeffs
                .entry(col_id.slot())
                .or_insert_with(BigRational::zero) += &mult * c_big;
        }
        rhs += &mult * row_rhs;
        terms.push((S::global_ref(step), mult));
    }

    for (col_slot, coeff) in combined_col_coeffs {
        if coeff.is_zero() {
            continue;
        }
        let cancel_mult = -coeff;
        if cancel_mult.is_positive() {
            let (bound_step, bound_val) = active
                .lower_bound(col_slot)
                .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
            rhs += &cancel_mult * bound_val;
            terms.push((bound_step, cancel_mult));
        } else {
            let (bound_step, bound_val) = active
                .upper_bound(col_slot)
                .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
            rhs += &cancel_mult * bound_val;
            terms.push((bound_step, cancel_mult));
        }
    }

    if !rhs.is_positive() {
        return Err(vipr::ViprError::NonContradictoryFarkas);
    }

    sink.push_linear(
        basis::ViprConstraintSpec::new(basis::ViprSense::AtLeast, rhs, Some(Vec::new())),
        terms,
    )
}

/// Derives an exact contradiction step into `sink` from crossed column bounds `lo > hi`.
pub fn derive_crossed_bound_with<S, B>(
    active: &B,
    col_slot: usize,
    sink: &mut S,
) -> Result<S::Ref, vipr::ViprError>
where
    S: basis::ProofSink,
    B: basis::BoundTable<S::Ref>,
{
    let (lo_step, lo_val) = active
        .lower_bound(col_slot)
        .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
    let (hi_step, hi_val) = active
        .upper_bound(col_slot)
        .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
    let rhs = lo_val - hi_val;
    if !rhs.is_positive() {
        return Err(vipr::ViprError::NonContradictoryFarkas);
    }

    sink.push_linear(
        basis::ViprConstraintSpec::new(basis::ViprSense::AtLeast, rhs, Some(Vec::new())),
        vec![
            (lo_step, BigRational::one()),
            (hi_step, -BigRational::one()),
        ],
    )
}

/// Scans `active` for any column with crossed bounds `lo > hi` and derives a contradiction step.
pub fn derive_any_crossed_bound_with<S, B>(
    active: &B,
    sink: &mut S,
) -> Result<S::Ref, vipr::ViprError>
where
    S: basis::ProofSink,
    B: basis::BoundTable<S::Ref>,
{
    for col_slot in 0..active.col_count() {
        if let (Some((_, lo_val)), Some((_, hi_val))) =
            (active.lower_bound(col_slot), active.upper_bound(col_slot))
            && lo_val > hi_val
        {
            return derive_crossed_bound_with(active, col_slot, sink);
        }
    }

    Err(vipr::ViprError::NonContradictoryFarkas)
}

/// Derives an exact 1-row Farkas contradiction step into `sink` when column bounds make `row_id`
/// unreachable.
pub fn derive_unreachable_row_with<S, B>(
    basis: &basis::ProblemBasis,
    problem: &problem::MipProblem,
    active: &B,
    row_id: row::Id,
    sink: &mut S,
) -> Result<S::Ref, vipr::ViprError>
where
    S: basis::ProofSink,
    B: basis::BoundTable<S::Ref>,
{
    let row_def = problem
        .rows()
        .get(row_id)
        .ok_or(vipr::ViprError::UnknownReference)?;
    let (lo, hi) = row_def.bounds();

    let mut min_act = Some(BigRational::zero());
    let mut max_act = Some(BigRational::zero());
    for &(col_id, coeff) in row_def.terms() {
        if coeff == 0 {
            continue;
        }
        let c_rat = BigRational::from_integer(BigInt::from(coeff));
        let col_slot = col_id.slot();
        let lo_val = active.lower_bound(col_slot).map(|(_, v)| v);
        let hi_val = active.upper_bound(col_slot).map(|(_, v)| v);
        let (for_min, for_max) = if coeff > 0 {
            (lo_val, hi_val)
        } else {
            (hi_val, lo_val)
        };
        min_act = min_act.zip(for_min).map(|(acc, v)| acc + &c_rat * v);
        max_act = max_act.zip(for_max).map(|(acc, v)| acc + &c_rat * v);
    }

    if let (Some(upper), Some(min_v)) = (hi, min_act)
        && min_v > BigRational::from_integer(BigInt::from(upper))
    {
        return derive_farkas_with(
            basis,
            problem,
            active,
            &[(row_id, number::Rational::from(-1_i64))],
            sink,
        );
    }
    if let (Some(lower), Some(max_v)) = (lo, max_act)
        && max_v < BigRational::from_integer(BigInt::from(lower))
    {
        return derive_farkas_with(
            basis,
            problem,
            active,
            &[(row_id, number::Rational::from(1_i64))],
            sink,
        );
    }

    Err(vipr::ViprError::NonContradictoryFarkas)
}

/// Derives an exact dual lower-bound step `c^T x >= bound` into `sink` from LP row duals,
/// cancelling residuals against `active` bounds and applying Chvátal-Gomory rounding on gridded
/// integer objectives.
pub fn derive_dual_bound_with<S, B>(
    basis: &basis::ProblemBasis,
    problem: &problem::MipProblem,
    active: &B,
    row_duals: &[(row::Id, number::Rational)],
    sink: &mut S,
) -> Result<(S::Ref, BigRational), vipr::ViprError>
where
    S: basis::ProofSink,
    B: basis::BoundTable<S::Ref>,
{
    let plan = compute_dual_bound_plan::<S, B>(basis, problem, active, row_duals)?;

    emit_dual_bound_plan(basis, plan, sink)
}

/// Attempts to derive an exact dual lower-bound step into `sink` from pre-extracted row dual
/// multipliers, returning `Ok(None)` without mutating `sink` if any axiom is missing or the
/// derived bound fails to strictly exceed `cutoff_rhs`.
pub fn try_derive_dual_bound_from_duals_with<S, B>(
    basis: &basis::ProblemBasis,
    problem: &problem::MipProblem,
    active: &B,
    row_duals: &[(row::Id, number::Rational)],
    cutoff_rhs: Option<&BigRational>,
    sink: &mut S,
) -> Result<Option<(S::Ref, BigRational)>, vipr::ViprError>
where
    S: basis::ProofSink,
    B: basis::BoundTable<S::Ref>,
{
    let Ok(plan) = compute_dual_bound_plan::<S, B>(basis, problem, active, row_duals) else {
        return Ok(None);
    };
    if cutoff_rhs.is_some_and(|cutoff| &plan.lifted_rhs <= cutoff) {
        return Ok(None);
    }

    emit_dual_bound_plan(basis, plan, sink).map(Some)
}

/// Attempts to solve `B^T y_N = c_B` via [`milp_exact::dixon`] from an active simplex
/// [`basis::BasisPartition`], verifies exact row dual signs and reduced-cost complementarity, and
/// emits the dual bound step into `sink`, returning `Ok(None)` without mutating `sink` on any
/// mismatch so the caller can fall back cleanly.
pub fn try_derive_dual_bound_from_basis_with<S, B>(
    basis: &basis::ProblemBasis,
    problem: &problem::MipProblem,
    active: &B,
    partition: &basis::BasisPartition,
    cutoff_rhs: Option<&BigRational>,
    sink: &mut S,
) -> Result<Option<(S::Ref, BigRational)>, vipr::ViprError>
where
    S: basis::ProofSink,
    B: basis::BoundTable<S::Ref>,
{
    let num_cols = problem.columns().len();
    let num_rows = problem.rows().len();
    if partition.col_statuses.len() != num_cols || partition.row_statuses.len() != num_rows {
        return Ok(None);
    }

    let mut basic_cols: Vec<usize> = Vec::new();
    let mut col_to_basic: Vec<Option<u32>> = vec![None; num_cols];
    for (col_slot, &status) in partition.col_statuses.iter().enumerate() {
        if status == lp_basis::VarBasisStatus::Basic {
            let Ok(b_idx) = u32::try_from(basic_cols.len()) else {
                return Ok(None);
            };
            if let Some(dst) = col_to_basic.get_mut(col_slot) {
                *dst = Some(b_idx);
            }
            basic_cols.push(col_slot);
        }
    }

    let mut nonbasic_rows: Vec<(row::Id, lp_basis::VarBasisStatus)> = Vec::new();
    for (row_id, _) in problem.rows().iter() {
        let Some(&status) = partition.row_statuses.get(row_id.slot()) else {
            return Ok(None);
        };
        if status != lp_basis::VarBasisStatus::Basic {
            nonbasic_rows.push((row_id, status));
        }
    }

    if basic_cols.len() != nonbasic_rows.len() {
        return Ok(None);
    }

    let mut costs_dense = vec![BigInt::zero(); num_cols];
    for (col_slot, coeff) in basis.objective_terms() {
        if !coeff.is_integer() {
            return Ok(None);
        }
        let Some(dst) = costs_dense.get_mut(*col_slot) else {
            return Ok(None);
        };
        *dst += coeff.numer();
    }

    let Some((y_n_nums, y_den)) = solve_basis_duals_dixon(
        problem,
        &costs_dense,
        &basic_cols,
        &col_to_basic,
        &nonbasic_rows,
    ) else {
        return Ok(None);
    };

    let verify_ctx = DualVerifyContext {
        basis,
        problem,
        costs_dense: &costs_dense,
        partition,
        nonbasic_rows: &nonbasic_rows,
        y_n_nums: &y_n_nums,
        y_den: &y_den,
    };
    if !verify_row_duals_and_axioms(&verify_ctx) || !verify_reduced_costs(&verify_ctx, active) {
        return Ok(None);
    }

    let mut row_duals = Vec::new();
    for (&(row_id, _), y) in nonbasic_rows.iter().zip(&y_n_nums) {
        if !y.is_zero() {
            row_duals.push((
                row_id,
                number::Rational::from_big(BigRational::new(y.clone(), y_den.clone())),
            ));
        }
    }

    try_derive_dual_bound_from_duals_with(basis, problem, active, &row_duals, cutoff_rhs, sink)
}

struct DualBoundPlan<R> {
    terms: Vec<(R, BigRational)>,
    raw_rhs: BigRational,
    rounded_scaled_rhs: Option<BigRational>,
    lifted_rhs: BigRational,
}

fn compute_dual_bound_plan<S, B>(
    basis: &basis::ProblemBasis,
    problem: &problem::MipProblem,
    active: &B,
    row_duals: &[(row::Id, number::Rational)],
) -> Result<DualBoundPlan<S::Ref>, vipr::ViprError>
where
    S: basis::ProofSink,
    B: basis::BoundTable<S::Ref>,
{
    let mut remaining: BTreeMap<usize, BigRational> = basis
        .objective_terms()
        .iter()
        .map(|(col, coeff)| (*col, coeff.clone()))
        .collect();
    let mut terms: Vec<(S::Ref, BigRational)> = Vec::new();
    let mut rhs = BigRational::zero();

    for (row_id, dual_rat) in row_duals {
        let dual = dual_rat.to_big_rational();
        if dual.is_zero() {
            continue;
        }
        let r_slot = row_id.slot();
        let row_def = problem
            .rows()
            .get(*row_id)
            .ok_or(vipr::ViprError::UnknownReference)?;
        let (step, row_rhs) = basis.pick_row_axiom(r_slot, &dual)?;
        for &(col_id, coeff) in row_def.terms() {
            let c_big = BigRational::from_integer(BigInt::from(coeff));
            *remaining
                .entry(col_id.slot())
                .or_insert_with(BigRational::zero) -= &dual * c_big;
        }
        rhs += &dual * row_rhs;
        terms.push((S::global_ref(step), dual));
    }

    for (col_slot, residual) in remaining {
        if residual.is_zero() {
            continue;
        }
        if residual.is_positive() {
            let (bound_step, bound_val) = active
                .lower_bound(col_slot)
                .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
            rhs += &residual * bound_val;
            terms.push((bound_step, residual));
        } else {
            let (bound_step, bound_val) = active
                .upper_bound(col_slot)
                .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
            rhs += &residual * bound_val;
            terms.push((bound_step, residual));
        }
    }

    let mut rounded_scaled_rhs = None;
    let mut lifted_rhs = rhs.clone();
    if let Some(grid) = basis.objective_grid() {
        let g_rat = BigRational::from_integer(BigInt::from(grid));
        let inv_g = BigRational::one() / &g_rat;
        let scaled_ceil = (&rhs * &inv_g).ceil();
        let cand_lifted = &scaled_ceil * &g_rat;
        if cand_lifted > rhs {
            rounded_scaled_rhs = Some(scaled_ceil);
            lifted_rhs = cand_lifted;
        }
    }

    Ok(DualBoundPlan {
        terms,
        raw_rhs: rhs,
        rounded_scaled_rhs,
        lifted_rhs,
    })
}

fn emit_dual_bound_plan<S: basis::ProofSink>(
    basis: &basis::ProblemBasis,
    plan: DualBoundPlan<S::Ref>,
    sink: &mut S,
) -> Result<(S::Ref, BigRational), vipr::ViprError> {
    let lin_step = sink.push_linear(
        basis::ViprConstraintSpec::objective_at_least(plan.raw_rhs),
        plan.terms,
    )?;

    if let (Some(grid), Some(rounded_scaled_rhs)) =
        (basis.objective_grid(), plan.rounded_scaled_rhs)
    {
        let g_rat = BigRational::from_integer(BigInt::from(grid));
        let inv_g = BigRational::one() / &g_rat;
        let scaled_terms: Vec<(usize, BigRational)> = basis
            .objective_terms()
            .iter()
            .map(|(col, coeff)| (*col, coeff * &inv_g))
            .collect();
        let rnd_step = sink.push_rounded(
            basis::ViprConstraintSpec::new(
                basis::ViprSense::AtLeast,
                rounded_scaled_rhs,
                Some(scaled_terms),
            ),
            vec![(lin_step, inv_g)],
        )?;
        let final_step = sink.push_linear(
            basis::ViprConstraintSpec::objective_at_least(plan.lifted_rhs.clone()),
            vec![(rnd_step, g_rat)],
        )?;

        return Ok((final_step, plan.lifted_rhs));
    }

    Ok((lin_step, plan.lifted_rhs))
}

fn solve_basis_duals_dixon(
    problem: &problem::MipProblem,
    costs_dense: &[BigInt],
    basic_cols: &[usize],
    col_to_basic: &[Option<u32>],
    nonbasic_rows: &[(row::Id, lp_basis::VarBasisStatus)],
) -> Option<(Vec<BigInt>, BigInt)> {
    let k = basic_cols.len();
    if k == 0 {
        return Some((Vec::new(), BigInt::one()));
    }

    let c_b_rhs: Vec<BigInt> = basic_cols
        .iter()
        .map(|&col_slot| costs_dense.get(col_slot).cloned().unwrap_or_default())
        .collect();
    if c_b_rhs.iter().all(BigInt::is_zero) {
        return Some((vec![BigInt::zero(); k], BigInt::one()));
    }

    let mut bt_rows: Vec<Vec<(u32, i64)>> = vec![Vec::new(); k];
    for (n_idx_usize, &(row_id, _)) in nonbasic_rows.iter().enumerate() {
        let n_idx = u32::try_from(n_idx_usize).ok()?;
        let row_def = problem.rows().get(row_id)?;
        for &(col_id, coeff) in row_def.terms() {
            if coeff == 0 {
                continue;
            }
            if let Some(Some(b_slot)) = col_to_basic.get(col_id.slot()).copied() {
                let b_idx = usize::try_from(b_slot).ok()?;
                bt_rows.get_mut(b_idx)?.push((n_idx, coeff));
            }
        }
    }

    let (mut y_n_nums, mut y_den) = dixon::solve_i64_scaled(k, &bt_rows, &c_b_rhs)?;
    if y_den.is_zero() {
        return None;
    }
    if y_den.is_negative() {
        y_den = -y_den;
        for y in &mut y_n_nums {
            *y = -y.clone();
        }
    }

    Some((y_n_nums, y_den))
}

struct DualVerifyContext<'a> {
    basis: &'a basis::ProblemBasis,
    problem: &'a problem::MipProblem,
    costs_dense: &'a [BigInt],
    partition: &'a basis::BasisPartition,
    nonbasic_rows: &'a [(row::Id, lp_basis::VarBasisStatus)],
    y_n_nums: &'a [BigInt],
    y_den: &'a BigInt,
}

#[derive(Clone, Copy)]
enum RcSign {
    Zero,
    Positive,
    Negative,
}

impl RcSign {
    const fn of_i128(val: i128) -> Self {
        if val > 0 {
            Self::Positive
        } else if val < 0 {
            Self::Negative
        } else {
            Self::Zero
        }
    }

    fn of_big(val: &BigInt) -> Self {
        if val.is_positive() {
            Self::Positive
        } else if val.is_negative() {
            Self::Negative
        } else {
            Self::Zero
        }
    }
}

fn verify_row_duals_and_axioms(ctx: &DualVerifyContext<'_>) -> bool {
    for (&(row_id, row_status), y) in ctx.nonbasic_rows.iter().zip(ctx.y_n_nums) {
        if y.is_zero() {
            continue;
        }
        let Some(row_def) = ctx.problem.rows().get(row_id) else {
            return false;
        };
        let (lo, hi) = row_def.bounds();
        let is_eq = matches!((lo, hi), (Some(l), Some(u)) if l == u);
        if !is_eq {
            if y.is_positive() && row_status != lp_basis::VarBasisStatus::Lower {
                return false;
            }
            if y.is_negative() && row_status != lp_basis::VarBasisStatus::Upper {
                return false;
            }
        }
        let y_rat = BigRational::new(y.clone(), ctx.y_den.clone());
        if ctx.basis.pick_row_axiom(row_id.slot(), &y_rat).is_err() {
            return false;
        }
    }

    true
}

fn verify_reduced_costs<R: Clone, B: basis::BoundTable<R>>(
    ctx: &DualVerifyContext<'_>,
    active: &B,
) -> bool {
    if let Some(rc_i128) = compute_rc_i128(ctx) {
        return rc_signs_valid(
            ctx.partition,
            active,
            rc_i128.into_iter().map(RcSign::of_i128),
        );
    }

    let Some(rc_big) = compute_rc_big(ctx) else {
        return false;
    };

    rc_signs_valid(ctx.partition, active, rc_big.iter().map(RcSign::of_big))
}

fn compute_rc_i128(ctx: &DualVerifyContext<'_>) -> Option<Vec<i128>> {
    let y_den = ctx.y_den.to_i128()?;
    let mut rc_nums = Vec::with_capacity(ctx.costs_dense.len());
    for cost in ctx.costs_dense {
        rc_nums.push(cost.to_i128()?.checked_mul(y_den)?);
    }
    for (&(row_id, _), y) in ctx.nonbasic_rows.iter().zip(ctx.y_n_nums) {
        if y.is_zero() {
            continue;
        }
        let y_i128 = y.to_i128()?;
        let row_def = ctx.problem.rows().get(row_id)?;
        for &(col_id, coeff) in row_def.terms() {
            if coeff == 0 {
                continue;
            }
            let prod = i128::from(coeff).checked_mul(y_i128)?;
            let slot = rc_nums.get_mut(col_id.slot())?;
            *slot = slot.checked_sub(prod)?;
        }
    }

    Some(rc_nums)
}

fn compute_rc_big(ctx: &DualVerifyContext<'_>) -> Option<Vec<BigInt>> {
    let mut rc_nums: Vec<BigInt> = ctx
        .costs_dense
        .iter()
        .map(|cost| cost * ctx.y_den)
        .collect();
    for (&(row_id, _), y) in ctx.nonbasic_rows.iter().zip(ctx.y_n_nums) {
        if y.is_zero() {
            continue;
        }
        let row_def = ctx.problem.rows().get(row_id)?;
        for &(col_id, coeff) in row_def.terms() {
            if coeff == 0 {
                continue;
            }
            let slot = rc_nums.get_mut(col_id.slot())?;
            *slot -= y * BigInt::from(coeff);
        }
    }

    Some(rc_nums)
}

fn rc_signs_valid<R: Clone, B: basis::BoundTable<R>>(
    partition: &basis::BasisPartition,
    active: &B,
    signs: impl Iterator<Item = RcSign>,
) -> bool {
    for (col_slot, (&status, sign)) in partition.col_statuses.iter().zip(signs).enumerate() {
        let is_fixed = matches!(
            (active.lower_bound(col_slot), active.upper_bound(col_slot)),
            (Some((_, lo)), Some((_, hi))) if lo == hi
        );
        match sign {
            RcSign::Zero => {}
            RcSign::Positive => {
                if status == lp_basis::VarBasisStatus::Basic
                    || (status == lp_basis::VarBasisStatus::Upper && !is_fixed)
                    || active.lower_bound(col_slot).is_none()
                {
                    return false;
                }
            }
            RcSign::Negative => {
                if status == lp_basis::VarBasisStatus::Basic
                    || (status == lp_basis::VarBasisStatus::Lower && !is_fixed)
                    || active.upper_bound(col_slot).is_none()
                {
                    return false;
                }
            }
        }
    }

    true
}

/// Combines a derived lower bound `c^T x >= bound` with an active gridded `CutoffRef` assumption
/// `c^T x <= cutoff_rhs` (`bound > cutoff_rhs`) to emit an `Absurd` contradiction `0 >= margin`.
pub fn derive_cutoff_absurd_with<S: basis::ProofSink>(
    bound_step: S::Ref,
    bound: &BigRational,
    cutoff_step: basis::ProofStepId,
    cutoff_rhs: &BigRational,
    sink: &mut S,
) -> Result<S::Ref, vipr::ViprError> {
    let margin = bound - cutoff_rhs;
    if !margin.is_positive() {
        return Err(vipr::ViprError::NonContradictoryFarkas);
    }

    sink.push_linear(
        basis::ViprConstraintSpec::new(basis::ViprSense::AtLeast, margin, Some(Vec::new())),
        vec![
            (bound_step, BigRational::one()),
            (S::global_ref(cutoff_step), -BigRational::one()),
        ],
    )
}

pub(crate) fn push_node_raw(
    nodes: &mut Vec<basis::ProofNode>,
    step_scopes: &mut Vec<dag::StepScope>,
    kind: basis::ProofNodeKind,
    scope: dag::StepScope,
) -> Result<basis::ProofStepId, vipr::ViprError> {
    let slot = u32::try_from(nodes.len()).map_err(|_| vipr::ViprError::CapacityOverflow)?;
    let id = basis::ProofStepId::new(slot);
    nodes.push(basis::ProofNode { id, kind });
    step_scopes.push(scope);

    Ok(id)
}
