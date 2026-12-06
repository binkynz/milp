//! Generic Farkas, crossed-bound, unreachable-row, and dual-bound derivation primitives.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, Zero as _};

use milp_core::model::{problem, row};
use milp_exact::number;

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

    let lin_step = sink.push_linear(
        basis::ViprConstraintSpec::objective_at_least(rhs.clone()),
        terms,
    )?;

    if let Some(grid) = basis.objective_grid() {
        let g_rat = BigRational::from_integer(BigInt::from(grid));
        let inv_g = BigRational::one() / &g_rat;
        let scaled_terms: Vec<(usize, BigRational)> = basis
            .objective_terms()
            .iter()
            .map(|(col, coeff)| (*col, coeff * &inv_g))
            .collect();
        let rounded_scaled_rhs = (&rhs * &inv_g).ceil();
        if &rounded_scaled_rhs * &g_rat > rhs {
            let rnd_step = sink.push_rounded(
                basis::ViprConstraintSpec::new(
                    basis::ViprSense::AtLeast,
                    rounded_scaled_rhs.clone(),
                    Some(scaled_terms),
                ),
                vec![(lin_step, inv_g)],
            )?;
            let lifted_rhs = rounded_scaled_rhs * g_rat;
            let final_step = sink.push_linear(
                basis::ViprConstraintSpec::objective_at_least(lifted_rhs.clone()),
                vec![(rnd_step, BigRational::from_integer(BigInt::from(grid)))],
            )?;

            return Ok((final_step, lifted_rhs));
        }
    }

    Ok((lin_step, rhs))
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
