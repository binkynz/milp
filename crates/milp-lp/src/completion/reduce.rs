//! Continuous reduction and simplex-model construction for exact completion.

use std::collections::BTreeMap;

use milp_core::model::column as model_col;
use milp_exact::number;
use milp_simplex::model as simplex_model;
use milp_simplex::model::builder as simplex_builder;
use milp_simplex::{column as simplex_column, row as simplex_row, term as simplex_term};

use crate::{completion, solver};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CompletionPricing {
    FeasibilityOnly,
    Priced,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DualCertification {
    Unverified,
    Verified,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OptimalityProof {
    DualVerified,
    FeasibleOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SideFreedom {
    Bounded,
    Free,
}

impl SideFreedom {
    pub(crate) const fn from_free(is_free: bool) -> Self {
        if is_free { Self::Free } else { Self::Bounded }
    }

    pub(crate) const fn is_free(self) -> bool {
        matches!(self, Self::Free)
    }
}

pub(crate) struct ContinuousCol {
    pub(crate) lower: i64,
    pub(crate) upper: i64,
    pub(crate) free_lower: SideFreedom,
    pub(crate) free_upper: SideFreedom,
}

pub(crate) struct ReducedLine {
    pub(crate) terms: Vec<(usize, i64)>,
    pub(crate) lower: Option<number::Rational>,
    pub(crate) upper: Option<number::Rational>,
}

pub(crate) struct ReducedProblem {
    pub(crate) fixed_values: Vec<Option<i64>>,
    pub(crate) continuous: Vec<ContinuousCol>,
    pub(crate) col_to_cont: Vec<Option<usize>>,
    pub(crate) lines: Vec<ReducedLine>,
    pub(crate) cont_costs: Vec<i64>,
    pub(crate) fixed_obj: i128,
}

pub(crate) fn reduce_problem(
    req: &completion::CompletionRequest<'_>,
) -> Result<ReducedProblem, completion::CompletionStatus> {
    let n_cols = req.problem.columns().len();
    let mut fixed_values: Vec<Option<i64>> = vec![None; n_cols];
    for fv in req.fixed {
        let Some(slot) = fixed_values.get_mut(fv.column.slot()) else {
            return Err(completion::CompletionStatus::Undecided);
        };
        if let Some(prev) = *slot
            && prev != fv.value
        {
            return Err(completion::CompletionStatus::Infeasible);
        }
        *slot = Some(fv.value);
    }

    let steered = if req.problem.boxed() {
        Vec::new()
    } else {
        req.problem.steering_bounds()
    };
    let mut continuous = Vec::new();
    let mut col_to_cont = vec![None; n_cols];
    for (idx, ((id, col), &maybe_fixed)) in
        req.problem.columns().iter().zip(&fixed_values).enumerate()
    {
        match maybe_fixed {
            Some(val) => {
                if col.lower().finite().is_some_and(|lo| val < lo)
                    || col.upper().finite().is_some_and(|hi| val > hi)
                {
                    return Err(completion::CompletionStatus::Infeasible);
                }
            }
            None => {
                if col.integrality() != model_col::Integrality::Continuous {
                    return Err(completion::CompletionStatus::Undecided);
                }
                let boxed = if req.problem.boxed() {
                    col.bounds()
                } else {
                    steered
                        .get(id.slot())
                        .copied()
                        .and_then(Result::ok)
                        .ok_or(completion::CompletionStatus::Undecided)?
                };
                if let Some(slot) = col_to_cont.get_mut(idx) {
                    *slot = Some(continuous.len());
                }
                continuous.push(ContinuousCol {
                    lower: boxed.lower(),
                    upper: boxed.upper(),
                    free_lower: SideFreedom::from_free(col.lower().is_free()),
                    free_upper: SideFreedom::from_free(col.upper().is_free()),
                });
            }
        }
    }

    let mut lines = Vec::new();
    for (_, row) in req.problem.rows().iter() {
        let (lo, hi) = row.bounds();
        reduce_single_row(
            row.terms(),
            lo.map(number::Rational::from),
            hi.map(number::Rational::from),
            &fixed_values,
            &col_to_cont,
            &mut lines,
        )?;
    }
    for held in req.held_constraints {
        reduce_single_row(
            &held.terms,
            held.lower.clone(),
            held.upper.clone(),
            &fixed_values,
            &col_to_cont,
            &mut lines,
        )?;
    }

    let mut cont_costs = vec![0_i64; continuous.len()];
    let mut fixed_obj = req.objective_offset;
    for &(col_id, coeff) in req.active_costs {
        if coeff == 0 {
            continue;
        }
        let slot = col_id.slot();
        match fixed_values.get(slot).copied().flatten() {
            Some(val) => {
                let prod = i128::from(coeff)
                    .checked_mul(i128::from(val))
                    .ok_or(completion::CompletionStatus::Undecided)?;
                fixed_obj = fixed_obj
                    .checked_add(prod)
                    .ok_or(completion::CompletionStatus::Undecided)?;
            }
            None => {
                let c_idx = col_to_cont
                    .get(slot)
                    .copied()
                    .flatten()
                    .ok_or(completion::CompletionStatus::Undecided)?;
                if let Some(dst) = cont_costs.get_mut(c_idx) {
                    *dst = dst
                        .checked_add(coeff)
                        .ok_or(completion::CompletionStatus::Undecided)?;
                }
            }
        }
    }

    Ok(ReducedProblem {
        fixed_values,
        continuous,
        col_to_cont,
        lines,
        cont_costs,
        fixed_obj,
    })
}

fn reduce_single_row(
    terms: &[(model_col::Id, i64)],
    lower: Option<number::Rational>,
    upper: Option<number::Rational>,
    fixed_values: &[Option<i64>],
    col_to_cont: &[Option<usize>],
    lines: &mut Vec<ReducedLine>,
) -> Result<(), completion::CompletionStatus> {
    let mut fixed_acc = 0_i128;
    let mut cont_map: BTreeMap<usize, i64> = BTreeMap::new();
    for &(col_id, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let slot = col_id.slot();
        match fixed_values.get(slot).copied().flatten() {
            Some(val) => {
                let prod = i128::from(coeff)
                    .checked_mul(i128::from(val))
                    .ok_or(completion::CompletionStatus::Undecided)?;
                fixed_acc = fixed_acc
                    .checked_add(prod)
                    .ok_or(completion::CompletionStatus::Undecided)?;
            }
            None => {
                let c_idx = col_to_cont
                    .get(slot)
                    .copied()
                    .flatten()
                    .ok_or(completion::CompletionStatus::Undecided)?;
                let entry = cont_map.entry(c_idx).or_insert(0);
                *entry = entry
                    .checked_add(coeff)
                    .ok_or(completion::CompletionStatus::Undecided)?;
            }
        }
    }
    let cont_terms: Vec<(usize, i64)> = cont_map.into_iter().filter(|&(_, c)| c != 0).collect();
    let shift = number::Rational::from(fixed_acc);
    let adj_lo = lower.map(|l| l - &shift);
    let adj_hi = upper.map(|u| u - &shift);

    if cont_terms.is_empty() {
        let zero = number::Rational::zero();
        let ok = adj_lo.as_ref().is_none_or(|l| *l <= zero)
            && adj_hi.as_ref().is_none_or(|u| zero <= *u);
        return if ok {
            Ok(())
        } else {
            Err(completion::CompletionStatus::Infeasible)
        };
    }
    if let (Some(l), Some(u)) = (&adj_lo, &adj_hi)
        && l > u
    {
        return Err(completion::CompletionStatus::Infeasible);
    }
    if adj_lo.is_some() || adj_hi.is_some() {
        lines.push(ReducedLine {
            terms: cont_terms,
            lower: adj_lo,
            upper: adj_hi,
        });
    }

    Ok(())
}

pub(crate) fn finish_zero_continuous(
    req: &completion::CompletionRequest<'_>,
    reduced: &ReducedProblem,
) -> completion::CompletionResult {
    let obj = number::Rational::from(reduced.fixed_obj);
    if let Some(ref cutoff) = req.cutoff
        && obj > *cutoff
    {
        return completion::CompletionResult::empty(completion::CompletionStatus::Cutoff, 0, 0);
    }
    let values: Vec<number::Rational> = reduced
        .fixed_values
        .iter()
        .map(|v| number::Rational::from(v.unwrap_or(0)))
        .collect();

    completion::CompletionResult {
        status: completion::CompletionStatus::Optimal,
        values: Some(values),
        objective: Some(obj),
        pivots: 0,
        markowitz_ops: 0,
    }
}

pub(crate) fn finish_with_solution(
    req: &completion::CompletionRequest<'_>,
    reduced: &ReducedProblem,
    cont_vals: Vec<number::Rational>,
    proof: OptimalityProof,
    (pivots, markowitz_ops): (u64, u64),
) -> completion::CompletionResult {
    let mut obj = number::Rational::from(reduced.fixed_obj);
    for (&c, x) in reduced.cont_costs.iter().zip(&cont_vals) {
        if c != 0 && !x.is_zero() {
            obj = obj + x * number::Rational::from(c);
        }
    }
    if let Some(ref cutoff) = req.cutoff
        && obj > *cutoff
    {
        return match proof {
            OptimalityProof::DualVerified => completion::CompletionResult::empty(
                completion::CompletionStatus::Cutoff,
                pivots,
                markowitz_ops,
            ),
            OptimalityProof::FeasibleOnly => completion::CompletionResult::empty(
                completion::CompletionStatus::Undecided,
                pivots,
                markowitz_ops,
            ),
        };
    }

    let mut full = Vec::with_capacity(reduced.fixed_values.len());
    for (fixed, cont) in reduced.fixed_values.iter().zip(&reduced.col_to_cont) {
        match (fixed, cont) {
            (Some(v), _) => full.push(number::Rational::from(*v)),
            (None, Some(c_idx)) => {
                let Some(val) = cont_vals.get(*c_idx) else {
                    return completion::CompletionResult::empty(
                        completion::CompletionStatus::Undecided,
                        pivots,
                        markowitz_ops,
                    );
                };
                full.push(val.clone());
            }
            (None, None) => {
                return completion::CompletionResult::empty(
                    completion::CompletionStatus::Undecided,
                    pivots,
                    markowitz_ops,
                );
            }
        }
    }

    let status = match proof {
        OptimalityProof::DualVerified => completion::CompletionStatus::Optimal,
        OptimalityProof::FeasibleOnly => completion::CompletionStatus::Feasible,
    };

    completion::CompletionResult {
        status,
        values: Some(full),
        objective: Some(obj),
        pivots,
        markowitz_ops,
    }
}

pub(crate) struct CompletionModel {
    pub(crate) model: simplex_model::Model,
    pub(crate) cols: Vec<simplex_column::Id>,
    pub(crate) rows: Vec<simplex_row::Id>,
    pub(crate) lines: Vec<usize>,
}

pub(crate) fn build_completion_model(
    reduced: &ReducedProblem,
) -> Result<CompletionModel, completion::CompletionStatus> {
    let mut sb = simplex_builder::Builder::new();
    let mut sim_cols = Vec::with_capacity(reduced.continuous.len());
    for col in &reduced.continuous {
        let boxed = match simplex_column::Bounds::new(col.lower, col.upper) {
            Ok(b) => b,
            Err(simplex_column::BoundsError::InvertedBounds { .. }) => {
                return Err(completion::CompletionStatus::Infeasible);
            }
            Err(_) => return Err(completion::CompletionStatus::Undecided),
        };
        let id = if col.free_lower.is_free() || col.free_upper.is_free() {
            sb.steered(
                boxed,
                simplex_column::Steering::of(
                    simplex_column::SideRole::from_steering(col.free_lower.is_free()),
                    simplex_column::SideRole::from_steering(col.free_upper.is_free()),
                ),
            )
            .map_err(|_| completion::CompletionStatus::Undecided)?
        } else {
            sb.column(boxed)
                .map_err(|_| completion::CompletionStatus::Undecided)?
        };
        sim_cols.push(id);
    }

    let mut sim_rows = Vec::new();
    let mut sim_lines = Vec::new();
    for (line_idx, line) in reduced.lines.iter().enumerate() {
        let scaled = solver::scale_rational_row(
            line.terms
                .iter()
                .map(|&(idx, coeff)| (idx, number::Rational::from(coeff))),
            line.lower.clone(),
            line.upper.clone(),
        )
        .map_err(|err| match err {
            solver::LpError::CrossedRange | solver::LpError::UnreachableRow => {
                completion::CompletionStatus::Infeasible
            }
            _ => completion::CompletionStatus::Undecided,
        })?;
        let terms = simplex_term::Terms::from_values(
            scaled
                .terms
                .iter()
                .filter_map(|&(idx, coeff)| sim_cols.get(idx).map(|&id| (id, coeff))),
        )
        .map_err(|_| completion::CompletionStatus::Undecided)?;
        let range = match (scaled.lower, scaled.upper) {
            (Some(lo), Some(hi)) => simplex_row::Range::between(lo, hi)
                .map_err(|_| completion::CompletionStatus::Infeasible)?,
            (Some(lo), None) => simplex_row::Range::AtLeast(lo),
            (None, Some(hi)) => simplex_row::Range::AtMost(hi),
            (None, None) => continue,
        };
        let row_id = sb.row(terms, range).map_err(|err| match err {
            simplex_builder::Error::UnreachableRange { .. } => {
                completion::CompletionStatus::Infeasible
            }
            _ => completion::CompletionStatus::Undecided,
        })?;
        sim_rows.push(row_id);
        sim_lines.push(line_idx);
    }

    let obj_terms = simplex_term::Terms::from_values(
        sim_cols
            .iter()
            .zip(&reduced.cont_costs)
            .filter(|(_, c)| **c != 0)
            .map(|(&id, &c)| (id, c)),
    )
    .map_err(|_| completion::CompletionStatus::Undecided)?;
    let (sb, _) = sb
        .lp_objective(obj_terms)
        .map_err(|_| completion::CompletionStatus::Undecided)?;

    Ok(CompletionModel {
        model: sb.build(),
        cols: sim_cols,
        rows: sim_rows,
        lines: sim_lines,
    })
}
