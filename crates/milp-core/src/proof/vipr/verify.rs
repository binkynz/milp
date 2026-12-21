//! Derivation, unsplit, and root claim entailment verification helpers for [`super::ProofDag`].

use std::collections::{BTreeMap, BTreeSet};

use milp_exact::number;

use super::{
    Derivation, ProofClaim, ProofConstraint, ProofSense, ProofStep, ProofStepId, ProofStepKind,
    UnsplitRule, ViprError,
};
use crate::problem::{self, column, objective};

pub(super) fn verify_derivation(
    problem: &problem::Problem,
    steps: &[ProofStep],
    open_assumptions: &[BTreeSet<ProofStepId>],
    step: &ProofStep,
    deriv: &Derivation,
) -> Result<BTreeSet<ProofStepId>, ViprError> {
    if deriv.multipliers().is_empty() {
        return Err(ViprError::DerivationMismatch { step: step.id() });
    }

    let mut combined_terms: BTreeMap<column::Id, number::Rational> = BTreeMap::new();
    let mut combined_rhs = number::Rational::zero();
    let mut active_sense: Option<ProofSense> = None;
    let mut assumptions = BTreeSet::new();

    for (parent_id, mult) in deriv.multipliers() {
        if *parent_id >= step.id() {
            return Err(ViprError::UnknownStep(*parent_id));
        }
        let Some(parent) = steps.get(parent_id.slot()) else {
            return Err(ViprError::UnknownStep(*parent_id));
        };
        let Some(parent_open) = open_assumptions.get(parent_id.slot()) else {
            return Err(ViprError::UnknownStep(*parent_id));
        };
        if mult.is_zero() {
            return Err(ViprError::InvalidMultiplierSign {
                step: step.id(),
                parent: *parent_id,
            });
        }

        let effective_sense = match parent.constraint().sense() {
            ProofSense::Equal => ProofSense::Equal,
            ProofSense::GreaterEqual if mult.is_positive() => ProofSense::GreaterEqual,
            ProofSense::GreaterEqual => ProofSense::LessEqual,
            ProofSense::LessEqual if mult.is_positive() => ProofSense::LessEqual,
            ProofSense::LessEqual => ProofSense::GreaterEqual,
        };
        active_sense = Some(match (active_sense, effective_sense) {
            (None, s) => s,
            (Some(ProofSense::Equal), s) | (Some(s), ProofSense::Equal) => s,
            (Some(a), b) if a == b => a,
            (Some(_), _) => {
                return Err(ViprError::InvalidMultiplierSign {
                    step: step.id(),
                    parent: *parent_id,
                });
            }
        });

        for (col, coeff) in parent.constraint().terms() {
            let entry = combined_terms
                .entry(*col)
                .or_insert_with(number::Rational::zero);
            *entry += mult * coeff;
        }
        combined_rhs += mult * parent.constraint().rhs();
        assumptions.extend(parent_open.iter().copied());
    }

    combined_terms.retain(|_, coeff| !coeff.is_zero());
    let final_sense = active_sense.unwrap_or(ProofSense::Equal);

    if deriv.round() {
        for (&col_id, coeff) in &combined_terms {
            let Some(col) = problem.columns().get(col_id) else {
                return Err(ViprError::NonIntegralRounding { step: step.id() });
            };
            if col.integrality() != column::Integrality::Integer || !coeff.is_integer() {
                return Err(ViprError::NonIntegralRounding { step: step.id() });
            }
        }
        combined_rhs = match final_sense {
            ProofSense::GreaterEqual => number::Rational::from_big(
                num_rational::BigRational::from_integer(combined_rhs.ceil_bigint()),
            ),
            ProofSense::LessEqual => number::Rational::from_big(
                num_rational::BigRational::from_integer(combined_rhs.floor_bigint()),
            ),
            ProofSense::Equal => {
                if !combined_rhs.is_integer() {
                    return Err(ViprError::NonIntegralRounding { step: step.id() });
                }
                combined_rhs
            }
        };
    }

    let step_constraint = step.constraint();
    let terms_match = step_constraint.terms().len() == combined_terms.len()
        && step_constraint
            .terms()
            .iter()
            .zip(combined_terms.iter())
            .all(|((sc, sv), (ec, ev))| sc == ec && sv == ev);
    if step_constraint.sense() != final_sense
        || *step_constraint.rhs() != combined_rhs
        || !terms_match
    {
        return Err(ViprError::DerivationMismatch { step: step.id() });
    }

    Ok(assumptions)
}

pub(super) fn verify_unsplit(
    problem: &problem::Problem,
    steps: &[ProofStep],
    open_assumptions: &[BTreeSet<ProofStepId>],
    step: &ProofStep,
    unsplit: &UnsplitRule,
) -> Result<BTreeSet<ProofStepId>, ViprError> {
    for dep in [
        unsplit.left,
        unsplit.left_assumption,
        unsplit.right,
        unsplit.right_assumption,
    ] {
        if dep >= step.id() || steps.get(dep.slot()).is_none() {
            return Err(ViprError::UnknownStep(dep));
        }
    }

    let Some(left_step) = steps.get(unsplit.left.slot()) else {
        return Err(ViprError::UnknownStep(unsplit.left));
    };
    let Some(right_step) = steps.get(unsplit.right.slot()) else {
        return Err(ViprError::UnknownStep(unsplit.right));
    };
    let Some(left_assump) = steps.get(unsplit.left_assumption.slot()) else {
        return Err(ViprError::UnknownStep(unsplit.left_assumption));
    };
    let Some(right_assump) = steps.get(unsplit.right_assumption.slot()) else {
        return Err(ViprError::UnknownStep(unsplit.right_assumption));
    };

    if !matches!(left_assump.kind(), ProofStepKind::Assumption(_))
        || !matches!(right_assump.kind(), ProofStepKind::Assumption(_))
    {
        return Err(ViprError::InvalidSplit { step: step.id() });
    }

    if !are_complementary_integer_splits(
        problem,
        left_assump.constraint(),
        right_assump.constraint(),
    ) {
        return Err(ViprError::InvalidSplit { step: step.id() });
    }

    if left_step.constraint() != step.constraint() || right_step.constraint() != step.constraint() {
        return Err(ViprError::InvalidSplit { step: step.id() });
    }

    let mut remaining = BTreeSet::new();
    if let Some(left_open) = open_assumptions.get(unsplit.left.slot()) {
        for &id in left_open {
            if id != unsplit.left_assumption {
                remaining.insert(id);
            }
        }
    }
    if let Some(right_open) = open_assumptions.get(unsplit.right.slot()) {
        for &id in right_open {
            if id != unsplit.right_assumption {
                remaining.insert(id);
            }
        }
    }

    Ok(remaining)
}

fn are_complementary_integer_splits(
    problem: &problem::Problem,
    first: &ProofConstraint,
    second: &ProofConstraint,
) -> bool {
    if first.terms() != second.terms() || first.terms().is_empty() {
        return false;
    }
    for &(col_id, ref coeff) in first.terms() {
        let Some(col) = problem.columns().get(col_id) else {
            return false;
        };
        if col.integrality() != column::Integrality::Integer || !coeff.is_integer() {
            return false;
        }
    }
    let (le, ge) = match (first.sense(), second.sense()) {
        (ProofSense::LessEqual, ProofSense::GreaterEqual) => (first, second),
        (ProofSense::GreaterEqual, ProofSense::LessEqual) => (second, first),
        _ => return false,
    };

    le.rhs().is_integer()
        && ge.rhs().is_integer()
        && le.rhs() + number::Rational::one() == *ge.rhs()
}

pub(super) fn verify_claim_entailment(
    problem: &problem::Problem,
    root: &ProofConstraint,
    claim: &ProofClaim,
) -> Result<(), ViprError> {
    match claim {
        ProofClaim::Infeasible { .. } => {
            if root.is_contradiction() {
                Ok(())
            } else {
                Err(ViprError::ClaimNotEntailed)
            }
        }
        ProofClaim::DualBound { level, bound, .. } => {
            entails_level_lower_bound(problem, root, *level, bound)
        }
        ProofClaim::Optimality {
            level, objective, ..
        } => {
            let rat_obj =
                match number::Rational::new(objective.numerator(), objective.denominator()) {
                    Ok(rat) => rat,
                    Err(_) => return Err(ViprError::ClaimNotEntailed),
                };
            entails_level_lower_bound(problem, root, *level, &rat_obj)
        }
    }
}

fn entails_level_lower_bound(
    problem: &problem::Problem,
    root: &ProofConstraint,
    level: objective::LevelId,
    bound: &number::Rational,
) -> Result<(), ViprError> {
    if root.is_contradiction() {
        return Ok(());
    }
    let Some(lvl) = problem.objectives().level(level) else {
        return Err(ViprError::ClaimNotEntailed);
    };
    let Some(obj) = problem.objectives().objective(lvl.objective()) else {
        return Err(ViprError::ClaimNotEntailed);
    };
    if !matches!(root.sense(), ProofSense::GreaterEqual | ProofSense::Equal) {
        return Err(ViprError::ClaimNotEntailed);
    }

    let raw_obj = obj.terms();
    let is_canonical = raw_obj.iter().all(|&(_, c)| c != 0)
        && raw_obj
            .windows(2)
            .all(|pair| match (pair.first(), pair.get(1)) {
                (Some(&(a, _)), Some(&(b, _))) => a < b,
                _ => false,
            });
    let terms_match = if is_canonical {
        root.terms().len() == raw_obj.len()
            && root
                .terms()
                .iter()
                .zip(raw_obj.iter())
                .all(|((rc, rv), &(oc, ov))| *rc == oc && *rv == number::Rational::from(ov))
    } else {
        let mut obj_terms: BTreeMap<column::Id, i128> = BTreeMap::new();
        for &(id, c) in raw_obj {
            if c != 0 {
                *obj_terms.entry(id).or_insert(0) += i128::from(c);
            }
        }
        obj_terms.retain(|_, c| *c != 0);
        root.terms().len() == obj_terms.len()
            && root
                .terms()
                .iter()
                .zip(obj_terms.iter())
                .all(|((rc, rv), (oc, &ov))| rc == oc && *rv == number::Rational::from(ov))
    };
    if !terms_match {
        return Err(ViprError::ClaimNotEntailed);
    }

    let min_linear = bound - number::Rational::from(lvl.offset());
    if *root.rhs() >= min_linear {
        Ok(())
    } else {
        Err(ViprError::ClaimNotEntailed)
    }
}
