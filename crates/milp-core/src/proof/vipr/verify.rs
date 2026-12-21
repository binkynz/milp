//! Derivation, unsplit, and root claim entailment verification helpers for [`super::ProofDag`].

use std::collections::{BTreeMap, BTreeSet};

use milp_exact::number;

use crate::problem::{self, column, objective};

pub(super) fn verify_derivation(
    problem: &problem::Problem,
    steps: &[super::ProofStep],
    open_assumptions: &[BTreeSet<super::ProofStepId>],
    step: &super::ProofStep,
    deriv: &super::Derivation,
) -> Result<BTreeSet<super::ProofStepId>, super::ViprError> {
    if deriv.multipliers().is_empty() {
        return Err(super::ViprError::DerivationMismatch { step: step.id() });
    }

    let mut combined_terms: BTreeMap<column::Id, number::Rational> = BTreeMap::new();
    let mut combined_rhs = number::Rational::zero();
    let mut active_sense: Option<super::ProofSense> = None;
    let mut assumptions = BTreeSet::new();

    for (parent_id, mult) in deriv.multipliers() {
        if *parent_id >= step.id() {
            return Err(super::ViprError::UnknownStep(*parent_id));
        }
        let Some(parent) = steps.get(parent_id.slot()) else {
            return Err(super::ViprError::UnknownStep(*parent_id));
        };
        let Some(parent_open) = open_assumptions.get(parent_id.slot()) else {
            return Err(super::ViprError::UnknownStep(*parent_id));
        };
        if mult.is_zero() {
            return Err(super::ViprError::InvalidMultiplierSign {
                step: step.id(),
                parent: *parent_id,
            });
        }

        let effective_sense = match parent.constraint().sense() {
            super::ProofSense::Equal => super::ProofSense::Equal,
            super::ProofSense::GreaterEqual if mult.is_positive() => {
                super::ProofSense::GreaterEqual
            }
            super::ProofSense::GreaterEqual => super::ProofSense::LessEqual,
            super::ProofSense::LessEqual if mult.is_positive() => super::ProofSense::LessEqual,
            super::ProofSense::LessEqual => super::ProofSense::GreaterEqual,
        };
        active_sense = Some(match (active_sense, effective_sense) {
            (None, s) => s,
            (Some(super::ProofSense::Equal), s) | (Some(s), super::ProofSense::Equal) => s,
            (Some(a), b) if a == b => a,
            (Some(_), _) => {
                return Err(super::ViprError::InvalidMultiplierSign {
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
    let final_sense = active_sense.unwrap_or(super::ProofSense::Equal);

    if deriv.round() {
        for (&col_id, coeff) in &combined_terms {
            let Some(col) = problem.columns().get(col_id) else {
                return Err(super::ViprError::NonIntegralRounding { step: step.id() });
            };
            if col.integrality() != column::Integrality::Integer || !coeff.is_integer() {
                return Err(super::ViprError::NonIntegralRounding { step: step.id() });
            }
        }
        combined_rhs = match final_sense {
            super::ProofSense::GreaterEqual => number::Rational::from_big(
                num_rational::BigRational::from_integer(combined_rhs.ceil_bigint()),
            ),
            super::ProofSense::LessEqual => number::Rational::from_big(
                num_rational::BigRational::from_integer(combined_rhs.floor_bigint()),
            ),
            super::ProofSense::Equal => {
                if !combined_rhs.is_integer() {
                    return Err(super::ViprError::NonIntegralRounding { step: step.id() });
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
        return Err(super::ViprError::DerivationMismatch { step: step.id() });
    }

    Ok(assumptions)
}

pub(super) fn verify_unsplit(
    problem: &problem::Problem,
    steps: &[super::ProofStep],
    open_assumptions: &[BTreeSet<super::ProofStepId>],
    step: &super::ProofStep,
    unsplit: &super::UnsplitRule,
) -> Result<BTreeSet<super::ProofStepId>, super::ViprError> {
    for dep in [
        unsplit.left,
        unsplit.left_assumption,
        unsplit.right,
        unsplit.right_assumption,
    ] {
        if dep >= step.id() || steps.get(dep.slot()).is_none() {
            return Err(super::ViprError::UnknownStep(dep));
        }
    }

    let Some(left_step) = steps.get(unsplit.left.slot()) else {
        return Err(super::ViprError::UnknownStep(unsplit.left));
    };
    let Some(right_step) = steps.get(unsplit.right.slot()) else {
        return Err(super::ViprError::UnknownStep(unsplit.right));
    };
    let Some(left_assump) = steps.get(unsplit.left_assumption.slot()) else {
        return Err(super::ViprError::UnknownStep(unsplit.left_assumption));
    };
    let Some(right_assump) = steps.get(unsplit.right_assumption.slot()) else {
        return Err(super::ViprError::UnknownStep(unsplit.right_assumption));
    };

    if !matches!(
        left_assump.kind(),
        super::ProofStepKind::Assumption(super::AssumptionKind::Branch)
    ) || !matches!(
        right_assump.kind(),
        super::ProofStepKind::Assumption(super::AssumptionKind::Branch)
    ) {
        return Err(super::ViprError::InvalidSplit { step: step.id() });
    }

    if !are_complementary_integer_splits(
        problem,
        left_assump.constraint(),
        right_assump.constraint(),
    ) {
        return Err(super::ViprError::InvalidSplit { step: step.id() });
    }

    if left_step.constraint() != step.constraint() || right_step.constraint() != step.constraint() {
        return Err(super::ViprError::InvalidSplit { step: step.id() });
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
    first: &super::ProofConstraint,
    second: &super::ProofConstraint,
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
        (super::ProofSense::LessEqual, super::ProofSense::GreaterEqual) => (first, second),
        (super::ProofSense::GreaterEqual, super::ProofSense::LessEqual) => (second, first),
        _ => return false,
    };

    le.rhs().is_integer()
        && ge.rhs().is_integer()
        && le.rhs() + number::Rational::one() == *ge.rhs()
}

pub(super) fn verify_cutoff_assumption(
    problem: &problem::Problem,
    level: objective::LevelId,
    constraint: &super::ProofConstraint,
    expected_cutoff: &number::Rational,
    step: super::ProofStepId,
) -> Result<(), super::ViprError> {
    let invalid = || super::ViprError::InvalidCutoff { step, level };
    let lvl = problem.objectives().level(level).ok_or_else(invalid)?;
    let obj = problem
        .objectives()
        .objective(lvl.objective())
        .ok_or_else(invalid)?;
    if constraint.sense() != super::ProofSense::LessEqual {
        return Err(invalid());
    }
    if !matches_canonical_objective_terms(obj, constraint) {
        return Err(invalid());
    }
    let cutoff_linear = expected_cutoff - number::Rational::from(lvl.offset());
    if *constraint.rhs() < cutoff_linear {
        return Err(invalid());
    }
    Ok(())
}

pub(super) fn check_claim_under_cutoff(
    claim: &super::ProofClaim,
    cutoff_level: objective::LevelId,
    expected_cutoff: &number::Rational,
) -> Result<(), super::ViprError> {
    match claim {
        super::ProofClaim::Infeasible { .. } => Ok(()),
        super::ProofClaim::DualBound { level, bound, .. } => {
            if *level == cutoff_level && bound <= expected_cutoff {
                Ok(())
            } else {
                Err(super::ViprError::ClaimNotEntailed)
            }
        }
        super::ProofClaim::Optimality {
            level, objective, ..
        } => {
            let rat_obj = number::Rational::new(objective.numerator(), objective.denominator())
                .map_err(|_| super::ViprError::ClaimNotEntailed)?;
            if *level == cutoff_level && &rat_obj <= expected_cutoff {
                Ok(())
            } else {
                Err(super::ViprError::ClaimNotEntailed)
            }
        }
    }
}

pub(super) fn verify_claim_entailment(
    problem: &problem::Problem,
    root: &super::ProofConstraint,
    claim: &super::ProofClaim,
) -> Result<(), super::ViprError> {
    match claim {
        super::ProofClaim::Infeasible { .. } => {
            if root.is_contradiction() {
                Ok(())
            } else {
                Err(super::ViprError::ClaimNotEntailed)
            }
        }
        super::ProofClaim::DualBound { level, bound, .. } => {
            entails_level_lower_bound(problem, root, *level, bound)
        }
        super::ProofClaim::Optimality {
            level, objective, ..
        } => {
            let rat_obj =
                match number::Rational::new(objective.numerator(), objective.denominator()) {
                    Ok(rat) => rat,
                    Err(_) => return Err(super::ViprError::ClaimNotEntailed),
                };
            entails_level_lower_bound(problem, root, *level, &rat_obj)
        }
    }
}

fn entails_level_lower_bound(
    problem: &problem::Problem,
    root: &super::ProofConstraint,
    level: objective::LevelId,
    bound: &number::Rational,
) -> Result<(), super::ViprError> {
    if root.is_contradiction() {
        return Ok(());
    }
    let Some(lvl) = problem.objectives().level(level) else {
        return Err(super::ViprError::ClaimNotEntailed);
    };
    let Some(obj) = problem.objectives().objective(lvl.objective()) else {
        return Err(super::ViprError::ClaimNotEntailed);
    };
    if !matches!(
        root.sense(),
        super::ProofSense::GreaterEqual | super::ProofSense::Equal
    ) {
        return Err(super::ViprError::ClaimNotEntailed);
    }

    if !matches_canonical_objective_terms(obj, root) {
        return Err(super::ViprError::ClaimNotEntailed);
    }

    let min_linear = bound - number::Rational::from(lvl.offset());
    if *root.rhs() >= min_linear {
        Ok(())
    } else {
        Err(super::ViprError::ClaimNotEntailed)
    }
}

fn matches_canonical_objective_terms(
    obj: &objective::Objective,
    constraint: &super::ProofConstraint,
) -> bool {
    let raw_obj = obj.terms();
    let is_canonical = raw_obj.iter().all(|&(_, c)| c != 0)
        && raw_obj
            .windows(2)
            .all(|pair| match (pair.first(), pair.get(1)) {
                (Some(&(a, _)), Some(&(b, _))) => a < b,
                _ => false,
            });
    if is_canonical {
        constraint.terms().len() == raw_obj.len()
            && constraint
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
        constraint.terms().len() == obj_terms.len()
            && constraint
                .terms()
                .iter()
                .zip(obj_terms.iter())
                .all(|((rc, rv), (oc, &ov))| rc == oc && *rv == number::Rational::from(ov))
    }
}
