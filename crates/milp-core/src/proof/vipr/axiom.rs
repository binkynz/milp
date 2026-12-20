//! Axiom matching helpers for exact VIPR proof verification.

use milp_exact::number;

use super::{AxiomSource, ProofConstraint, ProofSense, ProofStepId, ViprError};
use crate::problem::{self, column, constraint};

pub(super) fn verify_axiom(
    problem: &problem::Problem,
    source: AxiomSource,
    constraint: &ProofConstraint,
    step: ProofStepId,
) -> Result<(), ViprError> {
    let expected = match source {
        AxiomSource::Constraint(cid) | AxiomSource::HeldConstraint(cid) => {
            let Some(item) = problem.constraints().get(cid) else {
                return Err(ViprError::InvalidAxiom { step });
            };
            match item.kind() {
                constraint::ConstraintKind::Linear(lin) => {
                    matches_linear_domain(lin.terms(), lin.range(), constraint)
                }
                constraint::ConstraintKind::Cardinality(card) => {
                    let terms: Vec<_> = card.columns().iter().map(|&c| (c, 1_i64)).collect();
                    matches_linear_domain(&terms, card.range(), constraint)
                }
                constraint::ConstraintKind::Indicator(ind) => {
                    let Some(lit) = problem.columns().get(ind.literal()) else {
                        return Err(ViprError::InvalidAxiom { step });
                    };
                    let target = ind.active_on().value();
                    let active_fixed = lit.lower() == column::Side::Finite(target)
                        && lit.upper() == column::Side::Finite(target);
                    active_fixed
                        && matches!(
                            ind.mode(),
                            constraint::IndicatorMode::If | constraint::IndicatorMode::Iff
                        )
                        && matches_linear_domain(ind.terms(), ind.range(), constraint)
                }
            }
        }
        AxiomSource::ColumnLower(col_id) => {
            let Some(col) = problem.columns().get(col_id) else {
                return Err(ViprError::InvalidAxiom { step });
            };
            match col.lower() {
                column::Side::Finite(lo) => {
                    let expected = ProofConstraint::new(
                        vec![(col_id, number::Rational::one())],
                        ProofSense::GreaterEqual,
                        number::Rational::from(lo),
                    );
                    *constraint == expected
                }
                column::Side::Free => false,
            }
        }
        AxiomSource::ColumnUpper(col_id) => {
            let Some(col) = problem.columns().get(col_id) else {
                return Err(ViprError::InvalidAxiom { step });
            };
            match col.upper() {
                column::Side::Finite(hi) => {
                    let expected = ProofConstraint::new(
                        vec![(col_id, number::Rational::one())],
                        ProofSense::LessEqual,
                        number::Rational::from(hi),
                    );
                    *constraint == expected
                }
                column::Side::Free => false,
            }
        }
    };

    if expected {
        Ok(())
    } else {
        Err(ViprError::InvalidAxiom { step })
    }
}

fn matches_linear_domain(
    raw_terms: &[(column::Id, i64)],
    range: crate::domain::Range,
    candidate: &ProofConstraint,
) -> bool {
    let rat_terms: Vec<_> = raw_terms
        .iter()
        .map(|&(c, v)| (c, number::Rational::from(v)))
        .collect();
    let (lo, hi) = range.bounds();
    match (lo, hi, candidate.sense()) {
        (Some(l), _, ProofSense::GreaterEqual) => {
            *candidate
                == ProofConstraint::new(
                    rat_terms,
                    ProofSense::GreaterEqual,
                    number::Rational::from(l),
                )
        }
        (_, Some(u), ProofSense::LessEqual) => {
            *candidate
                == ProofConstraint::new(rat_terms, ProofSense::LessEqual, number::Rational::from(u))
        }
        (Some(l), Some(u), ProofSense::Equal) if l == u => {
            *candidate
                == ProofConstraint::new(rat_terms, ProofSense::Equal, number::Rational::from(l))
        }
        _ => false,
    }
}
