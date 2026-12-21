//! Axiom matching helpers for exact VIPR proof verification.

use milp_exact::number;

use crate::problem::{self, column, constraint};

pub(super) fn verify_axiom(
    problem: &problem::Problem,
    source: super::AxiomSource,
    constraint: &super::ProofConstraint,
    step: super::ProofStepId,
) -> Result<(), super::ViprError> {
    let expected = match source {
        super::AxiomSource::Constraint(cid) | super::AxiomSource::HeldConstraint(cid) => {
            let Some(item) = problem.constraints().get(cid) else {
                return Err(super::ViprError::InvalidAxiom { step });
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
                        return Err(super::ViprError::InvalidAxiom { step });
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
        super::AxiomSource::ColumnLower(col_id) => {
            let Some(col) = problem.columns().get(col_id) else {
                return Err(super::ViprError::InvalidAxiom { step });
            };
            match col.lower() {
                column::Side::Finite(lo) => {
                    let expected = super::ProofConstraint::new(
                        vec![(col_id, number::Rational::one())],
                        super::ProofSense::GreaterEqual,
                        number::Rational::from(lo),
                    );
                    *constraint == expected
                }
                column::Side::Free => false,
            }
        }
        super::AxiomSource::ColumnUpper(col_id) => {
            let Some(col) = problem.columns().get(col_id) else {
                return Err(super::ViprError::InvalidAxiom { step });
            };
            match col.upper() {
                column::Side::Finite(hi) => {
                    let expected = super::ProofConstraint::new(
                        vec![(col_id, number::Rational::one())],
                        super::ProofSense::LessEqual,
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
        Err(super::ViprError::InvalidAxiom { step })
    }
}

fn matches_linear_domain(
    raw_terms: &[(column::Id, i64)],
    range: crate::domain::Range,
    candidate: &super::ProofConstraint,
) -> bool {
    let rat_terms: Vec<_> = raw_terms
        .iter()
        .map(|&(c, v)| (c, number::Rational::from(v)))
        .collect();
    let (lo, hi) = range.bounds();
    match (lo, hi, candidate.sense()) {
        (Some(l), _, super::ProofSense::GreaterEqual) => {
            *candidate
                == super::ProofConstraint::new(
                    rat_terms,
                    super::ProofSense::GreaterEqual,
                    number::Rational::from(l),
                )
        }
        (_, Some(u), super::ProofSense::LessEqual) => {
            *candidate
                == super::ProofConstraint::new(
                    rat_terms,
                    super::ProofSense::LessEqual,
                    number::Rational::from(u),
                )
        }
        (Some(l), Some(u), super::ProofSense::Equal) if l == u => {
            *candidate
                == super::ProofConstraint::new(
                    rat_terms,
                    super::ProofSense::Equal,
                    number::Rational::from(l),
                )
        }
        _ => false,
    }
}
