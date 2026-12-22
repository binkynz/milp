//! Standalone exact VIPR 1.0/1.1 proof parser and line-by-line verifier.
//!
//! Independently tokenizes and checks a VIPR certificate from its serialized text in exact
//! rational arithmetic without sharing code with any proof writer: verifies every `asm`, `lin`,
//! `rnd`, and `uns` derivation, every listed primal solution, and that an assumption-free derived
//! line dominates the claimed result.
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, and Daniel E. Steffy (2017), "Verifying Integer
//!   Programming Results", Integer Programming and Combinatorial Optimization (IPCO 2017),
//!   LNCS 10328, Springer, pp. 148-160.

mod line;
mod tokens;
mod verify;

use std::collections::{BTreeMap, BTreeSet};

use num_traits::Zero as _;

use milp_exact::number;

pub use self::line::{Combined, ParsedLine, ParsedReason};
pub use self::tokens::Tokens;

/// Outcome of verifying a VIPR certificate text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Every derivation, witness, and the final claim checked out in exact arithmetic.
    Accepted,
    /// Verification failed with a human-readable reason.
    Rejected(String),
}

/// Optimization direction specified by a VIPR proof header's `OBJ` section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sense {
    /// Minimize the objective (`OBJ min`).
    Minimise,
    /// Maximize the objective (`OBJ max`).
    Maximise,
}

/// Parsed problem header from a VIPR 1.0/1.1 proof (`VAR`, `INT`, `OBJ`, `CON`).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedProblem {
    /// Declared variable names in zero-based VIPR column order.
    pub variables: Vec<String>,
    /// Zero-based indices of integer-constrained variables.
    pub integer: BTreeSet<usize>,
    /// Optimization direction (`OBJ min` or `OBJ max`).
    pub sense: Sense,
    /// Nonzero objective terms keyed by zero-based variable index.
    pub objective: BTreeMap<usize, num_rational::BigRational>,
    /// Linear axiom constraints in `CON` order.
    pub constraints: Vec<ParsedLine>,
}

impl ParsedProblem {
    /// Returns the objective terms converted to [`number::Rational`].
    #[must_use]
    pub fn objective_rationals(&self) -> BTreeMap<usize, number::Rational> {
        self.objective
            .iter()
            .map(|(&col, coeff)| (col, number::Rational::from_big(coeff.clone())))
            .collect()
    }

    /// Returns each axiom constraint as `(sense_sign, rhs, nonzero_terms)` in [`number::Rational`].
    #[must_use]
    pub fn constraint_rationals(
        &self,
    ) -> Vec<(i8, number::Rational, BTreeMap<usize, number::Rational>)> {
        self.constraints
            .iter()
            .map(|line| {
                let terms = line
                    .terms()
                    .iter()
                    .map(|(&col, coeff)| (col, number::Rational::from_big(coeff.clone())))
                    .collect();
                (
                    line.sign(),
                    number::Rational::from_big(line.rhs().clone()),
                    terms,
                )
            })
            .collect()
    }
}

const MAX_PREALLOC: usize = 65_536;

enum StepReason {
    Asm,
    Lin,
    Rnd,
    Uns {
        first: (usize, usize),
        second: (usize, usize),
    },
}

/// Independent line-by-line exact verifier for VIPR 1.0/1.1 proof text.
#[derive(Clone, Copy, Debug)]
pub struct Checker<'t> {
    text: &'t str,
}

impl<'t> Checker<'t> {
    /// Creates a checker over serialized VIPR certificate `text`.
    #[must_use]
    pub fn new(text: &'t str) -> Checker<'t> {
        Checker { text }
    }

    /// Parses the VIPR problem header (`VER`, `VAR`, `INT`, `OBJ`, `CON`) without verifying
    /// downstream derivations.
    pub fn parse_problem(&self) -> Result<ParsedProblem, String> {
        let mut words = Tokens::new(self.text);
        Checker::parse_header(&mut words)
    }

    fn parse_header(words: &mut Tokens<'_>) -> Result<ParsedProblem, String> {
        words.expect("VER")?;
        let version = words.word()?;
        if !matches!(version, "1.0" | "1.1") {
            return Err(format!("version {version} not read"));
        }
        words.expect("VAR")?;
        let var_count = words.index()?;
        if var_count > words.remaining() {
            return Err(format!(
                "variable count {var_count} exceeds remaining tokens"
            ));
        }
        let mut variables = Vec::with_capacity(var_count.min(MAX_PREALLOC));
        for _ in 0..var_count {
            variables.push(words.word()?.to_owned());
        }
        words.expect("INT")?;
        let count = words.index()?;
        if count > words.remaining() {
            return Err(format!(
                "integer variable count {count} exceeds remaining tokens"
            ));
        }
        let mut integer = BTreeSet::new();
        for _ in 0..count {
            integer.insert(Checker::variable(words, var_count)?);
        }
        words.expect("OBJ")?;
        let sense = match words.word()? {
            "min" => Sense::Minimise,
            "max" => Sense::Maximise,
            other => return Err(format!("objective sense {other}")),
        };
        let mut objective = Checker::terms(words, var_count)?;
        objective.retain(|_, coeff| !coeff.is_zero());

        words.expect("CON")?;
        let con_count = words.index()?;
        words.index()?;
        if con_count > words.remaining() {
            return Err(format!(
                "constraint count {con_count} exceeds remaining tokens"
            ));
        }
        let mut constraints = Vec::with_capacity(con_count.min(MAX_PREALLOC));
        for _ in 0..con_count {
            constraints.push(Checker::constraint(words, var_count, &objective)?);
        }

        Ok(ParsedProblem {
            variables,
            integer,
            sense,
            objective,
            constraints,
        })
    }

    fn variable(words: &mut Tokens<'_>, variables: usize) -> Result<usize, String> {
        let index = words.index()?;
        match index < variables {
            true => Ok(index),
            false => Err(format!("variable {index} out of range")),
        }
    }

    fn terms(
        words: &mut Tokens<'_>,
        variables: usize,
    ) -> Result<BTreeMap<usize, num_rational::BigRational>, String> {
        let count = words.index()?;
        let mut terms = BTreeMap::new();
        for _ in 0..count {
            let index = Checker::variable(words, variables)?;
            let value = words.value()?;
            if terms.insert(index, value).is_some() {
                return Err(format!("variable {index} listed twice"));
            }
        }
        Ok(terms)
    }

    fn constraint(
        words: &mut Tokens<'_>,
        variables: usize,
        objective: &BTreeMap<usize, num_rational::BigRational>,
    ) -> Result<ParsedLine, String> {
        words.word()?;
        let sign = match words.word()? {
            "G" => 1,
            "L" => -1,
            "E" => 0,
            other => return Err(format!("sense {other}")),
        };
        let rhs = words.value()?;
        let terms = match words.peek() {
            Some("OBJ") => {
                words.word()?;
                objective.clone()
            }
            _ => Checker::terms(words, variables)?,
        };
        Ok(ParsedLine::new(sign, rhs, terms))
    }

    fn read_reason(
        words: &mut Tokens<'_>,
        listed: &mut Vec<(usize, num_rational::BigRational)>,
    ) -> Result<StepReason, String> {
        listed.clear();
        words.expect("{")?;
        let reason = match words.word()? {
            "asm" => StepReason::Asm,
            word @ ("lin" | "rnd") => {
                let count = words.index()?;
                if count > words.remaining() / 2 {
                    return Err(format!(
                        "{word} entry count {count} exceeds remaining tokens"
                    ));
                }
                let reserve = count.min(MAX_PREALLOC);
                if listed.capacity() < reserve {
                    listed.reserve(reserve - listed.capacity());
                }
                for _ in 0..count {
                    listed.push((words.index()?, words.value()?));
                }
                match word {
                    "lin" => StepReason::Lin,
                    _ => StepReason::Rnd,
                }
            }
            "uns" => StepReason::Uns {
                first: (words.index()?, words.index()?),
                second: (words.index()?, words.index()?),
            },
            other => return Err(format!("reason {other} not checked")),
        };
        words.expect("}")?;
        Ok(reason)
    }
}
