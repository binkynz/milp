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

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, Zero as _};

use milp_exact::number;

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
    pub objective: BTreeMap<usize, BigRational>,
    /// Linear axiom constraints in `CON` order.
    pub constraints: Vec<ParsedLine>,
}

impl ParsedProblem {
    /// Returns the objective terms converted to [`number::Rational`].
    pub fn objective_rationals(&self) -> BTreeMap<usize, number::Rational> {
        self.objective
            .iter()
            .map(|(&col, coeff)| (col, number::Rational::from_big(coeff.clone())))
            .collect()
    }

    /// Returns each axiom constraint as `(sense_sign, rhs, nonzero_terms)` in [`number::Rational`].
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

/// Independent line-by-line exact verifier for VIPR 1.0/1.1 proof text.
#[derive(Clone, Copy, Debug)]
pub struct Checker<'t> {
    text: &'t str,
}

impl<'t> Checker<'t> {
    /// Creates a checker over serialized VIPR certificate `text`.
    pub fn new(text: &'t str) -> Checker<'t> {
        Checker { text }
    }

    /// Parses and verifies the entire certificate in exact rational arithmetic.
    pub fn check(&self) -> Verdict {
        match self.checked() {
            Ok(()) => Verdict::Accepted,
            Err(why) => Verdict::Rejected(why),
        }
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
        let mut variables = Vec::with_capacity(var_count);
        for _ in 0..var_count {
            variables.push(words.word()?.to_owned());
        }
        words.expect("INT")?;
        let count = words.index()?;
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
        let objective: BTreeMap<usize, BigRational> = Checker::terms(words, var_count)?
            .into_iter()
            .filter(|(_, coeff)| !coeff.is_zero())
            .collect();

        words.expect("CON")?;
        let con_count = words.index()?;
        words.index()?;
        let mut constraints = Vec::with_capacity(con_count);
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

    fn checked(&self) -> Result<(), String> {
        let mut words = Tokens::new(self.text);
        let header = Checker::parse_header(&mut words)?;
        let variables = header.variables.len();
        let integer = header.integer;
        let sense = header.sense;
        let objective = header.objective;
        let constraints = header.constraints.len();
        let mut lines: Vec<(ParsedLine, BTreeSet<usize>)> = header
            .constraints
            .into_iter()
            .map(|line| (line, BTreeSet::new()))
            .collect();

        words.expect("RTP")?;
        let claim = match words.word()? {
            "infeas" => None,
            "range" => Some((words.end()?, words.end()?)),
            other => return Err(format!("relation {other}")),
        };
        if let Some((Some(lower), Some(upper))) = &claim
            && lower > upper
        {
            return Err("the claimed range is empty".to_owned());
        }

        words.expect("SOL")?;
        let solutions = words.index()?;
        let mut best: Option<BigRational> = None;
        for _ in 0..solutions {
            words.word()?;
            let point = Checker::terms(&mut words, variables)?;
            if point
                .iter()
                .any(|(column, value)| integer.contains(column) && !value.is_integer())
            {
                return Err("a solution is not integral".to_owned());
            }
            if let Some((at, _)) = lines
                .iter()
                .enumerate()
                .find(|(_, (line, _))| !line.holds(&point))
            {
                return Err(format!("a solution violates constraint {at}"));
            }
            let value = objective
                .iter()
                .filter_map(|(column, cost)| point.get(column).map(|at| cost * at))
                .fold(BigRational::zero(), |total, term| total + term);
            best = Some(match best {
                Some(best)
                    if (sense == Sense::Minimise && best <= value)
                        || (sense == Sense::Maximise && best >= value) =>
                {
                    best
                }
                _ => value,
            });
        }

        words.expect("DER")?;
        let derived = words.index()?;
        for _ in 0..derived {
            let at = lines.len();
            let stated = Checker::constraint(&mut words, variables, &objective)?;
            let reason = Checker::reason(&mut words)?;
            words.signed()?;
            let assumed = Checker::follows(&lines, &integer, at, &stated, &reason)
                .map_err(|why| format!("derived line {at}: {why}"))?;
            lines.push((stated, assumed));
        }
        if words.peek().is_some() {
            return Err("text after the last derived line".to_owned());
        }

        Checker::claimed(
            lines.get(constraints..).unwrap_or_default(),
            (sense, &objective),
            claim,
            best,
        )
    }

    fn claimed(
        lines: &[(ParsedLine, BTreeSet<usize>)],
        (sense, objective): (Sense, &BTreeMap<usize, BigRational>),
        claim: Option<(Option<BigRational>, Option<BigRational>)>,
        best: Option<BigRational>,
    ) -> Result<(), String> {
        let mut free = lines
            .iter()
            .filter(|(_, assumed)| assumed.is_empty())
            .map(|(line, _)| line);
        let Some((lower, upper)) = claim else {
            return match free.any(ParsedLine::absurd) {
                true => Ok(()),
                false => Err("no derived line is an absurdity free of assumptions".to_owned()),
            };
        };
        let (proved, reached) = match sense {
            Sense::Minimise => (lower.map(|lower| (1, lower)), upper),
            Sense::Maximise => (upper.map(|upper| (-1, upper)), lower),
        };
        if let Some((sign, end)) = proved {
            let wanted = ParsedLine::new(sign, end, objective.clone());
            if !free.any(|line| line.dominates(&wanted)) {
                return Err("no derived line proves the claimed bound".to_owned());
            }
        }
        if let Some(end) = reached {
            let reaches = best.is_some_and(|best| match sense {
                Sense::Minimise => best <= end,
                Sense::Maximise => best >= end,
            });
            if !reaches {
                return Err("no solution reaches the claimed end".to_owned());
            }
        }

        Ok(())
    }

    fn follows(
        lines: &[(ParsedLine, BTreeSet<usize>)],
        integer: &BTreeSet<usize>,
        at: usize,
        stated: &ParsedLine,
        reason: &ParsedReason,
    ) -> Result<BTreeSet<usize>, String> {
        match reason {
            ParsedReason::Asm => Ok(BTreeSet::from([at])),
            ParsedReason::Lin(listed) => {
                let combined = Combined::of(lines, listed, at)?;
                match combined.line().dominates(stated) {
                    true => Ok(combined.assumed().clone()),
                    false => Err("the combination does not dominate it".to_owned()),
                }
            }
            ParsedReason::Rnd(listed) => {
                let combined = Combined::of(lines, listed, at)?;
                let rounded = combined
                    .rounded(integer)
                    .ok_or_else(|| "the combination cannot be rounded".to_owned())?;
                match rounded.dominates(stated) {
                    true => Ok(combined.assumed().clone()),
                    false => Err("the rounded combination does not dominate it".to_owned()),
                }
            }
            ParsedReason::Uns { first, second } => {
                Checker::unsplit(lines, integer, at, stated, (*first, *second))
            }
        }
    }

    fn unsplit(
        lines: &[(ParsedLine, BTreeSet<usize>)],
        integer: &BTreeSet<usize>,
        at: usize,
        stated: &ParsedLine,
        ((i1, l1), (i2, l2)): ((usize, usize), (usize, usize)),
    ) -> Result<BTreeSet<usize>, String> {
        let read = |index: usize| {
            lines
                .get(index)
                .filter(|_| index < at)
                .ok_or_else(|| format!("no line {index} before it"))
        };
        let (first, second) = (read(i1)?, read(i2)?);
        let (left, right) = (&read(l1)?.0, &read(l2)?.0);
        if !first.0.dominates(stated) || !second.0.dominates(stated) {
            return Err("a side of the split does not dominate it".to_owned());
        }
        let (below, above) = match (left.sign(), right.sign()) {
            (-1, 1) => (left, right),
            (1, -1) => (right, left),
            _ => return Err("the split's assumptions are not opposite".to_owned()),
        };
        let one = BigRational::from_integer(1.into());
        let integral = below
            .terms()
            .iter()
            .all(|(column, value)| integer.contains(column) && value.is_integer());
        if below.terms() != above.terms()
            || !integral
            || !below.rhs().is_integer()
            || *above.rhs() != below.rhs() + one
        {
            return Err("the split's assumptions are not a disjunction".to_owned());
        }
        let mut assumed: BTreeSet<usize> = first
            .1
            .iter()
            .copied()
            .filter(|index| *index != l1)
            .collect();
        assumed.extend(second.1.iter().copied().filter(|index| *index != l2));

        Ok(assumed)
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
    ) -> Result<BTreeMap<usize, BigRational>, String> {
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
        objective: &BTreeMap<usize, BigRational>,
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

    fn reason(words: &mut Tokens<'_>) -> Result<ParsedReason, String> {
        words.expect("{")?;
        let reason = match words.word()? {
            "asm" => ParsedReason::Asm,
            word @ ("lin" | "rnd") => {
                let count = words.index()?;
                let mut listed = Vec::with_capacity(count);
                for _ in 0..count {
                    listed.push((words.index()?, words.value()?));
                }
                match word {
                    "lin" => ParsedReason::Lin(listed),
                    _ => ParsedReason::Rnd(listed),
                }
            }
            "uns" => ParsedReason::Uns {
                first: (words.index()?, words.index()?),
                second: (words.index()?, words.index()?),
            },
            other => return Err(format!("reason {other} not checked")),
        };
        words.expect("}")?;
        Ok(reason)
    }
}

/// Linear combination of earlier parsed VIPR lines together with their unioned assumptions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Combined {
    line: ParsedLine,
    assumed: BTreeSet<usize>,
}

impl Combined {
    /// Forms `sum_i lambda_i * C_i` from `listed` references strictly before `before`, verifying
    /// consistent multiplier signs with each referenced constraint's sense.
    pub fn of(
        lines: &[(ParsedLine, BTreeSet<usize>)],
        listed: &[(usize, BigRational)],
        before: usize,
    ) -> Result<Combined, String> {
        let mut terms: BTreeMap<usize, BigRational> = BTreeMap::new();
        let mut rhs = BigRational::zero();
        let mut assumed = BTreeSet::new();
        let (mut positive, mut negative) = (false, false);
        let mut seen = BTreeSet::new();
        for (index, multiplier) in listed {
            if *index >= before || !seen.insert(*index) {
                return Err(format!("line {index} read out of order or twice"));
            }
            let (read, set) = lines
                .get(*index)
                .ok_or_else(|| format!("no line {index}"))?;
            let signed = multiplier * BigRational::from_integer(read.sign().into());
            positive |= signed.is_positive();
            negative |= signed.is_negative();
            for (column, value) in read.terms() {
                *terms.entry(*column).or_insert_with(BigRational::zero) += multiplier * value;
            }
            rhs += multiplier * read.rhs();
            assumed.extend(set.iter().copied());
        }
        if positive && negative {
            return Err("the multipliers' signs do not agree with the lines' senses".to_owned());
        }
        let sign = match (positive, negative) {
            (true, _) => 1,
            (_, true) => -1,
            _ => 0,
        };

        Ok(Combined {
            line: ParsedLine::new(sign, rhs, terms),
            assumed,
        })
    }

    /// Resulting combined linear constraint.
    pub fn line(&self) -> &ParsedLine {
        &self.line
    }

    /// Union of assumption line indices inherited from referenced lines.
    pub fn assumed(&self) -> &BTreeSet<usize> {
        &self.assumed
    }

    /// Applies Chvatal-Gomory integrality rounding when every nonzero coefficient is integral on
    /// an integer variable.
    pub fn rounded(&self, integer: &BTreeSet<usize>) -> Option<ParsedLine> {
        let integral = self
            .line
            .terms()
            .iter()
            .all(|(column, value)| integer.contains(column) && value.is_integer());
        let rhs = match self.line.sign() {
            1 => self.line.rhs().ceil(),
            -1 => self.line.rhs().floor(),
            _ => return None,
        };

        integral.then(|| ParsedLine::new(self.line.sign(), rhs, self.line.terms().clone()))
    }
}

/// Parsed VIPR constraint represented by sign (`+1` for `G`, `0` for `E`, `-1` for `L`), RHS, and
/// nonzero coefficients.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedLine {
    sign: i8,
    rhs: BigRational,
    terms: BTreeMap<usize, BigRational>,
}

impl ParsedLine {
    /// Creates a parsed constraint, stripping any zero coefficients.
    pub fn new(sign: i8, rhs: BigRational, terms: BTreeMap<usize, BigRational>) -> ParsedLine {
        ParsedLine {
            sign,
            rhs,
            terms: terms
                .into_iter()
                .filter(|(_, value)| !value.is_zero())
                .collect(),
        }
    }

    /// Sense sign (`+1` at least, `0` equal, `-1` at most).
    pub fn sign(&self) -> i8 {
        self.sign
    }

    /// Right-hand side rational value.
    pub fn rhs(&self) -> &BigRational {
        &self.rhs
    }

    /// Nonzero `(variable_index, coefficient)` map.
    pub fn terms(&self) -> &BTreeMap<usize, BigRational> {
        &self.terms
    }

    /// Returns `true` if this constraint is trivially contradictory (`0 >= +`, `0 <= -`, `0 = !=0`).
    pub fn absurd(&self) -> bool {
        self.terms.is_empty()
            && match self.sign {
                1 => self.rhs.is_positive(),
                -1 => self.rhs.is_negative(),
                _ => !self.rhs.is_zero(),
            }
    }

    /// Returns `true` if every point satisfying `self` also satisfies `other`.
    pub fn dominates(&self, other: &ParsedLine) -> bool {
        if self.absurd() {
            return true;
        }
        if self.terms != other.terms {
            return false;
        }
        match other.sign {
            1 => self.sign >= 0 && self.rhs >= other.rhs,
            -1 => self.sign <= 0 && self.rhs <= other.rhs,
            _ => self.sign == 0 && self.rhs == other.rhs,
        }
    }

    /// Evaluates whether sparse `point` satisfies this constraint exactly.
    pub fn holds(&self, point: &BTreeMap<usize, BigRational>) -> bool {
        let activity = self
            .terms
            .iter()
            .filter_map(|(column, value)| point.get(column).map(|at| value * at))
            .fold(BigRational::zero(), |total, term| total + term);
        match self.sign {
            1 => activity >= self.rhs,
            -1 => activity <= self.rhs,
            _ => activity == self.rhs,
        }
    }
}

/// Parsed VIPR justification clause.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedReason {
    /// Assumption (`asm`).
    Asm,
    /// Linear combination (`lin`).
    Lin(Vec<(usize, BigRational)>),
    /// Rounded linear combination (`rnd`).
    Rnd(Vec<(usize, BigRational)>),
    /// Disjunction discharge (`uns`).
    Uns {
        /// `(derived, assumption)` for the first branch.
        first: (usize, usize),
        /// `(derived, assumption)` for the second branch.
        second: (usize, usize),
    },
}

/// Whitespace tokenizer for VIPR 1.0/1.1 text skipping leading `%` comment lines.
#[derive(Clone, Debug)]
pub struct Tokens<'t> {
    words: Vec<&'t str>,
    at: usize,
}

impl<'t> Tokens<'t> {
    /// Tokenizes VIPR `text`, skipping any leading `%` comment lines.
    pub fn new(text: &'t str) -> Tokens<'t> {
        let words = text
            .lines()
            .skip_while(|line| line.trim_start().starts_with('%'))
            .flat_map(str::split_whitespace)
            .collect();
        Tokens { words, at: 0 }
    }

    /// Consumes and returns the next whitespace-delimited token.
    pub fn word(&mut self) -> Result<&'t str, String> {
        let word = self
            .words
            .get(self.at)
            .copied()
            .ok_or_else(|| "the text ends early".to_owned())?;
        self.at += 1;
        Ok(word)
    }

    /// Consumes the next token and checks that it equals `expected`.
    pub fn expect(&mut self, expected: &str) -> Result<(), String> {
        let word = self.word()?;
        match word == expected {
            true => Ok(()),
            false => Err(format!("{expected} expected, {word} read")),
        }
    }

    /// Parses the next token as a non-negative `usize` index.
    pub fn index(&mut self) -> Result<usize, String> {
        let word = self.word()?;
        word.parse()
            .map_err(|_| format!("an index expected, {word} read"))
    }

    /// Parses the next token as a signed `i64` index (`-1` permitted).
    pub fn signed(&mut self) -> Result<i64, String> {
        let word = self.word()?;
        word.parse()
            .map_err(|_| format!("an index expected, {word} read"))
    }

    /// Parses the next token as an exact rational (`p/q`, decimal, or integer).
    pub fn value(&mut self) -> Result<BigRational, String> {
        let word = self.word()?;
        Tokens::rational(word).ok_or_else(|| format!("a value expected, {word} read"))
    }

    /// Parses the next token as a rational endpoint or `None` for `inf`/`-inf`/`+inf`.
    pub fn end(&mut self) -> Result<Option<BigRational>, String> {
        let word = self.word()?;
        match word {
            "inf" | "-inf" | "+inf" => Ok(None),
            _ => Tokens::rational(word)
                .map(Some)
                .ok_or_else(|| format!("a value expected, {word} read")),
        }
    }

    /// Peeks at the next token without consuming it.
    pub fn peek(&self) -> Option<&'t str> {
        self.words.get(self.at).copied()
    }

    fn rational(word: &str) -> Option<BigRational> {
        if let Some((numerator, denominator)) = word.split_once('/') {
            let numerator: BigInt = numerator.parse().ok()?;
            let denominator: BigInt = denominator.parse().ok()?;
            if denominator == BigInt::from(0) {
                return None;
            }
            return Some(BigRational::new(numerator, denominator));
        }
        let (whole, fraction) = word.split_once('.').unwrap_or((word, ""));
        let negative = whole.starts_with('-');
        let digits = format!("{}{fraction}", whole.trim_start_matches(['-', '+']));
        let magnitude: BigInt = digits.parse().ok()?;
        let scale = BigInt::from(10).pow(u32::try_from(fraction.len()).ok()?);
        let value = BigRational::new(magnitude, scale);
        Some(if negative { -value } else { value })
    }
}
