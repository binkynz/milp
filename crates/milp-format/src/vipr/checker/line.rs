//! Parsed VIPR linear constraints, justifications, and exact linear combinations.

use std::collections::{BTreeMap, BTreeSet, btree_map};

use num_traits::{One as _, Signed as _, Zero as _};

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
        listed: &[(usize, num_rational::BigRational)],
        before: usize,
    ) -> Result<Combined, String> {
        let mut terms: BTreeMap<usize, num_rational::BigRational> = BTreeMap::new();
        let mut rhs = num_rational::BigRational::zero();
        let mut assumed = BTreeSet::new();
        let (mut positive, mut negative) = (false, false);
        let mut seen = if listed.len() > 1 {
            Some(BTreeSet::new())
        } else {
            None
        };
        for (index, multiplier) in listed {
            if *index >= before || seen.as_mut().is_some_and(|set| !set.insert(*index)) {
                return Err(format!("line {index} read out of order or twice"));
            }
            let (read, set) = lines
                .get(*index)
                .ok_or_else(|| format!("no line {index}"))?;
            let kind = mult_kind(multiplier);
            match kind.sign() * read.sign().signum() {
                1 => positive = true,
                -1 => negative = true,
                _ => {}
            }
            if !matches!(kind, MultKind::Zero) {
                for (column, value) in read.terms() {
                    match terms.entry(*column) {
                        btree_map::Entry::Vacant(entry) => {
                            entry.insert(scale_value(multiplier, kind, value));
                        }
                        btree_map::Entry::Occupied(mut entry) => {
                            add_scaled(entry.get_mut(), multiplier, kind, value);
                        }
                    }
                }
                if !read.rhs().is_zero() {
                    add_scaled(&mut rhs, multiplier, kind, read.rhs());
                }
            }
            if !set.is_empty() {
                assumed.extend(set.iter().copied());
            }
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
    #[must_use]
    pub fn line(&self) -> &ParsedLine {
        &self.line
    }

    /// Union of assumption line indices inherited from referenced lines.
    #[must_use]
    pub fn assumed(&self) -> &BTreeSet<usize> {
        &self.assumed
    }

    /// Applies Chvatal-Gomory integrality rounding when every nonzero coefficient is integral on
    /// an integer variable.
    #[must_use]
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
    rhs: num_rational::BigRational,
    terms: BTreeMap<usize, num_rational::BigRational>,
}

impl ParsedLine {
    /// Creates a parsed constraint, stripping any zero coefficients.
    #[must_use]
    pub fn new(
        sign: i8,
        rhs: num_rational::BigRational,
        mut terms: BTreeMap<usize, num_rational::BigRational>,
    ) -> ParsedLine {
        terms.retain(|_, value| !value.is_zero());
        ParsedLine { sign, rhs, terms }
    }

    /// Sense sign (`+1` at least, `0` equal, `-1` at most).
    #[must_use]
    pub fn sign(&self) -> i8 {
        self.sign
    }

    /// Right-hand side rational value.
    #[must_use]
    pub fn rhs(&self) -> &num_rational::BigRational {
        &self.rhs
    }

    /// Nonzero `(variable_index, coefficient)` map.
    #[must_use]
    pub fn terms(&self) -> &BTreeMap<usize, num_rational::BigRational> {
        &self.terms
    }

    /// Returns `true` if this constraint is trivially contradictory (`0 >= +`, `0 <= -`, `0 = !=0`).
    #[must_use]
    pub fn absurd(&self) -> bool {
        self.terms.is_empty() && is_absurd_rhs(self.sign, &self.rhs)
    }

    /// Returns `true` if every point satisfying `self` also satisfies `other`.
    #[must_use]
    pub fn dominates(&self, other: &ParsedLine) -> bool {
        if self.absurd() {
            return true;
        }
        if self.terms != other.terms {
            return false;
        }
        dominates_sense_rhs(self.sign, &self.rhs, other.sign, &other.rhs)
    }

    /// Evaluates whether sparse `point` satisfies this constraint exactly.
    #[must_use]
    pub fn holds(&self, point: &BTreeMap<usize, num_rational::BigRational>) -> bool {
        let activity = self
            .terms
            .iter()
            .filter_map(|(column, value)| point.get(column).map(|at| value * at))
            .fold(num_rational::BigRational::zero(), |total, term| {
                total + term
            });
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
    Lin(Vec<(usize, num_rational::BigRational)>),
    /// Rounded linear combination (`rnd`).
    Rnd(Vec<(usize, num_rational::BigRational)>),
    /// Disjunction discharge (`uns`).
    Uns {
        /// `(derived, assumption)` for the first branch.
        first: (usize, usize),
        /// `(derived, assumption)` for the second branch.
        second: (usize, usize),
    },
}

pub(super) enum TermAcc {
    Stamped {
        stamp: Vec<u64>,
        pos: Vec<usize>,
        entries: Vec<(usize, num_rational::BigRational)>,
        current: u64,
    },
    Map(BTreeMap<usize, num_rational::BigRational>),
}

impl TermAcc {
    pub(super) fn new(variables: usize, has_derived: bool) -> TermAcc {
        if has_derived && variables <= super::MAX_PREALLOC {
            TermAcc::Stamped {
                stamp: vec![0; variables],
                pos: vec![0; variables],
                entries: Vec::new(),
                current: 0,
            }
        } else {
            TermAcc::Map(BTreeMap::new())
        }
    }

    pub(super) fn reset(&mut self) {
        match self {
            TermAcc::Stamped {
                stamp,
                entries,
                current,
                ..
            } => {
                entries.clear();
                if *current == u64::MAX {
                    stamp.fill(0);
                    *current = 1;
                } else {
                    *current += 1;
                }
            }
            TermAcc::Map(map) => map.clear(),
        }
    }

    pub(super) fn add(
        &mut self,
        column: usize,
        multiplier: &num_rational::BigRational,
        kind: MultKind,
        value: &num_rational::BigRational,
    ) -> Result<(), String> {
        match self {
            TermAcc::Stamped {
                stamp,
                pos,
                entries,
                current,
            } => {
                let slot_stamp = stamp
                    .get_mut(column)
                    .ok_or_else(|| format!("variable {column} out of range"))?;
                let slot_pos = pos
                    .get_mut(column)
                    .ok_or_else(|| format!("variable {column} out of range"))?;
                if *slot_stamp == *current {
                    if let Some((_, acc)) = entries.get_mut(*slot_pos) {
                        add_scaled(acc, multiplier, kind, value);
                    }
                } else {
                    *slot_stamp = *current;
                    *slot_pos = entries.len();
                    entries.push((column, scale_value(multiplier, kind, value)));
                }
                Ok(())
            }
            TermAcc::Map(map) => {
                match map.entry(column) {
                    btree_map::Entry::Vacant(entry) => {
                        entry.insert(scale_value(multiplier, kind, value));
                    }
                    btree_map::Entry::Occupied(mut entry) => {
                        add_scaled(entry.get_mut(), multiplier, kind, value);
                    }
                }
                Ok(())
            }
        }
    }

    pub(super) fn all_integral(&self, is_int: impl Fn(usize) -> bool) -> bool {
        let mut ok = true;
        self.for_each_term(|col, val| {
            if ok && !val.is_zero() && !(is_int(col) && val.is_integer()) {
                ok = false;
            }
        });
        ok
    }

    pub(super) fn dominates(
        &self,
        sign: i8,
        rhs: &num_rational::BigRational,
        stated: &ParsedLine,
    ) -> bool {
        let stated_terms = stated.terms();
        let mut nnz = 0usize;
        let mut terms_match = true;
        self.for_each_term(|col, val| {
            if !val.is_zero() {
                nnz += 1;
                if terms_match && stated_terms.get(&col) != Some(val) {
                    terms_match = false;
                }
            }
        });
        if nnz == 0 && is_absurd_rhs(sign, rhs) {
            return true;
        }
        if !terms_match || nnz != stated_terms.len() {
            return false;
        }
        dominates_sense_rhs(sign, rhs, stated.sign(), stated.rhs())
    }

    fn for_each_term(&self, mut f: impl FnMut(usize, &num_rational::BigRational)) {
        match self {
            TermAcc::Stamped { entries, .. } => {
                for (col, val) in entries {
                    f(*col, val);
                }
            }
            TermAcc::Map(map) => {
                for (col, val) in map {
                    f(*col, val);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum MultKind {
    Zero,
    One,
    NegOne,
    PosOther,
    NegOther,
}

impl MultKind {
    pub(super) fn sign(self) -> i8 {
        match self {
            MultKind::Zero => 0,
            MultKind::One | MultKind::PosOther => 1,
            MultKind::NegOne | MultKind::NegOther => -1,
        }
    }
}

pub(super) fn mult_kind(multiplier: &num_rational::BigRational) -> MultKind {
    if multiplier.is_zero() {
        MultKind::Zero
    } else if multiplier.denom().is_one() {
        let numer = multiplier.numer();
        if numer.is_one() {
            MultKind::One
        } else if numer.sign() == num_bigint::Sign::Minus && numer.magnitude().is_one() {
            MultKind::NegOne
        } else if numer.sign() == num_bigint::Sign::Plus {
            MultKind::PosOther
        } else {
            MultKind::NegOther
        }
    } else if multiplier.is_positive() {
        MultKind::PosOther
    } else {
        MultKind::NegOther
    }
}

fn scale_value(
    multiplier: &num_rational::BigRational,
    kind: MultKind,
    value: &num_rational::BigRational,
) -> num_rational::BigRational {
    match kind {
        MultKind::Zero => num_rational::BigRational::zero(),
        MultKind::One => value.clone(),
        MultKind::NegOne => -value.clone(),
        MultKind::PosOther | MultKind::NegOther => multiplier * value,
    }
}

pub(super) fn add_scaled(
    acc: &mut num_rational::BigRational,
    multiplier: &num_rational::BigRational,
    kind: MultKind,
    value: &num_rational::BigRational,
) {
    match kind {
        MultKind::Zero => {}
        MultKind::One => *acc += value,
        MultKind::NegOne => *acc -= value,
        MultKind::PosOther | MultKind::NegOther => *acc += multiplier * value,
    }
}

fn is_absurd_rhs(sign: i8, rhs: &num_rational::BigRational) -> bool {
    match sign {
        1 => rhs.is_positive(),
        -1 => rhs.is_negative(),
        _ => !rhs.is_zero(),
    }
}

fn dominates_sense_rhs(
    self_sign: i8,
    self_rhs: &num_rational::BigRational,
    other_sign: i8,
    other_rhs: &num_rational::BigRational,
) -> bool {
    match other_sign {
        1 => self_sign >= 0 && self_rhs >= other_rhs,
        -1 => self_sign <= 0 && self_rhs <= other_rhs,
        _ => self_sign == 0 && self_rhs == other_rhs,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    fn rat(n: i64, d: i64) -> num_rational::BigRational {
        num_rational::BigRational::new(n.into(), d.into())
    }

    #[test]
    fn combined_of_preserves_sign_flag_for_non_unit_i8_signs() {
        let pos = super::ParsedLine::new(2, rat(1, 1), BTreeMap::from([(0, rat(1, 1))]));
        let neg = super::ParsedLine::new(-3, rat(2, 1), BTreeMap::from([(0, rat(1, 1))]));
        let lines = vec![(pos, BTreeSet::new()), (neg, BTreeSet::new())];

        let pos_only = super::Combined::of(&lines, &[(0, rat(1, 1))], 2);
        assert!(pos_only.is_ok());
        assert_eq!(pos_only.map(|c| c.line().sign()), Ok(1));

        let neg_only = super::Combined::of(&lines, &[(1, rat(1, 1))], 2);
        assert!(neg_only.is_ok());
        assert_eq!(neg_only.map(|c| c.line().sign()), Ok(-1));

        // Opposite non-unit signs must conflict just like +1 and -1.
        assert!(super::Combined::of(&lines, &[(0, rat(1, 1)), (1, rat(1, 1))], 2).is_err());

        // Flipped by negative multiplier: sign=2 * -1 => -1, sign=-3 * -1 => +1.
        assert_eq!(
            super::Combined::of(&lines, &[(0, rat(-1, 1))], 2).map(|c| c.line().sign()),
            Ok(-1)
        );
        assert_eq!(
            super::Combined::of(&lines, &[(1, rat(-1, 1))], 2).map(|c| c.line().sign()),
            Ok(1)
        );
    }

    #[test]
    fn term_acc_stamped_and_map_agree_on_cancellation_and_absurd_dominance() {
        let half = rat(1, 2);
        let neg_half = rat(-1, 2);
        let one = rat(1, 1);
        let stated_nonempty =
            super::ParsedLine::new(1, rat(0, 1), BTreeMap::from([(0, rat(1, 1))]));
        let stated_absurd = super::ParsedLine::new(1, rat(2, 1), BTreeMap::new());
        let stated_zero = super::ParsedLine::new(1, rat(0, 1), BTreeMap::new());

        for mut acc in [
            super::TermAcc::new(4, true),
            super::TermAcc::new(super::super::MAX_PREALLOC + 1, true),
        ] {
            acc.reset();
            // Add (1/2)*x0 + (-1/2)*x0 -> cancels to exact zero on non-integer column 0.
            assert!(acc.add(0, &one, super::mult_kind(&one), &half).is_ok());
            assert!(acc.add(0, &one, super::mult_kind(&one), &neg_half).is_ok());
            // Zeroed fractional term on non-integer column must pass all_integral.
            assert!(acc.all_integral(|_| false));
            // Absurd (0 >= 1) dominates even a non-empty stated constraint.
            assert!(acc.dominates(1, &one, &stated_nonempty));
            assert!(acc.dominates(1, &one, &stated_absurd));
            // Non-absurd empty (0 >= 0) dominates 0 >= 0, not non-empty x0 >= 0.
            assert!(acc.dominates(1, &rat(0, 1), &stated_zero));
            assert!(!acc.dominates(1, &rat(0, 1), &stated_nonempty));

            // Reset clears prior entries cleanly and handles +1/-1/other scaling.
            acc.reset();
            let two = rat(2, 1);
            assert!(acc.add(1, &two, super::mult_kind(&two), &half).is_ok());
            assert!(acc.add(1, &one, super::MultKind::NegOne, &one).is_ok());
            assert!(acc.all_integral(|_| false));
            assert!(acc.dominates(1, &one, &stated_nonempty));
        }
    }
}
