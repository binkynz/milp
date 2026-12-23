//! Normalised sparse lines and the few of them that may repeat.
//!
//! A line is divided by the gcd of its coefficients and by the sign of its first one, so parallel
//! lines hold the same terms. Most lines are parallel to none: a hash of the terms rules those out
//! before any two lines are compared.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
//! - Burton H. Bloom (1970). Space/time trade-offs in hash coding with allowable errors. Communications of the ACM 13(7):422-426.

use milp_exact::integer;

use crate::sparse::bitmap;
use crate::state::partition;

/// One normalised line: which row or column it came from and what it was divided by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Line {
    pub(super) owner: u32,
    pub(super) gcd: u64,
    pub(super) sign: i8,
    begin: usize,
    end: usize,
    hash: u64,
}

/// Normalised lines, their terms back to back in one buffer.
#[derive(Debug, Default)]
pub(super) struct Signatures {
    terms: Vec<(u32, i64)>,
    lines: Vec<Line>,
}

impl Signatures {
    pub(super) fn with_capacity(lines: usize, terms: usize) -> Signatures {
        Signatures {
            terms: Vec::with_capacity(terms),
            lines: Vec::with_capacity(lines),
        }
    }

    pub(super) fn lines(&self) -> &[Line] {
        &self.lines
    }

    pub(super) fn terms(&self, line: &Line) -> &[(u32, i64)] {
        self.terms.get(line.begin..line.end).unwrap_or_default()
    }

    /// Appends the line with these terms, whose keys are unique, in ascending key order. A line
    /// without a nonzero term, or whose normalised coefficients leave `i64`, is left out.
    pub(super) fn push(&mut self, owner: u32, terms: impl Iterator<Item = (u32, i64)>) {
        let begin = self.terms.len();
        self.terms.extend(terms);
        if !self.normalise(owner, begin) {
            self.terms.truncate(begin);
        }
    }

    fn normalise(&mut self, owner: u32, begin: usize) -> bool {
        let Some(terms) = self.terms.get_mut(begin..) else {
            return false;
        };
        if !terms.is_sorted_by(|a, b| a.0 < b.0) {
            terms.sort_unstable_by_key(|&(key, _)| key);
        }
        let Some(&(_, first)) = terms.first() else {
            return false;
        };
        let mut gcd = 0_u64;
        for &(_, value) in terms.iter() {
            gcd = integer::gcd_u64(gcd, value.unsigned_abs());
            if gcd == 1 {
                break;
            }
        }
        if gcd == 0 {
            return false;
        }

        let sign: i8 = if first < 0 { -1 } else { 1 };
        let mut hash = 0_u64;
        for (key, value) in terms.iter_mut() {
            let Some(quotient) = quotient(*value, gcd, sign) else {
                return false;
            };
            *value = quotient;
            hash = hash
                .rotate_left(5)
                .wrapping_add(u64::from(*key))
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ quotient.cast_unsigned();
        }
        self.lines.push(Line {
            owner,
            gcd,
            sign,
            begin,
            end: self.terms.len(),
            hash: partition::SplitMix::mix(hash),
        });
        true
    }

    /// Whether each line may share its terms with another: never false for one that does.
    pub(super) fn repeated(&self) -> Vec<bool> {
        let slots = u32::try_from(self.lines.len().saturating_mul(16))
            .unwrap_or(u32::MAX)
            .clamp(64, 1 << 24)
            .next_power_of_two();
        let slot =
            |line: &Line| u32::try_from(line.hash & u64::from(slots - 1)).unwrap_or_default();
        let mut seen = bitmap::Bitmap::new(slots);
        let mut again = bitmap::Bitmap::new(slots);
        for line in &self.lines {
            if !seen.insert(slot(line)) {
                again.insert(slot(line));
            }
        }
        self.lines
            .iter()
            .map(|line| again.contains(slot(line)))
            .collect()
    }
}

// `value / gcd` with the sign flipped for a negative `sign`; `gcd` divides `value`.
fn quotient(value: i64, gcd: u64, sign: i8) -> Option<i64> {
    let magnitude = if gcd == 1 {
        value.unsigned_abs()
    } else {
        value.unsigned_abs() / gcd
    };
    if (value < 0) == (sign < 0) {
        i64::try_from(magnitude).ok()
    } else {
        0_i64.checked_sub_unsigned(magnitude)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super as signature;

    #[test]
    fn a_line_is_normalised_by_gcd_and_leading_sign() {
        let mut signatures = signature::Signatures::default();
        signatures.push(7, [(4, 6), (1, -9), (2, 0)].into_iter());
        signatures.push(8, [(3, 0)].into_iter());
        signatures.push(9, std::iter::empty());
        signatures.push(10, [(0, -1), (1, i64::MIN)].into_iter());
        signatures.push(11, [(0, 1), (1, i64::MIN)].into_iter());

        let [first, last] = signatures.lines() else {
            panic!("two lines have a normal form");
        };
        assert_eq!((first.owner, first.gcd, first.sign), (7, 3, -1));
        assert_eq!(signatures.terms(first), [(1, 3), (2, 0), (4, -2)]);
        assert_eq!((last.owner, last.gcd, last.sign), (11, 1, 1));
        assert_eq!(signatures.terms(last), [(0, 1), (1, i64::MIN)]);
    }

    proptest! {
        #[test]
        fn quotient_matches_wide_division(value in any::<i64>(), gcd in 1_u64.., negative: bool) {
            let sign: i8 = if negative { -1 } else { 1 };
            let exact = i128::from(value) / i128::from(gcd) * i128::from(sign);
            prop_assert_eq!(signature::quotient(value, gcd, sign), i64::try_from(exact).ok());
        }

        #[test]
        fn every_line_with_a_parallel_partner_is_marked(
            lines in prop::collection::vec(
                prop::collection::btree_map(0_u32..4, -3_i64..=3, 0..4), 0..60),
        ) {
            let mut signatures = signature::Signatures::with_capacity(lines.len(), 0);
            for (owner, line) in (0_u32..).zip(&lines) {
                signatures.push(owner, line.iter().map(|(&key, &value)| (key, value)));
            }
            let repeated = signatures.repeated();
            prop_assert_eq!(repeated.len(), signatures.lines().len());
            for (at, (line, marked)) in signatures.lines().iter().zip(repeated).enumerate() {
                let shared = signatures.lines().iter().enumerate().any(|(other, with)| {
                    other != at && signatures.terms(with) == signatures.terms(line)
                });
                prop_assert!(!shared || marked);
            }
        }
    }
}
