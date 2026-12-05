//! Activity-based implied bound derivation and exact quotient rounding.
//!
//! # References
//!
//! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming
//!   problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
//! - Martin W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.

use milp_core::domain;
use milp_core::model::column;

use crate::working::row;

pub(crate) struct Implied;

impl Implied {
    pub(crate) fn of(
        span: &row::Span,
        sides: (Option<i128>, Option<i128>),
        a: i64,
        (listed, free): (domain::Bounds, row::Open),
        kind: column::Integrality,
    ) -> [Option<(domain::Side, i128)>; 2] {
        let (least, most) = row::Span::reach(a, listed, free);
        let (open_least, open_most) = span.open();
        let rest = |own: Option<i128>, total: i128, open: u32| match own {
            Some(own) if open == 0 => total.checked_sub(own),
            Some(_) => None,
            None => (open == 1).then_some(total),
        };
        let rest_least = rest(least, span.least(), open_least);
        let rest_most = rest(most, span.most(), open_most);

        Self::from_rest((rest_least, rest_most), sides, a, kind)
    }

    pub(crate) fn from_rest(
        (rest_least, rest_most): (Option<i128>, Option<i128>),
        sides: (Option<i128>, Option<i128>),
        a: i64,
        kind: column::Integrality,
    ) -> [Option<(domain::Side, i128)>; 2] {
        let a = i128::from(a);
        let (lower, upper) = sides;
        let from_upper = upper.zip(rest_least).and_then(|(upper, rest)| {
            let room = upper.checked_sub(rest)?;
            match a > 0 {
                true => Some((domain::Side::Upper, Quotient::down(room, a, kind)?)),
                false => Some((domain::Side::Lower, Quotient::up(room, a, kind)?)),
            }
        });
        let from_lower = lower.zip(rest_most).and_then(|(lower, rest)| {
            let room = lower.checked_sub(rest)?;
            match a > 0 {
                true => Some((domain::Side::Lower, Quotient::up(room, a, kind)?)),
                false => Some((domain::Side::Upper, Quotient::down(room, a, kind)?)),
            }
        });

        [from_upper, from_lower]
    }
}

/// Exact quotient rounding (`bound / a`) preserving all feasible integer or continuous points.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Quotient;

impl Quotient {
    pub(crate) fn up(bound: i128, a: i128, kind: column::Integrality) -> Option<i128> {
        let (numerator, denominator) = Self::signed(bound, a)?;

        match kind {
            column::Integrality::Integer => numerator
                .checked_neg()?
                .checked_div_euclid(denominator)?
                .checked_neg(),
            column::Integrality::Continuous => numerator.checked_div_euclid(denominator),
        }
    }

    pub(crate) fn down(bound: i128, a: i128, kind: column::Integrality) -> Option<i128> {
        let (numerator, denominator) = Self::signed(bound, a)?;

        match kind {
            column::Integrality::Integer => numerator.checked_div_euclid(denominator),
            column::Integrality::Continuous => numerator
                .checked_neg()?
                .checked_div_euclid(denominator)?
                .checked_neg(),
        }
    }

    fn signed(bound: i128, a: i128) -> Option<(i128, i128)> {
        match a {
            0 => None,
            positive if positive > 0 => Some((bound, positive)),
            negative => Some((bound.checked_neg()?, negative.checked_neg()?)),
        }
    }
}
