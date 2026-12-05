//! Activity-based bound tightening and exact quotient rounding.
//!
//! # References
//!
//! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.

use milp_simplex::column;

use crate::model::column as core_column;
use crate::presolve::record;
use crate::presolve::working::row::{open, span};

// The bounds a row's sides put on one of its columns from the row's span: on the upper side the
// room the side leaves once every other column is at its least, on the lower side once every
// other is at its most, divided by the coefficient, rounded so no point the row allows is cut
// off. The bound from the upper side comes first. A side of the row gives nothing where another
// term reaches without bound there; where the column's own term is the one that does, the rest
// of the row is finite and the bound falls on the column's free side.
pub(crate) struct Implied;

impl Implied {
    pub(crate) fn of(
        span: &span::Span,
        sides: (Option<i128>, Option<i128>),
        a: i64,
        (listed, free): (column::Bounds, open::Open),
        kind: core_column::Integrality,
    ) -> [Option<(record::Side, i128)>; 2] {
        let (least, most) = span::Span::reach(a, listed, free);
        let (open_least, open_most) = span.open();
        // The rest of the row's least and most activity, without this column's term.
        let rest = |own: Option<i128>, total: i128, open: u32| match own {
            Some(own) if open == 0 => total.checked_sub(own),
            Some(_) => None,
            None => (open == 1).then_some(total),
        };
        let rest_least = rest(least, span.least(), open_least);
        let rest_most = rest(most, span.most(), open_most);

        Implied::from_rest((rest_least, rest_most), sides, a, kind)
    }

    pub(crate) fn from_rest(
        (rest_least, rest_most): (Option<i128>, Option<i128>),
        sides: (Option<i128>, Option<i128>),
        a: i64,
        kind: core_column::Integrality,
    ) -> [Option<(record::Side, i128)>; 2] {
        let a = i128::from(a);
        let (lower, upper) = sides;
        let from_upper = upper.zip(rest_least).and_then(|(upper, rest)| {
            let room = upper.checked_sub(rest)?;
            match a > 0 {
                true => Some((
                    record::Side::Upper,
                    quotient::Quotient::down(room, a, kind)?,
                )),
                false => Some((record::Side::Lower, quotient::Quotient::up(room, a, kind)?)),
            }
        });
        let from_lower = lower.zip(rest_most).and_then(|(lower, rest)| {
            let room = lower.checked_sub(rest)?;
            match a > 0 {
                true => Some((record::Side::Lower, quotient::Quotient::up(room, a, kind)?)),
                false => Some((
                    record::Side::Upper,
                    quotient::Quotient::down(room, a, kind)?,
                )),
            }
        });

        [from_upper, from_lower]
    }
}

pub(crate) mod quotient {
    use crate::model::column;

    // The bound a row's slack puts on one column, as an exact quotient: an integer column's bound
    // rounds inwards, a continuous one's outwards, so it never cuts off a point the row allows.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) struct Quotient;

    impl Quotient {
        // bound / a as a lower bound on x: rounded up for an integer column, down for a continuous
        // one. None when a is 0 or the quotient passes i128.
        pub(crate) fn up(bound: i128, a: i128, kind: column::Integrality) -> Option<i128> {
            let (numerator, denominator) = Quotient::signed(bound, a)?;

            match kind {
                column::Integrality::Integer => numerator
                    .checked_neg()?
                    .checked_div_euclid(denominator)?
                    .checked_neg(),
                column::Integrality::Continuous => numerator.checked_div_euclid(denominator),
            }
        }

        // bound / a as an upper bound on x, rounded the other way.
        pub(crate) fn down(bound: i128, a: i128, kind: column::Integrality) -> Option<i128> {
            let (numerator, denominator) = Quotient::signed(bound, a)?;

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
}
