//! Multi-limb exact multiplier listings for wide-precision corrected safe bounds.
//!
//! Keep the wide pass's multipliers where its bound has no 384-bit list, its value floored or a
//! multiplier past 384 bits, and hand them out as limbs only when asked, because a caller that
//! never asks must compute nothing new while one writing a proof needs every multiplier and the
//! engine takes no big-integer dependency.

use std::cmp::Ordering;
use std::sync::Arc;

use milp_exact::integer::{self, Integer as _};
use milp_exact::vast;

use crate::bound::correction;
use crate::model::row;

/// Exact multi-limb row multipliers in model units from a wide-precision free-column correction.
///
/// Returned by [`crate::solve::solution::View::safe_wide_correction`] and
/// [`crate::session::Session::wide_correction`] when a wide correction succeeded but its
/// multipliers or exact bound exceeded 384-bit [`milp_exact::value::Value`] limits (for a floored
/// bound, the listing proves the exact value lying at or above the floored value).
///
/// All entries share one odd positive denominator and one binary exponent, reduced to lowest
/// terms as a whole.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Listing {
    multipliers: Vec<(row::Id, Entry)>,
    moved: u32,
}

impl Listing {
    /// Returns the non-zero `(row, multiplier)` entries in ascending [`row::Id`] order.
    pub fn multipliers(&self) -> &[(row::Id, Entry)] {
        &self.multipliers
    }

    /// Returns the number of rows whose multipliers were adjusted by the correction.
    pub fn moved(&self) -> u32 {
        self.moved
    }

    fn new(multipliers: Vec<(row::Id, Entry)>, moved: u32) -> Listing {
        Listing { multipliers, moved }
    }
}

/// One exact rational multiplier `sign * numerator / (2^exponent * denominator)` represented
/// in little-endian 64-bit magnitude limbs inside a [`Listing`].
///
/// `denominator` is odd, positive, and shared across every entry in its [`Listing`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    sign: Ordering,
    numerator: Vec<u64>,
    exponent: u32,
    denominator: Arc<[u64]>,
}

impl Entry {
    /// Returns the sign of the multiplier (`Less` for negative, `Greater` for positive).
    pub fn sign(&self) -> Ordering {
        self.sign
    }

    /// Returns the little-endian 64-bit limbs of `|numerator|`, trimmed to the highest
    /// non-zero limb.
    pub fn numerator(&self) -> &[u64] {
        &self.numerator
    }

    /// Returns the binary exponent `e` in the shared denominator `2^e * denominator`.
    pub fn exponent(&self) -> u32 {
        self.exponent
    }

    /// Returns the little-endian 64-bit limbs of the shared odd positive denominator.
    pub fn denominator(&self) -> &[u64] {
        &self.denominator
    }

    fn new(
        sign: Ordering,
        numerator: Vec<u64>,
        (exponent, denominator): (u32, Arc<[u64]>),
    ) -> Entry {
        Entry {
            sign,
            numerator,
            exponent,
            denominator,
        }
    }
}

// The corrected multipliers Y' over 2^E·D the wide pass read a bound from, as built, with D, E
// and the number of rows the correction moved; the reduced costs are not kept.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Widened {
    denominator: vast::Vast,
    multipliers: Vec<vast::Vast>,
    moved: usize,
    exponent: u16,
}

impl Widened {
    pub(crate) fn new(combination: correction::Corrected<vast::Vast>, exponent: u16) -> Widened {
        let (denominator, multipliers, moved) = combination.into_multipliers();
        Widened {
            denominator,
            multipliers,
            moved,
            exponent,
        }
    }

    // The nonzero multipliers Y'_i / (2^E·D) over one odd denominator and exponent, the list in
    // lowest terms as a whole: D's factors of two moved into the exponent, the odd common factor
    // of every numerator and D divided out, then the factors of two every numerator shares, as
    // far as the exponent goes. None where D is not positive. Nothing it does is counted.
    pub(crate) fn listing(&self) -> Option<Listing> {
        let denominator = self.denominator;
        if denominator.signum() != Ordering::Greater {
            return None;
        }
        let twos = denominator.trailing_zeros();
        let mut odd = denominator.floor_shr(twos);
        let mut exponent = u32::from(self.exponent).checked_add(twos)?;

        let nonzero: Vec<(row::Id, vast::Vast)> = (0_u32..)
            .zip(&self.multipliers)
            .filter(|(_, multiplier)| multiplier.signum() != Ordering::Equal)
            .map(|(slot, &multiplier)| (row::Id::new(slot), multiplier))
            .collect();
        let mut common = odd;
        for (_, multiplier) in &nonzero {
            common = common.gcd(multiplier)?;
        }
        odd = integer::Division::exact(&odd, &common)?;
        let shared = nonzero
            .iter()
            .map(|(_, multiplier)| multiplier.trailing_zeros())
            .min()
            .unwrap_or(0)
            .min(exponent);
        exponent -= shared;

        let denominator: Arc<[u64]> = Arc::from(odd.magnitude_limbs());
        let multipliers = nonzero
            .into_iter()
            .map(|(row, multiplier)| {
                let numerator = integer::Division::exact(&multiplier, &common)?.floor_shr(shared);
                Some((
                    row,
                    Entry::new(
                        numerator.signum(),
                        numerator.magnitude_limbs(),
                        (exponent, Arc::clone(&denominator)),
                    ),
                ))
            })
            .collect::<Option<Vec<_>>>()?;
        let moved = u32::try_from(self.moved).ok()?;
        Some(Listing::new(multipliers, moved))
    }
}
