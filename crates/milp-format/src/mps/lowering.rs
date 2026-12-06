//! Sequential MPS `BOUNDS` boxing and exact infinity-threshold classification.

pub(super) mod boxing {
    //! Sequential MPS `BOUNDS` resolution into per-column decimal boxes and integrality kinds.
    //!
    //! Evaluates bound records in file order and validates infinite-magnitude sides only after the
    //! final line, so later overrides on the same side supersede earlier ones cleanly.

    use milp_core::raw as core_raw;
    use milp_exact::decimal;

    use super::threshold;
    use crate::mps;

    // Every column starts at zero with no upper side. An upper bound below zero on a zero lower side
    // frees that side; LI and UI act as LO and UP and make the column integer; a binary bound boxes
    // the column at zero and one and makes it integer, whatever its value field says and wherever the
    // markers leave it, and a later line changes only the box. A value at or past the file's
    // infinity is no limit on its own side; on the other side it is refused, unless a later line sets
    // that side again, so the box is judged once every line is read.
    #[derive(Clone, Copy, Debug)]
    pub(in crate::mps) struct Boxing<'m> {
        mps: &'m mps::Mps,
    }

    impl<'m> Boxing<'m> {
        pub(in crate::mps) fn new(mps: &'m mps::Mps) -> Boxing<'m> {
            Boxing { mps }
        }

        pub(in crate::mps) fn boxes(
            &self,
        ) -> Result<Vec<(Option<decimal::Decimal>, Option<decimal::Decimal>)>, mps::Error> {
            let threshold = threshold::Threshold::new(self.mps.infinity());
            // Each side's value, and the line whose infinite value on that side is still to refuse.
            let mut boxes: Vec<[(Option<decimal::Decimal>, Option<mps::Limit>); 2]> = self
                .mps
                .columns()
                .iter()
                .map(|_| [(Some(decimal::Decimal::integer(0)), None), (None, None)])
                .collect();

            for bound in self.mps.bounds() {
                let Some([lower, upper]) = boxes.get_mut(bound.column) else {
                    continue;
                };
                let kind = bound.kind;
                let set = |side: Option<Option<decimal::Decimal>>| {
                    side.map_or((None, Some(kind)), |side| (side, None))
                };
                match (kind, &bound.value) {
                    (mps::Limit::Upper | mps::Limit::IntegerUpper, Some(value)) => {
                        if value.is_negative()
                            && lower.0.as_ref().is_some_and(decimal::Decimal::is_zero)
                        {
                            *lower = (None, None);
                        }
                        *upper = set(threshold.upper(value));
                    }
                    (mps::Limit::Lower | mps::Limit::IntegerLower, Some(value)) => {
                        *lower = set(threshold.lower(value));
                    }
                    (mps::Limit::Fixed, Some(value)) if threshold.reaches(value) => {
                        *lower = (None, Some(kind));
                        *upper = (None, Some(kind));
                    }
                    (mps::Limit::Fixed, Some(value)) => {
                        *lower = (Some(value.clone()), None);
                        *upper = (Some(value.clone()), None);
                    }
                    (mps::Limit::Free, _) => {
                        *lower = (None, None);
                        *upper = (None, None);
                    }
                    (mps::Limit::Minus, _) => *lower = (None, None),
                    (mps::Limit::Plus, _) => *upper = (None, None),
                    (mps::Limit::Binary, _) => {
                        *lower = (Some(decimal::Decimal::integer(0)), None);
                        *upper = (Some(decimal::Decimal::integer(1)), None);
                    }
                    (
                        mps::Limit::Upper
                        | mps::Limit::Lower
                        | mps::Limit::Fixed
                        | mps::Limit::IntegerLower
                        | mps::Limit::IntegerUpper,
                        None,
                    ) => {}
                }
            }

            self.mps
                .columns()
                .iter()
                .zip(boxes)
                .map(|(column, [(lower, low), (upper, up)])| match low.or(up) {
                    Some(limit) => Err(mps::Error::InfiniteBound {
                        column: column.name.clone(),
                        limit,
                    }),
                    None => Ok((lower, upper)),
                })
                .collect()
        }

        pub(in crate::mps) fn kinds(&self) -> Vec<core_raw::RawVarKind> {
            let mut kinds: Vec<core_raw::RawVarKind> = self
                .mps
                .columns()
                .iter()
                .map(|column| column.kind)
                .collect();

            for bound in self
                .mps
                .bounds()
                .iter()
                .filter(|bound| bound.kind.integral())
            {
                if let Some(kind) = kinds.get_mut(bound.column) {
                    *kind = core_raw::RawVarKind::Integer;
                }
            }

            kinds
        }
    }
}

pub(super) mod threshold {
    //! Exact infinity-threshold classification for MPS bounds, right-hand sides, and ranges.
    //!
    //! Treats values at or beyond the configured magnitude threshold as unbounded on the feasible side
    //! and rejects them when placed on the infeasible side.

    use num_rational::BigRational;
    use num_traits::{Signed as _, ToPrimitive as _};

    use milp_exact::decimal;

    // A file's infinity, compared exactly: a lower side at or below its negation is free, and an
    // upper side at or above it; a lower side at or above it, or an upper side at or below its
    // negation, is no limit anything can meet, and the caller refuses it.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(in crate::mps) struct Threshold {
        infinity: BigRational,
        zero_reaches: bool,
        limit_u128: Option<u128>,
    }

    impl Threshold {
        pub(in crate::mps) fn new(infinity: &decimal::Decimal) -> Threshold {
            let rational = infinity.rational();
            let zero_reaches = !rational.is_positive();
            let limit_u128 = if !rational.is_negative() && rational.is_integer() {
                rational.numer().to_u128()
            } else {
                None
            };

            Threshold {
                infinity: rational,
                zero_reaches,
                limit_u128,
            }
        }

        pub(in crate::mps) fn reaches(&self, value: &decimal::Decimal) -> bool {
            if value.is_zero() {
                return self.zero_reaches;
            }
            if let Some(limit) = self.limit_u128
                && let Some(mantissa) = value.mantissa_i128()
            {
                let mag = mantissa.unsigned_abs();
                let exponent = value.exponent();
                if exponent == 0 {
                    return mag >= limit;
                }
                if exponent < 0 {
                    return match 10_u128.checked_pow(exponent.unsigned_abs()) {
                        Some(pow) => mag / pow >= limit,
                        None => limit == 0,
                    };
                }
                if let Some(scaled) = 10_u128
                    .checked_pow(exponent.unsigned_abs())
                    .and_then(|pow| mag.checked_mul(pow))
                {
                    return scaled >= limit;
                }
            }

            value.rational().abs() >= self.infinity
        }

        // The lower side a value gives: Some(None) where it is no limit, None where it is refused.
        pub(in crate::mps) fn lower(
            &self,
            value: &decimal::Decimal,
        ) -> Option<Option<decimal::Decimal>> {
            match (self.reaches(value), value.is_negative()) {
                (false, _) => Some(Some(value.clone())),
                (true, true) => Some(None),
                (true, false) => None,
            }
        }

        // The upper side a value gives: Some(None) where it is no limit, None where it is refused.
        pub(in crate::mps) fn upper(
            &self,
            value: &decimal::Decimal,
        ) -> Option<Option<decimal::Decimal>> {
            match (self.reaches(value), value.is_negative()) {
                (false, _) => Some(Some(value.clone())),
                (true, false) => Some(None),
                (true, true) => None,
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_exact::decimal;

        use super::Threshold;

        #[test]
        fn fast_path_threshold_agrees_with_exact_rationals() {
            let cases = ["1e20", "0", "-1", "100.5", "1e40"];
            let values = [
                "0",
                "1",
                "-1",
                "99.5",
                "100.5",
                "-100.5",
                "99999999999999999999",
                "100000000000000000000",
                "-100000000000000000000",
                "100000000000000000000.5",
                "99999999999999999999.999999",
                "1e20",
                "-1e20",
                "1e39",
                "1e-50",
                "-1e50",
            ];
            for inf_str in cases {
                let inf: decimal::Decimal = inf_str.parse().unwrap();
                let threshold = Threshold::new(&inf);
                let exact_inf = inf.rational();
                for val_str in values {
                    let val: decimal::Decimal = val_str.parse().unwrap();
                    let expected = num_traits::Signed::abs(&val.rational()) >= exact_inf;
                    assert_eq!(
                        threshold.reaches(&val),
                        expected,
                        "inf={inf_str}, val={val_str}"
                    );
                    assert_eq!(
                        threshold.lower(&val),
                        if !expected {
                            Some(Some(val.clone()))
                        } else if val.is_negative() {
                            Some(None)
                        } else {
                            None
                        }
                    );
                    assert_eq!(
                        threshold.upper(&val),
                        if !expected {
                            Some(Some(val.clone()))
                        } else if !val.is_negative() {
                            Some(None)
                        } else {
                            None
                        }
                    );
                }
            }
        }
    }
}
