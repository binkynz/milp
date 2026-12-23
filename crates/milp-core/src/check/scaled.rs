//! Common-denominator exact verification for rational candidate vectors.
//!
//! The fractional coordinates share one denominator, so every row and objective reduces to an
//! integer dot product without per-term fraction arithmetic. When the coordinates' denominators
//! have too little in common, each row takes the least common denominator of its own terms.

mod dot;

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use num_traits::{One as _, Zero as _};

use milp_exact::{decimal, number, rational};

use crate::raw;

// A shared denominator may take this many times the bits of the widest coordinate's, plus the
// spare bits. Its cost grows with its width alone, while a row's own denominator costs a division
// per term.
const SHARED_DEN_GROWTH: u64 = 2;
const SHARED_DEN_SPARE_BITS: u64 = 128;
const DECIMAL_SHIFT_LIMIT: i32 = 36;
const ABORT_STRIDE: usize = 0x100;

fn check_abort(abort: Option<&AtomicBool>) -> Result<(), super::Violation> {
    if abort.is_some_and(|flag| flag.load(AtomicOrdering::Relaxed)) {
        return Err(super::Violation::Aborted);
    }

    Ok(())
}

fn pow10_bigint(exp: u32) -> num_bigint::BigInt {
    if let Some(pow) = 10_i128.checked_pow(exp) {
        return num_bigint::BigInt::from(pow);
    }

    num_bigint::BigInt::from(10_u32).pow(exp)
}

fn decimal_scaled_pow10(dec: &decimal::Decimal, extra_exp: i32) -> Option<dot::Coeff> {
    if dec.is_zero() {
        return Some(dot::Coeff::Small(0));
    }
    let total_exp = dec.exponent().checked_add(extra_exp)?;
    let exp_u32 = u32::try_from(total_exp).ok()?;
    if let Some(m) = dec.mantissa_i128() {
        if exp_u32 == 0 {
            return Some(dot::Coeff::Small(m));
        }
        if let Some(pow) = 10_i128.checked_pow(exp_u32)
            && let Some(prod) = m.checked_mul(pow)
        {
            return Some(dot::Coeff::Small(prod));
        }

        return Some(dot::Coeff::Big(
            num_bigint::BigInt::from(m) * pow10_bigint(exp_u32),
        ));
    }

    let mant = dec.mantissa();
    if exp_u32 == 0 {
        return Some(dot::Coeff::Big(mant));
    }

    Some(dot::Coeff::Big(mant * pow10_bigint(exp_u32)))
}

// The power of ten that makes every given decimal an integer.
fn decimal_shift<'a>(decimals: impl Iterator<Item = &'a decimal::Decimal>) -> i32 {
    let lowest = decimals
        .filter(|value| !value.is_zero())
        .map(decimal::Decimal::exponent)
        .min()
        .unwrap_or(0);

    lowest.min(0).saturating_neg()
}

// The distinct denominators of the fractional coordinates collected so far.
#[derive(Default)]
struct Denominators {
    small: BTreeSet<i128>,
    big: BTreeSet<num_bigint::BigInt>,
    widest_bits: u64,
}

impl Denominators {
    fn collect<'a>(
        point: impl Iterator<Item = &'a number::Rational>,
        abort: Option<&AtomicBool>,
    ) -> Result<Denominators, super::Violation> {
        let mut denoms = Denominators::default();
        for (idx, x) in point.enumerate() {
            if idx % ABORT_STRIDE == 0 {
                check_abort(abort)?;
            }
            if x.is_integer() {
                continue;
            }
            let bits = if let Some((_, d)) = x.as_ratio_i128() {
                denoms.small.insert(d);
                u64::from(i128::BITS - d.unsigned_abs().leading_zeros())
            } else {
                let d = x.to_big_rational().into_raw().1;
                let bits = d.bits();
                denoms.big.insert(d);
                bits
            };
            denoms.widest_bits = denoms.widest_bits.max(bits);
        }
        Ok(denoms)
    }

    // Their least common multiple, or `None` once it outgrows `limit_bits`. The widest come first,
    // because the narrower ones then mostly divide what is already there.
    fn lcm(
        &self,
        limit_bits: Option<u64>,
        abort: Option<&AtomicBool>,
    ) -> Result<Option<num_bigint::BigInt>, super::Violation> {
        let mut common = num_bigint::BigInt::one();
        for (idx, d) in self.big.iter().rev().enumerate() {
            if idx % ABORT_STRIDE == 0 {
                check_abort(abort)?;
            }
            if !fold_lcm(&mut common, d, limit_bits) {
                return Ok(None);
            }
        }
        for (idx, &d) in self.small.iter().rev().enumerate() {
            if idx % ABORT_STRIDE == 0 {
                check_abort(abort)?;
            }
            if !fold_lcm(&mut common, &num_bigint::BigInt::from(d), limit_bits) {
                return Ok(None);
            }
        }

        Ok(Some(common))
    }
}

// Whether `common` still fits `limit_bits` after taking in the factors of `d`.
fn fold_lcm(
    common: &mut num_bigint::BigInt,
    d: &num_bigint::BigInt,
    limit_bits: Option<u64>,
) -> bool {
    if common.is_one() {
        common.clone_from(d);
    } else if !(&*common % d).is_zero() {
        *common = rational::Rational::lcm(common, d);
    }

    limit_bits.is_none_or(|limit| common.bits() <= limit)
}

// Where a coordinate's numerator over the common denominator is held.
#[derive(Clone, Copy, Debug)]
enum Slot {
    Integer(i128),
    Fraction {
        negative: bool,
        start: usize,
        end: usize,
    },
}

// Coordinates over one common denominator, with the numerators' limbs back to back.
#[derive(Debug, Default)]
struct ScaledPoint {
    denominator: num_bigint::BigInt,
    denominator_limbs: Vec<u64>,
    slots: Vec<Slot>,
    limbs: Vec<u64>,
}

impl ScaledPoint {
    // Loads `point` over `denominator`, a multiple of every coordinate's own.
    fn load<'a>(
        &mut self,
        point: impl Iterator<Item = &'a number::Rational>,
        denominator: num_bigint::BigInt,
        abort: Option<&AtomicBool>,
    ) -> Result<(), super::Violation> {
        self.slots.clear();
        self.limbs.clear();
        for (idx, x) in point.enumerate() {
            if idx % ABORT_STRIDE == 0 {
                check_abort(abort)?;
            }
            if let Some(value) = x.as_i128() {
                self.slots.push(Slot::Integer(value));
                continue;
            }
            let (numer, denom) = x.to_big_rational().into_raw();
            let scaled = if denom == denominator {
                numer
            } else {
                (&denominator / denom) * numer
            };
            let start = self.limbs.len();
            self.limbs.extend(scaled.iter_u64_digits());
            self.slots.push(Slot::Fraction {
                negative: scaled.sign() == num_bigint::Sign::Minus,
                start,
                end: self.limbs.len(),
            });
        }
        self.denominator_limbs.clear();
        self.denominator_limbs.extend(denominator.iter_u64_digits());
        self.denominator = denominator;
        Ok(())
    }

    fn coordinate(&self, idx: usize) -> Option<dot::Coordinate<'_>> {
        Some(match *self.slots.get(idx)? {
            Slot::Integer(value) => dot::Coordinate::Integer(value),
            Slot::Fraction {
                negative,
                start,
                end,
            } => dot::Coordinate::Fraction {
                negative,
                limbs: self.limbs.get(start..end)?,
            },
        })
    }
}

// Evaluates rows and objectives over the point's shared denominator, or over each one's own when
// there is none.
struct Evaluator<'a> {
    point: &'a [number::Rational],
    shared: Option<ScaledPoint>,
    own: ScaledPoint,
    sum: dot::Dot,
    abort: Option<&'a AtomicBool>,
}

impl<'a> Evaluator<'a> {
    fn new(
        point: &'a [number::Rational],
        abort: Option<&'a AtomicBool>,
    ) -> Result<Evaluator<'a>, super::Violation> {
        let shared = match shared_denominator(point, abort)? {
            Some(denominator) => {
                let mut scaled = ScaledPoint::default();
                scaled.load(point.iter(), denominator, abort)?;
                Some(scaled)
            }
            None => None,
        };

        Ok(Evaluator {
            point,
            shared,
            own: ScaledPoint::default(),
            sum: dot::Dot::default(),
            abort,
        })
    }

    // Leaves `10^shift * terms` in `sum`, over the returned denominator. `None` means a
    // coefficient is no integer at this shift.
    fn accumulate(
        &mut self,
        terms: &[(usize, decimal::Decimal)],
        shift: i32,
    ) -> Result<Option<(&mut dot::Dot, &ScaledPoint)>, super::Violation> {
        check_abort(self.abort)?;
        let scaled = match &self.shared {
            Some(shared) => shared,
            None => {
                let mut coordinates = Vec::with_capacity(terms.len());
                for (column, _) in terms {
                    coordinates.push(
                        self.point
                            .get(*column)
                            .ok_or_else(|| self.unknown(*column))?,
                    );
                }
                let denominator = Denominators::collect(coordinates.iter().copied(), self.abort)?
                    .lcm(None, self.abort)?
                    .unwrap_or_else(num_bigint::BigInt::one);
                self.own
                    .load(coordinates.into_iter(), denominator, self.abort)?;
                &self.own
            }
        };

        self.sum.clear();
        for (idx, (column, coeff)) in terms.iter().enumerate() {
            if idx % ABORT_STRIDE == 0 {
                check_abort(self.abort)?;
            }
            let slot = if self.shared.is_some() { *column } else { idx };
            let coordinate = scaled
                .coordinate(slot)
                .ok_or_else(|| self.unknown(*column))?;
            if matches!(coordinate, dot::Coordinate::Integer(0)) {
                continue;
            }
            let Some(coeff) = decimal_scaled_pow10(coeff, shift) else {
                return Ok(None);
            };
            self.sum.add_term(&coeff, coordinate);
        }
        Ok(Some((&mut self.sum, scaled)))
    }

    fn unknown(&self, column: usize) -> super::Violation {
        super::Violation::UnknownColumn {
            column,
            num_columns: self.point.len(),
        }
    }

    // Whether the row provably holds; anything else is left to the reference check.
    fn row_holds(&mut self, row: &raw::RawRow) -> Result<bool, super::Violation> {
        let shift = decimal_shift(
            row.terms
                .iter()
                .map(|(_, coeff)| coeff)
                .chain(&row.lower)
                .chain(&row.upper),
        );
        if shift > DECIMAL_SHIFT_LIMIT {
            return Ok(false);
        }
        let Some((sum, scaled)) = self.accumulate(&row.terms, shift)? else {
            return Ok(false);
        };

        let mut offset = None;
        if let Some(lower) = &row.lower {
            let Some(bound) = decimal_scaled_pow10(lower, shift) else {
                return Ok(false);
            };
            sum.sub_integer(&bound);
            let side = sum.sign(&scaled.denominator_limbs);
            if side == Ordering::Less {
                return Ok(false);
            }
            if row.upper.as_ref() == Some(lower) {
                return Ok(side == Ordering::Equal);
            }
            offset = Some(bound);
        }
        if let Some(upper) = &row.upper {
            let Some(bound) = decimal_scaled_pow10(upper, shift) else {
                return Ok(false);
            };
            if let Some(offset) = offset {
                sum.add_integer(&offset);
            }
            sum.sub_integer(&bound);
            if sum.sign(&scaled.denominator_limbs) == Ordering::Greater {
                return Ok(false);
            }
        }
        Ok(true)
    }

    // The objective's exact value, or `None` when its decimals span too many places.
    fn objective(
        &mut self,
        objective: &raw::RawObjective,
    ) -> Result<Option<number::Rational>, super::Violation> {
        let shift = decimal_shift(
            objective
                .terms
                .iter()
                .map(|(_, coeff)| coeff)
                .chain([&objective.constant]),
        );
        let Some(places) = u32::try_from(shift)
            .ok()
            .filter(|_| shift <= DECIMAL_SHIFT_LIMIT)
        else {
            return Ok(None);
        };
        let Some((sum, scaled)) = self.accumulate(&objective.terms, shift)? else {
            return Ok(None);
        };
        let Some(constant) = decimal_scaled_pow10(&objective.constant, shift) else {
            return Ok(None);
        };

        sum.add_integer(&constant);
        number::Rational::from_bigint_parts(
            sum.numerator(&scaled.denominator),
            &scaled.denominator * pow10_bigint(places),
        )
        .map(Some)
        .map_err(|_| super::Violation::InvalidDenominator)
    }
}

fn shared_denominator(
    point: &[number::Rational],
    abort: Option<&AtomicBool>,
) -> Result<Option<num_bigint::BigInt>, super::Violation> {
    let denoms = Denominators::collect(point.iter(), abort)?;
    let limit_bits = denoms
        .widest_bits
        .saturating_mul(SHARED_DEN_GROWTH)
        .saturating_add(SHARED_DEN_SPARE_BITS);

    denoms.lcm(Some(limit_bits), abort)
}

/// Checks every row and evaluates every objective of `model` at `point`, whose length matches the
/// model's columns.
pub(super) fn check_rows(
    model: &raw::RawModel,
    point: &[number::Rational],
    abort: Option<&AtomicBool>,
) -> Result<Vec<number::Rational>, super::Violation> {
    check_abort(abort)?;
    let mut evaluator = Evaluator::new(point, abort)?;

    for (r_idx, row) in model.rows.iter().enumerate() {
        if !evaluator.row_holds(row)? {
            super::check_row_rational(r_idx, row, point)?;
        }
    }

    let mut objectives = Vec::with_capacity(model.objectives.len());
    for objective in &model.objectives {
        objectives.push(match evaluator.objective(objective)? {
            Some(value) => value,
            None => super::objective_rational(objective, point)?,
        });
    }
    Ok(objectives)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use proptest::prelude::*;

    use milp_exact::{decimal, number};

    use crate::check;
    use crate::check::scaled;
    use crate::raw;

    fn dec(s: &str) -> decimal::Decimal {
        s.parse().unwrap()
    }

    fn naive_objective(obj: &raw::RawObjective, point: &[number::Rational]) -> number::Rational {
        let mut total = number::Rational::from_decimal(&obj.constant);
        for (col, coeff) in &obj.terms {
            total += number::Rational::from_decimal(coeff) * point.get(*col).unwrap();
        }
        total
    }

    #[test]
    fn global_den_handles_shared_denoms_integer_only_rows_and_objectives() {
        let big_den = num_bigint::BigInt::from(1_u32) << 140_u32;
        let x_wide =
            number::Rational::from_bigint_parts(&big_den + 1_u32, big_den.clone()).unwrap();
        let x_same =
            number::Rational::from_bigint_parts((&big_den * 3_u32) + 5_u32, big_den).unwrap();
        let x_div = number::Rational::new(1, 2).unwrap();
        let x_int = number::Rational::from(i128::from(i64::MAX) + 17_i128);
        let point = vec![
            x_wide,
            x_same,
            x_div,
            number::Rational::zero(),
            number::Rational::one(),
            number::Rational::from(-1),
            x_int,
        ];

        assert!(scaled::shared_denominator(&point, None).unwrap().is_some());

        let cols: Vec<_> = (0..point.len())
            .map(|i| {
                raw::RawColumn::new(
                    format!("x{i}"),
                    raw::RawVarKind::Continuous,
                    raw::RawBounds::free(),
                )
            })
            .collect();
        let rows = vec![
            // Integer-only row (skips multiplying by global_den).
            raw::RawRow::at_least(
                "int_only",
                vec![
                    (3, dec("999")),
                    (4, dec("2")),
                    (5, dec("-3")),
                    (6, dec("1")),
                ],
                dec("9223372036854775823"),
            ),
            // Fractional row exercising matching, divisor, zero, and negative exponents.
            raw::RawRow::at_least(
                "frac",
                vec![
                    (0, dec("1e-20")),
                    (1, dec("0.25")),
                    (2, dec("2")),
                    (3, dec("7.5")),
                ],
                dec("1.75"),
            ),
        ];
        let objs = vec![
            raw::RawObjective::new(
                "obj_int",
                raw::RawSense::Minimize,
                vec![(4, dec("3")), (5, dec("5")), (6, dec("1"))],
                dec("0.5"),
            ),
            raw::RawObjective::new(
                "obj_frac",
                raw::RawSense::Maximize,
                vec![(0, dec("1e-18")), (1, dec("-0.125")), (2, dec("4"))],
                dec("0"),
            ),
        ];
        let model = raw::RawModel::new("shared_den", cols, rows, objs).unwrap();

        let got = check::check_raw(&model, &point, check::CheckMode::Relaxed).unwrap();
        let expected: Vec<_> = model
            .objectives
            .iter()
            .map(|obj| naive_objective(obj, &point))
            .collect();
        assert_eq!(got, expected);

        // Violating the integer-only row by 1 returns RowLower (activity = 9223372036854775829).
        let mut bad_rows = model.rows.clone();
        *bad_rows.get_mut(0).unwrap() = raw::RawRow::at_least(
            "int_only",
            vec![
                (3, dec("999")),
                (4, dec("2")),
                (5, dec("-3")),
                (6, dec("1")),
            ],
            dec("9223372036854775830"),
        );
        let bad_model =
            raw::RawModel::new("shared_den_bad", model.columns, bad_rows, model.objectives)
                .unwrap();
        assert!(matches!(
            check::check_raw(&bad_model, &point, check::CheckMode::Relaxed),
            Err(check::Violation::RowLower(m)) if m.row == 0
        ));
    }

    #[test]
    fn coprime_denominators_trigger_local_fallback() {
        // Eight coprime denominators of ~140 bits each multiply out past the shared limit.
        let wide = |base: u32, exp: u32| {
            let d = num_bigint::BigInt::from(base).pow(exp);
            number::Rational::from_bigint_parts(&d + 1_u32, d).unwrap()
        };
        let x0 = wide(2, 140);
        let x1 = wide(3, 90);
        let x2 = number::Rational::from(5);
        let mut point = vec![x0, x1, x2];
        assert!(scaled::shared_denominator(&point, None).unwrap().is_some());
        for (base, exp) in [(5, 61), (7, 50), (11, 41), (13, 38), (17, 35), (19, 33)] {
            point.push(wide(base, exp));
        }
        assert!(scaled::shared_denominator(&point, None).unwrap().is_none());

        let cols: Vec<_> = (0..point.len())
            .map(|i| {
                raw::RawColumn::new(
                    format!("c{i}"),
                    raw::RawVarKind::Continuous,
                    raw::RawBounds::free(),
                )
            })
            .collect();
        let rows = vec![
            raw::RawRow::at_most("int_row", vec![(2, dec("2"))], dec("10")),
            raw::RawRow::at_least("only_x0", vec![(0, dec("0.5"))], dec("0.5")),
            raw::RawRow::at_least("both", vec![(0, dec("1")), (1, dec("1"))], dec("2")),
        ];
        let objs = vec![
            raw::RawObjective::new(
                "obj_single",
                raw::RawSense::Minimize,
                vec![(0, dec("1.25"))],
                dec("3"),
            ),
            raw::RawObjective::new(
                "obj_both",
                raw::RawSense::Minimize,
                vec![(0, dec("0.5")), (1, dec("-0.25")), (2, dec("2"))],
                dec("-1.5"),
            ),
        ];
        let model = raw::RawModel::new("coprime_wide", cols, rows, objs).unwrap();

        let got = scaled::check_rows(&model, &point, None).unwrap();
        let expected: Vec<_> = model
            .objectives
            .iter()
            .map(|obj| naive_objective(obj, &point))
            .collect();
        assert_eq!(got, expected);

        // Many small coprime primes also trigger local fallback.
        let small_primes: Vec<i128> = vec![
            2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83,
            89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149,
        ];
        let prime_point: Vec<_> = small_primes
            .iter()
            .map(|&p| number::Rational::new(1, p).unwrap())
            .collect();
        assert!(
            scaled::shared_denominator(&prime_point, None)
                .unwrap()
                .is_none()
        );

        let mut tight_rows = model.rows.clone();
        *tight_rows.get_mut(2).unwrap() =
            raw::RawRow::at_most("tight", vec![(0, dec("1")), (1, dec("1"))], dec("2"));
        let tight_model =
            raw::RawModel::new("coprime_tight", model.columns, tight_rows, model.objectives)
                .unwrap();
        assert!(matches!(
            scaled::check_rows(&tight_model, &point, None),
            Err(check::Violation::RowUpper(m)) if m.row == 2
        ));
    }

    #[test]
    fn handles_wide_decimal_mantissas_i128_overflow_and_negative_exponents() {
        let wide_den = num_bigint::BigInt::from(1_u32) << 132_u32;
        let x0 = number::Rational::from_bigint_parts(&wide_den + 1_u32, wide_den).unwrap();
        let point = vec![
            x0.clone(),
            number::Rational::from(2),
            x0,
            number::Rational::from(3),
        ];

        // 45-digit mantissa (> i128), negative exponent, i128 > i64 mantissa, and overflow after shift.
        let wide_zero_exp = dec("123456789012345678901234567890123456789012345");
        let wide_neg_exp = dec("-987654321098765432109876543210987654321098765e-20");
        let mid_i128 = dec("1234567890123456789012345");
        let overflow_after_shift = dec("1e30");
        assert!(wide_zero_exp.mantissa_i128().is_none());
        assert!(wide_neg_exp.mantissa_i128().is_none());
        assert!(mid_i128.mantissa_i128().is_some());
        assert!(matches!(
            scaled::decimal_scaled_pow10(&overflow_after_shift, 20),
            Some(scaled::dot::Coeff::Big(_))
        ));
        assert!(matches!(
            scaled::decimal_scaled_pow10(&wide_zero_exp, 0),
            Some(scaled::dot::Coeff::Big(_))
        ));
        assert!(matches!(
            scaled::decimal_scaled_pow10(&mid_i128, 0),
            Some(scaled::dot::Coeff::Small(_))
        ));
        assert!(scaled::decimal_scaled_pow10(&dec("1e-5"), 2).is_none());

        let cols: Vec<_> = (0..4)
            .map(|i| {
                raw::RawColumn::new(
                    format!("x{i}"),
                    raw::RawVarKind::Continuous,
                    raw::RawBounds::free(),
                )
            })
            .collect();
        let rows = vec![raw::RawRow::at_least(
            "wide_row",
            vec![
                (0, wide_zero_exp.clone()),
                (1, wide_neg_exp.clone()),
                (2, mid_i128.clone()),
                (3, overflow_after_shift.clone()),
            ],
            dec("0"),
        )];
        let objs = vec![raw::RawObjective::new(
            "wide_obj",
            raw::RawSense::Minimize,
            vec![
                (0, wide_zero_exp),
                (1, wide_neg_exp),
                (2, mid_i128),
                (3, overflow_after_shift),
            ],
            dec("1e-10"),
        )];
        let model = raw::RawModel::new("wide_dec", cols, rows, objs).unwrap();

        let got = check::check_raw(&model, &point, check::CheckMode::Relaxed).unwrap();
        assert_eq!(
            got,
            vec![naive_objective(model.objectives.first().unwrap(), &point)]
        );
    }

    fn reference(
        model: &raw::RawModel,
        point: &[number::Rational],
    ) -> Result<Vec<number::Rational>, check::Violation> {
        for (idx, row) in model.rows.iter().enumerate() {
            check::check_row_rational(idx, row, point)?;
        }
        model
            .objectives
            .iter()
            .map(|objective| check::objective_rational(objective, point))
            .collect()
    }

    fn coordinate() -> impl Strategy<Value = number::Rational> {
        let bases = prop::sample::select(vec![2_u32, 3, 7, 10, 13, 29]);
        prop_oneof![
            2 => (-9_i128..10).prop_map(number::Rational::from),
            1 => any::<i128>().prop_map(number::Rational::from),
            2 => (-50_i128..50, 1_i128..40).prop_map(|(n, d)| number::Rational::new(n, d).unwrap()),
            3 => (any::<i128>(), bases, 1_u32..120).prop_map(|(n, base, exp)| {
                let d = num_bigint::BigInt::from(base).pow(exp);
                number::Rational::from_bigint_parts(num_bigint::BigInt::from(n), d).unwrap()
            }),
        ]
    }

    fn coefficient() -> impl Strategy<Value = decimal::Decimal> {
        prop_oneof![
            4 => (-30_i64..30, -4_i32..3).prop_map(|(m, e)| dec(&format!("{m}e{e}"))),
            1 => (any::<i128>(), -45_i32..20).prop_map(|(m, e)| dec(&format!("{m}e{e}"))),
        ]
    }

    // The largest integer multiple of `10^-places` not above `value`.
    fn round_down(value: &number::Rational, places: u32) -> decimal::Decimal {
        let scale = number::Rational::from(10_i128.pow(places));
        dec(&format!("{}e-{places}", (value * &scale).floor_bigint()))
    }

    proptest! {
        #[test]
        fn agrees_with_term_by_term_rational_evaluation(
            point in prop::collection::vec(coordinate(), 1..9),
            rows in prop::collection::vec(
                (
                    prop::collection::vec((0_usize..9, coefficient()), 0..7),
                    0_u32..4,
                    0_u8..4,
                    -1_i64..2,
                ),
                1..5,
            ),
        ) {
            let columns = (0..point.len())
                .map(|i| raw::RawColumn::new(
                    format!("x{i}"),
                    raw::RawVarKind::Continuous,
                    raw::RawBounds::free(),
                ))
                .collect();
            let mut raw_rows = Vec::new();
            let mut objectives = Vec::new();
            for (idx, (terms, places, kind, nudge)) in rows.iter().enumerate() {
                let mut seen = std::collections::BTreeMap::new();
                for (column, coeff) in terms {
                    seen.insert(column % point.len(), coeff.clone());
                }
                let terms: Vec<_> = seen.into_iter().collect();
                let objective = raw::RawObjective::new(
                    format!("obj{idx}"),
                    raw::RawSense::Minimize,
                    terms.clone(),
                    dec(&format!("{nudge}e-{places}")),
                );
                // Bounds sit on, just below, or just above the activity.
                let activity = naive_objective(&objective, &point);
                let near = round_down(&activity, *places);
                let far = near.add(&dec("3")).unwrap();
                raw_rows.push(match kind {
                    0 => raw::RawRow::at_least("ge", terms, near),
                    1 => raw::RawRow::at_most("le", terms, near),
                    2 => raw::RawRow::equal("eq", terms, near),
                    _ => raw::RawRow::new("range", terms, Some(near), Some(far)).unwrap(),
                });
                objectives.push(objective);
            }
            let model = raw::RawModel::new("differential", columns, raw_rows, objectives).unwrap();

            let expected = reference(&model, &point);
            prop_assert_eq!(scaled::check_rows(&model, &point, None), expected.clone());

            // The rows' own denominators reach the same verdict and values.
            let mut own = scaled::Evaluator::new(&point, None).unwrap();
            own.shared = None;
            for (idx, row) in model.rows.iter().enumerate() {
                let holds = check::check_row_rational(idx, row, &point).is_ok();
                let proven = own.row_holds(row).unwrap();
                let decimals = row.terms.iter().map(|(_, coeff)| coeff);
                let shift =
                    scaled::decimal_shift(decimals.chain(&row.lower).chain(&row.upper));
                prop_assert_eq!(proven, holds && shift <= scaled::DECIMAL_SHIFT_LIMIT);
            }
            for objective in &model.objectives {
                if let Some(value) = own.objective(objective).unwrap() {
                    prop_assert_eq!(value, check::objective_rational(objective, &point).unwrap());
                }
            }
        }
    }

    #[test]
    fn respects_abort_flag() {
        let model = raw::RawModel::new(
            "abort_test",
            vec![raw::RawColumn::new(
                "x",
                raw::RawVarKind::Continuous,
                raw::RawBounds::free(),
            )],
            vec![],
            vec![],
        )
        .unwrap();
        let abort = AtomicBool::new(true);
        assert_eq!(
            scaled::check_rows(&model, &[number::Rational::one()], Some(&abort)),
            Err(check::Violation::Aborted)
        );
    }
}
