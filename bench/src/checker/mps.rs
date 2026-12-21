//! Independent exact MPS and MILP solution, duality, ray, and unreachability checking.
//!
//! Evaluates row activities and objectives using a fast checked `i128` path whenever operands are
//! integral and fit without overflow, falling back seamlessly to arbitrary-precision
//! [`num_bigint::BigInt`] / [`num_rational::BigRational`] arithmetic so no rounding error can ever
//! accept an infeasible solution or reject a valid one.

use std::collections::BTreeSet;

use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use milp_core::raw;
use milp_exact::{decimal, rational};
use milp_format::mps;

use crate::checker;

/// Exact row lower and upper sides derived directly from a parsed [`mps::Mps`] file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowSides {
    lower: Option<num_rational::BigRational>,
    upper: Option<num_rational::BigRational>,
}

impl RowSides {
    /// Computes exact `(lower, upper)` sides for every row of `file`, honoring `file.infinity()`.
    pub fn of(file: &mps::Mps) -> Result<Vec<RowSides>, mps::Error> {
        Ok(file
            .sides()?
            .into_iter()
            .map(|(lower, upper)| RowSides {
                lower: lower.map(|d| d.rational()),
                upper: upper.map(|d| d.rational()),
            })
            .collect())
    }

    /// Lower side of the row, or `None` if unbounded below.
    pub fn lower(&self) -> Option<&num_rational::BigRational> {
        self.lower.as_ref()
    }

    /// Upper side of the row, or `None` if unbounded above.
    pub fn upper(&self) -> Option<&num_rational::BigRational> {
        self.upper.as_ref()
    }

    /// Verifies that `activity` lies within `[lower, upper]`.
    pub fn holds(&self, activity: &num_rational::BigRational) -> Result<(), String> {
        if let Some(lower) = &self.lower
            && activity < lower
        {
            return Err(format!("below lower side {lower}"));
        }
        if let Some(upper) = &self.upper
            && activity > upper
        {
            return Err(format!("above upper side {upper}"));
        }

        Ok(())
    }

    fn holds_scaled(
        &self,
        sum: &num_bigint::BigInt,
        den: &num_bigint::BigInt,
    ) -> Result<(), String> {
        if let Some(lower) = &self.lower
            && sum * lower.denom() < lower.numer() * den
        {
            return Err(format!("below lower side {lower}"));
        }
        if let Some(upper) = &self.upper
            && sum * upper.denom() > upper.numer() * den
        {
            return Err(format!("above upper side {upper}"));
        }

        Ok(())
    }
}

/// Independent exact checker operating directly on a parsed [`mps::Mps`] file.
#[derive(Clone, Copy, Debug)]
pub struct MpsChecker<'m> {
    file: &'m mps::Mps,
}

impl<'m> MpsChecker<'m> {
    /// Creates an exact checker for `file`.
    pub fn new(file: &'m mps::Mps) -> MpsChecker<'m> {
        MpsChecker { file }
    }

    /// Verifies that `values` satisfies every bound, integrality constraint, and row of the MPS
    /// file, and that its exact objective equals `claimed` in the file's own sense.
    pub fn check_point(
        &self,
        values: &[num_rational::BigRational],
        claimed: &num_rational::BigRational,
    ) -> Result<(), checker::Rejection> {
        let value = self.check_feasible(values)?;
        if value != *claimed {
            return Err(checker::Rejection::Value {
                claimed: claimed.to_string(),
                recomputed: value.to_string(),
            });
        }

        Ok(())
    }

    /// Verifies exact feasibility and integrality of `values` and returns its exact objective value
    /// in the file's own sense (including the negated objective RHS constant).
    pub fn check_feasible(
        &self,
        values: &[num_rational::BigRational],
    ) -> Result<num_rational::BigRational, checker::Rejection> {
        self.check_feasible_with_integrality(values, checker::Integrality::Kept)
    }

    /// Verifies exact feasibility of `values` (optionally relaxing integrality for pure-LP mode)
    /// and returns its exact objective value in the file's own sense.
    pub fn check_feasible_with_integrality(
        &self,
        values: &[num_rational::BigRational],
        integrality: checker::Integrality,
    ) -> Result<num_rational::BigRational, checker::Rejection> {
        self.reject_unsupported_sections("mps")?;
        let columns = self.file.columns();
        if values.len() != columns.len() {
            return Err(checker::Rejection::Count {
                columns: columns.len(),
                values: values.len(),
            });
        }

        let limits = ColumnLimits::of(self.file).map_err(mps_error_to_rejection)?;
        for ((column, value), limit) in columns.iter().zip(values).zip(&limits) {
            limit
                .holds(value, integrality)
                .map_err(|reason| checker::Rejection::Column {
                    column: column.name.clone(),
                    value: value.to_string(),
                    reason,
                })?;
        }

        let sides = RowSides::of(self.file).map_err(mps_error_to_rejection)?;
        if let Some((sums, row_shifts, common_den)) = self.activities_scaled_bigint(values) {
            for (((row, sum), &shift), side) in self
                .file
                .rows()
                .iter()
                .zip(&sums)
                .zip(&row_shifts)
                .zip(&sides)
            {
                let row_den = scaled_denom(&common_den, shift);
                side.holds_scaled(sum, row_den.as_ref()).map_err(|reason| {
                    let activity =
                        num_rational::BigRational::new(sum.clone(), row_den.into_owned());
                    checker::Rejection::Row {
                        row: row.name.clone(),
                        activity: activity.to_string(),
                        reason,
                    }
                })?;
            }

            let obj_act = self.file.objective().and_then(|idx| {
                let sum = sums.get(idx)?;
                let shift = *row_shifts.get(idx)?;
                let row_den = scaled_denom(&common_den, shift);

                Some(num_rational::BigRational::new(
                    sum.clone(),
                    row_den.into_owned(),
                ))
            });

            return Ok(self.objective_from_single_activity(obj_act.as_ref()));
        }

        let activities = self.activities(values);
        for ((row, activity), side) in self.file.rows().iter().zip(&activities).zip(&sides) {
            side.holds(activity)
                .map_err(|reason| checker::Rejection::Row {
                    row: row.name.clone(),
                    activity: activity.to_string(),
                    reason,
                })?;
        }

        Ok(self.objective_from_activities(&activities))
    }

    /// Verifies weak duality between an exact feasible `objective` and a proven dual `bound`
    /// in the file's optimization sense.
    pub fn check_duality(
        &self,
        objective: &num_rational::BigRational,
        bound: &num_rational::BigRational,
    ) -> Result<(), checker::Rejection> {
        let ok = match self.file.sense() {
            mps::Sense::Minimise => bound <= objective,
            mps::Sense::Maximise => bound >= objective,
        };
        if !ok {
            return Err(checker::Rejection::Duality {
                bound: bound.to_string(),
                objective: objective.to_string(),
                sense: match self.file.sense() {
                    mps::Sense::Minimise => "min",
                    mps::Sense::Maximise => "max",
                },
            });
        }

        Ok(())
    }

    /// Verifies an exact improving recession ray `(column_slot, direction)` in file coordinates.
    pub fn check_ray(
        &self,
        entries: &[(usize, num_rational::BigRational)],
        integrality: checker::Integrality,
    ) -> Result<(), checker::Rejection> {
        self.reject_unsupported_sections("ray")?;
        let refused = |reason: String| checker::Rejection::Certificate {
            certificate: "ray".to_owned(),
            reason,
        };
        let columns = self.file.columns();
        let mut direction = vec![num_rational::BigRational::zero(); columns.len()];
        for (slot, delta) in entries {
            *direction
                .get_mut(*slot)
                .ok_or_else(|| refused(format!("no column {slot}")))? = delta.clone();
        }
        if direction.iter().all(num_rational::BigRational::is_zero) {
            return Err(refused("ray moves no column".to_owned()));
        }

        let limits = ColumnLimits::of(self.file).map_err(mps_error_to_rejection)?;
        for ((column, delta), limit) in columns.iter().zip(&direction).zip(&limits) {
            let finite = if delta.is_positive() {
                limit.upper.is_some()
            } else {
                delta.is_negative() && limit.lower.is_some()
            };
            let fractional = integrality == checker::Integrality::Kept
                && limit.kind == raw::RawVarKind::Integer
                && !delta.is_integer();
            if finite || fractional {
                return Err(refused(format!(
                    "column {} moves by {delta} against its bounds",
                    column.name
                )));
            }
        }

        let activities = self.activities(&direction);
        let sides = RowSides::of(self.file).map_err(mps_error_to_rejection)?;
        for ((row, moved), side) in self.file.rows().iter().zip(&activities).zip(&sides) {
            let below = side.lower().is_some() && moved.is_negative();
            let above = side.upper().is_some() && moved.is_positive();
            if below || above {
                return Err(refused(format!("row {} moves by {moved}", row.name)));
            }
        }

        let obj_delta = self
            .file
            .objective()
            .and_then(|row| activities.get(row))
            .cloned()
            .unwrap_or_else(num_rational::BigRational::zero);
        let improves = match self.file.sense() {
            mps::Sense::Minimise => obj_delta.is_negative(),
            mps::Sense::Maximise => obj_delta.is_positive(),
        };
        if !improves {
            return Err(refused(format!(
                "objective moves by {obj_delta} (does not improve)"
            )));
        }

        Ok(())
    }

    fn reject_unsupported_sections(&self, certificate: &str) -> Result<(), checker::Rejection> {
        if !self.file.indicators().is_empty() {
            return Err(checker::Rejection::Certificate {
                certificate: certificate.to_owned(),
                reason: "MPS INDICATORS section is not supported by MpsChecker".to_owned(),
            });
        }
        if !self.file.sos().is_empty() {
            return Err(checker::Rejection::Certificate {
                certificate: certificate.to_owned(),
                reason: "MPS SOS section is not supported by MpsChecker".to_owned(),
            });
        }

        Ok(())
    }

    fn activities(&self, values: &[num_rational::BigRational]) -> Vec<num_rational::BigRational> {
        // Fast i128 path when all column values and matrix entries are exact i64 integers.
        let int_values: Option<Vec<i64>> = values
            .iter()
            .map(|v| v.is_integer().then(|| v.numer().to_i64()).flatten())
            .collect();

        if let Some(xs) = int_values
            && let Some(fast) = self.activities_i128(&xs)
        {
            return fast;
        }

        if let Some((sums, row_shifts, common_den)) = self.activities_scaled_bigint(values) {
            return sums
                .into_iter()
                .zip(row_shifts)
                .map(|(sum, shift)| {
                    let row_den = scaled_denom(&common_den, shift);

                    num_rational::BigRational::new(sum, row_den.into_owned())
                })
                .collect();
        }

        let mut sums: Vec<num_rational::BigRational> =
            vec![num_rational::BigRational::zero(); self.file.rows().len()];
        for (column, value) in self.file.columns().iter().zip(values) {
            if value.is_zero() {
                continue;
            }
            for entry in &column.entries {
                if let Some(slot) = sums.get_mut(entry.row) {
                    *slot += entry.value.rational() * value;
                }
            }
        }

        sums
    }

    fn activities_i128(&self, xs: &[i64]) -> Option<Vec<num_rational::BigRational>> {
        let mut sums = vec![0_i128; self.file.rows().len()];
        for (column, &x) in self.file.columns().iter().zip(xs) {
            if x == 0 {
                continue;
            }
            for entry in &column.entries {
                let coeff = entry.value.to_i64()?;
                let prod = i128::from(coeff).checked_mul(i128::from(x))?;
                let slot = sums.get_mut(entry.row)?;
                *slot = slot.checked_add(prod)?;
            }
        }

        Some(
            sums.into_iter()
                .map(|v| num_rational::BigRational::from_integer(num_bigint::BigInt::from(v)))
                .collect(),
        )
    }

    fn activities_scaled_bigint(
        &self,
        values: &[num_rational::BigRational],
    ) -> Option<(Vec<num_bigint::BigInt>, Vec<u32>, num_bigint::BigInt)> {
        let denoms: BTreeSet<&num_bigint::BigInt> = values
            .iter()
            .filter(|v| !v.is_zero() && !v.is_integer())
            .map(num_rational::BigRational::denom)
            .collect();
        let mut common_den = num_bigint::BigInt::one();
        for d in denoms {
            if common_den.is_one() {
                common_den = d.clone();
                continue;
            }
            if d == &common_den || (&common_den % d).is_zero() {
                continue;
            }
            common_den = rational::Rational::lcm(&common_den, d);
        }

        let scaled_values: Vec<num_bigint::BigInt> = values
            .iter()
            .map(|v| {
                if v.is_zero() {
                    num_bigint::BigInt::zero()
                } else if v.is_integer() {
                    if common_den.is_one() {
                        v.numer().clone()
                    } else {
                        v.numer() * &common_den
                    }
                } else if v.denom() == &common_den {
                    v.numer().clone()
                } else {
                    (&common_den / v.denom()) * v.numer()
                }
            })
            .collect();

        let n_rows = self.file.rows().len();
        let mut min_exps = vec![0_i32; n_rows];
        for (column, sx) in self.file.columns().iter().zip(&scaled_values) {
            if sx.is_zero() {
                continue;
            }
            for entry in &column.entries {
                if entry.value.is_zero() {
                    continue;
                }
                if let Some(slot) = min_exps.get_mut(entry.row) {
                    *slot = (*slot).min(entry.value.exponent());
                }
            }
        }

        let mut row_shifts = Vec::with_capacity(n_rows);
        for exp in min_exps {
            let shift = u32::try_from((-exp).max(0)).ok()?;
            if shift > 64 {
                return None;
            }
            row_shifts.push(shift);
        }

        let mut sums = vec![num_bigint::BigInt::zero(); n_rows];
        for (column, sx) in self.file.columns().iter().zip(&scaled_values) {
            if sx.is_zero() {
                continue;
            }
            for entry in &column.entries {
                if entry.value.is_zero() {
                    continue;
                }
                let shift = *row_shifts.get(entry.row)?;
                let scaled_c = decimal_scaled_pow10(&entry.value, shift)?;
                let slot = sums.get_mut(entry.row)?;
                match scaled_c {
                    ScaledCoeff::Small(0) => {}
                    ScaledCoeff::Small(1) => *slot += sx,
                    ScaledCoeff::Small(-1) => *slot -= sx,
                    ScaledCoeff::Small(c) => {
                        if let Ok(c_i64) = i64::try_from(c) {
                            *slot += sx * c_i64;
                        } else {
                            *slot += sx * num_bigint::BigInt::from(c);
                        }
                    }
                    ScaledCoeff::Big(c) => *slot += sx * c,
                }
            }
        }

        Some((sums, row_shifts, common_den))
    }

    fn objective_from_activities(
        &self,
        activities: &[num_rational::BigRational],
    ) -> num_rational::BigRational {
        let Some(objective) = self.file.objective() else {
            return num_rational::BigRational::zero();
        };

        self.objective_from_single_activity(activities.get(objective))
    }

    fn objective_from_single_activity(
        &self,
        activity: Option<&num_rational::BigRational>,
    ) -> num_rational::BigRational {
        let Some(objective) = self.file.objective() else {
            return num_rational::BigRational::zero();
        };
        let constant = self
            .file
            .rhs()
            .iter()
            .rev()
            .find(|entry| entry.row == objective)
            .map_or_else(num_rational::BigRational::zero, |entry| {
                entry.value.rational()
            });

        activity.map_or_else(num_rational::BigRational::zero, |act| act - constant)
    }
}

enum ScaledCoeff {
    Small(i128),
    Big(num_bigint::BigInt),
}

fn pow10_bigint(exp: u32) -> num_bigint::BigInt {
    if let Some(pow) = 10_i128.checked_pow(exp) {
        return num_bigint::BigInt::from(pow);
    }

    num_bigint::BigInt::from(10_u32).pow(exp)
}

fn decimal_scaled_pow10(dec: &decimal::Decimal, shift: u32) -> Option<ScaledCoeff> {
    if dec.is_zero() {
        return Some(ScaledCoeff::Small(0));
    }
    let shift_i32 = i32::try_from(shift).ok()?;
    let total_exp = dec.exponent().checked_add(shift_i32)?;
    let exp_u32 = u32::try_from(total_exp).ok()?;
    if let Some(m) = dec.mantissa_i128() {
        if exp_u32 == 0 {
            return Some(ScaledCoeff::Small(m));
        }
        if let Some(pow) = 10_i128.checked_pow(exp_u32)
            && let Some(prod) = m.checked_mul(pow)
        {
            return Some(ScaledCoeff::Small(prod));
        }

        return Some(ScaledCoeff::Big(
            num_bigint::BigInt::from(m) * pow10_bigint(exp_u32),
        ));
    }

    let mant = dec.mantissa();
    if exp_u32 == 0 {
        return Some(ScaledCoeff::Big(mant));
    }

    Some(ScaledCoeff::Big(mant * pow10_bigint(exp_u32)))
}

fn scaled_denom(
    common_den: &num_bigint::BigInt,
    shift: u32,
) -> std::borrow::Cow<'_, num_bigint::BigInt> {
    if shift == 0 {
        return std::borrow::Cow::Borrowed(common_den);
    }
    if shift <= 19
        && let Some(pow) = 10_u64.checked_pow(shift)
    {
        return std::borrow::Cow::Owned(common_den * pow);
    }

    std::borrow::Cow::Owned(common_den * num_bigint::BigInt::from(10_u32).pow(shift))
}

fn mps_error_to_rejection(err: mps::Error) -> checker::Rejection {
    checker::Rejection::Certificate {
        certificate: "mps".to_owned(),
        reason: err.to_string(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ColumnLimits {
    lower: Option<num_rational::BigRational>,
    upper: Option<num_rational::BigRational>,
    kind: raw::RawVarKind,
}

impl ColumnLimits {
    fn of(file: &mps::Mps) -> Result<Vec<ColumnLimits>, mps::Error> {
        let boxes = file.boxes()?;
        let kinds = file.kinds();

        Ok(boxes
            .into_iter()
            .zip(kinds)
            .map(|((lower, upper), kind)| ColumnLimits {
                lower: lower.map(|d| d.rational()),
                upper: upper.map(|d| d.rational()),
                kind,
            })
            .collect())
    }

    fn holds(
        &self,
        value: &num_rational::BigRational,
        integrality: checker::Integrality,
    ) -> Result<(), String> {
        if let Some(lower) = &self.lower
            && value < lower
        {
            return Err(format!("below lower bound {lower}"));
        }
        if let Some(upper) = &self.upper
            && value > upper
        {
            return Err(format!("above upper bound {upper}"));
        }
        if integrality == checker::Integrality::Kept
            && self.kind == raw::RawVarKind::Integer
            && !value.is_integer()
        {
            return Err("not whole on an integer column".to_owned());
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use milp_exact::decimal;
    use milp_format::mps;

    use crate::checker::{self, mps as mps_checker};

    fn rat(n: i128, d: i128) -> num_rational::BigRational {
        num_rational::BigRational::new(num_bigint::BigInt::from(n), num_bigint::BigInt::from(d))
    }

    fn dec(s: &str) -> decimal::Decimal {
        s.parse().unwrap()
    }

    #[test]
    fn handles_heterogeneous_coprime_denoms_and_integer_only_rows() {
        let text = "\
NAME          COPRIME
ROWS
 N  OBJ
 G  RINT
 G  RFRAC
COLUMNS
    X0        OBJ       1           RFRAC     1
    X1        OBJ       2           RFRAC     1
    X2        OBJ       0.5         RFRAC     1
    X3        OBJ       -1          RFRAC     1
    X4        OBJ       1           RFRAC     1
    XI        OBJ       3           RINT      2
    XONE      OBJ       1           RINT      1
    XNEG      OBJ       -1          RINT      -1
RHS
    RHS1      OBJ       0.25        RINT      10
    RHS1      RFRAC     0.5
BOUNDS
 FR BND1      X0
 FR BND1      X1
 FR BND1      X2
 FR BND1      X3
 FR BND1      X4
 FR BND1      XI
 FR BND1      XONE
 FR BND1      XNEG
ENDATA
";
        let file = mps::Mps::parse(text).unwrap();
        let chk = mps_checker::MpsChecker::new(&file);
        // Distinct coprime denominators (3, 5, 7, 11) plus a duplicate 11 and integers.
        let values = vec![
            rat(1, 3),
            rat(1, 5),
            rat(1, 7),
            rat(1, 11),
            rat(2, 11),
            rat(5, 1),
            rat(1, 1),
            rat(-1, 1),
        ];
        // RINT = 2*5 + 1 - (-1) = 12 >= 10
        // RFRAC = 1/3 + 1/5 + 1/7 + 1/11 + 2/11 = 1097/1155 >= 1/2
        // OBJ = 1/3 + 2/5 + 1/14 - 1/11 + 2/11 + 15 + 1 + 1 - 1/4
        let expected_obj =
            rat(1, 3) + rat(2, 5) + rat(1, 14) + rat(-1, 11) + rat(2, 11) + rat(17, 1) - rat(1, 4);

        chk.check_point(&values, &expected_obj).unwrap();

        let mut bad = values;
        *bad.get_mut(5).unwrap() = rat(3, 1); // RINT = 8 < 10
        assert!(matches!(
            chk.check_feasible(&bad),
            Err(checker::Rejection::Row { row, .. }) if row == "RINT"
        ));
    }

    #[test]
    fn handles_wide_decimal_mantissas_i128_overflow_and_negative_exponents() {
        let wide_zero_exp = "123456789012345678901234567890123456789012345";
        let wide_neg_exp = "-987654321098765432109876543210987654321098765e-20";
        let mid_i128 = "1234567890123456789012345";
        let overflow_after_shift = "1e30";

        assert!(matches!(
            mps_checker::decimal_scaled_pow10(&dec(wide_zero_exp), 0),
            Some(mps_checker::ScaledCoeff::Big(_))
        ));
        assert!(matches!(
            mps_checker::decimal_scaled_pow10(&dec(wide_neg_exp), 20),
            Some(mps_checker::ScaledCoeff::Big(_))
        ));
        assert!(matches!(
            mps_checker::decimal_scaled_pow10(&dec(mid_i128), 0),
            Some(mps_checker::ScaledCoeff::Small(_))
        ));
        assert!(matches!(
            mps_checker::decimal_scaled_pow10(&dec(overflow_after_shift), 20),
            Some(mps_checker::ScaledCoeff::Big(_))
        ));

        let text = format!(
            "\
NAME          WIDEDEC
ROWS
 N  OBJ
 G  R1
COLUMNS
    X0        OBJ       {wide_zero_exp}   R1        {wide_zero_exp}
    X1        OBJ       {wide_neg_exp}    R1        {wide_neg_exp}
    X2        OBJ       {mid_i128}        R1        {mid_i128}
    X3        OBJ       {overflow_after_shift}  R1  {overflow_after_shift}
RHS
    RHS1      R1        0
BOUNDS
 FR BND1      X0
 FR BND1      X1
 FR BND1      X2
 FR BND1      X3
ENDATA
"
        );
        let file = mps::Mps::parse(&text).unwrap();
        let chk = mps_checker::MpsChecker::new(&file);
        let values = vec![rat(1, 3), rat(2, 1), rat(1, 5), rat(1, 7)];

        let expected = dec(wide_zero_exp).rational() * values.first().unwrap()
            + dec(wide_neg_exp).rational() * values.get(1).unwrap()
            + dec(mid_i128).rational() * values.get(2).unwrap()
            + dec(overflow_after_shift).rational() * values.get(3).unwrap();
        chk.check_point(&values, &expected).unwrap();

        // Shift > 64 falls back cleanly from activities_scaled_bigint to exact rational path.
        let deep_text = "\
NAME          DEEPEXP
ROWS
 N  OBJ
 G  R1
COLUMNS
    X0        OBJ       1e-70       R1        1e-70
BOUNDS
 FR BND1      X0
ENDATA
";
        let deep_file = mps::Mps::parse(deep_text).unwrap();
        let deep_chk = mps_checker::MpsChecker::new(&deep_file);
        let deep_val = vec![rat(1, 3)];
        assert_eq!(
            deep_chk.check_feasible(&deep_val).unwrap(),
            dec("1e-70").rational() * rat(1, 3)
        );
    }
}
