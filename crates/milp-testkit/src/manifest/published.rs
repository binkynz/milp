//! Free-side published LP lowering and exact published-bound comparators for Netlib and MIPLIB
//! benchmarks.
//!
//! `PublishedMps` lowers a parsed MPS LP into exact scaled integers by powers of ten per row and
//! column while preserving every free column side as a steering bound at `±2^53`, so no artificial
//! finite box can ever alter the LP optimum.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp_exact::decimal;
use milp_format::{instance, mps};

/// Structural shape metrics of a published LP file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PublishedShape {
    pub rows: usize,
    pub columns: usize,
    pub nonzeros: usize,
    pub free_lower: usize,
    pub free_both: usize,
    pub open_upper: usize,
    pub ranges: usize,
}

/// Errors returned when lowering a published LP file into integer coordinates.
#[derive(Debug, Error)]
pub enum PublishedError {
    #[error(transparent)]
    Mps(#[from] mps::Error),
    #[error("model has no objective row")]
    NoObjective,
    #[error("decimal shift overflow")]
    ShiftOverflow,
    #[error("unrepresentable: {what} of {name} is {value}, beyond engine limit")]
    Unrepresentable {
        what: &'static str,
        name: String,
        value: String,
    },
}

/// Published MPS LP lowered into exact integer coordinates with free sides flagged for steering.
#[derive(Clone, Debug)]
pub struct PublishedMps {
    pub instance: instance::Instance,
    /// Per column `(free_lower, free_upper)` flags.
    pub free: Vec<(bool, bool)>,
    /// Power of ten applied to the objective row.
    pub scale: i32,
    pub sense: mps::Sense,
    pub constant: decimal::Decimal,
    pub shape: PublishedShape,
}

impl PublishedMps {
    /// Steering stand-in bound magnitude (`2^53`).
    pub const STEERING: i64 = 1 << 53;
    const COEFFICIENT: i64 = 1 << 46;

    /// Lowers a parsed [`mps::Mps`] into a steered integer [`PublishedMps`].
    pub fn read(original: &mps::Mps) -> Result<PublishedMps, PublishedError> {
        let objective = original.objective().ok_or(PublishedError::NoObjective)?;
        let mut renumber: Vec<Option<usize>> = Vec::with_capacity(original.rows().len());
        let mut kept_rows: Vec<(usize, &mps::Row)> = Vec::with_capacity(original.rows().len());
        for (index, row) in original.rows().iter().enumerate() {
            if index == objective || row.kind != mps::Kind::Free {
                renumber.push(Some(kept_rows.len()));
                kept_rows.push((index, row));
            } else {
                renumber.push(None);
            }
        }
        let kept_objective = renumber
            .get(objective)
            .copied()
            .flatten()
            .ok_or(PublishedError::NoObjective)?;

        let boxes = original.boxes()?;
        let mut column_places: Vec<i32> = Vec::with_capacity(boxes.len());
        for (lower, upper) in &boxes {
            let places = lower
                .iter()
                .chain(upper)
                .map(decimal::Decimal::decimals)
                .max()
                .unwrap_or(0);
            column_places.push(i32::try_from(places).map_err(|_| PublishedError::ShiftOverflow)?);
        }

        let mut row_places = vec![0_u32; kept_rows.len()];
        let mut row_nnz = vec![0_usize; kept_rows.len()];
        for (column, &places) in original.columns().iter().zip(&column_places) {
            for entry in &column.entries {
                if entry.value.is_zero() {
                    continue;
                }
                let Some(kept) = renumber.get(entry.row).copied().flatten() else {
                    continue;
                };
                let decimals = if places == 0 {
                    entry.value.decimals()
                } else {
                    entry
                        .value
                        .shifted(-places)
                        .map_err(|_| PublishedError::ShiftOverflow)?
                        .decimals()
                };
                if let Some(slot) = row_places.get_mut(kept) {
                    *slot = (*slot).max(decimals);
                }
                if let Some(count) = row_nnz.get_mut(kept) {
                    *count += 1;
                }
            }
        }
        for entry in original.rhs().iter().chain(original.ranges()) {
            if entry.value.is_zero() {
                continue;
            }
            let Some(kept) = renumber.get(entry.row).copied().flatten() else {
                continue;
            };
            if let Some(slot) = row_places.get_mut(kept) {
                *slot = (*slot).max(entry.value.decimals());
            }
        }
        let row_places: Vec<i32> = row_places
            .into_iter()
            .map(|p| i32::try_from(p).map_err(|_| PublishedError::ShiftOverflow))
            .collect::<Result<_, _>>()?;
        let scale = row_places.get(kept_objective).copied().unwrap_or(0);

        let mut free = Vec::with_capacity(boxes.len());
        let mut column_bounds = Vec::with_capacity(boxes.len());
        for (((lower, upper), &places), column) in
            boxes.iter().zip(&column_places).zip(original.columns())
        {
            let mut scaled_lo = lower
                .as_ref()
                .map(|v| v.shifted(places))
                .transpose()
                .map_err(|_| PublishedError::ShiftOverflow)?;
            let scaled_hi = upper
                .as_ref()
                .map(|v| v.shifted(places))
                .transpose()
                .map_err(|_| PublishedError::ShiftOverflow)?;
            if scaled_hi
                .as_ref()
                .is_some_and(decimal::Decimal::is_negative)
                && scaled_lo.as_ref().is_some_and(decimal::Decimal::is_zero)
            {
                scaled_lo = None;
            }
            free.push((scaled_lo.is_none(), scaled_hi.is_none()));
            let lo = match &scaled_lo {
                None => -Self::STEERING,
                Some(v) => Self::within(v, Self::STEERING)
                    .ok_or_else(|| Self::unrep("column bound", &column.name, v))?,
            };
            let hi = match &scaled_hi {
                None => Self::STEERING,
                Some(v) => Self::within(v, Self::STEERING)
                    .ok_or_else(|| Self::unrep("column bound", &column.name, v))?,
            };
            column_bounds.push((lo, hi));
        }

        let maximise = original.sense() == mps::Sense::Maximise;
        let mut terms: Vec<Vec<instance::Term>> =
            row_nnz.into_iter().map(Vec::with_capacity).collect();
        for (col_idx, (column, &col_places)) in
            original.columns().iter().zip(&column_places).enumerate()
        {
            let col_u32 = u32::try_from(col_idx).map_err(|_| mps::Error::TooLarge)?;
            for entry in &column.entries {
                if entry.value.is_zero() {
                    continue;
                }
                let Some(kept) = renumber.get(entry.row).copied().flatten() else {
                    continue;
                };
                let r_places = row_places.get(kept).copied().unwrap_or(0);
                let what = if kept == kept_objective {
                    "cost"
                } else {
                    "coefficient"
                };
                let negated = maximise && entry.row == objective;
                let value = if col_places == 0 && r_places == 0 && !negated {
                    Self::within(&entry.value, Self::COEFFICIENT)
                        .ok_or_else(|| Self::unrep(what, &column.name, &entry.value))?
                } else {
                    let mut scaled = if col_places == 0 {
                        entry.value.clone()
                    } else {
                        entry
                            .value
                            .shifted(-col_places)
                            .map_err(|_| PublishedError::ShiftOverflow)?
                    };
                    if negated {
                        scaled = scaled.negated();
                    }
                    if r_places != 0 {
                        scaled = scaled
                            .shifted(r_places)
                            .map_err(|_| PublishedError::ShiftOverflow)?;
                    }
                    Self::within(&scaled, Self::COEFFICIENT)
                        .ok_or_else(|| Self::unrep(what, &column.name, &scaled))?
                };
                let row_terms = terms.get_mut(kept).ok_or(mps::Error::Malformed {
                    line: 0,
                    reason: "entry on unknown row",
                })?;
                if row_terms.last().is_some_and(|t| t.column == col_u32) {
                    return Err(mps::Error::DuplicateEntry {
                        column: column.name.clone(),
                    }
                    .into());
                }
                row_terms.push(instance::Term {
                    column: col_u32,
                    value,
                });
            }
        }

        let mut rhs_by_row: Vec<Option<decimal::Decimal>> = vec![None; kept_rows.len()];
        for entry in original.rhs() {
            if entry.value.is_zero() || entry.row == objective {
                continue;
            }
            if let Some(kept) = renumber.get(entry.row).copied().flatten()
                && let Some(slot) = rhs_by_row.get_mut(kept)
            {
                let r_places = row_places.get(kept).copied().unwrap_or(0);
                *slot = Some(
                    entry
                        .value
                        .shifted(r_places)
                        .map_err(|_| PublishedError::ShiftOverflow)?,
                );
            }
        }
        let mut range_by_row: Vec<Option<decimal::Decimal>> = vec![None; kept_rows.len()];
        for entry in original.ranges() {
            if entry.value.is_zero() {
                continue;
            }
            if let Some(kept) = renumber.get(entry.row).copied().flatten()
                && let Some(slot) = range_by_row.get_mut(kept)
            {
                let r_places = row_places.get(kept).copied().unwrap_or(0);
                *slot = Some(
                    entry
                        .value
                        .shifted(r_places)
                        .map_err(|_| PublishedError::ShiftOverflow)?,
                );
            }
        }

        let mut row_ranges: Vec<Option<instance::Range>> = Vec::with_capacity(kept_rows.len());
        for (((_, row), rhs), range) in kept_rows.iter().zip(rhs_by_row).zip(range_by_row) {
            if row.kind == mps::Kind::Free {
                row_ranges.push(None);
                continue;
            }
            let rhs = rhs.unwrap_or_else(|| decimal::Decimal::integer(0));
            let ranged = range.is_some();
            let (lower, upper) = match (row.kind, range) {
                (mps::Kind::Equal, None) => (Some(rhs.clone()), Some(rhs)),
                (mps::Kind::Equal, Some(r)) if r.is_negative() => {
                    (Some(rhs.add(&r).map_err(mps::Error::from)?), Some(rhs))
                }
                (mps::Kind::Equal, Some(r)) => (
                    Some(rhs.clone()),
                    Some(rhs.add(&r).map_err(mps::Error::from)?),
                ),
                (mps::Kind::Less, None) => (None, Some(rhs)),
                (mps::Kind::Less, Some(r)) => (
                    Some(rhs.add(&r.abs().negated()).map_err(mps::Error::from)?),
                    Some(rhs),
                ),
                (mps::Kind::Greater, None) => (Some(rhs), None),
                (mps::Kind::Greater, Some(r)) => (
                    Some(rhs.clone()),
                    Some(rhs.add(&r.abs()).map_err(mps::Error::from)?),
                ),
                (mps::Kind::Free, _) => (None, None),
            };
            let check = |side: &decimal::Decimal| {
                Self::within(side, i64::MAX).ok_or_else(|| Self::unrep("row side", &row.name, side))
            };
            let built_range = match (row.kind, lower.as_ref(), upper.as_ref()) {
                (mps::Kind::Equal, Some(lo), Some(hi)) if !ranged => {
                    let lo = check(lo)?;
                    let _ = check(hi)?;
                    instance::Range::Equal(lo)
                }
                (_, Some(lo), Some(hi)) => instance::Range::Between {
                    lower: check(lo)?,
                    upper: check(hi)?,
                },
                (_, Some(lo), None) if !ranged => instance::Range::AtLeast(check(lo)?),
                (_, None, Some(hi)) if !ranged => instance::Range::AtMost(check(hi)?),
                _ => {
                    return Err(mps::Error::InfiniteRow {
                        row: row.name.clone(),
                    }
                    .into());
                }
            };
            row_ranges.push(Some(built_range));
        }

        let kinds = original.kinds();
        let mut instance = instance::Instance::new(original.name().to_owned());
        instance.columns.reserve(original.columns().len());
        for ((column, &(lo, hi)), kind) in original.columns().iter().zip(&column_bounds).zip(kinds)
        {
            instance.column(column.name.clone(), lo, hi, kind);
        }
        instance.rows.reserve(kept_rows.len());
        for (((_, row), row_terms), range) in kept_rows.into_iter().zip(terms).zip(row_ranges) {
            match range {
                None => instance.objective(row.name.clone(), row_terms),
                Some(range) => instance.row(row.name.clone(), row_terms, range),
            }
        }

        let shape = PublishedShape {
            rows: instance.rows.len(),
            columns: instance.columns.len(),
            nonzeros: instance.nonzeros(),
            free_lower: free.iter().filter(|(lo, _)| *lo).count(),
            free_both: free.iter().filter(|(lo, hi)| *lo && *hi).count(),
            open_upper: free.iter().filter(|(lo, hi)| !*lo && *hi).count(),
            ranges: original.ranges().len(),
        };

        Ok(PublishedMps {
            instance,
            free,
            scale,
            sense: original.sense(),
            constant: original.constant(),
            shape,
        })
    }

    /// Converts an objective value of the scaled integer instance back into original file units
    /// and sense (excluding the MPS objective constant).
    pub fn unscale_objective(&self, integral: &BigRational) -> BigRational {
        let power = BigRational::from_integer(BigInt::from(10).pow(self.scale.unsigned_abs()));
        let unscaled = if self.scale >= 0 {
            integral / power
        } else {
            integral * power
        };
        match self.sense {
            mps::Sense::Minimise => unscaled,
            mps::Sense::Maximise => -unscaled,
        }
    }

    /// Converts an objective value in original file units and sense into scaled integer units.
    pub fn scale_objective(&self, value: &BigRational) -> BigRational {
        let signed = match self.sense {
            mps::Sense::Minimise => value.clone(),
            mps::Sense::Maximise => -value,
        };
        let power = BigRational::from_integer(BigInt::from(10).pow(self.scale.unsigned_abs()));
        if self.scale >= 0 {
            signed * power
        } else {
            signed / power
        }
    }

    fn within(value: &decimal::Decimal, limit: i64) -> Option<i64> {
        value
            .to_i64()
            .filter(|v| v.unsigned_abs() <= limit.unsigned_abs())
    }

    fn unrep(what: &'static str, name: &str, value: &decimal::Decimal) -> PublishedError {
        PublishedError::Unrepresentable {
            what,
            name: name.to_owned(),
            value: value.to_string(),
        }
    }
}

/// Published Netlib/Kennington optimal objective value (32 significant digits or exact).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KochReference {
    pub printed: String,
}

/// Verdict comparing an exact LP optimum against a [`KochReference`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KochVerdict {
    Exact { digits: u32 },
    Wrong { digits: u32, reason: String },
}

impl KochReference {
    const REQUIRED_DIGITS: u32 = 30;

    /// Parses the published decimal string as an exact [`BigRational`].
    pub fn value(&self) -> BigRational {
        self.printed
            .parse::<decimal::Decimal>()
            .map(|d| d.rational())
            .unwrap_or_else(|_| BigRational::zero())
    }

    /// Compares `exact` against this published value under the 30-significant-digit rule
    /// (exact equality when fewer than 30 significant digits are published).
    pub fn compare(&self, exact: &BigRational) -> KochVerdict {
        let printed = self.value();
        let (significant, power) = Self::digits(&self.printed);
        let diff = (exact - &printed).abs();
        let unit = |digit: u32| {
            let exp = power - i64::from(digit);
            let ten = BigInt::from(10).pow(u32::try_from(exp.unsigned_abs()).unwrap_or(0));
            if exp >= 0 {
                BigRational::from_integer(ten)
            } else {
                BigRational::new(BigInt::from(1), ten)
            }
        };
        let digits = (0..=40).rev().find(|&d| diff <= unit(d)).unwrap_or(0);
        let meets = if significant < Self::REQUIRED_DIGITS {
            diff.is_zero()
        } else {
            diff <= unit(Self::REQUIRED_DIGITS)
        };
        if meets {
            KochVerdict::Exact { digits }
        } else {
            KochVerdict::Wrong {
                digits,
                reason: format!(
                    "exact {} disagrees with published {} ({digits} digits agree)",
                    format_significant_decimal(exact, 32),
                    self.printed
                ),
            }
        }
    }

    fn digits(printed: &str) -> (u32, i64) {
        let mantissa = printed.split(['e', 'E']).next().unwrap_or("");
        let significant = mantissa
            .chars()
            .filter(char::is_ascii_digit)
            .skip_while(|&c| c == '0')
            .count();
        let power = printed.parse::<decimal::Decimal>().map_or(0, |d| {
            let len = d.mantissa().abs().to_string().len();
            i64::try_from(len).unwrap_or(0) + i64::from(d.exponent())
        });
        (u32::try_from(significant).unwrap_or(0), power)
    }
}

/// Formats `value` to `digits` significant decimal digits as `0.d...e<power>`.
pub fn format_significant_decimal(value: &BigRational, digits: u32) -> String {
    if value.is_zero() {
        return "0".to_owned();
    }
    let sign = if value.is_negative() { "-" } else { "" };
    let mut scaled = value.abs();
    let mut power = 0_i64;
    let one = BigRational::from_integer(BigInt::from(1));
    let ten = BigRational::from_integer(BigInt::from(10));
    let tenth = BigRational::new(BigInt::from(1), BigInt::from(10));
    while scaled >= one {
        scaled /= &ten;
        power += 1;
    }
    while scaled < tenth {
        scaled *= &ten;
        power -= 1;
    }
    let shifted = scaled * BigRational::from_integer(BigInt::from(10).pow(digits));
    format!("{sign}0.{}e{power}", shifted.to_integer())
}

/// Published MIPLIB 2017 reference status and value in the file's sense.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PublishedBound {
    Optimal(BigRational),
    Best(BigRational),
    Infeasible,
    Unbounded,
    Unknown,
}

/// Verdict comparing a MIPLIB run's exact checked claim against a [`PublishedBound`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MiplibVerdict {
    Pass,
    Open,
    Refused,
    Wrong(String),
}

impl PublishedBound {
    /// Parses a MIPLIB status code (`opt`, `best`, `inf`, `unbd`, `unkn`) and decimal value.
    pub fn parse(status: &str, value: &str) -> Option<PublishedBound> {
        let parse_val = || value.parse::<decimal::Decimal>().ok().map(|d| d.rational());
        match (status, value.is_empty()) {
            ("opt", false) => parse_val().map(PublishedBound::Optimal),
            ("best", false) => parse_val().map(PublishedBound::Best),
            ("inf", true) => Some(PublishedBound::Infeasible),
            ("unbd", true) => Some(PublishedBound::Unbounded),
            ("unkn", true) => Some(PublishedBound::Unknown),
            _ => None,
        }
    }

    /// Reference objective value if published.
    pub fn value(&self) -> Option<&BigRational> {
        match self {
            PublishedBound::Optimal(v) | PublishedBound::Best(v) => Some(v),
            PublishedBound::Infeasible | PublishedBound::Unbounded | PublishedBound::Unknown => {
                None
            }
        }
    }

    /// Relative `1e-6` tolerance matching floating-point published tables (`max(|v|, 1) / 10^6`).
    pub fn tolerance(&self) -> Option<BigRational> {
        let one = BigRational::from_integer(BigInt::from(1));
        let million = BigRational::from_integer(BigInt::from(1_000_000));
        self.value().map(|v| v.abs().max(one) / million)
    }

    /// Judges an exact checked MIPLIB claim (`status`, `objective`, `bound`) in `sense`.
    pub fn judge(
        &self,
        sense: mps::Sense,
        status: &str,
        objective: Option<&BigRational>,
        bound: Option<&BigRational>,
    ) -> MiplibVerdict {
        let orient = |v: &BigRational| match sense {
            mps::Sense::Minimise => v.clone(),
            mps::Sense::Maximise => -v,
        };
        let obj = objective.map(orient);
        let bnd = bound.map(orient);

        match status {
            "unbounded" => match self {
                PublishedBound::Unbounded => MiplibVerdict::Pass,
                PublishedBound::Unknown => MiplibVerdict::Open,
                _ => MiplibVerdict::Wrong(
                    "claimed unbounded against finite/infeasible instance".to_owned(),
                ),
            },
            "infeasible" => match self {
                PublishedBound::Infeasible => MiplibVerdict::Pass,
                PublishedBound::Unknown => MiplibVerdict::Open,
                _ => MiplibVerdict::Wrong(
                    "claimed infeasible against feasible/unbounded instance".to_owned(),
                ),
            },
            "optimal" | "feasible" | "unknown" | "unproven" => {
                let is_opt = status == "optimal";
                let (Some(pub_val), Some(tol)) = (self.value(), self.tolerance()) else {
                    return match (self, obj.is_some() || is_opt) {
                        (PublishedBound::Infeasible, true) => MiplibVerdict::Wrong(
                            "claimed feasible point on infeasible instance".to_owned(),
                        ),
                        (PublishedBound::Unbounded, _) if is_opt || bnd.is_some() => {
                            MiplibVerdict::Wrong(
                                "claimed finite bound on unbounded instance".to_owned(),
                            )
                        }
                        _ => MiplibVerdict::Open,
                    };
                };
                let target = orient(pub_val);
                let above = &target + &tol;
                let below = &target - &tol;
                if let Some(b) = &bnd
                    && *b > above
                {
                    return MiplibVerdict::Wrong(format!(
                        "proven bound {} lies above published {}",
                        b.to_f64().unwrap_or(f64::NAN),
                        target.to_f64().unwrap_or(f64::NAN)
                    ));
                }
                if is_opt
                    && let Some(v) = &obj
                    && (*v > above || *v < below)
                {
                    return MiplibVerdict::Wrong(format!(
                        "claimed optimum {} disagrees with published {}",
                        v.to_f64().unwrap_or(f64::NAN),
                        target.to_f64().unwrap_or(f64::NAN)
                    ));
                }
                if is_opt {
                    MiplibVerdict::Pass
                } else {
                    MiplibVerdict::Open
                }
            }
            _ => MiplibVerdict::Refused,
        }
    }
}
