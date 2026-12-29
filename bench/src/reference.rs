//! Validated published reference values and exact comparators for Netlib and MIPLIB 2017.

use std::fmt;

use milp_core::domain::ObjSense;
use milp_exact::Rational;
use milp_exact::decimal::Decimal;
use num_bigint::BigInt;

/// Exact [`Rational`] formatted to a fixed number of significant decimal digits as `0.d...e<p>`.
#[derive(Clone, Copy, Debug)]
pub struct Scientific<'a> {
    value: &'a Rational,
    digits: u32,
}

impl<'a> Scientific<'a> {
    /// Constructs a formatter displaying `value` to `digits` significant decimal digits.
    #[must_use]
    pub const fn new(value: &'a Rational, digits: u32) -> Self {
        Self { value, digits }
    }
}

impl fmt::Display for Scientific<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.value.is_zero() {
            return f.write_str("0");
        }
        let sign = if self.value.is_negative() { "-" } else { "" };
        let mut scaled = self.value.abs();
        let mut power = 0_i64;
        let one = Rational::ONE;
        let ten = Rational::from(10_i64);
        let tenth = Rational::new(1, 10).map_err(|_| fmt::Error)?;
        while scaled >= one {
            scaled = scaled.checked_div(&ten).ok_or(fmt::Error)?;
            power += 1;
        }
        while scaled < tenth {
            scaled = &scaled * &ten;
            power -= 1;
        }
        let factor = Rational::from(BigInt::from(10_u32).pow(self.digits));
        let shifted = (scaled * factor).floor();
        write!(f, "{sign}0.{shifted}e{power}")
    }
}

/// Validated Netlib/Kennington published optimal objective value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KochOptimum {
    printed: String,
    value: Rational,
    significant_digits: u32,
    power: i64,
}

/// Verdict comparing an exact LP optimum against a [`KochOptimum`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KochCheck {
    /// Agreed to the required precision (exact for `< 30` digits, `>= 30` digits otherwise).
    Exact {
        /// Number of agreeing significant decimal digits (capped at 40).
        digits: u32,
    },
    /// Disagreed with the published reference.
    Wrong {
        /// Number of agreeing significant decimal digits (capped at 40).
        digits: u32,
    },
}

impl fmt::Display for KochCheck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exact { digits } => write!(f, "digits={digits}"),
            Self::Wrong { digits } => write!(f, "disagreed(digits={digits})"),
        }
    }
}

impl KochOptimum {
    const REQUIRED_DIGITS: u32 = 30;

    /// Parses and validates a published decimal literal once at catalog load time.
    ///
    /// # Panics
    ///
    /// Panics if `printed` is not a valid decimal literal.
    #[must_use]
    pub fn parse(printed: &str) -> Self {
        let decimal: Decimal = printed
            .parse()
            .unwrap_or_else(|err| panic!("invalid Koch decimal `{printed}`: {err}"));
        let mantissa = printed.split(['e', 'E', 'd', 'D']).next().unwrap_or("");
        let significant_digits = mantissa
            .chars()
            .filter(char::is_ascii_digit)
            .skip_while(|&c| c == '0')
            .fold(0_u32, |n, _| n.saturating_add(1));
        let power = if decimal.is_zero() {
            0
        } else {
            let signed_len = decimal
                .mantissa()
                .magnitude()
                .to_string()
                .bytes()
                .fold(0_i64, |n, _| n.saturating_add(1));
            signed_len - i64::from(decimal.scale())
        };
        Self {
            printed: printed.to_owned(),
            value: Rational::from(decimal),
            significant_digits,
            power,
        }
    }

    /// Raw published decimal literal from the catalog.
    #[must_use]
    pub fn printed(&self) -> &str {
        &self.printed
    }

    /// Exact [`Rational`] value of the published literal.
    #[must_use]
    pub const fn value(&self) -> &Rational {
        &self.value
    }

    /// Checks `exact` under the 30-significant-digit rule (exact equality for `< 30` digits).
    #[must_use]
    pub fn check(&self, exact: &Rational) -> KochCheck {
        let diff = (exact - &self.value).abs();
        let digits = (0..=40_u32)
            .rev()
            .find(|&d| self.unit(d).is_some_and(|u| diff <= u))
            .unwrap_or(0);
        let meets = if self.significant_digits < Self::REQUIRED_DIGITS {
            diff.is_zero()
        } else {
            self.unit(Self::REQUIRED_DIGITS).is_some_and(|u| diff <= u)
        };
        if meets {
            KochCheck::Exact { digits }
        } else {
            KochCheck::Wrong { digits }
        }
    }

    /// Returns `true` if a proven dual `bound` oriented in `sense` does not contradict `self`.
    #[must_use]
    pub fn permits_bound(&self, sense: ObjSense, bound: &Rational) -> bool {
        let exceeds = match sense {
            ObjSense::Minimize => *bound > self.value,
            ObjSense::Maximize => *bound < self.value,
        };
        !exceeds || matches!(self.check(bound), KochCheck::Exact { .. })
    }

    fn unit(&self, digit: u32) -> Option<Rational> {
        let exp = self.power - i64::from(digit);
        let mag = u32::try_from(exp.unsigned_abs()).ok()?;
        let ten = BigInt::from(10_u32).pow(mag);
        if exp >= 0 {
            Some(Rational::from(ten))
        } else {
            Rational::from_bigints(BigInt::from(1_u32), ten).ok()
        }
    }
}

/// Validated published reference for a Netlib/Kennington/infeasible LP instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NetlibRef {
    /// Proven optimal objective value (excluding objective-row RHS constant).
    Optimal(KochOptimum),
    /// Proven primal infeasible.
    Infeasible,
}

impl NetlibRef {
    /// Parses a Netlib catalog reference cell (`"inf"` or a decimal optimum literal).
    ///
    /// # Panics
    ///
    /// Panics if `raw` is neither `"inf"` nor a valid decimal literal.
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        if raw == "inf" {
            Self::Infeasible
        } else {
            Self::Optimal(KochOptimum::parse(raw))
        }
    }

    /// Raw published reference string from the catalog (`"inf"` or decimal literal).
    #[must_use]
    pub fn printed(&self) -> &str {
        match self {
            Self::Optimal(opt) => opt.printed(),
            Self::Infeasible => "inf",
        }
    }

    /// Returns the published optimum, if this reference is [`Self::Optimal`].
    #[must_use]
    pub const fn optimum(&self) -> Option<&KochOptimum> {
        match self {
            Self::Optimal(opt) => Some(opt),
            Self::Infeasible => None,
        }
    }

    /// Canonical lowercase status tag (`"opt"` or `"inf"`).
    #[must_use]
    pub const fn status_tag(&self) -> &'static str {
        match self {
            Self::Optimal(_) => "opt",
            Self::Infeasible => "inf",
        }
    }
}

/// Validated MIPLIB 2017 published reference status and optional value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MiplibBound {
    /// Proven optimal objective value.
    Optimal(Rational),
    /// Best-known feasible objective value.
    Best(Rational),
    /// Proven infeasible.
    Infeasible,
    /// Proven unbounded.
    Unbounded,
    /// Status unknown.
    Unknown,
}

/// Terminal claim category judged against a [`MiplibBound`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimKind {
    /// Certified optimal solution.
    Optimal,
    /// Certified infeasibility.
    Infeasible,
    /// Certified unboundedness.
    Unbounded,
    /// Dual infeasibility without distinguishing infeasible from unbounded.
    DualInfeasible,
    /// Non-terminal or stopped claim.
    Open,
}

/// Typed contradiction raised when a claim violates a [`MiplibBound`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoundViolation {
    /// Claimed unbounded on a finite or infeasible instance.
    ClaimedUnbounded,
    /// Claimed infeasible on a feasible or unbounded instance.
    ClaimedInfeasible,
    /// Claimed dual-infeasible on a finite instance.
    ClaimedDualInfeasible,
    /// Claimed a feasible point on an infeasible instance.
    ClaimedFeasible,
    /// Claimed a finite bound on an unbounded instance.
    ClaimedFiniteBound,
    /// Proven dual bound exceeded the published reference value.
    BoundExceedsPublished {
        /// Claimed dual bound (minimization-oriented).
        bound: Rational,
        /// Published reference value (minimization-oriented).
        published: Rational,
    },
    /// Claimed optimum disagreed with the published reference value.
    OptimumDisagrees {
        /// Claimed optimum (minimization-oriented).
        claimed: Rational,
        /// Published reference value (minimization-oriented).
        published: Rational,
    },
}

impl fmt::Display for BoundViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ClaimedUnbounded => f.write_str("claimed unbounded against finite/infeasible"),
            Self::ClaimedInfeasible => f.write_str("claimed infeasible against feasible/unbounded"),
            Self::ClaimedDualInfeasible => f.write_str("claimed dual-infeasible against finite"),
            Self::ClaimedFeasible => f.write_str("claimed feasible on infeasible instance"),
            Self::ClaimedFiniteBound => f.write_str("claimed finite bound on unbounded instance"),
            Self::BoundExceedsPublished { bound, published } => write!(
                f,
                "bound {} exceeds published {}",
                Scientific::new(bound, 16),
                Scientific::new(published, 16)
            ),
            Self::OptimumDisagrees { claimed, published } => write!(
                f,
                "optimum {} disagrees with published {}",
                Scientific::new(claimed, 16),
                Scientific::new(published, 16)
            ),
        }
    }
}

/// Verdict comparing an exact checked MIPLIB claim against a [`MiplibBound`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MiplibVerdict {
    /// Claim matches the published reference.
    Pass,
    /// Consistent with the published reference but not closed.
    Open,
    /// Claim contradicts the published reference.
    Wrong(BoundViolation),
}

impl MiplibBound {
    /// Parses a catalog status tag (`opt`, `best`, `inf`, `unbd`, `unkn`) and optional decimal.
    ///
    /// # Panics
    ///
    /// Panics on unknown status tags, unexpected values, or invalid decimal literals.
    #[must_use]
    pub fn parse(status: &str, value: Option<&str>) -> Self {
        let parse_val = |v: &str| {
            let dec: Decimal = v
                .parse()
                .unwrap_or_else(|err| panic!("invalid MIPLIB decimal `{v}`: {err}"));
            Rational::from(dec)
        };
        match (status, value) {
            ("opt", Some(v)) => Self::Optimal(parse_val(v)),
            ("best", Some(v)) => Self::Best(parse_val(v)),
            ("inf", None) => Self::Infeasible,
            ("unbd", None) => Self::Unbounded,
            ("unkn", None) => Self::Unknown,
            _ => panic!("invalid MIPLIB reference ({status}, {value:?})"),
        }
    }

    /// Canonical lowercase status tag (`opt`, `best`, `inf`, `unbd`, `unkn`).
    #[must_use]
    pub const fn status_tag(&self) -> &'static str {
        match self {
            Self::Optimal(_) => "opt",
            Self::Best(_) => "best",
            Self::Infeasible => "inf",
            Self::Unbounded => "unbd",
            Self::Unknown => "unkn",
        }
    }

    /// Published objective value, if any.
    #[must_use]
    pub const fn value(&self) -> Option<&Rational> {
        match self {
            Self::Optimal(v) | Self::Best(v) => Some(v),
            Self::Infeasible | Self::Unbounded | Self::Unknown => None,
        }
    }

    /// Relative `1e-6` tolerance matching floating-point published tables (`max(|v|, 1) / 10^6`).
    #[must_use]
    pub fn tolerance(&self) -> Option<Rational> {
        let million = Rational::from(1_000_000_i64);
        self.value().and_then(|v| {
            let abs = v.abs();
            let base = if abs >= Rational::ONE {
                abs
            } else {
                Rational::ONE
            };
            base.checked_div(&million)
        })
    }

    /// Judges an exact checked claim against `self` in the instance's original `sense`.
    #[must_use]
    pub fn judge(
        &self,
        sense: ObjSense,
        claim: ClaimKind,
        objective: Option<&Rational>,
        bound: Option<&Rational>,
    ) -> MiplibVerdict {
        match claim {
            ClaimKind::Unbounded => match self {
                Self::Unbounded => MiplibVerdict::Pass,
                Self::Unknown => MiplibVerdict::Open,
                Self::Optimal(_) | Self::Best(_) | Self::Infeasible => {
                    MiplibVerdict::Wrong(BoundViolation::ClaimedUnbounded)
                }
            },
            ClaimKind::Infeasible => match self {
                Self::Infeasible => MiplibVerdict::Pass,
                Self::Unknown => MiplibVerdict::Open,
                Self::Optimal(_) | Self::Best(_) | Self::Unbounded => {
                    MiplibVerdict::Wrong(BoundViolation::ClaimedInfeasible)
                }
            },
            ClaimKind::DualInfeasible => match self {
                Self::Infeasible | Self::Unbounded | Self::Unknown => MiplibVerdict::Open,
                Self::Optimal(_) | Self::Best(_) => {
                    MiplibVerdict::Wrong(BoundViolation::ClaimedDualInfeasible)
                }
            },
            ClaimKind::Optimal | ClaimKind::Open => {
                let orient = |v: &Rational| match sense {
                    ObjSense::Minimize => v.clone(),
                    ObjSense::Maximize => -v,
                };
                self.judge_finite(
                    claim == ClaimKind::Optimal,
                    objective.map(orient).as_ref(),
                    bound.map(orient).as_ref(),
                    orient,
                )
            }
        }
    }

    fn judge_finite(
        &self,
        is_opt: bool,
        obj: Option<&Rational>,
        bnd: Option<&Rational>,
        orient: impl Fn(&Rational) -> Rational,
    ) -> MiplibVerdict {
        let (Some(pub_val), Some(tol)) = (self.value(), self.tolerance()) else {
            return match (self, obj.is_some() || is_opt) {
                (Self::Infeasible, true) => MiplibVerdict::Wrong(BoundViolation::ClaimedFeasible),
                (Self::Unbounded, _) if is_opt || bnd.is_some() => {
                    MiplibVerdict::Wrong(BoundViolation::ClaimedFiniteBound)
                }
                _ => MiplibVerdict::Open,
            };
        };
        let target = orient(pub_val);
        let above = &target + &tol;
        let below = &target - &tol;
        if let Some(b) = bnd
            && *b > above
        {
            return MiplibVerdict::Wrong(BoundViolation::BoundExceedsPublished {
                bound: b.clone(),
                published: target,
            });
        }
        if is_opt && let Some(v) = obj {
            let disagrees = match self {
                Self::Best(_) => *v > above,
                Self::Optimal(_) | Self::Infeasible | Self::Unbounded | Self::Unknown => {
                    *v > above || *v < below
                }
            };
            if disagrees {
                return MiplibVerdict::Wrong(BoundViolation::OptimumDisagrees {
                    claimed: v.clone(),
                    published: target,
                });
            }
        }
        if is_opt {
            MiplibVerdict::Pass
        } else {
            MiplibVerdict::Open
        }
    }
}
