//! Exact published-bound comparators for Netlib and MIPLIB 2017 benchmarks.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_exact::decimal;
use milp_format::mps;

/// Published Netlib/Kennington optimal objective value (32 significant digits or exact).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KochReference {
    pub printed: String,
}

/// Verdict comparing an exact LP optimum against a [`KochReference`].
#[non_exhaustive]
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
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PublishedBound {
    Optimal(BigRational),
    Best(BigRational),
    Infeasible,
    Unbounded,
    Unknown,
}

/// Verdict comparing a MIPLIB run's exact checked claim against a [`PublishedBound`].
#[non_exhaustive]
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

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use milp_core::{check, clock, scale};
    use milp_exact::number;
    use milp_format::mps;
    use milp_lp::solver as lp_solver;

    fn solve_and_check_exact(text: &str) -> BigRational {
        let parsed = mps::Mps::parse(text).unwrap();
        let raw_model = mps::to_raw(&parsed).unwrap();
        let spec =
            scale::ExactScaler::new(scale::ScalePolicy::Compat(scale::CompatPolicy::standard()))
                .scale(&raw_model, None)
                .unwrap();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let outcome = lp_solver::LpSolver::solve_scaled(
            &spec,
            &lp_solver::LpOptions::default(),
            &mut clk,
            None,
        )
        .unwrap();
        assert_eq!(outcome.verdict(), lp_solver::LpVerdict::Optimal);
        let primals = outcome.primals_slice().unwrap();
        let checked = check::check_raw(&raw_model, primals, check::CheckMode::Relaxed).unwrap();
        let obj = outcome.objective().unwrap().to_big_rational();
        assert_eq!(checked.first().unwrap().to_big_rational(), obj);

        obj
    }

    #[test]
    fn exact_scaler_recovers_exact_optimum_when_coefficient_exceeds_limit() {
        let text = "\
NAME          SCALEDTEST
ROWS
 N  OBJ
 E  R1
 L  R2
COLUMNS
    X1        OBJ       10000
    X1        R1        10000
    X1        R2        20000
    X2        OBJ       3
    X2        R1        0.0000000001
    X2        R2        6
RHS
    RHS1      R1        10000.0000000002
    RHS1      R2        20012
BOUNDS
 LO BND       X2        2
 UP BND       X2        4
ENDATA
";
        let expected = BigRational::from_integer(BigInt::from(10006));
        assert_eq!(solve_and_check_exact(text), expected);
    }

    #[test]
    fn exact_scaler_handles_coupled_relaxation_and_maximise_sense() {
        let text = "\
NAME          COUPLED
OBJSENSE
 MAX
ROWS
 N  OBJ
 E  R1
 E  R2
COLUMNS
    X1        OBJ       7
    X1        R1        1000000
    X1        R2        3000000
    X2        OBJ       5
    X2        R1        0.00000001
    X2        R2        0.00000003
RHS
    RHS1      R1        2000000.00000003
    RHS1      R2        6000000.00000009
BOUNDS
 UP BND       X2        3
ENDATA
";
        let expected = BigRational::from_integer(BigInt::from(29));
        assert_eq!(solve_and_check_exact(text), expected);
    }

    #[test]
    fn exact_scaler_normalizes_over_limit_rhs_and_ranged_rows_losslessly() {
        let overlimit = "\
NAME          OVERLIMIT
ROWS
 N  OBJ
 G  R1
 L  R2
COLUMNS
    X1        OBJ       1
    X1        R1        100000000
    X1        R2        -100000000
    X2        OBJ       1
    X2        R1        10000000
    X2        R2        10000000
RHS
    RHS1      R1        20000000010000000
    RHS1      R2        1000000000000000
BOUNDS
 LO BND       X1        0
 UP BND       X1        300000000
 LO BND       X2        0
 UP BND       X2        300000000
ENDATA
";
        let overrange = "\
NAME          OVERRANGE
ROWS
 N  OBJ
 E  RE
 L  RL
RANGES
    RNG1      RL        1000000000
COLUMNS
    X1        OBJ       1
    X1        RE        100000000
    X1        RL        100000000
    X2        OBJ       2
    X2        RE        10000000
RHS
    RHS1      RE        20000000010000000
    RHS1      RL        20000001000000000
BOUNDS
 UP BND       X1        300000000
 UP BND       X2        300000000
ENDATA
";
        let expected = BigRational::new(BigInt::from(2_000_000_001_i64), BigInt::from(10));
        let x_opt = [
            number::Rational::from_big(expected.clone()),
            number::Rational::default(),
        ];

        for mps_text in [overlimit, overrange] {
            let parsed = mps::Mps::parse(mps_text).unwrap();
            let raw_model = mps::to_raw(&parsed).unwrap();
            let spec = scale::ExactScaler::new(scale::ScalePolicy::Compat(
                scale::CompatPolicy::standard(),
            ))
            .scale(&raw_model, None)
            .unwrap();
            assert!(
                spec.columns
                    .iter()
                    .any(|c| c.role == scale::ColumnRole::ConstSplit),
                "expected __const_split column for {}",
                parsed.name()
            );
            let checked = check::check_raw(&raw_model, &x_opt, check::CheckMode::Relaxed).unwrap();
            assert_eq!(checked.first().unwrap().to_big_rational(), expected);
        }
    }
}
