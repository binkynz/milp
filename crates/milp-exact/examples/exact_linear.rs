//! Demonstrates canonical `number::Rational` arithmetic and the unified `linear`
//! Dixon + sparse Markowitz exact linear system solver.

use std::collections::BTreeMap;
use std::error::Error;

use milp_exact::{dixon, linear, number};

fn main() -> Result<(), Box<dyn Error>> {
    let price: number::Rational = "1.25".parse()?;
    let share: number::Rational = "3/8".parse()?;
    let total = &price + &share;
    let half = total
        .checked_div(&number::Rational::from(2))
        .ok_or("zero divisor")?;
    println!("({price} + {share}) / 2 = {half}");

    // Solve a sparse rational system via Dixon p-adic lifting with automatic row scaling.
    let rational_system = vec![
        (
            BTreeMap::from([
                (
                    0,
                    num_rational::BigRational::new(
                        num_bigint::BigInt::from(1),
                        num_bigint::BigInt::from(2),
                    ),
                ),
                (
                    1,
                    num_rational::BigRational::new(
                        num_bigint::BigInt::from(1),
                        num_bigint::BigInt::from(3),
                    ),
                ),
            ]),
            num_rational::BigRational::new(
                num_bigint::BigInt::from(5),
                num_bigint::BigInt::from(6),
            ),
        ),
        (
            BTreeMap::from([
                (
                    0,
                    num_rational::BigRational::new(
                        num_bigint::BigInt::from(3),
                        num_bigint::BigInt::from(4),
                    ),
                ),
                (
                    1,
                    num_rational::BigRational::new(
                        num_bigint::BigInt::from(-1),
                        num_bigint::BigInt::from(2),
                    ),
                ),
            ]),
            num_rational::BigRational::new(
                num_bigint::BigInt::from(1),
                num_bigint::BigInt::from(4),
            ),
        ),
    ];
    let solved = linear::solve_rational(rational_system, linear::Limit::Unlimited, None)
        .ok_or("singular rational system")?;
    println!(
        "rational solution (markowitz_ops={}): x0={:?}, x1={:?}",
        solved.markowitz_ops,
        solved.solution.get(&0),
        solved.solution.get(&1),
    );

    // Trigger deterministic Markowitz fallback when det(A) is divisible by both `dixon::PRIME`
    // and `dixon::SECONDARY_PRIME`.
    let p1 = i64::try_from(dixon::PRIME)?;
    let p2 = i64::try_from(dixon::SECONDARY_PRIME)?;
    let fallback_rows = vec![vec![(0_u32, p1), (1, 0)], vec![(0, 1), (1, p2)]];
    let fallback_rhs = vec![num_bigint::BigInt::from(3), num_bigint::BigInt::from(2)];
    let fallback = linear::solve_i64_scaled(
        2,
        &fallback_rows,
        &fallback_rhs,
        linear::Limit::Unlimited,
        None,
    )
    .ok_or("singular fallback system")?;
    let (nums, den) = fallback.solution;
    println!(
        "fallback solution (markowitz_ops={}): numerators={nums:?}, common_denom={den}",
        fallback.markowitz_ops
    );

    Ok(())
}
