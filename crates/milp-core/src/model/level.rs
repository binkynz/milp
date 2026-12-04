//! Lexicographic objective levels, exact hold rules, dominance checks, and level views.

use crate::invariant;
use crate::model::{objective, row, value};
use crate::space::validity;

/// One level in a lexicographic objective hierarchy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Level {
    objective: objective::Id,
    offset: i128,
    grid: Option<i128>,
    rule: Rule,
    row: Option<row::Id>,
    position: Position,
}

impl Level {
    /// Creates a level minimizing `objective + offset`, with optional integrality `grid`,
    /// hold `rule`, optional holding `row`, and [`Position`].
    pub fn new(
        objective: objective::Id,
        offset: i128,
        grid: Option<i128>,
        rule: Rule,
        row: Option<row::Id>,
        position: Position,
    ) -> Level {
        Level {
            objective,
            offset,
            grid,
            rule,
            row,
            position,
        }
    }

    /// Returns the minimized linear objective id.
    pub fn objective(&self) -> objective::Id {
        self.objective
    }

    /// Returns the constant integer offset added to the linear objective.
    pub fn offset(&self) -> i128 {
        self.offset
    }

    /// Returns the objective grid step, or `None` when objective values are not constrained to an
    /// integer lattice.
    pub fn grid(&self) -> Option<i128> {
        self.grid
    }

    /// Returns how this level is held once solved.
    pub fn rule(&self) -> Rule {
        self.rule
    }

    /// Returns the problem row that enforces this level's hold, if one exists.
    pub fn row(&self) -> Option<row::Id> {
        self.row
    }

    /// Returns whether this level is followed by later levels or is the last level.
    pub fn position(&self) -> Position {
        self.position
    }
}

/// Dense identifier for a lexicographic level in priority order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(u32);

impl Id {
    /// Wraps a zero-based level slot index.
    pub fn new(slot: u32) -> Id {
        Id(slot)
    }

    /// Returns the raw `u32` slot index.
    pub fn get(self) -> u32 {
        self.0
    }

    /// Returns the slot index as `usize` for slice lookup.
    pub fn slot(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

/// Whether a level is followed by further lexicographic levels or is the final level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Position {
    /// At least one lower-priority level follows.
    Earlier,
    /// Final level where tie-breaking is settled.
    Last,
}

/// Exact rule computing how a solved level's optimal value is held during later levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rule {
    /// Hold strictly at the proved value `v`.
    Exact,
    /// Hold at `v + floor(numerator * |v| / denominator)`.
    Tolerance {
        /// Tolerance numerator.
        numerator: u32,
        /// Tolerance denominator (must be > 0).
        denominator: u32,
    },
    /// Hold at `v + amount` (requires `amount >= 0`).
    Absolute {
        /// Non-negative absolute slack.
        amount: i128,
    },
}

impl Rule {
    /// Returns `true` when the rule's parameters are well-formed (`denominator > 0` for
    /// [`Rule::Tolerance`], `amount >= 0` for [`Rule::Absolute`]).
    pub fn valid(self) -> bool {
        match self {
            Rule::Exact => true,
            Rule::Tolerance { denominator, .. } => denominator > 0,
            Rule::Absolute { amount } => amount >= 0,
        }
    }

    /// Returns `true` when `hold(v)` is non-decreasing over integers and non-negative rationals.
    pub fn monotone(self) -> bool {
        match self {
            Rule::Exact => true,
            Rule::Absolute { amount } => amount >= 0,
            Rule::Tolerance {
                numerator,
                denominator,
            } => denominator > 0 && numerator <= denominator,
        }
    }

    /// Computes the exact upper hold limit for minimized level value `value`.
    ///
    /// Fails with [`invariant::Error`] on invalid rule parameters or `i128` overflow.
    pub fn hold(self, value: value::Value) -> Result<value::Value, invariant::Error> {
        let at = || invariant::Error::new(&"level::rule::hold");

        match self {
            Rule::Exact => Ok(value),
            Rule::Absolute { amount } if amount >= 0 => {
                value.checked_add(value::Value::from(amount)).ok_or_else(at)
            }
            Rule::Absolute { .. } => Err(at()),
            Rule::Tolerance {
                numerator,
                denominator,
            } => {
                if denominator == 0 {
                    return Err(at());
                }
                if numerator == 0 {
                    return Ok(value);
                }
                match value.integral() {
                    Some(whole) => {
                        let slack =
                            Rule::floor_ratio(whole.unsigned_abs(), 1, numerator, denominator)
                                .ok_or_else(at)?;

                        whole
                            .checked_add_unsigned(slack)
                            .map(value::Value::from)
                            .ok_or_else(at)
                    }
                    None => {
                        let b = value.denominator().unsigned_abs();
                        let slack = Rule::floor_ratio(
                            value.numerator().unsigned_abs(),
                            b,
                            numerator,
                            denominator,
                        )
                        .ok_or_else(at)?;
                        let delta = slack.checked_mul(b).ok_or_else(at)?;
                        let num = value
                            .numerator()
                            .checked_add_unsigned(delta)
                            .ok_or_else(at)?;

                        value::Value::ratio(num, value.denominator()).ok_or_else(at)
                    }
                }
            }
        }
    }

    /// Returns whether `cand` universally dominates `base` across an open level suffix under
    /// `rules` and `order`.
    ///
    /// Fails with [`invariant::Error`] if slice lengths mismatch or any rule is invalid.
    pub fn dominates(
        rules: &[Rule],
        cand: &[value::Value],
        base: &[value::Value],
        order: Order,
    ) -> Result<bool, invariant::Error> {
        let at = || invariant::Error::new(&"level::rule::dominates");
        if rules.len() != cand.len() || cand.len() != base.len() {
            return Err(at());
        }
        if !rules.iter().all(|rule| rule.valid()) {
            return Err(at());
        }
        if rules.is_empty() || cand == base {
            return Ok(false);
        }

        for (offset, ((rule, &c), &b)) in rules.iter().zip(cand).zip(base).enumerate() {
            if c > b {
                return Ok(false);
            }
            let allow_shortcut = offset == 0 || order == Order::PureLexOutOfHold;
            if allow_shortcut && rule.excludes(c, b) {
                return Ok(true);
            }
        }

        Ok(true)
    }

    // Exact `floor((a * numerator) / (b * denominator))` as `u128`, or `None` past `u128`.
    fn floor_ratio(a: u128, b: u128, numerator: u32, denominator: u32) -> Option<u128> {
        let n = u128::from(numerator);
        let d = u128::from(denominator);
        let q_d = a / d;
        let r_d = a % d;
        let q_r = (r_d * n) / d;
        let mask = u128::from(u64::MAX);
        let low = (q_d & mask) * n + q_r;
        let mid = (q_d >> 64) * n + (low >> 64);
        let hi = mid >> 64;
        let lo = ((mid & mask) << 64) | (low & mask);
        if hi >= b {
            return None;
        }
        if hi == 0 {
            return Some(lo / b);
        }
        let mut rem = hi;
        let mut quot = 0_u128;
        for shift in (0..128).rev() {
            let overflow = (rem >> 127) != 0;
            rem = (rem << 1) | ((lo >> shift) & 1);
            if overflow || rem >= b {
                rem = rem.wrapping_sub(b);
                quot |= 1_u128 << shift;
            }
        }

        Some(quot)
    }

    fn excludes(self, cand: value::Value, base: value::Value) -> bool {
        if cand >= base || !self.monotone() {
            return false;
        }
        match self {
            Rule::Exact => true,
            Rule::Absolute { .. } => self.hold(cand).is_ok_and(|limit| limit < base),
            Rule::Tolerance {
                numerator: 0,
                denominator: _,
            } => true,
            Rule::Tolerance {
                numerator,
                denominator,
            } => {
                if cand >= value::Value::from(0)
                    || (cand.integral().is_some() && base.integral().is_some())
                {
                    return self.hold(cand).is_ok_and(|limit| limit < base);
                }

                // For negative rationals under `0 < n <= d`, `hold(v*) <= (1 - n / d) * v* <=
                // (1 - n / d) * cand` is the tight upper envelope of `hold` over `v* <= cand`.
                value::Value::ratio(i128::from(denominator - numerator), i128::from(denominator))
                    .and_then(|slope| cand.checked_mul(slope))
                    .is_some_and(|limit| limit < base)
            }
        }
    }
}

/// Out-of-hold suffix comparison semantics used by [`Rule::dominates`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Order {
    /// Apply the hold exclusion shortcut only at the first open level.
    FirstOpenOnly,
    /// Rank solutions failing the same earliest hold lexicographically on the suffix.
    PureLexOutOfHold,
}

/// Read-only identity and position of the active lexicographic level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct View {
    id: Id,
    position: Position,
}

impl View {
    /// Creates a level view for `id` and `position`.
    pub fn new(id: Id, position: Position) -> View {
        View { id, position }
    }

    /// Returns the level identifier.
    pub fn id(&self) -> Id {
        self.id
    }

    /// Returns whether this level is [`Position::Earlier`] or [`Position::Last`].
    pub fn position(&self) -> Position {
        self.position
    }

    /// Returns validity holding only at this level (for cutoff-dependent claims).
    pub fn at_cutoff(&self) -> validity::Validity {
        validity::Validity::new(validity::Reach::Level(self.id))
    }

    /// Returns validity holding strictly at levels after this one (for hold-dependent claims).
    pub fn after(&self) -> validity::Validity {
        validity::Validity::new(validity::Reach::After(self.id))
    }
}

#[cfg(test)]
mod tests {
    use crate::model::{level, value};

    fn vals(xs: &[i128]) -> Vec<value::Value> {
        xs.iter().copied().map(value::Value::from).collect()
    }

    #[test]
    fn hold_rejects_zero_denominator_and_negative_amount() {
        assert!(
            level::Rule::Tolerance {
                numerator: 2,
                denominator: 0,
            }
            .hold(value::Value::from(100))
            .is_err()
        );
        assert!(
            level::Rule::Absolute { amount: -1 }
                .hold(value::Value::from(100))
                .is_err()
        );
        assert!(
            level::Rule::Absolute { amount: 1 }
                .hold(value::Value::from(i128::MAX))
                .is_err()
        );
    }

    #[test]
    fn hold_handles_i128_min_without_panicking() {
        let lim = level::Rule::Tolerance {
            numerator: 1,
            denominator: 2,
        }
        .hold(value::Value::from(i128::MIN))
        .unwrap();

        assert!(lim > value::Value::from(i128::MIN));
    }

    #[test]
    fn hold_handles_rational_values() {
        let positive = value::Value::ratio(201, 2).unwrap();
        let lim = level::Rule::Tolerance {
            numerator: 2,
            denominator: 100,
        }
        .hold(positive)
        .unwrap();
        assert_eq!(lim, value::Value::ratio(205, 2).unwrap());

        let negative = value::Value::ratio(-201, 2).unwrap();
        let neg_lim = level::Rule::Tolerance {
            numerator: 2,
            denominator: 100,
        }
        .hold(negative)
        .unwrap();
        assert_eq!(neg_lim, value::Value::ratio(-197, 2).unwrap());

        let zero_num = level::Rule::Tolerance {
            numerator: 0,
            denominator: 100,
        }
        .hold(negative)
        .unwrap();
        assert_eq!(zero_num, negative);
    }

    #[test]
    fn dominates_rejects_mismatched_lengths_and_invalid_rules() {
        assert!(
            level::Rule::dominates(
                &[level::Rule::Exact],
                &vals(&[1, 2]),
                &vals(&[1]),
                level::Order::FirstOpenOnly
            )
            .is_err()
        );
        assert!(
            level::Rule::dominates(
                &[level::Rule::Tolerance {
                    numerator: 1,
                    denominator: 0,
                }],
                &vals(&[1]),
                &vals(&[2]),
                level::Order::FirstOpenOnly,
            )
            .is_err()
        );
        assert!(
            level::Rule::dominates(
                &[level::Rule::Absolute { amount: -1 }],
                &vals(&[1]),
                &vals(&[2]),
                level::Order::PureLexOutOfHold,
            )
            .is_err()
        );
        assert!(!level::Rule::dominates(&[], &[], &[], level::Order::FirstOpenOnly).unwrap());
        assert!(
            !level::Rule::dominates(
                &[level::Rule::Exact, level::Rule::Exact],
                &vals(&[10, 5]),
                &vals(&[10, 5]),
                level::Order::PureLexOutOfHold,
            )
            .unwrap()
        );
    }

    #[test]
    fn dominates_disables_shortcut_when_numerator_exceeds_denominator() {
        // Counterexample: n/d = 2/1, cand = -10, base = 20; true v* = -100 has H(-100) = 100 >= 20,
        // so cand does not force base outside the hold on negative values.
        let rules = [
            level::Rule::Tolerance {
                numerator: 2,
                denominator: 1,
            },
            level::Rule::Exact,
        ];

        assert!(
            !level::Rule::dominates(
                &rules,
                &vals(&[-10, 5]),
                &vals(&[20, 4]),
                level::Order::FirstOpenOnly
            )
            .unwrap()
        );
        assert!(
            !level::Rule::dominates(
                &rules,
                &vals(&[-10, 5]),
                &vals(&[20, 4]),
                level::Order::PureLexOutOfHold,
            )
            .unwrap()
        );
        // Strict Pareto still holds even when the shortcut is disabled.
        assert!(
            level::Rule::dominates(
                &rules,
                &vals(&[-10, 4]),
                &vals(&[20, 4]),
                level::Order::FirstOpenOnly
            )
            .unwrap()
        );
    }

    #[test]
    fn dominates_falls_back_to_pareto_on_hold_overflow() {
        let rules = [level::Rule::Absolute { amount: 10 }, level::Rule::Exact];

        assert!(
            !level::Rule::dominates(
                &rules,
                &vals(&[i128::MAX - 5, 6]),
                &vals(&[i128::MAX, 5]),
                level::Order::FirstOpenOnly,
            )
            .unwrap()
        );
        assert!(
            level::Rule::dominates(
                &rules,
                &vals(&[i128::MAX - 5, 5]),
                &vals(&[i128::MAX, 5]),
                level::Order::FirstOpenOnly,
            )
            .unwrap()
        );
    }

    #[test]
    fn dominates_first_open_only_blocks_shortcut_past_first_level() {
        // Counterexample across three levels [tol 2%, tol 10%, exact]: base = (1000, 100, 4),
        // cand = (1000, 50, 10). When the true first-level optimum is 900, both fail the first hold
        // (918), so an arbitrary out-of-hold tie-breaker may prefer base over cand.
        let rules = [
            level::Rule::Tolerance {
                numerator: 2,
                denominator: 100,
            },
            level::Rule::Tolerance {
                numerator: 10,
                denominator: 100,
            },
            level::Rule::Exact,
        ];

        assert!(
            !level::Rule::dominates(
                &rules,
                &vals(&[1000, 50, 10]),
                &vals(&[1000, 100, 4]),
                level::Order::FirstOpenOnly,
            )
            .unwrap()
        );
        assert!(
            level::Rule::dominates(
                &rules,
                &vals(&[1000, 50, 10]),
                &vals(&[1000, 100, 4]),
                level::Order::PureLexOutOfHold,
            )
            .unwrap()
        );
    }

    #[test]
    fn dominates_respects_tolerance_boundary_and_strict_improvement() {
        let rules = [
            level::Rule::Tolerance {
                numerator: 2,
                denominator: 100,
            },
            level::Rule::Exact,
        ];

        // Inside tolerance (H(992) = 1011 >= 1000) with worse second level: rejected.
        assert!(
            !level::Rule::dominates(
                &rules,
                &vals(&[992, 6]),
                &vals(&[1000, 5]),
                level::Order::FirstOpenOnly
            )
            .unwrap()
        );
        // Strictly outside tolerance (H(970) = 989 < 1000) with worse second level: accepted.
        assert!(
            level::Rule::dominates(
                &rules,
                &vals(&[970, 6]),
                &vals(&[1000, 5]),
                level::Order::FirstOpenOnly
            )
            .unwrap()
        );
        // Exact boundary (H(981) = 1000 == 1000) with worse second level: rejected.
        assert!(
            !level::Rule::dominates(
                &rules,
                &vals(&[981, 6]),
                &vals(&[1000, 5]),
                level::Order::FirstOpenOnly
            )
            .unwrap()
        );
        // Exact boundary with equal second level (strict Pareto): accepted.
        assert!(
            level::Rule::dominates(
                &rules,
                &vals(&[981, 5]),
                &vals(&[1000, 5]),
                level::Order::FirstOpenOnly
            )
            .unwrap()
        );
    }

    #[test]
    fn hold_has_no_false_overflows_on_large_integers_and_rationals() {
        assert_eq!(
            level::Rule::Tolerance {
                numerator: 1,
                denominator: 1,
            }
            .hold(value::Value::from(i128::MIN))
            .unwrap(),
            value::Value::from(0)
        );

        let big = 1_i128 << 120;
        let big_lim = level::Rule::Tolerance {
            numerator: 1_000,
            denominator: 10_000,
        }
        .hold(value::Value::from(big))
        .unwrap();
        assert_eq!(big_lim, value::Value::from(big + big / 10));

        let neg_rat = value::Value::ratio(i128::MIN, 3).unwrap();
        let neg_rat_lim = level::Rule::Tolerance {
            numerator: 1,
            denominator: 2,
        }
        .hold(neg_rat)
        .unwrap();
        assert_eq!(
            neg_rat_lim,
            value::Value::ratio(-(1_i128 << 126) - 1, 3).unwrap()
        );

        // Exercises the multi-word division path (`hi = 1, lo = 0`) where `|num| * n == 2^128` while
        // `slack = floor(2^128 / 3)` and `num + slack * 3 == i128::MAX` fits exactly in `Value`.
        let hi_lim = level::Rule::Tolerance {
            numerator: 2,
            denominator: 1,
        }
        .hold(neg_rat)
        .unwrap();
        assert_eq!(hi_lim, value::Value::ratio(i128::MAX, 3).unwrap());

        // Equivalent unreduced tolerance `1000 / 500` on `i128::MIN / 3` also avoids false overflow.
        let unreduced_lim = level::Rule::Tolerance {
            numerator: 1_000,
            denominator: 500,
        }
        .hold(neg_rat)
        .unwrap();
        assert_eq!(unreduced_lim, value::Value::ratio(i128::MAX, 3).unwrap());

        // Rational whose `slack * den` exceeds `i128::MAX` (`2^128 - 2`) while `num + slack * den`
        // fits at `i128::MAX`.
        let half_min = value::Value::ratio(i128::MIN + 1, 2).unwrap();
        let half_lim = level::Rule::Tolerance {
            numerator: 2,
            denominator: 1,
        }
        .hold(half_min)
        .unwrap();
        assert_eq!(half_lim, value::Value::ratio(i128::MAX, 2).unwrap());
    }

    #[test]
    fn dominates_is_sound_on_negative_rationals() {
        // Counterexample 1: Tolerance 1/100, cand = [-199/2, 10], base = [-496/5, 1].
        // At true v* = -100 <= -199/2, hold(-100) = -99 >= -496/5 = -99.2, so base passes.
        let r1 = [
            level::Rule::Tolerance {
                numerator: 1,
                denominator: 100,
            },
            level::Rule::Exact,
        ];
        assert!(
            !level::Rule::dominates(
                &r1,
                &[
                    value::Value::ratio(-199, 2).unwrap(),
                    value::Value::from(10)
                ],
                &[value::Value::ratio(-496, 5).unwrap(), value::Value::from(1)],
                level::Order::FirstOpenOnly,
            )
            .unwrap()
        );

        // Counterexample 2: Tolerance 2/3, integral cand = [-1, 10], rational base = [-3/4, 1].
        // At true v* = -3/2 <= -1, hold(-3/2) = -1/2 >= -3/4, so base passes.
        let r2 = [
            level::Rule::Tolerance {
                numerator: 2,
                denominator: 3,
            },
            level::Rule::Exact,
        ];
        assert!(
            !level::Rule::dominates(
                &r2,
                &[value::Value::from(-1), value::Value::from(10)],
                &[value::Value::ratio(-3, 4).unwrap(), value::Value::from(1)],
                level::Order::FirstOpenOnly,
            )
            .unwrap()
        );

        // Counterexample 3: Tolerance 2/100, cand = [-99/2, 10], base = [-197/4, 5].
        // At true v* = -50 <= -99/2, hold(-50) = -49 >= -197/4 = -49.25, so base passes.
        let r3 = [
            level::Rule::Tolerance {
                numerator: 2,
                denominator: 100,
            },
            level::Rule::Exact,
        ];
        assert!(
            !level::Rule::dominates(
                &r3,
                &[value::Value::ratio(-99, 2).unwrap(), value::Value::from(10)],
                &[value::Value::ratio(-197, 4).unwrap(), value::Value::from(5)],
                level::Order::FirstOpenOnly,
            )
            .unwrap()
        );

        // Sound negative rational dominance: upper envelope (98/100) * (-99/2) = -48.51 < -48.
        assert!(
            level::Rule::dominates(
                &r3,
                &[value::Value::ratio(-99, 2).unwrap(), value::Value::from(10)],
                &[value::Value::from(-48), value::Value::from(5)],
                level::Order::FirstOpenOnly,
            )
            .unwrap()
        );

        // Sound negative integer dominance: H(-100) = -98 < -97 (and boundary -98 rejected).
        assert!(
            level::Rule::dominates(
                &r3,
                &vals(&[-100, 10]),
                &vals(&[-97, 5]),
                level::Order::FirstOpenOnly,
            )
            .unwrap()
        );
        assert!(
            !level::Rule::dominates(
                &r3,
                &vals(&[-100, 10]),
                &vals(&[-98, 5]),
                level::Order::FirstOpenOnly,
            )
            .unwrap()
        );
    }
}
