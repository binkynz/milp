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
    /// Hold at `v + |v| * (numerator / denominator)` in exact rational arithmetic.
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
    /// Hold at `v + numerator / denominator` in exact rational arithmetic (requires
    /// `numerator >= 0` and `denominator > 0`).
    AbsoluteRatio {
        /// Non-negative absolute slack numerator.
        numerator: i128,
        /// Positive absolute slack denominator.
        denominator: i128,
    },
}

impl Rule {
    /// Returns `true` when the rule's parameters are well-formed (`denominator > 0` for
    /// [`Rule::Tolerance`], `amount >= 0` for [`Rule::Absolute`], and `numerator >= 0` with
    /// `denominator > 0` for [`Rule::AbsoluteRatio`]).
    pub fn valid(self) -> bool {
        match self {
            Rule::Exact => true,
            Rule::Tolerance { denominator, .. } => denominator > 0,
            Rule::Absolute { amount } => amount >= 0,
            Rule::AbsoluteRatio {
                numerator,
                denominator,
            } => numerator >= 0 && denominator > 0,
        }
    }

    /// Returns `true` when `hold(v)` is non-decreasing over all rationals.
    pub fn monotone(self) -> bool {
        match self {
            Rule::Exact => true,
            Rule::Absolute { amount } => amount >= 0,
            Rule::AbsoluteRatio {
                numerator,
                denominator,
            } => numerator >= 0 && denominator > 0,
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
            Rule::AbsoluteRatio {
                numerator,
                denominator,
            } if numerator >= 0 && denominator > 0 => {
                if numerator == 0 {
                    return Ok(value);
                }
                let slack = value::Value::ratio(numerator, denominator).ok_or_else(at)?;

                value.checked_add(slack).ok_or_else(at)
            }
            Rule::AbsoluteRatio { .. } => Err(at()),
            Rule::Tolerance {
                numerator,
                denominator,
            } => {
                if denominator == 0 {
                    return Err(at());
                }
                if numerator == 0 || value == value::Value::from(0) {
                    return Ok(value);
                }
                let num = i128::from(numerator);
                let den = i128::from(denominator);
                let factor_num = if value < value::Value::from(0) {
                    den - num
                } else {
                    den + num
                };
                if factor_num == 0 {
                    return Ok(value::Value::from(0));
                }
                let factor = value::Value::ratio(factor_num, den).ok_or_else(at)?;

                value.checked_mul(factor).ok_or_else(at)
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

    fn excludes(self, cand: value::Value, base: value::Value) -> bool {
        if cand >= base || !self.monotone() {
            return false;
        }
        match self {
            Rule::Exact => true,
            Rule::Absolute { .. } | Rule::AbsoluteRatio { .. } | Rule::Tolerance { .. } => {
                self.hold(cand).is_ok_and(|limit| limit < base)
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
        assert_eq!(lim, value::Value::ratio(10_251, 100).unwrap());

        let negative = value::Value::ratio(-201, 2).unwrap();
        let neg_lim = level::Rule::Tolerance {
            numerator: 2,
            denominator: 100,
        }
        .hold(negative)
        .unwrap();
        assert_eq!(neg_lim, value::Value::ratio(-9_849, 100).unwrap());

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
        assert_eq!(
            level::Rule::Tolerance {
                numerator: 3,
                denominator: 2,
            }
            .hold(value::Value::from(i128::MIN))
            .unwrap(),
            value::Value::from(1_i128 << 126)
        );

        let big = 1_i128 << 120;
        let big_lim = level::Rule::Tolerance {
            numerator: 1_000,
            denominator: 10_000,
        }
        .hold(value::Value::from(big))
        .unwrap();
        assert_eq!(big_lim, value::Value::ratio((big / 2) * 11, 5).unwrap());

        let neg_rat = value::Value::ratio(i128::MIN, 3).unwrap();
        let neg_rat_lim = level::Rule::Tolerance {
            numerator: 1,
            denominator: 2,
        }
        .hold(neg_rat)
        .unwrap();
        assert_eq!(
            neg_rat_lim,
            value::Value::ratio(-(1_i128 << 126), 3).unwrap()
        );

        // `i128::MIN / 3` with `2/1` has exact limit `+2^127 / 3`, which exceeds `i128::MAX` and
        // cleanly returns an overflow error instead of wrapping or panicking.
        assert!(
            level::Rule::Tolerance {
                numerator: 2,
                denominator: 1,
            }
            .hold(neg_rat)
            .is_err()
        );

        // Equivalent unreduced tolerance `1000 / 500` on `(i128::MIN + 1) / 2` avoids false
        // overflow and resolves cleanly to `i128::MAX / 2`.
        let half_min = value::Value::ratio(i128::MIN + 1, 2).unwrap();
        let half_lim = level::Rule::Tolerance {
            numerator: 2,
            denominator: 1,
        }
        .hold(half_min)
        .unwrap();
        assert_eq!(half_lim, value::Value::ratio(i128::MAX, 2).unwrap());

        let unreduced_lim = level::Rule::Tolerance {
            numerator: 1_000,
            denominator: 500,
        }
        .hold(half_min)
        .unwrap();
        assert_eq!(unreduced_lim, value::Value::ratio(i128::MAX, 2).unwrap());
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

    #[test]
    fn absolute_ratio_valid_monotone_hold_and_dominates() {
        let quarter = level::Rule::AbsoluteRatio {
            numerator: 1,
            denominator: 4,
        };
        let zero = level::Rule::AbsoluteRatio {
            numerator: 0,
            denominator: 7,
        };
        let bad_neg = level::Rule::AbsoluteRatio {
            numerator: -1,
            denominator: 4,
        };
        let bad_zero_den = level::Rule::AbsoluteRatio {
            numerator: 1,
            denominator: 0,
        };
        let bad_neg_den = level::Rule::AbsoluteRatio {
            numerator: 1,
            denominator: -4,
        };

        assert!(quarter.valid());
        assert!(quarter.monotone());
        assert!(zero.valid());
        assert!(zero.monotone());
        assert!(!bad_neg.valid());
        assert!(!bad_neg.monotone());
        assert!(!bad_zero_den.valid());
        assert!(!bad_zero_den.monotone());
        assert!(!bad_neg_den.valid());
        assert!(!bad_neg_den.monotone());

        assert_eq!(
            quarter.hold(value::Value::from(2)).unwrap(),
            value::Value::ratio(9, 4).unwrap()
        );
        assert_eq!(
            quarter.hold(value::Value::ratio(-3, 2).unwrap()).unwrap(),
            value::Value::ratio(-5, 4).unwrap()
        );
        assert_eq!(
            zero.hold(value::Value::ratio(5, 3).unwrap()).unwrap(),
            value::Value::ratio(5, 3).unwrap()
        );
        assert!(bad_neg.hold(value::Value::from(1)).is_err());
        assert!(bad_zero_den.hold(value::Value::from(1)).is_err());
        assert!(bad_neg_den.hold(value::Value::from(1)).is_err());
        assert!(quarter.hold(value::Value::from(i128::MAX)).is_err());

        let rules = [quarter, level::Rule::Exact];
        assert!(
            level::Rule::dominates(
                &rules,
                &[value::Value::from(2), value::Value::from(10)],
                &[value::Value::ratio(5, 2).unwrap(), value::Value::from(1)],
                level::Order::FirstOpenOnly,
            )
            .unwrap()
        );
        assert!(
            !level::Rule::dominates(
                &rules,
                &[value::Value::from(2), value::Value::from(10)],
                &[value::Value::ratio(9, 4).unwrap(), value::Value::from(1)],
                level::Order::FirstOpenOnly,
            )
            .unwrap()
        );
        assert!(
            level::Rule::dominates(
                &rules,
                &[value::Value::from(2), value::Value::from(1)],
                &[value::Value::ratio(9, 4).unwrap(), value::Value::from(1)],
                level::Order::FirstOpenOnly,
            )
            .unwrap()
        );
        assert!(
            level::Rule::dominates(
                &[bad_neg, level::Rule::Exact],
                &vals(&[1, 2]),
                &vals(&[2, 3]),
                level::Order::FirstOpenOnly,
            )
            .is_err()
        );
    }
}
