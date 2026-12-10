//! Linear objectives, optimization senses, lexicographic levels, checked hold rules, and level
//! views.

use std::num::NonZeroU32;

use num_bigint::BigInt;
use num_traits::{Signed as _, ToPrimitive as _};
use thiserror::Error;

use crate::problem::{column, constraint, scalar, value};
use crate::space::validity;
use crate::{index, invariant};

/// Optimization direction of a problem objective.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Sense {
    /// Minimize `c^T x + offset`.
    Minimize,
    /// Maximize `c^T x + offset`.
    Maximize,
}

impl Sense {
    /// Returns `true` when minimizing.
    pub const fn is_minimize(self) -> bool {
        matches!(self, Sense::Minimize)
    }

    /// Returns `true` when maximizing.
    pub const fn is_maximize(self) -> bool {
        matches!(self, Sense::Maximize)
    }

    /// Returns `"minimize"` or `"maximize"`.
    pub const fn name(self) -> &'static str {
        match self {
            Sense::Minimize => "minimize",
            Sense::Maximize => "maximize",
        }
    }
}

/// One linear objective's minimized cost terms.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Objective {
    terms: Vec<(column::Id, i64)>,
}

impl Objective {
    /// Creates an objective from canonical minimized `(column::Id, i64)` cost terms.
    pub fn new(terms: Vec<(column::Id, i64)>) -> Objective {
        Objective { terms }
    }

    /// Returns the objective's cost terms.
    pub fn terms(&self) -> &[(column::Id, i64)] {
        &self.terms
    }
}

/// Collection of a problem's linear [`Objective`]s and ordered lexicographic [`Level`]s.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Objectives {
    objectives: Vec<Objective>,
    levels: Vec<Level>,
}

impl Objectives {
    /// Builds an objectives-and-levels store.
    pub fn new(objectives: Vec<Objective>, levels: Vec<Level>) -> Objectives {
        Objectives { objectives, levels }
    }

    /// Returns all objectives in canonical [`ObjectiveId`] order.
    pub fn objectives(&self) -> &[Objective] {
        &self.objectives
    }

    /// Looks up an objective by its [`ObjectiveId`].
    pub fn objective(&self, id: ObjectiveId) -> Option<&Objective> {
        self.objectives.get(id.slot())
    }

    /// Iterates over all `(LevelId, &Level)` pairs in lexicographic priority order.
    pub fn levels(&self) -> impl Iterator<Item = (LevelId, &Level)> + '_ {
        (0_u32..)
            .zip(&self.levels)
            .map(|(slot, level)| (LevelId::new(slot), level))
    }

    /// Looks up a level by its [`LevelId`].
    pub fn level(&self, id: LevelId) -> Option<&Level> {
        self.levels.get(id.slot())
    }
}

/// Dense objective identifier assigned in insertion order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObjectiveId(u32);

impl ObjectiveId {
    /// Wraps a zero-based objective slot index.
    pub const fn new(slot: u32) -> ObjectiveId {
        ObjectiveId(slot)
    }

    /// Returns the raw `u32` slot index.
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Returns the slot index as `usize` for slice lookup.
    pub fn slot(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

impl index::Key for ObjectiveId {
    fn slot(self) -> usize {
        ObjectiveId::slot(self)
    }

    fn from_slot(slot: u32) -> Self {
        ObjectiveId::new(slot)
    }
}

/// Dense identifier for a lexicographic level in priority order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LevelId(u32);

impl LevelId {
    /// Wraps a zero-based level slot index.
    pub const fn new(slot: u32) -> LevelId {
        LevelId(slot)
    }

    /// Returns the raw `u32` slot index.
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Returns the slot index as `usize` for slice lookup.
    pub fn slot(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

impl index::Key for LevelId {
    fn slot(self) -> usize {
        LevelId::slot(self)
    }

    fn from_slot(slot: u32) -> Self {
        LevelId::new(slot)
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

/// Reduced exact ratio in `[0, 1]` used for relative hold tolerances and configuration bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ratio {
    numerator: u32,
    denominator: NonZeroU32,
}

impl Ratio {
    /// Exact ratio `0/1`.
    pub const ZERO: Ratio = Ratio {
        numerator: 0,
        denominator: NonZeroU32::MIN,
    };

    /// Exact ratio `1/1`.
    pub const ONE: Ratio = Ratio {
        numerator: 1,
        denominator: NonZeroU32::MIN,
    };

    /// Constructs a reduced ratio `numerator / denominator`.
    ///
    /// Fails with [`HoldRuleError::ZeroDenominator`] if `denominator == 0`, or
    /// [`HoldRuleError::RatioAboveOne`] if `numerator > denominator`.
    pub const fn new(numerator: u32, denominator: u32) -> Result<Ratio, HoldRuleError> {
        let Some(nonzero) = NonZeroU32::new(denominator) else {
            return Err(HoldRuleError::ZeroDenominator);
        };
        if numerator > denominator {
            return Err(HoldRuleError::RatioAboveOne {
                numerator,
                denominator,
            });
        }

        let divisor = Ratio::gcd(numerator, nonzero.get());
        let reduced = match NonZeroU32::new(nonzero.get() / divisor) {
            Some(v) => v,
            None => nonzero,
        };

        Ok(Ratio {
            numerator: numerator / divisor,
            denominator: reduced,
        })
    }

    /// Returns the reduced numerator.
    pub const fn numerator(self) -> u32 {
        self.numerator
    }

    /// Returns the reduced positive denominator.
    pub const fn denominator(self) -> NonZeroU32 {
        self.denominator
    }

    /// Floating-point approximation for steering only; never used for exact decisions.
    pub fn approximate(self) -> f64 {
        f64::from(self.numerator) / f64::from(self.denominator.get())
    }

    const fn gcd(mut left: u32, mut right: u32) -> u32 {
        while right != 0 {
            let rem = left % right;
            left = right;
            right = rem;
        }
        if left == 0 { 1 } else { left }
    }
}

/// Validated non-negative exact slack amount (`>= 0`) for [`HoldRule::Absolute`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Slack(value::Value);

impl Slack {
    /// Zero slack (`0`).
    pub const ZERO: Slack = Slack(value::Value::ZERO);

    /// Validates that `value >= 0`.
    pub fn new(value: value::Value) -> Result<Slack, HoldRuleError> {
        if value < value::Value::ZERO {
            return Err(HoldRuleError::NegativeSlack);
        }

        Ok(Slack(value))
    }

    /// Validates a non-negative integer slack amount.
    pub fn from_i128(amount: i128) -> Result<Slack, HoldRuleError> {
        if amount < 0 {
            return Err(HoldRuleError::NegativeSlack);
        }

        Ok(Slack(value::Value::from(amount)))
    }

    /// Validates a non-negative [`scalar::Scalar`] slack amount fitting in `i128 / i128`.
    pub fn from_scalar<T: scalar::Scalar>(amount: T) -> Result<Slack, HoldRuleError> {
        let rat = scalar::into_scalar_value(amount).into_rational();
        let (numer, denom) = match rat.as_ratio_i128() {
            Some(parts) => parts,
            None => {
                let big = rat.into_big_rational();
                if big.is_negative() {
                    return Err(HoldRuleError::NegativeSlack);
                }
                let n = BigInt::to_i128(big.numer()).ok_or(HoldRuleError::Overflow)?;
                let d = BigInt::to_i128(big.denom()).ok_or(HoldRuleError::Overflow)?;
                (n, d)
            }
        };
        if numer < 0 {
            return Err(HoldRuleError::NegativeSlack);
        }
        let val = value::Value::ratio(numer, denom).ok_or(HoldRuleError::Overflow)?;

        Ok(Slack(val))
    }

    /// Returns the underlying exact non-negative [`value::Value`].
    pub const fn value(self) -> value::Value {
        self.0
    }
}

/// Exact rule computing how a solved level's optimal value is held during later levels.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HoldRule {
    /// Hold strictly at the proved value `v`.
    Exact,
    /// Hold at `v + slack` (`slack >= 0`).
    Absolute(Slack),
    /// Hold at `v + |v| * ratio` (`0 <= ratio <= 1`).
    Relative(Ratio),
}

impl HoldRule {
    /// Strict exact hold (`HoldRule::Exact`).
    pub const fn exact() -> HoldRule {
        HoldRule::Exact
    }

    /// Constructs a checked non-negative absolute hold tolerance from a [`value::Value`].
    pub fn absolute(amount: value::Value) -> Result<HoldRule, HoldRuleError> {
        Ok(HoldRule::Absolute(Slack::new(amount)?))
    }

    /// Constructs a checked non-negative integer absolute hold tolerance.
    pub fn absolute_i128(amount: i128) -> Result<HoldRule, HoldRuleError> {
        Ok(HoldRule::Absolute(Slack::from_i128(amount)?))
    }

    /// Constructs a checked non-negative absolute hold tolerance from any [`scalar::Scalar`].
    pub fn absolute_scalar<T: scalar::Scalar>(amount: T) -> Result<HoldRule, HoldRuleError> {
        Ok(HoldRule::Absolute(Slack::from_scalar(amount)?))
    }

    /// Constructs a checked relative hold tolerance `numerator / denominator` in `[0, 1]`.
    pub const fn relative(numerator: u32, denominator: u32) -> Result<HoldRule, HoldRuleError> {
        match Ratio::new(numerator, denominator) {
            Ok(ratio) => Ok(HoldRule::Relative(ratio)),
            Err(err) => Err(err),
        }
    }

    /// Computes the exact upper hold limit for minimized level value `value`.
    ///
    /// Fails with [`invariant::Error`] on `i128` overflow.
    pub fn hold(self, value: value::Value) -> Result<value::Value, invariant::Error> {
        let at = || invariant::Error::new(&"objective::hold_rule::hold");

        match self {
            HoldRule::Exact => Ok(value),
            HoldRule::Absolute(slack) => value.checked_add(slack.value()).ok_or_else(at),
            HoldRule::Relative(ratio) => {
                let numerator = ratio.numerator();
                let denominator = ratio.denominator().get();
                if numerator == 0 || value == value::Value::ZERO {
                    return Ok(value);
                }
                let num = i128::from(numerator);
                let den = i128::from(denominator);
                let factor_num = if value < value::Value::ZERO {
                    den - num
                } else {
                    den + num
                };
                if factor_num == 0 {
                    return Ok(value::Value::ZERO);
                }
                let factor = value::Value::ratio(factor_num, den).ok_or_else(at)?;

                value.checked_mul(factor).ok_or_else(at)
            }
        }
    }

    /// Returns whether `cand` universally dominates `base` across an open level suffix under
    /// `rules` and `order`.
    ///
    /// Fails with [`invariant::Error`] if slice lengths mismatch.
    pub fn dominates(
        rules: &[HoldRule],
        cand: &[value::Value],
        base: &[value::Value],
        order: Order,
    ) -> Result<bool, invariant::Error> {
        let at = || invariant::Error::new(&"objective::hold_rule::dominates");
        if rules.len() != cand.len() || cand.len() != base.len() {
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
        if cand >= base {
            return false;
        }
        match self {
            HoldRule::Exact => true,
            HoldRule::Absolute(_) | HoldRule::Relative(_) => {
                self.hold(cand).is_ok_and(|limit| limit < base)
            }
        }
    }
}

/// Errors returned when constructing checked [`HoldRule`] or [`Ratio`] values.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum HoldRuleError {
    /// Relative tolerance denominator was zero.
    #[error("relative hold tolerance denominator is zero")]
    ZeroDenominator,
    /// Relative tolerance exceeded `1/1`.
    #[error("relative hold tolerance {numerator}/{denominator} exceeds 1/1")]
    RatioAboveOne {
        /// Supplied numerator.
        numerator: u32,
        /// Supplied denominator.
        denominator: u32,
    },
    /// Absolute slack was strictly negative.
    #[error("absolute hold slack cannot be negative")]
    NegativeSlack,
    /// Exact rational slack exceeded `i128` fraction limits.
    #[error("absolute hold slack exceeded exact i128 fraction limits")]
    Overflow,
}

/// Out-of-hold suffix comparison semantics used by [`HoldRule::dominates`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Order {
    /// Apply the hold exclusion shortcut only at the first open level.
    FirstOpenOnly,
    /// Rank solutions failing the same earliest hold lexicographically on the suffix.
    PureLexOutOfHold,
}

/// One level in a lexicographic objective hierarchy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Level {
    objective: ObjectiveId,
    offset: i128,
    grid: Option<i128>,
    rule: HoldRule,
    row: Option<constraint::Id>,
    position: Position,
}

impl Level {
    /// Creates a level minimizing `objective + offset`, with optional integrality `grid`,
    /// hold `rule`, optional holding `row`, and [`Position`].
    pub const fn new(
        objective: ObjectiveId,
        offset: i128,
        grid: Option<i128>,
        rule: HoldRule,
        row: Option<constraint::Id>,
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
    pub const fn objective(&self) -> ObjectiveId {
        self.objective
    }

    /// Returns the constant integer offset added to the linear objective.
    pub const fn offset(&self) -> i128 {
        self.offset
    }

    /// Returns the objective grid step, or `None` when objective values are not constrained to an
    /// integer lattice.
    pub const fn grid(&self) -> Option<i128> {
        self.grid
    }

    /// Returns how this level is held once solved.
    pub const fn rule(&self) -> HoldRule {
        self.rule
    }

    /// Returns the problem constraint that enforces this level's hold, if one exists.
    pub const fn row(&self) -> Option<constraint::Id> {
        self.row
    }

    /// Returns whether this level is followed by later levels or is the last level.
    pub const fn position(&self) -> Position {
        self.position
    }
}

/// Read-only identity and position of the active lexicographic level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct View {
    id: LevelId,
    position: Position,
}

impl View {
    /// Creates a level view for `id` and `position`.
    pub const fn new(id: LevelId, position: Position) -> View {
        View { id, position }
    }

    /// Returns the level identifier.
    pub const fn id(&self) -> LevelId {
        self.id
    }

    /// Returns whether this level is [`Position::Earlier`] or [`Position::Last`].
    pub const fn position(&self) -> Position {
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
