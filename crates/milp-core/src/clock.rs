//! Deterministic work units, 12-family pricing, sans-IO [`ClockStack`], RAII guards,
//! cooperative cancellation, and global delta aggregation.
//!
//! All solver effort is accounted in five zero-cost `#[repr(transparent)]` dimensional
//! newtypes — [`Work`], [`WorkMark`], [`Ops`], [`BudgetCap`], and [`StopCap`] — with exact
//! binary shifts (`1_024` raw units per [`Work::from_units`], `1_048_576` raw units per
//! [`Work::from_ticks`]) and zero decimal rounding inflation.
//!
//! Frame caps separate two roles at the type level:
//! - [`BudgetGuard`] carries a planning [`BudgetCap`] and exposes [`BudgetGuard::remaining`].
//! - [`StopGuard`] carries an outer [`StopCap`] (which may derive from a global limit) and
//!   exposes only [`StopGuard::is_stopped`] and [`StopGuard::spent`], enforcing prefix
//!   invariance at compile time.
//! - [`DummyGuard`] isolates speculative bookkeeping onto a throwaway lane so the active
//!   lane is restored bit-for-bit on drop.

mod control;
mod family;
mod global;
mod stack;

use std::fmt;

pub use self::control::{ChildLimits, RunControl, RunLimits, StopKind, Tallies};
pub use self::family::{
    CounterFamily, FamilyWeights, NODE_BASE_OPS, SIMPLEX_PIVOT_OPS, UnweightedStats,
};
pub use self::global::{CancelToken, CheckOutcome, StopReason};
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical type name required at crate::clock"
)]
pub use self::global::{ClockDelta, DetClock, GlobalClock};
pub use self::stack::{BudgetGuard, DummyGuard, StopGuard};
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical type name required at crate::clock"
)]
pub use self::stack::{ClockStack, ClockView};
use crate::units::{PerMille, Ppm};

/// Optional monotonic [`WorkMark`] deadline supporting tightening and remaining queries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Deadline(Option<WorkMark>);

impl Deadline {
    /// No deadline.
    pub const NONE: Deadline = Deadline(None);

    /// Constructs a deadline at `mark`.
    #[must_use]
    pub const fn at(mark: WorkMark) -> Deadline {
        Deadline(Some(mark))
    }

    /// Wraps an optional deadline mark.
    #[must_use]
    pub const fn from_option(mark: Option<WorkMark>) -> Deadline {
        Deadline(mark)
    }

    /// Returns the underlying deadline mark, if any.
    #[must_use]
    pub const fn get(self) -> Option<WorkMark> {
        self.0
    }

    /// Returns the earlier of `self` and `other`.
    #[must_use]
    pub fn tighten(self, other: Deadline) -> Deadline {
        match (self.0, other.0) {
            (Some(a), Some(b)) => Deadline(Some(a.min(b))),
            (a, b) => Deadline(a.or(b)),
        }
    }

    /// Returns `true` when this deadline is set and `now >= deadline`.
    #[must_use]
    pub fn is_reached(self, now: WorkMark) -> bool {
        self.0.is_some_and(|mark| now >= mark)
    }

    /// Returns remaining [`Work`] until this deadline, or `None` when unbounded.
    #[must_use]
    pub fn remaining(self, now: WorkMark) -> Option<Work> {
        self.0.map(|mark| mark.saturating_since(now))
    }
}

/// Exact deterministic work amount in fixed-point raw units.
///
/// Binary unit conversions are exact:
/// - `1` user-facing unit = `1_024` raw units (`2^10`).
/// - `1` coarse tick = `1_048_576` raw units (`2^20`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Work(u64);

impl Work {
    /// Zero work.
    pub const ZERO: Work = Work(0);

    /// Maximum representable work (`u64::MAX`).
    pub const MAX: Work = Work(u64::MAX);

    /// Shift converting user-facing work units to raw [`Work`] (`1 << 10 = 1_024`).
    pub const UNITS_SHIFT: u32 = 10;

    /// Raw [`Work`] per user-facing work unit (`1_024`).
    pub const UNITS_SCALE: u64 = 1_u64 << Work::UNITS_SHIFT;

    /// Shift converting coarse work ticks to raw [`Work`] (`1 << 20 = 1_048_576`).
    pub const TICKS_SHIFT: u32 = 20;

    /// Raw [`Work`] per coarse work tick (`1_048_576`).
    pub const TICKS_SCALE: u64 = 1_u64 << Work::TICKS_SHIFT;

    /// Wraps a raw `u64` work count.
    #[must_use]
    pub const fn new(raw: u64) -> Work {
        Work(raw)
    }

    /// Returns the raw `u64` work count.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Converts user-facing work units to raw [`Work`] (`units * 1_024`, saturating).
    #[must_use]
    pub const fn from_units(units: u64) -> Work {
        Work(units.saturating_mul(Work::UNITS_SCALE))
    }

    /// Converts coarse work ticks to raw [`Work`] (`ticks * 1_048_576`, saturating).
    #[must_use]
    pub const fn from_ticks(ticks: u64) -> Work {
        Work(ticks.saturating_mul(Work::TICKS_SCALE))
    }

    /// Returns the floor of this work amount in user-facing units (`raw >> 10`).
    #[must_use]
    pub const fn to_units(self) -> u64 {
        self.0 >> Work::UNITS_SHIFT
    }

    /// Returns the floor of this work amount in coarse ticks (`raw >> 20`).
    #[must_use]
    pub const fn to_ticks(self) -> u64 {
        self.0 >> Work::TICKS_SHIFT
    }

    /// Returns `true` when this work amount is zero.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    /// Saturating addition.
    #[must_use]
    pub const fn saturating_add(self, rhs: Work) -> Work {
        Work(self.0.saturating_add(rhs.0))
    }

    /// Saturating subtraction.
    #[must_use]
    pub const fn saturating_sub(self, rhs: Work) -> Work {
        Work(self.0.saturating_sub(rhs.0))
    }

    /// Scales this work amount by `factor` using overflow-safe `u128` arithmetic.
    #[must_use]
    pub fn scale(self, factor: PerMille) -> Work {
        Work(factor.scale_u64(self.0))
    }

    /// Scales this work amount by `factor` in parts per million using overflow-safe `u128` math.
    #[must_use]
    pub fn scale_ppm(self, factor: Ppm) -> Work {
        Work(factor.scale_u64(self.0))
    }

    /// Divides by `divisor`, returning `None` when `divisor == 0`.
    #[must_use]
    pub const fn checked_div(self, divisor: u64) -> Option<Work> {
        match self.0.checked_div(divisor) {
            Some(value) => Some(Work(value)),
            None => None,
        }
    }
}

impl fmt::Display for Work {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// Monotonic timestamp snapshot of accumulated deterministic [`Work`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct WorkMark(u64);

impl WorkMark {
    /// Origin timestamp (`0`).
    pub const ZERO: WorkMark = WorkMark(0);

    /// Wraps a raw `u64` timestamp.
    #[must_use]
    pub const fn new(raw: u64) -> WorkMark {
        WorkMark(raw)
    }

    /// Returns the raw `u64` timestamp.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns the elapsed [`Work`] since `earlier`, saturating at [`Work::ZERO`].
    #[must_use]
    pub const fn saturating_since(self, earlier: WorkMark) -> Work {
        Work(self.0.saturating_sub(earlier.0))
    }

    /// Advances this mark by `delta`, saturating at `u64::MAX`.
    #[must_use]
    pub const fn saturating_add(self, delta: Work) -> WorkMark {
        WorkMark(self.0.saturating_add(delta.get()))
    }
}

impl fmt::Display for WorkMark {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "@{}", self.0)
    }
}

/// Fine-grained unweighted operation count rolled up into [`Work`] via [`FamilyWeights`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Ops(u64);

impl Ops {
    /// Zero operations.
    pub const ZERO: Ops = Ops(0);

    /// Wraps a raw `u64` operation count.
    #[must_use]
    pub const fn new(count: u64) -> Ops {
        Ops(count)
    }

    /// Returns the raw `u64` operation count.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns `true` when zero operations are represented.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    /// Saturating addition.
    #[must_use]
    pub const fn saturating_add(self, rhs: Ops) -> Ops {
        Ops(self.0.saturating_add(rhs.0))
    }

    /// Saturating subtraction.
    #[must_use]
    pub const fn saturating_sub(self, rhs: Ops) -> Ops {
        Ops(self.0.saturating_sub(rhs.0))
    }
}

impl fmt::Display for Ops {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// Planning budget cap derived solely from model, policy, or committed work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct BudgetCap(Work);

impl BudgetCap {
    /// Zero planning budget.
    pub const ZERO: BudgetCap = BudgetCap(Work::ZERO);

    /// Wraps a planning budget expressed as [`Work`].
    #[must_use]
    pub const fn new(work: Work) -> BudgetCap {
        BudgetCap(work)
    }

    /// Returns the capped [`Work`] amount.
    #[must_use]
    pub const fn get(self) -> Work {
        self.0
    }
}

/// Hard stop cap that may depend on an outer or global work limit.
///
/// Enforced strictly as a cooperative stop condition; never exposed as a remaining budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct StopCap(Work);

impl StopCap {
    /// Zero stop cap (immediately stopped).
    pub const ZERO: StopCap = StopCap(Work::ZERO);

    /// Wraps a hard stop expressed as [`Work`].
    #[must_use]
    pub const fn new(work: Work) -> StopCap {
        StopCap(work)
    }

    /// Returns the capped [`Work`] amount.
    #[must_use]
    pub const fn get(self) -> Work {
        self.0
    }
}

use std::num::NonZeroU64;

/// Portion of a frame's planning [`Work`] held back to verify or finish its result.
///
/// The reserve is `max(total / floor_parts, min(need, total / cap_parts))`. Because a
/// policy depends only on planning figures, it never observes remaining global work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReservePolicy {
    floor_parts: Option<NonZeroU64>,
    cap_parts: Option<NonZeroU64>,
}

impl ReservePolicy {
    /// Holds back exactly the requested need.
    pub const NEED: ReservePolicy = ReservePolicy {
        floor_parts: None,
        cap_parts: None,
    };

    /// Holds back at least `total / parts`, regardless of need (`0` disables the floor).
    #[must_use]
    pub const fn at_least_one_in(self, parts: u64) -> ReservePolicy {
        ReservePolicy {
            floor_parts: NonZeroU64::new(parts),
            ..self
        }
    }

    /// Caps the reserve at `total / parts` (`0` disables the cap).
    #[must_use]
    pub const fn at_most_one_in(self, parts: u64) -> ReservePolicy {
        ReservePolicy {
            cap_parts: NonZeroU64::new(parts),
            ..self
        }
    }

    /// Computes the reserved [`Work`] from `total` when completion requires `need`.
    #[must_use]
    pub fn reserve_for(self, total: Work, need: Work) -> Work {
        let share = |parts: Option<NonZeroU64>| parts.and_then(|p| total.checked_div(p.get()));
        let met = share(self.cap_parts).map_or(need, |cap| need.min(cap));
        share(self.floor_parts).map_or(met, |floor| met.max(floor))
    }

    /// Splits `total` into `(search_share, reserve)`.
    ///
    /// For any `total > Work::ZERO`, guarantees `search_share >= Work::new(1)` and
    /// `search_share + reserve == total`. For `total == Work::ZERO`, returns
    /// `(Work::ZERO, Work::ZERO)`.
    #[must_use]
    pub fn split(self, total: Work, need: Work) -> (Work, Work) {
        if total.is_zero() {
            return (Work::ZERO, Work::ZERO);
        }
        let max_reserve = total.saturating_sub(Work::new(1));
        let reserve = self.reserve_for(total, need).min(max_reserve);
        (total.saturating_sub(reserve), reserve)
    }
}
