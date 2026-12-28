//! Work reserve policies typed strictly over [`Work`].

use std::num::NonZeroU64;

use super::Work;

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
