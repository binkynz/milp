//! Pivot on from a rejected optimum's basis at a lower objective exponent in rounds under one pivot allowance, keeping the rejected optimum's exact bound so a stopped retry can still report the stronger weak-duality bound.

use std::cmp::Ordering;

use milp_exact::value;

use crate::bound::certificate;
use crate::engine::tolerance;
use crate::{counter, scale, state};

// Whether this solve pivots at a lowered objective exponent. Every solve starts idle, counting
// its pivots across its continuations; the first optimum whose reduced costs fail in model units
// starts the retry, whose rounds together may spend RETRY_FLOOR pivots and one in RETRY_SHARE of
// those the solve made before it. Counts, not the engine's pivot count, so that an engine
// assembled from another's parts carries the same state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Retry {
    Idle {
        pivots: u64,
    },
    Active {
        exponent: i32,
        // The pivots the rounds made, and those they may make.
        used: u64,
        allowance: u64,
    },
}

impl Default for Retry {
    fn default() -> Retry {
        Retry::Idle { pivots: 0 }
    }
}

impl Retry {
    // The exponent in force while the retry is active.
    pub(crate) fn exponent(self) -> Option<i32> {
        match self {
            Retry::Idle { .. } => None,
            Retry::Active { exponent, .. } => Some(exponent),
        }
    }

    // A round at `exponent`; the first one sets the allowance.
    pub(crate) fn round(self, exponent: i32) -> Retry {
        match self {
            Retry::Idle { pivots } => Retry::Active {
                exponent,
                used: 0,
                allowance: tolerance::RETRY_FLOOR.saturating_add(pivots / tolerance::RETRY_SHARE),
            },
            Retry::Active {
                used, allowance, ..
            } => Retry::Active {
                exponent,
                used,
                allowance,
            },
        }
    }

    // `made` more pivots.
    pub(crate) fn pivoted(self, made: u64) -> Retry {
        match self {
            Retry::Idle { pivots } => Retry::Idle {
                pivots: pivots.saturating_add(made),
            },
            Retry::Active {
                exponent,
                used,
                allowance,
            } => Retry::Active {
                exponent,
                used: used.saturating_add(made),
                allowance,
            },
        }
    }

    // The pivots the rounds made, `made` more included.
    pub(crate) fn used(self, made: u64) -> u64 {
        match self {
            Retry::Idle { .. } => 0,
            Retry::Active { used, .. } => used.saturating_add(made),
        }
    }

    // Whether the rounds spent their allowance, `made` more pivots included.
    pub(crate) fn capped(self, made: u64) -> bool {
        match self {
            Retry::Idle { .. } => false,
            Retry::Active { allowance, .. } => self.used(made) >= allowance,
        }
    }

    // An active retry with no pivots left, for a test that must reach the cap.
    #[cfg(test)]
    pub(crate) fn spent(self) -> Retry {
        match self {
            Retry::Idle { .. } => self,
            Retry::Active { exponent, used, .. } => Retry::Active {
                exponent,
                used,
                allowance: used,
            },
        }
    }

    // A continued solve goes back to the lowered exponent its last chunk left at.
    pub(crate) fn resume(self, state: &mut state::State, counters: &mut counter::Counters) {
        if let Some(exponent) = self.exponent() {
            Retry::rescale(state, counters, exponent, Prices::Scaled);
        }
    }

    // Leaving the solve: the active objective back at the exponent its activation chose, and y
    // and d with it, exactly, so that every reader after the solve, the optimum's bound, its
    // duals and reduced costs, a deferred capture, sees the model's exponent.
    pub(crate) fn leave(self, state: &mut state::State, counters: &mut counter::Counters) {
        let activated = state.costs().activated();
        if self
            .exponent()
            .is_some_and(|exponent| exponent != activated)
        {
            Retry::rescale(state, counters, activated, Prices::Scaled);
        }
    }

    // A cutoff in the model's units, in the scaled units of the active objective as it stands.
    pub(crate) fn scaled_cutoff(state: &state::State, cutoff: Option<i64>) -> Option<f64> {
        cutoff.map(|cutoff| cutoff as f64 * scale::Scaling::power(-state.costs().exponent()))
    }

    // The active objective at 2^-exponent from whichever exponent it is at, and y and d scaled
    // with it unless they are about to be recomputed; every pass is counted.
    pub(crate) fn rescale(
        state: &mut state::State,
        counters: &mut counter::Counters,
        exponent: i32,
        prices: Prices,
    ) {
        let factor = scale::Scaling::power(state.costs().exponent().saturating_sub(exponent));
        counters.passed(state.rescale_costs(exponent));
        if prices == Prices::Scaled {
            counters.passed(state.scale_prices(factor));
        }
    }
}

// The exact bound the first rejected optimum of a solve proved, with the boxes and rows it was
// proved against. It answers only while those are the engine's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Held {
    value: value::Value,
    binding: certificate::Binding,
}

impl Held {
    pub(crate) fn new(value: value::Value, binding: certificate::Binding) -> Held {
        Held { value, binding }
    }

    // The held bound, when it was proved against `binding`.
    pub(crate) fn value(self, binding: certificate::Binding) -> Option<value::Value> {
        (self.binding == binding).then_some(self.value)
    }

    // The larger of `current` and `held`, and whether the held one gave it: a current bound
    // that ties it, or that cannot be compared exactly with it, is kept.
    pub(crate) fn better(
        current: Option<value::Value>,
        held: Option<value::Value>,
    ) -> (Option<value::Value>, bool) {
        match (current, held) {
            (_, None) => (current, false),
            (None, Some(held)) => (Some(held), true),
            (Some(current), Some(held)) => match held.compare(&current) {
                Some(Ordering::Greater) => (Some(held), true),
                _ => (Some(current), false),
            },
        }
    }
}

// What a rescale of the active objective does with y and d: scales them with the costs, or
// leaves them to the recomputation that follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Prices {
    Scaled,
    Recomputed,
}

#[cfg(test)]
mod tests {
    use milp_exact::{value, wide};

    use crate::dual::retry;
    use crate::engine::tolerance;

    #[test]
    fn an_idle_retry_lowers_nothing_and_is_never_capped() {
        let retry = retry::Retry::default().pivoted(10);

        assert_eq!(retry.exponent(), None);
        assert_eq!(retry.used(1_000_000), 0);
        assert!(!retry.capped(u64::MAX));
    }

    // The allowance is the floor and one in RETRY_SHARE of the pivots before the first round,
    // counted across continuations, and later rounds share it.
    #[test]
    fn the_rounds_share_one_allowance_set_by_the_pivots_before_the_first() {
        let before = 64 * tolerance::RETRY_SHARE;
        let retry = retry::Retry::default()
            .pivoted(before - 1)
            .pivoted(1)
            .round(20);
        let allowance = tolerance::RETRY_FLOOR + 64;

        assert_eq!(retry.exponent(), Some(20));
        assert!(!retry.capped(allowance - 1));
        assert!(retry.capped(allowance));

        let again = retry.pivoted(5).round(17);
        assert_eq!(again.exponent(), Some(17));
        assert_eq!(again.used(0), 5);
        assert!(!again.capped(allowance - 6));
        assert!(again.capped(allowance - 5));
    }

    fn value(numerator: i128, exponent: u16) -> value::Value {
        value::Value::new(wide::Wide::from_i128(numerator), exponent)
    }

    // The held bound gives the answer only where it is strictly the larger, or the only one; a tie
    // keeps the current bound, whose multipliers stand behind it.
    #[test]
    fn the_held_bound_wins_only_where_it_is_strictly_larger() {
        let (lower, higher) = (value(-669, 0), value(-1337, 1));

        assert_eq!(retry::Held::better(Some(lower), None), (Some(lower), false));
        assert_eq!(retry::Held::better(None, None), (None, false));
        assert_eq!(retry::Held::better(None, Some(lower)), (Some(lower), true));
        assert_eq!(
            retry::Held::better(Some(lower), Some(higher)),
            (Some(higher), true)
        );
        assert_eq!(
            retry::Held::better(Some(higher), Some(lower)),
            (Some(higher), false)
        );
        assert_eq!(
            retry::Held::better(Some(value(-1338, 1)), Some(lower)),
            (Some(value(-1338, 1)), false)
        );
    }
}
