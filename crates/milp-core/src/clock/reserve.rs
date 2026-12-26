//! Work a frame holds back for the check or completion it ends with.

/// How much of a frame's budget is held back to verify or complete what its search finds.
///
/// The reserve is `max(total / floor_parts, min(need, total / cap_parts))`. A policy is a constant
/// of its caller, and both the total and the need are the caller's planning figures, so a reserve
/// never depends on the remaining global work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReservePolicy {
    floor_parts: Option<u64>,
    cap_parts: Option<u64>,
}

impl ReservePolicy {
    /// Holds back exactly the need.
    pub const NEED: ReservePolicy = ReservePolicy {
        floor_parts: None,
        cap_parts: None,
    };

    /// Holds back at least one part in `parts` of the total, whatever the need.
    #[must_use]
    pub const fn at_least_one_in(self, parts: u64) -> ReservePolicy {
        ReservePolicy {
            floor_parts: Some(parts),
            ..self
        }
    }

    /// Meets the need up to one part in `parts` of the total.
    #[must_use]
    pub const fn at_most_one_in(self, parts: u64) -> ReservePolicy {
        ReservePolicy {
            cap_parts: Some(parts),
            ..self
        }
    }

    /// The part of `total` held back when verifying takes `need`.
    pub fn reserve_for_verify(self, total: u64, need: u64) -> u64 {
        let share = |parts: Option<u64>| parts.and_then(|parts| total.checked_div(parts));
        let met = share(self.cap_parts).map_or(need, |cap| need.min(cap));

        share(self.floor_parts).map_or(met, |floor| met.max(floor))
    }

    /// Splits `total` into the search's share, at least one, and the reserve.
    pub fn split(self, total: u64, need: u64) -> (u64, u64) {
        let reserve = self.reserve_for_verify(total, need);

        (total.saturating_sub(reserve).max(1), reserve)
    }
}

#[cfg(test)]
mod tests {
    use crate::clock::ReservePolicy;

    const TOTALS: [u64; 7] = [0, 1, 7, 8, 1_000, 1 << 40, u64::MAX];
    const NEEDS: [u64; 5] = [0, 1, 100, 1 << 30, u64::MAX];

    #[test]
    fn the_reserve_meets_the_need_between_its_floor_and_its_cap() {
        let both = ReservePolicy::NEED.at_least_one_in(4).at_most_one_in(2);
        let capped = ReservePolicy::NEED.at_most_one_in(8);
        for total in TOTALS {
            for need in NEEDS {
                assert_eq!(
                    both.reserve_for_verify(total, need),
                    (total / 4).max(need.min(total / 2))
                );
                assert_eq!(capped.reserve_for_verify(total, need), need.min(total / 8));
                assert_eq!(ReservePolicy::NEED.reserve_for_verify(total, need), need);
            }
        }
    }

    #[test]
    fn a_split_leaves_the_search_something_and_hands_out_no_more_than_the_total() {
        let policy = ReservePolicy::NEED.at_least_one_in(4).at_most_one_in(2);
        for total in TOTALS.into_iter().filter(|&total| total > 0) {
            for need in NEEDS {
                let (search, reserve) = policy.split(total, need);
                assert!(search > 0);
                assert_eq!(search + reserve, total);
            }
        }
        assert_eq!(policy.split(0, 5), (1, 0));
    }
}
