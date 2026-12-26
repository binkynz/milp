//! Pauses of the opening LP burst ahead of the parallel root rounds while no incumbent exists.

use milp_exact::number;

use super::super::budgets;

/// Opening LP work (in ticks) after which the burst reports its first certified bound.
const FIRST_PAUSE_TICKS: u64 = budgets::ROUNDS_START_TICKS / 2;

/// Cumulative opening LP work (in ticks) at each pause.
const PAUSE_TICKS: [u64; 3] = [
    FIRST_PAUSE_TICKS,
    budgets::ROUNDS_START_TICKS,
    budgets::SINGLE_THREAD_BURST_TICKS,
];

/// Most pauses the burst goes on from: it ends at the last mark at the latest.
pub(super) const MAX_PAUSES: usize = PAUSE_TICKS.len() - 1;

/// Extends the opening LP past [`budgets::ROUNDS_START_TICKS`] only while its
/// certified bound still rises.
///
/// A stalled bound leaves the rest of the budget to the heuristics that wait behind the LP. The
/// decision reads bounds at fixed work marks and never the remaining budget, so every work limit
/// that reaches a mark takes the same path.
#[derive(Debug, Default)]
pub(super) struct ProgressPauses {
    paused_at: Vec<Option<number::Rational>>,
}

impl ProgressPauses {
    /// Cumulative work cap up to the first pause.
    pub(super) fn first_cap_sub_ticks() -> u64 {
        budgets::ticks(FIRST_PAUSE_TICKS)
    }

    /// Records the best certified `bound` at a pause and returns the work left up to the next
    /// one, or `None` when the burst ends here. `spent_sub_ticks` counts from the burst's start.
    pub(super) fn resume_sub_ticks(
        &mut self,
        bound: Option<&number::Rational>,
        spent_sub_ticks: u64,
    ) -> Option<u64> {
        // The bound at the first pause has nothing to be compared with.
        let rising = match (self.paused_at.last(), bound) {
            (Some(Some(before)), Some(now)) => now > before,
            (Some(Some(_)), None) => false,
            _ => true,
        };
        self.paused_at.push(bound.cloned());
        let next_ticks = PAUSE_TICKS.get(self.paused_at.len()).copied()?;
        let left = budgets::ticks(next_ticks).saturating_sub(spent_sub_ticks);
        (rising && left > 0).then_some(left)
    }
}

#[cfg(test)]
mod tests {
    use milp_exact::number;

    use crate::par_root::budgets;

    /// Work left after the pauses at 1,024 and 2,048 ticks for the bounds seen there.
    fn after_two_pauses(first: Option<i64>, second: Option<i64>) -> Option<u64> {
        let mut pauses = super::ProgressPauses::default();
        let first = first.map(number::Rational::from);
        let second = second.map(number::Rational::from);
        let half = super::ProgressPauses::first_cap_sub_ticks();
        assert_eq!(
            pauses.resume_sub_ticks(first.as_ref(), half),
            Some(budgets::ticks(budgets::ROUNDS_START_TICKS) - half)
        );
        pauses.resume_sub_ticks(second.as_ref(), budgets::ticks(budgets::ROUNDS_START_TICKS))
    }

    #[test]
    fn opening_lp_goes_on_past_the_threshold_only_while_its_bound_rises() {
        let extension = budgets::ticks(budgets::SINGLE_THREAD_BURST_TICKS)
            - budgets::ticks(budgets::ROUNDS_START_TICKS);
        assert_eq!(after_two_pauses(Some(-30), Some(-29)), Some(extension));
        assert_eq!(after_two_pauses(None, Some(-30)), Some(extension));
        assert_eq!(after_two_pauses(None, None), Some(extension));
        assert_eq!(after_two_pauses(Some(-30), Some(-30)), None);
        assert_eq!(after_two_pauses(Some(-30), None), None);
    }

    #[test]
    fn opening_lp_ends_at_the_last_pause_and_never_resumes_with_an_empty_cap() {
        let bound = |v: i64| number::Rational::from(v);
        let mut pauses = super::ProgressPauses::default();
        for (idx, ticks) in super::PAUSE_TICKS.into_iter().enumerate() {
            let next = pauses.resume_sub_ticks(
                Some(&bound(i64::try_from(idx).expect("small"))),
                budgets::ticks(ticks),
            );
            assert_eq!(next.is_some(), idx + 1 < super::PAUSE_TICKS.len());
        }

        let mut overrun = super::ProgressPauses::default();
        assert_eq!(
            overrun.resume_sub_ticks(Some(&bound(0)), budgets::ticks(budgets::ROUNDS_START_TICKS)),
            None
        );
    }

    // However fast the bound rises, the burst goes on from `MAX_PAUSES` pauses and no more.
    #[test]
    fn a_rising_bound_goes_on_from_the_allowed_pauses_only() {
        let mut pauses = super::ProgressPauses::default();
        let resumed = (0_i64..10)
            .take_while(|&bound| {
                let bound = number::Rational::from(bound);
                pauses.resume_sub_ticks(Some(&bound), 0).is_some()
            })
            .count();
        assert_eq!(resumed, super::MAX_PAUSES);
    }
}
