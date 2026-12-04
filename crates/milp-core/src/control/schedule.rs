//! Multi-level budget splitting, stall detection, run-on, and rerun scheduling policies.

use crate::control::work;
use crate::model::ratio;

/// Level-scheduling policy for sharing a job's deterministic budget across levels and passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    /// How the job's budget is split across remaining levels.
    pub levels: Levels,
    /// When an earlier level stops because its gap stopped closing.
    pub stall: Stall,
    /// When a level's run-on past its share is refused or stopped due to stall.
    pub run_on: Stall,
    /// How a level reruns on components still without an incumbent.
    pub again: Again,
    /// Total allowance for passes that run past every level's share.
    pub past: Past,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            levels: Levels::Even,
            stall: Stall::Off,
            run_on: Stall::Off,
            again: Again::Whole,
            past: Past::Unbounded,
        }
    }
}

/// Policy for rerunning a level on components that finished their first share without an incumbent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Again {
    /// Each rerun pass receives all remaining room in the level.
    #[default]
    Whole,
    /// Each rerun pass takes at most the given share of the level's share and stops once a pass
    /// makes no observable progress.
    Moving(ratio::Ratio),
    /// Try construction first and keep a point immediately if it meets the component's bound.
    Closing,
    /// Like [`Again::Closing`], applied only on the last level.
    ClosingLast,
    /// Like [`Again::Closing`], but on earlier levels hold a closing construction point back and
    /// rerun for at most the given share of the level's share past the trial.
    ClosingKept(ratio::Ratio),
    /// Like [`Again::Closing`], but on an earlier level that construction closes, retry
    /// construction with ties ordered by the next level's objective.
    ClosingTied,
}

impl Again {
    /// Returns the work budget for one rerun pass given remaining room `left` and level `share`.
    pub fn budget(self, left: work::Units, share: work::Units) -> work::Units {
        match self {
            Again::Whole
            | Again::Closing
            | Again::ClosingLast
            | Again::ClosingKept(_)
            | Again::ClosingTied => left,
            Again::Moving(part) => left.min(
                share
                    .portion(
                        u64::from(part.numerator()),
                        u64::from(part.denominator().get()),
                    )
                    .max(work::Units::new(1)),
            ),
        }
    }

    /// Returns `true` when reruns stop after a pass that made no progress.
    pub fn moving(self) -> bool {
        matches!(self, Again::Moving(_))
    }

    /// Returns `true` for any closing-trial variant.
    pub fn closing(self) -> bool {
        matches!(
            self,
            Again::Closing | Again::ClosingLast | Again::ClosingKept(_) | Again::ClosingTied
        )
    }

    /// Returns `true` when the closing trial applies only on the last level.
    pub fn last_only(self) -> bool {
        matches!(self, Again::ClosingLast)
    }

    /// Returns the post-trial rerun share for [`Again::ClosingKept`], or `None` otherwise.
    pub fn kept(self) -> Option<ratio::Ratio> {
        match self {
            Again::ClosingKept(part) => Some(part),
            Again::Whole
            | Again::Moving(_)
            | Again::Closing
            | Again::ClosingLast
            | Again::ClosingTied => None,
        }
    }

    /// Returns `true` when a closing trial on an earlier level retries with next-level tie costs.
    pub fn tied(self) -> bool {
        matches!(self, Again::ClosingTied)
    }
}

/// How a method slice is accounted against the current step's share.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Charge {
    /// Charged out of the step's share.
    Shared,
    /// Charged as setup once the share is exhausted.
    Setup,
}

/// Policy for splitting a job's remaining budget across lexicographic levels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Levels {
    /// Divide evenly; reruns may spend all remaining job budget.
    #[default]
    Even,
    /// Divide evenly; reruns first preserve the given fraction of later levels' shares.
    Kept(ratio::Ratio),
}

impl Levels {
    /// Returns the initial share of `remaining` for a level with `levels` remaining (inclusive).
    pub fn share(self, remaining: work::Units, levels: u64) -> work::Units {
        remaining.portion(1, levels)
    }

    /// Returns the total room a level may spend before resorting to rescue budget.
    pub fn room(self, remaining: work::Units, share: work::Units) -> work::Units {
        match self {
            Levels::Even => remaining,
            Levels::Kept(kept) => remaining.less(remaining.less(share).portion(
                u64::from(kept.numerator()),
                u64::from(kept.denominator().get()),
            )),
        }
    }
}

/// Allowance for passes that run past every level's normal budget share.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Past {
    /// No cap on past-share passes.
    #[default]
    Unbounded,
    /// Cap at an integer multiple of the job's budget.
    Budgets(u32),
    /// Cap at a fractional share of the job's budget.
    Share(ratio::Ratio),
}

impl Past {
    /// Returns the allowance in work units for a job with `budget`, or `None` when unbounded.
    pub fn allowance(self, budget: work::Units) -> Option<work::Units> {
        match self {
            Past::Unbounded => None,
            Past::Budgets(times) => Some(budget.portion(u64::from(times), 1)),
            Past::Share(share) => Some(budget.portion(
                u64::from(share.numerator()),
                u64::from(share.denominator().get()),
            )),
        }
    }
}

/// Stall rule for stopping a level or run-on when its optimality gap stops closing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Stall {
    /// Never stop due to stall.
    #[default]
    Off,
    /// Stop once work spent since the last gap-closing slice reaches this ratio of work up to it
    /// (requires at least one gap-closing slice first).
    After(ratio::Ratio),
    /// Like [`Stall::After`], and also treats a run with zero gap-closing slices as stalled.
    Quiet(ratio::Ratio),
}

impl Stall {
    /// Returns whether a run at `total` work whose last gap-closing slice ended at `closing` has
    /// stalled.
    pub fn stalled(self, total: work::Units, closing: work::Units) -> bool {
        match self {
            Stall::Off => false,
            Stall::After(after) => closing.get() > 0 && Stall::past(after, total, closing),
            Stall::Quiet(after) => closing.get() == 0 || Stall::past(after, total, closing),
        }
    }

    fn past(after: ratio::Ratio, total: work::Units, closing: work::Units) -> bool {
        total.less(closing)
            >= closing.portion(
                u64::from(after.numerator()),
                u64::from(after.denominator().get()),
            )
    }
}

/// Whether a level's objective value is still open or met with tie-breaking still open.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Standing {
    /// Objective value is not yet proved optimal.
    Open,
    /// Objective value is proved optimal, but the tie-breaking order is still open.
    Tied,
}

#[cfg(test)]
mod tests {
    use crate::control::{schedule, work};
    use crate::model::ratio;

    #[test]
    fn a_moving_pass_takes_its_part_of_the_share_and_only_closing_tries_the_construction_first() {
        let quarter = schedule::Again::Moving(ratio::Ratio::new(1, 4).unwrap());
        let share = work::Units::new(8_000);
        let left = work::Units::new(30_000);
        for whole in [schedule::Again::Whole, schedule::Again::Closing] {
            assert_eq!(whole.budget(left, share), left);
            assert!(!whole.moving());
        }
        assert_eq!(quarter.budget(left, share), work::Units::new(2_000));
        assert_eq!(
            quarter.budget(work::Units::new(1_500), share),
            work::Units::new(1_500)
        );
        assert_eq!(
            quarter.budget(left, work::Units::new(3)),
            work::Units::new(1)
        );
        assert_eq!(
            quarter.budget(work::Units::new(0), share),
            work::Units::new(0)
        );
        assert!(quarter.moving());
        assert!(!quarter.closing() && !schedule::Again::Whole.closing());
        assert!(schedule::Again::Closing.closing());
        assert_eq!(schedule::Again::default(), schedule::Again::Whole);
    }

    #[test]
    fn the_forms_of_closing_try_the_construction_first_and_each_names_its_own_change() {
        let quarter = ratio::Ratio::new(1, 4).unwrap();
        let share = work::Units::new(8_000);
        let left = work::Units::new(30_000);
        let forms = [
            schedule::Again::Closing,
            schedule::Again::ClosingLast,
            schedule::Again::ClosingKept(quarter),
            schedule::Again::ClosingTied,
        ];
        for form in forms {
            assert!(form.closing() && !form.moving());
            assert_eq!(form.budget(left, share), left);
            assert_eq!(form.last_only(), form == schedule::Again::ClosingLast);
            assert_eq!(form.tied(), form == schedule::Again::ClosingTied);
        }
        assert_eq!(schedule::Again::ClosingKept(quarter).kept(), Some(quarter));
        for other in [
            schedule::Again::Whole,
            schedule::Again::Moving(quarter),
            schedule::Again::Closing,
            schedule::Again::ClosingLast,
            schedule::Again::ClosingTied,
        ] {
            assert_eq!(other.kept(), None);
            assert!(!other.last_only() || other == schedule::Again::ClosingLast);
        }
        assert!(!schedule::Again::Whole.closing() && !schedule::Again::Moving(quarter).closing());
    }

    #[test]
    fn a_kept_split_keeps_its_part_of_the_later_levels_shares_and_nothing_at_the_last_level() {
        let half = schedule::Levels::Kept(ratio::Ratio::new(1, 2).unwrap());
        let remaining = work::Units::new(9_000);
        for split in [schedule::Levels::Even, half] {
            assert_eq!(split.share(remaining, 3), work::Units::new(3_000));
            assert_eq!(split.share(remaining, 1), remaining);
            assert_eq!(split.room(remaining, remaining), remaining);
        }

        let share = schedule::Levels::Even.share(remaining, 3);
        assert_eq!(schedule::Levels::Even.room(remaining, share), remaining);
        assert_eq!(half.room(remaining, share), work::Units::new(6_000));
        let whole = schedule::Levels::Kept(ratio::Ratio::new(1, 1).unwrap());
        assert_eq!(whole.room(remaining, share), share);
        let none = schedule::Levels::Kept(ratio::Ratio::ZERO);
        assert_eq!(none.room(remaining, share), remaining);
    }

    #[test]
    fn the_allowance_past_every_share_is_none_without_a_bound_and_the_budget_scaled_with_one() {
        let budget = work::Units::new(441_706);
        assert_eq!(schedule::Past::default(), schedule::Past::Unbounded);
        assert_eq!(schedule::Past::Unbounded.allowance(budget), None);
        assert_eq!(
            schedule::Past::Budgets(0).allowance(budget),
            Some(work::Units::new(0))
        );
        assert_eq!(schedule::Past::Budgets(1).allowance(budget), Some(budget));
        assert_eq!(
            schedule::Past::Budgets(4).allowance(budget),
            Some(work::Units::new(1_766_824))
        );
        let half = ratio::Ratio::new(1, 2).unwrap();
        assert_eq!(
            schedule::Past::Share(half).allowance(budget),
            Some(work::Units::new(220_853))
        );
        assert_eq!(
            schedule::Past::Budgets(u32::MAX).allowance(work::Units::new(u64::MAX)),
            Some(work::Units::new(u64::MAX))
        );
    }

    #[test]
    fn a_run_stalls_once_the_work_since_its_gap_last_closed_reaches_the_set_part() {
        let units = work::Units::new;
        let half = schedule::Stall::After(ratio::Ratio::new(1, 2).unwrap());

        assert!(!schedule::Stall::Off.stalled(units(1_000_000), units(1)));
        assert!(!half.stalled(units(1_000_000), units(0)));
        assert!(!half.stalled(units(1_499), units(1_000)));
        assert!(half.stalled(units(1_500), units(1_000)));
        assert!(half.stalled(units(1_501), units(1_000)));
        let zero = schedule::Stall::After(ratio::Ratio::ZERO);
        assert!(zero.stalled(units(1_000), units(1_000)));
    }

    #[test]
    fn a_quiet_run_stalls_also_where_no_slice_closed_any_gap() {
        let units = work::Units::new;
        let half = schedule::Stall::Quiet(ratio::Ratio::new(1, 2).unwrap());

        assert!(half.stalled(units(0), units(0)));
        assert!(half.stalled(units(1_000_000), units(0)));
        assert!(!half.stalled(units(1_499), units(1_000)));
        assert!(half.stalled(units(1_500), units(1_000)));
    }
}
