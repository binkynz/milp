//! Deterministic solve budgets and problem-size tier selection policies.

use std::fmt;

use crate::control::work;

/// A deterministic work budget expressed in [`work::Units`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Budget {
    units: work::Units,
}

impl Budget {
    /// Calibrated reference budget unit multiplied by tiered policies.
    pub const CALIBRATED: Budget = Budget::new(work::Units::new(441_706));

    /// Creates a budget from a raw work-unit count.
    pub const fn new(units: work::Units) -> Budget {
        Budget { units }
    }

    /// Returns the work-unit count of this budget.
    pub fn units(self) -> work::Units {
        self.units
    }
}

/// The budget selected once for a solve by a [`Policy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Choice {
    /// Fixed budget selected independently of problem size.
    Flat(Budget),
    /// Tiered budget selected from caller-stated problem dimensions.
    Sized {
        /// Size class the problem fell into.
        class: Class,
        /// Multiplier tier applied to the base unit.
        tier: Tier,
        /// Resulting budget in work units.
        budget: Budget,
    },
}

impl Choice {
    /// Returns the chosen budget.
    pub fn budget(self) -> Budget {
        match self {
            Choice::Flat(budget) | Choice::Sized { budget, .. } => budget,
        }
    }

    /// Returns the selected tier for a sized policy, or `None` for a flat policy.
    pub fn tier(self) -> Option<Tier> {
        match self {
            Choice::Flat(_) => None,
            Choice::Sized { tier, .. } => Some(tier),
        }
    }

    /// Returns the selected size class for a sized policy, or `None` for a flat policy.
    pub fn class(self) -> Option<Class> {
        match self {
            Choice::Flat(_) => None,
            Choice::Sized { class, .. } => Some(class),
        }
    }
}

/// Problem size classification used by [`Sized`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Class {
    /// Below both row and nonzero thresholds.
    Base,
    /// At or above the row or nonzero threshold, and below the column cap.
    Large,
    /// At or above the row or nonzero threshold, and at or above the column cap.
    Capped,
}

impl Class {
    /// Returns the canonical lowercase name of this size class.
    pub fn name(self) -> &'static str {
        match self {
            Class::Base => "base",
            Class::Large => "large",
            Class::Capped => "capped",
        }
    }
}

/// Policy that chooses a solve's budget once before execution begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Policy {
    /// Always selects the given fixed budget.
    Flat(Budget),
    /// Selects a tier from the caller-stated [`Size`].
    Sized(Sized),
}

impl Policy {
    /// Creates the default tiered policy over `unit`.
    pub const fn tiered(unit: Budget) -> Policy {
        Policy::Sized(Sized::tiered(unit))
    }

    /// Evaluates this policy for a problem of dimensions `size`.
    pub fn choose(&self, size: Size) -> Choice {
        match self {
            Policy::Flat(budget) => Choice::Flat(*budget),
            Policy::Sized(sized) => sized.choose(size),
        }
    }
}

impl From<Budget> for Policy {
    fn from(budget: Budget) -> Policy {
        Policy::Flat(budget)
    }
}

/// Thresholds and tier multipliers for size-based budget selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Sized {
    /// Base budget unit multiplied by each tier.
    pub unit: Budget,
    /// Tier for [`Class::Base`] problems.
    pub base: Tier,
    /// Tier for [`Class::Large`] problems.
    pub large: Tier,
    /// Tier for [`Class::Capped`] problems.
    pub capped: Tier,
    /// Minimum row count to classify as large.
    pub rows_at_least: u64,
    /// Minimum nonzero count to classify as large.
    pub nonzeros_at_least: u64,
    /// Minimum column count on a large problem to classify as capped.
    pub columns_cap: u64,
}

impl Sized {
    /// Returns the calibrated tiered thresholds and multipliers over `unit`.
    pub const fn tiered(unit: Budget) -> Sized {
        Sized {
            unit,
            base: Tier::hundredths(650),
            large: Tier::hundredths(490),
            capped: Tier::hundredths(610),
            rows_at_least: 500,
            nonzeros_at_least: 50_000,
            columns_cap: 31_000,
        }
    }

    /// Classifies `size` into [`Class::Base`], [`Class::Large`], or [`Class::Capped`].
    pub fn class(&self, size: Size) -> Class {
        let large = size.rows >= self.rows_at_least || size.nonzeros >= self.nonzeros_at_least;

        match (large, size.columns >= self.columns_cap) {
            (false, _) => Class::Base,
            (true, false) => Class::Large,
            (true, true) => Class::Capped,
        }
    }

    /// Selects the [`Choice`] for `size`.
    pub fn choose(&self, size: Size) -> Choice {
        let class = self.class(size);
        let tier = match class {
            Class::Base => self.base,
            Class::Large => self.large,
            Class::Capped => self.capped,
        };

        Choice::Sized {
            class,
            tier,
            budget: tier.budget(self.unit),
        }
    }
}

/// Caller-stated problem dimensions used once at solve start for tier selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Size {
    /// Number of rows.
    pub rows: u64,
    /// Number of columns.
    pub columns: u64,
    /// Number of nonzero entries.
    pub nonzeros: u64,
}

/// A budget multiplier expressed in hundredths of a base [`Budget`] unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tier {
    hundredths: u32,
}

impl Tier {
    /// Creates a tier equal to `hundredths / 100` of a unit.
    pub const fn hundredths(hundredths: u32) -> Tier {
        Tier { hundredths }
    }

    /// Creates a tier equal to `halves / 2` of a unit.
    pub const fn halves(halves: u32) -> Tier {
        Tier {
            hundredths: halves.saturating_mul(50),
        }
    }

    /// Creates a tier equal to `times` whole units.
    pub const fn whole(times: u32) -> Tier {
        Tier {
            hundredths: times.saturating_mul(100),
        }
    }

    /// Returns the multiplier in hundredths.
    pub fn get(self) -> u32 {
        self.hundredths
    }

    /// Multiplies `unit` by this tier, rounding down.
    pub fn units(self, unit: Budget) -> work::Units {
        unit.units().portion(u64::from(self.hundredths), 100)
    }

    /// Returns the resulting [`Budget`] for `unit`.
    pub fn budget(self, unit: Budget) -> Budget {
        Budget::new(self.units(unit))
    }
}

impl fmt::Display for Tier {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let whole = self.hundredths / 100;
        let times = match self.hundredths % 100 {
            0 => format!("{whole}x"),
            part if part % 10 == 0 => format!("{whole}.{}x", part / 10),
            part => format!("{whole}.{part:02}x"),
        };

        formatter.pad(&times)
    }
}

#[cfg(test)]
mod tests {
    use crate::control::{budget, work};

    fn size(rows: u64, columns: u64, nonzeros: u64) -> budget::Size {
        budget::Size {
            rows,
            columns,
            nonzeros,
        }
    }

    #[test]
    fn a_tier_counts_hundredths_of_its_unit_rounded_down() {
        let unit = budget::Budget::CALIBRATED;

        assert_eq!(
            budget::Tier::hundredths(650).units(unit),
            work::Units::new(2_871_089)
        );
        assert_eq!(
            budget::Tier::hundredths(490).units(unit),
            work::Units::new(2_164_359)
        );
        assert_eq!(
            budget::Tier::hundredths(610).units(unit),
            work::Units::new(2_694_406)
        );
        assert_eq!(
            budget::Tier::whole(6).units(unit),
            work::Units::new(2_650_236)
        );
        assert_eq!(
            budget::Tier::halves(9).units(unit),
            work::Units::new(1_987_677)
        );
        assert_eq!(budget::Tier::whole(1).units(unit), unit.units());
        assert_eq!(budget::Tier::hundredths(0).units(unit), work::Units::new(0));
        assert_eq!(
            budget::Tier::halves(3).units(budget::Budget::new(work::Units::new(7))),
            work::Units::new(10)
        );
        assert_eq!(
            [
                budget::Tier::whole(6),
                budget::Tier::halves(9),
                budget::Tier::halves(1),
                budget::Tier::hundredths(490),
                budget::Tier::hundredths(650),
                budget::Tier::hundredths(1_005)
            ]
            .map(|tier| tier.to_string()),
            ["6x", "4.5x", "0.5x", "4.9x", "6.5x", "10.05x"]
        );
    }

    #[test]
    fn a_half_step_gives_the_units_it_gave_counted_in_halves() {
        for units in [0, 1, 7, 432_730, 441_706, 441_707, u64::MAX / 200] {
            let unit = budget::Budget::new(work::Units::new(units));

            for halves in [0, 1, 2, 3, 9, 12, 13, 32] {
                assert_eq!(
                    budget::Tier::halves(halves).units(unit),
                    unit.units().portion(u64::from(halves), 2)
                );
            }
        }
    }

    #[test]
    fn the_tiered_policy_takes_the_large_tier_past_a_threshold_and_the_capped_one_at_the_column_cap()
     {
        let policy = budget::Policy::tiered(budget::Budget::CALIBRATED);
        let base = budget::Budget::new(work::Units::new(2_871_089));
        let large = budget::Budget::new(work::Units::new(2_164_359));
        let capped = budget::Budget::new(work::Units::new(2_694_406));
        let chosen = |rows, columns, nonzeros| {
            let choice = policy.choose(size(rows, columns, nonzeros));
            (choice.class(), choice.budget())
        };

        assert_eq!(
            chosen(499, 30_999, 49_999),
            (Some(budget::Class::Base), base)
        );
        assert_eq!(
            chosen(250, 25_088, 25_088),
            (Some(budget::Class::Base), base)
        );
        assert_eq!(
            chosen(15, 40_000, 40_000),
            (Some(budget::Class::Base), base)
        );
        assert_eq!(chosen(500, 785, 785), (Some(budget::Class::Large), large));
        assert_eq!(
            chosen(200, 2_000, 50_000),
            (Some(budget::Class::Large), large)
        );
        assert_eq!(
            chosen(500, 30_999, 30_999),
            (Some(budget::Class::Large), large)
        );
        assert_eq!(
            chosen(500, 31_000, 31_000),
            (Some(budget::Class::Capped), capped)
        );
        assert_eq!(
            chosen(200, 100_399, 100_399),
            (Some(budget::Class::Capped), capped)
        );
        assert_eq!(
            policy.choose(size(500, 1_000, 1_000)).tier(),
            Some(budget::Tier::hundredths(490))
        );
        assert_eq!(
            policy.choose(size(200, 100_399, 100_399)).tier(),
            Some(budget::Tier::hundredths(610))
        );
        assert_eq!(
            policy.choose(size(250, 500, 500)).tier(),
            Some(budget::Tier::hundredths(650))
        );
    }

    #[test]
    fn a_flat_policy_gives_its_budget_whatever_the_size() {
        let given = budget::Budget::new(work::Units::new(12_345));
        let policy = budget::Policy::Flat(given);

        for stated in [
            size(0, 0, 0),
            size(500, 1_000, 1_000),
            size(u64::MAX, u64::MAX, u64::MAX),
        ] {
            assert_eq!(policy.choose(stated), budget::Choice::Flat(given));
            assert_eq!(policy.choose(stated).tier(), None);
        }
    }
}
