//! Accounting for post-member polish work split between in-budget, past-share, and allowance draws.

use milp_core::control::work;

/// Work spent by passes after a level's members, split into in-budget, past-share, and drawn units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Polished {
    within: work::Units,
    past: work::Units,
    drawn: work::Units,
}

impl Polished {
    /// Constructs polish work with `within` deducted from later shares and `past` outside the allowance.
    pub fn new(within: work::Units, past: work::Units) -> Polished {
        Polished {
            within,
            past,
            drawn: work::Units::new(0),
        }
    }

    /// Splits `spent` against remaining budget `left`, booking the excess as past-share while
    /// drawing all of `spent` from the past-work allowance (independent of `left`).
    pub fn split(spent: work::Units, left: work::Units) -> Polished {
        let past = spent.less(left);

        Polished {
            within: spent.less(past),
            past,
            drawn: spent,
        }
    }

    /// Constructs polish work spent wholly past every share and drawn from the job's allowance.
    pub fn drawing(past: work::Units) -> Polished {
        Polished {
            within: work::Units::new(0),
            past,
            drawn: past,
        }
    }

    /// Returns the work charged against the remaining level budget.
    pub fn within(self) -> work::Units {
        self.within
    }

    /// Returns the work spent past the remaining level budget.
    pub fn past(self) -> work::Units {
        self.past
    }

    /// Returns the portion drawn from the past-work allowance.
    pub fn drawn(self) -> work::Units {
        self.drawn
    }

    /// Saturating component-wise sum of two [`Polished`] totals.
    #[expect(
        clippy::should_implement_trait,
        reason = "saturating, which the operator would not be"
    )]
    pub fn add(self, other: Polished) -> Polished {
        Polished {
            within: self.within.add(other.within),
            past: self.past.add(other.past),
            drawn: self.drawn.add(other.drawn),
        }
    }

    /// Returns the total work (`within + past`).
    pub fn total(self) -> work::Units {
        self.within.add(self.past)
    }
}
