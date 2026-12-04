//! Structural split view tying component decomposition to per-level objective combination.

use milp_core::lp::structure::split;
use milp_core::model::level;

use crate::lex;

/// Session view of a structural [`split::Split`] over a problem's rows.
///
/// Determines the independent column classes and how each level's value combines across components.
/// A single-component solve uses [`Split::whole`] where every level combines by [`lex::Combination::Sum`].
#[derive(Clone, Copy, Debug)]
pub struct Split<'a> {
    reading: Option<&'a split::Split>,
}

impl<'a> Split<'a> {
    /// Wraps a structural split reading over which components were realized.
    pub fn of(reading: &'a split::Split) -> Split<'a> {
        Split {
            reading: Some(reading),
        }
    }

    /// Returns a trivial whole-problem split with no decomposed classes.
    pub fn whole() -> Split<'static> {
        Split { reading: None }
    }

    /// Returns the independent column classes discovered by the split, or an empty slice for [`Split::whole`].
    pub fn classes(&self) -> &'a [split::Class] {
        self.reading.map_or(&[], split::Split::classes)
    }

    /// Returns how `level` combines across components (`Max` for a threshold level, `Sum` otherwise).
    pub fn combination(&self, level: level::Id) -> lex::Combination {
        match self.reading.map(|reading| reading.combination(level)) {
            Some(split::Combination::Max) => lex::Combination::Max,
            Some(split::Combination::Sum) | None => lex::Combination::Sum,
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::lp::structure::split as reading;
    use milp_core::model::level;
    use milp_core::testing::blocked;

    use crate::lex::{self, split};

    // A plan's level combines as the reading its split was made over says, and holds several
    // components at the combined value only under a threshold; a problem run as one component sums
    // at every level and holds it at its own value.
    #[test]
    fn a_level_combines_as_the_reading_of_the_rows_says() {
        let (mut highest, mut summed) = (0, 0);
        for seed in 0..200 {
            let Some(problem) = blocked::Blocked::draw(seed).problem() else {
                continue;
            };
            let read = reading::Split::new(&problem, reading::Leave::Exact);
            let over = split::Split::of(&read);
            assert_eq!(over.classes().len(), read.classes().len());
            for (id, listed) in problem.objectives().levels() {
                let plan = lex::LevelPlan::new(over, id, listed.position(), Vec::new(), ());
                let whole = lex::LevelPlan::new(
                    split::Split::whole(),
                    id,
                    listed.position(),
                    Vec::new(),
                    (),
                );
                assert_eq!(whole.combine(), lex::Combination::Sum);
                match read.combination(id) {
                    reading::Combination::Max => {
                        assert_eq!(plan.combine(), lex::Combination::Max);
                        assert_eq!(listed.position(), level::Position::Earlier);
                        highest += 1;
                    }
                    reading::Combination::Sum => {
                        assert_eq!(plan.combine(), lex::Combination::Sum);
                        summed += 1;
                    }
                }
            }
        }
        assert!(split::Split::whole().classes().is_empty());
        assert_eq!(
            split::Split::whole().combination(level::Id::new(0)),
            lex::Combination::Sum
        );
        assert!(highest > 20 && summed > 200, "{highest} {summed}");
    }
}
