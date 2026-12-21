//! Held lexicographic level limits, domain bound effects, and the hold-lowering seam.

use crate::invariant;
use crate::problem::{self, column, constraint, objective, value};

/// A finished lexicographic level's minimized upper limit enforced on all subsequent levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Hold {
    level: objective::LevelId,
    limit: value::Value,
}

impl Hold {
    /// Creates a hold constraining `level` to at most `limit`.
    pub fn new(level: objective::LevelId, limit: value::Value) -> Hold {
        Hold { level, limit }
    }

    /// Returns the held level identifier.
    pub fn level(&self) -> objective::LevelId {
        self.level
    }

    /// Returns the exact upper limit enforced on this level.
    pub fn limit(&self) -> value::Value {
        self.limit
    }
}

/// Column and constraint upper-bound tightening effects derived from holding a level, plus read
/// count.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Effect {
    boxes: Vec<(column::Id, i128)>,
    ranges: Vec<(constraint::Id, i128)>,
    read: u64,
}

impl Effect {
    /// Creates a hold effect with zero counted problem reads.
    pub fn new(boxes: Vec<(column::Id, i128)>, ranges: Vec<(constraint::Id, i128)>) -> Effect {
        Effect {
            boxes,
            ranges,
            read: 0,
        }
    }

    /// Creates a hold effect recording `read` problem entries read during lowering.
    pub fn counted(
        boxes: Vec<(column::Id, i128)>,
        ranges: Vec<(constraint::Id, i128)>,
        read: u64,
    ) -> Effect {
        Effect {
            boxes,
            ranges,
            read,
        }
    }

    /// Column upper caps `(column::Id, upper)` implied by the hold.
    pub fn boxes(&self) -> &[(column::Id, i128)] {
        &self.boxes
    }

    /// Constraint upper caps `(constraint::Id, upper)` implied by the hold.
    pub fn ranges(&self) -> &[(constraint::Id, i128)] {
        &self.ranges
    }

    /// Number of problem entries read while computing these caps.
    pub fn read(&self) -> u64 {
        self.read
    }
}

/// Combined constraint and column upper caps collected from held levels.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Caps {
    /// Upper caps on problem linear constraints.
    pub rows: Vec<(constraint::Id, i128)>,
    /// Upper caps on problem columns.
    pub columns: Vec<(column::Id, i128)>,
}

impl Caps {
    /// Creates a [`Caps`] table from constraint and column upper-cap lists.
    pub fn new(rows: Vec<(constraint::Id, i128)>, columns: Vec<(column::Id, i128)>) -> Caps {
        Caps { rows, columns }
    }

    /// Returns the constraint upper caps.
    pub fn rows(&self) -> &[(constraint::Id, i128)] {
        &self.rows
    }

    /// Returns the column upper caps.
    pub fn columns(&self) -> &[(column::Id, i128)] {
        &self.columns
    }
}

/// Result of lowering a slice of [`Hold`]s via [`Limits::of`]: collected [`Caps`] and entries read.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Lowered {
    /// Combined constraint and column upper caps.
    pub caps: Caps,
    /// Total problem entries read by the [`HoldLowering`] implementation.
    pub read: u64,
}

/// Computes combined constraint and column upper caps from held levels over a problem.
pub struct Limits;

impl Limits {
    /// Lowers every hold in `held` through `problem`'s level constraints and `lowering`, returning
    /// the combined constraint/column [`Caps`] and total entries read.
    pub fn of(
        problem: &problem::Problem,
        lowering: &impl HoldLowering,
        held: &[Hold],
    ) -> Result<Lowered, invariant::Error> {
        let mut rows = Vec::new();
        let mut columns = Vec::new();
        let mut read = 0_u64;

        for hold in held {
            // A constraint and a box take an integer side, so a limit off the integers is held at
            // the least integer above it: a relaxation, since every point offered is still checked
            // against the exact limit.
            let limit = hold.limit().ceil();
            if let Some(listed) = problem.objectives().level(hold.level())
                && let Some(row) = listed.row()
            {
                let upper = limit
                    .checked_sub(listed.offset())
                    .ok_or_else(|| invariant::Error::new(&"space::hold::Limits::of"))?;
                rows.push((row, upper));
            }
            let effect = lowering.hold(hold.level(), limit)?;
            rows.extend(effect.ranges().iter().copied());
            columns.extend(effect.boxes().iter().copied());
            read = read.saturating_add(effect.read());
        }

        Ok(Lowered {
            caps: Caps { rows, columns },
            read,
        })
    }
}

/// Caller or solver seam lowering a held level limit or active-level cutoff into box/constraint
/// caps.
pub trait HoldLowering {
    /// Computes domain box and constraint caps implied when `level` is held at `<= value`.
    fn hold(&self, level: objective::LevelId, value: i128) -> Result<Effect, invariant::Error>;

    /// Computes caps valid while `level` itself runs under an incumbent of `value`.
    fn cap(&self, level: objective::LevelId, value: i128) -> Result<Effect, invariant::Error>;

    /// Returns `(columns, constraints)` that problem rewrites must preserve for this lowering's
    /// caps.
    fn support(&self, level: objective::LevelId) -> (Vec<column::Id>, Vec<constraint::Id>);

    /// Returns whether this hold lowering commutes with problem symmetries.
    ///
    /// Non-equivariant implementations (`false`, the default) freeze any columns in their
    /// support as singleton graph colors during symmetry detection.
    fn is_equivariant(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use crate::invariant;
    use crate::problem::{builder, column, constraint, objective, scalar, value};

    struct NoopLowering;

    impl super::HoldLowering for NoopLowering {
        fn hold(
            &self,
            _level: objective::LevelId,
            _value: i128,
        ) -> Result<super::Effect, invariant::Error> {
            Ok(super::Effect::default())
        }

        fn cap(
            &self,
            _level: objective::LevelId,
            _value: i128,
        ) -> Result<super::Effect, invariant::Error> {
            Ok(super::Effect::default())
        }

        fn support(&self, _level: objective::LevelId) -> (Vec<column::Id>, Vec<constraint::Id>) {
            (Vec::new(), Vec::new())
        }
    }

    #[test]
    fn limits_of_returns_error_on_offset_subtraction_overflow() {
        let mut b = builder::Builder::new();
        let x = b.add_binary().unwrap();
        let row = b
            .add_linear(
                vec![(x, 1)],
                scalar::LinearRange::le(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let obj = b.objective(vec![(x, 1)]).unwrap();
        let lvl = b
            .level(objective::Level::new(
                obj,
                i128::MIN,
                None,
                objective::HoldRule::Exact,
                Some(row),
                objective::Position::Last,
            ))
            .unwrap();
        let prob = b.build().unwrap();

        let hold = super::Hold::new(lvl, value::Value::from(1));
        assert!(super::Limits::of(&prob, &NoopLowering, &[hold]).is_err());
    }
}
