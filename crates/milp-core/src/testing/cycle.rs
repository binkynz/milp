//! Odd-cycle instances with a known integrality gap.
//!
//! # References
//!
//! - Alberto Caprara, Matteo Fischetti (1996). {0,½}-Chvátal-Gomory cuts. Mathematical Programming 74(3):221-235.

use milp_simplex::{column, row};

use crate::model::column as core_column;
use crate::model::row as core_row;
use crate::model::{builder, level, problem};

// A cycle of rows, each asking exactly one: a link column on [0, 1] at a cost of 3 covers each
// row and the next one round the cycle, and each row has a column of its own on [0, 1] at a
// cost of 2. The links come first, then the rows' own columns, and one level minimises the cost.
// On an odd cycle the relaxation takes every link at one half, at 3/2 a row, while a point takes
// at most (rows − 1)/2 links, so one row is met by its own column: the integrality gap one half
// that only a {0, ½}-cut over the rows' sum closes, and with three rows a clique of links too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cycle {
    pub rows: usize,
}

impl Cycle {
    const LINK: i64 = 3;
    const OWN: i64 = 2;

    // The program as the builder takes it; none under three rows.
    pub fn problem(&self) -> Option<problem::MipProblem> {
        if self.rows < 3 {
            return None;
        }
        let mut built = builder::Builder::new();
        let unit = column::Bounds::new(0, 1).ok()?;
        let integer = core_column::Integrality::Integer;
        let links = (0..self.rows)
            .map(|_| built.column(unit, integer))
            .collect::<Result<Vec<_>, _>>()
            .ok()?;
        let own = (0..self.rows)
            .map(|_| built.column(unit, integer))
            .collect::<Result<Vec<_>, _>>()
            .ok()?;
        for row in 0..self.rows {
            let before = *links.get((row + self.rows - 1) % self.rows)?;
            let after = *links.get(row)?;
            built
                .row(
                    vec![(before, 1), (after, 1), (*own.get(row)?, 1)],
                    row::Range::Equal(1),
                    core_row::Origin::Model(core_row::Tag::new(0)),
                )
                .ok()?;
        }
        let cost = links
            .iter()
            .map(|link| (*link, Cycle::LINK))
            .chain(own.iter().map(|column| (*column, Cycle::OWN)))
            .collect();
        let objective = built.objective(cost).ok()?;
        built
            .level(level::Level::new(
                objective,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .ok()?;

        Some(built.build())
    }

    // The least cost of an odd cycle: (rows − 1)/2 links and one row's own column.
    pub fn optimum(&self) -> i128 {
        let links = i128::try_from(self.rows.saturating_sub(1) / 2).unwrap_or(0);

        i128::from(Cycle::LINK) * links + i128::from(Cycle::OWN)
    }

    // The relaxation's least cost: every link at one half.
    pub fn relaxed(&self) -> f64 {
        let total = i64::try_from(self.rows)
            .unwrap_or(0)
            .saturating_mul(Cycle::LINK);

        f64::from(i32::try_from(total).unwrap_or(i32::MAX)) / 2.0
    }
}
