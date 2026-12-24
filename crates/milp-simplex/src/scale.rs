//! Power-of-two scaling and iterative equilibration of rows and columns, beside our own wide-box column scaling and width classification.
//!
//! Exponents from binary exponents (no libm); `Scaling::BoxRow` uses box-width column scaling and one row pass, while `Scaling::Equilibrated` runs four alternating power-of-two equilibration passes within finite-bound-safe clamps; each objective its own scale capped at 2^10; scales folded exactly into the safe bound.
//!
//! # References
//!
//! - J. A. Tomlin (1975). On scaling linear programming problems. Mathematical Programming Study 4:146-166.
//! - Daniel Ruiz (2001). A scaling algorithm to equilibrate both rows and columns norms in matrices. Technical Report RAL-TR-2001-034, Rutherford Appleton Laboratory.
//! - Ambros M. Gleixner, Daniel E. Steffy, Kati Wolter (2016). Iterative refinement for linear programming. INFORMS Journal on Computing 28(3):449-464.

mod equilibrate;

use milp_core::index::{self, Key as _};

use crate::sparse::{self, scattered};
use crate::{model, slot};
use crate::{policy, session};

// Exact power-of-two scales: row i by 2^-e_i, structural j by 2^-k_j, so the matrix the
// iterations see is ã_ij = 2^-e_i · a_ij · 2^k_j and a scaled value x̃_j is x_j · 2^-k_j.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Scaling {
    structurals: u32,
    columns: Columns,
    rows: RowExponents,
    width: Width,
    matrix: ScaledMatrix,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RowExponents {
    exponents: index::Vec<slot::Row, i32>,
    // Each row's exponent from its own coefficients, without the column exponents.
    raw: index::Vec<slot::Row, i32>,
}

#[derive(Clone, Debug, PartialEq)]
struct ScaledMatrix {
    by_column: sparse::Lines<slot::Row, f64>,
    by_row: sparse::Lines<slot::Var, f64>,
    largest: f64,
    // The least column or row exponent, i32::MAX while there is none, so that appending a row
    // lowers it to what `new` finds over the grown model.
    least: i32,
}

// How far the model's widest structural box reaches. Decided once from the model's own boxes,
// which tightenings never change, so a search sees one answer for every node. Narrow: every
// column scale stays within 2^STRICT_COLUMN_LIMIT, so the loose primal tolerance in model units
// is what it is on a unit box, up to that factor. Scaled: some box reaches 2^CHECKED_BOX_EXPONENT,
// its column scale exceeds that, and the loose tolerance grows with the box. Wide: some box
// reaches 2^WIDE_BOX_EXPONENT, or the LP has a steering side and would otherwise be scaled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Width {
    Narrow,
    Scaled,
    Wide,
}

impl Scaling {
    // Every exponent here is far inside f64's normal range, so the bit pattern is exact.
    pub(crate) fn power(exponent: i32) -> f64 {
        let biased =
            u64::try_from(1023_i32.saturating_add(exponent).clamp(1, 2046)).unwrap_or(1023);

        f64::from_bits(biased << 52)
    }

    pub(crate) fn of(model: &model::Model, policy: policy::ScalingPolicy) -> Scaling {
        match policy.mode {
            policy::Scaling::BoxRow => Scaling::new(model),
            policy::Scaling::Equilibrated => {
                Scaling::equilibrated_with(model, policy.equilibration)
            }
        }
    }

    pub(crate) fn new(model: &model::Model) -> Scaling {
        let width = Width::of(model);
        let columns = Columns::new(model, width);

        Scaling::assemble(model, width, columns)
    }

    pub(super) fn assemble(model: &model::Model, width: Width, columns: Columns) -> Scaling {
        let rows = model.by_row();
        let row_count = rows.count() as usize;
        let mut exponents = index::Vec::with_capacity(row_count);
        let mut raw = index::Vec::with_capacity(row_count);
        let mut least = columns.least();
        for row in 0..rows.count() {
            let (exp, r) = Scaling::row_exponents(&columns, rows.line(row).into_iter().flatten());
            least = least.min(exp);
            exponents.push(exp);
            raw.push(r);
        }

        let by_row = sparse::Lines::from_lines((0..rows.count()).map(|row| {
            let exponent = exponents
                .get(slot::Row::from_slot(row))
                .copied()
                .unwrap_or(0);
            Scaling::scaled(&columns, exponent, rows.line(row).into_iter().flatten())
        }));
        let by_column = by_row.transposed(model.columns());
        let mut largest = 1.0_f64;
        for row in 0..by_row.count() {
            if let Some((_, vals)) = by_row.line_slices(row) {
                for &value in vals {
                    largest = largest.max(value.abs());
                }
            }
        }

        Scaling {
            structurals: model.columns(),
            columns,
            rows: RowExponents { exponents, raw },
            width,
            matrix: ScaledMatrix {
                by_column,
                by_row,
                largest,
                least,
            },
        }
    }

    // The model's rows past the ones scaled here, appended after them. A row's exponents read
    // only its own coefficients and the column exponents, which only the column boxes set, and
    // an appended row has the largest index, so its entries go at the end of each column's
    // line: the scaling grown so is the one `new` builds over the grown model. A single row
    // goes into the column view in place; a batch transposes it once.
    pub(crate) fn append(&mut self, model: &model::Model) {
        let rows = model.by_row();
        let first = self.rows();
        for row in first..rows.count() {
            let line = rows.line(row).into_iter().flatten();
            let (exponent, raw) = Scaling::row_exponents(&self.columns, line.clone());
            let scaled: Vec<(slot::Var, f64)> =
                Scaling::scaled(&self.columns, exponent, line).collect();
            self.matrix.largest = scaled
                .iter()
                .fold(self.matrix.largest, |largest: f64, &(_, value)| {
                    largest.max(value.abs())
                });
            self.matrix.least = self.matrix.least.min(exponent);
            self.rows.exponents.push(exponent);
            self.rows.raw.push(raw);
            self.matrix.by_row.push(scaled);
        }

        match rows.count().checked_sub(first) {
            Some(1) => {
                let row = slot::Row::from_slot(first);
                if let Some(line) = self.matrix.by_row.line(first) {
                    self.matrix.by_column.extend_across(row, line);
                }
            }
            Some(0) | None => {}
            Some(_) => self.matrix.by_column = self.matrix.by_row.transposed(self.structurals),
        }
    }

    // From the largest scaled cost |c_j|·2^k_j, which is the cost the iterations price with.
    pub(crate) fn objective_exponent(&self, costs: &[(slot::Var, i64)]) -> i32 {
        let largest = costs
            .iter()
            .filter(|&&(_, cost)| cost != 0)
            .map(|&(var, cost)| {
                Scaling::ceil_log2(cost.unsigned_abs()) + self.columns.exponent(var)
            })
            .max()
            .unwrap_or(0);

        (largest - policy::OBJECTIVE_SCALE_EXPONENT).max(0)
    }

    // x_j = 2^k_j · x̃_j for a structural; 1 for a logical.
    pub(crate) fn column_factor(&self, var: slot::Var) -> f64 {
        Scaling::power(self.columns.exponent(var))
    }

    #[inline]
    pub(crate) fn column_exponents_slice(&self) -> &[i32] {
        self.columns.exponents.values()
    }

    #[inline]
    pub(crate) fn row_exponents_slice(&self) -> &[i32] {
        self.rows.exponents.values()
    }

    #[inline]
    pub(crate) fn row_raw_exponents_slice(&self) -> &[i32] {
        self.rows.raw.values()
    }

    // The least exponent over every column and row: no variable's reduced cost is hidden by
    // more than 2^(s − least) under an objective exponent s. 0 for a model with neither.
    pub(crate) fn least(&self) -> i32 {
        if self.matrix.least == i32::MAX {
            0
        } else {
            self.matrix.least
        }
    }

    pub(crate) fn same_for_kept(&self, old: &Scaling, kept: &[bool]) -> bool {
        if self.columns != old.columns || self.width != old.width {
            return false;
        }
        let mut new_slot = 0_u32;
        for (old_slot, &keep) in (0_u32..).zip(kept) {
            if keep {
                if self.exponent(slot::Row::from_slot(new_slot))
                    != old.exponent(slot::Row::from_slot(old_slot))
                {
                    return false;
                }
                new_slot = new_slot.saturating_add(1);
            }
        }
        true
    }

    pub(crate) fn exponent(&self, row: slot::Row) -> Option<i32> {
        self.rows.exponents.get(row).copied()
    }

    pub(crate) fn factor(&self, row: slot::Row) -> Option<f64> {
        self.exponent(row).map(|exponent| Scaling::power(-exponent))
    }

    // The scale of a variable's box: its row's for a logical, 2^-k_j for a structural.
    pub(crate) fn box_factor(&self, var: slot::Var) -> f64 {
        match self.logical(var) {
            Some(row) => self.factor(row).unwrap_or(1.0),
            None => Scaling::power(-self.columns.exponent(var)),
        }
    }

    pub(crate) fn width(&self) -> Width {
        self.width
    }

    // The exponent a variable's primal tolerance is held at in model units under the strict
    // tolerance and by the vertex check: its scale, with what the column scales add to it capped
    // at 2^STRICT_COLUMN_LIMIT.
    pub(crate) fn primal_exponent(&self, var: slot::Var) -> i32 {
        let limit = policy::STRICT_COLUMN_LIMIT;

        match self.logical(var) {
            Some(row) => {
                let scaled = self.exponent(row).unwrap_or(0);
                let raw = self.rows.raw.get(row).copied().unwrap_or(0);
                scaled.min(raw.saturating_add(limit))
            }
            None => self.columns.exponent(var).min(limit),
        }
    }

    // What the strict tolerance multiplies the loose one by, in the variable's scaled units: a
    // power of two, at most 2^-STRICT_SHIFT.
    pub(crate) fn strict(&self, var: slot::Var) -> f64 {
        let scale = match self.logical(var) {
            Some(row) => self.exponent(row).unwrap_or(0),
            None => self.columns.exponent(var),
        };

        Scaling::power(self.primal_exponent(var) - scale - policy::STRICT_SHIFT)
    }

    pub(crate) fn structurals(&self) -> u32 {
        self.structurals
    }

    pub(crate) fn rows(&self) -> u32 {
        self.rows.exponents.count()
    }

    pub(crate) fn largest(&self) -> f64 {
        self.matrix.largest
    }

    /// The largest scaled magnitude over the smallest nonzero one, the 1 of the logicals included:
    /// how far one pivot can carry a violation.
    pub(crate) fn spread(&self) -> f64 {
        let entries = (0..self.matrix.by_row.count())
            .filter_map(|row| self.matrix.by_row.line_slices(row))
            .flat_map(|(_, values)| values)
            .filter(|value| **value != 0.0);
        let smallest = entries.fold(1.0_f64, |least, value| least.min(value.abs()));
        self.matrix.largest / smallest
    }

    pub(crate) fn by_column(&self) -> &sparse::Lines<slot::Row, f64> {
        &self.matrix.by_column
    }

    pub(crate) fn by_row(&self) -> &sparse::Lines<slot::Var, f64> {
        &self.matrix.by_row
    }

    pub(crate) fn logical(&self, var: slot::Var) -> Option<slot::Row> {
        let slot = u32::try_from(var.slot()).ok()?;

        slot.checked_sub(self.structurals)
            .filter(|&row| row < self.rows())
            .map(slot::Row::from_slot)
    }

    pub(crate) fn logical_of(&self, row: slot::Row) -> Option<slot::Var> {
        u32::try_from(row.slot())
            .ok()
            .and_then(|row| row.checked_add(self.structurals))
            .map(slot::Var::from_slot)
    }

    pub(crate) fn entries(
        &self,
        var: slot::Var,
    ) -> Result<impl Iterator<Item = (slot::Row, f64)> + '_, session::InvariantError> {
        let logical = self.logical(var).map(|row| (row, -1.0));
        let structural = match logical {
            Some(_) => None,
            None => Some(
                u32::try_from(var.slot())
                    .ok()
                    .and_then(|column| self.matrix.by_column.line(column))
                    .ok_or(session::InvariantError {
                        at: &"scale::entries",
                    })?,
            ),
        };

        Ok(logical.into_iter().chain(structural.into_iter().flatten()))
    }

    pub(crate) fn add_column(
        &self,
        var: slot::Var,
        times: f64,
        target: &mut scattered::Scattered<slot::Row>,
    ) -> Result<(), session::InvariantError> {
        for (row, value) in self.entries(var)? {
            target.add(row, value * times, scattered::Mode::Sparse)?;
        }
        Ok(())
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn dot(
        &self,
        var: slot::Var,
        values: &index::Vec<slot::Row, f64>,
    ) -> Result<f64, session::InvariantError> {
        self.dot_counted(var, values).map(|(total, _)| total)
    }

    pub(crate) fn dot_counted(
        &self,
        var: slot::Var,
        values: &index::Vec<slot::Row, f64>,
    ) -> Result<(f64, u64), session::InvariantError> {
        let mut total = 0.0;
        let mut entries: u64 = 0;
        for (row, value) in self.entries(var)? {
            total += value
                * values
                    .get(row)
                    .copied()
                    .ok_or(session::InvariantError { at: &"scale::dot" })?;
            entries = entries.saturating_add(1);
        }
        Ok((total, entries))
    }

    pub(super) fn floor_log2(value: u64) -> i32 {
        63 - i32::try_from(value.leading_zeros()).unwrap_or(63)
    }

    // A row's exponent with the column exponents and without them, from its entries in model
    // units.
    pub(super) fn row_exponents(
        columns: &Columns,
        line: impl Iterator<Item = (slot::Var, i64)> + Clone,
    ) -> (i32, i32) {
        let magnitudes = line
            .filter(|&(_, value)| value != 0)
            .map(|(var, value)| (var, Scaling::floor_log2(value.unsigned_abs())));

        (
            Scaling::row_exponent(
                magnitudes
                    .clone()
                    .map(|(var, magnitude)| magnitude + columns.exponent(var)),
            ),
            Scaling::row_exponent(magnitudes.map(|(_, magnitude)| magnitude)),
        )
    }

    // A row's entries as the iterations see them: 2^-e_i · a_ij · 2^k_j.
    fn scaled<'c>(
        columns: &'c Columns,
        exponent: i32,
        line: impl Iterator<Item = (slot::Var, i64)> + 'c,
    ) -> impl Iterator<Item = (slot::Var, f64)> + 'c {
        let factor = Scaling::power(-exponent);

        line.map(move |(var, value)| {
            let column = Scaling::power(columns.exponent(var));
            (var, value as f64 * factor * column)
        })
    }

    // From ⌊log2 |ã_ij|⌋ of the row's nonzeros, before row scaling.
    fn row_exponent(magnitudes: impl Iterator<Item = i32>) -> i32 {
        let range = magnitudes.fold(None, |range: Option<(i32, i32)>, magnitude| {
            Some(range.map_or((magnitude, magnitude), |(smallest, largest)| {
                (smallest.min(magnitude), largest.max(magnitude))
            }))
        });

        range.map_or(0, |(smallest, largest)| {
            (smallest + largest + 1).div_euclid(2)
        })
    }

    fn ceil_log2(value: u64) -> i32 {
        if value <= 1 {
            return 0;
        }

        Scaling::floor_log2(value - 1) + 1
    }
}

impl Width {
    pub(super) fn of(model: &model::Model) -> Width {
        let largest = model
            .boxes()
            .iter()
            .map(|(_, bounds)| {
                bounds
                    .lower()
                    .unsigned_abs()
                    .max(bounds.upper().unsigned_abs())
            })
            .max()
            .unwrap_or(0);

        // A steering side stands for an infinite one, which reaches past every box whatever
        // finite value the caller wrote for it. Read at that value, a steering box of 2^36 left
        // the LP scaled, its column took the scale 2^32, the objective's exponent rose with it to
        // 37, a narrow column's cost of 1,000 read as 7·10^-9, inside the dual tolerance, and the
        // engine stopped optimal at a vertex its exact reduced costs showed was not, by
        // thousands. Wide, the column scales stop at 2^WIDE_COLUMN_SCALE_LIMIT. A steered LP
        // whose boxes all stay below 2^CHECKED_BOX_EXPONENT stays narrow: its column scales stay
        // within 2^STRICT_COLUMN_LIMIT, under either cap, so the steering side lifts nothing.
        let steered_scaled = model.steered() && largest >= 1 << policy::CHECKED_BOX_EXPONENT;
        if steered_scaled || largest >= 1 << policy::WIDE_BOX_EXPONENT {
            Width::Wide
        } else if largest >= 1 << policy::CHECKED_BOX_EXPONENT {
            Width::Scaled
        } else {
            Width::Narrow
        }
    }
}

// Each structural's power-of-two scale x_j = 2^k_j · x̃_j. Row scaling cannot balance a row that
// pairs a binary with a money column whose box spans 10^8 cents: the money column's pivot-row
// entries come out far below the pivot tolerance while |α_rj|·(u_j − l_j), which is what the
// ratio test and the certificate weigh, stays large. Dividing a wide box down to a few units
// puts that weight back into |α_rj|. Narrow boxes keep k_j = 0. On a wide LP the scales stop at
// 2^WIDE_COLUMN_SCALE_LIMIT: at 2^32 a row over a wide column alone is scaled by 2^-32, its
// entries for the narrow columns that must repair it fall below the pivot tolerance, and the
// solve ends in pivot instability.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Columns {
    pub(super) exponents: index::Vec<slot::Var, i32>,
}

impl Columns {
    pub(super) fn new(model: &model::Model, width: Width) -> Columns {
        let limit = match width {
            Width::Narrow | Width::Scaled => policy::COLUMN_SCALE_LIMIT,
            Width::Wide => policy::WIDE_COLUMN_SCALE_LIMIT,
        };
        let mut exponents = index::Vec::with_capacity(model.boxes().len());
        for (_, bounds) in model.boxes().iter() {
            let largest = bounds
                .lower()
                .unsigned_abs()
                .max(bounds.upper().unsigned_abs());
            exponents.push(Columns::exponent_of(largest, limit));
        }

        Columns { exponents }
    }

    // 0 for a logical, whose scale is its row's.
    pub(super) fn exponent(&self, var: slot::Var) -> i32 {
        self.exponents.get(var).copied().unwrap_or(0)
    }

    // i32::MAX for a model with no column.
    fn least(&self) -> i32 {
        self.exponents
            .values()
            .iter()
            .copied()
            .fold(i32::MAX, i32::min)
    }

    fn exponent_of(largest: u64, limit: i32) -> i32 {
        if largest <= 1 << policy::COLUMN_SCALE_WIDE {
            return 0;
        }

        let length = Scaling::floor_log2(largest) + 1;
        (length - policy::COLUMN_SCALE_BITS).clamp(0, limit)
    }
}

#[cfg(test)]
mod tests;
