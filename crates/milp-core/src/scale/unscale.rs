//! Conversion of values between the scaled and the original space.

use milp_exact::{PositiveRational, Rational};

use super::Error;
use crate::coord::{OrigCol, OrigRow};
use crate::index::IndexVec;

/// Exact positive factors relating a scaled problem to the raw problem it came from.
///
/// With column scales `s`, row scales `r`, and objective scales `t`, the original variables are
/// `x = s * x'`, a scaled row is `r` times the original row, and a scaled objective is `t` times
/// the original objective, offset included. All tables are indexed as in the raw problem.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaleFactors {
    cols: IndexVec<OrigCol, PositiveRational>,
    rows: IndexVec<OrigRow, PositiveRational>,
    objs: Vec<PositiveRational>,
}

impl ScaleFactors {
    /// Bundles positive column, row, and objective scale factors.
    pub(super) const fn new(
        cols: IndexVec<OrigCol, PositiveRational>,
        rows: IndexVec<OrigRow, PositiveRational>,
        objs: Vec<PositiveRational>,
    ) -> ScaleFactors {
        ScaleFactors { cols, rows, objs }
    }

    /// Returns the column scales; integral columns have a scale of one.
    #[must_use]
    pub const fn col_scales(&self) -> &IndexVec<OrigCol, PositiveRational> {
        &self.cols
    }

    /// Returns the scale of every raw row; free rows have a scale of one.
    #[must_use]
    pub const fn row_scales(&self) -> &IndexVec<OrigRow, PositiveRational> {
        &self.rows
    }

    /// Returns the objective scales.
    #[must_use]
    pub fn obj_scales(&self) -> &[PositiveRational] {
        &self.objs
    }

    /// Converts a scaled value of `col` to the original space.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownCol`] when `col` does not exist.
    pub fn unscale_value(&self, col: OrigCol, value: &Rational) -> Result<Rational, Error> {
        Ok(self.col_scale(col)? * value)
    }

    /// Converts an original value of `col` to the scaled space.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownCol`] when `col` does not exist.
    pub fn scale_value(&self, col: OrigCol, value: &Rational) -> Result<Rational, Error> {
        Ok(value / self.col_scale(col)?)
    }

    /// Converts a scaled point to the original space.
    ///
    /// # Errors
    ///
    /// Returns [`Error::PointLength`] unless `point` has one value per column.
    pub fn unscale_solution(
        &self,
        point: &IndexVec<OrigCol, Rational>,
    ) -> Result<IndexVec<OrigCol, Rational>, Error> {
        if point.len() != self.cols.len() {
            return Err(Error::PointLength {
                expected: self.cols.len(),
                actual: point.len(),
            });
        }
        let scales = self.cols.iter().map(|(_, scale)| scale);
        Ok(scales
            .zip(point.iter())
            .map(|(scale, (_, value))| scale * value)
            .collect())
    }

    /// Converts a value of the scaled objective at position `index` to the original objective.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidObjectiveIndex`] when there is no such objective.
    pub fn unscale_objective(&self, index: usize, value: &Rational) -> Result<Rational, Error> {
        let scale = self
            .objs
            .get(index)
            .ok_or(Error::InvalidObjectiveIndex { index })?;
        Ok(value / scale)
    }

    fn col_scale(&self, col: OrigCol) -> Result<&PositiveRational, Error> {
        self.cols.get(col).ok_or(Error::UnknownCol { col })
    }
}
