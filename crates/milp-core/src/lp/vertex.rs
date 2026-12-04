//! LP relaxation primal points.

use crate::lp::{column, map};
use crate::model::column as core_column;

/// An LP primal relaxation point indexed by column slot.
///
/// Tried as an integer candidate only when every integer column lies within
/// [`Vertex::INTEGRALITY`] of an integer; exact feasibility and objective value are then
/// decided in integer arithmetic.
#[derive(Clone, Debug, PartialEq)]
pub struct Vertex {
    values: Vec<f64>,
}

impl Vertex {
    /// Maximum distance from the nearest integer for an integer column to be treated as integral.
    pub const INTEGRALITY: f64 = 1e-6;

    /// Creates a vertex from primal values in column slot order.
    pub fn new(values: Vec<f64>) -> Vertex {
        Vertex { values }
    }

    /// Returns the primal value of column `id`, or `0.0` if out of range.
    pub fn value(&self, id: column::Id) -> f64 {
        self.values.get(id.slot()).copied().unwrap_or(0.0)
    }

    /// Returns the distance from column `id`'s value to its nearest integer.
    pub fn deviation(&self, id: column::Id) -> f64 {
        let value = self.value(id);

        (value - value.round()).abs()
    }

    /// Returns whether every integer column in `map` lies within [`Vertex::INTEGRALITY`] of an
    /// integer.
    pub fn integral(&self, map: &map::Map) -> bool {
        map.columns().all(|(id, integrality)| {
            integrality == core_column::Integrality::Continuous
                || self.deviation(id) <= Vertex::INTEGRALITY
        })
    }

    /// Returns all column values rounded to their nearest `i64` (or `0` when out of exact `f64`
    /// integer range).
    pub fn rounded(&self) -> Vec<i64> {
        self.values
            .iter()
            .map(|value| Vertex::whole(*value))
            .collect()
    }

    /// Returns column `id`'s value rounded to its nearest `i64`.
    pub fn rounded_at(&self, id: column::Id) -> i64 {
        Vertex::whole(self.value(id))
    }

    // Zero for a value out of the range an f64 holds every integer of.
    fn whole(value: f64) -> i64 {
        let rounded = value.round();

        if rounded.is_finite() && rounded.abs() < 9.0e15 {
            rounded as i64
        } else {
            0
        }
    }
}
