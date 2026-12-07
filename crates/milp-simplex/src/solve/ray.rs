//! Exact integral edge directions out of an optimal basis.
//!
//! An unbounded edge read exactly from the basis the engine stands at, because over steering boxes the engine always ends at a vertex and the edge out of it along a ray candidate is the direction that candidate names.

use milp_exact::{integer, wide};

use crate::bound::{effort, kernel};
use crate::engine::{self, basis};
use crate::index::Key as _;
use crate::model::column;
use crate::slot;

/// An exact integral direction over structural columns in model units, reduced to lowest terms.
///
/// Returned by [`crate::solve::solution::View::ray`] for a nonbasic column leaving its side: every
/// row whose logical is nonbasic keeps its activity constant along this direction, every other
/// nonbasic structural column stays fixed, and the basic structural columns move according to
/// the basis equations.
///
/// Construction does not certify that the direction is an unbounded ray of the caller's
/// problem; callers verify feasibility and objective improvement against their own rows and
/// bounds.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ray {
    entries: Vec<(column::Id, i128)>,
}

impl Ray {
    pub(crate) fn new(entries: Vec<(column::Id, i128)>) -> Ray {
        Ray { entries }
    }

    /// Returns the non-zero `(column, value)` entries in ascending [`column::Id`] order.
    pub fn entries(&self) -> &[(column::Id, i128)] {
        &self.entries
    }

    // The edge out of the basis along `column`, nonbasic at a side, away from that side: down
    // from its lower side, up from its upper one. None where it is basic, the system is past the
    // exact kernel's size or 384 bits, or an entry leaves i128. It pivots and counts nothing.
    pub(crate) fn edge(engine: &engine::Engine, column: column::Id) -> Option<Ray> {
        let model = engine.model();
        let partition = engine.state().partition();
        let entering = slot::Var::from(column);
        let step: i64 = match basis::Status::from(partition.status(entering).ok()?) {
            basis::Status::Lower => -1,
            basis::Status::Upper => 1,
            basis::Status::Basic => return None,
        };

        // The unknowns: each basic structural, by its slot among them.
        let mut unknown_of = vec![None; usize::try_from(model.columns()).ok()?];
        let mut basic = Vec::new();
        for slot in 0..model.columns() {
            if partition.is_basic(slot::Var::from_slot(slot)).ok()? {
                *unknown_of.get_mut(usize::try_from(slot).ok()?)? =
                    Some(u32::try_from(basic.len()).ok()?);
                basic.push(slot);
            }
        }

        // One equation per row whose logical stays at its side: Σ a_ij d_j = −a_iq · step over
        // the basic structurals j.
        let mut equations = Vec::new();
        for row in 0..model.rows() {
            let logical = engine.scaling().logical_of(slot::Row::from_slot(row))?;
            if partition.is_basic(logical).ok()? {
                continue;
            }
            let mut terms = Vec::new();
            let mut moved = 0_i64;
            for (var, value) in model.by_row().line(row)? {
                if var == entering {
                    moved = value;
                } else if let Some(Some(unknown)) = unknown_of.get(var.slot()) {
                    terms.push((*unknown, value));
                }
            }
            let rhs = wide::Wide::from_i128(-i128::from(moved) * i128::from(step));
            equations.push((terms, integer::Fraction::integer(rhs)));
        }
        if equations.len() != basic.len() {
            return None;
        }

        // A view's reading, which counts nothing, as its comment says.
        let mut allowance = kernel::LARGEST;
        let solved = kernel::solve(
            &equations,
            u32::try_from(basic.len()).ok()?,
            (&mut allowance, &mut effort::Effort::default()),
        )?;
        let values: Vec<(u32, integer::Fraction<wide::Wide>)> = basic
            .into_iter()
            .zip(solved)
            .chain(std::iter::once((
                column.get(),
                integer::Fraction::integer(wide::Wide::from_i128(i128::from(step))),
            )))
            .filter(|(_, value)| !value.is_zero())
            .collect();

        Ray::integral(values)
    }

    // The values over their least common denominator, divided by the numerators' gcd.
    fn integral(mut values: Vec<(u32, integer::Fraction<wide::Wide>)>) -> Option<Ray> {
        values.sort_by_key(|&(slot, _)| slot);
        let mut common = wide::Wide::ONE;
        for (_, value) in &values {
            let shared = common.gcd(value.denominator())?;
            common =
                common.checked_mul(integer::Division::exact(&value.denominator(), &shared)?)?;
        }
        let scaled = values
            .iter()
            .map(|(slot, value)| {
                let factor = integer::Division::exact(&common, &value.denominator())?;
                Some((*slot, value.numerator().checked_mul(factor)?))
            })
            .collect::<Option<Vec<_>>>()?;
        let mut divisor = wide::Wide::ZERO;
        for (_, value) in &scaled {
            divisor = divisor.gcd(*value)?;
        }
        if divisor == wide::Wide::ZERO {
            return None;
        }

        scaled
            .into_iter()
            .map(|(slot, value)| {
                let entry = integer::Division::exact(&value, &divisor)?.to_i128()?;
                Some((column::Id::new(slot), entry))
            })
            .collect::<Option<Vec<_>>>()
            .map(Ray::new)
    }
}
