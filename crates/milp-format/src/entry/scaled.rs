//! Exact lowering of an MPS file through its derived rational scaling into an integer instance.
//!
//! Produces a canonical minimized [`crate::instance::Instance`], exact column finiteness sides,
//! original integrality kinds, objective rescaling map, and any integer column emptied by inward
//! rounding. Preserves reader refusal ordering (`DuplicateEntry`, `InfiniteRow`) before checking
//! scaled representability.

use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, ToPrimitive as _};

use milp_exact::decimal;

use crate::entry::{self, BOUND_LIMIT, ColumnSide, activity, boxing, scaling};
use crate::instance;
use crate::mps;

/// Scaled integer instance lowered from an MPS file with exact rescaling metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scaled {
    instance: instance::Instance,
    sides: Vec<(ColumnSide, ColumnSide)>,
    kinds: Vec<instance::Kind>,
    rescale: entry::Rescale,
    as_read: bool,
    emptied: Option<String>,
}

impl Scaled {
    /// Derives exact implied free-side boxing and scaling for `read` under `integrality`, then
    /// lowers it to a canonical integer instance.
    pub fn of(read: &mps::Mps, integrality: entry::Integrality) -> Result<Scaled, entry::Error> {
        let boxing = boxing::Boxing::of(read, integrality)?;
        let boxed = boxing.boxed(read);
        let effective = boxed.as_ref().unwrap_or(read);

        Scaled::on(effective, &scaling::Scaling::of(effective, integrality)?)
    }

    /// Lowers `read` using a previously computed [`scaling::Scaling`].
    pub fn on(read: &mps::Mps, scaling: &scaling::Scaling) -> Result<Scaled, entry::Error> {
        Scaled::refused(read)?;
        if let Some(unrepresentable) = scaling.unrepresentable() {
            return Err(entry::Error::Unrepresentable(unrepresentable.clone()));
        }

        let offset = scaling.objective().offset()?;
        let fault = || entry::Error::ScalingInvariant;
        let whole = |value: BigRational| {
            value
                .is_integer()
                .then(|| value.to_integer().to_i64())
                .flatten()
        };
        let side = |value: Option<&BigInt>| match value {
            Some(value) => value.to_i64().map(ColumnSide::Finite).ok_or_else(fault),
            None => Ok(ColumnSide::Free),
        };
        let mut lowered = instance::Instance::new(read.name().to_owned());
        let mut boxes = Vec::with_capacity(read.columns().len());
        for (listed, column) in read.columns().iter().zip(scaling.columns()) {
            let (lower, upper) = (side(column.lower())?, side(column.upper())?);
            lowered.column(
                listed.name.clone(),
                lower.finite().unwrap_or(-BOUND_LIMIT),
                upper.finite().unwrap_or(BOUND_LIMIT),
                column.kind(),
            );
            boxes.push((lower, upper));
        }

        let objective = read.objective();
        let sigma = scaling.objective().sigma();
        let free = |row: usize| {
            read.rows()
                .get(row)
                .is_some_and(|listed| listed.kind == mps::Kind::Free)
        };
        let negated = |value: BigRational, row: usize| match read.sense() {
            mps::Sense::Maximise if free(row) => -value,
            _ => value,
        };
        let whole_integer = |value: &decimal::Decimal| -> Option<BigInt> {
            let exponent = u32::try_from(value.exponent()).ok()?;
            Some(match exponent {
                0 => value.mantissa(),
                power => value.mantissa() * BigInt::from(10).pow(power),
            })
        };
        let multipliers: Vec<BigRational> = (0..read.rows().len())
            .map(|index| match objective == Some(index) {
                true => sigma.clone(),
                false => scaling.multiplier(index),
            })
            .collect();
        let integer_multipliers: Vec<Option<BigInt>> = multipliers
            .iter()
            .map(|multiplier| multiplier.is_integer().then(|| multiplier.to_integer()))
            .collect();
        let mut terms: Vec<Option<Vec<instance::Term>>> =
            read.rows().iter().map(|_| Some(Vec::new())).collect();
        for (at, (listed, column)) in read.columns().iter().zip(scaling.columns()).enumerate() {
            let at = u32::try_from(at).map_err(|_| mps::Error::TooLarge)?;
            let unit_scale = column.scale().is_one();
            for entry in listed.entries.iter().filter(|entry| !entry.value.is_zero()) {
                let (Some(slot), Some(multiplier)) =
                    (terms.get_mut(entry.row), multipliers.get(entry.row))
                else {
                    return Err(fault());
                };
                let int_mult = integer_multipliers.get(entry.row).and_then(Option::as_ref);
                let exact = if unit_scale
                    && let Some(mult) = int_mult
                    && let Some(integer) = whole_integer(&entry.value)
                {
                    let product = match mult.is_one() {
                        true => integer,
                        false => integer * mult,
                    };
                    let signed = match read.sense() {
                        mps::Sense::Maximise if free(entry.row) => -product,
                        _ => product,
                    };
                    signed.to_i64()
                } else {
                    let value = negated(
                        entry.value.rational() * multiplier / column.scale(),
                        entry.row,
                    );
                    whole(value)
                };
                match (exact, slot.as_mut()) {
                    (Some(value), Some(row)) => row.push(instance::Term { column: at, value }),
                    (None, Some(_)) if objective != Some(entry.row) && free(entry.row) => {
                        *slot = None;
                    }
                    (None, Some(_)) => return Err(fault()),
                    (_, None) => {}
                }
            }
        }

        let ranged: BTreeSet<usize> = read.ranges().iter().map(|entry| entry.row).collect();
        let sides = read.sides()?;
        for (index, ((listed, terms), (lower, upper))) in
            read.rows().iter().zip(terms).zip(&sides).enumerate()
        {
            let multiplier = multipliers.get(index).ok_or_else(fault)?;
            let scaled =
                |value: &decimal::Decimal| whole(value.rational() * multiplier).ok_or_else(fault);
            let Some(terms) = terms else {
                continue;
            };
            let ranged = ranged.contains(&index);
            let range = match (listed.kind, lower, upper) {
                (mps::Kind::Free, _, _) => {
                    lowered.objective(listed.name.clone(), terms);
                    continue;
                }
                (mps::Kind::Equal, Some(lower), Some(_)) if !ranged => {
                    instance::Range::Equal(scaled(lower)?)
                }
                (_, Some(lower), Some(upper)) => instance::Range::Between {
                    lower: scaled(lower)?,
                    upper: scaled(upper)?,
                },
                (_, Some(lower), None) if !ranged => instance::Range::AtLeast(scaled(lower)?),
                (_, None, Some(upper)) if !ranged => instance::Range::AtMost(scaled(upper)?),
                (_, _, _) => return Err(fault()),
            };
            lowered.row(listed.name.clone(), terms, range);
        }

        Ok(Scaled {
            instance: lowered,
            sides: boxes,
            kinds: read.kinds(),
            rescale: entry::Rescale::new(
                scaling
                    .columns()
                    .iter()
                    .enumerate()
                    .filter(|(_, column)| !column.scale().is_one())
                    .map(|(at, column)| (at, column.scale().clone()))
                    .collect(),
                sigma.clone(),
                offset,
            ),
            as_read: scaling.identity(),
            emptied: read
                .columns()
                .iter()
                .zip(scaling.columns())
                .find(|(_, column)| column.emptied())
                .map(|(listed, _)| listed.name.clone()),
        })
    }

    /// Lowered integer instance in minimized sense.
    pub fn instance(&self) -> &instance::Instance {
        &self.instance
    }

    /// Per-column `(lower, upper)` sides preserving free vs finite status.
    pub fn sides(&self) -> &[(ColumnSide, ColumnSide)] {
        &self.sides
    }

    /// Original integrality kinds of the MPS file before any relaxation.
    pub fn kinds(&self) -> &[instance::Kind] {
        &self.kinds
    }

    /// Rescaling map back to the original MPS units.
    pub fn rescale(&self) -> &entry::Rescale {
        &self.rescale
    }

    /// Returns `true` if every column/row/objective scale is `1` and the offset is `0`.
    pub fn as_read(&self) -> bool {
        self.as_read
    }

    /// Name of the first integer column whose box became empty after inward rounding, if any.
    pub fn emptied(&self) -> Option<&str> {
        self.emptied.as_deref()
    }

    /// Classifies the primary objective's variable shape over `self.kinds()`.
    pub fn shape(&self) -> entry::Shape {
        let objective = self
            .instance
            .objectives
            .first()
            .map_or(&[][..], |obj| obj.terms.as_slice());
        let is_int = |col: u32| {
            usize::try_from(col)
                .ok()
                .and_then(|slot| self.kinds.get(slot))
                .is_some_and(|kind| *kind == instance::Kind::Integer)
        };
        let any_int = self.kinds.contains(&instance::Kind::Integer);
        let all_int = objective.iter().all(|term| is_int(term.column));

        match (any_int, all_int) {
            (false, _) => entry::Shape::Linear,
            (true, true) => entry::Shape::Integer,
            (true, false) => entry::Shape::Mixed,
        }
    }

    /// Greatest common divisor of the primary objective's scaled integer costs and offset (`>= 1`).
    pub fn objective_grid(&self) -> i128 {
        let objective = self
            .instance
            .objectives
            .first()
            .map_or(&[][..], |obj| obj.terms.as_slice());
        let divisor = objective
            .iter()
            .map(|term| i128::from(term.value).abs())
            .chain([self.rescale.offset().saturating_abs()])
            .fold(0_i128, |left, right| {
                let (mut a, mut b) = (left, right);
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                a
            });

        divisor.max(1)
    }

    /// Returns an activity analyzer for this scaled instance and its column sides.
    pub fn activity(&self) -> activity::Activity<'_> {
        activity::Activity::new(&self.instance, &self.sides)
    }

    fn refused(read: &mps::Mps) -> Result<(), entry::Error> {
        if let Some(listed) = read.columns().iter().find(|listed| {
            let rows: Vec<usize> = listed
                .entries
                .iter()
                .filter(|entry| !entry.value.is_zero())
                .map(|entry| entry.row)
                .collect();
            rows.iter().collect::<BTreeSet<_>>().len() < rows.len()
        }) {
            return Err(mps::Error::DuplicateEntry {
                column: listed.name.clone(),
            }
            .into());
        }

        let ranged: BTreeSet<usize> = read.ranges().iter().map(|entry| entry.row).collect();
        let sides = read.sides()?;
        for (index, (listed, (lower, upper))) in read.rows().iter().zip(&sides).enumerate() {
            let ranged = ranged.contains(&index);
            let finite = match (listed.kind, lower, upper) {
                (mps::Kind::Free, _, _) | (_, Some(_), Some(_)) => true,
                (_, Some(_), None) | (_, None, Some(_)) => !ranged,
                (_, None, None) => false,
            };
            if !finite {
                return Err(mps::Error::InfiniteRow {
                    row: listed.name.clone(),
                }
                .into());
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::entry::{Integrality, scaled, scaling};
    use crate::{instance, mps};

    #[test]
    fn fast_path_scaling_matches_rational_exact_values_on_mixed_and_maximise_models() {
        let mps_text = "\
NAME          MIXED_SCALE
OBJSENSE
 MAX
ROWS
 N  OBJ
 N  ALT_FREE
 N  ALT_DROP
 L  R_INT
 G  R_FRAC
 E  R_COPRIME
COLUMNS
    x_cont    OBJ               0.25   ALT_FREE            6.
    x_cont    ALT_DROP            3.   R_INT               2.
    x_cont    R_FRAC            0.25   R_COPRIME           7.
    MARK0000  'MARKER'                 'INTORG'
    x_int1    OBJ               200.   ALT_FREE            1.
    x_int1    ALT_DROP            1.   R_INT              4e1
    x_int1    R_FRAC             0.5   R_COPRIME           6.
    x_int2    OBJ               300.   ALT_FREE           -2.
    x_int2    R_INT              6e1   R_FRAC              2.
    x_int2    R_COPRIME          10.
    MARK0001  'MARKER'                 'INTEND'
RHS
    rhs       R_INT             100.   R_FRAC              1.5
    rhs       R_COPRIME          25.
BOUNDS
 UP bnd       x_cont              2.5
 UP bnd       x_int1              5.
 LO bnd       x_int2              1.
 UP bnd       x_int2              4.
ENDATA
";
        let read = mps::Mps::parse(mps_text).unwrap();
        let sc = scaling::Scaling::of(&read, Integrality::Kept).unwrap();
        let lowered = scaled::Scaled::on(&read, &sc).unwrap();
        let inst = lowered.instance();

        assert_eq!(sc.columns().first().unwrap().scale().to_string(), "2");
        assert_eq!(sc.columns().get(1).unwrap().scale().to_string(), "1");
        assert_eq!(sc.columns().get(2).unwrap().scale().to_string(), "1");

        assert_eq!(
            inst.objectives.first().unwrap().terms,
            vec![
                instance::Term {
                    column: 0,
                    value: -1
                },
                instance::Term {
                    column: 1,
                    value: -1600
                },
                instance::Term {
                    column: 2,
                    value: -2400
                },
            ]
        );
        assert_eq!(inst.objectives.len(), 2);
        let alt_free = inst.objectives.get(1).unwrap();
        assert_eq!(alt_free.name, "ALT_FREE");
        assert_eq!(
            alt_free.terms,
            vec![
                instance::Term {
                    column: 0,
                    value: -3
                },
                instance::Term {
                    column: 1,
                    value: -1
                },
                instance::Term {
                    column: 2,
                    value: 2
                },
            ]
        );

        let r_int = inst.rows.iter().find(|r| r.name == "R_INT").unwrap();
        assert_eq!(
            r_int.terms,
            vec![
                instance::Term {
                    column: 0,
                    value: 1
                },
                instance::Term {
                    column: 1,
                    value: 40
                },
                instance::Term {
                    column: 2,
                    value: 60
                },
            ]
        );
        assert_eq!(r_int.range, instance::Range::AtMost(100));

        let r_frac = inst.rows.iter().find(|r| r.name == "R_FRAC").unwrap();
        assert_eq!(
            r_frac.terms,
            vec![
                instance::Term {
                    column: 0,
                    value: 1
                },
                instance::Term {
                    column: 1,
                    value: 4
                },
                instance::Term {
                    column: 2,
                    value: 16
                },
            ]
        );
        assert_eq!(r_frac.range, instance::Range::AtLeast(12));

        let r_coprime = inst.rows.iter().find(|r| r.name == "R_COPRIME").unwrap();
        assert_eq!(
            r_coprime.terms,
            vec![
                instance::Term {
                    column: 0,
                    value: 7
                },
                instance::Term {
                    column: 1,
                    value: 12
                },
                instance::Term {
                    column: 2,
                    value: 20
                },
            ]
        );
        assert_eq!(r_coprime.range, instance::Range::Equal(50));
    }
}
