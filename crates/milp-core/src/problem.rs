//! Canonical immutable MILP problem IR, builder, first-class linear/indicator/cardinality
//! constraints, exact scalar inputs, objectives, lexicographic levels, and structural metadata.

pub mod builder;
pub mod column;
pub mod constraint;
pub mod metadata;
pub mod objective;
pub mod scalar;
pub mod value;

#[cfg(test)]
mod tests;

use thiserror::Error;

use milp_exact::integer;

use crate::space::{lazy, validity};
use crate::{domain, raw, scale};

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct Formulation {
    columns: column::Columns,
    constraints: constraint::Constraints,
    objectives: objective::Objectives,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct MetadataFields {
    tie: metadata::TieOrder,
    priorities: metadata::PriorityOrder,
    annotations: metadata::Annotations,
}

/// Immutable mixed-integer linear program shared across all solver layers.
///
/// Preserves columns, first-class constraints ([`constraint::ConstraintKind::Linear`],
/// [`constraint::ConstraintKind::Indicator`], [`constraint::ConstraintKind::Cardinality`]),
/// minimized objectives and lexicographic levels, tie-breaking order, branching priorities,
/// non-binding steering annotations, optional caller keys, optional lazy constraint families, and
/// optional exact [`scale::Rescale`] back-mappings.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Problem {
    formulation: Formulation,
    metadata: MetadataFields,
    keys: metadata::Keys,
    families: lazy::Families,
    rescale: Option<scale::Rescale>,
}

impl Problem {
    /// Constructs a problem with empty keys, no lazy families, and no rescaling map.
    pub fn new(
        columns: column::Columns,
        constraints: constraint::Constraints,
        objectives: objective::Objectives,
        tie: metadata::TieOrder,
        priorities: metadata::PriorityOrder,
        annotations: metadata::Annotations,
    ) -> Problem {
        Problem {
            formulation: Formulation {
                columns,
                constraints,
                objectives,
            },
            metadata: MetadataFields {
                tie,
                priorities,
                annotations,
            },
            keys: metadata::Keys::default(),
            families: lazy::Families::default(),
            rescale: None,
        }
    }

    /// Attaches an exact [`scale::Rescale`] mapping to this problem.
    #[must_use]
    pub fn with_rescale(self, rescale: scale::Rescale) -> Problem {
        Problem {
            rescale: Some(rescale),
            ..self
        }
    }

    /// Converts a scaled integer [`scale::ScaledSpec`] directly into a canonical [`Problem`],
    /// preserving `spec.rescale`, column integrality, free-side endpoints, normalized linear rows,
    /// and lexicographic level grids.
    pub fn from_scaled_spec(spec: &scale::ScaledSpec) -> Result<Problem, Error> {
        let mut built = builder::Builder::new();
        let mut col_ids = Vec::with_capacity(spec.columns.len());
        let mut col_models = Vec::with_capacity(spec.columns.len());

        for col in &spec.columns {
            let integrality = match col.kind {
                raw::RawVarKind::Integer => column::Integrality::Integer,
                raw::RawVarKind::Continuous => column::Integrality::Continuous,
            };
            let side = |endpoint: domain::Endpoint| match endpoint {
                domain::Endpoint::Finite(value) => column::Side::Finite(value),
                domain::Endpoint::Free => column::Side::Free,
            };
            let col_model =
                column::Column::sided(side(col.lower_side), side(col.upper_side), integrality)
                    .map_err(|_| Error::Engine)?;
            let id = built.sided(col_model).map_err(|_| Error::Engine)?;
            col_ids.push(id);
            col_models.push(col_model);
        }

        for (idx, scaled_row) in spec.rows.iter().enumerate() {
            let tag = u32::try_from(idx).map_err(|_| Error::Engine)?;
            let terms = sum_scaled_terms(&scaled_row.terms, &col_ids)?;
            built
                .add_linear_domain(
                    terms,
                    scaled_row.range,
                    constraint::Origin::Model(constraint::Tag::new(tag)),
                )
                .map_err(|err| match err {
                    builder::Error::Unreachable => Error::Unreachable,
                    _ => Error::Engine,
                })?;
        }

        let obj_count = spec.objectives.len();
        for (idx, scaled_obj) in spec.objectives.iter().enumerate() {
            let terms = sum_scaled_terms(&scaled_obj.terms, &col_ids)?;
            let obj_id = built.objective(terms.clone()).map_err(|_| Error::Engine)?;
            let is_last = idx + 1 == obj_count;
            let position = match is_last {
                true => objective::Position::Last,
                false => objective::Position::Earlier,
            };
            let level_slot = u32::try_from(idx).map_err(|_| Error::Engine)?;
            let level_id = objective::LevelId::new(level_slot);
            let level_row = match (!is_last, terms.is_empty()) {
                (true, false) => maybe_add_level_row(&mut built, &col_models, level_id, &terms)?,
                _ => None,
            };
            let grid = derive_grid(&col_models, &terms, 0);
            built
                .level(objective::Level::new(
                    obj_id,
                    0,
                    grid,
                    objective::HoldRule::Exact,
                    level_row,
                    position,
                ))
                .map_err(|_| Error::Engine)?;
        }

        let problem = built
            .build()
            .map_err(|_| Error::Engine)?
            .with_rescale(spec.rescale.clone());

        Ok(problem)
    }

    /// Attaches opaque caller [`metadata::Keys`] to the problem, returning [`Error::Keys`] unless
    /// they are empty or have one entry per column and per constraint.
    pub fn keyed(self, keys: metadata::Keys) -> Result<Problem, Error> {
        if !keys.fits(
            self.formulation.columns.len(),
            self.formulation.constraints.len(),
        ) {
            return Err(Error::Keys);
        }

        Ok(Problem { keys, ..self })
    }

    /// Attaches [`lazy::Families`] in strictly increasing id order over known columns with
    /// disjoint support and owned sets, returning [`Error::Families`] otherwise.
    #[must_use = "returns the updated problem or a family-validation error"]
    pub fn with_families(self, families: lazy::Families) -> Result<Problem, Error> {
        let held = |id: &column::Id| self.formulation.columns.get(*id).is_some();
        let named = families.iter().all(|family| {
            family.support().iter().all(held)
                && family.owned().iter().all(held)
                && family
                    .owned()
                    .iter()
                    .all(|owned| !family.support().contains(owned))
        });
        if !families.ordered() || !named {
            return Err(Error::Families);
        }

        Ok(Problem { families, ..self })
    }

    /// Returns the problem's registered lazy constraint families.
    pub const fn families(&self) -> &lazy::Families {
        &self.families
    }

    /// Returns `true` if the lazy family `id` exists and both its support and owned columns are
    /// all integer.
    pub fn family_integral(&self, id: lazy::Id) -> bool {
        let integer = |col: &column::Id| {
            self.formulation
                .columns
                .get(*col)
                .is_some_and(|col| col.integrality() == column::Integrality::Integer)
        };
        self.family(id).is_some_and(|family| {
            family.support().iter().all(integer) && family.owned().iter().all(integer)
        })
    }

    /// Looks up a registered lazy family by its [`lazy::Id`].
    pub fn family(&self, id: lazy::Id) -> Option<&dyn lazy::LazyFamily> {
        self.families
            .iter()
            .find(|family| family.id() == id)
            .map(|family| {
                let family: &dyn lazy::LazyFamily = family.as_ref();
                family
            })
    }

    /// Returns the problem's column table.
    pub const fn columns(&self) -> &column::Columns {
        &self.formulation.columns
    }

    /// Returns the problem's constraint table (linear, indicator, and cardinality constraints).
    pub const fn constraints(&self) -> &constraint::Constraints {
        &self.formulation.constraints
    }

    /// Returns the problem's objectives and lexicographic levels.
    pub const fn objectives(&self) -> &objective::Objectives {
        &self.formulation.objectives
    }

    /// Returns the problem's tie-breaking order.
    pub const fn tie(&self) -> &metadata::TieOrder {
        &self.metadata.tie
    }

    /// Returns the problem's branching priority order.
    pub const fn priorities(&self) -> &metadata::PriorityOrder {
        &self.metadata.priorities
    }

    /// Returns the problem's steering annotations.
    pub const fn annotations(&self) -> &metadata::Annotations {
        &self.metadata.annotations
    }

    /// Returns the problem's opaque caller keys.
    pub const fn keys(&self) -> &metadata::Keys {
        &self.keys
    }

    /// Returns the exact [`scale::Rescale`] back-mapping if this problem was scaled or oriented
    /// from original user coordinates.
    pub const fn rescale(&self) -> Option<&scale::Rescale> {
        self.rescale.as_ref()
    }

    /// Returns `true` iff every column has finite lower and upper bounds.
    pub const fn boxed(&self) -> bool {
        self.formulation.columns.free() == 0
    }

    /// Computes steering box bounds for each column (finite bounds preserved; free sides given
    /// power-of-two steering bounds).
    pub fn steering_bounds(&self) -> Vec<Result<domain::Bounds, domain::DomainError>> {
        let steering = Steering::of(self);

        self.formulation
            .columns
            .iter()
            .map(|(id, listed)| steering.bounds(id, listed))
            .collect()
    }

    /// Returns global all-levels validity derived from this problem's constraints and column
    /// bounds.
    pub fn validity(&self) -> validity::Validity {
        validity::Validity::new(validity::Reach::AllLevels)
    }
}

/// Errors returned when validating, decorating, or lowering a [`Problem`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum Error {
    /// A constraint's range is unreachable over the columns' finite bounds.
    #[error("a constraint's range is out of reach of its columns' bounds")]
    Unreachable,
    /// The LP engine or lowering pipeline rejected the model.
    #[error("the engine refused the problem")]
    Engine,
    /// A tie entry referenced an unknown or non-integer column.
    #[error("a tie entry names a column the problem does not hold or one that is not integer")]
    Tie,
    /// Keys did not match the problem's column and constraint counts.
    #[error("the keys do not give one per column and one per constraint")]
    Keys,
    /// A column had a free side that the requested operation does not accept.
    #[error("a column has a free side, which this reader does not take")]
    Free,
    /// Lazy families had non-increasing ids or referenced invalid/overlapping columns.
    #[error(
        "a lazy family repeats or breaks the id order, or names a column the problem does not hold"
    )]
    Families,
    /// The enclosing job stopped while building or lowering the problem.
    #[error("the job stopped while it was built")]
    Stopped,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Steering {
    limits: Vec<i64>,
}

impl Steering {
    fn of(problem: &Problem) -> Steering {
        let limit = i128::from(domain::Bounds::LIMIT);
        let columns: Vec<&column::Column> =
            problem.columns().iter().map(|(_, listed)| listed).collect();
        let free = |id: column::Id| {
            columns
                .get(id.slot())
                .is_some_and(|listed| listed.finite().is_none())
        };
        let room = |terms: &[(column::Id, i64)]| {
            let (fixed, weight) =
                terms
                    .iter()
                    .fold((0_i128, 0_i128), |(fixed, weight), (id, value)| {
                        let value = i128::from(*value).abs();
                        let (magnitude, free) =
                            columns.get(id.slot()).map_or((0, false), |listed| {
                                let reach = |side: column::Side| {
                                    side.finite().map_or(0, |side| i128::from(side).abs())
                                };
                                (
                                    reach(listed.lower()).max(reach(listed.upper())),
                                    listed.finite().is_none(),
                                )
                            });
                        (
                            fixed.saturating_add(value.saturating_mul(magnitude)),
                            weight.saturating_add(if free { value } else { 0 }),
                        )
                    });

            match weight {
                0 => limit,
                weight => limit.saturating_sub(fixed).max(0) / weight,
            }
        };
        let mut caps = vec![limit; columns.len()];
        let constraint_terms = problem
            .constraints()
            .iter()
            .filter_map(|(_, c)| match c.kind() {
                constraint::ConstraintKind::Linear(lin) => Some(lin.terms()),
                constraint::ConstraintKind::Indicator(ind) => Some(ind.terms()),
                constraint::ConstraintKind::Cardinality(_) => None,
            });
        let objectives = problem
            .objectives()
            .objectives()
            .iter()
            .map(objective::Objective::terms);
        for terms in constraint_terms.chain(objectives) {
            if !terms.iter().any(|(id, _)| free(*id)) {
                continue;
            }
            let room = room(terms);
            for (id, _) in terms {
                if let Some(cap) = caps.get_mut(id.slot()) {
                    *cap = (*cap).min(room);
                }
            }
        }
        let limits = caps
            .into_iter()
            .map(|cap| {
                let cap = u64::try_from(cap.clamp(1, limit)).unwrap_or(1);
                i64::try_from(1_u64 << (63 - cap.leading_zeros())).unwrap_or(1)
            })
            .collect();

        Steering { limits }
    }

    fn bounds(
        &self,
        id: column::Id,
        listed: &column::Column,
    ) -> Result<domain::Bounds, domain::DomainError> {
        if let Some(finite) = listed.finite() {
            return Ok(finite);
        }
        let most = domain::Bounds::LIMIT;
        let limit = self.limits.get(id.slot()).copied().unwrap_or(most);
        let lower = match (listed.lower().finite(), listed.upper().finite()) {
            (Some(lower), _) => lower,
            (None, Some(upper)) if upper < -limit => upper.saturating_sub(limit).max(-most),
            (None, _) => -limit,
        };
        let upper = match listed.upper().finite() {
            Some(upper) => upper,
            None if lower > limit => lower.saturating_add(limit).min(most),
            None => limit,
        };

        domain::Bounds::new(lower, upper)
    }
}

fn sum_scaled_terms(
    terms: &[(usize, domain::Coefficient)],
    col_ids: &[column::Id],
) -> Result<Vec<(column::Id, i64)>, Error> {
    let mut raw_terms = Vec::with_capacity(terms.len());
    for &(col_idx, coeff) in terms {
        let col_id = *col_ids.get(col_idx).ok_or(Error::Engine)?;
        raw_terms.push((col_id, i128::from(coeff.get())));
    }
    let summed = constraint::Sum::new(raw_terms).ok_or(Error::Engine)?;

    Ok(summed.into_terms())
}

pub(crate) fn derive_grid(
    columns: &[column::Column],
    terms: &[(column::Id, i64)],
    offset: i128,
) -> Option<i128> {
    let mut gcd: u128 = 0;
    for &(col, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let info = columns.get(col.slot())?;
        if info.integrality() != column::Integrality::Integer {
            return None;
        }
        gcd = integer::gcd_u128(gcd, i128::from(coeff).unsigned_abs());
    }
    gcd = integer::gcd_u128(gcd, offset.unsigned_abs());
    let step = if gcd == 0 { 1 } else { gcd };

    i128::try_from(step).ok()
}

fn maybe_add_level_row(
    built: &mut builder::Builder,
    columns: &[column::Column],
    level_id: objective::LevelId,
    terms: &[(column::Id, i64)],
) -> Result<Option<constraint::Id>, Error> {
    let mut max_act: i128 = 0;
    for &(col, coeff) in terms {
        let Some(info) = columns.get(col.slot()) else {
            return Ok(None);
        };
        let side = match coeff > 0 {
            true => info.upper().finite(),
            false => info.lower().finite(),
        };
        let Some(bound) = side else {
            return Ok(None);
        };
        let Some(prod) = i128::from(coeff).checked_mul(i128::from(bound)) else {
            return Ok(None);
        };
        let Some(next) = max_act.checked_add(prod) else {
            return Ok(None);
        };
        max_act = next;
    }
    let Ok(upper) = i64::try_from(max_act) else {
        return Ok(None);
    };
    if !domain::Bounds::admits(i128::from(upper)) {
        return Ok(None);
    }
    let row_id = built
        .add_linear_domain(
            terms.to_vec(),
            domain::Range::AtMost(upper),
            constraint::Origin::Level(level_id),
        )
        .map_err(|err| match err {
            builder::Error::Unreachable => Error::Unreachable,
            _ => Error::Engine,
        })?;

    Ok(Some(row_id))
}
