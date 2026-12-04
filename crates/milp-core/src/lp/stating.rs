//! Exact LP proof multiplier translation for certificate sinks.

use std::collections::BTreeMap;

use milp_simplex::bound::{correction, listing};
use milp_simplex::{bound, certificate, exact};

use crate::certificate as core_certificate;
use crate::lp::{self, objective, row, trail};

/// An engine LP proof reading captured for translation into a [`core_certificate::Reading`].
///
/// Maps engine row multipliers onto problem rows and recorded cuts and pairs them with the
/// node lineage, active trail steps, column boxes, and row range sources.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stating {
    kind: core_certificate::Kind,
    value: exact::Value,
    binding: certificate::Binding,
    multipliers: Vec<(milp_simplex::row::Id, core_certificate::Weight)>,
}

impl Stating {
    /// Creates a stating payload from a proof `kind`, exact `value`, `binding`, and engine-row
    /// `multipliers`.
    pub fn new(
        kind: core_certificate::Kind,
        value: exact::Value,
        binding: certificate::Binding,
        multipliers: Vec<(milp_simplex::row::Id, core_certificate::Weight)>,
    ) -> Stating {
        Stating {
            kind,
            value,
            binding,
            multipliers,
        }
    }

    /// Converts dyadic engine multipliers into certificate weights.
    pub fn dyadic(
        listed: &[(milp_simplex::row::Id, bound::Multiplier)],
    ) -> Vec<(milp_simplex::row::Id, core_certificate::Weight)> {
        listed
            .iter()
            .map(|&(row, multiplier)| (row, core_certificate::Weight::Dyadic(multiplier)))
            .collect()
    }

    /// Converts exact corrected or shifted engine multipliers into certificate weights.
    pub fn exact(
        correction: &correction::Correction,
    ) -> Vec<(milp_simplex::row::Id, core_certificate::Weight)> {
        correction
            .multipliers()
            .iter()
            .map(|&(row, value)| (row, core_certificate::Weight::Exact(value)))
            .collect()
    }

    /// Converts wide-pass engine multipliers into certificate weights.
    pub fn wide(
        listing: &listing::Listing,
    ) -> Vec<(milp_simplex::row::Id, core_certificate::Weight)> {
        listing
            .multipliers()
            .iter()
            .map(|(row, entry)| (*row, core_certificate::Weight::Wide(entry.clone())))
            .collect()
    }

    /// Translates all trail entries active on `lp` into certificate steps in trail order.
    pub fn steps(lp: &lp::NodeLp) -> Vec<core_certificate::Step> {
        lp.trail()
            .entries()
            .iter()
            .map(|entry| {
                core_certificate::Step::new(
                    entry.change().problem(),
                    entry.previous(),
                    Stating::premise(lp, entry.reason()),
                    entry.depth(),
                    entry.start(),
                )
            })
            .collect()
    }

    /// Names an engine row as a problem row, a recorded cut, or an unrecorded cut.
    pub fn named(lp: &lp::NodeLp, id: milp_simplex::row::Id) -> core_certificate::Named {
        match (lp.problem_row(id), lp.record_of(id)) {
            (Some(row), _) => core_certificate::Named::Problem(row),
            (None, Some(at)) => core_certificate::Named::Record(at),
            (None, None) => core_certificate::Named::Cut,
        }
    }

    /// Translates a trail [`trail::Reason`] into a certificate [`core_certificate::Premise`].
    pub fn premise(lp: &lp::NodeLp, reason: trail::Reason) -> core_certificate::Premise {
        match reason {
            trail::Reason::Branch => core_certificate::Premise::Branch,
            trail::Reason::Model(row) => core_certificate::Premise::Row(row),
            trail::Reason::Appended(id) => match Stating::named(lp, id) {
                core_certificate::Named::Problem(row) => core_certificate::Premise::Row(row),
                core_certificate::Named::Record(at) => core_certificate::Premise::Record(at),
                core_certificate::Named::Cut => core_certificate::Premise::Unstated,
            },
            trail::Reason::Cap(level) => core_certificate::Premise::Cap(level),
            trail::Reason::Fixing(fixing) => core_certificate::Premise::Fixing(fixing.place()),
            trail::Reason::ReducedCost(level) => core_certificate::Premise::ReducedCost(level),
            trail::Reason::Objective(level) => core_certificate::Premise::Objective(level),
            trail::Reason::Pool(at) => core_certificate::Premise::Record(at),
            trail::Reason::Clique(_) | trail::Reason::Implication(_) | trail::Reason::Clause(_) => {
                core_certificate::Premise::Unstated
            }
        }
    }

    /// Converts this stating payload into a complete [`core_certificate::Reading`] for
    /// `objective` at `lp`'s current node.
    ///
    /// Returns `None` if the formulation has no level matching `objective.level()`.
    pub fn reading(
        self,
        lp: &lp::NodeLp,
        objective: &objective::Objective,
    ) -> Option<core_certificate::Reading> {
        let formulation = lp.formulation();
        let engine = lp.engine();
        let listed = formulation
            .problem()
            .objectives()
            .level(objective.level())?
            .objective();
        let origins: BTreeMap<milp_simplex::row::Id, row::Origin> = formulation
            .rows()
            .iter()
            .map(|row| (row.id(), row.origin()))
            .collect();
        let multipliers = self
            .multipliers
            .into_iter()
            .map(|(row, weight)| {
                let named = match origins.get(&row) {
                    Some(row::Origin::Problem(id)) => core_certificate::Named::Problem(*id),
                    Some(row::Origin::Cut) | None => match lp.record_of(row) {
                        Some(at) => core_certificate::Named::Record(at),
                        None => core_certificate::Named::Cut,
                    },
                };

                (named, weight)
            })
            .collect();
        let boxes = formulation
            .map()
            .columns()
            .zip(lp::NodeLp::columns(engine, formulation))
            .map(|((id, _), (lower, upper))| core_certificate::ColumnBox {
                column: id.problem(),
                lower,
                upper,
            })
            .collect();
        let trail = lp.trail();
        let steps = Stating::steps(lp);
        let ranges = trail
            .sources()
            .into_iter()
            .filter_map(|(row, from)| match from {
                trail::RangeSource::Model => None,
                trail::RangeSource::Held(level) => {
                    Some((row, core_certificate::Source::Held(level)))
                }
                trail::RangeSource::Cap(level) => Some((row, core_certificate::Source::Cap(level))),
            })
            .collect();

        Some(core_certificate::Reading::new(
            core_certificate::Claim {
                level: objective.level(),
                objective: listed,
                kind: self.kind,
                value: self.value,
                binding: self.binding,
            },
            multipliers,
            boxes,
            core_certificate::Context {
                lineage: lp.lineage().ids().collect(),
                steps,
                ranges,
            },
        ))
    }
}
