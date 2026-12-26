//! Variable-bound lookup and premise resolution for MIR base transformation.

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::{cut_proof, structure};

use super::transform;
use crate::{env as separate, vub};

/// Term of a base row at the relaxation point.
pub(super) struct Term {
    pub(super) col: column::Id,
    pub(super) coeff: i128,
    pub(super) val: f64,
    /// Distance from `val` to the nearer constant bound.
    pub(super) bound_room: f64,
}

/// Variable bound that replaces a term, with its premises scaled by the term's magnitude.
pub(super) struct ResolvedBound {
    pub(super) entry: structure::VubEntry,
    pub(super) validity: validity::Validity,
    pub(super) row_premises: Vec<(cut_proof::RowPremise, i128)>,
    pub(super) col_premises: Vec<(cut_proof::ColumnPremise, i128)>,
    pub(super) bin_delta: i128,
    pub(super) off_delta: i128,
}

/// Context in which variable bounds replace the terms of one base row.
#[derive(Clone, Copy)]
pub(super) struct Resolver<'a> {
    pub(super) env: &'a separate::SeparationEnv<'a>,
    pub(super) bases: separate::BaseSlices<'a>,
    pub(super) mode: transform::PremiseMode,
}

impl Resolver<'_> {
    /// Tightest usable variable bound closer to the relaxation point than the constant bounds.
    pub(super) fn resolve(
        &self,
        term: &Term,
        side: domain::Side,
        validity: validity::Validity,
    ) -> Option<ResolvedBound> {
        let table = match side {
            domain::Side::Upper => self.env.vubs(),
            domain::Side::Lower => self.env.vlbs()?,
        };
        let ranked = vub::ranked_bounds_where(
            table,
            term.col,
            self.env.relaxation.point,
            &self.env.scope,
            side,
            |entry| self.is_closer(term, side, entry),
        );

        ranked
            .into_iter()
            .find_map(|&entry| self.resolve_entry(term, side, validity, entry))
    }

    /// Whether `entry` is bound to a binary and lies closer to the relaxation point than the
    /// constant bounds.
    fn is_closer(&self, term: &Term, side: domain::Side, entry: &structure::VubEntry) -> bool {
        let env = self.env;
        if !env.is_binary(entry.binary) {
            return false;
        }
        // Works uniformly for both `factor > 0` (`y`) and `factor < 0` (`1 - y`).
        let bound =
            (entry.factor as f64) * env.relaxation.value(entry.binary) + (entry.offset as f64);
        let (room, reach) = match side {
            domain::Side::Upper => (bound - term.val, bound - term.val),
            domain::Side::Lower => (term.val - bound, (term.val - bound).max(0.0)),
        };
        room.is_finite() && room >= -1e-6 && reach < term.bound_room
    }

    /// Substitution of `term` by `entry`, one [`Self::is_closer`] accepts.
    fn resolve_entry(
        &self,
        term: &Term,
        side: domain::Side,
        validity: validity::Validity,
        entry: structure::VubEntry,
    ) -> Option<ResolvedBound> {
        let env = self.env;
        let mut resolved = ResolvedBound {
            entry,
            validity: separate::join_validity(validity, entry.validity, env.scope.lineage)?,
            row_premises: Vec::new(),
            col_premises: Vec::new(),
            bin_delta: term.coeff.checked_mul(entry.factor)?,
            off_delta: term.coeff.checked_mul(entry.offset)?,
        };
        if self.mode == transform::PremiseMode::SteeringOnly {
            return Some(resolved);
        }

        let magnitude = term.coeff.checked_abs()?;
        let premise = match side {
            domain::Side::Upper => vub::find_vub_row_premise(env, self.bases, entry),
            domain::Side::Lower => env.derived_vlb_premise(entry),
        };
        if let Some((rows, row_validity)) = premise
            && !rows.is_empty()
        {
            resolved.validity =
                separate::join_validity(resolved.validity, row_validity, env.scope.lineage)?;
            resolved.row_premises = separate::scaled_rows(&rows, magnitude)?;
            return Some(resolved);
        }
        if env.is_certified_vipr() {
            return None;
        }
        if side == domain::Side::Upper
            && let Some((premise, implied)) = env.derived_vub_implication_premise(entry)
            && let Some(joined) =
                separate::join_validity(resolved.validity, implied, env.scope.lineage)
        {
            resolved.validity = joined;
            resolved.col_premises.push((premise, magnitude));
        }

        Some(resolved)
    }
}
