//! Exact variable-bound remainder substitution lookup for dynamism coarsening.

use std::iter;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::{cut_proof as cp, structure};

use crate::{exact, vub};

type RowPremises = Vec<(cp::RowPremise, i128)>;

/// Finds a variable bound of `col` on `side`, trying the bound tables before two-term `bases`.
pub(crate) fn lookup_remainder_sub(
    env: &super::SeparationEnv<'_>,
    bases: super::BaseSlices<'_>,
    col: column::Id,
    side: domain::Side,
) -> Option<exact::RemainderSub> {
    let table = match side {
        domain::Side::Upper => Some(env.vubs()),
        domain::Side::Lower => env.vlbs(),
    };
    table
        .into_iter()
        .flat_map(|table| table.entries_of(col))
        .find_map(|entry| table_sub(env, bases, *entry, side))
        .or_else(|| {
            let (link, rows) = bases
                .iter()
                .find_map(|base| BaseLink::read(env, base, col, side))?;
            link.into_sub(env, rows)
        })
}

fn table_sub(
    env: &super::SeparationEnv<'_>,
    bases: super::BaseSlices<'_>,
    entry: structure::VubEntry,
    side: domain::Side,
) -> Option<exact::RemainderSub> {
    if entry.factor == 0 || !env.is_active(entry.validity) || !env.is_binary(entry.binary) {
        return None;
    }
    let (rows, row_val) = match side {
        domain::Side::Upper => vub::find_vub_row_premise(env, bases, entry),
        domain::Side::Lower => env.derived_vlb_premise(entry),
    }?;
    let joined = super::join_validity(entry.validity, row_val, env.scope.lineage)?;
    let validity = env.join_scope_unless_binary(joined, iter::once(entry.binary))?;

    remainder_sub(env, side, structure::VubEntry { validity, ..entry }, rows)
}

/// Two-term base `±col + coeff * binary <= upper` read as a variable bound of `col`.
struct BaseLink {
    side: domain::Side,
    col: column::Id,
    binary: column::Id,
    coeff: i128,
    upper: i128,
    validity: validity::Validity,
}

impl BaseLink {
    fn read<'a>(
        env: &super::SeparationEnv<'_>,
        base: &'a super::BaseInequality,
        col: column::Id,
        side: domain::Side,
    ) -> Option<(Self, &'a RowPremises)> {
        if !env.is_active(base.validity) {
            return None;
        }
        let [(c0, a0), (c1, a1)] = base.two_terms()?;
        let (col_coeff, binary, coeff) = if c0 == col {
            (a0, c1, a1)
        } else if c1 == col {
            (a1, c0, a0)
        } else {
            return None;
        };
        let is_bound = matches!(
            (side, col_coeff),
            (domain::Side::Upper, 1) | (domain::Side::Lower, -1)
        );
        if !is_bound || !env.is_binary(binary) {
            return None;
        }
        let validity = env.join_scope_unless_binary(base.validity, iter::once(binary))?;
        let link = Self {
            side,
            col,
            binary,
            coeff,
            upper: base.derivation.upper(),
            validity,
        };

        Some((link, &base.rows))
    }

    fn into_sub(
        self,
        env: &super::SeparationEnv<'_>,
        rows: &RowPremises,
    ) -> Option<exact::RemainderSub> {
        let (factor, offset) = match self.side {
            // `col + coeff * binary <= upper` => `col <= (-coeff) * binary + upper`.
            domain::Side::Upper => (self.coeff.checked_neg()?, self.upper),
            // `-col + coeff * binary <= upper` => `col >= coeff * binary - upper`.
            domain::Side::Lower => (self.coeff, self.upper.checked_neg()?),
        };
        let entry = structure::VubEntry::new(self.col, self.binary, factor, offset, self.validity);

        remainder_sub(env, self.side, entry, rows.clone())
    }
}

fn remainder_sub(
    env: &super::SeparationEnv<'_>,
    side: domain::Side,
    entry: structure::VubEntry,
    row_premises: RowPremises,
) -> Option<exact::RemainderSub> {
    let mut col_premises = Vec::new();
    super::push_local_binary_premises(
        env.model.problem,
        entry.binary,
        entry.factor < 0,
        entry.factor.checked_abs()?,
        &mut col_premises,
    );

    Some(exact::RemainderSub {
        side,
        binary: entry.binary,
        factor: entry.factor,
        offset: entry.offset,
        row_premises,
        col_premises,
        validity: entry.validity,
    })
}
