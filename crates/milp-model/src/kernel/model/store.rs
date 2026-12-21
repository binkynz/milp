//! Internal CSR storage, column-incidence maps, and summary statistics owned by [`super::Model`].

use milp_core::problem::{column, constraint};

use super::{
    CardinalitySpec, ColRowEntry, ConstraintSlot, CsrTerm, IndicatorSpec, LinearRowSpec, ModelError,
};
use crate::policy;

/// Lowered linear, indicator, and cardinality constraint tables with dense slot lookup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ConstraintStore {
    pub(super) linear_rows: Vec<LinearRowSpec>,
    pub(super) linear_terms: Vec<CsrTerm>,
    pub(super) indicators: Vec<IndicatorSpec>,
    pub(super) indicator_terms: Vec<CsrTerm>,
    pub(super) cardinalities: Vec<CardinalitySpec>,
    pub(super) card_columns: Vec<column::Id>,
    pub(super) constraint_slots: Vec<Option<ConstraintSlot>>,
}

/// Column-indexed CSR incidence tables across linear, indicator, and cardinality constraints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ColumnIncidence {
    pub(super) col_linear_offsets: Vec<usize>,
    pub(super) col_linear_entries: Vec<ColRowEntry>,
    pub(super) lit_ind_offsets: Vec<usize>,
    pub(super) lit_ind_slots: Vec<usize>,
    pub(super) col_ind_payload_offsets: Vec<usize>,
    pub(super) col_ind_payload_entries: Vec<ColRowEntry>,
    pub(super) col_card_offsets: Vec<usize>,
    pub(super) col_card_slots: Vec<usize>,
}

/// Precomputed column integrality summary statistics for [`super::Model`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ModelStats {
    pub(super) integer_density_per_mille: policy::PerMille,
    pub(super) integer_cols: usize,
    pub(super) has_continuous_columns: bool,
}

pub(super) fn slice_range<T>(slice: &[T], start: usize, len: usize) -> &[T] {
    let end = start.saturating_add(len);
    slice.get(start..end).unwrap_or(&[])
}

pub(super) fn csr_col_slice<'a, T>(
    offsets: &[usize],
    entries: &'a [T],
    col_slot: usize,
) -> &'a [T] {
    let Some(&start) = offsets.get(col_slot) else {
        return &[];
    };
    let Some(&end) = offsets.get(col_slot.saturating_add(1)) else {
        return &[];
    };
    entries.get(start..end).unwrap_or(&[])
}

pub(super) fn flatten_buckets<T>(buckets: Vec<Vec<T>>) -> Result<(Vec<usize>, Vec<T>), ModelError> {
    let mut offsets = Vec::with_capacity(buckets.len().saturating_add(1));
    let total = buckets
        .iter()
        .try_fold(0_usize, |acc, b| acc.checked_add(b.len()))
        .ok_or(ModelError::OffsetOverflow)?;
    let mut entries = Vec::with_capacity(total);
    offsets.push(0);
    for bucket in buckets {
        entries.extend(bucket);
        offsets.push(entries.len());
    }

    Ok((offsets, entries))
}

pub(super) fn record_constraint_slot(
    table: &mut Vec<Option<ConstraintSlot>>,
    cid: constraint::Id,
    slot: ConstraintSlot,
) {
    let idx = cid.slot();
    if idx >= table.len() {
        let Some(len) = idx.checked_add(1) else {
            return;
        };
        table.resize(len, None);
    }
    if let Some(cell) = table.get_mut(idx)
        && cell.is_none_or(|existing| existing.precedence() > slot.precedence())
    {
        *cell = Some(slot);
    }
}
