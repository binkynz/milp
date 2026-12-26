//! Backward causal dependency extraction over presolve record logs.

use std::collections::BTreeSet;

use super::super::super::record;

/// Extracts minimal backward slice of causal record indices leading up to contradiction `c`.
#[must_use]
pub(super) fn extract_dependency(
    records: &[record::Record],
    limit_idx: usize,
    c: &record::Contradiction,
) -> Vec<usize> {
    let mut relevant_cols = BTreeSet::new();
    let mut relevant_cons = BTreeSet::new();
    let mut relevant_syn_rows = BTreeSet::new();

    match c {
        record::Contradiction::Column { column, row } => {
            relevant_cols.insert(column.slot());
            if let Some(r) = row {
                relevant_cons.insert(r.slot());
            }
        }
        record::Contradiction::Row { row, .. } => {
            insert_row_ref(row, &mut relevant_cons, &mut relevant_syn_rows);
        }
        record::Contradiction::DisjunctiveCover { row, .. } => {
            relevant_cons.insert(row.slot());
        }
        record::Contradiction::Cardinality { constraint, .. } => {
            relevant_cons.insert(constraint.slot());
        }
        record::Contradiction::ProbeBothInfeasible {
            column,
            low_witness,
            high_witness,
        } => {
            relevant_cols.insert(column.slot());
            if let Some(w) = low_witness {
                relevant_cons.insert(w.slot());
            }
            if let Some(w) = high_witness {
                relevant_cons.insert(w.slot());
            }
        }
    }

    let bound = limit_idx.min(records.len());
    let prefix = records.get(..bound).unwrap_or(records);
    let mut rem_syn = u32::try_from(
        prefix
            .iter()
            .filter(|r| matches!(r, record::Record::BinaryEquivalent { .. }))
            .count(),
    )
    .unwrap_or(u32::MAX);
    let mut chosen = Vec::new();

    for (idx, rec) in prefix.iter().enumerate().rev() {
        let syn_id = if matches!(rec, record::Record::BinaryEquivalent { .. }) {
            rem_syn = rem_syn.saturating_sub(1);
            Some(record::SyntheticRow::new(rem_syn))
        } else {
            None
        };
        let touches = record_touches(
            rec,
            syn_id,
            &relevant_cols,
            &relevant_cons,
            &relevant_syn_rows,
        );
        if touches {
            chosen.push(idx);
            expand_record_dependencies(
                rec,
                &mut relevant_cols,
                &mut relevant_cons,
                &mut relevant_syn_rows,
            );
        }
    }
    chosen.reverse();

    chosen
}

fn row_ref_touches(
    r: &record::RowRef,
    cons: &BTreeSet<usize>,
    syn_rows: &BTreeSet<record::SyntheticRow>,
) -> bool {
    match r {
        record::RowRef::Original(id) => cons.contains(&id.slot()),
        record::RowRef::Synthetic(syn) => syn_rows.contains(syn),
    }
}

fn insert_row_ref(
    r: &record::RowRef,
    cons: &mut BTreeSet<usize>,
    syn_rows: &mut BTreeSet<record::SyntheticRow>,
) {
    match r {
        record::RowRef::Original(id) => {
            cons.insert(id.slot());
        }
        record::RowRef::Synthetic(syn) => {
            syn_rows.insert(*syn);
        }
    }
}

fn record_touches(
    rec: &record::Record,
    syn_id: Option<record::SyntheticRow>,
    cols: &BTreeSet<usize>,
    cons: &BTreeSet<usize>,
    syn_rows: &BTreeSet<record::SyntheticRow>,
) -> bool {
    match rec {
        record::Record::ColumnFixed {
            column, witness, ..
        } => cols.contains(&column.slot()) || witness.is_some_and(|w| cons.contains(&w.slot())),
        record::Record::BoundTightened { column, .. }
        | record::Record::ColumnDominated { column, .. }
        | record::Record::ImpliedInteger { column } => cols.contains(&column.slot()),
        record::Record::ColumnsMerged { into, absorbed } => {
            cols.contains(&into.slot()) || cols.contains(&absorbed.slot())
        }
        record::Record::Substituted { column, row }
        | record::Record::ScaledSubstituted { column, row, .. }
        | record::Record::SlackFolded { column, row }
        | record::Record::BoundSubstituted { column, row }
        | record::Record::CoefficientTightened { column, row, .. } => {
            cols.contains(&column.slot()) || cons.contains(&row.slot())
        }
        record::Record::SyntheticSubstituted {
            column,
            synthetic_row,
            ..
        } => cols.contains(&column.slot()) || syn_rows.contains(synthetic_row),
        record::Record::RowRemoved { row }
        | record::Record::RowScaled { row, .. }
        | record::Record::RowSideDropped { row, .. } => cons.contains(&row.slot()),
        record::Record::RowFolded { row } => row_ref_touches(row, cons, syn_rows),
        record::Record::SyntheticRowChanged { synthetic_row, .. } => {
            syn_rows.contains(synthetic_row)
        }
        record::Record::CliquePassStarted => false,
        record::Record::RowMerged { into, absorbed } => {
            cons.contains(&into.slot()) || cons.contains(&absorbed.slot())
        }
        record::Record::SyntheticRowMerged { into, absorbed } => {
            row_ref_touches(into, cons, syn_rows) || row_ref_touches(absorbed, cons, syn_rows)
        }
        record::Record::IndicatorReduced { constraint }
        | record::Record::CardinalityReduced { constraint } => cons.contains(&constraint.slot()),
        record::Record::ShadowMaterialized { indicator, .. } => cons.contains(&indicator.slot()),
        record::Record::BinaryEquivalent { target, source, .. } => {
            cols.contains(&target.slot())
                || cols.contains(&source.slot())
                || syn_id.is_some_and(|id| syn_rows.contains(&id))
        }
        record::Record::ProbingAggregated { column, binary, .. } => {
            cols.contains(&column.slot()) || cols.contains(&binary.slot())
        }
    }
}

fn expand_record_dependencies(
    rec: &record::Record,
    cols: &mut BTreeSet<usize>,
    cons: &mut BTreeSet<usize>,
    syn_rows: &mut BTreeSet<record::SyntheticRow>,
) {
    match rec {
        record::Record::ColumnFixed {
            column, witness, ..
        } => {
            cols.insert(column.slot());
            if let Some(w) = witness {
                cons.insert(w.slot());
            }
        }
        record::Record::ColumnsMerged { into, absorbed } => {
            cols.insert(into.slot());
            cols.insert(absorbed.slot());
        }
        record::Record::Substituted { column, row }
        | record::Record::ScaledSubstituted { column, row, .. }
        | record::Record::SlackFolded { column, row }
        | record::Record::BoundSubstituted { column, row }
        | record::Record::CoefficientTightened { column, row, .. } => {
            cols.insert(column.slot());
            cons.insert(row.slot());
        }
        record::Record::SyntheticSubstituted {
            column,
            synthetic_row,
            ..
        } => {
            cols.insert(column.slot());
            syn_rows.insert(*synthetic_row);
        }
        record::Record::RowMerged { into, absorbed } => {
            cons.insert(into.slot());
            cons.insert(absorbed.slot());
        }
        record::Record::SyntheticRowMerged { into, absorbed } => {
            insert_row_ref(into, cons, syn_rows);
            insert_row_ref(absorbed, cons, syn_rows);
        }
        record::Record::BinaryEquivalent { target, source, .. } => {
            cols.insert(target.slot());
            cols.insert(source.slot());
        }
        record::Record::ProbingAggregated { column, binary, .. } => {
            cols.insert(column.slot());
            cols.insert(binary.slot());
        }
        record::Record::BoundTightened { column, .. }
        | record::Record::ColumnDominated { column, .. }
        | record::Record::ImpliedInteger { column } => {
            cols.insert(column.slot());
        }
        record::Record::RowRemoved { row } | record::Record::RowScaled { row, .. } => {
            cons.insert(row.slot());
        }
        record::Record::RowFolded { row } => insert_row_ref(row, cons, syn_rows),
        record::Record::SyntheticRowChanged { synthetic_row, .. } => {
            syn_rows.insert(*synthetic_row);
        }
        record::Record::CliquePassStarted => {}
        record::Record::RowSideDropped { row, cliques, .. } => {
            cons.insert(row.slot());
            cons.extend(cliques.iter().map(|c| c.row.slot()));
        }
        record::Record::IndicatorReduced { constraint }
        | record::Record::CardinalityReduced { constraint } => {
            cons.insert(constraint.slot());
        }
        record::Record::ShadowMaterialized { indicator, .. } => {
            cons.insert(indicator.slot());
        }
    }
}
