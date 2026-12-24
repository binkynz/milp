//! Which original columns stand for a merged run instead of for themselves.

use milp_presolve::{postsolve, record};

/// Flags each of `width` original columns that represents a merged run, in one pass over `ps`.
///
/// Presolve stores the sum of a run under its representative, so the [`postsolve::Fate`] of a
/// flagged column, its fixed value or its reduced image, describes that sum and not the column.
pub(crate) fn representatives(ps: &postsolve::Postsolve, width: usize) -> Vec<bool> {
    let mut merged = vec![false; width];
    let recorded = ps.records().iter().filter_map(|rec| match rec {
        record::Record::ColumnsMerged { into, .. } => Some(*into),
        _ => None,
    });
    for rep in recorded.chain(ps.runs().iter().map(|run| run.orig_rep)) {
        if let Some(flag) = merged.get_mut(rep.slot()) {
            *flag = true;
        }
    }
    merged
}
