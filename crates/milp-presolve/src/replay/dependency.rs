//! Backwards dependency-chain extraction for presolve infeasibility proofs.

use std::collections::BTreeSet;

use milp_core::model::problem;

use crate::outcome;
use crate::record;
use crate::replay;

/// Extracts a minimal backwards dependency chain of [`record::Record`] steps explaining a
/// [`outcome::Contradiction`].
pub(crate) fn extract(
    problem: &problem::MipProblem,
    records: &[record::Record],
    contradiction: &outcome::Contradiction,
) -> Vec<record::Record> {
    let mut needed_cols: BTreeSet<u32> = BTreeSet::new();
    let mut needed_rows: BTreeSet<u32> = BTreeSet::new();
    seed_contradiction(problem, contradiction, &mut needed_cols, &mut needed_rows);

    let mut kept_rev: Vec<record::Record> = Vec::with_capacity(records.len());
    for &rec in records.iter().rev() {
        if !record_touches(rec, &needed_cols, &needed_rows) {
            continue;
        }
        record_deps(problem, rec, &mut needed_cols, &mut needed_rows);
        kept_rev.push(rec);
    }
    kept_rev.reverse();

    if replay::check(problem, &kept_rev, contradiction) {
        kept_rev
    } else {
        records.to_vec()
    }
}

fn seed_contradiction(
    problem: &problem::MipProblem,
    contradiction: &outcome::Contradiction,
    cols: &mut BTreeSet<u32>,
    rows: &mut BTreeSet<u32>,
) {
    match contradiction {
        outcome::Contradiction::Row(row_id) => {
            rows.insert(row_id.get());
            if let Some(listed) = problem.rows().get(*row_id) {
                for &(c, _) in listed.terms() {
                    cols.insert(c.get());
                }
            }
        }
        outcome::Contradiction::CliqueRow { row, witness } => {
            rows.insert(row.get());
            if let Some(w) = witness {
                rows.insert(w.get());
            }
            if let Some(listed) = problem.rows().get(*row) {
                for &(c, _) in listed.terms() {
                    cols.insert(c.get());
                }
            }
        }
        outcome::Contradiction::Column { column, row } => {
            cols.insert(column.get());
            rows.insert(row.get());
            if let Some(listed) = problem.rows().get(*row) {
                for &(c, _) in listed.terms() {
                    cols.insert(c.get());
                }
            }
        }
        outcome::Contradiction::CliqueColumn {
            column,
            row,
            witness,
        } => {
            cols.insert(column.get());
            rows.insert(row.get());
            if let Some(w) = witness {
                rows.insert(w.get());
            }
        }
        outcome::Contradiction::RowDivisor { row, .. } => {
            rows.insert(row.get());
            if let Some(listed) = problem.rows().get(*row) {
                for &(c, _) in listed.terms() {
                    cols.insert(c.get());
                }
            }
        }
        outcome::Contradiction::ParallelRows { first, second } => {
            rows.insert(first.get());
            rows.insert(second.get());
        }
        outcome::Contradiction::ComplementaryPair {
            binary,
            column,
            first,
            second,
        } => {
            cols.insert(binary.get());
            cols.insert(column.get());
            rows.insert(first.get());
            rows.insert(second.get());
            for row_id in [*first, *second] {
                if let Some(listed) = problem.rows().get(row_id) {
                    for &(c, _) in listed.terms() {
                        cols.insert(c.get());
                    }
                }
            }
        }
    }
}

fn record_touches(rec: record::Record, cols: &BTreeSet<u32>, rows: &BTreeSet<u32>) -> bool {
    match rec {
        record::Record::Tightened { column, .. }
        | record::Record::CliqueTightened { column, .. }
        | record::Record::ProbedTightened { column, .. }
        | record::Record::ComplementaryTightened { column, .. }
        | record::Record::ImpliedInteger { column, .. }
        | record::Record::Fixed { column, .. } => cols.contains(&column.get()),
        record::Record::ComplementaryBranchEliminated { binary, .. } => {
            cols.contains(&binary.get())
        }
        record::Record::RowScaled { row, .. }
        | record::Record::SideDropped { row, .. }
        | record::Record::CliqueSideDropped { row, .. }
        | record::Record::CoefficientTightened { row, .. }
        | record::Record::CliqueCoefficientTightened { row, .. }
        | record::Record::ProbedCoefficientTightened { row, .. } => rows.contains(&row.get()),
        record::Record::RowMerged { into, .. } => rows.contains(&into.get()),
        record::Record::Substituted { column, row }
        | record::Record::ScaledSubstituted { column, row, .. }
        | record::Record::SlackFolded { column, row, .. }
        | record::Record::BoundSubstituted { column, row } => {
            cols.contains(&column.get()) || rows.contains(&row.get())
        }
        record::Record::ProbedSubstituted { column, target, .. } => {
            cols.contains(&column.get()) || cols.contains(&target.get())
        }
        record::Record::Merged { column, into, .. } => {
            cols.contains(&column.get()) || cols.contains(&into.get())
        }
        record::Record::Joined { row, into } => {
            rows.contains(&row.get()) || rows.contains(&into.get())
        }
        record::Record::RowRemoved { .. }
        | record::Record::CliqueSubsumedRemoved { .. }
        | record::Record::CliqueRowRemoved { .. } => false,
    }
}

fn record_deps(
    problem: &problem::MipProblem,
    rec: record::Record,
    cols: &mut BTreeSet<u32>,
    rows: &mut BTreeSet<u32>,
) {
    match rec {
        record::Record::Tightened { row, .. } | record::Record::ImpliedInteger { row, .. } => {
            rows.insert(row.get());
            if let Some(listed) = problem.rows().get(row) {
                for &(c, _) in listed.terms() {
                    cols.insert(c.get());
                }
            }
        }
        record::Record::CliqueTightened { row, witness, .. } => {
            rows.insert(row.get());
            if let Some(w) = witness {
                rows.insert(w.get());
            }
            if let Some(listed) = problem.rows().get(row) {
                for &(c, _) in listed.terms() {
                    cols.insert(c.get());
                }
            }
        }
        record::Record::ProbedTightened { probe, .. } => {
            cols.insert(probe.get());
        }
        record::Record::RowMerged { row, into } => {
            rows.insert(row.get());
            rows.insert(into.get());
        }
        record::Record::Substituted { column, row }
        | record::Record::ScaledSubstituted { column, row, .. }
        | record::Record::SlackFolded { column, row, .. }
        | record::Record::BoundSubstituted { column, row } => {
            cols.insert(column.get());
            rows.insert(row.get());
            if let Some(listed) = problem.rows().get(row) {
                for &(c, _) in listed.terms() {
                    cols.insert(c.get());
                }
            }
        }
        record::Record::CoefficientTightened { row, column, .. }
        | record::Record::ProbedCoefficientTightened { row, column, .. }
        | record::Record::CliqueCoefficientTightened { row, column, .. } => {
            rows.insert(row.get());
            cols.insert(column.get());
        }
        record::Record::ComplementaryTightened {
            column,
            binary,
            first,
            second,
            ..
        } => {
            cols.insert(column.get());
            cols.insert(binary.get());
            rows.insert(first.get());
            rows.insert(second.get());
            for row_id in [first, second] {
                if let Some(listed) = problem.rows().get(row_id) {
                    for &(c, _) in listed.terms() {
                        cols.insert(c.get());
                    }
                }
            }
        }
        record::Record::ComplementaryBranchEliminated {
            binary,
            partner,
            first,
            second,
            ..
        } => {
            cols.insert(binary.get());
            cols.insert(partner.get());
            rows.insert(first.get());
            rows.insert(second.get());
            for row_id in [first, second] {
                if let Some(listed) = problem.rows().get(row_id) {
                    for &(c, _) in listed.terms() {
                        cols.insert(c.get());
                    }
                }
            }
        }
        _ => {}
    }
}
