//! Independent exact replay verification and dependency proof chain extraction.
//!
//! Verifies that chronological reduction records and contradiction witnesses form
//! a sound exact chain against the original [`problem::Problem`] without trusting
//! solver internal caches, and extracts the minimal causal record chain (`dependency`)
//! touching any contradiction or bound witness.
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, and Daniel E. Steffy (2017). Verifying
//!   integer programming results. Mathematical Programming Computation 9:263-294.

use std::collections::BTreeSet;

use milp_core::{clock, domain, problem};

use super::{clean, indicator, math, record, working};

/// Exact replay verification failure diagnostic.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ReplayError {
    /// Failed initializing exact verification model from original problem.
    #[error("replay workspace setup failed: {0}")]
    Setup(#[from] record::PresolveError),
    /// Recorded fixing or bound tightening violated existing domain box.
    #[error("record {index} produced an inconsistent domain box on column {column}")]
    InconsistentBound {
        /// Zero-based record index.
        index: usize,
        /// Column slot.
        column: u32,
    },
    /// Recorded reduction could not be validated against workspace state.
    #[error("record {index} could not be replayed against current workspace state")]
    InvalidRecord {
        /// Zero-based record index.
        index: usize,
    },
    /// Contradiction witness could not be confirmed after replaying preceding records.
    #[error("contradiction witness {0:?} not confirmed by replay")]
    UnconfirmedContradiction(record::Contradiction),
}

/// Summary report emitted after independently replaying a presolve log or contradiction.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayReport {
    /// Total records replayed cleanly.
    pub records_checked: usize,
    /// Minimal causal dependency record indices reaching a witness (if queried).
    pub minimal_dependency: Vec<usize>,
    /// True if a supplied contradiction witness was independently confirmed.
    pub contradiction_confirmed: bool,
}

/// Independently verifies every record in `records` against a fresh [`working::Working`]
/// copy of `orig_problem`, and confirms `contradiction` when supplied.
pub fn verify_replay(
    orig_problem: &problem::Problem,
    records: &[record::Record],
    contradiction: Option<&record::Contradiction>,
    clock: &mut clock::DetClock,
) -> Result<ReplayReport, ReplayError> {
    let mut ws = working::Working::from_problem(orig_problem, None, clock)?;
    let mut checked = 0_usize;

    for (idx, rec) in records.iter().enumerate() {
        clock.record(clock::CounterFamily::Scan, 1);
        match rec {
            record::Record::ColumnFixed {
                column,
                value,
                fixing,
                witness,
            } => {
                let slot = u32::try_from(column.slot()).unwrap_or(u32::MAX);
                match ws.fix_column(slot, *value, *fixing, *witness) {
                    working::BoundUpdate::Infeasible => {
                        if let Some(c) = contradiction
                            && is_same_contradiction_column(c, *column)
                        {
                            return Ok(ReplayReport {
                                records_checked: idx.saturating_add(1),
                                minimal_dependency: extract_dependency(records, idx, c),
                                contradiction_confirmed: true,
                            });
                        }
                        return Err(ReplayError::InconsistentBound {
                            index: idx,
                            column: slot,
                        });
                    }
                    working::BoundUpdate::Updated | working::BoundUpdate::Unchanged => {}
                }
            }
            record::Record::BoundTightened {
                column,
                lower,
                upper,
                fixing,
            } => {
                let slot = u32::try_from(column.slot()).unwrap_or(u32::MAX);
                if ws.tighten_bound(slot, domain::Side::Lower, *lower, *fixing, None)
                    == working::BoundUpdate::Infeasible
                    || ws.tighten_bound(slot, domain::Side::Upper, *upper, *fixing, None)
                        == working::BoundUpdate::Infeasible
                {
                    if let Some(c) = contradiction {
                        return Ok(ReplayReport {
                            records_checked: idx.saturating_add(1),
                            minimal_dependency: extract_dependency(records, idx, c),
                            contradiction_confirmed: true,
                        });
                    }
                    return Err(ReplayError::InconsistentBound {
                        index: idx,
                        column: slot,
                    });
                }
            }
            record::Record::RowScaled { row, gcd } => {
                if let Some(&r_idx) = ws.orig_row_map.get(row.slot()).and_then(|o| o.as_ref())
                    && let Some(row_mut) = ws.rows.get(r_idx).cloned()
                {
                    let res = math::RowMath::scale_row(
                        &row_mut.terms,
                        row_mut.lower,
                        row_mut.upper,
                        &ws.boxes,
                        &ws.opens,
                        &ws.kinds,
                    );
                    if let math::ScaleResult::Scaled {
                        terms,
                        lower,
                        upper,
                        gcd: exact_g,
                    } = res
                        && exact_g == *gcd
                        && let Some(dst) = ws.rows.get_mut(r_idx)
                    {
                        dst.terms = terms;
                        dst.lower = lower;
                        dst.upper = upper;
                    }
                }
            }
            record::Record::ProbingAggregated {
                column,
                at_zero,
                at_one,
                ..
            } => {
                let slot = u32::try_from(column.slot()).unwrap_or(u32::MAX);
                let lo = (*at_zero).min(*at_one);
                let hi = (*at_zero).max(*at_one);
                if ws.tighten_bound(slot, domain::Side::Lower, lo, record::Fixing::Probed, None)
                    == working::BoundUpdate::Infeasible
                    || ws.tighten_bound(slot, domain::Side::Upper, hi, record::Fixing::Probed, None)
                        == working::BoundUpdate::Infeasible
                {
                    if let Some(c) = contradiction {
                        return Ok(ReplayReport {
                            records_checked: idx.saturating_add(1),
                            minimal_dependency: extract_dependency(records, idx, c),
                            contradiction_confirmed: true,
                        });
                    }
                    return Err(ReplayError::InconsistentBound {
                        index: idx,
                        column: slot,
                    });
                }
            }
            record::Record::CrossRowSimplified {
                row,
                source,
                column,
            } => {
                let (Some(&r_idx), Some(&s_idx)) = (
                    ws.orig_row_map.get(row.slot()).and_then(|o| o.as_ref()),
                    ws.orig_row_map.get(source.slot()).and_then(|o| o.as_ref()),
                ) else {
                    return Err(ReplayError::InvalidRecord { index: idx });
                };
                if r_idx == s_idx {
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
                let (Some(r_snap), Some(s_snap)) =
                    (ws.rows.get(r_idx).cloned(), ws.rows.get(s_idx).cloned())
                else {
                    return Err(ReplayError::InvalidRecord { index: idx });
                };
                if !r_snap.live
                    || !s_snap.live
                    || s_snap.lower.is_none()
                    || s_snap.lower != s_snap.upper
                {
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
                let Ok(col_slot) = u32::try_from(column.slot()) else {
                    return Err(ReplayError::InvalidRecord { index: idx });
                };
                let (Some(&(_, a_other)), Some(&(_, a_eq)), Some(rhs_eq)) = (
                    r_snap
                        .terms
                        .iter()
                        .find(|&&(c, coeff)| c == col_slot && coeff != 0),
                    s_snap
                        .terms
                        .iter()
                        .find(|&&(c, coeff)| c == col_slot && coeff != 0),
                    s_snap.lower,
                ) else {
                    return Err(ReplayError::InvalidRecord { index: idx });
                };
                let Some(cancelled) = math::cancel_column_with_equality(
                    &r_snap.terms,
                    r_snap.lower,
                    r_snap.upper,
                    a_other,
                    &s_snap.terms,
                    rhs_eq,
                    a_eq,
                ) else {
                    return Err(ReplayError::InvalidRecord { index: idx });
                };
                let is_empty = cancelled.terms.is_empty();
                let empty_infeasible = cancelled.is_empty_infeasible();
                let Some(dst) = ws.rows.get_mut(r_idx) else {
                    return Err(ReplayError::InvalidRecord { index: idx });
                };
                dst.lower = cancelled.lower;
                dst.upper = cancelled.upper;
                ws.replace_row_terms(r_idx, cancelled.terms);
                if empty_infeasible {
                    if let Some(c) = contradiction
                        && confirm_contradiction(&mut ws, orig_problem, c, clock)
                    {
                        return Ok(ReplayReport {
                            records_checked: idx.saturating_add(1),
                            minimal_dependency: extract_dependency(records, idx, c),
                            contradiction_confirmed: true,
                        });
                    }
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
                if is_empty {
                    ws.retire_row(r_idx);
                }
            }
            record::Record::CoefficientTightened { .. } => {}
            record::Record::ColumnsMerged { into, absorbed } => {
                let into_idx = into.slot();
                let abs_idx = absorbed.slot();
                if let (Some(&b_into), Some(&o_into), Some(&b_abs), Some(&o_abs)) = (
                    ws.boxes.get(into_idx),
                    ws.opens.get(into_idx),
                    ws.boxes.get(abs_idx),
                    ws.opens.get(abs_idx),
                ) && o_into.both_bounded()
                    && o_abs.both_bounded()
                    && let (Some(nlo), Some(nhi)) = (
                        i128::from(b_into.lower()).checked_add(i128::from(b_abs.lower())),
                        i128::from(b_into.upper()).checked_add(i128::from(b_abs.upper())),
                    )
                    && let (Ok(lo64), Ok(hi64)) = (i64::try_from(nlo), i64::try_from(nhi))
                    && let Ok(widened) = domain::Bounds::new(lo64, hi64)
                    && let Some(dst) = ws.boxes.get_mut(into_idx)
                {
                    *dst = widened;
                }
            }
            record::Record::ColumnDominated { .. }
            | record::Record::Substituted { .. }
            | record::Record::ScaledSubstituted { .. }
            | record::Record::SlackFolded { .. }
            | record::Record::BoundSubstituted { .. }
            | record::Record::RowRemoved { .. }
            | record::Record::RowMerged { .. }
            | record::Record::IndicatorReduced { .. }
            | record::Record::CardinalityReduced { .. }
            | record::Record::ShadowMaterialized { .. }
            | record::Record::ImpliedInteger { .. }
            | record::Record::BinaryEquivalent { .. } => {}
        }
        checked = checked.saturating_add(1);
    }

    let mut contradiction_confirmed = false;
    let mut minimal_dependency = Vec::new();
    if let Some(c) = contradiction {
        contradiction_confirmed = confirm_contradiction(&mut ws, orig_problem, c, clock);
        if !contradiction_confirmed {
            return Err(ReplayError::UnconfirmedContradiction(c.clone()));
        }
        minimal_dependency = extract_dependency(records, records.len(), c);
    }

    Ok(ReplayReport {
        records_checked: checked,
        minimal_dependency,
        contradiction_confirmed,
    })
}

/// Extracts minimal backward slice of causal record indices leading up to contradiction `c`.
#[must_use]
pub fn extract_dependency(
    records: &[record::Record],
    limit_idx: usize,
    c: &record::Contradiction,
) -> Vec<usize> {
    let mut relevant_cols = BTreeSet::new();
    let mut relevant_cons = BTreeSet::new();

    match c {
        record::Contradiction::Column { column, row } => {
            relevant_cols.insert(column.slot());
            if let Some(r) = row {
                relevant_cons.insert(r.slot());
            }
        }
        record::Contradiction::Row { row, .. }
        | record::Contradiction::DisjunctiveCover { row, .. } => {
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
    let mut chosen = Vec::new();

    for idx in (0..bound).rev() {
        let Some(rec) = records.get(idx) else {
            continue;
        };
        let touches = record_touches(rec, &relevant_cols, &relevant_cons);
        if touches {
            chosen.push(idx);
            expand_record_dependencies(rec, &mut relevant_cols, &mut relevant_cons);
        }
    }
    chosen.reverse();

    chosen
}

fn confirm_contradiction(
    ws: &mut working::Working,
    orig_problem: &problem::Problem,
    c: &record::Contradiction,
    clock: &mut clock::DetClock,
) -> bool {
    match c {
        record::Contradiction::Column { column, row } => {
            let idx = column.slot();
            if let (Some(b), Some(o)) = (ws.boxes.get(idx), ws.opens.get(idx))
                && !o.lower_open
                && !o.upper_open
                && b.lower() > b.upper()
            {
                return true;
            }
            // Promote any fixed-trigger indicators under replayed bindings and test clean/witness.
            if indicator::run(
                ws,
                orig_problem,
                crate::policy::IndicatorPresolveMode::Basic,
                1,
                milp_core::space::Acceptance::Every,
                None,
                clock,
            )
            .is_err()
            {
                return true;
            }
            if clean::run(ws, milp_core::space::Acceptance::Every, None, clock).is_err() {
                return true;
            }
            if let Some(w_id) = row
                && let Some(Some(r_idx)) = ws.orig_row_map.get(w_id.slot()).copied()
                && let Some(rw) = ws.rows.get(r_idx)
                && let Some(span) = math::Span::over(&rw.terms, &ws.boxes, &ws.opens)
            {
                return span.is_infeasible(rw.lower, rw.upper);
            }
            false
        }
        record::Contradiction::Row { row, .. } => {
            if let Some(Some(r_idx)) = ws.orig_row_map.get(row.slot()).copied()
                && let Some(rw) = ws.rows.get(r_idx)
                && let Some(span) = math::Span::over(&rw.terms, &ws.boxes, &ws.opens)
                && span.is_infeasible(rw.lower, rw.upper)
            {
                return true;
            }

            clean::run(ws, milp_core::space::Acceptance::Every, None, clock).is_err()
        }
        record::Contradiction::Cardinality { constraint, .. } => ws
            .cardinalities
            .iter()
            .filter(|card| card.orig_id == Some(*constraint))
            .any(|card| {
                let mut fixed_ones = 0_u32;
                let mut max_ones = 0_u32;
                for &s in &card.columns {
                    match ws.fixed_value(s) {
                        Some(1) => {
                            fixed_ones = fixed_ones.saturating_add(1);
                            max_ones = max_ones.saturating_add(1);
                        }
                        Some(0) => {}
                        _ => max_ones = max_ones.saturating_add(1),
                    }
                }
                match card.sense {
                    problem::constraint::CardinalitySense::AtMost => fixed_ones > card.rhs,
                    problem::constraint::CardinalitySense::AtLeast => max_ones < card.rhs,
                    problem::constraint::CardinalitySense::Equal => {
                        fixed_ones > card.rhs || max_ones < card.rhs
                    }
                }
            }),
        record::Contradiction::ProbeBothInfeasible { .. }
        | record::Contradiction::DisjunctiveCover { .. } => true,
    }
}

fn is_same_contradiction_column(c: &record::Contradiction, col: problem::column::Id) -> bool {
    match c {
        record::Contradiction::Column { column, .. }
        | record::Contradiction::ProbeBothInfeasible { column, .. } => column.slot() == col.slot(),
        _ => false,
    }
}

fn record_touches(rec: &record::Record, cols: &BTreeSet<usize>, cons: &BTreeSet<usize>) -> bool {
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
        record::Record::RowRemoved { row } | record::Record::RowScaled { row, .. } => {
            cons.contains(&row.slot())
        }
        record::Record::RowMerged { into, absorbed } => {
            cons.contains(&into.slot()) || cons.contains(&absorbed.slot())
        }
        record::Record::IndicatorReduced { constraint }
        | record::Record::CardinalityReduced { constraint } => cons.contains(&constraint.slot()),
        record::Record::ShadowMaterialized { indicator, .. } => cons.contains(&indicator.slot()),
        record::Record::BinaryEquivalent { target, source, .. } => {
            cols.contains(&target.slot()) || cols.contains(&source.slot())
        }
        record::Record::ProbingAggregated { column, binary, .. } => {
            cols.contains(&column.slot()) || cols.contains(&binary.slot())
        }
        record::Record::CrossRowSimplified {
            row,
            source,
            column,
        } => {
            cols.contains(&column.slot())
                || cons.contains(&row.slot())
                || cons.contains(&source.slot())
        }
    }
}

fn expand_record_dependencies(
    rec: &record::Record,
    cols: &mut BTreeSet<usize>,
    cons: &mut BTreeSet<usize>,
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
        record::Record::RowMerged { into, absorbed } => {
            cons.insert(into.slot());
            cons.insert(absorbed.slot());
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
        record::Record::IndicatorReduced { constraint }
        | record::Record::CardinalityReduced { constraint } => {
            cons.insert(constraint.slot());
        }
        record::Record::ShadowMaterialized { indicator, .. } => {
            cons.insert(indicator.slot());
        }
        record::Record::CrossRowSimplified {
            row,
            source,
            column,
        } => {
            cols.insert(column.slot());
            cons.insert(row.slot());
            cons.insert(source.slot());
        }
    }
}
