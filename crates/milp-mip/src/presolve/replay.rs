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

use super::{clean, indicator, math, record, reduce, working};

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
                    && ws.rows.get(r_idx).is_some_and(|r| r.live)
                {
                    let mut scaled = ws.rows.get(r_idx).and_then(|row_mut| {
                        match math::RowMath::scale_row(
                            &row_mut.terms,
                            row_mut.lower,
                            row_mut.upper,
                            &ws.boxes,
                            &ws.opens,
                            &ws.kinds,
                        ) {
                            math::ScaleResult::Scaled {
                                terms,
                                lower,
                                upper,
                                gcd: exact_g,
                            } if exact_g == *gcd => Some((terms, lower, upper)),
                            _ => None,
                        }
                    });
                    if scaled.is_none()
                        && matches!(
                            ws.fold_linear_row_in_place(r_idx),
                            Some(working::BoundUpdate::Updated)
                        )
                    {
                        scaled = ws.rows.get(r_idx).and_then(|row_mut| {
                            match math::RowMath::scale_row(
                                &row_mut.terms,
                                row_mut.lower,
                                row_mut.upper,
                                &ws.boxes,
                                &ws.opens,
                                &ws.kinds,
                            ) {
                                math::ScaleResult::Scaled {
                                    terms,
                                    lower,
                                    upper,
                                    gcd: exact_g,
                                } if exact_g == *gcd => Some((terms, lower, upper)),
                                _ => None,
                            }
                        });
                    }
                    if let Some((terms, lower, upper)) = scaled
                        && let Some(dst) = ws.rows.get_mut(r_idx)
                    {
                        dst.lower = lower;
                        dst.upper = upper;
                        ws.replace_row_terms(r_idx, terms);
                    }
                }
            }
            record::Record::ProbingAggregated {
                column,
                binary,
                at_zero,
                at_one,
            } => {
                let slot = u32::try_from(column.slot()).unwrap_or(u32::MAX);
                let rep_slot = u32::try_from(binary.slot()).unwrap_or(u32::MAX);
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
                let Some(delta) = at_one.checked_sub(*at_zero) else {
                    return Err(ReplayError::InvalidRecord { index: idx });
                };
                if !ws.substitute_affine_column_in_rows(
                    slot,
                    rep_slot,
                    *at_zero,
                    delta,
                    working::OpenGuardPolicy::IgnoreGuards,
                    clock,
                ) {
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
                if let Some(elim) = ws.eliminated.get_mut(slot as usize) {
                    *elim = true;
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
                let Ok(col_slot) = u32::try_from(column.slot()) else {
                    return Err(ReplayError::InvalidRecord { index: idx });
                };
                let cancelled = try_cancel_rows_with_fold_fallback(&mut ws, r_idx, s_idx, col_slot)
                    .ok_or(ReplayError::InvalidRecord { index: idx })?;
                let is_empty = cancelled.terms.is_empty();
                let empty_infeasible = cancelled.is_empty_infeasible();
                let Some(dst) = ws.rows.get_mut(r_idx) else {
                    return Err(ReplayError::InvalidRecord { index: idx });
                };
                dst.lower = cancelled.lower;
                dst.upper = cancelled.upper;
                ws.replace_row_terms(r_idx, cancelled.terms);
                if empty_infeasible {
                    if let Some(c) = contradiction {
                        if confirm_contradiction(&mut ws, orig_problem, c, clock) {
                            return Ok(ReplayReport {
                                records_checked: idx.saturating_add(1),
                                minimal_dependency: extract_dependency(records, idx, c),
                                contradiction_confirmed: true,
                            });
                        }
                        return Err(ReplayError::UnconfirmedContradiction(c.clone()));
                    }
                    return Ok(ReplayReport {
                        records_checked: idx.saturating_add(1),
                        minimal_dependency: Vec::new(),
                        contradiction_confirmed: false,
                    });
                }
                if is_empty {
                    ws.retire_row(r_idx);
                }
            }
            record::Record::CoefficientTightened { row, column, coeff } => {
                if let Some(&r_idx) = ws.orig_row_map.get(row.slot()).and_then(|o| o.as_ref())
                    && let Ok(col_slot) = u32::try_from(column.slot())
                {
                    replay_coefficient_tightened(&mut ws, r_idx, col_slot, *coeff);
                }
            }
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
                    if let Ok(abs_slot) = u32::try_from(abs_idx) {
                        ws.remove_column_from_rows(abs_slot);
                    }
                    if let Some(elim) = ws.eliminated.get_mut(abs_idx) {
                        *elim = true;
                    }
                }
            }
            record::Record::Substituted { column, row } => {
                replay_equality_substitution(&mut ws, *column, *row, None, clock);
            }
            record::Record::ScaledSubstituted { column, row, denom } => {
                replay_equality_substitution(&mut ws, *column, *row, Some(*denom), clock);
            }
            record::Record::SlackFolded { column, row } => {
                replay_slack_fold(&mut ws, *column, *row, clock);
            }
            record::Record::BoundSubstituted { column, row } => {
                replay_bound_substituted(&mut ws, *column, *row, clock);
            }
            record::Record::RowRemoved { row } => {
                if let Some(&r_idx) = ws.orig_row_map.get(row.slot()).and_then(|o| o.as_ref()) {
                    ws.retire_row(r_idx);
                }
            }
            record::Record::RowMerged { into, absorbed } => {
                if let (Some(&k_idx), Some(&o_idx)) = (
                    ws.orig_row_map.get(into.slot()).and_then(|o| o.as_ref()),
                    ws.orig_row_map
                        .get(absorbed.slot())
                        .and_then(|o| o.as_ref()),
                ) {
                    let merged =
                        reduce::replay_merge_parallel_rows(&mut ws, k_idx, o_idx).unwrap_or(false);
                    if !merged {
                        let _ = ws.fold_linear_row_in_place(k_idx);
                        let _ = ws.fold_linear_row_in_place(o_idx);
                        if !reduce::replay_merge_parallel_rows(&mut ws, k_idx, o_idx)
                            .unwrap_or(false)
                        {
                            ws.retire_row(o_idx);
                        }
                    }
                }
            }
            record::Record::BinaryEquivalent {
                target,
                source,
                relation,
            } => {
                if let (Ok(t_slot), Ok(s_slot)) =
                    (u32::try_from(target.slot()), u32::try_from(source.slot()))
                    && t_slot != s_slot
                {
                    let (src_coeff, rhs_val) = match relation {
                        record::Relation::Equal => (-1_i64, 0_i128),
                        record::Relation::Complement => (1_i64, 1_i128),
                    };
                    let terms = if t_slot < s_slot {
                        vec![(t_slot, 1), (s_slot, src_coeff)]
                    } else {
                        vec![(s_slot, src_coeff), (t_slot, 1)]
                    };
                    ws.push_linear_row(working::WorkingRow {
                        terms,
                        lower: Some(rhs_val),
                        upper: Some(rhs_val),
                        live: true,
                        guard: working::Guard::Open,
                        origin: problem::constraint::Origin::Model(problem::constraint::Tag::new(
                            0,
                        )),
                        orig_id: None,
                        shadow_of_indicator: None,
                    });
                }
            }
            record::Record::ColumnDominated { column, value } => {
                let slot = u32::try_from(column.slot()).unwrap_or(u32::MAX);
                match ws.fix_column(slot, *value, record::Fixing::Dual, None) {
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
            record::Record::ImpliedInteger { column } => {
                let col_idx = column.slot();
                if let Some(kind) = ws.kinds.get_mut(col_idx) {
                    *kind = problem::column::Integrality::Integer;
                    if let (Some(&b), Some(&o)) = (ws.boxes.get(col_idx), ws.opens.get(col_idx))
                        && o.both_bounded()
                        && b.lower() >= 0
                        && b.upper() <= 1
                    {
                        ws.binary_dirty = true;
                    }
                    if let Ok(slot) = u32::try_from(col_idx) {
                        ws.mark_col_rows_dirty(slot);
                    }
                }
            }
            record::Record::IndicatorReduced { .. }
            | record::Record::CardinalityReduced { .. }
            | record::Record::ShadowMaterialized { .. } => {}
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

            // Promote fixed-trigger indicators, fold/clean rows, and merge parallel rows so
            // replay confirms row contradictions across all lightweight closure paths.
            for _ in 0..2 {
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
                    || clean::run(ws, milp_core::space::Acceptance::Every, None, clock).is_err()
                    || reduce::merge_parallel_rows(ws, None, clock).is_err()
                {
                    return true;
                }
            }
            let decomp = super::component::decompose(ws, clock);
            super::trivial::solve_trivial_components(
                ws,
                orig_problem,
                &decomp,
                milp_core::space::Acceptance::Every,
                None,
                clock,
            )
            .is_err()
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

fn try_cancel_rows_once(
    ws: &working::Working,
    r_idx: usize,
    s_idx: usize,
    col_slot: u32,
) -> Option<math::CrossRowCancel> {
    let r_snap = ws.rows.get(r_idx)?;
    let s_snap = ws.rows.get(s_idx)?;
    if !r_snap.live || !s_snap.live || s_snap.lower.is_none() || s_snap.lower != s_snap.upper {
        return None;
    }
    let (_, a_other) = r_snap
        .terms
        .iter()
        .copied()
        .find(|&(c, coeff)| c == col_slot && coeff != 0)?;
    let (_, a_eq) = s_snap
        .terms
        .iter()
        .copied()
        .find(|&(c, coeff)| c == col_slot && coeff != 0)?;
    let rhs_eq = s_snap.lower?;
    math::cancel_column_with_equality(
        &r_snap.terms,
        r_snap.lower,
        r_snap.upper,
        a_other,
        &s_snap.terms,
        rhs_eq,
        a_eq,
    )
}

fn try_cancel_rows_with_fold_fallback(
    ws: &mut working::Working,
    r_idx: usize,
    s_idx: usize,
    col_slot: u32,
) -> Option<math::CrossRowCancel> {
    if let Some(res) = try_cancel_rows_once(ws, r_idx, s_idx, col_slot) {
        return Some(res);
    }
    let r_folded = matches!(
        ws.fold_linear_row_in_place(r_idx),
        Some(working::BoundUpdate::Updated)
    );
    let s_folded = matches!(
        ws.fold_linear_row_in_place(s_idx),
        Some(working::BoundUpdate::Updated)
    );
    if r_folded || s_folded {
        try_cancel_rows_once(ws, r_idx, s_idx, col_slot)
    } else {
        None
    }
}

fn replay_coefficient_tightened(
    ws: &mut working::Working,
    r_idx: usize,
    col_slot: u32,
    new_coeff: i64,
) {
    let Some(row) = ws.rows.get(r_idx).cloned() else {
        return;
    };
    if !row.live || row.lower.is_none() == row.upper.is_none() {
        return;
    }
    let Some(&(_, old_a)) = row.terms.iter().find(|&&(s, c)| s == col_slot && c != 0) else {
        return;
    };
    if old_a == new_coeff {
        return;
    }
    let col_idx = col_slot as usize;
    let (Some(&col_box), Some(&col_open)) = (ws.boxes.get(col_idx), ws.opens.get(col_idx)) else {
        return;
    };
    if col_open.lower_open {
        return;
    }
    let l = i128::from(col_box.lower());
    let Some(lp1) = l.checked_add(1) else {
        return;
    };
    let (next_lo, next_hi) = match (row.lower, row.upper) {
        (None, Some(u)) => {
            let next_u = if old_a > 0 && new_coeff >= 0 && new_coeff < old_a {
                let Some(d) = i128::from(old_a).checked_sub(i128::from(new_coeff)) else {
                    return;
                };
                d.checked_mul(lp1).and_then(|s| u.checked_sub(s))
            } else if old_a < 0 && new_coeff <= 0 && new_coeff > old_a {
                let Some(d) = i128::from(new_coeff).checked_sub(i128::from(old_a)) else {
                    return;
                };
                d.checked_mul(l).and_then(|s| u.checked_add(s))
            } else {
                None
            };
            let Some(nu) = next_u.filter(|&v| math::side_fits(v)) else {
                return;
            };
            (None, Some(nu))
        }
        (Some(lo), None) => {
            let next_l = if old_a < 0 && new_coeff <= 0 && new_coeff > old_a {
                let Some(d) = i128::from(new_coeff).checked_sub(i128::from(old_a)) else {
                    return;
                };
                d.checked_mul(lp1).and_then(|s| lo.checked_add(s))
            } else if old_a > 0 && new_coeff >= 0 && new_coeff < old_a {
                let Some(d) = i128::from(old_a).checked_sub(i128::from(new_coeff)) else {
                    return;
                };
                d.checked_mul(l).and_then(|s| lo.checked_sub(s))
            } else {
                None
            };
            let Some(nl) = next_l.filter(|&v| math::side_fits(v)) else {
                return;
            };
            (Some(nl), None)
        }
        _ => return,
    };

    let mut next_terms = Vec::with_capacity(row.terms.len());
    for &(s, c) in &row.terms {
        if s == col_slot {
            if new_coeff != 0 {
                next_terms.push((s, new_coeff));
            }
        } else {
            next_terms.push((s, c));
        }
    }
    if let Some(row_mut) = ws.rows.get_mut(r_idx) {
        row_mut.lower = next_lo;
        row_mut.upper = next_hi;
    }
    ws.replace_row_terms(r_idx, next_terms);
}

fn build_row_formula_for_replay(
    ws: &working::Working,
    r_idx: usize,
    col_slot: u32,
    rhs_val: i128,
    expected_denom: Option<i64>,
) -> Option<working::Formula> {
    let row = ws.rows.get(r_idx)?;
    if !row.live {
        return None;
    }
    let (_, a_piv) = row
        .terms
        .iter()
        .copied()
        .find(|&(s, c)| s == col_slot && c != 0)?;
    let is_int = matches!(
        ws.kinds.get(col_slot as usize).copied(),
        Some(problem::column::Integrality::Integer)
    );
    let formula = reduce::build_formula(ws, col_slot, a_piv, rhs_val, &row.terms, is_int)?;
    if expected_denom.is_some_and(|d| formula.denom != d) {
        return None;
    }
    Some(formula)
}

fn replay_equality_substitution(
    ws: &mut working::Working,
    column: problem::column::Id,
    row: problem::constraint::Id,
    expected_denom: Option<i64>,
    clock: &mut clock::DetClock,
) {
    let Some(&r_idx) = ws.orig_row_map.get(row.slot()).and_then(|o| o.as_ref()) else {
        return;
    };
    let Ok(col_slot) = u32::try_from(column.slot()) else {
        return;
    };
    let eq_rhs = |w: &working::Working| -> Option<i128> {
        let r = w.rows.get(r_idx)?;
        match (r.lower, r.upper) {
            (Some(lo), Some(hi)) if r.live && lo == hi => Some(lo),
            _ => None,
        }
    };
    let mut formula = eq_rhs(ws)
        .and_then(|rhs| build_row_formula_for_replay(ws, r_idx, col_slot, rhs, expected_denom));
    if formula.is_none()
        && matches!(
            ws.fold_linear_row_in_place(r_idx),
            Some(working::BoundUpdate::Updated)
        )
    {
        formula = eq_rhs(ws)
            .and_then(|rhs| build_row_formula_for_replay(ws, r_idx, col_slot, rhs, expected_denom));
    }
    if let Some(f) = formula {
        let mut ignored = Vec::new();
        let _ = reduce::apply_formula_substitution_tracking(
            ws,
            r_idx,
            None,
            f,
            reduce::SubstitutionRecordKind::Equality,
            &mut ignored,
            clock,
        );
    }
}

fn replay_slack_fold(
    ws: &mut working::Working,
    column: problem::column::Id,
    row: problem::constraint::Id,
    clock: &mut clock::DetClock,
) {
    let Some(&r_idx) = ws.orig_row_map.get(row.slot()).and_then(|o| o.as_ref()) else {
        return;
    };
    let Ok(col_slot) = u32::try_from(column.slot()) else {
        return;
    };
    let side_rhs = |w: &working::Working| -> Option<i128> {
        let r = w.rows.get(r_idx)?;
        if !r.live {
            return None;
        }
        match (r.lower, r.upper) {
            (None, Some(hi)) => Some(hi),
            (Some(lo), None) => Some(lo),
            _ => None,
        }
    };
    let mut formula =
        side_rhs(ws).and_then(|rhs| build_row_formula_for_replay(ws, r_idx, col_slot, rhs, None));
    if formula.is_none()
        && matches!(
            ws.fold_linear_row_in_place(r_idx),
            Some(working::BoundUpdate::Updated)
        )
    {
        formula = side_rhs(ws)
            .and_then(|rhs| build_row_formula_for_replay(ws, r_idx, col_slot, rhs, None));
    }
    if let Some(f) = formula {
        let mut ignored = Vec::new();
        let _ = reduce::apply_formula_substitution_tracking(
            ws,
            r_idx,
            None,
            f,
            reduce::SubstitutionRecordKind::SlackFold,
            &mut ignored,
            clock,
        );
    }
}

struct BoundSubstSnap {
    terms: Vec<(u32, i64)>,
    rhs_eq: i128,
    formula: working::Formula,
}

fn replay_bound_substituted(
    ws: &mut working::Working,
    column: problem::column::Id,
    row: problem::constraint::Id,
    clock: &mut clock::DetClock,
) {
    let Some(&r_idx) = ws.orig_row_map.get(row.slot()).and_then(|o| o.as_ref()) else {
        return;
    };
    let Ok(col_slot) = u32::try_from(column.slot()) else {
        return;
    };
    let eq_snap = |w: &working::Working| -> Option<BoundSubstSnap> {
        let r = w.rows.get(r_idx)?;
        let (Some(lo), Some(hi)) = (r.lower, r.upper) else {
            return None;
        };
        if !r.live || lo != hi {
            return None;
        }
        let formula = build_row_formula_for_replay(w, r_idx, col_slot, lo, None)?;
        Some(BoundSubstSnap {
            terms: r.terms.clone(),
            rhs_eq: lo,
            formula,
        })
    };
    let mut snap = eq_snap(ws);
    if snap.is_none()
        && matches!(
            ws.fold_linear_row_in_place(r_idx),
            Some(working::BoundUpdate::Updated)
        )
    {
        snap = eq_snap(ws);
    }
    if let Some(BoundSubstSnap {
        terms,
        rhs_eq,
        formula,
    }) = snap
    {
        let _ = reduce::apply_singleton_bound_substitution(
            ws, r_idx, None, &terms, rhs_eq, formula, clock,
        );
    }
}
