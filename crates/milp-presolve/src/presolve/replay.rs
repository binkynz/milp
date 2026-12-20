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

use milp_core::{clock, domain, problem};

pub use super::replay_ops::extract_dependency;
use super::{clean, indicator, indicator_shadow, math, record, reduce, replay_ops, working};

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
    let mut last_ind_witness: Option<(u32, problem::constraint::Id)> = None;

    for (idx, rec) in records.iter().enumerate() {
        clock.record(clock::CounterFamily::Scan, 1);
        let prev_ind_witness = last_ind_witness.take();
        match rec {
            record::Record::ColumnFixed {
                column,
                value,
                fixing,
                witness,
            } => {
                if let Some(report) = replay_fix_column_step(
                    &mut ws,
                    *column,
                    *value,
                    (*fixing, *witness),
                    records,
                    idx,
                    contradiction,
                )? {
                    return Ok(report);
                }
                if matches!(fixing, record::Fixing::IndicatorOrCardinality)
                    && let Some(w) = witness
                    && let Ok(slot) = u32::try_from(column.slot())
                {
                    last_ind_witness = Some((slot, *w));
                }
            }
            record::Record::BoundTightened {
                column,
                lower,
                upper,
                fixing,
            } => {
                let slot = parse_admitted_column_slot(&ws, *column, idx)?;
                if lower.is_none() && upper.is_none() {
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
                if lower.is_some_and(|lo| !domain::Bounds::admits(i128::from(lo)))
                    || upper.is_some_and(|hi| !domain::Bounds::admits(i128::from(hi)))
                {
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
                if let (Some(lo), Some(hi)) = (*lower, *upper)
                    && lo > hi
                {
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
                let lo_infeasible = lower.is_some_and(|lo| {
                    ws.tighten_bound(slot, domain::Side::Lower, lo, *fixing, None)
                        == working::BoundUpdate::Infeasible
                });
                let hi_infeasible = !lo_infeasible
                    && upper.is_some_and(|hi| {
                        ws.tighten_bound(slot, domain::Side::Upper, hi, *fixing, None)
                            == working::BoundUpdate::Infeasible
                    });
                if lo_infeasible || hi_infeasible {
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
            }
            record::Record::RowScaled { row, gcd } => {
                replay_row_scaled_step(&mut ws, *row, *gcd, idx)?;
            }
            record::Record::ProbingAggregated {
                column,
                binary,
                at_zero,
                at_one,
            } => {
                let slot = parse_admitted_column_slot(&ws, *column, idx)?;
                let rep_slot = parse_admitted_column_slot(&ws, *binary, idx)?;
                if slot == rep_slot
                    || !ws.is_binary(rep_slot)
                    || ws.eliminated.get(rep_slot as usize).copied() != Some(false)
                    || *at_zero == *at_one
                    || !domain::Bounds::admits(i128::from(*at_zero))
                    || !domain::Bounds::admits(i128::from(*at_one))
                    || !replay_ops::is_open_pivot_column(&ws, slot as usize)
                {
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
                let Some(delta) = at_one.checked_sub(*at_zero) else {
                    return Err(ReplayError::InvalidRecord { index: idx });
                };
                if !milp_core::domain::Coefficient::admits(i128::from(delta)) {
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
                let lo = (*at_zero).min(*at_one);
                let hi = (*at_zero).max(*at_one);
                let (Some(&col_box), Some(&col_open)) =
                    (ws.boxes.get(slot as usize), ws.opens.get(slot as usize))
                else {
                    return Err(ReplayError::InvalidRecord { index: idx });
                };
                if (!col_open.lower_open && lo < col_box.lower())
                    || (!col_open.upper_open && hi > col_box.upper())
                {
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
                if ws.tighten_bound(slot, domain::Side::Lower, lo, record::Fixing::Probed, None)
                    == working::BoundUpdate::Infeasible
                    || ws.tighten_bound(slot, domain::Side::Upper, hi, record::Fixing::Probed, None)
                        == working::BoundUpdate::Infeasible
                {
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
                if !ws.substitute_affine_column_with_objectives(
                    slot,
                    rep_slot,
                    *at_zero,
                    delta,
                    working::OpenGuardPolicy::EnforceOpen,
                    clock,
                ) {
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
                if let Some(elim) = ws.eliminated.get_mut(slot as usize) {
                    *elim = true;
                }
            }
            record::Record::CoefficientTightened { row, column, coeff } => {
                let Ok(col_slot) = u32::try_from(column.slot()) else {
                    return Err(ReplayError::InvalidRecord { index: idx });
                };
                if let Some(&r_idx) = ws.orig_row_map.get(row.slot()).and_then(|o| o.as_ref()) {
                    if !replay_ops::replay_coefficient_tightened(
                        &mut ws, r_idx, col_slot, *coeff, clock,
                    ) {
                        return Err(ReplayError::InvalidRecord { index: idx });
                    }
                } else if let Some(i_idx) = ws
                    .indicators
                    .iter()
                    .position(|ind| ind.live && ind.orig_id == Some(*row))
                {
                    if !replay_ops::replay_indicator_coefficient_tightened(
                        &mut ws, i_idx, col_slot, *coeff,
                    ) {
                        return Err(ReplayError::InvalidRecord { index: idx });
                    }
                } else {
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
            }
            record::Record::ColumnsMerged { into, absorbed } => {
                replay_ops::replay_columns_merged(&mut ws, *into, *absorbed, idx)?;
            }
            record::Record::Substituted { column, row } => {
                replay_ops::replay_equality_substitution(
                    &mut ws,
                    *column,
                    *row,
                    Some(1),
                    clock,
                    idx,
                )?;
            }
            record::Record::ScaledSubstituted { column, row, denom } => {
                if *denom <= 1 {
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
                replay_ops::replay_equality_substitution(
                    &mut ws,
                    *column,
                    *row,
                    Some(*denom),
                    clock,
                    idx,
                )?;
            }
            record::Record::SlackFolded { column, row } => {
                replay_ops::replay_slack_fold(&mut ws, *column, *row, clock, idx)?;
            }
            record::Record::BoundSubstituted { column, row } => {
                replay_ops::replay_bound_substituted(&mut ws, *column, *row, clock, idx)?;
            }
            record::Record::RowRemoved { row } => {
                if let Some(&r_idx) = ws.orig_row_map.get(row.slot()).and_then(|o| o.as_ref()) {
                    ws.retire_row(r_idx);
                }
            }
            record::Record::RowMerged { into, absorbed } => {
                let (Some(&k_idx), Some(&o_idx)) = (
                    ws.orig_row_map.get(into.slot()).and_then(|o| o.as_ref()),
                    ws.orig_row_map
                        .get(absorbed.slot())
                        .and_then(|o| o.as_ref()),
                ) else {
                    return Err(ReplayError::InvalidRecord { index: idx });
                };
                if k_idx == o_idx {
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
                if let Some(report) = replay_ops::replay_row_merged_step(
                    &mut ws,
                    (k_idx, o_idx),
                    (
                        record::RowRef::Original(*into),
                        record::RowRef::Original(*absorbed),
                    ),
                    records,
                    idx,
                    contradiction,
                )? {
                    return Ok(report);
                }
            }
            record::Record::SyntheticSubstituted {
                column,
                synthetic_row,
                kind,
            } => {
                let Some(r_idx) = ws.synthetic_row_map.get(*synthetic_row as usize).copied() else {
                    return Err(ReplayError::InvalidRecord { index: idx });
                };
                match *kind {
                    record::SyntheticSubstitutionKind::Equality => {
                        replay_ops::replay_equality_substitution_at_row(
                            &mut ws,
                            *column,
                            r_idx,
                            Some(1),
                            clock,
                            idx,
                        )?;
                    }
                    record::SyntheticSubstitutionKind::ScaledEquality { denom } => {
                        if denom <= 1 {
                            return Err(ReplayError::InvalidRecord { index: idx });
                        }
                        replay_ops::replay_equality_substitution_at_row(
                            &mut ws,
                            *column,
                            r_idx,
                            Some(denom),
                            clock,
                            idx,
                        )?;
                    }
                    record::SyntheticSubstitutionKind::SlackFold => {
                        replay_ops::replay_slack_fold_at_row(&mut ws, *column, r_idx, clock, idx)?;
                    }
                    record::SyntheticSubstitutionKind::BoundSingleton => {
                        replay_ops::replay_bound_substituted_at_row(
                            &mut ws, *column, r_idx, clock, idx,
                        )?;
                    }
                }
            }
            record::Record::SyntheticRowMerged { into, absorbed } => {
                let (Some(k_idx), Some(o_idx)) =
                    (resolve_row_ref(&ws, *into), resolve_row_ref(&ws, *absorbed))
                else {
                    return Err(ReplayError::InvalidRecord { index: idx });
                };
                if k_idx == o_idx {
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
                if let Some(report) = replay_ops::replay_row_merged_step(
                    &mut ws,
                    (k_idx, o_idx),
                    (*into, *absorbed),
                    records,
                    idx,
                    contradiction,
                )? {
                    return Ok(report);
                }
            }
            record::Record::BinaryEquivalent {
                target,
                source,
                relation,
            } => {
                let t_slot = parse_admitted_column_slot(&ws, *target, idx)?;
                let s_slot = parse_admitted_column_slot(&ws, *source, idx)?;
                if t_slot == s_slot
                    || !ws.is_binary(t_slot)
                    || !ws.is_binary(s_slot)
                    || ws.eliminated.get(t_slot as usize).copied() != Some(false)
                    || ws.eliminated.get(s_slot as usize).copied() != Some(false)
                {
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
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
                    origin: problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                    orig_id: None,
                    shadow_of_indicator: None,
                });
            }
            record::Record::ColumnDominated { column, value } => {
                if let Some(report) = replay_fix_column_step(
                    &mut ws,
                    *column,
                    *value,
                    (record::Fixing::Dual, None),
                    records,
                    idx,
                    contradiction,
                )? {
                    return Ok(report);
                }
            }
            record::Record::ImpliedInteger { column } => {
                let slot = parse_admitted_column_slot(&ws, *column, idx)?;
                let col_idx = slot as usize;
                if ws.eliminated.get(col_idx).copied() != Some(false)
                    || !matches!(
                        ws.kinds.get(col_idx),
                        Some(problem::column::Integrality::Continuous)
                    )
                    || !ws.row_inc.get(col_idx).is_some_and(|inc| {
                        inc.iter().any(|&r_idx| {
                            ws.rows.get(r_idx).is_some_and(|row| {
                                clean::implied_integer_candidate(&ws, row) == Some(slot)
                            })
                        })
                    })
                {
                    return Err(ReplayError::InvalidRecord { index: idx });
                }
                if let Some(kind) = ws.kinds.get_mut(col_idx) {
                    *kind = problem::column::Integrality::Integer;
                    if let (Some(&b), Some(&o)) = (ws.boxes.get(col_idx), ws.opens.get(col_idx))
                        && o.both_bounded()
                        && b.lower() >= 0
                        && b.upper() <= 1
                    {
                        ws.binary_dirty = true;
                    }
                    ws.mark_col_rows_dirty(slot);
                }
            }
            record::Record::IndicatorReduced { constraint } => {
                replay_indicator_reduced_step(&mut ws, *constraint, prev_ind_witness, idx)?;
            }
            record::Record::CardinalityReduced { .. }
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

fn parse_admitted_column_slot(
    ws: &working::Working,
    column: problem::column::Id,
    idx: usize,
) -> Result<u32, ReplayError> {
    let Ok(slot) = u32::try_from(column.slot()) else {
        return Err(ReplayError::InvalidRecord { index: idx });
    };
    if (slot as usize) >= ws.boxes.len() {
        return Err(ReplayError::InvalidRecord { index: idx });
    }
    Ok(slot)
}

fn replay_fix_column_step(
    ws: &mut working::Working,
    column: problem::column::Id,
    value: i64,
    (fixing, witness): (record::Fixing, Option<problem::constraint::Id>),
    records: &[record::Record],
    idx: usize,
    contradiction: Option<&record::Contradiction>,
) -> Result<Option<ReplayReport>, ReplayError> {
    let slot = parse_admitted_column_slot(ws, column, idx)?;
    if !domain::Bounds::admits(i128::from(value)) {
        return Err(ReplayError::InvalidRecord { index: idx });
    }
    match ws.fix_column(slot, value, fixing, witness) {
        working::BoundUpdate::Infeasible => {
            if let Some(c) = contradiction
                && is_same_contradiction_column(c, column)
            {
                return Ok(Some(ReplayReport {
                    records_checked: idx.saturating_add(1),
                    minimal_dependency: extract_dependency(records, idx, c),
                    contradiction_confirmed: true,
                }));
            }
            Err(ReplayError::InconsistentBound {
                index: idx,
                column: slot,
            })
        }
        working::BoundUpdate::Updated | working::BoundUpdate::Unchanged => Ok(None),
    }
}

type ScaledPayload = (Vec<(u32, i64)>, Option<i128>, Option<i128>);

fn match_scaled_payload(
    terms: &[(u32, i64)],
    lower: Option<i128>,
    upper: Option<i128>,
    gcd: u64,
    ws: &working::Working,
) -> Option<ScaledPayload> {
    match math::RowMath::scale_row(terms, lower, upper, &ws.boxes, &ws.opens, &ws.kinds) {
        math::ScaleResult::Scaled {
            terms,
            lower,
            upper,
            gcd: exact_g,
        } if exact_g == gcd => Some((terms, lower, upper)),
        _ => None,
    }
}

fn replay_row_scaled_step(
    ws: &mut working::Working,
    row: problem::constraint::Id,
    gcd: u64,
    idx: usize,
) -> Result<(), ReplayError> {
    if let Some(&r_idx) = ws.orig_row_map.get(row.slot()).and_then(|o| o.as_ref()) {
        if !ws.rows.get(r_idx).is_some_and(|r| r.live) {
            return Err(ReplayError::InvalidRecord { index: idx });
        }
        let mut scaled = ws
            .rows
            .get(r_idx)
            .and_then(|r| match_scaled_payload(&r.terms, r.lower, r.upper, gcd, ws));
        if scaled.is_none()
            && matches!(
                ws.fold_linear_row_in_place(r_idx),
                Some(working::BoundUpdate::Updated)
            )
        {
            scaled = ws
                .rows
                .get(r_idx)
                .and_then(|r| match_scaled_payload(&r.terms, r.lower, r.upper, gcd, ws));
        }
        let Some((terms, lower, upper)) = scaled else {
            return Err(ReplayError::InvalidRecord { index: idx });
        };
        if let Some(dst) = ws.rows.get_mut(r_idx) {
            dst.lower = lower;
            dst.upper = upper;
        }
        ws.replace_row_terms(r_idx, terms);
        return Ok(());
    }

    if let Some(i_idx) = ws
        .indicators
        .iter()
        .position(|ind| ind.live && ind.orig_id == Some(row))
    {
        let Some((terms, lower, upper)) = ws
            .indicators
            .get(i_idx)
            .and_then(|ind| match_scaled_payload(&ind.terms, ind.lower, ind.upper, gcd, ws))
        else {
            return Err(ReplayError::InvalidRecord { index: idx });
        };
        if let Some(dst) = ws.indicators.get_mut(i_idx) {
            dst.lower = lower;
            dst.upper = upper;
        }
        ws.replace_indicator_terms(i_idx, terms);
        return Ok(());
    }

    Err(ReplayError::InvalidRecord { index: idx })
}

fn resolve_row_ref(ws: &working::Working, r: record::RowRef) -> Option<usize> {
    match r {
        record::RowRef::Original(id) => ws.orig_row_map.get(id.slot()).and_then(|o| *o),
        record::RowRef::Synthetic(syn_id) => ws.synthetic_row_map.get(syn_id as usize).copied(),
    }
}

fn replay_indicator_reduced_step(
    ws: &mut working::Working,
    constraint: problem::constraint::Id,
    prev_ind_witness: Option<(u32, problem::constraint::Id)>,
    idx: usize,
) -> Result<(), ReplayError> {
    let Some(i_idx) = ws
        .indicators
        .iter()
        .position(|ind| ind.live && ind.orig_id == Some(constraint))
    else {
        return Err(ReplayError::InvalidRecord { index: idx });
    };
    let Some(ind) = ws.indicators.get(i_idx).cloned() else {
        return Err(ReplayError::InvalidRecord { index: idx });
    };

    if prev_ind_witness == Some((ind.literal, constraint)) {
        indicator::retire_indicator_and_shadow_with_log(
            ws,
            i_idx,
            ind.shadow_row,
            ind.orig_id,
            working::RecordLog::Suppress,
        );
        return Ok(());
    }

    if let Some(lit_val) = ws.fixed_value(ind.literal) {
        match indicator::apply_fixed_trigger_indicator(
            ws,
            i_idx,
            lit_val,
            working::RecordLog::Suppress,
        ) {
            Ok(true) => return Ok(()),
            Ok(false) => {}
            Err(_) => return Err(ReplayError::InvalidRecord { index: idx }),
        }
    }

    if indicator::fold_indicator_payload_in_place(ws, i_idx) == working::BoundUpdate::Updated {
        return Ok(());
    }

    if let Some(span) = math::Span::over(&ind.terms, &ws.boxes, &ws.opens)
        && (span.always_satisfied(ind.lower, ind.upper) || span.is_infeasible(ind.lower, ind.upper))
    {
        indicator::retire_indicator_and_shadow_with_log(
            ws,
            i_idx,
            ind.shadow_row,
            ind.orig_id,
            working::RecordLog::Suppress,
        );
        return Ok(());
    }

    if indicator::try_compress_iff_equivalence(ws, i_idx, working::RecordLog::Suppress) {
        return Ok(());
    }

    if indicator::try_drop_non_binding_indicator_side(ws, i_idx, working::RecordLog::Suppress) {
        return Ok(());
    }

    if matches!(ind.mode, problem::constraint::IndicatorMode::Iff)
        && indicator::can_weaken_iff_to_if_preconditions(ws, &ind)
        && let Some(ind_mut) = ws.indicators.get_mut(i_idx)
    {
        ind_mut.mode = problem::constraint::IndicatorMode::If;
        return Ok(());
    }

    if indicator_shadow::try_linearize_single_var_if(
        ws,
        i_idx,
        i128::from(u64::MAX),
        working::RecordLog::Suppress,
    ) {
        return Ok(());
    }

    Err(ReplayError::InvalidRecord { index: idx })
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
                milp_model::policy::IndicatorPresolveMode::Basic,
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
                && rw.live
                && let Some(span) = math::Span::over(&rw.terms, &ws.boxes, &ws.opens)
            {
                return span.is_infeasible(rw.lower, rw.upper);
            }
            false
        }
        record::Contradiction::Row { row, .. } => {
            if let Some(Some(r_idx)) = ws.orig_row_map.get(row.slot()).copied()
                && let Some(rw) = ws.rows.get(r_idx)
                && rw.live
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
                    milp_model::policy::IndicatorPresolveMode::Basic,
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

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use crate::presolve::record;

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
    }

    fn origin(tag: u32) -> problem::constraint::Origin {
        problem::constraint::Origin::Model(problem::constraint::Tag::new(tag))
    }

    #[test]
    fn row_merged_propagates_contradiction_and_rejects_non_parallel_merge() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0, 5).unwrap();
        let y = b.add_integer(0, 5).unwrap();
        let r0 = b
            .add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtLeast(6), origin(1))
            .unwrap();
        let r1 = b
            .add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtMost(4), origin(2))
            .unwrap();
        let r2 = b
            .add_linear_domain(vec![(x, 1), (y, 2)], domain::Range::AtMost(10), origin(3))
            .unwrap();
        b.objective(vec![(x, 1)]).unwrap();
        let prob = b.build().unwrap();

        // Conflicting parallel merge must NOT succeed with contradiction=None.
        let merge_conflict = vec![record::Record::RowMerged {
            into: r0,
            absorbed: r1,
        }];
        let mut clk_none = test_clock();
        assert!(matches!(
            super::verify_replay(&prob, &merge_conflict, None, &mut clk_none),
            Err(super::ReplayError::UnconfirmedContradiction { .. })
        ));

        // Conflicting parallel merge confirms Contradiction::Row on `into`.
        let witness = record::Contradiction::Row {
            row: r0,
            least: 6,
            most: 4,
        };
        let mut clk_ok = test_clock();
        let rep =
            super::verify_replay(&prob, &merge_conflict, Some(&witness), &mut clk_ok).unwrap();
        assert!(rep.contradiction_confirmed);

        // Merging non-parallel rows returns InvalidRecord without swallowing.
        let bad_merge = vec![record::Record::RowMerged {
            into: r0,
            absorbed: r2,
        }];
        let mut clk_bad = test_clock();
        assert!(matches!(
            super::verify_replay(&prob, &bad_merge, None, &mut clk_bad),
            Err(super::ReplayError::InvalidRecord { index: 0, .. })
        ));
    }

    #[test]
    fn retired_row_cannot_confirm_row_contradiction_without_live_failure() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().unwrap();
        let r0 = b
            .add_linear_domain(vec![(x, 1)], domain::Range::Equal(1), origin(10))
            .unwrap();
        let r1 = b
            .add_linear_domain(vec![(x, 1)], domain::Range::Equal(1), origin(11))
            .unwrap();
        b.objective(vec![(x, 1)]).unwrap();
        let prob = b.build().unwrap();

        let recs = vec![record::Record::RowMerged {
            into: r0,
            absorbed: r1,
        }];
        // Witnessing `absorbed` after it was retired must not match via stale span checks.
        let fake_witness = record::Contradiction::Row {
            row: r1,
            least: 0,
            most: 0,
        };
        let mut clk = test_clock();
        assert!(matches!(
            super::verify_replay(&prob, &recs, Some(&fake_witness), &mut clk),
            Err(super::ReplayError::UnconfirmedContradiction { .. })
        ));
    }

    #[test]
    fn replay_rejects_malformed_probing_and_substitution_records_and_accepts_live_indicator_tighten()
     {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().unwrap();
        let x = b.add_integer(0, 5).unwrap();
        let c = b.add_continuous(0, 10).unwrap();
        let u = b.add_binary().unwrap();
        let w = b.add_binary().unwrap();
        let r_eq = b
            .add_linear_domain(vec![(x, 1), (c, 2)], domain::Range::Equal(4), origin(20))
            .unwrap();
        let r_ind = b
            .add_indicator(
                z,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::If,
                vec![(u, 4), (w, 1)],
                problem::scalar::LinearRange::le(4),
                origin(21),
            )
            .unwrap();
        b.objective(vec![(x, 1)]).unwrap();
        let prob = b.build().unwrap();

        // ProbingAggregated requires binary representative and at_zero != at_one.
        for bad_probe in [
            record::Record::ProbingAggregated {
                column: c,
                binary: x,
                at_zero: 0,
                at_one: 1,
            },
            record::Record::ProbingAggregated {
                column: x,
                binary: z,
                at_zero: 2,
                at_one: 2,
            },
        ] {
            let mut clk = test_clock();
            assert!(matches!(
                super::verify_replay(&prob, &[bad_probe], None, &mut clk),
                Err(super::ReplayError::InvalidRecord { index: 0, .. })
            ));
        }

        // Malformed Substituted, ScaledSubstituted, SlackFolded, BoundSubstituted, CoefficientTightened.
        for bad_rec in [
            record::Record::Substituted {
                column: x,
                row: r_ind,
            },
            record::Record::ScaledSubstituted {
                column: c,
                row: r_eq,
                denom: 1,
            },
            record::Record::SlackFolded {
                column: x,
                row: r_eq,
            },
            record::Record::BoundSubstituted {
                column: z,
                row: r_eq,
            },
            record::Record::CoefficientTightened {
                row: r_eq,
                column: x,
                coeff: 1,
            },
        ] {
            let mut clk = test_clock();
            assert!(
                matches!(
                    super::verify_replay(&prob, std::slice::from_ref(&bad_rec), None, &mut clk),
                    Err(super::ReplayError::InvalidRecord { index: 0, .. })
                ),
                "expected InvalidRecord for {bad_rec:?}"
            );
        }

        // CoefficientTightened on a live `If` indicator with valid unit-span slack replays cleanly.
        let mut clk_ind = test_clock();
        let ind_ok = vec![record::Record::CoefficientTightened {
            row: r_ind,
            column: u,
            coeff: 1,
        }];
        let rep = super::verify_replay(&prob, &ind_ok, None, &mut clk_ind).unwrap();
        assert_eq!(rep.records_checked, 1);
    }

    #[test]
    fn slack_fold_replays_cleanly_with_unfolded_fixed_col_and_nonzero_obj() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let x1 = b.add_binary().unwrap();
        let x2 = b.add_continuous(1, 1).unwrap();
        let x5 = b.add_continuous(-1, 0).unwrap();
        let r0 = b
            .add_linear_domain(
                vec![(x5, 13), (x2, -6), (x1, 14)],
                domain::Range::AtLeast(-6),
                tag(0),
            )
            .unwrap();
        b.objective(vec![(x1, 5), (x2, 5), (x5, 6)]).unwrap();
        let prob = b.build().unwrap();

        let records = vec![
            record::Record::CoefficientTightened {
                row: r0,
                column: x1,
                coeff: 13,
            },
            record::Record::SlackFolded {
                column: x5,
                row: r0,
            },
        ];
        let mut clk = test_clock();
        let rep = super::verify_replay(&prob, &records, None, &mut clk).unwrap();
        assert_eq!(rep.records_checked, 2);
    }

    #[test]
    fn scaled_doubleton_fixing_companion_replays_cleanly() {
        let mut b = problem::builder::Builder::new();
        let x_p = b.add_continuous(0, 1).expect("x_p");
        let x_q = b.add_integer(0, 1).expect("x_q");
        let r0 = b
            .add_linear_domain(
                vec![(x_p, 2), (x_q, 3)],
                domain::Range::Equal(3),
                origin(30),
            )
            .expect("r0");
        b.add_linear_domain(
            vec![(x_p, 1), (x_q, 1)],
            domain::Range::AtMost(10),
            origin(31),
        )
        .expect("r1");
        b.objective(vec![(x_q, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = super::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        assert!(
            crate::presolve::aggregate::substitute_equalities_with_policy(
                &mut ws,
                milp_core::space::Acceptance::Every,
                milp_model::policy::PerMille::new(200).expect("fill"),
                milp_model::policy::PositiveU64::new(1_000_000, "aggregate_max_dynamism")
                    .expect("dyn"),
                None,
                &mut clk,
            )
            .expect("aggregate")
        );
        assert!(
            ws.records.iter().any(|r| matches!(
                r,
                record::Record::ScaledSubstituted { column, row, denom: 2 }
                    if *column == x_p && *row == r0
            )),
            "expected ScaledSubstituted with denom=2, got {:?}",
            ws.records
        );
        assert_eq!(ws.fixed_value(1), Some(1));

        let mut rclk = test_clock();
        let rep = super::verify_replay(&prob, &ws.records, None, &mut rclk).expect("replay");
        assert_eq!(rep.records_checked, ws.records.len());

        // Even if the companion variable was fixed prior to ScaledSubstituted without folding `r0`,
        // replay reconstructs the scaled formula without stripping the companion term.
        let pre_fixed_records = vec![
            record::Record::ColumnFixed {
                column: x_q,
                value: 1,
                fixing: record::Fixing::Activity,
                witness: Some(r0),
            },
            record::Record::ScaledSubstituted {
                column: x_p,
                row: r0,
                denom: 2,
            },
        ];
        let mut pclk = test_clock();
        let rep2 = super::verify_replay(&prob, &pre_fixed_records, None, &mut pclk)
            .expect("unfolded companion replay");
        assert_eq!(rep2.records_checked, 2);
    }

    #[test]
    fn bound_substituted_replays_cleanly_with_unfolded_fixed_companion() {
        let mut b = problem::builder::Builder::new();
        let x_p = b.add_continuous(0, 1).expect("x_p");
        let x_q = b.add_binary().expect("x_q");
        let r0 = b
            .add_linear_domain(
                vec![(x_p, 1), (x_q, 1)],
                domain::Range::Equal(1),
                origin(40),
            )
            .expect("r0");
        b.objective(vec![(x_q, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let records = vec![
            record::Record::ColumnFixed {
                column: x_q,
                value: 1,
                fixing: record::Fixing::Activity,
                witness: None,
            },
            record::Record::BoundSubstituted {
                column: x_p,
                row: r0,
            },
        ];
        let mut clk = test_clock();
        let rep = super::verify_replay(&prob, &records, None, &mut clk)
            .expect("BoundSubstituted with un-folded fixed variable must replay");
        assert_eq!(rep.records_checked, 2);
    }

    #[test]
    fn probing_aggregated_enforces_open_guards_and_updates_objectives() {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().expect("z");
        let x = b.add_integer(0, 5).expect("x");
        b.add_linear_domain(vec![(x, 1), (z, -2)], domain::Range::Equal(1), origin(50))
            .expect("r_eq");
        b.objective(vec![(x, 3), (z, 5)]).expect("obj");
        let prob = b.build().expect("prob");

        // Protected row must be rejected under EnforceOpen during ProbingAggregated replay.
        let mut clk_prot = test_clock();
        let mut ws_prot =
            super::working::Working::from_problem(&prob, None, &mut clk_prot).expect("ws_prot");
        if let Some(row) = ws_prot.rows.get_mut(0) {
            row.guard = super::working::Guard::Protected;
        }
        assert!(!ws_prot.substitute_affine_column_with_objectives(
            1,
            0,
            1,
            2,
            super::working::OpenGuardPolicy::EnforceOpen,
            &mut clk_prot,
        ));

        // Open row updates objective constant (`+ 3 * 1 = 3`) and representative coeff (`5 + 3 * 2 = 11`).
        let mut clk_open = test_clock();
        let mut ws_open =
            super::working::Working::from_problem(&prob, None, &mut clk_open).expect("ws_open");
        assert!(ws_open.substitute_affine_column_with_objectives(
            1,
            0,
            1,
            2,
            super::working::OpenGuardPolicy::EnforceOpen,
            &mut clk_open,
        ));
        let obj = ws_open.objectives.first().expect("obj");
        assert_eq!(obj.constant, 3);
        assert_eq!(obj.terms.get(&1), None);
        assert_eq!(obj.terms.get(&0), Some(&11));
    }

    #[test]
    fn columns_merged_updates_objectives_and_rejects_open_or_overflowing_bounds() {
        // 1. Valid bounded merge clears `absorbed` from all objectives.
        let mut b1 = problem::builder::Builder::new();
        let x0 = b1.add_integer(0, 3).expect("x0");
        let x1 = b1.add_integer(1, 4).expect("x1");
        b1.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtMost(5), origin(60))
            .expect("row");
        b1.objective(vec![(x0, 2), (x1, 2)]).expect("obj");
        let p1 = b1.build().expect("p1");

        let mut clk1 = test_clock();
        let mut ws1 = super::working::Working::from_problem(&p1, None, &mut clk1).expect("ws1");
        super::replay_ops::replay_columns_merged(&mut ws1, x0, x1, 0).expect("valid merge");
        assert_eq!(
            ws1.boxes.first().map(|bx| (bx.lower(), bx.upper())),
            Some((1, 7))
        );
        assert_eq!(ws1.objectives.first().and_then(|o| o.terms.get(&1)), None);
        assert_eq!(
            ws1.objectives.first().and_then(|o| o.terms.get(&0)),
            Some(&2)
        );

        // 2. Open bound on a merged column returns InvalidRecord rather than silently no-oping.
        let mut b2 = problem::builder::Builder::new();
        let y0 = b2
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Finite(0),
                    problem::column::Side::Free,
                    problem::column::Integrality::Integer,
                )
                .expect("y0_col"),
            )
            .expect("y0");
        let y1 = b2.add_integer(0, 2).expect("y1");
        b2.add_linear_domain(vec![(y0, 1), (y1, 1)], domain::Range::AtMost(5), origin(61))
            .expect("row2");
        b2.objective(vec![(y0, 1), (y1, 1)]).expect("obj2");
        let p2 = b2.build().expect("p2");

        let mut clk2 = test_clock();
        assert!(matches!(
            super::verify_replay(
                &p2,
                &[record::Record::ColumnsMerged {
                    into: y0,
                    absorbed: y1,
                }],
                None,
                &mut clk2,
            ),
            Err(super::ReplayError::InvalidRecord { index: 0 })
        ));

        // 3. Widened bound exceeding domain::Bounds::LIMIT returns InvalidRecord.
        let mut b3 = problem::builder::Builder::new();
        let z0 = b3.add_integer(0, domain::BOUND_LIMIT).expect("z0");
        let z1 = b3.add_integer(0, 1).expect("z1");
        b3.add_linear_domain(vec![(z0, 1), (z1, 1)], domain::Range::AtMost(5), origin(62))
            .expect("row3");
        b3.objective(vec![(z0, 1), (z1, 1)]).expect("obj3");
        let p3 = b3.build().expect("p3");

        let mut clk3 = test_clock();
        assert!(matches!(
            super::verify_replay(
                &p3,
                &[record::Record::ColumnsMerged {
                    into: z0,
                    absorbed: z1,
                }],
                None,
                &mut clk3,
            ),
            Err(super::ReplayError::InvalidRecord { index: 0 })
        ));
    }

    #[test]
    fn columns_merged_validates_kind_bounds_objectives_and_row_profiles_and_probing_checks_bounds()
    {
        // 1. Mismatched integrality rejected.
        {
            let mut b = problem::builder::Builder::new();
            let c0 = b.add_integer(0, 3).expect("c0");
            let c1 = b.add_continuous(0, 3).expect("c1");
            b.add_linear_domain(vec![(c0, 1), (c1, 1)], domain::Range::AtMost(5), origin(70))
                .expect("r");
            b.objective(vec![(c0, 1), (c1, 1)]).expect("obj");
            let prob = b.build().expect("prob");
            let mut clk = test_clock();
            assert!(matches!(
                super::verify_replay(
                    &prob,
                    &[record::Record::ColumnsMerged {
                        into: c0,
                        absorbed: c1,
                    }],
                    None,
                    &mut clk,
                ),
                Err(super::ReplayError::InvalidRecord { index: 0 })
            ));
        }

        // 2. Fixed column rejected.
        {
            let mut b = problem::builder::Builder::new();
            let c0 = b.add_integer(2, 2).expect("c0");
            let c1 = b.add_integer(0, 3).expect("c1");
            b.add_linear_domain(vec![(c0, 1), (c1, 1)], domain::Range::AtMost(5), origin(71))
                .expect("r");
            b.objective(vec![(c0, 1), (c1, 1)]).expect("obj");
            let prob = b.build().expect("prob");
            let mut clk = test_clock();
            assert!(matches!(
                super::verify_replay(
                    &prob,
                    &[record::Record::ColumnsMerged {
                        into: c0,
                        absorbed: c1,
                    }],
                    None,
                    &mut clk,
                ),
                Err(super::ReplayError::InvalidRecord { index: 0 })
            ));
        }

        // 3. Mismatched objective coefficient rejected.
        {
            let mut b = problem::builder::Builder::new();
            let c0 = b.add_integer(0, 3).expect("c0");
            let c1 = b.add_integer(0, 3).expect("c1");
            b.add_linear_domain(vec![(c0, 1), (c1, 1)], domain::Range::AtMost(5), origin(72))
                .expect("r");
            b.objective(vec![(c0, 1), (c1, 2)]).expect("obj");
            let prob = b.build().expect("prob");
            let mut clk = test_clock();
            assert!(matches!(
                super::verify_replay(
                    &prob,
                    &[record::Record::ColumnsMerged {
                        into: c0,
                        absorbed: c1,
                    }],
                    None,
                    &mut clk,
                ),
                Err(super::ReplayError::InvalidRecord { index: 0 })
            ));
        }

        // 4. Mismatched or empty open linear row profiles rejected.
        for with_mismatched_row in [false, true] {
            let mut b = problem::builder::Builder::new();
            let c0 = b.add_integer(0, 3).expect("c0");
            let c1 = b.add_integer(0, 3).expect("c1");
            if with_mismatched_row {
                b.add_linear_domain(vec![(c0, 1), (c1, 2)], domain::Range::AtMost(5), origin(73))
                    .expect("r");
            }
            b.objective(vec![(c0, 1), (c1, 1)]).expect("obj");
            let prob = b.build().expect("prob");
            let mut clk = test_clock();
            assert!(matches!(
                super::verify_replay(
                    &prob,
                    &[record::Record::ColumnsMerged {
                        into: c0,
                        absorbed: c1,
                    }],
                    None,
                    &mut clk,
                ),
                Err(super::ReplayError::InvalidRecord { index: 0 })
            ));
        }

        // 5. Incident Protected row or shadow_of_indicator row rejected without mutating workspace.
        for use_shadow in [false, true] {
            let mut b = problem::builder::Builder::new();
            let c0 = b.add_integer(0, 3).expect("c0");
            let c1 = b.add_integer(0, 3).expect("c1");
            b.add_linear_domain(vec![(c0, 1), (c1, 1)], domain::Range::AtMost(5), origin(74))
                .expect("r");
            b.objective(vec![(c0, 1), (c1, 1)]).expect("obj");
            let prob = b.build().expect("prob");
            let mut clk = test_clock();
            let mut ws = super::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
            if let Some(row) = ws.rows.get_mut(0) {
                if use_shadow {
                    row.shadow_of_indicator = Some(0);
                } else {
                    row.guard = super::working::Guard::Protected;
                }
            }
            assert!(matches!(
                super::replay_ops::replay_columns_merged(&mut ws, c0, c1, 0),
                Err(super::ReplayError::InvalidRecord { index: 0 })
            ));
            assert_eq!(ws.eliminated.get(c1.slot()).copied(), Some(false));
        }

        // 6. ProbingAggregated rejects out-of-range `at_zero` / `at_one`.
        {
            let mut b = problem::builder::Builder::new();
            let z = b.add_binary().expect("z");
            let x = b
                .add_column(
                    problem::column::Column::sided(
                        problem::column::Side::Free,
                        problem::column::Side::Free,
                        problem::column::Integrality::Integer,
                    )
                    .expect("x_col"),
                )
                .expect("x");
            b.add_linear_domain(vec![(x, 1), (z, -2)], domain::Range::Equal(1), origin(75))
                .expect("r");
            b.objective(vec![(x, 1), (z, 1)]).expect("obj");
            let prob = b.build().expect("prob");
            for (at_zero, at_one) in [(domain::BOUND_LIMIT + 1, 0), (0, -domain::BOUND_LIMIT - 1)] {
                let mut clk = test_clock();
                assert!(matches!(
                    super::verify_replay(
                        &prob,
                        &[record::Record::ProbingAggregated {
                            column: x,
                            binary: z,
                            at_zero,
                            at_one,
                        }],
                        None,
                        &mut clk,
                    ),
                    Err(super::ReplayError::InvalidRecord { index: 0 })
                ));
            }
        }
    }

    #[test]
    fn replay_rejects_out_of_box_probing_aggregated_and_unsound_slack_fold_and_invalid_implied_integer()
     {
        // 1. ProbingAggregated partial-overlap out-of-box endpoints on closed & half-open columns.
        {
            let mut b = problem::builder::Builder::new();
            let z = b.add_binary().expect("z");
            let x_closed = b.add_integer(2, 5).expect("x_closed");
            let x_upper_only = b
                .add_column(
                    problem::column::Column::sided(
                        problem::column::Side::Free,
                        problem::column::Side::Finite(5),
                        problem::column::Integrality::Integer,
                    )
                    .expect("x_upper_only_col"),
                )
                .expect("x_upper_only");
            let x_lower_only = b
                .add_column(
                    problem::column::Column::sided(
                        problem::column::Side::Finite(2),
                        problem::column::Side::Free,
                        problem::column::Integrality::Integer,
                    )
                    .expect("x_lower_only_col"),
                )
                .expect("x_lower_only");
            b.add_linear_domain(
                vec![(x_closed, 1), (x_upper_only, 1), (x_lower_only, 1), (z, 1)],
                domain::Range::AtLeast(0),
                origin(80),
            )
            .expect("r");
            b.objective(vec![
                (x_closed, 1),
                (x_upper_only, 1),
                (x_lower_only, 1),
                (z, 1),
            ])
            .expect("obj");
            let prob = b.build().expect("prob");

            for (col, at_zero, at_one) in [
                (x_closed, 0, 4),
                (x_closed, 3, 6),
                (x_upper_only, 0, 10),
                (x_lower_only, 0, 4),
            ] {
                let mut clk = test_clock();
                assert!(
                    matches!(
                        super::verify_replay(
                            &prob,
                            &[record::Record::ProbingAggregated {
                                column: col,
                                binary: z,
                                at_zero,
                                at_one,
                            }],
                            None,
                            &mut clk,
                        ),
                        Err(super::ReplayError::InvalidRecord { index: 0 })
                    ),
                    "expected InvalidRecord for col={col:?}, at_zero={at_zero}, at_one={at_one}"
                );
            }

            // Valid half-open ProbingAggregated inside upper bound succeeds.
            let mut clk_ok = test_clock();
            let rep = super::verify_replay(
                &prob,
                &[record::Record::ProbingAggregated {
                    column: x_upper_only,
                    binary: z,
                    at_zero: -10,
                    at_one: 4,
                }],
                None,
                &mut clk_ok,
            )
            .expect("valid half-open ProbingAggregated should replay");
            assert_eq!(rep.records_checked, 1);
        }

        // 2. SlackFolded rejects wrong objective cost, blocking incident row, and un-witnessed bounds.
        {
            let free_cont = |b: &mut problem::builder::Builder| {
                b.add_column(
                    problem::column::Column::sided(
                        problem::column::Side::Free,
                        problem::column::Side::Free,
                        problem::column::Integrality::Continuous,
                    )
                    .expect("free_col"),
                )
                .expect("free")
            };

            // 2a. Wrong objective cost sign (`x + y <= 5` -> Increase requires cost <= 0).
            for (range, obj_coeff) in [
                (domain::Range::AtMost(5), 1_i64),
                (domain::Range::AtLeast(1), -1_i64),
            ] {
                let mut b = problem::builder::Builder::new();
                let x = free_cont(&mut b);
                let y = b.add_continuous(0, 10).expect("y");
                let r_def = b
                    .add_linear_domain(vec![(x, 1), (y, 1)], range, origin(81))
                    .expect("r_def");
                b.objective(vec![(x, obj_coeff), (y, 1)]).expect("obj");
                let prob = b.build().expect("prob");
                let mut clk = test_clock();
                assert!(matches!(
                    super::verify_replay(
                        &prob,
                        &[record::Record::SlackFolded {
                            column: x,
                            row: r_def,
                        }],
                        None,
                        &mut clk,
                    ),
                    Err(super::ReplayError::InvalidRecord { index: 0 })
                ));
            }

            // 2b. Blocking live incident row (opposing inequality or equality).
            for block_range in [domain::Range::AtMost(4), domain::Range::Equal(4)] {
                let mut b = problem::builder::Builder::new();
                let x = free_cont(&mut b);
                let y = b.add_continuous(0, 10).expect("y");
                let z = b.add_continuous(0, 10).expect("z");
                let r_def = b
                    .add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtMost(5), origin(82))
                    .expect("r_def");
                b.add_linear_domain(vec![(x, 1), (z, 1)], block_range, origin(83))
                    .expect("r_block");
                b.objective(vec![(y, 1)]).expect("obj");
                let prob = b.build().expect("prob");
                let mut clk = test_clock();
                assert!(matches!(
                    super::verify_replay(
                        &prob,
                        &[record::Record::SlackFolded {
                            column: x,
                            row: r_def,
                        }],
                        None,
                        &mut clk,
                    ),
                    Err(super::ReplayError::InvalidRecord { index: 0 })
                ));
            }

            // 2c. Non-blocking incident row that is Protected or shadow_of_indicator rejects SlackFolded.
            for use_shadow in [false, true] {
                let mut b = problem::builder::Builder::new();
                let x = free_cont(&mut b);
                let y = b.add_continuous(0, 10).expect("y");
                let z = b.add_continuous(0, 10).expect("z");
                let r_def = b
                    .add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtMost(5), origin(84))
                    .expect("r_def");
                b.add_linear_domain(vec![(x, 1), (z, 1)], domain::Range::AtLeast(0), origin(85))
                    .expect("r_other");
                b.objective(vec![(y, 1)]).expect("obj");
                let prob = b.build().expect("prob");
                let mut clk = test_clock();
                let mut ws =
                    super::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
                if let Some(row) = ws.rows.get_mut(1) {
                    if use_shadow {
                        row.shadow_of_indicator = Some(0);
                    } else {
                        row.guard = super::working::Guard::Protected;
                    }
                }
                assert!(matches!(
                    super::replay_ops::replay_slack_fold(&mut ws, x, r_def, &mut clk, 0),
                    Err(super::ReplayError::InvalidRecord { index: 0 })
                ));
            }

            // 2d. Un-witnessed bounded column rejects SlackFolded (would drop active bounds).
            {
                let mut b = problem::builder::Builder::new();
                let x = b.add_continuous(0, 10).expect("x");
                let y = b.add_continuous(0, 10).expect("y");
                let r_def = b
                    .add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtMost(5), origin(86))
                    .expect("r_def");
                b.objective(vec![(y, 1)]).expect("obj");
                let prob = b.build().expect("prob");
                let mut clk = test_clock();
                assert!(matches!(
                    super::verify_replay(
                        &prob,
                        &[record::Record::SlackFolded {
                            column: x,
                            row: r_def,
                        }],
                        None,
                        &mut clk,
                    ),
                    Err(super::ReplayError::InvalidRecord { index: 0 })
                ));
            }
        }

        // 3. ImpliedInteger rejects out-of-range, eliminated, and un-witnessed columns.
        {
            let mut b = problem::builder::Builder::new();
            let c_elim = b.add_continuous(0, 5).expect("c_elim");
            let c_unwit = b.add_continuous(0, 5).expect("c_unwit");
            let z = b.add_integer(0, 5).expect("z");
            let r_eq = b
                .add_linear_domain(
                    vec![(c_elim, 1), (z, -1)],
                    domain::Range::Equal(0),
                    origin(87),
                )
                .expect("r_eq");
            b.add_linear_domain(
                vec![(c_unwit, 2), (z, 3)],
                domain::Range::Equal(4),
                origin(88),
            )
            .expect("r_indiv");
            b.objective(vec![(c_unwit, 1), (z, 1)]).expect("obj");
            let prob = b.build().expect("prob");

            // Out-of-range column slot.
            let mut clk1 = test_clock();
            assert!(matches!(
                super::verify_replay(
                    &prob,
                    &[record::Record::ImpliedInteger {
                        column: problem::column::Id::new(99),
                    }],
                    None,
                    &mut clk1,
                ),
                Err(super::ReplayError::InvalidRecord { index: 0 })
            ));

            // Un-witnessed continuous column (indivisible equality 2*c_unwit + 3*z == 4).
            let mut clk2 = test_clock();
            assert!(matches!(
                super::verify_replay(
                    &prob,
                    &[record::Record::ImpliedInteger { column: c_unwit }],
                    None,
                    &mut clk2,
                ),
                Err(super::ReplayError::InvalidRecord { index: 0 })
            ));

            // Eliminated column.
            let mut clk3 = test_clock();
            assert!(matches!(
                super::verify_replay(
                    &prob,
                    &[
                        record::Record::Substituted {
                            column: c_elim,
                            row: r_eq,
                        },
                        record::Record::ImpliedInteger { column: c_elim },
                    ],
                    None,
                    &mut clk3,
                ),
                Err(super::ReplayError::InvalidRecord { index: 1 })
            ));
        }
    }

    #[test]
    fn replay_rejects_eliminated_binary_representative_and_invalid_binary_equivalent() {
        let mut b = problem::builder::Builder::new();
        let z_elim = b.add_binary().expect("z_elim");
        let z_live = b.add_binary().expect("z_live");
        let z_other = b.add_binary().expect("z_other");
        let x_int = b.add_integer(0, 5).expect("x_int");
        let c_unit = b.add_continuous(0, 1).expect("c_unit");
        let r_sub = b
            .add_linear_domain(
                vec![(z_elim, 1), (z_live, -1)],
                domain::Range::Equal(0),
                origin(90),
            )
            .expect("r_sub");
        b.add_linear_domain(
            vec![(x_int, 1), (z_live, 1), (z_other, 1), (c_unit, 1)],
            domain::Range::AtLeast(0),
            origin(91),
        )
        .expect("r_live");
        b.objective(vec![(x_int, 1), (z_live, 1), (z_other, 1)])
            .expect("obj");
        let prob = b.build().expect("prob");

        // 1. ProbingAggregated rejects an already-eliminated binary representative.
        let mut clk_probe = test_clock();
        assert!(matches!(
            super::verify_replay(
                &prob,
                &[
                    record::Record::Substituted {
                        column: z_elim,
                        row: r_sub,
                    },
                    record::Record::ProbingAggregated {
                        column: x_int,
                        binary: z_elim,
                        at_zero: 1,
                        at_one: 3,
                    },
                ],
                None,
                &mut clk_probe,
            ),
            Err(super::ReplayError::InvalidRecord { index: 1 })
        ));

        // 2. BinaryEquivalent rejects non-binary target or source columns.
        for (target, source) in [
            (x_int, z_live),
            (z_live, x_int),
            (c_unit, z_live),
            (z_live, c_unit),
        ] {
            let mut clk = test_clock();
            assert!(
                matches!(
                    super::verify_replay(
                        &prob,
                        &[record::Record::BinaryEquivalent {
                            target,
                            source,
                            relation: record::Relation::Equal,
                        }],
                        None,
                        &mut clk,
                    ),
                    Err(super::ReplayError::InvalidRecord { index: 0 })
                ),
                "expected InvalidRecord for non-binary BinaryEquivalent ({target:?}, {source:?})"
            );
        }

        // 3. BinaryEquivalent rejects already-eliminated target or source columns.
        for (target, source) in [(z_elim, z_other), (z_other, z_elim)] {
            let mut clk = test_clock();
            assert!(
                matches!(
                    super::verify_replay(
                        &prob,
                        &[
                            record::Record::Substituted {
                                column: z_elim,
                                row: r_sub,
                            },
                            record::Record::BinaryEquivalent {
                                target,
                                source,
                                relation: record::Relation::Complement,
                            },
                        ],
                        None,
                        &mut clk,
                    ),
                    Err(super::ReplayError::InvalidRecord { index: 1 })
                ),
                "expected InvalidRecord for eliminated BinaryEquivalent ({target:?}, {source:?})"
            );
        }

        // 4. Valid BinaryEquivalent on live binary columns replays cleanly.
        let mut clk_ok = test_clock();
        let rep = super::verify_replay(
            &prob,
            &[record::Record::BinaryEquivalent {
                target: z_other,
                source: z_live,
                relation: record::Relation::Equal,
            }],
            None,
            &mut clk_ok,
        )
        .expect("valid BinaryEquivalent should replay");
        assert_eq!(rep.records_checked, 1);
    }

    #[test]
    fn coefficient_tightened_rejects_invalid_and_accepts_box_indicator_and_clique_proofs() {
        // 1. Continuous, non-unit-span integer, OnlyIf indicator, and unjustified [0, 1] shrinkage fail.
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        let z = b.add_binary().expect("z");
        let c = b.add_continuous(0, 1).expect("c");
        let n = b.add_integer(0, 2).expect("n");
        let r_cont = b
            .add_linear_domain(vec![(c, 4), (y, 1)], domain::Range::AtMost(4), origin(60))
            .expect("r_cont");
        let r_wide = b
            .add_linear_domain(vec![(n, 4), (y, 1)], domain::Range::AtMost(4), origin(61))
            .expect("r_wide");
        let r_unjust = b
            .add_linear_domain(
                vec![(x, 10), (y, 10)],
                domain::Range::AtMost(15),
                origin(62),
            )
            .expect("r_unjust");
        b.add_linear_domain(vec![(y, 1)], domain::Range::AtLeast(1), origin(63))
            .expect("r_y_ge_1");
        let r_only_if = b
            .add_indicator(
                z,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::OnlyIf,
                vec![(x, 4), (y, 1)],
                problem::scalar::LinearRange::le(4),
                origin(64),
            )
            .expect("r_only_if");
        b.objective(vec![(x, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        for bad_rec in [
            record::Record::CoefficientTightened {
                row: r_cont,
                column: c,
                coeff: 3,
            },
            record::Record::CoefficientTightened {
                row: r_wide,
                column: n,
                coeff: 3,
            },
            record::Record::CoefficientTightened {
                row: r_unjust,
                column: x,
                coeff: 1,
            },
            record::Record::CoefficientTightened {
                row: r_only_if,
                column: x,
                coeff: 1,
            },
        ] {
            let mut clk = test_clock();
            assert!(
                matches!(
                    super::verify_replay(&prob, std::slice::from_ref(&bad_rec), None, &mut clk),
                    Err(super::ReplayError::InvalidRecord { index: 0 })
                ),
                "expected InvalidRecord for {bad_rec:?}"
            );
        }

        // Unjustified shrinkage must not confirm a false Contradiction::Row on a feasible model.
        let mut clk_fake = test_clock();
        let fake_row_c = record::Contradiction::Row {
            row: r_unjust,
            least: 10,
            most: 11,
        };
        assert!(matches!(
            super::verify_replay(
                &prob,
                &[record::Record::CoefficientTightened {
                    row: r_unjust,
                    column: x,
                    coeff: 1,
                }],
                Some(&fake_row_c),
                &mut clk_fake,
            ),
            Err(super::ReplayError::InvalidRecord { index: 0 })
        ));

        // 2. Valid box-span tightening replays cleanly.
        let mut b_box = problem::builder::Builder::new();
        let xb = b_box.add_binary().expect("xb");
        let yb = b_box.add_binary().expect("yb");
        let r_box = b_box
            .add_linear_domain(vec![(xb, 4), (yb, 1)], domain::Range::AtMost(4), origin(70))
            .expect("r_box");
        b_box.objective(vec![(xb, 1)]).expect("obj_box");
        let prob_box = b_box.build().expect("prob_box");
        let mut clk_box = test_clock();
        let mut ws_box =
            super::working::Working::from_problem(&prob_box, None, &mut clk_box).expect("ws_box");
        assert!(super::reduce::tighten_coefficients(&mut ws_box, None, &mut clk_box).expect("box"));
        let mut rclk_box = test_clock();
        let rep_box = super::verify_replay(&prob_box, &ws_box.records, None, &mut rclk_box)
            .expect("box tightening must replay");
        assert_eq!(rep_box.records_checked, ws_box.records.len());
        assert!(
            ws_box
                .records
                .contains(&record::Record::CoefficientTightened {
                    row: r_box,
                    column: xb,
                    coeff: 1,
                })
        );

        // 3. Valid live Big-M indicator tightening replays cleanly.
        let mut b_bm = problem::builder::Builder::new();
        let z_bm = b_bm.add_binary().expect("z_bm");
        let p1 = b_bm.add_integer(0, 4).expect("p1");
        let p2 = b_bm.add_integer(0, 4).expect("p2");
        b_bm.add_indicator(
            z_bm,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(p1, 1), (p2, 1)],
            problem::scalar::LinearRange::le(5),
            origin(80),
        )
        .expect("ind_bm");
        let r_bm = b_bm
            .add_linear_domain(
                vec![(z_bm, 10), (p1, 1), (p2, 1)],
                domain::Range::AtMost(15),
                origin(81),
            )
            .expect("r_bm");
        b_bm.objective(vec![(z_bm, 1)]).expect("obj_bm");
        let prob_bm = b_bm.build().expect("prob_bm");
        let mut clk_bm = test_clock();
        let mut ws_bm =
            super::working::Working::from_problem(&prob_bm, None, &mut clk_bm).expect("ws_bm");
        assert!(super::indicator_shadow::tighten_indicator_big_m(
            &mut ws_bm,
            None,
            &mut clk_bm
        ));
        assert!(
            ws_bm
                .records
                .contains(&record::Record::CoefficientTightened {
                    row: r_bm,
                    column: z_bm,
                    coeff: 3,
                })
        );
        let mut rclk_bm = test_clock();
        let rep_bm = super::verify_replay(&prob_bm, &ws_bm.records, None, &mut rclk_bm)
            .expect("indicator Big-M tightening must replay");
        assert_eq!(rep_bm.records_checked, ws_bm.records.len());

        // 4. Valid clique-group slack tightening (where box-span alone cannot tighten) replays cleanly.
        let mut b_clq = problem::builder::Builder::new();
        let c1 = b_clq.add_binary().expect("c1");
        let c2 = b_clq.add_binary().expect("c2");
        let c3 = b_clq.add_binary().expect("c3");
        let c4 = b_clq.add_binary().expect("c4");
        b_clq
            .add_linear_domain(vec![(c1, 1), (c2, 1)], domain::Range::AtMost(1), origin(90))
            .expect("clq_row");
        let r_clq = b_clq
            .add_linear_domain(
                vec![(c1, 4), (c2, 4), (c3, 3), (c4, 3)],
                domain::Range::AtMost(8),
                origin(91),
            )
            .expect("r_clq");
        b_clq
            .objective(vec![(c1, 1), (c2, 1), (c3, 1), (c4, 1)])
            .expect("obj_clq");
        let prob_clq = b_clq.build().expect("prob_clq");
        let mut clk_clq = test_clock();
        let mut ws_clq =
            super::working::Working::from_problem(&prob_clq, None, &mut clk_clq).expect("ws_clq");
        let _ = super::super::clique::run(
            &mut ws_clq,
            milp_core::space::Acceptance::Every,
            None,
            &mut clk_clq,
        )
        .expect("clique run");
        assert!(
            ws_clq.records.iter().any(|r| matches!(
                r,
                record::Record::CoefficientTightened { row, .. } if *row == r_clq
            )),
            "expected clique-justified CoefficientTightened on r_clq, got {:?}",
            ws_clq.records
        );
        let mut rclk_clq = test_clock();
        let rep_clq = super::verify_replay(&prob_clq, &ws_clq.records, None, &mut rclk_clq)
            .expect("clique-group tightening must replay");
        assert_eq!(rep_clq.records_checked, ws_clq.records.len());
    }

    #[test]
    fn bound_tightened_infeasible_rejects_mismatched_contradiction_column() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0, 5).expect("x");
        let y = b.add_integer(0, 5).expect("y");
        b.objective(vec![(x, 1), (y, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let recs = [record::Record::BoundTightened {
            column: x,
            lower: Some(6),
            upper: None,
            fixing: record::Fixing::Activity,
        }];
        let mismatched = record::Contradiction::Column {
            column: y,
            row: None,
        };
        let mut clk_bad = test_clock();
        assert!(matches!(
            super::verify_replay(&prob, &recs, Some(&mismatched), &mut clk_bad),
            Err(super::ReplayError::InconsistentBound {
                index: 0,
                column: 0,
            })
        ));

        let matched = record::Contradiction::Column {
            column: x,
            row: None,
        };
        let mut clk_ok = test_clock();
        let rep = super::verify_replay(&prob, &recs, Some(&matched), &mut clk_ok)
            .expect("matching contradiction column must confirm");
        assert!(rep.contradiction_confirmed);
    }
}
