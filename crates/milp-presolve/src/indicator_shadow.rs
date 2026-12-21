//! Big-M LP shadow synchronization, Big-M tightening, and complementary indicator pairing.
//!
//! # References
//!
//! - Pietro Belotti, Pierre Bonami, Matteo Fischetti, Andrea Lodi, Michele Monaci,
//!   Amaya Nogales-Gomez, and Domenico Salvagnin (2016). Handling indicator
//!   constraints in mixed integer programming. Mathematical Programming Computation 8:313-342.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

mod implications;

use std::collections::BTreeMap;

use milp_core::{clock, domain, problem};

use self::implications::{collect_linear_two_var_implications, collect_singleton_implications};
use super::{indicator, math, record, working};

pub(super) fn synchronize_big_m_shadows(
    ws: &mut working::Working,
    big_m_limit: u64,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    let mut progress = false;
    let max_m = i128::from(big_m_limit);

    for i_idx in 0..ws.form.indicators.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return progress;
        }
        let Some(ind) = ws.form.indicators.get(i_idx).cloned() else {
            continue;
        };
        if !ind.live || !ind.mode.includes_if() || !ws.is_binary(ind.literal) {
            continue;
        }
        // Single-sided Big-M shadow valid for LP relaxation when payload span is finite & bounded.
        let Some(span) = math::Span::over(&ind.terms, &ws.cols.boxes, &ws.cols.opens) else {
            continue;
        };
        clock.record(
            clock::CounterFamily::Setup,
            u64::try_from(ind.terms.len().saturating_add(1)).unwrap_or(u64::MAX),
        );

        if let Some(spec) = build_big_m_shadow(&ind, span, max_m) {
            if can_linearize_single_var_if(&ind) {
                linearize_single_var_if_with_spec(ws, i_idx, &ind, spec, working::RecordLog::Emit);
                progress = true;
                continue;
            }
            if let Some(existing_r) = ind.shadow_row {
                let needs_update = ws.form.rows.get(existing_r).is_some_and(|r| {
                    r.terms != spec.terms || r.lower != spec.lower || r.upper != spec.upper
                });
                if needs_update {
                    ws.revive_row(existing_r);
                    if let Some(r) = ws.form.rows.get_mut(existing_r) {
                        r.lower = spec.lower;
                        r.upper = spec.upper;
                    }
                    ws.replace_row_terms(existing_r, spec.terms);
                    ws.log.counts.special.shadows_materialized =
                        ws.log.counts.special.shadows_materialized.saturating_add(1);
                    progress = true;
                }
            } else {
                let row = working::WorkingRow {
                    terms: spec.terms,
                    lower: spec.lower,
                    upper: spec.upper,
                    live: true,
                    guard: working::Guard::Open,
                    origin: ind.origin,
                    orig_id: None,
                    shadow_of_indicator: Some(i_idx),
                };
                let r_idx = ws.push_linear_row(row);
                if let Some(ind_mut) = ws.form.indicators.get_mut(i_idx) {
                    ind_mut.shadow_row = Some(r_idx);
                }
                ws.log.counts.special.shadows_materialized =
                    ws.log.counts.special.shadows_materialized.saturating_add(1);
                if let Some(id) = ind.orig_id {
                    ws.log.records.push(record::Record::ShadowMaterialized {
                        indicator: id,
                        big_m: spec.big_m,
                    });
                }
                progress = true;
            }
        }
    }

    progress
}

fn linearize_single_var_if_with_spec(
    ws: &mut working::Working,
    i_idx: usize,
    ind: &working::WorkingIndicator,
    spec: BigMShadowSpec,
    log: working::RecordLog,
) {
    let row = working::WorkingRow {
        terms: spec.terms,
        lower: spec.lower,
        upper: spec.upper,
        live: true,
        guard: working::Guard::Open,
        origin: ind.origin,
        orig_id: ind.orig_id,
        shadow_of_indicator: None,
    };
    ws.push_linear_row(row);
    indicator::retire_indicator_and_shadow_with_log(ws, i_idx, ind.shadow_row, ind.orig_id, log);
    ws.dirty.binary_dirty = true;
}

pub(super) fn try_linearize_single_var_if(
    ws: &mut working::Working,
    i_idx: usize,
    max_m: i128,
    log: working::RecordLog,
) -> bool {
    let Some(ind) = ws.form.indicators.get(i_idx).cloned() else {
        return false;
    };
    if !ind.live || !ws.is_binary(ind.literal) || !can_linearize_single_var_if(&ind) {
        return false;
    }
    let Some(span) = math::Span::over(&ind.terms, &ws.cols.boxes, &ws.cols.opens) else {
        return false;
    };
    let Some(spec) = build_big_m_shadow(&ind, span, max_m) else {
        return false;
    };
    linearize_single_var_if_with_spec(ws, i_idx, &ind, spec, log);
    true
}

pub(super) fn can_linearize_single_var_if(ind: &working::WorkingIndicator) -> bool {
    if !matches!(ind.mode, problem::constraint::IndicatorMode::If) {
        return false;
    }
    if ind.lower.is_some() == ind.upper.is_some() {
        return false;
    }

    matches!(ind.terms.as_slice(), &[(col, coeff)] if col != ind.literal && coeff != 0)
}

pub(super) struct BigMShadowSpec {
    pub(super) terms: Vec<(u32, i64)>,
    pub(super) lower: Option<i128>,
    pub(super) upper: Option<i128>,
    pub(super) big_m: i64,
}

pub(super) fn build_big_m_shadow(
    ind: &working::WorkingIndicator,
    span: math::Span,
    max_m: i128,
) -> Option<BigMShadowSpec> {
    match (ind.lower, ind.upper) {
        (None, Some(u)) if span.open_most == 0 && span.most > u => {
            let needed = span.most.checked_sub(u)?;
            if needed <= 0 || needed > max_m {
                return None;
            }
            let m64 = i64::try_from(needed).ok()?;
            if !domain::Coefficient::admits(i128::from(m64)) {
                return None;
            }
            let (lit_delta, new_u) = match ind.active_on {
                problem::constraint::ActiveOn::One => (needed, u.checked_add(needed)?),
                problem::constraint::ActiveOn::Zero => (-needed, u),
            };
            if !math::side_fits(new_u) {
                return None;
            }
            let terms = combine_shadow_terms(&ind.terms, ind.literal, lit_delta)?;
            Some(BigMShadowSpec {
                terms,
                lower: None,
                upper: Some(new_u),
                big_m: m64,
            })
        }
        (Some(l), None) if span.open_least == 0 && span.least < l => {
            let needed = l.checked_sub(span.least)?;
            if needed <= 0 || needed > max_m {
                return None;
            }
            let m64 = i64::try_from(needed).ok()?;
            if !domain::Coefficient::admits(i128::from(m64)) {
                return None;
            }
            let (lit_delta, new_l) = match ind.active_on {
                problem::constraint::ActiveOn::One => (-needed, l.checked_sub(needed)?),
                problem::constraint::ActiveOn::Zero => (needed, l),
            };
            if !math::side_fits(new_l) {
                return None;
            }
            let terms = combine_shadow_terms(&ind.terms, ind.literal, lit_delta)?;
            Some(BigMShadowSpec {
                terms,
                lower: Some(new_l),
                upper: None,
                big_m: m64,
            })
        }
        _ => None,
    }
}

fn combine_shadow_terms(
    base_terms: &[(u32, i64)],
    literal: u32,
    lit_delta: i128,
) -> Option<Vec<(u32, i64)>> {
    let mut map: BTreeMap<u32, i128> = BTreeMap::new();
    for &(col, a) in base_terms {
        map.insert(col, i128::from(a));
    }
    let e = map.entry(literal).or_insert(0);
    *e = (*e).checked_add(lit_delta)?;

    let mut out = Vec::with_capacity(map.len());
    for (col, v) in map {
        if v == 0 {
            continue;
        }
        if !domain::Coefficient::admits(v) {
            return None;
        }
        out.push((col, i64::try_from(v).ok()?));
    }

    Some(out)
}

#[derive(Clone, Copy)]
struct IndicatorBigMTarget {
    side: domain::Side,
    bound: i128,
    m_tight: i128,
    coeff_abs: i64,
}

fn indicator_big_m_target(
    ind: &working::WorkingIndicator,
    span: math::Span,
) -> Option<IndicatorBigMTarget> {
    let (side, bound, m_tight) = match (ind.lower, ind.upper) {
        (None, Some(u)) if span.open_most == 0 && span.most > u => {
            (domain::Side::Upper, u, span.most.checked_sub(u)?)
        }
        (Some(l), None) if span.open_least == 0 && span.least < l => {
            (domain::Side::Lower, l, l.checked_sub(span.least)?)
        }
        _ => return None,
    };
    if m_tight <= 0 || !domain::Coefficient::admits(m_tight) {
        return None;
    }
    let coeff_abs = i64::try_from(m_tight).ok()?;
    Some(IndicatorBigMTarget {
        side,
        bound,
        m_tight,
        coeff_abs,
    })
}

fn match_row_indicator_big_m(
    ind: &working::WorkingIndicator,
    target: IndicatorBigMTarget,
    row: &working::WorkingRow,
) -> Option<(i64, i128)> {
    let opp_bound_present = match target.side {
        domain::Side::Upper => row.lower.is_some(),
        domain::Side::Lower => row.upper.is_some(),
    };
    if !row.live
        || row.guard != working::Guard::Open
        || row.shadow_of_indicator.is_some()
        || opp_bound_present
    {
        return None;
    }
    let r_bound = match target.side {
        domain::Side::Upper => row.upper?,
        domain::Side::Lower => row.lower?,
    };
    if !row_matches_payload_plus_lit(&row.terms, &ind.terms, ind.literal) {
        return None;
    }
    let a_lit = row
        .terms
        .binary_search_by_key(&ind.literal, |&(s, _)| s)
        .ok()
        .and_then(|p| row.terms.get(p).map(|&(_, a)| i128::from(a)))?;
    let next_pair = match (target.side, ind.active_on) {
        (domain::Side::Upper, problem::constraint::ActiveOn::One)
            if a_lit > target.m_tight && r_bound.checked_sub(a_lit) == Some(target.bound) =>
        {
            target
                .bound
                .checked_add(target.m_tight)
                .map(|nu| (target.coeff_abs, nu))
        }
        (domain::Side::Upper, problem::constraint::ActiveOn::Zero)
            if a_lit < -target.m_tight && r_bound == target.bound =>
        {
            target.coeff_abs.checked_neg().map(|nc| (nc, target.bound))
        }
        (domain::Side::Lower, problem::constraint::ActiveOn::One)
            if a_lit < -target.m_tight && r_bound.checked_sub(a_lit) == Some(target.bound) =>
        {
            target
                .coeff_abs
                .checked_neg()
                .zip(target.bound.checked_sub(target.m_tight))
        }
        (domain::Side::Lower, problem::constraint::ActiveOn::Zero)
            if a_lit > target.m_tight && r_bound == target.bound =>
        {
            Some((target.coeff_abs, target.bound))
        }
        _ => None,
    }?;
    math::side_fits(next_pair.1).then_some(next_pair)
}

/// Returns `true` if a live `If`/`Iff` indicator justifies tightening `col_slot` in `row`
/// to `new_coeff` via [`tighten_indicator_big_m`].
pub(super) fn matches_indicator_big_m_tighten(
    ws: &working::Working,
    row: &working::WorkingRow,
    col_slot: u32,
    new_coeff: i64,
) -> bool {
    if !ws.is_binary(col_slot) {
        return false;
    }
    ws.form.indicators.iter().any(|ind| {
        if !ind.live
            || ind.literal != col_slot
            || !ind.mode.includes_if()
            || ind.terms.is_empty()
            || ind.lower.is_some() == ind.upper.is_some()
        {
            return false;
        }
        let Some(span) = math::Span::over(&ind.terms, &ws.cols.boxes, &ws.cols.opens) else {
            return false;
        };
        let Some(target) = indicator_big_m_target(ind, span) else {
            return false;
        };
        match_row_indicator_big_m(ind, target, row)
            .is_some_and(|(next_c64, _)| next_c64 == new_coeff)
    })
}

/// Tightens multi-term linear Big-M formulations matching live native indicators when
/// active column bounds prove a strictly smaller Big-M suffices.
pub(super) fn tighten_indicator_big_m(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    let mut progress = false;
    for i_idx in 0..ws.form.indicators.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return progress;
        }
        let Some(ind_ref) = ws.form.indicators.get(i_idx) else {
            continue;
        };
        if !ind_ref.live
            || !ind_ref.mode.includes_if()
            || !ws.is_binary(ind_ref.literal)
            || ind_ref.terms.is_empty()
            || ind_ref.lower.is_some() == ind_ref.upper.is_some()
        {
            continue;
        }
        let inc_len = ws
            .inc
            .row_inc
            .get(ind_ref.literal as usize)
            .map_or(0, Vec::len);
        if inc_len == 0 {
            continue;
        }
        let Some(span) = math::Span::over(&ind_ref.terms, &ws.cols.boxes, &ws.cols.opens) else {
            continue;
        };
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(ind_ref.terms.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        let Some(target) = indicator_big_m_target(ind_ref, span) else {
            continue;
        };

        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return progress;
        }
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(inc_len.div_ceil(8).max(1)).unwrap_or(1),
        );
        let ind = ind_ref.clone();
        let inc_rows = ws
            .inc
            .row_inc
            .get(ind.literal as usize)
            .cloned()
            .unwrap_or_default();

        for r_idx in inc_rows {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return progress;
            }
            let Some(row_ref) = ws.form.rows.get(r_idx) else {
                continue;
            };
            let opp_bound_present = match target.side {
                domain::Side::Upper => row_ref.lower.is_some(),
                domain::Side::Lower => row_ref.upper.is_some(),
            };
            if !row_ref.live
                || row_ref.guard != working::Guard::Open
                || row_ref.shadow_of_indicator.is_some()
                || opp_bound_present
            {
                continue;
            }
            let has_target_bound = match target.side {
                domain::Side::Upper => row_ref.upper.is_some(),
                domain::Side::Lower => row_ref.lower.is_some(),
            };
            if !has_target_bound {
                continue;
            }
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row_ref.terms.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            let Some((next_c64, next_bound)) = match_row_indicator_big_m(&ind, target, row_ref)
            else {
                continue;
            };
            let mut new_terms = row_ref.terms.clone();
            let orig_id = row_ref.orig_id;
            if let Ok(pos) = new_terms.binary_search_by_key(&ind.literal, |&(s, _)| s)
                && let Some(entry) = new_terms.get_mut(pos)
            {
                entry.1 = next_c64;
            }
            if let Some(r_mut) = ws.form.rows.get_mut(r_idx) {
                match target.side {
                    domain::Side::Upper => r_mut.upper = Some(next_bound),
                    domain::Side::Lower => r_mut.lower = Some(next_bound),
                }
            }
            ws.replace_row_terms(r_idx, new_terms);
            ws.log.counts.coeffs_tightened = ws.log.counts.coeffs_tightened.saturating_add(1);
            if let Some(id) = orig_id {
                ws.log.records.push(record::Record::CoefficientTightened {
                    row: id,
                    column: problem::column::Id::new(ind.literal),
                    coeff: next_c64,
                });
            }
            progress = true;
        }
    }

    progress
}

fn row_matches_payload_plus_lit(
    row_terms: &[(u32, i64)],
    ind_terms: &[(u32, i64)],
    lit: u32,
) -> bool {
    let mut ri = 0_usize;
    let mut ii = 0_usize;
    let mut saw_lit = false;
    while ri < row_terms.len() || ii < ind_terms.len() {
        let r_cur = row_terms.get(ri).copied();
        let i_cur = ind_terms.get(ii).copied();
        if let Some((rs, _)) = r_cur
            && rs == lit
            && i_cur.is_none_or(|(is, _)| is != lit)
        {
            saw_lit = true;
            ri = ri.saturating_add(1);
            continue;
        }
        match (r_cur, i_cur) {
            (Some((rs, ra)), Some((is, ia))) if rs == is => {
                if rs == lit {
                    saw_lit = true;
                } else if ra != ia {
                    return false;
                }
                ri = ri.saturating_add(1);
                ii = ii.saturating_add(1);
            }
            _ => return false,
        }
    }
    saw_lit
}

#[derive(Default)]
struct LiteralBranchBucket {
    ones: Vec<usize>,
    zeros: Vec<usize>,
    linear_rows: Vec<usize>,
}

pub(super) fn pair_complementary_branches(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;
    let mut by_lit: BTreeMap<u32, LiteralBranchBucket> = BTreeMap::new();

    for (i_idx, ind) in ws.form.indicators.iter().enumerate() {
        if !ind.live || !ind.mode.includes_if() || !ws.is_binary(ind.literal) {
            continue;
        }
        let entry = by_lit.entry(ind.literal).or_default();
        match ind.active_on {
            problem::constraint::ActiveOn::One => entry.ones.push(i_idx),
            problem::constraint::ActiveOn::Zero => entry.zeros.push(i_idx),
        }
    }

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ws.form.rows.len().div_ceil(8).max(1)).unwrap_or(1),
    );
    for (r_idx, row) in ws.form.rows.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        if !row.live || row.shadow_of_indicator.is_some() || row.terms.len() != 2 {
            continue;
        }
        let (Some(&(c0, a0)), Some(&(c1, a1))) = (row.terms.first(), row.terms.get(1)) else {
            continue;
        };
        if a0 == 0 || a1 == 0 || c0 == c1 {
            continue;
        }
        if ws.is_binary(c0) {
            by_lit.entry(c0).or_default().linear_rows.push(r_idx);
        }
        if ws.is_binary(c1) {
            by_lit.entry(c1).or_default().linear_rows.push(r_idx);
        }
    }

    for (lit, bucket) in by_lit {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        if !ws.is_binary(lit) {
            continue;
        }
        let one_count = bucket.ones.len().saturating_add(bucket.linear_rows.len());
        let zero_count = bucket.zeros.len().saturating_add(bucket.linear_rows.len());
        if one_count == 0
            || zero_count == 0
            || (bucket.ones.is_empty() && bucket.zeros.is_empty() && bucket.linear_rows.len() < 2)
        {
            continue;
        }
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(one_count.saturating_add(zero_count)).unwrap_or(u64::MAX),
        );

        let mut one_bounds = collect_singleton_implications(ws, &bucket.ones);
        let mut zero_bounds = collect_singleton_implications(ws, &bucket.zeros);
        collect_linear_two_var_implications(ws, lit, &bucket.linear_rows, 1, &mut one_bounds);
        collect_linear_two_var_implications(ws, lit, &bucket.linear_rows, 0, &mut zero_bounds);

        let mut fixed_lit: Option<i64> = None;
        for &(lo1, hi1) in one_bounds.values() {
            if let (Some(a), Some(b)) = (lo1, hi1)
                && a > b
            {
                match ws.fix_column(lit, 0, record::Fixing::IndicatorOrCardinality, None) {
                    working::BoundUpdate::Infeasible => {
                        return Err(ws.log.contradiction.clone().unwrap_or(
                            record::Contradiction::Column {
                                column: problem::column::Id::new(lit),
                                row: None,
                            },
                        ));
                    }
                    working::BoundUpdate::Updated => {
                        progress = true;
                        fixed_lit = Some(0);
                    }
                    working::BoundUpdate::Unchanged => fixed_lit = Some(0),
                }
                break;
            }
        }
        for &(lo0, hi0) in zero_bounds.values() {
            if let (Some(a), Some(b)) = (lo0, hi0)
                && a > b
            {
                match ws.fix_column(lit, 1, record::Fixing::IndicatorOrCardinality, None) {
                    working::BoundUpdate::Infeasible => {
                        return Err(ws.log.contradiction.clone().unwrap_or(
                            record::Contradiction::Column {
                                column: problem::column::Id::new(lit),
                                row: None,
                            },
                        ));
                    }
                    working::BoundUpdate::Updated => {
                        progress = true;
                        fixed_lit = Some(1);
                    }
                    working::BoundUpdate::Unchanged => fixed_lit = Some(1),
                }
                break;
            }
        }
        if fixed_lit.is_some() {
            continue;
        }

        for (&col, &(lo1, hi1)) in &one_bounds {
            if let Some(&(lo0, hi0)) = zero_bounds.get(&col) {
                let common_lo = match (lo1, lo0) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    _ => None,
                };
                let common_hi = match (hi1, hi0) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    _ => None,
                };
                if let Some(lo) = common_lo {
                    match ws.tighten_bound(
                        col,
                        domain::Side::Lower,
                        lo,
                        record::Fixing::IndicatorOrCardinality,
                        None,
                    ) {
                        working::BoundUpdate::Infeasible => {
                            return Err(ws.log.contradiction.clone().unwrap_or(
                                record::Contradiction::Column {
                                    column: problem::column::Id::new(col),
                                    row: None,
                                },
                            ));
                        }
                        working::BoundUpdate::Updated => progress = true,
                        working::BoundUpdate::Unchanged => {}
                    }
                }
                if let Some(hi) = common_hi {
                    match ws.tighten_bound(
                        col,
                        domain::Side::Upper,
                        hi,
                        record::Fixing::IndicatorOrCardinality,
                        None,
                    ) {
                        working::BoundUpdate::Infeasible => {
                            return Err(ws.log.contradiction.clone().unwrap_or(
                                record::Contradiction::Column {
                                    column: problem::column::Id::new(col),
                                    row: None,
                                },
                            ));
                        }
                        working::BoundUpdate::Updated => progress = true,
                        working::BoundUpdate::Unchanged => {}
                    }
                }
            }
        }
    }

    Ok(progress)
}
