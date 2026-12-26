//! Canonical construction of [`super::AutomorphismVerifier`] from a problem.

use std::collections::BTreeMap;

use milp_core::{clock, problem};

use crate::{graph, util};

impl super::AutomorphismVerifier {
    /// Constructs an exact verifier directly from `problem` and `ctx`,
    /// metering construction work deterministically on `clock`.
    pub fn from_problem(
        problem: &problem::Problem,
        ctx: graph::DetectionContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<Self, graph::GraphError> {
        let num_cols = problem.columns().len();
        let col_bounds = build_col_bounds(problem, clock);
        let frozen_cols = build_frozen_cols(problem, ctx, num_cols, clock)?;
        let obj_maps = build_obj_maps(problem, num_cols, clock)?;
        let rows = collect_canonical_rows(problem, num_cols, clock)?;

        let linear = super::index::IndexedRows::build(
            num_cols,
            rows.linear,
            |row, push| {
                for &(col, _) in &row.terms {
                    push(col);
                }
            },
            clock,
        );
        let indicators = super::index::IndexedRows::build(
            num_cols,
            rows.indicators,
            |ind, push| {
                push(ind.literal);
                for &(col, _) in &ind.terms {
                    push(col);
                }
            },
            clock,
        );
        let cardinalities = super::index::IndexedRows::build(
            num_cols,
            rows.cardinalities,
            |card, push| {
                for &col in &card.columns {
                    push(col);
                }
            },
            clock,
        );

        let tie_coords = build_tie_coords(problem, ctx.tie_action, num_cols, clock)?;

        Ok(Self {
            num_cols,
            col_bounds,
            frozen_cols,
            obj_maps,
            linear,
            indicators,
            cardinalities,
            tie_coords,
        })
    }
}

struct CanonicalRows {
    linear: BTreeMap<super::CanonicalLinear, usize>,
    indicators: BTreeMap<super::CanonicalIndicator, usize>,
    cardinalities: BTreeMap<super::CanonicalCardinality, usize>,
}

fn build_col_bounds(
    problem: &problem::Problem,
    clock: &mut clock::DetClock,
) -> Vec<(Option<i64>, Option<i64>, bool)> {
    let num_cols = problem.columns().len();
    let mut col_bounds = Vec::with_capacity(num_cols);
    for (_, col) in problem.columns().iter() {
        let (lo, hi) = (col.lower().finite(), col.upper().finite());
        let is_int = matches!(col.integrality(), problem::column::Integrality::Integer);
        col_bounds.push((lo, hi, is_int));
    }
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(num_cols).unwrap_or(u64::MAX),
    );
    col_bounds
}

fn build_frozen_cols(
    problem: &problem::Problem,
    ctx: graph::DetectionContext<'_>,
    num_cols: usize,
    clock: &mut clock::DetClock,
) -> Result<Vec<bool>, graph::GraphError> {
    let mut frozen_cols = vec![false; num_cols];
    let mut freeze_work = 0_u64;
    for fam in problem.families().iter() {
        if !fam.is_equivariant() {
            for &col in fam.support().iter().chain(fam.owned().iter()) {
                freeze_work = freeze_work.saturating_add(1);
                if let Some(flag) = frozen_cols.get_mut(col.slot()) {
                    *flag = true;
                }
            }
        }
    }
    if let Some(hold) = ctx.hold_lowering
        && !hold.is_equivariant()
    {
        let level_ids: Vec<_> = problem.objectives().levels().map(|(id, _)| id).collect();
        let iter_ids = if level_ids.is_empty() {
            vec![problem::objective::LevelId::new(0)]
        } else {
            level_ids
        };
        for level_id in iter_ids {
            let (cols, cons) = hold.support(level_id);
            for col in cols {
                freeze_work = freeze_work.saturating_add(1);
                if let Some(flag) = frozen_cols.get_mut(col.slot()) {
                    *flag = true;
                }
            }
            for con in cons {
                freeze_work = freeze_work.saturating_add(1);
                if let Some(c) = problem.constraints().get(con) {
                    util::freeze_constraint_columns(c, &mut frozen_cols)?;
                }
            }
        }
    }
    if matches!(ctx.tie_action, graph::TieAction::Fixing) {
        for entry in problem.tie().entries() {
            freeze_work = freeze_work.saturating_add(1);
            if let Some(flag) = frozen_cols.get_mut(entry.column().slot()) {
                *flag = true;
            }
        }
    }
    if freeze_work > 0 {
        clock.record(clock::CounterFamily::Detection, freeze_work);
    }
    Ok(frozen_cols)
}

fn build_obj_maps(
    problem: &problem::Problem,
    num_cols: usize,
    clock: &mut clock::DetClock,
) -> Result<Vec<BTreeMap<u32, i64>>, graph::GraphError> {
    let mut obj_maps = Vec::with_capacity(problem.objectives().objectives().len());
    let mut obj_work = 0_u64;
    for obj in problem.objectives().objectives() {
        obj_work = obj_work.saturating_add(u64::try_from(obj.terms().len()).unwrap_or(u64::MAX));
        let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
        for &(col, coeff) in obj.terms() {
            let slot = u32::try_from(col.slot())
                .map_err(|_| graph::GraphError::VertexOverflow(num_cols))?;
            let e = acc.entry(slot).or_insert(0);
            *e = (*e)
                .checked_add(i128::from(coeff))
                .ok_or(graph::GraphError::CoefficientOverflow)?;
        }
        let mut exact = BTreeMap::new();
        for (c, v) in acc {
            if v == 0 {
                continue;
            }
            let coeff = i64::try_from(v).map_err(|_| graph::GraphError::CoefficientOverflow)?;
            exact.insert(c, coeff);
        }
        obj_maps.push(exact);
    }
    if obj_work > 0 {
        clock.record(clock::CounterFamily::Detection, obj_work);
    }
    Ok(obj_maps)
}

fn collect_canonical_rows(
    problem: &problem::Problem,
    num_cols: usize,
    clock: &mut clock::DetClock,
) -> Result<CanonicalRows, graph::GraphError> {
    let mut linear: BTreeMap<super::CanonicalLinear, usize> = BTreeMap::new();
    let mut indicators: BTreeMap<super::CanonicalIndicator, usize> = BTreeMap::new();
    let mut cardinalities: BTreeMap<super::CanonicalCardinality, usize> = BTreeMap::new();
    let mut con_work = 0_u64;

    for (_, con) in problem.constraints().iter() {
        match con.kind() {
            problem::constraint::ConstraintKind::Linear(row) => {
                con_work =
                    con_work.saturating_add(u64::try_from(row.terms().len()).unwrap_or(u64::MAX));
                let (lower, upper) = row.range().bounds();
                let terms = super::canonical_terms(row.terms(), num_cols)?;
                let cnt = linear
                    .entry(super::CanonicalLinear {
                        lower,
                        upper,
                        terms,
                    })
                    .or_insert(0);
                *cnt = cnt.saturating_add(1);
            }
            problem::constraint::ConstraintKind::Indicator(ind) => {
                con_work = con_work.saturating_add(
                    u64::try_from(ind.terms().len().saturating_add(1)).unwrap_or(u64::MAX),
                );
                let (lower, upper) = ind.range().bounds();
                let terms = super::canonical_terms(ind.terms(), num_cols)?;
                let lit = u32::try_from(ind.literal().slot())
                    .map_err(|_| graph::GraphError::VertexOverflow(num_cols))?;
                let key = super::CanonicalIndicator {
                    active_on: encode_active_on(ind.active_on()),
                    mode: encode_mode(ind.mode())?,
                    literal: lit,
                    lower,
                    upper,
                    terms,
                };
                let cnt = indicators.entry(key).or_insert(0);
                *cnt = cnt.saturating_add(1);
            }
            problem::constraint::ConstraintKind::Cardinality(card) => {
                con_work = con_work
                    .saturating_add(u64::try_from(card.columns().len()).unwrap_or(u64::MAX));
                let mut columns = Vec::with_capacity(card.columns().len());
                for c in card.columns() {
                    columns.push(
                        u32::try_from(c.slot())
                            .map_err(|_| graph::GraphError::VertexOverflow(num_cols))?,
                    );
                }
                columns.sort_unstable();
                let key = super::CanonicalCardinality {
                    sense: encode_card_sense(card.sense()),
                    rhs: card.rhs(),
                    columns,
                };
                let cnt = cardinalities.entry(key).or_insert(0);
                *cnt = cnt.saturating_add(1);
            }
            // Fail closed for future `#[non_exhaustive]` variants instead of skipping constraints.
            _ => return Err(graph::GraphError::UnsupportedConstraintKind),
        }
    }
    if con_work > 0 {
        clock.record(clock::CounterFamily::Detection, con_work);
    }

    Ok(CanonicalRows {
        linear,
        indicators,
        cardinalities,
    })
}

fn build_tie_coords(
    problem: &problem::Problem,
    tie_action: graph::TieAction,
    num_cols: usize,
    clock: &mut clock::DetClock,
) -> Result<Vec<BTreeMap<u32, i64>>, graph::GraphError> {
    if !matches!(tie_action, graph::TieAction::Permuting) {
        return Ok(Vec::new());
    }
    let entries = problem.tie().entries();
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(entries.len()).unwrap_or(u64::MAX),
    );
    let mut grouped: BTreeMap<u32, BTreeMap<u32, i128>> = BTreeMap::new();
    for entry in entries {
        let col = u32::try_from(entry.column().slot())
            .map_err(|_| graph::GraphError::VertexOverflow(num_cols))?;
        let coord_map = grouped.entry(entry.coordinate().get()).or_default();
        let val = coord_map.entry(col).or_insert(0);
        *val = (*val)
            .checked_add(i128::from(entry.scale()))
            .ok_or(graph::GraphError::CoefficientOverflow)?;
    }

    let mut coords = Vec::with_capacity(grouped.len());
    for coord_map in grouped.into_values() {
        let mut exact = BTreeMap::new();
        for (c, v) in coord_map {
            if v == 0 {
                continue;
            }
            let scale = i64::try_from(v).map_err(|_| graph::GraphError::CoefficientOverflow)?;
            exact.insert(c, scale);
        }
        coords.push(exact);
    }

    Ok(coords)
}

const fn encode_active_on(active: problem::constraint::ActiveOn) -> u8 {
    match active {
        problem::constraint::ActiveOn::Zero => 0,
        problem::constraint::ActiveOn::One => 1,
    }
}

const fn encode_mode(mode: problem::constraint::IndicatorMode) -> Result<u8, graph::GraphError> {
    match mode {
        problem::constraint::IndicatorMode::If => Ok(0),
        problem::constraint::IndicatorMode::OnlyIf => Ok(1),
        problem::constraint::IndicatorMode::Iff => Ok(2),
        // Fail closed for future `#[non_exhaustive]` variants instead of aliasing to a sentinel.
        _ => Err(graph::GraphError::UnsupportedIndicatorMode),
    }
}

const fn encode_card_sense(sense: problem::constraint::CardinalitySense) -> u8 {
    match sense {
        problem::constraint::CardinalitySense::AtMost => 0,
        problem::constraint::CardinalitySense::AtLeast => 1,
        problem::constraint::CardinalitySense::Equal => 2,
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem;

    #[test]
    fn indicator_modes_encode_to_distinct_ok_tags() {
        assert_eq!(
            super::encode_mode(problem::constraint::IndicatorMode::If),
            Ok(0)
        );
        assert_eq!(
            super::encode_mode(problem::constraint::IndicatorMode::OnlyIf),
            Ok(1)
        );
        assert_eq!(
            super::encode_mode(problem::constraint::IndicatorMode::Iff),
            Ok(2)
        );
    }
}
