//! Exact verification of candidate MIP column automorphisms.
//!
//! Independently checks every candidate column permutation against all bounds,
//! integralities, objectives, linear constraints, native indicators (including
//! `active_on` and `mode`), native cardinalities (`sense`, `rhs`), freeze
//! masks, and optional tie coordinates in exact integer arithmetic.
//!
//! # References
//!
//! - Marc E. Pfetsch and Thomas Rehn (2019). A computational comparison of
//!   symmetry handling methods for mixed integer programs. Mathematical
//!   Programming Computation 11:37-93.

mod index;

use std::collections::BTreeMap;

use milp_core::{clock, problem};

use super::{graph, util};

/// Sparse or dense column permutation representation over `0..num_cols`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Permutation {
    /// Non-trivial support `[(col_j, image(col_j))]` sorted by column slot.
    pub support: Vec<(u32, u32)>,
}

impl Permutation {
    /// Constructs a canonical permutation from its dense mapping `col -> image(col)`.
    #[must_use]
    pub fn from_dense(mapping: &[u32]) -> Self {
        let mut support = Vec::new();
        for (idx, &img) in mapping.iter().enumerate() {
            if let Ok(c) = u32::try_from(idx)
                && c != img
            {
                support.push((c, img));
            }
        }

        Self { support }
    }

    /// Returns true if this permutation is the identity mapping.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.support.is_empty()
    }

    /// Evaluates the image of `col` in `O(log |support|)`.
    #[must_use]
    pub fn image_of(&self, col: u32) -> u32 {
        match self.support.binary_search_by_key(&col, |&(c, _)| c) {
            Ok(pos) => self.support.get(pos).map_or(col, |&(_, img)| img),
            Err(_) => col,
        }
    }

    /// Expands this sparse permutation into a dense array over `0..num_cols`.
    #[must_use]
    pub fn to_dense(&self, num_cols: usize) -> Vec<u32> {
        let mut dense: Vec<u32> = (0..num_cols)
            .filter_map(|i| u32::try_from(i).ok())
            .collect();
        for &(col, img) in &self.support {
            if let Some(slot) = dense.get_mut(col as usize) {
                *slot = img;
            }
        }

        dense
    }

    /// Composes `self` after `other` (`x -> self(other(x))`).
    #[must_use]
    pub fn compose(&self, other: &Self, num_cols: usize) -> Self {
        let mut mapping: Vec<u32> = (0..num_cols)
            .filter_map(|i| u32::try_from(i).ok())
            .collect();
        for &(col, img) in &other.support {
            if let Some(slot) = mapping.get_mut(col as usize) {
                *slot = self.image_of(img);
            }
        }
        for &(col, img) in &self.support {
            if other.image_of(col) == col
                && let Some(slot) = mapping.get_mut(col as usize)
            {
                *slot = img;
            }
        }

        Self::from_dense(&mapping)
    }

    /// Computes the inverse permutation `p^-1`.
    #[must_use]
    pub fn inverse(&self) -> Self {
        let mut inv: Vec<(u32, u32)> = self.support.iter().map(|&(col, img)| (img, col)).collect();
        inv.sort_unstable();

        Self { support: inv }
    }

    /// Decomposes this permutation into disjoint cycles `(len >= 2)`.
    #[must_use]
    pub fn disjoint_cycles(&self) -> Vec<Vec<u32>> {
        let mut visited = BTreeMap::new();
        let mut cycles = Vec::new();
        for &(start, _) in &self.support {
            if visited.contains_key(&start) {
                continue;
            }
            let mut cycle = Vec::new();
            let mut cur = start;
            while !visited.contains_key(&cur) {
                visited.insert(cur, ());
                cycle.push(cur);
                cur = self.image_of(cur);
            }
            if cycle.len() >= 2 {
                cycles.push(cycle);
            }
        }

        cycles
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CanonicalLinear {
    lower: Option<i64>,
    upper: Option<i64>,
    terms: Vec<(u32, i64)>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CanonicalIndicator {
    active_on: u8,
    mode: u8,
    literal: u32,
    lower: Option<i64>,
    upper: Option<i64>,
    terms: Vec<(u32, i64)>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CanonicalCardinality {
    sense: u8,
    rhs: u32,
    columns: Vec<u32>,
}

/// Pre-canonicalized problem structure enabling exact support-indexed verification
/// of candidate column permutations without approximation tolerances.
#[derive(Clone, Debug)]
pub struct AutomorphismVerifier {
    num_cols: usize,
    col_bounds: Vec<(Option<i64>, Option<i64>, bool)>,
    frozen_cols: Vec<bool>,
    obj_maps: Vec<BTreeMap<u32, i64>>,
    linear: index::IndexedRows<CanonicalLinear>,
    indicators: index::IndexedRows<CanonicalIndicator>,
    cardinalities: index::IndexedRows<CanonicalCardinality>,
    tie_coords: Vec<BTreeMap<u32, i64>>,
}

impl AutomorphismVerifier {
    /// Constructs an exact verifier directly from `problem` and `ctx`,
    /// metering construction work deterministically on `clock`.
    pub fn from_problem(
        problem: &problem::Problem,
        ctx: graph::DetectionContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<Self, graph::GraphError> {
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

        let mut obj_maps = Vec::with_capacity(problem.objectives().objectives().len());
        let mut obj_work = 0_u64;
        for obj in problem.objectives().objectives() {
            obj_work =
                obj_work.saturating_add(u64::try_from(obj.terms().len()).unwrap_or(u64::MAX));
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

        let mut linear_rows: BTreeMap<CanonicalLinear, usize> = BTreeMap::new();
        let mut indicator_rows: BTreeMap<CanonicalIndicator, usize> = BTreeMap::new();
        let mut cardinality_rows: BTreeMap<CanonicalCardinality, usize> = BTreeMap::new();
        let mut con_work = 0_u64;

        for (_, con) in problem.constraints().iter() {
            match con.kind() {
                problem::constraint::ConstraintKind::Linear(row) => {
                    con_work = con_work
                        .saturating_add(u64::try_from(row.terms().len()).unwrap_or(u64::MAX));
                    let (lower, upper) = row.range().bounds();
                    let terms = canonical_terms(row.terms(), num_cols)?;
                    let key = CanonicalLinear {
                        lower,
                        upper,
                        terms,
                    };
                    let cnt = linear_rows.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                }
                problem::constraint::ConstraintKind::Indicator(ind) => {
                    con_work = con_work.saturating_add(
                        u64::try_from(ind.terms().len().saturating_add(1)).unwrap_or(u64::MAX),
                    );
                    let (lower, upper) = ind.range().bounds();
                    let terms = canonical_terms(ind.terms(), num_cols)?;
                    let lit = u32::try_from(ind.literal().slot())
                        .map_err(|_| graph::GraphError::VertexOverflow(num_cols))?;
                    let key = CanonicalIndicator {
                        active_on: encode_active_on(ind.active_on()),
                        mode: encode_mode(ind.mode())?,
                        literal: lit,
                        lower,
                        upper,
                        terms,
                    };
                    let cnt = indicator_rows.entry(key).or_insert(0);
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
                    let key = CanonicalCardinality {
                        sense: encode_card_sense(card.sense()),
                        rhs: card.rhs(),
                        columns,
                    };
                    let cnt = cardinality_rows.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                }
                // Fail closed for future `#[non_exhaustive]` variants instead of skipping constraints.
                _ => return Err(graph::GraphError::UnsupportedConstraintKind),
            }
        }
        if con_work > 0 {
            clock.record(clock::CounterFamily::Detection, con_work);
        }

        let linear = index::IndexedRows::build(
            num_cols,
            linear_rows,
            |row, push| {
                for &(col, _) in &row.terms {
                    push(col);
                }
            },
            clock,
        );
        let indicators = index::IndexedRows::build(
            num_cols,
            indicator_rows,
            |ind, push| {
                push(ind.literal);
                for &(col, _) in &ind.terms {
                    push(col);
                }
            },
            clock,
        );
        let cardinalities = index::IndexedRows::build(
            num_cols,
            cardinality_rows,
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

    /// Returns `true` if `perm` is a valid exact column automorphism of the problem.
    #[must_use]
    pub fn verify(&self, perm: &Permutation, clock: &mut clock::DetClock) -> bool {
        if perm.is_identity() {
            return true;
        }
        let mut seen = BTreeMap::new();
        let mut prev_col: Option<u32> = None;
        for &(col, img) in &perm.support {
            if prev_col.is_some_and(|prev| prev >= col) {
                return false;
            }
            prev_col = Some(col);
            let idx = col as usize;
            let img_idx = img as usize;
            if idx >= self.num_cols || img_idx >= self.num_cols {
                return false;
            }
            if seen.insert(img, ()).is_some() {
                return false;
            }
            if self.frozen_cols.get(idx).copied().unwrap_or(false) && col != img {
                return false;
            }
            if self.col_bounds.get(idx) != self.col_bounds.get(img_idx) {
                return false;
            }
        }
        if seen.len() != perm.support.len() {
            return false;
        }
        for &(_, img) in &perm.support {
            if perm
                .support
                .binary_search_by_key(&img, |&(c, _)| c)
                .is_err()
            {
                return false;
            }
        }

        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(perm.support.len()).unwrap_or(u64::MAX),
        );

        for obj in &self.obj_maps {
            for &(col, img) in &perm.support {
                let c_a = obj.get(&col).copied().unwrap_or(0);
                let c_b = obj.get(&img).copied().unwrap_or(0);
                if c_a != c_b {
                    return false;
                }
            }
        }

        for coord in &self.tie_coords {
            for &(col, img) in &perm.support {
                let s_a = coord.get(&col).copied().unwrap_or(0);
                let s_b = coord.get(&img).copied().unwrap_or(0);
                if s_a != s_b {
                    return false;
                }
            }
        }

        if !self.verify_linear(perm, clock) {
            return false;
        }
        if !self.verify_indicators(perm, clock) {
            return false;
        }
        if !self.verify_cardinalities(perm, clock) {
            return false;
        }

        true
    }

    fn verify_linear(&self, perm: &Permutation, clock: &mut clock::DetClock) -> bool {
        let touched = index::collect_touched_rows(&self.linear.by_col, perm);
        let mut work = 0_u64;
        for rid in touched {
            let Some((row, count)) = self.linear.entries.get(rid) else {
                continue;
            };
            let mut mapped_terms = Vec::with_capacity(row.terms.len());
            for &(col, coeff) in &row.terms {
                mapped_terms.push((perm.image_of(col), coeff));
            }
            mapped_terms.sort_unstable();
            let mapped = CanonicalLinear {
                lower: row.lower,
                upper: row.upper,
                terms: mapped_terms,
            };
            work = work.saturating_add(u64::try_from(row.terms.len()).unwrap_or(u64::MAX));
            if self.linear.counts.get(&mapped).copied().unwrap_or(0) != *count {
                clock.record(clock::CounterFamily::Detection, work);
                return false;
            }
        }
        clock.record(clock::CounterFamily::Detection, work);

        true
    }

    fn verify_indicators(&self, perm: &Permutation, clock: &mut clock::DetClock) -> bool {
        let touched = index::collect_touched_rows(&self.indicators.by_col, perm);
        let mut work = 0_u64;
        for rid in touched {
            let Some((ind, count)) = self.indicators.entries.get(rid) else {
                continue;
            };
            let img_lit = perm.image_of(ind.literal);
            let mut mapped_terms = Vec::with_capacity(ind.terms.len());
            for &(col, coeff) in &ind.terms {
                mapped_terms.push((perm.image_of(col), coeff));
            }
            mapped_terms.sort_unstable();
            let mapped = CanonicalIndicator {
                active_on: ind.active_on,
                mode: ind.mode,
                literal: img_lit,
                lower: ind.lower,
                upper: ind.upper,
                terms: mapped_terms,
            };
            work = work.saturating_add(
                u64::try_from(ind.terms.len().saturating_add(1)).unwrap_or(u64::MAX),
            );
            if self.indicators.counts.get(&mapped).copied().unwrap_or(0) != *count {
                clock.record(clock::CounterFamily::Detection, work);
                return false;
            }
        }
        clock.record(clock::CounterFamily::Detection, work);

        true
    }

    fn verify_cardinalities(&self, perm: &Permutation, clock: &mut clock::DetClock) -> bool {
        let touched = index::collect_touched_rows(&self.cardinalities.by_col, perm);
        let mut work = 0_u64;
        for rid in touched {
            let Some((card, count)) = self.cardinalities.entries.get(rid) else {
                continue;
            };
            let mut mapped_cols = Vec::with_capacity(card.columns.len());
            for &col in &card.columns {
                mapped_cols.push(perm.image_of(col));
            }
            mapped_cols.sort_unstable();
            let mapped = CanonicalCardinality {
                sense: card.sense,
                rhs: card.rhs,
                columns: mapped_cols,
            };
            work = work.saturating_add(u64::try_from(card.columns.len()).unwrap_or(u64::MAX));
            if self.cardinalities.counts.get(&mapped).copied().unwrap_or(0) != *count {
                clock.record(clock::CounterFamily::Detection, work);
                return false;
            }
        }
        clock.record(clock::CounterFamily::Detection, work);

        true
    }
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

pub(super) fn canonical_terms(
    terms: &[(problem::column::Id, i64)],
    num_cols: usize,
) -> Result<Vec<(u32, i64)>, graph::GraphError> {
    let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
    for &(col, coeff) in terms {
        let slot =
            u32::try_from(col.slot()).map_err(|_| graph::GraphError::VertexOverflow(num_cols))?;
        let e = acc.entry(slot).or_insert(0);
        *e = (*e)
            .checked_add(i128::from(coeff))
            .ok_or(graph::GraphError::CoefficientOverflow)?;
    }
    let mut out = Vec::with_capacity(acc.len());
    for (c, v) in acc {
        if v == 0 {
            continue;
        }
        let exact = i64::try_from(v).map_err(|_| graph::GraphError::CoefficientOverflow)?;
        out.push((c, exact));
    }

    Ok(out)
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
    use milp_core::{clock, domain, problem};

    use crate::{graph, verify};

    #[test]
    fn free_upper_column_and_finite_limit_column_are_not_symmetric() {
        let mut b = problem::builder::Builder::new();
        let free_col = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Finite(0),
                    problem::column::Side::Free,
                    problem::column::Integrality::Continuous,
                )
                .expect("free col"),
            )
            .expect("free_col");
        let finite_col = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Finite(0),
                    problem::column::Side::Finite(domain::BOUND_LIMIT),
                    problem::column::Integrality::Continuous,
                )
                .expect("finite col"),
            )
            .expect("finite_col");
        b.add_linear_domain(
            vec![(free_col, 1), (finite_col, 1)],
            domain::Range::between(0, 10).expect("range"),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(free_col, 1), (finite_col, 1)],
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let ctx = graph::DetectionContext {
            hold_lowering: None,
            tie_action: graph::TieAction::Ignore,
        };
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let sym_graph = graph::SymGraph::from_problem(&prob, ctx, &mut clk).expect("graph");
        let colors = sym_graph.init_colors();
        assert_ne!(
            colors.get(free_col.slot()),
            colors.get(finite_col.slot()),
            "unbounded upper side and finite BOUND_LIMIT upper side must get distinct colors"
        );

        let verifier =
            verify::AutomorphismVerifier::from_problem(&prob, ctx, &mut clk).expect("verifier");
        let swap = verify::Permutation::from_dense(&[
            u32::try_from(finite_col.slot()).expect("slot"),
            u32::try_from(free_col.slot()).expect("slot"),
        ]);
        assert!(
            !verifier.verify(&swap, &mut clk),
            "swapping [0, +inf) with [0, BOUND_LIMIT] must be rejected"
        );
    }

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
