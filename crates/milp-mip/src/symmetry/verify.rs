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

use std::collections::BTreeMap;

use milp_core::{clock, problem};

use super::graph;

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

/// Pre-canonicalized problem structure enabling exact `O(nnz log m)` verification
/// of candidate column permutations without approximation tolerances.
#[derive(Clone, Debug)]
pub struct AutomorphismVerifier {
    num_cols: usize,
    col_bounds: Vec<(i64, i64, bool)>,
    frozen_cols: Vec<bool>,
    obj_maps: Vec<BTreeMap<u32, i64>>,
    linear_rows: BTreeMap<CanonicalLinear, usize>,
    indicator_rows: BTreeMap<CanonicalIndicator, usize>,
    cardinality_rows: BTreeMap<CanonicalCardinality, usize>,
    tie_coords: Vec<BTreeMap<u32, i64>>,
}

impl AutomorphismVerifier {
    /// Constructs an exact verifier directly from `problem` and `ctx`.
    #[must_use]
    pub fn from_problem(problem: &problem::Problem, ctx: graph::DetectionContext<'_>) -> Self {
        let num_cols = problem.columns().len();
        let bounds_vec = problem.steering_bounds();
        let mut col_bounds = Vec::with_capacity(num_cols);
        for (cid, col) in problem.columns().iter() {
            let (lo, hi) = match bounds_vec.get(cid.slot()) {
                Some(Ok(b)) => (b.lower(), b.upper()),
                _ => (col.bounds().lower(), col.bounds().upper()),
            };
            let is_int = matches!(col.integrality(), problem::column::Integrality::Integer);
            col_bounds.push((lo, hi, is_int));
        }

        let mut frozen_cols = vec![false; num_cols];
        for fam in problem.families().iter() {
            if !fam.is_equivariant() {
                for &col in fam.support().iter().chain(fam.owned().iter()) {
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
                    if let Some(flag) = frozen_cols.get_mut(col.slot()) {
                        *flag = true;
                    }
                }
                for con in cons {
                    if let Some(c) = problem.constraints().get(con) {
                        mark_con_cols_frozen(c, &mut frozen_cols);
                    }
                }
            }
        }
        if matches!(ctx.tie_action, graph::TieAction::Fixing) {
            for entry in problem.tie().entries() {
                if let Some(flag) = frozen_cols.get_mut(entry.column().slot()) {
                    *flag = true;
                }
            }
        }

        let mut obj_maps = Vec::with_capacity(problem.objectives().objectives().len());
        for obj in problem.objectives().objectives() {
            let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
            for &(col, coeff) in obj.terms() {
                if let Ok(slot) = u32::try_from(col.slot()) {
                    let e = acc.entry(slot).or_insert(0);
                    *e = e.saturating_add(i128::from(coeff));
                }
            }
            let exact: BTreeMap<u32, i64> = acc
                .into_iter()
                .filter_map(|(c, v)| {
                    if v == 0 {
                        None
                    } else {
                        i64::try_from(v).ok().map(|exact| (c, exact))
                    }
                })
                .collect();
            obj_maps.push(exact);
        }

        let mut linear_rows: BTreeMap<CanonicalLinear, usize> = BTreeMap::new();
        let mut indicator_rows: BTreeMap<CanonicalIndicator, usize> = BTreeMap::new();
        let mut cardinality_rows: BTreeMap<CanonicalCardinality, usize> = BTreeMap::new();

        for (_, con) in problem.constraints().iter() {
            match con.kind() {
                problem::constraint::ConstraintKind::Linear(row) => {
                    let (lower, upper) = row.range().bounds();
                    let terms = canonical_terms(row.terms());
                    let key = CanonicalLinear {
                        lower,
                        upper,
                        terms,
                    };
                    let cnt = linear_rows.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                }
                problem::constraint::ConstraintKind::Indicator(ind) => {
                    let (lower, upper) = ind.range().bounds();
                    let terms = canonical_terms(ind.terms());
                    let lit = u32::try_from(ind.literal().slot()).unwrap_or(u32::MAX);
                    let key = CanonicalIndicator {
                        active_on: encode_active_on(ind.active_on()),
                        mode: encode_mode(ind.mode()),
                        literal: lit,
                        lower,
                        upper,
                        terms,
                    };
                    let cnt = indicator_rows.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                }
                problem::constraint::ConstraintKind::Cardinality(card) => {
                    let mut columns: Vec<u32> = card
                        .columns()
                        .iter()
                        .filter_map(|c| u32::try_from(c.slot()).ok())
                        .collect();
                    columns.sort_unstable();
                    let key = CanonicalCardinality {
                        sense: encode_card_sense(card.sense()),
                        rhs: card.rhs(),
                        columns,
                    };
                    let cnt = cardinality_rows.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                }
                _ => {}
            }
        }

        let tie_coords = build_tie_coords(problem, ctx.tie_action);

        Self {
            num_cols,
            col_bounds,
            frozen_cols,
            obj_maps,
            linear_rows,
            indicator_rows,
            cardinality_rows,
            tie_coords,
        }
    }

    /// Returns `true` if `perm` is a valid exact column automorphism of the problem.
    #[must_use]
    pub fn verify(&self, perm: &Permutation, clock: &mut clock::DetClock) -> bool {
        if perm.is_identity() {
            return true;
        }
        let mut seen = BTreeMap::new();
        for &(col, img) in &perm.support {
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
        let mut work = 0_u64;
        for (row, &count) in &self.linear_rows {
            let mut touches_support = false;
            let mut mapped_terms = Vec::with_capacity(row.terms.len());
            for &(col, coeff) in &row.terms {
                let img = perm.image_of(col);
                if img != col {
                    touches_support = true;
                }
                mapped_terms.push((img, coeff));
            }
            if !touches_support {
                continue;
            }
            mapped_terms.sort_unstable();
            let mapped = CanonicalLinear {
                lower: row.lower,
                upper: row.upper,
                terms: mapped_terms,
            };
            work = work.saturating_add(u64::try_from(row.terms.len()).unwrap_or(u64::MAX));
            if self.linear_rows.get(&mapped).copied().unwrap_or(0) != count {
                clock.record(clock::CounterFamily::Detection, work);
                return false;
            }
        }
        clock.record(clock::CounterFamily::Detection, work);

        true
    }

    fn verify_indicators(&self, perm: &Permutation, clock: &mut clock::DetClock) -> bool {
        let mut work = 0_u64;
        for (ind, &count) in &self.indicator_rows {
            let img_lit = perm.image_of(ind.literal);
            let mut touches_support = img_lit != ind.literal;
            let mut mapped_terms = Vec::with_capacity(ind.terms.len());
            for &(col, coeff) in &ind.terms {
                let img = perm.image_of(col);
                if img != col {
                    touches_support = true;
                }
                mapped_terms.push((img, coeff));
            }
            if !touches_support {
                continue;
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
            if self.indicator_rows.get(&mapped).copied().unwrap_or(0) != count {
                clock.record(clock::CounterFamily::Detection, work);
                return false;
            }
        }
        clock.record(clock::CounterFamily::Detection, work);

        true
    }

    fn verify_cardinalities(&self, perm: &Permutation, clock: &mut clock::DetClock) -> bool {
        let mut work = 0_u64;
        for (card, &count) in &self.cardinality_rows {
            let mut touches_support = false;
            let mut mapped_cols = Vec::with_capacity(card.columns.len());
            for &col in &card.columns {
                let img = perm.image_of(col);
                if img != col {
                    touches_support = true;
                }
                mapped_cols.push(img);
            }
            if !touches_support {
                continue;
            }
            mapped_cols.sort_unstable();
            let mapped = CanonicalCardinality {
                sense: card.sense,
                rhs: card.rhs,
                columns: mapped_cols,
            };
            work = work.saturating_add(u64::try_from(card.columns.len()).unwrap_or(u64::MAX));
            if self.cardinality_rows.get(&mapped).copied().unwrap_or(0) != count {
                clock.record(clock::CounterFamily::Detection, work);
                return false;
            }
        }
        clock.record(clock::CounterFamily::Detection, work);

        true
    }
}

fn mark_con_cols_frozen(con: &problem::constraint::Constraint, frozen_cols: &mut [bool]) {
    match con.kind() {
        problem::constraint::ConstraintKind::Linear(row) => {
            for &(c, _) in row.terms() {
                if let Some(flag) = frozen_cols.get_mut(c.slot()) {
                    *flag = true;
                }
            }
        }
        problem::constraint::ConstraintKind::Indicator(ind) => {
            if let Some(flag) = frozen_cols.get_mut(ind.literal().slot()) {
                *flag = true;
            }
            for &(c, _) in ind.terms() {
                if let Some(flag) = frozen_cols.get_mut(c.slot()) {
                    *flag = true;
                }
            }
        }
        problem::constraint::ConstraintKind::Cardinality(card) => {
            for &c in card.columns() {
                if let Some(flag) = frozen_cols.get_mut(c.slot()) {
                    *flag = true;
                }
            }
        }
        _ => {}
    }
}

fn build_tie_coords(
    problem: &problem::Problem,
    tie_action: graph::TieAction,
) -> Vec<BTreeMap<u32, i64>> {
    if !matches!(tie_action, graph::TieAction::Permuting) {
        return Vec::new();
    }
    let mut grouped: BTreeMap<u32, BTreeMap<u32, i128>> = BTreeMap::new();
    for entry in problem.tie().entries() {
        let Some(col) = u32::try_from(entry.column().slot()).ok() else {
            continue;
        };
        let coord_map = grouped.entry(entry.coordinate().get()).or_default();
        let val = coord_map.entry(col).or_insert(0);
        *val = val.saturating_add(i128::from(entry.scale()));
    }

    grouped
        .into_values()
        .map(|coord_map| {
            coord_map
                .into_iter()
                .filter_map(|(c, v)| {
                    if v == 0 {
                        None
                    } else {
                        i64::try_from(v).ok().map(|exact| (c, exact))
                    }
                })
                .collect()
        })
        .collect()
}

fn canonical_terms(terms: &[(problem::column::Id, i64)]) -> Vec<(u32, i64)> {
    let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
    for &(col, coeff) in terms {
        if let Ok(slot) = u32::try_from(col.slot()) {
            let e = acc.entry(slot).or_insert(0);
            *e = e.saturating_add(i128::from(coeff));
        }
    }
    acc.into_iter()
        .filter_map(|(c, v)| {
            if v == 0 {
                None
            } else {
                i64::try_from(v).ok().map(|exact| (c, exact))
            }
        })
        .collect()
}

const fn encode_active_on(active: problem::constraint::ActiveOn) -> u8 {
    match active {
        problem::constraint::ActiveOn::Zero => 0,
        problem::constraint::ActiveOn::One => 1,
    }
}

const fn encode_mode(mode: problem::constraint::IndicatorMode) -> u8 {
    match mode {
        problem::constraint::IndicatorMode::If => 0,
        problem::constraint::IndicatorMode::OnlyIf => 1,
        problem::constraint::IndicatorMode::Iff => 2,
        _ => u8::MAX,
    }
}

const fn encode_card_sense(sense: problem::constraint::CardinalitySense) -> u8 {
    match sense {
        problem::constraint::CardinalitySense::AtMost => 0,
        problem::constraint::CardinalitySense::AtLeast => 1,
        problem::constraint::CardinalitySense::Equal => 2,
    }
}
