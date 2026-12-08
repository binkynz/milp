//! Exact integer verification of candidate column automorphisms against full MILP structure.
//!
//! Checks integrality, problem side/domain bounds, caller verification boxes, equivariance freeze
//! sets, every lexicographic objective level, all linear constraint rows, indicator constraints,
//! and tie-breaking coordinate order (`Fixing` or bijective equal-scale `Permuting`; any
//! tie-breaking permutation is refused).

use std::collections::BTreeMap;

use milp_core::clock;
use milp_core::model::{column, problem, row};

use crate::symmetry::graph;

/// How verified symmetries act on [`problem::MipProblem::tie`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TieAction {
    /// Problem has no active tie-breaking entries.
    None,
    /// Every symmetry fixes every tie coordinate identically (`T(gamma * x) == T(x)`).
    Fixing,
    /// Symmetries permute singleton/single-moved-column tie coordinates bijectively with equal
    /// non-zero scales; static canonical `Omega`-lex order preserves tie-optimality while dynamic
    /// orbital fixing is restricted to `None` / `Fixing` components.
    Permuting,
}

/// Verified exact column automorphism stored sparsely by `(moved_col, image_col)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Generator {
    mapping: Vec<(column::Id, column::Id)>,
    tie_action: TieAction,
}

impl Generator {
    pub(crate) fn mapping(&self) -> &[(column::Id, column::Id)] {
        &self.mapping
    }

    pub(crate) fn tie_action(&self) -> TieAction {
        self.tie_action
    }

    pub(crate) fn image(&self, col: column::Id) -> column::Id {
        match self.mapping.binary_search_by_key(&col, |&(from, _)| from) {
            Ok(idx) => self.mapping.get(idx).map_or(col, |&(_, to)| to),
            Err(_) => col,
        }
    }

    pub(crate) fn is_involution(&self) -> bool {
        self.mapping
            .iter()
            .all(|&(from, to)| self.image(to) == from)
    }

    pub(crate) fn fixes_all(&self, vertices: &[u32]) -> bool {
        vertices.iter().all(|&v| {
            let col = column::Id::new(v);
            self.image(col) == col
        })
    }

    #[cfg(test)]
    pub(crate) fn from_mapping(
        mut mapping: Vec<(column::Id, column::Id)>,
        tie_action: TieAction,
    ) -> Self {
        mapping.retain(|&(from, to)| from != to);
        mapping.sort_unstable_by_key(|&(from, _)| from);
        Self {
            mapping,
            tie_action,
        }
    }
}

/// Bounds and terms for a single model row cached inside [`VerificationContext`].
pub(crate) struct ModelRowView<'a> {
    pub(crate) lower: Option<i64>,
    pub(crate) upper: Option<i64>,
    pub(crate) terms: &'a [(column::Id, i64)],
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CanonicalRowKey {
    origin_level: Option<u32>,
    lower: Option<i64>,
    upper: Option<i64>,
    terms: Vec<(column::Id, i64)>,
}

/// Precomputed exact verification context reused across candidate leaves in [`super::search`].
#[derive(Clone, Debug)]
pub(crate) struct VerificationContext {
    num_cols: usize,
    boxes: Vec<graph::ColumnBox>,
    frozen_cols: Vec<bool>,
    col_objectives: Vec<Vec<(u32, i64)>>,
    row_counts: BTreeMap<CanonicalRowKey, usize>,
    row_keys: Vec<CanonicalRowKey>,
    col_to_rows: Vec<Vec<row::Id>>,
    indicators: Vec<(column::Id, column::Id, usize)>,
    indicator_sorted: Vec<(column::Id, column::Id, CanonicalRowKey)>,
    tie_coords: BTreeMap<u32, Vec<(column::Id, i64)>>,
    col_tie: Vec<Vec<(u32, i64)>>,
}

impl VerificationContext {
    pub(crate) fn new(
        problem: &problem::MipProblem,
        boxes: &[graph::ColumnBox],
        frozen_cols: &[bool],
    ) -> Self {
        let num_cols = problem.columns().len();
        let dense_boxes: Vec<graph::ColumnBox> = problem
            .columns()
            .iter()
            .map(|(col_id, col)| {
                let fb = col.domain_bounds();
                boxes
                    .get(col_id.slot())
                    .copied()
                    .unwrap_or_else(|| graph::ColumnBox::new(fb.lower(), fb.upper()))
            })
            .collect();

        let mut col_objectives = vec![Vec::new(); num_cols];
        for (level_id, level) in problem.objectives().levels() {
            if let Some(objective) = problem.objectives().objective(level.objective()) {
                let lid = level_id.get();
                for &(col_id, coeff) in objective.terms() {
                    if coeff != 0
                        && let Some(entries) = col_objectives.get_mut(col_id.slot())
                    {
                        entries.push((lid, coeff));
                    }
                }
            }
        }

        let mut row_counts: BTreeMap<CanonicalRowKey, usize> = BTreeMap::new();
        let mut row_keys = Vec::with_capacity(problem.rows().len());
        let mut col_to_rows = vec![Vec::new(); num_cols];
        for (row_id, row) in problem.rows().iter() {
            let origin_level = match row.origin() {
                row::Origin::Model(_) => None,
                row::Origin::Level(lvl) => Some(lvl.get()),
            };
            let (lower, upper) = row.bounds();
            let mut terms: Vec<(column::Id, i64)> = row
                .terms()
                .iter()
                .copied()
                .filter(|&(_, coeff)| coeff != 0)
                .collect();
            terms.sort_unstable_by_key(|&(c, _)| c);
            for &(col_id, _) in &terms {
                if let Some(list) = col_to_rows.get_mut(col_id.slot()) {
                    list.push(row_id);
                }
            }
            let key = CanonicalRowKey {
                origin_level,
                lower,
                upper,
                terms,
            };
            *row_counts.entry(key.clone()).or_insert(0) += 1;
            row_keys.push(key);
        }

        let mut indicators = Vec::new();
        let mut indicator_sorted = Vec::new();
        for ind in problem.indicators().records() {
            let r_slot = ind.row().slot();
            if let Some(r_key) = row_keys.get(r_slot) {
                indicators.push((ind.literal(), ind.forced(), r_slot));
                indicator_sorted.push((ind.literal(), ind.forced(), r_key.clone()));
            }
        }
        indicator_sorted.sort_unstable();

        let mut tie_coords: BTreeMap<u32, Vec<(column::Id, i64)>> = BTreeMap::new();
        for entry in problem.tie().entries() {
            if entry.scale() == 0 {
                continue;
            }
            tie_coords
                .entry(entry.coordinate().get())
                .or_default()
                .push((entry.column(), entry.scale()));
        }
        let mut col_tie = vec![Vec::new(); num_cols];
        for (&coord, terms) in &mut tie_coords {
            terms.sort_unstable_by_key(|&(c, _)| c);
            // Sum duplicate column entries on the same tie coordinate if any were supplied.
            let mut merged: Vec<(column::Id, i64)> = Vec::with_capacity(terms.len());
            for &(col_id, scale) in terms.iter() {
                if let Some((last_col, last_scale)) = merged.last_mut()
                    && *last_col == col_id
                {
                    *last_scale = last_scale.saturating_add(scale);
                } else {
                    merged.push((col_id, scale));
                }
            }
            merged.retain(|&(_, s)| s != 0);
            *terms = merged;
            for &(col_id, scale) in terms.iter() {
                if let Some(list) = col_tie.get_mut(col_id.slot()) {
                    list.push((coord, scale));
                }
            }
        }
        tie_coords.retain(|_, terms| !terms.is_empty());

        Self {
            num_cols,
            boxes: dense_boxes,
            frozen_cols: frozen_cols.to_vec(),
            col_objectives,
            row_counts,
            row_keys,
            col_to_rows,
            indicators,
            indicator_sorted,
            tie_coords,
            col_tie,
        }
    }

    pub(crate) fn verify(
        &self,
        problem: &problem::MipProblem,
        dense_image: &[u32],
        work_clock: &mut clock::WorkClock,
    ) -> Option<Generator> {
        if dense_image.len() != self.num_cols {
            return None;
        }
        let mut seen = vec![false; self.num_cols];
        let mut mapping: Vec<(column::Id, column::Id)> = Vec::new();
        for (src_slot, &dst_v) in dense_image.iter().enumerate() {
            let dst_slot = usize::try_from(dst_v).ok()?;
            let flag = seen.get_mut(dst_slot)?;
            if *flag {
                return None;
            }
            *flag = true;
            if src_slot != dst_slot {
                let from = column::Id::new(u32::try_from(src_slot).ok()?);
                let to = column::Id::new(dst_v);
                mapping.push((from, to));
            }
        }
        if mapping.is_empty() {
            return None;
        }

        let work = u64::try_from(mapping.len()).unwrap_or(1).max(1);
        work_clock.record(clock::CounterFamily::Detection, work);

        for &(from, to) in &mapping {
            let s = from.slot();
            let d = to.slot();
            if self.frozen_cols.get(s).copied().unwrap_or(false)
                || self.frozen_cols.get(d).copied().unwrap_or(false)
            {
                return None;
            }
            let c_from = problem.columns().get(from)?;
            let c_to = problem.columns().get(to)?;
            if c_from.integrality() != c_to.integrality()
                || c_from.lower() != c_to.lower()
                || c_from.upper() != c_to.upper()
            {
                return None;
            }
            if self.boxes.get(s) != self.boxes.get(d) {
                return None;
            }
            if self.col_objectives.get(s) != self.col_objectives.get(d) {
                return None;
            }
        }

        let image_of = |col: column::Id| -> column::Id {
            dense_image
                .get(col.slot())
                .copied()
                .map_or(col, column::Id::new)
        };

        if !self.verify_rows(&mapping, image_of, work_clock) {
            return None;
        }
        if !self.verify_indicators(image_of) {
            return None;
        }
        let tie_action = self.verify_tie(&mapping, image_of)?;

        Some(Generator {
            mapping,
            tie_action,
        })
    }

    fn verify_rows(
        &self,
        mapping: &[(column::Id, column::Id)],
        image_of: impl Fn(column::Id) -> column::Id,
        work_clock: &mut clock::WorkClock,
    ) -> bool {
        let mut affected_rows: Vec<row::Id> = Vec::new();
        for &(col, _) in mapping {
            if let Some(rows) = self.col_to_rows.get(col.slot()) {
                affected_rows.extend_from_slice(rows);
            }
        }
        affected_rows.sort_unstable();
        affected_rows.dedup();

        let mut mapped_counts: BTreeMap<CanonicalRowKey, usize> = BTreeMap::new();
        let mut touched_nnz = 0_u64;
        for row_id in affected_rows {
            let Some(orig_key) = self.row_keys.get(row_id.slot()) else {
                return false;
            };
            let mut terms: Vec<(column::Id, i64)> = orig_key
                .terms
                .iter()
                .map(|&(col, coeff)| (image_of(col), coeff))
                .collect();
            touched_nnz = touched_nnz.saturating_add(u64::try_from(terms.len()).unwrap_or(0));
            terms.sort_unstable_by_key(|&(col, _)| col);
            let img_key = CanonicalRowKey {
                origin_level: orig_key.origin_level,
                lower: orig_key.lower,
                upper: orig_key.upper,
                terms,
            };
            if !self.row_counts.contains_key(&img_key) {
                return false;
            }
            *mapped_counts.entry(img_key).or_insert(0) += 1;
        }
        work_clock.record(clock::CounterFamily::Detection, touched_nnz.max(1));

        for (key, cnt) in &mapped_counts {
            if self.row_counts.get(key).copied().unwrap_or(0) < *cnt {
                return false;
            }
        }

        true
    }

    fn verify_indicators(&self, image_of: impl Fn(column::Id) -> column::Id) -> bool {
        if self.indicators.is_empty() {
            return true;
        }
        let mut mapped: Vec<(column::Id, column::Id, CanonicalRowKey)> =
            Vec::with_capacity(self.indicators.len());
        for &(lit, forced, row_slot) in &self.indicators {
            let Some(orig_key) = self.row_keys.get(row_slot) else {
                return false;
            };
            let mut terms: Vec<(column::Id, i64)> = orig_key
                .terms
                .iter()
                .map(|&(col, coeff)| (image_of(col), coeff))
                .collect();
            terms.sort_unstable_by_key(|&(col, _)| col);
            mapped.push((
                image_of(lit),
                image_of(forced),
                CanonicalRowKey {
                    origin_level: orig_key.origin_level,
                    lower: orig_key.lower,
                    upper: orig_key.upper,
                    terms,
                },
            ));
        }
        mapped.sort_unstable();

        mapped == self.indicator_sorted
    }

    pub(crate) fn col_box(&self, col: column::Id) -> Option<graph::ColumnBox> {
        self.boxes.get(col.slot()).copied()
    }

    pub(crate) fn col_objectives(&self, col: column::Id) -> &[(u32, i64)] {
        self.col_objectives
            .get(col.slot())
            .map_or(&[], Vec::as_slice)
    }

    pub(crate) fn col_rows(&self, col: column::Id) -> &[row::Id] {
        self.col_to_rows.get(col.slot()).map_or(&[], Vec::as_slice)
    }

    pub(crate) fn model_row_bounds_and_terms(&self, row_id: row::Id) -> Option<ModelRowView<'_>> {
        let key = self.row_keys.get(row_id.slot())?;
        if key.origin_level.is_some() {
            return None;
        }

        Some(ModelRowView {
            lower: key.lower,
            upper: key.upper,
            terms: &key.terms,
        })
    }

    pub(crate) fn nonfixed_tie_entries(
        &self,
        generator: &Generator,
    ) -> Vec<(u32, column::Id, i64)> {
        if self.tie_coords.is_empty() || generator.tie_action() != TieAction::Permuting {
            return Vec::new();
        }
        let reverse_coord_lookup = self.reverse_tie_lookup();
        let mut entries = Vec::new();
        for (&coord, terms) in &self.tie_coords {
            let Some(target_coord) =
                Self::mapped_tie_coord(terms, &reverse_coord_lookup, |col| generator.image(col))
            else {
                continue;
            };
            if target_coord == coord {
                continue;
            }
            for &(col, scale) in terms {
                if generator.image(col) != col {
                    entries.push((coord, col, scale));
                }
            }
        }

        entries
    }

    fn reverse_tie_lookup(&self) -> BTreeMap<&Vec<(column::Id, i64)>, u32> {
        self.tie_coords
            .iter()
            .map(|(&coord, terms)| (terms, coord))
            .collect()
    }

    fn mapped_tie_coord(
        terms: &[(column::Id, i64)],
        reverse_coord_lookup: &BTreeMap<&Vec<(column::Id, i64)>, u32>,
        image_of: impl Fn(column::Id) -> column::Id,
    ) -> Option<u32> {
        let mut mapped_terms: Vec<(column::Id, i64)> = terms
            .iter()
            .map(|&(col, scale)| (image_of(col), scale))
            .collect();
        mapped_terms.sort_unstable_by_key(|&(col, _)| col);

        reverse_coord_lookup.get(&mapped_terms).copied()
    }

    fn verify_tie(
        &self,
        mapping: &[(column::Id, column::Id)],
        image_of: impl Fn(column::Id) -> column::Id,
    ) -> Option<TieAction> {
        if self.tie_coords.is_empty() {
            return Some(TieAction::None);
        }

        let is_fixing = mapping
            .iter()
            .all(|&(from, to)| self.col_tie.get(from.slot()) == self.col_tie.get(to.slot()));
        if is_fixing {
            return Some(TieAction::Fixing);
        }

        // Verify exact bijective coordinate mapping with matching scales on TieOrder; refuse any
        // permutation that mixes >= 2 moved columns in a non-fixed tie coordinate or assigns
        // conflicting signs across non-fixed tie appearances (tie-breaking).
        let is_moved = |col: column::Id| image_of(col) != col;
        let reverse_coord_lookup = self.reverse_tie_lookup();

        let mut moved_nonfixed_sign: BTreeMap<column::Id, i8> = BTreeMap::new();
        let mut coord_images = Vec::with_capacity(self.tie_coords.len());

        for (&coord, terms) in &self.tie_coords {
            let target_coord = Self::mapped_tie_coord(terms, &reverse_coord_lookup, &image_of)?;
            coord_images.push(target_coord);

            if target_coord != coord {
                let mut moved_in_coord = 0_usize;
                for &(col, scale) in terms {
                    if is_moved(col) {
                        moved_in_coord = moved_in_coord.saturating_add(1);
                        let sign = if scale > 0 { 1_i8 } else { -1_i8 };
                        if let Some(&prev) = moved_nonfixed_sign.get(&col) {
                            if prev != sign {
                                return None;
                            }
                        } else {
                            moved_nonfixed_sign.insert(col, sign);
                        }
                    }
                }
                if moved_in_coord > 1 {
                    return None;
                }
            }
        }

        coord_images.sort_unstable();
        coord_images.dedup();
        if coord_images.len() != self.tie_coords.len() {
            return None;
        }

        Some(TieAction::Permuting)
    }
}
