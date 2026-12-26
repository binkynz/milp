//! Compact cover and packing submodel extraction for set-covering primal heuristics.

use std::collections::BTreeSet;

use milp_core::clock;
use milp_model::kernel::{model, structure, trail};

use super::extract;
use crate::verify;

#[derive(Clone, Copy, Debug)]
pub(super) struct CoverTerm {
    pub(super) col: usize,
    pub(super) sense_one: bool,
    pub(super) weight: i64,
}

#[derive(Clone, Debug)]
pub(super) struct CoverRow {
    pub(super) terms: Vec<CoverTerm>,
    pub(super) rhs: i64,
}

impl CoverRow {
    /// Total weight of the complemented terms, all of which count while nothing is selected.
    pub(super) fn complemented_weight(&self) -> i128 {
        self.terms
            .iter()
            .filter(|t| !t.sense_one)
            .fold(0, |sum, t| sum.saturating_add(i128::from(t.weight)))
    }
}

#[derive(Clone, Debug)]
pub(super) struct PackRow {
    pub(super) terms: Vec<(usize, i64)>,
    pub(super) cap: i64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CoverColOcc {
    pub(super) row: usize,
    pub(super) sense_one: bool,
    pub(super) weight: i64,
}

impl CoverColOcc {
    /// Change of the row's left-hand side when the column is selected.
    pub(super) fn signed_weight(&self) -> i128 {
        let weight = i128::from(self.weight);
        if self.sense_one { weight } else { -weight }
    }
}

pub(super) struct CoverModel {
    pub(super) cover_cols: Vec<usize>,
    pub(super) col_to_local: Vec<Option<usize>>,
    pub(super) costs: Vec<f64>,
    pub(super) cover_rows: Vec<CoverRow>,
    pub(super) pack_rows: Vec<PackRow>,
    pub(super) cover_row_duals: Vec<f64>,
    pub(super) pack_row_duals: Vec<f64>,
    pub(super) col_cover_rows: Vec<Vec<CoverColOcc>>,
    pub(super) col_pack_rows: Vec<Vec<(usize, i64)>>,
}

impl CoverModel {
    pub(super) fn extract(
        km: &model::Model,
        st: &structure::Structure,
        local_boxes: Option<&[trail::ColBox]>,
        active_slot: usize,
        row_duals: Option<&[f64]>,
        frame: &mut clock::ClockFrame<'_>,
        cancel: Option<&clock::CancelToken>,
    ) -> Option<Self> {
        let raw = extract::RawRows::collect(km, st, local_boxes, frame, cancel)?;
        let ncols = km.num_cols();
        let cover_col_set: BTreeSet<usize> = raw
            .covers
            .iter()
            .flat_map(|row| row.terms.iter().map(|t| t.col))
            .collect();
        let cover_cols: Vec<usize> = cover_col_set.into_iter().collect();
        let n_cov = cover_cols.len();
        if n_cov == 0 {
            return None;
        }
        frame.record(
            clock::CounterFamily::Detection,
            u64::try_from(n_cov.saturating_add(ncols).div_ceil(8).max(1)).unwrap_or(1),
        );

        let mut col_to_local = vec![None; ncols];
        for (local, &orig) in cover_cols.iter().enumerate() {
            if let Some(dst) = col_to_local.get_mut(orig) {
                *dst = Some(local);
            }
        }
        let raw_costs = verify::objective_coeffs_f64_at(km, active_slot);
        let costs = cover_cols
            .iter()
            .map(|&orig| raw_costs.get(orig).copied().unwrap_or(0.0))
            .collect();
        let mut cover = Self {
            cover_cols,
            col_to_local,
            costs,
            cover_rows: Vec::with_capacity(raw.covers.len()),
            pack_rows: Vec::new(),
            cover_row_duals: Vec::with_capacity(raw.covers.len()),
            pack_row_duals: Vec::new(),
            col_cover_rows: vec![Vec::new(); n_cov],
            col_pack_rows: vec![Vec::new(); n_cov],
        };
        for row in raw.covers {
            if !cover.add_cover_row(row, row_duals) {
                return None;
            }
        }
        for row in raw.packs {
            cover.add_pack_row(row, row_duals);
        }

        let csr_ops: usize = cover
            .cover_rows
            .iter()
            .map(|r| r.terms.len().max(1))
            .chain(cover.pack_rows.iter().map(|p| p.terms.len().max(1)))
            .sum();
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(csr_ops.div_ceil(8).max(1)).unwrap_or(1),
        );

        Some(cover)
    }

    pub(super) fn cost(&self, col: usize) -> f64 {
        self.costs.get(col).copied().unwrap_or(0.0)
    }

    pub(super) fn cover_occurrences(&self, col: usize) -> &[CoverColOcc] {
        self.col_cover_rows.get(col).map_or(&[], Vec::as_slice)
    }

    /// Packing rows of `col` with its weight in each.
    pub(super) fn pack_occurrences(&self, col: usize) -> &[(usize, i64)] {
        self.col_pack_rows.get(col).map_or(&[], Vec::as_slice)
    }

    fn local_of(&self, orig: usize) -> Option<usize> {
        self.col_to_local.get(orig).copied().flatten()
    }

    /// Adds a cover row over local columns. Returns `false` if no selection can satisfy it.
    fn add_cover_row(&mut self, raw: extract::RawCoverRow, row_duals: Option<&[f64]>) -> bool {
        let r_idx = self.cover_rows.len();
        let mut terms = Vec::with_capacity(raw.terms.len());
        let mut max_lhs = 0_i128;
        for t in raw.terms.iter().filter(|t| t.weight > 0) {
            let Some(local) = self.local_of(t.col) else {
                continue;
            };
            terms.push(CoverTerm { col: local, ..*t });
            max_lhs = max_lhs.saturating_add(i128::from(t.weight));
            if let Some(adj) = self.col_cover_rows.get_mut(local) {
                adj.push(CoverColOcc {
                    row: r_idx,
                    sense_one: t.sense_one,
                    weight: t.weight,
                });
            }
        }
        if terms.is_empty() || max_lhs < i128::from(raw.rhs) {
            return false;
        }
        self.cover_row_duals
            .push(dual_magnitude(row_duals, raw.orig_linear_row));
        self.cover_rows.push(CoverRow {
            terms,
            rhs: raw.rhs,
        });

        true
    }

    /// Adds a packing row over local columns, heaviest first, unless it always holds.
    fn add_pack_row(&mut self, raw: extract::RawPackRow, row_duals: Option<&[f64]>) {
        let mut terms: Vec<(usize, i64)> = raw
            .terms
            .iter()
            .filter(|&&(_, weight)| weight > 0)
            .filter_map(|&(orig, weight)| self.local_of(orig).map(|local| (local, weight)))
            .collect();
        let sum_w: i128 = terms.iter().map(|&(_, w)| i128::from(w)).sum();
        if terms.is_empty() || sum_w <= i128::from(raw.cap) {
            return;
        }
        terms.sort_by(|(la, wa), (lb, wb)| wb.cmp(wa).then_with(|| la.cmp(lb)));
        let p_idx = self.pack_rows.len();
        for &(local, weight) in &terms {
            if let Some(adj) = self.col_pack_rows.get_mut(local) {
                adj.push((p_idx, weight));
            }
        }
        self.pack_row_duals
            .push(dual_magnitude(row_duals, raw.orig_linear_row));
        self.pack_rows.push(PackRow {
            terms,
            cap: raw.cap,
        });
    }
}

/// Absolute dual of the linear row a cover or packing row came from; zero if it has none.
fn dual_magnitude(row_duals: Option<&[f64]>, orig_row: Option<usize>) -> f64 {
    orig_row
        .and_then(|row| row_duals.and_then(|duals| duals.get(row).copied()))
        .filter(|dual| dual.is_finite())
        .map_or(0.0, f64::abs)
}
