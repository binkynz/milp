//! Cache-friendly chunked-8 row and column PRICE kernels and deterministic best-score reduction.
//!
//! Accumulates `alpha_r = rho_r^T [A -I]` via sparse row-wise or nonbasic column-wise passes
//! selected by an operation-cost model (`W_row <= W_col`), using 8-lane chunking while preserving
//! exact IEEE 754 bit-identity and canonical index tie-breaking.
//!
//! # References
//!
//! - J. A. J. Hall, K. I. M. McKinnon (2005). Hyper-sparsity in the revised simplex method and how to exploit it. Computational Optimization and Applications 32(3):259-283.
//! - Qi Huangfu, J. A. Julian Hall (2018). Parallelizing the dual revised simplex method. Mathematical Programming Computation 10(1):119-142.

use milp_core::index::Key as _;

use crate::basis::workspace;
use crate::sparse::{self, scattered};
use crate::state::{self, partition};
use crate::{policy, scale, session, slot};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PriceDensity {
    Sparse,
    Dense,
}

#[derive(Clone, Copy)]
pub(super) enum ColumnOutput {
    Listed,
    Ordered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PriceFinish {
    TidyExact,
    TidyDense,
    DeferDenseTidy,
}

impl workspace::Workspace {
    pub(super) fn price_inner(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        finish: PriceFinish,
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<(), session::InvariantError> {
        let rho_count = self.tableau.rho.count();
        let estimated_entries: usize = self
            .tableau
            .rho
            .keys()
            .map(|row| {
                if state.nonbasic().keeps(row) {
                    state.nonbasic().row_len(row).unwrap_or(0)
                } else {
                    let line = u32::try_from(row.slot()).unwrap_or(u32::MAX);
                    scaling.by_row().length(line).unwrap_or(0)
                }
            })
            .sum();
        let total_vars = usize::try_from(scaling.structurals())
            .unwrap_or(usize::MAX)
            .saturating_add(usize::try_from(scaling.rows()).unwrap_or(usize::MAX));
        let mut row_density = if total_vars > 0 && estimated_entries.saturating_mul(2) >= total_vars
        {
            PriceDensity::Dense
        } else {
            PriceDensity::Sparse
        };
        if scope.is_restricted() && row_density == PriceDensity::Dense {
            row_density = PriceDensity::Sparse;
        }
        let sparse_chuzc_step_cost = match row_density {
            PriceDensity::Dense => total_vars / 4,
            PriceDensity::Sparse => estimated_entries,
        };
        let w_row = rho_count
            .saturating_add(estimated_entries)
            .saturating_add(sparse_chuzc_step_cost);

        let nb_struct = scope.active_structurals().map_or_else(
            || state.partition().nonbasic_structurals_slice().len(),
            |s| s.len(),
        );
        let total_struct = usize::try_from(scaling.structurals()).unwrap_or(usize::MAX);
        let nnz_active_cols = if total_struct == 0 {
            0
        } else {
            let total_nnz =
                u128::from(u64::try_from(scaling.by_column().nonzeros()).unwrap_or(u64::MAX));
            let nb_u128 = u128::from(u64::try_from(nb_struct).unwrap_or(u64::MAX));
            let struct_u128 = u128::from(u64::try_from(total_struct).unwrap_or(u64::MAX));
            usize::try_from(total_nnz.saturating_mul(nb_u128) / struct_u128).unwrap_or(usize::MAX)
        };
        let w_col = nb_struct
            .saturating_add(nnz_active_cols)
            .saturating_add(rho_count);
        let dense_ineligible =
            scope.is_restricted() && estimated_entries.saturating_mul(2) >= total_vars;
        let by_rows = !dense_ineligible && w_row <= w_col;

        self.tableau.row.clear();
        if by_rows {
            self.price_rows(scaling, state, row_density, scope)?;
            match finish {
                PriceFinish::TidyExact => self.tableau.row.tidy(),
                PriceFinish::TidyDense => self.tableau.row.tidy_dense(),
                PriceFinish::DeferDenseTidy if !self.tableau.row.is_dense_dirty() => {
                    self.tableau.row.tidy_dense()
                }
                PriceFinish::DeferDenseTidy => {}
            }
        } else {
            let output = match finish {
                PriceFinish::TidyExact => ColumnOutput::Ordered,
                PriceFinish::TidyDense | PriceFinish::DeferDenseTidy => ColumnOutput::Listed,
            };
            self.price_columns(scaling, state.partition(), output, scope)?;
        }
        Ok(())
    }

    fn price_rows(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        density: PriceDensity,
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "price::price_rows",
        };
        debug_assert!(self.tableau.rho.pattern() == scattered::Pattern::Tidy);
        debug_assert!(
            self.tableau
                .rho
                .keys_slice()
                .windows(2)
                .all(|w| w.first() < w.get(1))
        );
        let partition = state.partition();
        let total_vars = usize::try_from(scaling.structurals())
            .unwrap_or(usize::MAX)
            .saturating_add(usize::try_from(scaling.rows()).unwrap_or(usize::MAX));
        let structurals_u32 = scaling.structurals();
        let mut priced = 0_u64;

        if density == PriceDensity::Dense {
            self.tableau.row.set_lost();
            let row_values = self.tableau.row.values_mut();
            if row_values.len() < total_vars {
                return Err(missing);
            }
            for (row, rho) in self.tableau.rho.entries() {
                let (vars, values) = if state.nonbasic().keeps(row) {
                    #[cfg(debug_assertions)]
                    if !state.nonbasic().agrees(row, scaling.by_row(), partition)? {
                        return Err(session::InvariantError {
                            at: "price::price_rows: the nonbasic rows left the partition",
                        });
                    }
                    state.nonbasic().row_slices(row).ok_or(missing)?
                } else {
                    let line = u32::try_from(row.slot()).map_err(|_| missing)?;
                    scaling.by_row().line_slices(line).ok_or(missing)?
                };
                priced = priced.saturating_add(len_u64(vars.len()));
                accumulate_scaled_row_chunked8(vars, values, rho, row_values);

                priced = priced.saturating_add(1);
                let logical = scaling.logical_of(row).ok_or(missing)?;
                if let Some(target) = row_values.get_mut(logical.slot()) {
                    *target -= rho;
                }
            }
            let basics = partition.basic_slice();
            priced = priced.saturating_add(len_u64(basics.len()));
            let (basic_chunks, basic_rem) = basics.as_chunks::<8>();
            for chunk in basic_chunks {
                for &basic in chunk {
                    if let Some(target) = row_values.get_mut(basic.slot()) {
                        *target = 0.0;
                    }
                }
            }
            for &basic in basic_rem {
                if let Some(target) = row_values.get_mut(basic.slot()) {
                    *target = 0.0;
                }
            }
        } else {
            let sides = partition.side_slice();
            for (row, rho) in self.tableau.rho.entries() {
                if state.nonbasic().keeps(row) {
                    #[cfg(debug_assertions)]
                    if !state.nonbasic().agrees(row, scaling.by_row(), partition)? {
                        return Err(session::InvariantError {
                            at: "price::price_rows: the nonbasic rows left the partition",
                        });
                    }
                    let (vars, values) = state.nonbasic().row_slices(row).ok_or(missing)?;
                    priced = priced.saturating_add(len_u64(vars.len()));
                    if !scope.is_restricted() {
                        self.tableau.row.add_scaled_slice(vars, values, rho)?;
                    } else {
                        let (row_values, row_member, row_index) =
                            self.tableau.row.sparse_parts_mut();
                        for (&var, &value) in vars.iter().zip(values) {
                            if !scope.allows(var, structurals_u32) {
                                continue;
                            }
                            let slot = var.slot();
                            let target = row_values.get_mut(slot).ok_or(missing)?;
                            let bit = u32::try_from(slot).unwrap_or(u32::MAX);
                            if *target == 0.0 && row_member.insert(bit) {
                                row_index.push(var);
                            }
                            *target += rho * value;
                        }
                    }
                } else {
                    let line = u32::try_from(row.slot()).map_err(|_| missing)?;
                    let (vars, values) = scaling.by_row().line_slices(line).ok_or(missing)?;
                    priced = priced.saturating_add(len_u64(vars.len()));
                    let (row_values, row_member, row_index) = self.tableau.row.sparse_parts_mut();
                    let restricted = scope.is_restricted();
                    for (&var, &value) in vars.iter().zip(values) {
                        let slot = var.slot();
                        if *sides.get(slot).ok_or(missing)? != 0
                            && (!restricted || scope.allows(var, structurals_u32))
                        {
                            let target = row_values.get_mut(slot).ok_or(missing)?;
                            let bit = u32::try_from(slot).unwrap_or(u32::MAX);
                            if *target == 0.0 && row_member.insert(bit) {
                                row_index.push(var);
                            }
                            *target += rho * value;
                        }
                    }
                }

                priced = priced.saturating_add(1);
                let logical = scaling.logical_of(row).ok_or(missing)?;
                if *sides.get(logical.slot()).ok_or(missing)? != 0
                    && scope.allows(logical, structurals_u32)
                {
                    self.tableau.row.add_sparse(logical, -rho)?;
                }
            }
        }
        self.priced = self.priced.saturating_add(priced);
        Ok(())
    }

    pub(super) fn price_columns(
        &mut self,
        scaling: &scale::Scaling,
        partition: &partition::Partition,
        output: ColumnOutput,
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "price::price_columns",
        };
        let structurals_u32 = scaling.structurals();
        let structurals = usize::try_from(structurals_u32).unwrap_or(usize::MAX);
        let total_vars =
            structurals.saturating_add(usize::try_from(scaling.rows()).unwrap_or(usize::MAX));
        let rho_values = self.tableau.rho.values();
        let sides = partition.side_slice();
        let by_col = scaling.by_column();
        if sides.len() < total_vars {
            return Err(missing);
        }

        let mut priced = 0_u64;
        let use_rho_bits = self.tableau.rho.count().saturating_mul(4)
            <= usize::try_from(scaling.rows()).unwrap_or(usize::MAX);
        if use_rho_bits {
            let words = usize::try_from(scaling.rows())
                .unwrap_or(usize::MAX)
                .div_ceil(64);
            self.rho_bits.resize(words, 0);
            self.rho_bits.fill(0);
            for (row, _) in self.tableau.rho.entries() {
                let slot = row.slot();
                if let Some(word) = self.rho_bits.get_mut(slot >> 6) {
                    *word |= 1_u64 << (slot & 63);
                }
            }
        }
        let (row_values, row_index) = self.tableau.row.listed_parts_mut();
        if row_values.len() < total_vars {
            return Err(missing);
        }
        let rho_bits = &self.rho_bits;
        let candidate_cols = scope
            .active_structurals()
            .unwrap_or_else(|| partition.nonbasic_structurals_slice());
        if !scope.is_restricted() {
            priced = priced.saturating_add(price_nonbasic_chunked8(
                candidate_cols,
                by_col,
                rho_values,
                use_rho_bits.then_some(rho_bits.as_slice()),
                (row_values, row_index),
                missing,
            )?);
        } else {
            let check_side = scope.active_structurals().is_some();
            for &var in candidate_cols {
                let slot = var.slot();
                if slot >= structurals {
                    continue;
                }
                if (check_side && *sides.get(slot).ok_or(missing)? == 0)
                    || (matches!(scope, partition::scope::ColumnScope::Mask(_))
                        && !scope.allows(var, structurals_u32))
                {
                    continue;
                }
                priced = priced.saturating_add(1);
                let column = u32::try_from(slot).map_err(|_| missing)?;
                let (rows, values) = by_col.line_slices(column).ok_or(missing)?;
                priced = priced.saturating_add(len_u64(rows.len()));
                let (sum, hit) = dot_column(
                    rows,
                    values,
                    rho_values,
                    use_rho_bits.then_some(rho_bits.as_slice()),
                );
                if hit && (sum.abs() >= policy::ZERO || sum.is_nan()) {
                    *row_values.get_mut(slot).ok_or(missing)? = sum;
                    row_index.push(var);
                }
            }
        }

        for (row, rho) in self.tableau.rho.entries() {
            priced = priced.saturating_add(1);
            let logical = scaling.logical_of(row).ok_or(missing)?;
            let slot = logical.slot();
            if sides.get(slot).copied().unwrap_or(0) != 0 && scope.allows(logical, structurals_u32)
            {
                let val = -rho;
                if val.abs() >= policy::ZERO || val.is_nan() {
                    *row_values.get_mut(slot).ok_or(missing)? = val;
                    row_index.push(logical);
                }
            }
        }
        self.tableau.row.sort_listed();
        if matches!(output, ColumnOutput::Ordered) {
            self.tableau.row.promote_listed_to_exact();
        }
        self.priced = self.priced.saturating_add(priced);
        Ok(())
    }
}

#[inline]
fn len_u64(len: usize) -> u64 {
    u64::try_from(len).unwrap_or(u64::MAX)
}

#[inline]
fn accumulate_scaled_row_chunked8(
    vars: &[slot::Var],
    values: &[f64],
    rho: f64,
    row_values: &mut [f64],
) {
    let (var_chunks, var_rem) = vars.as_chunks::<8>();
    let (val_chunks, val_rem) = values.as_chunks::<8>();
    for (vc, valc) in var_chunks.iter().zip(val_chunks) {
        for (&var, &value) in vc.iter().zip(valc) {
            if let Some(target) = row_values.get_mut(var.slot()) {
                *target += rho * value;
            }
        }
    }
    for (&var, &value) in var_rem.iter().zip(val_rem) {
        if let Some(target) = row_values.get_mut(var.slot()) {
            *target += rho * value;
        }
    }
}

#[inline]
fn dot_column(
    rows: &[slot::Row],
    values: &[f64],
    rho_values: &[f64],
    rho_bits: Option<&[u64]>,
) -> (f64, bool) {
    let mut sum = 0.0;
    let mut hit = false;
    if let Some(bits) = rho_bits {
        for (&row, &value) in rows.iter().zip(values) {
            let row_slot = row.slot();
            let active = bits
                .get(row_slot >> 6)
                .is_some_and(|&w| ((w >> (row_slot & 63)) & 1) != 0);
            if active
                && let Some(&rho) = rho_values.get(row_slot)
                && rho != 0.0
            {
                sum += rho * value;
                hit = true;
            }
        }
    } else {
        for (&row, &value) in rows.iter().zip(values) {
            if let Some(&rho) = rho_values.get(row.slot())
                && rho != 0.0
            {
                sum += rho * value;
                hit = true;
            }
        }
    }
    (sum, hit)
}

fn price_nonbasic_chunked8(
    candidate_cols: &[slot::Var],
    by_col: &sparse::Lines<slot::Row, f64>,
    rho_values: &[f64],
    rho_bits: Option<&[u64]>,
    (row_values, row_index): (&mut [f64], &mut Vec<slot::Var>),
    missing: session::InvariantError,
) -> Result<u64, session::InvariantError> {
    let mut priced = 0_u64;
    let (col_chunks, col_rem) = candidate_cols.as_chunks::<8>();
    for chunk in col_chunks {
        let mut slices: [(&[slot::Row], &[f64]); 8] = [(&[], &[]); 8];
        let mut sums = [0.0_f64; 8];
        let mut hit_mask = 0_u8;
        for (&var, dst) in chunk.iter().zip(slices.iter_mut()) {
            let column = u32::try_from(var.slot()).map_err(|_| missing)?;
            let pair = by_col.line_slices(column).ok_or(missing)?;
            priced = priced
                .saturating_add(1)
                .saturating_add(len_u64(pair.0.len()));
            *dst = pair;
        }
        for lane in 0..8 {
            let Some(&(rows, values)) = slices.get(lane) else {
                return Err(missing);
            };
            let (sum, hit) = dot_column(rows, values, rho_values, rho_bits);
            if let Some(dst) = sums.get_mut(lane) {
                *dst = sum;
            }
            if hit && (sum.abs() >= policy::ZERO || sum.is_nan()) {
                hit_mask |= 1_u8 << lane;
            }
        }
        while hit_mask != 0 {
            let lane = usize::from(u8::try_from(hit_mask.trailing_zeros()).unwrap_or(0));
            hit_mask &= hit_mask - 1;
            let var = *chunk.get(lane).ok_or(missing)?;
            let sum = *sums.get(lane).ok_or(missing)?;
            *row_values.get_mut(var.slot()).ok_or(missing)? = sum;
            row_index.push(var);
        }
    }
    for &var in col_rem {
        let slot = var.slot();
        let column = u32::try_from(slot).map_err(|_| missing)?;
        let (rows, values) = by_col.line_slices(column).ok_or(missing)?;
        priced = priced.saturating_add(1).saturating_add(len_u64(rows.len()));
        let (sum, hit) = dot_column(rows, values, rho_values, rho_bits);
        if hit && (sum.abs() >= policy::ZERO || sum.is_nan()) {
            *row_values.get_mut(slot).ok_or(missing)? = sum;
            row_index.push(var);
        }
    }
    Ok(priced)
}

/// Deterministic 8-lane reduction choosing the highest-scoring `(score, col)` pair with canonical
/// `(score.total_cmp(&best_score), best_col.cmp(&col))` tie-breaking.
#[inline]
pub(crate) fn select_best_chunked8(scores: &[f64], cols: &[slot::Var]) -> Option<(f64, slot::Var)> {
    let n = scores.len().min(cols.len());
    let (scores, cols) = (scores.get(..n)?, cols.get(..n)?);
    let mut lane_best: [Option<(f64, slot::Var)>; 8] = [None; 8];
    let (score_chunks, score_rem) = scores.as_chunks::<8>();
    let (col_chunks, col_rem) = cols.as_chunks::<8>();

    let better = |cand_s: f64, cand_c: slot::Var, cur: Option<(f64, slot::Var)>| -> bool {
        match cur {
            None => true,
            Some((best_s, best_c)) => cand_s
                .total_cmp(&best_s)
                .then_with(|| best_c.cmp(&cand_c))
                .is_gt(),
        }
    };

    for (s_chunk, c_chunk) in score_chunks.iter().zip(col_chunks) {
        for lane in 0..8 {
            if let (Some(&s), Some(&c), Some(acc)) = (
                s_chunk.get(lane),
                c_chunk.get(lane),
                lane_best.get_mut(lane),
            ) && better(s, c, *acc)
            {
                *acc = Some((s, c));
            }
        }
    }

    let mut overall: Option<(f64, slot::Var)> = None;
    for candidate in lane_best.into_iter().flatten() {
        if better(candidate.0, candidate.1, overall) {
            overall = Some(candidate);
        }
    }
    for (&s, &c) in score_rem.iter().zip(col_rem) {
        if better(s, c, overall) {
            overall = Some((s, c));
        }
    }
    overall
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use super as price;
    use crate::basis::workspace;
    use crate::model::{builder, fixture, row};
    use crate::scale;
    use crate::slot;
    use crate::sparse::scattered;
    use crate::state::{self, partition};

    #[test]
    fn price_rows_and_columns_match_bitwise_across_aspect_ratios_and_recover_sparse() {
        for (rows, aspect) in [(8_u32, 1_u32), (40, 4), (200, 16), (40, 64)] {
            let cols = rows * aspect;
            let mut b = builder::Builder::new();
            let vars: Vec<_> = (0..cols)
                .map(|_| b.column(fixture::bounds(0, 10)).unwrap())
                .collect();
            for r in 0..rows {
                let r_usize = usize::try_from(r).unwrap();
                let cols_usize = usize::try_from(cols).unwrap();
                let rows_usize = usize::try_from(rows).unwrap();
                let c0 = *vars.get(r_usize % cols_usize).unwrap();
                let c1 = *vars.get((r_usize * 3 + 1) % cols_usize).unwrap();
                let mut terms = vec![(c0, 3)];
                if c1 != c0 {
                    terms.push((c1, -2));
                }
                if r == 0 || r == 1 {
                    let sign = if r == 0 { 1 } else { -1 };
                    for &v in vars.iter().take(cols_usize.min(rows_usize * 4)) {
                        if v != c0 && v != c1 {
                            terms.push((v, sign));
                        }
                    }
                }
                terms.sort_unstable_by_key(|&(v, _)| v);
                terms.dedup_by(|a, b| {
                    if a.0 == b.0 {
                        b.1 += a.1;
                        true
                    } else {
                        false
                    }
                });
                terms.retain(|&(_, coeff)| coeff != 0);
                b.row(fixture::terms(terms), row::Range::AtMost(100))
                    .unwrap();
            }
            let (b, _) = b
                .objective(fixture::terms([(*vars.first().unwrap(), 1)]))
                .unwrap();
            let model = b.build();
            let scaling = scale::Scaling::new(&model);
            let st = state::State::try_crash(&model, &scaling).unwrap();

            let mut ws_row = workspace::Workspace::new(&scaling);
            let mut ws_col = workspace::Workspace::new(&scaling);
            ws_row
                .tableau
                .rho
                .add(slot::Row::from_slot(0), 1.5, scattered::Mode::Sparse)
                .unwrap();
            ws_row
                .tableau
                .rho
                .add(slot::Row::from_slot(1), 1.5, scattered::Mode::Sparse)
                .unwrap();
            ws_row.tableau.rho.tidy();
            ws_col.tableau.rho = ws_row.tableau.rho.clone();

            ws_row.price(&scaling, &st).unwrap();
            ws_col
                .price_columns(
                    &scaling,
                    st.partition(),
                    price::ColumnOutput::Listed,
                    partition::scope::ColumnScope::All,
                )
                .unwrap();

            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(ws_row.row().values()),
                bits(ws_col.row().values()),
                "rows={rows} aspect={aspect}"
            );
            assert_eq!(
                ws_row.row().keys_slice(),
                ws_col.row().keys_slice(),
                "keys mismatch rows={rows} aspect={aspect}"
            );
            assert_ne!(ws_row.row().tracking(), scattered::Index::Lost);
            assert!(
                ws_row.priced_total()
                    <= (u64::from(cols) + u64::try_from(scaling.by_column().nonzeros()).unwrap())
            );
        }
    }

    #[test]
    fn price_columns_chunked8_matches_scalar_ties_bitwise() {
        let scalar_best = |scores: &[f64], cols: &[slot::Var]| -> Option<(f64, slot::Var)> {
            let mut best: Option<(f64, slot::Var)> = None;
            for (&s, &c) in scores.iter().zip(cols) {
                let replace = match best {
                    None => true,
                    Some((bs, bc)) => s.total_cmp(&bs).then_with(|| bc.cmp(&c)).is_gt(),
                };
                if replace {
                    best = Some((s, c));
                }
            }
            best
        };

        for n in [0_usize, 1, 7, 8, 9, 127, 256, 10_000] {
            let mut state = 0x9E37_79B9_7F4A_7C15_u64 ^ u64::try_from(n).unwrap_or(0);
            let mut scores = Vec::with_capacity(n);
            let mut cols = Vec::with_capacity(n);
            for i in 0..n {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let bucket = state & 7;
                let s = match bucket {
                    0 => -0.0_f64,
                    1 => 0.0_f64,
                    2 | 3 => 1.5_f64,
                    4 => 1.5_f64 + f64::EPSILON,
                    5 => -2.25_f64,
                    _ => f64::from(u32::try_from(state >> 32).unwrap()) * 1e-9,
                };
                scores.push(s);
                cols.push(slot::Var::from_slot(u32::try_from(i).unwrap()));
            }
            let got = price::select_best_chunked8(&scores, &cols);
            let expected = scalar_best(&scores, &cols);
            assert_eq!(
                got.map(|(s, c)| (s.to_bits(), c)),
                expected.map(|(s, c)| (s.to_bits(), c)),
                "tie-break mismatch at width n={n}"
            );

            // Also verify `Workspace::price_columns` matches scalar `price_rows` bitwise across widths.
            let cols_n = u32::try_from(n.max(2)).unwrap();
            let rows_n = 4_u32;
            let mut b = builder::Builder::new();
            let vars: Vec<_> = (0..cols_n)
                .map(|_| b.column(fixture::bounds(0, 10)).unwrap())
                .collect();
            for r in 0..rows_n {
                let mut terms = Vec::new();
                for idx in (usize::try_from(r).unwrap()..vars.len())
                    .step_by(usize::try_from(rows_n).unwrap())
                {
                    if let Some(&v) = vars.get(idx) {
                        terms.push((v, if idx % 2 == 0 { 3 } else { -3 }));
                    }
                }
                if terms.is_empty()
                    && let Some(&v0) = vars.first()
                {
                    terms.push((v0, 1));
                }
                b.row(fixture::terms(terms), row::Range::AtMost(100))
                    .unwrap();
            }
            let (b, _) = b
                .objective(fixture::terms([(*vars.first().unwrap(), 1)]))
                .unwrap();
            let model = b.build();
            let scaling = scale::Scaling::new(&model);
            let st = state::State::slack(&model, &scaling);
            let mut ws_row = workspace::Workspace::new(&scaling);
            let mut ws_col = workspace::Workspace::new(&scaling);
            ws_row
                .tableau
                .rho
                .add(slot::Row::from_slot(0), 1.25, scattered::Mode::Sparse)
                .unwrap();
            ws_row
                .tableau
                .rho
                .add(slot::Row::from_slot(1), -0.75, scattered::Mode::Sparse)
                .unwrap();
            ws_row.tableau.rho.tidy();
            ws_col.tableau.rho = ws_row.tableau.rho.clone();
            ws_row.price(&scaling, &st).unwrap();
            ws_col
                .price_columns(
                    &scaling,
                    st.partition(),
                    price::ColumnOutput::Listed,
                    partition::scope::ColumnScope::All,
                )
                .unwrap();
            assert_eq!(
                ws_row
                    .row()
                    .values()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                ws_col
                    .row()
                    .values()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                "price_columns chunked8 mismatch at width n={n}"
            );
        }
    }
}
