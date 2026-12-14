//! Adaptive scattered workspace for FTRAN, BTRAN, and dual/primal PRICE operations.
//!
//! Allocates scattered pivot vectors once per session (`rho`, `row`, `column`, `tau`, `unit`,
//! `flip`, `rhs`) and switches between sparse row-wise accumulation and nonbasic column-wise
//! accumulation via an operation-cost model (`W_row <= W_col`), preserving sparse indexing after
//! cancellation and canonical summation order so both paths produce identical IEEE 754 bits.
//!
//! # References
//!
//! - J. A. J. Hall, K. I. M. McKinnon (2005). Hyper-sparsity in the revised simplex method and how to exploit it. Computational Optimization and Applications 32(3):259-283.
//! - Qi Huangfu, J. A. Julian Hall (2018). Parallelizing the dual revised simplex method. Mathematical Programming Computation 10(1):119-142.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use crate::basis::inverse;
use crate::index::Key as _;
use crate::sparse::scattered;
use crate::state::{self, partition};
use crate::{factor, policy, scale, session, slot};

/// The scattered vectors one iteration solves into, allocated once per session.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Workspace {
    tableau: TableauVectors,
    basis: BasisVectors,
    rho_bits: Vec<u64>,
    priced: u64,
}

#[derive(Clone, Debug, PartialEq)]
struct TableauVectors {
    rho: scattered::Scattered<slot::Row>,
    row: scattered::Scattered<slot::Var>,
    column: scattered::Scattered<slot::Position>,
    tau: scattered::Scattered<slot::Position>,
    pse_tau: scattered::Scattered<slot::Row>,
}

#[derive(Clone, Debug, PartialEq)]
struct BasisVectors {
    unit: scattered::Scattered<slot::Position>,
    flip: scattered::Scattered<slot::Position>,
    rhs: scattered::Scattered<slot::Row>,
}

impl Workspace {
    pub(crate) fn new(scaling: &scale::Scaling) -> Workspace {
        let rows = scaling.rows();

        Workspace {
            tableau: TableauVectors {
                rho: scattered::Scattered::new(rows),
                row: scattered::Scattered::new(scaling.structurals().saturating_add(rows)),
                column: scattered::Scattered::new(rows),
                tau: scattered::Scattered::new(rows),
                pse_tau: scattered::Scattered::new(rows),
            },
            basis: BasisVectors {
                unit: scattered::Scattered::new(rows),
                flip: scattered::Scattered::new(rows),
                rhs: scattered::Scattered::new(rows),
            },
            rho_bits: Vec::new(),
            priced: 0,
        }
    }

    pub(crate) fn empty() -> Workspace {
        Workspace {
            tableau: TableauVectors {
                rho: scattered::Scattered::new(0),
                row: scattered::Scattered::new(0),
                column: scattered::Scattered::new(0),
                tau: scattered::Scattered::new(0),
                pse_tau: scattered::Scattered::new(0),
            },
            basis: BasisVectors {
                unit: scattered::Scattered::new(0),
                flip: scattered::Scattered::new(0),
                rhs: scattered::Scattered::new(0),
            },
            rho_bits: Vec::new(),
            priced: 0,
        }
    }

    pub(crate) fn tableau_for(scaling: &scale::Scaling) -> Workspace {
        let mut ws = Workspace::empty();
        ws.prepare_tableau(scaling);
        ws
    }

    pub(crate) fn prepare_tableau(&mut self, scaling: &scale::Scaling) {
        let rows = scaling.rows();
        let vars = scaling.structurals().saturating_add(rows);
        self.tableau.rho.resize(rows);
        self.tableau.row.resize(vars);
        self.basis.unit.resize(rows);
        self.priced = 0;
    }

    /// ρ_r = B⁻ᵀe_r.
    pub(crate) fn rho(&self) -> &scattered::Scattered<slot::Row> {
        &self.tableau.rho
    }

    /// α_r = ρ_rᵀ[A −I].
    pub(crate) fn row(&self) -> &scattered::Scattered<slot::Var> {
        &self.tableau.row
    }

    pub(crate) fn row_mut(&mut self) -> &mut scattered::Scattered<slot::Var> {
        &mut self.tableau.row
    }

    /// α_q = B⁻¹a_q.
    pub(crate) fn column(&self) -> &scattered::Scattered<slot::Position> {
        &self.tableau.column
    }

    /// τ = B⁻¹ρ_r.
    pub(crate) fn tau(&self) -> &scattered::Scattered<slot::Position> {
        &self.tableau.tau
    }

    /// B⁻¹ Σ a_j Δx_j over the flipped nonbasics.
    pub(crate) fn flip(&self) -> &scattered::Scattered<slot::Position> {
        &self.basis.flip
    }

    pub(crate) fn btran_unit(
        &mut self,
        inverse: &mut inverse::Inverse,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.basis.unit.clear();
        self.basis
            .unit
            .add(position, 1.0, scattered::Mode::Sparse)?;
        inverse.btran(
            &self.basis.unit,
            &mut self.tableau.rho,
            factor::route::Purpose::Unit,
        )
    }

    /// Solves `B^T rho = rhs` using an arbitrary sparse RHS vector (used by Phase I `w_B` and restarts).
    pub(crate) fn btran_rhs(
        &mut self,
        inverse: &mut inverse::Inverse,
        rhs: &scattered::Scattered<slot::Position>,
        purpose: factor::route::Purpose,
    ) -> Result<(), session::InvariantError> {
        inverse.btran(rhs, &mut self.tableau.rho, purpose)
    }

    /// Solves `B^T tau_p = alpha` for exact primal steepest-edge weight updates (`workspace.column()`).
    pub(crate) fn btran_tau_for_pse(
        &mut self,
        inverse: &mut inverse::Inverse,
    ) -> Result<(), session::InvariantError> {
        inverse.btran(
            &self.tableau.column,
            &mut self.tableau.pse_tau,
            factor::route::Purpose::Edge,
        )?;
        self.tableau.pse_tau.tidy();
        Ok(())
    }

    /// The same solve under its own running density, for reads that must not steer the pivots'.
    pub(crate) fn btran_tableau(
        &mut self,
        inverse: &mut inverse::Inverse,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.basis.unit.clear();
        self.basis
            .unit
            .add(position, 1.0, scattered::Mode::Sparse)?;
        inverse.btran(
            &self.basis.unit,
            &mut self.tableau.rho,
            factor::route::Purpose::Tableau,
        )
    }

    /// Prices `alpha_r = rho_r^T [A -I]` for `scope` with its sparse index materialized, for callers
    /// iterating `row().entries()`.
    pub(crate) fn price_indexed(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(), session::InvariantError> {
        self.price_indexed_scoped(scaling, state, partition::ColumnScope::All)
    }

    /// Restricted variant of [`Workspace::price_indexed`] confining priced entries to `scope`.
    pub(crate) fn price_indexed_scoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        scope: partition::ColumnScope<'_>,
    ) -> Result<(), session::InvariantError> {
        self.price_inner(scaling, state, PriceFinish::TidyExact, scope)
    }

    /// Prices `u_N = A_N^T tau_p` into `self.row()` while keeping `self.rho()` untouched, confining
    /// `u_N` to `scope`.
    pub(crate) fn price_tau_for_pse_scoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        scope: partition::ColumnScope<'_>,
    ) -> Result<(), session::InvariantError> {
        std::mem::swap(&mut self.tableau.rho, &mut self.tableau.pse_tau);
        let finish = if scope.is_restricted() {
            PriceFinish::TidyExact
        } else {
            PriceFinish::TidyDense
        };
        let result = self.price_inner(scaling, state, finish, scope);
        std::mem::swap(&mut self.tableau.rho, &mut self.tableau.pse_tau);
        result
    }

    /// α_rj for the nonbasic j, the only entries the ratio test and the dual step read. A sparse ρ_r
    /// is priced through its rows, the long ones through their nonbasic entries alone; a dense one
    /// whose rows hold more entries than the whole matrix through the nonbasic columns instead.
    /// Both add each entry's terms in row order, so they give the same bits. A logical's column is
    /// −e_i, so it picks up −ρ_i.
    pub(crate) fn price(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(), session::InvariantError> {
        self.price_inner(
            scaling,
            state,
            PriceFinish::TidyDense,
            partition::ColumnScope::All,
        )
    }

    /// Same priced row leaving dense row-wise output untidy so the ratio test can fuse tidying with
    /// breakpoint collection in a single pass.
    pub(crate) fn price_for_ratio(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(), session::InvariantError> {
        self.price_inner(
            scaling,
            state,
            PriceFinish::DeferDenseTidy,
            partition::ColumnScope::All,
        )
    }

    fn price_inner(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        finish: PriceFinish,
        scope: partition::ColumnScope<'_>,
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
        let total_vars = (scaling.structurals() as usize).saturating_add(scaling.rows() as usize);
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
        let total_struct = scaling.structurals() as usize;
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

    pub(crate) fn take_priced(&mut self) -> u64 {
        std::mem::take(&mut self.priced)
    }

    pub(crate) fn priced_total(&self) -> u64 {
        self.priced
    }

    /// Keeps the partially transformed spike for the factor update that follows the pivot.
    pub(crate) fn ftran_entering(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        entering: slot::Var,
    ) -> Result<(), session::InvariantError> {
        self.basis.rhs.clear();
        scaling.add_column(entering, 1.0, &mut self.basis.rhs)?;
        self.basis.rhs.tidy();
        inverse.ftran(
            &self.basis.rhs,
            &mut self.tableau.column,
            factor::route::Purpose::Entering,
        )
    }

    pub(crate) fn ftran_tau(
        &mut self,
        inverse: &mut inverse::Inverse,
    ) -> Result<(), session::InvariantError> {
        inverse.ftran(
            &self.tableau.rho,
            &mut self.tableau.tau,
            factor::route::Purpose::Edge,
        )
    }

    /// B⁻¹ Σ a_j Δx_j over the net-moved nonbasics the state recorded since x_B was last in line,
    /// into the flips' column.
    pub(crate) fn ftran_moved(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(), session::InvariantError> {
        self.basis.rhs.clear();
        for (var, delta) in state.moved().nonbasics() {
            if delta != 0.0 {
                scaling.add_column(var, delta, &mut self.basis.rhs)?;
            }
        }
        self.basis.rhs.tidy();

        self.basis.flip.clear();
        if self.basis.rhs.count() == 0 {
            return Ok(());
        }
        inverse.ftran(
            &self.basis.rhs,
            &mut self.basis.flip,
            factor::route::Purpose::Moved,
        )
    }

    /// One solve for every flip, taken before the flips change any status.
    pub(crate) fn ftran_flips(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &state::State,
        flips: &[slot::Var],
    ) -> Result<(), session::InvariantError> {
        self.basis.rhs.clear();
        for &var in flips {
            scaling.add_column(var, state.flip_delta(var)?, &mut self.basis.rhs)?;
        }
        self.basis.rhs.tidy();

        self.basis.flip.clear();
        if self.basis.rhs.count() == 0 {
            return Ok(());
        }
        inverse.ftran(
            &self.basis.rhs,
            &mut self.basis.flip,
            factor::route::Purpose::Moved,
        )
    }

    fn price_rows(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        density: PriceDensity,
        scope: partition::ColumnScope<'_>,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "workspace::price_rows",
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
        let total_vars = (scaling.structurals() as usize).saturating_add(scaling.rows() as usize);
        let structurals_u32 = scaling.structurals();
        let mut priced = 0_u64;

        if density == PriceDensity::Dense {
            self.tableau.row.set_lost();
            let row_values = self.tableau.row.values_mut();
            if row_values.len() < total_vars {
                return Err(missing);
            }
            for (row, rho) in self.tableau.rho.entries() {
                if state.nonbasic().keeps(row) {
                    #[cfg(debug_assertions)]
                    if !state.nonbasic().agrees(row, scaling.by_row(), partition)? {
                        return Err(session::InvariantError {
                            at: "workspace::price_rows: the nonbasic rows left the partition",
                        });
                    }
                    let (vars, values) = state.nonbasic().row_slices(row).ok_or(missing)?;
                    priced += vars.len() as u64;
                    for (&var, &value) in vars.iter().zip(values) {
                        if let Some(target) = row_values.get_mut(var.slot()) {
                            *target += rho * value;
                        }
                    }
                } else {
                    let line = u32::try_from(row.slot()).map_err(|_| missing)?;
                    let (vars, values) = scaling.by_row().line_slices(line).ok_or(missing)?;
                    priced += vars.len() as u64;
                    for (&var, &value) in vars.iter().zip(values) {
                        if let Some(target) = row_values.get_mut(var.slot()) {
                            *target += rho * value;
                        }
                    }
                }

                priced += 1;
                let logical = scaling.logical_of(row).ok_or(missing)?;
                if let Some(target) = row_values.get_mut(logical.slot()) {
                    *target -= rho;
                }
            }
            let basics = partition.basic_slice();
            priced += basics.len() as u64;
            for &basic in basics {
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
                            at: "workspace::price_rows: the nonbasic rows left the partition",
                        });
                    }
                    let (vars, values) = state.nonbasic().row_slices(row).ok_or(missing)?;
                    priced += vars.len() as u64;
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
                            if row_member.insert(bit) {
                                row_index.push(var);
                            }
                            *target += rho * value;
                        }
                    }
                } else {
                    let line = u32::try_from(row.slot()).map_err(|_| missing)?;
                    let (vars, values) = scaling.by_row().line_slices(line).ok_or(missing)?;
                    priced += vars.len() as u64;
                    let (row_values, row_member, row_index) = self.tableau.row.sparse_parts_mut();
                    for (&var, &value) in vars.iter().zip(values) {
                        let slot = var.slot();
                        if *sides.get(slot).ok_or(missing)? != 0
                            && scope.allows(var, structurals_u32)
                        {
                            let target = row_values.get_mut(slot).ok_or(missing)?;
                            let bit = u32::try_from(slot).unwrap_or(u32::MAX);
                            if row_member.insert(bit) {
                                row_index.push(var);
                            }
                            *target += rho * value;
                        }
                    }
                }

                priced += 1;
                let logical = scaling.logical_of(row).ok_or(missing)?;
                if *sides.get(logical.slot()).ok_or(missing)? != 0
                    && scope.allows(logical, structurals_u32)
                {
                    self.tableau.row.add_sparse(logical, -rho)?;
                }
            }
        }
        self.priced += priced;
        Ok(())
    }

    fn price_columns(
        &mut self,
        scaling: &scale::Scaling,
        partition: &partition::Partition,
        output: ColumnOutput,
        scope: partition::ColumnScope<'_>,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "workspace::price_columns",
        };
        let structurals_u32 = scaling.structurals();
        let structurals = structurals_u32 as usize;
        let total_vars = structurals.saturating_add(scaling.rows() as usize);
        let rho_values = self.tableau.rho.values();
        let sides = partition.side_slice();
        let by_col = scaling.by_column();
        if sides.len() < total_vars {
            return Err(missing);
        }

        let mut priced = 0_u64;
        let use_rho_bits = self.tableau.rho.count().saturating_mul(4) <= scaling.rows() as usize;
        if use_rho_bits {
            let words = (scaling.rows() as usize).div_ceil(64);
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
        let check_side = scope.active_structurals().is_some();
        for &var in candidate_cols {
            let slot = var.slot();
            if slot >= structurals {
                continue;
            }
            if (check_side && *sides.get(slot).ok_or(missing)? == 0)
                || (matches!(scope, partition::ColumnScope::Mask(_))
                    && !scope.allows(var, structurals_u32))
            {
                continue;
            }
            priced += 1;
            let column = u32::try_from(slot).map_err(|_| missing)?;
            let (rows, values) = by_col.line_slices(column).ok_or(missing)?;
            priced += rows.len() as u64;
            let mut sum = 0.0;
            let mut hit = false;
            if use_rho_bits {
                for (&row, &value) in rows.iter().zip(values) {
                    let row_slot = row.slot();
                    let active = rho_bits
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
            if hit && (sum.abs() >= policy::ZERO || sum.is_nan()) {
                *row_values.get_mut(slot).ok_or(missing)? = sum;
                row_index.push(var);
            }
        }

        for (row, rho) in self.tableau.rho.entries() {
            priced += 1;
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
        self.priced += priced;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PriceDensity {
    Sparse,
    Dense,
}

#[derive(Clone, Copy)]
enum ColumnOutput {
    Listed,
    Ordered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PriceFinish {
    TidyExact,
    TidyDense,
    DeferDenseTidy,
}

#[cfg(test)]
mod tests {
    use super as workspace;
    use crate::index::Key as _;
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
                let c0 = *vars.get((r as usize) % (cols as usize)).unwrap();
                let c1 = *vars.get(((r as usize) * 3 + 1) % (cols as usize)).unwrap();
                let mut terms = vec![(c0, 3)];
                if c1 != c0 {
                    terms.push((c1, -2));
                }
                if r == 0 || r == 1 {
                    let sign = if r == 0 { 1 } else { -1 };
                    for &v in vars.iter().take((cols as usize).min(rows as usize * 4)) {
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
            let st = state::State::crash(&model, &scaling);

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
                    workspace::ColumnOutput::Listed,
                    partition::ColumnScope::All,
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
                ws_row.priced_total() <= (u64::from(cols) + scaling.by_column().nonzeros() as u64)
            );
        }
    }
}
