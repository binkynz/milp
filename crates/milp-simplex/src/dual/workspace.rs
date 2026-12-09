//! Adaptive row-wise and column-wise dual PRICE.
//!
//! Switches between sparse row-wise (using `state::nonbasic::Nonbasic` for dense rows) and column-wise PRICE by density and entry count so both paths accumulate in row order and produce bit-identical results.
//!
//! # References
//!
//! - J. A. J. Hall, K. I. M. McKinnon (2005). Hyper-sparsity in the revised simplex method and how to exploit it. Computational Optimization and Applications 32(3):259-283.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use crate::dual::inverse;
use crate::engine::{self, tolerance};
use crate::index::Key as _;
use crate::sparse::scattered;
use crate::state::{self, partition};
use crate::{factor, scale, slot};

// The scattered vectors one iteration solves into, allocated once per engine.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Workspace {
    tableau: TableauVectors,
    basis: BasisVectors,
    rho_bits: Vec<u64>,
    priced: u64,
    wide_aspect_ratio: u32,
}

#[derive(Clone, Debug, PartialEq)]
struct TableauVectors {
    rho: scattered::Scattered<slot::Row>,
    row: scattered::Scattered<slot::Var>,
    column: scattered::Scattered<slot::Position>,
    tau: scattered::Scattered<slot::Position>,
}

#[derive(Clone, Debug, PartialEq)]
struct BasisVectors {
    unit: scattered::Scattered<slot::Position>,
    flip: scattered::Scattered<slot::Position>,
    rhs: scattered::Scattered<slot::Row>,
}

impl Workspace {
    pub(crate) fn new(scaling: &scale::Scaling) -> Workspace {
        Workspace::with_wide_aspect_ratio(scaling, tolerance::WIDE_ASPECT_RATIO)
    }

    pub(crate) fn with_wide_aspect_ratio(
        scaling: &scale::Scaling,
        wide_aspect_ratio: u32,
    ) -> Workspace {
        let rows = scaling.rows();

        Workspace {
            tableau: TableauVectors {
                rho: scattered::Scattered::new(rows),
                row: scattered::Scattered::new(scaling.structurals().saturating_add(rows)),
                column: scattered::Scattered::new(rows),
                tau: scattered::Scattered::new(rows),
            },
            basis: BasisVectors {
                unit: scattered::Scattered::new(rows),
                flip: scattered::Scattered::new(rows),
                rhs: scattered::Scattered::new(rows),
            },
            rho_bits: Vec::new(),
            priced: 0,
            wide_aspect_ratio,
        }
    }

    pub(crate) fn empty() -> Workspace {
        Workspace {
            tableau: TableauVectors {
                rho: scattered::Scattered::new(0),
                row: scattered::Scattered::new(0),
                column: scattered::Scattered::new(0),
                tau: scattered::Scattered::new(0),
            },
            basis: BasisVectors {
                unit: scattered::Scattered::new(0),
                flip: scattered::Scattered::new(0),
                rhs: scattered::Scattered::new(0),
            },
            rho_bits: Vec::new(),
            priced: 0,
            wide_aspect_ratio: tolerance::WIDE_ASPECT_RATIO,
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

    // ρ_r = B⁻ᵀe_r.
    pub(crate) fn rho(&self) -> &scattered::Scattered<slot::Row> {
        &self.tableau.rho
    }

    // α_r = ρ_rᵀ[A −I].
    pub(crate) fn row(&self) -> &scattered::Scattered<slot::Var> {
        &self.tableau.row
    }

    pub(crate) fn row_mut(&mut self) -> &mut scattered::Scattered<slot::Var> {
        &mut self.tableau.row
    }

    // α_q = B⁻¹a_q.
    pub(crate) fn column(&self) -> &scattered::Scattered<slot::Position> {
        &self.tableau.column
    }

    // τ = B⁻¹ρ_r.
    pub(crate) fn tau(&self) -> &scattered::Scattered<slot::Position> {
        &self.tableau.tau
    }

    // B⁻¹ Σ a_j Δx_j over the flipped nonbasics.
    pub(crate) fn flip(&self) -> &scattered::Scattered<slot::Position> {
        &self.basis.flip
    }

    pub(crate) fn btran_unit(
        &mut self,
        inverse: &mut inverse::Inverse,
        position: slot::Position,
    ) -> Result<(), engine::InvariantError> {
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

    // The same solve under its own running density, for reads that must not steer the pivots'.
    pub(crate) fn btran_tableau(
        &mut self,
        inverse: &mut inverse::Inverse,
        position: slot::Position,
    ) -> Result<(), engine::InvariantError> {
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

    // α_rj for the nonbasic j, the only entries the ratio test and the dual step read. A sparse
    // ρ_r is priced through its rows, the long ones through their nonbasic entries alone; a dense
    // one whose rows hold more entries than the whole matrix through the nonbasic columns instead.
    // Both add each entry's terms in row order, so they give the same bits. A logical's column is
    // −e_i, so it picks up −ρ_i.
    pub(crate) fn price(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(), engine::InvariantError> {
        self.price_inner(scaling, state, PriceFinish::TidyDense)
    }

    // Same priced row leaving dense row-wise output untidy so the ratio test can fuse tidying with
    // breakpoint collection in a single pass.
    pub(crate) fn price_for_ratio(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(), engine::InvariantError> {
        self.price_inner(scaling, state, PriceFinish::DeferDenseTidy)
    }

    // Same priced row with its sparse index materialized, for callers iterating `row().entries()`.
    pub(crate) fn price_indexed(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(), engine::InvariantError> {
        self.price_inner(scaling, state, PriceFinish::TidyExact)
    }

    fn price_inner(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        finish: PriceFinish,
    ) -> Result<(), engine::InvariantError> {
        let estimated_entries = || -> usize {
            self.tableau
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
                .sum()
        };
        let density = self.tableau.rho.count() as f64 / f64::from(scaling.rows().max(1));
        let aspect =
            if scaling.structurals() > scaling.rows().saturating_mul(self.wide_aspect_ratio) {
                MatrixAspect::Wide
            } else {
                MatrixAspect::Standard
            };
        let mut cached_entries: Option<usize> = None;
        let by_rows = (aspect == MatrixAspect::Standard && density < tolerance::PRICE_ROW_DENSITY)
            || {
                let entries = estimated_entries();
                cached_entries = Some(entries);
                let rows = entries.saturating_add(self.tableau.rho.count());
                let columns = scaling.structurals() as usize + scaling.by_column().nonzeros();
                rows <= columns
            };

        self.tableau.row.clear();
        if by_rows {
            let entries = cached_entries.unwrap_or_else(estimated_entries);
            self.price_rows(scaling, state, entries, aspect)?;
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
            self.price_columns(scaling, state.partition(), output)?;
        }
        Ok(())
    }

    pub(crate) fn take_priced(&mut self) -> u64 {
        std::mem::take(&mut self.priced)
    }

    pub(crate) fn priced_total(&self) -> u64 {
        self.priced
    }

    // Keeps the partially transformed spike for the factor update that follows the pivot.
    pub(crate) fn ftran_entering(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        entering: slot::Var,
    ) -> Result<(), engine::InvariantError> {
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
    ) -> Result<(), engine::InvariantError> {
        inverse.ftran(
            &self.tableau.rho,
            &mut self.tableau.tau,
            factor::route::Purpose::Edge,
        )
    }

    // B⁻¹ Σ a_j Δx_j over the net-moved nonbasics the state recorded since x_B was last in line,
    // into the flips' column.
    pub(crate) fn ftran_moved(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(), engine::InvariantError> {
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

    // One solve for every flip, taken before the flips change any status.
    pub(crate) fn ftran_flips(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &state::State,
        flips: &[slot::Var],
    ) -> Result<(), engine::InvariantError> {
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
        estimated_entries: usize,
        aspect: MatrixAspect,
    ) -> Result<(), engine::InvariantError> {
        let missing = engine::InvariantError {
            at: "workspace::price_rows",
        };
        let partition = state.partition();
        let total_vars = (scaling.structurals() as usize).saturating_add(scaling.rows() as usize);
        let dense = total_vars > 0
            && match aspect {
                MatrixAspect::Standard => estimated_entries.saturating_mul(2) >= total_vars,
                MatrixAspect::Wide => {
                    estimated_entries.saturating_mul(4) >= total_vars.saturating_mul(3)
                }
            };
        let mut priced = 0_u64;

        if dense {
            self.tableau.row.set_lost();
            let row_values = self.tableau.row.values_mut();
            if row_values.len() < total_vars {
                return Err(missing);
            }
            for (row, rho) in self.tableau.rho.entries() {
                if state.nonbasic().keeps(row) {
                    #[cfg(debug_assertions)]
                    if !state.nonbasic().agrees(row, scaling.by_row(), partition)? {
                        return Err(engine::InvariantError {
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
            for &basic in partition.basic_slice() {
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
                        return Err(engine::InvariantError {
                            at: "workspace::price_rows: the nonbasic rows left the partition",
                        });
                    }
                    let (vars, values) = state.nonbasic().row_slices(row).ok_or(missing)?;
                    priced += vars.len() as u64;
                    self.tableau.row.add_scaled_slice(vars, values, rho)?;
                } else {
                    let line = u32::try_from(row.slot()).map_err(|_| missing)?;
                    let (vars, values) = scaling.by_row().line_slices(line).ok_or(missing)?;
                    priced += vars.len() as u64;
                    let (row_values, row_member, row_index) = self.tableau.row.sparse_parts_mut();
                    for (&var, &value) in vars.iter().zip(values) {
                        let slot = var.slot();
                        if *sides.get(slot).ok_or(missing)? != 0 {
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
                if *sides.get(logical.slot()).ok_or(missing)? != 0 {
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
    ) -> Result<(), engine::InvariantError> {
        let missing = engine::InvariantError {
            at: "workspace::price_columns",
        };
        let structurals = scaling.structurals() as usize;
        let total_vars = structurals.saturating_add(scaling.rows() as usize);
        let rho_values = self.tableau.rho.values();
        let sides = partition.side_slice();
        let by_col = scaling.by_column();
        if sides.len() < total_vars {
            return Err(missing);
        }

        if matches!(output, ColumnOutput::Listed) {
            let mut priced = 0_u64;
            let use_rho_bits =
                self.tableau.rho.count().saturating_mul(4) <= scaling.rows() as usize;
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
            for (column, &side) in (0..scaling.structurals()).zip(sides.iter().take(structurals)) {
                priced += 1;
                if side == 0 {
                    continue;
                }
                let (rows, values) = by_col.line_slices(column).ok_or(missing)?;
                priced += rows.len() as u64;
                let mut sum = 0.0;
                let mut hit = false;
                if use_rho_bits {
                    for (&row, &value) in rows.iter().zip(values) {
                        let slot = row.slot();
                        let active = rho_bits
                            .get(slot >> 6)
                            .is_some_and(|&w| ((w >> (slot & 63)) & 1) != 0);
                        if active
                            && let Some(&rho) = rho_values.get(slot)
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
                if hit && (sum.abs() >= tolerance::ZERO || sum.is_nan()) {
                    *row_values.get_mut(column as usize).ok_or(missing)? = sum;
                    row_index.push(slot::Var::from_slot(column));
                }
            }

            for (row, rho) in self.tableau.rho.entries() {
                priced += 1;
                let logical = scaling.logical_of(row).ok_or(missing)?;
                let slot = logical.slot();
                if sides.get(slot).copied().unwrap_or(0) != 0 {
                    let val = -rho;
                    if val.abs() >= tolerance::ZERO || val.is_nan() {
                        *row_values.get_mut(slot).ok_or(missing)? = val;
                        row_index.push(logical);
                    }
                }
            }
            self.tableau.row.finish_listed_tidy();
            self.priced += priced;
            return Ok(());
        }

        for column in 0..scaling.structurals() {
            let var = slot::Var::from_slot(column);
            self.priced += 1;
            if partition.is_basic(var)? {
                continue;
            }

            let mut sum = None;
            for (row, value) in by_col.line(column).ok_or(missing)? {
                self.priced += 1;
                let rho = *rho_values.get(row.slot()).ok_or(missing)?;
                if rho != 0.0 {
                    sum = Some(sum.unwrap_or(0.0) + rho * value);
                }
            }
            if let Some(sum) = sum {
                self.tableau.row.push_ordered(var, sum)?;
            }
        }

        for (row, rho) in self.tableau.rho.entries() {
            self.priced += 1;
            let logical = scaling.logical_of(row).ok_or(missing)?;
            if !partition.is_basic(logical)? {
                self.tableau.row.push_ordered(logical, -rho)?;
            }
        }
        Ok(())
    }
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MatrixAspect {
    Standard,
    Wide,
}
