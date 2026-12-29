//! Closed presolve pass registry (`PresolvePassId`) and reusable [`PresolveWorkspace`].

mod dominance;
mod doubleton;
mod dual_fix;
mod forcing_row;
mod implied_free;
mod parallel_cols;
mod parallel_rows;
mod singleton_col;
mod singleton_row;

use std::ops::ControlFlow;

use milp_core::clock::RunControl;
use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::Coeff;
use milp_core::sparse::Scattered;

use super::state::PresolveState;
use super::{PassStats, PresolveTerminal};
use crate::error::Error;

/// Closed identifier enum for every deterministic LP presolve pass (no dynamic dispatch).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum PresolvePassId {
    SingletonRow,
    ForcingRow,
    SingletonCol,
    DualFix,
    Doubleton,
    ImpliedFree,
    ParallelRows,
    ParallelCols,
    Dominance,
}

impl PresolvePassId {
    /// Fixed execution order executed on every presolve fixed-point round.
    pub(super) const ALL: [Self; 9] = [
        Self::SingletonRow,
        Self::ForcingRow,
        Self::SingletonCol,
        Self::DualFix,
        Self::Doubleton,
        Self::ImpliedFree,
        Self::ParallelRows,
        Self::ParallelCols,
        Self::Dominance,
    ];

    /// Runs this pass over `state`, reusing scratch buffers from `ws`.
    pub(super) fn run(
        self,
        state: &mut PresolveState,
        ws: &mut PresolveWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<PresolveTerminal, PassStats>, Error> {
        match self {
            Self::SingletonRow => singleton_row::run(state, control),
            Self::ForcingRow => forcing_row::run(state, ws, control),
            Self::SingletonCol => singleton_col::run(state, control),
            Self::DualFix => dual_fix::run(state, control),
            Self::Doubleton => doubleton::run(state, ws, control),
            Self::ImpliedFree => implied_free::run(state, control),
            Self::ParallelRows => parallel_rows::run(state, ws, control),
            Self::ParallelCols => parallel_cols::run(state, ws, control),
            Self::Dominance => dominance::run(state, ws, control),
        }
    }
}

/// Reusable scratch buffers shared across all presolve passes in a single run.
#[derive(Clone, Debug)]
pub(super) struct PresolveWorkspace {
    pub(super) shifts: Scattered<LpRow, i128>,
    pub(super) row_buf: Vec<(LpCol, Coeff)>,
    pub(super) col_buf: Vec<(LpRow, Coeff)>,
    pub(super) dirty_rows: Vec<LpRow>,
}

impl PresolveWorkspace {
    pub(super) fn new(row_cap: u32) -> Self {
        Self {
            shifts: Scattered::new(row_cap),
            row_buf: Vec::new(),
            col_buf: Vec::new(),
            dirty_rows: Vec::new(),
        }
    }
}
