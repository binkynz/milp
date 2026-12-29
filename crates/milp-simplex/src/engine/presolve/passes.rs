//! Presolve pass registry containing nine cohesive zero-sized passes.

mod dominance;
mod doubleton;
mod dual_fix;
mod forcing_row;
mod forcing_tighten;
mod implied_free;
mod parallel_cols;
mod parallel_rows;
mod singleton_col;
mod singleton_row;

pub(super) use self::dominance::Dominance;
pub(super) use self::doubleton::Doubleton;
pub(super) use self::dual_fix::DualFix;
pub(super) use self::forcing_row::ForcingRow;
pub(super) use self::implied_free::ImpliedFree;
pub(super) use self::parallel_cols::ParallelCols;
pub(super) use self::parallel_rows::ParallelRows;
pub(super) use self::singleton_col::SingletonCol;
pub(super) use self::singleton_row::SingletonRow;
