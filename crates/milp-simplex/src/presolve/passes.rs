//! Presolve pass registry containing five cohesive zero-sized passes.

mod dual_fix;
mod forcing_row;
mod implied_free;
mod singleton_col;
mod singleton_row;

pub(super) use self::dual_fix::DualFix;
pub(super) use self::forcing_row::ForcingRow;
pub(super) use self::implied_free::ImpliedFree;
pub(super) use self::singleton_col::SingletonCol;
pub(super) use self::singleton_row::SingletonRow;
