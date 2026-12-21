//! Optional column restriction applied to pricing, dual updates, and working-set sifting.

use milp_core::index::Key as _;

use crate::slot;

/// Optional column restriction applied to pricing, nonbasic dual updates, and working-set sifting.
///
/// Selecting [`ColumnScope::WorkingSet`] provides both a `mask` (`O(1)` lookup by variable slot) and
/// the sorted active structural list `structurals`, allowing inner primal iterations, refactor dual
/// reloads, and weight resets to execute in `O(|W_k|)` time instead of scanning inactive columns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ColumnScope<'a> {
    /// Price, recompute, and update across every structural column and row logical variable.
    #[default]
    All,
    /// Restrict entering-candidate checks and nonbasic dual updates by variable bitmap `mask`
    /// (`slot >= structurals` logicals stay eligible if `mask.len() == structurals`).
    Mask(&'a [bool]),
    /// Restrict pricing and nonbasic dual updates to active structurals `structurals` (with
    /// membership mirrored in `mask`, and exact structural nonzero count `nonzeros`) plus all row
    /// logicals.
    WorkingSet {
        mask: &'a [bool],
        structurals: &'a [slot::Var],
        nonzeros: u64,
    },
}

impl<'a> ColumnScope<'a> {
    #[inline]
    pub(crate) fn from_mask(mask: Option<&'a [bool]>) -> ColumnScope<'a> {
        match mask {
            Some(slice) => ColumnScope::Mask(slice),
            None => ColumnScope::All,
        }
    }

    #[inline]
    pub(crate) fn is_restricted(self) -> bool {
        !matches!(self, ColumnScope::All)
    }

    #[inline]
    pub(crate) fn allows(self, var: slot::Var, structurals: u32) -> bool {
        match self {
            ColumnScope::All => true,
            ColumnScope::Mask(mask) | ColumnScope::WorkingSet { mask, .. } => {
                if var.slot() >= structurals as usize && mask.len() == structurals as usize {
                    return true;
                }
                mask.get(var.slot()).copied().unwrap_or(true)
            }
        }
    }

    #[inline]
    pub(crate) fn active_structurals(self) -> Option<&'a [slot::Var]> {
        match self {
            ColumnScope::WorkingSet { structurals, .. } => Some(structurals),
            ColumnScope::All | ColumnScope::Mask(_) => None,
        }
    }

    #[inline]
    pub(crate) fn candidate_len(self, total_vars: u32, structurals: u32) -> u32 {
        match self {
            ColumnScope::WorkingSet {
                structurals: active,
                ..
            } => {
                let logicals = total_vars.saturating_sub(structurals);
                u32::try_from(active.len())
                    .unwrap_or(u32::MAX)
                    .saturating_add(logicals)
            }
            ColumnScope::All | ColumnScope::Mask(_) => total_vars,
        }
    }

    #[inline]
    pub(crate) fn candidate_var(self, pos: u32, structurals: u32) -> Option<slot::Var> {
        match self {
            ColumnScope::WorkingSet {
                structurals: active,
                ..
            } => {
                let active_len = u32::try_from(active.len()).unwrap_or(u32::MAX);
                if pos < active_len {
                    active.get(pos as usize).copied()
                } else {
                    Some(slot::Var::from_slot(
                        structurals.saturating_add(pos.saturating_sub(active_len)),
                    ))
                }
            }
            ColumnScope::All | ColumnScope::Mask(_) => Some(slot::Var::from_slot(pos)),
        }
    }
}
