//! Multipliers paired with the complete reduced costs they give.

use milp_core::index;
use milp_exact::wide;

use crate::slot;

// Multipliers Y and every reduced cost R_j they give, both over 2^common. Only a finished pass over
// the columns hands one out, so nothing that reads reduced costs can be given those an earlier
// evaluation left behind.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EvaluatedPricing<'a> {
    pub(super) scaled: &'a index::Vec<slot::Row, i128>,
    pub(super) reduced: &'a index::Vec<slot::Var, wide::Wide>,
    pub(super) common: u16,
}

impl<'a> EvaluatedPricing<'a> {
    pub(crate) fn scaled(self) -> &'a index::Vec<slot::Row, i128> {
        self.scaled
    }

    pub(crate) fn reduced(self) -> &'a index::Vec<slot::Var, wide::Wide> {
        self.reduced
    }

    pub(crate) fn common(self) -> u16 {
        self.common
    }
}

// Y re-rounded onto a coarser grid with every R_j recomputed over it.
pub(crate) struct CoarserGrid {
    pub(super) scaled: index::Vec<slot::Row, i128>,
    pub(super) reduced: index::Vec<slot::Var, wide::Wide>,
    pub(super) exponent: u16,
}

impl CoarserGrid {
    pub(crate) fn pricing(&self) -> EvaluatedPricing<'_> {
        EvaluatedPricing {
            scaled: &self.scaled,
            reduced: &self.reduced,
            common: self.exponent,
        }
    }
}

// The last evaluation's pricing: as its last pass left it, or built anew where that pass kept it
// narrow or stopped early.
pub(crate) enum WholePricing<'a> {
    Kept(EvaluatedPricing<'a>),
    Rebuilt(CoarserGrid),
}

impl WholePricing<'_> {
    pub(crate) fn pricing(&self) -> EvaluatedPricing<'_> {
        match self {
            WholePricing::Kept(pricing) => *pricing,
            WholePricing::Rebuilt(grid) => grid.pricing(),
        }
    }
}
