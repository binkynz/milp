//! Read-only primal view over live presolve rows and column bounds.

use milp_core::domain;

use crate::working;
use crate::working::row;

/// Read-only view passed to pure screening passes before commits.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Primal<'a> {
    pub(crate) working: &'a working::Working,
}

impl<'a> Primal<'a> {
    pub(crate) const fn new(working: &'a working::Working) -> Self {
        Self { working }
    }

    pub(crate) fn rows(&self) -> &[row::Row] {
        &self.working.matrix.rows
    }

    pub(crate) fn boxes(&self) -> &[domain::Bounds] {
        &self.working.columns.boxes
    }

    pub(crate) fn opens(&self) -> &[row::Open] {
        &self.working.columns.opens
    }
}
