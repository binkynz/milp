//! A hold lowering for tests that names a fixed support and lowers it at any value, because presolve must keep what a hold names whatever the value.

use milp_core::invariant;
use milp_core::model::{column, level, row};
use milp_core::space::hold;

// Names the same columns and rows at every level; holding at a value caps each column at the
// value's magnitude and each row's upper side at the value.
#[derive(Clone, Debug, Default)]
pub struct Holds {
    pub columns: Vec<column::Id>,
    pub rows: Vec<row::Id>,
}

impl hold::HoldLowering for Holds {
    fn hold(&self, _level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        Ok(hold::Effect::new(
            self.columns.iter().map(|id| (*id, value.abs())).collect(),
            self.rows.iter().map(|id| (*id, value)).collect(),
        ))
    }

    fn cap(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.hold(level, value)
    }

    fn support(&self, _level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
        (self.columns.clone(), self.rows.clone())
    }
}
