//! Cross-subsystem runtime validation for [`MipPolicy`].

use super::{MipPolicy, PolicyError};

impl MipPolicy {
    /// Validates cross-subsystem policy invariants.
    pub fn validate(&self) -> Result<(), PolicyError> {
        self.lp_bridge.validate()?;
        self.branch.validate()?;
        self.heur.validate()?;
        self.search.validate()?;
        self.execution.validate()?;
        if self.search.cut_loop.oversize_pool_trigger.get() >= self.cuts.pool_capacity.get() {
            return Err(PolicyError::InconsistentRange {
                field: "cut_loop oversize_pool_trigger < cuts pool_capacity",
                min: u64::from(self.search.cut_loop.oversize_pool_trigger.get()),
                max: u64::from(self.cuts.pool_capacity.get().saturating_sub(1)),
            });
        }
        Ok(())
    }
}
