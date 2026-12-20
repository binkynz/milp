//! Trait seam decoupling search-layer live-node diving dispatch from concrete worker internals.

use crate::branch::{self, worker};

/// Executes a bounded warm-basis guided dive on a live branch-and-bound node.
pub trait NodeDiveRunner {
    /// Runs a short `DetClock`-bounded guided dive using the runner's already-factored
    /// warm LP session and reversible bound trail, restoring both before returning.
    fn run_live_node_dive(
        &mut self,
        req: worker::LiveNodeDiveRequest<'_>,
    ) -> Result<worker::LiveNodeDiveResult, branch::BranchError>;
}

impl NodeDiveRunner for worker::WorkerState {
    fn run_live_node_dive(
        &mut self,
        req: worker::LiveNodeDiveRequest<'_>,
    ) -> Result<worker::LiveNodeDiveResult, branch::BranchError> {
        self.run_live_node_dive_core(req)
    }
}
