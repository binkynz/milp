//! Cutting-plane separation, selection pool, generation-safe synchronization, and loop
//! controller.
//!
//! Provides exact cutting-plane separation across all nine canonical families (`knapsack`, `mir`,
//! `clique`, `zerohalf`, `flow`, `strong_cg`, `gomory`, `implied`, `cglp`), exact `i128`
//! rounding/VUB arithmetic, generation-stamped `CutPool` delta synchronization, smooth `DetClock`
//! dual-bound ROI loop scheduling, and VIPR-ready derivation metadata on every emitted cut.

pub mod cglp;
pub mod cglp_solve;
pub mod cglp_strengthen;
pub mod clique;
pub mod cut;
pub mod exact;
pub mod flow;
pub mod flow_extract;
pub(crate) mod flow_vub;
pub mod gomory;
pub mod gomory_tableau;
pub mod implied;
pub mod knapsack;
pub mod knapsack_gub;
pub mod mir;
pub mod mir_aggr;
pub mod pool;
mod pool_obj;
pub mod pool_select;
pub mod round;
pub mod scheduler;
pub mod separate;
pub mod separator;
pub mod settings;
pub mod strong_cg;
pub mod tree_policy;
pub mod zerohalf;

pub use separator::{
    CutError, CutPassBudget, CutPhase, CutSeparator, CutSink, SeparatorOutcome, SeparatorView,
};

use milp_model::policy;

/// Summary configuration binding cutting-plane separation to [`policy::CutsPolicy`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CutsContext {
    /// Active cutting-plane policy.
    pub policy: policy::CutsPolicy,
}
