//! Exact cutting-plane separation, generation-stamped cut pool synchronization,
//! and deterministic cut scheduling for mixed-integer linear programming.
//!
//! Provides exact cutting-plane separation across all nine canonical families (`knapsack`, `mir`,
//! `clique`, `zerohalf`, `flow`, `strong_cg`, `gomory`, `implied`, `cglp`), exact `i128`
//! rounding/VUB arithmetic, generation-stamped [`CutPool`] delta synchronization, smooth `DetClock`
//! dual-bound ROI loop scheduling, and VIPR-ready derivation metadata on every emitted cut.

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod control;
pub mod env;
pub mod exact;
pub(crate) mod families;
pub mod pool;
pub mod separator;
pub mod settings;
pub(crate) mod vub;

pub use control::round::{CutRound, CutRoundInput, CutRoundOutcome, TableauInput};
pub use control::tree_policy::{TreeCutPolicy, TreeFamilyTracker};
pub use control::{CutLoopController, CutSchedulerState};
pub use families::gomory::TableauRowMapping;
pub use families::gomory::tableau::{TableauRowOrigin, TableauVar};
pub use pool::{CutPool, PoolEntry, PoolEntryState, WorkerCutRecord};
pub use separator::{
    CutError, CutPassBudget, CutPhase, CutSeparator, CutSink, SeparatorOutcome, SeparatorView,
};
pub use settings::CutSettings;
pub use vub::DerivedVubIndex;

/// Low-level separation hooks intended exclusively for integration and certification tests.
#[doc(hidden)]
pub mod test_support {
    use milp_model::kernel::cut;

    use crate::env;
    use crate::families::{gomory, mir};

    /// Runs a single canonical separator family directly over `(env, bases)`.
    #[must_use]
    pub fn separate_family(
        slot: cut::SeparatorSlot,
        env: &env::SeparationEnv<'_>,
        bases: &[env::BaseInequality],
    ) -> env::SeparationResult {
        let bases = env::BaseSlices::new(bases);
        match slot {
            cut::SeparatorSlot::Knapsack => crate::families::knapsack::separate(env, bases),
            cut::SeparatorSlot::Mir => crate::families::mir::separate(env, bases),
            cut::SeparatorSlot::Clique => crate::families::clique::separate(env, bases),
            cut::SeparatorSlot::ZeroHalf => crate::families::zerohalf::separate(env, bases),
            cut::SeparatorSlot::Flow => crate::families::flow::separate(env, bases),
            cut::SeparatorSlot::StrongCg => crate::families::strong_cg::separate(env, bases),
            cut::SeparatorSlot::Gomory => env::SeparationResult {
                cuts: Vec::new(),
                work: 0,
                status: env::SeparationStatus::Completed,
            },
            cut::SeparatorSlot::Implied => crate::families::implied::separate(env, bases),
            cut::SeparatorSlot::Cglp => crate::families::cglp::separate(env, bases),
        }
    }

    /// Runs session-backed Gomory mixed-integer separation over a live LP session.
    pub fn separate_gomory_session(
        session: &mut milp_model::lp_bridge::session::LpSession,
        mapping: &gomory::TableauRowMapping<'_>,
        env: &env::SeparationEnv<'_>,
    ) -> env::SeparationResult {
        gomory::separate_session(session, mapping, env)
    }

    /// Separates a single explicit Gomory tableau row with exact row-premise weights.
    #[must_use]
    pub fn separate_explicit_gomory_row(
        env: &env::SeparationEnv<'_>,
        basic_var: gomory::tableau::TableauVar,
        raw_rho: &[(gomory::tableau::TableauRowOrigin, f64)],
        col_statuses: &[Option<milp_model::lp_bridge::basis::BasisStatus>],
        row_statuses: &[Option<milp_model::lp_bridge::basis::BasisStatus>],
        active_cuts: &[env::ActiveCutSnapshot<'_>],
    ) -> Option<cut::Cut> {
        gomory::separate_explicit_row(
            env,
            basic_var,
            raw_rho,
            col_statuses,
            row_statuses,
            active_cuts,
        )
    }

    /// Collects candidate MIR rounding divisors from row coefficients.
    #[must_use]
    pub fn collect_mir_candidate_divisors(coeffs: &[i128], max_count: usize) -> Vec<i128> {
        mir::collect_candidate_divisors_from_coeffs(coeffs, max_count)
    }
}
