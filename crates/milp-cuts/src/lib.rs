//! Exact, deterministic mixed-integer linear programming cutting-plane separation, persistent
//! `CutPool` management, and persistent cross-node `CutScheduler`.
//!
//! Provides nine exact cutting-plane separator families backed by `i128` linear-combination and
//! bound-relaxation arithmetic:
//!
//! 1. **Knapsack**: lifted 0-1 knapsack cover inequalities with exact DP up-lifting and down-lifting.
//! 2. **Mir**: complemented mixed-integer rounding (`c-MIR`) and LP-guided multi-row aggregation.
//! 3. **Clique**: conflict-graph clique and odd-cycle inequalities over [`milp_lp::structure::Structure`].
//! 4. **ZeroHalf**: `{0, 1/2}`-Chvátal-Gomory cuts via GF(2) parity elimination.
//! 5. **Flow**: lifted simple generalized flow cover inequalities over variable upper bounds.
//! 6. **StrongCg**: Letchford-Lodi strong Chvátal-Gomory cuts.
//! 7. **Gomory**: numerically safe Gomory mixed-integer tableau cuts via opaque [`milp_lp::node::NodeLp`] views.
//! 8. **Implied**: implied-bound, probing, and variable-upper-bound cuts.
//! 9. **Cglp**: localized lift-and-project disjunctive split cuts with cooperative cancellation.
//!
//! All underlying LP simplex engine types stay encapsulated inside `milp-cuts` and `milp-lp`, with
//! zero `milp_simplex` types exposed in the public API.
//!
//! # References
//!
//! - Ralph E. Gomory (1960). An algorithm for the mixed integer problem. Research Memorandum
//!   RM-2597, The RAND Corporation, Santa Monica.
//! - Manfred W. Padberg (1973). On the facial structure of set packing polyhedra. Mathematical
//!   Programming 5(1):199-215.
//! - Harlan Crowder, Ellis L. Johnson, Manfred Padberg (1983). Solving large-scale zero-one
//!   linear programming problems. Operations Research 31(5):803-834.
//! - Manfred W. Padberg, Tony J. Van Roy, Laurence A. Wolsey (1985). Valid linear inequalities
//!   for fixed charge problems. Operations Research 33(4):842-861.
//! - Egon Balas, Sebastián Ceria, Gérard Cornuéjols (1993). A lift-and-project cutting plane
//!   algorithm for mixed 0-1 programs. Mathematical Programming 58(1-3):295-324.
//! - Alberto Caprara, Matteo Fischetti (1996). {0,1/2}-Chvátal-Gomory cuts. Mathematical
//!   Programming 74(3):221-235.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1998). Lifted cover inequalities
//!   for 0-1 integer programs: computation. INFORMS Journal on Computing 10(4):427-437.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1999). Lifted flow cover
//!   inequalities for mixed 0-1 integer programs. Mathematical Programming 85(3):439-467.
//! - Alper Atamtürk, George L. Nemhauser, Martin W. P. Savelsbergh (2000). Conflict graphs in
//!   solving integer programming problems. European Journal of Operational Research 121(1):40-55.
//! - Hugues Marchand, Laurence A. Wolsey (2001). Aggregation and mixed integer rounding to solve
//!   MIPs. Operations Research 49(3):363-371.
//! - Adam N. Letchford, Andrea Lodi (2002). Strengthening Chvátal-Gomory cuts and Gomory
//!   fractional cuts. Operations Research Letters 30(2):74-82.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.
//! - William Cook, Sanjeeb Dash, Ricardo Fukasawa, Marcos Goycoolea (2009). Numerically safe
//!   Gomory mixed-integer cuts. INFORMS Journal on Computing 21(4):641-649.
//! - F. Wesselmann, U. H. Suhl (2012). Implementing cutting plane management and selection
//!   techniques. Technical report, University of Paderborn. Optimization Online 2012/12/3714.
//! - Leon Eifler, Ambros Gleixner (2024). Safe and verified Gomory mixed-integer cuts in a
//!   rational mixed-integer program framework. SIAM Journal on Optimization 34(1):742-763.

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctests {}

pub mod cut;
pub mod exact;
pub mod pool;
pub mod round;
pub mod scheduler;
mod scheduler_state;
pub mod separate;
pub mod settings;

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<cut::Cut>();
    assert_send_sync::<cut::CutProof>();
    assert_send_sync::<cut::CutError>();
    assert_send_sync::<cut::SeparatorSlot>();
    assert_send_sync::<pool::BaseSlotOverride>();
    assert_send_sync::<pool::CutPool>();
    assert_send_sync::<pool::LocalCutStore>();
    assert_send_sync::<pool::OverlayMergeOutcome>();
    assert_send_sync::<pool::PoolDelta>();
    assert_send_sync::<pool::PoolSelection>();
    assert_send_sync::<scheduler::CutScheduler>();
    assert_send_sync::<scheduler::WorkerCutSnapshot>();
    assert_send_sync::<separate::ModelContext<'_>>();
    assert_send_sync::<separate::RelaxationState<'_>>();
    assert_send_sync::<separate::SeparationScope<'_>>();
    assert_send_sync::<separate::PassControl<'_>>();
    assert_send_sync::<separate::SeparationEnv<'_>>();
    assert_send_sync::<round::CutRound>();
    assert_send_sync::<round::CutStats>();
    assert_send_sync::<round::RoundOutcome>();
    assert_send_sync::<settings::CutSettings>();
    assert_send_sync::<settings::FamilyMask>();
};
