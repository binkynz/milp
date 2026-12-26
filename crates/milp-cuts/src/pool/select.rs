//! Cutting-plane selection, efficacy and incumbent scoring, 64-bit orthogonal diversity
//! filtering, and two-pass numerical tightening.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, TU Berlin.
//! - Gerard Cornuéjols (2008). Valid inequalities for mixed integer linear programs. Mathematical
//!   Programming 112(1):3-44.

use milp_core::problem::{self, objective};
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};
use milp_model::kernel::cut;
use milp_model::policy;

use crate::{env, exact, pool, settings};

mod dedup;
mod pick;
mod score;

const ACTIVE_CUT_VIOL_TOL: f64 = 1e-6;
const INTEGRAL_SUPPORT_BONUS: f64 = 0.25;
const OBJ_PARALLELISM_BONUS: f64 = 0.15;
const INCUMBENT_NEARNESS_PENALTY: f64 = 0.20;
const MAX_SAFE_DYNAMISM: u128 = 1_000_000;
const NEAR_BEST_EFFICACY_RATIO: f64 = 0.95;
const NEAR_BEST_COSINE_BONUS: f64 = 0.05;
const NEAR_BEST_COSINE_CAP: f64 = 0.95;
const MIN_COSINE_THRESHOLD: f64 = 0.10;
const MAX_COSINE_THRESHOLD: f64 = 0.99;
const ACTIVE_CUT_NNZ_SOFT_MULT: usize = 8;
const ACTIVE_CUT_NNZ_SOFT_FLOOR: usize = 1_000_000;
const ACTIVE_CUT_NNZ_HARD_MULT: usize = 10;
const ACTIVE_CUT_NNZ_HARD_FLOOR: usize = 5_000_000;
const POOL_NNZ_CAP_MULT: usize = 2;
const POOL_NNZ_CAP_FLOOR: usize = 100_000;
const SOFT_CAP_ESCALATED_ORTHO: f64 = 0.66;
const SOFT_CAP_ORTHO_MULTIPLIER: f64 = 50.0;
const SOFT_CAP_DIVERSITY_TIE_WEIGHT: f64 = 1e-6;

const fn affine_cap(orig_nnz: usize, mult: usize, floor: usize) -> usize {
    orig_nnz.saturating_mul(mult).saturating_add(floor)
}

/// Returns the affine+floor soft active LP cut nonzero limit (`8 * orig_nnz + 1_000_000`).
#[must_use]
pub const fn active_cut_nnz_soft_cap(orig_nnz: usize) -> usize {
    affine_cap(
        orig_nnz,
        ACTIVE_CUT_NNZ_SOFT_MULT,
        ACTIVE_CUT_NNZ_SOFT_FLOOR,
    )
}

/// Returns the affine+floor hard active LP cut nonzero limit (`10 * orig_nnz + 5_000_000`).
#[must_use]
pub const fn active_cut_nnz_hard_cap(orig_nnz: usize) -> usize {
    affine_cap(
        orig_nnz,
        ACTIVE_CUT_NNZ_HARD_MULT,
        ACTIVE_CUT_NNZ_HARD_FLOOR,
    )
}

/// Returns the deterministic cut-pool nonzero cap (`2 * orig_nnz + 100_000`).
#[must_use]
pub const fn pool_nnz_cap(orig_nnz: usize) -> usize {
    affine_cap(orig_nnz, POOL_NNZ_CAP_MULT, POOL_NNZ_CAP_FLOOR)
}

/// Scope controlling whether [`pool::CutPool`] deduplication rejects candidates matching
/// [`pool::PoolEntryState::Dormant`] entries or only [`pool::PoolEntryState::ActiveInLp`] entries.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PoolDedupScope {
    /// Reject candidates present or dominated anywhere in `cut_pool`.
    #[default]
    AllEntries,
    /// Reject only candidates already [`pool::PoolEntryState::ActiveInLp`] (or strictly weaker than
    /// a `Dormant` entry), allowing equal dormant cuts to re-compete when re-separated.
    ActiveOnly,
}

/// Scored cut candidate paired with effective efficacy and canonical tie-breaker index.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SelectedCuts {
    /// Accepted cuts ordered by selection priority.
    pub accepted: Vec<cut::Cut>,
    /// Pooled candidates of [`SelectionRequest::pool_hits`] picked alongside `accepted`, ordered by
    /// selection priority.
    pub reactivated: Vec<row_origin::StampedPoolRef>,
    /// Valid cuts not admitted into `accepted` due to orthogonality or per-round LP budgets.
    pub unselected_valid: Vec<cut::Cut>,
    /// Superseded dormant pool slots tightened in place by newly separated cuts.
    pub replaced_pool_refs: Vec<(row_origin::RowRef, cut::Cut)>,
    /// Total nonzeros consumed across accepted and reactivated cuts.
    pub total_nnz: usize,
    /// Number of candidate cuts filtered out by efficacy, orthogonality, dynamism, or budgets.
    pub rejected_count: usize,
    /// Deterministic scan and orthogonality operations performed during selection.
    pub work_ops: u64,
}

/// Baseline problem and active LP dynamic-cut nonzero footprint for affine+floor guarding.
#[derive(Clone, Copy, Debug)]
pub struct ActiveLpFootprint {
    /// Baseline problem nonzero count.
    pub orig_nnz: usize,
    /// Current total nonzeros across active LP dynamic cuts.
    pub active_lp_nnz: usize,
    /// Soft active LP cut NNZ limit engaging escalated orthogonality re-culling.
    pub soft_cap: usize,
    /// Hard active LP cut NNZ limit blocking additional LP cut insertions.
    pub hard_cap: usize,
}

impl ActiveLpFootprint {
    /// Unbounded default footprint disabling soft/hard active-LP NNZ guards.
    pub const UNBOUNDED: Self = Self {
        orig_nnz: 0,
        active_lp_nnz: 0,
        soft_cap: usize::MAX,
        hard_cap: usize::MAX,
    };
}

/// Relaxation state borrowed during cut selection, scoring, and tightening.
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct SelectionRelaxation<'a> {
    /// Canonical formulation being separated.
    pub problem: &'a problem::Problem,
    /// Current exact column bound authorities.
    pub col_sides: &'a [exact::BoundSides],
    /// Current fractional LP primal point.
    pub point: &'a [f64],
    /// Optional known primal incumbent for near-incumbent scoring penalty.
    pub incumbent: Option<&'a [f64]>,
    /// Optional active lexicographic objective level for objective-parallelism scoring.
    pub level: Option<objective::LevelId>,
    /// Optional search-tree ancestry lineage governing validity joins during tightening.
    pub lineage: Option<&'a space_node::Lineage>,
    /// Optional search-tree node validity governing cuts tightened using non-global bounds.
    pub node_validity: Option<validity::Validity>,
}

/// Cut count, nonzero, and active-LP footprint budgets governing selection.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct SelectionBudgets {
    /// Remaining accepted cut count allowance.
    pub cuts_budget: usize,
    /// Remaining nonzero allowance across accepted cuts.
    pub nnz_budget: usize,
    /// Baseline and active LP nonzero footprint for affine+floor active-cut NNZ guarding.
    pub active_footprint: ActiveLpFootprint,
}

/// Relaxation and budget parameters bundled for [`select_cuts`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct SelectionRequest<'a> {
    /// Relaxation state, objective level, and optional lineage.
    pub relaxation: SelectionRelaxation<'a>,
    /// Active cutting-plane thresholds, dynamism limits, and tightening triggers.
    pub settings: &'a settings::CutSettings,
    /// Remaining cut count, nonzero, and active-LP footprint budgets.
    pub budgets: SelectionBudgets,
    /// Currently active LP cuts checked for deduplication and cross-round orthogonality.
    pub active_cuts: &'a [env::ActiveCutSnapshot<'a>],
    /// Optional cut pool checked to skip candidates already present in the pool.
    pub cut_pool: Option<&'a pool::CutPool>,
    /// Dormant entries of `cut_pool` competing with the new candidates for the same budgets.
    pub pool_hits: &'a [row_origin::StampedPoolRef],
    /// Scope controlling whether dormant pool entries suppress re-separated candidates.
    pub pool_dedup_scope: PoolDedupScope,
    /// Certification mode preventing silent relaxation during post-selection tightening.
    pub certified: policy::CertifiedMode,
}

impl<'a> SelectionRequest<'a> {
    /// Creates a [`SelectionRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::Problem,
        col_sides: &'a [exact::BoundSides],
        point: &'a [f64],
        incumbent: Option<&'a [f64]>,
        settings: &'a settings::CutSettings,
        cuts_budget: usize,
        nnz_budget: usize,
    ) -> Self {
        Self {
            relaxation: SelectionRelaxation {
                problem,
                col_sides,
                point,
                incumbent,
                level: None,
                lineage: None,
                node_validity: None,
            },
            settings,
            budgets: SelectionBudgets {
                cuts_budget,
                nnz_budget,
                active_footprint: ActiveLpFootprint::UNBOUNDED,
            },
            active_cuts: &[],
            cut_pool: None,
            pool_hits: &[],
            pool_dedup_scope: PoolDedupScope::AllEntries,
            certified: policy::CertifiedMode::Off,
        }
    }

    /// Configures certification mode enforced during post-selection tightening.
    #[must_use]
    pub const fn with_certified(mut self, certified: policy::CertifiedMode) -> Self {
        self.certified = certified;
        self
    }

    /// Attaches node ancestry lineage enforced during post-selection tightening.
    #[must_use]
    pub const fn with_lineage(mut self, lineage: Option<&'a space_node::Lineage>) -> Self {
        self.relaxation.lineage = lineage;
        self
    }

    /// Attaches node scope validity enforced when post-selection tightening consumes non-global
    /// column bounds.
    #[must_use]
    pub const fn with_node_validity(mut self, node_validity: Option<validity::Validity>) -> Self {
        self.relaxation.node_validity = node_validity;
        self
    }

    /// Configures whether [`pool::PoolEntryState::Dormant`] entries suppress re-separated
    /// candidates during pool deduplication.
    #[must_use]
    pub const fn with_pool_dedup_scope(mut self, scope: PoolDedupScope) -> Self {
        self.pool_dedup_scope = scope;
        self
    }

    /// Attaches baseline problem nonzeros and current active LP cut nonzeros to engage
    /// continuous affine+floor soft/hard active LP NNZ guarding.
    #[must_use]
    pub const fn with_active_lp_footprint(mut self, orig_nnz: usize, active_lp_nnz: usize) -> Self {
        self.budgets.active_footprint = ActiveLpFootprint {
            orig_nnz,
            active_lp_nnz,
            soft_cap: active_cut_nnz_soft_cap(orig_nnz),
            hard_cap: active_cut_nnz_hard_cap(orig_nnz),
        };
        self
    }

    /// Attaches active LP cuts for deduplication and cross-round orthogonality filtering.
    #[must_use]
    pub const fn with_active_cuts(mut self, active_cuts: &'a [env::ActiveCutSnapshot<'a>]) -> Self {
        self.active_cuts = active_cuts;
        self
    }

    /// Attaches a cut pool so candidates already stored in the pool are filtered out.
    #[must_use]
    pub const fn with_cut_pool(mut self, cut_pool: Option<&'a pool::CutPool>) -> Self {
        self.cut_pool = cut_pool;
        self
    }

    /// Enters dormant entries of the attached cut pool as candidates. Stale references are ignored.
    #[must_use]
    pub const fn with_pool_hits(mut self, hits: &'a [row_origin::StampedPoolRef]) -> Self {
        self.pool_hits = hits;
        self
    }

    /// Attaches the active lexicographic objective level for objective-parallelism scoring.
    #[must_use]
    pub const fn with_level(mut self, level: objective::LevelId) -> Self {
        self.relaxation.level = Some(level);
        self
    }
}

/// Filters and selects up to `req.budgets.cuts_budget` / `req.budgets.nnz_budget` mutually
/// orthogonal cuts from `candidates` and `req.pool_hits` in deterministic order.
#[must_use]
pub fn select_cuts(req: &SelectionRequest<'_>, candidates: Vec<cut::Cut>) -> SelectedCuts {
    pick::select_cuts_impl(req, candidates)
}

#[cfg(test)]
mod tests;
