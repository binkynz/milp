//! Cutting-plane selection, efficacy and incumbent scoring, 64-bit orthogonal diversity
//! filtering, and two-pass numerical tightening.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, TU Berlin.
//! - Gerard Cornuéjols (2008). Valid inequalities for mixed integer linear programs. Mathematical
//!   Programming 112(1):3-44.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::problem::{self, column, objective};
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};
use milp_model::kernel::cut;
use milp_model::policy;

use super::obj as pool_obj;
use crate::{env, exact, pool, settings};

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
    /// Valid cuts not admitted into `accepted` due to orthogonality or per-round LP budgets.
    pub unselected_valid: Vec<cut::Cut>,
    /// Superseded dormant pool slots tightened in place by newly separated cuts.
    pub replaced_pool_refs: Vec<(row_origin::RowRef, cut::Cut)>,
    /// Total nonzeros consumed across accepted cuts.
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

    /// Attaches the active lexicographic objective level for objective-parallelism scoring.
    #[must_use]
    pub const fn with_level(mut self, level: objective::LevelId) -> Self {
        self.relaxation.level = Some(level);
        self
    }
}

/// Filters and selects up to `req.budgets.cuts_budget` / `req.budgets.nnz_budget` mutually
/// orthogonal cuts from `candidates` in deterministic order.
#[must_use]
pub fn select_cuts(req: &SelectionRequest<'_>, candidates: Vec<cut::Cut>) -> SelectedCuts {
    let problem = req.relaxation.problem;
    let col_sides = req.relaxation.col_sides;
    let point = req.relaxation.point;
    let cfg = req.settings;
    let cuts_budget = req.budgets.cuts_budget;
    let nnz_budget = req.budgets.nnz_budget;
    if cuts_budget == 0 || nnz_budget == 0 || candidates.is_empty() {
        return SelectedCuts {
            accepted: Vec::new(),
            unselected_valid: Vec::new(),
            replaced_pool_refs: Vec::new(),
            total_nnz: 0,
            rejected_count: candidates.len(),
            work_ops: 0,
        };
    }

    let cfg_max_dyn = u128::from(cfg.mir.max_dynamism.max(1));
    let max_dyn = cfg_max_dyn.clamp(1, MAX_SAFE_DYNAMISM);
    let wide_dyn_guard = u128::from(cfg.policy.numeric.wide_dynamism_guard.get());
    let tighten_dyn_limit = wide_dyn_guard.min(cfg_max_dyn).max(1);
    let tighten_trigger = cfg.policy.numeric.tighten_pass_trigger_coeff.get();

    // Base efficacy and orthogonality thresholds (already LP-pressure adjusted by caller's DensityControl).
    let base_ortho = (f64::from(cfg.policy.min_ortho_per_mille.get()) / 1_000.0).clamp(0.0, 1.0);
    let eff_floor = cfg
        .structural
        .min_efficacy
        .approximate()
        .max(cfg.knapsack.min_efficacy.approximate());

    let mut work_ops = 0_u64;
    let mut existing_by_digest: BTreeMap<u64, Vec<&cut::Cut>> = BTreeMap::new();
    work_ops = work_ops.saturating_add(
        u64::try_from(req.active_cuts.len())
            .unwrap_or(0)
            .div_ceil(4),
    );
    for active in req.active_cuts {
        if let Some(c) = active.cut {
            existing_by_digest
                .entry(c.hash().digest)
                .or_default()
                .push(c);
        }
    }

    let violated_active_cuts: Vec<&cut::Cut> = req
        .active_cuts
        .iter()
        .filter_map(|active| {
            let prev = active.cut?;
            let eff = prev.efficacy(point);

            (eff.is_finite() && eff > ACTIVE_CUT_VIOL_TOL).then_some(prev)
        })
        .collect();
    let soft_pressure =
        req.budgets.active_footprint.active_lp_nnz >= req.budgets.active_footprint.soft_cap;

    let obj_vec = pool_obj::objective_vector(problem, req.relaxation.level, &mut work_ops);
    let mut prepared: Vec<Prepared> = Vec::with_capacity(candidates.len());
    let mut rejected_count = 0_usize;

    for (idx, mut cand) in candidates.into_iter().enumerate() {
        work_ops = work_ops.saturating_add(1);
        let mut replaced = match match_existing_or_pool(
            &existing_by_digest,
            req.cut_pool,
            req.pool_dedup_scope,
            &cand,
            &mut work_ops,
        ) {
            PoolLookup::Dominated => {
                rejected_count = rejected_count.saturating_add(1);
                continue;
            }
            PoolLookup::Unique { superseded_dormant } => superseded_dormant,
        };
        if cand.max_abs_coeff() >= tighten_trigger
            && cand.dynamism().is_none_or(|d| d > tighten_dyn_limit)
        {
            let proof = cand.proof().clone();
            let deriv_terms: Vec<(column::Id, i128)> = cand
                .terms()
                .iter()
                .map(|&(c, a)| (c, i128::from(a)))
                .collect();
            if let Some(deriv) = exact::Derivation::raw_exact(deriv_terms, i128::from(cand.upper()))
                && let Some(repaired) = deriv.build_cut_bounded_dynamism_with_fallback(
                    cand.slot(),
                    exact::FallbackContext {
                        problem,
                        bound_sides: col_sides,
                        lineage: req.relaxation.lineage,
                        node_validity: req.relaxation.node_validity,
                        certified: req.certified,
                    },
                    proof,
                    tighten_dyn_limit,
                    |_, _| None,
                )
            {
                cand = repaired;
            }
            replaced = match match_existing_or_pool(
                &existing_by_digest,
                req.cut_pool,
                req.pool_dedup_scope,
                &cand,
                &mut work_ops,
            ) {
                PoolLookup::Dominated => {
                    rejected_count = rejected_count.saturating_add(1);
                    continue;
                }
                PoolLookup::Unique { superseded_dormant } => superseded_dormant,
            };
        }

        if cand.dynamism().is_none_or(|d| d > max_dyn) {
            rejected_count = rejected_count.saturating_add(1);
            continue;
        }
        let raw_eff = cand.efficacy(point);
        if !raw_eff.is_finite() || raw_eff < eff_floor {
            rejected_count = rejected_count.saturating_add(1);
            continue;
        }

        let int_ratio = integer_support_ratio(&cand, problem);
        let obj_par = pool_obj::objective_parallelism(&cand, obj_vec.as_ref(), &mut work_ops);
        let inc_scale = incumbent_clearance_factor(&cand, req.relaxation.incumbent, &mut work_ops);
        let mut score = raw_eff
            * (1.0 + INTEGRAL_SUPPORT_BONUS * int_ratio + OBJ_PARALLELISM_BONUS * obj_par)
            * inc_scale;
        let max_cos = if soft_pressure && !violated_active_cuts.is_empty() {
            let mc = max_cosine_against(&cand, &violated_active_cuts, &mut work_ops);
            if mc.is_finite() {
                score += SOFT_CAP_DIVERSITY_TIE_WEIGHT * (1.0 - mc).clamp(0.0, 1.0);
            }
            Some(mc)
        } else {
            None
        };

        prepared.push((score, idx, cand, replaced, max_cos));
    }

    prepared.sort_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| left.2.support().cmp(&right.2.support()))
            .then_with(|| left.2.hash().digest.cmp(&right.2.hash().digest))
            .then_with(|| left.1.cmp(&right.1))
    });

    let mut accepted: Vec<cut::Cut> = Vec::new();
    let mut unselected_valid: Vec<cut::Cut> = Vec::new();
    let mut replaced_pool_refs: Vec<(row_origin::RowRef, cut::Cut)> = Vec::new();
    let mut replaced_seen: BTreeSet<row_origin::RowRef> = BTreeSet::new();
    let mut total_nnz = 0_usize;
    let best_score = prepared.first().map_or(0.0, |(score, _, _, _, _)| *score);
    let escalated_ortho = (SOFT_CAP_ORTHO_MULTIPLIER * base_ortho)
        .max(SOFT_CAP_ESCALATED_ORTHO)
        .clamp(0.0, 0.99);
    let max_sim = (1.0 - base_ortho).clamp(MIN_COSINE_THRESHOLD, MAX_COSINE_THRESHOLD);
    let escalated_max_sim =
        (1.0 - escalated_ortho).clamp(MIN_COSINE_THRESHOLD, MAX_COSINE_THRESHOLD);
    let near_best_max_sim = (max_sim + NEAR_BEST_COSINE_BONUS)
        .min(NEAR_BEST_COSINE_CAP)
        .max(max_sim);

    for (score, _, cand, replaced, max_cos) in prepared {
        let nnz = cand.support();
        let active_nnz_after = req
            .budgets
            .active_footprint
            .active_lp_nnz
            .saturating_add(total_nnz)
            .saturating_add(nnz);
        let at_soft_cap = req
            .budgets
            .active_footprint
            .active_lp_nnz
            .saturating_add(total_nnz)
            >= req.budgets.active_footprint.soft_cap;
        let exceeds_hard = active_nnz_after > req.budgets.active_footprint.hard_cap;
        let over_budget = accepted.len() >= cuts_budget
            || (total_nnz.saturating_add(nnz) > nnz_budget && !accepted.is_empty())
            || exceeds_hard;

        let orthogonal_ok = if over_budget {
            false
        } else {
            let sim_limit = if at_soft_cap {
                escalated_max_sim
            } else if best_score > 0.0 && score >= NEAR_BEST_EFFICACY_RATIO * best_score {
                near_best_max_sim
            } else {
                max_sim
            };
            let orthogonal_accepted = accepted
                .iter()
                .all(|prev| is_ortho(&cand, prev, sim_limit, &mut work_ops));
            let orthogonal_active = match max_cos {
                Some(mc) => mc <= sim_limit,
                None => violated_active_cuts
                    .iter()
                    .all(|&prev| is_ortho(&cand, prev, sim_limit, &mut work_ops)),
            };
            orthogonal_accepted && orthogonal_active
        };

        if !orthogonal_ok {
            rejected_count = rejected_count.saturating_add(1);
            let dominated_by_accepted = accepted.iter().any(|prev| {
                prev.terms() == cand.terms()
                    && prev.validity() == cand.validity()
                    && prev.upper() <= cand.upper()
            });
            if !dominated_by_accepted {
                if let Some(rref) = replaced
                    && replaced_seen.insert(rref)
                {
                    replaced_pool_refs.push((rref, cand.clone()));
                }
                unselected_valid.push(cand);
            }
            continue;
        }
        if let Some(rref) = replaced
            && replaced_seen.insert(rref)
        {
            replaced_pool_refs.push((rref, cand.clone()));
        }
        total_nnz = total_nnz.saturating_add(nnz);
        accepted.push(cand);
    }

    SelectedCuts {
        accepted,
        unselected_valid,
        replaced_pool_refs,
        total_nnz,
        rejected_count,
        work_ops,
    }
}

type Prepared = (
    f64,
    usize,
    cut::Cut,
    Option<row_origin::RowRef>,
    Option<f64>,
);

fn is_ortho(cand: &cut::Cut, prev: &cut::Cut, sim_limit: f64, work_ops: &mut u64) -> bool {
    // Fast 64-bit hash-mask pre-check skips dot-product entirely when column masks are disjoint.
    if (prev.hash().mask & cand.hash().mask) == 0 {
        return true;
    }
    *work_ops = work_ops.saturating_add(
        u64::try_from(prev.support().min(cand.support()).div_ceil(8).max(1)).unwrap_or(1),
    );
    cand.parallelism(prev) <= sim_limit
}

enum PoolLookup {
    Dominated,
    Unique {
        superseded_dormant: Option<row_origin::RowRef>,
    },
}

fn match_existing_or_pool(
    existing_by_digest: &BTreeMap<u64, Vec<&cut::Cut>>,
    cut_pool: Option<&pool::CutPool>,
    dedup_scope: PoolDedupScope,
    cand: &cut::Cut,
    work_ops: &mut u64,
) -> PoolLookup {
    if existing_by_digest
        .get(&cand.hash().digest)
        .is_some_and(|bucket| {
            bucket.iter().any(|existing| {
                *work_ops = work_ops.saturating_add(1);
                existing.terms() == cand.terms()
                    && existing.upper() <= cand.upper()
                    && existing.validity() == cand.validity()
            })
        })
    {
        return PoolLookup::Dominated;
    }

    let mut superseded_dormant = None;
    if let Some(pool_ref) = cut_pool {
        let digest = cand.hash().digest;
        for entry in pool_ref.entries_with_digest(digest) {
            if let Some(res) =
                inspect_pool_entry(entry, dedup_scope, cand, &mut superseded_dormant, work_ops)
            {
                return res;
            }
        }
    }

    PoolLookup::Unique { superseded_dormant }
}

fn inspect_pool_entry(
    entry: &pool::PoolEntry,
    dedup_scope: PoolDedupScope,
    cand: &cut::Cut,
    superseded_dormant: &mut Option<row_origin::RowRef>,
    work_ops: &mut u64,
) -> Option<PoolLookup> {
    *work_ops = work_ops.saturating_add(1);
    if entry.cut().terms() == cand.terms() && entry.cut().validity() == cand.validity() {
        if (entry.state() == pool::PoolEntryState::ActiveInLp
            || dedup_scope == PoolDedupScope::AllEntries)
            && entry.cut().upper() <= cand.upper()
        {
            return Some(PoolLookup::Dominated);
        }
        if cand.upper() < entry.cut().upper()
            && entry.state() == pool::PoolEntryState::Dormant
            && superseded_dormant.is_none()
        {
            *superseded_dormant = Some(entry.row_ref());
        }
    }
    None
}

fn fold_max_cosine(max_cos: f64, sim: f64) -> f64 {
    if !sim.is_finite() || !max_cos.is_finite() {
        f64::NAN
    } else if sim > max_cos {
        sim
    } else {
        max_cos
    }
}

fn max_cosine_against(cand: &cut::Cut, cuts: &[&cut::Cut], work_ops: &mut u64) -> f64 {
    let mut max_cos = 0.0_f64;
    for &prev in cuts {
        if (prev.hash().mask & cand.hash().mask) == 0 {
            continue;
        }
        *work_ops = work_ops.saturating_add(
            u64::try_from(prev.support().min(cand.support()).div_ceil(8).max(1)).unwrap_or(1),
        );
        max_cos = fold_max_cosine(max_cos, cand.parallelism(prev));
    }
    max_cos
}

fn integer_support_ratio(cut: &cut::Cut, problem: &problem::Problem) -> f64 {
    let int_count = cut
        .terms()
        .iter()
        .filter(|&&(col, _)| {
            problem
                .columns()
                .get(col)
                .is_some_and(|c| c.integrality() == column::Integrality::Integer)
        })
        .count();

    (int_count as f64) / (cut.terms().len().max(1) as f64)
}

fn incumbent_clearance_factor(
    cut: &cut::Cut,
    incumbent: Option<&[f64]>,
    work_ops: &mut u64,
) -> f64 {
    let Some(inc) = incumbent else {
        return 1.0;
    };
    *work_ops =
        work_ops.saturating_add(u64::try_from(cut.support().div_ceil(8).max(1)).unwrap_or(1));
    let norm = cut.norm();
    if !norm.is_finite() || norm <= 0.0 {
        return 1.0;
    }
    let inc_act: f64 = cut
        .terms()
        .iter()
        .map(|&(col, coeff)| (coeff as f64) * inc.get(col.slot()).copied().unwrap_or(0.0))
        .sum();
    let inc_slack = (cut.upper() as f64) - inc_act;
    if !inc_slack.is_finite() {
        return 1.0;
    }
    let dist = (inc_slack / norm).max(0.0);

    1.0 - INCUMBENT_NEARNESS_PENALTY / (1.0 + dist)
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_model::kernel::{cut, cut_proof};
    use milp_model::policy;

    use crate::{exact, pool::select as pool_select, settings};

    #[test]
    fn selection_is_invariant_to_column_dimension_and_prices_objective_scan() {
        let mut cfg = settings::CutSettings::from_policy(policy::CutsPolicy::default());
        cfg.policy.min_ortho_per_mille = policy::PerMille::const_clamped(500);

        let run_with_cols = |n_cols: usize| {
            let mut b = builder::Builder::new();
            let mut xs = Vec::with_capacity(n_cols);
            for _ in 0..n_cols {
                xs.push(b.add_integer(0, 10).expect("x"));
            }
            let x0 = *xs.first().expect("x0");
            let x1 = *xs.get(1).expect("x1");
            let x2 = *xs.get(2).expect("x2");
            let r0 = b
                .add_linear_domain(
                    vec![(x0, 1), (x1, 1), (x2, 1)],
                    domain::Range::AtMost(10),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .expect("r0");
            b.add_level(
                objective::Sense::Minimize,
                [(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let col_sides = exact::read_col_bound_sides(&prob);
            let mut point = vec![0.0_f64; n_cols];
            if let Some(p) = point.get_mut(0) {
                *p = 1.0;
            }
            if let Some(p) = point.get_mut(1) {
                *p = 1.0;
            }
            if let Some(p) = point.get_mut(2) {
                *p = 1.0;
            }
            let proof = cut_proof::CutProof {
                validity: prob.validity(),
                evidence: cut_proof::ProofEvidence::Combined(cut_proof::CombinedProof {
                    rows: vec![(
                        cut_proof::RowPremise::problem(r0, domain::Side::Upper, 1, 10),
                        1,
                    )],
                    columns: Vec::new(),
                    divisor: 1,
                    round: cut_proof::RoundMode::Exact,
                }),
            };
            let c1 = cut::Cut::new(
                cut::SeparatorSlot::Mir,
                vec![(x0, 10), (x1, 10)],
                10,
                proof.clone(),
            )
            .expect("c1");
            // Cosine similarity between c1=(10,10,0) and c2=(6,0,10) is 60 / (sqrt(200)*sqrt(136)) ~ 0.364 < 0.50.
            let c2 = cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x0, 6), (x2, 10)], 6, proof)
                .expect("c2");
            pool_select::select_cuts(
                &pool_select::SelectionRequest::new(
                    &prob, &col_sides, &point, None, &cfg, 16, 1_024,
                ),
                vec![c1, c2],
            )
        };

        let small = run_with_cols(100);
        let mid = run_with_cols(8_001);
        let wide = run_with_cols(16_000);
        assert_eq!(small.accepted.len(), 2);
        assert_eq!(mid.accepted.len(), 2);
        assert_eq!(wide.accepted.len(), 2);
        assert!(wide.work_ops >= 3);
    }

    #[test]
    fn incumbent_clearance_penalizes_tight_near_incumbent_cuts() {
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 1), (x1, 1)],
                domain::Range::AtMost(10),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let cfg = settings::CutSettings::from_policy(policy::CutsPolicy::default());
        let proof = cut_proof::CutProof {
            validity: prob.validity(),
            evidence: cut_proof::ProofEvidence::Combined(cut_proof::CombinedProof {
                rows: vec![(
                    cut_proof::RowPremise::problem(r0, domain::Side::Upper, 1, 10),
                    1,
                )],
                columns: Vec::new(),
                divisor: 1,
                round: cut_proof::RoundMode::Exact,
            }),
        };

        // Both cuts have identical efficacy (0.5) at `point = [2.5, 2.5]`, `int_ratio = 1.0`,
        // and `obj_parallelism = 1/sqrt(2)`, but `near_inc` is tight at `incumbent = [2.0, 0.0]`
        // whereas `clear_inc` has slack 2.0 at `incumbent`.
        let near_inc = cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x0, 1)], 2, proof.clone())
            .expect("near_inc");
        let clear_inc =
            cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x1, 1)], 2, proof).expect("clear_inc");
        let point = [2.5_f64, 2.5_f64];
        let incumbent = [2.0_f64, 0.0_f64];

        // With `cuts_budget = 1` and incumbent provided, `clear_inc` must outrank `near_inc`.
        let selected = pool_select::select_cuts(
            &pool_select::SelectionRequest::new(
                &prob,
                &col_sides,
                &point,
                Some(&incumbent),
                &cfg,
                1,
                1_024,
            ),
            vec![near_inc, clear_inc],
        );
        assert_eq!(selected.accepted.len(), 1);
        assert_eq!(
            selected.accepted.first().and_then(|c| c.terms().first()),
            Some(&(x1, 1))
        );
    }

    #[test]
    fn default_ortho_accepts_near_best_cuts_and_preserves_high_coeff_cuts_within_dynamism_cap() {
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 100).expect("x0");
        let x1 = b.add_integer(0, 100).expect("x1");
        let x2 = b.add_integer(0, 100).expect("x2");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 20_000), (x1, 400), (x2, 1)],
                domain::Range::AtMost(20_000),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(x0, 1), (x1, 1), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let point = [1.5_f64, 0.5_f64, 0.5_f64];
        let cfg = settings::CutSettings::from_policy(policy::CutsPolicy::default());
        let proof = cut_proof::CutProof {
            validity: prob.validity(),
            evidence: cut_proof::ProofEvidence::Combined(cut_proof::CombinedProof {
                rows: vec![(
                    cut_proof::RowPremise::problem(r0, domain::Side::Upper, 1, 20_000),
                    1,
                )],
                columns: Vec::new(),
                divisor: 1,
                round: cut_proof::RoundMode::Exact,
            }),
        };

        // Cut with max_abs_coeff = 20_000 >= 10_000 and dynamism = 20_000 <= 100_000 must NOT be crushed to 1_000.
        let high_coeff = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(x0, 20_000), (x1, 400)],
            18_000,
            proof.clone(),
        )
        .expect("high_coeff");
        // Second cut with cosine similarity ~0.530 and near-best efficacy (>= 0.95 * best) must be
        // accepted under default min_ortho_per_mille = 100 (max_sim = 0.90, near-best = 0.95).
        let near_best = cut::Cut::new(
            cut::SeparatorSlot::Flow,
            vec![(x0, 10_000), (x2, 16_000)],
            11_600,
            proof.clone(),
        )
        .expect("near_best");
        // Third cut with cosine similarity ~0.999 (> 0.95) must be rejected for diversity.
        let too_parallel = cut::Cut::new(
            cut::SeparatorSlot::Knapsack,
            vec![(x0, 10_000), (x1, 500), (x2, 100)],
            11_500,
            proof,
        )
        .expect("too_parallel");

        let selected = pool_select::select_cuts(
            &pool_select::SelectionRequest::new(&prob, &col_sides, &point, None, &cfg, 16, 1_024),
            vec![high_coeff, near_best, too_parallel],
        );
        assert_eq!(selected.accepted.len(), 2);
        assert_eq!(selected.rejected_count, 1);
        assert!(
            selected
                .accepted
                .iter()
                .any(|c| c.max_abs_coeff() == 20_000)
        );
    }

    #[test]
    fn filters_active_and_pooled_duplicates_enforces_cross_round_ortho_and_dynamism_cap() {
        use milp_core::problem::column;
        use milp_core::row_origin;

        use crate::pool;

        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 100).expect("x0");
        let x1 = b
            .add_column(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Free,
                    column::Integrality::Integer,
                )
                .expect("x1_col"),
            )
            .expect("x1");
        let x2 = b.add_continuous(0, 100).expect("x2");
        let c3 = b.add_continuous(0, 1_000_000_000).expect("c3");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 1), (x1, 1), (x2, 1), (c3, 1)],
                domain::Range::AtMost(100),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(x0, 1), (x1, 1), (x2, 1), (c3, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let point = [0.6_f64, 0.6_f64, 0.6_f64, 0.6_f64];
        let cfg = settings::CutSettings::from_policy(policy::CutsPolicy::default());
        let proof = cut_proof::CutProof {
            validity: prob.validity(),
            evidence: cut_proof::ProofEvidence::Combined(cut_proof::CombinedProof {
                rows: vec![(
                    cut_proof::RowPremise::problem(r0, domain::Side::Upper, 1, 100),
                    1,
                )],
                columns: Vec::new(),
                divisor: 1,
                round: cut_proof::RoundMode::Exact,
            }),
        };

        let pooled_cut = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(x0, 1), (x1, 1)],
            1,
            proof.clone(),
        )
        .expect("pooled");
        let mut cpool = pool::CutPool::with_capacity(16);
        let sref = cpool.insert(pooled_cut.clone()).expect("insert");

        let active_cut =
            cut::Cut::new(cut::SeparatorSlot::Flow, vec![(x2, 100)], 50, proof.clone())
                .expect("active");
        let active_snaps = [crate::env::ActiveCutSnapshot::new(
            row_origin::RowRef::Pool(row_origin::PoolRef::new(99)),
            Some(&active_cut),
            Some(active_cut.proof()),
            active_cut.validity(),
        )];
        let _ = sref;

        // Parallel to `active_cut` on `x2` (cos > 0.99) -> rejected by cross-round orthogonality.
        let parallel_to_active = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(x2, 100), (x0, 1)],
            50,
            proof.clone(),
        )
        .expect("parallel_to_active");

        // Integer-only cut vs continuous-only cut of equal efficacy -> integer cut scores 1.25x higher.
        let int_cut = cut::Cut::new(
            cut::SeparatorSlot::Knapsack,
            vec![(x0, 1)],
            0,
            proof.clone(),
        )
        .expect("int_cut");

        // Over-dynamism cut (dynamism = 10_000_000 > 1_000_000) must be rejected cleanly,
        // while a cut within 1_000_000 is accepted behind `int_cut`.
        let too_wide_dyn_cut = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(x1, 1), (c3, 10_000_000)],
            1_000_000,
            proof.clone(),
        )
        .expect("too_wide_dyn_cut");
        let safe_dyn_cut = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(x1, 1), (c3, 1_000_000)],
            100_000,
            proof,
        )
        .expect("safe_dyn_cut");

        let req =
            pool_select::SelectionRequest::new(&prob, &col_sides, &point, None, &cfg, 16, 1_024)
                .with_active_cuts(&active_snaps)
                .with_cut_pool(Some(&cpool));
        let selected = pool_select::select_cuts(
            &req,
            vec![
                pooled_cut,
                parallel_to_active,
                too_wide_dyn_cut,
                safe_dyn_cut,
                int_cut,
            ],
        );

        assert_eq!(selected.accepted.len(), 2);
        assert_eq!(selected.rejected_count, 3);
        // Integral score boost puts `int_cut` first ahead of `safe_dyn_cut`.
        assert_eq!(selected.accepted.first().map(|c| c.support()), Some(1));
        assert_eq!(
            selected.accepted.get(1).and_then(cut::Cut::dynamism),
            Some(1_000_000)
        );
    }

    #[test]
    fn satisfied_active_cut_does_not_block_tighter_parallel_cut_while_violated_active_cut_does() {
        use milp_core::row_origin;

        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 1), (x1, 1)],
                domain::Range::AtMost(10),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let cfg = settings::CutSettings::from_policy(policy::CutsPolicy::default());
        let proof = cut_proof::CutProof {
            validity: prob.validity(),
            evidence: cut_proof::ProofEvidence::Combined(cut_proof::CombinedProof {
                rows: vec![(
                    cut_proof::RowPremise::problem(r0, domain::Side::Upper, 1, 10),
                    1,
                )],
                columns: Vec::new(),
                divisor: 1,
                round: cut_proof::RoundMode::Exact,
            }),
        };

        // Round-0 cut `x0 + x1 <= 2`, which is satisfied at `[1.0, 1.0]` (`efficacy == 0.0`)
        // and still violated at `[1.5, 1.5]` (`efficacy > 1e-6`).
        let active_cut = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(x0, 1), (x1, 1)],
            2,
            proof.clone(),
        )
        .expect("active_cut");
        let active_snaps = [crate::env::ActiveCutSnapshot::new(
            row_origin::RowRef::Pool(row_origin::PoolRef::new(7)),
            Some(&active_cut),
            Some(active_cut.proof()),
            active_cut.validity(),
        )];

        // Tighter parallel cut `x0 + x1 <= 1` (`cos == 1.0`, dominates `x0 + x1 <= 2`).
        let tighter_parallel =
            cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x0, 1), (x1, 1)], 1, proof)
                .expect("tighter_parallel");

        // Case 1: satisfied active cut (`efficacy == 0.0 <= 1e-6`) must NOT block the tighter cut.
        let satisfied_point = [1.0_f64, 1.0_f64];
        let req_satisfied = pool_select::SelectionRequest::new(
            &prob,
            &col_sides,
            &satisfied_point,
            None,
            &cfg,
            16,
            1_024,
        )
        .with_active_cuts(&active_snaps);
        let selected_satisfied =
            pool_select::select_cuts(&req_satisfied, vec![tighter_parallel.clone()]);
        assert_eq!(selected_satisfied.accepted.len(), 1);
        assert_eq!(selected_satisfied.rejected_count, 0);

        // Case 2: still-violated active cut (`efficacy > 1e-6`) MUST block the parallel cut.
        let violated_point = [1.5_f64, 1.5_f64];
        let req_violated = pool_select::SelectionRequest::new(
            &prob,
            &col_sides,
            &violated_point,
            None,
            &cfg,
            16,
            1_024,
        )
        .with_active_cuts(&active_snaps);
        let selected_violated = pool_select::select_cuts(&req_violated, vec![tighter_parallel]);
        assert!(selected_violated.accepted.is_empty());
        assert_eq!(selected_violated.rejected_count, 1);
    }

    #[test]
    fn affine_nnz_cap_prevents_blowup_continuously_without_shape_cliffs() {
        // Sweep (orig_rows, orig_nnz) across (50, 200), (500, 5_000), (2_000, 20_000) and verify
        // continuous affine+floor active LP cut bounds, escalated orthogonality near soft cap,
        // unselected_valid retention, and in-place replacement of superseded dormant pool entries.
        let ladder = [
            (50_usize, 200_usize),
            (500_usize, 5_000_usize),
            (2_000_usize, 20_000_usize),
        ];
        for (_orig_rows, orig_nnz) in ladder {
            let soft_cap = pool_select::active_cut_nnz_soft_cap(orig_nnz);
            let hard_cap = pool_select::active_cut_nnz_hard_cap(orig_nnz);
            assert_eq!(soft_cap, 8 * orig_nnz + 1_000_000);
            assert_eq!(hard_cap, 10 * orig_nnz + 5_000_000);

            let mut b = builder::Builder::new();
            let n_cols = 40_usize;
            let mut vars = Vec::with_capacity(n_cols);
            for _ in 0..n_cols {
                vars.push(b.add_integer(0, 10).expect("x"));
            }
            let r0 = b
                .add_linear_domain(
                    vars.iter().map(|&c| (c, 1_i64)).collect(),
                    domain::Range::AtMost(20),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .expect("r0");
            b.add_level(
                objective::Sense::Minimize,
                vec![(*vars.first().expect("v0"), 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let col_sides = exact::read_col_bound_sides(&prob);
            let point = vec![2.0_f64; n_cols];
            let cfg = settings::CutSettings::from_policy(policy::CutsPolicy::default());
            let proof = cut_proof::CutProof {
                validity: prob.validity(),
                evidence: cut_proof::ProofEvidence::Combined(cut_proof::CombinedProof {
                    rows: vec![(
                        cut_proof::RowPremise::problem(r0, domain::Side::Upper, 1, 20),
                        1,
                    )],
                    columns: Vec::new(),
                    divisor: 1,
                    round: cut_proof::RoundMode::Exact,
                }),
            };

            // Seed one Dormant cut in the pool that will be tightened in place by candidate 0.
            let mut cpool = crate::pool::CutPool::with_capacity(32);
            let dormant_terms: Vec<(milp_core::problem::column::Id, i64)> =
                vars.iter().take(10).map(|&c| (c, 1_i64)).collect();
            let weak_dormant = cut::Cut::new(
                cut::SeparatorSlot::Mir,
                dormant_terms.clone(),
                15,
                proof.clone(),
            )
            .expect("weak");
            let dormant_sref = cpool.insert(weak_dormant).expect("ins");

            // Candidate 0 tightens weak_dormant (upper 15 -> 10).
            let tighter = cut::Cut::new(cut::SeparatorSlot::Mir, dormant_terms, 10, proof.clone())
                .expect("tighter");
            // Candidate 1 is orthogonal (disjoint variables) and valid.
            let orth_terms: Vec<(milp_core::problem::column::Id, i64)> =
                vars.iter().skip(10).take(10).map(|&c| (c, 1_i64)).collect();
            let orth_cut = cut::Cut::new(cut::SeparatorSlot::Flow, orth_terms, 10, proof.clone())
                .expect("orth");
            // Candidate 2 is semi-parallel to Candidate 0 (shares 8/10 vars -> cos = 0.80):
            // allowed at base_ortho=0.10 (max_sim=0.90), rejected under soft-cap escalated ortho
            // max(0.66, 50 * 0.10) = 0.99? Wait: cos=0.80 > 0.34, so rejected cleanly!
            let semi_terms: Vec<(milp_core::problem::column::Id, i64)> = vars
                .iter()
                .take(8)
                .chain(vars.iter().skip(20).take(2))
                .map(|&c| (c, 1_i64))
                .collect();
            let semi_cut =
                cut::Cut::new(cut::SeparatorSlot::Knapsack, semi_terms, 10, proof).expect("semi");

            // 1. At active_lp_nnz = soft_cap (escalated ortho >= 0.66 -> max_sim <= 0.34),
            // semi_cut (cos ~0.80) moves to unselected_valid while orth_cut (cos=0) is accepted.
            let req_soft = pool_select::SelectionRequest::new(
                &prob, &col_sides, &point, None, &cfg, 16, 1_024,
            )
            .with_cut_pool(Some(&cpool))
            .with_active_lp_footprint(orig_nnz, soft_cap);
            let sel_soft = pool_select::select_cuts(
                &req_soft,
                vec![tighter.clone(), orth_cut.clone(), semi_cut.clone()],
            );
            assert_eq!(sel_soft.accepted.len(), 2);
            assert_eq!(sel_soft.unselected_valid.len(), 1);
            assert!(
                sel_soft
                    .replaced_pool_refs
                    .iter()
                    .any(|(rref, _)| *rref == dormant_sref.row_ref),
                "tighter cut must supersede dormant pool entry for update_in_place"
            );
            assert!(soft_cap + sel_soft.total_nnz <= hard_cap);

            // 2. Near hard_cap (only 12 NNZ headroom left): at most 1 10-NNZ cut enters accepted,
            // remaining valid cuts stay in unselected_valid, and total NNZ strictly obeys hard_cap.
            let near_hard = hard_cap.saturating_sub(12);
            let req_hard = pool_select::SelectionRequest::new(
                &prob, &col_sides, &point, None, &cfg, 16, 1_024,
            )
            .with_active_lp_footprint(orig_nnz, near_hard);
            let sel_hard =
                pool_select::select_cuts(&req_hard, vec![tighter, orth_cut.clone(), semi_cut]);
            assert!(near_hard + sel_hard.total_nnz <= hard_cap);
            assert_eq!(sel_hard.accepted.len(), 1);
            assert!(!sel_hard.unselected_valid.is_empty());

            // 3. Dormant identical cuts block candidates under AllEntries, but re-compete under ActiveOnly.
            let mut active_pool = crate::pool::CutPool::with_capacity(16);
            let dormant_dup = active_pool.insert(orth_cut.clone()).expect("dup");
            let req_all = pool_select::SelectionRequest::new(
                &prob, &col_sides, &point, None, &cfg, 16, 1_024,
            )
            .with_cut_pool(Some(&active_pool))
            .with_pool_dedup_scope(pool_select::PoolDedupScope::AllEntries);
            assert!(
                pool_select::select_cuts(&req_all, vec![orth_cut.clone()])
                    .accepted
                    .is_empty()
            );

            let req_active_only = pool_select::SelectionRequest::new(
                &prob, &col_sides, &point, None, &cfg, 16, 1_024,
            )
            .with_cut_pool(Some(&active_pool))
            .with_pool_dedup_scope(pool_select::PoolDedupScope::ActiveOnly);
            assert_eq!(
                pool_select::select_cuts(&req_active_only, vec![orth_cut.clone()])
                    .accepted
                    .len(),
                1
            );

            active_pool.mark_active(dormant_dup.row_ref);
            let req_active_after = pool_select::SelectionRequest::new(
                &prob, &col_sides, &point, None, &cfg, 16, 1_024,
            )
            .with_cut_pool(Some(&active_pool))
            .with_pool_dedup_scope(pool_select::PoolDedupScope::ActiveOnly);
            assert!(
                pool_select::select_cuts(&req_active_after, vec![orth_cut])
                    .accepted
                    .is_empty()
            );
        }
    }

    #[test]
    fn vipr_mode_never_relaxes_and_active_only_supersedes_dormant() {
        use milp_model::kernel::{cut_proof, structure};

        let mut b = builder::Builder::new();
        let x = b.add_integer(0, 100).expect("x");
        let y = b.add_continuous(0, 100).expect("y");
        let r0 = b
            .add_linear_domain(
                vec![(x, 100_000), (y, 1)],
                domain::Range::AtMost(100_001),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let mut cfg = settings::CutSettings::default();
        cfg.policy.numeric.tighten_pass_trigger_coeff = policy::PositiveU64::const_new(1_000);
        cfg.policy.numeric.wide_dynamism_guard = policy::PositiveU64::const_new(16);
        let proof = cut_proof::CutProof::combined(
            prob.validity(),
            cut_proof::CombinedProof::new(
                vec![(
                    cut_proof::RowPremise::problem(r0, domain::Side::Upper, 1, 100_001),
                    1,
                )],
                Vec::new(),
                1,
                cut_proof::RoundMode::Exact,
            ),
        );
        let wide_cut = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(x, 100_000), (y, 1)],
            100_001,
            proof.clone(),
        )
        .expect("wide cut");
        let point = [2.0_f64, 0.0_f64];
        let vipr_req =
            pool_select::SelectionRequest::new(&prob, &col_sides, &point, None, &cfg, 8, 1_024)
                .with_certified(policy::CertifiedMode::Vipr);
        let vipr_sel = pool_select::select_cuts(&vipr_req, vec![wide_cut]);
        for c in &vipr_sel.accepted {
            assert!(
                !matches!(c.proof().evidence, cut_proof::ProofEvidence::Relaxed(_)),
                "VIPR mode must never relax a cut during selection tightening"
            );
        }

        // ActiveOnly must still detect and mark strictly weaker dormant pool entries as replaced.
        let mut pool = crate::pool::CutPool::with_capacity(8);
        let weaker =
            cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x, 1)], 5, proof.clone()).expect("weak");
        let dormant_entry = pool.insert(weaker).expect("insert dormant");
        assert_eq!(
            pool.entry(dormant_entry.row_ref).map(|e| e.state()),
            Some(crate::pool::PoolEntryState::Dormant)
        );
        let tighter =
            cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x, 1)], 3, proof).expect("tight");
        let _ = structure::Structure::new();
        let pt_tight = [4.0_f64, 0.0_f64];
        let req =
            pool_select::SelectionRequest::new(&prob, &col_sides, &pt_tight, None, &cfg, 8, 1_024)
                .with_cut_pool(Some(&pool))
                .with_pool_dedup_scope(pool_select::PoolDedupScope::ActiveOnly);
        let sel = pool_select::select_cuts(&req, vec![tighter]);
        assert_eq!(sel.accepted.len(), 1);
        assert_eq!(sel.replaced_pool_refs.len(), 1);
        assert_eq!(
            sel.replaced_pool_refs.first().map(|(r, _)| *r),
            Some(dormant_entry.row_ref)
        );
    }

    #[test]
    fn select_cuts_tightening_with_local_bound_never_leaks_global_validity() {
        use milp_core::space::{node as space_node, validity};
        use milp_model::kernel::cut_proof;

        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let r0 = b
            .add_linear_domain(
                vec![(x1, 65_536), (x0, 1)],
                domain::Range::AtMost(65_536),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");

        // Node-local bound tightens x0 from global [0, 10] to local [1, 10].
        let mut local_sides = exact::read_col_bound_sides(&prob);
        if let Some(slot) = local_sides.get_mut(x0.slot()) {
            *slot = exact::BoundSides::new(
                domain::Bounds::new(1, 10).expect("local x0 bounds"),
                exact::SideAuthority::Exact,
                exact::SideAuthority::Exact,
            );
        }
        let root_id = space_node::NodeId::new(0, 0);
        let child_id = space_node::NodeId::new(0, 1);
        let local_val = validity::Validity::below(child_id);
        let root_lin = space_node::Lineage::root(root_id);
        let lineage = space_node::Lineage::below(&root_lin, child_id);

        let mut cfg = settings::CutSettings::default();
        cfg.policy.numeric.tighten_pass_trigger_coeff = policy::PositiveU64::const_new(1_000);
        cfg.policy.numeric.wide_dynamism_guard = policy::PositiveU64::const_new(16);
        let proof = cut_proof::CutProof::combined(
            prob.validity(),
            cut_proof::CombinedProof::new(
                vec![(
                    cut_proof::RowPremise::problem(r0, domain::Side::Upper, 1, 65_536),
                    1,
                )],
                Vec::new(),
                1,
                cut_proof::RoundMode::Exact,
            ),
        );
        // Global cut: 65_536*x1 + x0 <= 65_536 (dynamism = 65_536 > 16).
        // With local x0 >= 1, power-of-two coarsening eliminates x0 and rounds the RHS down,
        // yielding an inequality that cuts off the globally feasible point (x0 = 0, x1 = 1).
        let wide_cut = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(x1, 65_536), (x0, 1)],
            65_536,
            proof,
        )
        .expect("wide cut");
        let eval_at_global_feasible = |c: &cut::Cut| -> i128 {
            c.terms()
                .iter()
                .map(|&(col, coeff)| {
                    let val = if col == x1 { 1_i128 } else { 0_i128 };
                    i128::from(coeff) * val
                })
                .sum()
        };
        assert!(eval_at_global_feasible(&wide_cut) <= i128::from(wide_cut.upper()));
        let point = [1.0_f64, 2.0_f64];

        // (a) With node_validity = Some(local_val), tightened cut is downgraded to local_val
        // and genuinely cuts off the globally feasible point (x0 = 0, x1 = 1).
        let local_req =
            pool_select::SelectionRequest::new(&prob, &local_sides, &point, None, &cfg, 8, 1_024)
                .with_lineage(Some(&lineage))
                .with_node_validity(Some(local_val));
        let local_sel = pool_select::select_cuts(&local_req, vec![wide_cut.clone()]);
        assert_eq!(local_sel.accepted.len(), 1);
        let tightened = local_sel.accepted.first().expect("tightened");
        assert_eq!(tightened.validity(), local_val);
        assert_ne!(tightened.validity().region(), validity::Region::Global);
        assert!(
            eval_at_global_feasible(tightened) > i128::from(tightened.upper()),
            "tightened cut must cut off globally feasible point (x0=0, x1=1)"
        );

        // (b) Without node_validity, tightening refuses to use local x0 >= 1 on a Global cut
        // and leaves the candidate untouched (still globally valid).
        let no_val_req =
            pool_select::SelectionRequest::new(&prob, &local_sides, &point, None, &cfg, 8, 1_024);
        let no_val_sel = pool_select::select_cuts(&no_val_req, vec![wide_cut.clone()]);
        assert_eq!(no_val_sel.accepted.len(), 1);
        let kept = no_val_sel.accepted.first().expect("kept untightened");
        assert_eq!(kept.terms(), wide_cut.terms());
        assert_eq!(kept.upper(), wide_cut.upper());
        assert_eq!(kept.validity(), prob.validity());

        // (c) With root-level scoped validity (e.g. root reduced-cost / level fixings), tightening
        // narrows an AllLevels proof to the root's Reach while preserving Region::Global.
        let root_level_val =
            objective::View::new(objective::LevelId::new(0), objective::Position::Last).at_cutoff();
        let root_val_req =
            pool_select::SelectionRequest::new(&prob, &local_sides, &point, None, &cfg, 8, 1_024)
                .with_node_validity(Some(root_level_val));
        let root_val_sel = pool_select::select_cuts(&root_val_req, vec![wide_cut]);
        assert_eq!(root_val_sel.accepted.len(), 1);
        let tightened_root = root_val_sel.accepted.first().expect("tightened root");
        assert_eq!(tightened_root.validity(), root_level_val);
    }

    #[test]
    fn soft_pressure_caches_active_cosine_and_preserves_non_finite_rejection() {
        use milp_core::row_origin;

        // Non-finite cosines must poison the cached max to NaN so `max_cos <= sim_limit` rejects.
        assert!(super::fold_max_cosine(0.25, f64::NAN).is_nan());
        assert!(super::fold_max_cosine(0.25, f64::INFINITY).is_nan());
        assert!(super::fold_max_cosine(0.25, f64::NEG_INFINITY).is_nan());
        assert!(super::fold_max_cosine(f64::NAN, 0.1).is_nan());
        let nan_within_limit = super::fold_max_cosine(0.25, f64::NAN) <= 0.99;
        assert!(!nan_within_limit);
        assert_eq!(super::fold_max_cosine(0.25, 0.6), 0.6);
        assert_eq!(super::fold_max_cosine(0.6, 0.25), 0.6);

        let mut b = builder::Builder::new();
        let x0 = b.add_integer(-10, 10).expect("x0");
        let x1 = b.add_integer(-10, 10).expect("x1");
        let x2 = b.add_integer(-10, 10).expect("x2");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 1), (x1, 1), (x2, 1)],
                domain::Range::AtMost(10),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let cfg = settings::CutSettings::from_policy(policy::CutsPolicy::default());
        let proof = cut_proof::CutProof {
            validity: prob.validity(),
            evidence: cut_proof::ProofEvidence::Combined(cut_proof::CombinedProof {
                rows: vec![(
                    cut_proof::RowPremise::problem(r0, domain::Side::Upper, 1, 10),
                    1,
                )],
                columns: Vec::new(),
                divisor: 1,
                round: cut_proof::RoundMode::Exact,
            }),
        };

        // Violated active cut `x0 + x1 <= 0` at `point = [4.0, 0.0, 4.0]`.
        let active_cut = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(x0, 1), (x1, 1)],
            0,
            proof.clone(),
        )
        .expect("active");
        let active_snaps = [crate::env::ActiveCutSnapshot::new(
            row_origin::RowRef::Pool(row_origin::PoolRef::new(11)),
            Some(&active_cut),
            Some(active_cut.proof()),
            active_cut.validity(),
        )];
        let point = [4.0_f64, 0.0_f64, 4.0_f64];

        // Orthogonal boundary cut with overlapping hash mask (`x0 - x1 <= 0`, cos == 0.0).
        let orth_cut = cut::Cut::new(
            cut::SeparatorSlot::Flow,
            vec![(x0, 1), (x1, -1)],
            0,
            proof.clone(),
        )
        .expect("orth");
        // Near-parallel cut (`x0 + x2 <= 0`, cos == 0.5): accepted at default max_sim (0.90),
        // rejected at soft-pressure escalated_max_sim (<= 0.34).
        let near_parallel = cut::Cut::new(
            cut::SeparatorSlot::Knapsack,
            vec![(x0, 1), (x2, 1)],
            0,
            proof,
        )
        .expect("near_parallel");
        assert!((active_cut.parallelism(&orth_cut) - 0.0).abs() <= 1e-12);
        assert!((active_cut.parallelism(&near_parallel) - 0.5).abs() <= 1e-12);

        let orig_nnz = 3_usize;
        let soft_cap = pool_select::active_cut_nnz_soft_cap(orig_nnz);
        let req_normal =
            pool_select::SelectionRequest::new(&prob, &col_sides, &point, None, &cfg, 8, 1_024)
                .with_active_cuts(&active_snaps);
        let req_soft =
            pool_select::SelectionRequest::new(&prob, &col_sides, &point, None, &cfg, 8, 1_024)
                .with_active_cuts(&active_snaps)
                .with_active_lp_footprint(orig_nnz, soft_cap);

        // Single orthogonal cut with overlapping mask: caching eliminates the duplicate scan,
        // so soft-pressure `work_ops` equals non-soft `work_ops` exactly.
        let orth_normal = pool_select::select_cuts(&req_normal, vec![orth_cut.clone()]);
        let orth_soft = pool_select::select_cuts(&req_soft, vec![orth_cut.clone()]);
        assert_eq!(orth_normal.accepted.len(), 1);
        assert_eq!(orth_soft.accepted.len(), 1);
        assert_eq!(orth_soft.work_ops, orth_normal.work_ops);

        // Combined candidates: near-parallel cut is accepted normally, rejected under soft cap,
        // while orthogonal boundary cut is accepted in both cases with no duplicate active scan.
        let both_normal =
            pool_select::select_cuts(&req_normal, vec![orth_cut.clone(), near_parallel.clone()]);
        let both_soft = pool_select::select_cuts(&req_soft, vec![orth_cut, near_parallel]);
        assert_eq!(both_normal.accepted.len(), 2);
        assert_eq!(both_normal.rejected_count, 0);
        assert_eq!(both_soft.accepted.len(), 1);
        assert_eq!(both_soft.rejected_count, 1);
        assert_eq!(both_soft.unselected_valid.len(), 1);
        // Caching avoids any second scan against `violated_active_cuts`; moreover, rejecting
        // `near_parallel` first keeps `accepted` empty when checking `orth_cut`.
        assert!(both_soft.work_ops < both_normal.work_ops);
    }
}
