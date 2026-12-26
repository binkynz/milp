//! Two-phase candidate preparation, scoring, sorting, and orthogonal greedy cut selection.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::problem::column;
use milp_core::row_origin;
use milp_model::kernel::cut;

use super::super::obj as pool_obj;
use super::{dedup, score};
use crate::pool;

/// Contender for a place in the round.
enum Candidate<'a> {
    New(Box<cut::Cut>),
    Pooled(row_origin::StampedPoolRef, &'a cut::Cut),
}

impl Candidate<'_> {
    fn cut(&self) -> &cut::Cut {
        match self {
            Self::New(cut) => cut,
            Self::Pooled(_, cut) => cut,
        }
    }
}

struct PreparedEntry {
    score: f64,
    idx: usize,
    header: score::CutHeader,
    replaced: Option<row_origin::RowRef>,
    max_cos: Option<f64>,
}

struct EvalState<'a> {
    existing_by_digest: BTreeMap<u64, Vec<&'a cut::Cut>>,
    violated_active_cuts: Vec<score::ActiveCut<'a>>,
    obj_vec: Option<pool_obj::ObjectiveProjection>,
    col_count: usize,
    dot_scratch: score::DotScratch,
    rejected_count: usize,
    work_ops: u64,
}

/// Runs deduplication, optional tightening, scoring, deterministic ordering, and orthogonal
/// greedy selection for [`super::select_cuts`].
pub(super) fn select_cuts_impl(
    req: &super::SelectionRequest<'_>,
    candidates: Vec<cut::Cut>,
) -> super::SelectedCuts {
    let cuts_budget = req.budgets.cuts_budget;
    let nnz_budget = req.budgets.nnz_budget;
    let contenders = candidates.len().saturating_add(req.pool_hits.len());
    if cuts_budget == 0 || nnz_budget == 0 || contenders == 0 {
        return super::SelectedCuts {
            accepted: Vec::new(),
            reactivated: Vec::new(),
            unselected_valid: Vec::new(),
            replaced_pool_refs: Vec::new(),
            total_nnz: 0,
            rejected_count: contenders,
            work_ops: 0,
        };
    }

    let base_ortho =
        (f64::from(req.settings.policy.min_ortho_per_mille.get()) / 1_000.0).clamp(0.0, 1.0);
    let mut work_ops = 0_u64;
    let (existing_by_digest, violated_active_cuts) =
        dedup::build_active_index(req.active_cuts, req.relaxation.point, &mut work_ops);
    let obj_vec =
        pool_obj::objective_vector(req.relaxation.problem, req.relaxation.level, &mut work_ops);
    let mut state = EvalState {
        existing_by_digest,
        violated_active_cuts,
        obj_vec,
        col_count: req.relaxation.problem.columns().len(),
        dot_scratch: score::DotScratch::new(),
        rejected_count: 0,
        work_ops,
    };

    let mut candidates: Vec<Candidate<'_>> = candidates
        .into_iter()
        .map(|cut| Candidate::New(Box::new(cut)))
        .collect();
    let limits = Limits::new(req);
    let mut prepared = prepare_candidates(req, &limits, &mut candidates, &mut state);
    prepare_pool_hits(req, &limits, &mut candidates, &mut prepared, &mut state);
    prepared.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.header.support.cmp(&right.header.support))
            .then_with(|| left.header.digest.cmp(&right.header.digest))
            .then_with(|| left.idx.cmp(&right.idx))
    });

    greedy_select(req, candidates, prepared, base_ortho, &mut state)
}

/// Thresholds shared by every candidate of one selection.
struct Limits {
    max_dynamism: u128,
    min_efficacy: f64,
    soft_pressure: bool,
}

impl Limits {
    fn new(req: &super::SelectionRequest<'_>) -> Self {
        let cfg = req.settings;

        Self {
            max_dynamism: u128::from(cfg.mir.max_dynamism.max(1))
                .clamp(1, super::MAX_SAFE_DYNAMISM),
            min_efficacy: cfg
                .structural
                .min_efficacy
                .approximate()
                .max(cfg.knapsack.min_efficacy.approximate()),
            soft_pressure: req.budgets.active_footprint.active_lp_nnz
                >= req.budgets.active_footprint.soft_cap,
        }
    }
}

fn prepare_candidates(
    req: &super::SelectionRequest<'_>,
    limits: &Limits,
    candidates: &mut [Candidate<'_>],
    state: &mut EvalState<'_>,
) -> Vec<PreparedEntry> {
    let cfg = req.settings;
    let wide_dyn_guard = u128::from(cfg.policy.numeric.wide_dynamism_guard.get());
    let tighten_dyn_limit = wide_dyn_guard
        .min(u128::from(cfg.mir.max_dynamism.max(1)))
        .max(1);
    let tighten_trigger = cfg.policy.numeric.tighten_pass_trigger_coeff.get();

    let mut prepared: Vec<PreparedEntry> =
        Vec::with_capacity(candidates.len().saturating_add(req.pool_hits.len()));
    for (idx, candidate) in candidates.iter_mut().enumerate() {
        let Candidate::New(cand) = candidate else {
            continue;
        };
        state.work_ops = state.work_ops.saturating_add(1);
        let mut digest = cand.hash().digest;
        let mut replaced = match dedup::match_existing_or_pool(
            &state.existing_by_digest,
            req.cut_pool,
            req.pool_dedup_scope,
            cand,
            digest,
            &mut state.work_ops,
        ) {
            dedup::PoolLookup::Dominated => {
                state.rejected_count = state.rejected_count.saturating_add(1);
                continue;
            }
            dedup::PoolLookup::Unique { superseded_dormant } => superseded_dormant,
        };
        let mut stats = score::scan_term_stats(cand);
        if stats.max_abs >= tighten_trigger && stats.dynamism.is_none_or(|d| d > tighten_dyn_limit)
        {
            if let Some(repaired) = dedup::try_tighten_candidate(cand, req, tighten_dyn_limit) {
                **cand = repaired;
                digest = cand.hash().digest;
                stats = score::scan_term_stats(cand);
            }
            replaced = match dedup::match_existing_or_pool(
                &state.existing_by_digest,
                req.cut_pool,
                req.pool_dedup_scope,
                cand,
                digest,
                &mut state.work_ops,
            ) {
                dedup::PoolLookup::Dominated => {
                    state.rejected_count = state.rejected_count.saturating_add(1);
                    continue;
                }
                dedup::PoolLookup::Unique { superseded_dormant } => superseded_dormant,
            };
        }

        match evaluate(req, limits, idx, cand, &stats, state) {
            Some(entry) => prepared.push(PreparedEntry { replaced, ..entry }),
            None => state.rejected_count = state.rejected_count.saturating_add(1),
        }
    }

    prepared
}

/// Appends the live entries of [`super::SelectionRequest::pool_hits`] to `candidates`, except those
/// a prepared new cut already equals or dominates.
fn prepare_pool_hits<'a>(
    req: &super::SelectionRequest<'a>,
    limits: &Limits,
    candidates: &mut Vec<Candidate<'a>>,
    prepared: &mut Vec<PreparedEntry>,
    state: &mut EvalState<'_>,
) {
    let Some(cut_pool) = req.cut_pool.filter(|_| !req.pool_hits.is_empty()) else {
        return;
    };
    let mut new_by_digest: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for entry in prepared.iter() {
        new_by_digest
            .entry(entry.header.digest)
            .or_default()
            .push(entry.idx);
    }
    for &stamped in req.pool_hits {
        let Some(hit) = cut_pool
            .entry(stamped.row_ref)
            .filter(|entry| {
                entry.generation() == stamped.generation
                    && entry.state() == pool::PoolEntryState::Dormant
            })
            .map(pool::PoolEntry::cut)
        else {
            continue;
        };
        state.work_ops = state.work_ops.saturating_add(1);
        let stats = score::scan_term_stats(hit);
        let rivals = new_by_digest
            .get(&stats.header.digest)
            .map_or(&[][..], Vec::as_slice);
        let covered = rivals
            .iter()
            .filter_map(|&idx| candidates.get(idx))
            .map(Candidate::cut)
            .any(|new| {
                state.work_ops = state.work_ops.saturating_add(1);
                new.terms() == hit.terms()
                    && new.validity() == hit.validity()
                    && new.upper() <= hit.upper()
            });
        let entry = if covered {
            None
        } else {
            evaluate(req, limits, candidates.len(), hit, &stats, state)
        };
        match entry {
            Some(entry) => {
                prepared.push(entry);
                candidates.push(Candidate::Pooled(stamped, hit));
            }
            None => state.rejected_count = state.rejected_count.saturating_add(1),
        }
    }
}

/// Scores `cand` at the current point, or returns `None` when it fails the dynamism or efficacy
/// limits.
fn evaluate(
    req: &super::SelectionRequest<'_>,
    limits: &Limits,
    idx: usize,
    cand: &cut::Cut,
    stats: &score::TermStats,
    state: &mut EvalState<'_>,
) -> Option<PreparedEntry> {
    if stats.dynamism.is_none_or(|d| d > limits.max_dynamism) {
        return None;
    }
    let terms = cand.terms();
    let raw_eff =
        score::efficacy_with_norm(terms, cand.upper(), stats.header.norm, req.relaxation.point);
    if !raw_eff.is_finite() || raw_eff < limits.min_efficacy {
        return None;
    }

    let int_ratio = score::integer_support_ratio(terms, req.relaxation.problem);
    let obj_par = pool_obj::objective_parallelism(
        terms,
        stats.header.norm,
        state.obj_vec.as_ref(),
        &mut state.work_ops,
    );
    let inc_scale = score::incumbent_clearance_factor(
        terms,
        cand.upper(),
        stats.header.norm,
        req.relaxation.incumbent,
        &mut state.work_ops,
    );
    let mut score_val = raw_eff
        * (1.0
            + super::INTEGRAL_SUPPORT_BONUS * int_ratio
            + super::OBJ_PARALLELISM_BONUS * obj_par)
        * inc_scale;
    let max_cos = if limits.soft_pressure && !state.violated_active_cuts.is_empty() {
        let mc = score::max_cosine_against(
            terms,
            &stats.header,
            &state.violated_active_cuts,
            &mut state.dot_scratch,
            state.col_count,
            &mut state.work_ops,
        );
        if mc.is_finite() {
            score_val += super::SOFT_CAP_DIVERSITY_TIE_WEIGHT * (1.0 - mc).clamp(0.0, 1.0);
        }
        Some(mc)
    } else {
        None
    };

    Some(PreparedEntry {
        score: score_val,
        idx,
        header: stats.header,
        replaced: None,
        max_cos,
    })
}

/// Largest cosine a candidate may have with cuts already in the relaxation or the round.
struct SimilarityLimits {
    regular: f64,
    /// Applies from `near_best_score` on, when the best score is positive.
    near_best: f64,
    near_best_score: Option<f64>,
    /// Applies once the relaxation reaches its soft footprint cap.
    escalated: f64,
}

impl SimilarityLimits {
    fn new(base_ortho: f64, best_score: f64) -> Self {
        let cosine = |ortho: f64| {
            (1.0 - ortho).clamp(super::MIN_COSINE_THRESHOLD, super::MAX_COSINE_THRESHOLD)
        };
        let escalated_ortho = (super::SOFT_CAP_ORTHO_MULTIPLIER * base_ortho)
            .max(super::SOFT_CAP_ESCALATED_ORTHO)
            .clamp(0.0, 0.99);
        let regular = cosine(base_ortho);

        Self {
            regular,
            near_best: (regular + super::NEAR_BEST_COSINE_BONUS)
                .min(super::NEAR_BEST_COSINE_CAP)
                .max(regular),
            near_best_score: (best_score > 0.0)
                .then_some(super::NEAR_BEST_EFFICACY_RATIO * best_score),
            escalated: cosine(escalated_ortho),
        }
    }

    fn for_score(&self, score: f64, at_soft_cap: bool) -> f64 {
        if at_soft_cap {
            self.escalated
        } else if self.near_best_score.is_some_and(|least| score >= least) {
            self.near_best
        } else {
            self.regular
        }
    }
}

/// Cuts picked and passed over so far in one round.
struct Selection<'a> {
    picked: Vec<(Candidate<'a>, score::CutHeader)>,
    total_nnz: usize,
    unselected_valid: Vec<cut::Cut>,
    replaced_pool_refs: Vec<(row_origin::RowRef, cut::Cut)>,
    replaced_seen: BTreeSet<row_origin::RowRef>,
}

impl<'a> Selection<'a> {
    /// Whether another cut of `nnz` terms exceeds the round budgets or the hard footprint cap.
    fn is_full(&self, budgets: &super::SelectionBudgets, nnz: usize) -> bool {
        let footprint = &budgets.active_footprint;
        let total_nnz = self.total_nnz.saturating_add(nnz);

        self.picked.len() >= budgets.cuts_budget
            || (total_nnz > budgets.nnz_budget && !self.picked.is_empty())
            || footprint.active_lp_nnz.saturating_add(total_nnz) > footprint.hard_cap
    }

    /// Whether `cand` stays within `sim_limit` of every picked and every violated active cut.
    fn admits(
        &self,
        cand: &cut::Cut,
        entry: &PreparedEntry,
        sim_limit: f64,
        state: &mut EvalState<'_>,
    ) -> bool {
        let terms = cand.terms();
        let active_checks = if entry.max_cos.is_none() {
            state.violated_active_cuts.len()
        } else {
            0
        };
        state.dot_scratch.clear_loaded();
        if self.picked.len().saturating_add(active_checks) >= score::DENSE_SCRATCH_MIN_CHECKS {
            let _ = state.dot_scratch.load(terms, state.col_count);
        }
        let mut is_ortho = |other: &[(column::Id, i64)], header: &score::CutHeader| {
            score::is_ortho(
                terms,
                &entry.header,
                other,
                header,
                sim_limit,
                &state.dot_scratch,
                &mut state.work_ops,
            )
        };
        let admits_picked = self
            .picked
            .iter()
            .all(|(prev, header)| is_ortho(prev.cut().terms(), header));
        let admits_active = match entry.max_cos {
            Some(max_cos) => max_cos <= sim_limit,
            None => state
                .violated_active_cuts
                .iter()
                .all(|prev| is_ortho(prev.terms, &prev.header)),
        };
        state.dot_scratch.clear_loaded();

        admits_picked && admits_active
    }

    fn accept(&mut self, cand: Candidate<'a>, entry: &PreparedEntry) {
        self.note_replaced(entry.replaced, cand.cut());
        self.total_nnz = self.total_nnz.saturating_add(entry.header.support);
        self.picked.push((cand, entry.header));
    }

    /// Keeps a rejected new cut unless a picked one dominates it. A pool entry stays dormant.
    fn reject(&mut self, cand: Candidate<'a>, entry: &PreparedEntry) {
        let Candidate::New(cand) = cand else {
            return;
        };
        let is_dominated = self.picked.iter().any(|(prev, header)| {
            let prev = prev.cut();
            header.digest == entry.header.digest
                && header.support == entry.header.support
                && prev.terms() == cand.terms()
                && prev.validity() == cand.validity()
                && prev.upper() <= cand.upper()
        });
        if !is_dominated {
            self.note_replaced(entry.replaced, &cand);
            self.unselected_valid.push(*cand);
        }
    }

    fn note_replaced(&mut self, replaced: Option<row_origin::RowRef>, by: &cut::Cut) {
        if let Some(row_ref) = replaced
            && self.replaced_seen.insert(row_ref)
        {
            self.replaced_pool_refs.push((row_ref, by.clone()));
        }
    }
}

fn greedy_select(
    req: &super::SelectionRequest<'_>,
    candidates: Vec<Candidate<'_>>,
    prepared: Vec<PreparedEntry>,
    base_ortho: f64,
    state: &mut EvalState<'_>,
) -> super::SelectedCuts {
    let best_score = prepared.first().map_or(0.0, |entry| entry.score);
    let limits = SimilarityLimits::new(base_ortho, best_score);
    let footprint = &req.budgets.active_footprint;
    let mut cand_slots: Vec<Option<Candidate<'_>>> = candidates.into_iter().map(Some).collect();
    let mut selection = Selection {
        picked: Vec::with_capacity(req.budgets.cuts_budget.min(prepared.len())),
        total_nnz: 0,
        unselected_valid: Vec::new(),
        replaced_pool_refs: Vec::new(),
        replaced_seen: BTreeSet::new(),
    };
    for entry in prepared {
        let Some(cand) = cand_slots.get_mut(entry.idx).and_then(Option::take) else {
            continue;
        };
        let at_soft_cap =
            footprint.active_lp_nnz.saturating_add(selection.total_nnz) >= footprint.soft_cap;
        let sim_limit = limits.for_score(entry.score, at_soft_cap);
        if !selection.is_full(&req.budgets, entry.header.support)
            && selection.admits(cand.cut(), &entry, sim_limit, state)
        {
            selection.accept(cand, &entry);
        } else {
            state.rejected_count = state.rejected_count.saturating_add(1);
            selection.reject(cand, &entry);
        }
    }

    let mut accepted = Vec::with_capacity(selection.picked.len());
    let mut reactivated = Vec::new();
    for (candidate, _) in selection.picked {
        match candidate {
            Candidate::New(cut) => accepted.push(*cut),
            Candidate::Pooled(stamped, _) => reactivated.push(stamped),
        }
    }

    super::SelectedCuts {
        accepted,
        reactivated,
        unselected_valid: selection.unselected_valid,
        replaced_pool_refs: selection.replaced_pool_refs,
        total_nnz: selection.total_nnz,
        rejected_count: state.rejected_count,
        work_ops: state.work_ops,
    }
}
