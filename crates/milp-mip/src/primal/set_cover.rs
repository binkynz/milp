//! Balas-Carrera Lagrangian constructive heuristic for set-covering and set-partitioning
//! models.
//!
//! Detects pure-binary covering/partitioning constraints as well as VUB-projected covering
//! surrogates over assignment and single-binary capacity rows, constructs feasible covers via
//! incremental greedy cost-per-uncovered-row scoring (`c_j / |uncovered(j)|`) with canonical
//! tie-breaking, prunes redundant selections via `O(nnz log n)` descending-cost 1-drop passes,
//! and refines reduced costs across bounded deterministic Lagrangian subgradient and core-cost
//! perturbation rounds. All produced candidates are delegated to the caller's exact
//! [`crate::node::candidate::CandidateEvaluator`] for completion and certification.
//!
//! # References
//!
//! - Egon Balas, Maria C. Carrera (1996). A dynamic subgradient-based branch-and-bound procedure
//!   for set covering. Operations Research 44(6):875-890.
//! - Alberto Caprara, Matteo Fischetti, Paolo Toth (1999). A heuristic method for the set covering
//!   problem. Operations Research 47(5):730-743.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem, row};
use milp_core::space::point;
use milp_core::{clock, domain};
use milp_lp::{propagation, structure};

use crate::node::candidate;
use crate::primal::{self, interval_sweep, rounding};

const MIN_COVER_ROWS: usize = 4;
const MIN_COVER_BINARIES: usize = 16;
const MAX_SUBGRADIENT_STEPS: usize = 48;
const GREEDY_EVERY_STEPS: usize = 8;
const MAX_GREEDY_RUNS: usize = 8;
const MAX_PERTURB_ROUNDS: usize = 4;
const MAX_CANDIDATES: usize = 4;

/// Balas-Carrera Lagrangian constructive heuristic for set-covering and set-partitioning models.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SetCover;

/// Request parameters for [`SetCover::run`] and [`SetCover::run_candidates`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct SetCoverRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Level-filtered structural store supplying VUBs and constraint locks.
    pub structure: &'a structure::Structure,
    /// Active lexicographic objective level.
    pub active_level: level::Id,
    /// Active variable bounds.
    pub bounds: &'a [domain::Bounds],
    /// Optional LP relaxation primal values for tie-breaking and non-cover rounding.
    pub relaxed: Option<&'a [f64]>,
    /// Optional per-row LP dual multipliers indexed by `row::Id::slot()`.
    pub duals: Option<&'a [f64]>,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> SetCoverRequest<'a> {
    /// Creates a [`SetCoverRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        structure: &'a structure::Structure,
        active_level: level::Id,
        bounds: &'a [domain::Bounds],
    ) -> Self {
        Self {
            problem,
            structure,
            active_level,
            bounds,
            relaxed: None,
            duals: None,
            cancel: None,
        }
    }

    /// Attaches optional LP primal values and row dual multipliers.
    #[must_use]
    pub const fn with_guidance(
        mut self,
        relaxed: Option<&'a [f64]>,
        duals: Option<&'a [f64]>,
    ) -> Self {
        self.relaxed = relaxed;
        self.duals = duals;
        self
    }

    /// Attaches a cooperative cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a AtomicBool>) -> Self {
        self.cancel = cancel;
        self
    }
}

/// Result returned by [`SetCover::run_candidates`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SetCoverOutcome {
    /// Produced one or more ranked candidate points ready for exact verification.
    Candidates(Vec<candidate::CandidatePoint>),
    /// Problem lacked substantial covering or partitioning structure.
    NotApplicable,
    /// Halted early on cooperative cancellation.
    Cancelled,
    /// Problem had covering structure, but no valid cover was found within the work frame.
    NoPoint,
}

impl SetCover {
    /// Creates a [`SetCover`] heuristic driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Returns `true` when `problem` exhibits substantial set-covering or set-partitioning
    /// binary structure.
    #[must_use]
    pub fn has_cover_structure(
        problem: &problem::MipProblem,
        structure_store: &structure::Structure,
        active_level: level::Id,
        bounds: &[domain::Bounds],
    ) -> bool {
        let base_boxes = primal::active_bounds_vec(problem, bounds);
        let mut dummy_clock =
            clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut frame = dummy_clock.push_frame(u64::MAX / 2);

        CoverModel::extract(
            problem,
            structure_store,
            active_level,
            &base_boxes,
            &mut frame,
            None,
        )
        .is_some()
    }

    /// Executes the Balas-Carrera set-cover heuristic and returns the highest-ranked candidate.
    pub fn run(
        &self,
        req: &SetCoverRequest<'_>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> primal::LpFreeOutcome {
        match self.run_candidates(req, rng, frame) {
            SetCoverOutcome::Candidates(mut cands) => cands
                .drain(..)
                .next()
                .map_or(primal::LpFreeOutcome::NoPoint, |c| {
                    primal::LpFreeOutcome::Candidate(c)
                }),
            SetCoverOutcome::Cancelled => primal::LpFreeOutcome::Cancelled,
            SetCoverOutcome::NotApplicable | SetCoverOutcome::NoPoint => {
                primal::LpFreeOutcome::NoPoint
            }
        }
    }

    /// Executes the Balas-Carrera set-cover heuristic and returns up to `MAX_CANDIDATES` distinct
    /// ranked candidates ready for exact completion and certification.
    pub fn run_candidates(
        &self,
        req: &SetCoverRequest<'_>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> SetCoverOutcome {
        if clock::CancelToken::flag_cancelled(req.cancel) {
            return SetCoverOutcome::Cancelled;
        }
        if frame.is_expired() {
            return SetCoverOutcome::NoPoint;
        }

        let base_boxes = primal::active_bounds_vec(req.problem, req.bounds);
        let Some(model) = CoverModel::extract(
            req.problem,
            req.structure,
            req.active_level,
            &base_boxes,
            frame,
            req.cancel,
        ) else {
            return if clock::CancelToken::flag_cancelled(req.cancel) {
                SetCoverOutcome::Cancelled
            } else {
                SetCoverOutcome::NotApplicable
            };
        };

        if frame.is_expired() {
            return SetCoverOutcome::NoPoint;
        }

        let costs = primal::level_costs(req.problem, req.active_level);
        let orig_costs: Vec<f64> = model
            .cover_cols
            .iter()
            .map(|&col_id| {
                costs
                    .get(col_id.slot())
                    .copied()
                    .unwrap_or(0)
                    .to_f64()
                    .unwrap_or(0.0)
            })
            .collect();

        let covers = run_lagrangian_cover_search(&model, &orig_costs, req.duals, rng, frame, req);
        if clock::CancelToken::flag_cancelled(req.cancel) {
            return SetCoverOutcome::Cancelled;
        }

        let mut out = Vec::with_capacity(covers.len().min(MAX_CANDIDATES));
        for sol in covers {
            if frame.is_expired() || clock::CancelToken::flag_cancelled(req.cancel) {
                break;
            }
            if let Some(cand) =
                finalize_cover_candidate(req, &model, &base_boxes, &costs, &sol.selected, frame)
            {
                out.push(cand);
                if out.len() >= MAX_CANDIDATES {
                    break;
                }
            }
        }

        if clock::CancelToken::flag_cancelled(req.cancel) {
            SetCoverOutcome::Cancelled
        } else if out.is_empty() {
            SetCoverOutcome::NoPoint
        } else {
            SetCoverOutcome::Candidates(out)
        }
    }
}

struct CoverRowSpec {
    terms: Vec<(usize, i64)>,
    rhs: i64,
    orig_row: Option<row::Id>,
    dual_sign: i8,
}

struct PackRowSpec {
    terms: Vec<(usize, i64)>,
    cap: i64,
    orig_row: Option<row::Id>,
    dual_sign: i8,
}

struct DemandRowInfo {
    terms: Vec<(usize, i64)>,
    rhs: i64,
}

struct CapRowInfo {
    bin_col_slot: usize,
    bin_cap: i64,
    rhs_offset: i64,
    terms: Vec<(usize, i64)>,
}

struct RawConstraintRow {
    terms: Vec<(usize, i64)>,
    rhs: i64,
    orig_row: Option<row::Id>,
    dual_sign: i8,
}

struct CoverModel {
    cover_cols: Vec<column::Id>,
    col_to_local: Vec<Option<usize>>,
    cover_rows: Vec<CoverRowSpec>,
    pack_rows: Vec<PackRowSpec>,
    col_cover_rows: Vec<Vec<(usize, i64)>>,
    col_pack_rows: Vec<Vec<(usize, i64)>>,
}

impl CoverModel {
    fn extract(
        problem: &problem::MipProblem,
        structure_store: &structure::Structure,
        active_level: level::Id,
        base_boxes: &[domain::Bounds],
        frame: &mut clock::ClockFrame<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Option<Self> {
        let ncols = problem.columns().len();
        let mut is_unfixed_bin = vec![false; ncols];
        let mut free_bins = 0_usize;
        for (col_id, col_def) in problem.columns().iter() {
            if col_def.integrality() != column::Integrality::Integer {
                continue;
            }
            let Some(&b) = base_boxes.get(col_id.slot()) else {
                continue;
            };
            if !b.is_fixed() && b.lower() == 0 && b.upper() == 1 {
                if let Some(slot) = is_unfixed_bin.get_mut(col_id.slot()) {
                    *slot = true;
                }
                free_bins = free_bins.saturating_add(1);
            }
        }
        if free_bins < MIN_COVER_BINARIES {
            return None;
        }

        let mut vub_of: Vec<Option<(usize, i128, i128)>> = vec![None; ncols];
        for (col_id, _) in problem.columns().iter() {
            if let Some(vub) = structure_store.vubs.of(col_id, active_level, None)
                && vub.factor > 0
                && is_unfixed_bin
                    .get(vub.binary.slot())
                    .copied()
                    .unwrap_or(false)
                && let Some(slot) = vub_of.get_mut(col_id.slot())
            {
                *slot = Some((vub.binary.slot(), vub.factor, vub.offset));
            }
        }

        // First scan: pick up unpresolved 2-var VUBs if `structure_store.vubs` lacks them.
        let mut active_non_vub_rows = 0_usize;
        for (_, r_def) in problem.rows().iter() {
            if frame.is_expired() || clock::CancelToken::flag_cancelled(cancel) {
                return None;
            }
            let mut unfixed = Vec::new();
            let (mut lo_eff, mut hi_eff) = (
                r_def.bounds().0.map(i128::from),
                r_def.bounds().1.map(i128::from),
            );
            let mut overflowed = false;
            for &(col, coeff) in r_def.terms() {
                if coeff == 0 {
                    continue;
                }
                let Some(&b) = base_boxes.get(col.slot()) else {
                    continue;
                };
                if b.is_fixed() {
                    let Some(prod) = i128::from(coeff).checked_mul(i128::from(b.lower())) else {
                        overflowed = true;
                        break;
                    };
                    lo_eff = lo_eff.and_then(|l| l.checked_sub(prod));
                    hi_eff = hi_eff.and_then(|h| h.checked_sub(prod));
                } else {
                    unfixed.push((col.slot(), i128::from(coeff)));
                }
            }
            if overflowed {
                continue;
            }
            let is_two_vub = if let [(s0, a0), (s1, a1)] = unfixed.as_slice() {
                let b0 = is_unfixed_bin.get(*s0).copied().unwrap_or(false);
                let b1 = is_unfixed_bin.get(*s1).copied().unwrap_or(false);
                if b0 != b1 {
                    let ((bin_s, a_bin), (var_s, a_var)) = if b0 {
                        ((*s0, *a0), (*s1, *a1))
                    } else {
                        ((*s1, *a1), (*s0, *a0))
                    };
                    let upper_rhs = if a_var > 0 { hi_eff } else { lo_eff };
                    if let Some(rhs) = upper_rhs
                        && rhs % a_var == 0
                        && a_bin % a_var == 0
                        && let (Some(factor), Some(offset)) = (
                            a_bin.checked_neg().and_then(|n| n.checked_div(a_var)),
                            rhs.checked_div(a_var),
                        )
                        && factor > 0
                    {
                        if let Some(vslot) = vub_of.get_mut(var_s)
                            && vslot.is_none()
                        {
                            *vslot = Some((bin_s, factor, offset));
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };
            if !is_two_vub && !unfixed.is_empty() {
                active_non_vub_rows = active_non_vub_rows.saturating_add(1);
            }
            frame.record(clock::CounterFamily::Scan, 1);
        }

        let mut raw_covers: Vec<RawConstraintRow> = Vec::new();
        let mut raw_packs: Vec<RawConstraintRow> = Vec::new();
        let mut demand_infos: Vec<DemandRowInfo> = Vec::new();
        let mut cap_infos: Vec<CapRowInfo> = Vec::new();
        let mut x_cap_count = vec![0_u32; ncols];
        let mut x_demand_count = vec![0_u32; ncols];
        let mut x_cap_coeff: Vec<Option<(usize, i64)>> = vec![None; ncols];

        for (r_id, r_def) in problem.rows().iter() {
            if frame.is_expired() || clock::CancelToken::flag_cancelled(cancel) {
                return None;
            }
            let (mut lo_eff, mut hi_eff) = (
                r_def.bounds().0.map(i128::from),
                r_def.bounds().1.map(i128::from),
            );
            let mut unfixed: Vec<(usize, i64)> = Vec::new();
            let mut all_bins = true;
            let mut overflowed = false;
            for &(col, coeff) in r_def.terms() {
                if coeff == 0 {
                    continue;
                }
                let Some(&b) = base_boxes.get(col.slot()) else {
                    continue;
                };
                if b.is_fixed() {
                    let Some(prod) = i128::from(coeff).checked_mul(i128::from(b.lower())) else {
                        overflowed = true;
                        break;
                    };
                    lo_eff = lo_eff.and_then(|l| l.checked_sub(prod));
                    hi_eff = hi_eff.and_then(|h| h.checked_sub(prod));
                } else {
                    if !is_unfixed_bin.get(col.slot()).copied().unwrap_or(false) {
                        all_bins = false;
                    }
                    unfixed.push((col.slot(), coeff));
                }
            }
            frame.record(
                clock::CounterFamily::Scan,
                u64::try_from(r_def.terms().len()).unwrap_or(1).max(1),
            );
            if overflowed || unfixed.is_empty() {
                continue;
            }

            if all_bins {
                let all_pos = unfixed.iter().all(|&(_, a)| a > 0);
                let all_neg = unfixed.iter().all(|&(_, a)| a < 0);
                if all_pos {
                    if let Some(lo) = lo_eff
                        && lo >= 1
                        && let Ok(rhs) = i64::try_from(lo)
                    {
                        raw_covers.push(RawConstraintRow {
                            terms: unfixed.clone(),
                            rhs,
                            orig_row: Some(r_id),
                            dual_sign: 1,
                        });
                    }
                    if let Some(hi) = hi_eff
                        && hi >= 0
                        && let Ok(cap) = i64::try_from(hi)
                    {
                        raw_packs.push(RawConstraintRow {
                            terms: unfixed,
                            rhs: cap,
                            orig_row: Some(r_id),
                            dual_sign: 1,
                        });
                    }
                } else if all_neg {
                    let neg_terms: Option<Vec<(usize, i64)>> = unfixed
                        .iter()
                        .map(|&(s, a)| a.checked_neg().map(|na| (s, na)))
                        .collect();
                    if let Some(nt) = neg_terms {
                        if let Some(hi) = hi_eff
                            && hi <= -1
                            && let Some(rhs_i128) = hi.checked_neg()
                            && let Ok(rhs) = i64::try_from(rhs_i128)
                        {
                            raw_covers.push(RawConstraintRow {
                                terms: nt.clone(),
                                rhs,
                                orig_row: Some(r_id),
                                dual_sign: -1,
                            });
                        }
                        if let Some(lo) = lo_eff
                            && lo <= 0
                            && let Some(cap_i128) = lo.checked_neg()
                            && let Ok(cap) = i64::try_from(cap_i128)
                        {
                            raw_packs.push(RawConstraintRow {
                                terms: nt,
                                rhs: cap,
                                orig_row: Some(r_id),
                                dual_sign: -1,
                            });
                        }
                    }
                }
                continue;
            }

            // Try VUB cover projection on mixed demand/assignment rows.
            if let Some(lo) = lo_eff
                && lo >= 1
                && unfixed.iter().all(|&(_, a)| a > 0)
            {
                if let Some((proj, rhs)) = project_vub_cover(&unfixed, lo, &vub_of) {
                    raw_covers.push(RawConstraintRow {
                        terms: proj,
                        rhs,
                        orig_row: None,
                        dual_sign: 0,
                    });
                    let all_nonneg_nonbin = unfixed.iter().all(|&(s, _)| {
                        !is_unfixed_bin.get(s).copied().unwrap_or(false)
                            && base_boxes.get(s).is_some_and(|b| b.lower() >= 0)
                    });
                    if all_nonneg_nonbin && let Ok(rhs_i64) = i64::try_from(lo) {
                        for &(s, _) in &unfixed {
                            if let Some(cnt) = x_demand_count.get_mut(s) {
                                *cnt = cnt.saturating_add(1);
                            }
                        }
                        demand_infos.push(DemandRowInfo {
                            terms: unfixed.clone(),
                            rhs: rhs_i64,
                        });
                    }
                }
            } else if let Some(hi) = hi_eff
                && hi <= -1
                && unfixed.iter().all(|&(_, a)| a < 0)
                && let Some(neg_rhs) = hi.checked_neg()
            {
                let neg_terms: Option<Vec<(usize, i64)>> = unfixed
                    .iter()
                    .map(|&(s, a)| a.checked_neg().map(|na| (s, na)))
                    .collect();
                if let Some(nt) = neg_terms
                    && let Some((proj, rhs)) = project_vub_cover(&nt, neg_rhs, &vub_of)
                {
                    raw_covers.push(RawConstraintRow {
                        terms: proj,
                        rhs,
                        orig_row: None,
                        dual_sign: 0,
                    });
                }
            }

            // Detect single-binary capacity rows `sum_{k} w_k x_k <= C u + rhs_offset`.
            if let Some(hi) = hi_eff
                && unfixed.len() >= 2
                && let Some(cap_info) =
                    detect_single_bin_cap_row(&unfixed, hi, &is_unfixed_bin, base_boxes)
            {
                let cap_idx = cap_infos.len();
                for &(xs, w) in &cap_info.terms {
                    if let Some(cnt) = x_cap_count.get_mut(xs) {
                        *cnt = cnt.saturating_add(1);
                    }
                    if let Some(slot) = x_cap_coeff.get_mut(xs) {
                        *slot = Some((cap_idx, w));
                    }
                }
                cap_infos.push(cap_info);
            }
        }

        // Derive valid exact binary capacity-surrogate cover rows over disjoint demand+cap pairs.
        if !demand_infos.is_empty() && !cap_infos.is_empty() {
            let mut total_demand = 0_i128;
            let mut used_caps = BTreeSet::new();
            for d in &demand_infos {
                let mut valid = !d.terms.is_empty();
                let mut min_w = i128::MAX;
                let mut row_caps = Vec::new();
                for &(xs, alpha) in &d.terms {
                    if alpha <= 0
                        || x_demand_count.get(xs).copied().unwrap_or(0) != 1
                        || x_cap_count.get(xs).copied().unwrap_or(0) != 1
                    {
                        valid = false;
                        break;
                    }
                    let Some(Some((cap_idx, w))) = x_cap_coeff.get(xs).copied() else {
                        valid = false;
                        break;
                    };
                    let term_lb =
                        i128::from(w).saturating_mul(i128::from(d.rhs)) / i128::from(alpha);
                    if term_lb <= 0 {
                        valid = false;
                        break;
                    }
                    min_w = min_w.min(term_lb);
                    row_caps.push(cap_idx);
                }
                if valid && min_w > 0 && min_w < i128::MAX {
                    total_demand = total_demand.saturating_add(min_w);
                    for cidx in row_caps {
                        used_caps.insert(cidx);
                    }
                }
            }
            if total_demand > 0 && used_caps.len() >= 2 {
                let mut bin_caps: BTreeMap<usize, i128> = BTreeMap::new();
                let mut cap_rhs_adj = 0_i128;
                for cidx in used_caps {
                    if let Some(ci) = cap_infos.get(cidx) {
                        let entry = bin_caps.entry(ci.bin_col_slot).or_insert(0);
                        *entry = entry.saturating_add(i128::from(ci.bin_cap));
                        cap_rhs_adj = cap_rhs_adj.saturating_add(i128::from(ci.rhs_offset));
                    }
                }
                let surr_rhs = total_demand.saturating_sub(cap_rhs_adj);
                if surr_rhs > 0
                    && let Ok(rhs_i64) = i64::try_from(surr_rhs)
                {
                    let terms_res: Option<Vec<(usize, i64)>> = bin_caps
                        .into_iter()
                        .filter(|&(_, c)| c > 0)
                        .map(|(slot, c)| i64::try_from(c).ok().map(|ci| (slot, ci)))
                        .collect();
                    if let Some(terms) = terms_res
                        && terms.len() >= 2
                    {
                        raw_covers.push(RawConstraintRow {
                            terms,
                            rhs: rhs_i64,
                            orig_row: None,
                            dual_sign: 0,
                        });
                    }
                }
            }
        }

        if raw_covers.len() < MIN_COVER_ROWS {
            return None;
        }

        let mut cover_col_slots = BTreeSet::new();
        for rc in &raw_covers {
            for &(slot, _) in &rc.terms {
                cover_col_slots.insert(slot);
            }
        }
        let covered_bins = cover_col_slots.len();
        let sufficient_bins =
            covered_bins >= MIN_COVER_BINARIES || covered_bins.saturating_mul(2) >= free_bins;
        let cover_and_pack = raw_covers.len().saturating_add(raw_packs.len());
        let substantial = cover_and_pack.saturating_mul(4) >= active_non_vub_rows.max(1)
            || covered_bins.saturating_mul(2) >= free_bins;
        if !sufficient_bins || !substantial {
            return None;
        }

        let mut cover_cols = Vec::with_capacity(covered_bins);
        let mut col_to_local = vec![None; ncols];
        for slot in cover_col_slots {
            if let Ok(raw_id) = u32::try_from(slot) {
                let local = cover_cols.len();
                cover_cols.push(column::Id::new(raw_id));
                if let Some(dst) = col_to_local.get_mut(slot) {
                    *dst = Some(local);
                }
            }
        }
        let n_cov = cover_cols.len();
        let mut cover_rows = Vec::with_capacity(raw_covers.len());
        let mut col_cover_rows = vec![Vec::new(); n_cov];
        for rc in raw_covers {
            let r_idx = cover_rows.len();
            let mut local_terms = Vec::with_capacity(rc.terms.len());
            let mut total_pos = 0_i128;
            for (slot, coeff) in rc.terms {
                if coeff <= 0 {
                    continue;
                }
                if let Some(Some(local)) = col_to_local.get(slot).copied() {
                    local_terms.push((local, coeff));
                    total_pos = total_pos.saturating_add(i128::from(coeff));
                    if let Some(adj) = col_cover_rows.get_mut(local) {
                        adj.push((r_idx, coeff));
                    }
                }
            }
            if local_terms.is_empty() || total_pos < i128::from(rc.rhs) {
                return None;
            }
            cover_rows.push(CoverRowSpec {
                terms: local_terms,
                rhs: rc.rhs,
                orig_row: rc.orig_row,
                dual_sign: rc.dual_sign,
            });
        }

        let mut pack_rows = Vec::new();
        let mut col_pack_rows = vec![Vec::new(); n_cov];
        for rp in raw_packs {
            let mut local_terms = Vec::new();
            for (slot, weight) in rp.terms {
                if weight <= 0 {
                    continue;
                }
                if let Some(Some(local)) = col_to_local.get(slot).copied() {
                    local_terms.push((local, weight));
                }
            }
            if local_terms.is_empty() {
                continue;
            }
            let sum_w: i128 = local_terms.iter().map(|&(_, w)| i128::from(w)).sum();
            if sum_w <= i128::from(rp.rhs) {
                continue;
            }
            local_terms.sort_by(|(la, wa), (lb, wb)| wb.cmp(wa).then_with(|| la.cmp(lb)));
            let p_idx = pack_rows.len();
            for &(local, weight) in &local_terms {
                if let Some(adj) = col_pack_rows.get_mut(local) {
                    adj.push((p_idx, weight));
                }
            }
            pack_rows.push(PackRowSpec {
                terms: local_terms,
                cap: rp.rhs,
                orig_row: rp.orig_row,
                dual_sign: rp.dual_sign,
            });
        }

        Some(Self {
            cover_cols,
            col_to_local,
            cover_rows,
            pack_rows,
            col_cover_rows,
            col_pack_rows,
        })
    }
}

fn project_vub_cover(
    terms: &[(usize, i64)],
    rhs: i128,
    vub_of: &[Option<(usize, i128, i128)>],
) -> Option<(Vec<(usize, i64)>, i64)> {
    let mut agg: BTreeMap<usize, i128> = BTreeMap::new();
    let mut rhs_adj = rhs;
    for &(slot, coeff) in terms {
        let (bin_slot, factor, offset) = vub_of.get(slot).copied().flatten()?;
        let c = i128::from(coeff);
        let term_f = c.checked_mul(factor)?;
        let term_off = c.checked_mul(offset)?;
        rhs_adj = rhs_adj.checked_sub(term_off)?;
        let slot_acc = agg.entry(bin_slot).or_insert(0);
        *slot_acc = slot_acc.checked_add(term_f)?;
    }
    if rhs_adj <= 0 || agg.len() < 2 {
        return None;
    }
    let rhs_i64 = i64::try_from(rhs_adj).ok()?;
    let out: Option<Vec<(usize, i64)>> = agg
        .into_iter()
        .filter(|&(_, a)| a > 0)
        .map(|(s, a)| i64::try_from(a).ok().map(|v| (s, v)))
        .collect();
    let vec = out?;
    (vec.len() >= 2).then_some((vec, rhs_i64))
}

fn detect_single_bin_cap_row(
    unfixed: &[(usize, i64)],
    hi: i128,
    is_unfixed_bin: &[bool],
    base_boxes: &[domain::Bounds],
) -> Option<CapRowInfo> {
    let mut bin_term: Option<(usize, i64)> = None;
    let mut pos_terms = Vec::new();
    for &(slot, coeff) in unfixed {
        if coeff < 0 && is_unfixed_bin.get(slot).copied().unwrap_or(false) {
            if bin_term.is_some() {
                return None;
            }
            let cap = coeff.checked_neg()?;
            bin_term = Some((slot, cap));
        } else if coeff > 0
            && !is_unfixed_bin.get(slot).copied().unwrap_or(false)
            && base_boxes.get(slot).is_some_and(|b| b.lower() >= 0)
        {
            pos_terms.push((slot, coeff));
        } else {
            return None;
        }
    }
    let (bin_col_slot, bin_cap) = bin_term?;
    if pos_terms.len() < 2 {
        return None;
    }
    let rhs_offset = i64::try_from(hi).ok()?;

    Some(CapRowInfo {
        bin_col_slot,
        bin_cap,
        rhs_offset,
        terms: pos_terms,
    })
}

#[derive(Clone, Copy)]
struct GreedyCandidate {
    unblocked: bool,
    score: f64,
    gain: i64,
    orig_cost: f64,
    col_idx: usize,
    col_id: column::Id,
    ver: u32,
}

impl GreedyCandidate {
    fn cmp_key(&self, other: &Self) -> Ordering {
        self.unblocked
            .cmp(&other.unblocked)
            .then_with(|| other.score.total_cmp(&self.score))
            .then_with(|| self.gain.cmp(&other.gain))
            .then_with(|| other.orig_cost.total_cmp(&self.orig_cost))
            .then_with(|| other.col_id.cmp(&self.col_id))
            .then_with(|| other.col_idx.cmp(&self.col_idx))
            .then_with(|| self.ver.cmp(&other.ver))
    }
}

impl PartialEq for GreedyCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp_key(other) == Ordering::Equal
    }
}

impl Eq for GreedyCandidate {}

impl PartialOrd for GreedyCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for GreedyCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cmp_key(other)
    }
}

fn greedy_score(rc: f64, gain: i64) -> f64 {
    let g = gain.max(1).to_f64().unwrap_or(1.0);
    if !rc.is_finite() {
        0.0
    } else if rc >= 0.0 {
        rc / g
    } else {
        rc * g
    }
}

#[derive(Clone)]
struct CoverSolution {
    selected: Vec<bool>,
    cover_violations: usize,
    pack_violations: usize,
    orig_obj: f64,
}

fn run_greedy_and_prune(
    model: &CoverModel,
    rc: &[f64],
    orig_costs: &[f64],
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> CoverSolution {
    let n_cov = model.cover_cols.len();
    let m_cov = model.cover_rows.len();
    let m_pack = model.pack_rows.len();

    let mut selected = vec![false; n_cov];
    let mut rem_def: Vec<i64> = model.cover_rows.iter().map(|r| r.rhs).collect();
    let mut cov_sum = vec![0_i64; m_cov];
    let mut uncovered_count = rem_def.iter().filter(|&&d| d > 0).count();

    let mut rem_slack: Vec<i64> = model.pack_rows.iter().map(|p| p.cap).collect();
    let mut pack_cursor = vec![0_usize; m_pack];
    let mut pack_blocked = vec![0_u32; n_cov];
    let mut unblocked_coverers: Vec<usize> = vec![0; m_cov];
    let mut forced_queue: Vec<usize> = Vec::new();

    // Advance pack cursors for any zero-cap packing rows right away.
    for (p_idx, p_spec) in model.pack_rows.iter().enumerate() {
        let cap = p_spec.cap;
        while let Some(&(col, w)) = pack_cursor
            .get(p_idx)
            .and_then(|&cur| p_spec.terms.get(cur))
        {
            if w <= cap {
                break;
            }
            if let Some(cur) = pack_cursor.get_mut(p_idx) {
                *cur = cur.saturating_add(1);
            }
            if let Some(pb) = pack_blocked.get_mut(col) {
                *pb = pb.saturating_add(1);
            }
        }
    }

    for (r_idx, r_spec) in model.cover_rows.iter().enumerate() {
        let mut cnt = 0_usize;
        for &(col, _) in &r_spec.terms {
            if pack_blocked.get(col).copied().unwrap_or(0) == 0 {
                cnt = cnt.saturating_add(1);
            }
        }
        if let Some(slot) = unblocked_coverers.get_mut(r_idx) {
            *slot = cnt;
        }
        if cnt == 1 && rem_def.get(r_idx).copied().unwrap_or(0) > 0 {
            forced_queue.push(r_idx);
        }
    }

    let mut gain = vec![0_i64; n_cov];
    let mut col_ver = vec![0_u32; n_cov];
    let mut heap = BinaryHeap::with_capacity(n_cov);
    for col in 0..n_cov {
        let mut g = 0_i64;
        if let Some(adj) = model.col_cover_rows.get(col) {
            for &(r_idx, coeff) in adj {
                let def = rem_def.get(r_idx).copied().unwrap_or(0);
                g = g.saturating_add(coeff.min(def));
            }
        }
        if let Some(slot) = gain.get_mut(col) {
            *slot = g;
        }
        if g > 0
            && let Some(&col_id) = model.cover_cols.get(col)
        {
            let r_c = rc.get(col).copied().unwrap_or(0.0);
            let o_c = orig_costs.get(col).copied().unwrap_or(0.0);
            heap.push(GreedyCandidate {
                unblocked: pack_blocked.get(col).copied().unwrap_or(0) == 0,
                score: greedy_score(r_c, g),
                gain: g,
                orig_cost: o_c,
                col_idx: col,
                col_id,
                ver: 0,
            });
        }
    }

    while uncovered_count > 0 && !frame.is_expired() && !clock::CancelToken::flag_cancelled(cancel)
    {
        let mut picked: Option<usize> = None;
        while let Some(f_row) = forced_queue.pop() {
            if rem_def.get(f_row).copied().unwrap_or(0) <= 0 {
                continue;
            }
            if let Some(r_spec) = model.cover_rows.get(f_row) {
                for &(col, _) in &r_spec.terms {
                    if !selected.get(col).copied().unwrap_or(true)
                        && pack_blocked.get(col).copied().unwrap_or(1) == 0
                        && gain.get(col).copied().unwrap_or(0) > 0
                    {
                        picked = Some(col);
                        break;
                    }
                }
            }
            if picked.is_some() {
                break;
            }
        }

        if picked.is_none() {
            while let Some(top) = heap.pop() {
                let cur_ver = col_ver.get(top.col_idx).copied().unwrap_or(u32::MAX);
                let cur_sel = selected.get(top.col_idx).copied().unwrap_or(true);
                let cur_gain = gain.get(top.col_idx).copied().unwrap_or(0);
                if top.ver == cur_ver && !cur_sel && cur_gain > 0 {
                    picked = Some(top.col_idx);
                    break;
                }
            }
        }

        let Some(chosen) = picked else {
            break;
        };

        if let Some(s) = selected.get_mut(chosen) {
            *s = true;
        }
        let chosen_was_unblocked = pack_blocked.get(chosen).copied().unwrap_or(0) == 0;
        let mut ops = 1_u64;

        if chosen_was_unblocked && let Some(adj) = model.col_cover_rows.get(chosen) {
            for &(r_idx, _) in adj {
                if let Some(uc) = unblocked_coverers.get_mut(r_idx) {
                    *uc = uc.saturating_sub(1);
                    if *uc == 1 && rem_def.get(r_idx).copied().unwrap_or(0) > 0 {
                        forced_queue.push(r_idx);
                    }
                }
            }
        }

        if let Some(adj) = model.col_cover_rows.get(chosen) {
            for &(r_idx, coeff) in adj {
                if let Some(cs) = cov_sum.get_mut(r_idx) {
                    *cs = cs.saturating_add(coeff);
                }
                let old_def = rem_def.get(r_idx).copied().unwrap_or(0);
                if old_def <= 0 {
                    continue;
                }
                let new_def = old_def.saturating_sub(coeff).max(0);
                if let Some(dslot) = rem_def.get_mut(r_idx) {
                    *dslot = new_def;
                }
                if new_def == 0 {
                    uncovered_count = uncovered_count.saturating_sub(1);
                }
                if let Some(r_spec) = model.cover_rows.get(r_idx) {
                    ops = ops.saturating_add(u64::try_from(r_spec.terms.len()).unwrap_or(1));
                    for &(other, o_coeff) in &r_spec.terms {
                        if selected.get(other).copied().unwrap_or(true) {
                            continue;
                        }
                        let drop = o_coeff.min(old_def).saturating_sub(o_coeff.min(new_def));
                        if drop <= 0 {
                            continue;
                        }
                        let new_g = gain
                            .get(other)
                            .copied()
                            .unwrap_or(0)
                            .saturating_sub(drop)
                            .max(0);
                        if let Some(gslot) = gain.get_mut(other) {
                            *gslot = new_g;
                        }
                        let next_ver = col_ver.get(other).copied().unwrap_or(0).saturating_add(1);
                        if let Some(vslot) = col_ver.get_mut(other) {
                            *vslot = next_ver;
                        }
                        if new_g > 0
                            && let Some(&col_id) = model.cover_cols.get(other)
                        {
                            let r_c = rc.get(other).copied().unwrap_or(0.0);
                            let o_c = orig_costs.get(other).copied().unwrap_or(0.0);
                            heap.push(GreedyCandidate {
                                unblocked: pack_blocked.get(other).copied().unwrap_or(0) == 0,
                                score: greedy_score(r_c, new_g),
                                gain: new_g,
                                orig_cost: o_c,
                                col_idx: other,
                                col_id,
                                ver: next_ver,
                            });
                        }
                    }
                }
            }
        }

        if let Some(p_adj) = model.col_pack_rows.get(chosen) {
            for &(p_idx, weight) in p_adj {
                let new_slack = rem_slack
                    .get(p_idx)
                    .copied()
                    .unwrap_or(0)
                    .saturating_sub(weight);
                if let Some(sslot) = rem_slack.get_mut(p_idx) {
                    *sslot = new_slack;
                }
                if let Some(p_spec) = model.pack_rows.get(p_idx) {
                    while let Some(&(other, w)) = pack_cursor
                        .get(p_idx)
                        .and_then(|&cur| p_spec.terms.get(cur))
                    {
                        if w <= new_slack {
                            break;
                        }
                        if let Some(cur) = pack_cursor.get_mut(p_idx) {
                            *cur = cur.saturating_add(1);
                        }
                        ops = ops.saturating_add(1);
                        if selected.get(other).copied().unwrap_or(true) {
                            continue;
                        }
                        let prev_b = pack_blocked.get(other).copied().unwrap_or(0);
                        if let Some(pb) = pack_blocked.get_mut(other) {
                            *pb = pb.saturating_add(1);
                        }
                        if prev_b == 0 {
                            if let Some(c_adj) = model.col_cover_rows.get(other) {
                                for &(r_idx, _) in c_adj {
                                    if let Some(uc) = unblocked_coverers.get_mut(r_idx) {
                                        *uc = uc.saturating_sub(1);
                                        if *uc == 1 && rem_def.get(r_idx).copied().unwrap_or(0) > 0
                                        {
                                            forced_queue.push(r_idx);
                                        }
                                    }
                                }
                            }
                            let cur_g = gain.get(other).copied().unwrap_or(0);
                            if cur_g > 0
                                && let Some(&col_id) = model.cover_cols.get(other)
                            {
                                let next_ver =
                                    col_ver.get(other).copied().unwrap_or(0).saturating_add(1);
                                if let Some(vslot) = col_ver.get_mut(other) {
                                    *vslot = next_ver;
                                }
                                let r_c = rc.get(other).copied().unwrap_or(0.0);
                                let o_c = orig_costs.get(other).copied().unwrap_or(0.0);
                                heap.push(GreedyCandidate {
                                    unblocked: false,
                                    score: greedy_score(r_c, cur_g),
                                    gain: cur_g,
                                    orig_cost: o_c,
                                    col_idx: other,
                                    col_id,
                                    ver: next_ver,
                                });
                            }
                        }
                    }
                }
            }
        }
        frame.record(clock::CounterFamily::Polish, ops);
    }

    // O(nnz log n) 1-drop redundancy pruning: first try resolving any violated pack rows,
    // then prune remaining redundant variables in descending original cost order.
    let mut sel_cols: Vec<usize> = (0..n_cov)
        .filter(|&c| selected.get(c).copied().unwrap_or(false))
        .collect();

    let can_drop = |col: usize, cov_sum: &[i64]| -> bool {
        model.col_cover_rows.get(col).is_some_and(|adj| {
            adj.iter().all(|&(r_idx, coeff)| {
                let cs = cov_sum.get(r_idx).copied().unwrap_or(0);
                let rhs = model.cover_rows.get(r_idx).map_or(0, |r| r.rhs);
                cs.saturating_sub(coeff) >= rhs
            })
        })
    };
    let apply_drop =
        |col: usize, selected: &mut [bool], cov_sum: &mut [i64], rem_slack: &mut [i64]| {
            if let Some(s) = selected.get_mut(col) {
                *s = false;
            }
            if let Some(adj) = model.col_cover_rows.get(col) {
                for &(r_idx, coeff) in adj {
                    if let Some(cs) = cov_sum.get_mut(r_idx) {
                        *cs = cs.saturating_sub(coeff);
                    }
                }
            }
            if let Some(p_adj) = model.col_pack_rows.get(col) {
                for &(p_idx, weight) in p_adj {
                    if let Some(ss) = rem_slack.get_mut(p_idx) {
                        *ss = ss.saturating_add(weight);
                    }
                }
            }
        };

    if rem_slack.iter().any(|&s| s < 0) {
        sel_cols.sort_by(|&a, &b| {
            let viol_a = model.col_pack_rows.get(a).map_or(0_usize, |adj| {
                adj.iter()
                    .filter(|&&(p, _)| rem_slack.get(p).copied().unwrap_or(0) < 0)
                    .count()
            });
            let viol_b = model.col_pack_rows.get(b).map_or(0_usize, |adj| {
                adj.iter()
                    .filter(|&&(p, _)| rem_slack.get(p).copied().unwrap_or(0) < 0)
                    .count()
            });
            let ca = orig_costs.get(a).copied().unwrap_or(0.0);
            let cb = orig_costs.get(b).copied().unwrap_or(0.0);
            viol_b
                .cmp(&viol_a)
                .then_with(|| cb.total_cmp(&ca))
                .then_with(|| b.cmp(&a))
        });
        for &col in &sel_cols {
            let hits_viol = model.col_pack_rows.get(col).is_some_and(|adj| {
                adj.iter()
                    .any(|&(p, _)| rem_slack.get(p).copied().unwrap_or(0) < 0)
            });
            if hits_viol && can_drop(col, &cov_sum) {
                apply_drop(col, &mut selected, &mut cov_sum, &mut rem_slack);
            }
        }
    }

    sel_cols.sort_by(|&a, &b| {
        let ca = orig_costs.get(a).copied().unwrap_or(0.0);
        let cb = orig_costs.get(b).copied().unwrap_or(0.0);
        let id_a = model.cover_cols.get(a).copied();
        let id_b = model.cover_cols.get(b).copied();
        cb.total_cmp(&ca).then_with(|| id_b.cmp(&id_a))
    });
    for col in sel_cols {
        if !selected.get(col).copied().unwrap_or(false) {
            continue;
        }
        let cost = orig_costs.get(col).copied().unwrap_or(0.0);
        if cost < 0.0 {
            continue;
        }
        if can_drop(col, &cov_sum) {
            apply_drop(col, &mut selected, &mut cov_sum, &mut rem_slack);
        }
        frame.record(
            clock::CounterFamily::Polish,
            model
                .col_cover_rows
                .get(col)
                .map_or(1, |adj| u64::try_from(adj.len()).unwrap_or(1).max(1)),
        );
    }

    let cover_violations = cov_sum
        .iter()
        .zip(&model.cover_rows)
        .filter(|&(&cs, r)| cs < r.rhs)
        .count();
    let pack_violations = rem_slack.iter().filter(|&&s| s < 0).count();
    let orig_obj: f64 = selected
        .iter()
        .enumerate()
        .filter(|&(_, &on)| on)
        .map(|(c, _)| orig_costs.get(c).copied().unwrap_or(0.0))
        .sum();

    CoverSolution {
        selected,
        cover_violations,
        pack_violations,
        orig_obj,
    }
}

fn initialize_multipliers(
    model: &CoverModel,
    orig_costs: &[f64],
    duals: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    let m_cov = model.cover_rows.len();
    let m_pack = model.pack_rows.len();
    let mut lambda = vec![0.0_f64; m_cov];
    let mut mu = vec![0.0_f64; m_pack];

    if let Some(dual_vec) = duals {
        for (i, r) in model.cover_rows.iter().enumerate() {
            if let Some(orig_r) = r.orig_row
                && let Some(&d) = dual_vec.get(orig_r.slot())
                && d.is_finite()
                && let Some(slot) = lambda.get_mut(i)
            {
                let signed = if r.dual_sign >= 0 { d } else { -d };
                *slot = signed.max(0.0);
            }
        }
        for (p, pr) in model.pack_rows.iter().enumerate() {
            if let Some(orig_r) = pr.orig_row
                && let Some(&d) = dual_vec.get(orig_r.slot())
                && d.is_finite()
                && let Some(slot) = mu.get_mut(p)
            {
                let signed = if pr.dual_sign >= 0 { -d } else { d };
                *slot = signed.max(0.0);
            }
        }

        return (lambda, mu);
    }

    // Pre-LP Balas-Carrera dual-greedy initialization (tightest rows first).
    let mut rem_c: Vec<f64> = orig_costs.iter().map(|&c| c.max(0.0)).collect();
    let mut row_order: Vec<usize> = (0..m_cov).collect();
    row_order.sort_by(|&a, &b| {
        let la = model.cover_rows.get(a).map_or(0, |r| r.terms.len());
        let lb = model.cover_rows.get(b).map_or(0, |r| r.terms.len());
        la.cmp(&lb).then_with(|| a.cmp(&b))
    });
    for r_idx in row_order {
        let Some(r_spec) = model.cover_rows.get(r_idx) else {
            continue;
        };
        let mut min_u = f64::INFINITY;
        for &(col, coeff) in &r_spec.terms {
            if coeff <= 0 {
                continue;
            }
            let c_rem = rem_c.get(col).copied().unwrap_or(0.0);
            let deg = model
                .col_cover_rows
                .get(col)
                .map_or(1_usize, Vec::len)
                .max(1)
                .to_f64()
                .unwrap_or(1.0);
            let ratio = c_rem / (coeff.to_f64().unwrap_or(1.0) * deg);
            if ratio < min_u {
                min_u = ratio;
            }
        }
        if min_u.is_finite() && min_u > 0.0 {
            if let Some(lslot) = lambda.get_mut(r_idx) {
                *lslot = min_u;
            }
            for &(col, coeff) in &r_spec.terms {
                if let Some(rslot) = rem_c.get_mut(col) {
                    *rslot = (*rslot - min_u * coeff.to_f64().unwrap_or(1.0)).max(0.0);
                }
            }
        }
    }

    (lambda, mu)
}

fn compute_reduced_costs(
    model: &CoverModel,
    orig_costs: &[f64],
    lambda: &[f64],
    mu: &[f64],
    rc_out: &mut [f64],
) {
    for (col, slot) in rc_out.iter_mut().enumerate() {
        let mut rc = orig_costs.get(col).copied().unwrap_or(0.0);
        if let Some(c_adj) = model.col_cover_rows.get(col) {
            for &(r_idx, coeff) in c_adj {
                rc -= coeff.to_f64().unwrap_or(0.0) * lambda.get(r_idx).copied().unwrap_or(0.0);
            }
        }
        if let Some(p_adj) = model.col_pack_rows.get(col) {
            for &(p_idx, weight) in p_adj {
                rc += weight.to_f64().unwrap_or(0.0) * mu.get(p_idx).copied().unwrap_or(0.0);
            }
        }
        *slot = rc;
    }
}

fn run_lagrangian_cover_search(
    model: &CoverModel,
    orig_costs: &[f64],
    duals: Option<&[f64]>,
    rng: &mut clock::DeterministicRng,
    frame: &mut clock::ClockFrame<'_>,
    req: &SetCoverRequest<'_>,
) -> Vec<CoverSolution> {
    let n_cov = model.cover_cols.len();
    let m_cov = model.cover_rows.len();
    let m_pack = model.pack_rows.len();

    let mut seen = BTreeSet::new();
    let mut pool: Vec<CoverSolution> = Vec::new();
    let mut best_ub: Option<f64> = None;

    let mut record_sol =
        |sol: CoverSolution, pool: &mut Vec<CoverSolution>, ub: &mut Option<f64>| {
            if sol.cover_violations == 0 && sol.pack_violations == 0 {
                *ub = Some(ub.map_or(sol.orig_obj, |b| b.min(sol.orig_obj)));
            }
            if seen.insert(sol.selected.clone()) {
                pool.push(sol);
                pool.sort_by(|a, b| {
                    a.cover_violations
                        .cmp(&b.cover_violations)
                        .then_with(|| a.pack_violations.cmp(&b.pack_violations))
                        .then_with(|| a.orig_obj.total_cmp(&b.orig_obj))
                        .then_with(|| a.selected.cmp(&b.selected))
                });
                if pool.len() > MAX_CANDIDATES {
                    pool.truncate(MAX_CANDIDATES);
                }
            }
        };

    // Round 0: pure cost-per-uncovered greedy (pre-LP) or LP-dual reduced-cost greedy (post-LP).
    let (mut lambda, mut mu) = initialize_multipliers(model, orig_costs, duals);
    let mut rc = vec![0.0_f64; n_cov];
    if duals.is_some() {
        compute_reduced_costs(model, orig_costs, &lambda, &mu, &mut rc);
    } else {
        rc.copy_from_slice(orig_costs);
    }
    let sol0 = run_greedy_and_prune(model, &rc, orig_costs, frame, req.cancel);
    record_sol(sol0, &mut pool, &mut best_ub);
    let mut greedy_runs = 1_usize;

    let cost_scale = orig_costs.iter().map(|c| c.abs()).fold(1.0_f64, f64::max);
    let mut best_lb = f64::NEG_INFINITY;
    let mut best_lambda = lambda.clone();
    let mut best_mu = mu.clone();
    let mut step_scale = 1.0_f64;
    let mut no_lb_improve = 0_usize;

    let mut cov_grad = vec![0.0_f64; m_cov];
    let mut pack_grad = vec![0.0_f64; m_pack];

    for step in 0..MAX_SUBGRADIENT_STEPS {
        if frame.is_expired() || clock::CancelToken::flag_cancelled(req.cancel) {
            break;
        }
        compute_reduced_costs(model, orig_costs, &lambda, &mu, &mut rc);

        // Solve Lagrangian relaxation `L(lambda, mu)` over `{0, 1}^n_cov`.
        let mut z_l = 0.0_f64;
        for (i, r) in model.cover_rows.iter().enumerate() {
            z_l += lambda.get(i).copied().unwrap_or(0.0) * r.rhs.to_f64().unwrap_or(0.0);
        }
        for (p, pr) in model.pack_rows.iter().enumerate() {
            z_l -= mu.get(p).copied().unwrap_or(0.0) * pr.cap.to_f64().unwrap_or(0.0);
        }
        for (i, r) in model.cover_rows.iter().enumerate() {
            if let Some(slot) = cov_grad.get_mut(i) {
                *slot = r.rhs.to_f64().unwrap_or(0.0);
            }
        }
        for (p, pr) in model.pack_rows.iter().enumerate() {
            if let Some(slot) = pack_grad.get_mut(p) {
                *slot = -(pr.cap.to_f64().unwrap_or(0.0));
            }
        }
        for (col, &r_c) in rc.iter().enumerate() {
            if r_c < 0.0 {
                z_l += r_c;
                if let Some(c_adj) = model.col_cover_rows.get(col) {
                    for &(r_idx, coeff) in c_adj {
                        if let Some(g) = cov_grad.get_mut(r_idx) {
                            *g -= coeff.to_f64().unwrap_or(0.0);
                        }
                    }
                }
                if let Some(p_adj) = model.col_pack_rows.get(col) {
                    for &(p_idx, weight) in p_adj {
                        if let Some(g) = pack_grad.get_mut(p_idx) {
                            *g += weight.to_f64().unwrap_or(0.0);
                        }
                    }
                }
            }
        }
        frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(n_cov.saturating_add(m_cov).saturating_add(m_pack)).unwrap_or(1),
        );

        let improved_lb = z_l > best_lb + 1e-6 * (1.0 + best_lb.abs());
        if improved_lb {
            best_lb = z_l;
            best_lambda.clone_from(&lambda);
            best_mu.clone_from(&mu);
            no_lb_improve = 0;
        } else {
            no_lb_improve = no_lb_improve.saturating_add(1);
            if no_lb_improve >= 12 {
                step_scale *= 0.5;
                no_lb_improve = 0;
            }
        }

        if greedy_runs < MAX_GREEDY_RUNS
            && (step == 0 || (step + 1).is_multiple_of(GREEDY_EVERY_STEPS) || improved_lb)
        {
            let sol = run_greedy_and_prune(model, &rc, orig_costs, frame, req.cancel);
            record_sol(sol, &mut pool, &mut best_ub);
            greedy_runs = greedy_runs.saturating_add(1);
        }

        let norm2: f64 = cov_grad
            .iter()
            .zip(&lambda)
            .map(|(&g, &l)| if g < 0.0 && l <= 0.0 { 0.0 } else { g * g })
            .sum::<f64>()
            + pack_grad
                .iter()
                .zip(&mu)
                .map(|(&g, &m)| if g < 0.0 && m <= 0.0 { 0.0 } else { g * g })
                .sum::<f64>();
        if norm2 <= 1e-12 {
            break;
        }
        let target_gap = best_ub
            .map(|ub| (ub - z_l).max(cost_scale.max(1.0)))
            .unwrap_or_else(|| cost_scale.saturating_ref_gap());
        let alpha = (step_scale * target_gap / norm2).min(cost_scale * 4.0);
        for (l, &g) in lambda.iter_mut().zip(&cov_grad) {
            *l = (*l + alpha * g).max(0.0);
        }
        for (m, &g) in mu.iter_mut().zip(&pack_grad) {
            *m = (*m + alpha * g).max(0.0);
        }
    }

    // Core-cost multiplier perturbation rounds around best multipliers.
    let mut pert_rc = vec![0.0_f64; n_cov];
    for _ in 0..MAX_PERTURB_ROUNDS {
        if frame.is_expired() || clock::CancelToken::flag_cancelled(req.cancel) {
            break;
        }
        compute_reduced_costs(model, orig_costs, &best_lambda, &best_mu, &mut pert_rc);
        for slot in &mut pert_rc {
            let jit = 0.9 + 0.2 * rng.next_f64();
            *slot *= jit;
        }
        let sol = run_greedy_and_prune(model, &pert_rc, orig_costs, frame, req.cancel);
        record_sol(sol, &mut pool, &mut best_ub);
    }

    pool
}

trait FiniteGap {
    fn saturating_ref_gap(self) -> Self;
}

impl FiniteGap for f64 {
    fn saturating_ref_gap(self) -> Self {
        if self.is_finite() { self.max(1.0) } else { 1.0 }
    }
}

fn finalize_cover_candidate(
    req: &SetCoverRequest<'_>,
    model: &CoverModel,
    base_boxes: &[domain::Bounds],
    costs: &[i64],
    selected: &[bool],
    frame: &mut clock::ClockFrame<'_>,
) -> Option<candidate::CandidatePoint> {
    let problem = req.problem;
    let ncols = problem.columns().len();
    let mut vals = Vec::with_capacity(ncols);
    let mut non_cover_ints = Vec::new();
    let mut has_continuous = false;

    for (col_id, col_def) in problem.columns().iter() {
        let slot = col_id.slot();
        let b = base_boxes
            .get(slot)
            .copied()
            .unwrap_or(domain::Bounds::ZERO);
        if col_def.integrality() != column::Integrality::Integer {
            has_continuous = true;
            vals.push(0_i64.clamp(b.lower(), b.upper()));
            continue;
        }
        if b.is_fixed() {
            vals.push(b.lower());
            continue;
        }
        if let Some(Some(local)) = model.col_to_local.get(slot).copied() {
            let bit = i64::from(selected.get(local).copied().unwrap_or(false));
            vals.push(bit.clamp(b.lower(), b.upper()));
            continue;
        }
        non_cover_ints.push(col_id);
        let init = if let Some(lp) = req.relaxed
            && let Some(&v) = lp.get(slot)
            && v.is_finite()
        {
            primal::round_f64_clamped(v, b.lower(), b.upper())
        } else {
            let lc = req.structure.locks.counts(col_id, req.active_level, None);
            if lc.down < lc.up {
                b.lower()
            } else if lc.up < lc.down {
                b.upper()
            } else {
                let c = costs.get(slot).copied().unwrap_or(0);
                if c > 0 {
                    b.lower()
                } else if c < 0 {
                    b.upper()
                } else {
                    0_i64.clamp(b.lower(), b.upper())
                }
            }
        };
        vals.push(init);
    }

    if !non_cover_ints.is_empty() || primal::count_violated_rows(problem, &vals) > 0 {
        let mut prop = propagation::activity::ActivityPropagator::with_bounds(problem, base_boxes);
        for (local, &col_id) in model.cover_cols.iter().enumerate() {
            let val = i64::from(selected.get(local).copied().unwrap_or(false));
            if prop.tighten(col_id, domain::Side::Lower, val)
                == propagation::activity::PropagationVerdict::Empty
                || prop.tighten(col_id, domain::Side::Upper, val)
                    == propagation::activity::PropagationVerdict::Empty
            {
                return None;
            }
        }
        if prop.propagate(4_096, frame.clock_mut())
            == propagation::activity::PropagationVerdict::Empty
        {
            return None;
        }

        let mut prop_boxes = base_boxes.to_vec();
        let mut remaining_ints = Vec::new();
        for (col_id, col_def) in problem.columns().iter() {
            if col_def.integrality() != column::Integrality::Integer {
                continue;
            }
            if let Some((lo_ep, hi_ep)) = prop.bounds(col_id) {
                let lo = lo_ep.finite().unwrap_or(-domain::BOUND_LIMIT);
                let hi = hi_ep.finite().unwrap_or(domain::BOUND_LIMIT);
                if let Some(bs) = prop_boxes.get_mut(col_id.slot())
                    && let Ok(merged) = domain::Bounds::new(lo, hi)
                {
                    *bs = merged;
                }
                if let Some(vs) = vals.get_mut(col_id.slot()) {
                    *vs = (*vs).clamp(lo, hi);
                }
                if lo < hi {
                    remaining_ints.push(col_id);
                }
            }
        }

        if remaining_ints.is_empty() {
            if let primal::LpFreeOutcome::Candidate(cand) =
                rounding::build_integral_outcome(problem, &prop)
            {
                return Some(cand);
            }
            return None;
        }
        let swept_all = interval_sweep::sweep_coordinate_seed(
            problem,
            &prop_boxes,
            &remaining_ints,
            &mut vals,
            frame,
            req.cancel,
        );
        if !swept_all && !has_continuous {
            return None;
        }
    }

    if has_continuous {
        if !all_pure_int_rows_satisfied(problem, &vals) {
            return None;
        }
    } else if primal::count_violated_rows(problem, &vals) > 0 {
        return None;
    }

    Some(candidate::CandidatePoint::ReducedIntegral(
        point::Point::new(vals),
    ))
}

fn all_pure_int_rows_satisfied(problem: &problem::MipProblem, vals: &[i64]) -> bool {
    for (_, r_def) in problem.rows().iter() {
        let pure_int = r_def.terms().iter().all(|(col, _)| {
            problem
                .columns()
                .get(*col)
                .is_some_and(|d| d.integrality() == column::Integrality::Integer)
        });
        if pure_int && primal::row_violation(r_def, vals) > 0 {
            return false;
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};
    use milp_lp::structure;

    use crate::node::candidate;
    use crate::primal::{self, set_cover};

    #[test]
    fn set_cover_finds_optimal_or_pruned_cover_on_unit_covering_instance() {
        let mut mb = builder::Builder::new();
        let cols: Vec<column::Id> = (0..18)
            .map(|_| mb.add_column(column::Column::binary().unwrap()).unwrap())
            .collect();
        // 6 covering constraints with shared cheap hub variables (cols[0..3]) and expensive
        // single-row variables (cols[3..18]).
        for r in 0..6_usize {
            let hub = cols.get(r % 3).copied().unwrap();
            let a = cols.get(3 + (r * 2) % 15).copied().unwrap();
            let b = cols.get(3 + (r * 2 + 1) % 15).copied().unwrap();
            let mut terms = vec![(hub, 1), (a, 1)];
            if b != a {
                terms.push((b, 1));
            }
            mb.add_row(row::Row::at_least(
                terms,
                1,
                row::Origin::Model(row::Tag::new(u32::try_from(r).unwrap())),
            ))
            .unwrap();
        }
        let mut obj_terms = Vec::new();
        for (idx, &c) in cols.iter().enumerate() {
            let cost = if idx < 3 {
                2
            } else {
                10 + i64::try_from(idx).unwrap()
            };
            obj_terms.push((c, cost));
        }
        let obj = mb.objective(obj_terms).unwrap();
        mb.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = mb.build();
        let store = structure::Structure::new();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut rng = clock::DeterministicRng::new(7, 0, 0, clock::WorkerId::MAIN);
        let mut frame = clk.push_frame(100_000);

        let req = set_cover::SetCoverRequest::new(&problem, &store, level::Id::new(0), &[]);
        let out = set_cover::SetCover::new().run(&req, &mut rng, &mut frame);
        let primal::LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(pt)) = out
        else {
            panic!("expected set cover candidate, got {out:?}");
        };
        let obj_val: i64 = pt
            .values()
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let c = if i < 3 {
                    2
                } else {
                    10 + i64::try_from(i).unwrap()
                };
                v * c
            })
            .sum();
        assert_eq!(obj_val, 6);
    }

    #[test]
    fn set_cover_handles_set_partitioning_with_one_drop_pruning() {
        let mut mb = builder::Builder::new();
        let cols: Vec<column::Id> = (0..18)
            .map(|_| mb.add_column(column::Column::binary().unwrap()).unwrap())
            .collect();
        // 6 disjoint 3-variable partitioning rows (sum == 1).
        for r in 0..6_usize {
            let terms = vec![
                (cols.get(r * 3).copied().unwrap(), 1),
                (cols.get(r * 3 + 1).copied().unwrap(), 1),
                (cols.get(r * 3 + 2).copied().unwrap(), 1),
            ];
            mb.add_row(row::Row::equal(
                terms,
                1,
                row::Origin::Model(row::Tag::new(u32::try_from(r).unwrap())),
            ))
            .unwrap();
        }
        let obj_terms: Vec<(column::Id, i64)> = cols
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from((i % 3) + 1).unwrap()))
            .collect();
        let obj = mb.objective(obj_terms).unwrap();
        mb.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = mb.build();
        let store = structure::Structure::new();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut rng = clock::DeterministicRng::new(11, 0, 0, clock::WorkerId::MAIN);
        let mut frame = clk.push_frame(100_000);

        let req = set_cover::SetCoverRequest::new(&problem, &store, level::Id::new(0), &[]);
        let out = set_cover::SetCover::new().run(&req, &mut rng, &mut frame);
        let primal::LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(pt)) = out
        else {
            panic!("expected set-partitioning candidate, got {out:?}");
        };
        assert_eq!(primal::count_violated_rows(&problem, pt.values()), 0);
        let obj_val: i64 = pt
            .values()
            .iter()
            .enumerate()
            .map(|(i, &v)| v * i64::try_from((i % 3) + 1).unwrap())
            .sum();
        assert_eq!(obj_val, 6);
    }

    #[test]
    fn set_cover_projects_vub_capacitated_facility_location_rows() {
        // 16 facilities (binary u_0..u_15), 16 demands (continuous x_{i,j} in [0, 1]):
        //   sum_j x_{i,j} >= 1
        //   x_{i,j} - u_j <= 0  (2-var VUBs)
        //   sum_i 2*x_{i,j} - 8*u_j <= 0  (single-binary cap row -> surrogate sum 8 u_j >= 32)
        // Each facility only supplies capacity 8 (< 32 total demand), so at least 4 must open.
        let n_fac = 16_usize;
        let n_dem = 16_usize;
        let mut mb = builder::Builder::new();
        let u: Vec<column::Id> = (0..n_fac)
            .map(|_| mb.add_column(column::Column::binary().unwrap()).unwrap())
            .collect();
        let mut x = Vec::new();
        for i in 0..n_dem {
            let mut row_x = Vec::new();
            for j in 0..n_fac {
                let col = mb
                    .add_column(
                        column::Column::bounded(0, 1, column::Integrality::Continuous).unwrap(),
                    )
                    .unwrap();
                row_x.push(col);
                mb.add_row(row::Row::at_most(
                    vec![(col, 1), (*u.get(j).unwrap(), -1)],
                    0,
                    row::Origin::Model(row::Tag::new(u32::try_from(i * n_fac + j).unwrap())),
                ))
                .unwrap();
            }
            let terms: Vec<(column::Id, i64)> = row_x.iter().map(|&c| (c, 1)).collect();
            mb.add_row(row::Row::at_least(
                terms,
                1,
                row::Origin::Model(row::Tag::new(u32::try_from(1_000 + i).unwrap())),
            ))
            .unwrap();
            x.push(row_x);
        }
        for (j, &uj) in u.iter().enumerate() {
            let mut cap_terms: Vec<(column::Id, i64)> =
                x.iter().map(|row_x| (*row_x.get(j).unwrap(), 2)).collect();
            cap_terms.push((uj, -8));
            mb.add_row(row::Row::at_most(
                cap_terms,
                0,
                row::Origin::Model(row::Tag::new(u32::try_from(2_000 + j).unwrap())),
            ))
            .unwrap();
        }
        let obj_terms: Vec<(column::Id, i64)> = u
            .iter()
            .enumerate()
            .map(|(j, &uj)| (uj, 10 + i64::try_from(j).unwrap()))
            .collect();
        let obj = mb.objective(obj_terms).unwrap();
        mb.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = mb.build();
        let store = structure::Structure::new();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut rng = clock::DeterministicRng::new(23, 0, 0, clock::WorkerId::MAIN);
        let mut frame = clk.push_frame(200_000);

        let req = set_cover::SetCoverRequest::new(&problem, &store, level::Id::new(0), &[]);
        let out = set_cover::SetCover::new().run_candidates(&req, &mut rng, &mut frame);
        let set_cover::SetCoverOutcome::Candidates(cands) = out else {
            panic!("expected set-cover candidates on VUB+cap problem, got {out:?}");
        };
        let candidate::CandidatePoint::ReducedIntegral(pt) = cands.first().unwrap() else {
            panic!("expected ReducedIntegral candidate");
        };
        let opened: i64 = (0..n_fac).filter_map(|j| pt.values().get(j).copied()).sum();
        assert!(
            opened >= 4,
            "expected at least 4 open facilities, got {opened}"
        );
    }
}
