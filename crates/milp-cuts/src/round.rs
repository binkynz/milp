//! Cutting-plane round execution (`CutRound`), per-family statistics (`CutStats`), and LP
//! application/aging integration.
//!
//! Coordinates all nine exact separator families against [`lp_node::NodeLp`], [`pool::CutPool`],
//! [`scheduler::CutScheduler`], and [`clock::WorkClock`] with cooperative [`AtomicBool`]
//! cancellation and zero `milp_simplex` exposure.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.
//! - F. Wesselmann, U. H. Suhl (2012). Implementing cutting plane management and selection
//!   techniques. Technical report, University of Paderborn. Optimization Online 2012/12/3714.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

use milp_core::clock;
use milp_core::model::{column as model_col, level as model_level, problem};
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};
use milp_lp::node::{self as lp_node, view as lp_view};
use milp_lp::structure;

use crate::{cut, exact, pool, scheduler, separate, settings};

const MAX_FACILITY_BASES: usize = 512;
const MAX_FACILITY_INPUT_LEN: usize = 128;
const MAX_VUB_SCAN_BASES: usize = 8_192;
const MAX_CUT_BASES: usize = 48;
const MAX_CUT_BASE_LEN: usize = 64;
const MAX_CUT_BASE_COEFF: i64 = 1_000_000;
const CUT_BASE_SLACK_CAP: f64 = 1.0 - 1e-6;

/// Cumulative cutting-plane counters across a separation round or node loop.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CutStats {
    /// Candidate cuts generated per [`cut::SeparatorSlot`].
    pub generated: [u64; cut::SEPARATOR_COUNT],
    /// Cuts accepted and appended to the LP per [`cut::SeparatorSlot`].
    pub applied: [u64; cut::SEPARATOR_COUNT],
    /// Separation work units spent per [`cut::SeparatorSlot`].
    pub work_by_slot: [u64; cut::SEPARATOR_COUNT],
    /// Number of rounds executed.
    pub rounds: u64,
    /// Number of parked/deactivated slack cuts.
    pub deactivated: u64,
}

impl CutStats {
    /// Creates zeroed [`CutStats`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            generated: [0; cut::SEPARATOR_COUNT],
            applied: [0; cut::SEPARATOR_COUNT],
            work_by_slot: [0; cut::SEPARATOR_COUNT],
            rounds: 0,
            deactivated: 0,
        }
    }

    /// Returns total generated cuts across all nine separator families.
    #[must_use]
    pub fn total_generated(&self) -> u64 {
        self.generated
            .iter()
            .copied()
            .fold(0_u64, u64::saturating_add)
    }

    /// Returns total applied cuts across all nine separator families.
    #[must_use]
    pub fn total_applied(&self) -> u64 {
        self.applied
            .iter()
            .copied()
            .fold(0_u64, u64::saturating_add)
    }

    /// Returns generated count for `slot`.
    #[must_use]
    pub fn generated_of(&self, slot: cut::SeparatorSlot) -> u64 {
        self.generated.get(slot.index()).copied().unwrap_or(0)
    }

    /// Returns applied count for `slot`.
    #[must_use]
    pub fn applied_of(&self, slot: cut::SeparatorSlot) -> u64 {
        self.applied.get(slot.index()).copied().unwrap_or(0)
    }

    /// Saturatingly merges `other` into `self`.
    #[must_use]
    pub fn merged(mut self, other: &Self) -> Self {
        for i in 0..cut::SEPARATOR_COUNT {
            if let (Some(dst), Some(&src)) = (self.generated.get_mut(i), other.generated.get(i)) {
                *dst = dst.saturating_add(src);
            }
            if let (Some(dst), Some(&src)) = (self.applied.get_mut(i), other.applied.get(i)) {
                *dst = dst.saturating_add(src);
            }
            if let (Some(dst), Some(&src)) =
                (self.work_by_slot.get_mut(i), other.work_by_slot.get(i))
            {
                *dst = dst.saturating_add(src);
            }
        }
        self.rounds = self.rounds.saturating_add(other.rounds);
        self.deactivated = self.deactivated.saturating_add(other.deactivated);

        self
    }
}

/// Termination reason for a single [`CutRound::run`] execution.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RoundStop {
    /// Round completed all eligible families and committed selected cuts.
    #[default]
    Completed,
    /// Cooperative cancellation flag halted the round early.
    Cancelled,
    /// No active LP relaxation iterate was available on `NodeLp`.
    NoIterate,
}

/// Request parameters for executing one cutting-plane separation round via [`CutRound::run`].
#[non_exhaustive]
pub struct RoundRequest<'a> {
    /// Current lexicographic objective level.
    pub level: model_level::Id,
    /// Validity scope of the active node's bounds (for example `problem.validity()` or `Validity::below(node)`).
    pub validity: validity::Validity,
    /// Precomputed structural knowledge store.
    pub structure: &'a structure::Structure,
    /// Optional precomputed canonical model-row base cache avoiding per-round rebuilding.
    pub base_cache: Option<&'a separate::BaseCache>,
    /// Cut separation, selection, and purging configuration.
    pub settings: settings::CutSettings,
    /// Optional cooperative cancellation flag polled across separators and CGLP subproblems.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> RoundRequest<'a> {
    /// Creates a [`RoundRequest`] with default [`settings::CutSettings`] and no cancellation flag.
    #[must_use]
    pub fn new(
        level: model_level::Id,
        validity: validity::Validity,
        structure: &'a structure::Structure,
        settings: settings::CutSettings,
    ) -> Self {
        Self {
            level,
            validity,
            structure,
            base_cache: None,
            settings,
            cancel: None,
        }
    }

    /// Attaches a precomputed [`separate::BaseCache`] so base inequalities reuse immutable row
    /// term slices across rounds.
    #[must_use]
    pub const fn with_base_cache(mut self, base_cache: Option<&'a separate::BaseCache>) -> Self {
        self.base_cache = base_cache;
        self
    }

    /// Attaches a cooperative cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a AtomicBool>) -> Self {
        self.cancel = cancel;
        self
    }
}

/// Result of one cutting-plane separation round returned by [`CutRound::run`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundOutcome {
    /// Per-family generated, applied, and work statistics for this round.
    pub stats: CutStats,
    /// References of cuts appended to `NodeLp` in this round.
    pub applied_refs: Vec<row_origin::RowRef>,
    /// Selection summary from `CutPool`.
    pub pool_selection: pool::PoolSelection,
    /// Termination status (`Completed`, `Cancelled`, or `NoIterate`).
    pub stop: RoundStop,
}

/// Stateless/reusable cutting-plane round driver operating over persistent [`pool::CutPool`] and
/// [`scheduler::CutScheduler`] instances.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CutRound;

impl CutRound {
    /// Creates a [`CutRound`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Executes one full cutting-plane separation, selection, and LP-append round on `lp`.
    ///
    /// Updates `pool`, `scheduler`, and `clock` deterministically.
    pub fn run(
        &self,
        lp: &mut lp_node::NodeLp,
        pool: &mut pool::CutPool,
        scheduler: &mut scheduler::CutScheduler,
        clock: &mut clock::WorkClock,
        request: RoundRequest<'_>,
    ) -> Result<RoundOutcome, cut::CutError> {
        if request
            .cancel
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            return Ok(RoundOutcome {
                stats: CutStats::new(),
                applied_refs: Vec::new(),
                pool_selection: pool::PoolSelection::default(),
                stop: RoundStop::Cancelled,
            });
        }

        let Some(point) = lp.iterate().map(|it| it.col_values()) else {
            return Ok(RoundOutcome {
                stats: CutStats::new(),
                applied_refs: Vec::new(),
                pool_selection: pool::PoolSelection::default(),
                stop: RoundStop::NoIterate,
            });
        };

        let problem_arc = std::sync::Arc::clone(lp.problem());
        let problem = problem_arc.as_ref();
        let col_sides = exact::read_col_bound_sides(lp);
        let row_sides = exact::read_row_bound_sides(lp);
        let lineage = lp.lineage().clone();
        let lineage_opt = lineage.node().map(|_| &lineage);

        let mut bases = match request.base_cache {
            Some(cache) => cache.collect(&row_sides, request.validity),
            None => separate::collect_base_inequalities(problem, &row_sides, request.validity),
        };
        if let Some(projected) =
            project_facility_bases(problem, &col_sides, &bases, request.validity, lineage_opt)
        {
            bases.extend(projected);
        }

        let cut_bases = if lineage_opt.is_none()
            && request.settings.families.runs(cut::SeparatorSlot::ZeroHalf)
        {
            collect_cut_bases(lp, pool, &point, &request, lineage_opt)
        } else {
            Vec::new()
        };
        let bases_with_cuts = (!cut_bases.is_empty()).then(|| {
            let mut combined = bases.clone();
            combined.extend(cut_bases);
            combined
        });
        let allocation = scheduler.allocate(request.settings.families);
        let density = scheduler.density_control();

        let round_settings = request.settings;

        let mut stats = CutStats::new();
        stats.rounds = 1;
        let mut candidates = Vec::new();
        let mut slot_work = [0_u64; cut::SEPARATOR_COUNT];
        let mut slot_generated = [0_u32; cut::SEPARATOR_COUNT];
        let mut slot_eff_milli = [0_u64; cut::SEPARATOR_COUNT];
        let mut round_work_spent = 0_u64;

        const SEPARATION_ORDER: [cut::SeparatorSlot; cut::SEPARATOR_COUNT] = [
            cut::SeparatorSlot::Gomory,
            cut::SeparatorSlot::Knapsack,
            cut::SeparatorSlot::Mir,
            cut::SeparatorSlot::Clique,
            cut::SeparatorSlot::ZeroHalf,
            cut::SeparatorSlot::Flow,
            cut::SeparatorSlot::StrongCg,
            cut::SeparatorSlot::Implied,
            cut::SeparatorSlot::Cglp,
        ];

        for slot in SEPARATION_ORDER {
            if request
                .cancel
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
            {
                clock.record(clock::CounterFamily::Cut, round_work_spent);
                return Ok(RoundOutcome {
                    stats,
                    applied_refs: Vec::new(),
                    pool_selection: pool::PoolSelection::default(),
                    stop: RoundStop::Cancelled,
                });
            }
            if !round_settings.families.runs(slot) {
                continue;
            }
            let fam_budget = allocation.family_budget(slot);
            if fam_budget == 0 {
                continue;
            }
            let cap_round = if allocation.round_budget() > 16_384 {
                allocation.round_budget().saturating_mul(5) / 4
            } else {
                allocation.round_budget()
            };
            let remaining_round = cap_round.saturating_sub(round_work_spent);
            if remaining_round == 0 {
                break;
            }
            let budget = fam_budget.min(remaining_round);
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(problem, request.structure),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(request.validity, request.level)
                    .with_lineage(lineage_opt),
            )
            .with_control(separate::PassControl::new(
                round_settings,
                budget,
                request.cancel,
            ));
            let sep_bases = match slot {
                cut::SeparatorSlot::ZeroHalf => {
                    bases_with_cuts.as_deref().unwrap_or(bases.as_slice())
                }
                _ => &bases,
            };
            let res = separate::run_separator(slot, lp, &env, sep_bases);
            round_work_spent = round_work_spent.saturating_add(res.work_spent);

            let idx = slot.index();
            if let Some(cell) = slot_work.get_mut(idx) {
                *cell = res.work_spent;
            }
            if let Some(cell) = stats.work_by_slot.get_mut(idx) {
                *cell = res.work_spent;
            }
            let gen_u32 = u32::try_from(res.cuts.len()).unwrap_or(u32::MAX);
            if let Some(cell) = slot_generated.get_mut(idx) {
                *cell = gen_u32;
            }
            if let Some(cell) = stats.generated.get_mut(idx) {
                *cell = u64::from(gen_u32);
            }
            let eff_sum_milli: u64 = res
                .cuts
                .iter()
                .map(|c| {
                    let e = c.efficacy(&point);
                    if e.is_finite() && e > 0.0 {
                        (e * 1_000.0).round().clamp(0.0, 1_000_000.0) as u64
                    } else {
                        0
                    }
                })
                .fold(0_u64, u64::saturating_add);
            if let Some(cell) = slot_eff_milli.get_mut(idx) {
                *cell = eff_sum_milli;
            }

            candidates.extend(res.cuts);
            if res.status == separate::SeparationStatus::Cancelled {
                clock.record(clock::CounterFamily::Cut, round_work_spent);
                return Ok(RoundOutcome {
                    stats,
                    applied_refs: Vec::new(),
                    pool_selection: pool::PoolSelection::default(),
                    stop: RoundStop::Cancelled,
                });
            }
        }

        clock.record(clock::CounterFamily::Cut, round_work_spent);

        let base_cap = request.settings.selection.round_cap.as_usize();
        let scaled_cap = if base_cap == 0 {
            0
        } else {
            let num = u64::from(density.round_cap_scale().numerator());
            let den = u64::from(density.round_cap_scale().denominator().get());
            let scaled = u128::from(u64::try_from(base_cap).unwrap_or(u64::MAX))
                .saturating_mul(u128::from(num))
                / u128::from(den);
            usize::try_from(scaled).unwrap_or(usize::MAX).max(1)
        };
        let min_eff = request
            .settings
            .selection
            .min_efficacy
            .approximate()
            .max(density.min_efficacy());

        let mut sel_req = pool::SelectionRequest::new(
            problem,
            &col_sides,
            request.level,
            lineage_opt,
            &point,
            candidates,
        )
        .with_config(round_settings)
        .with_round_index(scheduler.epoch_stats().rounds_completed);
        sel_req.overrides.min_efficacy = Some(min_eff);
        sel_req.overrides.round_cap = Some(scaled_cap);
        sel_req.overrides.max_cosine_scale = density.max_cosine_scale();

        let pool_selection = pool.select_and_commit(sel_req);
        let mut applied_refs = Vec::with_capacity(pool_selection.selected.len());
        let mut slot_applied = [0_u32; cut::SEPARATOR_COUNT];

        for (rref, cut) in &pool_selection.selected {
            let is_reoffered = rref
                .pool()
                .is_some_and(|pref| pool_selection.reoffered.contains(&pref));
            let is_tightened = rref
                .pool()
                .is_some_and(|pref| pool_selection.tightened.contains(&pref));
            let applied = match lp.is_cut_deactivated(*rref) {
                Some(true) if is_reoffered => {
                    lp.reactivate_cuts(&[*rref])?;
                    lp.rescope_cut(*rref, cut.validity());
                    true
                }
                Some(true) | Some(false) if is_tightened => {
                    lp.forget_deactivated_cuts(&[*rref])?;
                    let append_res =
                        lp.append_cut(cut.terms(), cut.upper(), cut.validity(), *rref)?;
                    pool.settle_append(*rref, append_res, pool::StickyMode::Freeable);
                    matches!(append_res, lp_node::CutAppended::Applied(_))
                }
                Some(_) => false,
                None => {
                    let append_res =
                        lp.append_cut(cut.terms(), cut.upper(), cut.validity(), *rref)?;
                    pool.settle_append(*rref, append_res, pool::StickyMode::Freeable);
                    matches!(append_res, lp_node::CutAppended::Applied(_))
                }
            };
            if applied {
                applied_refs.push(*rref);
                let idx = cut.separator().index();
                if let Some(cell) = slot_applied.get_mut(idx) {
                    *cell = cell.saturating_add(1);
                }
                if let Some(cell) = stats.applied.get_mut(idx) {
                    *cell = cell.saturating_add(1);
                }
            }
        }

        for slot in cut::SeparatorSlot::ALL {
            let idx = slot.index();
            let w = slot_work.get(idx).copied().unwrap_or(0);
            let g = slot_generated.get(idx).copied().unwrap_or(0);
            let a = slot_applied.get(idx).copied().unwrap_or(0);
            let e = slot_eff_milli.get(idx).copied().unwrap_or(0);
            if w > 0 || g > 0 || a > 0 {
                scheduler
                    .observe_separation(scheduler::SeparationObservation::new(slot, w, g, a, e));
            }
        }

        Ok(RoundOutcome {
            stats,
            applied_refs,
            pool_selection,
            stop: RoundStop::Completed,
        })
    }

    /// Completes a round after LP re-solve, aging/deactivating slack pool cuts and updating
    /// `scheduler` with dual progress.
    pub fn settle_post_resolve(
        &self,
        lp: &mut lp_node::NodeLp,
        pool: &mut pool::CutPool,
        scheduler: &mut scheduler::CutScheduler,
        fresh_refs: &[row_origin::RowRef],
        purge: settings::PurgeConfig,
        summary: scheduler::RoundOutcomeSummary,
    ) -> Result<usize, cut::CutError> {
        let fresh_pool: Vec<row_origin::PoolRef> =
            fresh_refs.iter().filter_map(|r| r.pool()).collect();
        let deactivated = pool.age_and_deactivate(lp, &fresh_pool, purge)?;
        scheduler.finish_round(summary);

        Ok(deactivated.len())
    }
}

#[derive(Clone, Copy)]
struct FacilityVarSub {
    bin: model_col::Id,
    var_is_binary: bool,
    a_var: i128,
    a_bin: i128,
    rhs: i128,
    row: cut::RowPremise,
    mult: i128,
    validity: validity::Validity,
}

fn is_unfixed_binary(
    problem: &problem::MipProblem,
    col_sides: &[lp_view::BoundSides],
    col: model_col::Id,
) -> bool {
    if !separate::is_binary_column(problem, col_sides, col) {
        return false;
    }
    col_sides.get(col.slot()).is_some_and(|sides| {
        !matches!((sides.exact_lower(), sides.exact_upper()), (Some(lo), Some(hi)) if lo == hi)
    })
}

fn project_facility_bases(
    problem: &problem::MipProblem,
    col_sides: &[lp_view::BoundSides],
    bases: &[separate::BaseInequality],
    scope_validity: validity::Validity,
    lineage: Option<&space_node::Lineage>,
) -> Option<Vec<separate::BaseInequality>> {
    let mut subs_by_var: BTreeMap<model_col::Id, Vec<FacilityVarSub>> = BTreeMap::new();
    let mut hub_degree: BTreeMap<model_col::Id, usize> = BTreeMap::new();
    let mut scanned_vub = 0_usize;

    for base in bases {
        if base.derivation.len() != 2 {
            continue;
        }
        scanned_vub = scanned_vub.saturating_add(1);
        if scanned_vub > MAX_VUB_SCAN_BASES {
            break;
        }
        let [(premise, mult)] = base.rows.as_slice() else {
            continue;
        };
        if *mult <= 0 {
            continue;
        }
        let Some(sub_validity) = join_validity_opt(base.validity, scope_validity, lineage) else {
            continue;
        };
        let mut terms = base.derivation.terms();
        let (Some((c0, a0)), Some((c1, a1)), None) = (terms.next(), terms.next(), terms.next())
        else {
            continue;
        };
        if a0 == 0 || a1 == 0 {
            continue;
        }
        let b0 = is_unfixed_binary(problem, col_sides, c0);
        let b1 = is_unfixed_binary(problem, col_sides, c1);
        let rhs = base.derivation.upper();

        if b0 != b1 {
            let (var, a_var, bin, a_bin) = if b1 {
                (c0, a0, c1, a1)
            } else {
                (c1, a1, c0, a0)
            };
            subs_by_var.entry(var).or_default().push(FacilityVarSub {
                bin,
                var_is_binary: false,
                a_var,
                a_bin,
                rhs,
                row: *premise,
                mult: *mult,
                validity: sub_validity,
            });
        } else if b0 && b1 && rhs == 0 {
            if a0 > 0 && a1 < 0 {
                *hub_degree.entry(c1).or_insert(0) += 1;
                subs_by_var.entry(c0).or_default().push(FacilityVarSub {
                    bin: c1,
                    var_is_binary: true,
                    a_var: a0,
                    a_bin: a1,
                    rhs,
                    row: *premise,
                    mult: *mult,
                    validity: sub_validity,
                });
            } else if a1 > 0 && a0 < 0 {
                *hub_degree.entry(c0).or_insert(0) += 1;
                subs_by_var.entry(c1).or_default().push(FacilityVarSub {
                    bin: c0,
                    var_is_binary: true,
                    a_var: a1,
                    a_bin: a0,
                    rhs,
                    row: *premise,
                    mult: *mult,
                    validity: sub_validity,
                });
            }
        }
    }

    if subs_by_var.is_empty() {
        return None;
    }

    subs_by_var.retain(|var, list| {
        let var_deg = hub_degree.get(var).copied().unwrap_or(0);
        list.retain(|sub| {
            !sub.var_is_binary
                || (var_deg == 0 && hub_degree.get(&sub.bin).copied().unwrap_or(0) >= 2)
        });
        !list.is_empty()
    });
    if subs_by_var.is_empty() {
        return None;
    }

    let mut seen_keys: BTreeSet<(Vec<(model_col::Id, i128)>, i128)> = BTreeSet::new();
    for base in bases {
        if base.derivation.len() >= 2
            && base.derivation.len() <= MAX_FACILITY_INPUT_LEN
            && base
                .derivation
                .terms()
                .all(|(c, _)| is_unfixed_binary(problem, col_sides, c))
        {
            let terms: Vec<(model_col::Id, i128)> = base.derivation.terms().collect();
            seen_keys.insert((terms, base.derivation.upper()));
        }
    }

    let mut projected = Vec::new();
    for base in bases {
        if projected.len() >= MAX_FACILITY_BASES {
            break;
        }
        let len = base.derivation.len();
        if !(2..=MAX_FACILITY_INPUT_LEN).contains(&len) {
            continue;
        }
        let Some(mut cur_validity) = join_validity_opt(base.validity, scope_validity, lineage)
        else {
            continue;
        };

        let mut net_terms: BTreeMap<model_col::Id, i128> = BTreeMap::new();
        let mut upper = base.derivation.upper();
        let mut rows = base.rows.clone();
        let mut substituted = 0_usize;
        let mut eliminated_non_binary = 0_usize;
        let mut failed = false;

        for (col, coeff) in base.derivation.terms() {
            let col_is_bin = is_unfixed_binary(problem, col_sides, col);
            let mut best_sub: Option<(bool, u128, i128, FacilityVarSub)> = None;
            if let Some(cands) = subs_by_var.get(&col) {
                for &sub in cands {
                    let sign_matches = (coeff < 0 && sub.a_var > 0) || (coeff > 0 && sub.a_var < 0);
                    if !sign_matches {
                        continue;
                    }
                    if col_is_bin && coeff > 0 {
                        continue;
                    }
                    let Some(abs_coeff) = coeff.checked_abs() else {
                        continue;
                    };
                    let Some(abs_var) = sub.a_var.checked_abs() else {
                        continue;
                    };
                    if abs_var == 0 || abs_coeff % abs_var != 0 {
                        continue;
                    }
                    let Some(scale) = abs_coeff.checked_div(abs_var) else {
                        continue;
                    };
                    let Some(scaled_bin) = scale.checked_mul(sub.a_bin) else {
                        continue;
                    };
                    let prefer_unit_scale = scale == 1;
                    let mag = scaled_bin.unsigned_abs();
                    let better = best_sub.as_ref().is_none_or(|(b_unit, b_mag, _, b_sub)| {
                        (prefer_unit_scale, *b_mag) > (*b_unit, mag)
                            || (prefer_unit_scale == *b_unit
                                && *b_mag == mag
                                && sub.bin < b_sub.bin)
                    });
                    if better {
                        best_sub = Some((prefer_unit_scale, mag, scale, sub));
                    }
                }
            }

            if let Some((_, _, scale, sub)) = best_sub {
                let Some(next_val) = join_validity_opt(cur_validity, sub.validity, lineage) else {
                    failed = true;
                    break;
                };
                let Some(delta_bin) = scale.checked_mul(sub.a_bin) else {
                    failed = true;
                    break;
                };
                let Some(delta_rhs) = scale.checked_mul(sub.rhs) else {
                    failed = true;
                    break;
                };
                let Some(next_upper) = upper.checked_add(delta_rhs) else {
                    failed = true;
                    break;
                };
                let Some(row_mult) = scale.checked_mul(sub.mult) else {
                    failed = true;
                    break;
                };
                let Some(next_bin_coeff) = net_terms
                    .get(&sub.bin)
                    .copied()
                    .unwrap_or(0)
                    .checked_add(delta_bin)
                else {
                    failed = true;
                    break;
                };
                cur_validity = next_val;
                upper = next_upper;
                rows.push((sub.row, row_mult));
                net_terms.insert(sub.bin, next_bin_coeff);
                substituted = substituted.saturating_add(1);
                if !col_is_bin {
                    eliminated_non_binary = eliminated_non_binary.saturating_add(1);
                }
                continue;
            }

            if col_is_bin
                || problem
                    .columns()
                    .get(col)
                    .is_some_and(|c| c.integrality() == model_col::Integrality::Integer)
                    && col_sides
                        .get(col.slot())
                        .and_then(|s| s.exact_lower().zip(s.exact_upper()))
                        .is_some_and(|(lo, hi)| lo == hi)
            {
                let Some(next_coeff) = net_terms.get(&col).copied().unwrap_or(0).checked_add(coeff)
                else {
                    failed = true;
                    break;
                };
                net_terms.insert(col, next_coeff);
            } else {
                failed = true;
                break;
            }
        }

        if failed || (substituted < 2 && eliminated_non_binary == 0) || substituted == 0 {
            continue;
        }
        let terms: Vec<(model_col::Id, i128)> =
            net_terms.into_iter().filter(|&(_, v)| v != 0).collect();
        let active_bin_terms = terms
            .iter()
            .filter(|&&(c, _)| is_unfixed_binary(problem, col_sides, c))
            .count();
        if !(2..=MAX_FACILITY_INPUT_LEN).contains(&terms.len())
            || active_bin_terms < 2
            || upper >= 0
            || !terms.iter().all(|&(_, v)| v < 0)
        {
            continue;
        }
        if !seen_keys.insert((terms.clone(), upper)) {
            continue;
        }
        let Some(deriv) = exact::Derivation::new(terms, upper) else {
            continue;
        };
        projected.push(separate::BaseInequality::new(deriv, rows, cur_validity));
    }

    (!projected.is_empty()).then_some(projected)
}

fn is_rank_one_proof(proof: &cut::CutProof) -> bool {
    match &proof.origin {
        cut::ProofOrigin::Combined(comb) => comb
            .rows
            .iter()
            .all(|(rp, _)| matches!(rp, cut::RowPremise::Problem { .. })),
        cut::ProofOrigin::Split(split) => split.arms.iter().all(|arm| {
            arm.weights
                .iter()
                .all(|(p, _)| !matches!(p, cut::SplitPremise::Row(cut::RowPremise::Cut { .. })))
        }),
    }
}

fn collect_cut_bases(
    lp: &lp_node::NodeLp,
    pool: &pool::CutPool,
    point: &[f64],
    request: &RoundRequest<'_>,
    lineage: Option<&space_node::Lineage>,
) -> Vec<separate::BaseInequality> {
    let active = lp.active_cuts_list();
    if active.is_empty() {
        return Vec::new();
    }
    let mut ranked: Vec<(f64, usize, usize, separate::BaseInequality)> = Vec::new();
    for (orig_idx, ac) in active.into_iter().enumerate() {
        if !matches!(
            ac.row_ref,
            row_origin::RowRef::Pool(_) | row_origin::RowRef::Local(_)
        ) {
            continue;
        }
        if !pool.proof(ac.row_ref).is_none_or(is_rank_one_proof) {
            continue;
        }
        if !structure::is_valid_at(ac.validity, request.level, lineage) {
            continue;
        }
        let Some(joined_val) = join_validity_opt(request.validity, ac.validity, lineage) else {
            continue;
        };
        if ac.terms.is_empty()
            || ac.terms.len() > MAX_CUT_BASE_LEN
            || ac.upper.saturating_abs() > MAX_CUT_BASE_COEFF
        {
            continue;
        }
        let mut act = 0.0_f64;
        let mut coeff_ok = true;
        for &(col, coeff) in &ac.terms {
            if coeff.saturating_abs() > MAX_CUT_BASE_COEFF {
                coeff_ok = false;
                break;
            }
            act += (coeff as f64) * point.get(col.slot()).copied().unwrap_or(0.0);
        }
        if !coeff_ok || !act.is_finite() {
            continue;
        }
        let slack = ((ac.upper as f64) - act).max(0.0);
        if !slack.is_finite() || slack >= CUT_BASE_SLACK_CAP {
            continue;
        }
        let Some(deriv) = exact::Derivation::of_active_cut(&ac) else {
            continue;
        };
        let base = separate::BaseInequality::new(
            deriv,
            vec![(cut::RowPremise::cut(ac.row_ref, ac.upper), 1)],
            joined_val,
        );
        ranked.push((slack, ac.terms.len(), orig_idx, base));
    }
    ranked.sort_by(|l, r| {
        l.0.total_cmp(&r.0)
            .then_with(|| l.1.cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
    });
    ranked.truncate(MAX_CUT_BASES);
    ranked.into_iter().map(|(_, _, _, base)| base).collect()
}

fn join_validity_opt(
    left: validity::Validity,
    right: validity::Validity,
    lineage: Option<&space_node::Lineage>,
) -> Option<validity::Validity> {
    match lineage {
        Some(lin) => left.join_along(right, lin),
        None => left.join(right),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::domain;
    use milp_core::model::{builder, column, level, row, value};
    use milp_core::row_origin;
    use milp_core::space::{node as space_node, validity};
    use milp_lp::{node, solver, structure};

    use crate::{cut, exact, pool, round, scheduler, settings};

    #[test]
    fn round_separates_fractional_knapsack_cut() {
        let mut pb = builder::Builder::new();
        let x = pb
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        let y = pb
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x, 2), (y, 2)],
            3,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = pb.objective(vec![(x, -3), (y, -2)]).unwrap();
        pb.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = Arc::new(pb.build());
        let root_level = level::Id::new(0);

        let mut lp = node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default()).unwrap();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let lp_out = lp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();

        let mut cut_pool = pool::CutPool::new();
        let mut cut_scheduler =
            scheduler::CutScheduler::new(16).with_node_entered(scheduler::ContextMode::Root);
        let stores = structure::Structure::new();
        let driver = round::CutRound::new();

        let outcome = driver
            .run(
                &mut lp,
                &mut cut_pool,
                &mut cut_scheduler,
                &mut clk,
                round::RoundRequest::new(
                    root_level,
                    problem.validity(),
                    &stores,
                    settings::CutSettings::standard(),
                ),
            )
            .unwrap();

        assert!(
            !outcome.applied_refs.is_empty(),
            "lp_out={lp_out:?}, stats={:?}, stop={:?}, sel={:?}",
            outcome.stats,
            outcome.stop,
            outcome.pool_selection
        );
    }

    #[test]
    fn round_replaces_lp_row_when_pooled_cut_tightens_in_place() {
        let mut pb = builder::Builder::new();
        let x = pb
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        let y = pb
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        let r0 = pb
            .add_row(row::Row::at_most(
                vec![(x, 2), (y, 2)],
                3,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let obj = pb.objective(vec![(x, -3), (y, -2)]).unwrap();
        let lvl = pb
            .level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let problem = Arc::new(pb.build());

        let mut lp = node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default()).unwrap();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let initial = lp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        assert!(matches!(initial, node::NodeOutcome::Optimal { .. }));

        let mut cut_pool = pool::CutPool::new();
        let proof = cut::CutProof::combined(
            problem.validity(),
            cut::CombinedProof::new(
                vec![(cut::RowPremise::problem(r0, domain::Side::Upper, 2, 3), 1)],
                Vec::new(),
                2,
                cut::RoundMode::IntegerRounded,
            ),
        );
        let loose_cut =
            cut::Cut::new(vec![(x, 1), (y, 1)], 2, cut::SeparatorSlot::Mir, proof).unwrap();
        let sides = crate::exact::read_col_bound_sides(&lp);
        let sel1 = cut_pool.select_and_commit(pool::SelectionRequest::new(
            &problem,
            &sides,
            lvl,
            None,
            &[2.0_f64, 2.0_f64],
            vec![loose_cut.clone()],
        ));
        let (rref, _) = *sel1.selected.first().unwrap();
        assert!(matches!(
            lp.append_cut(
                loose_cut.terms(),
                loose_cut.upper(),
                loose_cut.validity(),
                rref
            )
            .unwrap(),
            node::CutAppended::Applied(_)
        ));
        let _ = lp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();

        let mut cut_scheduler =
            scheduler::CutScheduler::new(16).with_node_entered(scheduler::ContextMode::Root);
        let stores = structure::Structure::new();
        let driver = round::CutRound::new();
        let outcome = driver
            .run(
                &mut lp,
                &mut cut_pool,
                &mut cut_scheduler,
                &mut clk,
                round::RoundRequest::new(
                    lvl,
                    problem.validity(),
                    &stores,
                    settings::CutSettings::standard(),
                ),
            )
            .unwrap();

        assert_eq!(outcome.stop, round::RoundStop::Completed);
        assert!(
            outcome.applied_refs.contains(&rref),
            "expected tightened pooled cut {rref:?} in applied_refs={:?}",
            outcome.applied_refs
        );
        assert_eq!(cut_pool.live_count(), 1);
        let pref = rref.pool().unwrap();
        assert_eq!(cut_pool.get(pref).unwrap().cut().upper(), 1);

        let after = lp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        assert!(
            matches!(
                after,
                node::NodeOutcome::Optimal {
                    safe_value: Some(ref val),
                    ..
                } if *val == value::Value::ratio(-3, 1).unwrap()
            ),
            "expected integer LP bound -3 after in-place RHS tightening, got {after:?}"
        );
    }

    #[test]
    fn projected_facility_bases_close_triangle_cover_gap_in_round() {
        let mut pb = builder::Builder::new();
        let u0 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let u1 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let u2 = pb.add_column(column::Column::binary().unwrap()).unwrap();

        let pairs = [(0usize, u0, u1), (1, u1, u2), (2, u0, u2)];
        let mut tag = 0_u32;
        for (_, ua, ub) in pairs {
            let xa = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Continuous).unwrap())
                .unwrap();
            let xb = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Continuous).unwrap())
                .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(xa, 1), (ua, -1)],
                0,
                row::Origin::Model(row::Tag::new(tag)),
            ))
            .unwrap();
            tag += 1;
            pb.add_row(row::Row::at_most(
                vec![(xb, 1), (ub, -1)],
                0,
                row::Origin::Model(row::Tag::new(tag)),
            ))
            .unwrap();
            tag += 1;
            pb.add_row(row::Row::equal(
                vec![(xa, 1), (xb, 1)],
                1,
                row::Origin::Model(row::Tag::new(tag)),
            ))
            .unwrap();
            tag += 1;
        }
        let obj = pb.objective(vec![(u0, 1), (u1, 1), (u2, 1)]).unwrap();
        let lvl = pb
            .level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let problem = Arc::new(pb.build());

        let mut lp = node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default()).unwrap();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let initial = lp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        assert!(matches!(
            initial,
            node::NodeOutcome::Optimal { safe_value: Some(ref val), .. }
                if *val == value::Value::ratio(3, 2).unwrap()
        ));

        let mut cut_pool = pool::CutPool::new();
        let mut cut_scheduler =
            scheduler::CutScheduler::new(16).with_node_entered(scheduler::ContextMode::Root);
        let stores = structure::Structure::new();
        let driver = round::CutRound::new();
        let outcome = driver
            .run(
                &mut lp,
                &mut cut_pool,
                &mut cut_scheduler,
                &mut clk,
                round::RoundRequest::new(
                    lvl,
                    problem.validity(),
                    &stores,
                    settings::CutSettings::standard(),
                ),
            )
            .unwrap();
        assert!(!outcome.applied_refs.is_empty());

        let after = lp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        assert!(
            matches!(
                after,
                node::NodeOutcome::Optimal {
                    safe_value: Some(ref val),
                    ..
                } if *val == value::Value::ratio(2, 1).unwrap()
            ),
            "expected triangle facility cover LP bound 2 after projected bases, got {after:?}"
        );
    }

    #[test]
    fn rank_two_cut_bases_ingest_active_cuts_and_respect_validity() {
        let mut pb = builder::Builder::new();
        let x0 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let x1 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let obj_row = pb
            .add_row(row::Row::at_most(
                vec![(x0, 1), (x1, -1)],
                0,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let obj = pb.objective(vec![(x0, -1), (x1, -1)]).unwrap();
        let lvl = pb
            .level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let problem = Arc::new(pb.build());
        let stores = Arc::new(structure::Structure::new());
        let mut lp = node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default()).unwrap();
        let cut_pool = pool::CutPool::new();

        // Append a valid Rank-1 active cut `x0 + x1 <= 1` and a stale Below-other-node cut.
        let r1_deriv = exact::Derivation::new([(x0, 1), (x1, 1)], 1).unwrap();
        let r1_proof = cut::CutProof::combined(
            problem.validity(),
            cut::CombinedProof::new(
                vec![(
                    cut::RowPremise::problem(obj_row, domain::Side::Upper, 1, 0),
                    1,
                )],
                Vec::new(),
                1,
                cut::RoundMode::Exact,
            ),
        );
        let r1_col_sides: Vec<_> = problem
            .columns()
            .iter()
            .map(|(_, c)| {
                node::view::BoundSides::new(
                    c.bounds(),
                    node::view::SideAuthority::Exact,
                    node::view::SideAuthority::Exact,
                )
            })
            .collect();
        let r1_cut = r1_deriv
            .into_cut(cut::SeparatorSlot::Mir, &problem, &r1_col_sides, r1_proof)
            .unwrap();
        let r1_ref = row_origin::RowRef::Pool(row_origin::PoolRef::new(0));
        lp.append_cut(r1_cut.terms(), r1_cut.upper(), problem.validity(), r1_ref)
            .unwrap();

        let other_node = space_node::NodeId::new(0, 99);
        let stale_validity = validity::Validity::below(other_node);
        let stale_ref = row_origin::RowRef::Pool(row_origin::PoolRef::new(1));
        lp.append_cut(&[(x0, 1)], 1, stale_validity, stale_ref)
            .unwrap();

        let root_lin = space_node::Lineage::root(space_node::NodeId::new(0, 0));
        let cur_lin = space_node::Lineage::below(&root_lin, space_node::NodeId::new(0, 1));
        let req = round::RoundRequest::new(
            lvl,
            validity::Validity::below(space_node::NodeId::new(0, 1)),
            &stores,
            settings::CutSettings::standard(),
        );

        let pt = [0.5_f64, 0.5_f64];
        let bases = super::collect_cut_bases(&lp, &cut_pool, &pt, &req, Some(&cur_lin));
        assert_eq!(bases.len(), 1);
        assert!(matches!(
            bases.first().unwrap().rows.first().unwrap().0,
            cut::RowPremise::Cut { row_ref, value: 1 } if row_ref == r1_ref
        ));
    }
}
