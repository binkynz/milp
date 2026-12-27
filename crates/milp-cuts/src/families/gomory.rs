//! Numerically safe Gomory mixed-integer cuts from optimal LP session tableau rows.
//!
//! Reads basis headers and `B^{-1}` rows strictly through [`session::LpTableau`],
//! scales rational multipliers into exact bounded integers, reconciles node vs. level bound
//! authorities, applies exact `i128` complemented MIR rounding, and attaches full proof metadata.
//!
//! # References
//!
//! - Ralph E. Gomory (1960). An algorithm for the mixed integer problem. Research Memorandum
//!   RM-2597, The RAND Corporation, Santa Monica.
//! - William Cook, Sanjeeb Dash, Ricardo Fukasawa, Marcos Goycoolea (2009). Numerically safe
//!   Gomory mixed-integer cuts. INFORMS Journal on Computing 21(4):641-649.
//! - Leon Eifler, Ambros Gleixner (2024). Safe and verified Gomory mixed-integer cuts in a
//!   rational mixed-integer program framework. SIAM Journal on Optimization 34(1):742-763.

pub(crate) mod tableau;

mod derive;
mod multipliers;

use std::collections::BTreeMap;

use milp_core::clock;
use milp_core::problem::column;
use milp_core::row_origin;
use milp_core::space::validity;
use milp_core::util;
use milp_exact::integer;
use milp_model::kernel::{cut, cut_proof};
use milp_model::lp_bridge::{basis, session};

use crate::env as separate;
use crate::families::gomory::tableau as gomory_tableau;
use crate::{exact, settings};

pub(super) const BOUND_MAGNITUDE_LIMIT: i64 = 1_i64 << 50;

/// Smooth row-count taper for extra Gomory cut support allowance above `max_support`.
struct SupportBudgetPolicy {
    full_bonus_rows: usize,
    floor_bonus_rows: usize,
    floor_divisor: usize,
}

impl SupportBudgetPolicy {
    const FULL_BONUS_ROWS: usize = 512;
    const FLOOR_BONUS_ROWS: usize = 2_048;
    const FLOOR_DIVISOR: usize = 4;

    const DEFAULT: Self = Self {
        full_bonus_rows: Self::FULL_BONUS_ROWS,
        floor_bonus_rows: Self::FLOOR_BONUS_ROWS,
        floor_divisor: Self::FLOOR_DIVISOR,
    };

    fn bonus(&self, rows: usize, cols: usize) -> usize {
        let floor_bonus = cols / self.floor_divisor.max(1);
        if rows <= self.full_bonus_rows || self.floor_bonus_rows <= self.full_bonus_rows {
            cols
        } else if rows >= self.floor_bonus_rows {
            floor_bonus
        } else {
            let span =
                util::sat_u64(self.floor_bonus_rows.saturating_sub(self.full_bonus_rows)).max(1);
            let remaining = u64::try_from(self.floor_bonus_rows.saturating_sub(rows)).unwrap_or(0);
            let extra = util::sat_u64(cols.saturating_sub(floor_bonus));
            let taper = u128::from(extra).saturating_mul(u128::from(remaining)) / u128::from(span);

            floor_bonus.saturating_add(usize::try_from(taper).unwrap_or(usize::MAX))
        }
    }
}

/// Largest cut support admitted: the base limit plus its smooth bonus, under the round's cap.
fn support_limit(env: &separate::SeparationEnv<'_>) -> usize {
    let cfg = env.control.settings.gomory;
    let rows = env.model.problem.constraints().linear_count();
    let cols = env.model.problem.columns().len();
    let nnz_mult = usize::try_from(env.control.settings.policy.budget.nnz_mult.get()).unwrap_or(8);
    let nnz_cap = rows.max(1).saturating_add(cols).saturating_mul(nnz_mult);
    let smooth = cfg
        .max_support
        .as_usize()
        .saturating_add(SupportBudgetPolicy::DEFAULT.bonus(rows, cols))
        .min(nnz_cap);

    cfg.support_cap
        .map_or(smooth, |cap| smooth.min(cap.as_usize()))
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CandidateRow {
    position_slot: u32,
    var: gomory_tableau::TableauVar,
    score: f64,
}

/// Active LP session row mapping associating appended [`basis::DynamicRowId`] handles
/// with pool cut snapshots during tableau separation.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct TableauRowMapping<'a> {
    /// Appended active cut mapping dynamic session row handles to [`separate::ActiveCutSnapshot`].
    pub active_cut_rows: Vec<(basis::DynamicRowId, separate::ActiveCutSnapshot<'a>)>,
}

impl<'a> TableauRowMapping<'a> {
    /// Constructs a [`TableauRowMapping`] with appended active cut mappings.
    #[must_use]
    pub const fn new(
        active_cut_rows: Vec<(basis::DynamicRowId, separate::ActiveCutSnapshot<'a>)>,
    ) -> Self {
        Self { active_cut_rows }
    }

    /// Creates an empty [`TableauRowMapping`] with zero appended cut rows.
    #[must_use]
    pub const fn empty() -> Self {
        Self::new(Vec::new())
    }
}

pub(super) enum DeriveOutcome {
    Cut(Box<cut::Cut>),
    NoCut,
    SkippedBudget,
    Stopped,
}

/// Incremental work meter with abort-only frame-expiry checks for Gomory separation.
///
/// Stop caps are consulted solely to stop promptly and never to rank, defer, or select candidates;
/// enclosing budget frames size the scan and inversion slices strictly deterministically.
pub(super) struct GomoryMeter<'a> {
    pub(super) work: u64,
    budget: u64,
    clock: Option<&'a mut clock::DetClock>,
}

impl<'a> GomoryMeter<'a> {
    pub(super) fn new(budget: u64, clock: Option<&'a mut clock::DetClock>) -> Self {
        Self {
            work: 0,
            budget,
            clock,
        }
    }

    pub(super) fn charge(&mut self, ops: u64) {
        if ops == 0 {
            return;
        }
        self.work = self.work.saturating_add(ops);
        if let Some(clk) = self.clock.as_deref_mut() {
            clk.record(clock::CounterFamily::Cut, ops);
        }
    }

    pub(super) fn is_expired(&self) -> bool {
        self.clock
            .as_deref()
            .is_some_and(clock::DetClock::is_frame_expired)
    }

    /// Whether the pass was cancelled or its frame expired.
    fn must_stop(&self, env: &separate::SeparationEnv<'_>) -> bool {
        env.is_cancelled() || self.is_expired()
    }

    /// Ends the pass with `cuts`, reporting cancellation when it was signaled.
    fn finish(
        &self,
        env: &separate::SeparationEnv<'_>,
        cuts: Vec<cut::Cut>,
    ) -> separate::SeparationResult {
        if env.is_cancelled() {
            separate::SeparationResult::cancelled(cuts, self.work)
        } else {
            separate::SeparationResult::completed(cuts, self.work)
        }
    }

    pub(super) fn frame_remaining_ops(&self) -> Option<u64> {
        let clk = self.clock.as_deref()?;
        let rem_sub = clk.frame_budget_remaining_sub_ticks()?;
        let rate = u64::from(clk.weights().rate(clock::CounterFamily::Cut)).max(1);
        Some(rem_sub / rate)
    }

    pub(super) const fn budget(&self) -> u64 {
        self.budget
    }

    pub(super) const fn fits_pass_budget(&self, est_ops: u64) -> bool {
        est_ops <= self.budget
    }
}

/// Separates exact Gomory mixed-integer cuts from an optimal [`session::LpSession`] tableau.
#[must_use]
pub fn separate_session(
    lp_session: &mut session::LpSession,
    mapping: &TableauRowMapping<'_>,
    env: &separate::SeparationEnv<'_>,
) -> separate::SeparationResult {
    separate_session_clocked(lp_session, mapping, env, None)
}

/// Separates exact Gomory mixed-integer cuts while charging work incrementally onto `det_clock`;
/// stop caps abort promptly without steering choice, while enclosing budget frames cap scan and inversion slices.
pub(crate) fn separate_session_clocked(
    lp_session: &mut session::LpSession,
    mapping: &TableauRowMapping<'_>,
    env: &separate::SeparationEnv<'_>,
    det_clock: Option<&mut clock::DetClock>,
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    if env.is_cancelled() {
        return separate::SeparationResult::cancelled(Vec::new(), 0);
    }
    let mut meter = GomoryMeter::new(env.control.budget, det_clock);
    if meter.is_expired() {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }

    let mut active_cuts: BTreeMap<row_origin::RowRef, separate::ActiveCutSnapshot<'_>> =
        BTreeMap::new();
    let mut dynamic_to_cut: BTreeMap<basis::DynamicRowId, row_origin::RowRef> = BTreeMap::new();
    for (dyn_id, snap) in &mapping.active_cut_rows {
        // A multiplier on a cut outside the pass's scope would void its whole tableau row;
        // inside the tree, also gate chaining to rank-1 proofs and exact user lazy rows.
        if admits_cut_row(env, snap.validity, snap.proof) {
            dynamic_to_cut.insert(*dyn_id, snap.row_ref);
            active_cuts.insert(snap.row_ref, snap.clone());
        }
    }

    let Some(mut tab) = lp_session.tableau(env.model.problem) else {
        return separate::SeparationResult::completed(Vec::new(), 0);
    };
    let col_statuses = tab.col_statuses().to_vec();
    let row_statuses = tab.constraint_row_statuses().to_vec();
    let candidates = rank_candidates(env, &tab, &mut meter);
    let inv_rows = read_inverse_rows(env, &mut tab, &candidates, &dynamic_to_cut, &mut meter);
    if meter.must_stop(env) {
        return meter.finish(env, Vec::new());
    }

    // Level-scoped Gomory cuts read the model's own column boxes; build that view once per pass
    // (one sweep over the columns) instead of once per rounding trial.
    let level_sides = if inv_rows.is_empty() {
        None
    } else {
        derive::level_bound_sides(env, &mut meter)
    };
    if meter.must_stop(env) {
        return meter.finish(env, Vec::new());
    }
    let bound_sides = level_sides.as_deref().unwrap_or(env.relaxation.col_sides);
    let ctx = gomory_tableau::GomoryContext {
        env,
        statuses: gomory_tableau::TableauStatuses {
            active_cuts: &active_cuts,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
        },
        limits: limits_of(env),
    };

    derive_cuts(&ctx, inv_rows, bound_sides, meter)
}

/// Whether an active cut of the given `validity` and `proof` may take part in this pass's
/// aggregations. Inside the search tree (`lineage.is_some()`), only cuts carrying rank-1 proof
/// evidence or exact user lazy-row evidence are chained; higher-rank and uncertified cuts
/// (including carried cuts and uncertified mixed-integer cuts) are excluded there.
fn admits_cut_row(
    env: &separate::SeparationEnv<'_>,
    validity: validity::Validity,
    proof: Option<&cut_proof::CutProof>,
) -> bool {
    let scope_ok = env.is_active(validity)
        && (env.control.settings.gomory.scope == settings::GomoryScope::Node
            || validity.region() == validity::Region::Global);
    let rank_ok = env.scope.lineage.is_none()
        || proof.is_some_and(|p| {
            p.is_rank_one() || matches!(p.evidence, cut_proof::ProofEvidence::Lazy)
        });
    scope_ok && rank_ok
}

fn limits_of(env: &separate::SeparationEnv<'_>) -> gomory_tableau::GomoryLimits {
    let cfg = env.control.settings.gomory;
    gomory_tableau::GomoryLimits {
        away_rhs: crate::settings::ppm_to_f64(cfg.away_rhs),
        min_eff: cfg.min_efficacy.approximate(),
        max_support: support_limit(env),
        max_range: u128::from(cfg.max_range),
    }
}

/// Basis rows with a fractional integer basic variable, best score first, up to the pass limit.
fn rank_candidates<'e>(
    env: &separate::SeparationEnv<'_>,
    tab: &session::LpTableau<'e>,
    meter: &mut GomoryMeter<'_>,
) -> Vec<(CandidateRow, session::LpTableauPosition<'e>)> {
    let cfg = env.control.settings.gomory;
    let away = crate::settings::ppm_to_f64(cfg.away);
    let header = tab.header();
    let budget = env.control.budget;
    let base_budget = budget.checked_div(3).unwrap_or(budget).max(budget.min(64));
    let header_budget = match meter.frame_remaining_ops() {
        Some(rem) if rem < budget => base_budget.min((rem / 3).max(rem.min(8))),
        _ => base_budget,
    };
    let mut candidates = Vec::new();
    for (scan_idx, (pos, basic)) in header.into_iter().enumerate() {
        if scan_idx % 8 == 0 {
            meter.charge(1);
            if meter.work >= header_budget || meter.must_stop(env) {
                break;
            }
        }
        let Some(basic) = basic else {
            continue;
        };
        let (var, distance) = match basic {
            session::LpTableauBasic::Column(col) => (
                gomory_tableau::TableauVar::Column(col),
                column_distance(env, col),
            ),
            session::LpTableauBasic::ProblemRow(cid) => {
                let var = gomory_tableau::TableauVar::ProblemRow(cid);
                let Some(terms) = gomory_tableau::constraint_terms(env.model.problem, cid) else {
                    continue;
                };
                // Integrality sweep, gcd fold, and activity sum each touch every term.
                meter.charge(util::sat_u64(terms.len()));
                if meter.must_stop(env) {
                    break;
                }
                (var, row_distance(env, terms))
            }
        };
        let Some(frac) = distance.filter(|f| f.is_finite() && *f >= away) else {
            continue;
        };
        let weight = tab.edge_weight(&pos).unwrap_or(1.0);
        let row = CandidateRow {
            position_slot: pos.slot(),
            var,
            score: frac / weight.max(1e-6).sqrt(),
        };
        candidates.push((row, pos));
    }

    util::sort_by_score_desc(&mut candidates, |(c, _)| c.score, |(c, _)| c.position_slot);
    candidates.truncate(cfg.candidates.as_usize());

    candidates
}

/// Distance of an integer column from its nearest integer, or `None` for a continuous column.
fn column_distance(env: &separate::SeparationEnv<'_>, col: column::Id) -> Option<f64> {
    let val = env.relaxation.value(col);

    separate::is_integer_column(env.model.problem, col).then(|| (val - val.round()).abs())
}

/// Distance of a row's activity from the nearest value integer columns can reach, or `None` when
/// the row is empty or has a continuous column.
fn row_distance(
    env: &separate::SeparationEnv<'_>,
    terms: gomory_tableau::RowTerms<'_>,
) -> Option<f64> {
    if terms.is_empty() || !terms.all(|c, _| separate::is_integer_column(env.model.problem, c)) {
        return None;
    }
    let gcd = terms.fold(0_u64, |acc, _, v| integer::gcd_u64(acc, v.unsigned_abs()));
    let act = terms.fold(0.0_f64, |acc, c, v| {
        acc + (v as f64) * env.relaxation.value(c)
    });
    let scaled = act / (gcd.max(1) as f64);

    Some((scaled - scaled.round()).abs())
}

/// Row multipliers of one candidate's `B^{-1}` row.
type InverseRow = Vec<(gomory_tableau::TableauRowOrigin, f64)>;

/// Reads the `B^{-1}` row of each candidate until three fifths of the pass budget are spent.
fn read_inverse_rows<'e>(
    env: &separate::SeparationEnv<'_>,
    tab: &mut session::LpTableau<'e>,
    candidates: &[(CandidateRow, session::LpTableauPosition<'e>)],
    dynamic_to_cut: &BTreeMap<basis::DynamicRowId, row_origin::RowRef>,
    meter: &mut GomoryMeter<'_>,
) -> Vec<(CandidateRow, InverseRow)> {
    let budget = env.control.budget;
    let base_budget = budget
        .saturating_mul(3)
        .checked_div(5)
        .unwrap_or(budget)
        .max(budget.min(128));
    let inv_budget = match meter.frame_remaining_ops() {
        Some(rem) if meter.work.saturating_add(rem) < budget => {
            base_budget.min(meter.work.saturating_add(rem.saturating_mul(3) / 5))
        }
        _ => base_budget,
    };
    let mut rows = Vec::new();
    for (cand, pos) in candidates {
        if meter.must_stop(env) || meter.work >= inv_budget {
            break;
        }
        let Some(raw) = tab.inverse_row(pos).filter(|raw| !raw.is_empty()) else {
            continue;
        };
        meter.charge(u64::try_from(raw.len()).unwrap_or(0).saturating_mul(2));
        if meter.must_stop(env) {
            break;
        }
        let mut mapped = Vec::with_capacity(raw.len());
        for (origin, rho) in raw {
            match origin {
                session::LpTableauRowOrigin::Problem(cid) => {
                    mapped.push((gomory_tableau::TableauRowOrigin::Problem(cid), rho));
                }
                session::LpTableauRowOrigin::Dynamic(dyn_id) => {
                    if let Some(&rref) = dynamic_to_cut.get(&dyn_id) {
                        mapped.push((gomory_tableau::TableauRowOrigin::Cut(rref), rho));
                    }
                }
            }
        }
        if !mapped.is_empty() {
            rows.push((*cand, mapped));
        }
    }

    rows
}

fn derive_cuts(
    ctx: &gomory_tableau::GomoryContext<'_>,
    inv_rows: Vec<(CandidateRow, InverseRow)>,
    bound_sides: &[exact::BoundSides],
    mut meter: GomoryMeter<'_>,
) -> separate::SeparationResult {
    let env = ctx.env;
    let mut cuts = Vec::new();
    let mut row_norms: BTreeMap<gomory_tableau::TableauRowOrigin, u64> = BTreeMap::new();
    for (cand, rho) in inv_rows {
        if meter.must_stop(env) {
            return meter.finish(env, cuts);
        }
        match derive::derive_gmi_cut(ctx, cand, &rho, bound_sides, &mut row_norms, &mut meter) {
            DeriveOutcome::Cut(c) => cuts.push(*c),
            DeriveOutcome::NoCut | DeriveOutcome::SkippedBudget => {}
            DeriveOutcome::Stopped => return meter.finish(env, cuts),
        }
        if meter.work >= env.control.budget {
            break;
        }
    }

    separate::SeparationResult::completed(cuts, meter.work)
}

/// Derives a single numerically safe Gomory mixed-integer cut directly from an explicit
/// `B^{-1}` row multiplier vector `(TableauRowOrigin, f64)` and basis status snapshot.
#[must_use]
pub fn separate_explicit_row(
    env: &separate::SeparationEnv<'_>,
    basic_var: gomory_tableau::TableauVar,
    raw_rho: &[(gomory_tableau::TableauRowOrigin, f64)],
    col_statuses: &[Option<basis::BasisStatus>],
    row_statuses: &[Option<basis::BasisStatus>],
    active_cuts: &[separate::ActiveCutSnapshot<'_>],
) -> Option<cut::Cut> {
    let active_map: BTreeMap<row_origin::RowRef, separate::ActiveCutSnapshot<'_>> = active_cuts
        .iter()
        .filter(|ac| admits_cut_row(env, ac.validity, ac.proof))
        .map(|ac| (ac.row_ref, ac.clone()))
        .collect();
    let ctx = gomory_tableau::GomoryContext {
        env,
        statuses: gomory_tableau::TableauStatuses {
            active_cuts: &active_map,
            col_statuses,
            row_statuses,
        },
        limits: limits_of(env),
    };
    let mut meter = GomoryMeter::new(env.control.budget, None);
    let level_sides = derive::level_bound_sides(env, &mut meter);
    let bound_sides = level_sides.as_deref().unwrap_or(env.relaxation.col_sides);
    let mut row_norms: BTreeMap<gomory_tableau::TableauRowOrigin, u64> = BTreeMap::new();
    match derive::derive_gmi_cut(
        &ctx,
        CandidateRow {
            position_slot: 0,
            var: basic_var,
            score: 1.0,
        },
        raw_rho,
        bound_sides,
        &mut row_norms,
        &mut meter,
    ) {
        DeriveOutcome::Cut(c) => Some(*c),
        DeriveOutcome::NoCut | DeriveOutcome::SkippedBudget | DeriveOutcome::Stopped => None,
    }
}

#[cfg(test)]
mod tests;
