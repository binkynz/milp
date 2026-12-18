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

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};
use milp_exact::integer;

use crate::cuts::{cut, exact, gomory_tableau, separate, settings};
use crate::kernel::structure;
use crate::lp_bridge::{basis, session};

const BOUND_MAGNITUDE_LIMIT: i64 = 1_i64 << 50;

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
            let span = u64::try_from(self.floor_bonus_rows.saturating_sub(self.full_bonus_rows))
                .unwrap_or(u64::MAX)
                .max(1);
            let remaining = u64::try_from(self.floor_bonus_rows.saturating_sub(rows)).unwrap_or(0);
            let extra = u64::try_from(cols.saturating_sub(floor_bonus)).unwrap_or(u64::MAX);
            let taper = u128::from(extra).saturating_mul(u128::from(remaining)) / u128::from(span);

            floor_bonus.saturating_add(usize::try_from(taper).unwrap_or(usize::MAX))
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CandidateRow {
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

/// Separates exact Gomory mixed-integer cuts from an optimal [`session::LpSession`] tableau.
#[must_use]
pub fn separate_session(
    lp_session: &mut session::LpSession,
    mapping: &TableauRowMapping<'_>,
    env: &separate::SeparationEnv<'_>,
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    if env.is_cancelled() {
        return separate::SeparationResult::cancelled(Vec::new(), 0);
    }

    let cfg = env.control.settings.gomory;
    let away = cfg.away.approximate();
    let max_cand = cfg.candidates.as_usize();

    let mut active_cuts: BTreeMap<row_origin::RowRef, separate::ActiveCutSnapshot<'_>> =
        BTreeMap::new();
    let mut dynamic_to_cut: BTreeMap<basis::DynamicRowId, row_origin::RowRef> = BTreeMap::new();
    for (dyn_id, snap) in &mapping.active_cut_rows {
        dynamic_to_cut.insert(*dyn_id, snap.row_ref);
        if structure::is_valid_at(snap.validity, env.scope.level, env.scope.lineage)
            && (cfg.scope == settings::GomoryScope::Node
                || snap.validity.region() == validity::Region::Global)
        {
            active_cuts.insert(snap.row_ref, snap.clone());
        }
    }

    let col_statuses: Vec<Option<basis::BasisStatus>>;
    let row_statuses: Vec<Option<basis::BasisStatus>>;
    let mut cut_statuses: BTreeMap<row_origin::RowRef, basis::BasisStatus> = BTreeMap::new();
    let mut candidates = Vec::new();
    let mut inv_rows: Vec<(CandidateRow, Vec<(gomory_tableau::TableauRowOrigin, f64)>)> =
        Vec::new();
    let mut work: u64;

    {
        let Some(mut tab) = lp_session.tableau(env.model.problem) else {
            return separate::SeparationResult::completed(Vec::new(), 0);
        };
        col_statuses = tab.col_statuses().to_vec();
        row_statuses = tab.constraint_row_statuses().to_vec();
        for &(dyn_id, st) in tab.dynamic_row_statuses() {
            if let Some(&rref) = dynamic_to_cut.get(&dyn_id) {
                cut_statuses.insert(rref, st);
            }
        }

        let header = tab.header();
        let header_budget = env
            .control
            .budget
            .checked_div(3)
            .unwrap_or(env.control.budget)
            .max(env.control.budget.min(64));
        work = 0;
        let mut positions = Vec::new();

        for (scan_idx, (pos, basic)) in header.into_iter().enumerate() {
            if scan_idx % 8 == 0 {
                work = work.saturating_add(1);
                if work >= header_budget || env.is_cancelled() {
                    break;
                }
            }
            let pos_slot = pos.slot();
            positions.push((pos_slot, pos));
            let Some(basic_var) = basic else {
                continue;
            };
            let (var, frac, weight) = match basic_var {
                session::LpTableauBasic::Column(col) => {
                    let Some(cdef) = env.model.problem.columns().get(col) else {
                        continue;
                    };
                    if cdef.integrality() != column::Integrality::Integer {
                        continue;
                    }
                    let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
                    let frac = (val - val.round()).abs();
                    if !frac.is_finite() || frac < away {
                        continue;
                    }
                    (
                        gomory_tableau::TableauVar::Column(col),
                        frac,
                        tab.edge_weight(&pos).unwrap_or(1.0),
                    )
                }
                session::LpTableauBasic::ProblemRow(cid) => {
                    let Some(con) = env.model.problem.constraints().get(cid) else {
                        continue;
                    };
                    let terms = match con.kind() {
                        constraint::ConstraintKind::Linear(lin) => lin.terms().to_vec(),
                        constraint::ConstraintKind::Cardinality(card) => {
                            card.columns().iter().map(|&c| (c, 1_i64)).collect()
                        }
                        _ => continue,
                    };
                    // Copy, integrality sweep, gcd fold, and activity sum each touch every term.
                    work = work.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                    if terms.is_empty()
                        || !terms.iter().all(|&(c, _)| {
                            env.model.problem.columns().get(c).is_some_and(|col| {
                                col.integrality() == column::Integrality::Integer
                            })
                        })
                    {
                        continue;
                    }
                    let gcd_u64 = terms.iter().fold(0_u64, |acc, &(_, v)| {
                        integer::gcd_u64(acc, v.unsigned_abs())
                    });
                    let div_f = (gcd_u64.max(1)) as f64;
                    let act: f64 = terms
                        .iter()
                        .map(|&(c, v)| {
                            (v as f64) * env.relaxation.point.get(c.slot()).copied().unwrap_or(0.0)
                        })
                        .sum();
                    let scaled = act / div_f;
                    let frac = (scaled - scaled.round()).abs();
                    if !frac.is_finite() || frac < away {
                        continue;
                    }
                    (
                        gomory_tableau::TableauVar::ProblemRow(cid),
                        frac,
                        tab.edge_weight(&pos).unwrap_or(1.0),
                    )
                }
            };
            let score = frac / weight.max(1e-6).sqrt();
            candidates.push(CandidateRow {
                position_slot: pos_slot,
                var,
                score,
            });
        }

        candidates.sort_by(|l, r| {
            r.score
                .total_cmp(&l.score)
                .then_with(|| l.position_slot.cmp(&r.position_slot))
        });
        candidates.truncate(max_cand);

        let inv_budget = env
            .control
            .budget
            .saturating_mul(3)
            .checked_div(5)
            .unwrap_or(env.control.budget)
            .max(env.control.budget.min(128));
        let pos_map: BTreeMap<u32, session::LpTableauPosition<'_>> =
            positions.into_iter().collect();
        for cand in &candidates {
            if env.is_cancelled() || work >= inv_budget {
                break;
            }
            let Some(pos_ref) = pos_map.get(&cand.position_slot) else {
                continue;
            };
            if let Some(raw_buf) = tab.inverse_row(pos_ref)
                && !raw_buf.is_empty()
            {
                work = work
                    .saturating_add(u64::try_from(raw_buf.len()).unwrap_or(0).saturating_mul(2));
                let mut mapped = Vec::with_capacity(raw_buf.len());
                for (orig, rho_val) in raw_buf {
                    match orig {
                        session::LpTableauRowOrigin::Problem(cid) => {
                            mapped.push((gomory_tableau::TableauRowOrigin::Problem(cid), rho_val));
                        }
                        session::LpTableauRowOrigin::Dynamic(dyn_id) => {
                            if let Some(&rref) = dynamic_to_cut.get(&dyn_id) {
                                mapped.push((gomory_tableau::TableauRowOrigin::Cut(rref), rho_val));
                            }
                        }
                    }
                }
                if !mapped.is_empty() {
                    inv_rows.push((*cand, mapped));
                }
            }
        }
    }

    if env.is_cancelled() {
        return separate::SeparationResult::cancelled(Vec::new(), work);
    }

    let max_support_cfg = cfg.max_support.as_usize();
    let rows_cnt = env.model.problem.constraints().linear_count();
    let cols_cnt = env.model.problem.columns().len();
    let nnz_mult = usize::try_from(env.control.settings.policy.budget_nnz_mult.get()).unwrap_or(8);
    let nnz_cap = rows_cnt
        .max(1)
        .saturating_add(cols_cnt)
        .saturating_mul(nnz_mult);
    let support_bonus = SupportBudgetPolicy::DEFAULT.bonus(rows_cnt, cols_cnt);
    let limits = gomory_tableau::GomoryLimits {
        away_rhs: cfg.away_rhs.approximate(),
        min_eff: cfg.min_efficacy.approximate(),
        max_support: max_support_cfg.saturating_add(support_bonus).min(nnz_cap),
        max_range: u128::from(cfg.max_range),
    };
    let statuses = gomory_tableau::TableauStatuses {
        active_cuts: &active_cuts,
        col_statuses: &col_statuses,
        row_statuses: &row_statuses,
        cut_statuses: &cut_statuses,
    };
    let ctx = gomory_tableau::GomoryContext {
        env,
        statuses,
        limits,
    };

    // Level-scoped Gomory cuts read the model's own column boxes; build that view once per pass
    // (one sweep over the columns) instead of once per rounding trial.
    let level_sides = if inv_rows.is_empty() {
        None
    } else {
        level_bound_sides(env, &mut work)
    };
    let bound_sides = level_sides.as_deref().unwrap_or(env.relaxation.col_sides);

    let mut cuts = Vec::new();
    let mut row_norms: BTreeMap<gomory_tableau::TableauRowOrigin, u64> = BTreeMap::new();
    for (cand, raw_rho) in inv_rows {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if let Some(c) =
            derive_gmi_cut(&ctx, cand, &raw_rho, bound_sides, &mut row_norms, &mut work)
        {
            cuts.push(c);
        }
        if work >= env.control.budget {
            break;
        }
    }

    separate::SeparationResult::completed(cuts, work)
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
    let cfg = env.control.settings.gomory;
    let active_map: BTreeMap<row_origin::RowRef, separate::ActiveCutSnapshot<'_>> = active_cuts
        .iter()
        .filter(|ac| {
            structure::is_valid_at(ac.validity, env.scope.level, env.scope.lineage)
                && (cfg.scope == settings::GomoryScope::Node
                    || ac.validity.region() == validity::Region::Global)
        })
        .map(|ac| (ac.row_ref, ac.clone()))
        .collect();
    let cut_statuses = BTreeMap::new();
    let max_support_cfg = cfg.max_support.as_usize();
    let rows_cnt = env.model.problem.constraints().linear_count();
    let cols_cnt = env.model.problem.columns().len();
    let nnz_mult = usize::try_from(env.control.settings.policy.budget_nnz_mult.get()).unwrap_or(8);
    let nnz_cap = rows_cnt
        .max(1)
        .saturating_add(cols_cnt)
        .saturating_mul(nnz_mult);
    let support_bonus = SupportBudgetPolicy::DEFAULT.bonus(rows_cnt, cols_cnt);
    let limits = gomory_tableau::GomoryLimits {
        away_rhs: cfg.away_rhs.approximate(),
        min_eff: cfg.min_efficacy.approximate(),
        max_support: max_support_cfg.saturating_add(support_bonus).min(nnz_cap),
        max_range: u128::from(cfg.max_range),
    };
    let statuses = gomory_tableau::TableauStatuses {
        active_cuts: &active_map,
        col_statuses,
        row_statuses,
        cut_statuses: &cut_statuses,
    };
    let ctx = gomory_tableau::GomoryContext {
        env,
        statuses,
        limits,
    };
    let mut work = 0_u64;
    let level_sides = level_bound_sides(env, &mut work);
    let bound_sides = level_sides.as_deref().unwrap_or(env.relaxation.col_sides);
    let mut row_norms: BTreeMap<gomory_tableau::TableauRowOrigin, u64> = BTreeMap::new();
    derive_gmi_cut(
        &ctx,
        CandidateRow {
            position_slot: 0,
            var: basic_var,
            score: 1.0,
        },
        raw_rho,
        bound_sides,
        &mut row_norms,
        &mut work,
    )
}

// Model column boxes for level-scoped Gomory cuts outside the global root scope, or `None` when
// the relaxation's own column sides apply. Charges one op per 8 columns swept, the same rate as
// the tableau header scan.
fn level_bound_sides(
    env: &separate::SeparationEnv<'_>,
    work: &mut u64,
) -> Option<Vec<exact::BoundSides>> {
    let level_scoped = env.control.settings.gomory.scope == settings::GomoryScope::Level
        && (env.scope.validity.region() != validity::Region::Global || env.scope.lineage.is_some());
    if !level_scoped {
        return None;
    }
    let cols = env.model.problem.columns();
    *work = work.saturating_add(u64::try_from(cols.len().div_ceil(8)).unwrap_or(u64::MAX));
    Some(
        cols.iter()
            .map(|(_, col)| exact::BoundSides::from_column(col))
            .collect(),
    )
}

#[derive(Clone, Copy)]
struct MultiplierPrecision {
    max_abs_rho: f64,
    min_share: f64,
    weight_range: u64,
}

#[derive(Clone, Copy)]
struct ContribPrecision {
    max_contrib: f64,
    min_share: f64,
    weight_range: u64,
}

const EXTENDED_MIN_SHARE: f64 = 1e-6;
const EXTENDED_WEIGHT_RANGE: u64 = 1_000_000;
const MAX_SCALE_AWARE_BITS: u32 = 52;

fn row_inf_norm(
    ctx: &gomory_tableau::GomoryContext<'_>,
    origin: gomory_tableau::TableauRowOrigin,
    cache: &mut BTreeMap<gomory_tableau::TableauRowOrigin, u64>,
    work: &mut u64,
) -> u64 {
    if let Some(&norm) = cache.get(&origin) {
        return norm;
    }
    let (norm, ops) = match origin {
        gomory_tableau::TableauRowOrigin::Problem(cid) => ctx
            .env
            .model
            .problem
            .constraints()
            .get(cid)
            .map_or((1, 1), |con| match con.kind() {
                constraint::ConstraintKind::Linear(lin) => {
                    let terms = lin.terms();
                    let m = terms
                        .iter()
                        .map(|&(_, c)| c.unsigned_abs())
                        .max()
                        .unwrap_or(1)
                        .max(1);
                    let ops = u64::try_from(terms.len().div_ceil(8).max(1)).unwrap_or(1);
                    (m, ops)
                }
                _ => (1, 1),
            }),
        gomory_tableau::TableauRowOrigin::Cut(rref) => (
            ctx.statuses
                .active_cuts
                .get(&rref)
                .and_then(|ac| ac.cut)
                .map_or(1, |c| c.max_abs_coeff().max(1)),
            1,
        ),
    };
    *work = work.saturating_add(ops);
    cache.insert(origin, norm);
    norm
}

fn derive_gmi_cut(
    ctx: &gomory_tableau::GomoryContext<'_>,
    cand: CandidateRow,
    raw_rho: &[(gomory_tableau::TableauRowOrigin, f64)],
    bound_sides: &[exact::BoundSides],
    row_norms: &mut BTreeMap<gomory_tableau::TableauRowOrigin, u64>,
    work: &mut u64,
) -> Option<cut::Cut> {
    let cfg = ctx.env.control.settings.gomory;
    let max_abs_rho = raw_rho
        .iter()
        .map(|&(_, v)| v.abs())
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max);
    if max_abs_rho <= 1e-12 || !max_abs_rho.is_finite() {
        return None;
    }
    let range_inv = 1.0 / (cfg.weight_range.max(1) as f64);
    let primary = MultiplierPrecision {
        max_abs_rho,
        min_share: cfg.min_weight.approximate().min(range_inv),
        weight_range: cfg.weight_range,
    };
    if let Some(cut) = derive_gmi_cut_with_precision(ctx, cand, raw_rho, bound_sides, primary, work)
    {
        return Some(cut);
    }

    // Only retry with extended multiplier precision or scale-aware row normalization at global
    // root scope when the tighter raw pass failed while budget remains. Local tree-node passes
    // keep the tighter conditioning without burning node budget.
    let is_root_scope = ctx.env.scope.validity.region() == validity::Region::Global
        && ctx.env.scope.lineage.is_none();
    if !is_root_scope || *work >= ctx.env.control.budget {
        return None;
    }

    let extended_min_share = primary.min_share.min(EXTENDED_MIN_SHARE);
    if !(primary.min_share <= EXTENDED_MIN_SHARE && primary.weight_range >= EXTENDED_WEIGHT_RANGE) {
        let has_tail_entries = raw_rho.iter().any(|&(_, val)| {
            let abs_v = val.abs();
            abs_v.is_finite()
                && abs_v >= extended_min_share * max_abs_rho
                && abs_v < primary.min_share * max_abs_rho
        });
        if has_tail_entries {
            let extended = MultiplierPrecision {
                max_abs_rho,
                min_share: extended_min_share,
                weight_range: primary.weight_range.max(EXTENDED_WEIGHT_RANGE),
            };
            if let Some(cut) =
                derive_gmi_cut_with_precision(ctx, cand, raw_rho, bound_sides, extended, work)
            {
                return Some(cut);
            }
        }
    }

    if *work < ctx.env.control.budget {
        return derive_gmi_cut_scale_aware(ctx, cand, raw_rho, bound_sides, row_norms, work);
    }

    None
}

fn derive_gmi_cut_with_precision(
    ctx: &gomory_tableau::GomoryContext<'_>,
    cand: CandidateRow,
    raw_rho: &[(gomory_tableau::TableauRowOrigin, f64)],
    bound_sides: &[exact::BoundSides],
    precision: MultiplierPrecision,
    work: &mut u64,
) -> Option<cut::Cut> {
    let cfg = ctx.env.control.settings.gomory;
    let max_abs_rho = precision.max_abs_rho;
    let min_share = precision.min_share;
    let mut min_sig_rho = max_abs_rho;
    for &(_, val) in raw_rho {
        let abs_v = val.abs();
        if abs_v.is_finite() && abs_v >= min_share * max_abs_rho && abs_v < min_sig_rho {
            min_sig_rho = abs_v;
        }
    }
    let ratio = max_abs_rho / min_sig_rho.max(1e-18);
    let needed_bits = if ratio > 1.0 {
        ratio.log2().ceil().max(0.0) as u32
    } else {
        0
    };
    let eff_bits = cfg
        .multiplier_bits
        .max(needed_bits.saturating_add(4))
        .min(30);
    let target_scale = (1_u64 << eff_bits) as f64 / max_abs_rho;

    let mut multipliers: Vec<(gomory_tableau::TableauRowOrigin, i64)> = Vec::new();
    let mut min_int_mult = u64::MAX;
    let mut max_int_mult = 0_u64;
    for &(origin, val) in raw_rho {
        if !val.is_finite() || val.abs() < min_share * max_abs_rho {
            continue;
        }
        let scaled = (val * target_scale).round();
        if !scaled.is_finite() || scaled.abs() > (i64::MAX as f64) / 4.0 {
            return None;
        }
        let mult = scaled as i64;
        if mult == 0 {
            continue;
        }
        let abs_m = mult.unsigned_abs();
        min_int_mult = min_int_mult.min(abs_m);
        max_int_mult = max_int_mult.max(abs_m);
        multipliers.push((origin, mult));
    }
    if multipliers.is_empty()
        || min_int_mult == u64::MAX
        || max_int_mult > min_int_mult.saturating_mul(precision.weight_range)
    {
        return None;
    }

    derive_gmi_cut_from_multipliers(ctx, cand, multipliers, bound_sides, work)
}

fn derive_gmi_cut_scale_aware(
    ctx: &gomory_tableau::GomoryContext<'_>,
    cand: CandidateRow,
    raw_rho: &[(gomory_tableau::TableauRowOrigin, f64)],
    bound_sides: &[exact::BoundSides],
    row_norms: &mut BTreeMap<gomory_tableau::TableauRowOrigin, u64>,
    work: &mut u64,
) -> Option<cut::Cut> {
    let cfg = ctx.env.control.settings.gomory;
    let mut scaled_rho: Vec<(gomory_tableau::TableauRowOrigin, f64, f64)> =
        Vec::with_capacity(raw_rho.len());
    let mut max_contrib = 0.0_f64;
    for &(origin, val) in raw_rho {
        if !val.is_finite() || val == 0.0 {
            continue;
        }
        let contrib = val.abs() * (row_inf_norm(ctx, origin, row_norms, work) as f64);
        if !contrib.is_finite() || contrib == 0.0 {
            continue;
        }
        max_contrib = max_contrib.max(contrib);
        scaled_rho.push((origin, val, contrib));
    }
    if max_contrib <= 1e-12 || !max_contrib.is_finite() {
        return None;
    }
    let primary_range_inv = 1.0 / (cfg.weight_range.max(1) as f64);
    let primary = ContribPrecision {
        max_contrib,
        min_share: cfg.min_weight.approximate().min(primary_range_inv),
        weight_range: cfg.weight_range,
    };
    if let Some(cut) = derive_gmi_cut_scale_aware_with_precision(
        ctx,
        cand,
        &scaled_rho,
        bound_sides,
        primary,
        work,
    ) {
        return Some(cut);
    }

    if *work >= ctx.env.control.budget {
        return None;
    }
    let ext_weight_range = cfg.weight_range.max(EXTENDED_WEIGHT_RANGE);
    let ext_range_inv = 1.0 / (ext_weight_range.max(1) as f64);
    let ext_min_share = primary.min_share.min(EXTENDED_MIN_SHARE).min(ext_range_inv);
    if ext_weight_range <= primary.weight_range && ext_min_share >= primary.min_share {
        return None;
    }
    let has_extended_candidates = primary.min_share < primary_range_inv
        || scaled_rho.iter().any(|&(_, _, contrib)| {
            contrib >= ext_min_share * max_contrib && contrib < primary.min_share * max_contrib
        });
    if !has_extended_candidates {
        return None;
    }
    let extended = ContribPrecision {
        max_contrib,
        min_share: ext_min_share,
        weight_range: ext_weight_range,
    };
    derive_gmi_cut_scale_aware_with_precision(ctx, cand, &scaled_rho, bound_sides, extended, work)
}

fn derive_gmi_cut_scale_aware_with_precision(
    ctx: &gomory_tableau::GomoryContext<'_>,
    cand: CandidateRow,
    scaled_rho: &[(gomory_tableau::TableauRowOrigin, f64, f64)],
    bound_sides: &[exact::BoundSides],
    precision: ContribPrecision,
    work: &mut u64,
) -> Option<cut::Cut> {
    let cfg = ctx.env.control.settings.gomory;
    let contrib_cutoff = precision.min_share * precision.max_contrib;
    let mut min_kept_rho = f64::INFINITY;
    let mut max_kept_rho = 0.0_f64;
    for &(_, val, contrib) in scaled_rho {
        if contrib >= contrib_cutoff {
            let abs_v = val.abs();
            min_kept_rho = min_kept_rho.min(abs_v);
            max_kept_rho = max_kept_rho.max(abs_v);
        }
    }
    if !min_kept_rho.is_finite() || max_kept_rho <= 0.0 || min_kept_rho > max_kept_rho {
        return None;
    }
    let rho_ratio = max_kept_rho / min_kept_rho.max(1e-30);
    let needed_bits = if rho_ratio > 1.0 {
        rho_ratio.log2().ceil().max(0.0) as u32
    } else {
        0
    };
    let eff_bits = needed_bits
        .saturating_add(cfg.multiplier_bits.min(16))
        .max(cfg.multiplier_bits)
        .min(MAX_SCALE_AWARE_BITS);
    let target_scale = (1_u64 << eff_bits) as f64 / max_kept_rho;

    let mut multipliers: Vec<(gomory_tableau::TableauRowOrigin, i64)> = Vec::new();
    let mut min_kept_contrib = f64::INFINITY;
    let mut max_kept_contrib = 0.0_f64;
    let mut mult_gcd = 0_u64;
    for &(origin, val, contrib) in scaled_rho {
        if contrib < contrib_cutoff {
            continue;
        }
        let scaled = (val * target_scale).round();
        if !scaled.is_finite() || scaled.abs() > (i64::MAX as f64) / 4.0 {
            return None;
        }
        let mult = scaled as i64;
        if mult == 0 {
            continue;
        }
        min_kept_contrib = min_kept_contrib.min(contrib);
        max_kept_contrib = max_kept_contrib.max(contrib);
        mult_gcd = integer::gcd_u64(mult_gcd, mult.unsigned_abs());
        multipliers.push((origin, mult));
    }
    if multipliers.is_empty()
        || !min_kept_contrib.is_finite()
        || min_kept_contrib <= 0.0
        || max_kept_contrib > min_kept_contrib * (precision.weight_range as f64) * (1.0 + 1e-9)
    {
        return None;
    }
    if let Ok(g_i64) = i64::try_from(mult_gcd)
        && g_i64 > 1
    {
        for (_, m) in &mut multipliers {
            *m /= g_i64;
        }
    }

    derive_gmi_cut_from_multipliers(ctx, cand, multipliers, bound_sides, work)
}

fn derive_gmi_cut_from_multipliers(
    ctx: &gomory_tableau::GomoryContext<'_>,
    cand: CandidateRow,
    multipliers: Vec<(gomory_tableau::TableauRowOrigin, i64)>,
    bound_sides: &[exact::BoundSides],
    work: &mut u64,
) -> Option<cut::Cut> {
    let cfg = ctx.env.control.settings.gomory;
    let mut terms: BTreeMap<gomory_tableau::TableauVar, i128> = BTreeMap::new();
    let mut activities: BTreeMap<
        gomory_tableau::TableauRowOrigin,
        gomory_tableau::RowActivityInfo,
    > = BTreeMap::new();
    let mut joined_validity = match cfg.scope {
        settings::GomoryScope::Level => ctx.env.scope.validity.unscoped(),
        settings::GomoryScope::Node => {
            if let Some(node) = ctx.env.scope.lineage.and_then(space_node::Lineage::node) {
                separate::join_validity(
                    ctx.env.scope.validity,
                    validity::Validity::below(node),
                    ctx.env.scope.lineage,
                )?
            } else {
                ctx.env.scope.validity
            }
        }
    };
    let effective_lineage = if cfg.scope == settings::GomoryScope::Level {
        None
    } else {
        ctx.env.scope.lineage
    };

    let mut merged_inputs = 0_usize;
    for &(origin, mult) in &multipliers {
        let info = gomory_tableau::read_row_activity(ctx, origin)?;
        merged_inputs = merged_inputs
            .saturating_add(info.terms.len())
            .saturating_add(1);
        joined_validity =
            separate::join_validity(joined_validity, info.validity, effective_lineage)?;
        *work = work.saturating_add(u64::try_from(info.terms.len()).unwrap_or(0));
        let m128 = i128::from(mult);
        for &(col, coeff) in &info.terms {
            let entry = terms
                .entry(gomory_tableau::TableauVar::Column(col))
                .or_insert(0);
            *entry = entry.checked_add(m128.checked_mul(i128::from(coeff))?)?;
        }
        let row_var = match origin {
            gomory_tableau::TableauRowOrigin::Problem(id) => {
                gomory_tableau::TableauVar::ProblemRow(id)
            }
            gomory_tableau::TableauRowOrigin::Cut(rref) => gomory_tableau::TableauVar::CutRow(rref),
        };
        let entry = terms.entry(row_var).or_insert(0);
        *entry = entry.checked_sub(m128.checked_mul(i128::from(info.divisor))?)?;
        activities.insert(origin, info);
    }
    // Every row term and slack went through an ordered-map insert into `terms`.
    *work = work.saturating_add(exact::merge_ops(merged_inputs));
    terms.retain(|_, v| *v != 0);

    let own_coeff = terms.get(&cand.var).copied().unwrap_or(0);
    if own_coeff == 0 {
        return None;
    }
    let divisor = own_coeff.checked_abs()?;
    let sign = own_coeff.signum();

    struct VubSlackTerm {
        col: column::Id,
        kind: gomory_tableau::VarBoundKind,
        vub: structure::VubEntry,
        signed_coeff: i128,
        row_premises: Vec<(cut::RowPremise, i128)>,
        col_premises: Vec<(cut::ColumnPremise, i128)>,
    }

    let mut bound_terms: BTreeMap<gomory_tableau::TableauVar, (i128, exact::Shift)> =
        BTreeMap::new();
    let mut vub_int_deltas: BTreeMap<column::Id, i128> = BTreeMap::new();
    let mut vub_slacks: Vec<VubSlackTerm> = Vec::new();
    let mut upper = 0_i128;

    let shift_ops = terms
        .keys()
        .map(|var| match var {
            gomory_tableau::TableauVar::ProblemRow(cid) => activities
                .get(&gomory_tableau::TableauRowOrigin::Problem(*cid))
                .map_or(0, |a| a.terms.len()),
            gomory_tableau::TableauVar::Column(_) | gomory_tableau::TableauVar::CutRow(_) => 0,
        })
        .fold(terms.len(), usize::saturating_add);
    *work = work.saturating_add(u64::try_from(shift_ops).unwrap_or(u64::MAX));
    for (&var, &coeff) in &terms {
        let signed_coeff = coeff.checked_mul(sign)?;
        match gomory_tableau::determine_var_shift(
            ctx,
            &activities,
            var,
            cand.var,
            BOUND_MAGNITUDE_LIMIT,
        )? {
            gomory_tableau::VarShift::Bound(shift) => {
                bound_terms.insert(var, (signed_coeff, shift));
            }
            gomory_tableau::VarShift::Vub(sub) => {
                joined_validity =
                    separate::join_validity(joined_validity, sub.validity, effective_lineage)?;
                upper = upper.checked_sub(signed_coeff.checked_mul(sub.vub.offset)?)?;
                let bin_delta = signed_coeff.checked_mul(sub.vub.factor)?;
                let entry = vub_int_deltas.entry(sub.vub.binary).or_insert(0);
                *entry = entry.checked_add(bin_delta)?;
                vub_slacks.push(VubSlackTerm {
                    col: sub.col,
                    kind: sub.kind,
                    vub: sub.vub,
                    signed_coeff,
                    row_premises: sub.row_premises,
                    col_premises: sub.col_premises,
                });
            }
        }
    }

    for (bin_col, delta) in vub_int_deltas {
        let key = gomory_tableau::TableauVar::Column(bin_col);
        if let Some((coeff_ref, _)) = bound_terms.get_mut(&key) {
            *coeff_ref = coeff_ref.checked_add(delta)?;
        } else {
            let shift = gomory_tableau::determine_bound_shift(
                ctx,
                &activities,
                key,
                BOUND_MAGNITUDE_LIMIT,
            )?;
            bound_terms.insert(key, (delta, shift));
        }
    }

    let mut shifted_terms = Vec::with_capacity(bound_terms.len());
    for (var, (signed_coeff, shift)) in bound_terms {
        let (s_coeff, constant) = shift.apply(signed_coeff)?;
        upper = upper.checked_sub(constant)?;
        shifted_terms.push((var, s_coeff, shift));
    }

    let mut best_cut: Option<cut::Cut> = None;
    for k in [1_i128, -1_i128, 2_i128, -2_i128, 3_i128, -3_i128] {
        if k.abs() > 1 && best_cut.is_some() {
            break;
        }
        let Some(k_upper) = upper.checked_mul(k) else {
            continue;
        };
        let rem = k_upper.rem_euclid(divisor);
        if rem == 0 {
            continue;
        }
        let rem_frac = (rem as f64) / (divisor as f64);
        if rem_frac < ctx.limits.away_rhs || (1.0 - rem_frac) < ctx.limits.away_rhs {
            continue;
        }
        let Some(rounding) = exact::MirRounding::new(k_upper, divisor) else {
            continue;
        };
        let Some(mut rhs) = rounding.rhs() else {
            continue;
        };
        // The trial rounds every shifted term and every VUB slack once.
        *work = work.saturating_add(
            u64::try_from(shifted_terms.len().saturating_add(vub_slacks.len())).unwrap_or(u64::MAX),
        );
        let mut x_terms: Vec<(column::Id, i128)> = Vec::new();
        let mut col_premises: Vec<(cut::ColumnPremise, i128)> = Vec::new();
        let mut local_row_premises = Vec::with_capacity(multipliers.len());
        let mut ok = true;

        for &(var, s_coeff, shift) in &shifted_terms {
            let Some(scaled) = s_coeff.checked_mul(k) else {
                ok = false;
                break;
            };
            let is_int = match var {
                gomory_tableau::TableauVar::Column(col) => ctx
                    .env
                    .model
                    .problem
                    .columns()
                    .get(col)
                    .is_some_and(|c| c.integrality() == column::Integrality::Integer),
                gomory_tableau::TableauVar::ProblemRow(cid) => activities
                    .get(&gomory_tableau::TableauRowOrigin::Problem(cid))
                    .is_some_and(|a| a.integrality == column::Integrality::Integer),
                gomory_tableau::TableauVar::CutRow(_) => false,
            };
            let rounded = if is_int {
                let Some(r) = rounding.integer_coeff(scaled) else {
                    ok = false;
                    break;
                };
                r
            } else {
                rounding.continuous_coeff(scaled)
            };
            if rounded == 0 {
                if scaled != 0
                    && let gomory_tableau::TableauVar::Column(col) = var
                {
                    let (side, val) = match shift {
                        exact::Shift::Lower(lo) => (domain::Side::Lower, lo),
                        exact::Shift::Upper(hi) => (domain::Side::Upper, hi),
                    };
                    if !separate::column_bound_is_global(ctx.env.model.problem, col, side, val) {
                        col_premises.push((shift.premise(col), scaled.abs()));
                    }
                }
                continue;
            }
            let Some((restored_coeff, constant)) = shift.restore(rounded) else {
                ok = false;
                break;
            };
            let Some(next_rhs) = rhs.checked_sub(constant) else {
                ok = false;
                break;
            };
            rhs = next_rhs;
            match var {
                gomory_tableau::TableauVar::Column(col) => {
                    x_terms.push((col, restored_coeff));
                    col_premises.push((shift.premise(col), rounded.abs()));
                }
                gomory_tableau::TableauVar::ProblemRow(cid) => {
                    let Some(act) = activities.get(&gomory_tableau::TableauRowOrigin::Problem(cid))
                    else {
                        ok = false;
                        break;
                    };
                    let div = i128::from(act.divisor);
                    for &(col, a_coeff) in &act.terms {
                        let c_i128 = i128::from(a_coeff);
                        if c_i128.rem_euclid(div) != 0 {
                            ok = false;
                            break;
                        }
                        let Some(term_c) = restored_coeff.checked_mul(c_i128 / div) else {
                            ok = false;
                            break;
                        };
                        x_terms.push((col, term_c));
                    }
                    if !ok {
                        break;
                    }
                    let (side, val) = match shift {
                        exact::Shift::Lower(lo) => (domain::Side::Lower, lo),
                        exact::Shift::Upper(hi) => (domain::Side::Upper, hi),
                    };
                    local_row_premises.push((
                        cut::RowPremise::problem(cid, side, act.divisor, val),
                        rounded.abs(),
                    ));
                }
                gomory_tableau::TableauVar::CutRow(rref) => {
                    let Some(act) = activities.get(&gomory_tableau::TableauRowOrigin::Cut(rref))
                    else {
                        ok = false;
                        break;
                    };
                    for &(col, a_coeff) in &act.terms {
                        let Some(term_c) = restored_coeff.checked_mul(i128::from(a_coeff)) else {
                            ok = false;
                            break;
                        };
                        x_terms.push((col, term_c));
                    }
                    if !ok {
                        break;
                    }
                    let exact::Shift::Upper(val) = shift else {
                        ok = false;
                        break;
                    };
                    local_row_premises.push((cut::RowPremise::cut(rref, val), rounded.abs()));
                }
            }
        }
        if !ok {
            continue;
        }
        for vs in &vub_slacks {
            let Some(scaled_s) = (match vs.kind {
                gomory_tableau::VarBoundKind::Vub => {
                    vs.signed_coeff.checked_neg().and_then(|v| v.checked_mul(k))
                }
                gomory_tableau::VarBoundKind::Vlb => vs.signed_coeff.checked_mul(k),
            }) else {
                ok = false;
                break;
            };
            let rounded_s = rounding.continuous_coeff(scaled_s);
            if rounded_s == 0 {
                let Some(vub_weight) = vs.signed_coeff.checked_mul(k).and_then(i128::checked_abs)
                else {
                    ok = false;
                    break;
                };
                for &(rp, w) in &vs.row_premises {
                    let Some(rw) = vub_weight.checked_mul(w) else {
                        ok = false;
                        break;
                    };
                    local_row_premises.push((rp, rw));
                }
                if !ok {
                    break;
                }
                for &(cp, w) in &vs.col_premises {
                    let Some(cw) = vub_weight.checked_mul(w) else {
                        ok = false;
                        break;
                    };
                    col_premises.push((cp, cw));
                }
                if !ok {
                    break;
                }
            } else {
                let Some(by) = rounded_s.checked_mul(vs.vub.factor) else {
                    ok = false;
                    break;
                };
                let Some(constant) = rounded_s.checked_mul(vs.vub.offset) else {
                    ok = false;
                    break;
                };
                let (Some(x_coeff), Some(y_coeff), Some(next_rhs)) = (match vs.kind {
                    gomory_tableau::VarBoundKind::Vub => {
                        (rounded_s.checked_neg(), Some(by), rhs.checked_sub(constant))
                    }
                    gomory_tableau::VarBoundKind::Vlb => {
                        (Some(rounded_s), by.checked_neg(), rhs.checked_add(constant))
                    }
                }) else {
                    ok = false;
                    break;
                };
                rhs = next_rhs;
                x_terms.push((vs.col, x_coeff));
                x_terms.push((vs.vub.binary, y_coeff));
            }
        }
        if !ok {
            continue;
        }
        for &(origin, mult) in &multipliers {
            let Some(eff_mult) = i128::from(mult)
                .checked_mul(sign)
                .and_then(|v| v.checked_mul(k))
            else {
                ok = false;
                break;
            };
            if let Some(act) = activities.get(&origin) {
                match origin {
                    gomory_tableau::TableauRowOrigin::Problem(cid) => {
                        let premise = if eff_mult >= 0 {
                            act.exact_upper
                                .map(|val| (domain::Side::Upper, val))
                                .or_else(|| act.exact_lower.map(|val| (domain::Side::Lower, val)))
                        } else {
                            act.exact_lower
                                .map(|val| (domain::Side::Lower, val))
                                .or_else(|| act.exact_upper.map(|val| (domain::Side::Upper, val)))
                        };
                        if let Some((side, val)) = premise {
                            local_row_premises.push((
                                cut::RowPremise::problem(cid, side, act.divisor, val),
                                eff_mult.abs(),
                            ));
                        }
                    }
                    gomory_tableau::TableauRowOrigin::Cut(rref) => {
                        if let Some(val) = act.exact_upper {
                            local_row_premises
                                .push((cut::RowPremise::cut(rref, val), eff_mult.abs()));
                        }
                    }
                }
            }
        }
        if !ok {
            continue;
        }

        // Slack-row expansion plus the sort-merge canonicalisation, and the premise lists that
        // are built here and copied into the proof.
        *work = work
            .saturating_add(exact::merge_ops(x_terms.len()))
            .saturating_add(
                u64::try_from(local_row_premises.len().saturating_add(col_premises.len()))
                    .unwrap_or(u64::MAX),
            );
        let Some(deriv) = exact::Derivation::new(x_terms, rhs) else {
            continue;
        };
        // Each finalisation (gcd reduction, integrality check, coefficient conversion, and cut
        // construction) sweeps the derivation once.
        let finalize_ops = u64::try_from(deriv.len()).unwrap_or(u64::MAX);
        *work = work.saturating_add(finalize_ops);
        let proof = cut::CutProof::combined(
            joined_validity,
            cut::CombinedProof::new(
                local_row_premises.clone(),
                col_premises.clone(),
                divisor,
                cut::RoundMode::Exact,
            ),
        );
        let mut cut_opt = deriv.into_cut(
            cut::SeparatorSlot::Gomory,
            ctx.env.model.problem,
            bound_sides,
            proof.clone(),
        );
        if cut_opt
            .as_ref()
            .is_some_and(|c| c.dynamism().is_none_or(|d| d > ctx.limits.max_range))
            && let Some((repaired_deriv, extra_cols)) =
                deriv.relax_tiny_terms(bound_sides, ctx.limits.max_range)
        {
            *work = work
                .saturating_add(exact::merge_ops(repaired_deriv.len()))
                .saturating_add(u64::try_from(repaired_deriv.len()).unwrap_or(u64::MAX));
            let mut repaired_col_premises = col_premises;
            repaired_col_premises.extend(extra_cols);
            let repaired_proof = cut::CutProof::combined(
                joined_validity,
                cut::CombinedProof::new(
                    local_row_premises,
                    repaired_col_premises,
                    divisor,
                    cut::RoundMode::Exact,
                ),
            );
            cut_opt = repaired_deriv.into_cut(
                cut::SeparatorSlot::Gomory,
                ctx.env.model.problem,
                bound_sides,
                repaired_proof,
            );
        }
        if cut_opt
            .as_ref()
            .is_none_or(|c| c.dynamism().is_none_or(|d| d > ctx.limits.max_range))
        {
            *work = work.saturating_add(finalize_ops);
            cut_opt = deriv.into_cut_bounded_dynamism(
                cut::SeparatorSlot::Gomory,
                ctx.env.model.problem,
                bound_sides,
                proof,
                ctx.limits.max_range,
            );
        }
        let Some(cut) = cut_opt else {
            continue;
        };
        if cut.support() > ctx.limits.max_support
            || cut.dynamism().is_none_or(|d| d > ctx.limits.max_range)
        {
            continue;
        }
        let eff = cut.efficacy(ctx.env.relaxation.point);
        if !eff.is_finite() || eff < ctx.limits.min_eff {
            continue;
        }
        let better = best_cut.as_ref().is_none_or(|prev| {
            eff.total_cmp(&prev.efficacy(ctx.env.relaxation.point)) == Ordering::Greater
        });
        if better {
            best_cut = Some(cut);
        }
    }

    best_cut
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::space::{node as space_node, validity};

    #[cfg(feature = "vipr")]
    use crate::cert::{basis as cert_basis, dag};
    use crate::cuts::{exact, gomory, gomory_tableau, separate};
    use crate::kernel::structure;
    use crate::lp_bridge::basis;

    #[test]
    fn support_budget_policy_scales_smoothly_with_columns_without_truncation_cliff() {
        let low_row_medium_wide = gomory::SupportBudgetPolicy::DEFAULT.bonus(126, 2_700);
        assert_eq!(low_row_medium_wide, 2_700);

        let small_rows_wide_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(100, 127_000);
        assert_eq!(small_rows_wide_cols, 127_000);

        let mid_rows_wide_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(512, 127_000);
        assert_eq!(mid_rows_wide_cols, 127_000);

        let large_rows_mod_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(2_048, 8_000);
        assert_eq!(large_rows_mod_cols, 2_000);

        let large_rows_wide_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(2_048, 20_000);
        assert_eq!(large_rows_wide_cols, 5_000);

        let large_rows_wider_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(2_048, 40_000);
        assert_eq!(large_rows_wider_cols, 10_000);
    }

    #[test]
    fn scale_aware_root_fallback_rescues_30bit_quantization_without_deep_drops() {
        // Test both cases without deep drops (`|rho| >= 1e-6`):
        // 1) `rho_1 = 2e-4` (`>= 1e-4`): primary 20-bit quantization leaves excessive dynamism on `y`
        //    and extended 30-bit pass does not trigger (`has_tail_entries == false`).
        // 2) `rho_1 = 2e-6` (`>= 1e-6`): extended 24-bit quantization leaves excessive dynamism on `y`
        //    while 35-bit scale-aware quantization eliminates/bounds `y` cleanly.
        for &(y_scale_r0, y_scale_r1, rho1) in &[
            (1_000_000_i64, -5_000_000_000_i64, 2e-4_f64),
            (1_000_i64, -500_000_000_i64, 2e-6_f64),
        ] {
            let mut b = builder::Builder::new();
            let x0 = b.add_integer(0, 10).expect("x0");
            let x1 = b.add_integer(0, 10).expect("x1");
            let y = b.add_continuous(0, 1_000).expect("y");
            let r0 = b
                .add_linear_domain(
                    vec![(y, y_scale_r0)],
                    domain::Range::AtMost(0),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .expect("r0");
            let r1 = b
                .add_linear_domain(
                    vec![(x0, 2), (x1, 2), (y, y_scale_r1)],
                    domain::Range::AtMost(5),
                    constraint::Origin::Model(constraint::Tag::new(1)),
                )
                .expect("r1");
            b.add_level(
                objective::Sense::Maximize,
                [(x0, 1), (x1, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let st = structure::Structure::new();
            let col_sides = exact::read_col_bound_sides(&prob);
            let row_sides = exact::read_row_bound_sides(&prob);
            let point = [2.5_f64, 0.0_f64, 0.0_f64];
            let col_statuses = [
                Some(basis::BasisStatus::Basic),
                Some(basis::BasisStatus::Lower),
                Some(basis::BasisStatus::Lower),
            ];
            let row_statuses = [
                Some(basis::BasisStatus::Upper),
                Some(basis::BasisStatus::Upper),
            ];
            let raw_rho = [
                (gomory_tableau::TableauRowOrigin::Problem(r0), 1.0_f64),
                (gomory_tableau::TableauRowOrigin::Problem(r1), rho1),
            ];

            let root_env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            );
            let cut = gomory::separate_explicit_row(
                &root_env,
                gomory_tableau::TableauVar::Column(x0),
                &raw_rho,
                &col_statuses,
                &row_statuses,
                &[],
            )
            .expect("global root scale-aware fallback must rescue 30-bit quantization failure");
            assert!(cut.efficacy(&point) > 0.0);

            #[cfg(feature = "vipr")]
            {
                let mut proof_dag = dag::ProofDag::from_problem(&prob, objective::LevelId::new(0))
                    .expect("proof dag");
                let active = cert_basis::NodeActiveBounds::from_dag(&proof_dag);
                proof_dag
                    .record_cut(&cut, &active, dag::StepScope::Global)
                    .expect("VIPR ProofDag must certify rescued scale-aware GMI cut");
            }

            for feas in [[0_i128, 0, 0], [2, 0, 0], [0, 2, 0], [1, 1, 0]] {
                let lhs: i128 = cut
                    .terms()
                    .iter()
                    .filter_map(|&(c, a)| feas.get(c.slot()).map(|&v| i128::from(a) * v))
                    .sum();
                assert!(
                    lhs <= i128::from(cut.upper()),
                    "rescued cut must be valid at {feas:?}"
                );
            }

            let local_val = validity::Validity::below(space_node::NodeId::new(0, 7));
            let local_env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(local_val, objective::LevelId::new(0)),
            );
            assert!(
                gomory::separate_explicit_row(
                    &local_env,
                    gomory_tableau::TableauVar::Column(x0),
                    &raw_rho,
                    &col_statuses,
                    &row_statuses,
                    &[],
                )
                .is_none(),
                "local scope must not enter root-only scale-aware fallback"
            );
        }
    }

    #[test]
    fn scale_aware_extended_weight_range_rescues_wide_row_norm_disparity() {
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let y = b.add_continuous(0, 1_000).expect("y");
        let z = b.add_continuous(0, 1_000).expect("z");
        // `r0` norm is 1e11 while `r1` norm is 1e10; with rho = [1.0, 1e-4], contrib ratio is
        // `100_000 > cfg.weight_range (10_000)` and `<= EXTENDED_WEIGHT_RANGE (1_000_000)`.
        let r0 = b
            .add_linear_domain(
                vec![(z, 100_000_000_000), (y, 1_000_000)],
                domain::Range::AtMost(0),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        let r1 = b
            .add_linear_domain(
                vec![(x0, 2), (x1, 2), (y, -10_000_000_000)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .expect("r1");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [2.5_f64, 0.0_f64, 0.0_f64, 0.0_f64];
        let col_statuses = [
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Lower),
            Some(basis::BasisStatus::Lower),
            Some(basis::BasisStatus::Lower),
        ];
        let row_statuses = [
            Some(basis::BasisStatus::Upper),
            Some(basis::BasisStatus::Upper),
        ];
        let raw_rho = [
            (gomory_tableau::TableauRowOrigin::Problem(r0), 1.0_f64),
            (gomory_tableau::TableauRowOrigin::Problem(r1), 1e-4_f64),
        ];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );

        let cut = gomory::separate_explicit_row(
            &env,
            gomory_tableau::TableauVar::Column(x0),
            &raw_rho,
            &col_statuses,
            &row_statuses,
            &[],
        )
        .expect(
            "EXTENDED_WEIGHT_RANGE must rescue wide row-norm disparity in scale-aware fallback",
        );
        assert!(cut.efficacy(&point) > 0.0);

        #[cfg(feature = "vipr")]
        {
            let mut proof_dag =
                dag::ProofDag::from_problem(&prob, objective::LevelId::new(0)).expect("proof dag");
            let active = cert_basis::NodeActiveBounds::from_dag(&proof_dag);
            proof_dag
                .record_cut(&cut, &active, dag::StepScope::Global)
                .expect("VIPR ProofDag must certify wide-norm disparity GMI cut");
        }

        for feas in [[0_i128, 0, 0, 0], [2, 0, 0, 0], [0, 2, 0, 0], [1, 1, 0, 0]] {
            let lhs: i128 = cut
                .terms()
                .iter()
                .filter_map(|&(c, a)| feas.get(c.slot()).map(|&v| i128::from(a) * v))
                .sum();
            assert!(
                lhs <= i128::from(cut.upper()),
                "wide-norm cut must be valid at {feas:?}"
            );
        }
    }

    #[test]
    fn derive_gmi_cut_preserves_zero_work_when_primary_succeeds() {
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 2), (x1, 2)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [2.5_f64, 0.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let active_cuts = BTreeMap::new();
        let cut_statuses = BTreeMap::new();
        let col_statuses = [
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Lower),
        ];
        let row_statuses = [Some(basis::BasisStatus::Upper)];
        let ctx = gomory_tableau::GomoryContext {
            env: &env,
            statuses: gomory_tableau::TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
                cut_statuses: &cut_statuses,
            },
            limits: gomory_tableau::GomoryLimits {
                away_rhs: 1e-2,
                min_eff: 1e-6,
                max_support: 100,
                max_range: 1_000_000,
            },
        };
        let raw_rho = [(gomory_tableau::TableauRowOrigin::Problem(r0), 0.5_f64)];
        let cand = gomory::CandidateRow {
            position_slot: 0,
            var: gomory_tableau::TableauVar::Column(x0),
            score: 1.0,
        };
        let mut row_norms = BTreeMap::new();
        let mut work_via_derive = 0_u64;
        let cut = gomory::derive_gmi_cut(
            &ctx,
            cand,
            &raw_rho,
            &col_sides,
            &mut row_norms,
            &mut work_via_derive,
        )
        .expect("primary cut");
        assert!(
            row_norms.is_empty(),
            "primary success must not inspect row norms"
        );
        assert!(cut.efficacy(&point) > 0.0);
        assert!(work_via_derive > 0);
    }
}
