//! Numerically safe Gomory mixed-integer cuts from optimal simplex tableau rows.
//!
//! Reads basis headers and `B^{-1}` rows strictly through [`lp_node::NodeLp::with_tableau`]
//! (with zero `milp_simplex` exposure), scales multipliers into exact `i64` integers, verifies
//! exact bound authorities, applies exact `i128` complemented MIR rounding, and attaches full
//! [`cut::CombinedProof`] metadata.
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
use milp_core::model::{column as model_col, row as model_row};
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};
use milp_exact::integer;
use milp_lp::basis;
use milp_lp::node::{self as lp_node, cuts as lp_cuts, view as lp_view};
use milp_lp::structure::{self, tables};

use crate::separate::gomory_tableau;
use crate::{cut, exact, separate, settings};

/// Smooth row-count taper for extra Gomory cut support allowance above `max_support`.
///
/// Small formulations (`rows <= FULL_BONUS_ROWS`) admit up to one full column-width of extra
/// support (`cols`), tapering linearly across `(FULL_BONUS_ROWS, FLOOR_BONUS_ROWS]` down to a
/// `cols / FLOOR_DIVISOR` floor on large matrices to avoid a discontinuous cliff at `512` rows.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

    fn bonus(self, rows: usize, cols: usize) -> usize {
        let floor_bonus = cols / self.floor_divisor.max(1);
        if rows <= self.full_bonus_rows || self.floor_bonus_rows <= self.full_bonus_rows {
            return cols;
        }
        if rows >= self.floor_bonus_rows {
            return floor_bonus;
        }
        let span = u64::try_from(self.floor_bonus_rows.saturating_sub(self.full_bonus_rows))
            .unwrap_or(u64::MAX)
            .max(1);
        let remaining = u64::try_from(self.floor_bonus_rows.saturating_sub(rows)).unwrap_or(0);
        let extra = u64::try_from(cols.saturating_sub(floor_bonus)).unwrap_or(u64::MAX);
        let taper = u128::from(extra).saturating_mul(u128::from(remaining)) / u128::from(span);

        floor_bonus.saturating_add(usize::try_from(taper).unwrap_or(usize::MAX))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum TableauVar {
    Column(model_col::Id),
    ProblemRow(model_row::Id),
    CutRow(row_origin::RowRef),
}

#[derive(Clone, Copy, Debug)]
struct CandidateRow {
    position: u32,
    var: TableauVar,
    score: f64,
}

/// Separates exact Gomory mixed-integer cuts from `lp`'s optimal simplex tableau.
#[must_use]
pub fn separate(
    lp: &mut lp_node::NodeLp,
    env: &separate::SeparationEnv<'_>,
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    if env.is_cancelled() {
        return separate::SeparationResult::cancelled(Vec::new(), 0);
    }

    let cfg = env.control.settings.gomory;
    let away = cfg.fractions.away.approximate();
    let away_rhs = cfg.fractions.away_rhs.approximate();
    let min_eff = cfg.limits.min_efficacy.approximate();
    let max_cand = cfg.fractions.candidates.as_usize();
    let support_bonus = SupportBudgetPolicy::DEFAULT.bonus(
        env.model.problem.rows().len(),
        env.model.problem.columns().len(),
    );
    let max_support = cfg
        .limits
        .max_support
        .as_usize()
        .saturating_add(support_bonus);

    // Preload active cut metadata so `with_tableau` only reads basis statuses and B^-1 rows.
    let active_cuts: BTreeMap<row_origin::RowRef, lp_cuts::ActiveCut> = lp
        .active_cuts_list()
        .into_iter()
        .filter(|ac| {
            structure::is_valid_at(ac.validity, env.scope.level, env.scope.lineage)
                && (cfg.fractions.scope == settings::GomoryScope::Node
                    || ac.validity.region() == validity::Region::Global)
        })
        .map(|ac| (ac.row_ref, ac))
        .collect();

    let Some(iterate) = lp.iterate() else {
        return separate::SeparationResult::completed(Vec::new(), 0);
    };
    let mut col_statuses = Vec::with_capacity(env.model.problem.columns().len());
    for (col, _) in env.model.problem.columns().iter() {
        col_statuses.push(iterate.col_status(col));
    }
    let mut row_statuses = Vec::with_capacity(env.model.problem.rows().len());
    for (row, _) in env.model.problem.rows().iter() {
        row_statuses.push(iterate.row_status(row));
    }
    let mut cut_statuses: BTreeMap<row_origin::RowRef, basis::VarBasisStatus> = BTreeMap::new();
    for &rref in active_cuts.keys() {
        if let Some(status) = iterate.cut_status(rref) {
            cut_statuses.insert(rref, status);
        }
    }

    // Collect tableau candidates and B^-1 rows inside `tableau()` without leaking simplex types.
    let Some(mut tableau) = lp.tableau() else {
        return separate::SeparationResult::completed(Vec::new(), 0);
    };
    let header = tableau.header();
    let mut work = u64::try_from(header.len()).unwrap_or(0);

    let mut candidates: Vec<CandidateRow> = Vec::new();
    for entry in &header {
        let (var, frac, weight) = match entry.basic {
            lp_view::TableauBasic::Column(col) => {
                let Some(info) = env.model.problem.columns().get(col) else {
                    continue;
                };
                if info.integrality() != model_col::Integrality::Integer {
                    continue;
                }
                let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
                let frac = (val - val.round()).abs();
                if frac < away || !frac.is_finite() {
                    continue;
                }
                (
                    TableauVar::Column(col),
                    frac,
                    entry.edge_weight.unwrap_or(1.0),
                )
            }
            lp_view::TableauBasic::Row(lp_cuts::NodeRowOrigin::Problem(row_id)) => {
                let Some(row_def) = env.model.problem.rows().get(row_id) else {
                    continue;
                };
                let all_int =
                    !row_def.terms().is_empty()
                        && row_def.terms().iter().all(|&(c, _)| {
                            env.model.problem.columns().get(c).is_some_and(|col| {
                                col.integrality() == model_col::Integrality::Integer
                            })
                        });
                if !all_int {
                    continue;
                }
                let gcd_u64 = row_def.terms().iter().fold(0_u64, |acc, &(_, v)| {
                    integer::gcd_u64(acc, v.unsigned_abs())
                });
                let divisor = (gcd_u64.max(1)) as f64;
                let act: f64 = row_def
                    .terms()
                    .iter()
                    .map(|&(c, v)| {
                        (v as f64) * env.relaxation.point.get(c.slot()).copied().unwrap_or(0.0)
                    })
                    .sum();
                let scaled = act / divisor;
                let frac = (scaled - scaled.round()).abs();
                if frac < away || !frac.is_finite() {
                    continue;
                }
                (
                    TableauVar::ProblemRow(row_id),
                    frac,
                    entry.edge_weight.unwrap_or(1.0),
                )
            }
            _ => continue,
        };
        let score = frac / weight.max(1e-6).sqrt();
        candidates.push(CandidateRow {
            position: entry.position,
            var,
            score,
        });
    }

    candidates.sort_by(|l, r| {
        r.score
            .total_cmp(&l.score)
            .then_with(|| l.position.cmp(&r.position))
    });
    candidates.truncate(max_cand);

    let mut inv_rows: Vec<(CandidateRow, Vec<(lp_cuts::NodeRowOrigin, f64)>)> = Vec::new();
    let mut buf = Vec::new();
    for cand in candidates {
        if env.is_cancelled() || work >= env.control.budget {
            break;
        }
        if tableau.inverse_row(cand.position, &mut buf).is_ok() && !buf.is_empty() {
            work = work.saturating_add(u64::try_from(buf.len()).unwrap_or(0).saturating_mul(2));
            inv_rows.push((cand, buf.clone()));
        }
    }
    drop(tableau);

    if env.is_cancelled() {
        return separate::SeparationResult::cancelled(Vec::new(), work);
    }

    let limits = GomoryLimits {
        away_rhs,
        min_eff,
        max_support,
        max_range: u128::from(cfg.limits.max_range.get()),
    };
    let mut cuts = Vec::new();
    for (cand, raw_rho) in inv_rows {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
        let ctx = GomoryContext {
            env,
            statuses: gomory_tableau::TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
                cut_statuses: &cut_statuses,
            },
            limits,
        };
        if let Some(cut) = derive_gmi_cut(&ctx, cand, &raw_rho, &mut work) {
            cuts.push(cut);
        }
    }

    separate::SeparationResult::completed(cuts, work)
}

#[derive(Clone, Copy)]
pub(super) struct GomoryLimits {
    away_rhs: f64,
    min_eff: f64,
    max_support: usize,
    max_range: u128,
}

pub(super) struct GomoryContext<'a> {
    pub(super) env: &'a separate::SeparationEnv<'a>,
    pub(super) statuses: gomory_tableau::TableauStatuses<'a>,
    pub(super) limits: GomoryLimits,
}

fn derive_gmi_cut(
    ctx: &GomoryContext<'_>,
    cand: CandidateRow,
    raw_rho: &[(lp_cuts::NodeRowOrigin, f64)],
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
    let min_share = cfg.multipliers.min_weight.approximate();
    let target_scale =
        (1_u64 << cfg.multipliers.multiplier_bits.get().min(30)) as f64 / max_abs_rho;

    let mut multipliers: Vec<(lp_cuts::NodeRowOrigin, i64)> = Vec::new();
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
        || max_int_mult > min_int_mult.saturating_mul(cfg.multipliers.weight_range.get())
    {
        return None;
    }

    // Build exact ActivityBase: sum_r mult_r * (a_r^T x - g_r * s_r) = 0.
    let mut terms: BTreeMap<TableauVar, i128> = BTreeMap::new();
    let mut activities: BTreeMap<lp_cuts::NodeRowOrigin, gomory_tableau::RowActivityInfo> =
        BTreeMap::new();
    let mut joined_validity = match cfg.fractions.scope {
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
    let is_level_scope = cfg.fractions.scope == settings::GomoryScope::Level;
    let effective_lineage = if is_level_scope {
        None
    } else {
        ctx.env.scope.lineage
    };

    for &(origin, mult) in &multipliers {
        let info = gomory_tableau::read_row_activity(ctx, origin)?;
        joined_validity =
            separate::join_validity(joined_validity, info.validity, effective_lineage)?;
        *work = work.saturating_add(u64::try_from(info.terms.len()).unwrap_or(0));
        let m128 = i128::from(mult);
        for &(col, coeff) in &info.terms {
            let entry = terms.entry(TableauVar::Column(col)).or_insert(0);
            *entry = entry.checked_add(m128.checked_mul(i128::from(coeff))?)?;
        }
        let row_var = match origin {
            lp_cuts::NodeRowOrigin::Problem(id) => TableauVar::ProblemRow(id),
            lp_cuts::NodeRowOrigin::Cut(rref) => TableauVar::CutRow(rref),
            lp_cuts::NodeRowOrigin::Unmapped | _ => return None,
        };
        let entry = terms.entry(row_var).or_insert(0);
        *entry = entry.checked_sub(m128.checked_mul(i128::from(info.divisor))?)?;
        activities.insert(origin, info);
    }
    terms.retain(|_, v| *v != 0);

    let own_coeff = terms.get(&cand.var).copied().unwrap_or(0);
    if own_coeff == 0 {
        return None;
    }
    let divisor = own_coeff.checked_abs()?;
    let sign = own_coeff.signum();
    let bound_limit = cfg.multipliers.bound_limit.power();

    struct VubSlackTerm {
        col: model_col::Id,
        vub: tables::VubEntry,
        signed_coeff: i128,
        row_premises: Vec<(cut::RowPremise, i128)>,
        col_premises: Vec<(cut::ColumnPremise, i128)>,
    }

    // Determine exact Shift (or active VUB substitution on continuous columns) for every variable in `terms`.
    let mut bound_terms: BTreeMap<TableauVar, (i128, separate::Shift)> = BTreeMap::new();
    let mut vub_int_deltas: BTreeMap<model_col::Id, i128> = BTreeMap::new();
    let mut vub_slacks: Vec<VubSlackTerm> = Vec::new();
    let mut upper = 0_i128;

    for (&var, &coeff) in &terms {
        let signed_coeff = coeff.checked_mul(sign)?;
        match gomory_tableau::determine_var_shift(ctx, &activities, var, cand.var, bound_limit)? {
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
                    vub: sub.vub,
                    signed_coeff,
                    row_premises: sub.row_premises,
                    col_premises: sub.col_premises,
                });
            }
        }
    }

    for (bin_col, delta) in vub_int_deltas {
        let key = TableauVar::Column(bin_col);
        if let Some((coeff_ref, _)) = bound_terms.get_mut(&key) {
            *coeff_ref = coeff_ref.checked_add(delta)?;
        } else {
            let shift = gomory_tableau::determine_bound_shift(ctx, &activities, key, bound_limit)?;
            bound_terms.insert(key, (delta, shift));
        }
    }

    let mut shifted_terms = Vec::with_capacity(bound_terms.len());
    for (var, (signed_coeff, shift)) in bound_terms {
        let (s_coeff, constant) = shift.apply(signed_coeff)?;
        upper = upper.checked_sub(constant)?;
        shifted_terms.push((var, s_coeff, shift));
    }

    // Try k in {1, -1} first, falling back to {2, -2, 3, -3} if the normalized RHS fraction was too close to integer.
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
        let mut x_terms: Vec<(model_col::Id, i128)> = Vec::new();
        let mut col_premises: Vec<(cut::ColumnPremise, i128)> = Vec::new();
        let mut local_row_premises = Vec::with_capacity(multipliers.len());
        let mut ok = true;

        for &(var, s_coeff, shift) in &shifted_terms {
            let Some(scaled) = s_coeff.checked_mul(k) else {
                ok = false;
                break;
            };
            let is_int = match var {
                TableauVar::Column(col) => ctx
                    .env
                    .model
                    .problem
                    .columns()
                    .get(col)
                    .is_some_and(|c| c.integrality() == model_col::Integrality::Integer),
                TableauVar::ProblemRow(row_id) => activities
                    .get(&lp_cuts::NodeRowOrigin::Problem(row_id))
                    .is_some_and(|a| a.integrality == model_col::Integrality::Integer),
                TableauVar::CutRow(_) => false,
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
                    && let TableauVar::Column(col) = var
                {
                    let (side, val) = match shift {
                        separate::Shift::Lower(lo) => (domain::Side::Lower, lo),
                        separate::Shift::Upper(hi) => (domain::Side::Upper, hi),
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
                TableauVar::Column(col) => {
                    x_terms.push((col, restored_coeff));
                    col_premises.push((shift.premise(col), rounded.abs()));
                }
                TableauVar::ProblemRow(row_id) => {
                    let Some(act) = activities.get(&lp_cuts::NodeRowOrigin::Problem(row_id)) else {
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
                        separate::Shift::Lower(lo) => (domain::Side::Lower, lo),
                        separate::Shift::Upper(hi) => (domain::Side::Upper, hi),
                    };
                    local_row_premises.push((
                        cut::RowPremise::problem(row_id, side, act.divisor, val),
                        rounded.abs(),
                    ));
                }
                TableauVar::CutRow(rref) => {
                    let Some(act) = activities.get(&lp_cuts::NodeRowOrigin::Cut(rref)) else {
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
                    let separate::Shift::Upper(val) = shift else {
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
            let Some(scaled_s) = vs.signed_coeff.checked_neg().and_then(|v| v.checked_mul(k))
            else {
                ok = false;
                break;
            };
            let rounded_s = rounding.continuous_coeff(scaled_s);
            if rounded_s != 0 {
                let Some(by) = rounded_s.checked_mul(vs.vub.factor) else {
                    ok = false;
                    break;
                };
                let Some(neg_x) = rounded_s.checked_neg() else {
                    ok = false;
                    break;
                };
                let Some(constant) = rounded_s.checked_mul(vs.vub.offset) else {
                    ok = false;
                    break;
                };
                let Some(next_rhs) = rhs.checked_sub(constant) else {
                    ok = false;
                    break;
                };
                rhs = next_rhs;
                x_terms.push((vs.col, neg_x));
                x_terms.push((vs.vub.binary, by));
            }
        }
        if !ok {
            continue;
        }
        // Record base row multipliers in provenance using post-sign, post-k effective multipliers.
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
                    lp_cuts::NodeRowOrigin::Problem(row_id) => {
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
                                cut::RowPremise::problem(row_id, side, act.divisor, val),
                                eff_mult.abs(),
                            ));
                        }
                    }
                    lp_cuts::NodeRowOrigin::Cut(rref) => {
                        if let Some(val) = act.exact_upper {
                            local_row_premises
                                .push((cut::RowPremise::cut(rref, val), eff_mult.abs()));
                        }
                    }
                    lp_cuts::NodeRowOrigin::Unmapped | _ => {}
                }
            }
        }
        if !ok {
            continue;
        }

        let Some(deriv) = exact::Derivation::new(x_terms, rhs) else {
            continue;
        };
        let proof = cut::CutProof::combined(
            joined_validity,
            cut::CombinedProof::new(
                local_row_premises,
                col_premises,
                divisor,
                cut::RoundMode::Exact,
            ),
        );
        let level_sides: Option<Vec<lp_view::BoundSides>> = (cfg.fractions.scope
            == settings::GomoryScope::Level
            && (ctx.env.scope.validity.region() != validity::Region::Global
                || ctx.env.scope.lineage.is_some()))
        .then(|| {
            ctx.env
                .model
                .problem
                .columns()
                .iter()
                .map(|(_, col)| {
                    let lo_auth = if col.lower().is_free() {
                        lp_view::SideAuthority::Steering
                    } else {
                        lp_view::SideAuthority::Exact
                    };
                    let hi_auth = if col.upper().is_free() {
                        lp_view::SideAuthority::Steering
                    } else {
                        lp_view::SideAuthority::Exact
                    };
                    lp_view::BoundSides::new(col.domain_bounds(), lo_auth, hi_auth)
                })
                .collect()
        });
        let bound_sides = level_sides
            .as_deref()
            .unwrap_or(ctx.env.relaxation.col_sides);
        let Some(cut) = deriv.into_cut(
            cut::SeparatorSlot::Gomory,
            ctx.env.model.problem,
            bound_sides,
            proof,
        ) else {
            continue;
        };
        if cut.support() > ctx.limits.max_support {
            continue;
        }
        if !cut.dynamism().is_some_and(|d| d <= ctx.limits.max_range) {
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
    use std::sync::Arc;

    use milp_core::domain;
    use milp_core::model::{builder, column, level, row};
    use milp_core::space::{node as space_node, validity};
    use milp_lp::basis;
    use milp_lp::node::{cuts as lp_cuts, view as lp_view};
    use milp_lp::structure;

    use crate::separate::{gomory, gomory_tableau};
    use crate::{cut, separate, settings};

    #[test]
    fn support_budget_tapers_monotonically_without_cliff() {
        let policy = gomory::SupportBudgetPolicy::DEFAULT;
        let cols = 400_usize;

        assert_eq!(policy.bonus(0, cols), cols);
        assert_eq!(policy.bonus(512, cols), cols);
        let at_513 = policy.bonus(513, cols);
        assert!(at_513 <= cols && at_513 >= cols - 1);
        assert_eq!(policy.bonus(1_280, cols), 250);
        assert_eq!(policy.bonus(2_048, cols), cols / 4);
        assert_eq!(policy.bonus(10_000, cols), cols / 4);

        let mut prev = policy.bonus(512, cols);
        for rows in 513..=2_048 {
            let cur = policy.bonus(rows, cols);
            assert!(cur <= prev);
            prev = cur;
        }
    }

    #[test]
    fn gomory_uses_post_sign_row_premise_side_and_level_scope_ignores_local_bounds_without_lineage()
    {
        let stores = structure::Structure::new();
        let mut col_sides = vec![
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 10).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 1).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            ),
        ];
        // Point violates a0 - a1 <= 1 (1.5 - 0 = 1.5 > 1) and sits tightly at Lower(-3) of ra.
        let point = [1.5_f64, 0.0_f64];
        let mut cut_settings = settings::CutSettings::default();
        cut_settings.gomory.fractions.scope = settings::GomoryScope::Level;
        let node_scope = validity::Validity::below(space_node::NodeId::new(0, 2));

        let active_cuts = BTreeMap::new();
        let cut_statuses = BTreeMap::new();
        let col_statuses = vec![
            Some(basis::VarBasisStatus::Basic),
            Some(basis::VarBasisStatus::Lower),
        ];
        let row_statuses = vec![Some(basis::VarBasisStatus::Lower)];
        let statuses = gomory_tableau::TableauStatuses {
            active_cuts: &active_cuts,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
            cut_statuses: &cut_statuses,
        };
        let limits = super::GomoryLimits {
            away_rhs: 0.01,
            min_eff: 0.0,
            max_support: 100,
            max_range: 1_000_000,
        };

        // Tableau row from mult = [(ra, +1)]: own_coeff on a0 = -2 => sign = -1, k = 1 => eff_mult = -1!
        // With `GomoryScope::Level`, `unscoped()` resets validity to global AND must read global bounds (`a1 <= 10`, not local `1`).
        let mut pb2 = builder::Builder::new();
        let a0 = pb2
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let a1 = pb2
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let ra = pb2
            .add_row(
                row::Row::between(
                    vec![(a0, -2), (a1, 2)],
                    -3,
                    5,
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap(),
            )
            .unwrap();
        let prob2 = Arc::new(pb2.build());
        let row_sides2 = vec![lp_view::BoundSides::new(
            domain::Bounds::new(-3, 5).unwrap(),
            lp_view::SideAuthority::Exact,
            lp_view::SideAuthority::Exact,
        )];
        let env2 = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob2, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides2, &point),
            separate::SeparationScope::root(node_scope, level::Id::new(0)),
        )
        .with_control(separate::PassControl::new(cut_settings, u64::MAX, None));
        let ctx2 = super::GomoryContext {
            env: &env2,
            statuses,
            limits,
        };

        let cand = super::CandidateRow {
            position: 0,
            var: super::TableauVar::Column(a0),
            score: 0.5,
        };
        let mut work = 0_u64;
        let derived = super::derive_gmi_cut(
            &ctx2,
            cand,
            &[(lp_cuts::NodeRowOrigin::Problem(ra), 1.0_f64)],
            &mut work,
        )
        .expect("expected derived GMI cut");
        let comb = derived.proof().as_combined().expect("combined proof");
        assert!(
            comb.rows.iter().any(|(p, _)| matches!(
                p,
                cut::RowPremise::Problem {
                    row,
                    side: domain::Side::Lower,
                    value: -3,
                    ..
                } if *row == ra
            )),
            "expected post-sign eff_mult = -1 to pick Lower(-3) premise: {:?}",
            comb.rows
        );
        // `GomoryScope::Level` resets validity to global even when node_scope != global and lineage == None.
        assert_eq!(derived.proof().validity(), prob2.validity());
        col_sides.clear();
    }

    #[test]
    fn gomory_substitutes_vub_and_enforces_level_vs_node_isolation() {
        // 2*x_b + 3*x = 4, x <= 2*y + 1 (r0), x_b in {0, 1}, y in [0, 5] globally (locally [0, 1]),
        // x >= 0 continuous. At LP point (x_b = 0.5, x = 1.0, y = 0.0), bound_room for x is 1.0
        // (Lower(0)) while VUB room = 2*0 + 1 - 1 = 0.0 < 1.0!
        let mut pb = builder::Builder::new();
        let x_b = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let x = pb
            .add_column(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        let y = pb
            .add_column(column::Column::bounded(0, 5, column::Integrality::Integer).unwrap())
            .unwrap();
        let r0 = pb
            .add_row(row::Row::at_most(
                vec![(x, 1), (y, -2)],
                1,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let r1 = pb
            .add_row(row::Row::equal(
                vec![(x_b, 2), (x, 3)],
                4,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
        let prob = Arc::new(pb.build());

        let node_id = space_node::NodeId::new(0, 4);
        let root_lin = space_node::Lineage::root(space_node::NodeId::new(0, 0));
        let lin = space_node::Lineage::below(&root_lin, node_id);
        let node_scope = validity::Validity::below(node_id);

        let mut stores = structure::Structure::new();
        stores
            .vubs
            .insert(structure::tables::VubEntry::new(x, y, 2, 1, node_scope));

        let col_sides = vec![
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 1).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(0, domain::BOUND_LIMIT).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Steering,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 1).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            ),
        ];
        let row_sides = vec![
            lp_view::BoundSides::new(
                domain::Bounds::new(-domain::BOUND_LIMIT, 1).unwrap(),
                lp_view::SideAuthority::Steering,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(4, 4).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            ),
        ];
        let point = [0.5_f64, 1.0_f64, 0.0_f64];
        let active_cuts = BTreeMap::new();
        let cut_statuses = BTreeMap::new();
        let col_statuses = vec![
            Some(basis::VarBasisStatus::Basic),
            Some(basis::VarBasisStatus::Lower),
            Some(basis::VarBasisStatus::Lower),
        ];
        let row_statuses = vec![
            Some(basis::VarBasisStatus::Upper),
            Some(basis::VarBasisStatus::Upper),
        ];
        let statuses = gomory_tableau::TableauStatuses {
            active_cuts: &active_cuts,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
            cut_statuses: &cut_statuses,
        };
        let limits = super::GomoryLimits {
            away_rhs: 0.01,
            min_eff: 1e-6,
            max_support: 100,
            max_range: 1_000_000,
        };
        let cand = super::CandidateRow {
            position: 0,
            var: super::TableauVar::Column(x_b),
            score: 0.5,
        };

        // 1. Node scope must substitute the node-local VUB, keep Below(node) validity, and attach premises.
        let mut node_cfg = settings::CutSettings::default();
        node_cfg.gomory.fractions.scope = settings::GomoryScope::Node;
        let node_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(node_scope, level::Id::new(0)).with_lineage(Some(&lin)),
        )
        .with_control(separate::PassControl::new(node_cfg, u64::MAX, None));
        let node_ctx = super::GomoryContext {
            env: &node_env,
            statuses,
            limits,
        };
        let mut work = 0_u64;
        let node_cut = super::derive_gmi_cut(
            &node_ctx,
            cand,
            &[(lp_cuts::NodeRowOrigin::Problem(r1), 1.0_f64)],
            &mut work,
        )
        .expect("expected Node-scope GMI cut with VUB substitution");
        assert_eq!(node_cut.validity(), node_scope);
        assert!(node_cut.efficacy(&point) > 0.1);
        let comb = node_cut.proof().as_combined().expect("combined proof");
        assert!(
            comb.rows.iter().any(|(p, _)| matches!(
                p,
                cut::RowPremise::Problem { row, side: domain::Side::Upper, value: 1, .. } if *row == r0
            )),
            "expected VUB row premise r0: {:?}",
            comb.rows
        );
        assert!(
            comb.columns
                .iter()
                .any(|(p, _)| { p.column == y && p.side == domain::Side::Upper && p.value == 1 }),
            "expected local binary Upper(1) premise on y: {:?}",
            comb.columns
        );
        // Check all feasible integer points for y in {0, 1}, x_b in {0, 1}, 2*x_b + 3*x = 4, 0 <= x <= 2*y + 1:
        // Only y=1, x_b=0, x=4/3? For integer test points: check x_b=0, y=1, x=1 (within box) and x_b=1, y=0, x=0 (not on eq? check eq points!).
        // Check points satisfying 2*x_b + 3*x <= 4 and x <= 2*y + 1:
        for pt in [vec![0, 0, 0], vec![1, 0, 0], vec![0, 1, 1], vec![0, 0, 1]] {
            assert!(
                node_cut.satisfies_exact(&pt),
                "cut {:?} <= {} violated feasible point {:?}",
                node_cut.terms(),
                node_cut.upper(),
                pt
            );
        }

        // 2. Level scope MUST ignore the node-local VUB (Below(node)), staying Global (or producing no local cut).
        let mut level_cfg = settings::CutSettings::default();
        level_cfg.gomory.fractions.scope = settings::GomoryScope::Level;
        let level_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(node_scope, level::Id::new(0)).with_lineage(Some(&lin)),
        )
        .with_control(separate::PassControl::new(level_cfg, u64::MAX, None));
        let level_ctx = super::GomoryContext {
            env: &level_env,
            statuses,
            limits,
        };
        let mut level_work = 0_u64;
        if let Some(level_cut) = super::derive_gmi_cut(
            &level_ctx,
            cand,
            &[(lp_cuts::NodeRowOrigin::Problem(r1), 1.0_f64)],
            &mut level_work,
        ) {
            assert_eq!(level_cut.validity().region(), validity::Region::Global);
            assert!(!level_cut.terms().iter().any(|&(c, _)| c == y));
        }

        // 3. Global VUB under Level scope MUST work at a node while keeping Global validity and NOT leaking local y<=1!
        let mut pb_g = builder::Builder::new();
        let gx_b = pb_g.add_column(column::Column::binary().unwrap()).unwrap();
        let gx = pb_g
            .add_column(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        let gy = pb_g.add_column(column::Column::binary().unwrap()).unwrap();
        let gr0 = pb_g
            .add_row(row::Row::at_most(
                vec![(gx, 1), (gy, -2)],
                1,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let gr1 = pb_g
            .add_row(row::Row::equal(
                vec![(gx_b, 2), (gx, 3)],
                4,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
        let prob_g = Arc::new(pb_g.build());
        let mut stores_g = structure::Structure::new();
        stores_g.vubs.insert(structure::tables::VubEntry::new(
            gx,
            gy,
            2,
            1,
            prob_g.validity(),
        ));
        let g_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob_g, &stores_g),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(node_scope, level::Id::new(0)).with_lineage(Some(&lin)),
        )
        .with_control(separate::PassControl::new(level_cfg, u64::MAX, None));
        let g_ctx = super::GomoryContext {
            env: &g_env,
            statuses,
            limits,
        };
        let mut g_work = 0_u64;
        let g_cut = super::derive_gmi_cut(
            &g_ctx,
            super::CandidateRow {
                position: 0,
                var: super::TableauVar::Column(gx_b),
                score: 0.5,
            },
            &[(lp_cuts::NodeRowOrigin::Problem(gr1), 1.0_f64)],
            &mut g_work,
        )
        .expect("expected Level-scope GMI cut using Global VUB");
        assert_eq!(g_cut.validity(), prob_g.validity());
        let g_comb = g_cut.proof().as_combined().expect("combined proof");
        assert!(
            g_comb.rows.iter().any(|(p, _)| matches!(
                p,
                cut::RowPremise::Problem { row, .. } if *row == gr0
            )),
            "expected global VUB row premise gr0"
        );

        // 4. Local row tightening on gr0 under Node scope still attaches the global VUB row premise.
        let mut tight_row_sides = row_sides.clone();
        if let Some(slot0) = tight_row_sides.get_mut(gr0.slot()) {
            *slot0 = lp_view::BoundSides::new(
                domain::Bounds::new(-domain::BOUND_LIMIT, 0).unwrap(),
                lp_view::SideAuthority::Steering,
                lp_view::SideAuthority::Exact,
            );
        }
        let tight_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob_g, &stores_g),
            separate::RelaxationState::new(&col_sides, &tight_row_sides, &point),
            separate::SeparationScope::root(node_scope, level::Id::new(0)).with_lineage(Some(&lin)),
        )
        .with_control(separate::PassControl::new(node_cfg, u64::MAX, None));
        let tight_ctx = super::GomoryContext {
            env: &tight_env,
            statuses,
            limits,
        };
        let mut tight_work = 0_u64;
        let tight_cut = super::derive_gmi_cut(
            &tight_ctx,
            super::CandidateRow {
                position: 0,
                var: super::TableauVar::Column(gx_b),
                score: 0.5,
            },
            &[(lp_cuts::NodeRowOrigin::Problem(gr1), 1.0_f64)],
            &mut tight_work,
        )
        .expect("expected Node-scope GMI cut when VUB row has locally tightened row_sides");
        let tight_comb = tight_cut.proof().as_combined().expect("combined proof");
        assert!(
            tight_comb.rows.iter().any(|(p, _)| matches!(
                p,
                cut::RowPremise::Problem { row, side: domain::Side::Upper, value: 1, .. } if *row == gr0
            )),
            "expected global VUB row premise gr0 even when row_sides is locally tightened: {:?}",
            tight_comb.rows
        );
    }
}
