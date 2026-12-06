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
use milp_core::model::{column as model_col, level as model_level, row as model_row};
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};
use milp_exact::integer;
use milp_lp::node::{self as lp_node, cuts as lp_cuts, view as lp_view};
use milp_lp::{basis, structure};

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
enum TableauVar {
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

#[derive(Clone, Debug)]
struct RowActivityInfo {
    terms: Vec<(model_col::Id, i64)>,
    integrality: model_col::Integrality,
    divisor: i64,
    exact_lower: Option<i64>,
    exact_upper: Option<i64>,
    validity: validity::Validity,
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
            statuses: TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
                cut_statuses: &cut_statuses,
            },
            limits: GomoryLimits {
                away_rhs,
                min_eff,
                max_support,
            },
        };
        if let Some(cut) = derive_gmi_cut(&ctx, cand, &raw_rho, &mut work) {
            cuts.push(cut);
        }
    }

    separate::SeparationResult::completed(cuts, work)
}

struct TableauStatuses<'a> {
    active_cuts: &'a BTreeMap<row_origin::RowRef, lp_cuts::ActiveCut>,
    col_statuses: &'a [Option<basis::VarBasisStatus>],
    row_statuses: &'a [Option<basis::VarBasisStatus>],
    cut_statuses: &'a BTreeMap<row_origin::RowRef, basis::VarBasisStatus>,
}

#[derive(Clone, Copy)]
struct GomoryLimits {
    away_rhs: f64,
    min_eff: f64,
    max_support: usize,
}

struct GomoryContext<'a> {
    env: &'a separate::SeparationEnv<'a>,
    statuses: TableauStatuses<'a>,
    limits: GomoryLimits,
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
    let mut activities: BTreeMap<lp_cuts::NodeRowOrigin, RowActivityInfo> = BTreeMap::new();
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

    for &(origin, mult) in &multipliers {
        let info = read_row_activity(ctx, origin)?;
        joined_validity =
            separate::join_validity(joined_validity, info.validity, ctx.env.scope.lineage)?;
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

    // Determine exact Shift for every variable in `terms`.
    let mut shifted_terms = Vec::with_capacity(terms.len());
    let mut upper = 0_i128;
    let mut shifts: BTreeMap<TableauVar, separate::Shift> = BTreeMap::new();
    for (&var, &coeff) in &terms {
        let shift = determine_var_shift(ctx, &activities, var, bound_limit)?;
        shifts.insert(var, shift);
        let signed_coeff = coeff.checked_mul(sign)?;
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
        // Record base row multipliers in provenance as well.
        for &(origin, mult) in &multipliers {
            if let Some(act) = activities.get(&origin) {
                match origin {
                    lp_cuts::NodeRowOrigin::Problem(row_id) => {
                        let premise = if mult >= 0 {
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
                                i128::from(mult.abs()),
                            ));
                        }
                    }
                    lp_cuts::NodeRowOrigin::Cut(rref) => {
                        if let Some(val) = act.exact_upper {
                            local_row_premises
                                .push((cut::RowPremise::cut(rref, val), i128::from(mult.abs())));
                        }
                    }
                    lp_cuts::NodeRowOrigin::Unmapped | _ => {}
                }
            }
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
            && ctx.env.scope.lineage.is_some())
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
        let max_range = u128::from(cfg.limits.max_range.get());
        if !cut.dynamism().is_some_and(|d| d <= max_range) {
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

fn read_row_activity(
    ctx: &GomoryContext<'_>,
    origin: lp_cuts::NodeRowOrigin,
) -> Option<RowActivityInfo> {
    match origin {
        lp_cuts::NodeRowOrigin::Problem(row_id) => {
            let row_def = ctx.env.model.problem.rows().get(row_id)?;
            let validity = match row_def.origin() {
                model_row::Origin::Model(_) => ctx.env.model.problem.validity(),
                model_row::Origin::Level(lvl) => {
                    let view = model_level::View::new(lvl, model_level::Position::Earlier);
                    if ctx.env.scope.level > lvl {
                        view.after()
                    } else {
                        model_level::View::new(ctx.env.scope.level, model_level::Position::Last)
                            .at_cutoff()
                    }
                }
            };
            if !structure::is_valid_at(validity, ctx.env.scope.level, ctx.env.scope.lineage) {
                return None;
            }
            let (exact_lower, exact_upper) = if ctx.env.control.settings.gomory.fractions.scope
                == settings::GomoryScope::Level
                && ctx.env.scope.lineage.is_some()
                && matches!(row_def.origin(), model_row::Origin::Model(_))
            {
                let (lo, hi) = row_def.bounds();
                (
                    lo.filter(|&v| domain::Bounds::admits(i128::from(v))),
                    hi.filter(|&v| domain::Bounds::admits(i128::from(v))),
                )
            } else {
                let sides = ctx.env.relaxation.row_sides.get(row_id.slot())?;
                (sides.exact_lower(), sides.exact_upper())
            };
            let terms = row_def.terms().to_vec();
            let all_int = !terms.is_empty()
                && terms.iter().all(|&(c, _)| {
                    ctx.env
                        .model
                        .problem
                        .columns()
                        .get(c)
                        .is_some_and(|col| col.integrality() == model_col::Integrality::Integer)
                });
            if let (Some(lo), Some(hi)) = (exact_lower, exact_upper)
                && lo > hi
            {
                return None;
            }

            Some(RowActivityInfo {
                terms,
                integrality: if all_int {
                    model_col::Integrality::Integer
                } else {
                    model_col::Integrality::Continuous
                },
                divisor: 1,
                exact_lower,
                exact_upper,
                validity,
            })
        }
        lp_cuts::NodeRowOrigin::Cut(rref) => {
            let ac = ctx.statuses.active_cuts.get(&rref)?;
            Some(RowActivityInfo {
                terms: ac.terms.clone(),
                integrality: model_col::Integrality::Continuous,
                divisor: 1,
                exact_lower: None,
                exact_upper: Some(ac.upper),
                validity: ac.validity,
            })
        }
        lp_cuts::NodeRowOrigin::Unmapped | _ => None,
    }
}

fn determine_var_shift(
    ctx: &GomoryContext<'_>,
    activities: &BTreeMap<lp_cuts::NodeRowOrigin, RowActivityInfo>,
    var: TableauVar,
    bound_limit: i128,
) -> Option<separate::Shift> {
    let (status, exact_lo, exact_hi, val) = match var {
        TableauVar::Column(col) => {
            let (lo, hi) = if ctx.env.control.settings.gomory.fractions.scope
                == settings::GomoryScope::Level
                && ctx.env.scope.lineage.is_some()
            {
                let col_def = ctx.env.model.problem.columns().get(col)?;
                (col_def.lower().finite(), col_def.upper().finite())
            } else {
                let sides = ctx.env.relaxation.col_sides.get(col.slot())?;
                (sides.exact_lower(), sides.exact_upper())
            };
            let st = ctx.statuses.col_statuses.get(col.slot()).copied().flatten();
            let x = ctx
                .env
                .relaxation
                .point
                .get(col.slot())
                .copied()
                .unwrap_or(0.0);
            (st, lo, hi, x)
        }
        TableauVar::ProblemRow(row_id) => {
            let act = activities.get(&lp_cuts::NodeRowOrigin::Problem(row_id))?;
            let st = ctx
                .statuses
                .row_statuses
                .get(row_id.slot())
                .copied()
                .flatten();
            let raw_act: f64 = act
                .terms
                .iter()
                .map(|&(c, v)| {
                    (v as f64)
                        * ctx
                            .env
                            .relaxation
                            .point
                            .get(c.slot())
                            .copied()
                            .unwrap_or(0.0)
                })
                .sum();
            (
                st,
                act.exact_lower,
                act.exact_upper,
                raw_act / (act.divisor as f64),
            )
        }
        TableauVar::CutRow(rref) => {
            let act = activities.get(&lp_cuts::NodeRowOrigin::Cut(rref))?;
            let st = ctx.statuses.cut_statuses.get(&rref).copied();
            let raw_act: f64 = act
                .terms
                .iter()
                .map(|&(c, v)| {
                    (v as f64)
                        * ctx
                            .env
                            .relaxation
                            .point
                            .get(c.slot())
                            .copied()
                            .unwrap_or(0.0)
                })
                .sum();
            (st, None, act.exact_upper, raw_act)
        }
    };

    let usable_lo = exact_lo.filter(|&lo| i128::from(lo).abs() < bound_limit);
    let usable_hi = exact_hi.filter(|&hi| i128::from(hi).abs() < bound_limit);

    match status {
        Some(basis::VarBasisStatus::Lower) => usable_lo.map(separate::Shift::Lower),
        Some(basis::VarBasisStatus::Upper) => usable_hi.map(separate::Shift::Upper),
        _ => match (usable_lo, usable_hi) {
            (Some(lo), Some(hi)) => Some(separate::Shift::nearer(lo, hi, val)),
            (Some(lo), None) => Some(separate::Shift::Lower(lo)),
            (None, Some(hi)) => Some(separate::Shift::Upper(hi)),
            (None, None) => None,
        },
    }
}

#[cfg(test)]
mod tests {
    use crate::separate::gomory;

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
}
