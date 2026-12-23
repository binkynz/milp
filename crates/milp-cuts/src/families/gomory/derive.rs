//! Multiplier precision scaling and scale-aware Gomory Mixed-Integer cut drivers.

use std::collections::BTreeMap;

use milp_core::problem::constraint;
use milp_core::space::validity;
use milp_core::util;
use milp_exact::integer;

use super::multipliers;
use super::tableau as gomory_tableau;
use crate::{env as separate, exact, settings};

// Model column boxes for level-scoped Gomory cuts outside the global root scope, or `None` when
// the relaxation's own column sides apply. Charges one op per 8 columns swept, the same rate as
// the tableau header scan.
pub(super) fn level_bound_sides(
    env: &separate::SeparationEnv<'_>,
    meter: &mut super::GomoryMeter<'_>,
) -> Option<Vec<exact::BoundSides>> {
    let level_scoped = env.control.settings.gomory.scope == settings::GomoryScope::Level
        && (env.scope.validity.region() != validity::Region::Global || env.scope.lineage.is_some());
    if !level_scoped {
        return None;
    }
    let cols = env.model.problem.columns();
    meter.charge(util::sat_u64(cols.len().div_ceil(8)));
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
    meter: &mut super::GomoryMeter<'_>,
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
    meter.charge(ops);
    cache.insert(origin, norm);
    norm
}

pub(super) fn derive_gmi_cut(
    ctx: &gomory_tableau::GomoryContext<'_>,
    cand: super::CandidateRow,
    raw_rho: &[(gomory_tableau::TableauRowOrigin, f64)],
    bound_sides: &[exact::BoundSides],
    row_norms: &mut BTreeMap<gomory_tableau::TableauRowOrigin, u64>,
    meter: &mut super::GomoryMeter<'_>,
) -> super::DeriveOutcome {
    if ctx.env.is_cancelled() || meter.is_expired() {
        return super::DeriveOutcome::Stopped;
    }
    let cfg = ctx.env.control.settings.gomory;
    let max_abs_rho = raw_rho
        .iter()
        .map(|&(_, v)| v.abs())
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max);
    if max_abs_rho <= 1e-12 || !max_abs_rho.is_finite() {
        return super::DeriveOutcome::NoCut;
    }
    let range_inv = 1.0 / (cfg.weight_range.max(1) as f64);
    let primary = MultiplierPrecision {
        max_abs_rho,
        min_share: crate::settings::ppm_to_f64(cfg.min_weight).min(range_inv),
        weight_range: cfg.weight_range,
    };
    match derive_gmi_cut_with_precision(ctx, cand, raw_rho, bound_sides, primary, meter) {
        super::DeriveOutcome::NoCut => {}
        outcome => return outcome,
    }

    // Only retry with extended multiplier precision or scale-aware row normalization at global
    // root scope when the tighter raw pass failed while budget remains. Local tree-node passes
    // keep the tighter conditioning without burning node budget.
    if ctx.env.is_cancelled() || meter.is_expired() {
        return super::DeriveOutcome::Stopped;
    }
    let is_root_scope = ctx.env.scope.validity.region() == validity::Region::Global
        && ctx.env.scope.lineage.is_none();
    if !is_root_scope || meter.work >= meter.budget() {
        return super::DeriveOutcome::NoCut;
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
            match derive_gmi_cut_with_precision(ctx, cand, raw_rho, bound_sides, extended, meter) {
                super::DeriveOutcome::NoCut => {}
                outcome => return outcome,
            }
        }
    }

    if ctx.env.is_cancelled() || meter.is_expired() {
        return super::DeriveOutcome::Stopped;
    }
    if meter.work < meter.budget() {
        return derive_gmi_cut_scale_aware(ctx, cand, raw_rho, bound_sides, row_norms, meter);
    }

    super::DeriveOutcome::NoCut
}

fn derive_gmi_cut_with_precision(
    ctx: &gomory_tableau::GomoryContext<'_>,
    cand: super::CandidateRow,
    raw_rho: &[(gomory_tableau::TableauRowOrigin, f64)],
    bound_sides: &[exact::BoundSides],
    precision: MultiplierPrecision,
    meter: &mut super::GomoryMeter<'_>,
) -> super::DeriveOutcome {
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
            return super::DeriveOutcome::NoCut;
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
        return super::DeriveOutcome::NoCut;
    }

    multipliers::derive_gmi_cut_from_multipliers(ctx, cand, multipliers, bound_sides, meter)
}

fn derive_gmi_cut_scale_aware(
    ctx: &gomory_tableau::GomoryContext<'_>,
    cand: super::CandidateRow,
    raw_rho: &[(gomory_tableau::TableauRowOrigin, f64)],
    bound_sides: &[exact::BoundSides],
    row_norms: &mut BTreeMap<gomory_tableau::TableauRowOrigin, u64>,
    meter: &mut super::GomoryMeter<'_>,
) -> super::DeriveOutcome {
    let cfg = ctx.env.control.settings.gomory;
    let mut scaled_rho: Vec<(gomory_tableau::TableauRowOrigin, f64, f64)> =
        Vec::with_capacity(raw_rho.len());
    let mut max_contrib = 0.0_f64;
    for &(origin, val) in raw_rho {
        if ctx.env.is_cancelled() || meter.is_expired() {
            return super::DeriveOutcome::Stopped;
        }
        if meter.work >= meter.budget() {
            return super::DeriveOutcome::NoCut;
        }
        if !val.is_finite() || val == 0.0 {
            continue;
        }
        let contrib = val.abs() * (row_inf_norm(ctx, origin, row_norms, meter) as f64);
        if !contrib.is_finite() || contrib == 0.0 {
            continue;
        }
        max_contrib = max_contrib.max(contrib);
        scaled_rho.push((origin, val, contrib));
    }
    if max_contrib <= 1e-12 || !max_contrib.is_finite() {
        return super::DeriveOutcome::NoCut;
    }
    let primary_range_inv = 1.0 / (cfg.weight_range.max(1) as f64);
    let primary = ContribPrecision {
        max_contrib,
        min_share: crate::settings::ppm_to_f64(cfg.min_weight).min(primary_range_inv),
        weight_range: cfg.weight_range,
    };
    match derive_gmi_cut_scale_aware_with_precision(
        ctx,
        cand,
        &scaled_rho,
        bound_sides,
        primary,
        meter,
    ) {
        super::DeriveOutcome::NoCut => {}
        outcome => return outcome,
    }

    if ctx.env.is_cancelled() || meter.is_expired() {
        return super::DeriveOutcome::Stopped;
    }
    if meter.work >= meter.budget() {
        return super::DeriveOutcome::NoCut;
    }
    let ext_weight_range = cfg.weight_range.max(EXTENDED_WEIGHT_RANGE);
    let ext_range_inv = 1.0 / (ext_weight_range.max(1) as f64);
    let ext_min_share = primary.min_share.min(EXTENDED_MIN_SHARE).min(ext_range_inv);
    if ext_weight_range <= primary.weight_range && ext_min_share >= primary.min_share {
        return super::DeriveOutcome::NoCut;
    }
    let has_extended_candidates = primary.min_share < primary_range_inv
        || scaled_rho.iter().any(|&(_, _, contrib)| {
            contrib >= ext_min_share * max_contrib && contrib < primary.min_share * max_contrib
        });
    if !has_extended_candidates {
        return super::DeriveOutcome::NoCut;
    }
    let extended = ContribPrecision {
        max_contrib,
        min_share: ext_min_share,
        weight_range: ext_weight_range,
    };
    derive_gmi_cut_scale_aware_with_precision(ctx, cand, &scaled_rho, bound_sides, extended, meter)
}

fn derive_gmi_cut_scale_aware_with_precision(
    ctx: &gomory_tableau::GomoryContext<'_>,
    cand: super::CandidateRow,
    scaled_rho: &[(gomory_tableau::TableauRowOrigin, f64, f64)],
    bound_sides: &[exact::BoundSides],
    precision: ContribPrecision,
    meter: &mut super::GomoryMeter<'_>,
) -> super::DeriveOutcome {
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
        return super::DeriveOutcome::NoCut;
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
            return super::DeriveOutcome::NoCut;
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
        return super::DeriveOutcome::NoCut;
    }
    if let Ok(g_i64) = i64::try_from(mult_gcd)
        && g_i64 > 1
    {
        for (_, m) in &mut multipliers {
            *m /= g_i64;
        }
    }

    multipliers::derive_gmi_cut_from_multipliers(ctx, cand, multipliers, bound_sides, meter)
}
