//! LP trail replay, objective cutoff derivation, pseudocost updates, and branch scoring.

use std::cmp::Ordering;

use milp_core::{clock, domain, problem};
use milp_model::kernel::{model, pseudocost, structure, trail};
use milp_model::lp_bridge::session;
use milp_simplex::bound;

use crate as heur;
use crate::verify;

/// Replays trail entries past `synced_len` into the LP bounds, charging one Node op
/// per entry replayed (a bound lookup plus an optional tighten, like other trail replay).
pub(super) fn sync_dive_trail_into_lp(
    trail_state: &trail::Trail,
    synced_len: &mut usize,
    lp: &mut session::LpSession,
    clock: &mut clock::DetClock,
) -> Result<bool, heur::HeurError> {
    let entries = trail_state.entries();
    let start = (*synced_len).min(entries.len());
    let mut replayed = 0_u64;
    let synced = replay_trail_entries(entries.get(start..).unwrap_or(&[]), lp, &mut replayed);
    if replayed > 0 {
        clock.record(clock::CounterFamily::Node, replayed);
    }
    if synced? {
        *synced_len = entries.len();
        return Ok(true);
    }

    Ok(false)
}

pub(super) fn replay_trail_entries(
    entries: &[trail::TrailEntry],
    lp: &mut session::LpSession,
    replayed: &mut u64,
) -> Result<bool, heur::HeurError> {
    for entry in entries {
        *replayed = replayed.saturating_add(1);
        if let Some(cur) = lp.column_bounds(entry.column) {
            match entry.side {
                domain::Side::Lower => {
                    if entry.applied > cur.upper() {
                        return Ok(false);
                    }
                    if entry.applied <= cur.lower() {
                        continue;
                    }
                }
                domain::Side::Upper => {
                    if entry.applied < cur.lower() {
                        return Ok(false);
                    }
                    if entry.applied >= cur.upper() {
                        continue;
                    }
                }
            }
        }
        if lp.tighten_column(entry.column, entry.side, entry.applied)? == bound::Tightened::Empty {
            return Ok(false);
        }
    }

    Ok(true)
}

pub(super) fn cutoff_from_incumbent(
    km: &model::Model,
    active_slot: usize,
    inc: &[f64],
    clock: &mut clock::DetClock,
) -> Option<i64> {
    if inc.len() != km.num_cols() {
        return None;
    }
    let level0 = km.levels().get(active_slot)?;
    let terms = km.level_terms(active_slot);
    if terms.is_empty() {
        return None;
    }
    let term_scan_ops = u64::try_from(terms.len().div_ceil(8).max(1)).unwrap_or(1);
    clock.record(clock::CounterFamily::Scan, term_scan_ops);
    let cols = km.columns();
    let all_int_obj = terms.iter().all(|t| {
        cols.get(t.column.slot())
            .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
    });
    let can_prune_ties = level0.position == problem::objective::Position::Last;
    if all_int_obj {
        let mut sum_i128 = Some(0_i128);
        for t in terms {
            let x = inc.get(t.column.slot()).copied().unwrap_or(f64::NAN);
            if !x.is_finite() {
                return None;
            }
            let rx = x.round();
            if (x - rx).abs() > 1e-6 || rx < ((i64::MIN / 2) as f64) || rx > ((i64::MAX / 2) as f64)
            {
                sum_i128 = None;
                break;
            }
            let xi = verify::round_f64_in_box(
                domain::Endpoint::Finite(i64::MIN / 2),
                domain::Endpoint::Finite(i64::MAX / 2),
                rx,
            );
            sum_i128 = sum_i128.and_then(|acc| {
                i128::from(t.coeff)
                    .checked_mul(i128::from(xi))
                    .and_then(|prod| acc.checked_add(prod))
            });
        }
        clock.record(clock::CounterFamily::Scan, term_scan_ops);
        if let Some(exact) = sum_i128 {
            let cut = if can_prune_ties {
                let step = level0
                    .grid
                    .filter(|&g| {
                        g > 0
                            && exact % g == 0
                            && terms.iter().all(|t| i128::from(t.coeff) % g == 0)
                    })
                    .unwrap_or(1);
                exact.checked_sub(step)?
            } else {
                exact
            };

            return i64::try_from(cut).ok();
        }
    }

    clock.record(clock::CounterFamily::Scan, term_scan_ops);
    let mut sum_f64 = 0.0_f64;
    for t in terms {
        let x = inc.get(t.column.slot()).copied().unwrap_or(f64::NAN);
        if !x.is_finite() {
            return None;
        }
        sum_f64 += (t.coeff as f64) * x;
    }
    if !sum_f64.is_finite() {
        return None;
    }
    let ceil_f = sum_f64.ceil();
    if ceil_f < ((i64::MIN / 4) as f64) || ceil_f > ((i64::MAX / 4) as f64) {
        return None;
    }
    let base = verify::round_f64_in_box(
        domain::Endpoint::Finite(i64::MIN / 4),
        domain::Endpoint::Finite(i64::MAX / 4),
        ceil_f,
    );
    let cut = if can_prune_ties && all_int_obj {
        base.checked_sub(1)?
    } else {
        base
    };

    Some(cut)
}

pub(super) fn obj_dot(obj_coeffs: &[f64], primal: &[f64]) -> f64 {
    obj_coeffs
        .iter()
        .zip(primal.iter())
        .map(|(&c, &x)| if x.is_finite() { c * x } else { 0.0 })
        .sum()
}

pub(super) fn update_dive_pseudocost(
    col: usize,
    side: domain::Side,
    branch_val: i64,
    prev_x: f64,
    obj_gain: f64,
    up_pseudocosts: &mut [f64],
    down_pseudocosts: &mut [f64],
) {
    let frac = ((branch_val as f64) - prev_x).abs().max(1e-3);
    let est_deg = obj_gain.max(0.0) / frac;
    match side {
        domain::Side::Lower => {
            if let Some(up) = up_pseudocosts.get_mut(col) {
                *up = (*up) * 0.5 + est_deg * 0.5;
            }
        }
        domain::Side::Upper => {
            if let Some(dn) = down_pseudocosts.get_mut(col) {
                *dn = (*dn) * 0.5 + est_deg * 0.5;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct BranchChoice {
    pub(super) score: f64,
    pub(super) col: usize,
    pub(super) primary_side: domain::Side,
    pub(super) primary_val: i64,
    pub(super) alt_side: domain::Side,
    pub(super) alt_val: i64,
}

fn cmp_branch_choice(a: &BranchChoice, b: &BranchChoice) -> Ordering {
    a.score.total_cmp(&b.score).then_with(|| a.col.cmp(&b.col))
}

pub(super) fn order_top_choices(choices: &mut [BranchChoice], count: usize) {
    let take_n = count.min(choices.len());
    if take_n <= 1 {
        if let Some((min_idx, _)) = choices
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| cmp_branch_choice(a, b))
            && min_idx != 0
        {
            choices.swap(0, min_idx);
        }
        return;
    }
    if take_n < choices.len() {
        choices.select_nth_unstable_by(take_n - 1, cmp_branch_choice);
    }
    if let Some(prefix) = choices.get_mut(..take_n) {
        prefix.sort_by(cmp_branch_choice);
    }
}

pub(super) struct BranchScoreInput<'a> {
    pub(super) km: &'a model::Model,
    pub(super) st: &'a structure::Structure,
    pub(super) arm: milp_model::kernel::dive::DiveArm,
    pub(super) cur_trail: &'a trail::Trail,
    pub(super) primal: &'a [f64],
    pub(super) root_point: Option<&'a [f64]>,
    pub(super) incumbent: Option<&'a [f64]>,
    pub(super) obj_coeffs: &'a [f64],
    pub(super) up_pc: &'a [f64],
    pub(super) down_pc: &'a [f64],
    pub(super) has_seeded_pseudocosts: bool,
}

/// Integer columns still open (`lower < upper`) in `cur_trail`, in column order, for one Scan op
/// per column. A dive only tightens its committed trail, so [`collect_branch_candidates`] compacts
/// this list instead of rescanning every column per step.
pub(super) fn open_integer_columns(
    km: &model::Model,
    cur_trail: &trail::Trail,
    clock: &mut clock::DetClock,
) -> Vec<usize> {
    clock.record_scan(km.num_cols().max(1));
    km.columns()
        .iter()
        .enumerate()
        .filter(|(_, spec)| {
            spec.integrality == problem::column::Integrality::Integer
                && is_open_in(cur_trail, spec.id)
        })
        .map(|(c, _)| c)
        .collect()
}

fn is_open_in(cur_trail: &trail::Trail, col: problem::column::Id) -> bool {
    cur_trail.box_of(col).is_some_and(|cbox| {
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        lo < hi
    })
}

/// Candidate relaxation state passed to [`score_dive_arm`].
#[derive(Clone, Copy, Debug)]
pub struct DiveCandidateState {
    /// Kernel column identifier.
    pub col_id: problem::column::Id,
    /// Kernel column slot index.
    pub col_slot: usize,
    /// Current finite LP primal value.
    pub x: f64,
    /// Active integer domain lower bound.
    pub lo: i64,
    /// Active integer domain upper bound.
    pub hi: i64,
    /// Lower integer branch bound (`<= x`).
    pub fl: i64,
    /// Upper integer branch bound (`>= x`).
    pub ce: i64,
    /// Linear objective coefficient at the active level.
    pub obj_c: f64,
    /// Distance from `x` to the nearest integer inside the active box.
    pub frac: f64,
}

/// Model metadata and guidance hints passed to [`score_dive_arm`].
#[derive(Clone, Copy)]
pub struct DiveArmContext<'a> {
    /// Kernel model supplying column degrees and cardinality slots.
    pub km: &'a model::Model,
    /// Structural metadata supplying locks, cliques, and implications.
    pub st: &'a structure::Structure,
    /// Optional root LP primal vector for [`milp_model::kernel::dive::DiveArm::Linesearch`].
    pub root_point: Option<&'a [f64]>,
    /// Optional incumbent primal vector for `Guided` and `Linesearch`.
    pub incumbent: Option<&'a [f64]>,
    /// Optional `(up, down)` pseudocost estimates. Without them `Pseudocost` assumes unit costs
    /// `(1.0, 1.0)`, while `Guided` without an incumbent falls back to fractionality.
    pub pseudocosts: Option<(f64, f64)>,
    /// Whether `Conflict` breaks exact half-integrality ties upward (`>= 0.5` vs `> 0.5`).
    pub conflict_tie_up: bool,
}

/// Computes `(score, prefer_up)` for one fractional candidate under `arm` (lower score first).
#[must_use]
pub fn score_dive_arm(
    arm: milp_model::kernel::dive::DiveArm,
    ctx: &DiveArmContext<'_>,
    cand: DiveCandidateState,
) -> (f64, bool) {
    let locks = ctx.st.locks.get(cand.col_id);
    let x = cand.x;
    let obj_c = cand.obj_c;
    let fl_f = cand.fl as f64;
    let ce_f = cand.ce as f64;
    let down_frac = (x - fl_f).clamp(1e-6, 1.0);
    let up_frac = (ce_f - x).clamp(1e-6, 1.0);
    let frac = cand.frac;
    let closer_up = x - fl_f > 0.5;
    let pseudocost_pair = || {
        let (up_pc, down_pc) = ctx.pseudocosts.unwrap_or((1.0, 1.0));
        let du = up_pc * up_frac;
        let dd = down_pc * down_frac;
        (du.min(dd), du < dd)
    };

    match arm {
        milp_model::kernel::dive::DiveArm::Fractional => (frac, closer_up),
        milp_model::kernel::dive::DiveArm::Coefficient => {
            let lock_w = f64::from(locks.down.min(locks.up)) + 1.0;
            (
                (obj_c.abs() + 1.0) * lock_w * frac,
                locks.up < locks.down || (locks.up == locks.down && obj_c < 0.0),
            )
        }
        milp_model::kernel::dive::DiveArm::VectorLength => {
            let deg = ctx.km.col_linear_entries(cand.col_id).len().max(1) as f64;
            (deg * (obj_c.abs() + 1.0) * frac, locks.up < locks.down)
        }
        milp_model::kernel::dive::DiveArm::Linesearch => {
            if let Some(r_val) = ctx.root_point.and_then(|rp| rp.get(cand.col_slot).copied()) {
                let diff = x - r_val;
                if diff > 1e-6 {
                    (up_frac / diff, true)
                } else if diff < -1e-6 {
                    (down_frac / (-diff), false)
                } else {
                    // Prefer variables actively moving along the root-to-LP ray first,
                    // falling back seamlessly to fractionality when no coordinate moved.
                    (1e9 + frac, closer_up)
                }
            } else if let Some(inc_x) = ctx
                .incumbent
                .and_then(|inc| inc.get(cand.col_slot).copied())
                && (x - inc_x).abs() > 1e-6
            {
                let ray = (x - inc_x).abs();
                (frac / ray.max(0.05), inc_x >= x)
            } else {
                (frac, closer_up)
            }
        }
        milp_model::kernel::dive::DiveArm::Guided => {
            if let Some(inc_x) = ctx
                .incumbent
                .and_then(|inc| inc.get(cand.col_slot).copied())
            {
                ((x - inc_x).abs(), inc_x >= x)
            } else if ctx.pseudocosts.is_some() {
                pseudocost_pair()
            } else {
                (frac, closer_up)
            }
        }
        milp_model::kernel::dive::DiveArm::BasisRoom => {
            let span = (cand.hi - cand.lo).max(1) as f64;
            let margin = (x - (cand.lo as f64)).min((cand.hi as f64) - x) / span;
            let lock_pen = f64::from(locks.down.min(locks.up)) + 1.0;
            (
                lock_pen * (1.0 - margin) * (1.0 + obj_c.abs() * 0.01),
                locks.up < locks.down || (locks.up == locks.down && obj_c < 0.0),
            )
        }
        milp_model::kernel::dive::DiveArm::Conflict => {
            let conf_deg = ctx.st.cliques.cliques_of(cand.col_id).len()
                + ctx.st.implications.edges_of(cand.col_id).len()
                + ctx.km.col_cardinality_slots(cand.col_id).len();
            let prefer_up = if ctx.conflict_tie_up {
                x - fl_f >= 0.5
            } else {
                closer_up
            };
            (frac / ((conf_deg as f64) + 1.0), prefer_up)
        }
        milp_model::kernel::dive::DiveArm::Pseudocost => pseudocost_pair(),
    }
}

/// Scores the fractional columns of `open`, first dropping those the trail has since fixed, for
/// one Scan op per open column plus one per candidate.
pub(super) fn collect_branch_candidates(
    inp: &BranchScoreInput<'_>,
    open: &mut Vec<usize>,
    clock: &mut clock::DetClock,
) -> Vec<BranchChoice> {
    let mut choices = Vec::new();
    let inspected = open.len();
    let columns = inp.km.columns();

    open.retain(|&c| {
        columns
            .get(c)
            .is_some_and(|spec| is_open_in(inp.cur_trail, spec.id))
    });
    for &c in open.iter() {
        let Some(spec) = columns.get(c) else {
            continue;
        };
        let x = inp.primal.get(c).copied().unwrap_or(0.0);
        if !x.is_finite() {
            continue;
        }
        let Some(cbox) = inp.cur_trail.box_of(spec.id) else {
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        let nearest = verify::round_f64_in_box(cbox.lower, cbox.upper, x);
        let frac = (x - (nearest as f64)).abs();
        if frac <= 1e-6 {
            continue;
        }

        let (fl, ce) = if cbox.lower.finite().is_some() && cbox.upper.finite().is_some() {
            pseudocost::split_bounds_around_lp(x, lo, hi)
        } else {
            let raw_fl = verify::round_f64_in_box(cbox.lower, cbox.upper, x.floor());
            let raw_ce = verify::round_f64_in_box(cbox.lower, cbox.upper, x.ceil());
            if raw_fl < raw_ce {
                (raw_fl, raw_ce)
            } else if cbox.lower.finite().is_none_or(|l| raw_ce > l) {
                (raw_ce.saturating_sub(1), raw_ce)
            } else {
                (raw_fl, raw_fl.saturating_add(1))
            }
        };
        let obj_c = inp.obj_coeffs.get(c).copied().unwrap_or(0.0);
        let pc_pair = if inp.has_seeded_pseudocosts
            || inp.arm == milp_model::kernel::dive::DiveArm::Pseudocost
        {
            Some((
                inp.up_pc.get(c).copied().unwrap_or(1.0),
                inp.down_pc.get(c).copied().unwrap_or(1.0),
            ))
        } else {
            None
        };
        let (score, prefer_up) = score_dive_arm(
            inp.arm,
            &DiveArmContext {
                km: inp.km,
                st: inp.st,
                root_point: inp.root_point,
                incumbent: inp.incumbent,
                pseudocosts: pc_pair,
                conflict_tie_up: true,
            },
            DiveCandidateState {
                col_id: spec.id,
                col_slot: c,
                x,
                lo,
                hi,
                fl,
                ce,
                obj_c,
                frac,
            },
        );

        let (primary_side, primary_val, alt_side, alt_val) = if prefer_up {
            (domain::Side::Lower, ce, domain::Side::Upper, fl)
        } else {
            (domain::Side::Upper, fl, domain::Side::Lower, ce)
        };
        choices.push(BranchChoice {
            score,
            col: c,
            primary_side,
            primary_val,
            alt_side,
            alt_val,
        });
    }
    // One op per open column inspected (box and fractionality test) plus one per fractional
    // candidate scored and pushed.
    clock.record_scan(inspected.saturating_add(choices.len()).max(1));

    choices
}
