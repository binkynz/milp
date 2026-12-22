//! LP trail replay, objective cutoff derivation, pseudocost updates, and branch scoring.

use std::cmp::Ordering;

use milp_core::{clock, domain, invariant, problem};
use milp_model::kernel::{model, propagation, pseudocost, structure, trail};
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

pub(super) fn propagate_dive_step(
    prop: &mut propagation::Propagation,
    cur_trail: &mut trail::Trail,
    st: &structure::Structure,
    level_id: problem::objective::LevelId,
    s_clk_rem: u64,
    s_clk: &mut clock::DetClock,
) -> Result<bool, invariant::Error> {
    let step_prop_cap = (s_clk_rem / 16).max(1);
    let mut pframe = s_clk.push_frame_sub_ticks(step_prop_cap);
    let prop_out = prop.propagate(cur_trail, st, level_id, None, pframe.clock_mut());
    let _ = pframe.finish();
    if s_clk.is_frame_expired() {
        return Ok(false);
    }

    match prop_out {
        propagation::PropagateOutcome::Consistent { .. } => Ok(true),
        propagation::PropagateOutcome::BudgetExpired { .. } => {
            prop.sync_from_trail(cur_trail);
            Ok(true)
        }
        propagation::PropagateOutcome::Conflict { .. } => Ok(false),
        propagation::PropagateOutcome::Invariant(err) => Err(err),
    }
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
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().max(1)).unwrap_or(u64::MAX),
    );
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
        let locks = inp.st.locks.get(spec.id);
        let obj_c = inp.obj_coeffs.get(c).copied().unwrap_or(0.0);
        let deg = inp.km.col_linear_entries(spec.id).len().max(1) as f64;
        let down_frac = (x - (fl as f64)).clamp(1e-6, 1.0);
        let up_frac = ((ce as f64) - x).clamp(1e-6, 1.0);
        let closer_up = x - (fl as f64) > 0.5;

        let (score, prefer_up) = match inp.arm {
            milp_model::kernel::dive::DiveArm::Fractional => (frac, closer_up),
            milp_model::kernel::dive::DiveArm::Coefficient => {
                let lock_w = f64::from(locks.down.min(locks.up)) + 1.0;
                let s = (obj_c.abs() + 1.0) * lock_w * frac;
                (
                    s,
                    locks.up < locks.down || (locks.up == locks.down && obj_c < 0.0),
                )
            }
            milp_model::kernel::dive::DiveArm::VectorLength => {
                let s = deg * (obj_c.abs() + 1.0) * frac;
                (s, locks.up < locks.down)
            }
            milp_model::kernel::dive::DiveArm::Linesearch => {
                if let Some(r_val) = inp.root_point.and_then(|rp| rp.get(c).copied()) {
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
                } else if let Some(inc_x) = inp.incumbent.and_then(|inc| inc.get(c).copied())
                    && (x - inc_x).abs() > 1e-6
                {
                    let ray = (x - inc_x).abs();
                    (frac / ray.max(0.05), inc_x >= x)
                } else {
                    (frac, closer_up)
                }
            }
            milp_model::kernel::dive::DiveArm::Guided => {
                if let Some(inc_x) = inp.incumbent.and_then(|inc| inc.get(c).copied()) {
                    ((x - inc_x).abs(), inc_x >= x)
                } else if inp.has_seeded_pseudocosts {
                    let du = inp.up_pc.get(c).copied().unwrap_or(1.0) * up_frac;
                    let dd = inp.down_pc.get(c).copied().unwrap_or(1.0) * down_frac;
                    (du.min(dd), du < dd)
                } else {
                    (frac, closer_up)
                }
            }
            milp_model::kernel::dive::DiveArm::BasisRoom => {
                let span = (hi - lo).max(1) as f64;
                let margin = (x - (lo as f64)).min((hi as f64) - x) / span;
                let lock_pen = f64::from(locks.down.min(locks.up)) + 1.0;
                let s = lock_pen * (1.0 - margin) * (1.0 + obj_c.abs() * 0.01);
                (
                    s,
                    locks.up < locks.down || (locks.up == locks.down && obj_c < 0.0),
                )
            }
            milp_model::kernel::dive::DiveArm::Conflict => {
                let conf_deg = inp.st.cliques.cliques_of(spec.id).len()
                    + inp.st.implications.edges_of(spec.id).len()
                    + inp.km.col_cardinality_slots(spec.id).len();
                let s = frac / ((conf_deg as f64) + 1.0);
                (s, x - (fl as f64) >= 0.5)
            }
            milp_model::kernel::dive::DiveArm::Pseudocost => {
                let du = inp.up_pc.get(c).copied().unwrap_or(1.0) * up_frac;
                let dd = inp.down_pc.get(c).copied().unwrap_or(1.0) * down_frac;
                (du.min(dd), du < dd)
            }
        };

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
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(inspected.saturating_add(choices.len()).max(1)).unwrap_or(u64::MAX),
    );

    choices
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::{clock, domain, problem};
    use milp_model::kernel::{model, propagation, structure, trail};

    #[test]
    fn propagate_dive_step_returns_err_on_trail_invariant() {
        let mut mb = problem::builder::Builder::new();
        let x = mb.add_binary().unwrap();
        let y = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            problem::objective::Sense::Minimize,
            vec![(x, 1), (y, 1)],
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .unwrap();
        let km = Arc::new(model::Model::from_problem(&mb.build().unwrap()).unwrap());

        let mut short_mb = problem::builder::Builder::new();
        let sx = short_mb.add_binary().unwrap();
        short_mb
            .add_level(
                problem::objective::Sense::Minimize,
                vec![(sx, 1)],
                0_i64,
                problem::objective::HoldRule::exact(),
            )
            .unwrap();
        let short_km = model::Model::from_problem(&short_mb.build().unwrap()).unwrap();
        let mut short_trail = trail::Trail::from_model(&short_km);
        let _ = short_trail
            .push_decision(trail::Literal::upper(sx, 0))
            .unwrap();

        let mut prop = propagation::Propagation::new(km);
        let st = structure::Structure::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let res = super::propagate_dive_step(
            &mut prop,
            &mut short_trail,
            &st,
            problem::objective::LevelId::new(0),
            100_000,
            &mut clk,
        );
        assert!(res.is_err(), "expected Err(invariant::Error), got {res:?}");
    }
}
