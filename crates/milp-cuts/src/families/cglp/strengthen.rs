//! Multiplier rationalization, column reconciliation, and modular split strengthening
//! for localized disjunctive lift-and-project cuts.
//!
//! # References
//!
//! - Egon Balas, Sebastián Ceria, Gérard Cornuéjols (1993). A lift-and-project cutting plane
//!   algorithm for mixed 0-1 programs. Mathematical Programming 58(1-3):295-324.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::{cut, cut_proof};

use crate::env as separate;
use crate::exact;
use crate::families::cglp;
use crate::families::cglp::solve as cglp_solve;

const MIN_EFFICACY_RATIO: f64 = 1e-3;
const MAX_RATIONALIZED_INT: f64 = 1e15;
const SCORE_TIE_TOL: f64 = 1e-12;

#[derive(Clone, Copy, Debug)]
enum ArmChoice {
    First,
    Second,
}

struct ReconcileState {
    beta_0: i128,
    beta_1: i128,
    arm0_cols: Vec<(cut_proof::ColumnPremise, i128)>,
    arm1_cols: Vec<(cut_proof::ColumnPremise, i128)>,
}

#[derive(Clone, Copy)]
struct BoundFix {
    arm: ArmChoice,
    side: domain::Side,
    bound: i64,
    gap: i128,
}

#[derive(Clone, Copy)]
struct ReconcileCandidate {
    score: f64,
    mult: i128,
    coeff: i128,
    fix: Option<BoundFix>,
}

impl ReconcileCandidate {
    fn beats(&self, best: Option<&Self>) -> bool {
        best.is_none_or(|prev| {
            self.score > prev.score + SCORE_TIE_TOL
                || ((self.score - prev.score).abs() <= SCORE_TIE_TOL
                    && self.mult.abs() < prev.mult.abs())
        })
    }
}

#[derive(Clone, Copy)]
struct BoundSideArm {
    bound: i64,
    arm: ArmChoice,
}

enum SideChoice {
    Lower(BoundSideArm),
    Upper(BoundSideArm),
}

struct ArmRowsData {
    u0_int: i128,
    v0_int: i128,
    raw0: BTreeMap<column::Id, i128>,
    raw1: BTreeMap<column::Id, i128>,
    arm0_rows: Vec<(cut_proof::SplitPremise, i128)>,
    arm1_rows: Vec<(cut_proof::SplitPremise, i128)>,
    joined_validity: validity::Validity,
    state: ReconcileState,
}

struct IntegerColCandidate {
    sub_idx: usize,
    col: column::Id,
    raw0: i128,
    raw1: i128,
}

fn to_int_mult(scale: f64, value: f64) -> Option<i128> {
    let rounded = (value * scale).round();
    if !rounded.is_finite() || rounded <= 0.0 || rounded > MAX_RATIONALIZED_INT {
        return None;
    }

    Some(rounded as i128)
}

fn apply_bound_premise(
    state: &mut ReconcileState,
    arm: ArmChoice,
    side: domain::Side,
    col: column::Id,
    bound: i64,
    weight: i128,
) -> Option<()> {
    if weight == 0 {
        return Some(());
    }
    let delta = weight.checked_mul(i128::from(bound))?;
    let premise = cut_proof::ColumnPremise::new(col, side, bound);
    match (arm, side) {
        (ArmChoice::First, domain::Side::Lower) => {
            state.beta_0 = state.beta_0.checked_sub(delta)?;
            state.arm0_cols.push((premise, weight));
        }
        (ArmChoice::First, domain::Side::Upper) => {
            state.beta_0 = state.beta_0.checked_add(delta)?;
            state.arm0_cols.push((premise, weight));
        }
        (ArmChoice::Second, domain::Side::Lower) => {
            state.beta_1 = state.beta_1.checked_sub(delta)?;
            state.arm1_cols.push((premise, weight));
        }
        (ArmChoice::Second, domain::Side::Upper) => {
            state.beta_1 = state.beta_1.checked_add(delta)?;
            state.arm1_cols.push((premise, weight));
        }
    }

    Some(())
}

fn apply_direct_column_slacks(
    col: column::Id,
    sub_idx: usize,
    raw: (i128, i128),
    sides: exact::BoundSides,
    mults: &cglp_solve::RawMultipliers,
    state: &mut ReconcileState,
) -> Option<(i128, i128)> {
    let s0l = mults
        .arm0
        .lo
        .get(sub_idx)
        .copied()
        .and_then(|v| to_int_mult(mults.scale, v))
        .unwrap_or(0);
    let s0h = mults
        .arm0
        .hi
        .get(sub_idx)
        .copied()
        .and_then(|v| to_int_mult(mults.scale, v))
        .unwrap_or(0);
    let s1l = mults
        .arm1
        .lo
        .get(sub_idx)
        .copied()
        .and_then(|v| to_int_mult(mults.scale, v))
        .unwrap_or(0);
    let s1h = mults
        .arm1
        .hi
        .get(sub_idx)
        .copied()
        .and_then(|v| to_int_mult(mults.scale, v))
        .unwrap_or(0);

    let a0 = raw.0.checked_sub(s0l)?.checked_add(s0h)?;
    let a1 = raw.1.checked_sub(s1l)?.checked_add(s1h)?;
    if s0l > 0 {
        let lo = sides.exact_lower()?;
        apply_bound_premise(state, ArmChoice::First, domain::Side::Lower, col, lo, s0l)?;
    }
    if s0h > 0 {
        let hi = sides.exact_upper()?;
        apply_bound_premise(state, ArmChoice::First, domain::Side::Upper, col, hi, s0h)?;
    }
    if s1l > 0 {
        let lo = sides.exact_lower()?;
        apply_bound_premise(state, ArmChoice::Second, domain::Side::Lower, col, lo, s1l)?;
    }
    if s1h > 0 {
        let hi = sides.exact_upper()?;
        apply_bound_premise(state, ArmChoice::Second, domain::Side::Upper, col, hi, s1h)?;
    }

    Some((a0, a1))
}

fn collect_arm_rows(
    env: &separate::SeparationEnv<'_>,
    disj: cglp::Disjunction,
    sub: &cglp::Submatrix,
    mults: &cglp_solve::RawMultipliers,
) -> Option<ArmRowsData> {
    let u0_int = to_int_mult(mults.scale, mults.arm0.bound)?;
    let v0_int = to_int_mult(mults.scale, mults.arm1.bound)?;
    let mut raw0: BTreeMap<column::Id, i128> = BTreeMap::new();
    let mut raw1: BTreeMap<column::Id, i128> = BTreeMap::new();
    let mut beta_0 = u0_int.checked_mul(i128::from(disj.floor))?;
    let mut beta_1 = v0_int.checked_mul(i128::from(disj.ceil))?.checked_neg()?;
    let mut arm0_rows = Vec::new();
    let mut arm1_rows = Vec::new();
    let mut joined_validity = env.scope.validity;

    for (i, row) in sub.rows.iter().enumerate() {
        let mut row_used = false;
        if let Some(&uf) = mults.arm0.rows.get(i)
            && let Some(ui) = to_int_mult(mults.scale, uf)
        {
            row_used = true;
            for &(col, coeff) in &row.terms {
                let entry = raw0.entry(col).or_insert(0);
                *entry = entry.checked_add(ui.checked_mul(i128::from(coeff))?)?;
            }
            beta_0 = beta_0.checked_add(ui.checked_mul(i128::from(row.rhs))?)?;
            arm0_rows.push((cut_proof::SplitPremise::Row(row.premise), ui));
        }
        if let Some(&vf) = mults.arm1.rows.get(i)
            && let Some(vi) = to_int_mult(mults.scale, vf)
        {
            row_used = true;
            for &(col, coeff) in &row.terms {
                let entry = raw1.entry(col).or_insert(0);
                *entry = entry.checked_add(vi.checked_mul(i128::from(coeff))?)?;
            }
            beta_1 = beta_1.checked_add(vi.checked_mul(i128::from(row.rhs))?)?;
            arm1_rows.push((cut_proof::SplitPremise::Row(row.premise), vi));
        }
        if row_used {
            joined_validity =
                separate::join_validity(joined_validity, row.validity, env.scope.lineage)?;
        }
    }

    *raw0.entry(disj.col).or_insert(0) = raw0
        .get(&disj.col)
        .copied()
        .unwrap_or(0)
        .checked_add(u0_int)?;
    *raw1.entry(disj.col).or_insert(0) = raw1
        .get(&disj.col)
        .copied()
        .unwrap_or(0)
        .checked_sub(v0_int)?;

    Some(ArmRowsData {
        u0_int,
        v0_int,
        raw0,
        raw1,
        arm0_rows,
        arm1_rows,
        joined_validity,
        state: ReconcileState {
            beta_0,
            beta_1,
            arm0_cols: Vec::new(),
            arm1_cols: Vec::new(),
        },
    })
}

fn select_integer_strengthening(
    cand: &IntegerColCandidate,
    sides: exact::BoundSides,
    x_val: f64,
    u0_int: i128,
    v0_int: i128,
    state: &ReconcileState,
) -> Option<ReconcileCandidate> {
    let sum_uv = u0_int.checked_add(v0_int)?;
    let mut cands_m = vec![0_i128];
    if let Some(diff) = cand.raw1.checked_sub(cand.raw0) {
        let m_floor = diff.div_euclid(sum_uv);
        if m_floor != 0 {
            cands_m.push(m_floor);
        }
        if let Some(m_ceil) = m_floor.checked_add(1)
            && m_ceil != 0
        {
            cands_m.push(m_ceil);
        }
    }

    let mut best: Option<ReconcileCandidate> = None;
    for m in cands_m {
        let (Some(a0), Some(a1)) = (
            m.checked_mul(u0_int).and_then(|d| cand.raw0.checked_add(d)),
            m.checked_mul(v0_int).and_then(|d| cand.raw1.checked_sub(d)),
        ) else {
            continue;
        };
        if a0 == a1 {
            let entry = ReconcileCandidate {
                score: (a0 as f64) * x_val - (state.beta_0.max(state.beta_1) as f64),
                mult: m,
                coeff: a0,
                fix: None,
            };
            if entry.beats(best.as_ref()) {
                best = Some(entry);
            }
            continue;
        }
        let Some(gap) = a1.checked_sub(a0).and_then(i128::checked_abs) else {
            continue;
        };
        if let Some(lo) = sides.exact_lower()
            && let Some(delta_rhs) = gap.checked_mul(i128::from(lo))
        {
            let arm = if a0 > a1 {
                ArmChoice::First
            } else {
                ArmChoice::Second
            };
            let nb = match arm {
                ArmChoice::First => (state.beta_0.checked_sub(delta_rhs), Some(state.beta_1)),
                ArmChoice::Second => (Some(state.beta_0), state.beta_1.checked_sub(delta_rhs)),
            };
            if let (Some(nb0), Some(nb1)) = nb {
                let coeff = a0.min(a1);
                let entry = ReconcileCandidate {
                    score: (coeff as f64) * x_val - (nb0.max(nb1) as f64),
                    mult: m,
                    coeff,
                    fix: Some(BoundFix {
                        arm,
                        side: domain::Side::Lower,
                        bound: lo,
                        gap,
                    }),
                };
                if entry.beats(best.as_ref()) {
                    best = Some(entry);
                }
            }
        }
        if let Some(hi) = sides.exact_upper()
            && let Some(delta_rhs) = gap.checked_mul(i128::from(hi))
        {
            let arm = if a0 < a1 {
                ArmChoice::First
            } else {
                ArmChoice::Second
            };
            let nb = match arm {
                ArmChoice::First => (state.beta_0.checked_add(delta_rhs), Some(state.beta_1)),
                ArmChoice::Second => (Some(state.beta_0), state.beta_1.checked_add(delta_rhs)),
            };
            if let (Some(nb0), Some(nb1)) = nb {
                let coeff = a0.max(a1);
                let entry = ReconcileCandidate {
                    score: (coeff as f64) * x_val - (nb0.max(nb1) as f64),
                    mult: m,
                    coeff,
                    fix: Some(BoundFix {
                        arm,
                        side: domain::Side::Upper,
                        bound: hi,
                        gap,
                    }),
                };
                if entry.beats(best.as_ref()) {
                    best = Some(entry);
                }
            }
        }
    }

    best
}

pub(super) fn rationalize_and_strengthen(
    env: &separate::SeparationEnv<'_>,
    disj: cglp::Disjunction,
    sub: &cglp::Submatrix,
    mults: &cglp_solve::RawMultipliers,
) -> Option<cut::Cut> {
    let mut arms = collect_arm_rows(env, disj, sub, mults)?;
    let mut alpha: Vec<(column::Id, i128)> = Vec::with_capacity(sub.cols.len());
    let mut disj_terms: Vec<(column::Id, i128)> = vec![(disj.col, 1)];
    let mut int_indices: Vec<IntegerColCandidate> = Vec::new();

    for (j, &col) in sub.cols.iter().enumerate() {
        let r0 = arms.raw0.get(&col).copied().unwrap_or(0);
        let r1 = arms.raw1.get(&col).copied().unwrap_or(0);
        let is_int = env
            .model
            .problem
            .columns()
            .get(col)
            .is_some_and(|c| c.integrality() == column::Integrality::Integer);
        if col != disj.col && is_int {
            int_indices.push(IntegerColCandidate {
                sub_idx: j,
                col,
                raw0: r0,
                raw1: r1,
            });
            continue;
        }
        let sides = *env.relaxation.col_sides.get(col.slot())?;
        let (a0, a1) = apply_direct_column_slacks(col, j, (r0, r1), sides, mults, &mut arms.state)?;
        let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
        let reconciled = reconcile_column(col, a0, a1, sides, val, &mut arms.state)?;
        if reconciled != 0 {
            alpha.push((col, reconciled));
        }
    }

    for cand in int_indices {
        let sides = *env.relaxation.col_sides.get(cand.col.slot())?;
        let x_val = env
            .relaxation
            .point
            .get(cand.col.slot())
            .copied()
            .unwrap_or(0.0);
        let best = select_integer_strengthening(
            &cand,
            sides,
            x_val,
            arms.u0_int,
            arms.v0_int,
            &arms.state,
        );
        let Some(chosen) = best else {
            let (a0, a1) = apply_direct_column_slacks(
                cand.col,
                cand.sub_idx,
                (cand.raw0, cand.raw1),
                sides,
                mults,
                &mut arms.state,
            )?;
            if a0 != a1 {
                return None;
            }
            if a0 != 0 {
                alpha.push((cand.col, a0));
            }
            continue;
        };

        if chosen.mult != 0 {
            disj_terms.push((cand.col, chosen.mult));
        }
        if let Some(fix) = chosen.fix {
            apply_bound_premise(
                &mut arms.state,
                fix.arm,
                fix.side,
                cand.col,
                fix.bound,
                fix.gap,
            )?;
        }
        if chosen.coeff != 0 {
            alpha.push((cand.col, chosen.coeff));
        }
    }

    if alpha.is_empty() {
        return None;
    }

    let final_beta = arms.state.beta_0.max(arms.state.beta_1);
    let mut w0 = vec![(cut_proof::SplitPremise::Assumed, arms.u0_int)];
    w0.extend(arms.arm0_rows);
    for (p, w) in arms.state.arm0_cols {
        w0.push((cut_proof::SplitPremise::Column(p), w));
    }
    let mut w1 = vec![(cut_proof::SplitPremise::Assumed, arms.v0_int)];
    w1.extend(arms.arm1_rows);
    for (p, w) in arms.state.arm1_cols {
        w1.push((cut_proof::SplitPremise::Column(p), w));
    }

    let deriv = exact::Derivation::raw_exact(alpha, final_beta)?;
    let split_proof = cut_proof::SplitProof::new(
        disj_terms,
        i128::from(disj.floor),
        [
            cut_proof::SplitArm::new(1, w0),
            cut_proof::SplitArm::new(1, w1),
        ],
    );
    let proof = cut_proof::CutProof::split(arms.joined_validity, split_proof);
    let cut =
        separate::finalize_cut_with_fallback(&deriv, cut::SeparatorSlot::Cglp, env, &[], proof)?;

    let cfg = env.control.settings.cglp;
    if cut.support() > cfg.max_support.as_usize() {
        return None;
    }
    let max_dyn = u128::from(cfg.max_dynamism);
    if cut.dynamism().is_none_or(|d| d > max_dyn) {
        return None;
    }
    let min_eff = cfg.min_efficacy.approximate().max(MIN_EFFICACY_RATIO);
    let eff = cut.efficacy(env.relaxation.point);

    (eff.is_finite() && eff >= min_eff).then_some(cut)
}

fn reconcile_column(
    col: column::Id,
    a0: i128,
    a1: i128,
    sides: exact::BoundSides,
    x_val: f64,
    state: &mut ReconcileState,
) -> Option<i128> {
    if a0 == a1 {
        return Some(a0);
    }
    let gap = a1.checked_sub(a0)?.checked_abs()?;
    let can_lo = sides.exact_lower().map(|bound| BoundSideArm {
        bound,
        arm: if a0 > a1 {
            ArmChoice::First
        } else {
            ArmChoice::Second
        },
    });
    let can_hi = sides.exact_upper().map(|bound| BoundSideArm {
        bound,
        arm: if a0 < a1 {
            ArmChoice::First
        } else {
            ArmChoice::Second
        },
    });

    let chosen = match (can_lo, can_hi) {
        (Some(lo), Some(hi)) => {
            let lo_score = (a0.min(a1) as f64) * x_val
                - (match lo.arm {
                    ArmChoice::First => state.beta_0 - gap.saturating_mul(i128::from(lo.bound)),
                    ArmChoice::Second => state.beta_1 - gap.saturating_mul(i128::from(lo.bound)),
                } as f64);
            let hi_score = (a0.max(a1) as f64) * x_val
                - (match hi.arm {
                    ArmChoice::First => state.beta_0 + gap.saturating_mul(i128::from(hi.bound)),
                    ArmChoice::Second => state.beta_1 + gap.saturating_mul(i128::from(hi.bound)),
                } as f64);
            if lo_score.total_cmp(&hi_score) != Ordering::Less {
                SideChoice::Lower(lo)
            } else {
                SideChoice::Upper(hi)
            }
        }
        (Some(lo), None) => SideChoice::Lower(lo),
        (None, Some(hi)) => SideChoice::Upper(hi),
        (None, None) => return None,
    };

    match chosen {
        SideChoice::Lower(side_arm) => {
            apply_bound_premise(
                state,
                side_arm.arm,
                domain::Side::Lower,
                col,
                side_arm.bound,
                gap,
            )?;
            Some(a0.min(a1))
        }
        SideChoice::Upper(side_arm) => {
            apply_bound_premise(
                state,
                side_arm.arm,
                domain::Side::Upper,
                col,
                side_arm.bound,
                gap,
            )?;
            Some(a0.max(a1))
        }
    }
}
