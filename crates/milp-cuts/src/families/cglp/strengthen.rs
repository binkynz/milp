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

/// Bound use that moves the coefficient of one arm onto that of the other.
#[derive(Clone, Copy)]
struct BoundFix {
    arm: ArmChoice,
    side: domain::Side,
    bound: i64,
    /// Multiplier of the bound.
    gap: i128,
    /// Change to the right-hand side of `arm`.
    shift: i128,
    /// Coefficient shared by both arms afterwards.
    coeff: i128,
}

impl BoundFix {
    fn closing((a0, a1): (i128, i128), side: domain::Side, bound: i64) -> Option<Self> {
        let gap = a1.checked_sub(a0)?.checked_abs()?;
        let (first_moves, coeff) = match side {
            domain::Side::Lower => (a0 > a1, a0.min(a1)),
            domain::Side::Upper => (a0 < a1, a0.max(a1)),
        };

        Some(Self {
            arm: if first_moves {
                ArmChoice::First
            } else {
                ArmChoice::Second
            },
            side,
            bound,
            gap,
            shift: bound_shift(side, bound, gap)?,
            coeff,
        })
    }
}

/// Change of a right-hand side when `weight` times the bound on `side` is added to the row.
fn bound_shift(side: domain::Side, bound: i64, weight: i128) -> Option<i128> {
    let shift = weight.checked_mul(i128::from(bound))?;
    match side {
        domain::Side::Lower => shift.checked_neg(),
        domain::Side::Upper => Some(shift),
    }
}

/// One arm of the disjunction as an integer combination of its bound, rows, and column bounds.
struct ArmSum {
    /// Multiplier of the arm's side of the disjunction.
    split: i128,
    coeffs: BTreeMap<column::Id, i128>,
    rhs: i128,
    premises: Vec<(cut_proof::SplitPremise, i128)>,
}

impl ArmSum {
    /// Starts from `split` times the arm's side `sign * col <= rhs`.
    fn new(split: i128, col: column::Id, sign: i128, rhs: i128) -> Option<Self> {
        Some(Self {
            split,
            coeffs: BTreeMap::from([(col, split.checked_mul(sign)?)]),
            rhs: split.checked_mul(rhs)?,
            premises: vec![(cut_proof::SplitPremise::Assumed, split)],
        })
    }

    fn coeff(&self, col: column::Id) -> i128 {
        self.coeffs.get(&col).copied().unwrap_or(0)
    }

    fn add_row(&mut self, row: &cglp::LocalRow, weight: i128) -> Option<()> {
        for &(col, coeff) in &row.terms {
            let entry = self.coeffs.entry(col).or_insert(0);
            *entry = entry.checked_add(weight.checked_mul(i128::from(coeff))?)?;
        }
        self.rhs = self
            .rhs
            .checked_add(weight.checked_mul(i128::from(row.rhs))?)?;
        self.premises
            .push((cut_proof::SplitPremise::Row(row.premise), weight));
        Some(())
    }

    fn add_bound(
        &mut self,
        col: column::Id,
        side: domain::Side,
        bound: i64,
        weight: i128,
    ) -> Option<()> {
        self.rhs = self.rhs.checked_add(bound_shift(side, bound, weight)?)?;
        let premise = cut_proof::ColumnPremise::new(col, side, bound);
        self.premises
            .push((cut_proof::SplitPremise::Column(premise), weight));
        Some(())
    }

    /// Adds the bound multipliers of the solution for `column`, returning its new coefficient.
    fn add_slacks(
        &mut self,
        column: SubColumn,
        mults: &cglp_solve::ArmMultipliers,
        scale: f64,
    ) -> Option<i128> {
        let mut coeff = self.coeff(column.id);
        for (side, bound, weights) in [
            (domain::Side::Lower, column.sides.exact_lower(), &mults.lo),
            (domain::Side::Upper, column.sides.exact_upper(), &mults.hi),
        ] {
            let weight = weights.get(column.sub_idx).copied();
            let Some(weight) = weight.and_then(|value| to_int_mult(scale, value)) else {
                continue;
            };
            self.add_bound(column.id, side, bound?, weight)?;
            coeff = match side {
                domain::Side::Lower => coeff.checked_sub(weight)?,
                domain::Side::Upper => coeff.checked_add(weight)?,
            };
        }

        Some(coeff)
    }
}

/// Column of the submatrix with its state at the relaxation point.
#[derive(Clone, Copy)]
struct SubColumn {
    sub_idx: usize,
    id: column::Id,
    sides: exact::BoundSides,
    value: f64,
}

struct ArmPair {
    first: ArmSum,
    second: ArmSum,
}

impl ArmPair {
    /// Rationalizes the row multipliers, returning both arms with their joined validity.
    fn combine(
        env: &separate::SeparationEnv<'_>,
        disj: cglp::Disjunction,
        sub: &cglp::Submatrix,
        mults: &cglp_solve::RawMultipliers,
    ) -> Option<(Self, validity::Validity)> {
        let u0 = to_int_mult(mults.scale, mults.arm0.bound)?;
        let v0 = to_int_mult(mults.scale, mults.arm1.bound)?;
        let neg_ceil = i128::from(disj.ceil).checked_neg()?;
        let mut arms = Self {
            first: ArmSum::new(u0, disj.col, 1, i128::from(disj.floor))?,
            second: ArmSum::new(v0, disj.col, -1, neg_ceil)?,
        };
        let mut validity = env.scope.validity;
        for (idx, row) in sub.rows.iter().enumerate() {
            let mut is_used = false;
            for (arm, weights) in [
                (&mut arms.first, &mults.arm0.rows),
                (&mut arms.second, &mults.arm1.rows),
            ] {
                let weight = weights.get(idx).copied();
                if let Some(weight) = weight.and_then(|value| to_int_mult(mults.scale, value)) {
                    arm.add_row(row, weight)?;
                    is_used = true;
                }
            }
            if is_used {
                validity = separate::join_validity(validity, row.validity, env.scope.lineage)?;
            }
        }

        Some((arms, validity))
    }

    const fn arm_mut(&mut self, choice: ArmChoice) -> &mut ArmSum {
        match choice {
            ArmChoice::First => &mut self.first,
            ArmChoice::Second => &mut self.second,
        }
    }

    fn apply(&mut self, col: column::Id, fix: &BoundFix) -> Option<()> {
        self.arm_mut(fix.arm)
            .add_bound(col, fix.side, fix.bound, fix.gap)
    }

    /// Adds the bound multipliers of the solution for `column` to both arms.
    fn add_slacks(
        &mut self,
        column: SubColumn,
        mults: &cglp_solve::RawMultipliers,
    ) -> Option<(i128, i128)> {
        let a0 = self.first.add_slacks(column, &mults.arm0, mults.scale)?;
        let a1 = self.second.add_slacks(column, &mults.arm1, mults.scale)?;

        Some((a0, a1))
    }

    /// Right-hand sides of both arms after `fix`.
    fn rhs_after(&self, fix: Option<&BoundFix>) -> Option<(i128, i128)> {
        let (r0, r1) = (self.first.rhs, self.second.rhs);
        match fix {
            None => Some((r0, r1)),
            Some(fix) => match fix.arm {
                ArmChoice::First => Some((r0.checked_add(fix.shift)?, r1)),
                ArmChoice::Second => Some((r0, r1.checked_add(fix.shift)?)),
            },
        }
    }

    /// Makes the arms agree on `column` through whichever bound loses less at the relaxation
    /// point, preferring the lower one.
    fn reconcile(&mut self, column: SubColumn, coeffs: (i128, i128)) -> Option<i128> {
        if coeffs.0 == coeffs.1 {
            return Some(coeffs.0);
        }
        let closing = |side, bound: Option<i64>| BoundFix::closing(coeffs, side, bound?);
        let score = |fix: &BoundFix| {
            let rhs = match fix.arm {
                ArmChoice::First => self.first.rhs,
                ArmChoice::Second => self.second.rhs,
            };
            (fix.coeff as f64) * column.value - (rhs.saturating_add(fix.shift) as f64)
        };
        let fix = match (
            closing(domain::Side::Lower, column.sides.exact_lower()),
            closing(domain::Side::Upper, column.sides.exact_upper()),
        ) {
            (Some(lower), Some(upper)) => {
                if score(&lower).total_cmp(&score(&upper)) == Ordering::Less {
                    upper
                } else {
                    lower
                }
            }
            (lower, upper) => lower.or(upper)?,
        };
        self.apply(column.id, &fix)?;

        Some(fix.coeff)
    }
}

/// Integer multiple of the split added to a column, with the bound use that closes the rest.
#[derive(Clone, Copy)]
struct Strengthening {
    score: f64,
    mult: i128,
    coeff: i128,
    fix: Option<BoundFix>,
}

impl Strengthening {
    fn beats(&self, best: Option<&Self>) -> bool {
        best.is_none_or(|prev| {
            self.score > prev.score + SCORE_TIE_TOL
                || ((self.score - prev.score).abs() <= SCORE_TIE_TOL
                    && self.mult.abs() < prev.mult.abs())
        })
    }
}

fn to_int_mult(scale: f64, value: f64) -> Option<i128> {
    let rounded = (value * scale).round();
    if !rounded.is_finite() || rounded <= 0.0 || rounded > MAX_RATIONALIZED_INT {
        return None;
    }

    Some(rounded as i128)
}

/// Best strengthening of the integer `column` among no multiple and the two that nearly balance
/// the arms.
fn select_strengthening(arms: &ArmPair, column: SubColumn) -> Option<Strengthening> {
    let (u0, v0) = (arms.first.split, arms.second.split);
    let (raw0, raw1) = (arms.first.coeff(column.id), arms.second.coeff(column.id));
    let sum_uv = u0.checked_add(v0)?;
    let mut mults = vec![0_i128];
    if let Some(diff) = raw1.checked_sub(raw0) {
        let floor = diff.div_euclid(sum_uv);
        mults.extend(
            [Some(floor), floor.checked_add(1)]
                .into_iter()
                .flatten()
                .filter(|&mult| mult != 0),
        );
    }

    let mut best: Option<Strengthening> = None;
    let mut consider = |mult: i128, coeff: i128, fix: Option<BoundFix>| {
        let Some((r0, r1)) = arms.rhs_after(fix.as_ref()) else {
            return;
        };
        let entry = Strengthening {
            score: (coeff as f64) * column.value - (r0.max(r1) as f64),
            mult,
            coeff,
            fix,
        };
        if entry.beats(best.as_ref()) {
            best = Some(entry);
        }
    };
    for mult in mults {
        let (Some(a0), Some(a1)) = (
            mult.checked_mul(u0).and_then(|d| raw0.checked_add(d)),
            mult.checked_mul(v0).and_then(|d| raw1.checked_sub(d)),
        ) else {
            continue;
        };
        if a0 == a1 {
            consider(mult, a0, None);
            continue;
        }
        for (side, bound) in [
            (domain::Side::Lower, column.sides.exact_lower()),
            (domain::Side::Upper, column.sides.exact_upper()),
        ] {
            if let Some(bound) = bound
                && let Some(fix) = BoundFix::closing((a0, a1), side, bound)
            {
                consider(mult, fix.coeff, Some(fix));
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
    let (mut arms, validity) = ArmPair::combine(env, disj, sub, mults)?;
    let mut alpha: Vec<(column::Id, i128)> = Vec::with_capacity(sub.cols.len());
    let mut disj_terms: Vec<(column::Id, i128)> = vec![(disj.col, 1)];
    let mut integers: Vec<SubColumn> = Vec::new();

    for (sub_idx, &id) in sub.cols.iter().enumerate() {
        let column = SubColumn {
            sub_idx,
            id,
            sides: *env.relaxation.col_sides.get(id.slot())?,
            value: env.relaxation.value(id),
        };
        if id != disj.col && separate::is_integer_column(env.model.problem, id) {
            integers.push(column);
            continue;
        }
        let coeffs = arms.add_slacks(column, mults)?;
        alpha.push((id, arms.reconcile(column, coeffs)?));
    }

    for column in integers {
        let coeff = if let Some(chosen) = select_strengthening(&arms, column) {
            if chosen.mult != 0 {
                disj_terms.push((column.id, chosen.mult));
            }
            if let Some(fix) = chosen.fix {
                arms.apply(column.id, &fix)?;
            }
            chosen.coeff
        } else {
            let (a0, a1) = arms.add_slacks(column, mults)?;
            if a0 != a1 {
                return None;
            }
            a0
        };
        alpha.push((column.id, coeff));
    }
    alpha.retain(|&(_, coeff)| coeff != 0);
    if alpha.is_empty() {
        return None;
    }

    let deriv = exact::Derivation::raw_exact(alpha, arms.first.rhs.max(arms.second.rhs))?;
    let split_proof = cut_proof::SplitProof::new(
        disj_terms,
        i128::from(disj.floor),
        [
            cut_proof::SplitArm::new(1, arms.first.premises),
            cut_proof::SplitArm::new(1, arms.second.premises),
        ],
    );
    let proof = cut_proof::CutProof::split(env.scope.guard(validity), split_proof);

    separate::finalize_cut_with_fallback(
        &deriv,
        cut::SeparatorSlot::Cglp,
        env,
        separate::BaseSlices::default(),
        proof,
    )
    .filter(|found| is_worth_keeping(env, found))
}

fn is_worth_keeping(env: &separate::SeparationEnv<'_>, found: &cut::Cut) -> bool {
    let cfg = env.control.settings.cglp;
    let max_dynamism = u128::from(cfg.max_dynamism);
    let min_efficacy = cfg.min_efficacy.approximate().max(MIN_EFFICACY_RATIO);
    let efficacy = found.efficacy(env.relaxation.point);

    found.support() <= cfg.max_support.as_usize()
        && found.dynamism().is_some_and(|d| d <= max_dynamism)
        && efficacy.is_finite()
        && efficacy >= min_efficacy
}
