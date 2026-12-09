//! Complemented mixed-integer rounding (c-MIR) and LP-guided multi-row aggregation.
//!
//! # References
//!
//! - Hugues Marchand, Laurence A. Wolsey (2001). Aggregation and mixed integer rounding to solve
//!   MIPs. Operations Research 49(3):363-371.
//! - George L. Nemhauser, Laurence A. Wolsey (1988). Integer and Combinatorial Optimization.
//!   Wiley, New York.
//! - Kati Wolter (2006). Implementation of Cutting Plane Separators for Mixed Integer Programs.
//!   Diplomarbeit, Technische Universität Berlin.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use milp_core::domain;
use milp_core::model::column as model_col;
use milp_core::space::validity;
use milp_lp::structure::{self, tables};

use crate::{cut, exact, separate};

const MAX_STEERING_DIVISORS: usize = 64;
const MEDIUM_STEERING_DIVISORS: usize = 32;
const LARGE_STEERING_DIVISORS: usize = 16;
const MEDIUM_INT_LEN: usize = 64;
const LARGE_INT_LEN: usize = 256;
const MAX_ROW_DIVISOR_PROBES: usize = 256;
const MAX_COMPLEMENTS: usize = 64;
const MAX_RESCUE_CANDIDATES: usize = 24;
const MAX_AGGR_STEPS: usize = 2;
const MAX_AGGR_TARGETS: usize = 4;
const MAX_AGGR_PARTNERS: usize = 4;
const MAX_AGGR_SEEDS: usize = 128;
const MAX_AGGR_DERIV_LEN: usize = 512;
const AGGR_SCORE_DIVISORS: usize = 8;
const MAX_TRIPLET_SEEDS: usize = 32;
const MAX_TRIPLET_TARGETS: usize = 4;
const MAX_TRIPLET_PARTNERS: usize = 3;
const MAX_TRIPLET_RESULTS: usize = 16;
const MAX_TRIPLET_WEIGHT: i128 = 1_000_000_000;
const MIN_TRIPLET_MULT: f64 = 1e-6;
const MAX_TRIPLET_MULT: f64 = 1e6;
const FRAC_BIN_TOL: f64 = 1e-5;
const TIGHT_SLACK: f64 = 1e-4;
const BOUND_DIST_EPS: f64 = 0.05;
const RESCUE_AWAY_FRAC: f64 = 0.01;
const MIN_F0_FRAC: f64 = 1e-7;
const COMPLEMENT_IMPROVE_TOL: f64 = 1e-10;
const MIN_EFFICACY: f64 = 1e-4;
const MIN_STEERING_EFFICACY: f64 = 5e-5;
const MAX_DYNAMISM: u128 = 1_000_000;
const DIVISOR_SCALES: [i128; 3] = [1, 2, 4];
const AGGR_SCORE_SCALES: [i128; 3] = [1, 2, 4];

#[derive(Clone, Copy, Debug)]
struct MirIntVar {
    col: model_col::Id,
    lower: Option<i64>,
    upper: Option<i64>,
    coeff: i128,
    shift: separate::Shift,
    val: f64,
}

impl MirIntVar {
    fn new(
        col: model_col::Id,
        lower: Option<i64>,
        upper: Option<i64>,
        coeff: i128,
        val: f64,
    ) -> Option<Self> {
        let shift = match (lower, upper) {
            (Some(lo), Some(hi)) => separate::Shift::nearer(lo, hi, val),
            (Some(lo), None) => separate::Shift::Lower(lo),
            (None, Some(hi)) => separate::Shift::Upper(hi),
            (None, None) => return None,
        };

        Some(Self {
            col,
            lower,
            upper,
            coeff,
            shift,
            val,
        })
    }

    fn complementable(&self) -> bool {
        self.lower.is_some() && self.upper.is_some()
    }

    fn interior(&self) -> bool {
        match (self.lower, self.upper) {
            (Some(lo), Some(hi)) => self.val > (lo as f64) + 1e-6 && self.val < (hi as f64) - 1e-6,
            (Some(lo), None) => self.val > (lo as f64) + 1e-6,
            (None, Some(hi)) => self.val < (hi as f64) - 1e-6,
            (None, None) => false,
        }
    }

    fn distance(&self) -> f64 {
        match self.shift {
            separate::Shift::Lower(lo) => (self.val - (lo as f64)).max(0.0),
            separate::Shift::Upper(hi) => ((hi as f64) - self.val).max(0.0),
        }
    }

    fn complemented(self) -> Option<Self> {
        let shift = match self.shift {
            separate::Shift::Lower(_) => separate::Shift::Upper(self.upper?),
            separate::Shift::Upper(_) => separate::Shift::Lower(self.lower?),
        };
        Some(Self { shift, ..self })
    }
}

#[derive(Clone, Copy, Debug)]
enum SlackOrigin {
    Bound {
        col: model_col::Id,
        shift: separate::Shift,
    },
    Vub {
        col: model_col::Id,
        vub: tables::VubEntry,
    },
}

struct RestoredSlack {
    terms: Vec<(model_col::Id, i128)>,
    constant: i128,
    premise: Option<cut::ColumnPremise>,
}

impl SlackOrigin {
    fn restore(self, coeff: i128) -> Option<RestoredSlack> {
        match self {
            Self::Bound { col, shift } => {
                let (v, c) = shift.restore(coeff)?;
                Some(RestoredSlack {
                    terms: vec![(col, v)],
                    constant: c,
                    premise: Some(shift.premise(col)),
                })
            }
            Self::Vub { col, vub } => {
                // s = factor * binary + offset - x >= 0, coeff * s = coeff*factor*y - coeff*x + coeff*offset
                let by = coeff.checked_mul(vub.factor)?;
                let neg_x = coeff.checked_neg()?;
                let constant = coeff.checked_mul(vub.offset)?;
                Some(RestoredSlack {
                    terms: vec![(col, neg_x), (vub.binary, by)],
                    constant,
                    premise: None,
                })
            }
        }
    }
}

#[derive(Clone, Debug)]
struct MirTransformed {
    integers: Vec<MirIntVar>,
    slacks: Vec<(i128, SlackOrigin)>,
    row_premises: Vec<(cut::RowPremise, i128)>,
    col_premises: Vec<(cut::ColumnPremise, i128)>,
    upper: i128,
    validity: validity::Validity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PremiseMode {
    Exact,
    SteeringOnly,
}

impl MirTransformed {
    fn from_base(
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
        base: &separate::BaseInequality,
    ) -> Option<Self> {
        Self::from_base_with_mode(env, bases, base, PremiseMode::Exact)
    }

    fn from_base_with_mode(
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
        base: &separate::BaseInequality,
        mode: PremiseMode,
    ) -> Option<Self> {
        let mut integers: BTreeMap<model_col::Id, i128> = BTreeMap::new();
        let mut slacks = Vec::new();
        let mut row_premises = if mode == PremiseMode::Exact {
            base.rows.clone()
        } else {
            Vec::new()
        };
        let mut col_premises = Vec::new();
        let mut upper = base.derivation.upper();
        let mut validity =
            separate::join_validity(base.validity, env.scope.validity, env.scope.lineage)?;

        for (col, coeff) in base.derivation.terms() {
            let info = env.model.problem.columns().get(col)?;
            let sides = env.relaxation.col_sides.get(col.slot())?;
            let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);

            let vub_opt = env
                .model
                .structure
                .vubs
                .of(col, env.scope.level, env.scope.lineage)
                .filter(|vub| {
                    structure::is_valid_at(vub.validity, env.scope.level, env.scope.lineage)
                        && separate::is_binary_column(
                            env.model.problem,
                            env.relaxation.col_sides,
                            vub.binary,
                        )
                        && vub.factor > 0
                        && {
                            let y_val = env
                                .relaxation
                                .point
                                .get(vub.binary.slot())
                                .copied()
                                .unwrap_or(0.0);
                            let room = (vub.factor as f64) * y_val + (vub.offset as f64) - val;
                            let bound_room = match (sides.exact_lower(), sides.exact_upper()) {
                                (Some(lo), Some(hi)) => (val - (lo as f64)).min((hi as f64) - val),
                                (Some(lo), None) => val - (lo as f64),
                                (None, Some(hi)) => (hi as f64) - val,
                                (None, None) => f64::INFINITY,
                            };
                            room >= -1e-6 && room < bound_room
                        }
                });

            if let Some(vub) = vub_opt {
                validity = separate::join_validity(validity, vub.validity, env.scope.lineage)?;
                if mode == PremiseMode::Exact {
                    let abs_coeff = coeff.abs();
                    if let Some((vub_rows, row_val)) =
                        separate::find_vub_row_premise(env, bases, *vub)
                    {
                        validity = separate::join_validity(validity, row_val, env.scope.lineage)?;
                        for (rp, w) in vub_rows {
                            row_premises.push((rp, abs_coeff.checked_mul(w)?));
                        }
                    }
                    if !separate::is_global_binary_column(env.model.problem, vub.binary) {
                        let bin_weight = abs_coeff.checked_mul(vub.factor.abs())?;
                        separate::push_local_binary_premises(
                            env.model.problem,
                            vub.binary,
                            false,
                            bin_weight,
                            &mut col_premises,
                        );
                    }
                }
                let binary_entry = integers.entry(vub.binary).or_insert(0);
                *binary_entry = binary_entry.checked_add(coeff.checked_mul(vub.factor)?)?;
                upper = upper.checked_sub(coeff.checked_mul(vub.offset)?)?;
                if coeff > 0 {
                    slacks.push((-coeff, SlackOrigin::Vub { col, vub: *vub }));
                }
                continue;
            }

            match info.integrality() {
                model_col::Integrality::Integer => {
                    let entry = integers.entry(col).or_insert(0);
                    *entry = entry.checked_add(coeff)?;
                }
                model_col::Integrality::Continuous => {
                    let shift = match (sides.exact_lower(), sides.exact_upper()) {
                        (Some(lo), Some(hi)) => separate::Shift::nearer(lo, hi, val),
                        (Some(lo), None) => separate::Shift::Lower(lo),
                        (None, Some(hi)) => separate::Shift::Upper(hi),
                        (None, None) => return None,
                    };
                    let (shifted, constant) = shift.apply(coeff)?;
                    upper = upper.checked_sub(constant)?;
                    if shifted < 0 {
                        slacks.push((shifted, SlackOrigin::Bound { col, shift }));
                    } else if shifted > 0 && mode == PremiseMode::Exact {
                        col_premises.push((shift.premise(col), shifted));
                    }
                }
            }
        }

        let int_vars: Vec<MirIntVar> = integers
            .into_iter()
            .filter(|&(_, c)| c != 0)
            .map(|(col, coeff)| {
                let sides = env.relaxation.col_sides.get(col.slot())?;
                let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
                MirIntVar::new(col, sides.exact_lower(), sides.exact_upper(), coeff, val)
            })
            .collect::<Option<Vec<_>>>()?;

        if int_vars.is_empty() {
            return None;
        }

        Some(Self {
            integers: int_vars,
            slacks,
            row_premises,
            col_premises,
            upper,
            validity,
        })
    }

    fn complemented_cols(&self, targets: &BTreeSet<model_col::Id>) -> Option<Self> {
        if targets.is_empty() {
            return Some(self.clone());
        }
        let mut changed = false;
        let integers = self
            .integers
            .iter()
            .map(|v| {
                if targets.contains(&v.col) {
                    changed = true;
                    v.complemented()
                } else {
                    Some(*v)
                }
            })
            .collect::<Option<Vec<_>>>()?;

        changed.then(|| Self {
            integers,
            slacks: self.slacks.clone(),
            row_premises: self.row_premises.clone(),
            col_premises: self.col_premises.clone(),
            upper: self.upper,
            validity: self.validity,
        })
    }

    fn round(
        &self,
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
        divisor: i128,
    ) -> Option<cut::Cut> {
        let mut shifted_terms = Vec::with_capacity(self.integers.len());
        let mut upper = self.upper;
        let mut col_premises = self.col_premises.clone();
        for v in &self.integers {
            let (s_coeff, constant) = v.shift.apply(v.coeff)?;
            upper = upper.checked_sub(constant)?;
            shifted_terms.push((v, s_coeff));
        }

        let rounding = exact::MirRounding::new(upper, divisor)?;
        let mut restored_terms = Vec::new();
        let mut final_upper = rounding.rhs()?;
        for (v, s_coeff) in shifted_terms {
            let rounded = rounding.integer_coeff(s_coeff)?;
            let (coeff_x, constant) = v.shift.restore(rounded)?;
            final_upper = final_upper.checked_sub(constant)?;
            if coeff_x != 0 {
                restored_terms.push((v.col, coeff_x));
            }
            let (shift_side, shift_val) = match v.shift {
                separate::Shift::Lower(lo) => (domain::Side::Lower, lo),
                separate::Shift::Upper(hi) => (domain::Side::Upper, hi),
            };
            if rounded != 0 {
                col_premises.push((v.shift.premise(v.col), rounded.abs()));
            } else if s_coeff != 0
                && !separate::column_bound_is_global(
                    env.model.problem,
                    v.col,
                    shift_side,
                    shift_val,
                )
            {
                col_premises.push((v.shift.premise(v.col), s_coeff.abs()));
            }
        }
        for &(s_coeff, origin) in &self.slacks {
            let restored = origin.restore(s_coeff)?;
            final_upper = final_upper.checked_sub(restored.constant)?;
            restored_terms.extend(restored.terms);
            if let Some(premise) = restored.premise {
                col_premises.push((premise, s_coeff.abs()));
            }
        }

        let deriv = exact::Derivation::new(restored_terms, final_upper)?;
        let round_mode = if self.slacks.is_empty() {
            cut::RoundMode::IntegerRounded
        } else {
            cut::RoundMode::Exact
        };
        let proof = cut::CutProof::combined(
            self.validity,
            cut::CombinedProof::new(
                self.row_premises.clone(),
                col_premises.clone(),
                divisor,
                round_mode,
            ),
        );
        if let Some(cut) = separate::finalize_cut_with_fallback(
            &deriv,
            cut::SeparatorSlot::Mir,
            env,
            bases,
            proof.clone(),
        ) && cut.dynamism().is_some_and(|d| d <= MAX_DYNAMISM)
        {
            let eff = cut.efficacy(env.relaxation.point);
            return (eff.is_finite() && eff >= MIN_EFFICACY).then_some(cut);
        }

        // Repair excessive dynamism via exact tiny-term bound substitution before falling back to
        // power-of-two coefficient coarsening.
        if let Some((repaired_deriv, extra_col_premises)) =
            deriv.relax_tiny_terms(env.relaxation.col_sides, MAX_DYNAMISM)
        {
            let mut repaired_cols = col_premises;
            repaired_cols.extend(extra_col_premises);
            let repaired_proof = cut::CutProof::combined(
                self.validity,
                cut::CombinedProof::new(
                    self.row_premises.clone(),
                    repaired_cols,
                    divisor,
                    round_mode,
                ),
            );
            if let Some(cut) = separate::finalize_cut_with_fallback(
                &repaired_deriv,
                cut::SeparatorSlot::Mir,
                env,
                bases,
                repaired_proof,
            ) && cut.dynamism().is_some_and(|d| d <= MAX_DYNAMISM)
            {
                let eff = cut.efficacy(env.relaxation.point);
                if eff.is_finite() && eff >= MIN_EFFICACY {
                    return Some(cut);
                }
            }
        }

        let cut = separate::finalize_cut_bounded_dynamism_with_fallback(
            &deriv,
            cut::SeparatorSlot::Mir,
            env,
            bases,
            proof,
            MAX_DYNAMISM,
        )?;
        let eff = cut.efficacy(env.relaxation.point);

        (eff.is_finite() && eff >= MIN_EFFICACY).then_some(cut)
    }
}

#[derive(Clone, Copy, Debug)]
struct SteeringInt {
    col: model_col::Id,
    s_coeff: i128,
    x_tilde: f64,
    span: i128,
    range: Option<f64>,
    midpoint_dist: f64,
    is_interior: bool,
    complementable: bool,
}

#[derive(Clone, Debug)]
struct MirSteering {
    ints: Vec<SteeringInt>,
    b_tilde: i128,
    sigma: f64,
    slack_norm_sq: f64,
}

impl MirSteering {
    fn from_transformed(transformed: &MirTransformed, point: &[f64]) -> Option<Self> {
        let mut sigma = 0.0_f64;
        let mut slack_norm_sq = 0.0_f64;
        for &(s_coeff, origin) in &transformed.slacks {
            let s_val = match origin {
                SlackOrigin::Bound { col, shift } => {
                    let val = point.get(col.slot()).copied().unwrap_or(0.0);
                    match shift {
                        separate::Shift::Lower(lo) => (val - (lo as f64)).max(0.0),
                        separate::Shift::Upper(hi) => ((hi as f64) - val).max(0.0),
                    }
                }
                SlackOrigin::Vub { col, vub } => {
                    let x_val = point.get(col.slot()).copied().unwrap_or(0.0);
                    let y_val = point.get(vub.binary.slot()).copied().unwrap_or(0.0);
                    ((vub.factor as f64) * y_val + (vub.offset as f64) - x_val).max(0.0)
                }
            };
            sigma += (s_coeff.abs() as f64) * s_val;
            slack_norm_sq += (s_coeff as f64).powi(2);
        }

        let mut b_tilde = transformed.upper;
        let mut ints = Vec::with_capacity(transformed.integers.len());
        for v in &transformed.integers {
            let (s_coeff, constant) = v.shift.apply(v.coeff)?;
            b_tilde = b_tilde.checked_sub(constant)?;
            let span = match (v.lower, v.upper) {
                (Some(lo), Some(hi)) => i128::from(hi) - i128::from(lo),
                _ => 0,
            };
            let range = (span > 0).then_some(span as f64);
            let midpoint_dist = match (v.lower, v.upper) {
                (Some(lo), Some(hi)) => ((lo as f64 + hi as f64) - 2.0 * v.val).abs(),
                _ => f64::INFINITY,
            };
            ints.push(SteeringInt {
                col: v.col,
                s_coeff,
                x_tilde: v.distance(),
                span,
                range,
                midpoint_dist,
                is_interior: v.interior(),
                complementable: v.complementable() && span > 0,
            });
        }

        Some(Self {
            ints,
            b_tilde,
            sigma,
            slack_norm_sq,
        })
    }

    fn evaluate(&self, divisor: i128, rescue_idx: Option<usize>) -> Option<f64> {
        if divisor <= 0 {
            return None;
        }
        let eff_b_tilde = match rescue_idx {
            Some(idx) => {
                let term = self.ints.get(idx)?;
                self.b_tilde
                    .checked_sub(term.s_coeff.checked_mul(term.span)?)?
            }
            None => self.b_tilde,
        };
        let r_0 = eff_b_tilde.rem_euclid(divisor);
        if r_0 == 0 {
            return None;
        }
        let delta = divisor as f64;
        let f_0 = (r_0 as f64) / delta;
        if !(MIN_F0_FRAC..=1.0 - MIN_F0_FRAC).contains(&f_0) {
            return None;
        }
        let rem_comp = divisor.checked_sub(r_0)?;
        let one_minus_f0 = (rem_comp as f64) / delta;
        let q_0 = eff_b_tilde.div_euclid(divisor);

        let mut viol = -(q_0 as f64) - (self.sigma / delta) / one_minus_f0;
        let denom_cont = delta * one_minus_f0;
        let mut norm_sq = self.slack_norm_sq / (denom_cont * denom_cont);
        let rem_comp_f64 = rem_comp as f64;

        for (i, term) in self.ints.iter().enumerate() {
            let (s_coeff, x_tilde) = if Some(i) == rescue_idx {
                (
                    term.s_coeff.checked_neg()?,
                    ((term.span as f64) - term.x_tilde).max(0.0),
                )
            } else {
                (term.s_coeff, term.x_tilde)
            };
            let q_j = s_coeff.div_euclid(divisor);
            let r_j = s_coeff.rem_euclid(divisor);
            let alpha = if r_j > r_0 {
                (q_j as f64) + ((r_j - r_0) as f64) / rem_comp_f64
            } else {
                q_j as f64
            };
            norm_sq += alpha * alpha;
            if x_tilde > 0.0 {
                viol += alpha * x_tilde;
            }
        }
        if !viol.is_finite() || !norm_sq.is_finite() || viol <= 0.0 || norm_sq <= 0.0 {
            return None;
        }
        let eff_sq = (viol * viol) / norm_sq;
        (eff_sq.is_finite() && eff_sq >= MIN_STEERING_EFFICACY * MIN_STEERING_EFFICACY)
            .then_some(eff_sq)
    }

    fn flip_in_place(&mut self, idx: usize) -> Option<model_col::Id> {
        let term = self.ints.get_mut(idx)?;
        if !term.complementable || term.span <= 0 {
            return None;
        }
        let delta_b = term.s_coeff.checked_mul(term.span)?;
        let new_b = self.b_tilde.checked_sub(delta_b)?;
        let new_s = term.s_coeff.checked_neg()?;
        self.b_tilde = new_b;
        term.s_coeff = new_s;
        term.x_tilde = ((term.span as f64) - term.x_tilde).max(0.0);

        Some(term.col)
    }
}

/// Separates complemented mixed-integer rounding (c-MIR) cuts over single-row and aggregated bases.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    let mut work = 0_u64;
    let mut cuts = Vec::new();

    // 1. Direct single-row c-MIR.
    for base in bases {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if !cuts.is_empty() && work >= env.control.budget {
            break;
        }
        work = work.saturating_add(
            u64::try_from(base.derivation.len())
                .unwrap_or(0)
                .saturating_mul(6),
        );
        if let Some(cut) = separate_base(env, bases, base) {
            cuts.push(cut);
        }
        if work >= env.control.budget {
            break;
        }
    }

    // 2. LP-guided continuous-variable aggregation + c-MIR.
    if work < env.control.budget && !env.is_cancelled() {
        let aggregated = collect_aggregated_bases(env, bases, &mut work);
        for base in &aggregated {
            if env.is_cancelled() {
                return separate::SeparationResult::cancelled(cuts, work);
            }
            if work >= env.control.budget {
                break;
            }
            work = work.saturating_add(
                u64::try_from(base.derivation.len())
                    .unwrap_or(0)
                    .saturating_mul(6),
            );
            if let Some(cut) = separate_base(env, bases, base) {
                cuts.push(cut);
            }
        }
    }

    separate::SeparationResult::completed(cuts, work)
}

fn collect_candidate_divisors(transformed: &MirTransformed, max_divisors: usize) -> Vec<i128> {
    let mut divisors: Vec<i128> = transformed
        .integers
        .iter()
        .filter(|v| v.interior())
        .map(|v| v.coeff.abs())
        .filter(|&a| a > 0)
        .collect();
    divisors.sort_unstable_by(|l, r| r.cmp(l));
    divisors.dedup();
    divisors.truncate(max_divisors);

    divisors
}

fn find_f0_rescue(steering: &MirSteering, divisor: i128, rescue_cands: &[usize]) -> Option<usize> {
    for &idx in rescue_cands {
        let Some(term) = steering.ints.get(idx) else {
            continue;
        };
        let Some(delta_b) = term.s_coeff.checked_mul(term.span) else {
            continue;
        };
        let Some(new_b) = steering.b_tilde.checked_sub(delta_b) else {
            continue;
        };
        let r_0 = new_b.rem_euclid(divisor);
        if r_0 == 0 {
            continue;
        }
        let f_0 = (r_0 as f64) / (divisor as f64);
        if (RESCUE_AWAY_FRAC..=1.0 - RESCUE_AWAY_FRAC).contains(&f_0) {
            return Some(idx);
        }
    }

    None
}

fn select_divisor_steering(
    transformed: &MirTransformed,
    steering: &MirSteering,
    max_divisors: usize,
    scales: &[i128],
) -> Vec<(f64, i128, Option<usize>)> {
    let divisors = collect_candidate_divisors(transformed, max_divisors);
    if divisors.is_empty() {
        return Vec::new();
    }

    let mut rescue_cands: Vec<(f64, f64, model_col::Id, usize)> = steering
        .ints
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            t.complementable
                && t.s_coeff != 0
                && t.s_coeff
                    .checked_mul(t.span)
                    .and_then(|d| steering.b_tilde.checked_sub(d))
                    .is_some()
        })
        .map(|(idx, t)| {
            let impact = (t.span as f64) * (t.s_coeff.abs() as f64);
            (impact, t.midpoint_dist, t.col, idx)
        })
        .collect();
    rescue_cands.sort_by(|l, r| {
        r.0.total_cmp(&l.0)
            .then_with(|| l.1.total_cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
    });
    let rescue_indices: Vec<usize> = rescue_cands
        .into_iter()
        .take(MAX_RESCUE_CANDIDATES)
        .map(|(_, _, _, idx)| idx)
        .collect();

    let mut scored: Vec<(f64, i128, Option<usize>)> = Vec::new();
    let mut probes = 0_usize;
    'outer: for d in divisors {
        for &m in scales {
            if probes >= MAX_ROW_DIVISOR_PROBES {
                break 'outer;
            }
            let Some(divisor) = d.checked_mul(m) else {
                continue;
            };
            probes = probes.saturating_add(1);
            let r_0 = steering.b_tilde.rem_euclid(divisor);
            let f_0 = (r_0 as f64) / (divisor as f64);
            if (RESCUE_AWAY_FRAC..=1.0 - RESCUE_AWAY_FRAC).contains(&f_0) {
                if let Some(eff_sq) = steering.evaluate(divisor, None) {
                    scored.push((eff_sq, divisor, None));
                }
                continue;
            }
            if let Some(r_idx) = find_f0_rescue(steering, divisor, &rescue_indices)
                && let Some(eff_sq) = steering.evaluate(divisor, Some(r_idx))
            {
                scored.push((eff_sq, divisor, Some(r_idx)));
            } else if r_0 != 0
                && (MIN_F0_FRAC..=1.0 - MIN_F0_FRAC).contains(&f_0)
                && let Some(eff_sq) = steering.evaluate(divisor, None)
            {
                scored.push((eff_sq, divisor, None));
            }
        }
    }

    scored.sort_by(|l, r| {
        r.0.total_cmp(&l.0)
            .then_with(|| l.1.cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
    });
    scored
}

fn separate_base(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    base: &separate::BaseInequality,
) -> Option<cut::Cut> {
    let transformed = MirTransformed::from_base(env, bases, base)?;
    let mut steering = MirSteering::from_transformed(&transformed, env.relaxation.point)?;
    let max_divs = if steering.ints.len() <= MEDIUM_INT_LEN {
        MAX_STEERING_DIVISORS
    } else if steering.ints.len() <= LARGE_INT_LEN {
        MEDIUM_STEERING_DIVISORS
    } else {
        LARGE_STEERING_DIVISORS
    };

    let candidates = select_divisor_steering(&transformed, &steering, max_divs, &DIVISOR_SCALES);
    let &(mut best_eff_sq, best_divisor, best_rescue) = candidates.first()?;

    let mut flipped_cols: BTreeSet<model_col::Id> = BTreeSet::new();
    if let Some(r_idx) = best_rescue
        && let Some(col) = steering.flip_in_place(r_idx)
    {
        flipped_cols.insert(col);
    }

    let mut comp_order: Vec<(f64, model_col::Id, usize)> = steering
        .ints
        .iter()
        .enumerate()
        .filter(|(idx, t)| {
            t.complementable && t.is_interior && Some(*idx) != best_rescue && t.s_coeff != 0
        })
        .map(|(idx, t)| {
            let share = t.range.map_or(0.0, |rng| t.x_tilde / rng);
            (share, t.col, idx)
        })
        .collect();
    comp_order.sort_by(|l, r| r.0.total_cmp(&l.0).then_with(|| l.1.cmp(&r.1)));

    for (_, _, idx) in comp_order.into_iter().take(MAX_COMPLEMENTS) {
        let Some(col) = steering.flip_in_place(idx) else {
            continue;
        };
        if let Some(cand_eff_sq) = steering.evaluate(best_divisor, None)
            && cand_eff_sq > best_eff_sq + COMPLEMENT_IMPROVE_TOL
        {
            best_eff_sq = cand_eff_sq;
            flipped_cols.insert(col);
        } else {
            let _ = steering.flip_in_place(idx);
        }
    }

    // Re-derive the winning candidate from scratch in exact `i128` via `MirTransformed`.
    if let Some(exact_comp) = transformed.complemented_cols(&flipped_cols)
        && let Some(cut) = exact_comp.round(env, bases, best_divisor)
    {
        return Some(cut);
    }

    // Fall back cleanly if greedy complementation overflowed `i128` or lost exact efficacy.
    if let Some(r_idx) = best_rescue
        && let Some(r_term) = steering.ints.get(r_idx)
    {
        let mut rescue_only = BTreeSet::new();
        rescue_only.insert(r_term.col);
        if let Some(exact_rescue) = transformed.complemented_cols(&rescue_only)
            && let Some(cut) = exact_rescue.round(env, bases, best_divisor)
        {
            return Some(cut);
        }
    }

    for &(_, fallback_divisor, fallback_rescue) in candidates.iter().take(3) {
        if let Some(r_idx) = fallback_rescue
            && let Some(r_term) = steering.ints.get(r_idx)
        {
            let mut rescue_only = BTreeSet::new();
            rescue_only.insert(r_term.col);
            if let Some(exact_rescue) = transformed.complemented_cols(&rescue_only)
                && let Some(cut) = exact_rescue.round(env, bases, fallback_divisor)
            {
                return Some(cut);
            }
        } else if let Some(cut) = transformed.round(env, bases, fallback_divisor) {
            return Some(cut);
        }
    }

    None
}

#[derive(Clone, Copy)]
struct Partner {
    base_idx: usize,
    coeff: i128,
    slack: f64,
    bad_cont: usize,
    cont_count: usize,
    len: usize,
}

#[derive(Default)]
struct PartnerBuckets {
    pos: Vec<Partner>,
    neg: Vec<Partner>,
}

fn collect_aggregated_bases(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    work: &mut u64,
) -> Vec<separate::BaseInequality> {
    let mut index: BTreeMap<model_col::Id, PartnerBuckets> = BTreeMap::new();
    let mut seeds: Vec<(bool, f64, usize, usize, usize)> = Vec::new();

    for (base_idx, base) in bases.iter().enumerate() {
        if *work >= env.control.budget {
            break;
        }
        *work = work.saturating_add(u64::try_from(base.derivation.len()).unwrap_or(0));
        let mut act = 0.0_f64;
        let mut cont_count = 0_usize;
        let mut bad_cont = 0_usize;
        let mut unbounded = false;
        for (col, coeff) in base.derivation.terms() {
            let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
            act += (coeff as f64) * val;
            if env
                .model
                .problem
                .columns()
                .get(col)
                .is_some_and(|c| c.integrality() == model_col::Integrality::Continuous)
            {
                cont_count = cont_count.saturating_add(1);
                if let Some((is_unbounded, _)) = continuous_penalty(env, col, coeff, val) {
                    bad_cont = bad_cont.saturating_add(1);
                    if is_unbounded {
                        unbounded = true;
                    }
                }
            }
        }
        let slack = ((base.derivation.upper() as f64) - act).max(0.0);
        if !slack.is_finite() {
            continue;
        }
        if unbounded || bad_cont > 0 {
            seeds.push((unbounded, slack, bad_cont, base.derivation.len(), base_idx));
        }
        if slack < TIGHT_SLACK && cont_count > 0 {
            for (col, coeff) in base.derivation.terms() {
                if env
                    .model
                    .problem
                    .columns()
                    .get(col)
                    .is_some_and(|c| c.integrality() == model_col::Integrality::Continuous)
                {
                    let partner = Partner {
                        base_idx,
                        coeff,
                        slack,
                        bad_cont,
                        cont_count,
                        len: base.derivation.len(),
                    };
                    let bucket = index.entry(col).or_default();
                    if coeff >= 0 {
                        bucket.pos.push(partner);
                    } else {
                        bucket.neg.push(partner);
                    }
                }
            }
        }
    }

    let cmp_partner = |l: &Partner, r: &Partner| {
        l.bad_cont
            .cmp(&r.bad_cont)
            .then_with(|| l.slack.total_cmp(&r.slack))
            .then_with(|| l.cont_count.cmp(&r.cont_count))
            .then_with(|| l.len.cmp(&r.len))
            .then_with(|| l.base_idx.cmp(&r.base_idx))
    };
    for bucket in index.values_mut() {
        bucket.pos.sort_by(cmp_partner);
        bucket.neg.sort_by(cmp_partner);
    }
    seeds.sort_by(|l, r| {
        r.0.cmp(&l.0)
            .then_with(|| l.1.total_cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
            .then_with(|| l.3.cmp(&r.3))
            .then_with(|| l.4.cmp(&r.4))
    });
    seeds.truncate(MAX_AGGR_SEEDS);

    let mut aggregated = Vec::new();
    for &(_, _, _, _, seed_idx) in &seeds {
        if *work >= env.control.budget || env.is_cancelled() {
            break;
        }
        let Some(seed) = bases.get(seed_idx) else {
            continue;
        };
        let Some(agg) = aggregate_seed(env, seed, bases, &index, work) else {
            // Leave slot open for 3-row complementarity below.
            continue;
        };
        aggregated.push(agg);
    }

    // 3-row complementarity MIR `(x_bin, v_1, v_2)` combining `(r_base, r_1, r_2)` simultaneously.
    if *work < env.control.budget && !env.is_cancelled() {
        let triplets = collect_triplet_bases(env, bases, &index, &seeds, work);
        aggregated.extend(triplets);
    }

    aggregated
}

struct TripletPartnerPair<'a> {
    seed_idx: usize,
    seed: &'a separate::BaseInequality,
    seed_bins: &'a [model_col::Id],
    v1: model_col::Id,
    c1: i128,
    v2: model_col::Id,
    c2: i128,
    p1_idx: usize,
    p2_idx: usize,
    b1: &'a separate::BaseInequality,
    b2: &'a separate::BaseInequality,
}

fn collect_triplet_bases(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    index: &BTreeMap<model_col::Id, PartnerBuckets>,
    seeds: &[(bool, f64, usize, usize, usize)],
    work: &mut u64,
) -> Vec<separate::BaseInequality> {
    let mut bin_cache: BTreeMap<usize, Vec<model_col::Id>> = BTreeMap::new();
    let mut scored_results: Vec<(f64, usize, usize, usize, separate::BaseInequality)> = Vec::new();

    for &(_, _, _, _, seed_idx) in seeds.iter().take(MAX_TRIPLET_SEEDS) {
        if *work >= env.control.budget || env.is_cancelled() {
            break;
        }
        let Some(seed) = bases.get(seed_idx) else {
            continue;
        };
        let targets = collect_triplet_targets(env, seed, index);
        if targets.len() < 2 {
            continue;
        }
        let seed_bins = bin_cache
            .entry(seed_idx)
            .or_insert_with(|| fractional_binary_cols(env, seed))
            .clone();

        let mut best_for_seed: Option<(f64, usize, usize, separate::BaseInequality)> = None;
        for i in 0..targets.len() {
            let Some(&(v1, c1)) = targets.get(i) else {
                continue;
            };
            let Some(b1_bucket) = index.get(&v1) else {
                continue;
            };
            let partners_1 = if c1 >= 0 {
                &b1_bucket.neg
            } else {
                &b1_bucket.pos
            };
            for j in (i + 1)..targets.len() {
                let Some(&(v2, c2)) = targets.get(j) else {
                    continue;
                };
                let Some(b2_bucket) = index.get(&v2) else {
                    continue;
                };
                let partners_2 = if c2 >= 0 {
                    &b2_bucket.neg
                } else {
                    &b2_bucket.pos
                };
                for p1_ent in partners_1.iter().take(MAX_TRIPLET_PARTNERS) {
                    if p1_ent.base_idx == seed_idx {
                        continue;
                    }
                    let Some(b1) = bases.get(p1_ent.base_idx) else {
                        continue;
                    };
                    for p2_ent in partners_2.iter().take(MAX_TRIPLET_PARTNERS) {
                        if *work >= env.control.budget || env.is_cancelled() {
                            break;
                        }
                        if p2_ent.base_idx == seed_idx || p2_ent.base_idx == p1_ent.base_idx {
                            continue;
                        }
                        let Some(b2) = bases.get(p2_ent.base_idx) else {
                            continue;
                        };
                        let bins_1 = bin_cache
                            .entry(p1_ent.base_idx)
                            .or_insert_with(|| fractional_binary_cols(env, b1))
                            .clone();
                        let bins_2 = bin_cache
                            .entry(p2_ent.base_idx)
                            .or_insert_with(|| fractional_binary_cols(env, b2))
                            .clone();
                        if !shares_frac_binary(&seed_bins, &bins_1, &bins_2) {
                            continue;
                        }

                        let ctx = TripletPartnerPair {
                            seed_idx,
                            seed,
                            seed_bins: &seed_bins,
                            v1,
                            c1,
                            v2,
                            c2,
                            p1_idx: p1_ent.base_idx,
                            p2_idx: p2_ent.base_idx,
                            b1,
                            b2,
                        };
                        if let Some((eff_sq, bad_after, cand_base)) =
                            evaluate_triplet(env, bases, &ctx, work)
                            && eff_sq > 0.0
                        {
                            let len = cand_base.derivation.len();
                            let replace =
                                best_for_seed
                                    .as_ref()
                                    .is_none_or(|&(b_eff, b_bad, b_len, _)| {
                                        eff_sq.total_cmp(&b_eff) == Ordering::Greater
                                            || (eff_sq.total_cmp(&b_eff) == Ordering::Equal
                                                && (bad_after < b_bad
                                                    || (bad_after == b_bad && len < b_len)))
                                    });
                            if replace {
                                best_for_seed = Some((eff_sq, bad_after, len, cand_base));
                            }
                        }
                    }
                }
            }
        }

        if let Some((eff_sq, bad_after, len, cand)) = best_for_seed {
            scored_results.push((eff_sq, bad_after, len, seed_idx, cand));
        }
    }

    scored_results.sort_by(|l, r| {
        r.0.total_cmp(&l.0)
            .then_with(|| l.1.cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
            .then_with(|| l.3.cmp(&r.3))
    });
    scored_results.truncate(MAX_TRIPLET_RESULTS);
    scored_results
        .into_iter()
        .map(|(_, _, _, _, b)| b)
        .collect()
}

fn collect_triplet_targets(
    env: &separate::SeparationEnv<'_>,
    seed: &separate::BaseInequality,
    index: &BTreeMap<model_col::Id, PartnerBuckets>,
) -> Vec<(model_col::Id, i128)> {
    let mut ranked: Vec<(bool, f64, u128, model_col::Id, i128)> = Vec::new();
    for (col, coeff) in seed.derivation.terms() {
        if !env
            .model
            .problem
            .columns()
            .get(col)
            .is_some_and(|c| c.integrality() == model_col::Integrality::Continuous)
        {
            continue;
        }
        let Some(bucket) = index.get(&col) else {
            continue;
        };
        let partners = if coeff >= 0 { &bucket.neg } else { &bucket.pos };
        if partners.is_empty() {
            continue;
        }
        let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
        let (is_unbounded, score) =
            continuous_penalty(env, col, coeff, val).unwrap_or((false, 0.0));
        ranked.push((is_unbounded, score, coeff.unsigned_abs(), col, coeff));
    }
    ranked.sort_by(|l, r| {
        r.0.cmp(&l.0)
            .then_with(|| r.1.total_cmp(&l.1))
            .then_with(|| r.2.cmp(&l.2))
            .then_with(|| l.3.cmp(&r.3))
    });
    ranked.truncate(MAX_TRIPLET_TARGETS);
    ranked
        .into_iter()
        .map(|(_, _, _, col, coeff)| (col, coeff))
        .collect()
}

fn fractional_binary_cols(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
) -> Vec<model_col::Id> {
    let mut out = Vec::new();
    for (col, _) in base.derivation.terms() {
        let is_int = env
            .model
            .problem
            .columns()
            .get(col)
            .is_some_and(|c| c.integrality() == model_col::Integrality::Integer);
        if !is_int {
            continue;
        }
        let Some(sides) = env.relaxation.col_sides.get(col.slot()) else {
            continue;
        };
        if sides.exact_lower() != Some(0) || sides.exact_upper() != Some(1) {
            continue;
        }
        let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
        if val > FRAC_BIN_TOL && val < 1.0 - FRAC_BIN_TOL {
            out.push(col);
        }
    }
    out
}

fn shares_frac_binary(a: &[model_col::Id], b: &[model_col::Id], c: &[model_col::Id]) -> bool {
    let in_b = |col: &model_col::Id| b.binary_search(col).is_ok();
    let in_c = |col: &model_col::Id| c.binary_search(col).is_ok();
    a.iter().any(|col| in_b(col) || in_c(col)) || b.iter().any(in_c)
}

fn coeff_of(deriv: &exact::Derivation, col: model_col::Id) -> i128 {
    deriv.terms().find(|&(c, _)| c == col).map_or(0, |(_, v)| v)
}

fn solve_two_row_weights(
    c1: i128,
    c2: i128,
    p1: i128,
    q1: i128,
    p2: i128,
    q2: i128,
) -> Option<(i128, i128, i128)> {
    let (wb, w1, w2) = if q1 == 0 && q2 == 0 {
        if (c1 > 0 && p1 >= 0) || (c1 < 0 && p1 <= 0) || (c2 > 0 && p2 >= 0) || (c2 < 0 && p2 <= 0)
        {
            return None;
        }
        let g1 = milp_exact::integer::gcd_u128(c1.unsigned_abs(), p1.unsigned_abs());
        let g2 = milp_exact::integer::gcd_u128(c2.unsigned_abs(), p2.unsigned_abs());
        let d1 = i128::try_from(p1.unsigned_abs() / g1).ok()?;
        let n1 = i128::try_from(c1.unsigned_abs() / g1).ok()?;
        let d2 = i128::try_from(p2.unsigned_abs() / g2).ok()?;
        let n2 = i128::try_from(c2.unsigned_abs() / g2).ok()?;
        let g_lcm = milp_exact::integer::gcd_u128(d1.unsigned_abs(), d2.unsigned_abs());
        let g_lcm_i = i128::try_from(g_lcm).ok().filter(|&v| v > 0)?;
        let wb = (d1 / g_lcm_i).checked_mul(d2)?;
        let w1 = n1.checked_mul(wb / d1)?;
        let w2 = n2.checked_mul(wb / d2)?;
        (wb, w1, w2)
    } else {
        let mut det = p1.checked_mul(p2)?.checked_sub(q1.checked_mul(q2)?)?;
        let mut num1 = q2.checked_mul(c2)?.checked_sub(p2.checked_mul(c1)?)?;
        let mut num2 = q1.checked_mul(c1)?.checked_sub(p1.checked_mul(c2)?)?;
        if det == 0 {
            return None;
        }
        if det < 0 {
            det = det.checked_neg()?;
            num1 = num1.checked_neg()?;
            num2 = num2.checked_neg()?;
        }
        if num1 <= 0 || num2 <= 0 {
            return None;
        }
        let g12 = milp_exact::integer::gcd_u128(det.unsigned_abs(), num1.unsigned_abs());
        let g = milp_exact::integer::gcd_u128(g12, num2.unsigned_abs());
        let g_i128 = i128::try_from(g).ok().filter(|&v| v > 0)?;
        (det / g_i128, num1 / g_i128, num2 / g_i128)
    };

    if wb <= 0
        || w1 <= 0
        || w2 <= 0
        || wb > MAX_TRIPLET_WEIGHT
        || w1 > MAX_TRIPLET_WEIGHT
        || w2 > MAX_TRIPLET_WEIGHT
    {
        return None;
    }
    let m1 = (w1 as f64) / (wb as f64);
    let m2 = (w2 as f64) / (wb as f64);
    if !(MIN_TRIPLET_MULT..=MAX_TRIPLET_MULT).contains(&m1)
        || !(MIN_TRIPLET_MULT..=MAX_TRIPLET_MULT).contains(&m2)
    {
        return None;
    }
    Some((wb, w1, w2))
}

fn evaluate_triplet(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    ctx: &TripletPartnerPair<'_>,
    work: &mut u64,
) -> Option<(f64, usize, separate::BaseInequality)> {
    let _ = (ctx.seed_idx, ctx.seed_bins, ctx.p1_idx, ctx.p2_idx);
    let p1 = coeff_of(&ctx.b1.derivation, ctx.v1);
    let q1 = coeff_of(&ctx.b1.derivation, ctx.v2);
    let p2 = coeff_of(&ctx.b2.derivation, ctx.v2);
    let q2 = coeff_of(&ctx.b2.derivation, ctx.v1);
    let (wb, w1, w2) = solve_two_row_weights(ctx.c1, ctx.c2, p1, q1, p2, q2)?;

    let joined_01 = separate::join_validity(ctx.seed.validity, ctx.b1.validity, env.scope.lineage)?;
    let joined_val = separate::join_validity(joined_01, ctx.b2.validity, env.scope.lineage)?;

    let scaled_base = ctx.seed.derivation.scale(wb)?;
    let step1 = scaled_base.plus(&ctx.b1.derivation, w1)?;
    let combined_deriv = step1.plus(&ctx.b2.derivation, w2)?;
    if combined_deriv.is_empty()
        || combined_deriv.len() > MAX_AGGR_DERIV_LEN
        || coeff_of(&combined_deriv, ctx.v1) != 0
        || coeff_of(&combined_deriv, ctx.v2) != 0
    {
        return None;
    }

    *work = work.saturating_add(u64::try_from(combined_deriv.len()).unwrap_or(1));
    let mut rows = Vec::with_capacity(ctx.seed.rows.len() + ctx.b1.rows.len() + ctx.b2.rows.len());
    for &(rp, w) in &ctx.seed.rows {
        rows.push((rp, w.checked_mul(wb)?));
    }
    for &(rp, w) in &ctx.b1.rows {
        rows.push((rp, w.checked_mul(w1)?));
    }
    for &(rp, w) in &ctx.b2.rows {
        rows.push((rp, w.checked_mul(w2)?));
    }

    let cand_base = separate::BaseInequality {
        derivation: combined_deriv,
        rows,
        validity: joined_val,
    };
    let (eff_sq, bad_after) = score_aggregated_candidate(env, bases, &cand_base);
    Some((eff_sq, bad_after, cand_base))
}

fn score_aggregated_candidate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    cand: &separate::BaseInequality,
) -> (f64, usize) {
    let mut bad_cont = 0_usize;
    for (col, coeff) in cand.derivation.terms() {
        if env
            .model
            .problem
            .columns()
            .get(col)
            .is_some_and(|c| c.integrality() == model_col::Integrality::Continuous)
        {
            let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
            if continuous_penalty(env, col, coeff, val).is_some() {
                bad_cont = bad_cont.saturating_add(1);
            }
        }
    }
    let best_eff_sq =
        MirTransformed::from_base_with_mode(env, bases, cand, PremiseMode::SteeringOnly)
            .and_then(|t| {
                let st = MirSteering::from_transformed(&t, env.relaxation.point)?;
                let scored =
                    select_divisor_steering(&t, &st, AGGR_SCORE_DIVISORS, &AGGR_SCORE_SCALES);
                scored.first().map(|&(eff_sq, _, _)| eff_sq)
            })
            .unwrap_or(0.0);

    (best_eff_sq, bad_cont)
}

fn aggregate_seed(
    env: &separate::SeparationEnv<'_>,
    seed: &separate::BaseInequality,
    bases: &[separate::BaseInequality],
    index: &BTreeMap<model_col::Id, PartnerBuckets>,
    work: &mut u64,
) -> Option<separate::BaseInequality> {
    let mut current = seed.clone();
    let mut used = Vec::new();
    let mut best_overall: Option<(f64, separate::BaseInequality)> = None;

    for _step in 0..MAX_AGGR_STEPS {
        if *work >= env.control.budget || env.is_cancelled() {
            break;
        }
        let mut targets: Vec<(bool, f64, model_col::Id, i128)> = Vec::new();
        for (col, coeff) in current.derivation.terms() {
            if !env
                .model
                .problem
                .columns()
                .get(col)
                .is_some_and(|c| c.integrality() == model_col::Integrality::Continuous)
            {
                continue;
            }
            let Some(bucket) = index.get(&col) else {
                continue;
            };
            let partners = if coeff >= 0 { &bucket.neg } else { &bucket.pos };
            if partners.is_empty() {
                continue;
            }
            let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
            if let Some((is_unbounded, score)) = continuous_penalty(env, col, coeff, val) {
                targets.push((is_unbounded, score, col, coeff));
            }
        }
        targets.sort_by(|l, r| {
            r.0.cmp(&l.0)
                .then_with(|| r.1.total_cmp(&l.1))
                .then_with(|| r.3.abs().cmp(&l.3.abs()))
                .then_with(|| l.2.cmp(&r.2))
        });
        targets.truncate(MAX_AGGR_TARGETS);

        let mut best_step: Option<(f64, usize, usize, usize, separate::BaseInequality)> = None;
        for (_, _, col, coeff) in targets {
            let Some(bucket) = index.get(&col) else {
                continue;
            };
            let candidates = if coeff >= 0 { &bucket.neg } else { &bucket.pos };
            for partner in candidates.iter().take(MAX_AGGR_PARTNERS) {
                if *work >= env.control.budget {
                    break;
                }
                if used.contains(&partner.base_idx) {
                    continue;
                }
                if current.derivation.len().saturating_add(partner.len) > MAX_AGGR_DERIV_LEN {
                    continue;
                }
                let Some(partner_base) = bases.get(partner.base_idx) else {
                    continue;
                };
                let g = milp_exact::integer::gcd_u128(
                    coeff.unsigned_abs(),
                    partner.coeff.unsigned_abs(),
                );
                let Ok(g_i128) = i128::try_from(g) else {
                    continue;
                };
                if g_i128 <= 0 {
                    continue;
                }
                let f_cur = partner.coeff.abs() / g_i128;
                let f_part = coeff.abs() / g_i128;
                if f_cur <= 0 || f_part <= 0 {
                    continue;
                }
                let Some(scaled_cur) = current.derivation.scale(f_cur) else {
                    continue;
                };
                let Some(next_deriv) = scaled_cur.plus(&partner_base.derivation, f_part) else {
                    continue;
                };
                if next_deriv.len() > MAX_AGGR_DERIV_LEN || next_deriv.is_empty() {
                    continue;
                }
                let Some(joined_val) = separate::join_validity(
                    current.validity,
                    partner_base.validity,
                    env.scope.lineage,
                ) else {
                    continue;
                };
                *work = work.saturating_add(u64::try_from(next_deriv.len()).unwrap_or(1));
                let mut next_rows =
                    Vec::with_capacity(current.rows.len() + partner_base.rows.len());
                let mut overflowed = false;
                for &(rp, w) in &current.rows {
                    if let Some(nw) = w.checked_mul(f_cur) {
                        next_rows.push((rp, nw));
                    } else {
                        overflowed = true;
                        break;
                    }
                }
                for &(rp, w) in &partner_base.rows {
                    if let Some(nw) = w.checked_mul(f_part) {
                        next_rows.push((rp, nw));
                    } else {
                        overflowed = true;
                        break;
                    }
                }
                if overflowed {
                    continue;
                }
                let cand_base = separate::BaseInequality {
                    derivation: next_deriv,
                    rows: next_rows,
                    validity: joined_val,
                };
                let (eff_sq, bad_after) = score_aggregated_candidate(env, bases, &cand_base);
                let cand_len = cand_base.derivation.len();
                let replace = best_step
                    .as_ref()
                    .is_none_or(|&(b_eff, b_bad, b_len, b_idx, _)| {
                        eff_sq.total_cmp(&b_eff) == Ordering::Greater
                            || (eff_sq.total_cmp(&b_eff) == Ordering::Equal
                                && (bad_after < b_bad
                                    || (bad_after == b_bad
                                        && (cand_len < b_len
                                            || (cand_len == b_len && partner.base_idx < b_idx)))))
                    });
                if replace {
                    best_step = Some((eff_sq, bad_after, cand_len, partner.base_idx, cand_base));
                }
            }
        }

        let Some((step_eff, _, _, partner_idx, next)) = best_step else {
            break;
        };
        used.push(partner_idx);
        if step_eff > 0.0
            && best_overall
                .as_ref()
                .is_none_or(|&(b_eff, _)| step_eff > b_eff)
        {
            best_overall = Some((step_eff, next.clone()));
        }
        current = next;
    }

    best_overall.map(|(_, best)| best)
}

fn continuous_penalty(
    env: &separate::SeparationEnv<'_>,
    col: model_col::Id,
    coeff: i128,
    val: f64,
) -> Option<(bool, f64)> {
    let sides = env.relaxation.col_sides.get(col.slot())?;
    let (lo, hi) = (sides.exact_lower(), sides.exact_upper());
    let has_vub = env
        .model
        .structure
        .vubs
        .of(col, env.scope.level, env.scope.lineage)
        .is_some();
    if lo.is_none() && hi.is_none() && !has_vub {
        return Some((true, 100.0 + (coeff.abs() as f64)));
    }
    let dist_lo = lo.map_or(f64::INFINITY, |l| (val - (l as f64)).max(0.0));
    let dist_hi = hi.map_or(f64::INFINITY, |u| ((u as f64) - val).max(0.0));
    let min_dist = dist_lo.min(dist_hi);
    (min_dist > BOUND_DIST_EPS).then_some((false, min_dist))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::domain;
    use milp_core::model::{builder, column, level, row};
    use milp_core::space::{node as space_node, validity};
    use milp_lp::node::view as lp_view;
    use milp_lp::structure::{self, tables};

    use crate::{cut, separate};

    #[test]
    fn mir_attaches_vub_row_premise_and_joins_node_validity() {
        // Base row: 2*y + x <= 2 (coeff > 0 on x -> VUB SlackOrigin::Vub),
        // where x <= 2*y (r0) with global y in [0, 5] integer, locally tightened y in [0, 1],
        // and global x in [-10, 10] continuous, locally tightened x in [0, 10].
        // Wait: use 2*z + x <= 3, z binary global, x <= 2*y (r0, y local [0, 1]).
        let mut pb = builder::Builder::new();
        let y = pb
            .add_column(column::Column::bounded(0, 5, column::Integrality::Integer).unwrap())
            .unwrap();
        let x = pb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let z = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let r0 = pb
            .add_row(row::Row::at_most(
                vec![(x, 1), (y, -2)],
                0,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let r1 = pb
            .add_row(row::Row::at_most(
                vec![(z, 2), (x, 1)],
                3,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
        let prob = Arc::new(pb.build());
        let mut stores = structure::Structure::new();
        stores
            .vubs
            .insert(tables::VubEntry::new(x, y, 2, 0, prob.validity()));

        let bin_sides = lp_view::BoundSides::new(
            domain::Bounds::new(0, 1).unwrap(),
            lp_view::SideAuthority::Exact,
            lp_view::SideAuthority::Exact,
        );
        let x_sides = lp_view::BoundSides::new(
            domain::Bounds::new(0, 10).unwrap(),
            lp_view::SideAuthority::Exact,
            lp_view::SideAuthority::Exact,
        );
        let col_sides = vec![bin_sides, x_sides, bin_sides];
        let r0_sides = lp_view::BoundSides::new(
            domain::Bounds::new(-domain::BOUND_LIMIT, 0).unwrap(),
            lp_view::SideAuthority::Steering,
            lp_view::SideAuthority::Exact,
        );
        let r1_sides = lp_view::BoundSides::new(
            domain::Bounds::new(-domain::BOUND_LIMIT, 3).unwrap(),
            lp_view::SideAuthority::Steering,
            lp_view::SideAuthority::Exact,
        );
        let row_sides = vec![r0_sides, r1_sides];
        // Fractional point: y=0.5, x=0.5, z=1.25? No: y=0.5, x=0.9 (slack 0.1 < bound_room 0.9), z=1.05? No z in [0,1]: y=0.5, x=0.9, z=1.0.
        // Wait: 2*z + x = 2 + 0.9 <= 3; substituted: 2*z + 2*y <= 3 => div 2 => z + y <= 1, at z=1, y=0.5: 1.5 > 1!
        let point = [0.5_f64, 0.9_f64, 1.0_f64];

        let node_scope = validity::Validity::below(space_node::NodeId::new(0, 3));
        let root_lin = space_node::Lineage::root(space_node::NodeId::new(0, 0));
        let lin = space_node::Lineage::below(&root_lin, space_node::NodeId::new(0, 3));
        let mut scope = separate::SeparationScope::root(node_scope, level::Id::new(0));
        scope.lineage = Some(&lin);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            scope,
        );
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let r1_only: Vec<_> = bases
            .into_iter()
            .filter(|b| {
                b.rows.iter().any(
                    |(p, _)| matches!(p, cut::RowPremise::Problem { row: rid, .. } if *rid == r1),
                )
            })
            .collect();
        let res = separate::mir::separate(&env, &r1_only);
        assert!(!res.cuts.is_empty(), "expected MIR cut using VUB");
        for c in &res.cuts {
            assert_eq!(c.proof().validity(), node_scope);
            let comb = c.proof().as_combined().expect("combined proof");
            assert!(
                comb.rows.iter().any(|(p, _)| {
                    matches!(p, cut::RowPremise::Problem { row: rid, .. } if *rid == r0)
                }),
                "MIR VUB cut must record VUB row premise r0: {:?}",
                comb.rows
            );
            assert!(
                !comb.columns.iter().any(|(p, _)| p.value == i64::MAX),
                "MIR VUB cut must not contain bogus i64::MAX column premise: {:?}",
                comb.columns
            );
            assert!(
                comb.columns
                    .iter()
                    .any(|(p, _)| p.column == y && p.side == domain::Side::Upper && p.value == 1),
                "expected local binary Upper(1) premise on y: {:?}",
                comb.columns
            );
        }
    }

    #[test]
    fn mir_f0_rescue_and_full_greedy_complementation_find_cut_beyond_8_vars() {
        // 2*sum_{i=0..9} x_i + z <= 10 at x_0..x_8 = 0.528 (Upper(1)), x_9 = 0.003 (Lower(0)),
        // z = 0.49 (Lower(0)). Without rescue, b_tilde = -8 (f_0 = 0 for divisor 2).
        // Flipping z yields b_tilde = -9 (f_0 = 0.5) and separates sum x_i + z <= 5.
        let mut pb2 = builder::Builder::new();
        let mut xs2 = Vec::new();
        for _ in 0..10 {
            xs2.push(pb2.add_column(column::Column::binary().unwrap()).unwrap());
        }
        let z2 = pb2.add_column(column::Column::binary().unwrap()).unwrap();
        let mut terms2: Vec<(column::Id, i64)> = xs2.iter().map(|&c| (c, 2)).collect();
        terms2.push((z2, 1));
        pb2.add_row(row::Row::at_most(
            terms2,
            10,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let prob2 = Arc::new(pb2.build());
        let stores = structure::Structure::new();
        let bin_sides = lp_view::BoundSides::new(
            domain::Bounds::new(0, 1).unwrap(),
            lp_view::SideAuthority::Exact,
            lp_view::SideAuthority::Exact,
        );
        let col_sides = vec![bin_sides; 11];
        let row_sides2 = vec![lp_view::BoundSides::new(
            domain::Bounds::new(-domain::BOUND_LIMIT, 10).unwrap(),
            lp_view::SideAuthority::Steering,
            lp_view::SideAuthority::Exact,
        )];
        let mut pt = vec![0.528_f64; 9];
        pt.push(0.003_f64);
        pt.push(0.49_f64);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob2, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides2, &pt),
            separate::SeparationScope::root(prob2.validity(), level::Id::new(0)),
        );
        let bases = separate::collect_base_inequalities(&prob2, &row_sides2, prob2.validity());
        let res = separate::mir::separate(&env, &bases);
        assert!(
            !res.cuts.is_empty(),
            "expected f0-rescue to separate sum x_i + z <= 5 when initial b_tilde is even"
        );
        for c in &res.cuts {
            assert!(c.efficacy(&pt) >= super::MIN_EFFICACY);
            // Verify feasibility on all {0,1}^11 points satisfying 2*sum(x)+z <= 10.
            let mut feasible_pt = vec![0_i128; 11];
            for k in 0..=10 {
                feasible_pt.fill(0);
                for slot in feasible_pt.iter_mut().take(k.min(10)) {
                    *slot = 1;
                }
                if 2 * k <= 10 {
                    assert!(c.satisfies_exact(&feasible_pt));
                }
                if 2 * k < 10 {
                    if let Some(slot) = feasible_pt.get_mut(10) {
                        *slot = 1;
                    }
                    assert!(c.satisfies_exact(&feasible_pt));
                }
            }
        }
    }

    #[test]
    fn mir_repairs_excessive_dynamism_and_preserves_feasible_points() {
        // 4_000_002*x0 + 4_000_002*x1 - s <= 6_000_003 (s in [0, 10]) yields raw MIR dynamism > 2M;
        // exact tiny-term bound substitution + power-of-two coarsening repairs dynamism <= MAX_DYNAMISM.
        let mut pb = builder::Builder::new();
        let x0 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let x1 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let s = pb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x0, 4_000_002), (x1, 4_000_002), (s, -1)],
            6_000_003,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let prob = Arc::new(pb.build());
        let stores = structure::Structure::new();
        let bin_sides = lp_view::BoundSides::new(
            domain::Bounds::new(0, 1).unwrap(),
            lp_view::SideAuthority::Exact,
            lp_view::SideAuthority::Exact,
        );
        let s_sides = lp_view::BoundSides::new(
            domain::Bounds::new(0, 10).unwrap(),
            lp_view::SideAuthority::Exact,
            lp_view::SideAuthority::Exact,
        );
        let col_sides = vec![bin_sides, bin_sides, s_sides];
        let row_sides = vec![lp_view::BoundSides::new(
            domain::Bounds::new(-domain::BOUND_LIMIT, 6_000_003).unwrap(),
            lp_view::SideAuthority::Steering,
            lp_view::SideAuthority::Exact,
        )];
        // x0 = 0.8, x1 = 0.7, s = 0.0 -> 4_000_002 * 1.5 = 6_000_003 <= 6_000_003!
        let pt = [0.8_f64, 0.7_f64, 0.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &pt),
            separate::SeparationScope::root(prob.validity(), level::Id::new(0)),
        );
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let res = separate::mir::separate(&env, &bases);
        assert!(
            !res.cuts.is_empty(),
            "expected dynamism repair to rescue high-dynamism MIR cut"
        );
        for c in &res.cuts {
            assert!(c.dynamism().is_some_and(|d| d <= super::MAX_DYNAMISM));
            assert!(c.efficacy(&pt) >= super::MIN_EFFICACY);
            for [x0, x1, x2] in [[0_i128, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 3_000_000]] {
                if 4_000_002 * x0 + 4_000_002 * x1 - x2 <= 6_000_003 && x2 <= 10 {
                    let pt_i = [x0, x1, x2];
                    assert!(c.satisfies_exact(&pt_i));
                }
            }
        }
    }

    #[test]
    fn mir_aggregation_scores_partner_scale_pairs_for_stronger_cut() {
        // Seed r0: 2*x - 2*s <= 0 (s = 0.5 > BOUND_DIST_EPS).
        // Partner r1 (len 2): 2*y + 2*s <= 2 gives unviolated 2*x + 2*y <= 2.
        // Partner r2 (len 3): 2*y + 2*z + 4*s <= 3 gives 4*x + 2*y + 2*z <= 3 -> violated 2*x + y + z <= 1.
        let mut pb = builder::Builder::new();
        let x = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let y = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let z = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let s = pb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let r0 = pb
            .add_row(row::Row::at_most(
                vec![(x, 2), (s, -2)],
                0,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let _r1 = pb
            .add_row(row::Row::at_most(
                vec![(y, 2), (s, 2)],
                2,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
        let _r2 = pb
            .add_row(row::Row::at_most(
                vec![(y, 2), (z, 2), (s, 4)],
                3,
                row::Origin::Model(row::Tag::new(2)),
            ))
            .unwrap();
        let prob = Arc::new(pb.build());
        let stores = structure::Structure::new();
        let bin_sides = lp_view::BoundSides::new(
            domain::Bounds::new(0, 1).unwrap(),
            lp_view::SideAuthority::Exact,
            lp_view::SideAuthority::Exact,
        );
        let s_sides = lp_view::BoundSides::new(
            domain::Bounds::new(0, 10).unwrap(),
            lp_view::SideAuthority::Exact,
            lp_view::SideAuthority::Exact,
        );
        let col_sides = vec![bin_sides, bin_sides, bin_sides, s_sides];
        let row_sides = vec![
            lp_view::BoundSides::new(
                domain::Bounds::new(-domain::BOUND_LIMIT, 0).unwrap(),
                lp_view::SideAuthority::Steering,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(-domain::BOUND_LIMIT, 2).unwrap(),
                lp_view::SideAuthority::Steering,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(-domain::BOUND_LIMIT, 3).unwrap(),
                lp_view::SideAuthority::Steering,
                lp_view::SideAuthority::Exact,
            ),
        ];
        let pt = [0.5_f64, 0.5_f64, 0.0_f64, 0.5_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &pt),
            separate::SeparationScope::root(prob.validity(), level::Id::new(0)),
        );
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let res = separate::mir::separate(&env, &bases);
        assert!(
            !res.cuts.is_empty(),
            "expected scored aggregation with partner r2 to find violated cut"
        );
        assert!(
            res.cuts.iter().any(|c| {
                c.efficacy(&pt) >= super::MIN_EFFICACY
                    && c.proof()
                        .as_combined()
                        .is_some_and(|comb| comb.rows.iter().any(|(p, _)| matches!(p, cut::RowPremise::Problem { row, .. } if *row == r0)))
            }),
            "expected aggregated cut using r0 + r2"
        );
    }

    #[test]
    fn mir_three_row_complementarity_triplet_cuts_coupled_binaries() {
        let mut pb = builder::Builder::new();
        let x = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let v1 = pb
            .add_column(column::Column::bounded(0, 100, column::Integrality::Continuous).unwrap())
            .unwrap();
        let v2 = pb
            .add_column(column::Column::bounded(0, 100, column::Integrality::Continuous).unwrap())
            .unwrap();

        let r0 = pb
            .add_row(row::Row::at_least(
                vec![(v1, 1), (v2, 1)],
                3,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let r1 = pb
            .add_row(row::Row::at_most(
                vec![(x, -5), (v1, 2), (v2, 1)],
                2,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
        let r2 = pb
            .add_row(row::Row::at_most(
                vec![(x, -5), (v1, 1), (v2, 2)],
                2,
                row::Origin::Model(row::Tag::new(2)),
            ))
            .unwrap();

        let prob = Arc::new(pb.build());
        let stores = structure::Structure::new();
        let col_sides = vec![
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 1).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 100).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 100).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            ),
        ];
        let row_sides = vec![
            lp_view::BoundSides::new(
                domain::Bounds::new(3, domain::BOUND_LIMIT).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Steering,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(-domain::BOUND_LIMIT, 2).unwrap(),
                lp_view::SideAuthority::Steering,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(-domain::BOUND_LIMIT, 2).unwrap(),
                lp_view::SideAuthority::Steering,
                lp_view::SideAuthority::Exact,
            ),
        ];
        let pt = [0.5_f64, 1.5_f64, 1.5_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &pt),
            separate::SeparationScope::root(prob.validity(), level::Id::new(0)),
        );
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let res = separate::mir::separate(&env, &bases);
        assert!(
            res.cuts.iter().any(|c| {
                c.efficacy(&pt) > 0.1
                    && c.proof().as_combined().is_some_and(|comb| {
                        let has_row = |target| {
                            comb.rows.iter().any(
                                |(p, _)| matches!(p, cut::RowPremise::Problem { row, .. } if *row == target),
                            )
                        };
                        has_row(r0) && has_row(r1) && has_row(r2)
                    })
            }),
            "expected 3-row complementarity cut using r0 + r1 + r2, got: {:?}",
            res.cuts
        );
    }
}
