//! Floating-point MIR steering, divisor candidate enumeration, and complementation scoring.

use std::collections::BTreeSet;

use milp_core::problem::column;
use milp_core::util;

use super::transform;
use crate::env as separate;
use crate::exact;

#[derive(Clone, Copy, Debug)]
pub(super) struct SteeringInt {
    pub(super) col: column::Id,
    pub(super) s_coeff: i128,
    pub(super) x_tilde: f64,
    span: i128,
    pub(super) range: Option<f64>,
    midpoint_dist: f64,
    pub(super) is_interior: bool,
    pub(super) complementable: bool,
}

#[derive(Clone, Debug)]
pub(super) struct MirSteering {
    pub(super) ints: Vec<SteeringInt>,
    pub(super) b_tilde: i128,
    sigma: f64,
    slack_norm_sq: f64,
}

impl MirSteering {
    pub(super) fn from_transformed(
        transformed: &transform::MirTransformed,
        point: &[f64],
    ) -> Option<Self> {
        let mut sigma = 0.0_f64;
        let mut slack_norm_sq = 0.0_f64;
        for &(s_coeff, origin) in &transformed.slacks {
            let s_val = match origin {
                transform::SlackOrigin::Bound { col, shift } => {
                    let val = point.get(col.slot()).copied().unwrap_or(0.0);
                    match shift {
                        exact::Shift::Lower(lo) => (val - (lo as f64)).max(0.0),
                        exact::Shift::Upper(hi) => ((hi as f64) - val).max(0.0),
                    }
                }
                transform::SlackOrigin::Vub { col, vub } => {
                    let x_val = point.get(col.slot()).copied().unwrap_or(0.0);
                    let y_val = point.get(vub.binary.slot()).copied().unwrap_or(0.0);
                    ((vub.factor as f64) * y_val + (vub.offset as f64) - x_val).max(0.0)
                }
                transform::SlackOrigin::Vlb { col, vlb } => {
                    let x_val = point.get(col.slot()).copied().unwrap_or(0.0);
                    let y_val = point.get(vlb.binary.slot()).copied().unwrap_or(0.0);
                    (x_val - ((vlb.factor as f64) * y_val + (vlb.offset as f64))).max(0.0)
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
                is_interior: v.interior(1e-6),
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

    pub(super) fn evaluate(&self, divisor: i128, rescue_idx: Option<usize>) -> Option<f64> {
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
        if !(super::MIN_F0_FRAC..=1.0 - super::MIN_F0_FRAC).contains(&f_0) {
            return None;
        }
        let rem_comp = divisor.checked_sub(r_0)?;
        let one_minus_f0 = (rem_comp as f64) / delta;
        let q_0 = eff_b_tilde.div_euclid(divisor);

        let mut viol = -(q_0 as f64) - (self.sigma / delta) / one_minus_f0;
        let denom_cont = delta * one_minus_f0;
        let mut norm_sq = self.slack_norm_sq / (denom_cont * denom_cont);
        let rounding = CoeffRounding::new(divisor, r_0, rem_comp as f64);

        for (i, term) in self.ints.iter().enumerate() {
            let (s_coeff, x_tilde) = if Some(i) == rescue_idx {
                (
                    term.s_coeff.checked_neg()?,
                    ((term.span as f64) - term.x_tilde).max(0.0),
                )
            } else {
                (term.s_coeff, term.x_tilde)
            };
            let alpha = rounding.apply(s_coeff);
            norm_sq += alpha * alpha;
            if x_tilde > 0.0 {
                viol += alpha * x_tilde;
            }
        }
        if !viol.is_finite() || !norm_sq.is_finite() || viol <= 0.0 || norm_sq <= 0.0 {
            return None;
        }
        let eff_sq = (viol * viol) / norm_sq;
        (eff_sq.is_finite()
            && eff_sq >= super::MIN_STEERING_EFFICACY * super::MIN_STEERING_EFFICACY)
            .then_some(eff_sq)
    }

    pub(super) fn flip_in_place(&mut self, idx: usize) -> Option<column::Id> {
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

/// Floating-point value of an integer coefficient after rounding by one divisor.
struct CoeffRounding {
    divisor: i128,
    remainder: i128,
    /// `divisor` and `remainder` where both fit.
    narrow: Option<(i64, i64)>,
    rem_comp: f64,
}

impl CoeffRounding {
    /// `divisor` is positive and `remainder` the right-hand side's own, `rem_comp` short of it.
    fn new(divisor: i128, remainder: i128, rem_comp: f64) -> Self {
        Self {
            divisor,
            remainder,
            narrow: i64::try_from(divisor)
                .ok()
                .zip(i64::try_from(remainder).ok()),
            rem_comp,
        }
    }

    fn apply(&self, coeff: i128) -> f64 {
        let (quotient, over) = match (i64::try_from(coeff), self.narrow) {
            (Ok(coeff), Some((divisor, remainder))) => {
                let quotient = coeff.div_euclid(divisor);
                // No smaller than zero and below `divisor`, so neither step leaves `i64`.
                let left = coeff.wrapping_sub(quotient.wrapping_mul(divisor));
                (quotient as f64, (left - remainder) as f64)
            }
            _ => (
                coeff.div_euclid(self.divisor) as f64,
                (coeff.rem_euclid(self.divisor) - self.remainder) as f64,
            ),
        };
        if over > 0.0 {
            quotient + over / self.rem_comp
        } else {
            quotient
        }
    }
}

/// Collects interior positive integer coefficients as candidate MIR divisors sorted descending by
/// coefficient magnitude so large divisors that unify smaller terms are preserved prior to
/// bounded truncation.
pub fn collect_candidate_divisors_from_coeffs(coeffs: &[i128], max_divisors: usize) -> Vec<i128> {
    let mut divisors: Vec<i128> = coeffs.iter().map(|a| a.abs()).filter(|&a| a > 0).collect();
    divisors.sort_unstable_by(|l, r| r.cmp(l));
    divisors.dedup();
    divisors.truncate(max_divisors);

    divisors
}

pub(super) fn collect_candidate_divisors(transformed: &transform::MirTransformed) -> Vec<i128> {
    let mut divisors: Vec<i128> = Vec::new();
    for v in transformed.integers.iter().filter(|v| v.interior(1e-6)) {
        let a = v.coeff.abs();
        if a > 0 {
            divisors.push(a);
            if a > 2 && a % 2 == 0 {
                divisors.push(a / 2);
            }
            if a > 4 && a % 4 == 0 {
                divisors.push(a / 4);
            }
        }
    }
    divisors.sort_unstable_by(|l, r| r.cmp(l));
    divisors.dedup();

    divisors
}

pub(super) fn find_f0_rescue(
    env: &separate::SeparationEnv<'_>,
    steering: &MirSteering,
    divisor: i128,
    rescue_cands: &[usize],
    work: &mut u64,
    budget: u64,
) -> Option<usize> {
    for &idx in rescue_cands {
        if env.is_cancelled() || *work >= budget {
            break;
        }
        *work = work.saturating_add(1);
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
        if (super::RESCUE_AWAY_FRAC..=1.0 - super::RESCUE_AWAY_FRAC).contains(&f_0) {
            return Some(idx);
        }
    }

    None
}

pub(super) fn select_divisor_steering(
    env: &separate::SeparationEnv<'_>,
    transformed: &transform::MirTransformed,
    steering: &MirSteering,
    scales: &[i128],
    work: &mut u64,
    budget: u64,
) -> Vec<(f64, i128, Option<usize>)> {
    let divisors = collect_candidate_divisors(transformed);
    if divisors.is_empty() || *work >= budget || env.is_cancelled() {
        return Vec::new();
    }

    let mut rescue_cands: Vec<(f64, f64, column::Id, usize)> = steering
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
    let rescue_indices: Vec<usize> = rescue_cands.into_iter().map(|(_, _, _, idx)| idx).collect();

    let eval_ops = exact::sweep_ops(steering.ints.len());
    let mut scored: Vec<(f64, i128, Option<usize>)> = Vec::new();
    let mut seen_divisors: BTreeSet<i128> = BTreeSet::new();
    'outer: for d in divisors {
        for &m in scales {
            if env.is_cancelled() || *work >= budget {
                break 'outer;
            }
            let Some(divisor) = d.checked_mul(m) else {
                *work = work.saturating_add(1);
                continue;
            };
            if !seen_divisors.insert(divisor) {
                continue;
            }
            let r_0 = steering.b_tilde.rem_euclid(divisor);
            let f_0 = (r_0 as f64) / (divisor as f64);
            if (super::RESCUE_AWAY_FRAC..=1.0 - super::RESCUE_AWAY_FRAC).contains(&f_0) {
                *work = work.saturating_add(eval_ops);
                if let Some(eff_sq) = steering.evaluate(divisor, None) {
                    scored.push((eff_sq, divisor, None));
                }
                continue;
            }
            if let Some(r_idx) =
                find_f0_rescue(env, steering, divisor, &rescue_indices, work, budget)
            {
                *work = work.saturating_add(eval_ops);
                if let Some(eff_sq) = steering.evaluate(divisor, Some(r_idx)) {
                    scored.push((eff_sq, divisor, Some(r_idx)));
                }
            } else if r_0 != 0 && (super::MIN_F0_FRAC..=1.0 - super::MIN_F0_FRAC).contains(&f_0) {
                *work = work.saturating_add(eval_ops);
                if let Some(eff_sq) = steering.evaluate(divisor, None) {
                    scored.push((eff_sq, divisor, None));
                }
            } else {
                *work = work.saturating_add(1);
            }
        }
    }

    util::sort_by_score_desc(&mut scored, |entry| entry.0, |entry| (entry.1, entry.2));
    scored
}
