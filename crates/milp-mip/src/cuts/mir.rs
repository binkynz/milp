//! Complemented mixed-integer rounding (c-MIR) separation over single-row and aggregated
//! bases.
//!
//! # References
//!
//! - Hugues Marchand, Laurence A. Wolsey (2001). Aggregation and mixed integer rounding to solve
//!   MIPs. Operations Research 49(3):363-371.
//! - George L. Nemhauser, Laurence A. Wolsey (1988). Integer and Combinatorial Optimization.
//!   Wiley, New York.
//! - Kati Wolter (2006). Implementation of Cutting Plane Separators for Mixed Integer Programs.
//!   Diplomarbeit, Technische Universität Berlin.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::domain;
use milp_core::problem::{column, objective};
use milp_core::space::{node as space_node, validity};

use crate::cuts::{cut, exact, mir_aggr, separate};
use crate::kernel::structure;

const RESCUE_AWAY_FRAC: f64 = 0.01;
const MIN_F0_FRAC: f64 = 1e-7;
const COMPLEMENT_IMPROVE_TOL: f64 = 1e-10;
const MIN_EFFICACY: f64 = 1e-4;
const MIN_STEERING_EFFICACY: f64 = 5e-5;
const MAX_DYNAMISM: u128 = 1_000_000;
const DIVISOR_SCALES: [i128; 3] = [1, 2, 4];

#[derive(Clone, Copy, Debug)]
struct MirIntVar {
    col: column::Id,
    lower: Option<i64>,
    upper: Option<i64>,
    coeff: i128,
    shift: exact::Shift,
    val: f64,
}

impl MirIntVar {
    fn new(
        col: column::Id,
        lower: Option<i64>,
        upper: Option<i64>,
        coeff: i128,
        val: f64,
    ) -> Option<Self> {
        let shift = match (lower, upper) {
            (Some(lo), Some(hi)) => exact::Shift::nearer(lo, hi, val),
            (Some(lo), None) => exact::Shift::Lower(lo),
            (None, Some(hi)) => exact::Shift::Upper(hi),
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
            exact::Shift::Lower(lo) => (self.val - (lo as f64)).max(0.0),
            exact::Shift::Upper(hi) => ((hi as f64) - self.val).max(0.0),
        }
    }

    fn complemented(self) -> Option<Self> {
        let shift = match self.shift {
            exact::Shift::Lower(_) => exact::Shift::Upper(self.upper?),
            exact::Shift::Upper(_) => exact::Shift::Lower(self.lower?),
        };
        Some(Self { shift, ..self })
    }
}

#[derive(Clone, Copy, Debug)]
enum SlackOrigin {
    Bound {
        col: column::Id,
        shift: exact::Shift,
    },
    Vub {
        col: column::Id,
        vub: structure::VubEntry,
    },
    Vlb {
        col: column::Id,
        vlb: structure::VubEntry,
    },
}

struct RestoredSlack {
    terms: Vec<(column::Id, i128)>,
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
                let by = coeff.checked_mul(vub.factor)?;
                let neg_x = coeff.checked_neg()?;
                let constant = coeff.checked_mul(vub.offset)?;
                Some(RestoredSlack {
                    terms: vec![(col, neg_x), (vub.binary, by)],
                    constant,
                    premise: None,
                })
            }
            Self::Vlb { col, vlb } => {
                let by = coeff.checked_mul(vlb.factor)?.checked_neg()?;
                let constant = coeff.checked_mul(vlb.offset)?.checked_neg()?;
                Some(RestoredSlack {
                    terms: vec![(col, coeff), (vlb.binary, by)],
                    constant,
                    premise: None,
                })
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct MirTransformed {
    integers: Vec<MirIntVar>,
    slacks: Vec<(i128, SlackOrigin)>,
    row_premises: Vec<(cut::RowPremise, i128)>,
    col_premises: Vec<(cut::ColumnPremise, i128)>,
    upper: i128,
    validity: validity::Validity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PremiseMode {
    Exact,
    SteeringOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VlbUsage {
    Disabled,
    Fallback,
}

enum BaseTransformOutcome {
    Transformed(MirTransformed),
    NeedsVlbRescue,
    Failed,
}

impl BaseTransformOutcome {
    fn into_transformed(self) -> Option<MirTransformed> {
        match self {
            Self::Transformed(transformed) => Some(transformed),
            Self::NeedsVlbRescue | Self::Failed => None,
        }
    }
}

struct ContinuousTerm {
    col: column::Id,
    coeff: i128,
    val: f64,
    bound_room: f64,
}

struct ResolvedVlb {
    entry: structure::VubEntry,
    validity: validity::Validity,
    row_premises: Vec<(cut::RowPremise, i128)>,
    bin_delta: i128,
    off_delta: i128,
}

fn ranked_vlbs_of_col<'a>(
    vlbs: &'a structure::VubTable,
    col: column::Id,
    point: &[f64],
    level: objective::LevelId,
    lineage: Option<&space_node::Lineage>,
) -> Vec<&'a structure::VubEntry> {
    let entries = vlbs.entries_of(col);
    if entries.is_empty() {
        return Vec::new();
    }
    let x_val = point.get(col.slot()).copied().unwrap_or(0.0);
    let mut ranked: Vec<(
        u8,
        f64,
        column::Id,
        u128,
        i128,
        usize,
        &'a structure::VubEntry,
    )> = entries
        .iter()
        .enumerate()
        .filter(|(_, v)| {
            v.variable == col
                && v.binary != col
                && v.factor != 0
                && structure::is_valid_at(v.validity, level, lineage)
        })
        .map(|(idx, v)| {
            let y_val = point.get(v.binary.slot()).copied().unwrap_or(0.0);
            let slack = x_val - ((v.factor as f64) * y_val + (v.offset as f64));
            let (tier, key_slack) = if !slack.is_finite() {
                (2_u8, f64::INFINITY)
            } else if slack < -1e-6 {
                (1_u8, -slack)
            } else {
                (0_u8, slack.max(0.0))
            };
            (
                tier,
                key_slack,
                v.binary,
                v.factor.unsigned_abs(),
                v.offset,
                idx,
                v,
            )
        })
        .collect();

    ranked.sort_by(|l, r| {
        l.0.cmp(&r.0)
            .then_with(|| l.1.total_cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
            .then_with(|| l.3.cmp(&r.3))
            .then_with(|| l.4.cmp(&r.4))
            .then_with(|| l.5.cmp(&r.5))
    });

    ranked.into_iter().map(|entry| entry.6).collect()
}

fn try_resolve_vlb(
    env: &separate::SeparationEnv<'_>,
    term: ContinuousTerm,
    mode: PremiseMode,
    validity: validity::Validity,
) -> Option<ResolvedVlb> {
    let vlbs = env.vlbs()?;
    let candidates = ranked_vlbs_of_col(
        vlbs,
        term.col,
        env.relaxation.point,
        env.scope.level,
        env.scope.lineage,
    );
    for vlb in candidates {
        if !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, vlb.binary) {
            continue;
        }
        let y_val = env
            .relaxation
            .point
            .get(vlb.binary.slot())
            .copied()
            .unwrap_or(0.0);
        // Works uniformly for both `factor > 0` (`y`) and `factor < 0` (`1 - y`).
        let room = term.val - ((vlb.factor as f64) * y_val + (vlb.offset as f64));
        if !room.is_finite() || room < -1e-6 || room.max(0.0) >= term.bound_room {
            continue;
        }
        let Some(next_val) = separate::join_validity(validity, vlb.validity, env.scope.lineage)
        else {
            continue;
        };
        let (Some(bin_delta), Some(off_delta)) = (
            term.coeff.checked_mul(vlb.factor),
            term.coeff.checked_mul(vlb.offset),
        ) else {
            continue;
        };
        if mode == PremiseMode::Exact {
            let Some(abs_coeff) = term.coeff.checked_abs() else {
                continue;
            };
            if let Some((vlb_rows, row_val)) = env.derived_vlb_premise(*vlb)
                && !vlb_rows.is_empty()
            {
                let Some(joined) = separate::join_validity(next_val, row_val, env.scope.lineage)
                else {
                    continue;
                };
                let Some(scaled_rows) = vlb_rows
                    .into_iter()
                    .map(|(rp, w)| abs_coeff.checked_mul(w).map(|sw| (rp, sw)))
                    .collect::<Option<Vec<_>>>()
                else {
                    continue;
                };
                return Some(ResolvedVlb {
                    entry: *vlb,
                    validity: joined,
                    row_premises: scaled_rows,
                    bin_delta,
                    off_delta,
                });
            }
            if !env.is_certified_vipr() {
                return Some(ResolvedVlb {
                    entry: *vlb,
                    validity: next_val,
                    row_premises: Vec::new(),
                    bin_delta,
                    off_delta,
                });
            }
            continue;
        }
        return Some(ResolvedVlb {
            entry: *vlb,
            validity: next_val,
            row_premises: Vec::new(),
            bin_delta,
            off_delta,
        });
    }

    None
}

impl MirTransformed {
    fn from_base_outcome(
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
        base: &separate::BaseInequality,
    ) -> BaseTransformOutcome {
        Self::from_base_with_mode_inner(env, bases, base, PremiseMode::Exact, VlbUsage::Disabled)
    }

    fn from_base_with_vlb(
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
        base: &separate::BaseInequality,
    ) -> Option<Self> {
        Self::from_base_with_mode_inner(env, bases, base, PremiseMode::Exact, VlbUsage::Fallback)
            .into_transformed()
    }

    pub(super) fn from_base_with_mode(
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
        base: &separate::BaseInequality,
        mode: PremiseMode,
    ) -> Option<Self> {
        Self::from_base_with_mode_inner(env, bases, base, mode, VlbUsage::Disabled)
            .into_transformed()
    }

    fn from_base_with_mode_inner(
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
        base: &separate::BaseInequality,
        mode: PremiseMode,
        vlb_usage: VlbUsage,
    ) -> BaseTransformOutcome {
        let mut integers: BTreeMap<column::Id, i128> = BTreeMap::new();
        let mut slacks = Vec::new();
        let mut row_premises = if mode == PremiseMode::Exact {
            base.rows.clone()
        } else {
            Vec::new()
        };
        let mut col_premises = Vec::new();
        let mut upper = base.derivation.upper();
        let Some(mut validity) =
            separate::join_validity(base.validity, env.scope.validity, env.scope.lineage)
        else {
            return BaseTransformOutcome::Failed;
        };

        for (col, coeff) in base.derivation.terms() {
            let Some(info) = env.model.problem.columns().get(col) else {
                return BaseTransformOutcome::Failed;
            };
            let Some(sides) = env.relaxation.col_sides.get(col.slot()) else {
                return BaseTransformOutcome::Failed;
            };
            let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);

            let bound_room = match (sides.exact_lower(), sides.exact_upper()) {
                (Some(lo), Some(hi)) => (val - (lo as f64)).min((hi as f64) - val),
                (Some(lo), None) => val - (lo as f64),
                (None, Some(hi)) => (hi as f64) - val,
                (None, None) => f64::INFINITY,
            };
            let y_candidates = separate::ranked_vubs_of_col(
                env.vubs(),
                col,
                env.relaxation.point,
                env.scope.level,
                env.scope.lineage,
            );
            let mut vub_resolved = None;
            for vub in y_candidates {
                if !separate::is_binary_column(
                    env.model.problem,
                    env.relaxation.col_sides,
                    vub.binary,
                ) {
                    continue;
                }
                let y_val = env
                    .relaxation
                    .point
                    .get(vub.binary.slot())
                    .copied()
                    .unwrap_or(0.0);
                // Works uniformly for both `factor > 0` (`y`) and `factor < 0` (`y_comp = 1 - y`).
                let room = (vub.factor as f64) * y_val + (vub.offset as f64) - val;
                if !room.is_finite() || room < -1e-6 || room >= bound_room {
                    continue;
                }
                let Some(next_val) =
                    separate::join_validity(validity, vub.validity, env.scope.lineage)
                else {
                    continue;
                };
                let (Some(bin_delta), Some(off_delta)) =
                    (coeff.checked_mul(vub.factor), coeff.checked_mul(vub.offset))
                else {
                    continue;
                };
                if mode == PremiseMode::Exact {
                    let Some(abs_coeff) = coeff.checked_abs() else {
                        continue;
                    };
                    if let Some((vub_rows, row_val)) =
                        separate::find_vub_row_premise(env, bases, *vub)
                        && !vub_rows.is_empty()
                    {
                        let Some(joined) =
                            separate::join_validity(next_val, row_val, env.scope.lineage)
                        else {
                            continue;
                        };
                        let Some(scaled_rows) = vub_rows
                            .into_iter()
                            .map(|(rp, w)| abs_coeff.checked_mul(w).map(|sw| (rp, sw)))
                            .collect::<Option<Vec<_>>>()
                        else {
                            continue;
                        };
                        vub_resolved =
                            Some((vub, joined, scaled_rows, Vec::new(), bin_delta, off_delta));
                        break;
                    } else if !env.is_certified_vipr() {
                        let (joined, extra_cols) = match env
                            .derived_vub_implication_premise(*vub)
                            .and_then(|(col_prem, imp_val)| {
                                separate::join_validity(next_val, imp_val, env.scope.lineage)
                                    .map(|joined| (joined, vec![(col_prem, abs_coeff)]))
                            }) {
                            Some(res) => res,
                            None => (next_val, Vec::new()),
                        };
                        vub_resolved =
                            Some((vub, joined, Vec::new(), extra_cols, bin_delta, off_delta));
                        break;
                    }
                    continue;
                } else {
                    vub_resolved =
                        Some((vub, next_val, Vec::new(), Vec::new(), bin_delta, off_delta));
                    break;
                }
            }

            if let Some((vub, joined_val, scaled_rows, extra_cols, bin_delta, off_delta)) =
                vub_resolved
            {
                let Some(next_upper) = upper.checked_sub(off_delta) else {
                    continue;
                };
                if mode == PremiseMode::Exact
                    && !separate::is_global_binary_column(env.model.problem, vub.binary)
                {
                    let Some(abs_coeff) = coeff.checked_abs() else {
                        return BaseTransformOutcome::Failed;
                    };
                    let Some(bin_weight) = abs_coeff.checked_mul(vub.factor.abs()) else {
                        return BaseTransformOutcome::Failed;
                    };
                    separate::push_local_binary_premises(
                        env.model.problem,
                        vub.binary,
                        vub.factor < 0,
                        bin_weight,
                        &mut col_premises,
                    );
                }
                validity = joined_val;
                if mode == PremiseMode::Exact {
                    row_premises.extend(scaled_rows);
                    col_premises.extend(extra_cols);
                }
                let binary_entry = integers.entry(vub.binary).or_insert(0);
                let Some(sum_bin) = binary_entry.checked_add(bin_delta) else {
                    return BaseTransformOutcome::Failed;
                };
                *binary_entry = sum_bin;
                upper = next_upper;
                if coeff > 0 {
                    slacks.push((-coeff, SlackOrigin::Vub { col, vub: *vub }));
                }
                continue;
            }

            if vlb_usage == VlbUsage::Fallback
                && info.integrality() == column::Integrality::Continuous
                && let Some(resolved) = try_resolve_vlb(
                    env,
                    ContinuousTerm {
                        col,
                        coeff,
                        val,
                        bound_room,
                    },
                    mode,
                    validity,
                )
            {
                let Some(next_upper) = upper.checked_sub(resolved.off_delta) else {
                    return BaseTransformOutcome::Failed;
                };
                if mode == PremiseMode::Exact
                    && !separate::is_global_binary_column(env.model.problem, resolved.entry.binary)
                {
                    let Some(abs_coeff) = coeff.checked_abs() else {
                        return BaseTransformOutcome::Failed;
                    };
                    let Some(bin_weight) = abs_coeff.checked_mul(resolved.entry.factor.abs())
                    else {
                        return BaseTransformOutcome::Failed;
                    };
                    separate::push_local_binary_premises(
                        env.model.problem,
                        resolved.entry.binary,
                        resolved.entry.factor < 0,
                        bin_weight,
                        &mut col_premises,
                    );
                }
                validity = resolved.validity;
                if mode == PremiseMode::Exact {
                    row_premises.extend(resolved.row_premises);
                }
                let binary_entry = integers.entry(resolved.entry.binary).or_insert(0);
                let Some(sum_bin) = binary_entry.checked_add(resolved.bin_delta) else {
                    return BaseTransformOutcome::Failed;
                };
                *binary_entry = sum_bin;
                upper = next_upper;
                if coeff < 0 {
                    slacks.push((
                        coeff,
                        SlackOrigin::Vlb {
                            col,
                            vlb: resolved.entry,
                        },
                    ));
                }
                continue;
            }

            match info.integrality() {
                column::Integrality::Integer => {
                    let entry = integers.entry(col).or_insert(0);
                    let Some(sum_int) = entry.checked_add(coeff) else {
                        return BaseTransformOutcome::Failed;
                    };
                    *entry = sum_int;
                }
                column::Integrality::Continuous => {
                    let shift = match (sides.exact_lower(), sides.exact_upper()) {
                        (Some(lo), Some(hi)) => exact::Shift::nearer(lo, hi, val),
                        (Some(lo), None) => exact::Shift::Lower(lo),
                        (None, Some(hi)) => exact::Shift::Upper(hi),
                        (None, None) => {
                            if vlb_usage == VlbUsage::Disabled
                                && env
                                    .vlbs()
                                    .is_some_and(|vlbs| !vlbs.entries_of(col).is_empty())
                            {
                                return BaseTransformOutcome::NeedsVlbRescue;
                            }
                            return BaseTransformOutcome::Failed;
                        }
                    };
                    let Some((shifted, constant)) = shift.apply(coeff) else {
                        return BaseTransformOutcome::Failed;
                    };
                    let Some(next_upper) = upper.checked_sub(constant) else {
                        return BaseTransformOutcome::Failed;
                    };
                    upper = next_upper;
                    if shifted < 0 {
                        slacks.push((shifted, SlackOrigin::Bound { col, shift }));
                    } else if shifted > 0 && mode == PremiseMode::Exact {
                        col_premises.push((shift.premise(col), shifted));
                    }
                }
            }
        }

        let Some(int_vars) = integers
            .into_iter()
            .filter(|&(_, c)| c != 0)
            .map(|(col, coeff)| {
                let sides = env.relaxation.col_sides.get(col.slot())?;
                let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
                MirIntVar::new(col, sides.exact_lower(), sides.exact_upper(), coeff, val)
            })
            .collect::<Option<Vec<_>>>()
        else {
            return BaseTransformOutcome::Failed;
        };

        if int_vars.is_empty() {
            if vlb_usage == VlbUsage::Disabled
                && env.vlbs().is_some_and(|vlbs| {
                    base.derivation
                        .terms()
                        .any(|(c, _)| !vlbs.entries_of(c).is_empty())
                })
            {
                return BaseTransformOutcome::NeedsVlbRescue;
            }
            return BaseTransformOutcome::Failed;
        }

        BaseTransformOutcome::Transformed(Self {
            integers: int_vars,
            slacks,
            row_premises,
            col_premises,
            upper,
            validity,
        })
    }

    fn complemented_cols(&self, targets: &BTreeSet<column::Id>) -> Option<Self> {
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
        work: &mut u64,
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
                exact::Shift::Lower(lo) => (domain::Side::Lower, lo),
                exact::Shift::Upper(hi) => (domain::Side::Upper, hi),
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

        // Slack restoration plus the sort-merge canonicalisation of the restored terms, the
        // premise lists copied into the proof, and one finalisation sweep of the result.
        *work = work
            .saturating_add(exact::merge_ops(restored_terms.len()))
            .saturating_add(
                u64::try_from(self.row_premises.len().saturating_add(col_premises.len()))
                    .unwrap_or(u64::MAX),
            );
        let deriv = exact::Derivation::new(restored_terms, final_upper)?;
        let finalize_ops = u64::try_from(deriv.len()).unwrap_or(u64::MAX);
        *work = work.saturating_add(finalize_ops);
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

        if let Some((repaired_deriv, extra_col_premises)) =
            deriv.relax_tiny_terms(env.relaxation.col_sides, MAX_DYNAMISM)
        {
            *work = work
                .saturating_add(exact::merge_ops(repaired_deriv.len()))
                .saturating_add(u64::try_from(repaired_deriv.len()).unwrap_or(u64::MAX));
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

        *work = work.saturating_add(finalize_ops);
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
    col: column::Id,
    s_coeff: i128,
    x_tilde: f64,
    span: i128,
    range: Option<f64>,
    midpoint_dist: f64,
    is_interior: bool,
    complementable: bool,
}

#[derive(Clone, Debug)]
pub(super) struct MirSteering {
    ints: Vec<SteeringInt>,
    b_tilde: i128,
    sigma: f64,
    slack_norm_sq: f64,
}

impl MirSteering {
    pub(super) fn from_transformed(transformed: &MirTransformed, point: &[f64]) -> Option<Self> {
        let mut sigma = 0.0_f64;
        let mut slack_norm_sq = 0.0_f64;
        for &(s_coeff, origin) in &transformed.slacks {
            let s_val = match origin {
                SlackOrigin::Bound { col, shift } => {
                    let val = point.get(col.slot()).copied().unwrap_or(0.0);
                    match shift {
                        exact::Shift::Lower(lo) => (val - (lo as f64)).max(0.0),
                        exact::Shift::Upper(hi) => ((hi as f64) - val).max(0.0),
                    }
                }
                SlackOrigin::Vub { col, vub } => {
                    let x_val = point.get(col.slot()).copied().unwrap_or(0.0);
                    let y_val = point.get(vub.binary.slot()).copied().unwrap_or(0.0);
                    ((vub.factor as f64) * y_val + (vub.offset as f64) - x_val).max(0.0)
                }
                SlackOrigin::Vlb { col, vlb } => {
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

    fn flip_in_place(&mut self, idx: usize) -> Option<column::Id> {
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

fn process_base_row(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    base: &separate::BaseInequality,
    work: &mut u64,
    budget: u64,
    cuts: &mut Vec<cut::Cut>,
) {
    let base_len = u64::try_from(base.derivation.len()).unwrap_or(0).max(1);
    *work = work.saturating_add(base_len);
    match MirTransformed::from_base_outcome(env, bases, base) {
        BaseTransformOutcome::Transformed(transformed) => {
            *work = work.saturating_add(base_len.saturating_mul(5));
            if let Some(cut) = separate_transformed(env, bases, &transformed, work, budget) {
                cuts.push(cut);
            }
        }
        BaseTransformOutcome::NeedsVlbRescue => {
            if *work >= budget {
                return;
            }
            *work = work.saturating_add(base_len);
            if let Some(transformed) = MirTransformed::from_base_with_vlb(env, bases, base) {
                *work = work.saturating_add(base_len.saturating_mul(5));
                if let Some(cut) = separate_transformed(env, bases, &transformed, work, budget) {
                    cuts.push(cut);
                }
            }
        }
        BaseTransformOutcome::Failed => {}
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
    let mut local_derived: Option<separate::DerivedVubIndex> = None;
    if env.vlbs().is_none() {
        let Some(mut built) = separate::DerivedVubIndex::from_bases_budgeted(
            env.model.problem,
            env.relaxation.col_sides,
            env.scope,
            bases,
            separate::DerivedWorkMeter::new(env.control.budget, &mut work, env.control.cancel),
        ) else {
            return separate::SeparationResult::cancelled(Vec::new(), work);
        };
        if built
            .merge_vub_table_budgeted(
                env.model.problem,
                &env.model.structure.vubs,
                env.control.budget,
                &mut work,
                env.control.cancel,
            )
            .is_none()
        {
            return separate::SeparationResult::cancelled(Vec::new(), work);
        }
        if !env.is_certified_vipr()
            && !env.model.structure.implications.edges().is_empty()
            && built
                .seed_implications(
                    env.model,
                    env.relaxation.col_sides,
                    env.scope,
                    separate::DerivedWorkMeter::new(
                        env.control.budget,
                        &mut work,
                        env.control.cancel,
                    ),
                )
                .is_none()
        {
            return separate::SeparationResult::cancelled(Vec::new(), work);
        }
        local_derived = Some(built);
    }
    let eff_env = match local_derived.as_ref() {
        Some(vubs) => env.with_derived_vubs(vubs),
        None => *env,
    };
    let env = &eff_env;
    let mut cuts = Vec::new();

    let aggr_on = env.control.settings.mir.aggregation.is_on() && env.control.budget > 0;
    // Reserve budget for continuous-variable aggregation when enabled so dense pure-continuous
    // constraint prefixes never starve aggregated c-MIR generation.
    let direct_budget = if aggr_on {
        env.control
            .budget
            .saturating_mul(3)
            .checked_div(5)
            .unwrap_or(env.control.budget)
            .max(1)
    } else {
        env.control.budget
    };

    for base in bases {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= direct_budget {
            break;
        }
        process_base_row(env, bases, base, &mut work, direct_budget, &mut cuts);
        if work >= direct_budget {
            break;
        }
    }

    if aggr_on && work < env.control.budget && !env.is_cancelled() {
        let aggregated = mir_aggr::collect_aggregated_bases(env, bases, &mut work);
        for base in &aggregated {
            if env.is_cancelled() {
                return separate::SeparationResult::cancelled(cuts, work);
            }
            if work >= env.control.budget {
                break;
            }
            process_base_row(env, bases, base, &mut work, env.control.budget, &mut cuts);
        }
    }

    separate::SeparationResult::completed(cuts, work)
}

/// Collects interior positive integer coefficients as candidate MIR divisors sorted descending by
/// coefficient magnitude so large divisors that unify smaller terms are preserved prior to
/// bounded truncation.
#[must_use]
pub fn collect_candidate_divisors_from_coeffs(coeffs: &[i128], max_divisors: usize) -> Vec<i128> {
    let mut divisors: Vec<i128> = coeffs.iter().map(|a| a.abs()).filter(|&a| a > 0).collect();
    divisors.sort_unstable_by(|l, r| r.cmp(l));
    divisors.dedup();
    divisors.truncate(max_divisors);

    divisors
}

fn collect_candidate_divisors(transformed: &MirTransformed) -> Vec<i128> {
    let mut divisors: Vec<i128> = Vec::new();
    for v in transformed.integers.iter().filter(|v| v.interior()) {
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

fn find_f0_rescue(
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
        if (RESCUE_AWAY_FRAC..=1.0 - RESCUE_AWAY_FRAC).contains(&f_0) {
            return Some(idx);
        }
    }

    None
}

pub(super) fn select_divisor_steering(
    env: &separate::SeparationEnv<'_>,
    transformed: &MirTransformed,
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

    let eval_ops = u64::try_from(steering.ints.len().div_ceil(4).max(1)).unwrap_or(1);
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
            if (RESCUE_AWAY_FRAC..=1.0 - RESCUE_AWAY_FRAC).contains(&f_0) {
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
            } else if r_0 != 0 && (MIN_F0_FRAC..=1.0 - MIN_F0_FRAC).contains(&f_0) {
                *work = work.saturating_add(eval_ops);
                if let Some(eff_sq) = steering.evaluate(divisor, None) {
                    scored.push((eff_sq, divisor, None));
                }
            } else {
                *work = work.saturating_add(1);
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

fn separate_transformed(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    transformed: &MirTransformed,
    work: &mut u64,
    budget: u64,
) -> Option<cut::Cut> {
    let mut steering = MirSteering::from_transformed(transformed, env.relaxation.point)?;
    if transformed.slacks.is_empty()
        && let [only] = steering.ints.as_slice()
        && let Some(abs_c) = only.s_coeff.checked_abs()
        && abs_c > 0
        && steering.b_tilde.rem_euclid(abs_c) == 0
    {
        return None;
    }

    let rem = budget.saturating_sub(*work);
    let steer_budget = (*work)
        .saturating_add(rem.saturating_mul(2).div_ceil(3).max(1))
        .min(budget);
    let candidates = select_divisor_steering(
        env,
        transformed,
        &steering,
        &DIVISOR_SCALES,
        work,
        steer_budget,
    );
    let &(mut best_eff_sq, best_divisor, best_rescue) = candidates.first()?;

    let mut flipped_cols: BTreeSet<column::Id> = BTreeSet::new();
    if let Some(r_idx) = best_rescue
        && let Some(col) = steering.flip_in_place(r_idx)
    {
        flipped_cols.insert(col);
    }

    let mut comp_order: Vec<(f64, column::Id, usize)> = steering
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

    let eval_ops = u64::try_from(steering.ints.len().div_ceil(4).max(1)).unwrap_or(1);
    let round_ops = u64::try_from(transformed.integers.len().div_ceil(4).max(1)).unwrap_or(1);
    let comp_budget = (*work)
        .saturating_add(budget.saturating_sub(*work).div_ceil(2))
        .min(budget);

    for (_, _, idx) in comp_order {
        if env.is_cancelled() || *work >= comp_budget {
            break;
        }
        let Some(col) = steering.flip_in_place(idx) else {
            continue;
        };
        *work = work.saturating_add(eval_ops);
        if let Some(cand_eff_sq) = steering.evaluate(best_divisor, None)
            && cand_eff_sq > best_eff_sq + COMPLEMENT_IMPROVE_TOL
        {
            best_eff_sq = cand_eff_sq;
            flipped_cols.insert(col);
        } else {
            let _ = steering.flip_in_place(idx);
        }
    }

    if *work < budget && !env.is_cancelled() {
        *work = work.saturating_add(round_ops);
        if let Some(exact_comp) = transformed.complemented_cols(&flipped_cols)
            && let Some(cut) = exact_comp.round(env, bases, best_divisor, work)
        {
            return Some(cut);
        }
    }

    if *work < budget
        && !env.is_cancelled()
        && let Some(r_idx) = best_rescue
        && let Some(r_term) = steering.ints.get(r_idx)
    {
        *work = work.saturating_add(round_ops);
        let mut rescue_only = BTreeSet::new();
        rescue_only.insert(r_term.col);
        if let Some(exact_rescue) = transformed.complemented_cols(&rescue_only)
            && let Some(cut) = exact_rescue.round(env, bases, best_divisor, work)
        {
            return Some(cut);
        }
    }

    for &(_, fallback_divisor, fallback_rescue) in &candidates {
        if env.is_cancelled() || *work >= budget {
            break;
        }
        *work = work.saturating_add(round_ops);
        if let Some(r_idx) = fallback_rescue
            && let Some(r_term) = steering.ints.get(r_idx)
        {
            let mut rescue_only = BTreeSet::new();
            rescue_only.insert(r_term.col);
            if let Some(exact_rescue) = transformed.complemented_cols(&rescue_only)
                && let Some(cut) = exact_rescue.round(env, bases, fallback_divisor, work)
            {
                return Some(cut);
            }
        } else if let Some(cut) = transformed.round(env, bases, fallback_divisor, work) {
            return Some(cut);
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::space::{node as space_node, validity};
    use milp_core::{clock, domain};

    use crate::cuts::{exact, mir, separate, settings};
    use crate::kernel::{model, structure};

    #[test]
    fn mir_skips_single_int_zero_slack_exact_divisor_row() {
        let mut b = builder::Builder::new();
        let x = b.add_integer(0, 10).expect("x");
        b.add_linear_domain(
            vec![(x, 2)],
            domain::Range::AtMost(4),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("bound_row");
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides: Vec<_> = prob
            .columns()
            .iter()
            .map(|(_, c)| exact::BoundSides::from_column(c))
            .collect();
        let row_sides: Vec<_> = prob
            .constraints()
            .iter()
            .filter_map(|(_, c)| c.as_linear())
            .map(exact::BoundSides::from_linear_constraint)
            .collect();
        let point = vec![2.0_f64];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let cfg = settings::CutSettings::default();
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(cfg, 5_000, None));

        let res = mir::separate(&env, &bases);
        assert!(res.cuts.is_empty());
    }

    #[test]
    fn mir_uses_derived_vub_index_when_structure_vubs_is_empty() {
        let mut b = builder::Builder::new();
        let y0 = b.add_binary().expect("y0");
        let x0 = b.add_continuous(0, 10).expect("x0");
        // x0 <= 4*y0 => derived VUB
        b.add_linear_domain(
            vec![(x0, 1), (y0, -4)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("vub");
        // x0 + 2*y0 >= 3 => -x0 - 2*y0 <= -3; eliminating x0 gives -6*y0 <= -3 => y0 >= 1
        b.add_linear_domain(
            vec![(x0, 1), (y0, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("main");
        b.add_level(
            objective::Sense::Minimize,
            [(y0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides: Vec<_> = prob
            .columns()
            .iter()
            .map(|(_, c)| exact::BoundSides::from_column(c))
            .collect();
        let row_sides: Vec<_> = prob
            .constraints()
            .iter()
            .filter_map(|(_, c)| c.as_linear())
            .map(exact::BoundSides::from_linear_constraint)
            .collect();
        let point = vec![0.5_f64, 2.0_f64];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let derived =
            separate::DerivedVubIndex::from_bases(&prob, &col_sides, prob.validity(), None, &bases);
        let cfg = settings::CutSettings::default();
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(cfg, 10_000, None))
        .with_derived_vubs(&derived);

        let res = mir::separate(&env, &bases);
        assert!(
            !res.cuts.is_empty(),
            "MIR must separate violated inequality via DerivedVubIndex even when Structure::vubs is empty"
        );
    }

    #[test]
    fn mir_supports_complemented_negative_factor_vub_and_skips_unproven_vub() {
        let mut b = builder::Builder::new();
        let y_bad = b.add_binary().expect("y_bad");
        let y_good = b.add_binary().expect("y_good");
        let x = b.add_continuous(0, 100).expect("x");
        // Complemented VUB: x <= 4 * (1 - y_good) => x + 4*y_good <= 4 (factor = -4, offset = 4).
        b.add_linear_domain(
            vec![(x, 1), (y_good, 4)],
            domain::Range::AtMost(4),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("comp_vub");
        // x - 2*y_good >= 1 => -x + 2*y_good <= -1; substituting x <= -4*y_good + 4 gives 6*y_good <= 3 => y_good <= 0.
        b.add_linear_domain(
            vec![(x, 1), (y_good, -2)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("main");
        b.add_level(
            objective::Sense::Minimize,
            [(y_bad, 1), (y_good, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let mut st = structure::Structure::new();
        // Register an unbacked VUB on y_bad with tighter slack first, plus the backed negative-factor VUB on y_good.
        st.vubs.insert(structure::VubEntry {
            variable: x,
            binary: y_bad,
            factor: 10,
            offset: 0,
            validity: prob.validity(),
        });
        st.vubs.insert(structure::VubEntry {
            variable: x,
            binary: y_good,
            factor: -4,
            offset: 4,
            validity: prob.validity(),
        });
        let col_sides: Vec<_> = prob
            .columns()
            .iter()
            .map(|(_, c)| exact::BoundSides::from_column(c))
            .collect();
        let row_sides: Vec<_> = prob
            .constraints()
            .iter()
            .filter_map(|(_, c)| c.as_linear())
            .map(exact::BoundSides::from_linear_constraint)
            .collect();
        // At y_bad = 0.2, y_good = 0.5, x = 2.0: both VUBs have slack 0, y_bad < y_good so y_bad is tried first and fails find_vub_row_premise.
        let point = [0.2_f64, 0.5_f64, 2.0_f64];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let cfg = settings::CutSettings::default();
        let env_vipr = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(cfg, 10_000, None))
        .with_certified(crate::policy::CertifiedMode::Vipr);

        let res_vipr = mir::separate(&env_vipr, &bases);
        assert!(
            !res_vipr.cuts.is_empty(),
            "MIR must fall through failed find_vub_row_premise on y_bad in VIPR mode and separate complemented VUB on y_good"
        );
        assert!(res_vipr.cuts.iter().any(|c| c.efficacy(&point) > 0.0));

        // Outside VIPR mode, non-VIPR fallback admits VUB entries without row premises too.
        let env_std = env_vipr.with_certified(crate::policy::CertifiedMode::Off);
        let res_std = mir::separate(&env_std, &bases);
        assert!(!res_std.cuts.is_empty());
    }

    #[test]
    fn mir_priority_iteration_scales_beyond_64_complements_and_bounds_on_budget() {
        for n_vars in [63_usize, 65, 80] {
            let mut b = builder::Builder::new();
            let mut cols = Vec::with_capacity(n_vars);
            for _ in 0..n_vars {
                cols.push(b.add_integer(0, 2).expect("col"));
            }
            let terms: Vec<_> = cols
                .iter()
                .enumerate()
                .map(|(i, &c)| {
                    if i + 1 == n_vars {
                        (c, 15_i64)
                    } else {
                        (c, 2_i64)
                    }
                })
                .collect();
            b.add_linear_domain(
                terms,
                domain::Range::AtMost(10),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("row");
            let first = *cols.first().expect("first");
            b.add_level(
                objective::Sense::Minimize,
                [(first, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut det =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut det);
            let col_sides = exact::read_col_bound_sides(&prob);
            let row_sides = exact::read_row_bound_sides(&prob);
            let mut point = vec![0.01_f64; n_vars];
            let used = 2.0_f64 * 0.01_f64 * ((n_vars - 1) as f64);
            if let Some(last) = point.last_mut() {
                *last = (10.0_f64 - used) / 15.0_f64;
            }
            let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
            let cfg = settings::CutSettings::default();
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            )
            .with_control(separate::PassControl::new(cfg, 50_000, None));
            let res = mir::separate(&env, &bases);
            assert!(
                !res.cuts.is_empty(),
                "MIR must separate cleanly across n_vars={n_vars}"
            );

            // Tight budget stops smoothly without exceeding budget uncontrollably.
            let tight_env = env.with_control(separate::PassControl::new(cfg, 100, None));
            let tight_res = mir::separate(&tight_env, &bases);
            assert!(tight_res.work > 0);
        }
    }

    #[test]
    fn collect_candidate_divisors_includes_exact_sub_divisors_across_ladder() {
        for a in [2_i128, 4, 8, 12] {
            let x = column::Id::new(0);
            let transformed = super::MirTransformed {
                integers: vec![super::MirIntVar {
                    col: x,
                    lower: Some(0),
                    upper: Some(10),
                    coeff: a,
                    shift: exact::Shift::Lower(0),
                    val: 0.5,
                }],
                slacks: Vec::new(),
                row_premises: Vec::new(),
                col_premises: Vec::new(),
                upper: 1,
                validity: validity::Validity::below(space_node::NodeId::new(0, 0)),
            };
            let divisors = super::collect_candidate_divisors(&transformed);
            assert!(divisors.contains(&a));
            if a > 2 && a % 2 == 0 {
                assert!(divisors.contains(&(a / 2)), "missing {a}/2 in {divisors:?}");
            }
            if a > 4 && a % 4 == 0 {
                assert!(divisors.contains(&(a / 4)), "missing {a}/4 in {divisors:?}");
            }
        }
    }

    #[test]
    fn select_divisor_steering_deduplicates_scaled_divisors() {
        for a in [4_i128, 8, 12] {
            let mut b = builder::Builder::new();
            let x = b.add_integer(0, 10).expect("x");
            let y = b.add_integer(0, 10).expect("y");
            b.add_linear_domain(
                vec![
                    (x, i64::try_from(a).expect("a")),
                    (y, i64::try_from(a / 2).expect("half")),
                ],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("row");
            b.add_level(
                objective::Sense::Minimize,
                [(x, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut det =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut det);
            let col_sides = exact::read_col_bound_sides(&prob);
            let row_sides = exact::read_row_bound_sides(&prob);
            let point = vec![0.375_f64, 0.5_f64];
            let cfg = settings::CutSettings::default();
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            )
            .with_control(separate::PassControl::new(cfg, 50_000, None));

            let transformed = super::MirTransformed {
                integers: vec![
                    super::MirIntVar {
                        col: x,
                        lower: Some(0),
                        upper: Some(10),
                        coeff: a,
                        shift: exact::Shift::Lower(0),
                        val: 0.375_f64,
                    },
                    super::MirIntVar {
                        col: y,
                        lower: Some(0),
                        upper: Some(10),
                        coeff: a / 2,
                        shift: exact::Shift::Lower(0),
                        val: 0.5_f64,
                    },
                ],
                slacks: Vec::new(),
                row_premises: Vec::new(),
                col_premises: Vec::new(),
                upper: 5,
                validity: prob.validity(),
            };
            let steering =
                super::MirSteering::from_transformed(&transformed, &point).expect("steering");
            let raw_divisors = super::collect_candidate_divisors(&transformed);
            let mut expected_unique: BTreeSet<i128> = BTreeSet::new();
            for &d in &raw_divisors {
                for &m in &super::DIVISOR_SCALES {
                    expected_unique.insert(d * m);
                }
            }
            let total_pairs =
                u64::try_from(raw_divisors.len() * super::DIVISOR_SCALES.len()).expect("pairs");
            assert!(
                u64::try_from(expected_unique.len()).expect("uniq") < total_pairs,
                "expected overlapping divisor scales for a={a}"
            );

            let mut work = 0_u64;
            let scored = super::select_divisor_steering(
                &env,
                &transformed,
                &steering,
                &super::DIVISOR_SCALES,
                &mut work,
                50_000,
            );
            let scored_divisors: BTreeSet<i128> = scored.iter().map(|&(_, d, _)| d).collect();
            assert_eq!(
                scored_divisors.len(),
                scored.len(),
                "duplicate divisor scored for a={a}: {scored:?}"
            );
            let unique_cnt = u64::try_from(expected_unique.len()).expect("uniq");
            let per_unique_max = u64::try_from(steering.ints.len().div_ceil(4).max(1))
                .expect("ops")
                + u64::try_from(steering.ints.len()).expect("rescue")
                + 1;
            assert!(work > 0 && work <= unique_cnt * per_unique_max);
        }
    }

    #[test]
    fn mir_failure_gated_vlb_rescues_unbounded_continuous_and_preserves_primary_zero_drift() {
        // Part 1: Unbounded continuous `x` with `coeff < 0` is discarded by primary
        // `from_base_with_mode`, then rescued via `from_base_with_vlb` across scales and
        // both uncomplemented (`factor > 0`) and complemented (`factor < 0`) VLBs.
        for factor_mag in [3_i64, 5] {
            for complemented in [false, true] {
                let mut b = builder::Builder::new();
                let y = b.add_binary().expect("y");
                let x = b
                    .add_column(
                        column::Column::sided(
                            column::Side::Free,
                            column::Side::Free,
                            column::Integrality::Continuous,
                        )
                        .expect("x"),
                    )
                    .expect("x_col");
                let vlb_terms = if complemented {
                    vec![(x, 1), (y, factor_mag)]
                } else {
                    vec![(x, 1), (y, -factor_mag)]
                };
                let vlb_rhs = if complemented { factor_mag + 2 } else { 2 };
                b.add_linear_domain(
                    vlb_terms,
                    domain::Range::AtLeast(vlb_rhs),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .expect("vlb");
                // Main row: `(factor_mag + 2)*y - x <= -1` (uncomplemented) or
                // `-(factor_mag + 2)*y - x <= -(factor_mag + 3)` (complemented) so
                // substituting `x` yields `2*y - s_vlb <= 1` (or `-2*y - s_vlb <= -1`).
                let (main_y_coeff, main_rhs) = if complemented {
                    (-(factor_mag + 2), -(factor_mag + 3))
                } else {
                    (factor_mag + 2, -1)
                };
                b.add_linear_domain(
                    vec![(y, main_y_coeff), (x, -1)],
                    domain::Range::AtMost(main_rhs),
                    constraint::Origin::Model(constraint::Tag::new(1)),
                )
                .expect("main");
                b.add_level(
                    objective::Sense::Minimize,
                    [(y, 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .expect("obj");
                let prob = b.build().expect("prob");
                let st = structure::Structure::new();
                let col_sides = exact::read_col_bound_sides(&prob);
                let row_sides = exact::read_row_bound_sides(&prob);
                let x_pt = 0.5_f64 * (factor_mag as f64) + 2.0_f64;
                let point = [0.5_f64, x_pt];
                let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
                let derived = separate::DerivedVubIndex::from_bases(
                    &prob,
                    &col_sides,
                    prob.validity(),
                    None,
                    &bases,
                );
                let cfg = settings::CutSettings::default();
                let env = separate::SeparationEnv::new(
                    separate::ModelContext::new(&prob, &st),
                    separate::RelaxationState::new(&col_sides, &row_sides, &point),
                    separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                )
                .with_control(separate::PassControl::new(cfg, 10_000, None))
                .with_derived_vubs(&derived);

                let main_base = bases
                    .iter()
                    .find(|base| {
                        base.derivation
                            .terms()
                            .any(|(c, a)| c == y && a == i128::from(main_y_coeff))
                    })
                    .expect("main base");
                assert!(
                    super::MirTransformed::from_base_with_mode(
                        &env,
                        &bases,
                        main_base,
                        super::PremiseMode::Exact,
                    )
                    .is_none(),
                    "primary from_base_with_mode must stay unchanged and return None"
                );

                let res = mir::separate(&env, &bases);
                assert!(
                    !res.cuts.is_empty(),
                    "VLB rescue must separate cut for factor={factor_mag}, complemented={complemented}"
                );
                assert!(
                    res.cuts.iter().any(|c| c.efficacy(&point) > 1e-4),
                    "expected violated VLB-rescued MIR cut"
                );
                for y_val in [0_i128, 1] {
                    let x_vlb = if complemented {
                        i128::from(factor_mag) * (1 - y_val) + 2
                    } else {
                        i128::from(factor_mag) * y_val + 2
                    };
                    let x_main = i128::from(main_y_coeff) * y_val - i128::from(main_rhs);
                    let x_min = x_vlb.max(x_main);
                    for x_val in [x_min, x_min + 3] {
                        let feas = [y_val, x_val];
                        for c in &res.cuts {
                            let lhs: i128 = c
                                .terms()
                                .iter()
                                .filter_map(|&(col, a)| {
                                    feas.get(col.slot()).map(|&v| i128::from(a) * v)
                                })
                                .sum();
                            assert!(
                                lhs <= i128::from(c.upper()),
                                "VLB-rescued cut invalid at y={y_val}, x={x_val}"
                            );
                        }
                    }
                }
            }
        }

        // Part 2: Primary-transformed row with static bound keeps exact 0 DetClock/work drift
        // even when a strictly tighter VLB exists.
        let mut b = builder::Builder::new();
        let y = b.add_binary().expect("y");
        let x = b.add_continuous(0, 100).expect("x");
        b.add_linear_domain(
            vec![(x, 1), (y, -10)],
            domain::Range::AtLeast(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("vlb");
        b.add_linear_domain(
            vec![(y, 12), (x, -1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("main");
        b.add_level(
            objective::Sense::Minimize,
            [(y, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.5_f64, 5.0_f64];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let with_vlbs =
            separate::DerivedVubIndex::from_bases(&prob, &col_sides, prob.validity(), None, &bases);
        let without_vlbs = separate::DerivedVubIndex::default();
        let cfg = settings::CutSettings::default();
        let base_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(cfg, 10_000, None));
        let res_with = mir::separate(&base_env.with_derived_vubs(&with_vlbs), &bases);
        let res_without = mir::separate(&base_env.with_derived_vubs(&without_vlbs), &bases);
        assert_eq!(res_with.cuts, res_without.cuts);
        assert_eq!(res_with.work, res_without.work);
    }

    #[test]
    fn mir_vlb_skips_unproven_vlb_in_vipr_and_certifies_rescued_cut() {
        // 1. Unproven VLB entry in `vlb_table` (lacking `vlb_premises`) must be skipped in
        // `CertifiedMode::Vipr` while still admitted in `CertifiedMode::Off`.
        let mut b = builder::Builder::new();
        let y = b.add_binary().expect("y");
        let x = b
            .add_column(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .expect("x"),
            )
            .expect("x_col");
        b.add_linear_domain(
            vec![(y, 5), (x, -1)],
            domain::Range::AtMost(-1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("main");
        b.add_level(
            objective::Sense::Minimize,
            [(y, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.5_f64, 3.5_f64];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let mut derived = separate::DerivedVubIndex::default();
        derived.vlb_table.insert(structure::VubEntry {
            variable: x,
            binary: y,
            factor: 3,
            offset: 2,
            validity: prob.validity(),
        });
        let cfg = settings::CutSettings::default();
        let env_vipr = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(cfg, 10_000, None))
        .with_derived_vubs(&derived)
        .with_certified(crate::policy::CertifiedMode::Vipr);

        let res_vipr = mir::separate(&env_vipr, &bases);
        assert!(
            res_vipr.cuts.is_empty(),
            "CertifiedMode::Vipr must reject VLB without row premise"
        );
        let res_off = mir::separate(
            &env_vipr.with_certified(crate::policy::CertifiedMode::Off),
            &bases,
        );
        assert!(
            !res_off.cuts.is_empty(),
            "CertifiedMode::Off admits VLB without row premise"
        );

        // 2. Backed VLB-rescued row in `CertifiedMode::Vipr` passes `ProofDag` and VIPR checker.
        #[cfg(feature = "vipr")]
        {
            use milp_format::vipr as format_vipr;

            use crate::cert::{self, basis as cert_basis, dag, leaf as cert_leaf};
            use crate::policy;

            for complemented in [false, true] {
                let mut vb = builder::Builder::new();
                let vy = vb.add_binary().expect("vy");
                let vz = vb.add_integer(0, 10).expect("vz");
                let vx = vb
                    .add_column(
                        column::Column::sided(
                            column::Side::Free,
                            column::Side::Free,
                            column::Integrality::Continuous,
                        )
                        .expect("vx"),
                    )
                    .expect("vx_col");
                let vlb_terms = if complemented {
                    vec![(vx, 1), (vy, 2)]
                } else {
                    vec![(vx, 1), (vy, -2)]
                };
                let vlb_rhs = if complemented { 2 } else { 0 };
                vb.add_linear_domain(
                    vlb_terms,
                    domain::Range::AtLeast(vlb_rhs),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .expect("vlb");
                vb.add_linear_domain(
                    vec![(vz, 2), (vx, 1)],
                    domain::Range::AtMost(3),
                    constraint::Origin::Model(constraint::Tag::new(1)),
                )
                .expect("main");
                let lvl = vb
                    .add_level(
                        objective::Sense::Maximize,
                        if complemented {
                            vec![(vz, 1), (vy, -1)]
                        } else {
                            vec![(vz, 1), (vy, 1)]
                        },
                        0_i64,
                        objective::HoldRule::exact(),
                    )
                    .expect("obj");
                let vprob = vb.build().expect("vprob");
                let vst = structure::Structure::new();
                let vcs = exact::read_col_bound_sides(&vprob);
                let vrs = exact::read_row_bound_sides(&vprob);
                let vpt = [0.5_f64, 1.0_f64, 1.0_f64];
                let vbases = separate::collect_base_inequalities(&vprob, &vrs, vprob.validity());
                let vderived = separate::DerivedVubIndex::from_bases(
                    &vprob,
                    &vcs,
                    vprob.validity(),
                    None,
                    &vbases,
                );
                let venv = separate::SeparationEnv::new(
                    separate::ModelContext::new(&vprob, &vst),
                    separate::RelaxationState::new(&vcs, &vrs, &vpt),
                    separate::SeparationScope::root(vprob.validity(), lvl),
                )
                .with_control(separate::PassControl::new(cfg, 10_000, None))
                .with_derived_vubs(&vderived)
                .with_certified(policy::CertifiedMode::Vipr);

                let vres = mir::separate(&venv, &vbases);
                assert!(
                    !vres.cuts.is_empty(),
                    "expected VIPR-certified VLB-rescued MIR cut (complemented={complemented})"
                );

                let mut proof_dag = dag::ProofDag::from_problem(&vprob, lvl).expect("proof dag");
                let active = cert_basis::NodeActiveBounds::from_dag(&proof_dag);
                for c in &vres.cuts {
                    proof_dag
                        .record_cut(c, &active, dag::StepScope::Global)
                        .unwrap_or_else(|e| {
                            panic!("ProofDag must certify VLB-rescued MIR cut {c:?}: {e:?}")
                        });
                }

                let mip_pol = policy::MipPolicy::default();
                let lp_pol = policy::LpBridgePolicy::default();
                let mut recorder =
                    cert::ViprRecorder::new(&vprob, lvl, &mip_pol, 1 << 20).expect("recorder");
                let r_id = cert::root_node_id();
                let snap = recorder
                    .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
                    .expect("snap");
                let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(r_id));
                for c in &vres.cuts {
                    let _ = frag.record_cut(r_id, c).expect("record_cut");
                }
                let mut det =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
                let claim = cert_leaf::derive_exact_leaf_with_hint_into_fragment(
                    &mut frag, &vprob, r_id, lvl, &lp_pol, None, &mut det,
                )
                .expect("derive leaf");
                frag.set_leaf_claim(r_id, claim).expect("leaf claim");
                recorder
                    .stitch_fragments(vec![frag.finish()])
                    .expect("stitch");
                let emitted = recorder.finish_and_emit(None, None, None).expect("emit");
                let text = String::from_utf8(emitted.bytes).expect("utf8");
                assert_eq!(
                    format_vipr::checker::Checker::new(&text).check(),
                    format_vipr::checker::Verdict::Accepted,
                    "VIPR checker rejected VLB-rescued MIR cut proof:\n{text}"
                );
            }
        }
    }
}
