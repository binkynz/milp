//! Exact variable-bound transformation, slack restoration, and MIR cut derivation.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::{cut, cut_proof, structure};

use super::vlb;
use crate::env as separate;
use crate::exact;

#[derive(Clone, Copy, Debug)]
pub(super) enum SlackOrigin {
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

pub(super) struct RestoredSlack {
    terms: Vec<(column::Id, i128)>,
    constant: i128,
    premise: Option<cut_proof::ColumnPremise>,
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
    pub(super) integers: Vec<exact::shifted::ShiftedIntVar>,
    pub(super) slacks: Vec<(i128, SlackOrigin)>,
    pub(super) row_premises: Vec<(cut_proof::RowPremise, i128)>,
    pub(super) col_premises: Vec<(cut_proof::ColumnPremise, i128)>,
    pub(super) upper: i128,
    pub(super) validity: validity::Validity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PremiseMode {
    Exact,
    SteeringOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VlbUsage {
    Disabled,
    Fallback,
}

pub(super) enum BaseTransformOutcome {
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

impl MirTransformed {
    pub(super) fn from_base_outcome(
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
        base: &separate::BaseInequality,
    ) -> BaseTransformOutcome {
        Self::from_base_with_mode_inner(env, bases, base, PremiseMode::Exact, VlbUsage::Disabled)
    }

    pub(super) fn from_base_with_vlb(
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
            let y_candidates = crate::vub::ranked_vubs_of_col(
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
                        crate::vub::find_vub_row_premise(env, bases, *vub)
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
                    return BaseTransformOutcome::Failed;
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
                && let Some(resolved) = vlb::try_resolve_vlb(
                    env,
                    vlb::ContinuousTerm {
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
                exact::shifted::ShiftedIntVar::new(
                    col,
                    sides.exact_lower(),
                    sides.exact_upper(),
                    coeff,
                    val,
                )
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

    pub(super) fn complemented_cols(&self, targets: &BTreeSet<column::Id>) -> Option<Self> {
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

    pub(super) fn round(
        &self,
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
        divisor: i128,
        work: &mut u64,
    ) -> Option<cut::Cut> {
        let mut shifted_terms = Vec::with_capacity(self.integers.len());
        let mut upper = self.upper;
        let mut row_premises = self.row_premises.clone();
        let mut col_premises = self.col_premises.clone();
        for v in &self.integers {
            let (s_coeff, constant) = v.shift.apply(v.coeff)?;
            upper = upper.checked_sub(constant)?;
            shifted_terms.push((v, s_coeff));
        }

        let rounding = exact::MirRounding::new(upper, divisor)?;
        let pure_vipr_cg = env.is_certified_vipr() && self.slacks.is_empty();
        if env.is_certified_vipr() && !self.slacks.is_empty() && divisor >= 2 {
            return None;
        }
        let cg_unscaled = pure_vipr_cg && rounding.rem_comp() > 1;
        let scale_rem = if cg_unscaled { 1 } else { rounding.rem_comp() };
        if scale_rem > 1 {
            for (_, w) in &mut row_premises {
                *w = w.checked_mul(scale_rem)?;
            }
            for (_, w) in &mut col_premises {
                *w = w.checked_mul(scale_rem)?;
            }
        }
        let mut restored_terms = Vec::new();
        let mut final_upper = if cg_unscaled {
            upper.div_euclid(divisor)
        } else {
            rounding.rhs()?
        };
        for (v, s_coeff) in shifted_terms {
            let rounded = if cg_unscaled {
                if s_coeff.rem_euclid(divisor) > upper.rem_euclid(divisor) {
                    return None;
                }
                s_coeff.div_euclid(divisor)
            } else {
                rounding.integer_coeff(s_coeff)?
            };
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
                let cw = s_coeff.checked_abs()?.checked_mul(scale_rem)?;
                col_premises.push((v.shift.premise(v.col), cw));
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
                u64::try_from(row_premises.len().saturating_add(col_premises.len()))
                    .unwrap_or(u64::MAX),
            );
        let deriv = exact::Derivation::raw_exact(restored_terms, final_upper)?;
        let finalize_ops = u64::try_from(deriv.len()).unwrap_or(u64::MAX);
        *work = work.saturating_add(finalize_ops);
        let round_mode = if self.slacks.is_empty() {
            cut_proof::RoundMode::IntegerRounded
        } else {
            cut_proof::RoundMode::Exact
        };
        let proof = cut_proof::CutProof::combined(
            self.validity,
            cut_proof::CombinedProof::new(
                row_premises.clone(),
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
        ) && cut.dynamism().is_some_and(|d| d <= super::MAX_DYNAMISM)
        {
            let eff = cut.efficacy(env.relaxation.point);
            return (eff.is_finite() && eff >= super::MIN_EFFICACY).then_some(cut);
        }

        if let Some(cut) = separate::finalize_repaired(
            &deriv,
            cut::SeparatorSlot::Mir,
            env,
            separate::RepairContext {
                bound_sides: env.relaxation.col_sides,
                bases,
                max_dynamism: super::MAX_DYNAMISM,
                validity: self.validity,
                row_premises,
                col_premises,
                divisor,
                round_mode,
            },
            work,
        ) && cut.dynamism().is_some_and(|d| d <= super::MAX_DYNAMISM)
        {
            let eff = cut.efficacy(env.relaxation.point);
            if eff.is_finite() && eff >= super::MIN_EFFICACY {
                return Some(cut);
            }
        }

        *work = work.saturating_add(finalize_ops);
        let cut = separate::finalize_cut_bounded_dynamism_with_fallback(
            &deriv,
            cut::SeparatorSlot::Mir,
            env,
            bases,
            proof,
            super::MAX_DYNAMISM,
        )?;
        let eff = cut.efficacy(env.relaxation.point);

        (eff.is_finite() && eff >= super::MIN_EFFICACY).then_some(cut)
    }
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::space::{node as space_node, validity};
    use milp_model::kernel::{cut_proof, structure};

    use crate::env as separate;
    use crate::exact;

    #[test]
    fn non_vipr_pure_integer_mir_scales_row_and_dropped_col_premises_by_rem_comp() {
        // 2*x + 1*y <= 5, x in [0, 10] int, y in [0, 10] int globally, locally y >= 1.
        // Shifting y = 1 + s_y gives 2*x + s_y <= 4.
        // divisor = 3 => q0 = 1, r0 = 1, rem_comp = 2.
        // x: rounded = 1. s_y: rounded = 0 (non-global lower bound y >= 1).
        // Cut: x <= 2 with divisor = 3, rows = [(r0, 2)], cols including (y >= 1, 2).
        let mut b = builder::Builder::new();
        let x = b.add_integer(0, 10).expect("x");
        let y = b.add_integer(0, 10).expect("y");
        let r0 = b
            .add_linear_domain(
                vec![(x, 2), (y, 1)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Maximize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let mut col_sides = exact::read_col_bound_sides(&prob);
        if let Some(slot) = col_sides.get_mut(y.slot()) {
            *slot = exact::BoundSides::new(
                domain::Bounds::new(1, 10).expect("y bounds"),
                exact::SideAuthority::Exact,
                exact::SideAuthority::Exact,
            );
        }
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let root_id = space_node::NodeId::new(0, 0);
        let child_id = space_node::NodeId::new(0, 1);
        let local_val = validity::Validity::below(child_id);
        let root_lin = space_node::Lineage::root(root_id);
        let lineage = space_node::Lineage::below(&root_lin, child_id);
        let point = [2.5_f64, 1.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(local_val, objective::LevelId::new(0))
                .with_lineage(Some(&lineage)),
        );
        let base = bases.first().expect("r0 base");
        let transformed = super::MirTransformed::from_base_outcome(&env, &bases, base);
        let super::BaseTransformOutcome::Transformed(tr) = transformed else {
            panic!("expected transformed base");
        };
        let mut work = 0_u64;
        let cut = tr.round(&env, &bases, 3, &mut work).expect("MIR cut");
        assert_eq!(cut.terms(), &[(x, 1)]);
        assert_eq!(cut.upper(), 2);
        let cut_proof::ProofEvidence::Combined(comb) = &cut.proof().evidence else {
            panic!("expected combined proof");
        };
        assert_eq!(comb.divisor, 3);
        assert_eq!(
            comb.rows,
            vec![(
                cut_proof::RowPremise::problem(r0, domain::Side::Upper, 1, 5),
                2
            )]
        );
        assert!(
            comb.columns
                .contains(&(cut_proof::ColumnPremise::new(y, domain::Side::Lower, 1), 2))
        );
        let terms_i128: Vec<(column::Id, i128)> = cut
            .terms()
            .iter()
            .map(|&(c, v)| (c, i128::from(v)))
            .collect();
        assert!(exact::coarsen::is_combined_proof_certifiable(
            &prob,
            &col_sides,
            cut.proof().validity,
            &terms_i128,
            i128::from(cut.upper()),
            comb,
        ));
    }
}
