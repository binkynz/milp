//! Exact variable-bound transformation, slack restoration, and MIR cut derivation.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_core::util;
use milp_model::kernel::{cut, cut_proof, structure};

use super::var_bound;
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

/// Why a base row has no transformed form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TransformFailure {
    /// A variable lower bound could still make the row usable.
    NeedsVlbRescue,
    Unusable,
}

/// Base row whose terms are replaced one by one through variable and constant bounds.
struct Transformation<'a> {
    resolver: var_bound::Resolver<'a>,
    vlb_usage: VlbUsage,
    integers: BTreeMap<column::Id, i128>,
    slacks: Vec<(i128, SlackOrigin)>,
    row_premises: Vec<(cut_proof::RowPremise, i128)>,
    col_premises: Vec<(cut_proof::ColumnPremise, i128)>,
    upper: i128,
    validity: validity::Validity,
}

impl Transformation<'_> {
    fn add_term(&mut self, col: column::Id, coeff: i128) -> Result<(), TransformFailure> {
        let env = self.resolver.env;
        let (Some(info), Some(sides)) = (
            env.model.problem.columns().get(col),
            env.relaxation.col_sides.get(col.slot()),
        ) else {
            return Err(TransformFailure::Unusable);
        };
        let val = env.relaxation.value(col);
        let (lower, upper) = (sides.exact_lower(), sides.exact_upper());
        let term = var_bound::Term {
            col,
            coeff,
            val,
            bound_room: match (lower, upper) {
                (Some(lo), Some(hi)) => (val - (lo as f64)).min((hi as f64) - val),
                (Some(lo), None) => val - (lo as f64),
                (None, Some(hi)) => (hi as f64) - val,
                (None, None) => f64::INFINITY,
            },
        };
        let is_continuous = info.integrality() == column::Integrality::Continuous;
        let allows_vlb = self.vlb_usage == VlbUsage::Fallback && is_continuous;
        for (side, is_allowed) in [
            (domain::Side::Upper, true),
            (domain::Side::Lower, allows_vlb),
        ] {
            if is_allowed && let Some(resolved) = self.resolver.resolve(&term, side, self.validity)
            {
                return self
                    .substitute(&term, side, resolved)
                    .ok_or(TransformFailure::Unusable);
            }
        }
        if !is_continuous {
            return self
                .add_integer(col, coeff)
                .ok_or(TransformFailure::Unusable);
        }

        let shift = match (lower, upper) {
            (Some(lo), Some(hi)) => exact::Shift::nearer(lo, hi, val),
            (Some(lo), None) => exact::Shift::Lower(lo),
            (None, Some(hi)) => exact::Shift::Upper(hi),
            (None, None) => return Err(self.failure_over([col])),
        };
        self.shift_term(col, coeff, shift)
            .ok_or(TransformFailure::Unusable)
    }

    /// Failure of a row that depends on the constant bounds of `cols`.
    fn failure_over(&self, cols: impl IntoIterator<Item = column::Id>) -> TransformFailure {
        let has_vlb =
            self.vlb_usage == VlbUsage::Disabled
                && self.resolver.env.vlbs().is_some_and(|vlbs| {
                    cols.into_iter().any(|col| !vlbs.entries_of(col).is_empty())
                });
        if has_vlb {
            TransformFailure::NeedsVlbRescue
        } else {
            TransformFailure::Unusable
        }
    }

    fn add_integer(&mut self, col: column::Id, coeff: i128) -> Option<()> {
        let entry = self.integers.entry(col).or_insert(0);
        *entry = entry.checked_add(coeff)?;
        Some(())
    }

    /// Replaces a term by its variable bound and the slack to that bound.
    fn substitute(
        &mut self,
        term: &var_bound::Term,
        side: domain::Side,
        resolved: var_bound::ResolvedBound,
    ) -> Option<()> {
        let problem = self.resolver.env.model.problem;
        let entry = resolved.entry;
        self.upper = self.upper.checked_sub(resolved.off_delta)?;
        if self.resolver.mode == PremiseMode::Exact
            && !separate::is_global_binary_column(problem, entry.binary)
        {
            separate::push_local_binary_premises(
                problem,
                entry.binary,
                entry.factor < 0,
                term.coeff.checked_abs()?.checked_mul(entry.factor.abs())?,
                &mut self.col_premises,
            );
        }
        self.validity = resolved.validity;
        self.row_premises.extend(resolved.row_premises);
        self.col_premises.extend(resolved.col_premises);
        self.add_integer(entry.binary, resolved.bin_delta)?;
        let slack_coeff = term.coeff.checked_abs()?.checked_neg()?;
        match side {
            domain::Side::Upper if term.coeff > 0 => {
                let origin = SlackOrigin::Vub {
                    col: term.col,
                    vub: entry,
                };
                self.slacks.push((slack_coeff, origin));
            }
            domain::Side::Lower if term.coeff < 0 => {
                let origin = SlackOrigin::Vlb {
                    col: term.col,
                    vlb: entry,
                };
                self.slacks.push((slack_coeff, origin));
            }
            domain::Side::Upper | domain::Side::Lower => {}
        }
        Some(())
    }

    /// Measures a continuous term from its constant bound, dropping a nonnegative remainder.
    fn shift_term(&mut self, col: column::Id, coeff: i128, shift: exact::Shift) -> Option<()> {
        let (shifted, constant) = shift.apply(coeff)?;
        self.upper = self.upper.checked_sub(constant)?;
        if shifted < 0 {
            self.slacks
                .push((shifted, SlackOrigin::Bound { col, shift }));
        } else if shifted > 0 && self.resolver.mode == PremiseMode::Exact {
            self.col_premises.push((shift.premise(col), shifted));
        }
        Some(())
    }
}

/// Mixed-integer rounding of a transformed row over its raw columns.
struct RoundedRow {
    terms: Vec<(column::Id, i128)>,
    upper: i128,
    row_premises: Vec<(cut_proof::RowPremise, i128)>,
    col_premises: Vec<(cut_proof::ColumnPremise, i128)>,
}

impl MirTransformed {
    pub(super) fn from_base_outcome(
        env: &separate::SeparationEnv<'_>,
        bases: separate::BaseSlices<'_>,
        base: &separate::BaseInequality,
    ) -> BaseTransformOutcome {
        match Self::from_base_with_usage(env, bases, base, PremiseMode::Exact, VlbUsage::Disabled) {
            Ok(transformed) => BaseTransformOutcome::Transformed(transformed),
            Err(TransformFailure::NeedsVlbRescue) => BaseTransformOutcome::NeedsVlbRescue,
            Err(TransformFailure::Unusable) => BaseTransformOutcome::Failed,
        }
    }

    pub(super) fn from_base_with_vlb(
        env: &separate::SeparationEnv<'_>,
        bases: separate::BaseSlices<'_>,
        base: &separate::BaseInequality,
    ) -> Option<Self> {
        Self::from_base_with_usage(env, bases, base, PremiseMode::Exact, VlbUsage::Fallback).ok()
    }

    pub(super) fn from_base_with_mode(
        env: &separate::SeparationEnv<'_>,
        bases: separate::BaseSlices<'_>,
        base: &separate::BaseInequality,
        mode: PremiseMode,
    ) -> Option<Self> {
        Self::from_base_with_usage(env, bases, base, mode, VlbUsage::Disabled).ok()
    }

    fn from_base_with_usage(
        env: &separate::SeparationEnv<'_>,
        bases: separate::BaseSlices<'_>,
        base: &separate::BaseInequality,
        mode: PremiseMode,
        vlb_usage: VlbUsage,
    ) -> Result<Self, TransformFailure> {
        let mut row = Transformation {
            resolver: var_bound::Resolver { env, bases, mode },
            vlb_usage,
            integers: BTreeMap::new(),
            slacks: Vec::new(),
            row_premises: match mode {
                PremiseMode::Exact => base.rows.clone(),
                PremiseMode::SteeringOnly => Vec::new(),
            },
            col_premises: Vec::new(),
            upper: base.derivation.upper(),
            validity: env
                .join_scope(base.validity)
                .ok_or(TransformFailure::Unusable)?,
        };
        for (col, coeff) in base.derivation.terms() {
            row.add_term(col, coeff)?;
        }

        let integers = env
            .shifted_integers(std::mem::take(&mut row.integers))
            .ok_or(TransformFailure::Unusable)?;
        if integers.is_empty() {
            return Err(row.failure_over(base.derivation.terms().map(|(col, _)| col)));
        }

        Ok(Self {
            integers,
            slacks: row.slacks,
            row_premises: row.row_premises,
            col_premises: row.col_premises,
            upper: row.upper,
            validity: row.validity,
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
        bases: separate::BaseSlices<'_>,
        divisor: i128,
        work: &mut u64,
    ) -> Option<cut::Cut> {
        let RoundedRow {
            terms,
            upper,
            row_premises,
            col_premises,
        } = self.rounded_row(env, divisor)?;

        // Slack restoration plus the sort-merge canonicalisation of the restored terms, the
        // premise lists copied into the proof, and one finalisation sweep of the result.
        *work = work
            .saturating_add(exact::merge_ops(terms.len()))
            .saturating_add(util::sat_u64(
                row_premises.len().saturating_add(col_premises.len()),
            ));
        let deriv = exact::Derivation::raw_exact(terms, upper)?;
        let finalize_ops = util::sat_u64(deriv.len());
        *work = work.saturating_add(finalize_ops);
        let round_mode = if self.slacks.is_empty() {
            cut_proof::RoundMode::IntegerRounded
        } else {
            cut_proof::RoundMode::Exact
        };
        let proof = cut_proof::CutProof::combined(
            env.scope.guard(self.validity),
            cut_proof::CombinedProof::new(
                row_premises.clone(),
                col_premises.clone(),
                divisor,
                round_mode,
            ),
        );
        let is_stable = |found: &cut::Cut| {
            found
                .dynamism()
                .is_some_and(|dynamism| dynamism <= super::MAX_DYNAMISM)
        };
        let is_violated =
            |found: &cut::Cut| env.relaxation.is_separated_by(found, super::MIN_EFFICACY);
        let slot = cut::SeparatorSlot::Mir;
        if let Some(found) =
            separate::finalize_cut_with_fallback(&deriv, slot, env, bases, proof.clone())
                .filter(is_stable)
        {
            return Some(found).filter(is_violated);
        }

        let repair = separate::RepairContext {
            bound_sides: env.relaxation.col_sides,
            bases,
            max_dynamism: super::MAX_DYNAMISM,
            validity: self.validity,
            row_premises,
            col_premises,
            divisor,
            round_mode,
        };
        if let Some(found) = separate::finalize_repaired(&deriv, slot, env, repair, work)
            .filter(|found| is_stable(found) && is_violated(found))
        {
            return Some(found);
        }

        *work = work.saturating_add(finalize_ops);
        separate::finalize_cut_bounded_dynamism_with_fallback(
            &deriv,
            slot,
            env,
            bases,
            proof,
            super::MAX_DYNAMISM,
        )
        .filter(is_violated)
    }

    /// Rounds the shifted integers by `divisor` and restores shifts and slacks.
    fn rounded_row(&self, env: &separate::SeparationEnv<'_>, divisor: i128) -> Option<RoundedRow> {
        let mut upper = self.upper;
        let mut shifted_terms = Vec::with_capacity(self.integers.len());
        for var in &self.integers {
            let (s_coeff, constant) = var.shift.apply(var.coeff)?;
            upper = upper.checked_sub(constant)?;
            shifted_terms.push((var, s_coeff));
        }

        let rounding = exact::MirRounding::new(upper, divisor)?;
        if env.is_certified_vipr() && !self.slacks.is_empty() && divisor >= 2 {
            return None;
        }
        // A pure integer row in a certified run rounds as a plain Chvátal-Gomory cut.
        let cg_unscaled =
            env.is_certified_vipr() && self.slacks.is_empty() && rounding.rem_comp() > 1;
        let scale_rem = if cg_unscaled { 1 } else { rounding.rem_comp() };
        let mut row = RoundedRow {
            terms: Vec::new(),
            upper: if cg_unscaled {
                upper.div_euclid(divisor)
            } else {
                rounding.rhs()?
            },
            row_premises: self.row_premises.clone(),
            col_premises: self.col_premises.clone(),
        };
        if scale_rem > 1 {
            for (_, weight) in &mut row.row_premises {
                *weight = weight.checked_mul(scale_rem)?;
            }
            for (_, weight) in &mut row.col_premises {
                *weight = weight.checked_mul(scale_rem)?;
            }
        }

        for (var, s_coeff) in shifted_terms {
            let rounded = if cg_unscaled {
                if s_coeff.rem_euclid(divisor) > upper.rem_euclid(divisor) {
                    return None;
                }
                s_coeff.div_euclid(divisor)
            } else {
                rounding.integer_coeff(s_coeff)?
            };
            let (coeff, constant) = var.shift.restore(rounded)?;
            row.upper = row.upper.checked_sub(constant)?;
            if coeff != 0 {
                row.terms.push((var.col, coeff));
            }
            let (side, bound) = match var.shift {
                exact::Shift::Lower(lo) => (domain::Side::Lower, lo),
                exact::Shift::Upper(hi) => (domain::Side::Upper, hi),
            };
            if rounded != 0 {
                row.col_premises
                    .push((var.shift.premise(var.col), rounded.abs()));
            } else if s_coeff != 0
                && !separate::column_bound_is_global(env.model.problem, var.col, side, bound)
            {
                let weight = s_coeff.checked_abs()?.checked_mul(scale_rem)?;
                row.col_premises.push((var.shift.premise(var.col), weight));
            }
        }
        for &(s_coeff, origin) in &self.slacks {
            let restored = origin.restore(s_coeff)?;
            row.upper = row.upper.checked_sub(restored.constant)?;
            row.terms.extend(restored.terms);
            if let Some(premise) = restored.premise {
                row.col_premises.push((premise, s_coeff.abs()));
            }
        }

        Some(row)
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
        let transformed =
            super::MirTransformed::from_base_outcome(&env, separate::BaseSlices::new(&bases), base);
        let super::BaseTransformOutcome::Transformed(tr) = transformed else {
            panic!("expected transformed base");
        };
        let mut work = 0_u64;
        let cut = tr
            .round(&env, separate::BaseSlices::new(&bases), 3, &mut work)
            .expect("MIR cut");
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
            cut.proof().validity(),
            &terms_i128,
            i128::from(cut.upper()),
            comb,
        ));
    }
}
