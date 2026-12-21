//! Linear, Chvátal-Gomory rounded, and disjunctive split VIPR derivation rules for cutting
//! planes.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use num_traits::{One as _, Signed as _, Zero as _};

use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_model::kernel::cut_proof;

use crate::{self as cert, basis, derive};

pub(crate) struct LinearCutSpec<'a> {
    pub(crate) origin_id: Option<constraint::Id>,
    pub(crate) cut_terms: &'a [(column::Id, i64)],
    pub(crate) cut_upper: i64,
    pub(crate) rounded: bool,
    pub(crate) divisor: i128,
    pub(crate) rows: &'a [(cut_proof::RowPremise, i128)],
}

pub(crate) fn derive_linear_or_rounded_cut<S: basis::ProofSink, B: basis::BoundTable<S::Ref>>(
    basis: &basis::ProblemBasis,
    active: &B,
    spec: &LinearCutSpec<'_>,
    sink: &mut S,
) -> Result<S::Ref, cert::ViprError> {
    if spec.divisor <= 0 || spec.cut_terms.is_empty() {
        return Err(cert::ViprError::UnsupportedCutProof(spec.origin_id));
    }

    let mut base_terms: BTreeMap<usize, num_rational::BigRational> = BTreeMap::new();
    let mut base_row_refs: BTreeMap<u32, num_rational::BigRational> = BTreeMap::new();
    let mut base_rhs = num_rational::BigRational::zero();

    for (rp, weight) in spec.rows {
        if *weight == 0 {
            continue;
        }
        if *weight < 0 {
            return Err(cert::ViprError::UnsupportedCutProof(spec.origin_id));
        }
        match *rp {
            cut_proof::RowPremise::Problem {
                constraint,
                side,
                divisor: row_div,
                ..
            } => {
                if row_div <= 0 {
                    return Err(cert::ViprError::UnsupportedCutProof(spec.origin_id));
                }
                let raw_mult =
                    num_rational::BigRational::from_integer(num_bigint::BigInt::from(*weight))
                        / num_rational::BigRational::from_integer(num_bigint::BigInt::from(
                            row_div,
                        ));
                let signed = match side {
                    domain::Side::Upper => raw_mult,
                    domain::Side::Lower => -raw_mult,
                };
                let (step, axiom_rhs) = basis.pick_row_axiom_for_side(constraint.slot(), side)?;
                let con = basis.axiom_constraint(step)?;
                let Some(terms) = con.terms() else {
                    return Err(cert::ViprError::UnknownReference);
                };
                let r_entry = base_row_refs
                    .entry(step.get())
                    .or_insert_with(num_rational::BigRational::zero);
                *r_entry += &signed;
                base_rhs += &signed * axiom_rhs;
                for (col_slot, coeff) in terms {
                    let c_entry = base_terms
                        .entry(*col_slot)
                        .or_insert_with(num_rational::BigRational::zero);
                    *c_entry += &signed * coeff;
                }
            }
            cut_proof::RowPremise::Cut { .. } => {
                return Err(cert::ViprError::UnsupportedCutProof(spec.origin_id));
            }
        }
    }

    let div_rat = num_rational::BigRational::from_integer(num_bigint::BigInt::from(spec.divisor));
    let mut target_by_col: BTreeMap<usize, num_rational::BigRational> = BTreeMap::new();
    for &(col, coeff) in spec.cut_terms {
        if coeff == 0 {
            continue;
        }
        let rat = num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff));
        let entry = target_by_col
            .entry(col.slot())
            .or_insert_with(num_rational::BigRational::zero);
        *entry += rat;
    }
    target_by_col.retain(|_, v| !v.is_zero());
    if target_by_col.is_empty() {
        return Err(cert::ViprError::UnsupportedCutProof(spec.origin_id));
    }
    let final_terms: Vec<(usize, num_rational::BigRational)> = target_by_col
        .iter()
        .map(|(&slot, v)| (slot, v.clone()))
        .collect();

    let mut ref_terms: Vec<(S::Ref, num_rational::BigRational)> = base_row_refs
        .into_iter()
        .filter(|(_, m)| !m.is_zero())
        .map(|(idx, m)| (S::global_ref(basis::ProofStepId::new(idx)), m / &div_rat))
        .collect();
    let mut rhs_acc = base_rhs / &div_rat;

    // Missing column deltas are derived from active bounds rather than stored column premises.
    let mut base_it = base_terms.iter().peekable();
    let mut targ_it = target_by_col.iter().peekable();
    loop {
        let (col_slot, base_c, targ_c) = match (base_it.peek(), targ_it.peek()) {
            (Some(&(bk, _)), Some(&(tk, _))) => match bk.cmp(tk) {
                Ordering::Less => {
                    let Some((&col, bv)) = base_it.next() else {
                        break;
                    };
                    (col, Some(bv), None)
                }
                Ordering::Greater => {
                    let Some((&col, tv)) = targ_it.next() else {
                        break;
                    };
                    (col, None, Some(tv))
                }
                Ordering::Equal => {
                    let (Some((&col, bv)), Some((_, tv))) = (base_it.next(), targ_it.next()) else {
                        break;
                    };
                    (col, Some(bv), Some(tv))
                }
            },
            (Some(_), None) => {
                let Some((&col, bv)) = base_it.next() else {
                    break;
                };
                (col, Some(bv), None)
            }
            (None, Some(_)) => {
                let Some((&col, tv)) = targ_it.next() else {
                    break;
                };
                (col, None, Some(tv))
            }
            (None, None) => break,
        };
        let scaled_delta = match (targ_c, base_c) {
            (Some(tv), Some(bv)) => (tv * &div_rat) - bv,
            (Some(tv), None) => tv * &div_rat,
            (None, Some(bv)) => -bv.clone(),
            (None, None) => continue,
        };
        if scaled_delta.is_zero() {
            continue;
        }
        let mult = scaled_delta / &div_rat;
        let (b_ref, b_val) = if mult.is_positive() {
            active
                .upper_bound(col_slot)
                .ok_or(cert::ViprError::MissingBoundAxiom { col: col_slot })?
        } else {
            active
                .lower_bound(col_slot)
                .ok_or(cert::ViprError::MissingBoundAxiom { col: col_slot })?
        };
        rhs_acc += &mult * b_val;
        ref_terms.push((b_ref, mult));
    }

    let cut_upper_rat =
        num_rational::BigRational::from_integer(num_bigint::BigInt::from(spec.cut_upper));
    if spec.rounded || spec.divisor > 1 {
        let integer_cols = derive::integer_col_set(basis);
        let all_int_coeffs = final_terms
            .iter()
            .all(|(col, val)| integer_cols.get(*col).copied().unwrap_or(false) && val.is_integer());
        if !all_int_coeffs {
            return Err(cert::ViprError::UnsupportedCutProof(spec.origin_id));
        }
        let rounded_rhs = rhs_acc.floor();
        if rounded_rhs > cut_upper_rat {
            return Err(cert::ViprError::UnsupportedCutProof(spec.origin_id));
        }
        // Equality axioms have sign 0; emit an explicit AtMost linear step first so the exact
        // VIPR checker accepts the subsequent rounding inference.
        let lin_spec = basis::ViprConstraintSpec::new(
            basis::ViprSense::AtMost,
            rhs_acc,
            Some(final_terms.clone()),
        );
        let lin_step = sink.push_linear(lin_spec, ref_terms)?;
        let c_spec = basis::ViprConstraintSpec::new(
            basis::ViprSense::AtMost,
            rounded_rhs,
            Some(final_terms),
        );
        sink.push_rounded(c_spec, vec![(lin_step, num_rational::BigRational::one())])
    } else {
        if rhs_acc > cut_upper_rat {
            return Err(cert::ViprError::UnsupportedCutProof(spec.origin_id));
        }
        let c_spec =
            basis::ViprConstraintSpec::new(basis::ViprSense::AtMost, rhs_acc, Some(final_terms));
        sink.push_linear(c_spec, ref_terms)
    }
}

pub(crate) struct SplitCutSpec<'a> {
    pub(crate) origin_id: Option<constraint::Id>,
    pub(crate) cut_terms: Option<&'a [(column::Id, i64)]>,
    pub(crate) cut_upper: Option<i64>,
    pub(crate) disjunction: &'a [(column::Id, i128)],
    pub(crate) floor: i128,
    pub(crate) arms: &'a [cut_proof::SplitArm; 2],
}

pub(crate) fn derive_split_cut<S: basis::ProofSink, B: basis::BoundTable<S::Ref>>(
    basis: &basis::ProblemBasis,
    active: &B,
    spec: &SplitCutSpec<'_>,
    sink: &mut S,
) -> Result<S::Ref, cert::ViprError> {
    let origin_id = spec.origin_id;
    let disjunction = spec.disjunction;
    let floor = spec.floor;
    let arms = spec.arms;
    if disjunction.is_empty() {
        return Err(cert::ViprError::UnsupportedCutProof(origin_id));
    }

    let integer_cols = derive::integer_col_set(basis);
    let mut split_by_col: BTreeMap<usize, num_rational::BigRational> = BTreeMap::new();
    for &(col, coeff) in disjunction {
        if coeff == 0 {
            continue;
        }
        let rat = num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff));
        let entry = split_by_col
            .entry(col.slot())
            .or_insert_with(num_rational::BigRational::zero);
        *entry += rat;
    }
    split_by_col.retain(|_, v| !v.is_zero());
    if split_by_col.is_empty() {
        return Err(cert::ViprError::UnsupportedCutProof(origin_id));
    }
    for &col_slot in split_by_col.keys() {
        if !integer_cols.get(col_slot).copied().unwrap_or(false) {
            return Err(cert::ViprError::UnsupportedCutProof(origin_id));
        }
    }
    let split_terms: Vec<(usize, num_rational::BigRational)> = split_by_col.into_iter().collect();

    let expected_target =
        if let (Some(cut_terms), Some(cut_upper)) = (spec.cut_terms, spec.cut_upper) {
            let mut target_by_col: BTreeMap<usize, num_rational::BigRational> = BTreeMap::new();
            for &(col, coeff) in cut_terms {
                if coeff == 0 {
                    continue;
                }
                let rat = num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff));
                let entry = target_by_col
                    .entry(col.slot())
                    .or_insert_with(num_rational::BigRational::zero);
                *entry += rat;
            }
            target_by_col.retain(|_, v| !v.is_zero());
            let expected_terms: Vec<(usize, num_rational::BigRational)> =
                target_by_col.into_iter().collect();
            if expected_terms.is_empty() {
                return Err(cert::ViprError::UnsupportedCutProof(origin_id));
            }
            let cut_upper_rat =
                num_rational::BigRational::from_integer(num_bigint::BigInt::from(cut_upper));
            Some((expected_terms, cut_upper_rat))
        } else {
            None
        };

    let floor_rat = num_rational::BigRational::from_integer(num_bigint::BigInt::from(floor));
    let ceil_val = floor
        .checked_add(1)
        .ok_or(cert::ViprError::CapacityOverflow)?;
    let ceil_rat = num_rational::BigRational::from_integer(num_bigint::BigInt::from(ceil_val));

    let arm0_ctx = SplitArmInput {
        origin_id,
        arm: &arms[0],
        split_terms: &split_terms,
        asm_rhs: &floor_rat,
        asm_side: domain::Side::Upper,
    };
    let mut arm0 = combine_split_arm::<S, B>(basis, active, &arm0_ctx)?;

    let arm1_ctx = SplitArmInput {
        origin_id,
        arm: &arms[1],
        split_terms: &split_terms,
        asm_rhs: &ceil_rat,
        asm_side: domain::Side::Lower,
    };
    let mut arm1 = combine_split_arm::<S, B>(basis, active, &arm1_ctx)?;

    if arm0.terms != arm1.terms {
        return Err(cert::ViprError::UnsupportedCutProof(origin_id));
    }

    let final_rhs = (&arm0.rhs).max(&arm1.rhs).clone();
    if let Some((expected_terms, cut_upper_rat)) = expected_target
        && (arm0.terms != expected_terms || final_rhs > cut_upper_rat)
    {
        return Err(cert::ViprError::UnsupportedCutProof(origin_id));
    }

    let arm0_asm = sink.push_assumption(basis::ViprConstraintSpec::new(
        basis::ViprSense::AtMost,
        floor_rat,
        Some(split_terms.clone()),
    ))?;
    let arm1_asm = sink.push_assumption(basis::ViprConstraintSpec::new(
        basis::ViprSense::AtLeast,
        ceil_rat,
        Some(split_terms),
    ))?;

    if !arm0.asm_net.is_zero() {
        arm0.refs.push((arm0_asm.clone(), arm0.asm_net));
    }
    if !arm1.asm_net.is_zero() {
        arm1.refs.push((arm1_asm.clone(), arm1.asm_net));
    }

    let arm0_derived = sink.push_linear(
        basis::ViprConstraintSpec::new(
            basis::ViprSense::AtMost,
            arm0.rhs,
            Some(arm0.terms.clone()),
        ),
        arm0.refs,
    )?;
    let arm1_derived = sink.push_linear(
        basis::ViprConstraintSpec::new(basis::ViprSense::AtMost, arm1.rhs, Some(arm1.terms)),
        arm1.refs,
    )?;

    sink.push_unsplit(
        basis::ViprConstraintSpec::new(basis::ViprSense::AtMost, final_rhs, Some(arm0.terms)),
        arm0_derived,
        arm0_asm,
        arm1_derived,
        arm1_asm,
    )
}

struct SplitArmInput<'a> {
    origin_id: Option<constraint::Id>,
    arm: &'a cut_proof::SplitArm,
    split_terms: &'a [(usize, num_rational::BigRational)],
    asm_rhs: &'a num_rational::BigRational,
    asm_side: domain::Side,
}

struct CombinedArm<R> {
    terms: Vec<(usize, num_rational::BigRational)>,
    refs: Vec<(R, num_rational::BigRational)>,
    rhs: num_rational::BigRational,
    asm_net: num_rational::BigRational,
}

fn combine_split_arm<S: basis::ProofSink, B: basis::BoundTable<S::Ref>>(
    basis: &basis::ProblemBasis,
    active: &B,
    input: &SplitArmInput<'_>,
) -> Result<CombinedArm<S::Ref>, cert::ViprError> {
    if input.arm.divisor <= 0 {
        return Err(cert::ViprError::UnsupportedCutProof(input.origin_id));
    }

    let div_rat =
        num_rational::BigRational::from_integer(num_bigint::BigInt::from(input.arm.divisor));
    let mut acc = CutCombinationAcc::<S::Ref>::new();
    let mut asm_net = num_rational::BigRational::zero();

    for (premise, weight) in &input.arm.premises {
        if *weight == 0 {
            continue;
        }
        if *weight < 0 {
            return Err(cert::ViprError::UnsupportedCutProof(input.origin_id));
        }
        let mag =
            num_rational::BigRational::from_integer(num_bigint::BigInt::from(*weight)) / &div_rat;
        match *premise {
            cut_proof::SplitPremise::Assumed => {
                let signed = match input.asm_side {
                    domain::Side::Upper => mag,
                    domain::Side::Lower => -mag,
                };
                asm_net += &signed;
                for (col_slot, coeff) in input.split_terms {
                    acc.add_term(*col_slot, &signed * coeff);
                }
                acc.rhs += &signed * input.asm_rhs;
            }
            cut_proof::SplitPremise::Row(cut_proof::RowPremise::Problem {
                constraint,
                side,
                divisor: row_div,
                ..
            }) => {
                if row_div <= 0 {
                    return Err(cert::ViprError::UnsupportedCutProof(input.origin_id));
                }
                let r_mult = mag
                    / num_rational::BigRational::from_integer(num_bigint::BigInt::from(row_div));
                let signed = match side {
                    domain::Side::Upper => r_mult,
                    domain::Side::Lower => -r_mult,
                };
                acc.add_problem_row(basis, constraint, side, signed)?;
            }
            cut_proof::SplitPremise::Row(cut_proof::RowPremise::Cut { .. }) => {
                return Err(cert::ViprError::UnsupportedCutProof(input.origin_id));
            }
            cut_proof::SplitPremise::Column(cp) => {
                acc.add_column_premise(basis, active, cp, mag)?;
            }
        }
    }

    let mut out = acc.finish::<S>();
    out.asm_net = asm_net;

    Ok(out)
}

#[derive(Default)]
struct CutCombinationAcc<R> {
    col_terms: BTreeMap<usize, num_rational::BigRational>,
    global_refs: BTreeMap<u32, num_rational::BigRational>,
    table_refs: Vec<(R, num_rational::BigRational)>,
    rhs: num_rational::BigRational,
}

impl<R: Clone> CutCombinationAcc<R> {
    fn new() -> Self {
        Self {
            col_terms: BTreeMap::new(),
            global_refs: BTreeMap::new(),
            table_refs: Vec::new(),
            rhs: num_rational::BigRational::zero(),
        }
    }

    fn add_term(&mut self, col_slot: usize, delta: num_rational::BigRational) {
        if delta.is_zero() {
            return;
        }
        let entry = self
            .col_terms
            .entry(col_slot)
            .or_insert_with(num_rational::BigRational::zero);
        *entry += delta;
    }

    fn add_problem_row(
        &mut self,
        basis: &basis::ProblemBasis,
        cid: constraint::Id,
        side: domain::Side,
        signed_mult: num_rational::BigRational,
    ) -> Result<(), cert::ViprError> {
        let (step, axiom_rhs) = basis.pick_row_axiom_for_side(cid.slot(), side)?;
        let con = basis.axiom_constraint(step)?;
        let Some(terms) = con.terms() else {
            return Err(cert::ViprError::UnknownReference);
        };
        let r_entry = self
            .global_refs
            .entry(step.get())
            .or_insert_with(num_rational::BigRational::zero);
        *r_entry += &signed_mult;
        self.rhs += &signed_mult * axiom_rhs;
        for (col_slot, coeff) in terms {
            self.add_term(*col_slot, &signed_mult * coeff);
        }

        Ok(())
    }

    fn add_column_premise<B: basis::BoundTable<R>>(
        &mut self,
        basis: &basis::ProblemBasis,
        active: &B,
        cp: cut_proof::ColumnPremise,
        pos_weight: num_rational::BigRational,
    ) -> Result<(), cert::ViprError> {
        let col_slot = cp.column.slot();
        let wanted = num_rational::BigRational::from_integer(num_bigint::BigInt::from(cp.value));

        let (signed, val, step_ref) = match cp.side {
            domain::Side::Upper => {
                if let Some((b_ref, b_val)) = active.upper_bound(col_slot)
                    && *b_val == wanted
                {
                    (pos_weight, b_val.clone(), BoundRefKind::Table(b_ref))
                } else if let Some(global) = basis
                    .axioms
                    .col_upper
                    .get(col_slot)
                    .and_then(|o| o.as_ref())
                    && global.value == wanted
                {
                    (
                        pos_weight,
                        global.value.clone(),
                        BoundRefKind::Global(global.step),
                    )
                } else {
                    return Err(cert::ViprError::MissingBoundAxiom { col: col_slot });
                }
            }
            domain::Side::Lower => {
                let neg = -pos_weight;
                if let Some((b_ref, b_val)) = active.lower_bound(col_slot)
                    && *b_val == wanted
                {
                    (neg, b_val.clone(), BoundRefKind::Table(b_ref))
                } else if let Some(global) = basis
                    .axioms
                    .col_lower
                    .get(col_slot)
                    .and_then(|o| o.as_ref())
                    && global.value == wanted
                {
                    (neg, global.value.clone(), BoundRefKind::Global(global.step))
                } else {
                    return Err(cert::ViprError::MissingBoundAxiom { col: col_slot });
                }
            }
        };

        self.add_term(col_slot, signed.clone());
        self.rhs += &signed * val;
        match step_ref {
            BoundRefKind::Global(id) => {
                let entry = self
                    .global_refs
                    .entry(id.get())
                    .or_insert_with(num_rational::BigRational::zero);
                *entry += signed;
            }
            BoundRefKind::Table(r) => {
                self.table_refs.push((r, signed));
            }
        }

        Ok(())
    }

    fn finish<S: basis::ProofSink<Ref = R>>(self) -> CombinedArm<R> {
        let terms = self
            .col_terms
            .into_iter()
            .filter(|(_, v)| !v.is_zero())
            .collect();
        let mut refs: Vec<(R, num_rational::BigRational)> = self
            .global_refs
            .into_iter()
            .filter(|(_, m)| !m.is_zero())
            .map(|(idx, m)| (S::global_ref(basis::ProofStepId::new(idx)), m))
            .collect();
        for (r, m) in self.table_refs {
            if !m.is_zero() {
                refs.push((r, m));
            }
        }

        CombinedArm {
            terms,
            refs,
            rhs: self.rhs,
            asm_net: num_rational::BigRational::zero(),
        }
    }
}

enum BoundRefKind<R> {
    Global(basis::ProofStepId),
    Table(R),
}
