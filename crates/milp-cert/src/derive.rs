//! Exact VIPR 1.0 derivation combinators for Farkas rays, dual bounds, crossed boxes,
//! unreachable rows, and separated cutting planes.

use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;

use num_traits::{Signed as _, Zero as _};

use milp_core::clock;
use milp_core::problem::{self, constraint};
use milp_core::space::validity;
use milp_exact::linear;
use milp_exact::number;
use milp_model::kernel::{cut, cut_proof};
use milp_model::lp_bridge::basis as lp_basis;

use crate::{self as cert, basis, dag, derive_cut};

/// Appends one node directly onto raw DAG storage with deterministic capacity verification.
pub(crate) fn push_node_raw(
    nodes: &mut Vec<basis::ProofNode>,
    step_scopes: &mut Vec<dag::StepScope>,
    kind: basis::ProofNodeKind,
    scope: dag::StepScope,
) -> Result<basis::ProofStepId, cert::ViprError> {
    let raw = u32::try_from(nodes.len()).map_err(|_| cert::ViprError::CapacityOverflow)?;
    let id = basis::ProofStepId::new(raw);
    nodes.push(basis::ProofNode::new(id, kind));
    step_scopes.push(scope);

    Ok(id)
}

/// Derives an exact `Absurd` (`0 >= +margin`) proof step from problem constraint multipliers and
/// active column bounds.
pub fn derive_farkas_with<S: basis::ProofSink, B: basis::BoundTable<S::Ref>>(
    basis: &basis::ProblemBasis,
    problem: &problem::Problem,
    active: &B,
    row_multipliers: &[(constraint::Id, number::Rational)],
    sink: &mut S,
) -> Result<S::Ref, cert::ViprError> {
    let rational_mults: Vec<(constraint::Id, num_rational::BigRational)> = row_multipliers
        .iter()
        .map(|&(cid, ref r)| (cid, r.to_big_rational()))
        .collect();

    if let Ok(step) = derive_farkas_direct(basis, problem, active, &rational_mults, sink) {
        return Ok(step);
    }

    let negated: Vec<(constraint::Id, num_rational::BigRational)> = rational_mults
        .into_iter()
        .map(|(cid, r)| (cid, -r))
        .collect();

    derive_farkas_direct(basis, problem, active, &negated, sink)
}

/// Derives an exact `Absurd` proof step from conflicting active column bounds `L > U`.
pub fn derive_crossed_bound_with<S: basis::ProofSink, B: basis::BoundTable<S::Ref>>(
    active: &B,
    col_slot: usize,
    sink: &mut S,
) -> Result<S::Ref, cert::ViprError> {
    let (lo_ref, lo_val) = active
        .lower_bound(col_slot)
        .ok_or(cert::ViprError::MissingBoundAxiom { col: col_slot })?;
    let (hi_ref, hi_val) = active
        .upper_bound(col_slot)
        .ok_or(cert::ViprError::MissingBoundAxiom { col: col_slot })?;

    if lo_val <= hi_val {
        return Err(cert::ViprError::NonContradictoryFarkas);
    }

    let gap = lo_val - hi_val;
    let one = num_rational::BigRational::from_integer(num_bigint::BigInt::from(1));
    let neg_one = num_rational::BigRational::from_integer(num_bigint::BigInt::from(-1));

    sink.push_linear(
        basis::ViprConstraintSpec::new(basis::ViprSense::AtLeast, gap, Some(Vec::new())),
        vec![(lo_ref, one), (hi_ref, neg_one)],
    )
}

/// Scans all columns in `active` for any crossed bound pair `L > U` and derives `Absurd`.
pub fn derive_any_crossed_bound_with<S: basis::ProofSink, B: basis::BoundTable<S::Ref>>(
    active: &B,
    sink: &mut S,
) -> Result<Option<S::Ref>, cert::ViprError> {
    for col_slot in 0..active.col_count() {
        if let (Some((_, lo)), Some((_, hi))) =
            (active.lower_bound(col_slot), active.upper_bound(col_slot))
            && lo > hi
        {
            return derive_crossed_bound_with(active, col_slot, sink).map(Some);
        }
    }

    Ok(None)
}

/// Derives a 1-row Farkas contradiction when column bounds alone make `constraint_id` impossible.
pub fn derive_unreachable_row_with<S: basis::ProofSink, B: basis::BoundTable<S::Ref>>(
    basis: &basis::ProblemBasis,
    problem: &problem::Problem,
    active: &B,
    constraint_id: constraint::Id,
    sink: &mut S,
) -> Result<S::Ref, cert::ViprError> {
    let one = number::Rational::one();
    let neg_one = number::Rational::new(-1, 1).map_err(|_| cert::ViprError::CapacityOverflow)?;

    if let Ok(step) = derive_farkas_with(basis, problem, active, &[(constraint_id, neg_one)], sink)
    {
        return Ok(step);
    }

    derive_farkas_with(basis, problem, active, &[(constraint_id, one)], sink)
}

/// Derives an exact objective lower bound `c^T x >= bound` from LP constraint duals and active
/// column bounds.
pub fn derive_dual_bound_with<S: basis::ProofSink, B: basis::BoundTable<S::Ref>>(
    basis: &basis::ProblemBasis,
    problem: &problem::Problem,
    active: &B,
    row_duals: &[(constraint::Id, number::Rational)],
    sink: &mut S,
) -> Result<(S::Ref, num_rational::BigRational), cert::ViprError> {
    let rational_duals: Vec<(constraint::Id, num_rational::BigRational)> = row_duals
        .iter()
        .map(|&(cid, ref r)| (cid, r.to_big_rational()))
        .collect();

    if let Ok(ok) = derive_dual_bound_rational_with(basis, problem, active, &rational_duals, sink) {
        return Ok(ok);
    }

    let negated: Vec<(constraint::Id, num_rational::BigRational)> = rational_duals
        .into_iter()
        .map(|(cid, r)| (cid, -r))
        .collect();

    derive_dual_bound_rational_with(basis, problem, active, &negated, sink)
}

/// Attempts to derive an exact objective lower bound from supplied LP duals, returning `None` if
/// required bounds are missing.
pub fn try_derive_dual_bound_from_duals_with<S: basis::ProofSink, B: basis::BoundTable<S::Ref>>(
    basis: &basis::ProblemBasis,
    problem: &problem::Problem,
    active: &B,
    row_duals: &[(constraint::Id, number::Rational)],
    sink: &mut S,
) -> Result<Option<(S::Ref, num_rational::BigRational)>, cert::ViprError> {
    match derive_dual_bound_with(basis, problem, active, row_duals, sink) {
        Ok(res) => Ok(Some(res)),
        Err(
            cert::ViprError::MissingBoundAxiom { .. }
            | cert::ViprError::UnknownReference
            | cert::ViprError::NonCertifiableLeafLp(_),
        ) => Ok(None),
        Err(err) => Err(err),
    }
}

/// Default deterministic sparse Markowitz step cap for exact basis dual solves `B^T y = c_B`.
pub const DEFAULT_BASIS_SOLVE_STEP_LIMIT: u64 = 1_000_000;

/// Solves `B^T y = c_B` exactly from an optimal simplex [`basis::BasisPartition`] and derives
/// `c^T x >= bound` when every nonbasic multiplier obeys weak-duality signs and finite boxes.
///
/// Uses [`DEFAULT_BASIS_SOLVE_STEP_LIMIT`] to bound exact sparse elimination work.
pub fn try_derive_dual_bound_from_basis_with<S: basis::ProofSink, B: basis::BoundTable<S::Ref>>(
    basis: &basis::ProblemBasis,
    problem: &problem::Problem,
    active: &B,
    partition: &basis::BasisPartition,
    sink: &mut S,
) -> Result<Option<(S::Ref, num_rational::BigRational)>, cert::ViprError> {
    try_derive_dual_bound_from_basis_bounded_with(
        basis,
        problem,
        active,
        partition,
        DEFAULT_BASIS_SOLVE_STEP_LIMIT,
        None,
        sink,
    )
}

/// Bounded variant of [`try_derive_dual_bound_from_basis_with`] enforcing `step_limit` on exact
/// sparse elimination and honoring an optional cooperative `abort` flag.
pub fn try_derive_dual_bound_from_basis_bounded_with<
    S: basis::ProofSink,
    B: basis::BoundTable<S::Ref>,
>(
    basis: &basis::ProblemBasis,
    problem: &problem::Problem,
    active: &B,
    partition: &basis::BasisPartition,
    step_limit: u64,
    abort: Option<&clock::CancelToken>,
    sink: &mut S,
) -> Result<Option<(S::Ref, num_rational::BigRational)>, cert::ViprError> {
    let mut nonbasic_rows = Vec::new();
    for &(cid, status) in &partition.linear_row_statuses {
        if status != lp_basis::BasisStatus::Basic {
            nonbasic_rows.push(cid);
        }
    }

    let mut obj_by_col = BTreeMap::new();
    for &(col_slot, ref coeff) in basis.objective_terms() {
        obj_by_col.insert(col_slot, coeff.clone());
    }

    let basic_cols: Vec<usize> = partition
        .col_statuses
        .iter()
        .enumerate()
        .filter_map(|(slot, &status)| (status == lp_basis::BasisStatus::Basic).then_some(slot))
        .collect();

    if basic_cols.len() != nonbasic_rows.len() {
        return Ok(None);
    }

    if nonbasic_rows.is_empty() {
        return match derive_dual_bound_rational_with(basis, problem, active, &[], sink) {
            Ok(res) => Ok(Some(res)),
            Err(cert::ViprError::MissingBoundAxiom { .. }) => Ok(None),
            Err(err) => Err(err),
        };
    }

    let mut row_slot_by_unknown = Vec::with_capacity(nonbasic_rows.len());
    let mut unknown_by_col_terms: BTreeMap<usize, Vec<(usize, num_rational::BigRational)>> =
        BTreeMap::new();

    for (u_idx, &cid) in nonbasic_rows.iter().enumerate() {
        let Some(con) = problem.constraints().get(cid) else {
            return Err(cert::ViprError::UnknownReference);
        };
        row_slot_by_unknown.push(cid);
        for (col_slot, coeff) in constraint_terms(con) {
            if partition.col_statuses.get(col_slot) == Some(&lp_basis::BasisStatus::Basic) {
                unknown_by_col_terms
                    .entry(col_slot)
                    .or_default()
                    .push((u_idx, coeff));
            }
        }
    }

    let mut equations = Vec::with_capacity(basic_cols.len());
    for col_slot in basic_cols {
        let mut lhs = BTreeMap::new();
        if let Some(entries) = unknown_by_col_terms.get(&col_slot) {
            for (u_idx, coeff) in entries {
                lhs.entry(*u_idx)
                    .and_modify(|acc| *acc += coeff)
                    .or_insert_with(|| coeff.clone());
            }
        }
        let rhs = obj_by_col
            .get(&col_slot)
            .cloned()
            .unwrap_or_else(num_rational::BigRational::zero);
        equations.push((lhs, rhs));
    }

    let Some(solved) = linear::solve_rational(
        equations,
        linear::Limit::Steps(step_limit),
        abort.map(clock::CancelToken::as_atomic),
    ) else {
        return Ok(None);
    };

    let mut row_duals = Vec::new();
    for (u_idx, &cid) in row_slot_by_unknown.iter().enumerate() {
        if let Some(mult) = solved.solution.get(&u_idx)
            && !mult.is_zero()
        {
            row_duals.push((cid, mult.clone()));
        }
    }

    match derive_dual_bound_rational_with(basis, problem, active, &row_duals, sink) {
        Ok(res) => Ok(Some(res)),
        Err(
            cert::ViprError::MissingBoundAxiom { .. }
            | cert::ViprError::UnknownReference
            | cert::ViprError::NonCertifiableLeafLp(_),
        ) => Ok(None),
        Err(err) => Err(err),
    }
}

struct GlobalAxiomBounds<'a, S>(&'a basis::ProblemBasis, PhantomData<fn() -> S>);

impl<S: basis::ProofSink> basis::BoundTable<S::Ref> for GlobalAxiomBounds<'_, S> {
    fn col_count(&self) -> usize {
        self.0
            .axioms
            .col_lower
            .len()
            .min(self.0.axioms.col_upper.len())
    }

    fn lower_bound(&self, col_slot: usize) -> Option<(S::Ref, &num_rational::BigRational)> {
        self.0
            .axioms
            .col_lower
            .get(col_slot)
            .and_then(|o| o.as_ref())
            .map(|b| (S::global_ref(b.step), &b.value))
    }

    fn upper_bound(&self, col_slot: usize) -> Option<(S::Ref, &num_rational::BigRational)> {
        self.0
            .axioms
            .col_upper
            .get(col_slot)
            .and_then(|o| o.as_ref())
            .map(|b| (S::global_ref(b.step), &b.value))
    }
}

/// Derives an exact VIPR cutting-plane step inside `sink` from a separated [`cut::Cut`]'s
/// [`cut_proof::ViprDerivationKind`] metadata.
pub fn derive_cut_with<S: basis::ProofSink, B: basis::BoundTable<S::Ref>>(
    basis: &basis::ProblemBasis,
    active: &B,
    cut_obj: &cut::Cut,
    sink: &mut S,
) -> Result<S::Ref, cert::ViprError> {
    let meta = cut_obj.vipr_metadata();
    let is_global = cut_obj.proof().validity().region() == validity::Region::Global;

    match &meta.kind {
        cut_proof::ViprDerivationKind::LinearOrRounded {
            rounded,
            divisor,
            rows,
            ..
        } => {
            let origin_id = rows.iter().find_map(|(rp, _)| match *rp {
                cut_proof::RowPremise::Problem { constraint, .. } => Some(constraint),
                cut_proof::RowPremise::Cut { .. } => None,
            });
            let spec = derive_cut::LinearCutSpec {
                origin_id,
                cut_terms: &meta.terms,
                cut_upper: meta.upper,
                rounded: *rounded,
                divisor: *divisor,
                rows,
            };
            if is_global {
                let global = GlobalAxiomBounds::<S>(basis, PhantomData);
                derive_cut::derive_linear_or_rounded_cut(basis, &global, &spec, sink)
            } else {
                derive_cut::derive_linear_or_rounded_cut(basis, active, &spec, sink)
            }
        }
        cut_proof::ViprDerivationKind::DisjunctiveUnsplit {
            disjunction,
            floor,
            arms,
        } => {
            let spec = derive_cut::SplitCutSpec {
                origin_id: None,
                cut_terms: Some(&meta.terms),
                cut_upper: Some(meta.upper),
                disjunction,
                floor: *floor,
                arms,
            };
            if is_global {
                let global = GlobalAxiomBounds::<S>(basis, PhantomData);
                derive_cut::derive_split_cut(basis, &global, &spec, sink)
            } else {
                derive_cut::derive_split_cut(basis, active, &spec, sink)
            }
        }
        cut_proof::ViprDerivationKind::Relaxed | cut_proof::ViprDerivationKind::Uncertified => {
            Err(cert::ViprError::UnsupportedCutProof(None))
        }
    }
}

fn derive_farkas_direct<S: basis::ProofSink, B: basis::BoundTable<S::Ref>>(
    basis: &basis::ProblemBasis,
    problem: &problem::Problem,
    active: &B,
    row_multipliers: &[(constraint::Id, num_rational::BigRational)],
    sink: &mut S,
) -> Result<S::Ref, cert::ViprError> {
    let mut row_seen: BTreeMap<u32, num_rational::BigRational> = BTreeMap::new();
    let mut col_sum: BTreeMap<usize, num_rational::BigRational> = BTreeMap::new();
    let mut rhs = num_rational::BigRational::zero();

    for (cid, mult) in row_multipliers {
        if mult.is_zero() {
            continue;
        }
        let Some(con) = problem.constraints().get(*cid) else {
            return Err(cert::ViprError::UnknownReference);
        };
        let (axiom_step, axiom_rhs) = basis.pick_row_axiom(cid.slot(), mult)?;
        let entry = row_seen
            .entry(axiom_step.get())
            .or_insert_with(num_rational::BigRational::zero);
        *entry += mult;
        rhs += mult * axiom_rhs;
        for (col_slot, coeff) in constraint_terms(con) {
            let c_entry = col_sum
                .entry(col_slot)
                .or_insert_with(num_rational::BigRational::zero);
            *c_entry += mult * coeff;
        }
    }

    let mut ref_terms: Vec<(S::Ref, num_rational::BigRational)> = row_seen
        .into_iter()
        .filter(|(_, m)| !m.is_zero())
        .map(|(idx, m)| (S::global_ref(basis::ProofStepId::new(idx)), m))
        .collect();

    for (col_slot, net) in col_sum {
        if net.is_zero() {
            continue;
        }
        let delta = -net;
        rhs += add_column_bound_ref_at_least::<S, B>(active, col_slot, &delta, &mut ref_terms)?;
    }

    if !rhs.is_positive() {
        return Err(cert::ViprError::NonContradictoryFarkas);
    }

    sink.push_linear(
        basis::ViprConstraintSpec::new(basis::ViprSense::AtLeast, rhs, Some(Vec::new())),
        ref_terms,
    )
}

fn derive_dual_bound_rational_with<S: basis::ProofSink, B: basis::BoundTable<S::Ref>>(
    basis: &basis::ProblemBasis,
    problem: &problem::Problem,
    active: &B,
    row_duals: &[(constraint::Id, num_rational::BigRational)],
    sink: &mut S,
) -> Result<(S::Ref, num_rational::BigRational), cert::ViprError> {
    let mut ref_terms: Vec<(S::Ref, num_rational::BigRational)> = Vec::new();
    let mut row_seen: BTreeMap<u32, num_rational::BigRational> = BTreeMap::new();
    let mut s_by_col: BTreeMap<usize, num_rational::BigRational> = BTreeMap::new();
    let mut rhs = num_rational::BigRational::zero();

    for (cid, mult) in row_duals {
        if mult.is_zero() {
            continue;
        }
        let Some(con) = problem.constraints().get(*cid) else {
            return Err(cert::ViprError::UnknownReference);
        };
        let (axiom_step, axiom_rhs) = basis.pick_row_axiom(cid.slot(), mult)?;
        let entry = row_seen
            .entry(axiom_step.get())
            .or_insert_with(num_rational::BigRational::zero);
        *entry += mult;
        rhs += mult * axiom_rhs;
        for (col_slot, coeff) in constraint_terms(con) {
            let s_entry = s_by_col
                .entry(col_slot)
                .or_insert_with(num_rational::BigRational::zero);
            *s_entry += mult * coeff;
        }
    }

    for (step_idx, mult) in row_seen {
        if !mult.is_zero() {
            ref_terms.push((S::global_ref(basis::ProofStepId::new(step_idx)), mult));
        }
    }

    let mut c_by_col: BTreeMap<usize, num_rational::BigRational> = BTreeMap::new();
    for &(col_slot, ref coeff) in basis.objective_terms() {
        let entry = c_by_col
            .entry(col_slot)
            .or_insert_with(num_rational::BigRational::zero);
        *entry += coeff;
    }

    let mut all_cols: BTreeSet<usize> = c_by_col.keys().copied().collect();
    all_cols.extend(s_by_col.keys().copied());
    for col_slot in all_cols {
        let c_val = c_by_col
            .get(&col_slot)
            .cloned()
            .unwrap_or_else(num_rational::BigRational::zero);
        let s_val = s_by_col
            .get(&col_slot)
            .cloned()
            .unwrap_or_else(num_rational::BigRational::zero);
        let delta = c_val - s_val;
        if delta.is_zero() {
            continue;
        }
        rhs += add_column_bound_ref_at_least::<S, B>(active, col_slot, &delta, &mut ref_terms)?;
    }

    let lin_step = sink.push_linear(
        basis::ViprConstraintSpec::objective_at_least(rhs.clone()),
        ref_terms,
    )?;

    if let Some(grid) = basis.objective_grid()
        && grid > 0
    {
        let g_rat = num_rational::BigRational::from_integer(num_bigint::BigInt::from(grid));
        let inv_g = num_rational::BigRational::from_integer(num_bigint::BigInt::from(1)) / &g_rat;
        let scaled_ceil = (&rhs * &inv_g).ceil();
        let lifted = &scaled_ceil * &g_rat;
        if lifted > rhs {
            let scaled_terms: Vec<(usize, num_rational::BigRational)> = basis
                .objective_terms()
                .iter()
                .map(|(col, coeff)| (*col, coeff * &inv_g))
                .collect();
            let integer_cols = integer_col_set(basis);
            let can_round = scaled_terms.iter().all(|(col, coeff)| {
                integer_cols.get(*col).copied().unwrap_or(false) && coeff.is_integer()
            });
            if can_round {
                let rnd_step = sink.push_rounded(
                    basis::ViprConstraintSpec::new(
                        basis::ViprSense::AtLeast,
                        scaled_ceil,
                        Some(scaled_terms),
                    ),
                    vec![(lin_step, inv_g)],
                )?;
                let final_step = if grid == 1 {
                    rnd_step
                } else {
                    sink.push_linear(
                        basis::ViprConstraintSpec::objective_at_least(lifted.clone()),
                        vec![(rnd_step, g_rat)],
                    )?
                };
                return Ok((final_step, lifted));
            }
        }
    }

    Ok((lin_step, rhs))
}

pub(crate) fn integer_col_set(basis: &basis::ProblemBasis) -> Vec<bool> {
    let n = basis.vipr_problem().names().len();
    let mut flags = vec![false; n];
    for &idx in basis.vipr_problem().integer() {
        if let Some(slot) = flags.get_mut(idx) {
            *slot = true;
        }
    }

    flags
}

fn add_column_bound_ref_at_least<S: basis::ProofSink, B: basis::BoundTable<S::Ref>>(
    active: &B,
    col_slot: usize,
    delta: &num_rational::BigRational,
    ref_terms: &mut Vec<(S::Ref, num_rational::BigRational)>,
) -> Result<num_rational::BigRational, cert::ViprError> {
    let (b_ref, b_val) = if delta.is_positive() {
        active
            .lower_bound(col_slot)
            .ok_or(cert::ViprError::MissingBoundAxiom { col: col_slot })?
    } else {
        active
            .upper_bound(col_slot)
            .ok_or(cert::ViprError::MissingBoundAxiom { col: col_slot })?
    };

    ref_terms.push((b_ref, delta.clone()));

    Ok(delta * b_val)
}

fn constraint_terms(con: &constraint::Constraint) -> Vec<(usize, num_rational::BigRational)> {
    match con.kind() {
        constraint::ConstraintKind::Linear(lin) => lin
            .terms()
            .iter()
            .map(|&(c, coeff)| {
                (
                    c.slot(),
                    num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff)),
                )
            })
            .collect(),
        constraint::ConstraintKind::Cardinality(card) => card
            .columns()
            .iter()
            .map(|&c| {
                (
                    c.slot(),
                    num_rational::BigRational::from_integer(num_bigint::BigInt::from(1)),
                )
            })
            .collect(),
        _ => Vec::new(),
    }
}
