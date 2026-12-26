//! Exact integer arithmetic, bound-side views, Chvátal-Gomory / MIR rounding, and dynamism repair.
//!
//! All bound deduction, scaling, rounding, and tiny-term relaxation here operates strictly in
//! checked `i128` arithmetic (promoting only through exact [`integer`] GCD/LCM routines) so cut
//! validity never rests on floating-point tolerances.
//!
//! # References
//!
//! - Hugues Marchand, Laurence A. Wolsey (2001). Aggregation and mixed integer rounding to solve
//!   MIPs. Operations Research 49(3):363-371.
//! - George L. Nemhauser, Laurence A. Wolsey (1988). Integer and Combinatorial Optimization.
//!   Wiley, New York.

mod bounds;
pub(crate) mod coarsen;
mod dynamism;
mod mir;
pub(crate) mod shifted;

use std::borrow::Cow;
use std::iter;

use milp_core::domain;
use milp_core::problem::{self, column};
use milp_core::space::{node as space_node, validity};
use milp_core::util;
use milp_exact::integer;
use milp_model::kernel::{cut, cut_proof as pf};
use milp_model::policy;

use crate::env as separate;

pub use self::bounds::{
    BoundSides, Shift, SideAuthority, read_col_bound_sides, read_row_bound_sides,
    read_session_col_bound_sides, read_session_row_bound_sides,
};
pub use self::mir::MirRounding;

/// Largest coefficient magnitude the LP engine accepts without losing precision.
const MAX_ENGINE_COEFF: u128 = 1 << 40;

/// Exact problem, bound-side, lineage, validity, and certification context for fallback cut finalization.
#[derive(Clone, Copy)]
pub(crate) struct FallbackContext<'a> {
    pub(crate) problem: &'a problem::Problem,
    pub(crate) bound_sides: &'a [BoundSides],
    pub(crate) lineage: Option<&'a space_node::Lineage>,
    pub(crate) node_validity: Option<validity::Validity>,
    pub(crate) certified: policy::CertifiedMode,
}

impl FallbackContext<'_> {
    /// Returns `built` with evidence a VIPR checker accepts, or unchanged outside VIPR mode.
    fn certify(&self, built: cut::Cut) -> Option<cut::Cut> {
        if matches!(self.certified, policy::CertifiedMode::Vipr) {
            return verify_vipr_cut(self, built);
        }
        Some(built)
    }
}

/// Exact variable-bound substitution (`var <=/>= factor * binary + offset`) used to absorb an
/// unbounded remainder column during power-of-two coefficient relaxation.
#[derive(Clone, Debug)]
pub(crate) struct RemainderSub {
    pub(crate) side: domain::Side,
    pub(crate) binary: column::Id,
    pub(crate) factor: i128,
    pub(crate) offset: i128,
    pub(crate) row_premises: Vec<(pf::RowPremise, i128)>,
    pub(crate) col_premises: Vec<(pf::ColumnPremise, i128)>,
    pub(crate) validity: validity::Validity,
}

pub(super) struct SubstitutedRemainders<'a> {
    pub(super) deriv: Cow<'a, Derivation>,
    pub(super) extra_rows: Vec<(pf::RowPremise, i128)>,
    pub(super) extra_cols: Vec<(pf::ColumnPremise, i128)>,
    pub(super) validity: Option<validity::Validity>,
}

/// Sort comparisons paid for by one [`milp_core::clock::CounterFamily::Cut`] operation.
///
/// A Cut operation prices one term-level step of exact cut assembly (a checked `i128`
/// multiply-add plus its bookkeeping). One comparison-and-move level of a stable sort, or one
/// level of an ordered-map descent, over `(column, i128)` terms costs about a sixteenth of that:
/// roughly `1.5` to `2.5` ns per element per `log2` level for the sort and about `4` ns for the
/// map, against the `25` to `90` ns per Cut operation that the separators average under the
/// default family weights.
const SORT_COMPARISONS_PER_CUT_OP: u64 = 16;

/// Work charged for one sweep over `len` contiguous terms: a quarter operation each, at least one.
pub(crate) fn sweep_ops(len: usize) -> u64 {
    util::sat_u64(len.div_ceil(4).max(1))
}

/// Deterministic Cut-operation count for canonicalizing `len` raw `(column, coeff)` terms into a
/// [`Derivation`]: one operation per term for the adjacent-merge sweep, plus the
/// `len * ceil(log2 len)` comparisons of the sort priced at
/// `1 / SORT_COMPARISONS_PER_CUT_OP` operation each (at least `1` in total).
///
/// Callers charge this count in [`milp_core::clock::CounterFamily::Cut`] units right where they
/// build a derivation from `len` raw terms, so exact cut assembly is priced by the data it
/// touches instead of by the separator's candidate count. Pricing each comparison as a whole
/// Cut operation would bill a pass several times its cost and starve the separator inside its
/// family budget.
#[must_use]
pub fn merge_ops(len: usize) -> u64 {
    let n = util::sat_u64(len).max(1);
    let log2_ceil = u64::from(u64::BITS - n.saturating_sub(1).leading_zeros()).max(1);
    n.saturating_add(
        n.saturating_mul(log2_ceil)
            .div_ceil(SORT_COMPARISONS_PER_CUT_OP),
    )
}

// Orders `raw_terms` by column (duplicate columns accumulate in input order, so overflow behaves
// exactly like an ordered map fold), merges duplicates with checked addition, and drops zero
// coefficients. Input in strictly ascending column order, as most is, has nothing to merge and is
// handed back in place. Returns `None` on coefficient overflow.
pub(crate) fn merge_sorted_terms(
    mut raw_terms: Vec<(column::Id, i128)>,
) -> Option<Vec<(column::Id, i128)>> {
    raw_terms.retain(|&(_, c)| c != 0);
    if raw_terms.is_sorted_by(|l, r| l.0 < r.0) {
        return Some(raw_terms);
    }
    // The column over the input position: four times smaller than a term, and never equal.
    let mut order: Vec<u64> = raw_terms
        .iter()
        .zip(0_u32..)
        .map(|(&(col, _), at)| (u64::from(col.get()) << 32) | u64::from(at))
        .collect();
    order.sort_unstable();

    let mut merged: Vec<(column::Id, i128)> = Vec::with_capacity(raw_terms.len());
    for key in order {
        let &(col, coeff) = raw_terms.get(usize::try_from(key & u64::from(u32::MAX)).ok()?)?;
        match merged.last_mut() {
            Some((at, held)) if *at == col => *held = held.checked_add(coeff)?,
            _ => merged.push((col, coeff)),
        }
    }
    merged.retain(|&(_, c)| c != 0);

    Some(merged)
}

/// Quality of a cut that has not been built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CutPreview {
    pub(crate) efficacy: f64,
    pub(crate) dynamism: u128,
}

/// Canonicalized sparse integer linear inequality `sum_j a_j x_j <= upper` ready for proof/cut assembly.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Derivation {
    pub(super) terms: Vec<(column::Id, i128)>,
    pub(super) upper: i128,
}

impl Derivation {
    /// Canonicalizes duplicate columns, drops zero terms, and normalizes primitive GCD across
    /// non-zero integer coefficients and `upper`.
    #[must_use]
    pub fn new(raw_terms: Vec<(column::Id, i128)>, upper: i128) -> Option<Self> {
        let terms = merge_sorted_terms(raw_terms)?;
        if terms.is_empty() {
            return None;
        }

        let g = integer::gcd_all_i128(iter::once(upper).chain(terms.iter().map(|&(_, c)| c)));
        let Ok(div) = i128::try_from(g) else {
            return Some(Self { terms, upper });
        };
        if div > 1 && upper.rem_euclid(div) == 0 {
            let scaled_terms = terms.into_iter().map(|(c, v)| (c, v / div)).collect();
            let scaled_upper = upper / div;
            Some(Self {
                terms: scaled_terms,
                upper: scaled_upper,
            })
        } else {
            Some(Self { terms, upper })
        }
    }

    /// Builds a unnormalized integer inequality directly from sorted non-empty `(column, coeff)` pairs.
    #[must_use]
    pub fn raw_exact(raw_terms: Vec<(column::Id, i128)>, upper: i128) -> Option<Self> {
        let terms = merge_sorted_terms(raw_terms)?;

        (!terms.is_empty()).then_some(Self { terms, upper })
    }

    /// Returns canonical `(column::Id, i128)` terms.
    pub fn terms(&self) -> impl Iterator<Item = (column::Id, i128)> + '_ {
        self.terms.iter().copied()
    }

    /// Returns the number of non-zero terms.
    #[must_use]
    pub fn len(&self) -> usize {
        self.terms.len()
    }

    /// Returns `true` when there are no non-zero terms.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// Returns exact right-hand side `upper`.
    #[must_use]
    pub const fn upper(&self) -> i128 {
        self.upper
    }

    /// Returns `weight * self` for `weight > 0`.
    #[must_use]
    pub fn scale(&self, weight: i128) -> Option<Self> {
        if weight <= 0 {
            return None;
        }
        let mut out = Vec::with_capacity(self.terms.len());
        for &(col, coeff) in &self.terms {
            out.push((col, coeff.checked_mul(weight)?));
        }

        Self::raw_exact(out, self.upper.checked_mul(weight)?)
    }

    /// Returns `self + weight * other` (`weight > 0`) preserving unnormalized integers for exact
    /// aggregation tracking.
    #[must_use]
    pub fn plus(&self, other: &Self, weight: i128) -> Option<Self> {
        if weight <= 0 {
            return None;
        }
        let upper = self.upper.checked_add(other.upper.checked_mul(weight)?)?;
        let mut terms = Vec::with_capacity(self.terms.len().saturating_add(other.terms.len()));
        let mut own = self.terms.iter().copied().peekable();
        for &(col, coeff) in &other.terms {
            while let Some(term) = own.next_if(|&(at, _)| at < col) {
                terms.push(term);
            }
            let added = coeff.checked_mul(weight)?;
            let sum = match own.next_if(|&(at, _)| at == col) {
                Some((_, held)) => held.checked_add(added)?,
                None => added,
            };
            if sum != 0 {
                terms.push((col, sum));
            }
        }
        terms.extend(own);

        (!terms.is_empty()).then_some(Self { terms, upper })
    }

    /// Eliminates tiny-magnitude coefficients whose ratio to the largest coefficient magnitude
    /// exceeds `max_dynamism` using valid column bounds, returning updated derivation and exact
    /// bound premises consumed.
    #[must_use]
    pub fn relax_tiny_terms(
        &self,
        col_sides: &[BoundSides],
        max_dynamism: u128,
    ) -> Option<(Self, Vec<(pf::ColumnPremise, i128)>)> {
        if max_dynamism == 0 || self.terms.len() <= 1 {
            return None;
        }
        let max_abs = self
            .terms
            .iter()
            .map(|&(_, c)| c.unsigned_abs())
            .max()
            .unwrap_or(0);
        let threshold = max_abs / max_dynamism;
        if threshold == 0 {
            return None;
        }

        let mut kept = Vec::with_capacity(self.terms.len());
        let mut new_upper = self.upper;
        let mut extra_premises = Vec::new();
        let mut changed = false;

        for &(col, coeff) in &self.terms {
            if coeff.unsigned_abs() < threshold
                && let Some(sides) = col_sides.get(col.slot())
            {
                if coeff > 0
                    && let Some(lo) = sides.exact_lower()
                {
                    new_upper = new_upper.checked_sub(coeff.checked_mul(i128::from(lo))?)?;
                    extra_premises
                        .push((pf::ColumnPremise::new(col, domain::Side::Lower, lo), coeff));
                    changed = true;
                    continue;
                }
                if coeff < 0
                    && let Some(hi) = sides.exact_upper()
                {
                    let abs_c = coeff.checked_neg()?;
                    new_upper = new_upper.checked_add(abs_c.checked_mul(i128::from(hi))?)?;
                    extra_premises
                        .push((pf::ColumnPremise::new(col, domain::Side::Upper, hi), abs_c));
                    changed = true;
                    continue;
                }
            }
            kept.push((col, coeff));
        }

        if !changed || kept.is_empty() {
            return None;
        }
        let deriv = Self::raw_exact(kept, new_upper)?;

        Some((deriv, extra_premises))
    }

    /// Reduces coefficients by their greatest common divisor, flooring `upper` only when all
    /// columns in `self` are integer; otherwise divides only when `upper` is an exact multiple.
    #[must_use]
    pub(crate) fn gcd_reduce(
        &self,
        problem: &problem::Problem,
    ) -> Option<(Cow<'_, Self>, i128, pf::RoundMode)> {
        if self.terms.is_empty() {
            return None;
        }
        let (divisor, mode) = self.gcd_step(problem);
        if divisor == 1 {
            return Some((Cow::Borrowed(self), 1, mode));
        }

        Some((Cow::Owned(self.divided(divisor)), divisor, mode))
    }

    // The divisor `gcd_reduce` takes, `1` where it leaves the row as it is, and how it rounds.
    fn gcd_step(&self, problem: &problem::Problem) -> (i128, pf::RoundMode) {
        let gcd = integer::gcd_all_i128(self.terms.iter().map(|&(_, v)| v));
        let divisor = i128::try_from(gcd).ok().filter(|&d| d > 0).unwrap_or(1);
        if divisor == 1 || self.upper.rem_euclid(divisor) == 0 {
            (divisor, pf::RoundMode::Exact)
        } else if self.all_integer(problem) {
            (divisor, pf::RoundMode::IntegerRounded)
        } else {
            (1, pf::RoundMode::Exact)
        }
    }

    fn divided(&self, divisor: i128) -> Self {
        let terms = self.terms.iter().map(|&(col, c)| (col, c / divisor));
        Self {
            terms: terms.collect(),
            upper: self.upper.div_euclid(divisor),
        }
    }

    /// [`cut::Cut::efficacy`] and [`cut::Cut::dynamism`] of the cut
    /// [`Self::build_cut_with_fallback`] would build, or `None` where its row must first be
    /// coarsened. Lets a separator turn down a weak row before it assembles one, so the
    /// floating-point operations are those of the cut, in its order.
    pub(crate) fn preview(&self, problem: &problem::Problem, point: &[f64]) -> Option<CutPreview> {
        let (divisor, _) = self.gcd_step(problem);
        let upper = self.upper.div_euclid(divisor);
        let sizes = self.terms.iter().map(|&(_, coeff)| coeff.unsigned_abs());
        let (least, largest) = sizes.fold((u128::MAX, 0_u128), |(least, largest), size| {
            (least.min(size), largest.max(size))
        });
        if largest == 0
            || largest / divisor.unsigned_abs() > MAX_ENGINE_COEFF
            || upper.unsigned_abs() > u128::from(domain::BOUND_LIMIT.unsigned_abs())
        {
            return None;
        }

        let narrow_divisor = i64::try_from(divisor).ok();
        let value = |coeff: i128| match (i64::try_from(coeff), narrow_divisor) {
            (Ok(coeff), Some(divisor)) => (coeff / divisor) as f64,
            _ => (coeff / divisor) as f64,
        };
        let terms = self.terms.iter().map(|&(col, coeff)| (col, value(coeff)));
        let norm = terms.clone().map(|(_, v)| v * v).sum::<f64>().sqrt();
        let activity: f64 = terms
            .map(|(col, v)| v * point.get(col.slot()).copied().unwrap_or(0.0))
            .sum();
        let violation = activity - (upper as f64);
        let is_measured = norm.is_finite() && norm > 0.0 && violation.is_finite();

        Some(CutPreview {
            efficacy: if is_measured { violation / norm } else { 0.0 },
            // Dividing every size by a common factor leaves their ratio.
            dynamism: largest / least,
        })
    }

    pub(super) fn all_integer(&self, problem: &problem::Problem) -> bool {
        self.terms
            .iter()
            .all(|&(col, _)| separate::is_integer_column(problem, col))
    }

    /// Converts this inequality into an exact solver [`cut::Cut`].
    #[must_use]
    pub fn into_cut(
        &self,
        slot: cut::SeparatorSlot,
        problem: &problem::Problem,
        col_sides: &[BoundSides],
        proof: pf::CutProof,
    ) -> Option<cut::Cut> {
        self.build_cut_with_fallback(
            slot,
            FallbackContext {
                problem,
                bound_sides: col_sides,
                lineage: None,
                node_validity: None,
                certified: policy::CertifiedMode::Off,
            },
            proof,
            |_, _| None,
        )
    }

    /// Relaxes and finalizes a cut, using `fallback` to substitute `(None, None)` remainder
    /// columns from exact VUB/VLB relations when needed to fit engine coefficient limits.
    pub(crate) fn build_cut_with_fallback(
        &self,
        slot: cut::SeparatorSlot,
        ctx: FallbackContext<'_>,
        proof: pf::CutProof,
        mut fallback: impl FnMut(column::Id, domain::Side) -> Option<RemainderSub>,
    ) -> Option<cut::Cut> {
        let (reduced, gcd_proof) = self.gcd_reduce_with_proof(&ctx, proof)?;
        let built = match reduced.engine_row() {
            Some((terms, upper)) => cut::Cut::new(slot, terms, upper, gcd_proof)?,
            // Exact power-of-two upward relaxation when coefficients exceed LP solver limits.
            None => reduced.relax_until_bounded(
                slot,
                &ctx,
                &gcd_proof,
                MAX_ENGINE_COEFF,
                &mut fallback,
            )?,
        };

        ctx.certify(built)
    }

    /// Applies [`Self::gcd_reduce`] and carries `proof` across the division.
    fn gcd_reduce_with_proof(
        &self,
        ctx: &FallbackContext<'_>,
        proof: pf::CutProof,
    ) -> Option<(Cow<'_, Self>, pf::CutProof)> {
        let (reduced, divisor, mode) = self.gcd_reduce(ctx.problem)?;
        let spec = coarsen::CoarsenSpec::new(
            mode == pf::RoundMode::IntegerRounded,
            reduced.all_integer(ctx.problem),
        );
        let reduced_proof =
            coarsen::update_proof_for_coarsening(proof, divisor, spec, &[], &[], ctx.certified)?;

        Some((reduced, reduced_proof))
    }

    /// Narrows this inequality to the `i64` row the LP engine accepts, or `None` when a
    /// coefficient exceeds [`MAX_ENGINE_COEFF`] or `upper` exceeds [`domain::BOUND_LIMIT`].
    fn engine_row(&self) -> Option<(Vec<(column::Id, i64)>, i64)> {
        let max_upper = u128::from(domain::BOUND_LIMIT.unsigned_abs());
        let max_term = self.terms.iter().map(|&(_, c)| c.unsigned_abs()).max()?;
        if max_term > MAX_ENGINE_COEFF || self.upper.unsigned_abs() > max_upper {
            return None;
        }
        let mut terms = Vec::with_capacity(self.terms.len());
        for &(col, c) in &self.terms {
            terms.push((col, i64::try_from(c).ok()?));
        }

        Some((terms, i64::try_from(self.upper).ok()?))
    }
}

fn verify_vipr_cut(ctx: &FallbackContext<'_>, built: cut::Cut) -> Option<cut::Cut> {
    match &built.proof().evidence {
        pf::ProofEvidence::Combined(comb) => {
            let terms_i128: Vec<(column::Id, i128)> = built
                .terms()
                .iter()
                .map(|&(col, c)| (col, i128::from(c)))
                .collect();
            let upper_i128 = i128::from(built.upper());
            let fixed = coarsen::certifiable_combined_proof(
                ctx.problem,
                ctx.bound_sides,
                built.proof().validity(),
                &terms_i128,
                upper_i128,
                comb,
            )?;
            if &fixed == comb {
                Some(built)
            } else {
                cut::Cut::new(
                    built.slot(),
                    built.terms().to_vec(),
                    built.upper(),
                    pf::CutProof::combined(built.proof().guard(), fixed),
                )
            }
        }
        pf::ProofEvidence::Split(split) => {
            let mut merged: std::collections::BTreeMap<column::Id, i128> =
                std::collections::BTreeMap::new();
            for &(col, c) in &split.disjunction {
                if c == 0 {
                    continue;
                }
                let entry = merged.entry(col).or_insert(0);
                let sum = entry.checked_add(c)?;
                *entry = sum;
            }
            merged.retain(|_, c| *c != 0);
            if merged.is_empty()
                || split.floor.checked_add(1).is_none()
                || !merged
                    .keys()
                    .all(|&col| separate::is_integer_column(ctx.problem, col))
                || split.arms.iter().any(|arm| {
                    arm.divisor <= 0
                        || arm.premises.iter().any(|(premise, w)| {
                            *w < 0
                                || matches!(
                                    premise,
                                    pf::SplitPremise::Row(pf::RowPremise::Cut { .. })
                                )
                        })
                })
            {
                None
            } else {
                Some(built)
            }
        }
        pf::ProofEvidence::Relaxed(_) | pf::ProofEvidence::Uncertified | _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_core::problem::{self, builder, column, constraint, objective};
    use milp_core::space::validity;
    use milp_core::{domain, util};
    use milp_model::kernel::{cut, cut_proof, structure};
    use proptest::prelude::*;

    use crate::exact;

    #[test]
    fn merge_ops_is_linear_plus_priced_comparisons_across_scales() {
        assert_eq!(exact::merge_ops(0), 2);
        assert_eq!(exact::merge_ops(1), 2);
        let mut prev = exact::merge_ops(1);
        for shift in 1_u32..=20 {
            let n = 1_usize << shift;
            let ops = exact::merge_ops(n);
            let n64 = util::sat_u64(n);
            // The merge sweep is always paid; comparisons add a log-growing surcharge that stays
            // far below a whole operation per comparison.
            assert!(ops > n64, "n = {n}: {ops}");
            assert_eq!(ops, n64 + (n64 * u64::from(shift)).div_ceil(16), "n = {n}");
            assert!(ops < n64 * u64::from(shift).max(2), "n = {n}: {ops}");
            assert!(ops > prev, "monotone at n = {n}");
            prev = ops;
        }
    }

    proptest! {
        #![proptest_config(milp_testkit::proptest_config(256))]

        #[test]
        fn merging_matches_an_ordered_map_fold(
            left in terms(),
            right in terms(),
            weight in prop::sample::select(vec![1_i128, 3, i128::MAX / 4]),
            upper in -9_i128..9,
        ) {
            let fold = |raw: &[(column::Id, i128)]| {
                let mut sums: BTreeMap<column::Id, i128> = BTreeMap::new();
                for &(col, coeff) in raw {
                    let sum = sums.entry(col).or_insert(0);
                    *sum = sum.checked_add(coeff)?;
                }
                sums.retain(|_, sum| *sum != 0);
                Some(sums.into_iter().collect::<Vec<_>>())
            };
            prop_assert_eq!(super::merge_sorted_terms(left.clone()), fold(&left));

            let build = |raw| exact::Derivation::raw_exact(raw, upper);
            if let (Some(left), Some(right)) = (build(left), build(right)) {
                let raw: Option<Vec<_>> = left
                    .terms()
                    .map(Some)
                    .chain(right.terms().map(|(col, c)| Some((col, c.checked_mul(weight)?))))
                    .collect();
                let expected = raw
                    .and_then(|raw| fold(&raw))
                    .filter(|terms| !terms.is_empty())
                    .zip(upper.checked_mul(weight).and_then(|scaled| upper.checked_add(scaled)));
                let sum = left.plus(&right, weight);
                prop_assert_eq!(
                    sum.map(|sum| (sum.terms().collect::<Vec<_>>(), sum.upper())),
                    expected
                );
            }
        }
    }

    fn terms() -> impl Strategy<Value = Vec<(column::Id, i128)>> {
        let coeff = prop::sample::select(vec![0_i128, 1, -1, 2, -2, 5, i128::MAX, i128::MIN + 1]);
        prop::collection::vec((0_u32..6, coeff), 0..9).prop_map(|raw| {
            raw.into_iter()
                .map(|(col, coeff)| (column::Id::new(col), coeff))
                .collect()
        })
    }

    #[test]
    fn a_preview_measures_the_built_cut() {
        let mut mb = builder::Builder::new();
        let x = mb.add_integer(0, 10).expect("x");
        let y = mb.add_integer(0, 10).expect("y");
        let z = mb.add_continuous(0, 10).expect("z");
        mb.objective(vec![(x, 1)]).expect("obj");
        let problem = mb.build().expect("problem");
        let sides = exact::read_col_bound_sides(&problem);
        let guard = validity::ValidityGuard::from_authorized(structure::global_validity(), false);
        let slot = cut::SeparatorSlot::StrongCg;
        let huge = 1_i128 << 50;
        let point = [0.3, 0.7, 2.6];
        for (terms, upper, is_direct) in [
            (vec![(x, 2), (y, 3)], 7, true),
            // Divided and rounded, divided exactly, and kept because `z` is continuous.
            (vec![(x, 4), (y, -6)], 7, true),
            (vec![(x, 4), (z, 6)], 8, true),
            (vec![(x, 4), (z, 6)], 7, true),
            (vec![(x, huge), (y, 3)], huge, false),
            (vec![(x, huge * huge), (y, -3 * huge * huge)], 0, true),
        ] {
            let deriv = exact::Derivation::raw_exact(terms, upper).expect("terms");
            let proof = cut_proof::CutProof::combined(
                guard,
                cut_proof::CombinedProof::new(
                    Vec::new(),
                    Vec::new(),
                    1,
                    cut_proof::RoundMode::Exact,
                ),
            );
            let built = deriv.into_cut(slot, &problem, &sides, proof);
            let preview = deriv.preview(&problem, &point);
            assert_eq!(preview.is_some(), is_direct);
            if let Some(preview) = preview {
                let built = built.expect("cut");
                let efficacy = built.efficacy(&point);
                assert_eq!(preview.efficacy.to_bits(), efficacy.to_bits());
                assert_eq!(Some(preview.dynamism), built.dynamism());
            }
        }
    }

    #[test]
    fn mir_rounding_satisfies_exact_fractional_knapsack_cut() {
        // 2*x1 + 2*x2 <= 3 => MIR with divisor 2 yields x1 + x2 <= 1.
        let r = exact::MirRounding::new(3, 2).expect("non-integral RHS");
        assert_eq!(r.rhs(), Some(1));
        assert_eq!(r.integer_coeff(2), Some(1));
        assert_eq!(r.continuous_coeff(5), 0);
        assert_eq!(r.continuous_coeff(-5), -5);
    }

    #[test]
    fn bound_sides_read_problem_columns_and_rows_cleanly() {
        let mut mb = builder::Builder::new();
        let x = mb.add_binary().expect("x");
        let y = mb
            .add_column(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .expect("y"),
            )
            .expect("y col");
        let _c = mb
            .add_linear_domain(
                vec![(x, 2), (y, 1)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("row");
        let _ = mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1)],
            0,
            objective::HoldRule::exact(),
        );
        let prob = mb.build().expect("prob");

        let cols = exact::read_col_bound_sides(&prob);
        assert_eq!(cols.len(), 2);
        assert_eq!(cols.first().and_then(|s| s.exact_upper()), Some(1));
        assert_eq!(cols.get(1).and_then(|s| s.exact_lower()), Some(0));
        assert_eq!(cols.get(1).and_then(|s| s.exact_upper()), None);

        let rows = exact::read_row_bound_sides(&prob);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows.first().and_then(|s| s.exact_lower()), None);
        assert_eq!(rows.first().and_then(|s| s.exact_upper()), Some(5));
    }

    #[test]
    fn cardinality_rows_read_the_same_sides_as_all_ones_linear_rows() {
        use milp_model::lp_bridge::session;
        use milp_model::policy;

        let ranges = [
            (
                constraint::CardinalitySense::AtMost,
                domain::Range::AtMost(2),
            ),
            (
                constraint::CardinalitySense::AtLeast,
                domain::Range::AtLeast(2),
            ),
            (constraint::CardinalitySense::Equal, domain::Range::Equal(2)),
        ];
        let build = |as_cardinality: bool| {
            let mut mb = builder::Builder::new();
            let xs: Vec<_> = (0..4).map(|_| mb.add_binary().expect("bin")).collect();
            for (&(sense, range), tag) in ranges.iter().zip([0_u32, 2, 4]) {
                let origin = |t| constraint::Origin::Model(constraint::Tag::new(t));
                let unit = xs.iter().map(|&c| (c, 1)).collect();
                if as_cardinality {
                    mb.add_cardinality(xs.clone(), sense, 2, origin(tag))
                } else {
                    mb.add_linear_domain(unit, range, origin(tag))
                }
                .expect("unit row");
                // Interleaved so that linear slots and constraint slots differ.
                let weighted = xs.iter().zip(1_i64..).map(|(&c, w)| (c, w)).collect();
                let cap = domain::Range::AtMost(7 + i64::from(tag));
                mb.add_linear_domain(weighted, cap, origin(tag + 1))
                    .expect("weighted row");
            }
            mb.objective(xs.iter().map(|&c| (c, 1)).collect())
                .expect("obj");
            mb.build().expect("prob")
        };
        let read = |prob: &problem::Problem| {
            let lp = session::LpSession::from_problem(prob, policy::LpBridgePolicy::default())
                .expect("lp");
            (
                exact::read_row_bound_sides(prob),
                exact::read_session_row_bound_sides(prob, &lp),
            )
        };
        let (card_global, card_live) = read(&build(true));
        let (lin_global, lin_live) = read(&build(false));
        assert_eq!(card_global, lin_global);
        // Weighted rows stay matched to their own live LP rows.
        assert!(
            card_live
                .iter()
                .skip(1)
                .step_by(2)
                .eq(lin_live.iter().skip(1).step_by(2))
        );
        let exact_sides: Vec<_> = card_live
            .iter()
            .step_by(2)
            .map(|s| (s.exact_lower(), s.exact_upper()))
            .collect();
        assert_eq!(
            exact_sides,
            [(None, Some(2)), (Some(2), None), (Some(2), Some(2))]
        );
    }

    #[test]
    fn mixed_integer_derivation_and_coarsening_preserve_soundness_and_upper_bounds() {
        let mut mb = builder::Builder::new();
        let x_int = mb.add_integer(0, 10).expect("x_int");
        let y_cont = mb
            .add_column(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Finite(4),
                    column::Integrality::Continuous,
                )
                .expect("y_cont"),
            )
            .expect("y_cont col");
        let r0 = mb
            .add_linear_domain(
                vec![(x_int, 2), (y_cont, 2)],
                domain::Range::AtMost(3),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x_int, 1)],
            0,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = mb.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let proof = milp_model::kernel::cut_proof::CutProof::combined(
            validity::ValidityGuard::from_authorized(prob.validity(), false),
            milp_model::kernel::cut_proof::CombinedProof::new(
                vec![(
                    milp_model::kernel::cut_proof::RowPremise::problem(
                        r0,
                        domain::Side::Upper,
                        1,
                        3,
                    ),
                    1,
                )],
                Vec::new(),
                2,
                milp_model::kernel::cut_proof::RoundMode::IntegerRounded,
            ),
        );

        // `2*x_int + 2*y_cont <= 3` must NOT be floored to `x_int + y_cont <= 1`!
        let mixed = exact::Derivation::new(vec![(x_int, 2), (y_cont, 2)], 3).expect("mixed");
        assert_eq!(mixed.upper(), 3);

        // Coarsening with a free-lower / finite-upper continuous variable (`y_cont <= 4`) and
        // dynamism cap 16 (`100_000_000 * x_int + 1 * y_cont <= 100_000_001`):
        // absorbs positive remainder on `y_cont` using `q = 0 + 1 = 1`, `rem = 1 - div < 0`,
        // `exact_upper() = 4`, and uses ceiling division for mixed-integer RHS!
        let big = exact::Derivation::new(vec![(x_int, 100_000_000), (y_cont, 1)], 100_000_001)
            .expect("big");
        let cut = big
            .into_cut_bounded_dynamism(
                milp_model::kernel::cut::SeparatorSlot::Mir,
                &prob,
                &col_sides,
                proof.clone(),
                16,
            )
            .expect("coarsened mixed cut");
        assert!(cut.dynamism().is_some_and(|d| d <= 16));
        assert!(matches!(
            cut.proof().evidence,
            milp_model::kernel::cut_proof::ProofEvidence::Relaxed(_)
        ));
        assert!(cut.satisfies_exact(&[1, 0]));
        assert!(cut.satisfies_exact(&[0, 4]));

        // Certified VIPR mode rejects un-certifiable relaxed cuts cleanly.
        let skipped = big.build_cut_bounded_dynamism_with_fallback(
            milp_model::kernel::cut::SeparatorSlot::Mir,
            exact::FallbackContext {
                problem: &prob,
                bound_sides: &col_sides,
                lineage: None,
                node_validity: None,
                certified: milp_model::policy::CertifiedMode::Vipr,
            },
            proof,
            16,
            |_, _| None,
        );
        assert!(skipped.is_none());
    }
}
