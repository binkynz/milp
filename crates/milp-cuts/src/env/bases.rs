//! Canonical exact base-inequality extraction and O(1) support lookup tables.

use std::{iter, slice};

use milp_core::problem::{self, column, constraint};
use milp_core::space::validity;
use milp_core::{domain, row_origin};
use milp_model::kernel::{cut, cut_proof as cp, structure};

use crate::exact;
/// Exact normalized `a^T x <= rhs` inequality extracted from a constraint or active rank-1 cut.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseInequality {
    /// Primitive integer inequality `sum a_j x_j <= upper`.
    pub derivation: exact::Derivation,
    /// Row premises backing `derivation` (`divisor == 1` or row GCD factor).
    pub rows: Vec<(cp::RowPremise, i128)>,
    /// Mathematical validity scope of this base inequality.
    pub validity: validity::Validity,
}

impl BaseInequality {
    /// Constructs a normalized [`BaseInequality`].
    #[must_use]
    pub const fn new(
        derivation: exact::Derivation,
        rows: Vec<(cp::RowPremise, i128)>,
        validity: validity::Validity,
    ) -> Self {
        Self {
            derivation,
            rows,
            validity,
        }
    }

    /// The terms of a two-column inequality in canonical order, or `None` for any other length.
    #[must_use]
    pub(crate) fn two_terms(&self) -> Option<[(column::Id, i128); 2]> {
        let mut terms = self.derivation.terms();
        match (terms.next(), terms.next(), terms.next()) {
            (Some(first), Some(second), None) => Some([first, second]),
            _ => None,
        }
    }
}

/// Borrowed view chaining two runs of base inequalities, iterated and indexed as `head` then
/// `tail`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BaseSlices<'a> {
    head: &'a [BaseInequality],
    tail: &'a [BaseInequality],
}

impl<'a> BaseSlices<'a> {
    /// Views a single run of base inequalities.
    #[must_use]
    pub const fn new(bases: &'a [BaseInequality]) -> Self {
        Self::chained(bases, &[])
    }

    /// Views `head` followed by `tail`.
    #[must_use]
    pub const fn chained(head: &'a [BaseInequality], tail: &'a [BaseInequality]) -> Self {
        Self { head, tail }
    }

    /// Number of base inequalities across both runs.
    #[must_use]
    pub const fn len(self) -> usize {
        self.head.len().saturating_add(self.tail.len())
    }

    /// Whether both runs are empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.head.is_empty() && self.tail.is_empty()
    }

    /// Returns the base inequality at `idx` in chained order.
    #[must_use]
    pub fn get(self, idx: usize) -> Option<&'a BaseInequality> {
        match idx.checked_sub(self.head.len()) {
            None => self.head.get(idx),
            Some(tail_idx) => self.tail.get(tail_idx),
        }
    }

    /// Iterates every base inequality in chained order.
    pub fn iter(self) -> BaseIter<'a> {
        self.head.iter().chain(self.tail)
    }
}

impl<'a> IntoIterator for BaseSlices<'a> {
    type Item = &'a BaseInequality;
    type IntoIter = BaseIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Iterator over a [`BaseSlices`] view in chained order.
pub type BaseIter<'a> =
    iter::Chain<slice::Iter<'a, BaseInequality>, slice::Iter<'a, BaseInequality>>;

/// Active cut metadata snapshot needed by higher-rank or tableau separators.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ActiveCutSnapshot<'a> {
    /// Pool or local reference handle in the active LP.
    pub row_ref: row_origin::RowRef,
    /// Reference to the pooled/local [`cut::Cut`], or `None` if unmapped.
    pub cut: Option<&'a cut::Cut>,
    /// Proof witness if retained in the cut pool (`None` if missing or evicted without proof).
    pub proof: Option<&'a cp::CutProof>,
    /// Validity scope of the cut row inside the relaxation.
    pub validity: validity::Validity,
}

impl<'a> ActiveCutSnapshot<'a> {
    /// Constructs an [`ActiveCutSnapshot`].
    #[must_use]
    pub const fn new(
        row_ref: row_origin::RowRef,
        cut: Option<&'a cut::Cut>,
        proof: Option<&'a cp::CutProof>,
        validity: validity::Validity,
    ) -> Self {
        Self {
            row_ref,
            cut,
            proof,
            validity,
        }
    }
}

/// Collects valid base `a^T x <= rhs` inequalities from problem linear and cardinality constraints.
#[must_use]
pub fn collect_base_inequalities(
    problem: &problem::Problem,
    row_sides: &[exact::BoundSides],
    problem_validity: validity::Validity,
) -> Vec<BaseInequality> {
    let mut bases = Vec::new();
    for (cid, con) in problem.constraints().iter() {
        let Some(sides) = row_sides.get(cid.slot()) else {
            continue;
        };
        let (terms, orig_hi, orig_lo): (Vec<(column::Id, i128)>, Option<i64>, Option<i64>) =
            match con.kind() {
                constraint::ConstraintKind::Linear(lin) => {
                    if lin.terms().is_empty() {
                        continue;
                    }
                    let t = lin
                        .terms()
                        .iter()
                        .map(|&(c, a)| (c, i128::from(a)))
                        .collect();
                    let (lo, hi) = lin.range().bounds();
                    (t, hi, lo)
                }
                constraint::ConstraintKind::Cardinality(card) => {
                    if card.columns().is_empty() {
                        continue;
                    }
                    let t = card.columns().iter().map(|&c| (c, 1_i128)).collect();
                    let (lo, hi) = card.range().bounds();
                    (t, hi, lo)
                }
                constraint::ConstraintKind::Indicator(_) | _ => continue,
            };

        let valid_hi = match (sides.exact_upper(), orig_hi) {
            (Some(hi), Some(orig)) if hi < orig => Some(orig),
            (Some(hi), Some(_)) => Some(hi),
            (Some(_), None) => None,
            (None, orig) => orig,
        };
        let valid_lo = match (sides.exact_lower(), orig_lo) {
            (Some(lo), Some(orig)) if lo > orig => Some(orig),
            (Some(lo), Some(_)) => Some(lo),
            (Some(_), None) => None,
            (None, orig) => orig,
        };

        // Only a row with both sides needs its terms twice.
        let negated: Option<Vec<(column::Id, i128)>> = valid_lo.and_then(|_| {
            terms
                .iter()
                .map(|&(c, v)| v.checked_neg().map(|nv| (c, nv)))
                .collect()
        });
        if let Some(hi) = valid_hi
            && let Some(deriv) = exact::Derivation::raw_exact(terms, i128::from(hi))
        {
            bases.push(BaseInequality {
                derivation: deriv,
                rows: vec![(cp::RowPremise::problem(cid, domain::Side::Upper, 1, hi), 1)],
                validity: problem_validity,
            });
        }
        if let (Some(lo), Some(negated)) = (valid_lo, negated)
            && let Some(neg_rhs) = i128::from(lo).checked_neg()
            && let Some(deriv) = exact::Derivation::raw_exact(negated, neg_rhs)
        {
            bases.push(BaseInequality {
                derivation: deriv,
                rows: vec![(cp::RowPremise::problem(cid, domain::Side::Lower, 1, lo), 1)],
                validity: problem_validity,
            });
        }
    }

    bases
}

/// Converts strictly rank-1 active cuts (`proof.is_some_and(CutProof::is_rank_one)`) valid at
/// `(level, lineage)` into additional [`BaseInequality`] rows for multi-row/rank-2 separation.
///
/// Active cuts lacking proof metadata (`proof == None`) are rejected unconditionally so unproven
/// inequalities cannot launder higher-rank or steering cuts into rank-1 derivations.
#[must_use]
pub fn collect_cut_bases(
    active_cuts: &[ActiveCutSnapshot<'_>],
    scope: super::SeparationScope<'_>,
) -> Vec<BaseInequality> {
    let mut bases = Vec::new();
    for ac in active_cuts {
        if !structure::is_valid_at(ac.validity, scope.level, scope.lineage) {
            continue;
        }
        if !ac.proof.is_some_and(cp::CutProof::is_rank_one) {
            continue;
        }
        let Some(cut_ref) = ac.cut else {
            continue;
        };
        let Some(joined) = cut::join_validity(ac.validity, scope.validity, scope.lineage) else {
            continue;
        };
        let terms: Vec<(column::Id, i128)> = cut_ref
            .terms()
            .iter()
            .map(|&(c, a)| (c, i128::from(a)))
            .collect();
        if let Some(deriv) = exact::Derivation::raw_exact(terms, i128::from(cut_ref.upper())) {
            bases.push(BaseInequality {
                derivation: deriv,
                rows: vec![(cp::RowPremise::cut(ac.row_ref, cut_ref.upper()), 1)],
                validity: joined,
            });
        }
    }

    bases
}

/// O(1) lookup table mapping problem [`constraint::Id`]s to extracted [`BaseInequality`] slots.
pub struct SupportBaseLookup<'a> {
    by_upper: Vec<Option<&'a BaseInequality>>,
    by_lower: Vec<Option<&'a BaseInequality>>,
}

impl<'a> SupportBaseLookup<'a> {
    /// Builds an indexed lookup over `bases` sized to `constraint_count`.
    #[must_use]
    pub fn new(constraint_count: usize, bases: BaseSlices<'a>) -> Self {
        let mut by_upper = vec![None; constraint_count];
        let mut by_lower = vec![None; constraint_count];
        for base in bases {
            if let [
                (
                    cp::RowPremise::Problem {
                        constraint,
                        side,
                        divisor: 1,
                        ..
                    },
                    1,
                ),
            ] = base.rows.as_slice()
            {
                let slot = constraint.slot();
                match side {
                    domain::Side::Upper => {
                        if let Some(dst) = by_upper.get_mut(slot)
                            && dst.is_none()
                        {
                            *dst = Some(base);
                        }
                    }
                    domain::Side::Lower => {
                        if let Some(dst) = by_lower.get_mut(slot)
                            && dst.is_none()
                        {
                            *dst = Some(base);
                        }
                    }
                }
            }
        }

        Self { by_upper, by_lower }
    }

    /// Resolves supporting problem row premises if `support` corresponds to a single-row base
    /// involving every column in `members`.
    #[must_use]
    pub fn row_premises_from_support(
        &self,
        env: &super::SeparationEnv<'_>,
        support: constraint::Id,
        members: &[structure::BinaryLiteral],
    ) -> Option<(Vec<(cp::RowPremise, i128)>, validity::Validity)> {
        let covers_base = |base: &BaseInequality| -> bool {
            row_covers_members(members, &base.derivation.terms, |&(c, _)| c)
        };
        let slot = support.slot();
        if let Some(base) = self.by_upper.get(slot).copied().flatten()
            && structure::is_valid_at(base.validity, env.scope.level, env.scope.lineage)
            && covers_base(base)
        {
            return Some((base.rows.clone(), base.validity));
        }
        if let Some(base) = self.by_lower.get(slot).copied().flatten()
            && structure::is_valid_at(base.validity, env.scope.level, env.scope.lineage)
            && covers_base(base)
        {
            return Some((base.rows.clone(), base.validity));
        }
        let con = env.model.problem.constraints().get(support)?;
        match con.kind() {
            constraint::ConstraintKind::Linear(lin) => {
                if !row_covers_members(members, lin.terms(), |&(c, _)| c) {
                    return None;
                }
                match lin.range().bounds() {
                    (_, Some(hi)) => Some((
                        vec![(
                            cp::RowPremise::problem(support, domain::Side::Upper, 1, hi),
                            1,
                        )],
                        env.model.problem.validity(),
                    )),
                    (Some(lo), None) => Some((
                        vec![(
                            cp::RowPremise::problem(support, domain::Side::Lower, 1, lo),
                            1,
                        )],
                        env.model.problem.validity(),
                    )),
                    (None, None) => None,
                }
            }
            constraint::ConstraintKind::Cardinality(card) => {
                if !row_covers_members(members, card.columns(), |&c| c) {
                    return None;
                }
                let side = match card.sense() {
                    constraint::CardinalitySense::AtMost | constraint::CardinalitySense::Equal => {
                        domain::Side::Upper
                    }
                    constraint::CardinalitySense::AtLeast => domain::Side::Lower,
                };
                Some((
                    vec![(
                        cp::RowPremise::problem(support, side, 1, i64::from(card.rhs())),
                        1,
                    )],
                    env.model.problem.validity(),
                ))
            }
            _ => None,
        }
    }
}

/// Whether every member's column occurs in the canonical (column-sorted) `row`, in
/// `O(members * log row)`.
fn row_covers_members<T>(
    members: &[structure::BinaryLiteral],
    row: &[T],
    col_of: impl Fn(&T) -> column::Id,
) -> bool {
    members
        .iter()
        .all(|m| row.binary_search_by_key(&m.column, &col_of).is_ok())
}

#[cfg(test)]
mod tests {
    use milp_core::problem::column;
    use milp_core::space::{node, validity};
    use milp_model::kernel::structure;

    use crate::exact;

    #[test]
    fn base_slices_match_the_concatenated_run_for_every_split() {
        let val = validity::Validity::below(node::NodeId::new(0, 0));
        let owned: Vec<super::BaseInequality> = (0..5_i128)
            .map(|k| {
                let deriv = exact::Derivation::raw_exact(vec![(column::Id::new(0), 1)], k)
                    .expect("derivation");
                super::BaseInequality::new(deriv, Vec::new(), val)
            })
            .collect();
        for split in 0..=owned.len() {
            let (head, tail) = owned.split_at(split);
            let view = super::BaseSlices::chained(head, tail);
            assert_eq!(view.len(), owned.len());
            assert!(view.iter().eq(owned.iter()), "split {split}");
            for idx in 0..=owned.len() {
                assert_eq!(view.get(idx), owned.get(idx), "split {split} idx {idx}");
            }
        }
        assert!(super::BaseSlices::default().is_empty());
        assert!(!super::BaseSlices::new(&owned).is_empty());
    }

    #[test]
    fn row_coverage_matches_the_pairwise_scan_across_member_counts() {
        let lit = |c: u32, one: bool| {
            let polarity = if one {
                structure::BinaryPolarity::One
            } else {
                structure::BinaryPolarity::Zero
            };
            structure::BinaryLiteral::new(column::Id::new(c), polarity)
        };
        for width in [1_u32, 2, 3, 16, 129] {
            let row: Vec<column::Id> = (0..width).map(|c| column::Id::new(c * 3)).collect();
            for count in [0_u32, 1, 2, 5, width] {
                let mut members: Vec<structure::BinaryLiteral> = (0..count.min(width))
                    .map(|k| lit(k * 3, k % 2 == 0))
                    .collect();
                members.extend(members.first().map(|m| lit(m.column.get(), false)));
                let want = members.iter().all(|m| row.contains(&m.column));
                assert!(want);
                assert_eq!(super::row_covers_members(&members, &row, |&c| c), want);
                members.push(lit(width * 3 + 1, true));
                assert!(!super::row_covers_members(&members, &row, |&c| c));
            }
        }
    }

    #[test]
    fn collect_base_inequalities_does_not_stamp_tighter_row_bounds_as_problem_validity() {
        use milp_core::domain;
        use milp_core::problem::{builder, constraint, objective};

        use crate::exact;

        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let x = b.add_integer(0, 100).expect("x");
        // Row 0 has upper bound 10 and no lower bound.
        let r0 = b
            .add_linear_domain(vec![(x, 1)], domain::Range::AtMost(10), tag(0))
            .expect("r0");
        // Row 1 has lower bound 2 and no upper bound.
        let r1 = b
            .add_linear_domain(vec![(x, 1)], domain::Range::AtLeast(2), tag(1))
            .expect("r1");
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        // Supply strictly tighter live row sides on both rows (including inventing missing sides).
        let row_sides = vec![
            exact::BoundSides::new(
                domain::Bounds::new(3, 6).expect("r0 bounds"),
                exact::SideAuthority::Exact,
                exact::SideAuthority::Exact,
            ),
            exact::BoundSides::new(
                domain::Bounds::new(5, 8).expect("r1 bounds"),
                exact::SideAuthority::Exact,
                exact::SideAuthority::Exact,
            ),
        ];
        let bases = super::collect_base_inequalities(&prob, &row_sides, prob.validity());
        assert_eq!(bases.len(), 2);
        let r0_base = bases.iter().find(|base| {
            matches!(
                base.rows.as_slice(),
                [(milp_model::kernel::cut_proof::RowPremise::Problem { constraint, .. }, 1)]
                    if *constraint == r0
            )
        });
        let r0_base = r0_base.expect("r0 base");
        assert_eq!(r0_base.derivation.upper(), 10);
        let r1_base = bases.iter().find(|base| {
            matches!(
                base.rows.as_slice(),
                [(milp_model::kernel::cut_proof::RowPremise::Problem { constraint, .. }, 1)]
                    if *constraint == r1
            )
        });
        let r1_base = r1_base.expect("r1 base");
        assert_eq!(r1_base.derivation.upper(), -2);
    }
}
