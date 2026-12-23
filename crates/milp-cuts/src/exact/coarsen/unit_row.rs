//! Integer-only certification of cuts derived exactly from one side of one linear row.
//!
//! For `s * a^T x <= s * b` taken with weight `w > 0` over row divisor `d > 0`, the cut
//! `t^T x <= u` is certified iff `w * s * b + sum_j delta_j * bound_j <= d * u`, where
//! `delta_j = d * t_j - w * s * a_j` and `bound_j` is the upper bound for `delta_j > 0` and the
//! lower bound for `delta_j < 0`. Columns outside the cut contribute `w` times a constant, so
//! [`RowSide`] sums them once and each query only revisits the columns of the cut.

use std::borrow::Cow;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::{self, column, constraint};
use milp_core::space::validity;
use milp_model::kernel::cut_proof as pf;

use crate::exact;

/// Problem and bounds that a proof may cite: declared bounds in global scope, node bounds otherwise.
#[derive(Clone, Copy)]
pub(super) struct BoundScope<'a> {
    pub(super) problem: &'a problem::Problem,
    pub(super) bound_sides: &'a [exact::BoundSides],
    pub(super) is_global: bool,
}

/// Exact upper limit of a linear expression over citable bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reach {
    Finite(i128),
    Unbounded,
}

impl BoundScope<'_> {
    /// Limit of `delta * col`, or `None` for an unknown column or on `i128` overflow.
    fn reach(&self, col: column::Id, delta: i128) -> Option<Reach> {
        let info = self.problem.columns().get(col)?;
        if delta == 0 {
            return Some(Reach::Finite(0));
        }
        let side = if delta > 0 {
            domain::Side::Upper
        } else {
            domain::Side::Lower
        };
        let sides = self.bound_sides.get(col.slot());
        match super::col_bound_for_scope(info, sides, self.is_global, side) {
            Some(bound) => delta.checked_mul(i128::from(bound)).map(Reach::Finite),
            None => Some(Reach::Unbounded),
        }
    }
}

/// One side of a linear row, oriented as `<=`, with every column relaxed to its bound.
struct RowSide<'a> {
    terms: &'a [(column::Id, i64)],
    side: domain::Side,
    /// Oriented right-hand side plus the reach of every finitely bounded column.
    relaxed_rhs: i128,
    /// Number of columns whose relaxation needs a missing bound.
    unbounded: usize,
}

impl<'a> RowSide<'a> {
    /// Returns `None` for non-linear or non-canonical rows, a missing side, or `i128` overflow.
    fn new(scope: BoundScope<'a>, cid: constraint::Id, side: domain::Side) -> Option<Self> {
        let lin = scope.problem.constraints().get(cid)?.as_linear()?;
        let (lo, hi) = lin.range().bounds();
        let axiom = match side {
            domain::Side::Upper => hi?,
            domain::Side::Lower => lo?,
        };

        Self::from_terms(scope, lin.terms(), side, axiom)
    }

    fn from_terms(
        scope: BoundScope<'a>,
        terms: &'a [(column::Id, i64)],
        side: domain::Side,
        axiom: i64,
    ) -> Option<Self> {
        if !strictly_sorted(terms) {
            return None;
        }
        let mut relaxed_rhs = oriented(side, axiom);
        let mut unbounded = 0_usize;
        for &(col, coeff) in terms {
            match scope.reach(col, -oriented(side, coeff))? {
                Reach::Finite(gain) => relaxed_rhs = relaxed_rhs.checked_add(gain)?,
                Reach::Unbounded => unbounded = unbounded.checked_add(1)?,
            }
        }

        Some(Self {
            terms,
            side,
            relaxed_rhs,
            unbounded,
        })
    }

    /// Decides `terms <= upper` from `weight / row_div` times this side, or `None` as in
    /// [`RowSide::implied_rhs`].
    fn verdict(
        &self,
        scope: BoundScope<'_>,
        (weight, row_div): (i128, i64),
        terms: &[(column::Id, i128)],
        upper: i128,
    ) -> Option<bool> {
        match self.implied_rhs(scope, (weight, row_div), terms)? {
            Reach::Finite(rhs) => Some(rhs <= upper.checked_mul(i128::from(row_div))?),
            Reach::Unbounded => Some(false),
        }
    }

    /// Smallest `r` such that `weight` times this side and the citable bounds imply
    /// `row_div * terms <= r`. Returns `None` for non-positive multipliers, empty, repeated, or
    /// zero cut terms, unknown columns, and `i128` overflow.
    fn implied_rhs(
        &self,
        scope: BoundScope<'_>,
        (weight, row_div): (i128, i64),
        terms: &[(column::Id, i128)],
    ) -> Option<Reach> {
        if weight <= 0 || row_div <= 0 || terms.is_empty() {
            return None;
        }
        let row_div = i128::from(row_div);
        let mut target = Cow::Borrowed(terms);
        if !strictly_sorted(&target) {
            target.to_mut().sort_unstable_by_key(|&(col, _)| col);
            if !strictly_sorted(&target) {
                return None;
            }
        }

        let mut rhs = weight.checked_mul(self.relaxed_rhs)?;
        let mut unbounded = self.unbounded;
        let mut rest = self.terms;
        for &(col, want) in target.iter() {
            if want == 0 {
                return None;
            }
            let have = match rest.binary_search_by_key(&col, |&(c, _)| c) {
                Ok(at) => {
                    let (_, tail) = rest.split_at_checked(at)?;
                    let (&(_, coeff), after) = tail.split_first()?;
                    rest = after;
                    oriented(self.side, coeff)
                }
                Err(at) => {
                    rest = rest.get(at..)?;
                    0
                }
            };
            // Undo this column's share of `relaxed_rhs`, then add its true contribution.
            match scope.reach(col, -have)? {
                Reach::Finite(gain) => rhs = rhs.checked_sub(weight.checked_mul(gain)?)?,
                Reach::Unbounded => unbounded = unbounded.checked_sub(1)?,
            }
            let delta = want
                .checked_mul(row_div)?
                .checked_sub(weight.checked_mul(have)?)?;
            match scope.reach(col, delta)? {
                Reach::Finite(gain) => rhs = rhs.checked_add(gain)?,
                Reach::Unbounded => return Some(Reach::Unbounded),
            }
        }

        Some(if unbounded == 0 {
            Reach::Finite(rhs)
        } else {
            Reach::Unbounded
        })
    }
}

/// Coefficient or bound of a row side rewritten as `<=`.
fn oriented(side: domain::Side, value: i64) -> i128 {
    match side {
        domain::Side::Upper => i128::from(value),
        domain::Side::Lower => -i128::from(value),
    }
}

fn strictly_sorted<T>(terms: &[(column::Id, T)]) -> bool {
    terms.is_sorted_by(|(a, _), (b, _)| a < b)
}

/// Integer-only verdict for a proof that uses one linear row exactly (`divisor == 1`, no
/// rounding); `None` defers to the general rational check.
pub(super) fn unit_row_verdict(
    scope: BoundScope<'_>,
    terms: &[(column::Id, i128)],
    upper: i128,
    comb: &pf::CombinedProof,
) -> Option<bool> {
    if comb.divisor != 1 || comb.round != pf::RoundMode::Exact {
        return None;
    }
    let (cid, side, multiplier) = single_row(&comb.rows)?;

    RowSide::new(scope, cid, side)?.verdict(scope, multiplier, terms, upper)
}

fn single_row(
    rows: &[(pf::RowPremise, i128)],
) -> Option<(constraint::Id, domain::Side, (i128, i64))> {
    match *rows {
        [
            (
                pf::RowPremise::Problem {
                    constraint,
                    side,
                    divisor,
                    ..
                },
                weight,
            ),
        ] => Some((constraint, side, (weight, divisor))),
        _ => None,
    }
}

/// Certifies many unrounded cuts over one fixed set of bounds, relaxing each cited row side once.
pub(crate) struct RowSideCache<'a> {
    problem: &'a problem::Problem,
    bound_sides: &'a [exact::BoundSides],
    /// Keyed by row, side, and global scope; `None` marks sides left to the general check.
    sides: BTreeMap<(constraint::Id, domain::Side, bool), Option<RowSide<'a>>>,
}

impl<'a> RowSideCache<'a> {
    /// Starts empty over `problem` and the per-column `bound_sides` that node-scoped proofs cite;
    /// row sides are relaxed on first use.
    pub(crate) fn new(problem: &'a problem::Problem, bound_sides: &'a [exact::BoundSides]) -> Self {
        Self {
            problem,
            bound_sides,
            sides: BTreeMap::new(),
        }
    }

    /// Agrees with [`super::is_combined_proof_certifiable`] on `rows` with divisor `1` and no
    /// rounding.
    pub(crate) fn certifies(
        &mut self,
        proof_validity: validity::Validity,
        terms: &[(column::Id, i128)],
        upper: i128,
        rows: &[(pf::RowPremise, i128)],
    ) -> bool {
        if terms.is_empty() {
            return false;
        }
        let scope = BoundScope {
            problem: self.problem,
            bound_sides: self.bound_sides,
            is_global: proof_validity.region() == validity::Region::Global,
        };
        self.verdict(scope, terms, upper, rows).unwrap_or_else(|| {
            let comb = pf::CombinedProof::new(rows.to_vec(), Vec::new(), 1, pf::RoundMode::Exact);
            super::rational_verdict(scope, terms, upper, &comb)
        })
    }

    fn verdict(
        &mut self,
        scope: BoundScope<'a>,
        terms: &[(column::Id, i128)],
        upper: i128,
        rows: &[(pf::RowPremise, i128)],
    ) -> Option<bool> {
        let (cid, side, multiplier) = single_row(rows)?;
        self.sides
            .entry((cid, side, scope.is_global))
            .or_insert_with(|| RowSide::new(scope, cid, side))
            .as_ref()?
            .verdict(scope, multiplier, terms, upper)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use milp_core::domain;
    use milp_core::problem::{self, builder, column, constraint};
    use milp_core::row_origin;
    use milp_core::space::{node, validity};
    use milp_model::kernel::cut_proof as pf;

    use crate::exact;
    use crate::exact::coarsen;

    const HUGE_BOUND: i64 = domain::BOUND_LIMIT;
    const HUGE_COEFF: i64 = domain::COEFFICIENT_LIMIT;

    #[derive(Clone, Debug)]
    struct ColSpec {
        lower: Option<i64>,
        upper: Option<i64>,
        /// Node bounds strictly inside the declared box, with independent authorities.
        local: (i64, i64),
        exact: (bool, bool),
        integer: bool,
        coeff: i64,
    }

    impl ColSpec {
        /// Point of the declared box closest to zero among its finite ends.
        fn inner(&self) -> i64 {
            [self.lower, self.upper]
                .into_iter()
                .flatten()
                .min_by_key(|v| v.unsigned_abs())
                .unwrap_or(0)
        }

        /// Row coefficient; boxes far from zero stay out of the row, whose activity must fit.
        fn row_coeff(&self) -> i64 {
            if self.inner().unsigned_abs() <= 4 {
                self.coeff
            } else {
                0
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Shape {
        AtMost,
        AtLeast,
        Equal,
        Between,
    }

    fn authority(is_exact: bool) -> exact::SideAuthority {
        if is_exact {
            exact::SideAuthority::Exact
        } else {
            exact::SideAuthority::Steering
        }
    }

    fn small_or(huge: i64) -> impl Strategy<Value = i64> {
        prop_oneof![12 => -4_i64..=4, 1 => Just(huge), 1 => Just(-huge)]
    }

    fn col_spec() -> impl Strategy<Value = ColSpec> {
        (
            (small_or(HUGE_BOUND), small_or(HUGE_BOUND)),
            (prop::bool::weighted(0.85), prop::bool::weighted(0.85)),
            (0_i64..=2, 0_i64..=2),
            (prop::bool::weighted(0.85), prop::bool::weighted(0.85)),
            any::<bool>(),
            small_or(HUGE_COEFF),
        )
            .prop_map(
                |((a, b), (has_lo, has_hi), (up, down), exact, integer, coeff)| {
                    let (lo, hi) = (a.min(b), a.max(b));
                    let local_lo = lo.saturating_add(up).min(hi);
                    ColSpec {
                        lower: has_lo.then_some(lo),
                        upper: has_hi.then_some(hi),
                        local: (local_lo, hi.saturating_sub(down).max(local_lo)),
                        exact,
                        integer,
                        coeff,
                    }
                },
            )
    }

    fn shape() -> impl Strategy<Value = Shape> {
        prop_oneof![
            Just(Shape::AtMost),
            Just(Shape::AtLeast),
            Just(Shape::Equal),
            Just(Shape::Between),
        ]
    }

    fn side() -> impl Strategy<Value = domain::Side> {
        prop_oneof![Just(domain::Side::Lower), Just(domain::Side::Upper)]
    }

    struct Fixture {
        problem: problem::Problem,
        sides: Vec<exact::BoundSides>,
        row: constraint::Id,
        card: constraint::Id,
    }

    impl Fixture {
        /// Row right-hand sides sit within `slack` of an attainable activity, so the builder
        /// accepts every generated row.
        fn new(cols: &[ColSpec], shape: Shape, slack: i64) -> Self {
            let mut b = builder::Builder::new();
            let mut terms = Vec::new();
            let mut activity = 0_i128;
            for spec in cols {
                let side = |v: Option<i64>| v.map_or(column::Side::Free, column::Side::Finite);
                let integrality = if spec.integer {
                    column::Integrality::Integer
                } else {
                    column::Integrality::Continuous
                };
                let col = column::Column::sided(side(spec.lower), side(spec.upper), integrality)
                    .expect("ordered bounds");
                terms.push((b.add_column(col).expect("column"), spec.row_coeff()));
                activity += i128::from(spec.row_coeff()) * i128::from(spec.inner());
            }
            let at = i64::try_from(activity).expect("activity");
            let range = match shape {
                Shape::AtMost => domain::Range::AtMost(at + slack),
                Shape::AtLeast => domain::Range::AtLeast(at - slack),
                Shape::Equal => domain::Range::Equal(at),
                Shape::Between => domain::Range::between(at - slack, at + slack).expect("range"),
            };
            let origin = constraint::Origin::Model(constraint::Tag::new(0));
            let row = b.add_linear_domain(terms, range, origin).expect("row");
            let pick = b.add_binary().expect("binary");
            let card = b
                .add_cardinality(
                    [pick],
                    constraint::CardinalitySense::AtMost,
                    1,
                    constraint::Origin::Model(constraint::Tag::new(1)),
                )
                .expect("cardinality");
            b.objective(vec![(pick, 1)]).expect("objective");
            let mut sides: Vec<exact::BoundSides> = cols
                .iter()
                .map(|spec| {
                    exact::BoundSides::new(
                        domain::Bounds::new(spec.local.0, spec.local.1).expect("local box"),
                        authority(spec.exact.0),
                        authority(spec.exact.1),
                    )
                })
                .collect();
            sides.push(exact::BoundSides::new(
                domain::Bounds::new(0, 1).expect("unit box"),
                exact::SideAuthority::Exact,
                exact::SideAuthority::Exact,
            ));

            Self {
                problem: b.build().expect("problem"),
                sides,
                row,
                card,
            }
        }

        fn scope(&self, is_global: bool) -> super::BoundScope<'_> {
            super::BoundScope {
                problem: &self.problem,
                bound_sides: &self.sides,
                is_global,
            }
        }

        fn validity(&self, is_global: bool) -> validity::Validity {
            if is_global {
                self.problem.validity()
            } else {
                validity::Validity::below(node::NodeId::new(0, 0))
            }
        }
    }

    fn proof(rows: Vec<(pf::RowPremise, i128)>, divisor: i128, exact: bool) -> pf::CombinedProof {
        let round = if exact {
            pf::RoundMode::Exact
        } else {
            pf::RoundMode::IntegerRounded
        };
        pf::CombinedProof::new(rows, Vec::new(), divisor, round)
    }

    fn unit(slot: usize) -> column::Id {
        column::Id::new(u32::try_from(slot).expect("slot"))
    }

    /// `x0 + 2 x1 - x2 <= 4` with `x0, x1` in `[0, 3]` and `x2` free above.
    fn small_row() -> Fixture {
        let col = |upper, coeff| ColSpec {
            lower: Some(0),
            upper,
            local: (0, 3),
            exact: (true, true),
            integer: true,
            coeff,
        };
        let cols = [col(Some(3), 1), col(Some(3), 2), col(None, -1)];
        Fixture::new(&cols, Shape::AtMost, 4)
    }

    #[test]
    fn unsupported_proof_shapes_defer_to_the_rational_check() {
        let fx = small_row();
        let row = fx.row;
        let scope = fx.scope(true);
        let premise = |cid, side, div| pf::RowPremise::problem(cid, side, div, 4);
        let upper = premise(row, domain::Side::Upper, 1);
        let one = [(unit(0), 1_i128)];
        let unknown_row = constraint::Id::new(99);
        let cut = pf::RowPremise::cut(row_origin::RowRef::Pool(row_origin::PoolRef::new(0)), 1);
        let shapes = [
            ("no rows", proof(vec![], 1, true)),
            ("two rows", proof(vec![(upper, 1), (upper, 1)], 1, true)),
            ("rounded", proof(vec![(upper, 1)], 1, false)),
            ("divisor", proof(vec![(upper, 1)], 2, true)),
            ("zero divisor", proof(vec![(upper, 1)], 0, true)),
            ("negative divisor", proof(vec![(upper, 1)], -1, true)),
            ("zero weight", proof(vec![(upper, 0)], 1, true)),
            ("negative weight", proof(vec![(upper, -1)], 1, true)),
            (
                "zero row divisor",
                proof(vec![(premise(row, domain::Side::Upper, 0), 1)], 1, true),
            ),
            (
                "negative row divisor",
                proof(vec![(premise(row, domain::Side::Upper, -2), 1)], 1, true),
            ),
            (
                "missing side",
                proof(vec![(premise(row, domain::Side::Lower, 1), 1)], 1, true),
            ),
            (
                "cardinality row",
                proof(vec![(premise(fx.card, domain::Side::Upper, 1), 1)], 1, true),
            ),
            (
                "unknown row",
                proof(
                    vec![(premise(unknown_row, domain::Side::Upper, 1), 1)],
                    1,
                    true,
                ),
            ),
            ("cut row", proof(vec![(cut, 1)], 1, true)),
            ("weight overflow", proof(vec![(upper, i128::MAX)], 1, true)),
        ];
        for (name, comb) in &shapes {
            assert_eq!(
                super::unit_row_verdict(scope, &one, 9, comb),
                None,
                "{name}"
            );
        }

        let good = proof(vec![(upper, 1)], 1, true);
        let halved = proof(vec![(premise(row, domain::Side::Upper, 2), 1)], 1, true);
        let verdict = |terms: &[(column::Id, i128)], upper| {
            super::unit_row_verdict(scope, terms, upper, &good)
        };
        assert_eq!(verdict(&[], 9), None, "empty cut");
        assert_eq!(verdict(&[(unit(0), 0)], 9), None, "zero term");
        assert_eq!(verdict(&[(unit(0), 1), (unit(0), 1)], 9), None, "repeated");
        assert_eq!(verdict(&[(unit(77), 1)], 9), None, "unknown column");
        assert_eq!(
            verdict(&[(unit(0), i128::MAX)], 9),
            None,
            "coefficient overflow"
        );
        assert_eq!(
            super::unit_row_verdict(scope, &[(unit(2), -1)], i128::MAX, &halved),
            None,
            "right-hand side overflow"
        );
    }

    #[test]
    fn verdict_is_tight_and_ignores_cut_term_order() {
        let fx = small_row();
        let row = fx.row;
        let comb = |div| {
            let premise = pf::RowPremise::problem(row, domain::Side::Upper, div, 4);
            proof(vec![(premise, 1)], 1, true)
        };
        let check = |terms: &[(column::Id, i128)], upper, div| {
            super::unit_row_verdict(fx.scope(true), terms, upper, &comb(div))
        };
        // The row itself, in any order: right-hand side 4 and nothing smaller.
        let row_terms = [(unit(2), -1), (unit(0), 1), (unit(1), 2)];
        assert_eq!(check(&row_terms, 4, 1), Some(true));
        assert_eq!(check(&row_terms, 3, 1), Some(false));
        // Dropping `x1` cites `x1 >= 0`; dropping `-x2` would need the missing `x2` upper bound.
        assert_eq!(check(&[(unit(0), 1), (unit(2), -1)], 4, 1), Some(true));
        assert_eq!(check(&[(unit(0), 1), (unit(1), 2)], 100, 1), Some(false));
        // Halved row: `x1 - x2 <= 2`, using `x0 >= 0` and `x2 >= 0`.
        assert_eq!(check(&[(unit(1), 1), (unit(2), -1)], 2, 2), Some(true));
        assert_eq!(check(&[(unit(1), 1), (unit(2), -1)], 1, 2), Some(false));
    }

    #[test]
    fn non_canonical_row_terms_defer() {
        let fx = small_row();
        let build = |terms: &[(column::Id, i64)]| {
            super::RowSide::from_terms(fx.scope(true), terms, domain::Side::Upper, 4).is_some()
        };
        assert!(build(&[(unit(0), 1), (unit(1), 2)]));
        assert!(!build(&[(unit(1), 2), (unit(0), 1)]), "unsorted");
        assert!(!build(&[(unit(0), 1), (unit(0), 2)]), "repeated");
        assert!(!build(&[(unit(0), 1), (unit(77), 2)]), "unknown column");
    }

    #[test]
    fn zero_row_coefficients_need_no_bound() {
        // `x2` is free above, so any nonzero positive share of it would leave the cut unbounded.
        let fx = small_row();
        let scope = fx.scope(true);
        let decide = |terms: &[(column::Id, i64)], cut: &[(column::Id, i128)], upper| {
            super::RowSide::from_terms(scope, terms, domain::Side::Upper, 4)
                .and_then(|row| row.verdict(scope, (1, 1), cut, upper))
        };
        let padded = [(unit(0), 1), (unit(1), 0), (unit(2), 0)];
        for (cut, tight) in [
            (vec![(unit(0), 1)], 4),
            (vec![(unit(0), 1), (unit(1), 1)], 7),
            (vec![(unit(0), 1), (unit(2), -1)], 4),
        ] {
            assert_eq!(decide(&padded, &cut, tight), Some(true), "{cut:?}");
            assert_eq!(decide(&padded, &cut, tight - 1), Some(false), "{cut:?}");
        }
        let needs_missing = [(unit(0), 1), (unit(2), 1)];
        assert_eq!(decide(&padded, &needs_missing, 100), Some(false));
    }

    #[test]
    fn cache_rejects_empty_cuts_and_decides_unsupported_rows() {
        let fx = small_row();
        let mut cache = super::RowSideCache::new(&fx.problem, &fx.sides);
        let global = fx.validity(true);
        let upper = |div| pf::RowPremise::problem(fx.row, domain::Side::Upper, div, 4);
        assert!(!cache.certifies(global, &[], 100, &[(upper(1), 1)]));
        assert!(!cache.certifies(global, &[], 100, &[]));
        // Two halves of the row need the rational check, which finds the same tight bound.
        let halves = [(upper(2), 1), (upper(2), 1)];
        let cut = [(unit(0), 1), (unit(1), 2), (unit(2), -1)];
        assert!(cache.certifies(global, &cut, 4, &halves));
        assert!(!cache.certifies(global, &cut, 3, &halves));
    }

    proptest! {
        #![proptest_config(milp_testkit::proptest_config(1024))]

        /// Any proof shape: whenever the integer path answers, the rational path agrees, and the
        /// cache and the one-shot entry point match the rational path alone.
        #[test]
        fn unit_row_verdict_agrees_with_rational_check(
            cols in prop::collection::vec(col_spec(), 1..=6),
            shape in shape(),
            slack in 0_i64..=3,
            premises in prop::collection::vec(
                (
                    prop_oneof![10 => Just(0_u8), 1 => Just(1), 1 => Just(2), 1 => Just(3)],
                    side(),
                    prop_oneof![
                        10 => 1_i128..=4,
                        2 => -2_i128..=0,
                        1 => Just(1_i128 << 70),
                        1 => Just(i128::MAX),
                    ],
                    prop_oneof![10 => 1_i64..=4, 2 => -2_i64..=0, 1 => Just(i64::MAX)],
                ),
                2,
            ),
            row_count in prop_oneof![1 => Just(0_usize), 10 => Just(1), 2 => Just(2)],
            divisor in prop_oneof![10 => Just(1_i128), 2 => 2_i128..=3, 1 => -1_i128..=0],
            exact_round in prop::bool::weighted(0.85),
            cuts in prop::collection::vec(
                (
                    prop::collection::vec(
                        (
                            0_usize..=7,
                            prop_oneof![
                                20 => -4_i128..=4,
                                1 => Just(i128::MAX),
                                1 => Just(i128::MIN),
                            ],
                        ),
                        0..=6,
                    ),
                    prop_oneof![
                        10 => -12_i128..=12,
                        1 => Just(i128::MAX),
                        1 => Just(i128::MIN),
                    ],
                    any::<bool>(),
                ),
                1..=4,
            ),
        ) {
            let fx = Fixture::new(&cols, shape, slack);
            let row = fx.row;
            let rows: Vec<_> = premises
                .iter()
                .take(row_count)
                .map(|&(kind, side, weight, div)| {
                    let premise = match kind {
                        0 => pf::RowPremise::problem(row, side, div, 0),
                        1 => pf::RowPremise::problem(fx.card, side, div, 0),
                        2 => pf::RowPremise::problem(constraint::Id::new(99), side, div, 0),
                        _ => pf::RowPremise::cut(
                            row_origin::RowRef::Pool(row_origin::PoolRef::new(0)),
                            0,
                        ),
                    };
                    (premise, weight)
                })
                .collect();
            let comb = proof(rows.clone(), divisor, exact_round);
            let flipped: Vec<_> = rows
                .iter()
                .map(|&(premise, weight)| match premise {
                    pf::RowPremise::Problem { constraint, side, divisor, value } => {
                        let other = match side {
                            domain::Side::Upper => domain::Side::Lower,
                            domain::Side::Lower => domain::Side::Upper,
                        };
                        (pf::RowPremise::problem(constraint, other, divisor, value), weight)
                    }
                    pf::RowPremise::Cut { .. } => (premise, weight),
                })
                .collect();
            let mut cache = super::RowSideCache::new(&fx.problem, &fx.sides);
            for (raw, upper, is_global) in cuts {
                let terms: Vec<_> = raw.iter().map(|&(slot, c)| (unit(slot), c)).collect();
                let scope = fx.scope(is_global);
                let validity = fx.validity(is_global);
                let general = |comb: &pf::CombinedProof| {
                    comb.divisor > 0
                        && !terms.is_empty()
                        && coarsen::rational_verdict(scope, &terms, upper, comb)
                };
                if let Some(fast) = super::unit_row_verdict(scope, &terms, upper, &comb) {
                    prop_assert_eq!(fast, general(&comb));
                }
                prop_assert_eq!(
                    coarsen::is_combined_proof_certifiable(
                        &fx.problem, &fx.sides, validity, &terms, upper, &comb,
                    ),
                    general(&comb)
                );
                for rows in [&rows, &flipped] {
                    prop_assert_eq!(
                        cache.certifies(validity, &terms, upper, rows),
                        general(&proof(rows.clone(), 1, true))
                    );
                }
            }
        }

        /// Supported shapes always get an integer verdict, and the implied right-hand side is
        /// exactly where the rational verdict flips.
        #[test]
        fn supported_single_row_proofs_are_decided_at_the_tight_bound(
            cols in prop::collection::vec(col_spec(), 1..=6),
            (shape, side) in (shape(), side()),
            slack in 0_i64..=3,
            weight in 1_i128..=5,
            row_div in 1_i64..=5,
            jitter in prop::collection::vec(prop_oneof![3 => Just(0_i128), 1 => -2_i128..=2], 6),
            is_global in any::<bool>(),
            reversed in any::<bool>(),
        ) {
            let fx = Fixture::new(&cols, shape, slack);
            let row = fx.row;
            let scope = fx.scope(is_global);
            // Cut coefficients near `weight / row_div` times the row, so overlaps nearly cancel.
            let mut terms: Vec<_> = cols
                .iter()
                .zip(&jitter)
                .enumerate()
                .map(|(slot, (spec, noise))| {
                    let have = weight * super::oriented(side, spec.row_coeff());
                    (unit(slot), have.div_euclid(i128::from(row_div)) + noise)
                })
                .filter(|&(_, c)| c != 0)
                .collect();
            if reversed {
                terms.reverse();
            }
            if terms.is_empty() {
                terms.push((unit(0), 1));
            }
            let premise = pf::RowPremise::problem(row, side, row_div, 0);
            let comb = proof(vec![(premise, weight)], 1, true);
            let general = |upper| coarsen::rational_verdict(scope, &terms, upper, &comb);

            let Some(row_side) = super::RowSide::new(scope, row, side) else {
                let range = fx.problem.constraints().get(row).and_then(|c| c.as_linear());
                let (lo, hi) = range.expect("linear row").range().bounds();
                let missing = match side {
                    domain::Side::Upper => hi.is_none(),
                    domain::Side::Lower => lo.is_none(),
                };
                prop_assert!(missing, "a present side must be supported");
                prop_assert!(!general(1 << 110));
                return Ok(());
            };
            match row_side.implied_rhs(scope, (weight, row_div), &terms) {
                Some(super::Reach::Finite(rhs)) => {
                    let tight = -(-rhs).div_euclid(i128::from(row_div));
                    for (upper, want) in [(tight, true), (tight - 1, false)] {
                        prop_assert_eq!(general(upper), want);
                        prop_assert_eq!(
                            super::unit_row_verdict(scope, &terms, upper, &comb),
                            Some(want)
                        );
                    }
                }
                Some(super::Reach::Unbounded) => prop_assert!(!general(1 << 110)),
                None => prop_assert!(false, "supported proof was not decided"),
            }
        }
    }
}
