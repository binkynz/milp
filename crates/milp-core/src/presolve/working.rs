//! The working problem of a presolve with its records.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
//! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

pub(crate) mod canonical {
    //! Exact parallel row canonicalization, rational comparison, and merging.
    //!
    //! # References
    //!
    //! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
    //! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

    use std::cmp::Ordering;

    use milp_simplex::{coefficient, column};

    use crate::model::column as core_column;
    use crate::presolve::working::row::open;
    use crate::presolve::working::strengthen;

    // Canonical representation of a row with at least two live terms: primitive integer coefficients
    // normalized with the first live term positive, its positive GCD scale, oriented sides for
    // `scale * (sum c_j x_j)`, and whether every live column is integer.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Canonical {
        pub(crate) key: Vec<(u32, i128)>,
        pub(crate) scale: u128,
        pub(crate) lower: Option<i128>,
        pub(crate) upper: Option<i128>,
        pub(crate) all_integer: bool,
    }

    // Outcome of merging two parallel rows into one canonical survivor row.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum MergeResult {
        Merged {
            terms: Vec<(u32, i64)>,
            lower: Option<i128>,
            upper: Option<i128>,
        },
        Infeasible,
        Invalid,
    }

    impl Canonical {
        // Canonicalize a row with at least two live terms into primitive positive-leading form.
        pub(crate) fn canonicalize(
            terms: &[(u32, i64)],
            lower: Option<i128>,
            upper: Option<i128>,
            boxes: &[column::Bounds],
            opens: &[open::Open],
            kinds: &[core_column::Integrality],
        ) -> Option<Canonical> {
            let folded = strengthen::RowMath::fold(terms, lower, upper, boxes, opens)?;

            Canonical::from_folded(folded, kinds)
        }

        // Canonicalize an already-folded row with at least two live terms.
        pub(crate) fn from_folded(
            mut folded: strengthen::Folded,
            kinds: &[core_column::Integrality],
        ) -> Option<Canonical> {
            if folded.live.len() < 2 {
                return None;
            }
            folded.live.sort_unstable_by_key(|(slot, _)| *slot);
            if folded.live.windows(2).any(|pair| {
                pair.first()
                    .zip(pair.get(1))
                    .is_none_or(|(left, right)| left.0 >= right.0)
            }) {
                return None;
            }
            let all_integer = folded.live.iter().all(|&(slot, _)| {
                usize::try_from(slot).ok().and_then(|idx| kinds.get(idx))
                    == Some(&core_column::Integrality::Integer)
            });
            let scale = folded.live.iter().fold(0_u128, |acc, &(_, a)| {
                strengthen::RowMath::gcd_u128(acc, i128::from(a).unsigned_abs())
            });
            if scale == 0 {
                return None;
            }
            let scale_i128 = i128::try_from(scale).ok()?;
            let first_a = folded.live.first()?.1;
            let orientation = match first_a < 0 {
                true => Orientation::Negated,
                false => Orientation::Positive,
            };
            let mut key = Vec::with_capacity(folded.live.len());
            for &(slot, a) in &folded.live {
                let signed = match orientation {
                    Orientation::Negated => i128::from(a).checked_neg()?,
                    Orientation::Positive => i128::from(a),
                };
                key.push((slot, signed / scale_i128));
            }
            let (oriented_lower, oriented_upper) = match orientation {
                Orientation::Positive => (folded.lower, folded.upper),
                Orientation::Negated => (
                    match folded.upper {
                        Some(u) => Some(u.checked_neg()?),
                        None => None,
                    },
                    match folded.lower {
                        Some(l) => Some(l.checked_neg()?),
                        None => None,
                    },
                ),
            };

            Some(Canonical {
                key,
                scale,
                lower: oriented_lower,
                upper: oriented_upper,
                all_integer,
            })
        }

        // Exact reduced rational (or tightened integer) bounds `[lo, hi]` on canonical expression `E`.
        pub(crate) fn bounds(&self) -> Option<(Option<(i128, u128)>, Option<(i128, u128)>)> {
            let scale_i128 = i128::try_from(self.scale).ok()?;
            if self.all_integer {
                let lo = match self.lower {
                    Some(v) => Some((strengthen::RowMath::ceil_div(v, scale_i128)?, 1_u128)),
                    None => None,
                };
                let hi = match self.upper {
                    Some(v) => Some((strengthen::RowMath::floor_div(v, scale_i128)?, 1_u128)),
                    None => None,
                };

                return Some((lo, hi));
            }
            let reduce = |num: i128, den: u128| -> Option<(i128, u128)> {
                let g = strengthen::RowMath::gcd_u128(num.unsigned_abs(), den);
                let g_i128 = i128::try_from(g).ok()?;
                Some((num / g_i128, den / g))
            };
            let lo = match self.lower {
                Some(v) => Some(reduce(v, self.scale)?),
                None => None,
            };
            let hi = match self.upper {
                Some(v) => Some(reduce(v, self.scale)?),
                None => None,
            };

            Some((lo, hi))
        }

        // Exact comparison of `a / p` against `b / q` with `p > 0` and `q > 0` in 256-bit arithmetic.
        pub(crate) fn cmp_ratio(lhs: (i128, u128), rhs: (i128, u128)) -> Ordering {
            let ((a, p), (b, q)) = (lhs, rhs);
            match (a < 0, b < 0) {
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                (false, false) => mul_wide(a.unsigned_abs(), q).cmp(&mul_wide(b.unsigned_abs(), p)),
                (true, true) => mul_wide(b.unsigned_abs(), p).cmp(&mul_wide(a.unsigned_abs(), q)),
            }
        }

        // Merge two rows if they share the exact same live canonical support (`>= 2` live terms).
        pub(crate) fn merge_rows(
            first: (&[(u32, i64)], Option<i128>, Option<i128>),
            second: (&[(u32, i64)], Option<i128>, Option<i128>),
            boxes: &[column::Bounds],
            opens: &[open::Open],
            kinds: &[core_column::Integrality],
        ) -> MergeResult {
            let (Some(c1), Some(c2)) = (
                Canonical::canonicalize(first.0, first.1, first.2, boxes, opens, kinds),
                Canonical::canonicalize(second.0, second.1, second.2, boxes, opens, kinds),
            ) else {
                return MergeResult::Invalid;
            };
            if c1.key != c2.key {
                return MergeResult::Invalid;
            }
            let (Some((lo1, hi1)), Some((lo2, hi2))) = (c1.bounds(), c2.bounds()) else {
                return MergeResult::Invalid;
            };
            let best_lo = match (lo1, lo2) {
                (Some(a), Some(b)) => match Canonical::cmp_ratio(a, b) {
                    Ordering::Less => Some(b),
                    Ordering::Equal | Ordering::Greater => Some(a),
                },
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            let best_hi = match (hi1, hi2) {
                (Some(a), Some(b)) => match Canonical::cmp_ratio(a, b) {
                    Ordering::Greater => Some(b),
                    Ordering::Equal | Ordering::Less => Some(a),
                },
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            if let (Some(lo), Some(hi)) = (best_lo, best_hi)
                && Canonical::cmp_ratio(lo, hi) == Ordering::Greater
            {
                return MergeResult::Infeasible;
            }
            let dominates = |a_lo: Option<(i128, u128)>,
                             a_hi: Option<(i128, u128)>,
                             b_lo: Option<(i128, u128)>,
                             b_hi: Option<(i128, u128)>|
             -> bool {
                let lo_ok = match (a_lo, b_lo) {
                    (_, None) => true,
                    (None, Some(_)) => false,
                    (Some(a), Some(b)) => Canonical::cmp_ratio(a, b) != Ordering::Less,
                };
                let hi_ok = match (a_hi, b_hi) {
                    (_, None) => true,
                    (None, Some(_)) => false,
                    (Some(a), Some(b)) => Canonical::cmp_ratio(a, b) != Ordering::Greater,
                };
                lo_ok && hi_ok
            };
            let dominance_fallback = || -> MergeResult {
                if dominates(lo1, hi1, lo2, hi2) {
                    MergeResult::Merged {
                        terms: first.0.to_vec(),
                        lower: first.1,
                        upper: first.2,
                    }
                } else if dominates(lo2, hi2, lo1, hi1) {
                    MergeResult::Merged {
                        terms: second.0.to_vec(),
                        lower: second.1,
                        upper: second.2,
                    }
                } else {
                    MergeResult::Invalid
                }
            };
            let Some(k) = strengthen::RowMath::lcm_u128(
                best_lo.map_or(1, |(_, q)| q),
                best_hi.map_or(1, |(_, q)| q),
            ) else {
                return dominance_fallback();
            };
            let Ok(k_i128) = i128::try_from(k) else {
                return dominance_fallback();
            };
            let scale_bound = |bound: Option<(i128, u128)>| -> Option<Option<i128>> {
                match bound {
                    None => Some(None),
                    Some((p, q)) => {
                        let mult = i128::try_from(k / q).ok()?;
                        Some(Some(p.checked_mul(mult)?))
                    }
                }
            };
            let (Some(lower_pos), Some(upper_pos)) = (scale_bound(best_lo), scale_bound(best_hi))
            else {
                return dominance_fallback();
            };
            let coeff_limit = coefficient::Coefficient::LIMIT.unsigned_abs();
            let coeff_guard = match first
                .0
                .iter()
                .chain(second.0.iter())
                .all(|&(_, a)| a.unsigned_abs() <= coeff_limit)
            {
                true => CoeffGuard::Engine,
                false => CoeffGuard::Unbounded,
            };
            if let Some(built) = pack_scaled(
                &c1.key,
                k_i128,
                lower_pos,
                upper_pos,
                Orientation::Positive,
                coeff_guard,
            ) {
                return MergeResult::Merged {
                    terms: built.0,
                    lower: built.1,
                    upper: built.2,
                };
            }
            if let Some(built) = pack_scaled(
                &c1.key,
                k_i128,
                lower_pos,
                upper_pos,
                Orientation::Negated,
                coeff_guard,
            ) {
                return MergeResult::Merged {
                    terms: built.0,
                    lower: built.1,
                    upper: built.2,
                };
            }

            dominance_fallback()
        }

        // Whether two rows share live canonical support (`>= 2` live terms) and have disjoint ranges.
        pub(crate) fn parallel_conflict(
            first: (&[(u32, i64)], Option<i128>, Option<i128>),
            second: (&[(u32, i64)], Option<i128>, Option<i128>),
            boxes: &[column::Bounds],
            opens: &[open::Open],
            kinds: &[core_column::Integrality],
        ) -> bool {
            matches!(
                Canonical::merge_rows(first, second, boxes, opens, kinds),
                MergeResult::Infeasible
            )
        }

        // Deterministic 64-bit hash of a row's canonical key for trigger screening.
        pub(crate) fn hash_key(key: &[(u32, i128)]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325_u64;
            for &(slot, c) in key {
                h ^= u64::from(slot);
                h = h.wrapping_mul(0x0100_0000_01b3);
                let raw = c.cast_unsigned();
                let lo = u64::try_from(raw & u128::from(u64::MAX)).unwrap_or(0);
                let hi = u64::try_from(raw >> 64).unwrap_or(0);
                h ^= lo;
                h = h.wrapping_mul(0x0100_0000_01b3);
                h ^= hi;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }

            h
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Orientation {
        Positive,
        Negated,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum CoeffGuard {
        Engine,
        Unbounded,
    }

    fn pack_scaled(
        key: &[(u32, i128)],
        k: i128,
        lower_pos: Option<i128>,
        upper_pos: Option<i128>,
        orientation: Orientation,
        coeff_guard: CoeffGuard,
    ) -> Option<(Vec<(u32, i64)>, Option<i128>, Option<i128>)> {
        let mut terms = Vec::with_capacity(key.len());
        for &(slot, c) in key {
            let scaled = c.checked_mul(k)?;
            let signed = match orientation {
                Orientation::Negated => scaled.checked_neg()?,
                Orientation::Positive => scaled,
            };
            let coeff = i64::try_from(signed).ok()?;
            if coeff == 0
                || (coeff_guard == CoeffGuard::Engine
                    && coeff.unsigned_abs() > coefficient::Coefficient::LIMIT.unsigned_abs())
            {
                return None;
            }
            terms.push((slot, coeff));
        }
        let (lower, upper) = match orientation {
            Orientation::Positive => (lower_pos, upper_pos),
            Orientation::Negated => (
                match upper_pos {
                    Some(u) => Some(u.checked_neg()?),
                    None => None,
                },
                match lower_pos {
                    Some(l) => Some(l.checked_neg()?),
                    None => None,
                },
            ),
        };
        let side_fits = |v: i128| {
            i64::try_from(v)
                .is_ok_and(|side| side.unsigned_abs() <= column::Bounds::LIMIT.unsigned_abs())
        };
        if lower.is_some_and(|v| !side_fits(v)) || upper.is_some_and(|v| !side_fits(v)) {
            return None;
        }

        Some((terms, lower, upper))
    }

    fn mul_wide(a: u128, b: u128) -> (u128, u128) {
        let mask = u128::from(u64::MAX);
        let (a_lo, a_hi) = (a & mask, a >> 64);
        let (b_lo, b_hi) = (b & mask, b >> 64);
        let p0 = a_lo * b_lo;
        let p1 = a_lo * b_hi;
        let p2 = a_hi * b_lo;
        let p3 = a_hi * b_hi;
        let mid = (p0 >> 64) + (p1 & mask) + (p2 & mask);
        let lo = (p0 & mask) | (mid << 64);
        let hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64);

        (hi, lo)
    }
}
pub(crate) mod probe {
    //! Binary probing by speculative exact activity propagation.
    //!
    //! # References
    //!
    //! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
    //! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

    use std::cmp::Reverse;
    use std::collections::BTreeMap;
    use std::ops::ControlFlow;

    use milp_simplex::column as engine_column;

    use crate::model::column;
    use crate::presolve::protected::guard;
    use crate::presolve::working::row::{self as working_row, liveness, open, span};
    use crate::presolve::working::strengthen;
    use crate::presolve::{clique, implied, record, working};

    // Maximum number of dirty-row propagation passes per speculative branch in presolve.
    const MAX_BRANCH_PASSES: usize = 8;

    // Maximum number of dirty-row propagation passes in replay verification (exceeds any chain
    // achievable within `MAX_BRANCH_TIGHTENINGS` tightenings while still guaranteeing termination).
    pub(crate) const REPLAY_MAX_BRANCH_PASSES: usize = 64;

    // Maximum number of column bound tightenings performed inside one speculative branch in presolve.
    const MAX_BRANCH_TIGHTENINGS: usize = 128;

    // Maximum number of matrix entries read inside one speculative branch in presolve.
    const MAX_BRANCH_ENTRIES: u64 = 16_384;

    // Maximum number of binary candidates probed per presolve probing invocation.
    pub(crate) const MAX_CANDIDATES: usize = 1_024;

    // Maximum number of probing rounds per presolve invocation.
    pub(crate) const MAX_PROBE_ROUNDS: u32 = 4;

    // Maximum number of bounded-integer shaving rounds per presolve invocation.
    pub(crate) const MAX_INT_PROBE_ROUNDS: u32 = 2;

    // Whether bounded-integer probing runs in a probing round.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum IntProbePolicy {
        Skip,
        Run,
    }

    // Whether bounded-integer probing tightened or fixed any column in the current round.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum IntProbeYield {
        None,
        Tightened,
    }

    // Maximum live non-`Aside` incident degree for a binary column to be considered as a probe
    // candidate, strictly below `MAX_BRANCH_ENTRIES` so one dense binary cannot starve smaller ones.
    pub(crate) const MAX_CANDIDATE_DEGREE: usize = 2_048;

    // Maximum integer bound span `u - l` for multi-branch integer probing and boundary shaving.
    pub(crate) const MAX_INT_PROBE_SPAN: i128 = 4;
    pub(crate) const MAX_SHAVE_PROBE_SPAN: i128 = 64;
    pub(crate) const MAX_INT_PROBE_CANDIDATES: usize = 128;
    pub(crate) const MAX_INT_BRANCH_ENTRIES: u64 = 4_096;
    pub(crate) const MAX_SHAVES_PER_BOUND: u32 = 2;

    // Lower and upper bounds on the base probing entry budget derived from problem nonzeros.
    const MIN_PROBE_ENTRY_BUDGET: u64 = 4_096;
    const MAX_PROBE_ENTRY_BUDGET: u64 = 250_000;

    // Whether speculative branch propagation enforces heuristic presolve caps (`Enforced`) or checks
    // mathematical validity independently of entry/tightening caps (`Replay`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Limits {
        Enforced,
        Replay,
    }

    // Overlaid finite bounds and open-side flags for one column narrowed during a speculative branch.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct BranchBound {
        pub(crate) bounds: engine_column::Bounds,
        pub(crate) open: open::Open,
    }

    // Result of exact speculative branch propagation for `x_b = v` (`v in {0, 1}`).
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum BranchOutcome {
        Infeasible {
            entries: u64,
        },
        Open {
            overlay: BTreeMap<u32, BranchBound>,
            entries: u64,
        },
    }

    // Activity bound on a row when a unit-span column is pinned to its slack value across binary
    // probing branches.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum ProbedRowBound {
        Bounded(i128),
        Vacuous,
        Unknown,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum BranchEval {
        Bounded(i128),
        Refuted,
        Unknown,
    }

    impl BranchOutcome {
        pub(crate) fn entries(&self) -> u64 {
            match self {
                BranchOutcome::Infeasible { entries } | BranchOutcome::Open { entries, .. } => {
                    *entries
                }
            }
        }
    }

    // Borrowed view of one live row read by speculative propagation.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct RowRef<'a> {
        pub(crate) terms: &'a [(u32, i64)],
        pub(crate) lower: Option<i128>,
        pub(crate) upper: Option<i128>,
    }

    // Read-only matrix interface shared between `Working` (primal presolve) and `Replay` (proof
    // verification) so both run the exact same propagation arithmetic without cloning rows or boxes.
    pub(crate) trait ProbeMatrix {
        fn row(&self, slot: u32) -> Option<RowRef<'_>>;
        fn for_each_incident_row(&self, col_slot: u32, visit: impl FnMut(u32) -> ControlFlow<()>);
    }

    // Zero-allocation `ProbeMatrix` adapter over `working::Working`, hiding removed and `Guard::Aside`
    // rows just like `view::Primal`.
    #[derive(Clone, Copy)]
    pub(crate) struct WorkingMatrix<'w> {
        working: &'w working::Working,
    }

    impl<'w> WorkingMatrix<'w> {
        pub(crate) fn new(working: &'w working::Working) -> WorkingMatrix<'w> {
            WorkingMatrix { working }
        }
    }

    impl ProbeMatrix for WorkingMatrix<'_> {
        fn row(&self, slot: u32) -> Option<RowRef<'_>> {
            let listed = self
                .working
                .rows()
                .get(usize::try_from(slot).ok()?)
                .filter(|listed| listed.liveness() == liveness::Liveness::Live)
                .filter(|listed| listed.guard() != guard::Guard::Aside)?;

            Some(RowRef {
                terms: listed.terms(),
                lower: listed.lower(),
                upper: listed.upper(),
            })
        }

        fn for_each_incident_row(
            &self,
            col_slot: u32,
            mut visit: impl FnMut(u32) -> ControlFlow<()>,
        ) {
            let Ok(idx) = usize::try_from(col_slot) else {
                return;
            };
            let Some(entries) = self.working.by_column().get(idx) else {
                return;
            };
            let mut prev: Option<u32> = None;
            for &(row_slot, coeff) in entries {
                if coeff == 0 || prev == Some(row_slot) {
                    continue;
                }
                prev = Some(row_slot);
                let Ok(row_idx) = usize::try_from(row_slot) else {
                    continue;
                };
                let readable = self.working.rows().get(row_idx).is_some_and(|listed| {
                    listed.liveness() == liveness::Liveness::Live
                        && listed.guard() != guard::Guard::Aside
                });
                if !readable {
                    continue;
                }
                if visit(row_slot).is_break() {
                    break;
                }
            }
        }
    }

    // Shared exact `i128` speculative branch propagation core used by `pass::probe::Probe` and
    // `replay::Replay`.
    pub(crate) struct ProbeMath;

    impl ProbeMath {
        // Returns whether column `slot` is currently an unfixed binary integer column on `[0, 1]` with
        // both sides finite.
        pub(crate) fn is_binary(columns: working_row::ColumnView<'_>, slot: usize) -> bool {
            columns.kinds.get(slot) == Some(&column::Integrality::Integer)
                && !open::Open::at(columns.opens, slot).any()
                && columns
                    .boxes
                    .get(slot)
                    .is_some_and(|listed| listed.lower() == 0 && listed.upper() == 1)
        }

        // Returns whether column `slot` is an unfixed unit-span integer column `[l, l + 1]` with
        // both sides finite.
        pub(crate) fn is_unit_span(columns: working_row::ColumnView<'_>, slot: usize) -> bool {
            strengthen::RowMath::is_unit_span_integer(
                slot,
                columns.boxes,
                columns.opens,
                columns.kinds,
            )
        }

        // Deterministic base probing entry budget derived strictly from problem nonzeros.
        pub(crate) fn entry_budget(nonzeros: u64) -> u64 {
            nonzeros
                .saturating_mul(8)
                .clamp(MIN_PROBE_ENTRY_BUDGET, MAX_PROBE_ENTRY_BUDGET)
        }

        // Speculative branch propagation optionally accelerated by 1-step clique propagation.
        pub(crate) fn propagate_with_cliques(
            matrix: &impl ProbeMatrix,
            columns: working_row::ColumnView<'_>,
            probe_slot: u32,
            branch_value: i64,
            limits: Limits,
            cliques: Option<&clique::CliqueTable>,
        ) -> BranchOutcome {
            ProbeMath::propagate_with_implications(
                matrix,
                columns,
                probe_slot,
                branch_value,
                limits,
                cliques,
                None,
            )
        }

        // Speculative branch propagation accelerated by 1-step clique propagation and row-derived
        // implications (`Witness::Row` only, never `Witness::Probed`).
        pub(crate) fn propagate_with_implications(
            matrix: &impl ProbeMatrix,
            columns: working_row::ColumnView<'_>,
            probe_slot: u32,
            branch_value: i64,
            limits: Limits,
            cliques: Option<&clique::CliqueTable>,
            implications: Option<&clique::ImplicationGraph>,
        ) -> BranchOutcome {
            let Ok(probe_idx) = usize::try_from(probe_slot) else {
                return BranchOutcome::Open {
                    overlay: BTreeMap::new(),
                    entries: 0,
                };
            };
            if columns.kinds.get(probe_idx) != Some(&column::Integrality::Integer) {
                return BranchOutcome::Open {
                    overlay: BTreeMap::new(),
                    entries: 0,
                };
            }
            let Some(&listed) = columns.boxes.get(probe_idx) else {
                return BranchOutcome::Open {
                    overlay: BTreeMap::new(),
                    entries: 0,
                };
            };
            let probe_open = open::Open::at(columns.opens, probe_idx);
            let valid_branch = (probe_open.lower || branch_value >= listed.lower())
                && (probe_open.upper || branch_value <= listed.upper())
                && (probe_open.any() || listed.lower() < listed.upper());
            if !valid_branch {
                return BranchOutcome::Open {
                    overlay: BTreeMap::new(),
                    entries: 0,
                };
            }
            let Ok(fixed) = engine_column::Bounds::new(branch_value, branch_value) else {
                return BranchOutcome::Open {
                    overlay: BTreeMap::new(),
                    entries: 0,
                };
            };

            let is_unit = ProbeMath::is_unit_span(columns, probe_idx);
            let (max_passes, max_tightenings, max_entries) = match limits {
                Limits::Enforced => (
                    MAX_BRANCH_PASSES,
                    MAX_BRANCH_TIGHTENINGS,
                    if is_unit {
                        MAX_BRANCH_ENTRIES
                    } else {
                        MAX_INT_BRANCH_ENTRIES
                    },
                ),
                Limits::Replay => (REPLAY_MAX_BRANCH_PASSES, usize::MAX, u64::MAX),
            };
            let limit = i128::from(engine_column::Bounds::LIMIT).unsigned_abs();
            let mut overlay: BTreeMap<u32, BranchBound> = BTreeMap::new();
            overlay.insert(
                probe_slot,
                BranchBound {
                    bounds: fixed,
                    open: open::Open::NONE,
                },
            );
            let mut entries = 0_u64;
            let mut tightenings = 0_usize;
            let mut seed_cols = vec![probe_slot];
            if is_unit
                && let Some(pol) = clique::unit_polarity(columns, probe_slot, branch_value)
                && let Some(lit) = clique::Literal::new(probe_slot, pol)
                && let Err(spent) = ProbeMath::propagate_literal_bfs(
                    (cliques, implications),
                    columns,
                    &mut overlay,
                    lit,
                    (&mut entries, &mut tightenings, &mut seed_cols),
                    (max_entries, max_tightenings),
                )
            {
                return BranchOutcome::Infeasible { entries: spent };
            }
            seed_cols.sort_unstable();
            seed_cols.dedup();
            let mut dirty_rows: Vec<u32> = Vec::new();
            for col_slot in seed_cols {
                if limits == Limits::Enforced && entries >= max_entries {
                    break;
                }
                matrix.for_each_incident_row(col_slot, |row_slot| {
                    if limits == Limits::Enforced && entries >= max_entries {
                        return ControlFlow::Break(());
                    }
                    entries = entries.saturating_add(1);
                    dirty_rows.push(row_slot);
                    ControlFlow::Continue(())
                });
            }
            dirty_rows.sort_unstable();
            dirty_rows.dedup();

            for pass in 0..max_passes {
                if dirty_rows.is_empty() || entries >= max_entries || tightenings >= max_tightenings
                {
                    break;
                }
                let mut next_cols: Vec<u32> = Vec::new();
                for &row_slot in &dirty_rows {
                    if entries >= max_entries || tightenings >= max_tightenings {
                        break;
                    }
                    let Some(row) = matrix.row(row_slot) else {
                        continue;
                    };
                    let row_len = u64::try_from(row.terms.len()).unwrap_or(u64::MAX);
                    if limits == Limits::Enforced && row_len > max_entries.saturating_sub(entries) {
                        continue;
                    }
                    entries = entries.saturating_add(row_len);
                    let Some(span) = span::Span::over_with(row.terms, |col_slot| {
                        let found = ProbeMath::lookup(&overlay, columns, col_slot)?;
                        Some((found.bounds, found.open))
                    }) else {
                        continue;
                    };
                    if span.misses(row.lower, row.upper) {
                        return BranchOutcome::Infeasible { entries };
                    }
                    if !span.narrows(row.lower, row.upper) {
                        continue;
                    }
                    if limits == Limits::Enforced && row_len > max_entries.saturating_sub(entries) {
                        continue;
                    }
                    entries = entries.saturating_add(row_len);

                    let ordered_indices: Vec<usize> = if limits == Limits::Enforced
                        && row.terms.len() > 4
                    {
                        let mut ranked: Vec<(u128, u32, usize)> = row
                            .terms
                            .iter()
                            .enumerate()
                            .map(|(pos, &(col_slot, a))| {
                                let impact = ProbeMath::lookup(&overlay, columns, col_slot).map_or(
                                    0_u128,
                                    |found| {
                                        if found.open.any() {
                                            i128::from(a).unsigned_abs().saturating_mul(1_000_000)
                                        } else {
                                            let width = i128::from(found.bounds.upper())
                                                .saturating_sub(i128::from(found.bounds.lower()))
                                                .unsigned_abs();
                                            width.saturating_mul(i128::from(a).unsigned_abs())
                                        }
                                    },
                                );
                                (impact, col_slot, pos)
                            })
                            .collect();
                        ranked.sort_unstable_by_key(|&(impact, col_slot, _)| {
                            (Reverse(impact), col_slot)
                        });
                        ranked.into_iter().map(|(_, _, pos)| pos).collect()
                    } else {
                        (0..row.terms.len()).collect()
                    };

                    for pos in ordered_indices {
                        let Some(&(col_slot, a)) = row.terms.get(pos) else {
                            continue;
                        };
                        if a == 0 {
                            continue;
                        }
                        let Some(mut cur) = ProbeMath::lookup(&overlay, columns, col_slot) else {
                            continue;
                        };
                        if cur.bounds.lower() == cur.bounds.upper() && !cur.open.any() {
                            continue;
                        }
                        let Ok(col_idx) = usize::try_from(col_slot) else {
                            continue;
                        };
                        let Some(&kind) = columns.kinds.get(col_idx) else {
                            continue;
                        };
                        let derived = implied::Implied::of(
                            &span,
                            (row.lower, row.upper),
                            a,
                            (cur.bounds, cur.open),
                            kind,
                        );
                        let mut changed = false;
                        for candidate in derived.into_iter().flatten() {
                            let (side, value) = candidate;
                            match side {
                                record::Side::Upper
                                    if !cur.open.lower
                                        && value < i128::from(cur.bounds.lower()) =>
                                {
                                    return BranchOutcome::Infeasible { entries };
                                }
                                record::Side::Lower
                                    if !cur.open.upper
                                        && value > i128::from(cur.bounds.upper()) =>
                                {
                                    return BranchOutcome::Infeasible { entries };
                                }
                                _ => {}
                            }
                            if tightenings >= max_tightenings {
                                continue;
                            }
                            if value.unsigned_abs() > limit {
                                continue;
                            }
                            let Ok(val) = i64::try_from(value) else {
                                continue;
                            };
                            let next = match side {
                                record::Side::Upper
                                    if cur.open.upper || val < cur.bounds.upper() =>
                                {
                                    Some((
                                        cur.bounds.lower(),
                                        val,
                                        open::Open {
                                            upper: false,
                                            ..cur.open
                                        },
                                    ))
                                }
                                record::Side::Lower
                                    if cur.open.lower || val > cur.bounds.lower() =>
                                {
                                    Some((
                                        val,
                                        cur.bounds.upper(),
                                        open::Open {
                                            lower: false,
                                            ..cur.open
                                        },
                                    ))
                                }
                                record::Side::Upper | record::Side::Lower => None,
                            };
                            let Some((next_lo, next_hi, next_open)) = next else {
                                continue;
                            };
                            let Ok(next_bounds) = engine_column::Bounds::new(next_lo, next_hi)
                            else {
                                return BranchOutcome::Infeasible { entries };
                            };
                            cur = BranchBound {
                                bounds: next_bounds,
                                open: next_open,
                            };
                            overlay.insert(col_slot, cur);
                            tightenings = tightenings.saturating_add(1);
                            changed = true;
                        }
                        if changed {
                            next_cols.push(col_slot);
                            if cur.bounds.lower() == cur.bounds.upper()
                                && !cur.open.any()
                                && ProbeMath::is_unit_span(columns, col_idx)
                                && let Some(pol) =
                                    clique::unit_polarity(columns, col_slot, cur.bounds.lower())
                                && let Some(lit) = clique::Literal::new(col_slot, pol)
                                && let Err(spent) = ProbeMath::propagate_literal_bfs(
                                    (cliques, implications),
                                    columns,
                                    &mut overlay,
                                    lit,
                                    (&mut entries, &mut tightenings, &mut next_cols),
                                    (max_entries, max_tightenings),
                                )
                            {
                                return BranchOutcome::Infeasible { entries: spent };
                            }
                        }
                        if tightenings >= max_tightenings {
                            break;
                        }
                    }
                }
                if next_cols.is_empty()
                    || pass + 1 == max_passes
                    || entries >= max_entries
                    || tightenings >= max_tightenings
                {
                    break;
                }
                next_cols.sort_unstable();
                next_cols.dedup();
                dirty_rows.clear();
                for col_slot in next_cols {
                    if limits == Limits::Enforced && entries >= max_entries {
                        break;
                    }
                    matrix.for_each_incident_row(col_slot, |row_slot| {
                        if limits == Limits::Enforced && entries >= max_entries {
                            return ControlFlow::Break(());
                        }
                        entries = entries.saturating_add(1);
                        dirty_rows.push(row_slot);
                        ControlFlow::Continue(())
                    });
                }
                if limits == Limits::Enforced && entries >= max_entries {
                    break;
                }
                dirty_rows.sort_unstable();
                dirty_rows.dedup();
            }

            BranchOutcome::Open { overlay, entries }
        }

        fn propagate_literal_bfs(
            (cliques, implications): (
                Option<&clique::CliqueTable>,
                Option<&clique::ImplicationGraph>,
            ),
            columns: working_row::ColumnView<'_>,
            overlay: &mut BTreeMap<u32, BranchBound>,
            start_lit: clique::Literal,
            (entries, tightenings, next_cols): (&mut u64, &mut usize, &mut Vec<u32>),
            (max_entries, max_tightenings): (u64, usize),
        ) -> Result<(), u64> {
            let mut queue = vec![start_lit];
            let mut cursor = 0_usize;
            while let Some(&lit) = queue.get(cursor) {
                cursor = cursor.saturating_add(1);
                if *entries >= max_entries || *tightenings >= max_tightenings {
                    break;
                }
                if let Some(table) = cliques {
                    ProbeMath::propagate_clique(
                        table,
                        columns,
                        overlay,
                        lit,
                        (entries, tightenings, next_cols, &mut queue),
                        (max_entries, max_tightenings),
                    )?;
                }
                if let Some(graph) = implications {
                    ProbeMath::propagate_row_implications(
                        graph,
                        columns,
                        overlay,
                        lit,
                        (entries, tightenings, next_cols, &mut queue),
                        (max_entries, max_tightenings),
                    )?;
                }
            }

            Ok(())
        }

        fn propagate_clique(
            table: &clique::CliqueTable,
            columns: working_row::ColumnView<'_>,
            overlay: &mut BTreeMap<u32, BranchBound>,
            lit: clique::Literal,
            (entries, tightenings, next_cols, lit_queue): (
                &mut u64,
                &mut usize,
                &mut Vec<u32>,
                &mut Vec<clique::Literal>,
            ),
            (max_entries, max_tightenings): (u64, usize),
        ) -> Result<(), u64> {
            for &c_idx in table.by_literal(lit) {
                if *entries >= max_entries || *tightenings >= max_tightenings {
                    break;
                }
                let Some(clique) = table.get(c_idx) else {
                    continue;
                };
                if clique.literals.len() > clique::CliqueTable::MAX_PROBE_CLIQUE {
                    continue;
                }
                for &partner in &clique.literals {
                    if partner == lit {
                        continue;
                    }
                    if *entries >= max_entries || *tightenings >= max_tightenings {
                        break;
                    }
                    *entries = entries.saturating_add(1);
                    let partner_col = partner.column();
                    let Some(cur) = ProbeMath::lookup(overlay, columns, partner_col) else {
                        continue;
                    };
                    let Some(forced_val) = clique::unit_literal_value(columns, partner.negated())
                    else {
                        continue;
                    };
                    if !cur.open.lower && forced_val < cur.bounds.lower()
                        || !cur.open.upper && forced_val > cur.bounds.upper()
                    {
                        return Err(*entries);
                    }
                    if cur.bounds.lower() == forced_val
                        && cur.bounds.upper() == forced_val
                        && !cur.open.any()
                    {
                        continue;
                    }
                    let Ok(fixed) = engine_column::Bounds::new(forced_val, forced_val) else {
                        return Err(*entries);
                    };
                    overlay.insert(
                        partner_col,
                        BranchBound {
                            bounds: fixed,
                            open: open::Open::NONE,
                        },
                    );
                    *tightenings = tightenings.saturating_add(1);
                    next_cols.push(partner_col);
                    if let Some(pol) = clique::unit_polarity(columns, partner_col, forced_val)
                        && let Some(next_lit) = clique::Literal::new(partner_col, pol)
                    {
                        lit_queue.push(next_lit);
                    }
                }
            }

            Ok(())
        }

        fn propagate_row_implications(
            graph: &clique::ImplicationGraph,
            columns: working_row::ColumnView<'_>,
            overlay: &mut BTreeMap<u32, BranchBound>,
            lit: clique::Literal,
            (entries, tightenings, next_cols, lit_queue): (
                &mut u64,
                &mut usize,
                &mut Vec<u32>,
                &mut Vec<clique::Literal>,
            ),
            (max_entries, max_tightenings): (u64, usize),
        ) -> Result<(), u64> {
            for &(to_lit, witness) in graph.edges_of(lit) {
                if *entries >= max_entries || *tightenings >= max_tightenings {
                    break;
                }
                if !matches!(witness, clique::Witness::Row(_)) {
                    continue;
                }
                *entries = entries.saturating_add(1);
                let to_col = to_lit.column();
                let Some(forced_val) = clique::unit_literal_value(columns, to_lit) else {
                    continue;
                };
                let Some(cur) = ProbeMath::lookup(overlay, columns, to_col) else {
                    continue;
                };
                if !cur.open.lower && forced_val < cur.bounds.lower()
                    || !cur.open.upper && forced_val > cur.bounds.upper()
                {
                    return Err(*entries);
                }
                if cur.bounds.lower() == forced_val
                    && cur.bounds.upper() == forced_val
                    && !cur.open.any()
                {
                    continue;
                }
                let Ok(fixed) = engine_column::Bounds::new(forced_val, forced_val) else {
                    return Err(*entries);
                };
                overlay.insert(
                    to_col,
                    BranchBound {
                        bounds: fixed,
                        open: open::Open::NONE,
                    },
                );
                *tightenings = tightenings.saturating_add(1);
                next_cols.push(to_col);
                if let Some(pol) = clique::unit_polarity(columns, to_col, forced_val)
                    && let Some(next_lit) = clique::Literal::new(to_col, pol)
                {
                    lit_queue.push(next_lit);
                }
            }

            for ib in graph.bounds_of(lit) {
                if *entries >= max_entries || *tightenings >= max_tightenings {
                    break;
                }
                if !matches!(ib.witness, clique::Witness::Row(_)) {
                    continue;
                }
                *entries = entries.saturating_add(1);
                let Some(cur) = ProbeMath::lookup(overlay, columns, ib.column) else {
                    continue;
                };
                match ib.side {
                    record::Side::Upper if !cur.open.lower && ib.value < cur.bounds.lower() => {
                        return Err(*entries);
                    }
                    record::Side::Lower if !cur.open.upper && ib.value > cur.bounds.upper() => {
                        return Err(*entries);
                    }
                    _ => {}
                }
                let next = match ib.side {
                    record::Side::Upper if cur.open.upper || ib.value < cur.bounds.upper() => {
                        Some((
                            cur.bounds.lower(),
                            ib.value,
                            open::Open {
                                upper: false,
                                ..cur.open
                            },
                        ))
                    }
                    record::Side::Lower if cur.open.lower || ib.value > cur.bounds.lower() => {
                        Some((
                            ib.value,
                            cur.bounds.upper(),
                            open::Open {
                                lower: false,
                                ..cur.open
                            },
                        ))
                    }
                    record::Side::Upper | record::Side::Lower => None,
                };
                let Some((next_lo, next_hi, next_open)) = next else {
                    continue;
                };
                let Ok(next_bounds) = engine_column::Bounds::new(next_lo, next_hi) else {
                    return Err(*entries);
                };
                overlay.insert(
                    ib.column,
                    BranchBound {
                        bounds: next_bounds,
                        open: next_open,
                    },
                );
                *tightenings = tightenings.saturating_add(1);
                next_cols.push(ib.column);
                if next_lo == next_hi
                    && !next_open.any()
                    && let Ok(col_idx) = usize::try_from(ib.column)
                    && ProbeMath::is_unit_span(columns, col_idx)
                    && let Some(pol) = clique::unit_polarity(columns, ib.column, next_lo)
                    && let Some(next_lit) = clique::Literal::new(ib.column, pol)
                {
                    lit_queue.push(next_lit);
                }
            }

            Ok(())
        }

        // Returns whether `outcome` proves that column `col_slot` satisfies `side` bound `value`
        // (vacuously true when the branch is infeasible).
        pub(crate) fn branch_implies(
            outcome: &BranchOutcome,
            columns: working_row::ColumnView<'_>,
            col_slot: u32,
            side: record::Side,
            value: i64,
        ) -> bool {
            match outcome {
                BranchOutcome::Infeasible { .. } => true,
                BranchOutcome::Open { overlay, .. } => {
                    let Some(found) = ProbeMath::lookup(overlay, columns, col_slot) else {
                        return false;
                    };
                    match side {
                        record::Side::Lower => !found.open.lower && found.bounds.lower() >= value,
                        record::Side::Upper => !found.open.upper && found.bounds.upper() <= value,
                    }
                }
            }
        }

        fn lookup(
            overlay: &BTreeMap<u32, BranchBound>,
            columns: working_row::ColumnView<'_>,
            col_slot: u32,
        ) -> Option<BranchBound> {
            if let Some(&overlaid) = overlay.get(&col_slot) {
                return Some(overlaid);
            }
            let idx = usize::try_from(col_slot).ok()?;
            let bounds = *columns.boxes.get(idx)?;
            let free = open::Open::at(columns.opens, idx);

            Some(BranchBound { bounds, open: free })
        }

        // Exact activity bound on `terms` when `column` is pinned to `slack_val`, derived by
        // propagating `probe = 0` and `probe = 1` over `matrix`. Returns `(bound, entries)`.
        pub(crate) fn probed_row_bound(
            matrix: &impl ProbeMatrix,
            columns: working_row::ColumnView<'_>,
            terms: &[(u32, i64)],
            (column, slack_val): (u32, i64),
            (probe, sense): (u32, record::Side),
            limits: Limits,
            cliques: Option<&clique::CliqueTable>,
        ) -> (ProbedRowBound, u64) {
            let Ok(probe_idx) = usize::try_from(probe) else {
                return (ProbedRowBound::Unknown, 0);
            };
            if !ProbeMath::is_unit_span(columns, probe_idx) {
                return (ProbedRowBound::Unknown, 0);
            }
            let Some(&p_bounds) = columns.boxes.get(probe_idx) else {
                return (ProbedRowBound::Unknown, 0);
            };
            let Ok(pinned_bounds) = engine_column::Bounds::new(slack_val, slack_val) else {
                return (ProbedRowBound::Unknown, 0);
            };
            let eval_branch = |outcome: &BranchOutcome| -> BranchEval {
                match outcome {
                    BranchOutcome::Infeasible { .. } => BranchEval::Refuted,
                    BranchOutcome::Open { overlay, .. } => {
                        if column != probe {
                            let Some(cur) = ProbeMath::lookup(overlay, columns, column) else {
                                return BranchEval::Unknown;
                            };
                            if (!cur.open.lower && slack_val < cur.bounds.lower())
                                || (!cur.open.upper && slack_val > cur.bounds.upper())
                            {
                                return BranchEval::Refuted;
                            }
                        }
                        let Some(row_span) = span::Span::over_with(terms, |col_slot| {
                            if col_slot == column {
                                return Some((pinned_bounds, open::Open::NONE));
                            }
                            let found = ProbeMath::lookup(overlay, columns, col_slot)?;
                            Some((found.bounds, found.open))
                        }) else {
                            return BranchEval::Unknown;
                        };
                        let bound = match sense {
                            record::Side::Upper => {
                                (row_span.open().1 == 0).then_some(row_span.most())
                            }
                            record::Side::Lower => {
                                (row_span.open().0 == 0).then_some(row_span.least())
                            }
                        };
                        match bound {
                            Some(val) => BranchEval::Bounded(val),
                            None => BranchEval::Unknown,
                        }
                    }
                }
            };

            let mut total_entries = 0_u64;
            let mut combined: Option<i128> = None;
            let single = [slack_val];
            let pair = [p_bounds.lower(), p_bounds.upper()];
            let branches: &[i64] = match probe == column {
                true => {
                    if slack_val == p_bounds.lower() || slack_val == p_bounds.upper() {
                        &single
                    } else {
                        return (ProbedRowBound::Unknown, 0);
                    }
                }
                false => &pair,
            };
            for &branch_val in branches {
                let outcome = ProbeMath::propagate_with_cliques(
                    matrix, columns, probe, branch_val, limits, cliques,
                );
                total_entries = total_entries.saturating_add(outcome.entries());
                match eval_branch(&outcome) {
                    BranchEval::Unknown => return (ProbedRowBound::Unknown, total_entries),
                    BranchEval::Refuted => {}
                    BranchEval::Bounded(val) => {
                        combined = Some(match (combined, sense) {
                            (None, _) => val,
                            (Some(prev), record::Side::Upper) => prev.max(val),
                            (Some(prev), record::Side::Lower) => prev.min(val),
                        });
                    }
                }
            }

            let bound = match combined {
                Some(val) => ProbedRowBound::Bounded(val),
                None => ProbedRowBound::Vacuous,
            };

            (bound, total_entries)
        }
    }
}
pub(crate) mod reshape {
    //! Apply column reshaping, bound tightening, objective tracking, and test snapshots in one working-mutation module, because every working mutation maintains the same row, lock, and record invariants.

    pub(crate) mod objective {
        //! Track working objective terms, offsets, and guards across equality substitutions in exact arithmetic, because objective rewrites must match row-side bounds and level offset limits.

        use std::collections::BTreeMap;

        use milp_simplex::column;

        use crate::presolve::working::row::{open, span};
        use crate::presolve::working::substitute::{self, merge};

        // One working objective's current terms stored deterministically by column slot,
        // accumulated substitution offset, whether any level referencing it carries a level row
        // (which pins its terms), and optionally cached exact activity/fixed-sum totals for
        // `O((1 + |formula|) * log obj_len)` substitution checks and commits.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub(crate) struct WorkingObjective {
            terms: BTreeMap<u32, i128>,
            offset: i128,
            guard: ObjectiveGuard,
            activity: Option<ObjectiveActivity>,
        }

        // Whether a working objective may be rewritten by equality substitution or is pinned by a level
        // row.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum ObjectiveGuard {
            Open,
            Pinned,
        }

        // Verified rewritten working objective produced by substituting one column in tests.
        #[cfg(test)]
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub(crate) struct RewrittenObjective {
            pub(crate) terms: Vec<(u32, i64)>,
            pub(crate) offset: i128,
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct ObjectiveActivity {
            fixed_sum: i128,
            act_min: i128,
            act_max: i128,
            open_min: u32,
            open_max: u32,
        }

        impl ObjectiveActivity {
            fn compute(
                terms: &BTreeMap<u32, i128>,
                boxes: &[column::Bounds],
                opens: &[open::Open],
            ) -> Option<ObjectiveActivity> {
                let mut total = ObjectiveActivity {
                    fixed_sum: 0,
                    act_min: 0,
                    act_max: 0,
                    open_min: 0,
                    open_max: 0,
                };
                for (&slot, &coeff) in terms {
                    let contrib = ObjectiveActivity::term(slot, coeff, boxes, opens)?;
                    total = total.add(contrib)?;
                }

                Some(total)
            }

            fn term(
                slot: u32,
                coeff: i128,
                boxes: &[column::Bounds],
                opens: &[open::Open],
            ) -> Option<ObjectiveActivity> {
                let idx = usize::try_from(slot).ok()?;
                let listed = *boxes.get(idx)?;
                let free = open::Open::at(opens, idx);

                ObjectiveActivity::term_state(coeff, listed, free)
            }

            fn term_state(
                coeff: i128,
                listed: column::Bounds,
                free: open::Open,
            ) -> Option<ObjectiveActivity> {
                if coeff == 0 {
                    return Some(ObjectiveActivity {
                        fixed_sum: 0,
                        act_min: 0,
                        act_max: 0,
                        open_min: 0,
                        open_max: 0,
                    });
                }
                if listed.lower() == listed.upper() && !free.any() {
                    let fixed_sum = coeff.checked_mul(i128::from(listed.lower()))?;
                    return Some(ObjectiveActivity {
                        fixed_sum,
                        act_min: 0,
                        act_max: 0,
                        open_min: 0,
                        open_max: 0,
                    });
                }
                let coeff_i64 = i64::try_from(coeff).ok()?;
                let (t_min, t_max) = span::Span::reach(coeff_i64, listed, free);

                Some(ObjectiveActivity {
                    fixed_sum: 0,
                    act_min: t_min.unwrap_or(0),
                    act_max: t_max.unwrap_or(0),
                    open_min: u32::from(t_min.is_none()),
                    open_max: u32::from(t_max.is_none()),
                })
            }

            fn add(self, other: ObjectiveActivity) -> Option<ObjectiveActivity> {
                Some(ObjectiveActivity {
                    fixed_sum: self.fixed_sum.checked_add(other.fixed_sum)?,
                    act_min: self.act_min.checked_add(other.act_min)?,
                    act_max: self.act_max.checked_add(other.act_max)?,
                    open_min: self.open_min.checked_add(other.open_min)?,
                    open_max: self.open_max.checked_add(other.open_max)?,
                })
            }

            fn sub(self, other: ObjectiveActivity) -> Option<ObjectiveActivity> {
                Some(ObjectiveActivity {
                    fixed_sum: self.fixed_sum.checked_sub(other.fixed_sum)?,
                    act_min: self.act_min.checked_sub(other.act_min)?,
                    act_max: self.act_max.checked_sub(other.act_max)?,
                    open_min: self.open_min.checked_sub(other.open_min)?,
                    open_max: self.open_max.checked_sub(other.open_max)?,
                })
            }

            fn exceeds_limit(self) -> bool {
                let limit = i128::from(column::Bounds::LIMIT).unsigned_abs();
                (self.open_min == 0 && self.act_min.unsigned_abs() > limit)
                    || (self.open_max == 0 && self.act_max.unsigned_abs() > limit)
            }
        }

        // Incremental objective patch of size `O(1 + |formula|)` applied in `O((1 + |formula|) * log obj_len)`.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub(crate) struct ObjectivePatch {
            updates: Vec<(u32, Option<i64>)>,
            new_offset: i128,
            new_activity: Option<ObjectiveActivity>,
        }

        struct ObjectiveAccum {
            fixed_sum: i128,
            act_min: i128,
            act_max: i128,
            open_min: u32,
            open_max: u32,
        }

        impl ObjectiveAccum {
            fn new() -> ObjectiveAccum {
                ObjectiveAccum {
                    fixed_sum: 0,
                    act_min: 0,
                    act_max: 0,
                    open_min: 0,
                    open_max: 0,
                }
            }

            fn push(
                &mut self,
                slot: u32,
                val: i128,
                boxes: &[column::Bounds],
                opens: &[open::Open],
            ) -> Option<Option<i64>> {
                if val == 0 {
                    return Some(None);
                }
                let coeff = substitute::SubMath::checked_coeff(val, substitute::Limits::Enforced)?;
                let idx = usize::try_from(slot).ok()?;
                let listed = *boxes.get(idx)?;
                let free = open::Open::at(opens, idx);
                if listed.lower() == listed.upper() && !free.any() {
                    let prod = i128::from(coeff).checked_mul(i128::from(listed.lower()))?;
                    self.fixed_sum = self.fixed_sum.checked_add(prod)?;
                } else {
                    let (t_min, t_max) = span::Span::reach(coeff, listed, free);
                    match t_min {
                        Some(lo) => self.act_min = self.act_min.saturating_add(lo),
                        None => self.open_min = self.open_min.saturating_add(1),
                    }
                    match t_max {
                        Some(hi) => self.act_max = self.act_max.saturating_add(hi),
                        None => self.open_max = self.open_max.saturating_add(1),
                    }
                }

                Some(Some(coeff))
            }
        }

        impl WorkingObjective {
            #[cfg(test)]
            pub(crate) fn new(terms: Vec<(u32, i64)>, guard: ObjectiveGuard) -> WorkingObjective {
                let map = WorkingObjective::fold_terms(terms);

                WorkingObjective {
                    terms: map,
                    offset: 0,
                    guard,
                    activity: None,
                }
            }

            pub(crate) fn with_activity(
                terms: Vec<(u32, i64)>,
                guard: ObjectiveGuard,
                boxes: &[column::Bounds],
                opens: &[open::Open],
            ) -> WorkingObjective {
                let map = WorkingObjective::fold_terms(terms);
                let activity = ObjectiveActivity::compute(&map, boxes, opens);

                WorkingObjective {
                    terms: map,
                    offset: 0,
                    guard,
                    activity,
                }
            }

            fn fold_terms(terms: Vec<(u32, i64)>) -> BTreeMap<u32, i128> {
                let mut map: BTreeMap<u32, i128> = BTreeMap::new();
                for (slot, coeff) in terms {
                    let next = map
                        .get(&slot)
                        .copied()
                        .unwrap_or(0)
                        .saturating_add(i128::from(coeff));
                    if next == 0 {
                        map.remove(&slot);
                    } else {
                        map.insert(slot, next);
                    }
                }

                map
            }

            pub(crate) fn len(&self) -> usize {
                self.terms.len()
            }

            pub(crate) fn iter(&self) -> impl Iterator<Item = (u32, i128)> + '_ {
                self.terms.iter().map(|(&slot, &coeff)| (slot, coeff))
            }

            #[cfg(test)]
            pub(crate) fn to_terms(&self) -> Vec<(u32, i64)> {
                self.iter()
                    .filter_map(|(slot, coeff)| i64::try_from(coeff).ok().map(|c| (slot, c)))
                    .collect()
            }

            pub(crate) fn offset(&self) -> i128 {
                self.offset
            }

            pub(crate) fn guard(&self) -> ObjectiveGuard {
                self.guard
            }

            pub(crate) fn contains(&self, col: u32) -> bool {
                self.terms.contains_key(&col)
            }

            pub(crate) fn update_column_activity(
                &mut self,
                slot: u32,
                old_state: (column::Bounds, open::Open),
                new_state: (column::Bounds, open::Open),
            ) {
                let Some(act) = self.activity else {
                    return;
                };
                let Some(&coeff) = self.terms.get(&slot) else {
                    return;
                };
                let next = ObjectiveActivity::term_state(coeff, old_state.0, old_state.1)
                    .and_then(|old_c| act.sub(old_c))
                    .and_then(|rest| {
                        ObjectiveActivity::term_state(coeff, new_state.0, new_state.1)
                            .and_then(|new_c| rest.add(new_c))
                    });
                self.activity = next;
            }

            #[cfg(test)]
            pub(crate) fn rewrite(&mut self, terms: Vec<(u32, i64)>, offset: i128) {
                self.terms = WorkingObjective::fold_terms(terms);
                self.offset = offset;
                self.activity = None;
            }

            // Prepare an `O((1 + |formula|) * log obj_len)` substitution patch when cached
            // activity is available, falling back to full accumulation only when uncached or on
            // `i128` overflow.
            pub(crate) fn prepare_patch(
                &self,
                boxes: &[column::Bounds],
                opens: &[open::Open],
                formula: &substitute::Formula,
                level_base_offsets: &[i128],
            ) -> Option<ObjectivePatch> {
                if let Some(base_act) = self.activity
                    && let Some(patch) =
                        self.prepare_patch_fast(base_act, boxes, opens, formula, level_base_offsets)
                {
                    return Some(patch);
                }

                let pivot_slot = formula.column.get();
                let &w_k = self.terms.get(&pivot_slot)?;
                let mut acc = ObjectiveAccum::new();
                let mut updates = Vec::with_capacity(1_usize.saturating_add(formula.terms.len()));
                updates.push((pivot_slot, None));
                let mut formula_deltas: BTreeMap<u32, i128> = BTreeMap::new();
                if w_k != 0 {
                    for &(j, c_j) in &formula.terms {
                        let delta = w_k.checked_mul(i128::from(c_j))?;
                        let entry = formula_deltas.entry(j).or_insert(0);
                        *entry = entry.checked_add(delta)?;
                    }
                }
                for (&slot, &coeff) in &self.terms {
                    if slot == pivot_slot {
                        continue;
                    }
                    let delta = formula_deltas.remove(&slot).unwrap_or(0);
                    let val = coeff.checked_add(delta)?;
                    let checked = acc.push(slot, val, boxes, opens)?;
                    if delta != 0 {
                        updates.push((slot, checked));
                    }
                }
                for (slot, val) in formula_deltas {
                    if slot == pivot_slot {
                        if val != 0 {
                            return None;
                        }
                        continue;
                    }
                    if let Some(new_c) = acc.push(slot, val, boxes, opens)? {
                        updates.push((slot, Some(new_c)));
                    }
                }
                let limit = i128::from(column::Bounds::LIMIT).unsigned_abs();
                if (acc.open_min == 0 && acc.act_min.unsigned_abs() > limit)
                    || (acc.open_max == 0 && acc.act_max.unsigned_abs() > limit)
                {
                    return None;
                }
                let offset_delta = w_k.checked_mul(formula.rhs)?;
                let new_offset = self.offset.checked_add(offset_delta)?;
                let emitted_offset = new_offset.checked_add(acc.fixed_sum)?;
                for &base in level_base_offsets {
                    base.checked_add(emitted_offset)?;
                }

                Some(ObjectivePatch {
                    updates,
                    new_offset,
                    new_activity: None,
                })
            }

            fn prepare_patch_fast(
                &self,
                base_act: ObjectiveActivity,
                boxes: &[column::Bounds],
                opens: &[open::Open],
                formula: &substitute::Formula,
                level_base_offsets: &[i128],
            ) -> Option<ObjectivePatch> {
                let pivot_slot = formula.column.get();
                let &w_k = self.terms.get(&pivot_slot)?;
                let offset_delta = w_k.checked_mul(formula.rhs)?;
                let new_offset = self.offset.checked_add(offset_delta)?;
                let mut act =
                    base_act.sub(ObjectiveActivity::term(pivot_slot, w_k, boxes, opens)?)?;
                let mut updates = Vec::with_capacity(1_usize.saturating_add(formula.terms.len()));
                updates.push((pivot_slot, None));
                if w_k != 0 {
                    if merge::is_strictly_sorted(&formula.terms) {
                        for &(j, c_j) in &formula.terms {
                            if j == pivot_slot {
                                return None;
                            }
                            if c_j == 0 {
                                continue;
                            }
                            let old_a = self.terms.get(&j).copied();
                            let delta = w_k.checked_mul(i128::from(c_j))?;
                            let new_val = old_a.unwrap_or(0).checked_add(delta)?;
                            if let Some(old_coeff) = old_a {
                                act =
                                    act.sub(ObjectiveActivity::term(j, old_coeff, boxes, opens)?)?;
                            }
                            if new_val == 0 {
                                updates.push((j, None));
                            } else {
                                let new_coeff = substitute::SubMath::checked_coeff(
                                    new_val,
                                    substitute::Limits::Enforced,
                                )?;
                                act = act.add(ObjectiveActivity::term(
                                    j,
                                    i128::from(new_coeff),
                                    boxes,
                                    opens,
                                )?)?;
                                updates.push((j, Some(new_coeff)));
                            }
                        }
                    } else {
                        let mut formula_deltas: BTreeMap<u32, i128> = BTreeMap::new();
                        for &(j, c_j) in &formula.terms {
                            if j == pivot_slot && c_j != 0 {
                                return None;
                            }
                            if c_j == 0 {
                                continue;
                            }
                            let delta = w_k.checked_mul(i128::from(c_j))?;
                            let entry = formula_deltas.entry(j).or_insert(0);
                            *entry = entry.checked_add(delta)?;
                        }
                        for (j, delta) in formula_deltas {
                            let old_a = self.terms.get(&j).copied();
                            let new_val = old_a.unwrap_or(0).checked_add(delta)?;
                            if let Some(old_coeff) = old_a {
                                act =
                                    act.sub(ObjectiveActivity::term(j, old_coeff, boxes, opens)?)?;
                            }
                            if new_val == 0 {
                                updates.push((j, None));
                            } else {
                                let new_coeff = substitute::SubMath::checked_coeff(
                                    new_val,
                                    substitute::Limits::Enforced,
                                )?;
                                act = act.add(ObjectiveActivity::term(
                                    j,
                                    i128::from(new_coeff),
                                    boxes,
                                    opens,
                                )?)?;
                                updates.push((j, Some(new_coeff)));
                            }
                        }
                    }
                }
                if act.exceeds_limit() {
                    return None;
                }
                let emitted_offset = new_offset.checked_add(act.fixed_sum)?;
                for &base in level_base_offsets {
                    base.checked_add(emitted_offset)?;
                }

                Some(ObjectivePatch {
                    updates,
                    new_offset,
                    new_activity: Some(act),
                })
            }

            pub(crate) fn apply_patch(&mut self, patch: ObjectivePatch) -> Vec<u32> {
                let mut touched = Vec::with_capacity(patch.updates.len());
                for (slot, coeff) in patch.updates {
                    match coeff {
                        Some(val) if val != 0 => {
                            self.terms.insert(slot, i128::from(val));
                            touched.push(slot);
                        }
                        Some(_) | None => {
                            self.terms.remove(&slot);
                        }
                    }
                }
                self.offset = patch.new_offset;
                self.activity = patch.new_activity;

                touched
            }

            // Check whether `formula` can be substituted into this working objective in
            // `O((1 + |formula|) * log obj_len)` when cached activity is present.
            pub(crate) fn can_substitute(
                &self,
                boxes: &[column::Bounds],
                opens: &[open::Open],
                formula: &substitute::Formula,
                level_base_offsets: &[i128],
            ) -> bool {
                self.prepare_patch(boxes, opens, formula, level_base_offsets)
                    .is_some()
            }

            // Substitute `formula` into this working objective, returning a full rewritten copy for
            // verification and tests.
            #[cfg(test)]
            pub(crate) fn substitute(
                &self,
                boxes: &[column::Bounds],
                opens: &[open::Open],
                formula: &substitute::Formula,
                level_base_offsets: &[i128],
            ) -> Option<RewrittenObjective> {
                let pivot_slot = formula.column.get();
                let &w_k = self.terms.get(&pivot_slot)?;
                let mut map: BTreeMap<u32, i128> = BTreeMap::new();
                for (&slot, &coeff) in &self.terms {
                    if slot != pivot_slot {
                        map.insert(slot, coeff);
                    }
                }
                if w_k != 0 {
                    for &(j, c_j) in &formula.terms {
                        let delta = w_k.checked_mul(i128::from(c_j))?;
                        let entry = map.entry(j).or_insert(0);
                        *entry = entry.checked_add(delta)?;
                    }
                }
                let mut acc = ObjectiveAccum::new();
                let mut new_terms = Vec::with_capacity(map.len());
                for (slot, val) in map {
                    if let Some(coeff) = acc.push(slot, val, boxes, opens)? {
                        new_terms.push((slot, coeff));
                    }
                }
                let limit = i128::from(column::Bounds::LIMIT).unsigned_abs();
                if (acc.open_min == 0 && acc.act_min.unsigned_abs() > limit)
                    || (acc.open_max == 0 && acc.act_max.unsigned_abs() > limit)
                {
                    return None;
                }
                let offset_delta = w_k.checked_mul(formula.rhs)?;
                let new_offset = self.offset.checked_add(offset_delta)?;
                let emitted_offset = new_offset.checked_add(acc.fixed_sum)?;
                for &base in level_base_offsets {
                    base.checked_add(emitted_offset)?;
                }

                Some(RewrittenObjective {
                    terms: new_terms,
                    offset: new_offset,
                })
            }
        }

        #[cfg(test)]
        mod tests {
            use milp_simplex::{coefficient, column};

            use crate::model::column as core_column;
            use crate::presolve::working::reshape::objective;
            use crate::presolve::working::row::open;
            use crate::presolve::working::substitute;

            fn make_bounds(lo: i64, hi: i64) -> Result<column::Bounds, &'static str> {
                column::Bounds::new(lo, hi).map_err(|_| "invalid test bounds")
            }

            fn unsort_terms(terms: &[(u32, i64)]) -> Vec<(u32, i64)> {
                if terms.len() >= 2 {
                    terms.iter().copied().rev().collect()
                } else if let Some(&(slot, coeff)) = terms.first() {
                    vec![(slot, coeff), (slot, 0)]
                } else {
                    Vec::new()
                }
            }

            fn unsort_formula(formula: &substitute::Formula) -> substitute::Formula {
                let mut terms: Vec<(u32, i64)> = formula.terms.iter().copied().rev().collect();
                if terms.len() < 2 {
                    if terms.is_empty() {
                        terms.push((0, 0));
                    }
                    terms.push((0, 0));
                }
                substitute::Formula {
                    column: formula.column,
                    rhs: formula.rhs,
                    terms,
                }
            }

            fn next_u64(state: &mut u64) -> u64 {
                *state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                *state
            }

            #[test]
            fn map_lookup_and_contains_track_new_and_rewrite() {
                let mut obj = objective::WorkingObjective::new(
                    vec![(1, 3), (4, -2), (7, 5)],
                    objective::ObjectiveGuard::Open,
                );
                assert_eq!(obj.len(), 3);
                assert!(obj.contains(1));
                assert!(obj.contains(4));
                assert!(obj.contains(7));
                assert!(!obj.contains(0));
                assert!(!obj.contains(2));
                assert!(!obj.contains(8));

                obj.rewrite(vec![(7, 5), (1, 3)], 12);
                assert_eq!(obj.to_terms(), vec![(1, 3), (7, 5)]);
                assert!(obj.contains(1));
                assert!(obj.contains(7));
                assert!(!obj.contains(4));

                obj.rewrite(vec![(2, 1), (5, -4)], -3);
                assert_eq!(obj.to_terms(), vec![(2, 1), (5, -4)]);
                assert!(obj.contains(2));
                assert!(obj.contains(5));
                assert!(!obj.contains(1));
            }

            #[test]
            fn objective_substitute_matches_unsorted_edge_cases() -> Result<(), &'static str> {
                let b0 = make_bounds(-10, 10)?;
                let b_fixed = make_bounds(3, 3)?;
                let b_open = make_bounds(0, column::Bounds::LIMIT)?;
                let boxes = vec![b0, b_fixed, b0, b0, b_open, b0];
                let opens = vec![
                    open::Open::NONE,
                    open::Open::NONE,
                    open::Open::NONE,
                    open::Open::NONE,
                    open::Open {
                        lower: false,
                        upper: true,
                    },
                    open::Open::NONE,
                ];

                let formula = substitute::Formula {
                    column: core_column::Id::new(2),
                    rhs: 4,
                    terms: vec![(0, 3), (1, -2), (3, 5), (4, -1)],
                };
                let sorted_terms = vec![(0, 6), (1, -4), (2, -2), (5, 7)];
                let unsorted_terms = unsort_terms(&sorted_terms);

                for guard in [
                    objective::ObjectiveGuard::Open,
                    objective::ObjectiveGuard::Pinned,
                ] {
                    let mut obj_fast =
                        objective::WorkingObjective::new(sorted_terms.clone(), guard);
                    obj_fast.rewrite(sorted_terms.clone(), 10);
                    let mut obj_slow =
                        objective::WorkingObjective::new(unsorted_terms.clone(), guard);
                    obj_slow.rewrite(unsorted_terms.clone(), 10);

                    let res_fast = obj_fast.substitute(&boxes, &opens, &formula, &[5, -8]);
                    let res_slow = obj_slow.substitute(&boxes, &opens, &formula, &[5, -8]);
                    let res_slow_f =
                        obj_fast.substitute(&boxes, &opens, &unsort_formula(&formula), &[5, -8]);
                    assert_eq!(res_fast, res_slow);
                    assert_eq!(res_fast, res_slow_f);
                    assert_eq!(
                        obj_fast.can_substitute(&boxes, &opens, &formula, &[5, -8]),
                        res_fast.is_some()
                    );
                    assert_eq!(
                        obj_slow.can_substitute(&boxes, &opens, &formula, &[5, -8]),
                        res_slow.is_some()
                    );
                    let Some(rewritten) = res_fast else {
                        return Err("expected valid objective rewrite");
                    };
                    assert_eq!(rewritten.terms, vec![(3, -10), (4, 2), (5, 7)]);
                    assert_eq!(rewritten.offset, 2);
                }

                // Total cancellation to empty objective.
                let cancel_terms = vec![(0, -6), (1, 4), (2, 2), (3, -10), (4, 2), (5, 0)];
                let cancel_fast = objective::WorkingObjective::new(
                    cancel_terms.clone(),
                    objective::ObjectiveGuard::Open,
                );
                let cancel_slow = objective::WorkingObjective::new(
                    unsort_terms(&cancel_terms),
                    objective::ObjectiveGuard::Open,
                );
                let out_fast = cancel_fast.substitute(&boxes, &opens, &formula, &[0]);
                let out_slow = cancel_slow.substitute(&boxes, &opens, &formula, &[0]);
                assert_eq!(out_fast, out_slow);
                assert_eq!(
                    cancel_fast.can_substitute(&boxes, &opens, &formula, &[0]),
                    out_fast.is_some()
                );
                let Some(out_rewritten) = out_fast else {
                    return Err("expected empty cancelled objective");
                };
                assert!(out_rewritten.terms.is_empty());
                assert_eq!(out_rewritten.offset, 8);

                // Explicit zero pivot and cancelling duplicate pivot are dropped when folding terms.
                let huge_formula = substitute::Formula {
                    column: core_column::Id::new(2),
                    rhs: i128::MAX,
                    terms: vec![(0, i64::MAX), (3, i64::MIN)],
                };
                let wk0_terms = vec![(1, 3), (2, 0), (5, -4)];
                let wk0_fast = objective::WorkingObjective::new(
                    wk0_terms.clone(),
                    objective::ObjectiveGuard::Open,
                );
                let wk0_slow = objective::WorkingObjective::new(
                    unsort_terms(&wk0_terms),
                    objective::ObjectiveGuard::Open,
                );
                assert!(!wk0_fast.contains(2));
                assert!(!wk0_slow.contains(2));
                assert_eq!(wk0_fast.to_terms(), vec![(1, 3), (5, -4)]);
                assert_eq!(wk0_slow.to_terms(), vec![(1, 3), (5, -4)]);
                assert!(!wk0_fast.can_substitute(&boxes, &opens, &huge_formula, &[1]));
                assert_eq!(
                    wk0_fast.substitute(&boxes, &opens, &huge_formula, &[1]),
                    None
                );

                let dup_cancel = objective::WorkingObjective::new(
                    vec![(2, 6), (2, -6), (5, 2)],
                    objective::ObjectiveGuard::Open,
                );
                assert!(!dup_cancel.contains(2));
                assert_eq!(dup_cancel.to_terms(), vec![(5, 2)]);

                // Duplicate terms summing past i64::MAX preserve exact i128 accumulation.
                let wide_dup = objective::WorkingObjective::new(
                    vec![(0, i64::MAX), (0, 1)],
                    objective::ObjectiveGuard::Open,
                );
                let wide_terms: Vec<(u32, i128)> = wide_dup.iter().collect();
                assert_eq!(wide_terms, vec![(0, i128::from(i64::MAX) + 1)]);

                // Absent pivot returns None / false.
                let absent = objective::WorkingObjective::new(
                    vec![(0, 1), (1, 2)],
                    objective::ObjectiveGuard::Open,
                );
                assert!(!absent.contains(2));
                assert!(!absent.can_substitute(&boxes, &opens, &formula, &[]));
                assert_eq!(absent.substitute(&boxes, &opens, &formula, &[]), None);

                Ok(())
            }

            #[test]
            fn objective_substitute_overflow_and_limits_match_fallback() -> Result<(), &'static str>
            {
                let cap = coefficient::Coefficient::LIMIT;
                let bound_lim = column::Bounds::LIMIT;
                let b_unit = make_bounds(-1, 1)?;
                let b_fixed = make_bounds(5, 5)?;
                let b_wide = make_bounds(-bound_lim, bound_lim)?;
                let boxes = vec![b_unit, b_fixed, b_wide, b_unit];
                let opens = vec![open::Open::NONE; 4];

                // Coefficient limit exceeded.
                let f_coeff = substitute::Formula {
                    column: core_column::Id::new(0),
                    rhs: 0,
                    terms: vec![(3, cap)],
                };
                let obj_coeff_terms = vec![(0, 2), (3, 1)];
                let obj_coeff_fast = objective::WorkingObjective::new(
                    obj_coeff_terms.clone(),
                    objective::ObjectiveGuard::Open,
                );
                let obj_coeff_slow = objective::WorkingObjective::new(
                    unsort_terms(&obj_coeff_terms),
                    objective::ObjectiveGuard::Open,
                );
                assert!(!obj_coeff_fast.can_substitute(&boxes, &opens, &f_coeff, &[]));
                assert!(!obj_coeff_slow.can_substitute(&boxes, &opens, &f_coeff, &[]));
                assert_eq!(
                    obj_coeff_fast.substitute(&boxes, &opens, &f_coeff, &[]),
                    None
                );
                assert_eq!(
                    obj_coeff_slow.substitute(&boxes, &opens, &f_coeff, &[]),
                    None
                );

                // Activity exceeding Bounds::LIMIT.
                let f_act = substitute::Formula {
                    column: core_column::Id::new(0),
                    rhs: 0,
                    terms: vec![(2, 2)],
                };
                let obj_act_terms = vec![(0, 1), (3, 1)];
                let obj_act_fast = objective::WorkingObjective::new(
                    obj_act_terms.clone(),
                    objective::ObjectiveGuard::Open,
                );
                let obj_act_slow = objective::WorkingObjective::new(
                    unsort_terms(&obj_act_terms),
                    objective::ObjectiveGuard::Open,
                );
                assert!(!obj_act_fast.can_substitute(&boxes, &opens, &f_act, &[]));
                assert!(!obj_act_slow.can_substitute(&boxes, &opens, &f_act, &[]));
                assert_eq!(obj_act_fast.substitute(&boxes, &opens, &f_act, &[]), None);
                assert_eq!(obj_act_slow.substitute(&boxes, &opens, &f_act, &[]), None);

                // level_base_offsets + emitted_offset overflow (including fixed_sum).
                let f_off = substitute::Formula {
                    column: core_column::Id::new(0),
                    rhs: 1,
                    terms: vec![(1, 2)],
                };
                let obj_off_terms = vec![(0, 1), (1, 1)];
                let obj_off_fast = objective::WorkingObjective::new(
                    obj_off_terms.clone(),
                    objective::ObjectiveGuard::Open,
                );
                let obj_off_slow = objective::WorkingObjective::new(
                    unsort_terms(&obj_off_terms),
                    objective::ObjectiveGuard::Open,
                );
                // emitted_offset = 1 + (1 + 2) * 5 = 16; i128::MAX - 10 + 16 overflows.
                let bad_base = [i128::MAX - 10];
                assert!(!obj_off_fast.can_substitute(&boxes, &opens, &f_off, &bad_base));
                assert!(!obj_off_slow.can_substitute(&boxes, &opens, &f_off, &bad_base));
                assert_eq!(
                    obj_off_fast.substitute(&boxes, &opens, &f_off, &bad_base),
                    None
                );
                assert_eq!(
                    obj_off_slow.substitute(&boxes, &opens, &f_off, &bad_base),
                    None
                );

                // Good base succeeds identically on both paths.
                let good_base = [i128::MAX - 16];
                assert!(obj_off_fast.can_substitute(&boxes, &opens, &f_off, &good_base));
                assert_eq!(
                    obj_off_fast.substitute(&boxes, &opens, &f_off, &good_base),
                    obj_off_slow.substitute(&boxes, &opens, &f_off, &good_base)
                );

                Ok(())
            }

            #[test]
            fn objective_substitute_sweep_matches_unsorted_fallback() -> Result<(), &'static str> {
                let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
                let coeff_choices = [-3_i64, -2, -1, 0, 1, 2, 3, 1_000_000_000];
                let boxes = vec![
                    make_bounds(-5, 5)?,
                    make_bounds(2, 2)?,
                    make_bounds(0, 1)?,
                    make_bounds(-3, 4)?,
                    make_bounds(0, column::Bounds::LIMIT)?,
                    make_bounds(-10, 10)?,
                ];
                let opens = vec![
                    open::Open::NONE,
                    open::Open::NONE,
                    open::Open::NONE,
                    open::Open::NONE,
                    open::Open {
                        lower: false,
                        upper: true,
                    },
                    open::Open::NONE,
                ];

                for _ in 0..200 {
                    let pivot_slot = u32::try_from(next_u64(&mut seed) % 6).map_err(|_| "slot")?;
                    let mut obj_terms = Vec::new();
                    let mut f_terms = Vec::new();
                    for slot in 0..6_u32 {
                        if next_u64(&mut seed).is_multiple_of(2) {
                            let c_idx = usize::try_from(next_u64(&mut seed) % 8)
                                .map_err(|_| "coeff idx")?;
                            let c = *coeff_choices.get(c_idx).ok_or("coeff")?;
                            obj_terms.push((slot, c));
                        }
                        if slot != pivot_slot && next_u64(&mut seed).is_multiple_of(2) {
                            let c_idx = usize::try_from(next_u64(&mut seed) % 8)
                                .map_err(|_| "f coeff idx")?;
                            let c = *coeff_choices.get(c_idx).ok_or("f coeff")?;
                            f_terms.push((slot, c));
                        }
                    }
                    let rhs_raw = i128::from(
                        *coeff_choices
                            .get(usize::try_from(next_u64(&mut seed) % 7).map_err(|_| "rhs idx")?)
                            .ok_or("rhs")?,
                    );
                    let formula = substitute::Formula {
                        column: core_column::Id::new(pivot_slot),
                        rhs: rhs_raw,
                        terms: f_terms,
                    };
                    let mut obj_fast = objective::WorkingObjective::new(
                        obj_terms.clone(),
                        objective::ObjectiveGuard::Open,
                    );
                    let mut obj_slow = objective::WorkingObjective::new(
                        unsort_terms(&obj_terms),
                        objective::ObjectiveGuard::Open,
                    );
                    let init_offset = i128::from(
                        *coeff_choices
                            .get(usize::try_from(next_u64(&mut seed) % 7).map_err(|_| "off idx")?)
                            .ok_or("off")?,
                    );
                    obj_fast.rewrite(obj_terms, init_offset);
                    obj_slow.rewrite(obj_slow.to_terms(), init_offset);
                    let bases = [100_i128, -50_i128];

                    let fast = obj_fast.substitute(&boxes, &opens, &formula, &bases);
                    let slow_o = obj_slow.substitute(&boxes, &opens, &formula, &bases);
                    let slow_f =
                        obj_fast.substitute(&boxes, &opens, &unsort_formula(&formula), &bases);
                    assert_eq!(fast, slow_o);
                    assert_eq!(fast, slow_f);
                    assert_eq!(
                        obj_fast.can_substitute(&boxes, &opens, &formula, &bases),
                        fast.is_some()
                    );
                    assert_eq!(
                        obj_slow.can_substitute(&boxes, &opens, &formula, &bases),
                        slow_o.is_some()
                    );
                    let mut obj_act = objective::WorkingObjective::with_activity(
                        obj_fast.to_terms(),
                        objective::ObjectiveGuard::Open,
                        &boxes,
                        &opens,
                    );
                    obj_act.offset = init_offset;
                    let patch = obj_act.prepare_patch(&boxes, &opens, &formula, &bases);
                    assert_eq!(patch.is_some(), fast.is_some());
                    if let (Some(p), Some(expected)) = (patch, fast) {
                        let _ = obj_act.apply_patch(p);
                        let actual: Vec<(u32, i64)> = obj_act
                            .iter()
                            .filter(|&(_, c)| c != 0)
                            .filter_map(|(s, c)| i64::try_from(c).ok().map(|v| (s, v)))
                            .collect();
                        assert_eq!(actual, expected.terms);
                        assert_eq!(obj_act.offset(), expected.offset);
                    }
                }

                Ok(())
            }
        }
    }

    use milp_simplex::{coefficient, column as engine_column};

    use crate::model::{column, row};
    use crate::presolve::protected::guard;
    use crate::presolve::record;
    use crate::presolve::working;
    use crate::presolve::working::row::{liveness, open, span};

    // The four changes of the column passes. Each is applied only where the working problem still
    // has the shape the pass read, and otherwise left out whole.
    pub(crate) struct Reshape<'w> {
        working: &'w mut working::Working,
    }

    impl<'w> Reshape<'w> {
        pub(crate) fn new(working: &'w mut working::Working) -> Reshape<'w> {
            Reshape { working }
        }

        // An open column held at one value of its box as dominated.
        pub(crate) fn dominate(&mut self, column: column::Id, value: i64) -> bool {
            self.fix_column(column, value, record::Fixing::Dominated)
        }

        // An open column fixed at one value of its box by lock-based dual fixing.
        pub(crate) fn dual_fix(&mut self, column: column::Id, value: i64) -> bool {
            self.fix_column(column, value, record::Fixing::Dual)
        }

        // An open column with lower bound 0 merged into another: its box added to the other's and
        // its own left at 0, so every span reads the pair's sum on the other's term alone.
        pub(crate) fn merge(&mut self, column: column::Id, into: column::Id) -> bool {
            let boxes = &self.working.columns.boxes;
            let (Some(&own), Some(&other)) = (boxes.get(column.slot()), boxes.get(into.slot()))
            else {
                return false;
            };
            let open = own.lower() == 0
                && other.lower() == 0
                && own.upper() > 0
                && other.upper() > 0
                && column != into;
            let upper = own.upper();
            let summed = other
                .upper()
                .checked_add(upper)
                .and_then(|total| engine_column::Bounds::new(0, total).ok());
            let (true, Some(summed), Ok(zero)) = (open, summed, engine_column::Bounds::new(0, 0))
            else {
                return false;
            };
            let into_open = open::Open::at(&self.working.columns.opens, into.slot());
            let own_open = open::Open::at(&self.working.columns.opens, column.slot());
            if let Some(listed) = self.working.columns.boxes.get_mut(into.slot()) {
                *listed = summed;
            }
            if let Some(listed) = self.working.columns.boxes.get_mut(column.slot()) {
                *listed = zero;
            }
            self.working.refresh_objective_column(
                into.get(),
                (other, into_open),
                (summed, into_open),
            );
            self.working
                .refresh_objective_column(column.get(), (own, own_open), (zero, own_open));
            self.working.journal.records.push(record::Record::Merged {
                column,
                into,
                upper,
            });

            true
        }

        // A merged column's gate row added into the gate row of the column that stands for it, and
        // removed: with the merged column at 0 its row reads only the gate, whose coefficient and
        // side move into the other row. Refused unless both rows stand and are removable, the row to
        // remove has every column but the gate at one value, and both have only an upper side.
        pub(crate) fn join(&mut self, row: row::Id, into: row::Id, gate: column::Id) -> bool {
            let Some((coefficient, side)) = self.read(row, gate) else {
                return false;
            };
            let target = self.working.matrix.rows.get(into.slot()).filter(|listed| {
                listed.liveness() == liveness::Liveness::Live
                    && listed.guard() == guard::Guard::Open
                    && listed.lower().is_none()
                    && row != into
            });
            let Some(target) = target else {
                return false;
            };
            let mut summed = None;
            let mut target_fixed = 0_i128;
            let mut act_min = 0_i128;
            let mut open_min = 0_u32;
            let mut terms = Vec::with_capacity(target.terms().len());
            for &(slot, a) in target.terms() {
                let Ok(idx) = usize::try_from(slot) else {
                    return false;
                };
                let Some(&held) = self.working.columns.boxes.get(idx) else {
                    return false;
                };
                let free = open::Open::at(&self.working.columns.opens, idx);
                let coeff = if slot == gate.get() && summed.is_none() {
                    let Some(next) = a.checked_add(coefficient) else {
                        return false;
                    };
                    if next == 0
                        || next.unsigned_abs() > coefficient::Coefficient::LIMIT.unsigned_abs()
                    {
                        return false;
                    }
                    summed = Some(next);
                    next
                } else {
                    a
                };
                if held.lower() == held.upper() && !free.any() {
                    let Some(term) = i128::from(coeff).checked_mul(i128::from(held.lower())) else {
                        return false;
                    };
                    let Some(next_fixed) = target_fixed.checked_add(term) else {
                        return false;
                    };
                    target_fixed = next_fixed;
                } else {
                    let (t_min, _) = span::Span::reach(coeff, held, free);
                    match t_min {
                        Some(lo) => {
                            let Some(next_min) = act_min.checked_add(lo) else {
                                return false;
                            };
                            act_min = next_min;
                        }
                        None => open_min = open_min.saturating_add(1),
                    }
                }
                terms.push((slot, coeff));
            }
            let upper = target.upper().and_then(|upper| upper.checked_add(side));
            let (Some(summed), Some(upper)) = (summed, upper) else {
                return false;
            };
            if i64::try_from(upper).is_err() {
                return false;
            }
            let Some(folded_upper) = upper.checked_sub(target_fixed) else {
                return false;
            };
            if i64::try_from(folded_upper)
                .ok()
                .is_none_or(|v| v.unsigned_abs() > engine_column::Bounds::LIMIT.unsigned_abs())
            {
                return false;
            }
            if open_min == 0
                && act_min <= folded_upper
                && act_min.unsigned_abs() > i128::from(engine_column::Bounds::LIMIT).unsigned_abs()
            {
                return false;
            }
            if let Some(listed) = self.working.matrix.rows.get_mut(into.slot()) {
                listed.rewrite(terms, upper);
            }
            if let Some(listed) = self.working.matrix.rows.get_mut(row.slot()) {
                listed.remove();
            }
            if let Some(rows) = self.working.matrix.by_column.get_mut(gate.slot()) {
                for (slot, a) in rows.iter_mut() {
                    if *slot == into.get() {
                        *a = summed;
                    }
                }
            }
            self.working
                .journal
                .records
                .push(record::Record::Joined { row, into });

            true
        }

        fn fix_column(&mut self, column: column::Id, value: i64, fixing: record::Fixing) -> bool {
            let fixed = engine_column::Bounds::new(value, value).ok();
            let free = open::Open::at(&self.working.columns.opens, column.slot());
            let (Some(fixed), Some(&old_bounds)) =
                (fixed, self.working.columns.boxes.get(column.slot()))
            else {
                return false;
            };
            if free.lower && free.upper {
                return false;
            }
            if fixing != record::Fixing::Dual && free.any() {
                return false;
            }
            let in_range = (free.lower || old_bounds.lower() <= value)
                && (free.upper || value <= old_bounds.upper());
            if !(in_range && (free.any() || old_bounds.lower() < old_bounds.upper())) {
                return false;
            }
            if let Some(listed) = self.working.columns.boxes.get_mut(column.slot()) {
                *listed = fixed;
            }
            if let Some(flags) = self.working.columns.opens.get_mut(column.slot()) {
                *flags = open::Open::NONE;
            }
            self.working.refresh_objective_column(
                column.get(),
                (old_bounds, free),
                (fixed, open::Open::NONE),
            );
            self.working.journal.records.push(record::Record::Fixed {
                column,
                value,
                fixing,
            });

            true
        }

        // The gate's coefficient in the row and the row's upper side less what its other columns,
        // all at one value, add.
        fn read(&self, row: row::Id, gate: column::Id) -> Option<(i64, i128)> {
            let listed = self.working.matrix.rows.get(row.slot()).filter(|listed| {
                listed.liveness() == liveness::Liveness::Live
                    && listed.guard() == guard::Guard::Open
                    && listed.lower().is_none()
            })?;
            let mut coefficient = None;
            let mut constant = 0_i128;
            for (slot, a) in listed.terms() {
                if *slot == gate.get() && coefficient.is_none() {
                    coefficient = Some(*a);
                    continue;
                }
                let held = self
                    .working
                    .columns
                    .boxes
                    .get(usize::try_from(*slot).ok()?)?;
                if held.lower() != held.upper() {
                    return None;
                }
                constant = constant.checked_add(i128::from(*a) * i128::from(held.lower()))?;
            }

            Some((coefficient?, listed.upper()?.checked_sub(constant)?))
        }
    }

    pub(crate) mod cost {
        // Whether some objective term or tie entry names a column.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub(crate) enum Cost {
            Free,
            Named,
        }
    }

    pub(crate) mod tighten {
        use milp_simplex::column as engine_column;

        use crate::model::column;
        use crate::presolve::working;
        use crate::presolve::working::probe;
        use crate::presolve::working::row::open;
        use crate::presolve::{outcome, record};

        // A primal pass's narrowing of one column's box, applied to the working problem.
        pub(crate) struct Tighten<'w> {
            working: &'w mut working::Working,
        }

        impl<'w> Tighten<'w> {
            pub(crate) fn new(working: &'w mut working::Working) -> Tighten<'w> {
                Tighten { working }
            }

            // A bound narrowed to the value when it narrows; a value past the other bound proves the
            // row unreachable. A free side takes any value within the magnitude limit, which is then its
            // bound; a value past the limit is not taken.
            pub(crate) fn run(
                self,
                column: column::Id,
                side: record::Side,
                value: i64,
                row: crate::model::row::Id,
            ) -> Result<bool, outcome::Contradiction> {
                let free = open::Open::at(&self.working.columns.opens, column.slot());
                let Some(&old_bounds) = self.working.columns.boxes.get(column.slot()) else {
                    return Ok(false);
                };
                if free.any() && value.unsigned_abs() > engine_column::Bounds::LIMIT.unsigned_abs()
                {
                    return Ok(false);
                }
                let (lower, upper) = match side {
                    record::Side::Lower if free.lower || value > old_bounds.lower() => {
                        (value, old_bounds.upper())
                    }
                    record::Side::Upper if free.upper || value < old_bounds.upper() => {
                        (old_bounds.lower(), value)
                    }
                    record::Side::Lower | record::Side::Upper => return Ok(false),
                };
                let Ok(narrowed) = engine_column::Bounds::new(lower, upper) else {
                    return Err(outcome::Contradiction::Column { column, row });
                };

                if let Some(listed) = self.working.columns.boxes.get_mut(column.slot()) {
                    *listed = narrowed;
                }
                let new_free =
                    if let Some(flags) = self.working.columns.opens.get_mut(column.slot()) {
                        let taken = match side {
                            record::Side::Lower => std::mem::take(&mut flags.lower),
                            record::Side::Upper => std::mem::take(&mut flags.upper),
                        };
                        self.working.journal.adopted = self
                            .working
                            .journal
                            .adopted
                            .saturating_add(u64::from(taken));
                        *flags
                    } else {
                        free
                    };
                self.working.refresh_objective_column(
                    column.get(),
                    (old_bounds, free),
                    (narrowed, new_free),
                );
                self.working
                    .journal
                    .records
                    .push(record::Record::Tightened {
                        column,
                        side,
                        value,
                        row,
                    });
                Ok(true)
            }

            // Narrow one column's bound from clique-partitioned row activity; a value past the
            // opposite bound proves the row unreachable under clique bounds.
            pub(crate) fn clique_tighten(
                self,
                column: column::Id,
                side: record::Side,
                value: i64,
                row: crate::model::row::Id,
                witness: Option<crate::model::row::Id>,
            ) -> Result<bool, outcome::Contradiction> {
                let free = open::Open::at(&self.working.columns.opens, column.slot());
                let Some(&old_bounds) = self.working.columns.boxes.get(column.slot()) else {
                    return Ok(false);
                };
                if free.any() && value.unsigned_abs() > engine_column::Bounds::LIMIT.unsigned_abs()
                {
                    return Ok(false);
                }
                let (lower, upper) = match side {
                    record::Side::Lower if free.lower || value > old_bounds.lower() => {
                        (value, old_bounds.upper())
                    }
                    record::Side::Upper if free.upper || value < old_bounds.upper() => {
                        (old_bounds.lower(), value)
                    }
                    record::Side::Lower | record::Side::Upper => return Ok(false),
                };
                let Ok(narrowed) = engine_column::Bounds::new(lower, upper) else {
                    return Err(outcome::Contradiction::CliqueColumn {
                        column,
                        row,
                        witness,
                    });
                };

                if let Some(listed) = self.working.columns.boxes.get_mut(column.slot()) {
                    *listed = narrowed;
                }
                let new_free =
                    if let Some(flags) = self.working.columns.opens.get_mut(column.slot()) {
                        let taken = match side {
                            record::Side::Lower => std::mem::take(&mut flags.lower),
                            record::Side::Upper => std::mem::take(&mut flags.upper),
                        };
                        self.working.journal.adopted = self
                            .working
                            .journal
                            .adopted
                            .saturating_add(u64::from(taken));
                        *flags
                    } else {
                        free
                    };
                self.working.refresh_objective_column(
                    column.get(),
                    (old_bounds, free),
                    (narrowed, new_free),
                );
                self.working
                    .journal
                    .records
                    .push(record::Record::CliqueTightened {
                        column,
                        side,
                        value,
                        row,
                        witness,
                    });
                Ok(true)
            }

            // Narrow one column's bound from a verified multi-branch probe (or boundary shave when
            // `column == probe`), adopting a free side when the bound is within `Bounds::LIMIT`.
            pub(crate) fn probe_tighten(
                self,
                column: column::Id,
                side: record::Side,
                value: i64,
                probe: column::Id,
            ) -> bool {
                if self.working.is_substituted(column.slot()) {
                    return false;
                }
                let free = open::Open::at(&self.working.columns.opens, column.slot());
                if column == probe {
                    if free.any()
                        || self.working.columns.integrality.get(column.slot())
                            != Some(&column::Integrality::Integer)
                    {
                        return false;
                    }
                    let Some(listed) = self.working.columns.boxes.get(column.slot()) else {
                        return false;
                    };
                    if listed.lower() >= listed.upper() {
                        return false;
                    }
                    let valid_shave = match side {
                        record::Side::Lower => listed.lower().checked_add(1) == Some(value),
                        record::Side::Upper => listed.upper().checked_sub(1) == Some(value),
                    };
                    if !valid_shave {
                        return false;
                    }
                }
                if free.any() && value.unsigned_abs() > engine_column::Bounds::LIMIT.unsigned_abs()
                {
                    return false;
                }
                let Some(&old_bounds) = self.working.columns.boxes.get(column.slot()) else {
                    return false;
                };
                let (lower, upper) = match side {
                    record::Side::Lower if free.lower || value > old_bounds.lower() => {
                        (value, old_bounds.upper())
                    }
                    record::Side::Upper if free.upper || value < old_bounds.upper() => {
                        (old_bounds.lower(), value)
                    }
                    record::Side::Lower | record::Side::Upper => return false,
                };
                let Ok(narrowed) = engine_column::Bounds::new(lower, upper) else {
                    return false;
                };
                if let Some(listed) = self.working.columns.boxes.get_mut(column.slot()) {
                    *listed = narrowed;
                }
                let new_free =
                    if let Some(flags) = self.working.columns.opens.get_mut(column.slot()) {
                        let taken = match side {
                            record::Side::Lower => std::mem::take(&mut flags.lower),
                            record::Side::Upper => std::mem::take(&mut flags.upper),
                        };
                        self.working.journal.adopted = self
                            .working
                            .journal
                            .adopted
                            .saturating_add(u64::from(taken));
                        *flags
                    } else {
                        free
                    };
                self.working.refresh_objective_column(
                    column.get(),
                    (old_bounds, free),
                    (narrowed, new_free),
                );
                self.working
                    .journal
                    .records
                    .push(record::Record::ProbedTightened {
                        column,
                        side,
                        value,
                        probe,
                    });

                true
            }

            // Fix a bounded integer column (`0 < upper - lower <= MAX_INT_PROBE_SPAN`) to `value`
            // after proving all other values in `[lower, upper]` infeasible.
            pub(crate) fn probe_fix(self, column: column::Id, value: i64) -> bool {
                let free = open::Open::at(&self.working.columns.opens, column.slot());
                if self.working.is_substituted(column.slot())
                    || self.working.columns.integrality.get(column.slot())
                        != Some(&column::Integrality::Integer)
                    || free.any()
                {
                    return false;
                }
                let Ok(fixed) = engine_column::Bounds::new(value, value) else {
                    return false;
                };
                let Some(&old_bounds) = self.working.columns.boxes.get(column.slot()) else {
                    return false;
                };
                let Some(span) =
                    i128::from(old_bounds.upper()).checked_sub(i128::from(old_bounds.lower()))
                else {
                    return false;
                };
                if span <= 0
                    || span > probe::MAX_INT_PROBE_SPAN
                    || value < old_bounds.lower()
                    || value > old_bounds.upper()
                {
                    return false;
                }
                if let Some(listed) = self.working.columns.boxes.get_mut(column.slot()) {
                    *listed = fixed;
                }
                self.working.refresh_objective_column(
                    column.get(),
                    (old_bounds, free),
                    (fixed, free),
                );
                self.working.journal.records.push(record::Record::Fixed {
                    column,
                    value,
                    fixing: record::Fixing::Probed,
                });

                true
            }
        }
    }

    #[cfg(test)]
    pub(crate) mod trace {
        use std::cell::RefCell;

        use milp_simplex::column;

        use crate::presolve::record;

        thread_local! {
            static STEPS: RefCell<Option<Vec<(Vec<column::Bounds>, Vec<record::Record>)>>> =
                const { RefCell::new(None) };
        }

        // While a test on this thread traces, every applied transaction leaves the boxes before it and
        // the records it applied.
        pub(crate) struct Trace;

        impl Trace {
            pub(crate) fn start() {
                STEPS.with(|steps| *steps.borrow_mut() = Some(Vec::new()));
            }

            pub(crate) fn take() -> Vec<(Vec<column::Bounds>, Vec<record::Record>)> {
                STEPS.with(|steps| steps.borrow_mut().take().unwrap_or_default())
            }

            pub(crate) fn push(before: Vec<column::Bounds>, records: &[record::Record]) {
                STEPS.with(|steps| {
                    if let Some(steps) = steps.borrow_mut().as_mut()
                        && !records.is_empty()
                    {
                        steps.push((before, records.to_vec()));
                    }
                });
            }
        }
    }
}
pub(crate) mod rewrite {
    //! Apply exact row-strengthening changes in one place that re-checks each against the working problem and maintains sorted column incidence lists, because row rewrites must stay metered and preserve the row-order invariant on every column.

    use std::collections::BTreeMap;

    use crate::model::{column, row};
    use crate::presolve::postsolve::map::substitution;
    use crate::presolve::protected::guard;
    use crate::presolve::working::reshape::{cost, objective};
    use crate::presolve::working::row::{liveness, span};
    use crate::presolve::working::{canonical, probe, strengthen, substitute};
    use crate::presolve::{clique, outcome, record, transaction, working};

    // Exact row-strengthening and equality-reduction updates (`ScaleRow`, `TightenCoefficient`,
    // `MergeRow`, `ImpliedInteger`, `Substitute`) applied to live `Guard::Open` working rows while
    // keeping `by_column` sorted by row id and metering every read and write.
    pub(crate) struct Rewrite<'w> {
        working: &'w mut working::Working,
    }

    impl<'w> Rewrite<'w> {
        pub(crate) fn new(working: &'w mut working::Working) -> Rewrite<'w> {
            Rewrite { working }
        }

        pub(crate) fn scale(
            &mut self,
            row: row::Id,
            divisor: u64,
        ) -> Result<(), outcome::Contradiction> {
            let Some(listed) = self.working.matrix.rows.get(row.slot()).filter(|listed| {
                listed.liveness() == liveness::Liveness::Live
                    && listed.guard() == guard::Guard::Open
            }) else {
                return Ok(());
            };
            let read = listed.entries();
            let outcome = strengthen::RowMath::apply_scale(
                listed.terms(),
                listed.lower(),
                listed.upper(),
                &self.working.columns.boxes,
                &self.working.columns.opens,
                &self.working.columns.integrality,
                divisor,
            );
            self.working.charge(read);
            match outcome {
                strengthen::ScaleResult::Scaled {
                    terms,
                    lower,
                    upper,
                } => {
                    self.rewrite_row(row, terms, lower, upper);
                    self.working.journal.rewritten.push(row.get());
                    self.working
                        .journal
                        .records
                        .push(record::Record::RowScaled { row, divisor });
                    Ok(())
                }
                strengthen::ScaleResult::Infeasible => {
                    Err(outcome::Contradiction::RowDivisor { row, divisor })
                }
                strengthen::ScaleResult::Invalid => Ok(()),
            }
        }

        // Drop a redundant side on a live `Guard::Open` strict `Between` row (`lower < upper`).
        pub(crate) fn drop_side(&mut self, row: row::Id, side: record::Side) {
            let Some(listed) = self.working.matrix.rows.get(row.slot()).filter(|listed| {
                listed.liveness() == liveness::Liveness::Live
                    && listed.guard() == guard::Guard::Open
            }) else {
                return;
            };
            let (Some(lo), Some(hi)) = (listed.lower(), listed.upper()) else {
                return;
            };
            if lo >= hi {
                return;
            }
            let read = listed.entries();
            let valid = span::Span::over(
                listed.terms(),
                &self.working.columns.boxes,
                &self.working.columns.opens,
            )
            .is_some_and(|row_span| match side {
                record::Side::Lower => row_span.open().0 == 0 && row_span.least() >= lo,
                record::Side::Upper => row_span.open().1 == 0 && row_span.most() <= hi,
            });
            self.working.charge(read);
            if !valid {
                return;
            }
            if let Some(listed) = self.working.matrix.rows.get_mut(row.slot()) {
                let (next_lo, next_hi) = match side {
                    record::Side::Lower => (None, Some(hi)),
                    record::Side::Upper => (Some(lo), None),
                };
                listed.rewrite_sides(listed.terms().to_vec(), next_lo, next_hi);
            }
            self.working.journal.rewritten.push(row.get());
            self.working
                .journal
                .records
                .push(record::Record::SideDropped { row, side });
        }

        // Remove a live `Guard::Open` binary at-most-one row subsumed by a live non-`Aside`
        // clique witness row `by`.
        pub(crate) fn clique_subsumed_remove(&mut self, row: row::Id, by: row::Id) {
            if row == by {
                return;
            }
            let (Some(target), Some(witness)) = (
                self.working.matrix.rows.get(row.slot()).filter(|listed| {
                    listed.liveness() == liveness::Liveness::Live
                        && listed.guard() == guard::Guard::Open
                }),
                self.working.matrix.rows.get(by.slot()).filter(|listed| {
                    listed.liveness() == liveness::Liveness::Live
                        && listed.guard() != guard::Guard::Aside
                }),
            ) else {
                return;
            };
            let read = target.entries().saturating_add(witness.entries());
            let subsumed = clique::CliqueTable::row_subsumed_by(
                clique::RowSlice {
                    terms: target.terms(),
                    lower: target.lower(),
                    upper: target.upper(),
                },
                clique::RowSlice {
                    terms: witness.terms(),
                    lower: witness.lower(),
                    upper: witness.upper(),
                },
                self.working.column_view(),
            );
            self.working.charge(read);
            if !subsumed {
                return;
            }
            if let Some(target) = self.working.matrix.rows.get_mut(row.slot()) {
                target.remove();
            }
            self.working
                .journal
                .records
                .push(record::Record::CliqueSubsumedRemoved { row, by });
        }

        // Remove a live `Guard::Open` row proven redundant by clique-partitioned bounds over other
        // live rows.
        pub(crate) fn clique_row_remove_with(
            &mut self,
            row: row::Id,
            table: &clique::CliqueTable,
            excluded: &[u32],
        ) -> bool {
            let Some(listed) = self.working.matrix.rows.get(row.slot()).filter(|listed| {
                listed.liveness() == liveness::Liveness::Live
                    && listed.guard() == guard::Guard::Open
            }) else {
                return false;
            };
            let read = listed.entries();
            let col_view = self.working.column_view();
            let bounds =
                table.row_clique_bounds_filtered(listed.terms(), col_view, None, |witness_row| {
                    witness_row != row.get() && !excluded.contains(&witness_row)
                });
            let valid = match bounds {
                clique::CliqueBounds::Infeasible => true,
                clique::CliqueBounds::Bounded { least, most, .. } => {
                    listed
                        .lower()
                        .is_none_or(|lo| least.is_some_and(|l| l >= lo))
                        && listed
                            .upper()
                            .is_none_or(|hi| most.is_some_and(|u| u <= hi))
                }
                clique::CliqueBounds::Unknown => false,
            };
            self.working.charge(read);
            if !valid {
                return false;
            }
            if let Some(listed) = self.working.matrix.rows.get_mut(row.slot()) {
                listed.remove();
            }
            self.working
                .journal
                .records
                .push(record::Record::CliqueRowRemoved { row });

            true
        }

        // Drop a redundant side on a live `Guard::Open` strict `Between` row (`lower < upper`)
        // using clique-partitioned bounds over other live rows.
        pub(crate) fn clique_drop_side_with(
            &mut self,
            row: row::Id,
            side: record::Side,
            table: &clique::CliqueTable,
            excluded: &[u32],
        ) -> bool {
            let Some(listed) = self.working.matrix.rows.get(row.slot()).filter(|listed| {
                listed.liveness() == liveness::Liveness::Live
                    && listed.guard() == guard::Guard::Open
            }) else {
                return false;
            };
            let (Some(lo), Some(hi)) = (listed.lower(), listed.upper()) else {
                return false;
            };
            if lo >= hi {
                return false;
            }
            let read = listed.entries();
            let col_view = self.working.column_view();
            let bounds =
                table.row_clique_bounds_filtered(listed.terms(), col_view, None, |witness_row| {
                    witness_row != row.get() && !excluded.contains(&witness_row)
                });
            let valid = match bounds {
                clique::CliqueBounds::Infeasible => true,
                clique::CliqueBounds::Bounded { least, most, .. } => match side {
                    record::Side::Lower => least.is_some_and(|l| l >= lo),
                    record::Side::Upper => most.is_some_and(|u| u <= hi),
                },
                clique::CliqueBounds::Unknown => false,
            };
            self.working.charge(read);
            if !valid {
                return false;
            }
            if let Some(listed) = self.working.matrix.rows.get_mut(row.slot()) {
                let (next_lo, next_hi) = match side {
                    record::Side::Lower => (None, Some(hi)),
                    record::Side::Upper => (Some(lo), None),
                };
                listed.rewrite_sides(listed.terms().to_vec(), next_lo, next_hi);
            }
            self.working.journal.rewritten.push(row.get());
            self.working
                .journal
                .records
                .push(record::Record::CliqueSideDropped { row, side });

            true
        }

        // Tighten a single binary coefficient using a clique witness row (or full clique
        // partition when `witness` is `None`).
        pub(crate) fn clique_tighten_coefficient(
            &mut self,
            row: row::Id,
            column: column::Id,
            delta: i64,
            witness: Option<row::Id>,
        ) {
            if delta <= 0 {
                return;
            }
            let Some(listed) = self.working.matrix.rows.get(row.slot()).filter(|listed| {
                listed.liveness() == liveness::Liveness::Live
                    && listed.guard() == guard::Guard::Open
            }) else {
                return;
            };
            let (lower, upper) = (listed.lower(), listed.upper());
            if !matches!((lower, upper), (None, Some(_)) | (Some(_), None)) {
                return;
            }
            let read = listed.entries();
            let terms = listed.terms().to_vec();
            let col_view = self.working.column_view();
            let Some(slack_val) = strengthen::RowMath::unit_span_slack_value(
                &terms,
                lower,
                upper,
                col_view,
                column.get(),
            ) else {
                self.working.charge(read);
                return;
            };
            let (m_bound, extra_read) = match witness {
                Some(w_id) => {
                    if w_id == row {
                        self.working.charge(read);
                        return;
                    }
                    let Some(w_row) = self.working.matrix.rows.get(w_id.slot()).filter(|r| {
                        r.liveness() == liveness::Liveness::Live && r.guard() != guard::Guard::Aside
                    }) else {
                        self.working.charge(read);
                        return;
                    };
                    let w_entries = w_row.entries();
                    let bounds = clique::CliqueTable::single_clique_bounds(
                        &terms,
                        col_view,
                        (column.get(), slack_val),
                        clique::RowSlice {
                            terms: w_row.terms(),
                            lower: w_row.lower(),
                            upper: w_row.upper(),
                        },
                    );
                    let bound = match (lower, upper, bounds) {
                        (None, Some(_), Some((_, Some(hi)))) => Some(hi),
                        (Some(_), None, Some((Some(lo), _))) => Some(lo),
                        _ => None,
                    };
                    (bound, w_entries)
                }
                None => {
                    let (table, extract_read) = clique::CliqueTable::extract(
                        self.working.columns.boxes.len(),
                        (0_u32..)
                            .zip(&self.working.matrix.rows)
                            .filter_map(|(s, r)| {
                                (r.liveness() == liveness::Liveness::Live
                                    && r.guard() != guard::Guard::Aside)
                                    .then_some((
                                        s,
                                        clique::RowSlice {
                                            terms: r.terms(),
                                            lower: r.lower(),
                                            upper: r.upper(),
                                        },
                                    ))
                            }),
                        col_view,
                    );
                    let bound = match table.row_clique_bounds(
                        &terms,
                        col_view,
                        Some((column.get(), slack_val)),
                    ) {
                        clique::CliqueBounds::Bounded { least, most, .. } => match (lower, upper) {
                            (None, Some(_)) => most,
                            (Some(_), None) => least,
                            _ => None,
                        },
                        clique::CliqueBounds::Infeasible | clique::CliqueBounds::Unknown => None,
                    };
                    (bound, extract_read)
                }
            };
            self.working.charge(read.saturating_add(extra_read));
            let Some(m_bound) = m_bound else {
                return;
            };
            let Some(tightened) = strengthen::RowMath::apply_coefficient_tighten_with_bound(
                &terms,
                lower,
                upper,
                self.working.column_view(),
                column.get(),
                delta,
                m_bound,
            ) else {
                return;
            };
            self.commit_coefficient_update(row, column, tightened);
            self.working
                .journal
                .records
                .push(record::Record::CliqueCoefficientTightened {
                    row,
                    column,
                    delta,
                    witness,
                });
        }

        // Tighten a single binary coefficient using implied bounds from probing `probe_col`.
        pub(crate) fn probed_tighten_coefficient(
            &mut self,
            row: row::Id,
            column: column::Id,
            delta: i64,
            probe_col: column::Id,
        ) {
            if delta <= 0 {
                return;
            }
            let Some(listed) = self.working.matrix.rows.get(row.slot()).filter(|listed| {
                listed.liveness() == liveness::Liveness::Live
                    && listed.guard() == guard::Guard::Open
            }) else {
                return;
            };
            let (lower, upper) = (listed.lower(), listed.upper());
            let sense = match (lower, upper) {
                (None, Some(_)) => record::Side::Upper,
                (Some(_), None) => record::Side::Lower,
                _ => return,
            };
            let read = listed.entries();
            let terms = listed.terms().to_vec();
            let col_view = self.working.column_view();
            let Some(slack_val) = strengthen::RowMath::unit_span_slack_value(
                &terms,
                lower,
                upper,
                col_view,
                column.get(),
            ) else {
                self.working.charge(read);
                return;
            };
            let (probed_bound, probe_read) = probe::ProbeMath::probed_row_bound(
                &probe::WorkingMatrix::new(self.working),
                col_view,
                &terms,
                (column.get(), slack_val),
                (probe_col.get(), sense),
                probe::Limits::Enforced,
                None,
            );
            self.working.charge(read.saturating_add(probe_read));
            let probe::ProbedRowBound::Bounded(m_bound) = probed_bound else {
                return;
            };
            let Some(tightened) = strengthen::RowMath::apply_coefficient_tighten_with_bound(
                &terms,
                lower,
                upper,
                self.working.column_view(),
                column.get(),
                delta,
                m_bound,
            ) else {
                return;
            };
            self.commit_coefficient_update(row, column, tightened);
            self.working
                .journal
                .records
                .push(record::Record::ProbedCoefficientTightened {
                    row,
                    column,
                    delta,
                    probe: probe_col,
                });
        }

        fn commit_coefficient_update(
            &mut self,
            row: row::Id,
            column: column::Id,
            tightened: strengthen::Tightened,
        ) {
            if let Some(listed) = self.working.matrix.rows.get_mut(row.slot()) {
                listed.update_term(
                    tightened.pos,
                    tightened.coeff,
                    tightened.lower,
                    tightened.upper,
                );
            }
            if let Some(entries) = self.working.matrix.by_column.get_mut(column.slot())
                && let Ok(idx) = entries.binary_search_by_key(&row.get(), |(r, _)| *r)
                && let Some(entry) = entries.get_mut(idx)
            {
                entry.1 = tightened.coeff;
            }
            self.working.journal.rewritten.push(row.get());
        }

        pub(crate) fn tighten_coefficient(&mut self, row: row::Id, column: column::Id, delta: i64) {
            self.tighten_coefficients(row, &[(column, delta)]);
        }

        // Apply a batch of binary coefficient tightenings on one live open one-sided row in O(N + k),
        // charging a single read pass over the row and updating `by_column` in place.
        pub(crate) fn tighten_coefficients(&mut self, row: row::Id, changes: &[(column::Id, i64)]) {
            if changes.is_empty() {
                return;
            }
            let (lower, upper, read) = {
                let Some(listed) = self.working.matrix.rows.get(row.slot()).filter(|listed| {
                    listed.liveness() == liveness::Liveness::Live
                        && listed.guard() == guard::Guard::Open
                }) else {
                    return;
                };
                let (lower, upper) = (listed.lower(), listed.upper());
                if !matches!((lower, upper), (None, Some(_)) | (Some(_), None)) {
                    return;
                }
                (lower, upper, listed.entries())
            };
            self.working.charge(read);
            let Some(terms) = self
                .working
                .matrix
                .rows
                .get(row.slot())
                .map(|listed| listed.terms())
            else {
                return;
            };
            let columns = &self.working.columns;
            let Some(row_span) = span::Span::over(terms, &columns.boxes, &columns.opens) else {
                return;
            };
            let relevant_open = match (lower, upper) {
                (None, Some(_)) => row_span.open().1,
                (Some(_), None) => row_span.open().0,
                _ => return,
            };
            if relevant_open != 0 {
                return;
            }
            let Some(fixed_sum) =
                strengthen::RowMath::fixed_sum(terms, &columns.boxes, &columns.opens)
            else {
                return;
            };
            let strictly_sorted = terms
                .windows(2)
                .all(|pair| matches!(pair, [left, right] if left.0 < right.0));
            let positions = (!strictly_sorted).then(|| {
                let mut map = BTreeMap::new();
                for (pos, &(slot, _)) in terms.iter().enumerate() {
                    map.entry(slot)
                        .and_modify(|existing: &mut Option<usize>| *existing = None)
                        .or_insert(Some(pos));
                }
                map
            });

            let mut most = row_span.most();
            let mut least = row_span.least();
            let mut cur_lower = lower;
            let mut cur_upper = upper;
            let mut cursor = 0_usize;
            let mut any_applied = false;

            for &(column, delta) in changes {
                if delta <= 0 {
                    continue;
                }
                if !strengthen::RowMath::is_unit_span_integer(
                    column.slot(),
                    &columns.boxes,
                    &columns.opens,
                    &columns.integrality,
                ) {
                    continue;
                }
                let Some(col_lower) = columns.boxes.get(column.slot()).map(|b| b.lower()) else {
                    continue;
                };
                let Some(terms) = self
                    .working
                    .matrix
                    .rows
                    .get(row.slot())
                    .map(|listed| listed.terms())
                else {
                    break;
                };
                let pos = if strictly_sorted {
                    let col = column.get();
                    match terms.get(cursor) {
                        Some(&(slot, _)) if slot <= col => {
                            while terms.get(cursor).is_some_and(|&(slot, _)| slot < col) {
                                cursor += 1;
                            }
                            terms
                                .get(cursor)
                                .and_then(|&(slot, _)| (slot == col).then_some(cursor))
                        }
                        _ => terms.binary_search_by_key(&col, |(slot, _)| *slot).ok(),
                    }
                } else {
                    positions
                        .as_ref()
                        .and_then(|map| map.get(&column.get()).copied().flatten())
                };
                let Some(pos) = pos else {
                    continue;
                };
                let Some(&(_, a)) = terms.get(pos) else {
                    continue;
                };
                let m_bound = match (cur_lower, cur_upper) {
                    (None, Some(_)) => {
                        let Some(m) = strengthen::RowMath::global_slack_bound_at_most(most, a)
                        else {
                            continue;
                        };
                        m
                    }
                    (Some(_), None) => {
                        let Some(m) = strengthen::RowMath::global_slack_bound_at_least(least, a)
                        else {
                            continue;
                        };
                        m
                    }
                    _ => break,
                };
                let Some(step) = strengthen::RowMath::step_unit_span_tighten(
                    (cur_lower, cur_upper),
                    (most, least),
                    fixed_sum,
                    col_lower,
                    a,
                    delta,
                    m_bound,
                ) else {
                    continue;
                };
                most = step.next_most;
                least = step.next_least;
                cur_lower = step.next_lower;
                cur_upper = step.next_upper;

                if let Some(listed) = self.working.matrix.rows.get_mut(row.slot()) {
                    listed.update_term(pos, step.new_a, cur_lower, cur_upper);
                }
                if let Some(entries) = self.working.matrix.by_column.get_mut(column.slot())
                    && let Ok(idx) = entries.binary_search_by_key(&row.get(), |(r, _)| *r)
                    && let Some(entry) = entries.get_mut(idx)
                {
                    entry.1 = step.new_a;
                }
                self.working
                    .journal
                    .records
                    .push(record::Record::CoefficientTightened { row, column, delta });
                any_applied = true;
            }

            if any_applied {
                self.working.journal.rewritten.push(row.get());
            }
        }

        pub(crate) fn merge_row(
            &mut self,
            row: row::Id,
            into: row::Id,
        ) -> Result<(), outcome::Contradiction> {
            if row == into {
                return Ok(());
            }
            let open_live = |id: row::Id| {
                self.working.matrix.rows.get(id.slot()).filter(|listed| {
                    listed.liveness() == liveness::Liveness::Live
                        && listed.guard() == guard::Guard::Open
                })
            };
            let (Some(target), Some(other)) = (open_live(into), open_live(row)) else {
                return Ok(());
            };
            let read = target.entries().saturating_add(other.entries());
            let outcome = canonical::Canonical::merge_rows(
                (target.terms(), target.lower(), target.upper()),
                (other.terms(), other.lower(), other.upper()),
                &self.working.columns.boxes,
                &self.working.columns.opens,
                &self.working.columns.integrality,
            );
            self.working.charge(read);
            match outcome {
                canonical::MergeResult::Merged {
                    terms,
                    lower,
                    upper,
                } => {
                    self.rewrite_row(into, terms, lower, upper);
                    if let Some(listed) = self.working.matrix.rows.get_mut(row.slot()) {
                        listed.remove();
                    }
                    self.working.journal.rewritten.push(into.get());
                    self.working
                        .journal
                        .records
                        .push(record::Record::RowMerged { row, into });
                    Ok(())
                }
                canonical::MergeResult::Infeasible => Err(outcome::Contradiction::ParallelRows {
                    first: into,
                    second: row,
                }),
                canonical::MergeResult::Invalid => Ok(()),
            }
        }

        // Upgrade a continuous column to `Integer` after re-checking that `row` proves its integrality.
        pub(crate) fn implied_integer(&mut self, column: column::Id, row: row::Id) -> bool {
            if self.working.columns.integrality.get(column.slot())
                != Some(&column::Integrality::Continuous)
                || self.working.is_substituted(column.slot())
            {
                return false;
            }
            let Some(listed) = self.working.matrix.rows.get(row.slot()).filter(|listed| {
                listed.liveness() == liveness::Liveness::Live
                    && listed.guard() == guard::Guard::Open
            }) else {
                return false;
            };
            let read = listed.entries();
            let valid = substitute::SubMath::verify_implied_integer(
                listed.terms(),
                listed.lower(),
                listed.upper(),
                &self.working.columns.boxes,
                &self.working.columns.opens,
                &self.working.columns.integrality,
                column.get(),
            );
            self.working.charge(read);
            if !valid {
                return false;
            }
            if let Some(kind) = self.working.columns.integrality.get_mut(column.slot()) {
                *kind = column::Integrality::Integer;
            }
            self.working
                .journal
                .records
                .push(record::Record::ImpliedInteger { column, row });

            true
        }

        // Atomically substitute an implied-free unit-pivot column from a live `Guard::Open` equality
        // row into all other live rows and working objectives after re-checking every safety, fill-in,
        // and exact overflow guard.
        pub(crate) fn substitute(&mut self, column: column::Id, row: row::Id) -> bool {
            if self.working.settled(column.slot())
                || self.working.is_substituted(column.slot())
                || self.working.guards.protected.column(column.slot()) != guard::Guard::Open
                || self.working.in_protected_objective(column.slot())
            {
                return false;
            }
            let Some(defining) = self.working.matrix.rows.get(row.slot()).filter(|listed| {
                listed.liveness() == liveness::Liveness::Live
                    && listed.guard() == guard::Guard::Open
            }) else {
                return false;
            };
            let defining_entries = defining.entries();
            let live_len = substitute::SubMath::fold_equality(
                defining.terms(),
                defining.lower(),
                defining.upper(),
                &self.working.columns.boxes,
                &self.working.columns.opens,
                &self.working.columns.integrality,
            )
            .map_or(0, |(_, live, _)| live.len());
            let zero_cost_singleton = live_len > substitute::MAX_DEG2_LIVE_LEN
                && self
                    .working
                    .matrix
                    .objectives
                    .iter()
                    .all(|obj| !obj.contains(column.get()))
                && self
                    .working
                    .matrix
                    .by_column
                    .get(column.slot())
                    .is_some_and(|incident| {
                        incident.iter().all(|&(other_slot, a)| {
                            other_slot == row.get()
                                || a == 0
                                || usize::try_from(other_slot)
                                    .ok()
                                    .and_then(|idx| self.working.matrix.rows.get(idx))
                                    .is_none_or(|listed| {
                                        listed.liveness() != liveness::Liveness::Live
                                    })
                        })
                    });
            let row_cap = match zero_cost_singleton {
                true => substitute::RowCap::Uncapped,
                false => substitute::RowCap::Capped,
            };
            let formula = substitute::SubMath::extract_divisible_formula_with_cap(
                defining.terms(),
                defining.lower(),
                defining.upper(),
                self.working.column_view(),
                column.get(),
                substitute::Limits::Enforced,
                row_cap,
            );
            self.working.charge(defining_entries);
            let Some(formula) = formula else {
                return false;
            };
            let max_fill = match live_len <= substitute::MAX_LIVE_LEN {
                true => substitute::MAX_FILL_IN,
                false => 0,
            };
            let deg_cap = match live_len <= substitute::MAX_LIVE_LEN {
                true => usize::MAX,
                false => 2,
            };

            self.commit_substitution(
                formula,
                Some(row),
                (max_fill, deg_cap),
                record::Record::Substituted { column, row },
            )
        }

        // Eliminate a zero-cost degree-1 column in a live `Guard::Open` equality row by shifting
        // its bounds into exact lower/upper bounds on that defining row.
        pub(crate) fn bound_substitute(&mut self, column: column::Id, row: row::Id) -> bool {
            if self.working.settled(column.slot())
                || self.working.is_substituted(column.slot())
                || self.working.guards.protected.column(column.slot()) != guard::Guard::Open
                || self.working.in_protected_objective(column.slot())
                || self
                    .working
                    .matrix
                    .objectives
                    .iter()
                    .any(|obj| obj.contains(column.get()))
            {
                return false;
            }
            let (defining_entries, inc_scan, singleton_only, formula) = {
                let Some(defining) = self.working.matrix.rows.get(row.slot()).filter(|listed| {
                    listed.liveness() == liveness::Liveness::Live
                        && listed.guard() == guard::Guard::Open
                }) else {
                    return false;
                };
                let Some(incident) = self.working.matrix.by_column.get(column.slot()) else {
                    return false;
                };
                let inc_scan = u64::try_from(incident.len()).unwrap_or(u64::MAX);
                let mut singleton_only = true;
                let mut saw_defining = false;
                for &(other_slot, a) in incident {
                    if other_slot == row.get() {
                        if a != 0 {
                            saw_defining = true;
                        }
                        continue;
                    }
                    if a == 0 {
                        continue;
                    }
                    let live = usize::try_from(other_slot)
                        .ok()
                        .and_then(|idx| self.working.matrix.rows.get(idx))
                        .is_some_and(|listed| listed.liveness() == liveness::Liveness::Live);
                    if live {
                        singleton_only = false;
                        break;
                    }
                }
                let formula = if singleton_only && saw_defining {
                    substitute::SubMath::extract_bound_substitution(
                        defining.terms(),
                        defining.lower(),
                        defining.upper(),
                        self.working.column_view(),
                        column.get(),
                        substitute::Limits::Enforced,
                    )
                } else {
                    None
                };
                (
                    defining.entries(),
                    inc_scan,
                    singleton_only && saw_defining,
                    formula,
                )
            };
            self.working
                .charge(defining_entries.saturating_add(inc_scan));
            if !singleton_only {
                return false;
            }
            let Some(formula) = formula else {
                return false;
            };
            let Ok(sub_idx) = u32::try_from(self.working.matrix.substitutions.len()) else {
                return false;
            };
            let sub_terms: Vec<(column::Id, i64)> = formula
                .sub_terms
                .iter()
                .map(|&(slot, coeff)| (column::Id::new(slot), coeff))
                .collect();
            self.rewrite_row(
                row,
                formula.new_row_terms,
                formula.new_lower,
                formula.new_upper,
            );
            self.working.journal.rewritten.push(row.get());
            self.working
                .matrix
                .substitutions
                .push(substitution::Substitution::new(
                    column,
                    formula.rhs,
                    sub_terms,
                ));
            if let Some(slot) = self.working.columns.substituted.get_mut(column.slot()) {
                *slot = Some(sub_idx);
            }
            self.working
                .journal
                .records
                .push(record::Record::BoundSubstituted { column, row });

            true
        }

        // Substitute an equivalent or complemented binary column (`column = target` or `1 - target`)
        // across all live `Guard::Open` rows and open objectives.
        pub(crate) fn probe_substitute(
            &mut self,
            column: column::Id,
            target: column::Id,
            relation: record::Relation,
        ) -> bool {
            if column == target
                || self.working.is_substituted(column.slot())
                || self.working.is_substituted(target.slot())
                || self.working.guards.protected.column(column.slot()) != guard::Guard::Open
                || self.working.in_protected_objective(column.slot())
            {
                return false;
            }
            let col_view = self.working.column_view();
            if !probe::ProbeMath::is_binary(col_view, column.slot())
                || !probe::ProbeMath::is_binary(col_view, target.slot())
            {
                return false;
            }
            let (rhs, coeff) = match relation {
                record::Relation::Direct => (0_i128, 1_i64),
                record::Relation::Complemented => (1_i128, -1_i64),
            };
            let formula = substitute::Formula {
                column,
                rhs,
                terms: vec![(target.get(), coeff)],
            };

            self.commit_substitution(
                formula,
                None,
                (0, usize::MAX),
                record::Record::ProbedSubstituted {
                    column,
                    target,
                    relation,
                },
            )
        }

        fn commit_substitution(
            &mut self,
            formula: substitute::Formula,
            defining_row: Option<row::Id>,
            (max_fill, max_live_degree): (i64, usize),
            journal_record: record::Record,
        ) -> bool {
            let column = formula.column;
            let Ok(sub_idx) = u32::try_from(self.working.matrix.substitutions.len()) else {
                return false;
            };
            let incident: Vec<u32> = self
                .working
                .matrix
                .by_column
                .get(column.slot())
                .map(|entries| entries.iter().map(|(r, _)| *r).collect())
                .unwrap_or_default();
            self.working
                .charge(u64::try_from(incident.len()).unwrap_or(u64::MAX));
            let mut live_degree = 0_usize;
            let mut net_fill = 0_i64;
            let mut row_updates: Vec<(row::Id, substitute::RewrittenRow)> = Vec::new();
            for other_slot in incident {
                let Ok(other_idx) = usize::try_from(other_slot) else {
                    return false;
                };
                let Some(other) = self.working.matrix.rows.get(other_idx) else {
                    continue;
                };
                if other.liveness() != liveness::Liveness::Live {
                    continue;
                }
                live_degree = live_degree.saturating_add(1);
                if live_degree > max_live_degree {
                    return false;
                }
                if defining_row.is_some_and(|def| def.get() == other_slot) {
                    continue;
                }
                if other.guard() != guard::Guard::Open {
                    return false;
                }
                let read = other.entries();
                let rewritten = substitute::SubMath::substitute_into_row(
                    other.terms(),
                    other.lower(),
                    other.upper(),
                    &self.working.columns.boxes,
                    &self.working.columns.opens,
                    &formula,
                    substitute::Limits::Enforced,
                );
                self.working.charge(read);
                let Some(rewritten) = rewritten else {
                    return false;
                };
                let Some(next_fill) = net_fill.checked_add(rewritten.net_fill) else {
                    return false;
                };
                net_fill = next_fill;
                row_updates.push((row::Id::new(other_slot), rewritten));
            }
            if net_fill > max_fill {
                return false;
            }

            let mut obj_updates: Vec<(usize, objective::ObjectivePatch)> = Vec::new();
            let mut obj_read = 0_u64;
            let formula_charge =
                1_u64.saturating_add(u64::try_from(formula.terms.len()).unwrap_or(u64::MAX));
            for (obj_idx, obj) in self.working.matrix.objectives.iter().enumerate() {
                let obj_len = u64::try_from(obj.len()).unwrap_or(u64::MAX);
                let log_cost = u64::from(obj_len.max(1).ilog2()).saturating_add(1);
                obj_read = obj_read.saturating_add(log_cost);
                if !obj.contains(column.get()) {
                    continue;
                }
                if obj.guard() == objective::ObjectiveGuard::Pinned {
                    self.working.charge(obj_read);
                    return false;
                }
                let level_offsets = self
                    .working
                    .guards
                    .objective_levels
                    .get(obj_idx)
                    .map_or(&[][..], Vec::as_slice);
                obj_read = obj_read.saturating_add(log_cost.saturating_mul(formula_charge));
                let Some(patch) = obj.prepare_patch(
                    &self.working.columns.boxes,
                    &self.working.columns.opens,
                    &formula,
                    level_offsets,
                ) else {
                    self.working.charge(obj_read);
                    return false;
                };
                obj_updates.push((obj_idx, patch));
            }
            self.working.charge(obj_read);

            // Atomic commit: all guards, fill-in limits, and exact overflow checks succeeded.
            for (other_id, rewritten) in row_updates {
                self.rewrite_row(other_id, rewritten.terms, rewritten.lower, rewritten.upper);
                self.working.journal.rewritten.push(other_id.get());
            }
            let mut obj_write = 0_u64;
            for (obj_idx, patch) in obj_updates {
                let touched = if let Some(obj) = self.working.matrix.objectives.get_mut(obj_idx) {
                    obj.apply_patch(patch)
                } else {
                    Vec::new()
                };
                obj_write =
                    obj_write.saturating_add(u64::try_from(touched.len()).unwrap_or(u64::MAX));
                for col_slot in touched {
                    if let Ok(idx) = usize::try_from(col_slot)
                        && let Some(entry) = self.working.columns.costs.get_mut(idx)
                    {
                        *entry = cost::Cost::Named;
                    }
                }
            }
            self.working.charge(obj_write);
            if let Some(row) = defining_row
                && let Some(defining) = self.working.matrix.rows.get_mut(row.slot())
            {
                defining.remove();
            }
            let sub_terms: Vec<(column::Id, i64)> = formula
                .terms
                .iter()
                .map(|&(slot, coeff)| (column::Id::new(slot), coeff))
                .collect();
            self.working
                .matrix
                .substitutions
                .push(substitution::Substitution::new(
                    column,
                    formula.rhs,
                    sub_terms,
                ));
            if let Some(slot) = self.working.columns.substituted.get_mut(column.slot()) {
                *slot = Some(sub_idx);
            }
            self.working.journal.records.push(journal_record);

            true
        }

        // Rewrite `row`'s terms and sides while preserving `by_column`'s sorted row-id invariant via
        // binary search: surviving terms update in place in `O(log deg)`, and only folded-out columns
        // remove their entry, with every touched entry charged to `working.journal.entries`.
        fn rewrite_row(
            &mut self,
            row: row::Id,
            terms: Vec<(u32, i64)>,
            lower: Option<i128>,
            upper: Option<i128>,
        ) {
            let old_cols: Vec<u32> = self
                .working
                .matrix
                .rows
                .get(row.slot())
                .map(|listed| listed.terms().iter().map(|(col, _)| *col).collect())
                .unwrap_or_default();
            let mut sorted_new: Vec<u32> = terms.iter().map(|(col, _)| *col).collect();
            sorted_new.sort_unstable();
            let mut work = u64::try_from(old_cols.len())
                .unwrap_or(u64::MAX)
                .saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
            for col_slot in old_cols {
                if sorted_new.binary_search(&col_slot).is_ok() {
                    continue;
                }
                if let Ok(idx) = usize::try_from(col_slot)
                    && let Some(entries) = self.working.matrix.by_column.get_mut(idx)
                    && let Ok(pos) = entries.binary_search_by_key(&row.get(), |(r, _)| *r)
                {
                    work = work.saturating_add(u64::try_from(entries.len()).unwrap_or(u64::MAX));
                    entries.remove(pos);
                }
            }
            for &(col_slot, a) in &terms {
                if let Ok(idx) = usize::try_from(col_slot)
                    && let Some(entries) = self.working.matrix.by_column.get_mut(idx)
                {
                    match entries.binary_search_by_key(&row.get(), |(r, _)| *r) {
                        Ok(pos) => {
                            if let Some(entry) = entries.get_mut(pos) {
                                entry.1 = a;
                            }
                        }
                        Err(pos) => {
                            work = work
                                .saturating_add(u64::try_from(entries.len()).unwrap_or(u64::MAX));
                            entries.insert(pos, (row.get(), a));
                        }
                    }
                }
            }
            self.working.charge(work);
            if let Some(listed) = self.working.matrix.rows.get_mut(row.slot()) {
                listed.rewrite_sides(terms, lower, upper);
            }
        }
    }

    impl working::Working {
        pub(super) fn holds(&self, listed: transaction::Condition) -> bool {
            match listed {
                transaction::Condition::Live(row) => self
                    .matrix
                    .rows
                    .get(row.slot())
                    .is_some_and(|listed| listed.liveness() == liveness::Liveness::Live),
                transaction::Condition::Empty(column) => {
                    let empty = self
                        .matrix
                        .by_column
                        .get(column.slot())
                        .is_some_and(|rows| {
                            rows.iter().all(|(row, _)| {
                                self.matrix
                                    .rows
                                    .get(usize::try_from(*row).unwrap_or(usize::MAX))
                                    .is_none_or(|listed| {
                                        listed.liveness() == liveness::Liveness::Removed
                                    })
                            })
                        });
                    let open = self
                        .columns
                        .boxes
                        .get(column.slot())
                        .is_some_and(|listed| listed.lower() < listed.upper())
                        && !self.is_substituted(column.slot());

                    empty && open
                }
            }
        }
    }
}
pub(crate) mod row {
    //! Working row storage, liveness, variable locks, open sides, and activity spans.
    //!
    //! # References
    //!
    //! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
    //! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use milp_simplex::column as engine_column;

    use crate::model::column as core_column;
    use crate::presolve::protected::guard;

    // Immutable borrow of per-column bounds, open-side flags, and integrality for row arithmetic.
    #[derive(Clone, Copy)]
    pub(crate) struct ColumnView<'a> {
        pub(crate) boxes: &'a [engine_column::Bounds],
        pub(crate) opens: &'a [open::Open],
        pub(crate) kinds: &'a [core_column::Integrality],
    }

    // A row as presolve works on it: its terms by column slot, its sides in i128 (none where the
    // range has none), whether presolve may remove or rewrite it, and whether it still stands.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Row {
        terms: Vec<(u32, i64)>,
        lower: Option<i128>,
        upper: Option<i128>,
        guard: guard::Guard,
        liveness: liveness::Liveness,
    }

    impl Row {
        pub(crate) fn new(
            terms: Vec<(u32, i64)>,
            lower: Option<i128>,
            upper: Option<i128>,
            guard: guard::Guard,
        ) -> Row {
            Row {
                terms,
                lower,
                upper,
                guard,
                liveness: liveness::Liveness::Live,
            }
        }

        pub(crate) fn terms(&self) -> &[(u32, i64)] {
            &self.terms
        }

        pub(crate) fn lower(&self) -> Option<i128> {
            self.lower
        }

        pub(crate) fn upper(&self) -> Option<i128> {
            self.upper
        }

        pub(crate) fn guard(&self) -> guard::Guard {
            self.guard
        }

        pub(crate) fn liveness(&self) -> liveness::Liveness {
            self.liveness
        }

        // The row with other terms and upper side, as a merge leaves the gate row of the column that
        // stands for the merged ones.
        pub(crate) fn rewrite(&mut self, terms: Vec<(u32, i64)>, upper: i128) {
            self.terms = terms;
            self.upper = Some(upper);
        }

        // The row with other terms and both sides in i128, as row-strengthening passes leave an open
        // row after GCD scaling or parallel row merging.
        pub(crate) fn rewrite_sides(
            &mut self,
            terms: Vec<(u32, i64)>,
            lower: Option<i128>,
            upper: Option<i128>,
        ) {
            self.terms = terms;
            self.lower = lower;
            self.upper = upper;
        }

        // Update one term's coefficient and both sides in place without reallocating the row's terms.
        pub(crate) fn update_term(
            &mut self,
            pos: usize,
            coeff: i64,
            lower: Option<i128>,
            upper: Option<i128>,
        ) {
            if let Some(entry) = self.terms.get_mut(pos) {
                entry.1 = coeff;
            }
            self.lower = lower;
            self.upper = upper;
        }

        pub(crate) fn remove(&mut self) {
            self.liveness = liveness::Liveness::Removed;
        }

        pub(crate) fn entries(&self) -> u64 {
            u64::try_from(self.terms.len()).unwrap_or(u64::MAX)
        }
    }

    pub(crate) mod liveness {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub(crate) enum Liveness {
            Live,
            Removed,
        }
    }

    pub(crate) mod locks {
        // How many sides of live rows stop a column from rising and from falling, plus one up-lock for a
        // protected column, which a hold may lower.
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        pub(crate) struct Locks {
            up: u32,
            down: u32,
        }

        impl Locks {
            pub(crate) fn new(up: u32, down: u32) -> Locks {
                Locks { up, down }
            }

            pub(crate) fn up(&self) -> u32 {
                self.up
            }

            pub(crate) fn down(&self) -> u32 {
                self.down
            }
        }
    }

    pub(crate) mod open {
        use crate::model::column;

        // Which sides of a column's box are free: held at the magnitude limit in the box, they bound
        // nothing. A side adopted from a row's activity is a bound from then on.
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub(crate) struct Open {
            pub(crate) lower: bool,
            pub(crate) upper: bool,
        }

        impl Open {
            pub(crate) const NONE: Open = Open {
                lower: false,
                upper: false,
            };

            pub(crate) fn of(listed: &column::Column) -> Open {
                Open {
                    lower: listed.lower() == column::Side::Free,
                    upper: listed.upper() == column::Side::Free,
                }
            }

            pub(crate) fn any(self) -> bool {
                self.lower || self.upper
            }

            // The flags of a column by slot, none where the list is empty, as it is for a boxed problem.
            pub(crate) fn at(opens: &[Open], slot: usize) -> Open {
                opens.get(slot).copied().unwrap_or(Open::NONE)
            }

            // Every column's flags, empty where no side is free.
            pub(crate) fn read(problem: &crate::model::problem::MipProblem) -> Vec<Open> {
                match problem.boxed() {
                    true => Vec::new(),
                    false => problem
                        .columns()
                        .iter()
                        .map(|(_, listed)| Open::of(listed))
                        .collect(),
                }
            }
        }
    }

    pub(crate) mod span {
        use milp_simplex::column;

        use super::open;

        // A row's least and most activity over the boxes, how many of its columns are not fixed, the
        // widest range one of those columns spans in it (abs(a) times its box's width) and the largest
        // abs(a) among them, in i128. None when
        // a sum passes i128 or a term names no column, so nothing is derived from that row. A term over a
        // free side reaches without bound on its side of the row: it is counted there and adds nothing to
        // that side's sum, so a side with a count reads no value. With no free side every count is zero.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) struct Span {
            least: i128,
            most: i128,
            live: u32,
            widest: i128,
            steepest: i128,
            open_least: u32,
            open_most: u32,
        }

        impl Span {
            pub(crate) fn new() -> Span {
                Span {
                    least: 0,
                    most: 0,
                    live: 0,
                    widest: 0,
                    steepest: 0,
                    open_least: 0,
                    open_most: 0,
                }
            }

            // The span over boxes some of whose sides are free (`open` empty where none is).
            pub(crate) fn over(
                terms: &[(u32, i64)],
                boxes: &[column::Bounds],
                opens: &[open::Open],
            ) -> Option<Span> {
                Span::over_with(terms, |column| {
                    let slot = usize::try_from(column).ok()?;
                    Some((*boxes.get(slot)?, open::Open::at(opens, slot)))
                })
            }

            // The span over boxes supplied by a lookup callback (used by zero-clone speculative
            // overlays during binary probing).
            pub(crate) fn over_with(
                terms: &[(u32, i64)],
                lookup: impl Fn(u32) -> Option<(column::Bounds, open::Open)>,
            ) -> Option<Span> {
                terms.iter().try_fold(Span::new(), |span, (column, a)| {
                    let (bounds, free) = lookup(*column)?;
                    span.with_open(*a, bounds, free)
                })
            }

            // The span with one more term, over a box whose free sides are marked.
            pub(crate) fn with_open(
                self,
                a: i64,
                listed: column::Bounds,
                free: open::Open,
            ) -> Option<Span> {
                let (least, most) = Span::reach(a, listed, free);
                let fixed = listed.lower() == listed.upper() && !free.any();

                Some(Span {
                    least: self.least.checked_add(least.unwrap_or(0))?,
                    most: self.most.checked_add(most.unwrap_or(0))?,
                    live: self.live.saturating_add(u32::from(!fixed)),
                    widest: match (least, most) {
                        (Some(least), Some(most)) => self.widest.max(most - least),
                        _ => self.widest,
                    },
                    steepest: match fixed {
                        true => self.steepest,
                        false => self.steepest.max(i128::from(a).abs()),
                    },
                    open_least: self.open_least.saturating_add(u32::from(least.is_none())),
                    open_most: self.open_most.saturating_add(u32::from(most.is_none())),
                })
            }

            // A term's least and most value over its column's box, none on a side a free side reaches
            // without bound.
            pub(crate) fn reach(
                a: i64,
                listed: column::Bounds,
                free: open::Open,
            ) -> (Option<i128>, Option<i128>) {
                let (least, most) = Span::term(a, listed);
                let (least_free, most_free) = match a.cmp(&0) {
                    std::cmp::Ordering::Greater => (free.lower, free.upper),
                    std::cmp::Ordering::Less => (free.upper, free.lower),
                    std::cmp::Ordering::Equal => (false, false),
                };

                ((!least_free).then_some(least), (!most_free).then_some(most))
            }

            // A term's least and most value over its column's box.
            pub(crate) fn term(a: i64, listed: column::Bounds) -> (i128, i128) {
                let at_lower = i128::from(a) * i128::from(listed.lower());
                let at_upper = i128::from(a) * i128::from(listed.upper());

                (at_lower.min(at_upper), at_lower.max(at_upper))
            }

            pub(crate) fn least(&self) -> i128 {
                self.least
            }

            pub(crate) fn most(&self) -> i128 {
                self.most
            }

            pub(crate) fn live(&self) -> u32 {
                self.live
            }

            // The terms a free side leaves without bound on the least side and on the most side.
            pub(crate) fn open(&self) -> (u32, u32) {
                (self.open_least, self.open_most)
            }

            // No point of the boxes meets the sides.
            pub(crate) fn misses(&self, lower: Option<i128>, upper: Option<i128>) -> bool {
                lower.is_some_and(|lower| self.open_most == 0 && self.most < lower)
                    || upper.is_some_and(|upper| self.open_least == 0 && self.least > upper)
            }

            // Every point of the boxes meets the sides.
            pub(crate) fn within(&self, lower: Option<i128>, upper: Option<i128>) -> bool {
                lower.is_none_or(|lower| self.open_least == 0 && self.least >= lower)
                    && upper.is_none_or(|upper| self.open_most == 0 && self.most <= upper)
            }

            // Some column's bound narrows on one of the sides: its range in the row is wider than the
            // room the side leaves the rest of the row. A row with a free contribution is always a
            // candidate: its one free contributor may take a side.
            pub(crate) fn narrows(&self, lower: Option<i128>, upper: Option<i128>) -> bool {
                if self.open_least > 0 || self.open_most > 0 {
                    return true;
                }
                let below =
                    upper.is_some_and(|upper| self.widest > upper.saturating_sub(self.least));
                let above =
                    lower.is_some_and(|lower| self.widest > self.most.saturating_sub(lower));

                below || above
            }

            // Some column's box may close to one value on one of the sides: the room the side leaves is
            // less than the largest coefficient of a column not yet fixed, which for an integer column is
            // exactly when its bound reaches its other bound. A row with a free contribution may.
            pub(crate) fn fixes(&self, lower: Option<i128>, upper: Option<i128>) -> bool {
                if self.open_least > 0 || self.open_most > 0 {
                    return true;
                }
                let below =
                    upper.is_some_and(|upper| self.steepest > upper.saturating_sub(self.least));
                let above =
                    lower.is_some_and(|lower| self.steepest > self.most.saturating_sub(lower));

                below || above
            }
        }
    }
}
pub(crate) mod strengthen {
    //! Exact row GCD scaling and binary coefficient tightening.
    //!
    //! # References
    //!
    //! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
    //! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

    use milp_simplex::column;

    use crate::model::column as core_column;
    use crate::presolve::working::row::{open, span};

    // A row's unfixed terms and effective sides in i128 after folding settled (fixed) columns.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Folded {
        pub(crate) live: Vec<(u32, i64)>,
        pub(crate) lower: Option<i128>,
        pub(crate) upper: Option<i128>,
        pub(crate) fixed_sum: i128,
    }

    // Outcome of applying exact GCD scaling to a row.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum ScaleResult {
        Scaled {
            terms: Vec<(u32, i64)>,
            lower: Option<i128>,
            upper: Option<i128>,
        },
        Infeasible,
        Invalid,
    }

    // Verified in-place update produced by one binary coefficient tightening step.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Tightened {
        pub(crate) pos: usize,
        pub(crate) coeff: i64,
        pub(crate) lower: Option<i128>,
        pub(crate) upper: Option<i128>,
    }

    // Output of stepping one unit-span integer term's coefficient tightening.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct TightenStep {
        pub(crate) new_a: i64,
        pub(crate) next_lower: Option<i128>,
        pub(crate) next_upper: Option<i128>,
        pub(crate) next_most: i128,
        pub(crate) next_least: i128,
    }

    // Shared exact primal row-strengthening arithmetic used by the passes, the working core, and the
    // independent infeasibility replay.
    pub(crate) struct RowMath;

    impl RowMath {
        pub(crate) fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
            while b != 0 {
                let rem = a % b;
                a = b;
                b = rem;
            }

            a
        }

        pub(crate) fn lcm_u128(a: u128, b: u128) -> Option<u128> {
            if a == 0 || b == 0 {
                return None;
            }

            (a / RowMath::gcd_u128(a, b)).checked_mul(b)
        }

        pub(crate) fn floor_div(numerator: i128, divisor: i128) -> Option<i128> {
            if divisor <= 0 {
                return None;
            }

            numerator.checked_div_euclid(divisor)
        }

        pub(crate) fn ceil_div(numerator: i128, divisor: i128) -> Option<i128> {
            if divisor <= 0 {
                return None;
            }
            let quotient = numerator.checked_div_euclid(divisor)?;
            let remainder = numerator.checked_rem_euclid(divisor)?;

            match remainder > 0 {
                true => quotient.checked_add(1),
                false => Some(quotient),
            }
        }

        // Whether column `slot` is an unfixed unit-span integer column `[l, l + 1]`.
        pub(crate) fn is_unit_span_integer(
            slot: usize,
            boxes: &[column::Bounds],
            opens: &[open::Open],
            kinds: &[core_column::Integrality],
        ) -> bool {
            kinds.get(slot) == Some(&core_column::Integrality::Integer)
                && !open::Open::at(opens, slot).any()
                && boxes
                    .get(slot)
                    .is_some_and(|listed| listed.upper().checked_sub(listed.lower()) == Some(1))
        }

        // Sum `a * value` over settled (fixed) columns in a single pass without allocating live terms.
        pub(crate) fn fixed_sum(
            terms: &[(u32, i64)],
            boxes: &[column::Bounds],
            opens: &[open::Open],
        ) -> Option<i128> {
            let mut fixed_sum = 0_i128;
            for &(slot, a) in terms {
                let idx = usize::try_from(slot).ok()?;
                let listed = *boxes.get(idx)?;
                let free = open::Open::at(opens, idx);
                if listed.lower() == listed.upper() && !free.any() {
                    let term = i128::from(a).checked_mul(i128::from(listed.lower()))?;
                    fixed_sum = fixed_sum.checked_add(term)?;
                }
            }

            Some(fixed_sum)
        }

        // Fold settled (fixed) columns into the sides and collect live nonzero terms.
        pub(crate) fn fold(
            terms: &[(u32, i64)],
            lower: Option<i128>,
            upper: Option<i128>,
            boxes: &[column::Bounds],
            opens: &[open::Open],
        ) -> Option<Folded> {
            let mut live = Vec::with_capacity(terms.len());
            let mut fixed_sum = 0_i128;
            for &(slot, a) in terms {
                let idx = usize::try_from(slot).ok()?;
                let listed = *boxes.get(idx)?;
                let free = open::Open::at(opens, idx);
                if listed.lower() == listed.upper() && !free.any() {
                    let term = i128::from(a).checked_mul(i128::from(listed.lower()))?;
                    fixed_sum = fixed_sum.checked_add(term)?;
                } else if a != 0 {
                    live.push((slot, a));
                }
            }
            let lower = match lower {
                Some(value) => Some(value.checked_sub(fixed_sum)?),
                None => None,
            };
            let upper = match upper {
                Some(value) => Some(value.checked_sub(fixed_sum)?),
                None => None,
            };

            Some(Folded {
                live,
                lower,
                upper,
                fixed_sum,
            })
        }

        // The GCD (> 1) across all live terms of an already-folded row: allowed for any
        // all-integer row, and for a mixed/continuous row when every present side divides evenly.
        pub(crate) fn gcd_of_folded(
            folded: &Folded,
            kinds: &[core_column::Integrality],
        ) -> Option<u64> {
            if folded.live.is_empty() {
                return None;
            }
            let mut g = 0_u128;
            let mut all_integer = true;
            for &(slot, a) in &folded.live {
                let idx = usize::try_from(slot).ok()?;
                if kinds.get(idx) != Some(&core_column::Integrality::Integer) {
                    all_integer = false;
                }
                g = RowMath::gcd_u128(g, i128::from(a).unsigned_abs());
                if g == 1 {
                    return None;
                }
            }
            if g <= 1 {
                return None;
            }
            if !all_integer {
                let exact_sides = folded.lower.is_none_or(|l| l.unsigned_abs() % g == 0)
                    && folded.upper.is_none_or(|u| u.unsigned_abs() % g == 0);
                if !exact_sides {
                    return None;
                }
            }

            u64::try_from(g).ok()
        }

        // The GCD (> 1) across all live terms when eligible for exact scaling; none otherwise.
        pub(crate) fn row_gcd(
            terms: &[(u32, i64)],
            lower: Option<i128>,
            upper: Option<i128>,
            boxes: &[column::Bounds],
            opens: &[open::Open],
            kinds: &[core_column::Integrality],
        ) -> Option<u64> {
            let folded = RowMath::fold(terms, lower, upper, boxes, opens)?;

            RowMath::gcd_of_folded(&folded, kinds)
        }

        // Verify and apply exact GCD scaling (`divisor > 1`) on a row. Integer rows round sides
        // inward; mixed/continuous rows divide only when every present side divides evenly.
        pub(crate) fn apply_scale(
            terms: &[(u32, i64)],
            lower: Option<i128>,
            upper: Option<i128>,
            boxes: &[column::Bounds],
            opens: &[open::Open],
            kinds: &[core_column::Integrality],
            divisor: u64,
        ) -> ScaleResult {
            if divisor <= 1 {
                return ScaleResult::Invalid;
            }
            let Some(folded) = RowMath::fold(terms, lower, upper, boxes, opens) else {
                return ScaleResult::Invalid;
            };
            if folded.live.is_empty() {
                return ScaleResult::Invalid;
            }
            let d_u128 = u128::from(divisor);
            let d_i128 = i128::from(divisor);
            let mut all_integer = true;
            let mut scaled = Vec::with_capacity(folded.live.len());
            for &(slot, a) in &folded.live {
                let Ok(idx) = usize::try_from(slot) else {
                    return ScaleResult::Invalid;
                };
                if kinds.get(idx) != Some(&core_column::Integrality::Integer) {
                    all_integer = false;
                }
                if i128::from(a).unsigned_abs() % d_u128 != 0 {
                    return ScaleResult::Invalid;
                }
                let Ok(coeff) = i64::try_from(i128::from(a) / d_i128) else {
                    return ScaleResult::Invalid;
                };
                if coeff == 0 {
                    return ScaleResult::Invalid;
                }
                scaled.push((slot, coeff));
            }
            if !all_integer
                && (folded.lower.is_some_and(|l| l.unsigned_abs() % d_u128 != 0)
                    || folded.upper.is_some_and(|u| u.unsigned_abs() % d_u128 != 0))
            {
                return ScaleResult::Invalid;
            }
            let new_lower = match folded.lower {
                Some(value) => match RowMath::ceil_div(value, d_i128) {
                    Some(divided) => Some(divided),
                    None => return ScaleResult::Invalid,
                },
                None => None,
            };
            let new_upper = match folded.upper {
                Some(value) => match RowMath::floor_div(value, d_i128) {
                    Some(divided) => Some(divided),
                    None => return ScaleResult::Invalid,
                },
                None => None,
            };
            if let (Some(lo), Some(hi)) = (new_lower, new_upper)
                && lo > hi
            {
                return ScaleResult::Infeasible;
            }
            if new_lower.is_some_and(|v| !side_fits(v)) || new_upper.is_some_and(|v| !side_fits(v))
            {
                return ScaleResult::Invalid;
            }

            ScaleResult::Scaled {
                terms: scaled,
                lower: new_lower,
                upper: new_upper,
            }
        }

        // Slack value (`l` or `l + 1`) of a unit-span integer column in a strictly one-sided row.
        pub(crate) fn unit_span_slack_value(
            terms: &[(u32, i64)],
            lower: Option<i128>,
            upper: Option<i128>,
            columns: crate::presolve::working::row::ColumnView<'_>,
            column: u32,
        ) -> Option<i64> {
            let idx = usize::try_from(column).ok()?;
            if !RowMath::is_unit_span_integer(idx, columns.boxes, columns.opens, columns.kinds) {
                return None;
            }
            let bounds = *columns.boxes.get(idx)?;
            let mut found_a: Option<i64> = None;
            for &(slot, a) in terms {
                if slot == column {
                    if found_a.is_some() {
                        return None;
                    }
                    found_a = Some(a);
                }
            }
            let a = found_a?;
            if a == 0 {
                return None;
            }
            match (lower, upper) {
                (None, Some(_)) => match a > 0 {
                    true => Some(bounds.lower()),
                    false => Some(bounds.upper()),
                },
                (Some(_), None) => match a < 0 {
                    true => Some(bounds.lower()),
                    false => Some(bounds.upper()),
                },
                _ => None,
            }
        }

        // Global slack activity bound `m_b` for unit-span integer term `a` in an `AtMost` row.
        pub(crate) fn global_slack_bound_at_most(most: i128, a: i64) -> Option<i128> {
            match a > 0 {
                true => most.checked_sub(i128::from(a)),
                false => most.checked_add(i128::from(a)),
            }
        }

        // Global slack activity bound `m_b` for unit-span integer term `a` in an `AtLeast` row.
        pub(crate) fn global_slack_bound_at_least(least: i128, a: i64) -> Option<i128> {
            match a < 0 {
                true => least.checked_sub(i128::from(a)),
                false => least.checked_add(i128::from(a)),
            }
        }

        // Maximum valid coefficient tightening `delta > 0` for unit-span integer term `a` in an
        // `AtMost` row given `m_slack <= upper` (keeping `new_a` nonzero with the same sign).
        pub(crate) fn max_delta_from_slack_at_most(
            m_slack: i128,
            upper: i128,
            a: i64,
        ) -> Option<i64> {
            let abs_a = i128::from(a).abs();
            if abs_a <= 1 || m_slack >= upper {
                return None;
            }
            let raw = upper.checked_sub(m_slack)?;
            let clamped = raw.min(abs_a.checked_sub(1)?);
            if clamped <= 0 {
                return None;
            }

            i64::try_from(clamped).ok()
        }

        // Maximum valid coefficient tightening `delta > 0` for unit-span integer term `a` in an
        // `AtLeast` row given `m_slack >= lower` (keeping `new_a` nonzero with the same sign).
        pub(crate) fn max_delta_from_slack_at_least(
            m_slack: i128,
            lower: i128,
            a: i64,
        ) -> Option<i64> {
            let abs_a = i128::from(a).abs();
            if abs_a <= 1 || m_slack <= lower {
                return None;
            }
            let raw = m_slack.checked_sub(lower)?;
            let clamped = raw.min(abs_a.checked_sub(1)?);
            if clamped <= 0 {
                return None;
            }

            i64::try_from(clamped).ok()
        }

        // Maximum valid coefficient tightening `delta > 0` for binary term `a` in an `AtMost` row with
        // finite max activity `most` and upper bound `upper`.
        pub(crate) fn max_delta_at_most(most: i128, upper: i128, a: i64) -> Option<i64> {
            if upper >= most || a == 0 {
                return None;
            }
            let m_slack = RowMath::global_slack_bound_at_most(most, a)?;

            RowMath::max_delta_from_slack_at_most(m_slack, upper, a)
        }

        // Maximum valid coefficient tightening `delta > 0` for binary term `a` in an `AtLeast` row
        // with finite min activity `least` and lower bound `lower`.
        pub(crate) fn max_delta_at_least(least: i128, lower: i128, a: i64) -> Option<i64> {
            if least >= lower || a == 0 {
                return None;
            }
            let m_slack = RowMath::global_slack_bound_at_least(least, a)?;

            RowMath::max_delta_from_slack_at_least(m_slack, lower, a)
        }

        // Compute one exact unit-span `[l, l + 1]` coefficient tightening step against `m_slack`.
        pub(crate) fn step_unit_span_tighten(
            (cur_lower, cur_upper): (Option<i128>, Option<i128>),
            (most, least): (i128, i128),
            fixed_sum: i128,
            col_lower: i64,
            a: i64,
            delta: i64,
            m_slack: i128,
        ) -> Option<TightenStep> {
            if delta <= 0 || a == 0 {
                return None;
            }
            let d = i128::from(delta);
            let l = i128::from(col_lower);
            let lp1 = l.checked_add(1)?;
            match (cur_lower, cur_upper) {
                (None, Some(u)) => {
                    let allowed = RowMath::max_delta_from_slack_at_most(m_slack, u, a)?;
                    if delta > allowed {
                        return None;
                    }
                    let (new_a, new_u, next_most) = match a > 0 {
                        true => {
                            let shift = d.checked_mul(lp1)?;
                            (
                                i64::try_from(i128::from(a).checked_sub(d)?).ok()?,
                                u.checked_sub(shift)?,
                                most.checked_sub(shift)?,
                            )
                        }
                        false => {
                            let shift = d.checked_mul(l)?;
                            (
                                i64::try_from(i128::from(a).checked_add(d)?).ok()?,
                                u.checked_add(shift)?,
                                most.checked_add(shift)?,
                            )
                        }
                    };
                    if new_a == 0 || !side_fits(new_u.checked_sub(fixed_sum)?) {
                        return None;
                    }
                    Some(TightenStep {
                        new_a,
                        next_lower: None,
                        next_upper: Some(new_u),
                        next_most,
                        next_least: least,
                    })
                }
                (Some(lo), None) => {
                    let allowed = RowMath::max_delta_from_slack_at_least(m_slack, lo, a)?;
                    if delta > allowed {
                        return None;
                    }
                    let (new_a, new_l, next_least) = match a < 0 {
                        true => {
                            let shift = d.checked_mul(lp1)?;
                            (
                                i64::try_from(i128::from(a).checked_add(d)?).ok()?,
                                lo.checked_add(shift)?,
                                least.checked_add(shift)?,
                            )
                        }
                        false => {
                            let shift = d.checked_mul(l)?;
                            (
                                i64::try_from(i128::from(a).checked_sub(d)?).ok()?,
                                lo.checked_sub(shift)?,
                                least.checked_sub(shift)?,
                            )
                        }
                    };
                    if new_a == 0 || !side_fits(new_l.checked_sub(fixed_sum)?) {
                        return None;
                    }
                    Some(TightenStep {
                        new_a,
                        next_lower: Some(new_l),
                        next_upper: None,
                        next_most: most,
                        next_least,
                    })
                }
                _ => None,
            }
        }

        // Verify and compute one in-place unit-span coefficient tightening step using global span.
        pub(crate) fn apply_coefficient_tighten(
            terms: &[(u32, i64)],
            lower: Option<i128>,
            upper: Option<i128>,
            columns: crate::presolve::working::row::ColumnView<'_>,
            column: u32,
            delta: i64,
        ) -> Option<Tightened> {
            let span = span::Span::over(terms, columns.boxes, columns.opens)?;
            let (m_slack, _a) = match (lower, upper) {
                (None, Some(_)) if span.open().1 == 0 => {
                    let a = terms
                        .iter()
                        .find(|&&(slot, _)| slot == column)
                        .map(|&(_, a)| a)?;
                    (RowMath::global_slack_bound_at_most(span.most(), a)?, a)
                }
                (Some(_), None) if span.open().0 == 0 => {
                    let a = terms
                        .iter()
                        .find(|&&(slot, _)| slot == column)
                        .map(|&(_, a)| a)?;
                    (RowMath::global_slack_bound_at_least(span.least(), a)?, a)
                }
                _ => return None,
            };

            RowMath::apply_coefficient_tighten_with_bound(
                terms, lower, upper, columns, column, delta, m_slack,
            )
        }

        // Verify and compute one in-place unit-span coefficient tightening step using caller-supplied
        // slack activity bound `m_slack`.
        pub(crate) fn apply_coefficient_tighten_with_bound(
            terms: &[(u32, i64)],
            lower: Option<i128>,
            upper: Option<i128>,
            columns: crate::presolve::working::row::ColumnView<'_>,
            column: u32,
            delta: i64,
            m_slack: i128,
        ) -> Option<Tightened> {
            let (boxes, opens, kinds) = (columns.boxes, columns.opens, columns.kinds);
            if delta <= 0 {
                return None;
            }
            let col_idx = usize::try_from(column).ok()?;
            if !RowMath::is_unit_span_integer(col_idx, boxes, opens, kinds) {
                return None;
            }
            let col_lower = boxes.get(col_idx)?.lower();
            let mut found_pos = None;
            for (pos, &(slot, _)) in terms.iter().enumerate() {
                if slot == column {
                    if found_pos.is_some() {
                        return None;
                    }
                    found_pos = Some(pos);
                }
            }
            let pos = found_pos?;
            let (_, a) = *terms.get(pos)?;
            let span = span::Span::over(terms, boxes, opens)?;
            match (lower, upper) {
                (None, Some(_)) if span.open().1 == 0 => {}
                (Some(_), None) if span.open().0 == 0 => {}
                _ => return None,
            }
            let fixed_sum = RowMath::fixed_sum(terms, boxes, opens)?;
            let step = RowMath::step_unit_span_tighten(
                (lower, upper),
                (span.most(), span.least()),
                fixed_sum,
                col_lower,
                a,
                delta,
                m_slack,
            )?;

            Some(Tightened {
                pos,
                coeff: step.new_a,
                lower: step.next_lower,
                upper: step.next_upper,
            })
        }

        // Verify and compute one in-place unit-span coefficient tightening step when the slack
        // value of `column` was proven infeasible (making any `1 <= delta < |a|` vacuously valid).
        pub(crate) fn apply_vacuous_coefficient_tighten(
            terms: &[(u32, i64)],
            lower: Option<i128>,
            upper: Option<i128>,
            columns: crate::presolve::working::row::ColumnView<'_>,
            column: u32,
            delta: i64,
        ) -> Option<Tightened> {
            if delta <= 0 {
                return None;
            }
            let m_slack = match (lower, upper) {
                (None, Some(u)) => u.checked_sub(i128::from(delta))?,
                (Some(lo), None) => lo.checked_add(i128::from(delta))?,
                _ => return None,
            };

            RowMath::apply_coefficient_tighten_with_bound(
                terms, lower, upper, columns, column, delta, m_slack,
            )
        }
    }

    fn side_fits(value: i128) -> bool {
        i64::try_from(value)
            .is_ok_and(|side| side.unsigned_abs() <= column::Bounds::LIMIT.unsigned_abs())
    }
}
pub(crate) mod substitute {
    //! Exact implied-integer detection and unit-pivot implied-free equality substitution.
    //!
    //! # References
    //!
    //! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
    //! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
    //! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

    pub(crate) mod merge {
        //! Merge strictly sorted substitution terms and accumulate row coefficients and bounds in exact arithmetic, because sorted rows avoid map allocations while preserving overflow and limit checks.

        use std::cmp::Ordering;

        use milp_simplex::column as engine_column;

        use crate::presolve::working::row::{open, span};
        use crate::presolve::working::substitute;

        // Whether `terms` has strictly ascending column slots (sorted with no duplicates).
        pub(crate) fn is_strictly_sorted(terms: &[(u32, i64)]) -> bool {
            terms
                .windows(2)
                .all(|pair| matches!(pair, [left, right] if left.0 < right.0))
        }

        // Merge strictly sorted `terms` (excluding `pivot_idx`) with `pivot_weight * formula_terms` in
        // ascending column order, invoking `visit(slot, val)` for each merged `(slot, val)`.
        pub(crate) fn merge_sorted_terms(
            terms: &[(u32, i64)],
            pivot_idx: usize,
            pivot_weight: i128,
            formula_terms: &[(u32, i64)],
            mut visit: impl FnMut(u32, i128) -> Option<()>,
        ) -> Option<()> {
            let effective_formula = if pivot_weight == 0 {
                &[]
            } else {
                formula_terms
            };
            let mut s_idx = 0_usize;
            let mut f_idx = 0_usize;
            while s_idx < terms.len() || f_idx < effective_formula.len() {
                if s_idx == pivot_idx {
                    s_idx = s_idx.saturating_add(1);
                    continue;
                }
                let (slot, val) = match (terms.get(s_idx), effective_formula.get(f_idx)) {
                    (Some(&(s_slot, s_coeff)), Some(&(f_slot, f_coeff))) => {
                        match s_slot.cmp(&f_slot) {
                            Ordering::Less => {
                                s_idx = s_idx.saturating_add(1);
                                (s_slot, i128::from(s_coeff))
                            }
                            Ordering::Greater => {
                                f_idx = f_idx.saturating_add(1);
                                (f_slot, pivot_weight.checked_mul(i128::from(f_coeff))?)
                            }
                            Ordering::Equal => {
                                s_idx = s_idx.saturating_add(1);
                                f_idx = f_idx.saturating_add(1);
                                let delta = pivot_weight.checked_mul(i128::from(f_coeff))?;
                                (s_slot, i128::from(s_coeff).checked_add(delta)?)
                            }
                        }
                    }
                    (Some(&(s_slot, s_coeff)), None) => {
                        s_idx = s_idx.saturating_add(1);
                        (s_slot, i128::from(s_coeff))
                    }
                    (None, Some(&(f_slot, f_coeff))) => {
                        f_idx = f_idx.saturating_add(1);
                        (f_slot, pivot_weight.checked_mul(i128::from(f_coeff))?)
                    }
                    (None, None) => break,
                };
                visit(slot, val)?;
            }

            Some(())
        }

        pub(super) fn checked_side(value: i128) -> Option<i64> {
            let side = i64::try_from(value).ok()?;
            if side.unsigned_abs() > engine_column::Bounds::LIMIT.unsigned_abs() {
                return None;
            }

            Some(side)
        }

        pub(super) struct RowAccum {
            pub(super) new_terms: Vec<(u32, i64)>,
            pub(super) fixed_sum: i128,
            pub(super) act_min: i128,
            pub(super) act_max: i128,
            pub(super) open_min: u32,
            pub(super) open_max: u32,
        }

        impl RowAccum {
            pub(super) fn new(capacity: usize) -> RowAccum {
                RowAccum {
                    new_terms: Vec::with_capacity(capacity),
                    fixed_sum: 0,
                    act_min: 0,
                    act_max: 0,
                    open_min: 0,
                    open_max: 0,
                }
            }

            pub(super) fn push(
                &mut self,
                slot: u32,
                val: i128,
                boxes: &[engine_column::Bounds],
                opens: &[open::Open],
                limits: substitute::Limits,
            ) -> Option<()> {
                if val == 0 {
                    return Some(());
                }
                let coeff = substitute::SubMath::checked_coeff(val, limits)?;
                let idx = usize::try_from(slot).ok()?;
                let listed = *boxes.get(idx)?;
                let free = open::Open::at(opens, idx);
                if listed.lower() == listed.upper() && !free.any() {
                    let prod = i128::from(coeff).checked_mul(i128::from(listed.lower()))?;
                    self.fixed_sum = self.fixed_sum.checked_add(prod)?;
                } else if limits == substitute::Limits::Enforced {
                    let (t_min, t_max) = span::Span::reach(coeff, listed, free);
                    match t_min {
                        Some(lo) => self.act_min = self.act_min.saturating_add(lo),
                        None => self.open_min = self.open_min.saturating_add(1),
                    }
                    match t_max {
                        Some(hi) => self.act_max = self.act_max.saturating_add(hi),
                        None => self.open_max = self.open_max.saturating_add(1),
                    }
                }
                self.new_terms.push((slot, coeff));

                Some(())
            }
        }
    }

    use std::collections::BTreeMap;

    use milp_simplex::{coefficient, column as engine_column};

    use crate::model::column;
    use crate::presolve::protected::guard;
    use crate::presolve::working::row::{open, span};

    // Maximum number of live terms in a general candidate defining equality row for substitution.
    pub(crate) const MAX_LIVE_LEN: usize = 16;

    // Maximum number of live terms in a candidate defining equality row when substituting a
    // low-degree (`live_degree <= 2`) pivot with non-positive fill-in.
    pub(crate) const MAX_DEG2_LIVE_LEN: usize = 64;

    // Maximum net nonzero fill-in across all affected live rows for a single substitution.
    pub(crate) const MAX_FILL_IN: i64 = 16;

    // Verified exact substitution formula `column = rhs + sum (j, c_j) * x_j` with sorted nonzero
    // terms over live unfixed columns.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Formula {
        pub(crate) column: column::Id,
        pub(crate) rhs: i128,
        pub(crate) terms: Vec<(u32, i64)>,
    }

    // Verified rewritten row produced by substituting `column` out of a live row.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct RewrittenRow {
        pub(crate) terms: Vec<(u32, i64)>,
        pub(crate) lower: Option<i128>,
        pub(crate) upper: Option<i128>,
        pub(crate) net_fill: i64,
    }

    // Verified bound-to-range substitution for a zero-cost degree-1 column in an equality row:
    // `column = rhs + sum (j, c_j) * x_j` and shifted bounds `new_lower <= sum a_j * x_j <= new_upper`.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct BoundFormula {
        pub(crate) rhs: i128,
        pub(crate) sub_terms: Vec<(u32, i64)>,
        pub(crate) new_row_terms: Vec<(u32, i64)>,
        pub(crate) new_lower: Option<i128>,
        pub(crate) new_upper: Option<i128>,
    }

    // Whether heuristic caps and engine magnitude limits are enforced (`Enforced`) or bypassed so
    // `Replay` checks mathematical validity independently of heuristic caps (`Replay`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Limits {
        Enforced,
        Replay,
    }

    // Whether implied-free formula extraction enforces `MAX_DEG2_LIVE_LEN` under `Limits::Enforced`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum RowCap {
        Capped,
        Uncapped,
    }

    // Shared exact arithmetic for implied-integer detection and unit-pivot implied-free equality
    // substitution, used by `Trigger`, `ImpliedInt`, `Substitute`, `Rewrite`, and `Replay`.
    pub(crate) struct SubMath;

    impl SubMath {
        // Detect whether an equality row proves a unique live continuous column is always integer.
        // Returns that column's slot if every fixed column in the row is `Integer`, there is exactly
        // one live `Continuous` column `x_c` with nonzero coefficient `a_c`, and `|a_c|` divides both
        // the folded effective RHS and every other live integer coefficient.
        pub(crate) fn detect_implied_integer(
            terms: &[(u32, i64)],
            lower: Option<i128>,
            upper: Option<i128>,
            boxes: &[engine_column::Bounds],
            opens: &[open::Open],
            kinds: &[column::Integrality],
        ) -> Option<u32> {
            let rhs = match (lower, upper) {
                (Some(lo), Some(hi)) if lo == hi => lo,
                _ => return None,
            };
            let mut fixed_sum = 0_i128;
            let mut live_int: Vec<i64> = Vec::with_capacity(terms.len());
            let mut live_cont: Option<(u32, i64)> = None;
            for &(slot, a) in terms {
                let idx = usize::try_from(slot).ok()?;
                let listed = *boxes.get(idx)?;
                let free = open::Open::at(opens, idx);
                let kind = *kinds.get(idx)?;
                if listed.lower() == listed.upper() && !free.any() {
                    let prod = i128::from(a).checked_mul(i128::from(listed.lower()))?;
                    fixed_sum = fixed_sum.checked_add(prod)?;
                } else if a != 0 {
                    match kind {
                        column::Integrality::Integer => live_int.push(a),
                        column::Integrality::Continuous => {
                            if live_cont.is_some() {
                                return None;
                            }
                            live_cont = Some((slot, a));
                        }
                    }
                }
            }
            let (col, a_c) = live_cont?;
            let eff_rhs = rhs.checked_sub(fixed_sum)?;
            let divisor = i128::from(a_c).unsigned_abs();
            if divisor == 0 || eff_rhs.unsigned_abs() % divisor != 0 {
                return None;
            }
            if live_int
                .iter()
                .any(|&a_j| i128::from(a_j).unsigned_abs() % divisor != 0)
            {
                return None;
            }

            Some(col)
        }

        // Verify that `column` is proven implied-integer by this equality row.
        pub(crate) fn verify_implied_integer(
            terms: &[(u32, i64)],
            lower: Option<i128>,
            upper: Option<i128>,
            boxes: &[engine_column::Bounds],
            opens: &[open::Open],
            kinds: &[column::Integrality],
            column: u32,
        ) -> bool {
            SubMath::detect_implied_integer(terms, lower, upper, boxes, opens, kinds)
                == Some(column)
        }

        // Fast screening for `Trigger::read`: whether an equality row has at least one `Guard::Open`
        // unit-pivot implied-free candidate with `2 <= live_len <= MAX_LIVE_LEN`.
        pub(crate) fn has_implied_free_candidate(
            terms: &[(u32, i64)],
            lower: Option<i128>,
            upper: Option<i128>,
            boxes: &[engine_column::Bounds],
            opens: &[open::Open],
            kinds: &[column::Integrality],
            column_guard: impl Fn(usize) -> guard::Guard,
        ) -> bool {
            let Some((eff_rhs, live, fixed_all_int)) =
                SubMath::fold_equality(terms, lower, upper, boxes, opens, kinds)
            else {
                return false;
            };
            if !(2..=MAX_DEG2_LIVE_LEN).contains(&live.len()) {
                return false;
            }
            let live_all_int = live.iter().all(|&(slot, _)| {
                usize::try_from(slot).ok().and_then(|idx| kinds.get(idx))
                    == Some(&column::Integrality::Integer)
            });
            for &(col, a_k) in &live {
                if a_k == 0 {
                    continue;
                }
                let Ok(idx) = usize::try_from(col) else {
                    continue;
                };
                if column_guard(idx) != guard::Guard::Open {
                    continue;
                }
                let Some(&kind_k) = kinds.get(idx) else {
                    continue;
                };
                if kind_k == column::Integrality::Integer && !(fixed_all_int && live_all_int) {
                    continue;
                }
                if SubMath::build_implied_free(
                    eff_rhs,
                    &live,
                    col,
                    a_k,
                    boxes,
                    opens,
                    Limits::Enforced,
                )
                .is_some()
                {
                    return true;
                }
            }

            false
        }

        // Extract and verify a divisible-pivot implied-free substitution formula for `column` from
        // an equality row. Under `Limits::Enforced`, enforces `2 <= live_len <= MAX_DEG2_LIVE_LEN`
        // and engine coefficient magnitude limits; under `Limits::Replay`, checks mathematical
        // validity independent of heuristic caps.
        pub(crate) fn extract_divisible_formula(
            terms: &[(u32, i64)],
            lower: Option<i128>,
            upper: Option<i128>,
            columns: crate::presolve::working::row::ColumnView<'_>,
            column: u32,
            limits: Limits,
        ) -> Option<Formula> {
            SubMath::extract_divisible_formula_with_cap(
                terms,
                lower,
                upper,
                columns,
                column,
                limits,
                RowCap::Capped,
            )
        }

        // Extract and verify a divisible-pivot implied-free substitution formula with explicit row
        // length policy (`RowCap::Uncapped` for zero-cost degree-1 free pivots on long equalities).
        pub(crate) fn extract_divisible_formula_with_cap(
            terms: &[(u32, i64)],
            lower: Option<i128>,
            upper: Option<i128>,
            columns: crate::presolve::working::row::ColumnView<'_>,
            column: u32,
            limits: Limits,
            row_cap: RowCap,
        ) -> Option<Formula> {
            let (boxes, opens, kinds) = (columns.boxes, columns.opens, columns.kinds);
            let (eff_rhs, live, fixed_all_int) =
                SubMath::fold_equality(terms, lower, upper, boxes, opens, kinds)?;
            if live.len() < 2
                || (limits == Limits::Enforced
                    && row_cap == RowCap::Capped
                    && live.len() > MAX_DEG2_LIVE_LEN)
            {
                return None;
            }
            let idx_k = usize::try_from(column).ok()?;
            let kind_k = *kinds.get(idx_k)?;
            let mut pivot_coeff: Option<i64> = None;
            let mut live_all_int = true;
            for &(slot, a) in &live {
                let idx = usize::try_from(slot).ok()?;
                if kinds.get(idx) != Some(&column::Integrality::Integer) {
                    live_all_int = false;
                }
                if slot == column {
                    if pivot_coeff.is_some() {
                        return None;
                    }
                    pivot_coeff = Some(a);
                }
            }
            let a_k = pivot_coeff?;
            if a_k == 0 {
                return None;
            }
            if kind_k == column::Integrality::Integer && !(fixed_all_int && live_all_int) {
                return None;
            }

            SubMath::build_implied_free(eff_rhs, &live, column, a_k, boxes, opens, limits)
        }

        // Extract and verify an exact bound-to-range substitution for a degree-1 column on an
        // equality row where at least one bound on `column` is finite (`!free_k.lower || !free_k.upper`).
        pub(crate) fn extract_bound_substitution(
            terms: &[(u32, i64)],
            lower: Option<i128>,
            upper: Option<i128>,
            columns: crate::presolve::working::row::ColumnView<'_>,
            column: u32,
            limits: Limits,
        ) -> Option<BoundFormula> {
            let rhs_row = match (lower, upper) {
                (Some(lo), Some(hi)) if lo == hi => lo,
                _ => return None,
            };
            let (boxes, opens, kinds) = (columns.boxes, columns.opens, columns.kinds);
            let idx_k = usize::try_from(column).ok()?;
            let &kind_k = kinds.get(idx_k)?;
            let &bounds_k = boxes.get(idx_k)?;
            let free_k = open::Open::at(opens, idx_k);
            if (free_k.lower && free_k.upper)
                || (!free_k.lower && !free_k.upper && bounds_k.lower() > bounds_k.upper())
            {
                return None;
            }
            let mut fixed_sum = 0_i128;
            let mut other_live: Vec<(u32, i64)> = Vec::with_capacity(terms.len());
            let mut new_row_terms: Vec<(u32, i64)> = Vec::with_capacity(terms.len());
            let mut pivot_coeff: Option<i64> = None;
            let mut live_all_int = true;
            for &(slot, a) in terms {
                let idx = usize::try_from(slot).ok()?;
                let listed = *boxes.get(idx)?;
                let free = open::Open::at(opens, idx);
                let kind = *kinds.get(idx)?;
                if slot == column {
                    if pivot_coeff.is_some()
                        || a == 0
                        || (listed.lower() == listed.upper() && !free.any())
                    {
                        return None;
                    }
                    pivot_coeff = Some(a);
                    continue;
                }
                if a != 0 {
                    new_row_terms.push((slot, a));
                }
                if listed.lower() == listed.upper() && !free.any() {
                    let prod = i128::from(a).checked_mul(i128::from(listed.lower()))?;
                    fixed_sum = fixed_sum.checked_add(prod)?;
                } else if a != 0 {
                    if kind != column::Integrality::Integer {
                        live_all_int = false;
                    }
                    other_live.push((slot, a));
                }
            }
            let a_k = pivot_coeff?;
            if a_k == 0 || other_live.is_empty() {
                return None;
            }
            if kind_k == column::Integrality::Integer && !live_all_int {
                return None;
            }
            new_row_terms.sort_unstable_by_key(|&(slot, _)| slot);
            if new_row_terms.windows(2).any(|pair| {
                pair.first()
                    .zip(pair.get(1))
                    .is_none_or(|(left, right)| left.0 >= right.0)
            }) {
                return None;
            }
            let eff_rhs = rhs_row.checked_sub(fixed_sum)?;
            let a_k_i128 = i128::from(a_k);
            if eff_rhs.checked_rem(a_k_i128)? != 0 {
                return None;
            }
            let rhs_k = eff_rhs.checked_div(a_k_i128)?;
            let mut sub_terms = Vec::with_capacity(other_live.len());
            for (slot, a_j) in other_live {
                let neg_aj = i128::from(a_j).checked_neg()?;
                if neg_aj.checked_rem(a_k_i128)? != 0 {
                    return None;
                }
                let c_j = SubMath::checked_coeff(neg_aj.checked_div(a_k_i128)?, limits)?;
                sub_terms.push((slot, c_j));
            }
            sub_terms.sort_unstable_by_key(|&(slot, _)| slot);
            let (prod_min, prod_max) = span::Span::reach(a_k, bounds_k, free_k);
            let new_lower = match prod_max {
                Some(hi) => Some(rhs_row.checked_sub(hi)?),
                None => None,
            };
            let new_upper = match prod_min {
                Some(lo) => Some(rhs_row.checked_sub(lo)?),
                None => None,
            };
            if new_lower.is_none() && new_upper.is_none() {
                return None;
            }
            if let (Some(lo), Some(hi)) = (new_lower, new_upper)
                && lo > hi
            {
                return None;
            }
            if limits == Limits::Enforced {
                if let Some(lo) = new_lower {
                    merge::checked_side(lo.checked_sub(fixed_sum)?)?;
                }
                if let Some(hi) = new_upper {
                    merge::checked_side(hi.checked_sub(fixed_sum)?)?;
                }
            }

            Some(BoundFormula {
                rhs: rhs_k,
                sub_terms,
                new_row_terms,
                new_lower,
                new_upper,
            })
        }

        // Build and verify an implied-free formula for `col_k` with divisible coefficient `a_k`
        // from an already-folded equality `(eff_rhs, live)`.
        pub(crate) fn build_implied_free(
            eff_rhs: i128,
            live: &[(u32, i64)],
            col_k: u32,
            a_k: i64,
            boxes: &[engine_column::Bounds],
            opens: &[open::Open],
            limits: Limits,
        ) -> Option<Formula> {
            let a_k_i128 = i128::from(a_k);
            if a_k_i128 == 0 || eff_rhs.checked_rem(a_k_i128)? != 0 {
                return None;
            }
            let idx_k = usize::try_from(col_k).ok()?;
            let bounds_k = *boxes.get(idx_k)?;
            let free_k = open::Open::at(opens, idx_k);
            let rhs_k = eff_rhs.checked_div(a_k_i128)?;
            let mut sub_terms = Vec::with_capacity(live.len().saturating_sub(1));
            let mut expr_min = BoundReach::Finite(rhs_k);
            let mut expr_max = BoundReach::Finite(rhs_k);
            let mut seen_pivot = 0_usize;
            for &(slot, a_j) in live {
                if slot == col_k {
                    seen_pivot = seen_pivot.saturating_add(1);
                    if seen_pivot > 1 || a_j != a_k {
                        return None;
                    }
                    continue;
                }
                let neg_aj = i128::from(a_j).checked_neg()?;
                if neg_aj.checked_rem(a_k_i128)? != 0 {
                    return None;
                }
                let c_j_i128 = neg_aj.checked_div(a_k_i128)?;
                let c_j = SubMath::checked_coeff(c_j_i128, limits)?;
                let idx_j = usize::try_from(slot).ok()?;
                let bounds_j = *boxes.get(idx_j)?;
                let free_j = open::Open::at(opens, idx_j);
                let (t_min, t_max) = span::Span::reach(c_j, bounds_j, free_j);
                expr_min = match (expr_min, t_min) {
                    (BoundReach::Finite(acc), Some(t)) => BoundReach::Finite(acc.checked_add(t)?),
                    _ => BoundReach::Unbounded,
                };
                expr_max = match (expr_max, t_max) {
                    (BoundReach::Finite(acc), Some(t)) => BoundReach::Finite(acc.checked_add(t)?),
                    _ => BoundReach::Unbounded,
                };
                sub_terms.push((slot, c_j));
            }
            if seen_pivot != 1 {
                return None;
            }
            let lower_ok = free_k.lower
                || matches!(expr_min, BoundReach::Finite(lo) if lo >= i128::from(bounds_k.lower()));
            let upper_ok = free_k.upper
                || matches!(expr_max, BoundReach::Finite(hi) if hi <= i128::from(bounds_k.upper()));
            if !lower_ok || !upper_ok {
                return None;
            }
            sub_terms.sort_unstable_by_key(|(slot, _)| *slot);
            if sub_terms.windows(2).any(|pair| {
                pair.first()
                    .zip(pair.get(1))
                    .is_none_or(|(left, right)| left.0 >= right.0)
            }) {
                return None;
            }

            Some(Formula {
                column: column::Id::new(col_k),
                rhs: rhs_k,
                terms: sub_terms,
            })
        }

        // Substitute `formula` (`x_k = rhs_k + sum c_j x_j`) into a live row `s` containing `x_k`.
        // Preserves settled terms already in `s`, drops zero coefficients, sorts terms by column slot,
        // and checks both `i128` sides and `Emit`-compatible `i64` folded sides.
        pub(crate) fn substitute_into_row(
            terms: &[(u32, i64)],
            lower: Option<i128>,
            upper: Option<i128>,
            boxes: &[engine_column::Bounds],
            opens: &[open::Open],
            formula: &Formula,
            limits: Limits,
        ) -> Option<RewrittenRow> {
            let pivot_slot = formula.column.get();
            let (b_k, acc) = if merge::is_strictly_sorted(terms)
                && merge::is_strictly_sorted(&formula.terms)
            {
                let pivot_idx = terms
                    .binary_search_by_key(&pivot_slot, |(slot, _)| *slot)
                    .ok()?;
                let &(_, b_k) = terms.get(pivot_idx)?;
                let b_k_i128 = i128::from(b_k);
                let formula_len = if b_k == 0 { 0 } else { formula.terms.len() };
                let mut acc =
                    merge::RowAccum::new(terms.len().saturating_sub(1).saturating_add(formula_len));
                merge::merge_sorted_terms(
                    terms,
                    pivot_idx,
                    b_k_i128,
                    &formula.terms,
                    |slot, val| acc.push(slot, val, boxes, opens, limits),
                )?;
                (b_k, acc)
            } else {
                let mut b_k: Option<i64> = None;
                let mut map: BTreeMap<u32, i128> = BTreeMap::new();
                for &(slot, a) in terms {
                    if slot == pivot_slot {
                        if b_k.is_some() {
                            return None;
                        }
                        b_k = Some(a);
                    } else {
                        let entry = map.entry(slot).or_insert(0);
                        *entry = entry.checked_add(i128::from(a))?;
                    }
                }
                let b_k = b_k?;
                let b_k_i128 = i128::from(b_k);
                if b_k != 0 {
                    for &(j, c_j) in &formula.terms {
                        let delta = b_k_i128.checked_mul(i128::from(c_j))?;
                        let entry = map.entry(j).or_insert(0);
                        *entry = entry.checked_add(delta)?;
                    }
                }
                let mut acc = merge::RowAccum::new(map.len());
                for (slot, val) in map {
                    acc.push(slot, val, boxes, opens, limits)?;
                }
                (b_k, acc)
            };
            let b_k_i128 = i128::from(b_k);
            let shift = b_k_i128.checked_mul(formula.rhs)?;
            let mut folded_lower = None;
            let new_lower = match lower {
                Some(lo) => {
                    let shifted = lo.checked_sub(shift)?;
                    if limits == Limits::Enforced {
                        let folded = shifted.checked_sub(acc.fixed_sum)?;
                        folded_lower = Some(merge::checked_side(folded)?);
                    }
                    Some(shifted)
                }
                None => None,
            };
            let mut folded_upper = None;
            let new_upper = match upper {
                Some(hi) => {
                    let shifted = hi.checked_sub(shift)?;
                    if limits == Limits::Enforced {
                        let folded = shifted.checked_sub(acc.fixed_sum)?;
                        folded_upper = Some(merge::checked_side(folded)?);
                    }
                    Some(shifted)
                }
                None => None,
            };
            if limits == Limits::Enforced {
                let limit = i128::from(engine_column::Bounds::LIMIT).unsigned_abs();
                // Reject rewrites whose non-steering clipped activity exceeds the engine's magnitude
                // limit (leaving genuinely infeasible rows so `Clean` can prove them).
                let infeasible = folded_lower
                    .zip(folded_upper)
                    .is_some_and(|(lo, hi)| lo > hi)
                    || (acc.open_min == 0
                        && folded_upper.is_some_and(|hi| acc.act_min > i128::from(hi)))
                    || (acc.open_max == 0
                        && folded_lower.is_some_and(|lo| acc.act_max < i128::from(lo)));
                if !infeasible {
                    if acc.open_min == 0
                        && folded_lower
                            .map_or(acc.act_min, |lo| i128::from(lo).max(acc.act_min))
                            .unsigned_abs()
                            > limit
                    {
                        return None;
                    }
                    if acc.open_max == 0
                        && folded_upper
                            .map_or(acc.act_max, |hi| i128::from(hi).min(acc.act_max))
                            .unsigned_abs()
                            > limit
                    {
                        return None;
                    }
                }
            }
            let new_len = i64::try_from(acc.new_terms.len()).ok()?;
            let old_len = i64::try_from(terms.len()).ok()?;
            let net_fill = new_len.checked_sub(old_len)?;

            Some(RewrittenRow {
                terms: acc.new_terms,
                lower: new_lower,
                upper: new_upper,
                net_fill,
            })
        }

        // Fold settled columns of an equality row into `eff_rhs`, returning `(eff_rhs, live, fixed_all_int)`.
        pub(crate) fn fold_equality(
            terms: &[(u32, i64)],
            lower: Option<i128>,
            upper: Option<i128>,
            boxes: &[engine_column::Bounds],
            opens: &[open::Open],
            _kinds: &[column::Integrality],
        ) -> Option<(i128, Vec<(u32, i64)>, bool)> {
            let rhs = match (lower, upper) {
                (Some(lo), Some(hi)) if lo == hi => lo,
                _ => return None,
            };
            let mut live = Vec::with_capacity(terms.len());
            let mut fixed_sum = 0_i128;
            let fixed_all_int = true;
            for &(slot, a) in terms {
                let idx = usize::try_from(slot).ok()?;
                let listed = *boxes.get(idx)?;
                let free = open::Open::at(opens, idx);
                if listed.lower() == listed.upper() && !free.any() {
                    let prod = i128::from(a).checked_mul(i128::from(listed.lower()))?;
                    fixed_sum = fixed_sum.checked_add(prod)?;
                } else if a != 0 {
                    live.push((slot, a));
                }
            }
            let eff_rhs = rhs.checked_sub(fixed_sum)?;

            Some((eff_rhs, live, fixed_all_int))
        }

        pub(crate) fn checked_coeff(value: i128, limits: Limits) -> Option<i64> {
            let coeff = i64::try_from(value).ok()?;
            if coeff == i64::MIN {
                return None;
            }
            if limits == Limits::Enforced
                && coeff.unsigned_abs() > coefficient::Coefficient::LIMIT.unsigned_abs()
            {
                return None;
            }

            Some(coeff)
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum BoundReach {
        Finite(i128),
        Unbounded,
    }

    #[cfg(test)]
    mod tests {
        use milp_simplex::{coefficient, column as engine_column};

        use crate::model::column;
        use crate::presolve::working::row::open;
        use crate::presolve::working::substitute::{self, merge};

        fn make_bounds(lo: i64, hi: i64) -> Result<engine_column::Bounds, &'static str> {
            engine_column::Bounds::new(lo, hi).map_err(|_| "invalid test bounds")
        }

        fn unsort_row_terms(terms: &[(u32, i64)]) -> Vec<(u32, i64)> {
            if terms.len() >= 2 {
                terms.iter().copied().rev().collect()
            } else if let Some(&(slot, coeff)) = terms.first() {
                if slot > 0 {
                    vec![(slot, coeff), (0, 0)]
                } else {
                    vec![(slot, coeff)]
                }
            } else {
                Vec::new()
            }
        }

        fn unsort_formula(formula: &substitute::Formula) -> substitute::Formula {
            let mut terms: Vec<(u32, i64)> = formula.terms.iter().copied().rev().collect();
            if terms.len() < 2 {
                if terms.is_empty() {
                    terms.push((0, 0));
                }
                terms.push((0, 0));
            }
            substitute::Formula {
                column: formula.column,
                rhs: formula.rhs,
                terms,
            }
        }

        fn next_u64(state: &mut u64) -> u64 {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *state
        }

        #[test]
        fn strictly_sorted_detects_order_and_duplicates() {
            assert!(merge::is_strictly_sorted(&[]));
            assert!(merge::is_strictly_sorted(&[(3, 1)]));
            assert!(merge::is_strictly_sorted(&[(0, 1), (2, -5), (9, 0)]));
            assert!(!merge::is_strictly_sorted(&[(2, 1), (2, 3)]));
            assert!(!merge::is_strictly_sorted(&[(4, 1), (1, 2)]));
        }

        #[test]
        fn substitute_into_row_fast_path_matches_unsorted_edge_cases() -> Result<(), &'static str> {
            let b0 = make_bounds(-10, 10)?;
            let b_fixed = make_bounds(3, 3)?;
            let b_open_hi = make_bounds(0, engine_column::Bounds::LIMIT)?;
            let boxes = vec![b0, b_fixed, b0, b0, b_open_hi, b0];
            let opens = vec![
                open::Open::NONE,
                open::Open::NONE,
                open::Open::NONE,
                open::Open::NONE,
                open::Open {
                    lower: false,
                    upper: true,
                },
                open::Open::NONE,
            ];

            // 1. Overlapping terms with cancellation to zero, fixed folding, and negative pivot coeff.
            let formula = substitute::Formula {
                column: column::Id::new(2),
                rhs: 4,
                terms: vec![(0, 3), (1, -2), (3, 5), (4, -1)],
            };
            let terms_sorted = vec![(0, 6), (1, -4), (2, -2), (5, 7)];
            let terms_unsorted = unsort_row_terms(&terms_sorted);
            assert!(merge::is_strictly_sorted(&terms_sorted));
            assert!(!merge::is_strictly_sorted(&terms_unsorted));

            for limits in [substitute::Limits::Enforced, substitute::Limits::Replay] {
                let fast = substitute::SubMath::substitute_into_row(
                    &terms_sorted,
                    Some(-5),
                    Some(50),
                    &boxes,
                    &opens,
                    &formula,
                    limits,
                );
                let slow_row = substitute::SubMath::substitute_into_row(
                    &terms_unsorted,
                    Some(-5),
                    Some(50),
                    &boxes,
                    &opens,
                    &formula,
                    limits,
                );
                let slow_formula = substitute::SubMath::substitute_into_row(
                    &terms_sorted,
                    Some(-5),
                    Some(50),
                    &boxes,
                    &opens,
                    &unsort_formula(&formula),
                    limits,
                );
                assert_eq!(fast, slow_row);
                assert_eq!(fast, slow_formula);
                let Some(rewritten) = fast else {
                    return Err("expected valid row substitution");
                };
                // Col 0: 6 + (-2)*3 = 0 (cancelled); col 1: -4 + (-2)*(-2) = 0 (cancelled).
                assert_eq!(rewritten.terms, vec![(3, -10), (4, 2), (5, 7)]);
                assert_eq!(rewritten.lower, Some(3));
                assert_eq!(rewritten.upper, Some(58));
                assert_eq!(rewritten.net_fill, -1);
            }

            // 2. Total cancellation to empty terms, including an explicit zero coeff in row.
            let cancel_all = vec![(0, -6), (1, 4), (2, 2), (3, -10), (4, 2), (5, 0)];
            let fast_empty = substitute::SubMath::substitute_into_row(
                &cancel_all,
                None,
                Some(8),
                &boxes,
                &opens,
                &formula,
                substitute::Limits::Enforced,
            );
            let slow_empty = substitute::SubMath::substitute_into_row(
                &unsort_row_terms(&cancel_all),
                None,
                Some(8),
                &boxes,
                &opens,
                &formula,
                substitute::Limits::Enforced,
            );
            assert_eq!(fast_empty, slow_empty);
            let Some(rewritten_empty) = fast_empty else {
                return Err("expected empty surviving row");
            };
            assert!(rewritten_empty.terms.is_empty());
            assert_eq!(rewritten_empty.upper, Some(0));

            // 3. Pivot coefficient b_k == 0 ignores formula terms (even huge ones).
            let huge_formula = substitute::Formula {
                column: column::Id::new(2),
                rhs: i128::MAX,
                terms: vec![(0, i64::MAX), (3, i64::MIN)],
            };
            let zero_pivot_terms = vec![(1, 3), (2, 0), (5, -4)];
            let fast_zero = substitute::SubMath::substitute_into_row(
                &zero_pivot_terms,
                Some(10),
                Some(20),
                &boxes,
                &opens,
                &huge_formula,
                substitute::Limits::Enforced,
            );
            let slow_zero = substitute::SubMath::substitute_into_row(
                &unsort_row_terms(&zero_pivot_terms),
                Some(10),
                Some(20),
                &boxes,
                &opens,
                &huge_formula,
                substitute::Limits::Enforced,
            );
            assert_eq!(fast_zero, slow_zero);
            let Some(rewritten_zero) = fast_zero else {
                return Err("expected b_k == 0 substitution to succeed");
            };
            assert_eq!(rewritten_zero.terms, vec![(1, 3), (5, -4)]);
            assert_eq!(rewritten_zero.net_fill, -1);

            // 4. Pivot absent and duplicate pivot in unsorted terms.
            let missing = vec![(0, 1), (1, 2)];
            assert_eq!(
                substitute::SubMath::substitute_into_row(
                    &missing,
                    None,
                    Some(5),
                    &boxes,
                    &opens,
                    &formula,
                    substitute::Limits::Enforced,
                ),
                None
            );
            let dup_pivot = vec![(2, 1), (2, 1), (0, 1)];
            assert_eq!(
                substitute::SubMath::substitute_into_row(
                    &dup_pivot,
                    None,
                    Some(5),
                    &boxes,
                    &opens,
                    &formula,
                    substitute::Limits::Enforced,
                ),
                None
            );

            Ok(())
        }

        #[test]
        fn substitute_into_row_overflow_and_limits_match_fallback() -> Result<(), &'static str> {
            let cap = coefficient::Coefficient::LIMIT;
            let bound_lim = engine_column::Bounds::LIMIT;
            let b_unit = make_bounds(-1, 1)?;
            let b_wide = make_bounds(-bound_lim, bound_lim)?;
            let boxes = vec![b_unit, b_unit, b_wide, b_unit];
            let opens = vec![open::Open::NONE; 4];

            // Coefficient limit overflow under Enforced, allowed under Replay if within i64.
            let f_coeff = substitute::Formula {
                column: column::Id::new(0),
                rhs: 0,
                terms: vec![(1, cap)],
            };
            let row_coeff = vec![(0, 2), (3, 1)];
            for limits in [substitute::Limits::Enforced, substitute::Limits::Replay] {
                let fast = substitute::SubMath::substitute_into_row(
                    &row_coeff,
                    None,
                    Some(10),
                    &boxes,
                    &opens,
                    &f_coeff,
                    limits,
                );
                let slow = substitute::SubMath::substitute_into_row(
                    &unsort_row_terms(&row_coeff),
                    None,
                    Some(10),
                    &boxes,
                    &opens,
                    &f_coeff,
                    limits,
                );
                assert_eq!(fast, slow);
                if limits == substitute::Limits::Enforced {
                    assert_eq!(fast, None);
                } else {
                    assert!(fast.is_some());
                }
            }

            // i128 multiplication overflow in formula delta.
            let f_mul_ovf = substitute::Formula {
                column: column::Id::new(0),
                rhs: 0,
                terms: vec![(1, i64::MAX)],
            };
            let row_mul_ovf = vec![(0, i64::MAX), (3, 1)];
            assert_eq!(
                substitute::SubMath::substitute_into_row(
                    &row_mul_ovf,
                    None,
                    Some(0),
                    &boxes,
                    &opens,
                    &f_mul_ovf,
                    substitute::Limits::Replay,
                ),
                None
            );
            assert_eq!(
                substitute::SubMath::substitute_into_row(
                    &unsort_row_terms(&row_mul_ovf),
                    None,
                    Some(0),
                    &boxes,
                    &opens,
                    &f_mul_ovf,
                    substitute::Limits::Replay,
                ),
                None
            );

            // Activity exceeding Bounds::LIMIT when feasible -> rejected under Enforced, allowed
            // under Replay.
            let f_act = substitute::Formula {
                column: column::Id::new(0),
                rhs: 0,
                terms: vec![(2, 2)],
            };
            let row_act = vec![(0, 1), (3, 1)];
            assert_eq!(
                substitute::SubMath::substitute_into_row(
                    &row_act,
                    None,
                    None,
                    &boxes,
                    &opens,
                    &f_act,
                    substitute::Limits::Enforced,
                ),
                None
            );
            assert_eq!(
                substitute::SubMath::substitute_into_row(
                    &unsort_row_terms(&row_act),
                    None,
                    None,
                    &boxes,
                    &opens,
                    &f_act,
                    substitute::Limits::Enforced,
                ),
                None
            );

            // Infeasible row with wide activity is still permitted under Enforced.
            let row_infeas_fast = substitute::SubMath::substitute_into_row(
                &row_act,
                Some(10),
                Some(5),
                &boxes,
                &opens,
                &f_act,
                substitute::Limits::Enforced,
            );
            let row_infeas_slow = substitute::SubMath::substitute_into_row(
                &unsort_row_terms(&row_act),
                Some(10),
                Some(5),
                &boxes,
                &opens,
                &f_act,
                substitute::Limits::Enforced,
            );
            assert_eq!(row_infeas_fast, row_infeas_slow);
            assert!(row_infeas_fast.is_some());

            Ok(())
        }

        #[test]
        fn substitute_into_row_sweep_matches_unsorted_fallback() -> Result<(), &'static str> {
            let mut seed = 0x517C_C1B7_2722_0A95_u64;
            let coeff_choices = [-3_i64, -2, -1, 0, 1, 2, 3, 1_000_000_000];
            let mut boxes = Vec::with_capacity(6);
            let mut opens = Vec::with_capacity(6);
            boxes.push(make_bounds(-5, 5)?);
            boxes.push(make_bounds(2, 2)?);
            boxes.push(make_bounds(0, 1)?);
            boxes.push(make_bounds(-3, 4)?);
            boxes.push(make_bounds(0, engine_column::Bounds::LIMIT)?);
            boxes.push(make_bounds(-10, 10)?);
            for idx in 0..6 {
                opens.push(if idx == 4 {
                    open::Open {
                        lower: false,
                        upper: true,
                    }
                } else {
                    open::Open::NONE
                });
            }

            for _ in 0..200 {
                let pivot_slot = u32::try_from(next_u64(&mut seed) % 6).map_err(|_| "slot")?;
                let mut row_terms = Vec::new();
                let mut f_terms = Vec::new();
                for slot in 0..6_u32 {
                    if next_u64(&mut seed).is_multiple_of(2) || slot == pivot_slot {
                        let c_idx =
                            usize::try_from(next_u64(&mut seed) % 8).map_err(|_| "coeff idx")?;
                        let c = *coeff_choices.get(c_idx).ok_or("coeff")?;
                        row_terms.push((slot, c));
                    }
                    if slot != pivot_slot && next_u64(&mut seed).is_multiple_of(2) {
                        let c_idx =
                            usize::try_from(next_u64(&mut seed) % 8).map_err(|_| "f coeff idx")?;
                        let c = *coeff_choices.get(c_idx).ok_or("f coeff")?;
                        f_terms.push((slot, c));
                    }
                }
                let rhs_raw = i128::from(
                    *coeff_choices
                        .get(usize::try_from(next_u64(&mut seed) % 7).map_err(|_| "rhs idx")?)
                        .ok_or("rhs")?,
                );
                let formula = substitute::Formula {
                    column: column::Id::new(pivot_slot),
                    rhs: rhs_raw,
                    terms: f_terms,
                };
                let lower = if next_u64(&mut seed).is_multiple_of(3) {
                    None
                } else {
                    Some(-20)
                };
                let upper = if next_u64(&mut seed).is_multiple_of(3) {
                    None
                } else {
                    Some(25)
                };
                let row_unsorted = unsort_row_terms(&row_terms);
                let f_unsorted = unsort_formula(&formula);
                for limits in [substitute::Limits::Enforced, substitute::Limits::Replay] {
                    let fast = substitute::SubMath::substitute_into_row(
                        &row_terms, lower, upper, &boxes, &opens, &formula, limits,
                    );
                    let slow_r = substitute::SubMath::substitute_into_row(
                        &row_unsorted,
                        lower,
                        upper,
                        &boxes,
                        &opens,
                        &formula,
                        limits,
                    );
                    let slow_f = substitute::SubMath::substitute_into_row(
                        &row_terms,
                        lower,
                        upper,
                        &boxes,
                        &opens,
                        &f_unsorted,
                        limits,
                    );
                    assert_eq!(fast, slow_r);
                    assert_eq!(fast, slow_f);
                }
            }

            Ok(())
        }
    }
}

use std::mem;

use milp_simplex::{column as engine_column, row as engine_row};

use crate::control::{job, tally};
use crate::model::{column, problem};
use crate::presolve::clique;
use crate::presolve::postsolve::map::substitution;
use crate::presolve::protected::guard;
#[cfg(test)]
use crate::presolve::working::reshape::trace;
use crate::presolve::working::reshape::{cost, objective, tighten};
use crate::presolve::working::row::{liveness, open};
use crate::presolve::{outcome, protected, record, transaction};

// The problem as presolve works on it, decomposed by lifecycle into immutable protection guards,
// mutable per-column state, mutable matrix/objective/substitution state, and the accumulated
// reduction journal. Only the core writes it, by applying transactions.
#[derive(Clone, Debug)]
pub(crate) struct Working {
    pub(crate) guards: Guards,
    pub(crate) columns: ColumnState,
    pub(crate) matrix: MatrixState,
    pub(crate) journal: Journal,
}

#[derive(Clone, Debug)]
pub(crate) struct Guards {
    pub(crate) protected: protected::Protected,
    pub(crate) objective_levels: Vec<Vec<i128>>,
    pub(crate) protected_obj_cols: Vec<bool>,
}

#[derive(Clone, Debug)]
pub(crate) struct ColumnState {
    pub(crate) boxes: Vec<engine_column::Bounds>,
    pub(crate) opens: Vec<open::Open>,
    pub(crate) integrality: Vec<column::Integrality>,
    pub(crate) substituted: Vec<Option<u32>>,
    pub(crate) costs: Vec<cost::Cost>,
}

#[derive(Clone, Debug)]
pub(crate) struct MatrixState {
    pub(crate) rows: Vec<row::Row>,
    pub(crate) by_column: Vec<Vec<(u32, i64)>>,
    pub(crate) objectives: Vec<objective::WorkingObjective>,
    pub(crate) substitutions: Vec<substitution::Substitution>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Journal {
    pub(crate) records: Vec<record::Record>,
    pub(crate) rewritten: Vec<u32>,
    pub(crate) adopted: u64,
    pub(crate) entries: u64,
    pub(crate) dropped: u64,
    pub(crate) refused: u64,
}

impl Working {
    // The copy of `problem`, each row's reading stepped through `pace` as it is read; the entries
    // read so far once the pace stops, so a limit stops the copy part-way and nothing of it is
    // kept. An idle pace never stops.
    pub(crate) fn new(
        problem: &problem::MipProblem,
        protected: protected::Protected,
        costs: Vec<cost::Cost>,
        pace: &mut job::Pace,
    ) -> Result<Working, u64> {
        // Each column's list is sized to its entries first, so it is allocated once.
        let mut counts = vec![0_usize; problem.columns().len()];
        for (_, listed) in problem.rows().iter() {
            for (column, _) in listed.terms() {
                if let Some(count) = counts.get_mut(column.slot()) {
                    *count += 1;
                }
            }
        }
        let mut by_column: Vec<Vec<(u32, i64)>> =
            counts.into_iter().map(Vec::with_capacity).collect();
        let mut read = 0_u64;
        let rows: Vec<row::Row> = problem
            .rows()
            .iter()
            .map(|(id, listed)| {
                let terms: Vec<(u32, i64)> = listed
                    .terms()
                    .iter()
                    .map(|(column, a)| (column.get(), *a))
                    .collect();
                for (column, a) in &terms {
                    let slot = usize::try_from(*column).unwrap_or(usize::MAX);
                    if let Some(rows) = by_column.get_mut(slot) {
                        rows.push((id.get(), *a));
                    }
                }
                let (lower, upper) = Working::sides(listed.range());
                let built = row::Row::new(terms, lower, upper, protected.row(id.slot()));
                let entries = built.entries();
                read = read.saturating_add(entries);

                match pace.step(tally::Tally::read(entries), entries) {
                    job::Verdict::Go => Ok(built),
                    job::Verdict::Stop(_) => Err(read),
                }
            })
            .collect::<Result<Vec<row::Row>, u64>>()?;
        let entries = rows.iter().map(row::Row::entries).sum();
        let num_columns = problem.columns().len();
        let num_objectives = problem.objectives().objectives().len();
        let mut obj_guards = vec![objective::ObjectiveGuard::Open; num_objectives];
        let mut objective_levels: Vec<Vec<i128>> = vec![Vec::new(); num_objectives];
        for (_, listed) in problem.objectives().levels() {
            let slot = listed.objective().slot();
            if listed.row().is_some()
                && let Some(guard) = obj_guards.get_mut(slot)
            {
                *guard = objective::ObjectiveGuard::Pinned;
            }
            if let Some(offsets) = objective_levels.get_mut(slot) {
                offsets.push(listed.offset());
            }
        }
        let boxes: Vec<engine_column::Bounds> = problem
            .columns()
            .iter()
            .map(|(_, listed)| listed.bounds())
            .collect();
        let opens = open::Open::read(problem);
        let mut protected_obj_cols = vec![false; num_columns];
        let objectives: Vec<objective::WorkingObjective> = problem
            .objectives()
            .objectives()
            .iter()
            .zip(obj_guards)
            .map(|(obj, guard)| {
                let terms: Vec<(u32, i64)> = obj
                    .terms()
                    .iter()
                    .map(|(col, coeff)| {
                        if guard == objective::ObjectiveGuard::Pinned
                            && let Some(flag) = protected_obj_cols.get_mut(col.slot())
                        {
                            *flag = true;
                        }
                        (col.get(), *coeff)
                    })
                    .collect();
                objective::WorkingObjective::with_activity(terms, guard, &boxes, &opens)
            })
            .collect();

        Ok(Working {
            guards: Guards {
                protected,
                objective_levels,
                protected_obj_cols,
            },
            columns: ColumnState {
                boxes,
                opens,
                integrality: problem
                    .columns()
                    .iter()
                    .map(|(_, listed)| listed.integrality())
                    .collect(),
                substituted: vec![None; num_columns],
                costs,
            },
            matrix: MatrixState {
                rows,
                by_column,
                objectives,
                substitutions: Vec::new(),
            },
            journal: Journal {
                entries,
                ..Journal::default()
            },
        })
    }

    // A range's sides in i128, none where it has none.
    pub(crate) fn sides(range: engine_row::Range) -> (Option<i128>, Option<i128>) {
        match range {
            engine_row::Range::Equal(value) => (Some(i128::from(value)), Some(i128::from(value))),
            engine_row::Range::AtLeast(value) => (Some(i128::from(value)), None),
            engine_row::Range::AtMost(value) => (None, Some(i128::from(value))),
            engine_row::Range::Between(between) => (
                Some(i128::from(between.lower())),
                Some(i128::from(between.upper())),
            ),
        }
    }

    pub(crate) fn column_view(&self) -> row::ColumnView<'_> {
        row::ColumnView {
            boxes: &self.columns.boxes,
            opens: &self.columns.opens,
            kinds: &self.columns.integrality,
        }
    }

    pub(crate) fn column_scope(&self) -> clique::ColumnScope {
        let slots = self.columns.boxes.len();
        let live = (0..slots)
            .filter(|&slot| !self.settled(slot) && !self.is_substituted(slot))
            .count();

        clique::ColumnScope::Live { slots, live }
    }

    pub(crate) fn boxes(&self) -> &[engine_column::Bounds] {
        &self.columns.boxes
    }

    // Each column's free sides by slot; empty where no side is free.
    pub(crate) fn opens(&self) -> &[open::Open] {
        &self.columns.opens
    }

    // Whether the column's box holds it at one value by two bounds.
    pub(crate) fn settled(&self, slot: usize) -> bool {
        self.columns
            .boxes
            .get(slot)
            .is_some_and(|listed| listed.lower() == listed.upper())
            && !open::Open::at(&self.columns.opens, slot).any()
    }

    // The free sides a row's activity gave a bound.
    pub(crate) fn adopted(&self) -> u64 {
        self.journal.adopted
    }

    pub(crate) fn integrality(&self) -> &[column::Integrality] {
        &self.columns.integrality
    }

    pub(crate) fn rows(&self) -> &[row::Row] {
        &self.matrix.rows
    }

    // Each column's rows with its coefficient there, in row order.
    pub(crate) fn by_column(&self) -> &[Vec<(u32, i64)>] {
        &self.matrix.by_column
    }

    pub(crate) fn costs(&self) -> &[cost::Cost] {
        &self.columns.costs
    }

    pub(crate) fn objectives(&self) -> &[objective::WorkingObjective] {
        &self.matrix.objectives
    }

    pub(crate) fn objective_levels(&self) -> &[Vec<i128>] {
        &self.guards.objective_levels
    }

    pub(crate) fn substitutions(&self) -> &[substitution::Substitution] {
        &self.matrix.substitutions
    }

    pub(crate) fn substitution_of(&self, slot: usize) -> Option<u32> {
        self.columns.substituted.get(slot).copied().flatten()
    }

    pub(crate) fn is_substituted(&self, slot: usize) -> bool {
        self.substitution_of(slot).is_some()
    }

    pub(crate) fn in_protected_objective(&self, slot: usize) -> bool {
        self.guards
            .protected_obj_cols
            .get(slot)
            .copied()
            .unwrap_or(false)
    }

    pub(crate) fn protected(&self) -> &protected::Protected {
        &self.guards.protected
    }

    pub(crate) fn records(&self) -> &[record::Record] {
        &self.journal.records
    }

    pub(crate) fn into_records(self) -> Vec<record::Record> {
        self.journal.records
    }

    pub(crate) fn entries(&self) -> u64 {
        self.journal.entries
    }

    pub(crate) fn dropped(&self) -> u64 {
        self.journal.dropped
    }

    // The column passes' changes left out because the working problem no longer fit them.
    pub(crate) fn refused(&self) -> u64 {
        self.journal.refused
    }

    // Drain the row ids rewritten by row-strengthening changes since the last call, sorted and
    // deduplicated.
    pub(crate) fn take_rewritten(&mut self) -> Vec<u32> {
        let mut out = mem::take(&mut self.journal.rewritten);
        out.sort_unstable();
        out.dedup();

        out
    }

    // Each transaction's conditions re-checked, then its changes applied in order, each only
    // where it still narrows a box, removes a standing row, or validly strengthens an open row;
    // returns the columns whose box narrowed, or the contradiction one change proved.
    pub(crate) fn apply(
        &mut self,
        transaction: &transaction::Transaction,
    ) -> Result<Vec<u32>, outcome::Contradiction> {
        self.journal.entries = self.journal.entries.saturating_add(transaction.entries());
        let holds = transaction
            .conditions()
            .iter()
            .all(|listed| self.holds(*listed));
        if !holds {
            self.journal.dropped = self.journal.dropped.saturating_add(1);
            return Ok(Vec::new());
        }

        #[cfg(test)]
        let before = (self.columns.boxes.clone(), self.journal.records.len());
        let applied = self.changes(transaction);
        #[cfg(test)]
        trace::Trace::push(
            before.0,
            self.journal.records.get(before.1..).unwrap_or_default(),
        );

        applied
    }

    // The standing rows of the columns given, in id order, each once.
    pub(crate) fn rows_of(&self, columns: &[u32]) -> Vec<u32> {
        let mut rows: Vec<u32> = columns
            .iter()
            .filter_map(|column| self.matrix.by_column.get(usize::try_from(*column).ok()?))
            .flatten()
            .map(|(row, _)| *row)
            .filter(|row| {
                self.matrix
                    .rows
                    .get(usize::try_from(*row).unwrap_or(usize::MAX))
                    .is_some_and(|listed| listed.liveness() == liveness::Liveness::Live)
            })
            .collect();
        rows.sort_unstable();
        rows.dedup();

        rows
    }

    // The records closed by one Forced fixing per column whose box is one value and that no
    // earlier record chose, held as dominated or merged, in column order.
    pub(crate) fn close(&mut self) {
        let mut chosen: Vec<u32> = self
            .journal
            .records
            .iter()
            .filter_map(|listed| match listed {
                record::Record::Fixed {
                    column,
                    fixing:
                        record::Fixing::Chosen
                        | record::Fixing::Probed
                        | record::Fixing::Dominated
                        | record::Fixing::Dual,
                    ..
                }
                | record::Record::Merged { column, .. } => Some(column.get()),
                record::Record::Fixed {
                    fixing: record::Fixing::Forced,
                    ..
                }
                | record::Record::Tightened { .. }
                | record::Record::CliqueTightened { .. }
                | record::Record::ProbedTightened { .. }
                | record::Record::RowRemoved { .. }
                | record::Record::SideDropped { .. }
                | record::Record::CliqueSubsumedRemoved { .. }
                | record::Record::CliqueRowRemoved { .. }
                | record::Record::CliqueSideDropped { .. }
                | record::Record::RowScaled { .. }
                | record::Record::CoefficientTightened { .. }
                | record::Record::CliqueCoefficientTightened { .. }
                | record::Record::ProbedCoefficientTightened { .. }
                | record::Record::RowMerged { .. }
                | record::Record::ImpliedInteger { .. }
                | record::Record::Substituted { .. }
                | record::Record::BoundSubstituted { .. }
                | record::Record::ProbedSubstituted { .. }
                | record::Record::Joined { .. } => None,
            })
            .collect();
        chosen.sort_unstable();
        let opens = &self.columns.opens;
        let substituted = &self.columns.substituted;
        let forced: Vec<record::Record> = (0_u32..)
            .zip(&self.columns.boxes)
            .filter(|(slot, listed)| {
                let idx = usize::try_from(*slot).unwrap_or(usize::MAX);
                listed.lower() == listed.upper()
                    && !open::Open::at(opens, idx).any()
                    && substituted.get(idx).copied().flatten().is_none()
                    && chosen.binary_search(slot).is_err()
            })
            .map(|(slot, listed)| record::Record::Fixed {
                column: column::Id::new(slot),
                value: listed.lower(),
                fixing: record::Fixing::Forced,
            })
            .collect();

        self.journal.records.extend(forced);
    }

    pub(crate) fn charge(&mut self, entries: u64) {
        self.journal.entries = self.journal.entries.saturating_add(entries);
    }

    pub(crate) fn refresh_objective_column(
        &mut self,
        slot: u32,
        old_state: (engine_column::Bounds, open::Open),
        new_state: (engine_column::Bounds, open::Open),
    ) {
        for obj in &mut self.matrix.objectives {
            obj.update_column_activity(slot, old_state, new_state);
        }
    }

    fn changes(
        &mut self,
        transaction: &transaction::Transaction,
    ) -> Result<Vec<u32>, outcome::Contradiction> {
        let mut narrowed = Vec::new();
        let changes = transaction.changes();
        let mut idx = 0_usize;
        let mut batch_cliques: Option<clique::CliqueTable> = None;
        let mut batch_excluded: Vec<u32> = Vec::new();
        while let Some(listed) = changes.get(idx) {
            if let transaction::Change::TightenCoefficient { row, .. } = *listed {
                batch_cliques = None;
                batch_excluded.clear();
                let mut end = idx;
                let mut batch = Vec::new();
                while let Some(&transaction::Change::TightenCoefficient {
                    row: next_row,
                    column,
                    delta,
                }) = changes.get(end)
                {
                    if next_row != row {
                        break;
                    }
                    batch.push((column, delta));
                    end += 1;
                }
                self.journal.entries = self
                    .journal
                    .entries
                    .saturating_add(u64::try_from(end - idx).unwrap_or(u64::MAX));
                rewrite::Rewrite::new(self).tighten_coefficients(row, &batch);
                idx = end;
                continue;
            }
            if !matches!(
                *listed,
                transaction::Change::CliqueRowRemove { .. }
                    | transaction::Change::CliqueDropSide { .. }
            ) {
                batch_cliques = None;
                batch_excluded.clear();
            }
            idx += 1;
            self.journal.entries = self.journal.entries.saturating_add(1);
            match *listed {
                transaction::Change::Tighten {
                    column,
                    side,
                    value,
                    row,
                } => {
                    if tighten::Tighten::new(self).run(column, side, value, row)? {
                        narrowed.push(column.get());
                    }
                }
                transaction::Change::CliqueTighten {
                    column,
                    side,
                    value,
                    row,
                    witness,
                } => {
                    if tighten::Tighten::new(self)
                        .clique_tighten(column, side, value, row, witness)?
                    {
                        narrowed.push(column.get());
                    }
                }
                transaction::Change::ProbeTighten {
                    column,
                    side,
                    value,
                    probe,
                } => {
                    if tighten::Tighten::new(self).probe_tighten(column, side, value, probe) {
                        narrowed.push(column.get());
                    }
                }
                transaction::Change::ProbeFix { column, value } => {
                    if tighten::Tighten::new(self).probe_fix(column, value) {
                        narrowed.push(column.get());
                    }
                }
                transaction::Change::Remove(row) => {
                    let removable = self.matrix.rows.get(row.slot()).is_some_and(|listed| {
                        listed.liveness() == liveness::Liveness::Live
                            && listed.guard() == guard::Guard::Open
                    });
                    if removable && let Some(listed) = self.matrix.rows.get_mut(row.slot()) {
                        listed.remove();
                        self.journal
                            .records
                            .push(record::Record::RowRemoved { row });
                    }
                }
                transaction::Change::DropSide { row, side } => {
                    rewrite::Rewrite::new(self).drop_side(row, side);
                }
                transaction::Change::CliqueSubsumedRemove { row, by } => {
                    rewrite::Rewrite::new(self).clique_subsumed_remove(row, by);
                }
                transaction::Change::CliqueRowRemove { row } => {
                    if batch_cliques.is_none() {
                        let (extracted, scan) = clique::CliqueTable::extract_scoped(
                            self.column_scope(),
                            (0_u32..).zip(&self.matrix.rows).filter_map(|(s, r)| {
                                (r.liveness() == liveness::Liveness::Live
                                    && r.guard() != guard::Guard::Aside)
                                    .then_some((
                                        s,
                                        clique::RowSlice {
                                            terms: r.terms(),
                                            lower: r.lower(),
                                            upper: r.upper(),
                                        },
                                    ))
                            }),
                            self.column_view(),
                        );
                        self.charge(scan);
                        batch_cliques = Some(extracted);
                    }
                    if let Some(table) = batch_cliques.as_ref()
                        && rewrite::Rewrite::new(self).clique_row_remove_with(
                            row,
                            table,
                            &batch_excluded,
                        )
                    {
                        batch_excluded.push(row.get());
                    }
                }
                transaction::Change::CliqueDropSide { row, side } => {
                    if batch_cliques.is_none() {
                        let (extracted, scan) = clique::CliqueTable::extract_scoped(
                            self.column_scope(),
                            (0_u32..).zip(&self.matrix.rows).filter_map(|(s, r)| {
                                (r.liveness() == liveness::Liveness::Live
                                    && r.guard() != guard::Guard::Aside)
                                    .then_some((
                                        s,
                                        clique::RowSlice {
                                            terms: r.terms(),
                                            lower: r.lower(),
                                            upper: r.upper(),
                                        },
                                    ))
                            }),
                            self.column_view(),
                        );
                        self.charge(scan);
                        batch_cliques = Some(extracted);
                    }
                    if let Some(table) = batch_cliques.as_ref()
                        && rewrite::Rewrite::new(self).clique_drop_side_with(
                            row,
                            side,
                            table,
                            &batch_excluded,
                        )
                    {
                        batch_excluded.push(row.get());
                    }
                }
                transaction::Change::ScaleRow { row, divisor } => {
                    rewrite::Rewrite::new(self).scale(row, divisor)?;
                }
                transaction::Change::TightenCoefficient { row, column, delta } => {
                    rewrite::Rewrite::new(self).tighten_coefficient(row, column, delta);
                }
                transaction::Change::CliqueCoefficientTighten {
                    row,
                    column,
                    delta,
                    witness,
                } => {
                    rewrite::Rewrite::new(self)
                        .clique_tighten_coefficient(row, column, delta, witness);
                }
                transaction::Change::ProbedCoefficientTighten {
                    row,
                    column,
                    delta,
                    probe,
                } => {
                    rewrite::Rewrite::new(self)
                        .probed_tighten_coefficient(row, column, delta, probe);
                }
                transaction::Change::MergeRow { row, into } => {
                    rewrite::Rewrite::new(self).merge_row(row, into)?;
                }
                transaction::Change::ImpliedInteger { column, row } => {
                    if rewrite::Rewrite::new(self).implied_integer(column, row) {
                        narrowed.push(column.get());
                    }
                }
                transaction::Change::Substitute { column, row } => {
                    rewrite::Rewrite::new(self).substitute(column, row);
                }
                transaction::Change::BoundSubstitute { column, row } => {
                    rewrite::Rewrite::new(self).bound_substitute(column, row);
                }
                transaction::Change::ProbeSubstitute {
                    column,
                    target,
                    relation,
                } => {
                    if rewrite::Rewrite::new(self).probe_substitute(column, target, relation) {
                        narrowed.push(column.get());
                    }
                }
                transaction::Change::Choose { column, value } => {
                    let fixed = engine_column::Bounds::new(value, value).ok();
                    let free = open::Open::at(&self.columns.opens, column.slot());
                    if let (Some(fixed), Some(&old_bounds)) =
                        (fixed, self.columns.boxes.get(column.slot()))
                        && !free.any()
                        && self
                            .columns
                            .substituted
                            .get(column.slot())
                            .copied()
                            .flatten()
                            .is_none()
                        && old_bounds.lower() <= value
                        && value <= old_bounds.upper()
                        && old_bounds.lower() < old_bounds.upper()
                    {
                        if let Some(listed) = self.columns.boxes.get_mut(column.slot()) {
                            *listed = fixed;
                        }
                        self.refresh_objective_column(
                            column.get(),
                            (old_bounds, open::Open::NONE),
                            (fixed, open::Open::NONE),
                        );
                        self.journal.records.push(record::Record::Fixed {
                            column,
                            value,
                            fixing: record::Fixing::Chosen,
                        });
                        narrowed.push(column.get());
                    }
                }
                transaction::Change::Infeasible(proof) => return Err(proof),
                // A column pass's change the working problem no longer fits is counted, so its
                // stage can leave the whole problem as it was rather than half a transaction.
                transaction::Change::Dominate { column, value } => {
                    match reshape::Reshape::new(self).dominate(column, value) {
                        true => narrowed.push(column.get()),
                        false => self.journal.refused = self.journal.refused.saturating_add(1),
                    }
                }
                transaction::Change::DualFix { column, value } => {
                    match reshape::Reshape::new(self).dual_fix(column, value) {
                        true => narrowed.push(column.get()),
                        false => self.journal.refused = self.journal.refused.saturating_add(1),
                    }
                }
                transaction::Change::Merge { column, into } => {
                    match reshape::Reshape::new(self).merge(column, into) {
                        true => narrowed.push(column.get()),
                        false => self.journal.refused = self.journal.refused.saturating_add(1),
                    }
                }
                transaction::Change::Join { row, into, gate } => {
                    if !reshape::Reshape::new(self).join(row, into, gate) {
                        self.journal.refused = self.journal.refused.saturating_add(1);
                    }
                }
            }
        }

        Ok(narrowed)
    }
}
