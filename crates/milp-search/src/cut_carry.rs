//! Exact remapping of root-valid cuts between a level's reduced space and the working space.

use milp_core::problem::column;
use milp_core::space::coord;
use milp_core::{clock, index};
use milp_cuts::pool;
use milp_model::kernel::{cert_policy, cut, cut_proof};
use milp_presolve::{postsolve, record};

use crate::column_map::{ColumnMap, Image};
use crate::{coordinator, holds};

/// Whether `rec` keeps every feasible point: each feasible original point still has a reduced
/// image with the same surviving column values, except that a merged column holds its run's sum.
pub(crate) const fn keeps_every_feasible_point(rec: &record::Record) -> bool {
    match rec {
        record::Record::ColumnFixed { fixing, .. }
        | record::Record::BoundTightened { fixing, .. } => matches!(
            fixing,
            record::Fixing::FixedInitially
                | record::Fixing::SingletonRow
                | record::Fixing::Activity
                | record::Fixing::Probed
                | record::Fixing::IndicatorOrCardinality
                | record::Fixing::Implication
        ),
        record::Record::Substituted { .. }
        | record::Record::ScaledSubstituted { .. }
        | record::Record::BoundSubstituted { .. }
        | record::Record::ImpliedInteger { .. }
        | record::Record::ShadowMaterialized { .. }
        | record::Record::ColumnsMerged { .. }
        | record::Record::CoefficientTightened { .. }
        | record::Record::RowRemoved { .. }
        | record::Record::RowMerged { .. }
        | record::Record::RowScaled { .. }
        | record::Record::IndicatorReduced { .. }
        | record::Record::CardinalityReduced { .. }
        | record::Record::BinaryEquivalent { .. }
        | record::Record::ProbingAggregated { .. }
        | record::Record::SyntheticRowMerged { .. } => true,
        record::Record::SyntheticSubstituted { kind, .. } => matches!(
            kind,
            record::SyntheticSubstitutionKind::Equality
                | record::SyntheticSubstitutionKind::ScaledEquality { .. }
                | record::SyntheticSubstitutionKind::BoundSingleton
        ),
        _ => false,
    }
}

/// Charges a read of the merged-run flag of each of `width` original columns, together with the
/// runs and records of `ps` that the flags come from.
pub(crate) fn charge_merged_flags(
    ps: &postsolve::Postsolve,
    width: usize,
    clk: &mut clock::DetClock,
) {
    clk.record_scan(
        width
            .saturating_add(ps.runs().len())
            .saturating_add(ps.records().len()),
    );
}

/// Original image of every reduced column, empty for an identity.
pub(crate) fn lifted_images(
    ps: &postsolve::Postsolve,
    clk: &mut clock::DetClock,
) -> ColumnMap<coord::PresolvedCol, coord::OrigCol> {
    let Some(reduced) = ps.reduced_width() else {
        return ColumnMap::identity(0);
    };
    let fates = ps.column_fates().map_or(0, <[_]>::len);
    charge_merged_flags(ps, fates, clk);
    clk.record_scan(fates.saturating_add(reduced));
    (0_u32..)
        .take(reduced)
        .map(|slot| {
            ps.unmerged_original_column(coord::PresolvedCol::new(slot))
                .map(Image::Column)
        })
        .collect()
}

/// Reduced image of every original column, empty for an identity. A merged column's recorded value
/// is the sum over its run, so it has none.
pub(crate) fn lowered_images(
    ps: &postsolve::Postsolve,
    clk: &mut clock::DetClock,
) -> ColumnMap<coord::OrigCol, coord::PresolvedCol> {
    let Some(fates) = ps.column_fates() else {
        return ColumnMap::identity(0);
    };
    charge_merged_flags(ps, fates.len(), clk);
    clk.record_scan(fates.len());
    (0_u32..)
        .zip(fates)
        .map(|(orig, fate)| match *fate {
            _ if ps.is_merged_rep(coord::OrigCol::new(orig)) => None,
            postsolve::Fate::Kept(red) => Some(Image::Column(red)),
            postsolve::Fate::Fixed { value, .. } => Some(Image::Value(value)),
            _ => None,
        })
        .collect()
}

/// Renames `c` through `images`, or returns `None` when a column has no exact image.
fn moved<Src, Dst>(c: &cut::Cut, images: &ColumnMap<Src, Dst>) -> Option<cut::Cut>
where
    Src: index::Key + From<column::Id>,
    Dst: index::Key + Into<column::Id>,
{
    let mut upper = i128::from(c.upper());
    let mut terms = Vec::with_capacity(c.support());
    for &(col, a) in c.terms() {
        match images.get(col.into())? {
            Image::Column(to) => terms.push((to.into(), a)),
            Image::Value(v) => upper = upper.checked_sub(i128::from(a) * i128::from(v))?,
        }
    }
    cut::Cut::new(
        c.slot(),
        terms,
        i64::try_from(upper).ok()?,
        cut_proof::CutProof::uncertified(c.proof().guard()),
    )
}

/// Moves mappable cuts into a fresh pool, parked dormant, until it holds `capacity` of them.
pub(crate) fn remap<'a, Src, Dst>(
    src: impl Iterator<Item = &'a cut::Cut>,
    images: &ColumnMap<Src, Dst>,
    capacity: usize,
    clk: &mut clock::DetClock,
) -> pool::CutPool
where
    Src: index::Key + From<column::Id>,
    Dst: index::Key + Into<column::Id>,
{
    let mut out = pool::CutPool::with_capacity(capacity);
    let mut nnz = 0_usize;
    for source in src {
        // A full pool would rescan itself for a victim on every further insertion.
        if out.len() >= capacity {
            break;
        }
        nnz = nnz.saturating_add(source.support());
        // Cuts that become identical share one entry, which is parked only once: a second round
        // would leave it looking like a cut that a root LP loaded.
        if let Some(stamped) = moved(source, images).and_then(|c| out.insert_dormant(c))
            && out.entry(stamped.row_ref).is_some_and(|e| !e.is_reusable())
        {
            // Parking a cut after activation lets root rounds re-offer it once violated, while
            // it still ages and purges like any other cut.
            out.mark_active(stamped.row_ref);
            out.mark_dormant(stamped.row_ref);
        }
    }
    clk.record_scan(nnz);
    out
}

/// Lifts reduced-space cuts into the space `ps` maps back to.
///
/// Returns an empty pool when any reduction may have removed a feasible point: a cut that holds
/// on the reduced problem could then cut off a point that a later level still needs.
fn lift(
    src: &pool::CutPool,
    ps: &postsolve::Postsolve,
    capacity: usize,
    clk: &mut clock::DetClock,
) -> pool::CutPool {
    clk.record_scan(ps.records().len());
    if !ps.records().iter().all(keeps_every_feasible_point) {
        return pool::CutPool::with_capacity(capacity);
    }
    let images = lifted_images(ps, clk);
    remap(src.iter().map(pool::PoolEntry::cut), &images, capacity, clk)
}

/// Lowers working-space cuts into the reduced space of `ps`, folding fixed columns into the bound.
///
/// Sound for every reduction, because each reduced point maps back to a feasible working point.
fn lower(
    src: &pool::CutPool,
    ps: &postsolve::Postsolve,
    capacity: usize,
    clk: &mut clock::DetClock,
) -> pool::CutPool {
    let images = lowered_images(ps, clk);
    remap(src.iter().map(pool::PoolEntry::cut), &images, capacity, clk)
}

/// The postsolve map under which a finished level's cuts may move on, or `None` to drop them.
///
/// Once a level breaks symmetry, any of its cuts may rest on the chosen representatives, while the
/// next level detects symmetry afresh and may choose others. Cutoff-based root fixings likewise
/// taint every cut, and carried cuts lose the proofs that certified solves need.
pub(crate) fn liftable_postsolve(
    finished: &coordinator::CachedReducedState,
    cert_pol: cert_policy::CertificationPolicy,
) -> Option<&postsolve::Postsolve> {
    (finished.ctx.symmetry.is_none()
        && finished.orig_fixings.is_empty()
        && !cert_pol.require_certified_cuts)
        .then(|| finished.ctx.problems.postsolve.as_ref())
}

/// Moves the carried cuts of a finished level, found under `ps`, into working space, dropping
/// them when `ps` is `None`.
pub(crate) fn lift_carried(
    working: &mut holds::LexWorkingClone,
    ps: Option<&postsolve::Postsolve>,
    capacity: usize,
    clk: &mut clock::DetClock,
) {
    working.carried_below = 0;
    match ps {
        Some(ps) if ps.is_identity() => {}
        Some(ps) if !working.carried_cuts.is_empty() => {
            working.carried_cuts = lift(&working.carried_cuts, ps, capacity, clk);
            working.carried_below = working.carried_cuts.current_generation();
        }
        _ => working.carried_cuts = pool::CutPool::with_capacity(capacity),
    }
    working.cuts_in_working_space = true;
}

/// Moves the carried cuts into the new level's reduction `ps`.
///
/// Cuts still in a finished level's reduced space have no meaning under `ps`, not even under an
/// identity, and are dropped.
pub(crate) fn lower_carried(
    working: &mut holds::LexWorkingClone,
    ps: &postsolve::Postsolve,
    cert_pol: cert_policy::CertificationPolicy,
    capacity: usize,
    clk: &mut clock::DetClock,
) {
    let usable = working.cuts_in_working_space && !cert_pol.require_certified_cuts;
    if !usable || working.carried_cuts.is_empty() {
        working.carried_cuts = pool::CutPool::with_capacity(capacity);
        working.carried_below = 0;
    } else if !ps.is_identity() {
        working.carried_cuts = lower(&working.carried_cuts, ps, capacity, clk);
        working.carried_below = working.carried_cuts.current_generation();
    }
    working.cuts_in_working_space = false;
}

/// Activations [`remap`] leaves on a cut: one for its insertion and one to park it.
const PARKED_ACTIVATIONS: u32 = 2;

/// Drops remapped cuts that no root LP ever loaded, so they neither enter worker LPs nor hold pool
/// room during tree search.
pub(crate) fn retire_unused(
    cuts: &mut pool::CutPool,
    carried_below: u64,
    clk: &mut clock::DetClock,
) {
    if carried_below == 0 {
        return;
    }
    clk.record_scan(cuts.dormant_len());
    let unused: Vec<_> = cuts
        .dormant_iter()
        .filter(|e| e.generation() < carried_below && e.activations() <= PARKED_ACTIVATIONS)
        .map(pool::PoolEntry::row_ref)
        .collect();
    for row_ref in unused {
        let _ = cuts.remove(row_ref);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use proptest::prelude::*;

    use milp_core::problem::{column, constraint, objective};
    use milp_core::space::{coord, validity};
    use milp_core::{check, clock, domain, problem, space};
    use milp_cuts::pool;
    use milp_exact::number;
    use milp_model::kernel::{cert_policy, cut, cut_proof};
    use milp_model::policy;
    use milp_presolve as presolve;
    use milp_presolve::{postsolve, record};
    use milp_testkit::{diverse, oracle, prng};

    use crate::column_map::Image;
    use crate::holds;

    const BOX_LIMIT: usize = 4_096;

    pub(crate) fn test_clock() -> clock::DetClock {
        clock::DetClock::new(
            clock::WorkerId::MAIN,
            policy::MipPolicy::default().execution.family_weights(),
        )
    }

    fn reduce(prob: &problem::Problem) -> Option<Box<record::Reduced>> {
        let outcome = presolve::Presolve::run(
            prob,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut test_clock(),
        )
        .expect("presolve");
        match outcome {
            record::Outcome::Reduced(reduced) => Some(reduced),
            _ => None,
        }
    }

    /// Test points hold every value in halves, so continuous columns can take fractional ones.
    const HALVES: i64 = 2;

    pub(crate) fn rational_point(point: &[i64]) -> Vec<number::Rational> {
        point
            .iter()
            .map(|&v| number::Rational::new(i128::from(v), i128::from(HALVES)).expect("half"))
            .collect()
    }

    /// Every feasible point, in halves, of a small bounded problem, or `None` when it is too large.
    pub(crate) fn feasible_points(prob: &problem::Problem) -> Option<Vec<Vec<i64>>> {
        let mut points = vec![Vec::new()];
        for (_, col) in prob.columns().iter() {
            let (column::Side::Finite(lo), column::Side::Finite(hi)) = (col.lower(), col.upper())
            else {
                return None;
            };
            let (lo, hi) = (lo.checked_mul(HALVES)?, hi.checked_mul(HALVES)?);
            let step = match col.integrality() {
                column::Integrality::Integer => HALVES,
                _ => 1,
            };
            let width = usize::try_from(hi.checked_sub(lo)? / step)
                .ok()?
                .checked_add(1)?;
            if points.len().checked_mul(width)? > BOX_LIMIT {
                return None;
            }
            points = points
                .iter()
                .flat_map(|head: &Vec<i64>| {
                    (0_i64..)
                        .take(width)
                        .map(move |k| head.iter().copied().chain([lo + k * step]).collect())
                })
                .collect();
        }
        points.retain(|pt| {
            check::check_problem(prob, &rational_point(pt), check::CheckMode::Integral).is_ok()
        });
        Some(points)
    }

    /// Original point of the reduced `point`, or `None` when it has values other than halves.
    ///
    /// Tight cuts only hold on the points enumerated, so other points say nothing about them.
    pub(crate) fn lifted_point(
        ps: &postsolve::Postsolve,
        point: &[i64],
    ) -> Option<Vec<number::Rational>> {
        let original = ps
            .uncrush_rational(&rational_point(point))
            .expect("uncrush");
        let halves = number::Rational::from(HALVES);
        original
            .iter()
            .all(|v| (v * &halves).is_integer())
            .then_some(original)
    }

    /// Activity in halves.
    pub(crate) fn activity(terms: &[(column::Id, i64)], point: &[i64]) -> i128 {
        terms
            .iter()
            .map(|&(col, a)| i128::from(a) * i128::from(*point.get(col.slot()).expect("column")))
            .sum()
    }

    pub(crate) fn cuts_off(c: &cut::Cut, point: &[i64]) -> bool {
        activity(c.terms(), point) > i128::from(c.upper()) * i128::from(HALVES)
    }

    /// Random inequalities, each as tight on `points` as an integer bound allows, over the columns
    /// of `prob`.
    pub(crate) fn tight_cuts(
        prob: &problem::Problem,
        points: &[Vec<i64>],
        rng: &mut prng::SplitMix64,
    ) -> pool::CutPool {
        let mut out = pool::CutPool::with_capacity(64);
        for _ in 0..12 {
            let mut terms = Vec::new();
            for (col, _) in prob.columns().iter() {
                if rng.coin(1, 2) {
                    terms.push((col, rng.range_i64(-4, 4)));
                }
            }
            let Some(most) = points.iter().map(|pt| activity(&terms, pt)).max() else {
                continue;
            };
            let proof = cut_proof::CutProof::uncertified(validity::ValidityGuard::from_authorized(
                prob.validity(),
                false,
            ));
            let upper = i64::try_from((most + 1).div_euclid(i128::from(HALVES))).expect("small");
            if let Some(c) = cut::Cut::new(cut::SeparatorSlot::Cglp, terms, upper, proof) {
                let _ = out.insert(c);
            }
        }
        out
    }

    fn assert_none_cut_off(cuts: &pool::CutPool, points: &[Vec<i64>], what: &str) {
        for entry in cuts.iter() {
            let c = entry.cut();
            for pt in points {
                assert!(
                    !cuts_off(c, pt),
                    "{what} cut {:?} <= {} cuts off {pt:?} halves",
                    c.terms(),
                    c.upper()
                );
            }
        }
    }

    /// Both tables must be inverse to each other, except that a fixed column lowers to its value.
    fn assert_images_match_the_map(ps: &postsolve::Postsolve) {
        let lifted = super::lifted_images(ps, &mut test_clock());
        let lowered = super::lowered_images(ps, &mut test_clock());
        assert_eq!(Some(lifted.width()), ps.reduced_width());
        assert_eq!(Some(lowered.width()), ps.original_width());
        for (slot, fate) in (0_u32..).zip(ps.column_fates().expect("fates")) {
            let orig = coord::OrigCol::new(slot);
            let merged = ps.records().iter().any(
                |r| matches!(r, record::Record::ColumnsMerged { into, .. } if *into == orig.id()),
            );
            let expected = match *fate {
                _ if merged => None,
                postsolve::Fate::Kept(red) => Some(Image::Column(red)),
                postsolve::Fate::Fixed { value, .. } => Some(Image::Value(value)),
                _ => None,
            };
            assert_eq!(lowered.get(orig), expected);
            if let postsolve::Fate::Kept(red) = *fate {
                assert_eq!(lifted.get(red), (!merged).then_some(Image::Column(orig)));
            }
        }
    }

    /// Checks both directions on one model and returns how many cuts were (lifted, lowered).
    fn check_carry(spec: &oracle::SmallMilp, seed: u64) -> (usize, usize) {
        let Some(prob) = spec.to_problem() else {
            return (0, 0);
        };
        let (Some(original), Some(reduced)) = (feasible_points(&prob), reduce(&prob)) else {
            return (0, 0);
        };
        let Some(mut small) = feasible_points(&reduced.problem) else {
            return (0, 0);
        };
        let mut rng = prng::SplitMix64::new(seed);
        let ps = &reduced.postsolve;
        assert_images_match_the_map(ps);
        let below = tight_cuts(&reduced.problem, &small, &mut rng);
        let lifted = super::lift(&below, ps, 64, &mut test_clock());
        assert_none_cut_off(&lifted, &original, "lifted");
        let above = tight_cuts(&prob, &original, &mut rng);
        let lowered = super::lower(&above, ps, 64, &mut test_clock());
        small.retain(|pt| lifted_point(ps, pt).is_some());
        assert_none_cut_off(&lowered, &small, "lowered");
        (lifted.len(), lowered.len())
    }

    /// A small mixed model aimed at implied integers, scaled and bound substitutions, merged
    /// columns and indicator shadow rows.
    pub(crate) fn mixed_spec(rng: &mut prng::SplitMix64) -> oracle::SmallMilp {
        let mut spec = random_spec(rng);
        spec.columns.truncate(4);
        let ints = spec.columns.len();
        for col in &mut spec.columns {
            if rng.coin(1, 2) {
                (col.lower, col.upper) = (0, 1);
            }
        }
        spec.rows.truncate(rng.range_usize(0, 2));
        for row in &mut spec.rows {
            row.terms.retain(|&(c, _)| c < ints);
        }
        spec.rows.retain(|row| !row.terms.is_empty());
        spec.cardinalities.clear();
        spec.indicators.clear();
        for _ in 0..rng.range_usize(1, 2) {
            let slack = spec.columns.len();
            let lower = rng.range_i64(-1, 0);
            spec.columns.push(oracle::ColumnSpec {
                lower,
                upper: lower + rng.range_i64(1, 2),
                kind: column::Integrality::Continuous,
            });
            let mut terms = vec![(slack, rng.range_i64(1, 2))];
            for c in 0..slack {
                if rng.coin(1, 2) {
                    let size = rng.range_i64(1, 2);
                    terms.push((c, if rng.coin(1, 2) { size } else { -size }));
                }
            }
            let rhs = rng.range_i64(-1, 3);
            let range = match rng.range_usize(0, 3) {
                0 => domain::Range::AtMost(rhs),
                _ => domain::Range::Equal(rhs),
            };
            spec.rows.push(oracle::RowSpec { terms, range });
        }
        let width = spec.columns.len();
        let binary = (0..ints).find(|&c| {
            spec.columns
                .get(c)
                .is_some_and(|s| (s.lower, s.upper) == (0, 1))
        });
        if let Some(literal) = binary
            && rng.coin(1, 2)
        {
            let payload = (1..=2).map(|k| ((literal + k) % width, 1)).collect();
            spec.indicators.push(oracle::IndicatorSpec {
                literal,
                active_on: constraint::ActiveOn::One,
                mode: constraint::IndicatorMode::If,
                terms: payload,
                range: domain::Range::AtMost(rng.range_i64(0, 1)),
            });
        }
        for objective in &mut spec.objectives {
            objective.terms = (0..width).map(|c| (c, rng.range_i64(-1, 2))).collect();
            objective.terms.retain(|_| rng.coin(1, 2));
        }
        if rng.coin(1, 2) {
            let twin = rng.range_usize(0, width - 1);
            let copy = |terms: &mut Vec<(usize, i64)>| {
                let found = terms.iter().find(|t| t.0 == twin).copied();
                terms.extend(found.map(|(_, a)| (width, a)));
            };
            spec.columns.extend(spec.columns.get(twin).copied());
            spec.rows.iter_mut().for_each(|row| copy(&mut row.terms));
            let objectives = spec.objectives.iter_mut();
            objectives.for_each(|objective| copy(&mut objective.terms));
        }
        spec
    }

    /// Names of the reductions that remove or reinterpret columns yet keep every feasible point.
    pub(crate) fn projections(
        records: &[record::Record],
    ) -> std::collections::BTreeSet<&'static str> {
        records
            .iter()
            .filter_map(|rec| match rec {
                record::Record::ImpliedInteger { .. } => Some("implied integer"),
                record::Record::ScaledSubstituted { .. }
                | record::Record::SyntheticSubstituted {
                    kind: record::SyntheticSubstitutionKind::ScaledEquality { .. },
                    ..
                } => Some("scaled substitution"),
                record::Record::BoundSubstituted { .. }
                | record::Record::SyntheticSubstituted {
                    kind: record::SyntheticSubstitutionKind::BoundSingleton,
                    ..
                } => Some("bound substitution"),
                record::Record::ShadowMaterialized { .. } => Some("shadow row"),
                record::Record::ColumnsMerged { .. } => Some("merged columns"),
                _ => None,
            })
            .collect()
    }

    /// A small all-integer model whose loose rows leave presolve something to do.
    pub(crate) fn random_spec(rng: &mut prng::SplitMix64) -> oracle::SmallMilp {
        let n = rng.range_usize(3, 6);
        let columns: Vec<_> = (0..n)
            .map(|_| {
                let lower = rng.range_i64(-1, 1);
                oracle::ColumnSpec {
                    lower,
                    upper: lower + rng.range_i64(0, 2),
                    kind: column::Integrality::Integer,
                }
            })
            .collect();
        let rows = (0..rng.range_usize(1, 5))
            .map(|_| {
                let mut terms = Vec::new();
                for c in 0..n {
                    if rng.coin(1, 2) {
                        terms.push((c, rng.range_i64(-3, 3)));
                    }
                }
                let rhs = rng.range_i64(-3, 5);
                let range = match rng.range_usize(0, 4) {
                    0 => domain::Range::Equal(rhs),
                    1 | 2 => domain::Range::AtMost(rhs),
                    _ => domain::Range::AtLeast(-rhs),
                };
                oracle::RowSpec { terms, range }
            })
            .collect();
        let bins: Vec<_> = (0..n)
            .filter(|&c| {
                columns
                    .get(c)
                    .is_some_and(|s: &oracle::ColumnSpec| (s.lower, s.upper) == (0, 1))
            })
            .collect();
        let mut indicators = Vec::new();
        let mut cardinalities = Vec::new();
        if let Some(&literal) = bins.first()
            && rng.coin(1, 3)
        {
            let payload = (literal + 1) % n;
            indicators.push(oracle::IndicatorSpec {
                literal,
                active_on: constraint::ActiveOn::One,
                mode: constraint::IndicatorMode::If,
                terms: vec![(payload, rng.range_i64(1, 2))],
                range: domain::Range::AtMost(rng.range_i64(-1, 2)),
            });
        }
        if bins.len() >= 2 && rng.coin(1, 2) {
            cardinalities.push(oracle::CardinalitySpec {
                vars: bins,
                sense: constraint::CardinalitySense::AtMost,
                rhs: 1,
            });
        }
        let objectives = (0..2)
            .map(|_| oracle::ObjectiveSpec {
                sense: objective::Sense::Minimize,
                terms: (0..n).map(|c| (c, rng.range_i64(-1, 2))).collect(),
                offset: 0,
                hold: oracle::HoldSpec::Exact,
            })
            .collect();
        oracle::SmallMilp {
            name: "carry".to_owned(),
            columns,
            rows,
            indicators,
            cardinalities,
            objectives,
            ties: Vec::new(),
        }
    }

    #[test]
    fn carried_cuts_keep_every_feasible_point_on_a_fixed_sweep() {
        let (mut lifted, mut lowered) = (0, 0);
        for seed in 0..600 {
            let spec = random_spec(&mut prng::SplitMix64::new(seed));
            let (up, down) = check_carry(&spec, seed);
            lifted += up;
            lowered += down;
        }
        assert!(lifted > 100, "sweep lifted only {lifted} cuts");
        assert!(lowered > 100, "sweep lowered only {lowered} cuts");
    }

    proptest! {
        #![proptest_config(milp_testkit::proptest_config(64))]
        #[test]
        fn carried_cuts_keep_every_feasible_point(seed in any::<u64>(), arch in 0_usize..6) {
            let _ = check_carry(&random_spec(&mut prng::SplitMix64::new(seed)), seed);
            let _ = check_carry(&mixed_spec(&mut prng::SplitMix64::new(seed)), seed);
            let archetype = diverse::DiverseArchetype::from_index(arch);
            let _ = check_carry(&diverse::build_diverse_spec(archetype, seed).0, seed);
        }
    }

    /// The run `x0 + x2` is merged into `x0` and fixed at its sum, which is not the value of `x0`.
    #[test]
    fn a_fixed_merged_run_is_not_folded_into_the_bound() {
        let int = |lower, upper| oracle::ColumnSpec {
            lower,
            upper,
            kind: column::Integrality::Integer,
        };
        let level = |terms| oracle::ObjectiveSpec {
            sense: objective::Sense::Minimize,
            terms,
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        };
        let spec = oracle::SmallMilp {
            name: "merged".to_owned(),
            columns: vec![int(-1, 0), int(1, 3), int(1, 3)],
            rows: vec![oracle::RowSpec {
                terms: vec![(0, 1), (1, 1)],
                range: domain::Range::AtLeast(1),
            }],
            indicators: Vec::new(),
            cardinalities: Vec::new(),
            objectives: vec![level(vec![(2, -1)]), level(vec![(0, 1), (1, 1), (2, 2)])],
            ties: Vec::new(),
        };
        let reduced = reduce(&spec.to_problem().expect("problem")).expect("reduced");
        assert!(
            reduced
                .records
                .iter()
                .any(|r| matches!(r, record::Record::ColumnsMerged { .. }))
        );
        assert!((0..64).any(|seed| check_carry(&spec, seed).1 > 0));
    }

    /// `min x` lets presolve fix `x = 0`, so the reduced cut `y <= 1` is wrong once `x = 1` counts.
    #[test]
    fn objective_based_reductions_refuse_the_lift() {
        let (x, y) = (column::Id::new(0), column::Id::new(1));
        let map = |fixing| {
            postsolve::Postsolve::from_map(
                postsolve::PostsolveMap {
                    orig_cols: 2,
                    reduced_cols: 1,
                    col_fates: vec![
                        postsolve::Fate::Fixed { value: 0, fixing },
                        postsolve::Fate::Kept(coord::PresolvedCol::new(0)),
                    ],
                    row_fates: Vec::new(),
                    reduced_to_orig: vec![y.into()],
                    substitutions: Vec::new(),
                    transforms: Vec::new(),
                    obj_offsets: Vec::new(),
                    runs: Vec::new(),
                },
                vec![record::Record::ColumnFixed {
                    column: x,
                    value: 0,
                    fixing,
                    witness: None,
                }],
            )
        };
        let mut src = pool::CutPool::with_capacity(4);
        let proof = cut_proof::CutProof::uncertified(validity::ValidityGuard::from_authorized(
            problem::Problem::default().validity(),
            false,
        ));
        let _ = src
            .insert(cut::Cut::new(cut::SeparatorSlot::Cglp, vec![(x, 1)], 1, proof).expect("cut"));

        let kept = super::lift(&src, &map(record::Fixing::Activity), 4, &mut test_clock());
        assert_eq!(
            kept.iter().next().map(|e| e.cut().terms().to_vec()),
            Some(vec![(y, 1)])
        );
        for fixing in [record::Fixing::Dual, record::Fixing::TrivialBlock] {
            assert!(super::lift(&src, &map(fixing), 4, &mut test_clock()).is_empty());
        }
    }

    /// Two original columns, the first fixed to `1` and the second kept.
    fn first_fixed_to_one() -> postsolve::Postsolve {
        let map = postsolve::PostsolveMap {
            orig_cols: 2,
            reduced_cols: 1,
            col_fates: vec![
                postsolve::Fate::Fixed {
                    value: 1,
                    fixing: record::Fixing::Activity,
                },
                postsolve::Fate::Kept(coord::PresolvedCol::new(0)),
            ],
            row_fates: Vec::new(),
            reduced_to_orig: vec![coord::OrigCol::new(1)],
            substitutions: Vec::new(),
            transforms: Vec::new(),
            obj_offsets: Vec::new(),
            runs: Vec::new(),
        };
        postsolve::Postsolve::from_map(map, Vec::new())
    }

    /// `2 x + 3 y <= upper` over the two original columns.
    fn sample_cut(upper: i64) -> cut::Cut {
        let proof = cut_proof::CutProof::uncertified(validity::ValidityGuard::from_authorized(
            problem::Problem::default().validity(),
            false,
        ));
        let terms = vec![(column::Id::new(0), 2), (column::Id::new(1), 3)];
        cut::Cut::new(cut::SeparatorSlot::Cglp, terms, upper, proof).expect("cut")
    }

    fn working_with(cuts: impl IntoIterator<Item = cut::Cut>) -> holds::LexWorkingClone {
        let prob = milp_testkit::test_model! {
            vars: { x: bin, y: bin },
            rows: [[(x, 1), (y, 1)] <= 1],
            obj: min [(x, 1)],
        };
        let mut working = holds::LexWorkingClone::new(prob, &policy::MipPolicy::default());
        for c in cuts {
            let _ = working.carried_cuts.insert(c).expect("insert");
        }
        working
    }

    const fn certified() -> cert_policy::CertificationPolicy {
        cert_policy::CertificationPolicy::from_mode(policy::CertifiedMode::Vipr)
    }

    /// Only a transition puts cuts in working space; other pools must not be read through `ps`,
    /// and lowering takes the pool out of working space again.
    #[test]
    fn only_working_space_cuts_enter_a_new_level() {
        let reducing = first_fixed_to_one();
        let identity = postsolve::Postsolve::identity();
        let lowered = (vec![(column::Id::new(0), 3)], 2);
        let same = (vec![(column::Id::new(0), 2), (column::Id::new(1), 3)], 4);
        let std_pol = cert_policy::CertificationPolicy::default();
        for (ps, in_working_space, cert_pol, expected) in [
            (&reducing, true, std_pol, Some(&lowered)),
            (&reducing, false, std_pol, None),
            (&reducing, true, certified(), None),
            (&identity, true, std_pol, Some(&same)),
            (&identity, false, std_pol, None),
            (&identity, true, certified(), None),
        ] {
            let mut working = working_with([sample_cut(4)]);
            working.cuts_in_working_space = in_working_space;
            super::lower_carried(&mut working, ps, cert_pol, 4, &mut test_clock());
            let got = working.carried_cuts.iter().next();
            assert_eq!(
                got.map(|e| (e.cut().terms().to_vec(), e.cut().upper()))
                    .as_ref(),
                expected
            );
            assert!(!working.cuts_in_working_space);
            // A second reduction must not reread the pool as working-space cuts.
            super::lower_carried(&mut working, ps, cert_pol, 4, &mut test_clock());
            assert!(working.carried_cuts.is_empty());
        }
    }

    #[test]
    fn a_full_pool_stops_the_remap_and_its_charge() {
        let ps = first_fixed_to_one();
        let working = working_with((2..12).map(sample_cut));
        let spent = |capacity| {
            let mut clk = test_clock();
            let out = super::lower(&working.carried_cuts, &ps, capacity, &mut clk);
            (out.len(), clk.spent_sub_ticks())
        };
        let (none, idle) = spent(0);
        let (some, part) = spent(3);
        let (all, full) = spent(64);
        assert_eq!((none, some, all), (0, 3, 10));
        assert!(0 < idle && idle < part && part < full);
    }

    #[test]
    fn every_postsolve_record_is_charged() {
        let row = constraint::Id::new(0);
        let with_records = |n| {
            postsolve::Postsolve::from_map(
                postsolve::PostsolveMap {
                    orig_cols: 1,
                    reduced_cols: 1,
                    col_fates: vec![postsolve::Fate::Kept(coord::PresolvedCol::new(0))],
                    row_fates: Vec::new(),
                    reduced_to_orig: vec![coord::OrigCol::new(0)],
                    substitutions: Vec::new(),
                    transforms: Vec::new(),
                    obj_offsets: Vec::new(),
                    runs: Vec::new(),
                },
                vec![record::Record::RowRemoved { row }; n],
            )
        };
        let empty = pool::CutPool::with_capacity(1);
        let spent = |n| {
            let mut clk = test_clock();
            let _ = super::lower(&empty, &with_records(n), 1, &mut clk);
            clk.spent_sub_ticks()
        };
        assert!(spent(1_000) > spent(10));
    }

    /// Root rounds must be able to re-offer a carried cut, yet ordinary purging must reclaim it.
    #[test]
    fn carried_cuts_are_offered_to_the_root_and_stay_purgeable() {
        let mut working = working_with((2..12).map(sample_cut));
        working.cuts_in_working_space = true;
        let std_pol = cert_policy::CertificationPolicy::default();
        let ps = first_fixed_to_one();
        super::lower_carried(&mut working, &ps, std_pol, 64, &mut test_clock());
        let cuts = &mut working.carried_cuts;
        assert!(cuts.iter().all(|e| !e.is_sticky()));
        let level = objective::LevelId::new(0);
        let (hits, _) = cuts.probe_violated_budgeted(&[100.0], level, None, 1e-4, 64, 1_000);
        assert_eq!(hits.len(), 10);

        assert_eq!(cuts.purge_oldest(4), 4);
        let _ = cuts.purge_dormant_to_nnz_cap(2, None, &std::collections::BTreeSet::new());
        assert_eq!(cuts.len(), 2);
        assert_eq!(cuts.age_and_purge_reusable(0), 2);
    }

    /// `2 x + 3 y <= 4` and `x + 3 y <= 3` both lower to `3 y <= 2` under `x = 1`.
    #[test]
    fn cuts_that_collapse_into_one_are_still_retired() {
        let proof = cut_proof::CutProof::uncertified(validity::ValidityGuard::from_authorized(
            problem::Problem::default().validity(),
            false,
        ));
        let terms = vec![(column::Id::new(0), 1), (column::Id::new(1), 3)];
        let twin = cut::Cut::new(cut::SeparatorSlot::Cglp, terms, 3, proof).expect("cut");
        let mut working = working_with([sample_cut(4), twin]);
        working.cuts_in_working_space = true;
        let std_pol = cert_policy::CertificationPolicy::default();
        let ps = first_fixed_to_one();
        super::lower_carried(&mut working, &ps, std_pol, 64, &mut test_clock());
        let below = working.carried_below;
        let mut cuts = working.carried_cuts;
        assert_eq!(cuts.len(), 1);
        assert!(cuts.iter().all(pool::PoolEntry::is_reusable));

        super::retire_unused(&mut cuts, below, &mut test_clock());
        assert!(cuts.is_empty());
    }

    #[test]
    fn only_carried_cuts_no_root_lp_loaded_are_retired() {
        let mut working = working_with((2..5).map(sample_cut));
        working.cuts_in_working_space = true;
        let std_pol = cert_policy::CertificationPolicy::default();
        let ps = first_fixed_to_one();
        super::lower_carried(&mut working, &ps, std_pol, 64, &mut test_clock());
        let below = working.carried_below;
        let mut cuts = working.carried_cuts;
        let refs: Vec<_> = cuts.iter().map(pool::PoolEntry::row_ref).collect();
        let [active, parked, unused] = refs[..] else {
            panic!("three cuts");
        };
        cuts.mark_active(active);
        cuts.mark_active(parked);
        cuts.mark_dormant(parked);
        // A native cut the root loaded once and dropped has the same activity as an unused one.
        let native = cuts.insert(sample_cut(40)).expect("native").row_ref;
        cuts.mark_active(native);
        cuts.mark_dormant(native);

        super::retire_unused(&mut cuts, 0, &mut test_clock());
        assert_eq!(cuts.len(), 4);
        super::retire_unused(&mut cuts, below, &mut test_clock());
        assert!(cuts.entry(unused).is_none());
        for kept in [active, parked, native] {
            assert!(cuts.entry(kept).is_some());
        }
    }
}
