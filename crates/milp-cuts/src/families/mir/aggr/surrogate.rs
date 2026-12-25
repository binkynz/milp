//! Surrogate capacity rows: switched capacity rows summed and cancelled against covering rows.
//!
//! Capacity rows `sum_j w_ij x_ij <= C_i y_i` over disjoint loads are summed, and each covering
//! row `sum_i x_ij >= 1` is added with the largest weight that keeps its loads non-negative. Equal
//! weights cancel and leave the switching row `sum_i C_i y_i >= sum_j w_j`, which no single
//! capacity row implies and which the cover and rounding families then strengthen.
//!
//! # References
//!
//! - Karen Aardal, Yves Pochet, Laurence A. Wolsey (1995). Capacitated facility location: valid
//!   inequalities and facets. Mathematics of Operations Research 20(3):562-582.

use std::collections::BTreeMap;

use milp_core::problem::column;
use milp_core::util;

use super::chain;
use crate::{control as scheduler, env as separate, exact};

type WeightedBase<'a> = (i128, &'a separate::BaseInequality);

/// Capacity and covering rows found in one sweep over the base inequalities.
struct SurrogateRows<'a> {
    capacity: Vec<&'a separate::BaseInequality>,
    covers: Vec<&'a separate::BaseInequality>,
}

/// Capacity rows with pairwise disjoint loads.
struct Layer<'a> {
    rows: Vec<&'a separate::BaseInequality>,
    /// By column slot, the position in `rows` of the row loading the column and the load weight
    /// not yet cancelled.
    loads: Vec<Option<(usize, i128)>>,
    /// Rows sharing a load with an earlier row of this layer.
    rest: Vec<&'a separate::BaseInequality>,
}

/// Collects one surrogate row per group of disjoint capacity rows linked by covering rows.
///
/// Every surrogate is a non-negative integer combination of rows in `bases`, so its row premises
/// alone prove it.
pub(super) fn collect_surrogate_bases(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
    work: &mut u64,
    budget: u64,
) -> chain::ConservationChainResult {
    let mut out = chain::ConservationChainResult {
        bases: Vec::new(),
        presence: None,
        placement: chain::Placement::Ahead,
    };
    let Some(found) = classify_rows(env, bases, work, budget) else {
        return out;
    };
    if found.covers.is_empty() {
        out.presence = Some(scheduler::ConservationPresence::Absent);
        return out;
    }
    let mut rest = found.capacity;
    // Each further layer must be paid for by a group found in the one before it.
    while rest.len() >= 2 {
        let Some(mut layer) = build_layer(env, &rest, work, budget) else {
            return out;
        };
        let Some(groups) = cancel_loads(env, &mut layer, &found.covers, work, budget) else {
            return out;
        };
        if groups.is_empty() {
            break;
        }
        out.presence = Some(scheduler::ConservationPresence::Present);
        for members in &groups {
            if *work >= budget || env.is_cancelled() {
                return out;
            }
            out.bases.extend(combine(env, members, work));
        }
        rest = layer.rest;
    }
    if out.presence.is_none() {
        out.presence = Some(scheduler::ConservationPresence::Absent);
    }

    out
}

fn sweep_ops(base: &separate::BaseInequality) -> u64 {
    util::sat_u64(base.derivation.len().div_ceil(4).max(1))
}

fn classify_rows<'a>(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'a>,
    work: &mut u64,
    budget: u64,
) -> Option<SurrogateRows<'a>> {
    let mut found = SurrogateRows {
        capacity: Vec::new(),
        covers: Vec::new(),
    };
    for base in bases {
        if *work >= budget || env.is_cancelled() {
            return None;
        }
        *work = work.saturating_add(sweep_ops(base));
        let mut loads = 0_usize;
        let mut is_switched = false;
        let mut is_nonnegative = true;
        for (col, coeff) in base.derivation.terms() {
            if coeff > 0 {
                loads = loads.saturating_add(1);
            } else {
                is_switched |= is_capacity_switch(env, col, coeff);
            }
            is_nonnegative &= env
                .relaxation
                .col_sides
                .get(col.slot())
                .and_then(|sides| sides.exact_lower())
                .is_some_and(|lo| lo >= 0);
        }
        if !is_nonnegative {
            continue;
        }
        if loads == 0 && base.derivation.upper() < 0 {
            found.covers.push(base);
        } else if loads >= 2 && is_switched {
            found.capacity.push(base);
        }
    }

    Some(found)
}

// A unit coefficient on a binary leaves nothing to round, so it does not count as a capacity.
fn is_capacity_switch(env: &separate::SeparationEnv<'_>, col: column::Id, coeff: i128) -> bool {
    !env.vubs().entries_of(col).is_empty()
        || (coeff < -1
            && separate::is_binary_column(env.model.problem, env.relaxation.col_sides, col))
}

fn build_layer<'a>(
    env: &separate::SeparationEnv<'_>,
    rows: &[&'a separate::BaseInequality],
    work: &mut u64,
    budget: u64,
) -> Option<Layer<'a>> {
    let columns = env.model.problem.columns().len();
    *work = work.saturating_add(util::sat_u64(columns.div_ceil(8)));
    let mut layer = Layer {
        rows: Vec::new(),
        loads: vec![None; columns],
        rest: Vec::new(),
    };
    for &base in rows {
        if *work >= budget || env.is_cancelled() {
            return None;
        }
        *work = work.saturating_add(sweep_ops(base));
        let is_disjoint = positive_terms(base)
            .all(|(col, _)| layer.loads.get(col.slot()).is_some_and(Option::is_none));
        if !is_disjoint {
            layer.rest.push(base);
            continue;
        }
        let row = layer.rows.len();
        for (col, coeff) in positive_terms(base) {
            if let Some(slot) = layer.loads.get_mut(col.slot()) {
                *slot = Some((row, coeff));
            }
        }
        layer.rows.push(base);
    }

    Some(layer)
}

fn positive_terms(
    base: &separate::BaseInequality,
) -> impl Iterator<Item = (column::Id, i128)> + '_ {
    base.derivation.terms().filter(|&(_, coeff)| coeff > 0)
}

// Cancels loads against every covering row that fits inside them and returns the weighted rows of
// each group of at least two capacity rows linked by those covering rows, or `None` once the
// budget is spent.
fn cancel_loads<'a>(
    env: &separate::SeparationEnv<'_>,
    layer: &mut Layer<'a>,
    covers: &[&'a separate::BaseInequality],
    work: &mut u64,
    budget: u64,
) -> Option<Vec<Vec<WeightedBase<'a>>>> {
    let mut parent: Vec<usize> = (0..layer.rows.len()).collect();
    let mut used: Vec<(usize, WeightedBase<'a>)> = Vec::new();
    for &cover in covers {
        if *work >= budget || env.is_cancelled() {
            return None;
        }
        *work = work.saturating_add(sweep_ops(cover));
        // Zero as soon as one covered column is not a load of this layer.
        let mult = cover
            .derivation
            .terms()
            .map(|(col, coeff)| {
                let left = layer.loads.get(col.slot()).copied().flatten();
                left.map_or(0, |(_, left)| left / coeff.saturating_abs().max(1))
            })
            .min()
            .unwrap_or(0);
        if mult <= 0 {
            continue;
        }
        let mut home: Option<usize> = None;
        for (col, coeff) in cover.derivation.terms() {
            let Some((row, left)) = layer.loads.get_mut(col.slot()).and_then(Option::as_mut) else {
                continue;
            };
            *left = left.saturating_add(coeff.saturating_mul(mult));
            let root = find_root(&mut parent, *row);
            let joined = home.map_or(root, |prev| prev.min(root));
            for node in home.into_iter().chain([root]) {
                if let Some(slot) = parent.get_mut(node) {
                    *slot = joined;
                }
            }
            home = Some(joined);
        }
        if let Some(row) = home {
            used.push((row, (mult, cover)));
        }
    }

    let mut groups: BTreeMap<usize, (usize, Vec<WeightedBase<'a>>)> = BTreeMap::new();
    for (row, &base) in layer.rows.iter().enumerate() {
        let group = groups.entry(find_root(&mut parent, row)).or_default();
        group.0 = group.0.saturating_add(1);
        group.1.push((1, base));
    }
    for (row, member) in used {
        let group = groups.entry(find_root(&mut parent, row)).or_default();
        group.1.push(member);
    }

    Some(
        groups
            .into_values()
            .filter_map(|(capacity_rows, members)| (capacity_rows >= 2).then_some(members))
            .collect(),
    )
}

fn find_root(parent: &mut [usize], mut node: usize) -> usize {
    while let Some(up) = parent.get(node).copied()
        && up != node
    {
        let above = parent.get(up).copied().unwrap_or(up);
        if let Some(slot) = parent.get_mut(node) {
            *slot = above;
        }
        node = above;
    }

    node
}

fn combine(
    env: &separate::SeparationEnv<'_>,
    members: &[WeightedBase<'_>],
    work: &mut u64,
) -> Option<separate::BaseInequality> {
    let mut terms = Vec::new();
    let mut rows = Vec::with_capacity(members.len());
    let mut upper = 0_i128;
    let mut validity = members.first()?.1.validity;
    for &(mult, base) in members {
        validity = separate::join_validity(validity, base.validity, env.scope.lineage)?;
        upper = upper.checked_add(base.derivation.upper().checked_mul(mult)?)?;
        for (col, coeff) in base.derivation.terms() {
            terms.push((col, coeff.checked_mul(mult)?));
        }
        for &(premise, weight) in &base.rows {
            rows.push((premise, weight.checked_mul(mult)?));
        }
    }
    *work = work.saturating_add(exact::merge_ops(terms.len()));
    let derivation = exact::Derivation::raw_exact(terms, upper)?;
    let mut activity = 0.0_f64;
    let mut largest = 0_i128;
    for (col, coeff) in derivation.terms() {
        activity += (coeff as f64) * env.relaxation.value(col);
        largest = largest.max(coeff.checked_abs()?);
    }
    // Rounding with divisor `d` cannot cut off a point whose slack reaches `d`, and no useful
    // divisor exceeds the largest coefficient.
    let slack = (derivation.upper() as f64) - activity;
    let is_useful = derivation.len() >= 2
        && largest <= super::MAX_CHAIN_COEFF
        && upper.checked_abs()? <= super::MAX_CHAIN_COEFF
        && slack < (largest as f64);

    is_useful.then(|| separate::BaseInequality::new(derivation, rows, validity))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use proptest::prelude::*;

    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::{clock, domain, problem};
    use milp_model::kernel::{cut, cut_proof, model, structure};
    use milp_model::policy;

    use crate::control as scheduler;
    use crate::control::round;
    use crate::families::mir::aggr::chain;
    use crate::{env as separate, exact, pool, settings};

    const BUDGET: u64 = 100_000;

    fn at<T: Copy>(items: &[T], idx: usize) -> T {
        *items.get(idx).expect("index in range")
    }

    /// Sites with capacities `caps` serving customers whose load at site `i` is `loads[j][i]`.
    /// Columns are the switches followed by the assignments, customer by customer.
    #[derive(Debug)]
    struct Facility {
        caps: Vec<i64>,
        loads: Vec<Vec<i64>>,
    }

    impl Facility {
        fn problem(&self) -> problem::Problem {
            let mut b = builder::Builder::new();
            let ys: Vec<_> = self
                .caps
                .iter()
                .map(|_| b.add_binary().expect("switch"))
                .collect();
            let xs: Vec<Vec<_>> = self
                .loads
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|_| b.add_continuous(0, 1).expect("assignment"))
                        .collect()
                })
                .collect();
            let mut tag = 0_u32;
            let mut origin = || {
                tag += 1;
                constraint::Origin::Model(constraint::Tag::new(tag))
            };
            for cols in &xs {
                let terms = cols.iter().map(|&x| (x, 1)).collect();
                b.add_linear_domain(terms, domain::Range::Equal(1), origin())
                    .expect("cover");
            }
            for (i, (&y, &cap)) in ys.iter().zip(&self.caps).enumerate() {
                let mut terms: Vec<_> = xs
                    .iter()
                    .zip(&self.loads)
                    .map(|(cols, row)| (at(cols, i), at(row, i)))
                    .collect();
                terms.push((y, -cap));
                b.add_linear_domain(terms, domain::Range::AtMost(0), origin())
                    .expect("capacity");
            }
            b.add_level(
                objective::Sense::Minimize,
                ys.iter().map(|&y| (y, 1)),
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("objective");

            b.build().expect("problem")
        }

        // Every assignment of customers to single sites with every switch vector that carries it.
        fn feasible_points(&self) -> Vec<Vec<i128>> {
            let sites = self.caps.len();
            let customers = self.loads.len();
            let mut points = Vec::new();
            for code in 0..sites.pow(u32::try_from(customers).expect("small")) {
                let picks: Vec<usize> = (0..customers)
                    .map(|j| code / sites.pow(u32::try_from(j).expect("small")) % sites)
                    .collect();
                for open in 0..1_usize << sites {
                    let fits = (0..sites).all(|i| {
                        let load: i64 = picks
                            .iter()
                            .zip(&self.loads)
                            .filter(|&(&site, _)| site == i)
                            .map(|(_, row)| at(row, i))
                            .sum();
                        load <= if open >> i & 1 == 1 {
                            at(&self.caps, i)
                        } else {
                            0
                        }
                    });
                    if fits {
                        let switches = (0..sites).map(|i| i128::from(open >> i & 1 == 1));
                        let served = picks
                            .iter()
                            .flat_map(|&site| (0..sites).map(move |i| i128::from(i == site)));
                        points.push(switches.chain(served).collect());
                    }
                }
            }

            points
        }

        // Splits every customer evenly and opens each switch just enough to carry its load.
        fn even_split_point(&self) -> Vec<f64> {
            let share = 1.0 / (self.caps.len() as f64);
            let mut point: Vec<f64> = self
                .caps
                .iter()
                .enumerate()
                .map(|(i, &cap)| {
                    let load: i64 = self.loads.iter().map(|row| at(row, i)).sum();
                    (load as f64) * share / (cap as f64)
                })
                .collect();
            point.extend(self.loads.iter().flatten().map(|_| share));

            point
        }
    }

    fn collect(
        prob: &problem::Problem,
        point: &[f64],
        budget: u64,
    ) -> (chain::ConservationChainResult, u64) {
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(prob);
        let row_sides = exact::read_row_bound_sides(prob);
        let bases = separate::collect_base_inequalities(prob, &row_sides, prob.validity());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let mut work = 0_u64;
        let found = super::collect_surrogate_bases(
            &env,
            separate::BaseSlices::new(&bases),
            &mut work,
            budget,
        );

        (found, work)
    }

    // Rebuilds `base` from its row premises alone.
    fn recombine(
        prob: &problem::Problem,
        base: &separate::BaseInequality,
    ) -> (Vec<(column::Id, i128)>, i128) {
        let mut terms: BTreeMap<column::Id, i128> = BTreeMap::new();
        let mut upper = 0_i128;
        for &(premise, weight) in &base.rows {
            assert!(weight > 0);
            let cut_proof::RowPremise::Problem {
                constraint,
                side,
                divisor: 1,
                value,
            } = premise
            else {
                unreachable!("unexpected premise {premise:?}");
            };
            let signed = match side {
                domain::Side::Upper => weight,
                domain::Side::Lower => -weight,
            };
            let row = prob.constraints().get(constraint).expect("row");
            for &(col, coeff) in row.as_linear().expect("linear").terms() {
                *terms.entry(col).or_insert(0) += signed * i128::from(coeff);
            }
            upper += signed * i128::from(value);
        }
        terms.retain(|_, coeff| *coeff != 0);

        (terms.into_iter().collect(), upper)
    }

    fn uniform(caps: &[i64], demands: &[i64]) -> Facility {
        Facility {
            caps: caps.to_vec(),
            loads: demands.iter().map(|&d| vec![d; caps.len()]).collect(),
        }
    }

    #[test]
    fn equal_loads_cancel_into_a_pure_switching_row() {
        let facility = uniform(&[10, 9, 7], &[5, 4, 3, 2]);
        let prob = facility.problem();
        let (found, work) = collect(&prob, &facility.even_split_point(), BUDGET);
        assert_eq!(
            found.presence,
            Some(scheduler::ConservationPresence::Present)
        );
        let [base] = found.bases.as_slice() else {
            unreachable!("expected one surrogate: {:?}", found.bases);
        };
        let switches: Vec<_> = [(0, -10), (1, -9), (2, -7)]
            .map(|(slot, coeff)| (column::Id::new(slot), coeff))
            .to_vec();
        assert_eq!(base.derivation.terms().collect::<Vec<_>>(), switches);
        assert_eq!(base.derivation.upper(), -14);
        assert_eq!(recombine(&prob, base), (switches, -14));
        assert!(work > 0);
    }

    #[test]
    fn missing_structure_is_absent_but_a_spent_budget_is_unknown() {
        let linked = uniform(&[10, 9, 7], &[5, 4, 3, 2]);
        let point = linked.even_split_point();
        let (full, full_work) = collect(&linked.problem(), &point, BUDGET);
        assert!(!full.bases.is_empty());
        for budget in 0..full_work {
            let (cut_short, _) = collect(&linked.problem(), &point, budget);
            assert_ne!(
                cut_short.presence,
                Some(scheduler::ConservationPresence::Absent),
                "budget {budget} of {full_work}"
            );
            assert!(full.bases.starts_with(&cut_short.bases));
        }

        let single = uniform(&[14], &[5, 4, 3, 2]);
        let (found, _) = collect(&single.problem(), &single.even_split_point(), BUDGET);
        assert!(found.bases.is_empty());
        assert_eq!(
            found.presence,
            Some(scheduler::ConservationPresence::Absent)
        );
    }

    #[test]
    fn loose_surrogate_is_dropped_without_hiding_the_structure() {
        let facility = uniform(&[10, 9, 7], &[5, 4, 3, 2]);
        let mut point = facility.even_split_point();
        for switch in point.iter_mut().take(3) {
            *switch = 1.0;
        }
        let (found, _) = collect(&facility.problem(), &point, BUDGET);
        assert!(found.bases.is_empty());
        assert_eq!(
            found.presence,
            Some(scheduler::ConservationPresence::Present)
        );
    }

    #[test]
    fn surrogate_feeds_a_certified_cut_no_single_row_gives() {
        let facility = uniform(&[10, 10, 10, 10], &[7, 6, 5, 4, 3]);
        let prob = facility.problem();
        // Demand 25 needs three sites; the relaxation opens 2.5.
        let point = facility.even_split_point();
        let km = model::Model::from_problem(&prob).expect("model");
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let mut pol = policy::CutsPolicy::default();
        pol.family_bits = settings::FamilyMask::new(0)
            .with(cut::SeparatorSlot::Mir)
            .with(cut::SeparatorSlot::Knapsack)
            .bits();
        let mut cut_pool = pool::CutPool::with_capacity(64);
        let input = round::CutRoundInput::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            scheduler::RoundBudget::new(
                32,
                1_024,
                clock::DetClock::work_units_to_sub_ticks(16_384),
            ),
            settings::CutSettings::from_policy(pol),
        )
        .with_certified(policy::CertifiedMode::Vipr);
        let out = round::CutRound::new(pol).run(input, &[], None, &mut cut_pool, &mut det);

        let switches: Vec<_> = (0..4).map(|slot| (column::Id::new(slot), -1)).collect();
        assert!(
            out.accepted
                .iter()
                .any(|c| c.terms() == switches && c.upper() == -3),
            "expected at least three open sites: {:?}",
            out.accepted
        );
        for witness in facility.feasible_points() {
            for c in &out.accepted {
                assert!(c.satisfies_exact(&witness), "{c:?} cuts off {witness:?}");
            }
        }
    }

    fn arb_facility() -> impl Strategy<Value = Facility> {
        (2_usize..=3, 1_usize..=4).prop_flat_map(|(sites, customers)| {
            (
                prop::collection::vec(2_i64..=20, sites),
                prop::collection::vec(prop::collection::vec(1_i64..=9, sites), customers),
            )
                .prop_map(|(caps, loads)| Facility { caps, loads })
        })
    }

    proptest! {
        #![proptest_config(milp_testkit::proptest_config(128))]

        #[test]
        fn surrogates_are_exact_row_combinations_valid_at_every_feasible_point(
            facility in arb_facility(),
        ) {
            let prob = facility.problem();
            let (found, _) = collect(&prob, &facility.even_split_point(), BUDGET);
            let witnesses = facility.feasible_points();
            for base in &found.bases {
                let terms: Vec<_> = base.derivation.terms().collect();
                prop_assert_eq!(recombine(&prob, base), (terms.clone(), base.derivation.upper()));
                for witness in &witnesses {
                    let activity: i128 =
                        terms.iter().map(|&(col, coeff)| coeff * at(witness, col.slot())).sum();
                    prop_assert!(activity <= base.derivation.upper());
                }
            }
        }
    }
}
