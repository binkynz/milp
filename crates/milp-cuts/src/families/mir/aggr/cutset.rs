//! Node-set bases: flow-balance equalities summed over connected node sets.
//!
//! Each set starts at one balance equality with a nonzero right-hand side and grows by contracting
//! the boundary arc furthest from its bounds. An arc strictly between its bounds weakens every
//! rounding of the set, while an arc at its variable upper bound supplies the violation and stays
//! on the boundary.
//!
//! # References
//!
//! - Tony J. Van Roy, Laurence A. Wolsey (1987). Solving mixed integer programming problems using
//!   automatic reformulation. Operations Research 35(1):45-57.
//! - Francisco Ortega, Laurence A. Wolsey (2003). A branch-and-cut algorithm for the
//!   single-commodity, uncapacitated, fixed-charge network flow problem. Networks 41(3):143-158.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use milp_core::problem::column;
use milp_core::util;
use milp_exact::integer;

use super::chain;
use crate::{control as scheduler, env as separate, exact};

/// Fewest boundary arcs with a variable upper bound worth separating over.
const MIN_BOUNDED_ARCS: usize = 2;

/// Relaxation state of one arc column.
struct Arc {
    /// Distance to the nearer bound at the relaxation point, relative to capacity.
    slack: f64,
    has_variable_bound: bool,
}

struct Network<'a> {
    bases: separate::BaseSlices<'a>,
    index: &'a chain::EqualityIndex,
    arcs: BTreeMap<column::Id, Arc>,
}

/// Exact combination of balance equalities, kept in upper form.
struct NodeSet {
    /// Signed multiplier of each member equality.
    members: BTreeMap<usize, i128>,
    terms: BTreeMap<column::Id, i128>,
    upper: i128,
}

/// Collects both directions of every distinct node-set equality, smaller sets first.
///
/// Every set grows by one node per pass, so a smaller budget yields a prefix of the same rows.
pub(super) fn collect_cutset_bases(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
    index: &chain::EqualityIndex,
    work: &mut u64,
    budget: u64,
) -> chain::ConservationChainResult {
    let mut out = chain::ConservationChainResult {
        bases: Vec::new(),
        presence: None,
        placement: chain::Placement::Ahead,
    };
    if !index.cont_occ.values().any(|ends| ends.len() >= 2) {
        out.presence = Some(scheduler::ConservationPresence::Absent);
        return out;
    }
    if *work >= budget || env.is_cancelled() {
        return out;
    }
    *work = work.saturating_add(sweep_ops(index.cont_occ.len()));
    let network = Network {
        bases,
        index,
        arcs: index
            .cont_occ
            .keys()
            .map(|&col| (col, Arc::at_point(env, col)))
            .collect(),
    };
    let bounded = network.arcs.values().filter(|arc| arc.has_variable_bound);
    if bounded.count() < MIN_BOUNDED_ARCS {
        out.presence = Some(scheduler::ConservationPresence::Absent);
        return out;
    }
    out.presence = Some(scheduler::ConservationPresence::Present);

    let mut queue = network.seeds(work);
    let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();
    while let Some(set) = queue.pop_front() {
        if *work >= budget || env.is_cancelled() {
            break;
        }
        let Some(grown) = network.grow(set, work) else {
            continue;
        };
        // With unit arcs a set has one equality however it was reached, so follow it only once.
        if !seen.insert(grown.members.keys().copied().collect()) {
            continue;
        }
        network.emit(env, &grown, work, &mut out.bases);
        queue.push_back(grown);
    }
    if !out.bases.is_empty() {
        out.placement = chain::Placement::Behind;
    }

    out
}

fn sweep_ops(len: usize) -> u64 {
    util::sat_u64(len.div_ceil(4).max(1))
}

impl<'a> Network<'a> {
    // Tight equalities with a shared arc and a nonzero right-hand side, largest magnitude first.
    fn seeds(&self, work: &mut u64) -> VecDeque<NodeSet> {
        let mut linked = vec![false; self.index.pairs.len()];
        for ends in self.index.cont_occ.values().filter(|ends| ends.len() >= 2) {
            for end in ends {
                if let Some(slot) = linked.get_mut(end.eq_idx) {
                    *slot = true;
                }
            }
        }
        let mut order: Vec<(u128, usize)> = linked
            .iter()
            .enumerate()
            .filter(|&(eq_idx, &is_linked)| is_linked && self.is_tight(eq_idx))
            .filter_map(|(eq_idx, _)| {
                let size = self.row(eq_idx)?.upper().unsigned_abs();
                (size > 0).then_some((size, eq_idx))
            })
            .collect();
        order.sort_by(|l, r| r.0.cmp(&l.0).then_with(|| l.1.cmp(&r.1)));
        *work = work.saturating_add(sweep_ops(self.arcs.len().saturating_add(order.len())));

        order
            .into_iter()
            .filter_map(|(_, eq_idx)| {
                let row = self.row(eq_idx)?;
                Some(NodeSet {
                    members: BTreeMap::from([(eq_idx, 1)]),
                    terms: row.terms().collect(),
                    upper: row.upper(),
                })
            })
            .collect()
    }

    fn row(&self, eq_idx: usize) -> Option<&'a exact::Derivation> {
        let pair = self.index.pairs.get(eq_idx)?;

        self.bases.get(pair.upper_idx).map(|base| &base.derivation)
    }

    fn is_tight(&self, eq_idx: usize) -> bool {
        self.index.tight.get(eq_idx) == Some(&chain::RowTightness::Tight)
    }

    // Contracts the boundary arc with the largest slack, or returns `None` when no arc between two
    // bounds leaves the set or a coefficient would pass the exact limits.
    fn grow(&self, set: NodeSet, work: &mut u64) -> Option<NodeSet> {
        *work = work.saturating_add(sweep_ops(set.terms.len()));
        let mut best: Option<(f64, i128, usize, i128)> = None;
        for (col, &coeff) in &set.terms {
            let Some(arc) = self.arcs.get(col) else {
                continue;
            };
            if !arc.slack.is_finite()
                || arc.slack <= super::TIGHT_SLACK
                || best.is_some_and(|(slack, ..)| !arc.slack.total_cmp(&slack).is_gt())
            {
                continue;
            }
            let outside = self.index.cont_occ.get(col).and_then(|ends| {
                ends.iter()
                    .find(|end| !set.members.contains_key(&end.eq_idx) && self.is_tight(end.eq_idx))
            });
            if let Some(end) = outside {
                best = Some((arc.slack, coeff, end.eq_idx, end.coeff_in_upper));
            }
        }
        let (_, coeff, eq_idx, other) = best?;
        let row = self.row(eq_idx)?;
        *work = work.saturating_add(sweep_ops(row.len()));

        let gcd = i128::try_from(integer::gcd_u128(
            coeff.unsigned_abs(),
            other.unsigned_abs(),
        ))
        .ok()
        .filter(|&g| g > 0)?;
        let keep = other.checked_abs()? / gcd;
        let magnitude = coeff.checked_abs()? / gcd;
        if keep > super::MAX_STEP_MULT || magnitude > super::MAX_STEP_MULT {
            return None;
        }
        let add = if (coeff > 0) == (other > 0) {
            magnitude.checked_neg()?
        } else {
            magnitude
        };
        let NodeSet {
            mut members,
            mut terms,
            mut upper,
        } = set;
        if keep != 1 {
            *work = work.saturating_add(sweep_ops(terms.len().saturating_add(members.len())));
            for value in terms.values_mut().chain(members.values_mut()) {
                *value = bounded(value.checked_mul(keep)?)?;
            }
            upper = upper.checked_mul(keep)?;
        }
        for (col, value) in row.terms() {
            let slot = terms.entry(col).or_insert(0);
            *slot = bounded(slot.checked_add(value.checked_mul(add)?)?)?;
            if *slot == 0 {
                terms.remove(&col);
            }
        }
        members.insert(eq_idx, add);
        upper = bounded(upper.checked_add(row.upper().checked_mul(add)?)?)?;

        Some(NodeSet {
            members,
            terms,
            upper,
        })
    }

    fn emit(
        &self,
        env: &separate::SeparationEnv<'_>,
        set: &NodeSet,
        work: &mut u64,
        out: &mut Vec<separate::BaseInequality>,
    ) {
        let bounded_arcs = set
            .terms
            .keys()
            .filter_map(|col| self.arcs.get(col))
            .filter(|arc| arc.has_variable_bound);
        if bounded_arcs.count() < MIN_BOUNDED_ARCS {
            return;
        }
        let sizes = set.terms.values().map(|coeff| coeff.unsigned_abs());
        let spread = sizes.clone().max().zip(sizes.min());
        if spread.is_none_or(|(max, min)| max / min.max(1) > super::MAX_CONSERVATION_DYNAMISM) {
            return;
        }
        for sign in [1_i128, -1] {
            *work =
                work.saturating_add(sweep_ops(set.terms.len().saturating_add(set.members.len())));
            out.extend(self.directed(env, set, sign));
        }
    }

    // One direction of the node-set equality as a non-negative combination of base inequalities.
    fn directed(
        &self,
        env: &separate::SeparationEnv<'_>,
        set: &NodeSet,
        sign: i128,
    ) -> Option<separate::BaseInequality> {
        let mut rows = Vec::with_capacity(set.members.len());
        let mut validity = None;
        for (&eq_idx, &mult) in &set.members {
            let pair = self.index.pairs.get(eq_idx)?;
            let signed = mult.checked_mul(sign)?;
            let base = self.bases.get(if signed > 0 {
                pair.upper_idx
            } else {
                pair.lower_idx
            })?;
            validity = Some(match validity {
                Some(joined) => separate::join_validity(joined, base.validity, env.scope.lineage)?,
                None => base.validity,
            });
            for &(premise, weight) in &base.rows {
                rows.push((premise, weight.checked_mul(signed.checked_abs()?)?));
            }
        }
        let terms: Option<Vec<_>> = set
            .terms
            .iter()
            .map(|(&col, coeff)| Some((col, coeff.checked_mul(sign)?)))
            .collect();
        let derivation = exact::Derivation::raw_exact(terms?, set.upper.checked_mul(sign)?)?;

        Some(separate::BaseInequality::new(derivation, rows, validity?))
    }
}

impl Arc {
    fn at_point(env: &separate::SeparationEnv<'_>, col: column::Id) -> Self {
        let value = env.relaxation.value(col);
        let sides = env.relaxation.col_sides.get(col.slot());
        let lower = sides.and_then(|sides| sides.exact_lower());
        let upper = sides.and_then(|sides| sides.exact_upper());
        let vubs = crate::vub::ranked_vubs_of_col(
            env.vubs(),
            col,
            env.relaxation.point,
            env.scope.level,
            env.scope.lineage,
        );
        let from_lower = lower.map_or(f64::INFINITY, |lo| value - (lo as f64));
        let to_upper = upper.map_or(f64::INFINITY, |hi| (hi as f64) - value);
        let (to_bound, capacity) = match vubs.first() {
            Some(vub) => {
                let switch = env.relaxation.value(vub.binary);
                let limit = (vub.factor as f64) * switch + (vub.offset as f64);
                (
                    to_upper.min(limit - value),
                    vub.factor.unsigned_abs() as f64,
                )
            }
            None => (to_upper, from_lower + to_upper),
        };
        // An arc without an upper bound has no capacity to scale by.
        let scale = if capacity.is_finite() {
            capacity.max(1.0)
        } else {
            1.0
        };

        Self {
            slack: from_lower.min(to_bound) / scale,
            has_variable_bound: !vubs.is_empty(),
        }
    }
}

fn bounded(value: i128) -> Option<i128> {
    (value.unsigned_abs() <= super::MAX_CHAIN_COEFF.unsigned_abs()).then_some(value)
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
    use crate::families::mir;
    use crate::families::mir::aggr::chain;
    use crate::{env as separate, exact, pool, settings};

    const BUDGET: u64 = 100_000;

    fn at<T: Copy>(items: &[T], idx: usize) -> T {
        *items.get(idx).expect("index in range")
    }

    /// Arc `x <= cap * y` leaving `tail` with coefficient `-tail.1` and entering `head` with
    /// coefficient `head.1`; a missing end lies outside the network.
    #[derive(Clone, Copy, Debug)]
    struct ArcSpec {
        tail: Option<(usize, i64)>,
        head: Option<(usize, i64)>,
        cap: i64,
        flow: i64,
        /// Relaxation value of the switch.
        open: f64,
    }

    impl ArcSpec {
        // Open just enough for its flow, so it sits at its variable upper bound.
        fn tight(tail: Option<usize>, head: Option<usize>, cap: i64, flow: i64) -> Self {
            Self {
                tail: tail.map(|node| (node, 1)),
                head: head.map(|node| (node, 1)),
                cap,
                flow,
                open: (flow as f64) / (cap as f64),
            }
        }

        fn open(self) -> Self {
            Self { open: 1.0, ..self }
        }
    }

    /// Columns are the switches followed by the flows, arc by arc. The given flows balance.
    #[derive(Clone, Debug)]
    struct Net {
        nodes: usize,
        /// Whether the rows `x <= cap * y` are present.
        is_switched: bool,
        arcs: Vec<ArcSpec>,
    }

    impl Net {
        // Coefficient of every arc at `node`.
        fn incidence(&self, node: usize) -> Vec<(usize, i64)> {
            self.arcs
                .iter()
                .enumerate()
                .map(|(idx, arc)| {
                    let entering = arc.head.filter(|end| end.0 == node).map_or(0, |end| end.1);
                    let leaving = arc.tail.filter(|end| end.0 == node).map_or(0, |end| end.1);
                    (idx, entering - leaving)
                })
                .filter(|&(_, coeff)| coeff != 0)
                .collect()
        }

        fn demand(&self, node: usize) -> i64 {
            self.incidence(node)
                .iter()
                .map(|&(idx, coeff)| coeff * at(&self.arcs, idx).flow)
                .sum()
        }

        fn problem(&self) -> problem::Problem {
            let mut b = builder::Builder::new();
            let ys: Vec<_> = self
                .arcs
                .iter()
                .map(|_| b.add_binary().expect("switch"))
                .collect();
            let xs: Vec<_> = self
                .arcs
                .iter()
                .map(|arc| b.add_continuous(0, arc.cap).expect("flow"))
                .collect();
            let mut tag = 0_u32;
            let mut origin = || {
                tag += 1;
                constraint::Origin::Model(constraint::Tag::new(tag))
            };
            for node in 0..self.nodes {
                let terms: Vec<_> = self
                    .incidence(node)
                    .iter()
                    .map(|&(idx, coeff)| (at(&xs, idx), coeff))
                    .collect();
                if !terms.is_empty() {
                    b.add_linear_domain(terms, domain::Range::Equal(self.demand(node)), origin())
                        .expect("balance");
                }
            }
            let switched = self.arcs.iter().filter(|_| self.is_switched);
            for ((&x, &y), arc) in xs.iter().zip(&ys).zip(switched) {
                b.add_linear_domain(
                    vec![(x, 1), (y, -arc.cap)],
                    domain::Range::AtMost(0),
                    origin(),
                )
                .expect("switch");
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

        fn point(&self) -> Vec<f64> {
            let switches = self.arcs.iter().map(|arc| arc.open);
            switches
                .chain(self.arcs.iter().map(|arc| arc.flow as f64))
                .collect()
        }

        // Every integral flow that balances, with every switch vector that carries it.
        fn feasible_points(&self) -> Vec<Vec<i128>> {
            // One state per arc: closed, or open with a flow from zero to capacity.
            let mut points: Vec<Vec<(i64, i64)>> = vec![Vec::new()];
            for arc in &self.arcs {
                let states: Vec<_> = std::iter::once((0, 0))
                    .chain((0..=arc.cap).map(|flow| (1, flow)))
                    .collect();
                points = points
                    .iter()
                    .flat_map(|head| {
                        states.iter().map(|&state| {
                            let mut next = head.clone();
                            next.push(state);
                            next
                        })
                    })
                    .collect();
            }
            points.retain(|states| {
                (0..self.nodes).all(|node| {
                    let net: i64 = self
                        .incidence(node)
                        .iter()
                        .map(|&(idx, coeff)| coeff * at(states, idx).1)
                        .sum();
                    net == self.demand(node)
                })
            });

            points
                .iter()
                .map(|states| {
                    let switches = states.iter().map(|&(open, _)| i128::from(open));
                    switches
                        .chain(states.iter().map(|&(_, flow)| i128::from(flow)))
                        .collect()
                })
                .collect()
        }
    }

    fn with_env<T>(
        prob: &problem::Problem,
        point: &[f64],
        certified: policy::CertifiedMode,
        run: impl FnOnce(&separate::SeparationEnv<'_>, &[separate::BaseInequality]) -> T,
    ) -> T {
        let km = model::Model::from_problem(prob).expect("model");
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides = exact::read_col_bound_sides(prob);
        let row_sides = exact::read_row_bound_sides(prob);
        let bases = separate::collect_base_inequalities(prob, &row_sides, prob.validity());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(
            settings::CutSettings::default(),
            BUDGET,
            None,
        ))
        .with_certified(certified);

        run(&env, &bases)
    }

    fn collect(net: &Net, budget: u64) -> (chain::ConservationChainResult, u64) {
        let mode = policy::CertifiedMode::Off;
        with_env(&net.problem(), &net.point(), mode, |env, bases| {
            let slices = separate::BaseSlices::new(bases);
            let mut unpriced = 0_u64;
            let index = chain::EqualityIndex::build(env, slices, &mut unpriced, BUDGET)
                .expect("unlimited sweep");
            let mut work = 0_u64;
            let found = super::collect_cutset_bases(env, slices, &index, &mut work, budget);

            (found, work)
        })
    }

    // Adds up weighted row premises.
    fn recombine(
        prob: &problem::Problem,
        rows: &[(cut_proof::RowPremise, i128)],
    ) -> (Vec<(column::Id, i128)>, i128) {
        let mut terms: BTreeMap<column::Id, i128> = BTreeMap::new();
        let mut upper = 0_i128;
        for &(premise, weight) in rows {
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
            let row = prob.constraints().get(constraint).expect("row");
            let lin = row.as_linear().expect("linear");
            let (lower, higher) = lin.range().bounds();
            let (signed, bound) = match side {
                domain::Side::Upper => (weight, higher),
                domain::Side::Lower => (-weight, lower),
            };
            assert_eq!(Some(value), bound);
            for &(col, coeff) in lin.terms() {
                *terms.entry(col).or_insert(0) += signed * i128::from(coeff);
            }
            upper += signed * i128::from(value);
        }
        terms.retain(|_, coeff| *coeff != 0);

        (terms.into_iter().collect(), upper)
    }

    // Rebuilds `found` from its row premises: column bounds pay for every coefficient the rows
    // leave different, then the right-hand side is divided and rounded.
    fn assert_certified(prob: &problem::Problem, found: &cut::Cut) {
        let comb = found.proof().as_combined().expect("combined");
        let (terms, mut upper) = recombine(prob, &comb.rows);
        let mut missing: BTreeMap<column::Id, i128> = found
            .terms()
            .iter()
            .map(|&(col, coeff)| (col, i128::from(coeff) * comb.divisor))
            .collect();
        for (col, coeff) in terms {
            *missing.entry(col).or_insert(0) -= coeff;
        }
        for (col, delta) in missing {
            let sides = exact::BoundSides::from_column(prob.columns().get(col).expect("column"));
            let bound = if delta > 0 {
                sides.exact_upper()
            } else {
                sides.exact_lower()
            };
            upper += delta * bound.map_or(0, i128::from);
            assert!(delta == 0 || bound.is_some());
        }
        let claimed = i128::from(found.upper());
        if comb.round == cut_proof::RoundMode::IntegerRounded {
            assert!(found.terms().iter().all(|&(col, _)| {
                let kind = prob.columns().get(col).map(column::Column::integrality);
                kind == Some(column::Integrality::Integer)
            }));
            assert!(upper.div_euclid(comb.divisor) <= claimed, "{found:?}");
        } else {
            assert!(upper <= claimed * comb.divisor, "{found:?}");
        }
    }

    fn assert_exact_rows(net: &Net, bases: &[separate::BaseInequality]) {
        let prob = net.problem();
        let witnesses = net.feasible_points();
        for base in bases {
            let terms: Vec<_> = base.derivation.terms().collect();
            assert_eq!(
                recombine(&prob, &base.rows),
                (terms.clone(), base.derivation.upper())
            );
            for witness in &witnesses {
                let activity: i128 = terms
                    .iter()
                    .map(|&(col, coeff)| coeff * at(witness, col.slot()))
                    .sum();
                assert!(activity <= base.derivation.upper(), "{base:?} {witness:?}");
            }
        }
    }

    // Unit networks have integral vertices for every switch vector, so the integral flows decide
    // validity exactly.
    fn assert_holds(net: &Net, found: &cut::Cut) {
        for witness in net.feasible_points() {
            assert!(found.satisfies_exact(&witness), "{found:?} {witness:?}");
        }
    }

    // Node 0 needs 6 and gets 2 from its own supply and 4 from node 1, which needs 6 as well.
    fn two_nodes() -> Net {
        let mut own = ArcSpec::tight(None, Some(0), 10, 2);
        // On the single-node inequality `x <= 6 y`, so node 0 alone separates nothing.
        own.open = 1.0 / 3.0;
        Net {
            nodes: 2,
            is_switched: true,
            arcs: vec![
                own,
                ArcSpec::tight(None, Some(1), 10, 10),
                ArcSpec::tight(Some(1), Some(0), 10, 4).open(),
            ],
        }
    }

    #[test]
    fn two_node_set_gives_a_certified_cut_no_single_node_gives() {
        let net = two_nodes();
        let prob = net.problem();
        let point = net.point();
        let (found, _) = collect(&net, BUDGET);
        assert_eq!(
            found.presence,
            Some(scheduler::ConservationPresence::Present)
        );
        assert_eq!(found.placement, chain::Placement::Behind);
        assert_exact_rows(&net, &found.bases);
        let supplies = [3, 4].map(|slot| (column::Id::new(slot), 1_i128));
        assert!(found.bases.iter().any(|base| base.rows.len() == 2
            && base.derivation.upper() == 12
            && base.derivation.terms().eq(supplies)));

        with_env(&prob, &point, policy::CertifiedMode::Vipr, |env, bases| {
            let mut env = *env;
            env.control.settings.mir.aggregation = policy::Switch::Off;
            let single = mir::separate(&env, separate::BaseSlices::new(bases));
            assert!(single.cuts.is_empty(), "{:?}", single.cuts);
            let joint = mir::separate(&env, separate::BaseSlices::chained(&found.bases, bases));
            assert!(!joint.cuts.is_empty());
            for rounded in &joint.cuts {
                assert!(rounded.efficacy(&point) > 0.0);
                assert_certified(&prob, rounded);
                assert_holds(&net, rounded);
            }
        });
    }

    fn root_round(net: &Net) -> Vec<cut::Cut> {
        let prob = net.problem();
        let point = net.point();
        let km = model::Model::from_problem(&prob).expect("model");
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let mut pol = policy::CutsPolicy::default();
        pol.family_bits = settings::FamilyMask::new(0)
            .with(cut::SeparatorSlot::Mir)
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

        round::CutRound::new(pol)
            .run(input, &[], None, &mut cut_pool, &mut det)
            .accepted
    }

    #[test]
    fn root_round_rounds_a_node_set_into_a_certified_switch_cut() {
        let net = two_nodes();
        let prob = net.problem();
        let rounded = root_round(&net);
        // Demand 12 against capacity 10 at node 1 forces the supply of node 0 open.
        let opened = rounded
            .iter()
            .find(|found| found.terms() == [(column::Id::new(0), -1)] && found.upper() == -1);
        let rows = &opened
            .and_then(|found| found.proof().as_combined())
            .expect("switch cut")
            .rows;
        for node in 0..2 {
            let balance = constraint::Id::new(node);
            assert!(rows.iter().any(|(premise, _)| matches!(
                premise,
                cut_proof::RowPremise::Problem { constraint, .. } if *constraint == balance
            )));
        }
        for found in &rounded {
            assert_certified(&prob, found);
            assert_holds(&net, found);
        }
    }

    // Every node has a tight supply; `links` carry one unit each through half-used open arcs.
    fn supplied(nodes: usize, links: impl IntoIterator<Item = (usize, usize)>) -> Net {
        let supplies = (0..nodes).map(|node| ArcSpec::tight(None, Some(node), 9, 5));
        let links = links
            .into_iter()
            .map(|(tail, head)| ArcSpec::tight(Some(tail), Some(head), 2, 1).open());
        Net {
            nodes,
            is_switched: true,
            arcs: supplies.chain(links).collect(),
        }
    }

    #[test]
    fn stars_paths_and_cycles_grow_to_the_whole_network() {
        for degree in 2_usize..=6 {
            let nodes = degree + 1;
            let shapes = [
                ("star", supplied(nodes, (1..nodes).map(|leaf| (leaf, 0)))),
                (
                    "path",
                    supplied(nodes, (1..nodes).map(|node| (node - 1, node))),
                ),
                (
                    "cycle",
                    supplied(nodes, (0..nodes).map(|node| (node, (node + 1) % nodes))),
                ),
            ];
            for (shape, net) in shapes {
                let prob = net.problem();
                let (found, work) = collect(&net, BUDGET);
                let mut sizes = Vec::new();
                for base in &found.bases {
                    let terms: Vec<_> = base.derivation.terms().collect();
                    assert_eq!(
                        recombine(&prob, &base.rows),
                        (terms, base.derivation.upper())
                    );
                    sizes.push(base.rows.len());
                }
                assert!(sizes.is_sorted(), "{shape} {degree}: {sizes:?}");
                assert_eq!(sizes.first(), Some(&2), "{shape} {degree}");
                // The whole network is one set in two directions, with every link cancelled.
                let whole: Vec<_> = found
                    .bases
                    .iter()
                    .filter(|base| base.rows.len() == nodes)
                    .collect();
                assert_eq!(whole.len(), 2, "{shape} {degree}: {sizes:?}");
                for base in whole {
                    assert_eq!(base.derivation.len(), nodes, "{shape} {degree}");
                }

                for budget in 0..work {
                    let (cut_short, _) = collect(&net, budget);
                    assert!(found.bases.starts_with(&cut_short.bases));
                    assert_ne!(
                        cut_short.presence,
                        Some(scheduler::ConservationPresence::Absent)
                    );
                }
            }
        }
    }

    #[test]
    fn nodes_without_shared_or_bounded_arcs_are_absent() {
        // The second net links its nodes, but its switches never limit a flow.
        let mut unlimited = supplied(3, [(0, 1), (1, 2)]);
        unlimited.is_switched = false;
        for net in [supplied(3, []), unlimited] {
            let (found, _) = collect(&net, BUDGET);
            assert!(found.bases.is_empty());
            assert_eq!(
                found.presence,
                Some(scheduler::ConservationPresence::Absent)
            );
        }
    }

    // A tight supply at every node, a path of half-used links with gains, and one more arc that
    // may leave the network.
    fn arb_net() -> impl Strategy<Value = Net> {
        let gain = || prop_oneof![3 => Just(1_i64), 1 => 2_i64..=3];
        (2_usize..=3).prop_flat_map(move |nodes| {
            let supplies = prop::collection::vec((2_i64..=3, 1_i64..=3), nodes);
            let links = prop::collection::vec((gain(), gain(), any::<bool>()), nodes - 1);
            // A head past the last node lies outside the network.
            let extra = (0..nodes, 0..=nodes, 1_i64..=3, any::<bool>());
            (supplies, links, extra).prop_map(move |(supplies, links, extra)| {
                let supplies = supplies.into_iter().enumerate().map(|(node, (cap, flow))| {
                    ArcSpec::tight(None, Some(node), cap, flow.min(cap))
                });
                let links = links
                    .into_iter()
                    .enumerate()
                    .map(|(node, (lost, won, back))| {
                        let (tail, head) = if back {
                            (node + 1, node)
                        } else {
                            (node, node + 1)
                        };
                        ArcSpec {
                            tail: Some((tail, lost)),
                            head: Some((head, won)),
                            ..ArcSpec::tight(None, None, 2, 1).open()
                        }
                    });
                let (tail, head, cap, is_open) = extra;
                let extra =
                    ArcSpec::tight(Some(tail), Some(head).filter(|&end| end < nodes), cap, 1);
                let extra = if is_open { extra.open() } else { extra };
                Net {
                    nodes,
                    is_switched: true,
                    arcs: supplies.chain(links).chain([extra]).collect(),
                }
            })
        })
    }

    proptest! {
        #![proptest_config(milp_testkit::proptest_config(128))]

        #[test]
        fn node_sets_and_their_rounded_cuts_hold_at_every_feasible_point(net in arb_net()) {
            let (found, _) = collect(&net, BUDGET);
            assert_exact_rows(&net, &found.bases);
            let prob = net.problem();
            let witnesses = net.feasible_points();
            let rounded = with_env(
                &prob,
                &net.point(),
                policy::CertifiedMode::Vipr,
                |env, _| mir::separate(env, separate::BaseSlices::new(&found.bases)).cuts,
            );
            for cut in &rounded {
                assert_certified(&prob, cut);
                for witness in &witnesses {
                    prop_assert!(cut.satisfies_exact(witness));
                }
            }
        }
    }
}
