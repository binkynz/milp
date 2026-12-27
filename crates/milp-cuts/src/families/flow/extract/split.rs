//! Split certificates, and the splits that prove flow cover inequalities.
//!
//! A violated flow cover is no linear combination of rows, because every such combination already
//! holds at the relaxation point. It is a rounding of the flow row: write `lambda` for the cover
//! excess and `unit` for the largest capacity among the cover inflows and open outflows that exceed
//! `lambda`. An integer sum `d` of the switches then splits the row into two linear arms:
//!
//! - `d <= -1`: the cut is `lambda * d` plus non-negative arc slacks.
//! - `d >= 0`: the cut is the flow row less `(unit - lambda) * d`, plus non-negative slacks.
//!
//! Both arms are added up exactly, so a cover this split cannot prove gets no certificate.
//!
//! # References
//!
//! - Hugues Marchand, Laurence A. Wolsey (2001). Aggregation and mixed integer rounding to solve
//!   MIPs. Operations Research 49(3):363-371.
//! - Kevin K. H. Cheung, Ambros Gleixner, Daniel E. Steffy (2017). Verifying integer programming
//!   results. In IPCO 2017, Springer LNCS 10328, pp. 148-160.

use std::collections::BTreeMap;

use milp_core::problem::{column, constraint};
use milp_core::space::validity;
use milp_core::{domain, util};
use milp_exact::integer;
use milp_model::kernel::{cut, cut_proof, structure};

use crate::env as separate;
use crate::exact;

/// Rounding of a flow row by `unit` that leaves the excess `lambda`, with `0 < lambda < unit`.
#[derive(Clone, Copy, Debug)]
pub(in crate::families::flow) struct Rounding {
    unit: i128,
    lambda: i128,
}

impl Rounding {
    pub(in crate::families::flow) fn new(unit: i128, lambda: i128) -> Option<Self> {
        (lambda > 0 && unit > lambda).then_some(Self { unit, lambda })
    }

    // Whole units in `size`, counting a remainder within `lambda` of a unit as one more.
    fn steps(self, size: i128) -> Option<i128> {
        let past = self.past_threshold(size)?;

        size.div_euclid(self.unit).checked_add(i128::from(past > 0))
    }

    /// Coefficient that a literal of capacity `size` lifts to.
    pub(in crate::families::flow) fn phi(self, size: i128) -> Option<i128> {
        let whole = size.div_euclid(self.unit).checked_mul(self.lambda)?;

        whole.checked_add(self.past_threshold(size)?.max(0))
    }

    fn past_threshold(self, size: i128) -> Option<i128> {
        size.rem_euclid(self.unit)
            .checked_sub(self.unit.checked_sub(self.lambda)?)
    }
}

/// Rows and split literals that a cover consumes, collected while the cut is assembled.
pub(in crate::families::flow) struct Recorder {
    rounding: Rounding,
    split: Vec<(column::Id, i128)>,
    floor: i128,
    /// Rows of the arms `d <= -1` and `d >= 0`.
    arms: [Vec<(cut_proof::RowPremise, i128)>; 2],
}

impl Recorder {
    pub(in crate::families::flow) fn new(
        rounding: Rounding,
        base: &separate::BaseInequality,
        row: &super::RelaxedFlowRow<'_>,
    ) -> Option<Self> {
        let mut out = Self {
            rounding,
            split: Vec::new(),
            floor: -1,
            arms: [Vec::new(), base.rows.clone()],
        };
        let [closed, opened] = &mut out.arms;
        for (arm, floors) in [(closed, &row.outflow_floors), (opened, &row.inflow_floors)] {
            for used in floors {
                super::push_scaled_rows(arm, &used.link.vlb_rows, used.weight)?;
            }
        }

        Some(out)
    }

    /// Cover inflow, which keeps its flow and pays for a closed switch.
    pub(in crate::families::flow) fn cover(&mut self, group: &super::FlowGroup<'_>) -> Option<()> {
        self.upper_rows(0, group)?;
        if group.capacity > self.rounding.lambda {
            // `-(1 - y)`
            self.floor = self.floor.checked_add(1)?;
            self.add_literal(group.literal, 1)?;
        }

        Some(())
    }

    /// Inflow outside the cover that keeps its flow.
    pub(in crate::families::flow) fn lift_flow(
        &mut self,
        group: &super::FlowGroup<'_>,
    ) -> Option<()> {
        self.upper_rows(0, group)?;

        self.add_literal(group.literal, self.rounding.steps(group.capacity)?)
    }

    /// Inflow outside the cover replaced by its variable lower bound.
    pub(in crate::families::flow) fn lift_floor(
        &mut self,
        group: &super::FlowGroup<'_>,
    ) -> Option<()> {
        self.drop_inflow(group)?;

        self.add_literal(group.literal, self.rounding.steps(group.vlb_jump)?)
    }

    /// Inflow outside the cover relaxed to its lower bound.
    pub(in crate::families::flow) fn drop_inflow(
        &mut self,
        group: &super::FlowGroup<'_>,
    ) -> Option<()> {
        let [_, opened] = &mut self.arms;
        for used in group.links.iter().filter(|used| used.has_floor) {
            super::push_scaled_rows(opened, &used.link.vlb_rows, used.weight)?;
        }

        Some(())
    }

    /// Outflow counted at full capacity that keeps its flow.
    pub(in crate::families::flow) fn keep_full(
        &mut self,
        group: &super::FlowGroup<'_>,
    ) -> Option<()> {
        self.floor = self
            .floor
            .checked_sub(self.rounding.steps(group.capacity)?)?;

        Some(())
    }

    /// Outflow counted at full capacity, less what a closed switch takes away.
    pub(in crate::families::flow) fn close_full(
        &mut self,
        group: &super::FlowGroup<'_>,
    ) -> Option<()> {
        self.upper_rows(1, group)?;
        let steps = self.rounding.steps(group.capacity)?;
        // `steps * (1 - y)`
        self.floor = self.floor.checked_sub(steps)?;

        self.add_literal(group.literal, steps.checked_neg()?)
    }

    /// Outflow replaced by its variable upper bound, which takes `steps` units off the split.
    pub(in crate::families::flow) fn open(
        &mut self,
        group: &super::FlowGroup<'_>,
        steps: i128,
    ) -> Option<()> {
        self.upper_rows(1, group)?;

        self.add_literal(group.literal, steps.checked_neg()?)
    }

    fn upper_rows(&mut self, arm: usize, group: &super::FlowGroup<'_>) -> Option<()> {
        let rows = self.arms.get_mut(arm)?;
        for used in &group.links {
            super::push_scaled_rows(rows, &used.link.vub_rows, used.weight)?;
        }

        Some(())
    }

    fn add_literal(&mut self, literal: structure::BinaryLiteral, coeff: i128) -> Option<()> {
        let (term, constant) = separate::literal_restore(literal, coeff)?;
        self.split.push(term);
        self.floor = self.floor.checked_sub(constant)?;

        Some(())
    }

    /// The recorded disjunction, with the weight each arm puts on its side.
    pub(in crate::families::flow) fn into_split(self) -> Option<Split> {
        let Rounding { unit, lambda } = self.rounding;

        Some(Split {
            terms: self.split,
            floor: self.floor,
            arms: self.arms,
            weights: [lambda, unit.checked_sub(lambda)?],
        })
    }
}

/// Disjunction `d <= floor` or `d >= floor + 1`, with the rows and the multiplier of `d` that
/// prove a cut on either side.
pub(in crate::families) struct Split {
    pub(in crate::families) terms: Vec<(column::Id, i128)>,
    pub(in crate::families) floor: i128,
    pub(in crate::families) arms: [Vec<(cut_proof::RowPremise, i128)>; 2],
    pub(in crate::families) weights: [i128; 2],
}

impl Split {
    /// Certified form of `deriv`.
    ///
    /// A linear combination of rows never cuts off the relaxation point, so a violated mixed cut
    /// needs a split.
    pub(in crate::families) fn into_cut(
        self,
        env: &separate::SeparationEnv<'_>,
        slot: cut::SeparatorSlot,
        scope: validity::Validity,
        deriv: &exact::Derivation,
        work: &mut u64,
    ) -> Option<cut::Cut> {
        let reduced = exact::Derivation::new(deriv.terms().collect(), deriv.upper())?;
        let (whole, part) = deriv.terms().zip(reduced.terms()).next()?;
        let scale = whole.1.checked_div(part.1)?;
        let proof = self.prove(env, scope, &reduced, scale, work)?;

        separate::finalize_cut_with_fallback(
            &reduced,
            slot,
            env,
            separate::BaseSlices::default(),
            cut_proof::CutProof::split(env.scope.guard(scope), proof),
        )
    }

    /// Proves `cut` over both arms, or returns `None` when either arm falls short.
    ///
    /// `scale` is the factor from `cut` to the inequality the arms add up to.
    fn prove(
        self,
        env: &separate::SeparationEnv<'_>,
        scope: validity::Validity,
        cut: &exact::Derivation,
        scale: i128,
        work: &mut u64,
    ) -> Option<cut_proof::SplitProof> {
        let split = exact::Derivation::raw_exact(self.terms, self.floor)?;
        let ceil = self.floor.checked_add(1)?;
        let [below, above] = self.arms;
        let [below_weight, above_weight] = self.weights;
        let prover = ArmProver {
            env,
            is_global: scope.region() == validity::Region::Global,
            split: &split,
            cut,
            scale,
        };
        let arms = [
            prover.arm(&below, (below_weight, 1), self.floor, work)?,
            prover.arm(&above, (above_weight, -1), ceil, work)?,
        ];

        Some(cut_proof::SplitProof::new(
            split.terms().collect(),
            self.floor,
            arms,
        ))
    }
}

struct ArmProver<'a> {
    env: &'a separate::SeparationEnv<'a>,
    is_global: bool,
    split: &'a exact::Derivation,
    cut: &'a exact::Derivation,
    scale: i128,
}

impl ArmProver<'_> {
    // Adds up `rows` and `assumed.0` times the split side `assumed.1 * d <= assumed.1 * bound`,
    // then pays for every coefficient that still differs from the cut with a column bound.
    fn arm(
        &self,
        rows: &[(cut_proof::RowPremise, i128)],
        assumed: (i128, i128),
        bound: i128,
        work: &mut u64,
    ) -> Option<cut_proof::SplitArm> {
        // Row divisors leave fractional multipliers, so the whole arm is scaled by their lcm.
        let mut lcm = 1_i128;
        for &(premise, _) in rows {
            lcm = integer::lcm_i128(lcm, row_divisor(premise)?)?;
        }
        let divisor = lcm.checked_mul(self.scale)?;
        // Coefficients of the scaled cut that no premise has supplied yet.
        let mut missing: BTreeMap<column::Id, i128> = BTreeMap::new();
        let mut upper = 0_i128;
        let mut premises = Vec::with_capacity(rows.len().saturating_add(self.cut.len()));

        let (weight, sign) = assumed;
        let weight = weight.checked_mul(lcm)?;
        let signed = weight.checked_mul(sign)?;
        for (col, coeff) in self.split.terms() {
            supply(&mut missing, col, coeff.checked_mul(signed)?)?;
        }
        upper = upper.checked_add(signed.checked_mul(bound)?)?;
        premises.push((cut_proof::SplitPremise::Assumed, weight));

        for &(premise, weight) in rows {
            let factor = weight.checked_mul(lcm.checked_div(row_divisor(premise)?)?)?;
            let len = self.supply_row(premise, factor, &mut missing, &mut upper)?;
            *work = work.saturating_add(util::sat_u64(len));
            premises.push((
                cut_proof::SplitPremise::Row(premise),
                weight.checked_mul(lcm)?,
            ));
        }
        for (col, coeff) in self.cut.terms() {
            let owed = coeff.checked_mul(divisor)?;
            supply(&mut missing, col, owed.checked_neg()?)?;
        }
        *work = work.saturating_add(util::sat_u64(missing.len()));
        for (col, surplus) in missing {
            if surplus == 0 {
                continue;
            }
            let side = if surplus > 0 {
                domain::Side::Lower
            } else {
                domain::Side::Upper
            };
            let value = self.column_bound(col, side)?;
            upper = upper.checked_sub(surplus.checked_mul(i128::from(value))?)?;
            premises.push((
                cut_proof::SplitPremise::Column(cut_proof::ColumnPremise::new(col, side, value)),
                surplus.checked_abs()?,
            ));
        }

        (upper <= self.cut.upper().checked_mul(divisor)?)
            .then(|| cut_proof::SplitArm::new(divisor, premises))
    }

    // Adds `factor` times one side of a problem row and returns the row length.
    fn supply_row(
        &self,
        premise: cut_proof::RowPremise,
        factor: i128,
        missing: &mut BTreeMap<column::Id, i128>,
        upper: &mut i128,
    ) -> Option<usize> {
        let cut_proof::RowPremise::Problem {
            constraint, side, ..
        } = premise
        else {
            return None;
        };
        let signed = match side {
            domain::Side::Upper => factor,
            domain::Side::Lower => factor.checked_neg()?,
        };
        let (range, len) = match self.env.model.problem.constraints().get(constraint)?.kind() {
            constraint::ConstraintKind::Linear(lin) => {
                for &(col, coeff) in lin.terms() {
                    supply(missing, col, signed.checked_mul(i128::from(coeff))?)?;
                }
                (lin.range(), lin.terms().len())
            }
            constraint::ConstraintKind::Cardinality(card) => {
                for &col in card.columns() {
                    supply(missing, col, signed)?;
                }
                (card.range(), card.columns().len())
            }
            _ => return None,
        };
        let (lower, higher) = range.bounds();
        let limit = match side {
            domain::Side::Upper => higher?,
            domain::Side::Lower => lower?,
        };
        *upper = upper.checked_add(signed.checked_mul(i128::from(limit))?)?;

        Some(len)
    }

    // Declared bounds in global scope and node bounds otherwise.
    fn column_bound(&self, col: column::Id, side: domain::Side) -> Option<i64> {
        if self.is_global {
            let info = self.env.model.problem.columns().get(col)?;
            return match side {
                domain::Side::Upper => info.upper().finite(),
                domain::Side::Lower => info.lower().finite(),
            };
        }
        let sides = self.env.relaxation.col_sides.get(col.slot())?;

        match side {
            domain::Side::Upper => sides.exact_upper(),
            domain::Side::Lower => sides.exact_lower(),
        }
    }
}

fn supply(missing: &mut BTreeMap<column::Id, i128>, col: column::Id, coeff: i128) -> Option<()> {
    let slot = missing.entry(col).or_insert(0);
    *slot = slot.checked_add(coeff)?;

    Some(())
}

fn row_divisor(premise: cut_proof::RowPremise) -> Option<i128> {
    match premise {
        cut_proof::RowPremise::Problem { divisor, .. } if divisor > 0 => Some(i128::from(divisor)),
        cut_proof::RowPremise::Problem { .. } | cut_proof::RowPremise::Cut { .. } => None,
    }
}

#[cfg(test)]
pub(in crate::families) mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use proptest::prelude::*;

    use milp_core::problem::{self, builder, column, constraint, objective};
    use milp_core::{clock, domain};
    use milp_exact::number;
    use milp_model::kernel::{cut, cut_proof, model, structure};
    use milp_model::policy;
    use milp_testkit::prng;

    use crate::env as separate;
    use crate::exact;
    use crate::families::flow;
    use crate::families::mir::aggr::chain;
    use crate::settings;

    /// Arc from `tail` to `head` with `floor * open <= flow <= limit`, and `flow <= cap * open` when
    /// capped; a missing end lies outside the network.
    #[derive(Clone, Copy, Debug)]
    struct Arc {
        tail: Option<usize>,
        head: Option<usize>,
        floor: i64,
        cap: i64,
        limit: i64,
        flow: i64,
        /// Whether closing the switch stops the flow.
        is_capped: bool,
        /// Whether the switch column is one for a closed arc.
        is_inverted: bool,
        /// Relaxation value of the switch, one meaning open.
        open: f64,
    }

    /// Columns are the switches followed by the flows, arc by arc. The given flows balance.
    #[derive(Clone, Debug)]
    struct Net {
        nodes: usize,
        arcs: Vec<Arc>,
    }

    fn arc(tail: Option<usize>, head: Option<usize>, cap: i64, flow: i64) -> Arc {
        Arc {
            tail,
            head,
            floor: 0,
            cap,
            limit: cap,
            flow,
            is_capped: true,
            is_inverted: false,
            open: (flow as f64) / (cap as f64),
        }
    }

    impl Net {
        /// A supply at every node, a path of links and up to two more arcs, over two or three nodes,
        /// with capacities up to `top`.
        fn random(seed: u64, top: usize) -> Self {
            let mut rng = prng::SplitMix64::new(seed);
            let nodes = rng.range_usize(2, 3);
            let mut ends: Vec<_> = (0..nodes).map(|node| (None, Some(node))).collect();
            for node in 1..nodes {
                let link = (Some(node - 1), Some(node));
                ends.push(if rng.range_usize(0, 1) == 0 {
                    link
                } else {
                    (link.1, link.0)
                });
            }
            for _ in 0..rng.range_usize(0, 2) {
                let node = Some(rng.range_usize(0, nodes - 1));
                ends.push(if rng.range_usize(0, 1) == 0 {
                    (node, None)
                } else {
                    (None, node)
                });
            }
            let arcs = ends
                .into_iter()
                .map(|(tail, head)| {
                    let cap = rng.range_usize(1, top) as i64;
                    let flow = rng.range_usize(1, cap as usize) as i64;
                    let mut made = arc(tail, head, cap, flow);
                    match rng.range_usize(0, 7) {
                        0 => made.floor = 1,
                        5 => {
                            made.floor = rng.range_usize(flow as usize, cap as usize) as i64;
                            made.open = (flow as f64) / (made.floor as f64);
                            made.is_capped = rng.range_usize(0, 1) == 0;
                        }
                        1 => made.limit = flow,
                        2 => made.limit = cap + 2,
                        3 => made.is_inverted = true,
                        4 => made.open = 1.0,
                        _ => {}
                    }
                    made
                })
                .collect();

            Self { nodes, arcs }
        }

        fn net_flow(&self, node: usize, flows: &[i64]) -> i64 {
            self.arcs
                .iter()
                .zip(flows)
                .map(|(arc, flow)| {
                    let entering = i64::from(arc.head == Some(node));
                    let leaving = i64::from(arc.tail == Some(node));
                    (entering - leaving) * flow
                })
                .sum()
        }

        fn demand(&self, node: usize) -> i64 {
            let flows: Vec<_> = self.arcs.iter().map(|arc| arc.flow).collect();
            self.net_flow(node, &flows)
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
                .map(|arc| b.add_continuous(0, arc.limit).expect("flow"))
                .collect();
            let mut tag = 0_u32;
            let mut origin = || {
                tag += 1;
                constraint::Origin::Model(constraint::Tag::new(tag))
            };
            for node in 0..self.nodes {
                let terms = self.arcs.iter().zip(&xs).filter_map(|(arc, &x)| {
                    match (arc.head == Some(node), arc.tail == Some(node)) {
                        (true, false) => Some((x, 1)),
                        (false, true) => Some((x, -1)),
                        _ => None,
                    }
                });
                b.add_linear_domain(
                    terms.collect::<Vec<_>>(),
                    domain::Range::Equal(self.demand(node)),
                    origin(),
                )
                .expect("balance");
            }
            for ((arc, &x), &y) in self.arcs.iter().zip(&xs).zip(&ys) {
                let (slope, offset) = if arc.is_inverted { (-1, 1) } else { (1, 0) };
                if arc.is_capped {
                    b.add_linear_domain(
                        vec![(x, 1), (y, -slope * arc.cap)],
                        domain::Range::AtMost(offset * arc.cap),
                        origin(),
                    )
                    .expect("capacity");
                }
                if arc.floor > 0 {
                    b.add_linear_domain(
                        vec![(x, 1), (y, -slope * arc.floor)],
                        domain::Range::AtLeast(offset * arc.floor),
                        origin(),
                    )
                    .expect("floor");
                }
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
            let switches = self.arcs.iter().map(|arc| {
                if arc.is_inverted {
                    1.0 - arc.open
                } else {
                    arc.open
                }
            });
            switches
                .chain(self.arcs.iter().map(|arc| arc.flow as f64))
                .collect()
        }

        /// Every integral flow that balances, with every switch vector that carries it. Capacities
        /// and demands are integral and every balance coefficient is a unit, so these include
        /// every vertex of every switch vector and decide the validity of a cut.
        fn feasible_points(&self) -> Vec<Vec<i128>> {
            let mut points: Vec<Vec<(bool, i64)>> = vec![Vec::new()];
            for arc in &self.arcs {
                let top = arc.cap.min(arc.limit);
                let closed = if arc.is_capped { 0 } else { top };
                let states: Vec<_> = (0..=closed)
                    .map(|flow| (false, flow))
                    .chain((arc.floor..=top).map(|flow| (true, flow)))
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

            points
                .iter()
                .filter(|states| {
                    let flows: Vec<_> = states.iter().map(|&(_, flow)| flow).collect();
                    (0..self.nodes).all(|node| self.net_flow(node, &flows) == self.demand(node))
                })
                .map(|states| {
                    let switches = states
                        .iter()
                        .zip(&self.arcs)
                        .map(|(&(is_open, _), arc)| i128::from(is_open != arc.is_inverted));
                    switches
                        .chain(states.iter().map(|&(_, flow)| i128::from(flow)))
                        .collect()
                })
                .collect()
        }

        /// Flow covers over the conservation rows alone.
        fn covers(&self, certified: policy::CertifiedMode) -> Vec<cut::Cut> {
            let prob = self.problem();
            let point = self.point();
            let km = model::Model::from_problem(&prob).expect("model");
            let mut det =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut det);
            let col_sides = exact::read_col_bound_sides(&prob);
            let row_sides = exact::read_row_bound_sides(&prob);
            let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            )
            .with_control(separate::PassControl::new(
                settings::CutSettings::default(),
                100_000,
                None,
            ))
            .with_certified(certified);
            // The balance rows are left out, so every cover comes from a sum of them.
            let mut work = 0_u64;
            let sums = chain::collect_conservation_chain_bases(
                &env,
                separate::BaseSlices::new(&bases),
                &mut work,
                100_000,
            );
            let bounds: Vec<_> = bases
                .into_iter()
                .filter(|base| {
                    base.derivation
                        .terms()
                        .any(|(col, _)| col.slot() < self.arcs.len())
                })
                .collect();

            flow::separate(&env, separate::BaseSlices::chained(&sums.bases, &bounds)).cuts
        }
    }

    fn ratio(num: i128, den: i128) -> number::Rational {
        number::Rational::new(num, den).expect("nonzero denominator")
    }

    /// Adds up both arms of the split from the problem's own rows and bounds.
    pub(in crate::families) fn assert_split_proves(prob: &problem::Problem, found: &cut::Cut) {
        let split = found.proof().as_split().expect("split proof");
        for &(col, _) in &split.disjunction {
            let info = prob.columns().get(col).expect("column");
            assert_eq!(info.integrality(), column::Integrality::Integer);
        }
        let sides = [(1_i128, split.floor), (-1, split.floor + 1)];
        for (arm, (sign, bound)) in split.arms.iter().zip(sides) {
            let mut sum: BTreeMap<column::Id, number::Rational> = BTreeMap::new();
            let mut upper = number::Rational::zero();
            let mut add = |terms: Vec<(column::Id, i128)>, limit: i128, by: number::Rational| {
                for (col, coeff) in terms {
                    let slot = sum.entry(col).or_insert_with(number::Rational::zero);
                    *slot = &*slot + &(&by * &ratio(coeff, 1));
                }
                upper = &upper + &(&by * &ratio(limit, 1));
            };
            for &(premise, weight) in &arm.premises {
                assert!(weight >= 0);
                match premise {
                    cut_proof::SplitPremise::Assumed => {
                        add(
                            split.disjunction.clone(),
                            bound,
                            ratio(sign * weight, arm.divisor),
                        );
                    }
                    cut_proof::SplitPremise::Row(cut_proof::RowPremise::Problem {
                        constraint,
                        side,
                        divisor,
                        ..
                    }) => {
                        let row = prob.constraints().get(constraint).expect("row");
                        let lin = row.as_linear().expect("linear");
                        let (lower, higher) = lin.range().bounds();
                        let (sign, limit) = match side {
                            domain::Side::Upper => (1, higher),
                            domain::Side::Lower => (-1, lower),
                        };
                        let terms = lin.terms().iter().map(|&(col, a)| (col, i128::from(a)));
                        add(
                            terms.collect(),
                            i128::from(limit.expect("finite row side")),
                            ratio(sign * weight, arm.divisor * i128::from(divisor)),
                        );
                    }
                    cut_proof::SplitPremise::Column(held) => {
                        let info = prob.columns().get(held.column).expect("column");
                        let (sign, limit) = match held.side {
                            domain::Side::Upper => (1, info.upper().finite()),
                            domain::Side::Lower => (-1, info.lower().finite()),
                        };
                        assert_eq!(limit, Some(held.value));
                        add(
                            vec![(held.column, 1)],
                            i128::from(held.value),
                            ratio(sign * weight, arm.divisor),
                        );
                    }
                    cut_proof::SplitPremise::Row(_) => unreachable!("cut premise"),
                }
            }
            sum.retain(|_, coeff| !coeff.is_zero());
            let claimed: BTreeMap<_, _> = found
                .terms()
                .iter()
                .map(|&(col, coeff)| (col, ratio(i128::from(coeff), 1)))
                .collect();
            assert_eq!(sum, claimed);
            assert!(upper <= ratio(i128::from(found.upper()), 1));
        }
    }

    /// Balance rows the certificate adds up.
    fn balances(net: &Net, found: &cut::Cut) -> usize {
        let split = found.proof().as_split().expect("split proof");
        let rows: BTreeSet<_> = split
            .arms
            .iter()
            .flat_map(|arm| &arm.premises)
            .filter_map(|(premise, _)| match premise {
                cut_proof::SplitPremise::Row(cut_proof::RowPremise::Problem {
                    constraint, ..
                }) => Some(constraint.slot()),
                _ => None,
            })
            .filter(|&slot| slot < net.nodes)
            .collect();

        rows.len()
    }

    /// Largest capacity whose feasible flows are few enough to list.
    const LISTED: usize = 4;

    /// Checks every certified cover of `net` and returns how many add up several balance rows.
    fn check(net: &Net) -> usize {
        let prob = net.problem();
        let point = net.point();
        let covers = net.covers(policy::CertifiedMode::Vipr);
        let is_listed = net.arcs.iter().all(|arc| arc.cap <= LISTED as i64);
        let witnesses = if covers.is_empty() || !is_listed {
            Vec::new()
        } else {
            net.feasible_points()
        };
        for found in &covers {
            assert!(found.efficacy(&point) > 0.0);
            assert_split_proves(&prob, found);
            for witness in &witnesses {
                assert!(found.satisfies_exact(witness), "{found:?} {witness:?}");
            }
        }

        covers
            .iter()
            .filter(|found| balances(net, found) >= 2)
            .count()
    }

    #[test]
    fn two_node_cover_is_certified_by_both_balance_rows() {
        // Each node needs 3 from supplies of capacity 4 and 5 that an open arc links.
        let mut link = arc(Some(1), Some(0), 4, 2);
        link.open = 1.0;
        let net = Net {
            nodes: 2,
            arcs: vec![arc(None, Some(0), 4, 1), arc(None, Some(1), 5, 5), link],
        };
        assert!(check(&net) >= 1);
    }

    #[test]
    fn certified_mode_keeps_the_multi_node_covers_of_random_networks() {
        for top in [LISTED, 16, 256] {
            let mut certified = 0;
            let mut unchecked = 0;
            for seed in 0..1_024 {
                let net = Net::random(seed, top);
                certified += check(&net);
                unchecked += net.covers(policy::CertifiedMode::Off).len();
            }
            assert!(unchecked >= 64, "{top}: {unchecked}");
            assert!(
                certified * 10 >= unchecked * 9,
                "{top}: {certified} of {unchecked}"
            );
        }
    }

    proptest! {
        #![proptest_config(milp_testkit::proptest_config(256))]

        #[test]
        fn certified_covers_hold_at_every_feasible_point(seed in any::<u64>()) {
            for top in [LISTED, 64] {
                check(&Net::random(seed, top));
            }
        }
    }
}
