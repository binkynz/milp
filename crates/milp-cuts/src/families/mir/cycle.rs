//! Mixed-integer rounding around cycles of potential rows.
//!
//! A potential row `l <= a (v_i - v_j) + g y <= u` bounds the difference of two continuous columns
//! by integer columns `y`. Periodic timetables, big-M sequencing rows, and voltage or height
//! differences have this form. Rounding one such row is useless while its potentials are free, and
//! only a sum around a cycle of the graph with columns as nodes and rows as arcs cancels them all.
//!
//! Traverse the arcs of a cycle with signs `s_e`, scaled by `w_e > 0` to one potential coefficient,
//! and measure every row from one of its sides by the slack `d_e >= 0`. The potentials cancel:
//!
//! `D z = L + P - Q`, where `D z = sum_e s_e w_e g_e y`.
//!
//! `L` adds up the signed sides, `P` the scaled slacks that push the sum up, and `Q` those that push
//! it down. `D` is the greatest common divisor of the integer coefficients, so `z` is an integer
//! form. With `r = L mod D > 0`, every feasible point satisfies
//!
//! `r P + (D - r) Q >= r (D - r)`.
//!
//! One split on `z` proves it. If `z <= floor(L / D)` then `Q >= r + P`, and otherwise
//! `P >= D - r + Q`. The cut reads rows only, never a column bound, so it holds wherever they do.
//!
//! The choice of sides changes `r`. Every pass grows one shortest-path forest under the smaller
//! slack of each arc, takes the cycle that each arc outside the forest closes, and switches sides
//! greedily while that deepens the cut. The forest starts at another node every round, which varies
//! the cycles.
//!
//! # References
//!
//! - Michiel A. Odijk (1996). A constraint generation algorithm for the construction of periodic
//!   railway timetables. Transportation Research Part B 30(6):455-464.
//! - Karl Nachtigall (1996). Periodic network optimization with different arc frequencies. Discrete
//!   Applied Mathematics 69(1-2):1-17.
//! - Niels Lindner, Christian Liebchen (2020). Determining all integer vertices of the PESP polytope
//!   by flipping arcs. In ATMOS 2020, OASIcs 85, 5:1-5:18.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap};

use milp_core::problem::{self, column};
use milp_core::util;
use milp_exact::integer;
use milp_model::kernel::{cut, cut_proof};

use crate::families::flow::extract::split;
use crate::{env as separate, exact};

/// Share (`1 / BUDGET_DIVISOR`) of the pass that cycles may spend.
const BUDGET_DIVISOR: u64 = 2;
/// Most cycle cuts of one pass.
const MAX_CUTS: usize = 64;
/// Fewest cycle cuts worth a round of their own.
const MIN_LEADING_CUTS: usize = 16;
/// Flat rounds after which cycle cuts still lead; many optimal vertices can take two rounds to cut.
const MAX_FLAT_LEADS: u32 = 1;
/// Search distance of the largest useful slack.
const RADIUS: u64 = 1 << 20;
/// Search distance of a step, so that short cycles win among tight ones.
const HOP: u64 = 1 << 8;
/// Largest `(P / (D - r)) + (Q / r)` worth cutting; the cut is violated below one.
const MAX_COST: f64 = 0.95;
/// Least distance of `z` from an integer.
const MIN_FRACTION: f64 = 1e-3;
/// Largest common potential coefficient of a cycle.
const MAX_SCALE: i128 = 1_000_000;
/// Largest modulus of a cycle.
const MAX_MODULUS: i128 = 1 << 32;
/// Sweeps over a cycle that look for a better choice of sides.
const SIDE_SWEEPS: usize = 2;
/// Arcs read by one Cut operation.
const ARCS_PER_OP: usize = 8;

/// Two continuous columns whose difference a row bounds.
#[derive(Clone, Debug)]
struct Arc {
    /// Nodes of the columns with a positive and a negative coefficient.
    ends: [usize; 2],
    scale: i128,
    integers: Vec<(column::Id, i128)>,
    /// The row's lower side, stated as an upper bound on the negated row, and its upper side.
    sides: [Option<separate::BaseInequality>; 2],
}

/// Graph of the potential rows of a formulation, which only its rows determine.
#[derive(Clone, Debug, Default)]
pub(crate) struct CycleIndex {
    arcs: Vec<Arc>,
    /// Arcs at every node.
    incident: Vec<Vec<usize>>,
    /// Largest integer coefficient per unit of potential.
    radius: f64,
}

/// Potential rows as one round reads them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RoundCycles<'a> {
    index: &'a CycleIndex,
    /// Round number, which varies the forest.
    start: usize,
    /// Whether the cycles may have the round to themselves.
    is_leading: bool,
}

impl<'a> RoundCycles<'a> {
    /// Reads `index` after `rounds` rounds, the last `flat_rounds` of which left the bound flat.
    pub(crate) fn new(index: &'a CycleIndex, rounds: u32, flat_rounds: u32) -> Self {
        Self {
            index,
            start: usize::try_from(rounds).unwrap_or(0),
            is_leading: flat_rounds <= MAX_FLAT_LEADS && !index.arcs.is_empty(),
        }
    }

    pub(crate) const fn is_leading(&self) -> bool {
        self.is_leading
    }

    /// Whether `count` rounding cuts of a formulation with cycles leave the round no room for other
    /// families.
    ///
    /// A cycle cut is deep in the slacks of its rows, not in Euclidean distance, so shallow cuts
    /// over few columns would displace it. The bound moves only once many cycles are cut together.
    /// Single-row cuts count as well: big-M rows between potentials gain from the same head start,
    /// even where few cycles close.
    pub(crate) const fn fill_round(&self, count: usize) -> bool {
        self.is_leading && count >= MIN_LEADING_CUTS
    }

    /// Separates the deepest cuts over the cycles this round's forest closes.
    pub(super) fn separate(
        &self,
        env: &separate::SeparationEnv<'_>,
        work: &mut u64,
    ) -> Vec<cut::Cut> {
        self.index.separate(env, self.start, work)
    }
}

/// Potential row read off a base inequality, oriented by its first continuous column.
struct Potential {
    columns: [column::Id; 2],
    scale: i128,
    integers: Vec<(column::Id, i128)>,
    side: usize,
}

impl Potential {
    fn read(problem: &problem::Problem, base: &separate::BaseInequality) -> Option<Self> {
        let mut ends: [Option<(column::Id, i128)>; 2] = [None; 2];
        let mut count = 0_usize;
        for (col, coeff) in base.derivation.terms() {
            if separate::is_continuous_column(problem, col) {
                *ends.get_mut(count)? = Some((col, coeff));
                count = count.saturating_add(1);
            }
        }
        let [Some((first, coeff)), Some((second, other))] = ends else {
            return None;
        };
        if coeff.checked_add(other)? != 0 {
            return None;
        }
        let side = usize::from(coeff > 0);
        let sign = coeff.signum();
        let integers = base
            .derivation
            .terms()
            .filter(|&(col, _)| col != first && col != second)
            .map(|(col, value)| Some((col, value.checked_mul(sign)?)))
            .collect::<Option<_>>()?;

        Some(Self {
            columns: [first, second],
            scale: coeff.checked_abs()?,
            integers,
            side,
        })
    }
}

impl CycleIndex {
    /// Indexes the potential rows of `bases` and returns the work of the scan, which is free for a
    /// formulation without cycles.
    pub(crate) fn build(
        problem: &problem::Problem,
        bases: &[separate::BaseInequality],
    ) -> (Self, u64) {
        type Key = ([column::Id; 2], i128, Vec<(column::Id, i128)>);
        let mut rows: BTreeMap<Key, [Option<separate::BaseInequality>; 2]> = BTreeMap::new();
        let mut ops = 0_u64;
        for base in bases {
            let Some(row) = Potential::read(problem, base) else {
                continue;
            };
            ops = ops.saturating_add(exact::merge_ops(base.derivation.len()));
            let sides = rows
                .entry((row.columns, row.scale, row.integers))
                .or_default();
            if let Some(held) = sides.get_mut(row.side)
                && held
                    .as_ref()
                    .is_none_or(|held| base.derivation.upper() < held.derivation.upper())
            {
                *held = Some(base.clone());
            }
        }

        let mut index = Self::default();
        let mut nodes: BTreeMap<column::Id, usize> = BTreeMap::new();
        for ((columns, scale, integers), sides) in rows {
            let ends = columns.map(|col| {
                let next = nodes.len();
                *nodes.entry(col).or_insert(next)
            });
            index.push(Arc {
                ends,
                scale,
                integers,
                sides,
            });
        }
        if index.radius <= 0.0 || index.is_forest() {
            return (Self::default(), 0);
        }

        (index, ops)
    }

    fn push(&mut self, arc: Arc) {
        let id = self.arcs.len();
        for &node in &arc.ends {
            if self.incident.len() <= node {
                self.incident.resize_with(node.saturating_add(1), Vec::new);
            }
            if let Some(list) = self.incident.get_mut(node) {
                list.push(id);
            }
        }
        for &(_, coeff) in &arc.integers {
            self.radius = self
                .radius
                .max((coeff.unsigned_abs() as f64) / (arc.scale as f64));
        }
        self.arcs.push(arc);
    }

    fn is_forest(&self) -> bool {
        let mut roots: Vec<usize> = (0..self.incident.len()).collect();
        for arc in &self.arcs {
            let [head, tail] = arc.ends.map(|node| find_root(&mut roots, node));
            if head == tail {
                return false;
            }
            if let Some(root) = roots.get_mut(head.max(tail)) {
                *root = head.min(tail);
            }
        }

        true
    }

    /// Separates the deepest cuts over the cycles that a shortest-path forest from node `start`
    /// closes.
    fn separate(
        &self,
        env: &separate::SeparationEnv<'_>,
        start: usize,
        work: &mut u64,
    ) -> Vec<cut::Cut> {
        if self.arcs.is_empty() {
            return Vec::new();
        }
        let deadline = work.saturating_add(env.control.budget / BUDGET_DIVISOR);
        let mut found = self.search(env, start, deadline, work);
        found.sort_by(|left, right| left.cmp_rank(right));
        found.truncate(MAX_CUTS);

        found
            .iter()
            .filter_map(|cycle| self.emit(env, cycle, work))
            .collect()
    }

    fn search(
        &self,
        env: &separate::SeparationEnv<'_>,
        start: usize,
        deadline: u64,
        work: &mut u64,
    ) -> Vec<Cycle> {
        let slacks: Vec<[f64; 2]> = self.arcs.iter().map(|arc| arc.slacks(env)).collect();
        let lengths: Vec<u64> = self
            .arcs
            .iter()
            .zip(&slacks)
            .map(|(arc, &[low, high])| {
                let share = low.min(high) / (arc.scale as f64) / self.radius;
                // Slack beyond the radius cannot be part of a violated cut.
                ((share.min(2.0) * RADIUS as f64) as u64).saturating_add(HOP)
            })
            .collect();
        *work = work.saturating_add(exact::sweep_ops(self.arcs.len().saturating_mul(4)));

        let forest = Forest::grow(self, &lengths, start, work);
        let mut found = Vec::new();
        for (id, &length) in lengths.iter().enumerate() {
            if *work >= deadline || env.is_cancelled() {
                break;
            }
            let Some(steps) = forest.close(self, id, length) else {
                continue;
            };
            // Trying the other side of every arc adds the cycle up again each time.
            *work = work.saturating_add(exact::sweep_ops(steps.len().saturating_mul(steps.len())));
            found.extend(self.round(env, &slacks, steps));
        }

        found
    }

    /// Picks the sides of a cycle and keeps it when its cut is violated.
    fn round(
        &self,
        env: &separate::SeparationEnv<'_>,
        slacks: &[[f64; 2]],
        mut steps: Vec<Step>,
    ) -> Option<Cycle> {
        let mut scale = 1_i128;
        for step in &steps {
            scale = integer::lcm_i128(scale, self.arcs.get(step.arc)?.scale)
                .filter(|&scale| scale <= MAX_SCALE)?;
        }
        let mut sum: BTreeMap<column::Id, i128> = BTreeMap::new();
        for step in &mut steps {
            let arc = self.arcs.get(step.arc)?;
            step.weight = scale.checked_div(arc.scale)?;
            let factor = step.signed(step.weight)?;
            for &(col, coeff) in &arc.integers {
                let slot = sum.entry(col).or_insert(0);
                *slot = slot.checked_add(coeff.checked_mul(factor)?)?;
            }
            let &[low, high] = slacks.get(step.arc)?;
            step.side = usize::from(high < low);
        }
        sum.retain(|_, coeff| *coeff != 0);
        let modulus = i128::try_from(integer::gcd_all_i128(sum.values().copied())).ok()?;
        if !(2..=MAX_MODULUS).contains(&modulus) {
            return None;
        }
        let mut form = Vec::with_capacity(sum.len());
        let mut value = 0.0_f64;
        for (col, coeff) in sum {
            let coeff = coeff.checked_div(modulus)?;
            value += (coeff as f64) * env.relaxation.value(col);
            form.push((col, coeff));
        }
        if (value - value.round()).abs() < MIN_FRACTION {
            return None;
        }

        let mut best = self.rounding(slacks, &steps, modulus)?;
        for _ in 0..SIDE_SWEEPS {
            let before = best.cost;
            for at in 0..steps.len() {
                flip(&mut steps, at);
                match self.rounding(slacks, &steps, modulus) {
                    Some(next) if next.cost < best.cost => best = next,
                    _ => flip(&mut steps, at),
                }
            }
            if best.cost >= before {
                break;
            }
        }

        (best.cost < MAX_COST).then_some(Cycle {
            steps,
            form,
            modulus,
            rounding: best,
        })
    }

    /// Remainder and cost of the cut for the chosen sides, or `None` on overflow. The cost is
    /// infinite when a side is missing or the sides leave nothing to round.
    fn rounding(&self, slacks: &[[f64; 2]], steps: &[Step], modulus: i128) -> Option<Rounding> {
        let mut total = 0_i128;
        let mut pushes = [0.0_f64; 2];
        for step in steps {
            let slack = *slacks.get(step.arc)?.get(step.side)?;
            *pushes.get_mut(usize::from(step.lowers()))? += slack * (step.weight as f64);
            let bound = match self.arcs.get(step.arc)?.sides.get(step.side)? {
                Some(base) if step.side == 0 => base.derivation.upper().checked_neg()?,
                Some(base) => base.derivation.upper(),
                None => 0,
            };
            total = total.checked_add(bound.checked_mul(step.signed(step.weight)?)?)?;
        }
        let rest = total.rem_euclid(modulus);
        let [up, down] = pushes;
        let cost = if rest == 0 {
            f64::INFINITY
        } else {
            up / ((modulus.checked_sub(rest)?) as f64) + down / (rest as f64)
        };

        Some(Rounding {
            floor: total.div_euclid(modulus),
            rest,
            cost,
        })
    }

    /// Adds up the cut of `cycle`, with a certificate when the run wants one.
    fn emit(
        &self,
        env: &separate::SeparationEnv<'_>,
        cycle: &Cycle,
        work: &mut u64,
    ) -> Option<cut::Cut> {
        let rest = cycle.rounding.rest;
        let open = cycle.modulus.checked_sub(rest)?;
        let mut terms = Vec::new();
        let mut upper = rest.checked_mul(open)?.checked_neg()?;
        let mut scope = env.scope.validity;
        for step in &cycle.steps {
            let base = self.side_of(step)?;
            let factor = if step.lowers() { open } else { rest }.checked_mul(step.weight)?;
            for (col, coeff) in base.derivation.terms() {
                terms.push((col, coeff.checked_mul(factor)?));
            }
            upper = upper.checked_add(base.derivation.upper().checked_mul(factor)?)?;
            scope = separate::join_validity(scope, base.validity, env.scope.lineage)?;
        }
        *work = work.saturating_add(exact::merge_ops(terms.len()));
        let deriv = exact::Derivation::raw_exact(terms, upper)?;
        let min_efficacy = env.control.settings.mir.min_efficacy.approximate();
        if env.is_certified_vipr() {
            let slot = cut::SeparatorSlot::Mir;

            return self
                .split(cycle)?
                .into_cut(env, slot, scope, &deriv, work)
                .filter(|found| env.relaxation.is_separated_by(found, min_efficacy));
        }

        separate::finalize_separated(
            &deriv,
            cut::SeparatorSlot::Mir,
            env,
            cut_proof::CutProof::uncertified(env.scope.guard(scope)),
            min_efficacy,
        )
    }

    /// The split on `z` that proves the cut: the rows of `P` when `z` is at most the floor, and
    /// those of `Q` otherwise.
    fn split(&self, cycle: &Cycle) -> Option<split::Split> {
        let modulus = cycle.modulus;
        let mut arms = [Vec::new(), Vec::new()];
        for step in &cycle.steps {
            let weight = modulus.checked_mul(step.weight)?;
            arms.get_mut(usize::from(step.lowers()))?
                .extend(separate::scaled_rows(&self.side_of(step)?.rows, weight)?);
        }
        let rest = cycle.rounding.rest;

        Some(split::Split {
            terms: cycle.form.clone(),
            floor: cycle.rounding.floor,
            arms,
            weights: [
                modulus.checked_mul(modulus.checked_sub(rest)?)?,
                modulus.checked_mul(rest)?,
            ],
        })
    }

    fn side_of(&self, step: &Step) -> Option<&separate::BaseInequality> {
        self.arcs.get(step.arc)?.sides.get(step.side)?.as_ref()
    }
}

impl Arc {
    /// Slack of the lower and the upper side at the relaxation point, infinite for a missing one.
    fn slacks(&self, env: &separate::SeparationEnv<'_>) -> [f64; 2] {
        self.sides.each_ref().map(|side| {
            side.as_ref().map_or(f64::INFINITY, |base| {
                let activity: f64 = base
                    .derivation
                    .terms()
                    .map(|(col, coeff)| (coeff as f64) * env.relaxation.value(col))
                    .sum();
                ((base.derivation.upper() as f64) - activity).max(0.0)
            })
        })
    }

    fn other_end(&self, node: usize) -> usize {
        let [head, tail] = self.ends;
        if head == node { tail } else { head }
    }
}

/// Arc of a cycle with its direction, multiplier, and the side its slack is measured from.
#[derive(Clone, Copy, Debug)]
struct Step {
    arc: usize,
    is_forward: bool,
    weight: i128,
    side: usize,
}

impl Step {
    const fn new(arc: usize, is_forward: bool) -> Self {
        Self {
            arc,
            is_forward,
            weight: 1,
            side: 0,
        }
    }

    fn signed(&self, value: i128) -> Option<i128> {
        if self.is_forward {
            Some(value)
        } else {
            value.checked_neg()
        }
    }

    /// Whether slack on the chosen side pushes the sum around the cycle down.
    const fn lowers(&self) -> bool {
        self.is_forward == (self.side == 1)
    }
}

/// Root of `node` in a union-find forest, halving the path on the way.
fn find_root(roots: &mut [usize], mut node: usize) -> usize {
    while let Some(next) = roots.get(node).copied().filter(|&next| next != node) {
        let above = roots.get(next).copied().unwrap_or(next);
        if let Some(link) = roots.get_mut(node) {
            *link = above;
        }
        node = above;
    }

    node
}

fn flip(steps: &mut [Step], at: usize) {
    if let Some(step) = steps.get_mut(at) {
        step.side ^= 1;
    }
}

/// `L = D * floor + rest`, with the violated cut's cost below one.
#[derive(Clone, Copy, Debug)]
struct Rounding {
    floor: i128,
    rest: i128,
    cost: f64,
}

/// Cycle with a violated rounding; `form` is `z`.
#[derive(Clone, Debug)]
struct Cycle {
    steps: Vec<Step>,
    form: Vec<(column::Id, i128)>,
    modulus: i128,
    rounding: Rounding,
}

impl Cycle {
    /// Orders deeper cuts first, then shorter cycles, then lower arcs.
    fn cmp_rank(&self, other: &Self) -> Ordering {
        self.rounding
            .cost
            .total_cmp(&other.rounding.cost)
            .then_with(|| self.steps.len().cmp(&other.steps.len()))
            .then_with(|| {
                let arcs = |cycle: &Self| cycle.steps.iter().map(|s| s.arc).collect::<Vec<_>>();
                arcs(self).cmp(&arcs(other))
            })
    }
}

/// Shortest-path tree of every component.
struct Forest {
    nodes: Vec<Place>,
}

/// Place of a node in its tree.
#[derive(Clone, Copy, Debug)]
struct Place {
    distance: u64,
    depth: usize,
    /// Arc towards the root.
    link: Option<usize>,
}

impl Forest {
    /// Grows the trees one after another from the unreached nodes at or after `start`, cyclically.
    fn grow(index: &CycleIndex, lengths: &[u64], start: usize, work: &mut u64) -> Self {
        let count = index.incident.len();
        let unreached = Place {
            distance: u64::MAX,
            depth: 0,
            link: None,
        };
        let mut forest = Self {
            nodes: vec![unreached; count],
        };
        let mut heap = BinaryHeap::new();
        let first = start.checked_rem(count).unwrap_or(0);
        for root in (first..count).chain(0..first) {
            let is_reached = |place: &Place| place.distance != u64::MAX;
            if forest.nodes.get(root).is_none_or(is_reached) {
                continue;
            }
            let place = Place {
                distance: 0,
                ..unreached
            };
            if forest.improve(root, place) {
                heap.push(Reverse((0, root)));
            }
            while let Some(Reverse((distance, node))) = heap.pop() {
                let Some(&place) = forest.nodes.get(node) else {
                    continue;
                };
                if place.distance != distance {
                    continue;
                }
                for &id in index.incident.get(node).into_iter().flatten() {
                    let (Some(arc), Some(&length)) = (index.arcs.get(id), lengths.get(id)) else {
                        continue;
                    };
                    let next = arc.other_end(node);
                    let distance = distance.saturating_add(length);
                    let place = Place {
                        distance,
                        depth: place.depth.saturating_add(1),
                        link: Some(id),
                    };
                    if forest.improve(next, place) {
                        heap.push(Reverse((distance, next)));
                    }
                }
            }
        }
        let read = index.arcs.len().saturating_mul(2).div_ceil(ARCS_PER_OP);
        *work = work.saturating_add(util::sat_u64(count.saturating_add(read)));

        forest
    }

    fn improve(&mut self, node: usize, place: Place) -> bool {
        self.nodes
            .get_mut(node)
            .filter(|held| place.distance < held.distance)
            .map(|held| *held = place)
            .is_some()
    }

    /// The cycle that arc `id` closes, unless it lies in the forest or its slack exceeds the radius.
    fn close(&self, index: &CycleIndex, id: usize, length: u64) -> Option<Vec<Step>> {
        let [head, tail] = index.arcs.get(id)?.ends;
        let [from, to] = [self.nodes.get(head)?, self.nodes.get(tail)?];
        let around = from
            .distance
            .saturating_add(to.distance)
            .saturating_add(length);
        if around >= RADIUS || from.link == Some(id) || to.link == Some(id) {
            return None;
        }
        let mut steps = vec![Step::new(id, true)];
        let mut back = Vec::new();
        let (mut low, mut high) = (tail, head);
        // Climb from the deeper end until both paths meet.
        while low != high {
            let is_low = self.nodes.get(low)?.depth >= self.nodes.get(high)?.depth;
            let node = if is_low { low } else { high };
            let link = self.nodes.get(node)?.link?;
            let arc = index.arcs.get(link)?;
            let is_head = arc.ends.first() == Some(&node);
            let above = arc.other_end(node);
            if is_low {
                steps.push(Step::new(link, is_head));
                low = above;
            } else {
                back.push(Step::new(link, !is_head));
                high = above;
            }
        }
        steps.extend(back.into_iter().rev());

        Some(steps)
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{Problem, builder, constraint, objective};
    use milp_core::{clock, domain};
    use milp_model::kernel::{cut, cut_proof, model, structure};
    use milp_model::policy;
    use milp_testkit::prng;

    use crate::env as separate;
    use crate::exact;
    use crate::families::flow::extract::split;

    /// Row `low <= scale * (v[head] - v[tail]) + coeff * y <= high` with its own `y` in `0..=2`.
    #[derive(Clone, Copy, Debug)]
    struct Row {
        head: usize,
        tail: usize,
        scale: i64,
        coeff: i64,
        low: Option<i64>,
        high: Option<i64>,
    }

    fn at<T: Copy>(values: &[T], slot: usize) -> T {
        *values.get(slot).expect("slot in range")
    }

    fn put<T>(values: &mut [T], slot: usize, value: T) {
        *values.get_mut(slot).expect("slot in range") = value;
    }

    fn row(head: usize, tail: usize, coeff: i64, low: i64, high: i64) -> Row {
        Row {
            head,
            tail,
            scale: 1,
            coeff,
            low: Some(low),
            high: Some(high),
        }
    }

    /// Potentials first, then the integer column of every row.
    fn network(nodes: usize, rows: &[Row]) -> Problem {
        let mut b = builder::Builder::new();
        let potentials: Vec<_> = (0..nodes)
            .map(|_| b.add_continuous(-1_000_i64, 1_000_i64).expect("potential"))
            .collect();
        for (tag, row) in (0..).zip(rows) {
            let y = b.add_integer(0, 2).expect("integer");
            let terms = vec![
                (at(&potentials, row.head), row.scale),
                (at(&potentials, row.tail), -row.scale),
                (y, row.coeff),
            ];
            let range = match (row.low, row.high) {
                (Some(low), Some(high)) => domain::Range::between(low, high).expect("range"),
                (Some(low), None) => domain::Range::AtLeast(low),
                (None, Some(high)) => domain::Range::AtMost(high),
                (None, None) => unreachable!("a row keeps a side"),
            };
            let tag = constraint::Origin::Model(constraint::Tag::new(tag));
            b.add_linear_domain(terms, range, tag).expect("row");
        }
        b.add_level(
            objective::Sense::Minimize,
            [(at(&potentials, 0), 1_i64)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");

        b.build().expect("prob")
    }

    fn separate_in(
        prob: &Problem,
        point: &[f64],
        start: u32,
        certified: policy::CertifiedMode,
    ) -> Vec<cut::Cut> {
        let km = model::Model::from_problem(prob).expect("km");
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides = exact::read_col_bound_sides(prob);
        let row_sides = exact::read_row_bound_sides(prob);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_certified(certified);
        let bases = separate::collect_base_inequalities(prob, &row_sides, prob.validity());
        let (index, _) = super::CycleIndex::build(prob, &bases);

        super::RoundCycles::new(&index, start, 0).separate(&env, &mut 0)
    }

    /// Largest value of `potentials . v` over the differences that `rows` allow at `ys`, times
    /// `SCALE`, or `None` when they allow none.
    ///
    /// The cut and the rows only see differences, so `v[0] = 0`. Every vertex of what remains has
    /// two tight differences, and a wide box closes off the rays.
    fn peak(rows: &[Row], ys: &[i64], potentials: [i64; 3]) -> Option<i64> {
        const SCALE: i64 = 6;
        const BOX: i64 = 600;
        let mut limits = Vec::new();
        for node in 1..3 {
            limits.extend([(node, 0, BOX), (0, node, BOX)]);
        }
        for (row, y) in rows.iter().zip(ys) {
            let unit = SCALE / row.scale;
            limits.extend(
                row.high
                    .map(|high| (row.head, row.tail, unit * (high - row.coeff * y))),
            );
            limits.extend(
                row.low
                    .map(|low| (row.tail, row.head, unit * (row.coeff * y - low))),
            );
        }
        let holds = |v: &[i64; 3]| {
            let mut all = limits.iter();
            all.all(|&(i, j, limit)| at(v, i) - at(v, j) <= limit)
        };
        let mut best = None;
        for (seen, &(i, j, first)) in limits.iter().enumerate() {
            for &(k, l, second) in limits.iter().skip(seen + 1) {
                let mut v = [Some(0_i64), None, None];
                for _ in 0..2 {
                    for (up, down, gap) in [(i, j, first), (k, l, second)] {
                        match (at(&v, up), at(&v, down)) {
                            (Some(high), None) => put(&mut v, down, Some(high - gap)),
                            (None, Some(low)) => put(&mut v, up, Some(low + gap)),
                            _ => {}
                        }
                    }
                }
                let [Some(a), Some(b), Some(c)] = v else {
                    continue;
                };
                let v = [a, b, c];
                if holds(&v) {
                    let value = potentials.iter().zip(v).map(|(&p, v)| p * v).sum();
                    best = best.max(Some(value));
                }
            }
        }

        best
    }

    /// Checks every cut at `point` against its certificate and, for three potentials, against each
    /// integer point with the potentials that favor it least. Returns how many there are.
    fn check(nodes: usize, rows: &[Row], point: &[f64], start: u32) -> usize {
        let prob = network(nodes, rows);
        let cuts = separate_in(&prob, point, start, policy::CertifiedMode::Off);
        let certified = separate_in(&prob, point, start, policy::CertifiedMode::Vipr);
        for found in &certified {
            split::tests::assert_split_proves(&prob, found);
            assert_reads_rows_only(found);
        }
        // Only certified cuts are divided by a factor that they share with their bound alone.
        let shape = |cuts: &[cut::Cut]| -> Vec<_> {
            cuts.iter()
                .map(|c| {
                    let terms = c.terms().iter().map(|&(col, a)| (col, i128::from(a)));
                    exact::Derivation::new(terms.collect(), i128::from(c.upper()))
                })
                .collect()
        };
        assert_eq!(shape(&certified), shape(&cuts));
        if nodes != 3 || cuts.is_empty() {
            return cuts.len();
        }
        let count = 3_usize.pow(u32::try_from(rows.len()).expect("rows"));
        for code in 0..count {
            let mut rest = code;
            let ys: Vec<i64> = rows
                .iter()
                .map(|_| {
                    let y = rest % 3;
                    rest /= 3;
                    y as i64
                })
                .collect();
            for found in &cuts {
                let mut potentials = [0_i64; 3];
                let mut fixed = 0_i64;
                for &(col, coeff) in found.terms() {
                    match col.slot().checked_sub(nodes) {
                        Some(row) => fixed += coeff * at(&ys, row),
                        None => put(&mut potentials, col.slot(), coeff),
                    }
                }
                assert_eq!(potentials.iter().sum::<i64>(), 0, "{found:?}");
                if let Some(top) = peak(rows, &ys, potentials) {
                    assert!(
                        top <= 6 * (found.upper() - fixed),
                        "{rows:?} {ys:?} {found:?}"
                    );
                }
            }
        }

        cuts.len()
    }

    /// A certificate without column bounds holds wherever its rows do.
    fn assert_reads_rows_only(found: &cut::Cut) {
        let proof = found.proof().as_split().expect("split proof");
        let mut premises = proof.arms.iter().flat_map(|arm| &arm.premises);
        assert!(
            premises.all(|(premise, _)| !matches!(premise, cut_proof::SplitPremise::Column(_)))
        );
    }

    /// Rows over four potentials and five shared integer columns, two or three to a row, with an
    /// integer point that satisfies them and a relaxed one that mostly fits them tightly.
    fn shared_network(rng: &mut prng::SplitMix64) -> (Problem, Vec<i128>, Vec<f64>) {
        const NODES: usize = 4;
        const SHARED: usize = 5;
        let mut b = builder::Builder::new();
        let mut cols: Vec<_> = (0..NODES)
            .map(|_| b.add_continuous(-1_000_i64, 1_000_i64).expect("potential"))
            .collect();
        cols.extend((0..SHARED).map(|_| b.add_integer(0, 3).expect("integer")));
        let period = rng.range_i64(3, 12);
        let mut whole: Vec<i64> = (0..NODES).map(|_| rng.range_i64(-6, 6)).collect();
        whole.extend((0..SHARED).map(|_| rng.range_i64(0, 3)));
        let mut relaxed: Vec<f64> = (0..NODES).map(|_| rng.range_i64(-6, 6) as f64).collect();
        relaxed.extend((0..SHARED).map(|_| rng.range_i64(0, 6) as f64 / 2.0));
        for tag in (0_u32..).take(rng.range_usize(4, 7)) {
            let head = rng.range_usize(0, NODES - 1);
            let tail = (head + rng.range_usize(1, NODES - 1)) % NODES;
            let first = rng.range_usize(0, SHARED - 1);
            let mut terms = vec![(head, 1), (tail, -1)];
            for step in 0..rng.range_usize(2, 3) {
                let sign = if rng.coin(1, 2) { 1 } else { -1 };
                let col = NODES + (first + step) % SHARED;
                terms.push((col, sign * period * rng.range_i64(1, 2)));
            }
            let kept: i64 = terms.iter().map(|&(c, a)| a * at(&whole, c)).sum();
            let aimed: f64 = terms.iter().map(|&(c, a)| a as f64 * at(&relaxed, c)).sum();
            let low = kept.min(aimed.floor() as i64);
            let high = kept.max(aimed.ceil() as i64);
            let terms = terms.iter().map(|&(c, a)| (at(&cols, c), a)).collect();
            let tag = constraint::Origin::Model(constraint::Tag::new(tag));
            let range = domain::Range::between(low, high).expect("range");
            b.add_linear_domain(terms, range, tag).expect("row");
        }
        b.add_level(
            objective::Sense::Minimize,
            [(at(&cols, 0), 1_i64)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");

        (
            b.build().expect("prob"),
            whole.into_iter().map(i128::from).collect(),
            relaxed,
        )
    }

    /// Rows that hold at a random point, mostly tight on one side. A few carry a second modulus,
    /// miss a side, or scale their potentials.
    fn random_network(rng: &mut prng::SplitMix64, nodes: usize) -> (Vec<Row>, Vec<f64>) {
        let period = rng.range_i64(3, 12);
        let mut point: Vec<f64> = (0..nodes).map(|_| rng.range_i64(-6, 6) as f64).collect();
        let mut rows = Vec::new();
        for _ in 0..rng.range_usize(nodes, nodes + 1) {
            let head = rng.range_usize(0, nodes - 1);
            let tail = (head + rng.range_usize(1, nodes - 1)) % nodes;
            let scale = if rng.coin(1, 6) {
                rng.range_i64(2, 3)
            } else {
                1
            };
            let coeff =
                period * if rng.coin(1, 6) { 2 } else { 1 } * scale + i64::from(rng.coin(1, 12));
            let share = rng.range_i64(0, 2 * coeff.abs());
            let tension = scale * (at(&point, head) - at(&point, tail)) as i64 + share;
            let span = rng.range_i64(0, period);
            let is_low = rng.coin(1, 2);
            let slack = if rng.coin(1, 4) {
                rng.range_i64(0, 2)
            } else {
                0
            };
            let low = tension - if is_low { slack } else { span };
            let high = tension + if is_low { span } else { slack };
            let keeps = [rng.coin(9, 10) || is_low, rng.coin(9, 10) || !is_low];
            rows.push(Row {
                head,
                tail,
                scale,
                coeff,
                low: keeps[0].then_some(low),
                high: keeps[1].then_some(high),
            });
            point.push(share as f64 / coeff as f64);
        }

        (rows, point)
    }

    #[test]
    fn a_triangle_of_periodic_rows_is_rounded() {
        // Every tension is 4 modulo 10, so the period multiples add up to 12, which is no multiple
        // of 10; with slack 1 a row, only `y0 + y1 + y2 = 1` comes close.
        let rows = [
            row(0, 1, 10, 4, 5),
            row(1, 2, 10, 4, 5),
            row(2, 0, 10, 4, 5),
        ];
        let point = [0.0, 0.0, 0.0, 0.4, 0.4, 0.4];

        assert_eq!(check(3, &rows, &point, 0), 1);
    }

    #[test]
    fn sequencing_rows_around_a_cycle_give_an_integer_cut() {
        // `v_i - v_j + 9 y >= 4` around a triangle: `9 (y0 + y1 + y2) >= 12`, so two must be on.
        let rows = [(0, 1), (1, 2), (2, 0)].map(|(head, tail)| Row {
            high: None,
            ..row(head, tail, 9, 4, 0)
        });
        let share = 4.0 / 9.0;
        let point = [0.0, 0.0, 0.0, share, share, share];
        let prob = network(3, &rows);
        let cuts = separate_in(&prob, &point, 0, policy::CertifiedMode::Off);
        let [found] = cuts.as_slice() else {
            panic!("{cuts:?}");
        };

        assert!(found.terms().iter().all(|&(_, coeff)| coeff == -1));
        assert_eq!((found.terms().len(), found.upper()), (3, -2));
        assert_eq!(check(3, &rows, &point, 0), 1);
    }

    #[test]
    fn a_tree_of_potential_rows_has_no_cycles() {
        let rows = [row(0, 1, 10, 4, 5), row(1, 2, 10, 4, 5)];
        let prob = network(3, &rows);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let (index, ops) = super::CycleIndex::build(&prob, &bases);

        assert!(index.arcs.is_empty());
        assert_eq!(ops, 0);
    }

    #[test]
    fn a_flat_bound_hands_the_round_back() {
        let rows = [(0, 1), (1, 2), (2, 0)].map(|(i, j)| row(i, j, 10, 4, 5));
        let prob = network(3, &rows);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let (index, _) = super::CycleIndex::build(&prob, &bases);
        let fills =
            |flat_rounds, count| super::RoundCycles::new(&index, 5, flat_rounds).fill_round(count);

        assert!(fills(0, super::MIN_LEADING_CUTS));
        assert!(fills(super::MAX_FLAT_LEADS, super::MIN_LEADING_CUTS));
        assert!(!fills(super::MAX_FLAT_LEADS + 1, super::MIN_LEADING_CUTS));
        assert!(!fills(0, super::MIN_LEADING_CUTS - 1));
    }

    #[test]
    fn cycles_with_shared_integer_columns_are_certified_from_rows_alone() {
        let mut rng = prng::SplitMix64::new(105);
        let mut count = 0_usize;
        let mut widest = 0_usize;
        for round in 0..6_000 {
            let (prob, whole, relaxed) = shared_network(&mut rng);
            for found in separate_in(&prob, &relaxed, round, policy::CertifiedMode::Vipr) {
                split::tests::assert_split_proves(&prob, &found);
                assert_reads_rows_only(&found);
                assert!(found.satisfies_exact(&whole), "{found:?} {whole:?}");
                let proof = found.proof().as_split().expect("split proof");
                widest = widest.max(proof.disjunction.len());
                count += 1;
            }
        }

        assert!(count >= 1_000, "{count}");
        assert!(widest >= 3, "{widest}");
    }

    #[test]
    #[should_panic(expected = "upper <= ")]
    fn a_tightened_cycle_cut_loses_its_certificate() {
        let rows = [(0, 1), (1, 2), (2, 0)].map(|(i, j)| row(i, j, 10, 4, 5));
        let prob = network(3, &rows);
        let point = [0.0, 0.0, 0.0, 0.4, 0.4, 0.4];
        let cuts = separate_in(&prob, &point, 0, policy::CertifiedMode::Vipr);
        let [found] = cuts.as_slice() else {
            unreachable!("one cycle");
        };
        split::tests::assert_split_proves(&prob, found);
        let forged = cut::Cut::new(
            found.slot(),
            found.terms().to_vec(),
            found.upper() - 1,
            found.proof().clone(),
        )
        .expect("cut");

        split::tests::assert_split_proves(&prob, &forged);
    }

    #[test]
    fn random_cuts_are_certified_and_keep_every_feasible_point() {
        for (seed, nodes, models) in [(103, 3, 4_000), (104, 5, 4_000)] {
            let mut rng = prng::SplitMix64::new(seed);
            let found: usize = (0..models)
                .map(|round| {
                    let (rows, point) = random_network(&mut rng, nodes);
                    check(nodes, &rows, &point, round)
                })
                .sum();

            assert!(found >= 1_000, "{nodes}: {found}");
        }
    }
}
