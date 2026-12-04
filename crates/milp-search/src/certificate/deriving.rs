//! Lazy, memoized derivation of branch-and-bound proof lines.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use num_rational::BigRational;
use num_traits::{One as _, Signed as _};

use milp_core::space::{change, node};
use milp_core::{certificate, cut};

use crate::certificate as cert;
use crate::certificate::problem::{self, boxed, mapped, objective, sides};
use crate::certificate::replaying::{arena, lazy};
use crate::certificate::searching::{collected, reason, recorded, tree};

/// Memoized line-derivation engine for writing a branch-and-bound search proof.
pub struct Deriving<'d> {
    problem: &'d problem::Problem,
    mapped: &'d mapped::Mapped,
    sides: &'d sides::Sides,
    collected: &'d collected::Collected,
    tree: &'d tree::Tree,
    objective: &'d objective::Objective,
    memo: RefCell<tree::Memo<'d>>,
}

impl<'d> Deriving<'d> {
    // How many of a fixing's owner's readings are tried, latest first.
    const TRIED: usize = 4;
    // How many of a node's best readings it keeps for its leaves to try.
    const RANKED: usize = 4;

    /// Creates a derivation engine writing into `arena` over the collected search state.
    pub fn new(
        (problem, mapped, sides): (&'d problem::Problem, &'d mapped::Mapped, &'d sides::Sides),
        (collected, tree): (&'d collected::Collected, &'d tree::Tree),
        objective: &'d objective::Objective,
        arena: &'d mut arena::Arena,
    ) -> Deriving<'d> {
        Deriving {
            problem,
            mapped,
            sides,
            collected,
            tree,
            objective,
            memo: RefCell::new(tree::Memo::new(arena)),
        }
    }

    /// Returns the collected search sink data.
    pub fn collected(&self) -> &'d collected::Collected {
        self.collected
    }

    /// Returns the globally valid shared column sides.
    pub fn shared(&self) -> &'d sides::Sides {
        self.sides
    }

    /// Returns the objective metadata and cutoff helper.
    pub fn objective(&self) -> &'d objective::Objective {
        self.objective
    }

    /// Returns the reconstructed branch-and-bound search tree.
    pub fn tree(&self) -> &'d tree::Tree {
        self.tree
    }

    /// Returns the stated problem being proved.
    pub fn problem(&self) -> &'d problem::Problem {
        self.problem
    }

    /// Returns the engine-to-file scaling map.
    pub fn mapped(&self) -> &'d mapped::Mapped {
        self.mapped
    }

    /// Returns `true` if the underlying proof arena exceeded its configured byte cap.
    pub fn exceeded(&self) -> bool {
        self.memo.borrow().arena.exceeded()
    }

    /// Appends a derived line to the proof arena and returns its index.
    pub fn push(
        &self,
        constraint: (cert::Sense, BigRational, Option<Vec<(usize, BigRational)>>),
        reason: reason::Reason,
    ) -> certificate::Line {
        self.memo.borrow_mut().arena.push(constraint, reason)
    }

    /// Appends a derived line whose name starts with `prefix` and returns its index.
    pub fn named(
        &self,
        prefix: &str,
        constraint: (cert::Sense, BigRational, Option<Vec<(usize, BigRational)>>),
        reason: reason::Reason,
    ) -> certificate::Line {
        self.memo
            .borrow_mut()
            .arena
            .named(prefix, constraint, reason)
    }

    /// Returns the stated row for cut or learned record `at` valid at `lineage`, deriving it once.
    pub fn record(&self, at: cut::RowRef, lineage: &[node::NodeId]) -> Option<Rc<cert::Row>> {
        let derived = self.collected.derived();
        self.collected
            .record(at)
            .iter()
            .filter(|index| {
                derived
                    .get(**index)
                    .is_some_and(|(_, derivation)| lineage.starts_with(derivation.lineage()))
            })
            .find_map(|index| self.recorded(*index))
    }

    /// Attempts to derive every recorded cut or learned row and returns `(stated, kept, entered)` counts by family.
    pub fn every(&self) -> BTreeMap<&'static str, (usize, usize, usize)> {
        let mut counted: BTreeMap<&'static str, (usize, usize, usize)> = BTreeMap::new();
        for (index, (_, derivation)) in self.collected.derived().iter().enumerate() {
            let family = derivation
                .family()
                .map_or("learned", |family| family.name());
            let stated = self.recorded(index).is_some();
            let (count, kept, entered) = counted.entry(family).or_default();
            *count += usize::from(stated);
            *kept += 1;
            *entered += 1;
        }
        for family in self.collected.unstated().values() {
            let family = family.map_or("learned", |family| family.name());
            counted.entry(family).or_default().2 += 1;
        }

        counted
    }

    /// Returns the cutoff assumption line, writing it on first use.
    pub fn cutoff(&self) -> Option<certificate::Line> {
        self.below()
    }

    /// Returns the branching assumption line for `child`, writing it on first use.
    pub fn assumption(&self, child: node::NodeId) -> Option<certificate::Line> {
        if let Some(line) = self.memo.borrow().assumed.get(&child) {
            return Some(*line);
        }
        let change = self.tree.own(child)?;
        let (column, side, value) = self.side(change);
        let sense = match side {
            cert::Side::Lower => cert::Sense::AtLeast,
            cert::Side::Upper => cert::Sense::AtMost,
        };
        let line = self.push(
            (sense, value, Some(vec![(column, BigRational::one())])),
            reason::Reason::Asm,
        );
        self.memo.borrow_mut().assumed.insert(child, line);

        Some(line)
    }

    /// Returns the cutoff assumption line if a derivation has already emitted it.
    pub fn assumed(&self) -> Option<certificate::Line> {
        self.memo.borrow().below.flatten()
    }

    /// Derives and memoizes a bound step at its owning node over the lines visible in `scope`.
    pub fn step(
        &self,
        lineage: &[node::NodeId],
        step: &certificate::Step,
        scope: &lazy::Lazy<'_, 'd>,
    ) -> Option<(certificate::Line, BigRational)> {
        let owner = tree::Owner::of(lineage, step.depth())?;
        let change = step.change();
        let (column, side, _) = self.side(change);
        let key = (owner, (column, side, change.value()), step.premise());
        if let Some(known) = self.memo.borrow().steps.get(&key) {
            return known.clone();
        }
        // Marked unstated while it is derived, so no derivation reads itself.
        self.memo.borrow_mut().steps.insert(key, None);
        let derived = self.derive(owner, lineage, step, scope);
        self.memo.borrow_mut().steps.insert(key, derived.clone());

        derived
    }

    /// Returns the strongest candidate reading indices (infeasibilities first, then highest bounds).
    pub fn ranked(&self, indices: impl Iterator<Item = usize>) -> Vec<usize> {
        let readings = self.collected.readings();
        let mut ranked: Vec<(usize, Option<BigRational>)> = indices
            .filter_map(|index| {
                let reading = readings.get(index)?;
                let value = match reading.kind() {
                    certificate::Kind::Infeasible => None,
                    certificate::Kind::Bound => Some(self.mapped.value(&reading.value())),
                };
                Some((index, value))
            })
            .collect();
        ranked.sort_by(|(left, low), (right, high)| match (low, high) {
            (None, None) => left.cmp(right),
            (None, Some(_)) => std::cmp::Ordering::Less,
            (Some(_), None) => std::cmp::Ordering::Greater,
            (Some(low), Some(high)) => high.cmp(low).then(right.cmp(left)),
        });
        ranked.dedup_by_key(|(index, _)| *index);

        ranked
            .into_iter()
            .take(Deriving::RANKED)
            .map(|(index, _)| index)
            .collect()
    }

    /// Derives and memoizes the proof outcome of the `index`-th collected reading.
    pub fn reading(&self, index: usize) -> Option<tree::Proved> {
        if let Some(known) = self.memo.borrow().readings.get(&index) {
            return known.clone();
        }
        let proved = self.read(index);
        self.memo
            .borrow_mut()
            .readings
            .insert(index, proved.clone());

        proved
    }

    /// Derives and memoizes the absurdity proof for the `index`-th emptied close.
    pub fn emptied(&self, index: usize) -> Option<tree::Proved> {
        if let Some(known) = self.memo.borrow().emptied.get(&index) {
            return known.clone();
        }
        let proved = emptying::Emptying::new(self).empty(index);
        self.memo.borrow_mut().emptied.insert(index, proved.clone());

        proved
    }

    /// Converts an engine bound change into `(column, side, value)` in file units.
    pub fn side(&self, change: change::Change) -> (usize, cert::Side, BigRational) {
        let column = change.column().slot();
        let side = match change.side() {
            milp_simplex::bound::Side::Lower => cert::Side::Lower,
            milp_simplex::bound::Side::Upper => cert::Side::Upper,
        };

        (column, side, self.mapped.side(column, change.value()))
    }

    fn recorded(&self, index: usize) -> Option<Rc<cert::Row>> {
        if let Some(known) = self.memo.borrow().records.get(&index) {
            return known.clone();
        }
        // Marked unstated while it is derived, so no derivation reads itself.
        self.memo.borrow_mut().records.insert(index, None);
        let stated = self
            .collected
            .derived()
            .get(index)
            .and_then(|(_, derivation)| recorded::Recorded::new(self).state(derivation));
        self.memo.borrow_mut().records.insert(index, stated.clone());

        stated
    }

    // Records' rows by their lines for a derivation at `lineage`; none where one states none.
    fn stated(
        &self,
        records: Vec<(cut::RowRef, BigRational)>,
        lineage: &[node::NodeId],
    ) -> Option<Vec<(Rc<cert::Row>, BigRational)>> {
        records
            .into_iter()
            .map(|(at, multiplier)| Some((self.record(at, lineage)?, multiplier)))
            .collect()
    }

    fn derive(
        &self,
        owner: tree::Owner,
        lineage: &[node::NodeId],
        step: &certificate::Step,
        scope: &lazy::Lazy<'_, 'd>,
    ) -> Option<(certificate::Line, BigRational)> {
        let change = step.change();
        let (column, side, value) = self.side(change);
        match step.premise() {
            certificate::Premise::Branch => {
                let tree::Owner::Node(id) = owner else {
                    return None;
                };
                if self.tree.own(id) != Some(change) {
                    return None;
                }
                self.assumption(id).map(|line| (line, value))
            }
            certificate::Premise::Row(row) => {
                let index = self.mapped.index(row)?;
                let derivation = boxed::Boxed::new(self.problem).side(
                    (column, side, value.clone()),
                    index,
                    scope,
                    certificate::Line::new(0),
                )?;
                let line = self.push(
                    (
                        derivation.constraint().sense(),
                        derivation.constraint().rhs().clone(),
                        Some(vec![(column, BigRational::one())]),
                    ),
                    derivation.reason().clone(),
                );
                Some((line, value))
            }
            certificate::Premise::Record(at) => {
                let depth = usize::try_from(step.depth()).ok()?;
                let owned = lineage.get(..=depth).unwrap_or(lineage);
                let row = self.record(at, owned)?;
                let derivation = boxed::Boxed::new(self.problem).stated(
                    (column, side, value.clone()),
                    &row,
                    scope,
                    certificate::Line::new(0),
                )?;
                let line = self.push(
                    (
                        derivation.constraint().sense(),
                        derivation.constraint().rhs().clone(),
                        Some(vec![(column, BigRational::one())]),
                    ),
                    derivation.reason().clone(),
                );
                Some((line, value))
            }
            certificate::Premise::ReducedCost(_) | certificate::Premise::Fixing(_) => {
                self.fixed(owner, lineage, step)
            }
            certificate::Premise::Objective(_)
            | certificate::Premise::Cap(_)
            | certificate::Premise::Unstated => None,
        }
    }

    // A reduced-cost fixing from a reading of its owner taken before it, under the cutoff's
    // assumption: the latest such readings are tried, and the first that reaches the step's
    // value states it.
    fn fixed(
        &self,
        owner: tree::Owner,
        lineage: &[node::NodeId],
        step: &certificate::Step,
    ) -> Option<(certificate::Line, BigRational)> {
        let below = self.below()?;
        let candidates: &[usize] = match owner {
            tree::Owner::Root => self.tree.rooted(),
            tree::Owner::Node(id) => self.tree.readings(id),
        };
        let (column, side, value) = self.side(step.change());
        let readings = self.collected.readings();
        let before = candidates
            .iter()
            .rev()
            .filter_map(|index| readings.get(*index))
            .filter(|reading| {
                reading.kind() == certificate::Kind::Bound
                    && !reading
                        .steps()
                        .iter()
                        .any(|own| own.change() == step.change() && own.premise() == step.premise())
                    && lineage.starts_with(reading.lineage())
            })
            .take(Deriving::TRIED);
        for reading in before {
            let stepped = stepped::Stepped::of(reading.steps(), self.mapped);
            let scope = lazy::Lazy::new(
                self,
                (reading.lineage(), reading.steps(), &stepped),
                reading.steps().len(),
            );
            let held = held::Held::new(
                self.collected.base().unwrap_or_default(),
                reading,
                self.mapped,
            );
            let Some((rows, records)) = self.mapped.weighed(reading) else {
                continue;
            };
            let Some(stated) = self.stated(records, reading.lineage()) else {
                continue;
            };
            let fixing = fixing::Fixing::new(self.problem, self.objective);
            let Some((sense, reason)) = fixing.derive(
                (column, side, &value),
                (rows, stated),
                (&scope, &held),
                below,
            ) else {
                continue;
            };
            let line = self.push(
                (
                    sense,
                    value.clone(),
                    Some(vec![(column, BigRational::one())]),
                ),
                reason,
            );
            return Some((line, value));
        }

        None
    }

    fn read(&self, index: usize) -> Option<tree::Proved> {
        let reading = self.collected.readings().get(index)?;
        let stepped = stepped::Stepped::of(reading.steps(), self.mapped);
        let scope = lazy::Lazy::new(
            self,
            (reading.lineage(), reading.steps(), &stepped),
            reading.steps().len(),
        );
        let held = held::Held::new(
            self.collected.base().unwrap_or_default(),
            reading,
            self.mapped,
        );
        let (rows, records) = self.mapped.weighed(reading)?;
        let stated = self.stated(records, reading.lineage())?;
        match reading.kind() {
            certificate::Kind::Infeasible => {
                let negated: Vec<(usize, BigRational)> =
                    rows.iter().map(|(at, value)| (*at, -value)).collect();
                let opposed: Vec<(Rc<cert::Row>, BigRational)> = stated
                    .iter()
                    .map(|(row, value)| (Rc::clone(row), -value))
                    .collect();
                for (rows, stated) in [(rows, stated), (negated, opposed)] {
                    let Ok((listed, rhs)) =
                        combination::Combination::over(rows, stated, Vec::new()).derive(
                            self.problem,
                            &scope,
                            Some(&held as &dyn cert::Holding),
                        )
                    else {
                        continue;
                    };
                    if rhs.is_positive() {
                        let line = self.push(
                            (cert::Sense::AtLeast, rhs, Some(Vec::new())),
                            reason::Reason::Lin(listed),
                        );
                        return Some(tree::Proved::Absurd(line));
                    }
                }
                None
            }
            certificate::Kind::Bound => {
                let (listed, rhs) =
                    combination::Combination::over(rows, stated, self.objective.target().to_vec())
                        .derive(self.problem, &scope, Some(&held as &dyn cert::Holding))
                        .ok()?;
                let line = self.push(
                    (cert::Sense::AtLeast, rhs.clone(), self.objective.over()),
                    reason::Reason::Lin(listed),
                );
                let mut memo = self.memo.borrow_mut();
                Some(self.objective.rounded(memo.arena, line, &rhs))
            }
        }
    }

    // The cutoff's assumption, written once when a derivation first reads it.
    fn below(&self) -> Option<certificate::Line> {
        if let Some(known) = self.memo.borrow().below {
            return known;
        }
        let mut memo = self.memo.borrow_mut();
        let line = self.objective.below(memo.arena);
        memo.below = Some(line);

        line
    }
}

pub(crate) mod proving {
    //! Bottom-up branch-and-bound proof tree discharge.
    //!
    //! # References
    //!
    //! - K. K. H. Cheung, A. Gleixner, D. E. Steffy (2017). Verifying integer programming results. In IPCO 2017, Lecture Notes in Computer Science 10328, Springer, pp. 148-160.

    use std::collections::BTreeMap;

    use num_rational::BigRational;
    use num_traits::One as _;

    use milp_core::space::node;
    use milp_simplex::bound;

    use crate::certificate::searching::{reason, tree};
    use crate::certificate::{self, deriving};

    /// Flattens a recorded branch-and-bound tree into derived proof lines and tracks leaf closure counts.
    pub struct Proving<'p, 'd> {
        deriving: &'p deriving::Deriving<'d>,
        leaves: BTreeMap<(&'static str, &'static str), usize>,
    }

    impl<'p, 'd> Proving<'p, 'd> {
        /// Creates a tree prover backed by `deriving`.
        pub fn new(deriving: &'p deriving::Deriving<'d>) -> Proving<'p, 'd> {
            Proving {
                deriving,
                leaves: BTreeMap::new(),
            }
        }

        /// Returns leaf counts grouped by `(closing_site, proof_kind)` from the last [`Self::root`] call.
        pub fn leaves(&self) -> &BTreeMap<(&'static str, &'static str), usize> {
            &self.leaves
        }

        /// Discharges the search tree up to the root, short-circuiting if root readings already reach `enough`.
        pub fn root(&mut self, enough: Option<&BigRational>) -> Option<tree::Proved> {
            let rooted = self
                .deriving
                .ranked(self.deriving.tree().rooted().iter().copied());
            let shared = self.first(&rooted);
            // A root reading that already reaches what is claimed needs no tree below it.
            let reached = match (&shared, enough) {
                (Some(tree::Proved::Absurd(_)), _) => true,
                (Some(tree::Proved::Bound(_, value)), Some(enough)) => value >= enough,
                (Some(tree::Proved::Bound(..)) | None, _) => false,
            };
            let Some(root) = self.deriving.tree().root().filter(|_| !reached) else {
                return shared;
            };
            let mut proved: BTreeMap<node::NodeId, Option<tree::Proved>> = BTreeMap::new();
            let mut inherited: BTreeMap<node::NodeId, Vec<usize>> = BTreeMap::new();
            let mut stack = vec![tree::Frame::Enter(root, rooted)];
            while let Some(frame) = stack.pop() {
                if self.deriving.exceeded() {
                    return None;
                }
                match frame {
                    tree::Frame::Enter(at, above) => {
                        let own = self.deriving.tree().readings(at).iter().copied();
                        let held = self.deriving.ranked(above.into_iter().chain(own));
                        match self.deriving.tree().children(at).copied() {
                            Some([(first, _), (second, _)]) => {
                                inherited.insert(at, held.clone());
                                stack.push(tree::Frame::Exit(at));
                                stack.push(tree::Frame::Enter(second, held.clone()));
                                stack.push(tree::Frame::Enter(first, held));
                            }
                            None => {
                                let emptied: Vec<usize> = self.deriving.tree().emptied(at).to_vec();
                                let kept = !emptied.is_empty();
                                let closed = emptied
                                    .into_iter()
                                    .find_map(|index| self.deriving.emptied(index));
                                let (leaf, by) = match closed {
                                    Some(closed) => (Some(closed), "emptied"),
                                    None => {
                                        let read = self.first(&held);
                                        let by = match (&read, kept) {
                                            (Some(tree::Proved::Absurd(_)), _) => "absurd",
                                            (Some(tree::Proved::Bound(..)), false) => "bound",
                                            (Some(tree::Proved::Bound(..)), true) => {
                                                "bound-unstated"
                                            }
                                            (None, _) => "none",
                                        };
                                        (read, by)
                                    }
                                };
                                let site = self
                                    .deriving
                                    .collected()
                                    .sites()
                                    .get(&at)
                                    .map_or("open", |site| site.name());
                                *self.leaves.entry((site, by)).or_default() += 1;
                                proved.insert(at, leaf);
                            }
                        }
                    }
                    tree::Frame::Exit(at) => {
                        let split = self.split(at, &proved);
                        let proof = match split {
                            Some(split) => Some(split),
                            None => {
                                let held = inherited.remove(&at).unwrap_or_default();
                                self.first(&held)
                            }
                        };
                        proved.insert(at, proof);
                    }
                }
            }

            if self.deriving.exceeded() {
                return None;
            }

            proved.remove(&root).flatten()
        }

        // The proof of the first of `ranked` that states one: the best, unless a line it reads is
        // unstated.
        fn first(&mut self, ranked: &[usize]) -> Option<tree::Proved> {
            ranked
                .iter()
                .find_map(|index| self.deriving.reading(*index))
        }

        // The lesser of the two children's proofs, by splitting on the node's branching.
        fn split(
            &mut self,
            at: node::NodeId,
            proved: &BTreeMap<node::NodeId, Option<tree::Proved>>,
        ) -> Option<tree::Proved> {
            let [(first, made), (second, _)] = *self.deriving.tree().children(at)?;
            let (below, above) = match made.side() {
                bound::Side::Upper => (first, second),
                bound::Side::Lower => (second, first),
            };
            let lower = proved.get(&below)?.clone()?;
            let upper = proved.get(&above)?.clone()?;
            let at_below = self.deriving.assumption(below)?;
            let at_above = self.deriving.assumption(above)?;
            let vector = self.deriving.objective().vector();
            let (rhs, terms) = match (&lower, &upper) {
                (tree::Proved::Absurd(_), tree::Proved::Absurd(_)) => {
                    (BigRational::one(), Some(Vec::new()))
                }
                (tree::Proved::Absurd(_), tree::Proved::Bound(_, value))
                | (tree::Proved::Bound(_, value), tree::Proved::Absurd(_)) => {
                    (value.clone(), vector)
                }
                (tree::Proved::Bound(_, left), tree::Proved::Bound(_, right)) => {
                    (left.min(right).clone(), vector)
                }
            };
            let absurd = matches!(
                (&lower, &upper),
                (tree::Proved::Absurd(_), tree::Proved::Absurd(_))
            );
            let line = self.deriving.push(
                (certificate::Sense::AtLeast, rhs.clone(), terms),
                reason::Reason::Uns {
                    first: (lower.line(), at_below),
                    second: (upper.line(), at_above),
                },
            );

            Some(match absurd {
                true => tree::Proved::Absurd(line),
                false => tree::Proved::Bound(line, rhs),
            })
        }
    }
}

pub(crate) mod splitting {
    //! Derivation of split cuts into complementary assumptions and `uns` discharge lines.
    //!
    //! # References
    //!
    //! - K. K. H. Cheung, A. Gleixner, D. E. Steffy (2017). Verifying integer programming results. In IPCO 2017, Lecture Notes in Computer Science 10328, Springer, pp. 148-160.

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One as _, Signed as _, Zero as _};

    use milp_core::certificate;
    use milp_core::certificate::derivation;
    use milp_simplex::bound;

    use crate::certificate as cert;
    use crate::certificate::deriving::{self, combination, summed};
    use crate::certificate::replaying::lazy;
    use crate::certificate::searching::reason;

    /// Emits VIPR split-cut derivations (`asm`, per-arm `lin`, `uns`, and final scaling/rounding).
    pub struct Splitting<'r, 'd> {
        deriving: &'r deriving::Deriving<'d>,
    }

    impl<'r, 'd> Splitting<'r, 'd> {
        /// Creates a split-cut prover backed by `deriving`.
        pub fn new(deriving: &'r deriving::Deriving<'d>) -> Splitting<'r, 'd> {
            Splitting { deriving }
        }

        /// Derives `split` up to the entered row named with `prefix`, returning `(line, rhs)` if verified.
        pub fn state(
            &self,
            split: &derivation::Split,
            (entered, bound): (&[(usize, BigRational)], &BigRational),
            (lineage, scope): (&[milp_core::space::node::NodeId], &lazy::Lazy<'_, 'd>),
            prefix: &str,
        ) -> Option<(certificate::Line, BigRational)> {
            let mapped = self.deriving.mapped();
            let problem = self.deriving.problem();
            let (disjunction, beta) = (split.disjunction().terms(), split.disjunction().rhs());
            let assumed = mapped.terms(
                disjunction
                    .iter()
                    .map(|(id, value)| (*id, BigInt::from(*value))),
            );
            // The split is the format's only where it is integral over integer columns alone.
            if assumed
                .iter()
                .any(|(column, value)| !problem.is_integer(*column) || !value.is_integer())
            {
                return None;
            }
            let (row, upper) = (split.row().terms(), split.row().rhs());
            let row = mapped.terms(row.iter().map(|(id, value)| (*id, BigInt::from(*value))));
            let upper = BigRational::from_integer(BigInt::from(upper));
            let below = BigRational::from_integer(BigInt::from(beta));
            let above = &below + BigRational::one();
            let negated: Vec<(usize, BigRational)> = row
                .iter()
                .map(|(column, value)| (*column, -value.clone()))
                .collect();
            // An assumption no line reads is harmless: a refused split leaves lines nothing reads.
            let first = self.deriving.push(
                (cert::Sense::AtMost, below.clone(), Some(assumed.clone())),
                reason::Reason::Asm,
            );
            let second = self.deriving.push(
                (cert::Sense::AtLeast, above.clone(), Some(assumed.clone())),
                reason::Reason::Asm,
            );
            let mut lines = Vec::with_capacity(2);
            for (place, arm) in split.arms().iter().enumerate() {
                let scale = BigRational::from_integer(BigInt::from(arm.scale()));
                if !scale.is_positive() {
                    return None;
                }
                let mut sum = summed::Summed::default();
                for (premise, weight) in arm.weights() {
                    let weight = BigRational::from_integer(BigInt::from(*weight)) / &scale;
                    if weight.is_negative() {
                        return None;
                    }
                    match premise {
                        derivation::Premised::Assumed => match place {
                            0 => sum.add(first, -weight, (&assumed, &below)),
                            _ => sum.add(second, weight, (&assumed, &above)),
                        },
                        derivation::Premised::Column {
                            column,
                            side,
                            value,
                        } => {
                            let column = column.slot();
                            let side = Splitting::side(*side);
                            let held = mapped.side(column, *value);
                            let (at, stated) =
                                cert::Picking::pick(scope, column, side, Some(&held))
                                    .or_else(|| cert::Picking::pick(scope, column, side, None))?;
                            let reaches = match side {
                                cert::Side::Lower => stated >= held,
                                cert::Side::Upper => stated <= held,
                            };
                            if !reaches {
                                return None;
                            }
                            let multiplier = match side {
                                cert::Side::Lower => &weight * mapped.scale(column),
                                cert::Side::Upper => -(&weight * mapped.scale(column)),
                            };
                            sum.add(at, multiplier, (&[(column, BigRational::one())], &stated));
                        }
                        derivation::Premised::Row {
                            row,
                            side,
                            divisor,
                            value,
                        } => self.row_side(
                            (*row, Splitting::side(*side)),
                            (*divisor, *value),
                            (&weight, lineage, scope),
                            &mut sum,
                        )?,
                    }
                }
                if !sum.equals(&negated) || -sum.rhs().clone() > upper {
                    return None;
                }
                lines.push(self.deriving.push(
                    (cert::Sense::AtMost, upper.clone(), Some(row.clone())),
                    reason::Reason::Lin(sum.listed(cert::Sense::AtMost)),
                ));
            }
            let (Some(under), Some(over)) = (lines.first().copied(), lines.get(1).copied()) else {
                return None;
            };
            let joined = self.deriving.push(
                (cert::Sense::AtMost, upper.clone(), Some(row.clone())),
                reason::Reason::Uns {
                    first: (under, first),
                    second: (over, second),
                },
            );

            self.divided(
                (joined, &row, &upper),
                (entered, bound),
                cert::Sense::AtMost,
                prefix,
            )
        }

        // The entered row from the derived one over the divisor d of their terms, named for its
        // family: a `lin` where the derived side over d reaches the entered one (d = 1 included, so
        // every derived row ends at a line of its own), a `rnd` where only its rounding does on
        // integer columns.
        fn divided(
            &self,
            (at, derived, rhs): (certificate::Line, &[(usize, BigRational)], &BigRational),
            (entered, bound): (&[(usize, BigRational)], &BigRational),
            sense: cert::Sense,
            prefix: &str,
        ) -> Option<(certificate::Line, BigRational)> {
            let (column, first) = entered.first()?;
            let over = derived
                .iter()
                .find(|(listed, _)| listed == column)
                .map(|(_, value)| value / first)?;
            if !over.is_positive() {
                return None;
            }
            let scaled: Vec<(usize, BigRational)> = entered
                .iter()
                .map(|(column, value)| (*column, value * &over))
                .collect();
            let mut sum = summed::Summed::default();
            sum.add(at, BigRational::one(), (derived, &BigRational::zero()));
            if derived.len() != entered.len() || !sum.equals(&scaled) {
                return None;
            }
            let exact = rhs / &over;
            let integer = entered.iter().all(|(column, value)| {
                self.deriving.problem().is_integer(*column) && value.is_integer()
            });
            let (value, rounded) = match sense {
                cert::Sense::AtMost => (exact.clone(), exact.floor()),
                cert::Sense::AtLeast | cert::Sense::Equal => (exact.clone(), exact.ceil()),
            };
            let reaches = |value: &BigRational| match sense {
                cert::Sense::AtMost => value <= bound,
                cert::Sense::AtLeast | cert::Sense::Equal => value >= bound,
            };
            let back = BigRational::one() / &over;
            let (value, reason) = match (reaches(&value), integer && reaches(&rounded)) {
                (true, _) => (value, reason::Reason::Lin(vec![(at, back)])),
                (false, true) => (rounded, reason::Reason::Rnd(vec![(at, back)])),
                (false, false) => return None,
            };
            let line = self.deriving.named(
                prefix,
                (sense, value.clone(), Some(entered.to_vec())),
                reason,
            );

            Some((line, value))
        }

        // A row's side over a divisor d, a·x/d ≥ value or a·x/d ≤ value, added to `sum` in the
        // at-least form at `weight`: the row's own line where its side over d reaches the value,
        // else a `rnd` of it over integer columns. A side the row lacks is its activity's bound over
        // the columns' sides, which the engine boxes the activity by: stated as a `lin` of the
        // tightest side lines first.
        fn row_side(
            &self,
            (named, side): (certificate::Named, cert::Side),
            (divisor, value): (i64, i64),
            (weight, lineage, scope): (
                &BigRational,
                &[milp_core::space::node::NodeId],
                &lazy::Lazy<'_, 'd>,
            ),
            sum: &mut summed::Summed,
        ) -> Option<()> {
            let mapped = self.deriving.mapped();
            let problem = self.deriving.problem();
            let divisor = BigRational::from_integer(BigInt::from(divisor));
            if !divisor.is_positive() {
                return None;
            }
            let value = BigRational::from_integer(BigInt::from(value));
            let recorded;
            let (row, factor): (&cert::Row, BigRational) = match named {
                certificate::Named::Problem(id) => {
                    let index = mapped.index(id)?;
                    (problem.row(index)?, mapped.multiplier(index)?.clone())
                }
                certificate::Named::Record(at) => {
                    recorded = self.deriving.record(at, lineage)?;
                    (recorded.as_ref(), BigRational::one())
                }
                certificate::Named::Cut => return None,
            };
            let factor = factor / &divisor;
            let terms: Vec<(usize, BigRational)> = row
                .terms()
                .iter()
                .map(|(column, coefficient)| (*column, coefficient * &factor))
                .collect();
            let stated = match side {
                cert::Side::Lower => row.lower(),
                cert::Side::Upper => row.upper(),
            };
            // The line stating the side, what it states over the row's terms over d, and the
            // multiplier that takes the line there, with the line's own terms and right side.
            let (at, over, multiplier, stated) = match stated {
                Some((at, own)) => (
                    *at,
                    own * &factor,
                    factor.clone(),
                    (row.terms().to_vec(), own.clone()),
                ),
                None => {
                    let (target, sense) = match side {
                        cert::Side::Lower => (terms.clone(), cert::Sense::AtLeast),
                        cert::Side::Upper => (
                            terms
                                .iter()
                                .map(|(column, value)| (*column, -value.clone()))
                                .collect(),
                            cert::Sense::AtMost,
                        ),
                    };
                    let (listed, rhs) = combination::Combination::new(Vec::new(), target)
                        .derive(problem, scope, None)
                        .ok()?;
                    let (rhs, listed) = match side {
                        cert::Side::Lower => (rhs, listed),
                        cert::Side::Upper => (
                            -rhs,
                            listed
                                .into_iter()
                                .map(|(line, multiplier)| (line, -multiplier))
                                .collect(),
                        ),
                    };
                    let at = self.deriving.push(
                        (sense, rhs.clone(), Some(terms.clone())),
                        reason::Reason::Lin(listed),
                    );
                    (at, rhs.clone(), BigRational::one(), (terms.clone(), rhs))
                }
            };
            let reaches = match side {
                cert::Side::Lower => over >= value,
                cert::Side::Upper => over <= value,
            };
            let signed = match side {
                cert::Side::Lower => weight.clone(),
                cert::Side::Upper => -weight.clone(),
            };
            if reaches {
                let (own, rhs) = stated;
                sum.add(at, &signed * &multiplier, (&own, &rhs));
                return Some(());
            }
            let integral = terms
                .iter()
                .all(|(column, value)| problem.is_integer(*column) && value.is_integer());
            let (rounded, sense) = match side {
                cert::Side::Lower => (over.ceil(), cert::Sense::AtLeast),
                cert::Side::Upper => (over.floor(), cert::Sense::AtMost),
            };
            let rounds = match side {
                cert::Side::Lower => rounded >= value,
                cert::Side::Upper => rounded <= value,
            };
            if !integral || !rounds {
                return None;
            }
            let line = self.deriving.push(
                (sense, rounded.clone(), Some(terms.clone())),
                reason::Reason::Rnd(vec![(at, multiplier)]),
            );
            sum.add(line, signed, (&terms, &rounded));

            Some(())
        }

        fn side(side: bound::Side) -> cert::Side {
            match side {
                bound::Side::Lower => cert::Side::Lower,
                bound::Side::Upper => cert::Side::Upper,
            }
        }
    }
}

pub(crate) mod stepped {
    //! Per-column index of bound trail steps for one reading or close.

    use std::collections::BTreeMap;

    use num_rational::BigRational;

    use milp_core::certificate;

    use crate::certificate as cert;
    use crate::certificate::problem::mapped;

    /// Trail steps grouped by `(column, side)` in ascending trail order with file-unit values.
    pub struct Stepped {
        sides: BTreeMap<(usize, cert::Side), Vec<(usize, BigRational)>>,
    }

    impl Stepped {
        /// Indexes `steps` into per-`(column, side)` trail histories using `mapped`.
        pub fn of(steps: &[certificate::Step], mapped: &mapped::Mapped) -> Stepped {
            let mut sides: BTreeMap<(usize, cert::Side), Vec<(usize, BigRational)>> =
                BTreeMap::new();
            for (place, step) in steps.iter().enumerate() {
                let change = step.change();
                let column = change.column().slot();
                let side = match change.side() {
                    milp_simplex::bound::Side::Lower => cert::Side::Lower,
                    milp_simplex::bound::Side::Upper => cert::Side::Upper,
                };
                sides
                    .entry((column, side))
                    .or_default()
                    .push((place, mapped.side(column, change.value())));
            }

            Stepped { sides }
        }

        /// Returns all `(trail_place, value)` entries on `(column, side)` occurring before `before`.
        pub fn before(
            &self,
            column: usize,
            side: cert::Side,
            before: usize,
        ) -> &[(usize, BigRational)] {
            let listed = self
                .sides
                .get(&(column, side))
                .map_or(&[][..], Vec::as_slice);
            let end = listed.partition_point(|(place, _)| *place < before);

            listed.get(..end).unwrap_or_default()
        }
    }
}

pub(crate) mod summed {
    //! Incremental exact accumulator for linear combinations of proof lines.

    use std::collections::BTreeMap;

    use num_rational::BigRational;
    use num_traits::Zero as _;

    use milp_core::certificate;

    use crate::certificate as cert;

    /// Exact rational accumulator tracking combined column terms, right-hand side, and cited line multipliers.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Summed {
        terms: BTreeMap<usize, BigRational>,
        rhs: BigRational,
        listed: Vec<(certificate::Line, BigRational)>,
    }

    impl Summed {
        /// Adds `multiplier` times line `at` (with explicit `(terms, rhs)`) into the accumulator.
        pub fn add(
            &mut self,
            at: certificate::Line,
            multiplier: BigRational,
            (terms, rhs): (&[(usize, BigRational)], &BigRational),
        ) {
            if multiplier.is_zero() {
                return;
            }
            for (column, value) in terms {
                *self.terms.entry(*column).or_insert_with(BigRational::zero) += &multiplier * value;
            }
            self.rhs += &multiplier * rhs;
            self.listed.push((at, multiplier));
        }

        /// Checks whether the accumulated non-zero column coefficients equal `terms` exactly.
        pub fn equals(&self, terms: &[(usize, BigRational)]) -> bool {
            let mut wanted: BTreeMap<usize, BigRational> = BTreeMap::new();
            for (column, value) in terms {
                *wanted.entry(*column).or_insert_with(BigRational::zero) += value;
            }
            wanted.retain(|_, value| !value.is_zero());
            let summed: BTreeMap<usize, BigRational> = self
                .terms
                .iter()
                .filter(|(_, value)| !value.is_zero())
                .map(|(column, value)| (*column, value.clone()))
                .collect();

            summed == wanted
        }

        /// Returns the accumulated right-hand side in at-least form.
        pub fn rhs(&self) -> &BigRational {
            &self.rhs
        }

        /// Returns the cited `(line, multiplier)` list oriented for `sense` (negating multipliers for `AtMost`).
        pub fn listed(&self, sense: cert::Sense) -> Vec<(certificate::Line, BigRational)> {
            self.listed
                .iter()
                .map(|(at, multiplier)| match sense {
                    cert::Sense::AtMost => (*at, -multiplier.clone()),
                    cert::Sense::AtLeast | cert::Sense::Equal => (*at, multiplier.clone()),
                })
                .collect()
        }
    }
}

pub(crate) mod substitution {
    //! Equality-substitution rounding for integral-pinned continuous columns.

    use num_rational::BigRational;
    use num_traits::{One as _, Signed as _, Zero as _};

    use milp_core::certificate;

    use crate::certificate as cert;
    use crate::certificate::problem::{self, constraint};
    use crate::certificate::searching::reason;

    /// Rounds an upper bound on a continuous column pinned by an integral equality via three-line substitution.
    #[derive(Clone, Copy, Debug)]
    pub struct Substitution<'p> {
        problem: &'p problem::Problem,
    }

    impl<'p> Substitution<'p> {
        /// Creates a substitution-rounding helper over `problem`.
        pub fn new(problem: &'p problem::Problem) -> Substitution<'p> {
            Substitution { problem }
        }

        /// Emits the three substitution-rounding lines starting at `at` from bound line `from` and equality row `index`.
        pub fn derive(
            &self,
            (column, q): (usize, &BigRational),
            (index, from): (usize, certificate::Line),
            (prefix, at): (&str, certificate::Line),
        ) -> Option<Vec<cert::Derivation>> {
            let equality = self.problem.row(index)?;
            let ((_, b), (_, other)) = (equality.lower()?, equality.upper()?);
            let e = equality
                .terms()
                .iter()
                .find(|(listed, _)| *listed == column)
                .map(|(_, entry)| entry.clone())?;
            let integral = equality.terms().iter().all(|(listed, entry)| {
                entry.is_integer() && (*listed == column || self.problem.is_integer(*listed))
            });
            if b != other || !integral || !b.is_integer() || e.abs() != BigRational::one() {
                return None;
            }
            let rest: Vec<(usize, BigRational)> = equality
                .terms()
                .iter()
                .filter(|(listed, _)| *listed != column)
                .map(|(listed, entry)| (*listed, -(&e * entry)))
                .collect();
            let eb = &e * b;
            let second = at.next()?;
            let third = second.next()?;
            let named = |at: certificate::Line, rhs: BigRational, terms, reason| {
                cert::Derivation::new(
                    constraint::Constraint::new(
                        format!("{prefix}{}", at.get()),
                        cert::Sense::AtMost,
                        rhs,
                        Some(terms),
                    ),
                    reason,
                )
            };
            let lifted = q - &eb;
            let rounded = lifted.floor();

            Some(vec![
                named(
                    at,
                    lifted,
                    rest.clone(),
                    reason::Reason::Lin(vec![
                        (from, BigRational::one()),
                        (Substitution::side(equality, &-e.clone())?, -e.clone()),
                    ]),
                ),
                named(
                    second,
                    rounded.clone(),
                    rest,
                    reason::Reason::Rnd(vec![(at, BigRational::one())]),
                ),
                named(
                    third,
                    rounded + eb,
                    vec![(column, BigRational::one())],
                    reason::Reason::Lin(vec![
                        (second, BigRational::one()),
                        (Substitution::side(equality, &e)?, e),
                    ]),
                ),
            ])
        }

        // The line of the equality's side a multiplier of this sign reads in the at-most form.
        fn side(equality: &cert::Row, multiplier: &BigRational) -> Option<certificate::Line> {
            let side = match multiplier.is_positive() {
                true => equality.upper(),
                false if multiplier.is_zero() => None,
                false => equality.lower(),
            };

            side.map(|(at, _)| *at)
        }
    }
}

pub(crate) mod emptying {
    //! Absurdity derivations for nodes closed by domain emptying without an LP solve.

    use num_rational::BigRational;
    use num_traits::{One as _, Signed as _, Zero as _};

    use milp_core::certificate;

    use crate::certificate as cert;
    use crate::certificate::deriving::{self, source, stepped};
    use crate::certificate::replaying::lazy;
    use crate::certificate::searching::{reason, tree};

    /// Derives `0 >= beta > 0` for a node closed when its variable bounds emptied without an LP read.
    pub struct Emptying<'r, 'd> {
        deriving: &'r deriving::Deriving<'d>,
    }

    impl<'r, 'd> Emptying<'r, 'd> {
        /// Creates an emptying-refutation helper backed by `deriving`.
        pub fn new(deriving: &'r deriving::Deriving<'d>) -> Emptying<'r, 'd> {
            Emptying { deriving }
        }

        /// Attempts to prove the `index`-th recorded emptied close as an absurdity line.
        pub fn empty(&self, index: usize) -> Option<tree::Proved> {
            let (lineage, emptied) = self.deriving.collected().emptied().get(index)?;
            let stepped = stepped::Stepped::of(emptied.steps(), self.deriving.mapped());
            let scope = lazy::Lazy::new(
                self.deriving,
                (lineage, emptied.steps(), &stepped),
                emptied.steps().len(),
            );
            let (source, column) = match emptied.crossing() {
                certificate::Crossing::Row { row, column } => (
                    source::Source::File(self.deriving.mapped().index(row)?),
                    column,
                ),
                certificate::Crossing::Record { at, column } => (
                    source::Source::Stated(self.deriving.record(at, lineage)?),
                    column,
                ),
                certificate::Crossing::Bound(step) => {
                    let (line, value) = self.deriving.step(lineage, &step, &scope)?;
                    let (column, side, _) = self.deriving.side(step.change());
                    return self.absurd(column, side, (line, value), &scope);
                }
            };
            let one = BigRational::one();
            for multiplier in [one.clone(), -one] {
                let Ok((listed, rhs)) = source.combination(multiplier, Vec::new()).derive(
                    self.deriving.problem(),
                    &scope,
                    None,
                ) else {
                    continue;
                };
                if rhs.is_positive() {
                    let line = self.deriving.push(
                        (cert::Sense::AtLeast, rhs, Some(Vec::new())),
                        reason::Reason::Lin(listed),
                    );
                    return Some(tree::Proved::Absurd(line));
                }
            }
            let column = column?.slot();
            [cert::Side::Lower, cert::Side::Upper]
                .into_iter()
                .find_map(|side| self.crossed(column, side, &source, &scope))
                .or_else(|| self.pinched(column, &source, &scope))
        }

        // The bound row `source` gives a column's side, at its tightest (rounded on an integer
        // column), where it crosses the column's other side.
        fn crossed(
            &self,
            column: usize,
            side: cert::Side,
            source: &source::Source,
            scope: &lazy::Lazy<'_, 'd>,
        ) -> Option<tree::Proved> {
            let value = self.bound(column, side, source, scope)?;
            let (_, across) = cert::Picking::pick(scope, column, side.other(), None)?;
            let crosses = match side {
                cert::Side::Lower => value > across,
                cert::Side::Upper => value < across,
            };
            if !crosses {
                return None;
            }
            let line = self.stated(column, side, &value, source, scope)?;

            self.absurd(column, side, (line, value), scope)
        }

        // 0 ≥ a − b > 0 from x ≥ a and x ≤ b, both sides the bounds one row gives an integer column,
        // rounded: a ranged row whose two sides leave the column no integer between them.
        fn pinched(
            &self,
            column: usize,
            source: &source::Source,
            scope: &lazy::Lazy<'_, 'd>,
        ) -> Option<tree::Proved> {
            let lower = self.bound(column, cert::Side::Lower, source, scope)?;
            let upper = self.bound(column, cert::Side::Upper, source, scope)?;
            let gap = &lower - &upper;
            if !gap.is_positive() {
                return None;
            }
            let below = self.stated(column, cert::Side::Lower, &lower, source, scope)?;
            let above = self.stated(column, cert::Side::Upper, &upper, source, scope)?;
            let one = BigRational::one();
            let line = self.deriving.push(
                (cert::Sense::AtLeast, gap, Some(Vec::new())),
                reason::Reason::Lin(vec![(below, one.clone()), (above, -one)]),
            );

            Some(tree::Proved::Absurd(line))
        }

        // The bound row `source` gives a column's side, at its tightest (rounded on an integer
        // column).
        fn bound(
            &self,
            column: usize,
            side: cert::Side,
            source: &source::Source,
            scope: &lazy::Lazy<'_, 'd>,
        ) -> Option<BigRational> {
            let coefficient = source
                .row(self.deriving.problem())?
                .terms()
                .iter()
                .find(|(listed, _)| *listed == column)
                .map(|(_, coefficient)| coefficient.clone())
                .filter(|coefficient| !coefficient.is_zero())?;
            let one = BigRational::one();
            let (multiplier, target) = match side {
                cert::Side::Lower => (one.clone() / &coefficient, one),
                cert::Side::Upper => (-(one.clone() / &coefficient), -one),
            };
            let (_, rhs) = source
                .combination(multiplier, vec![(column, target)])
                .derive(self.deriving.problem(), scope, None)
                .ok()?;
            let integer = self.deriving.problem().is_integer(column);

            Some(match (side, integer) {
                (cert::Side::Lower, true) => rhs.ceil(),
                (cert::Side::Lower, false) => rhs,
                (cert::Side::Upper, true) => (-rhs).floor(),
                (cert::Side::Upper, false) => -rhs,
            })
        }

        // The line stating the bound `value` row `source` gives a column's side.
        fn stated(
            &self,
            column: usize,
            side: cert::Side,
            value: &BigRational,
            source: &source::Source,
            scope: &lazy::Lazy<'_, 'd>,
        ) -> Option<certificate::Line> {
            let derivation = source.side(
                self.deriving.problem(),
                (column, side, value.clone()),
                scope,
                certificate::Line::new(0),
            )?;
            let line = self.deriving.push(
                (
                    derivation.constraint().sense(),
                    derivation.constraint().rhs().clone(),
                    Some(vec![(column, BigRational::one())]),
                ),
                derivation.reason().clone(),
            );

            Some(line)
        }

        // 0 ≥ a − b > 0 from x ≥ a and x ≤ b, the other side its tightest line.
        fn absurd(
            &self,
            column: usize,
            side: cert::Side,
            (line, value): (certificate::Line, BigRational),
            scope: &lazy::Lazy<'_, 'd>,
        ) -> Option<tree::Proved> {
            let (across, bound) = cert::Picking::pick(scope, column, side.other(), None)?;
            let one = BigRational::one();
            let (gap, listed) = match side {
                cert::Side::Lower => (&value - &bound, vec![(line, one.clone()), (across, -one)]),
                cert::Side::Upper => (&bound - &value, vec![(across, one.clone()), (line, -one)]),
            };
            if !gap.is_positive() {
                return None;
            }
            let line = self.deriving.push(
                (cert::Sense::AtLeast, gap, Some(Vec::new())),
                reason::Reason::Lin(listed),
            );

            Some(tree::Proved::Absurd(line))
        }
    }
}

pub(crate) mod fixing {
    //! Reduced-cost fixing derivations under an objective-cutoff assumption.
    //!
    //! # References
    //!
    //! - K. K. H. Cheung, A. Gleixner, D. E. Steffy (2017). Verifying integer programming results. In IPCO 2017, Lecture Notes in Computer Science 10328, Springer, pp. 148-160.

    use std::rc::Rc;

    use num_rational::BigRational;
    use num_traits::{One as _, Signed as _, Zero as _};

    use milp_core::certificate;

    use crate::certificate as cert;
    use crate::certificate::deriving::combination;
    use crate::certificate::problem::{self, objective};
    use crate::certificate::searching::reason;

    /// Derives reduced-cost bound tightenings from a reading's dual multipliers and cutoff assumption.
    #[derive(Clone, Copy, Debug)]
    pub struct Fixing<'f> {
        problem: &'f problem::Problem,
        objective: &'f objective::Objective,
    }

    impl<'f> Fixing<'f> {
        /// Creates a reduced-cost fixing helper over `problem` and its gridded `objective`.
        pub fn new(
            problem: &'f problem::Problem,
            objective: &'f objective::Objective,
        ) -> Fixing<'f> {
            Fixing { problem, objective }
        }

        /// Derives the sense and reason proving `x_column <= value` or `>= value` using cutoff line `below`.
        pub fn derive(
            &self,
            (column, side, value): (usize, cert::Side, &BigRational),
            (rows, stated): (Vec<(usize, BigRational)>, Vec<(Rc<cert::Row>, BigRational)>),
            (sides, held): (&dyn cert::Picking, &dyn cert::Holding),
            below: certificate::Line,
        ) -> Option<(cert::Sense, reason::Reason)> {
            let on = self.objective.on()?;
            let gridded = self.objective.gridded()?;
            let has = |row: &cert::Row, multiplier: &BigRational| {
                !multiplier.is_zero()
                    && match multiplier.is_positive() {
                        true => row.lower().is_some(),
                        false => row.upper().is_some(),
                    }
            };
            let rows: Vec<(usize, BigRational)> = rows
                .into_iter()
                .filter(|(index, multiplier)| {
                    self.problem
                        .row(*index)
                        .is_some_and(|row| has(row, multiplier))
                })
                .collect();
            let stated: Vec<(Rc<cert::Row>, BigRational)> = stated
                .into_iter()
                .filter(|(row, multiplier)| has(row, multiplier))
                .collect();
            let used = rows
                .iter()
                .filter_map(|(index, multiplier)| Some((self.problem.row(*index)?, multiplier)))
                .chain(
                    stated
                        .iter()
                        .map(|(row, multiplier)| (row.as_ref(), multiplier)),
                )
                .filter_map(|(row, multiplier)| {
                    row.terms()
                        .iter()
                        .find(|(listed, _)| *listed == column)
                        .map(|(_, coefficient)| multiplier * coefficient)
                })
                .fold(BigRational::zero(), |total, term| total + term);
            let cost = self
                .objective
                .target()
                .iter()
                .find(|(listed, _)| *listed == column)
                .map_or_else(BigRational::zero, |(_, cost)| cost.clone());
            let remainder = &cost - &used;
            let wanted = match side {
                cert::Side::Upper => remainder.is_positive(),
                cert::Side::Lower => remainder.is_negative(),
            };
            if !wanted {
                return None;
            }
            let mut target: Vec<(usize, BigRational)> = self
                .objective
                .target()
                .iter()
                .filter(|(listed, _)| *listed != column)
                .cloned()
                .collect();
            target.push((column, used));
            let (listed, rhs) = combination::Combination::over(rows, stated, target)
                .derive(self.problem, sides, Some(held))
                .ok()?;
            let total = rhs - (&gridded - BigRational::one()) / on;
            let scale = -(BigRational::one() / &remainder);
            let bound = &total * &scale;
            let mut listed: Vec<(certificate::Line, BigRational)> = listed
                .into_iter()
                .map(|(line, multiplier)| (line, multiplier * &scale))
                .collect();
            listed.push((below, -(BigRational::one() / on) * &scale));
            let integer = self.problem.is_integer(column);
            let (sense, reached, rounded) = match side {
                cert::Side::Upper => (
                    cert::Sense::AtMost,
                    bound <= *value,
                    integer && bound.floor() <= *value,
                ),
                cert::Side::Lower => (
                    cert::Sense::AtLeast,
                    bound >= *value,
                    integer && bound.ceil() >= *value,
                ),
            };

            match (reached, rounded) {
                (true, _) => Some((sense, reason::Reason::Lin(listed))),
                (false, true) => Some((sense, reason::Reason::Rnd(listed))),
                (false, false) => None,
            }
        }
    }
}

pub(crate) mod held {
    //! Lazy per-reading view of column bounds in file units.

    use std::collections::BTreeMap;

    use num_rational::BigRational;

    use milp_core::certificate;
    use milp_simplex::bound;

    use crate::certificate as cert;
    use crate::certificate::problem::mapped;

    /// View of the column bounds held by one search LP reading, converted lazily into file units.
    pub struct Held<'h> {
        base: &'h [certificate::ColumnBox],
        own: &'h [certificate::ColumnBox],
        over: BTreeMap<usize, (Option<i64>, Option<i64>)>,
        mapped: &'h mapped::Mapped,
    }

    impl<'h> Held<'h> {
        /// Builds a bound view for `reading` over the shared `base` boxes using `mapped`.
        pub fn new(
            base: &'h [certificate::ColumnBox],
            reading: &'h certificate::Reading,
            mapped: &'h mapped::Mapped,
        ) -> Held<'h> {
            let mut over: BTreeMap<usize, (Option<i64>, Option<i64>)> = BTreeMap::new();
            if reading.boxes().is_empty() {
                for step in reading.steps() {
                    let change = step.change();
                    let sides = over.entry(change.column().slot()).or_default();
                    match change.side() {
                        bound::Side::Lower => sides.0 = Some(change.value()),
                        bound::Side::Upper => sides.1 = Some(change.value()),
                    }
                }
            }

            Held {
                base,
                own: reading.boxes(),
                over,
                mapped,
            }
        }

        // A column's box in the engine's units: by its slot, where the list keeps columns in slot
        // order, else by a search for its id.
        fn engine(listed: &[certificate::ColumnBox], column: usize) -> Option<(i64, i64)> {
            match listed.get(column) {
                Some(entry) if entry.column.slot() == column => Some((entry.lower, entry.upper)),
                _ => listed
                    .iter()
                    .find(|entry| entry.column.slot() == column)
                    .map(|entry| (entry.lower, entry.upper)),
            }
        }
    }

    impl cert::Holding for Held<'_> {
        fn held(&self, column: usize, side: cert::Side) -> Option<BigRational> {
            let (lower, upper) = match self.own.is_empty() {
                false => Held::engine(self.own, column)?,
                true => {
                    let (lower, upper) = Held::engine(self.base, column)?;
                    let (over_lower, over_upper) =
                        self.over.get(&column).copied().unwrap_or_default();
                    (over_lower.unwrap_or(lower), over_upper.unwrap_or(upper))
                }
            };
            let value = match side {
                cert::Side::Lower => lower,
                cert::Side::Upper => upper,
            };

            Some(self.mapped.side(column, value))
        }
    }
}

pub(crate) mod combination {
    //! Exact linear combinations of problem rows, derived rows, and column bounds.
    //!
    //! # References
    //!
    //! - K. K. H. Cheung, A. Gleixner, D. E. Steffy (2017). Verifying integer programming results. In IPCO 2017, Lecture Notes in Computer Science 10328, Springer, pp. 148-160.

    use std::collections::BTreeMap;
    use std::rc::Rc;

    use num_bigint::BigInt;
    use num_integer::Integer as _;
    use num_rational::BigRational;
    use num_traits::{One as _, Signed as _, Zero as _};

    use milp_core::certificate;

    use crate::certificate::manifest::uncertified;
    use crate::certificate::{self as cert, problem};

    /// Linear combination of problem and derived rows toward a target coefficient vector.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Combination {
        rows: Vec<(usize, BigRational)>,
        stated: Vec<(Rc<cert::Row>, BigRational)>,
        target: Vec<(usize, BigRational)>,
    }

    impl Combination {
        /// Creates a combination over problem `rows` toward `target`.
        pub fn new(
            rows: Vec<(usize, BigRational)>,
            target: Vec<(usize, BigRational)>,
        ) -> Combination {
            Combination::over(rows, Vec::new(), target)
        }

        /// Creates a combination over both problem `rows` and proof-derived `stated` rows toward `target`.
        pub fn over(
            rows: Vec<(usize, BigRational)>,
            stated: Vec<(Rc<cert::Row>, BigRational)>,
            target: Vec<(usize, BigRational)>,
        ) -> Combination {
            Combination {
                rows,
                stated,
                target,
            }
        }

        /// Evaluates the exact line multipliers and right-hand side, closing column remainders from `sides` and optional `held` bounds.
        pub fn derive(
            &self,
            problem: &problem::Problem,
            sides: &dyn cert::Picking,
            held: Option<&dyn cert::Holding>,
        ) -> Result<(Vec<(certificate::Line, BigRational)>, BigRational), uncertified::Uncertified>
        {
            // Only the columns the target or a weighed row touches have a remainder, so a
            // derivation from one short row costs that row, not the file's columns.
            let mut remainder: BTreeMap<usize, BigRational> = self
                .target
                .iter()
                .filter(|(column, _)| *column < problem.names().len())
                .cloned()
                .collect();
            let mut listed = Vec::new();
            let mut rhs = BigRational::zero();
            let mut weighed = Vec::new();
            let rows = self
                .rows
                .iter()
                .filter(|(_, value)| !value.is_zero())
                .map(|(index, multiplier)| {
                    problem
                        .row(*index)
                        .map(|row| (row, multiplier))
                        .ok_or(uncertified::Uncertified::Side)
                })
                .chain(
                    self.stated
                        .iter()
                        .map(|(row, multiplier)| Ok((row.as_ref(), multiplier))),
                );
            for read in rows {
                let (row, multiplier) = read?;
                if multiplier.is_zero() {
                    continue;
                }
                let stated = match multiplier.is_positive() {
                    true => row.lower(),
                    false => row.upper(),
                };
                // A side the row lacks is its activity's bound over the boxes, which the engine may
                // weigh: the row is left out and its terms read their columns' sides instead, which
                // bounds at least as high, Σ_j min over each column's own remainder.
                let Some((at, value)) = stated else {
                    continue;
                };
                rhs += multiplier * value;
                listed.push((*at, multiplier.clone()));
                weighed.push((row, multiplier));
            }
            // Σ λ_i a_ij over integral coefficients is summed in integers over the multipliers'
            // common denominator, every other term as a fraction: the same exact sum, with one
            // reduction per column in place of one per term.
            let common = weighed
                .iter()
                .fold(BigInt::one(), |common, (_, multiplier)| {
                    common.lcm(multiplier.denom())
                });
            let mut whole: BTreeMap<usize, BigInt> = BTreeMap::new();
            for (row, multiplier) in &weighed {
                let factor = multiplier.numer() * (&common / multiplier.denom());
                for (column, coefficient) in row.terms() {
                    match coefficient.is_integer() {
                        true => {
                            *whole.entry(*column).or_insert_with(BigInt::zero) +=
                                &factor * coefficient.numer();
                        }
                        false => {
                            *remainder.entry(*column).or_insert_with(BigRational::zero) -=
                                *multiplier * coefficient;
                        }
                    }
                }
            }
            for (column, sum) in whole {
                *remainder.entry(column).or_insert_with(BigRational::zero) -=
                    BigRational::new(sum, common.clone());
            }
            for (column, rest) in remainder {
                if rest.is_zero() {
                    continue;
                }
                let side = match rest.is_positive() {
                    true => cert::Side::Lower,
                    false => cert::Side::Upper,
                };
                let at = match held {
                    Some(held) => {
                        let value = held
                            .held(column, side)
                            .ok_or(uncertified::Uncertified::Side)?;
                        let picked = sides.pick(column, side, Some(&value));
                        match picked {
                            Some(picked) => picked,
                            None if !sides.stated(column, side) => {
                                return Err(uncertified::Uncertified::Side);
                            }
                            None => return Err(uncertified::Uncertified::Tightened),
                        }
                    }
                    None => sides
                        .pick(column, side, None)
                        .ok_or(uncertified::Uncertified::Side)?,
                };
                rhs += &rest * &at.1;
                listed.push((at.0, rest));
            }

            Ok((listed, rhs))
        }
    }
}

pub(crate) mod source {
    //! Unified row reference for problem rows and proof-derived rows.

    use std::rc::Rc;

    use num_rational::BigRational;

    use milp_core::certificate;

    use crate::certificate as cert;
    use crate::certificate::deriving::combination;
    use crate::certificate::problem::{self, boxed};

    /// Reference to either an original problem row or a proof-derived cut or conflict row.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Source {
        /// Original row of the stated problem, identified by index.
        File(usize),
        /// Row derived earlier in the proof (such as a cut or learned row).
        Stated(Rc<cert::Row>),
    }

    impl Source {
        /// Resolves the referenced row against `problem`.
        pub fn row<'a>(&'a self, problem: &'a problem::Problem) -> Option<&'a cert::Row> {
            match self {
                Source::File(index) => problem.row(*index),
                Source::Stated(row) => Some(row.as_ref()),
            }
        }

        /// Builds a single-row [`combination::Combination`] at `multiplier` toward `target`.
        pub fn combination(
            &self,
            multiplier: BigRational,
            target: Vec<(usize, BigRational)>,
        ) -> combination::Combination {
            match self {
                Source::File(index) => {
                    combination::Combination::new(vec![(*index, multiplier)], target)
                }
                Source::Stated(row) => combination::Combination::over(
                    Vec::new(),
                    vec![(Rc::clone(row), multiplier)],
                    target,
                ),
            }
        }

        /// Derives a bound line on a column side from this row via [`boxed::Boxed`].
        pub fn side(
            &self,
            problem: &problem::Problem,
            bound: (usize, cert::Side, BigRational),
            sides: &dyn cert::Picking,
            at: certificate::Line,
        ) -> Option<cert::Derivation> {
            match self {
                Source::File(index) => boxed::Boxed::new(problem).side(bound, *index, sides, at),
                Source::Stated(row) => boxed::Boxed::new(problem).stated(bound, row, sides, at),
            }
        }
    }
}
