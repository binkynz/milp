//! End-to-end proof construction and file writing for a completed branch-and-bound search.

use std::collections::BTreeMap;
use std::path::Path;

use num_rational::BigRational;
use num_traits::{One as _, Zero as _};

use milp_core::certificate;
use milp_core::control::memory;

use crate::certificate as cert;
use crate::certificate::deriving::{self, proving};
use crate::certificate::manifest::{lines, uncertified, writing};
use crate::certificate::problem::{self, boxed, mapped, objective, sides};
use crate::certificate::replaying::{arena, certifying, replay};

/// Diagnostic tallies returned under [`cert::Rows::Every`]: `(derived_row_counts_by_family, leaf_counts_by_site_and_kind)`.
pub type Every = (
    BTreeMap<&'static str, (usize, usize, usize)>,
    BTreeMap<(&'static str, &'static str), usize>,
);

/// Builds and writes an exact proof over a stated [`problem::Problem`] from collected search evidence.
#[derive(Clone, Copy, Debug)]
pub struct Searching<'p> {
    problem: &'p problem::Problem,
    mapped: &'p mapped::Mapped,
    rows: cert::Rows,
}

impl<'p> Searching<'p> {
    // The derivation thread's stack.
    const STACK: usize = 1 << 28;

    /// Creates a search-proof builder for `problem`, its engine scaling `mapped`, and cut-emission mode `rows`.
    pub fn new(
        problem: &'p problem::Problem,
        mapped: &'p mapped::Mapped,
        rows: cert::Rows,
    ) -> Searching<'p> {
        Searching {
            problem,
            mapped,
            rows,
        }
    }

    /// Proves what `collected` recorded and writes the resulting certificate to `path`.
    pub fn write(
        &self,
        (collected, point): (&collected::Collected, Option<&[BigRational]>),
        (grid, outcome): (Option<i128>, Option<BigRational>),
        path: &Path,
    ) -> (cert::Written, Option<Every>) {
        let point = point.map(|point| self.mapped.point(point));
        let value = point
            .as_deref()
            .map(|point| certifying::Certifying::valued(self.problem, point));
        let (proof, every) = match self.prove(
            (collected, point.as_deref()),
            (value.clone(), grid, outcome),
            (&[], None),
        ) {
            Ok(proved) => proved,
            Err((reason, every)) => return (cert::Written::Uncertified(reason), every),
        };
        let bytes = writing::Writing::new(
            self.problem,
            proof.derived(),
            proof.claim(),
            proof.solution(),
        )
        .write(path);
        let written = match (bytes, proof.claim()) {
            (Err(_), _) => cert::Written::Uncertified(uncertified::Uncertified::Written),
            (Ok(_), cert::Claim::Infeasible) => cert::Written::Infeasible(path.to_owned()),
            (Ok(_), cert::Claim::Range(..)) => cert::Written::Bound {
                path: path.to_owned(),
                bound: proof.bound() + self.problem.constant(),
                value: value.map(|value| value + self.problem.constant()),
            },
        };

        (written, every)
    }

    /// Assembles an in-memory [`proof::Proof`] (plus optional [`Every`] diagnostics) from `collected` search evidence.
    pub fn prove(
        &self,
        (collected, point): (&collected::Collected, Option<&[BigRational]>),
        (incumbent, grid, outcome): (Option<BigRational>, Option<i128>, Option<BigRational>),
        (moved, cap): (&[(usize, BigRational)], Option<memory::Bytes>),
    ) -> Result<(proof::Proof, Option<Every>), (uncertified::Uncertified, Option<Every>)> {
        let (problem, mapped) = (self.problem, self.mapped);
        // A caller's acceptor may take a point its rows do not hold, and no checker accepts a
        // solution the problem refuses; checked first, it outranks every later reason.
        if point.is_some_and(|point| !problem.holds(point)) {
            return Err((uncertified::Uncertified::Point, None));
        }
        let mut sides = sides::Sides::of(problem);
        let first = certificate::Line::new(problem.constraints().len() as u64);
        let mut derived = lines::Lines::new();
        for line in certifying::Certifying::rounded(problem, &mut sides, first) {
            derived
                .push_capped(&line, cap)
                .map_err(|reason| (reason, None))?;
        }
        let next = certificate::Line::new(first.get().saturating_add(derived.len() as u64));
        for line in boxed::Boxed::new(problem).derive(mapped.order(), &mut sides, next) {
            derived
                .push_capped(&line, cap)
                .map_err(|reason| (reason, None))?;
        }
        if !moved.is_empty() {
            let left = match cap {
                Some(cap) => {
                    let already = derived.bytes();
                    let Some(left) = cap.get().checked_sub(already.get()) else {
                        return Err((uncertified::Uncertified::Size, None));
                    };
                    Some(memory::Bytes::new(left))
                }
                None => None,
            };
            let next = certificate::Line::new(first.get().saturating_add(derived.len() as u64));
            let replayed = replay::Replay::new(problem)
                .derive(moved, &mut sides, next, left)
                .map_err(|reason| (reason, None))?;
            derived.append(replayed.into_derived());
        }

        let value = point.map(|point| certifying::Certifying::valued(problem, point));
        let minimised = problem.sense() == cert::Direction::Minimise;
        let turned = |value: BigRational| match minimised {
            true => value,
            false => -value,
        };
        let objective =
            objective::Objective::new(problem, mapped.sigma(), grid, incumbent.map(turned));
        // The outcome's bound on the minimised costs without the constant, and on the tree's line
        // vector, where a root reading reaching it ends the proof before the tree.
        let outcome = outcome
            .map(|reported| reported - problem.constant())
            .map(turned);
        let enough = outcome.as_ref().map(|outcome| match objective.on() {
            Some(on) => outcome * on,
            None => outcome.clone(),
        });
        let tree = tree::Tree::of(collected);
        let mut arena = arena::Arena::capped(first.get(), derived, cap);
        // A line is derived when a later one reads it, so a long chain of bounds is a deep
        // recursion: the proof is derived on a thread of its own with room for it.
        let derived = std::thread::scope(|scope| {
            std::thread::Builder::new()
                .stack_size(Searching::STACK)
                .spawn_scoped(scope, || {
                    let deriving = deriving::Deriving::new(
                        (problem, mapped, &sides),
                        (collected, &tree),
                        &objective,
                        &mut arena,
                    );
                    // Asked for every derived row, each is stated before the tree, where a
                    // checker that stops at the claim's line still reads it.
                    let every = match self.rows {
                        cert::Rows::Every => Some(deriving.every()),
                        cert::Rows::Read => None,
                    };
                    let mut proving = proving::Proving::new(&deriving);
                    let proved = proving.root(enough.as_ref());
                    let leaves = every.as_ref().map(|_| proving.leaves().clone());
                    (proved, deriving.assumed(), every.zip(leaves))
                })
                .ok()
                .and_then(|derived| derived.join().ok())
        });
        let Some((proved, assumed, every)) = derived else {
            return Err((uncertified::Uncertified::Written, None));
        };
        if arena.exceeded() {
            return Err((uncertified::Uncertified::Size, every));
        }
        let proved = Searching::discharged(&objective, &mut arena, proved, assumed);
        if arena.exceeded() {
            return Err((uncertified::Uncertified::Size, every));
        }
        let solution: Option<Vec<(usize, BigRational)>> = point.map(|point| {
            point
                .iter()
                .enumerate()
                .filter(|(_, value)| !value.is_zero())
                .map(|(column, value)| (column, value.clone()))
                .collect()
        });

        let (claimed, line, bound) = match proved {
            None => return Err((uncertified::Uncertified::Unclaimed, every)),
            Some(tree::Proved::Absurd(_)) if solution.is_some() => {
                return Err((uncertified::Uncertified::Short, every));
            }
            Some(tree::Proved::Absurd(at)) => (cert::Claim::Infeasible, at, BigRational::zero()),
            Some(tree::Proved::Bound(at, rhs)) => {
                let (at, bound) = match objective.on() {
                    Some(on) => {
                        let back = BigRational::one() / on;
                        let bound = &rhs * &back;
                        let line = arena.push(
                            (cert::Sense::AtLeast, bound.clone(), objective.over()),
                            reason::Reason::Lin(vec![(at, back)]),
                        );
                        (line, bound)
                    }
                    None => (at, rhs),
                };
                if arena.exceeded() {
                    return Err((uncertified::Uncertified::Size, every));
                }
                // The outcome's own bound is claimed where the proof reaches it, so the claim is
                // the outcome line; a proof that reaches less claims what it proves.
                let bound = match outcome.clone() {
                    Some(outcome) if outcome <= bound => outcome,
                    Some(_) | None => bound,
                };
                match minimised {
                    true => (
                        cert::Claim::Range(Some(bound.clone()), value.clone()),
                        at,
                        bound,
                    ),
                    false => {
                        arena.push(
                            (cert::Sense::AtMost, -bound.clone(), None),
                            reason::Reason::Lin(vec![(at, -BigRational::one())]),
                        );
                        if arena.exceeded() {
                            return Err((uncertified::Uncertified::Size, every));
                        }
                        (
                            cert::Claim::Range(value.clone(), Some(-bound.clone())),
                            at,
                            -bound,
                        )
                    }
                }
            }
        };

        Ok((
            proof::Proof::new(
                arena.into_derived(),
                (claimed, solution),
                (line, bound, objective.over()),
            ),
            every,
        ))
    }

    // The root's bound split against the incumbent where a line read the cutoff's assumption
    // σ/g·t ≤ σ/g·U − 1: its other side σ/g·t ≥ σ/g·U proves the incumbent's value, so the split
    // proves the lesser of the two with no assumption left.
    fn discharged(
        objective: &objective::Objective,
        arena: &mut arena::Arena,
        proved: Option<tree::Proved>,
        assumed: Option<certificate::Line>,
    ) -> Option<tree::Proved> {
        let (Some(below), Some(gridded), Some(proved)) =
            (assumed, objective.gridded(), proved.clone())
        else {
            return proved;
        };
        let vector = objective.vector();
        let above = arena.push(
            (cert::Sense::AtLeast, gridded.clone(), vector.clone()),
            reason::Reason::Asm,
        );
        let rhs = match &proved {
            tree::Proved::Absurd(_) => gridded,
            tree::Proved::Bound(_, value) => value.min(&gridded).clone(),
        };
        let line = arena.push(
            (cert::Sense::AtLeast, rhs.clone(), vector),
            reason::Reason::Uns {
                first: (proved.line(), below),
                second: (above, above),
            },
        );

        Some(tree::Proved::Bound(line, rhs))
    }
}

pub mod collected {
    //! Search-event sink collecting evidence for post-run proof writing.

    use std::collections::BTreeMap;

    use milp_core::certificate::derivation;
    use milp_core::model::{column, level};
    use milp_core::space::{change, node, record};
    use milp_core::{certificate, cut};
    use milp_simplex::bound;

    use crate::certificate as cert;

    /// Bounded [`certificate::Sink`] storing the readings, branches, closes, and derivations of a run.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Collected {
        base: Option<Vec<certificate::ColumnBox>>,
        readings: Vec<certificate::Reading>,
        branched: Vec<(Vec<node::NodeId>, [(node::NodeId, change::Change); 2])>,
        emptied: Vec<(Vec<node::NodeId>, certificate::Emptied)>,
        sites: BTreeMap<node::NodeId, record::Site>,
        derived: Vec<(cut::RowRef, derivation::Derivation)>,
        records: BTreeMap<cut::RowRef, Vec<usize>>,
        unstated: BTreeMap<cut::RowRef, Option<cut::Family>>,
        kept: usize,
        capped: cert::Capped,
    }

    impl Collected {
        // The bounds kept, over every reading and close, before nothing more is kept.
        const CAP: usize = 1 << 24;

        /// Returns the shared base column boxes reconstructed from the first reading, if any.
        pub fn base(&self) -> Option<&[certificate::ColumnBox]> {
            self.base.as_deref()
        }

        /// Returns all LP readings collected during the search.
        pub fn readings(&self) -> &[certificate::Reading] {
            &self.readings
        }

        /// Returns every recorded branching as `(parent_lineage, children)`.
        pub fn branched(&self) -> &[(Vec<node::NodeId>, [(node::NodeId, change::Change); 2])] {
            &self.branched
        }

        /// Returns every node closed by domain emptying without an LP read.
        pub fn emptied(&self) -> &[(Vec<node::NodeId>, certificate::Emptied)] {
            &self.emptied
        }

        /// Returns the closing site recorded for each closed node.
        pub fn sites(&self) -> &BTreeMap<node::NodeId, record::Site> {
            &self.sites
        }

        /// Returns all recorded cut and learned-row derivations in arrival order.
        pub fn derived(&self) -> &[(cut::RowRef, derivation::Derivation)] {
            &self.derived
        }

        /// Returns indices into [`Self::derived`] for derivations recorded against `at`.
        pub fn record(&self, at: cut::RowRef) -> &[usize] {
            self.records.get(&at).map_or(&[], Vec::as_slice)
        }

        /// Returns rows that entered search without a stored derivation, mapped to their cut family.
        pub fn unstated(&self) -> &BTreeMap<cut::RowRef, Option<cut::Family>> {
            &self.unstated
        }

        /// Reports whether collection hit its stored-step cap.
        pub fn capped(&self) -> cert::Capped {
            self.capped
        }

        // The base with the reading's bounds laid over it in order.
        fn laid(
            base: &[certificate::ColumnBox],
            reading: &certificate::Reading,
        ) -> Vec<certificate::ColumnBox> {
            let mut boxes = base.to_vec();
            for step in reading.steps() {
                let change = step.change();
                if let Some(entry) = Collected::place(&mut boxes, change.column()) {
                    match change.side() {
                        bound::Side::Lower => entry.lower = change.value(),
                        bound::Side::Upper => entry.upper = change.value(),
                    }
                }
            }

            boxes
        }

        // The reading's boxes with its bounds undone in reverse, back to what holds below them.
        fn undone(reading: &certificate::Reading) -> Vec<certificate::ColumnBox> {
            let mut boxes = reading.boxes().to_vec();
            for step in reading.steps().iter().rev() {
                let change = step.change();
                if let Some(entry) = Collected::place(&mut boxes, change.column()) {
                    match change.side() {
                        bound::Side::Lower => entry.lower = step.previous(),
                        bound::Side::Upper => entry.upper = step.previous(),
                    }
                }
            }

            boxes
        }

        // A column's box in a list by its slot, where the list keeps columns in slot order, else by
        // a search for its id.
        fn place(
            boxes: &mut [certificate::ColumnBox],
            column: column::Id,
        ) -> Option<&mut certificate::ColumnBox> {
            let at = match boxes.get(column.slot()) {
                Some(entry) if entry.column == column => Some(column.slot()),
                _ => boxes.iter().position(|entry| entry.column == column),
            }?;

            boxes.get_mut(at)
        }

        fn keeps(&mut self, count: usize) -> bool {
            let kept = self.kept.saturating_add(count);
            if kept > Collected::CAP {
                self.capped = cert::Capped::Yes;
                return false;
            }
            self.kept = kept;
            true
        }
    }

    impl certificate::Sink for Collected {
        fn read(&mut self, reading: certificate::Reading) {
            if !self.keeps(reading.steps().len()) {
                return;
            }
            if self.base.is_none() {
                self.base = Some(Collected::undone(&reading));
            }
            let rebuilt = self
                .base
                .as_ref()
                .is_some_and(|base| Collected::laid(base, &reading) == reading.boxes());
            let boxes = match rebuilt {
                true => Vec::new(),
                false => reading.boxes().to_vec(),
            };
            self.readings.push(certificate::Reading::new(
                certificate::Claim {
                    level: reading.level(),
                    objective: reading.objective(),
                    kind: reading.kind(),
                    value: reading.value(),
                    binding: reading.binding(),
                },
                reading.multipliers().to_vec(),
                boxes,
                certificate::Context {
                    lineage: reading.lineage().to_vec(),
                    steps: reading.steps().to_vec(),
                    ranges: reading.ranges().to_vec(),
                },
            ));
        }

        fn branched(
            &mut self,
            parent: &[node::NodeId],
            children: [(node::NodeId, change::Change); 2],
        ) {
            self.branched.push((parent.to_vec(), children));
        }

        fn closed(
            &mut self,
            lineage: &[node::NodeId],
            _own: Option<change::Change>,
            site: record::Site,
            emptied: Option<certificate::Emptied>,
        ) {
            if let Some(last) = lineage.last() {
                self.sites.insert(*last, site);
            }
            let Some(emptied) = emptied else {
                return;
            };
            if self.keeps(emptied.steps().len()) {
                self.emptied.push((lineage.to_vec(), emptied));
            }
        }

        // A record derived again where it was before is kept once.
        fn derived(
            &mut self,
            _level: level::Id,
            at: cut::RowRef,
            derivation: derivation::Derivation,
        ) {
            let again = self.record(at).iter().any(|index| {
                self.derived
                    .get(*index)
                    .is_some_and(|(_, earlier)| earlier.lineage() == derivation.lineage())
            });
            if again {
                return;
            }
            if self.keeps(derivation.steps().len()) {
                self.records.entry(at).or_default().push(self.derived.len());
                self.derived.push((at, derivation));
            } else {
                self.unstated.insert(at, derivation.family());
            }
        }

        fn unstated(&mut self, _level: level::Id, at: cut::RowRef, family: Option<cut::Family>) {
            self.unstated.insert(at, family);
        }
    }
}

pub(crate) mod recorded {
    //! Derivation of recorded cuts and learned conflict rows into proof lines.
    //!
    //! # References
    //!
    //! - K. K. H. Cheung, A. Gleixner, D. E. Steffy (2017). Verifying integer programming results. In IPCO 2017, Lecture Notes in Computer Science 10328, Springer, pp. 148-160.
    //! - Sander Borst, Leon Eifler, Ambros Gleixner (2024). Certified constraint propagation and dual proof analysis in a numerically exact MIP solver. arXiv:2403.13567.

    use std::rc::Rc;

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One as _, Signed as _, Zero as _};

    use milp_core::certificate::derivation;
    use milp_core::{certificate, cut};
    use milp_simplex::bound;

    use crate::certificate as cert;
    use crate::certificate::deriving::{self, combination, splitting, stepped};
    use crate::certificate::problem::mapped;
    use crate::certificate::replaying::lazy;
    use crate::certificate::searching::reason;

    /// Translates recorded cut and learned-row derivations into exact proof lines.
    pub struct Recorded<'r, 'd> {
        deriving: &'r deriving::Deriving<'d>,
    }

    impl<'r, 'd> Recorded<'r, 'd> {
        /// Creates a recorded-row prover backed by `deriving`.
        pub fn new(deriving: &'r deriving::Deriving<'d>) -> Recorded<'r, 'd> {
            Recorded { deriving }
        }

        /// Emits proof lines for `derivation` and returns the resulting stated row, or `None` if unprovable.
        pub fn state(&self, derivation: &derivation::Derivation) -> Option<Rc<cert::Row>> {
            let stepped = stepped::Stepped::of(derivation.steps(), self.deriving.mapped());
            let scope = lazy::Lazy::new(
                self.deriving,
                (derivation.lineage(), derivation.steps(), &stepped),
                derivation.steps().len(),
            );
            let entered = derivation.entered();
            let terms = self.deriving.mapped().terms(
                entered
                    .terms()
                    .iter()
                    .map(|(id, value)| (*id, BigInt::from(*value))),
            );
            let value = BigRational::from_integer(BigInt::from(entered.value()));
            let prefix = match derivation.family() {
                Some(cut::Family::Gomory) => "G",
                Some(cut::Family::Mir) => "M",
                Some(cut::Family::ZeroHalf) => "Z",
                Some(_) => "C",
                None => "F",
            };
            match (derivation.way(), entered.side()) {
                (derivation::Way::Split(split), bound::Side::Upper) => {
                    let (at, value) = splitting::Splitting::new(self.deriving).state(
                        split,
                        (&terms, &value),
                        (derivation.lineage(), &scope),
                        prefix,
                    )?;
                    Some(Rc::new(cert::Row::new(None, Some((at, value)), terms)))
                }
                (derivation::Way::Combined(combined), bound::Side::Lower) => {
                    let (at, value) = self.combined(
                        combined,
                        (&terms, &value),
                        derivation.lineage(),
                        &scope,
                        prefix,
                    )?;
                    Some(Rc::new(cert::Row::new(Some((at, value)), None, terms)))
                }
                (derivation::Way::Split(_), bound::Side::Lower)
                | (derivation::Way::Combined(_), bound::Side::Upper) => None,
            }
        }

        fn combined(
            &self,
            combined: &derivation::Combined,
            (entered, bound): (&[(usize, BigRational)], &BigRational),
            lineage: &[milp_core::space::node::NodeId],
            scope: &lazy::Lazy<'_, 'd>,
            prefix: &str,
        ) -> Option<(certificate::Line, BigRational)> {
            let mapped = self.deriving.mapped();
            let scale = BigRational::from_integer(BigInt::from(combined.scale()));
            let mut rows: Vec<(usize, BigRational)> = Vec::new();
            let mut stated: Vec<(Rc<cert::Row>, BigRational)> = Vec::new();
            for (named, weight) in combined.rows() {
                let weight = mapped::Mapped::exact(weight) * &scale;
                match named {
                    certificate::Named::Problem(id) => {
                        let index = mapped.index(*id)?;
                        rows.push((index, weight * mapped.multiplier(index)?));
                    }
                    certificate::Named::Record(at) => {
                        stated.push((self.deriving.record(*at, lineage)?, weight))
                    }
                    certificate::Named::Cut => return None,
                }
            }
            if combined.cutoff().is_some() {
                let objective = self.deriving.objective();
                let on = objective.on()?;
                let below = self.deriving.cutoff()?;
                let rhs = objective.gridded()? - BigRational::one();
                let grid = mapped.sigma() / on;
                let assumption = Rc::new(cert::Row::new(
                    None,
                    Some((below, rhs)),
                    objective.vector()?,
                ));
                stated.push((assumption, -(scale * grid)));
            }
            // The divisor is read off the first entered term against the sum's own.
            let (column, first) = entered.first()?;
            let problem = self.deriving.problem();
            let total = rows
                .iter()
                .filter_map(|(index, multiplier)| {
                    problem
                        .row(*index)?
                        .terms()
                        .iter()
                        .find(|(listed, _)| listed == column)
                        .map(|(_, value)| value * multiplier)
                })
                .chain(stated.iter().filter_map(|(row, multiplier)| {
                    row.terms()
                        .iter()
                        .find(|(listed, _)| listed == column)
                        .map(|(_, value)| value * multiplier)
                }))
                .fold(BigRational::zero(), |total, term| total + term);
            let over = total / first;
            if !over.is_positive() {
                return None;
            }
            let rows = rows
                .into_iter()
                .map(|(index, multiplier)| (index, multiplier / &over))
                .collect();
            let stated = stated
                .into_iter()
                .map(|(row, multiplier)| (row, multiplier / &over))
                .collect();
            let (listed, rhs) = combination::Combination::over(rows, stated, entered.to_vec())
                .derive(problem, scope, None)
                .ok()?;
            let integer = entered
                .iter()
                .all(|(column, value)| problem.is_integer(*column) && value.is_integer());
            let (value, reason) = match (&rhs >= bound, integer && &rhs.ceil() >= bound) {
                (true, _) => (rhs, reason::Reason::Lin(listed)),
                (false, true) => (rhs.ceil(), reason::Reason::Rnd(listed)),
                (false, false) => return None,
            };
            let line = self.deriving.named(
                prefix,
                (cert::Sense::AtLeast, value.clone(), Some(entered.to_vec())),
                reason,
            );

            Some((line, value))
        }
    }
}

pub(crate) mod tracking {
    //! Tightest-bound and target-reach tracker for hold replay.

    use std::collections::BTreeMap;

    use num_rational::BigRational;

    use milp_core::model::column;

    use crate::certificate;
    use crate::certificate::problem::{self, sides};

    /// Tracks each column's tightest bounds and remaining unreached target upper bounds during replay.
    #[derive(Clone, Debug)]
    pub struct Tracking {
        tight: Vec<[Option<BigRational>; 2]>,
        targets: BTreeMap<usize, BigRational>,
        left: usize,
    }

    impl Tracking {
        /// Initializes bound tracking over `width` columns from `sides` and target upper bounds `moved`.
        pub fn new(width: usize, moved: &[(usize, BigRational)], sides: &sides::Sides) -> Tracking {
            let tight: Vec<[Option<BigRational>; 2]> = (0..width)
                .map(|column| {
                    [certificate::Side::Lower, certificate::Side::Upper].map(|side| {
                        sides
                            .pick(column, side, None)
                            .map(|(_, value)| value.clone())
                    })
                })
                .collect();
            let targets: BTreeMap<usize, BigRational> = moved.iter().cloned().collect();
            let left = targets
                .keys()
                .filter(|column| !Tracking::reached_in(&tight, &targets, **column))
                .count();

            Tracking {
                tight,
                targets,
                left,
            }
        }

        /// Returns how many target upper bounds have not yet been reached.
        pub fn left(&self) -> usize {
            self.left
        }

        /// Returns the map of target upper bounds keyed by column index.
        pub fn targets(&self) -> &BTreeMap<usize, BigRational> {
            &self.targets
        }

        /// Returns the tightest currently tracked value on `side` of `column`, if finite.
        pub fn value(&self, column: usize, side: certificate::Side) -> Option<BigRational> {
            self.tight.get(column)?.get(Tracking::slot(side))?.clone()
        }

        /// Reports whether `column` has reached (or has no) target upper bound.
        pub fn reached(&self, column: usize) -> bool {
            Tracking::reached_in(&self.tight, &self.targets, column)
        }

        /// Reports whether `value` meets `column`'s target upper bound.
        pub fn meets_target(&self, column: usize, value: &BigRational) -> bool {
            self.targets
                .get(&column)
                .is_some_and(|target| value <= target)
        }

        /// Reports whether `value` strictly tightens `column`'s `side` under `integrality`.
        pub fn kept(
            &self,
            column: usize,
            side: certificate::Side,
            integrality: column::Integrality,
            value: &BigRational,
        ) -> bool {
            match (self.value(column, side), side, integrality) {
                (None, _, _) => true,
                (Some(own), certificate::Side::Upper, column::Integrality::Integer) => *value < own,
                (Some(own), certificate::Side::Lower, column::Integrality::Integer) => *value > own,
                (Some(own), certificate::Side::Upper, column::Integrality::Continuous) => {
                    value.ceil() < own.ceil()
                }
                (Some(own), certificate::Side::Lower, column::Integrality::Continuous) => {
                    value.floor() > own.floor()
                }
            }
        }

        /// Rounds `q` inward when `integrality` is `Integer`, or returns `q` unchanged for `Continuous`.
        pub fn rounded(
            integrality: column::Integrality,
            side: certificate::Side,
            q: &BigRational,
        ) -> BigRational {
            match (integrality, side) {
                (column::Integrality::Integer, certificate::Side::Upper) => q.floor(),
                (column::Integrality::Integer, certificate::Side::Lower) => q.ceil(),
                (column::Integrality::Continuous, _) => q.clone(),
            }
        }

        /// Rounds `q` according to `(integrality, side)` and returns it only if it strictly tightens `column`.
        pub fn candidate(
            &self,
            column: usize,
            side: certificate::Side,
            integrality: column::Integrality,
            q: &BigRational,
        ) -> Option<BigRational> {
            let value = Tracking::rounded(integrality, side, q);

            self.kept(column, side, integrality, &value)
                .then_some(value)
        }

        /// Rounds `q` (treating a matched `whole` continuous column as integral) and returns the tightened value and optional matched equality.
        pub fn kept_bound(
            &self,
            problem: &problem::Problem,
            (column, side, q): (usize, certificate::Side, &BigRational),
            whole: Option<(usize, usize)>,
        ) -> Option<(BigRational, Option<(usize, usize)>)> {
            let matched =
                whole.filter(|(listed, _)| *listed == column && side == certificate::Side::Upper);
            let integrality = match problem.is_integer(column) || matched.is_some() {
                true => column::Integrality::Integer,
                false => column::Integrality::Continuous,
            };
            let value = self.candidate(column, side, integrality, q)?;

            Some((value, matched))
        }

        /// Counts how many entries in `bounds` will be adopted before remaining unreached targets hit zero.
        pub fn batch_count(
            &self,
            problem: &problem::Problem,
            bounds: &[(usize, certificate::Side, BigRational)],
            whole: Option<(usize, usize)>,
        ) -> usize {
            let mut count = 0_usize;
            let mut left = self.left;
            for (column, side, q) in bounds {
                let Some((value, _)) = self.kept_bound(problem, (*column, *side, q), whole) else {
                    continue;
                };
                count = count.saturating_add(1);
                if *side == certificate::Side::Upper
                    && !self.reached(*column)
                    && self.meets_target(*column, &value)
                {
                    left = left.saturating_sub(1);
                    if left == 0 {
                        break;
                    }
                }
            }

            count
        }

        /// Stores `value` as the new tightest bound on `(column, side)` and returns any previous bound.
        pub fn record(
            &mut self,
            column: usize,
            side: certificate::Side,
            value: BigRational,
        ) -> Option<BigRational> {
            let before = self.reached(column);
            let previous = self
                .tight
                .get_mut(column)
                .and_then(|sided| sided.get_mut(Tracking::slot(side)))
                .and_then(|own| own.replace(value));
            if !before && self.reached(column) {
                self.left = self.left.saturating_sub(1);
            }

            previous
        }

        fn reached_in(
            tight: &[[Option<BigRational>; 2]],
            targets: &BTreeMap<usize, BigRational>,
            column: usize,
        ) -> bool {
            targets.get(&column).is_none_or(|target| {
                tight
                    .get(column)
                    .and_then(|sided| sided.get(1))
                    .and_then(Option::as_ref)
                    .is_some_and(|value| value <= target)
            })
        }

        fn slot(side: certificate::Side) -> usize {
            match side {
                certificate::Side::Lower => 0,
                certificate::Side::Upper => 1,
            }
        }
    }
}

pub(crate) mod tree {
    //! Search-tree structure and memoized proof-walk state for VIPR certificate derivation.

    use std::collections::BTreeMap;
    use std::rc::Rc;

    use num_rational::BigRational;

    use milp_core::certificate;
    use milp_core::space::{change, node};

    use crate::certificate as cert;
    use crate::certificate::replaying::arena;
    use crate::certificate::searching::collected;

    /// Search tree reconstructed from collected branching, reading, and emptied-close records.
    ///
    /// Readings taken at a level's root before tree opening or at the tree root are shared by every
    /// node.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Tree {
        children: BTreeMap<node::NodeId, [(node::NodeId, change::Change); 2]>,
        parents: BTreeMap<node::NodeId, node::NodeId>,
        own: BTreeMap<node::NodeId, change::Change>,
        root: Option<node::NodeId>,
        rooted: Vec<usize>,
        readings: BTreeMap<node::NodeId, Vec<usize>>,
        emptied: BTreeMap<node::NodeId, Vec<usize>>,
    }

    impl Tree {
        /// Builds a proof tree from `collected` search records.
        pub fn of(collected: &collected::Collected) -> Tree {
            let mut children = BTreeMap::new();
            let mut parents = BTreeMap::new();
            let mut own = BTreeMap::new();
            let mut root = None;
            for (parent, made) in collected.branched() {
                let (Some(first), Some(last)) = (parent.first(), parent.last()) else {
                    continue;
                };
                root = Some(*first);
                children.insert(*last, *made);
                for (child, change) in made {
                    parents.insert(*child, *last);
                    own.insert(*child, *change);
                }
            }
            let mut rooted = Vec::new();
            let mut readings: BTreeMap<node::NodeId, Vec<usize>> = BTreeMap::new();
            for (index, reading) in collected.readings().iter().enumerate() {
                match reading.lineage() {
                    [] | [_] => rooted.push(index),
                    [.., last] => readings.entry(*last).or_default().push(index),
                }
                if root.is_none()
                    && let Some(first) = reading.lineage().first()
                {
                    root = Some(*first);
                }
            }
            let mut emptied: BTreeMap<node::NodeId, Vec<usize>> = BTreeMap::new();
            for (index, (lineage, _)) in collected.emptied().iter().enumerate() {
                if let Some(last) = lineage.last() {
                    emptied.entry(*last).or_default().push(index);
                }
                if root.is_none() {
                    root = lineage.first().copied();
                }
            }

            Tree {
                children,
                parents,
                own,
                root,
                rooted,
                readings,
                emptied,
            }
        }

        /// Returns the tree root node identifier, if any nodes were recorded.
        pub fn root(&self) -> Option<node::NodeId> {
            self.root
        }

        /// Returns the two branched children and their bound changes for `node`.
        pub fn children(&self, node: node::NodeId) -> Option<&[(node::NodeId, change::Change); 2]> {
            self.children.get(&node)
        }

        /// Returns the branching bound change that created child `node`.
        pub fn own(&self, node: node::NodeId) -> Option<change::Change> {
            self.own.get(&node).copied()
        }

        /// Returns indices of root-scoped readings shared by every node.
        pub fn rooted(&self) -> &[usize] {
            &self.rooted
        }

        /// Returns indices of readings recorded at `node` below the root.
        pub fn readings(&self, node: node::NodeId) -> &[usize] {
            self.readings.get(&node).map_or(&[], Vec::as_slice)
        }

        /// Returns indices of emptied-domain closes recorded at `node`.
        pub fn emptied(&self, node: node::NodeId) -> &[usize] {
            self.emptied.get(&node).map_or(&[], Vec::as_slice)
        }
    }

    /// One step of an iterative post-order proof walk over a [`Tree`].
    pub enum Frame {
        /// Enter `node` carrying its ancestors' ranked reading indices.
        Enter(node::NodeId, Vec<usize>),
        /// Exit `node` after both children have been proved.
        Exit(node::NodeId),
    }

    /// Scope owning a derived bound step in the search tree.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Owner {
        /// Root scope shared across every node with no branching assumptions.
        Root,
        /// Node scope valid under this node's and its ancestors' branching assumptions.
        Node(node::NodeId),
    }

    impl Owner {
        /// Resolves the owner at `depth` along `lineage`, returning `None` past `lineage`.
        pub fn of(lineage: &[node::NodeId], depth: u32) -> Option<Owner> {
            match depth {
                0 => Some(Owner::Root),
                _ => lineage
                    .get(usize::try_from(depth).ok()?)
                    .copied()
                    .map(Owner::Node),
            }
        }
    }

    /// Proof outcome derived for a node or reading.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Proved {
        /// Derived contradiction (`0 >= c > 0`) at the given proof line.
        Absurd(certificate::Line),
        /// Derived objective lower bound at the given proof line and right-hand side.
        Bound(certificate::Line, BigRational),
    }

    impl Proved {
        /// Returns the proof line index.
        pub fn line(&self) -> certificate::Line {
            match self {
                Proved::Absurd(line) | Proved::Bound(line, _) => *line,
            }
        }

        /// Returns `true` when `self` proves strictly more than `other`.
        ///
        /// Absurdity beats every bound, and a larger bound beats a smaller bound.
        pub fn beats(&self, other: &Proved) -> bool {
            match (self, other) {
                (Proved::Absurd(_), Proved::Bound(..)) => true,
                (Proved::Bound(_, mine), Proved::Bound(_, theirs)) => mine > theirs,
                (Proved::Absurd(_), Proved::Absurd(_)) | (Proved::Bound(..), Proved::Absurd(_)) => {
                    false
                }
            }
        }
    }

    /// Memoized cache of proof lines emitted while deriving a search tree's VIPR certificate.
    pub struct Memo<'a> {
        /// Line arena receiving emitted derivations.
        pub arena: &'a mut arena::Arena,
        /// Memoized bound-step lines keyed by `(owner, (column, side, value), premise)`.
        pub steps: BTreeMap<
            (Owner, (usize, cert::Side, i64), certificate::Premise),
            Option<(certificate::Line, BigRational)>,
        >,
        /// Memoized branching assumption lines per child node.
        pub assumed: BTreeMap<node::NodeId, certificate::Line>,
        /// Memoized reading proof outcomes by reading index.
        pub readings: BTreeMap<usize, Option<Proved>>,
        /// Memoized emptied-close proof outcomes by close index.
        pub emptied: BTreeMap<usize, Option<Proved>>,
        /// Memoized derived-row lines by derived record index.
        pub records: BTreeMap<usize, Option<Rc<cert::Row>>>,
        /// Memoized cutoff assumption line, once queried.
        pub below: Option<Option<certificate::Line>>,
    }

    impl<'a> Memo<'a> {
        /// Creates an empty memo backed by `arena`.
        pub fn new(arena: &'a mut arena::Arena) -> Memo<'a> {
            Memo {
                arena,
                steps: BTreeMap::new(),
                assumed: BTreeMap::new(),
                readings: BTreeMap::new(),
                emptied: BTreeMap::new(),
                records: BTreeMap::new(),
                below: None,
            }
        }
    }
}

pub(crate) mod watching {
    //! Column-side watch lists and dirty flags for held-level replay passes.

    use std::collections::BTreeMap;

    use num_traits::Signed as _;

    use crate::certificate;
    use crate::certificate::replaying::{joined, premise};

    /// Reader lists and dirty flags for single-row premises and lazy joined premise groups.
    #[derive(Clone, Debug)]
    pub struct Watching {
        readers: Vec<Vec<(usize, certificate::Side)>>,
        hold_slots: BTreeMap<usize, usize>,
        joined_readers: Vec<Vec<(usize, usize, certificate::Side)>>,
        dirty: Vec<bool>,
        hold_dirty: Vec<bool>,
        joined_dirty: Vec<Vec<bool>>,
    }

    impl Watching {
        /// Indexes watch lists for all `premises` and joined `groups` across `width` columns.
        pub fn new(
            width: usize,
            premises: &[premise::Premise],
            groups: &[(usize, Vec<joined::Joined>)],
        ) -> Watching {
            let mut readers: Vec<Vec<(usize, certificate::Side)>> = vec![Vec::new(); width];
            for (at, premise) in premises.iter().enumerate() {
                for (column, coefficient) in premise.terms() {
                    let read = match coefficient.is_positive() {
                        true => certificate::Side::Lower,
                        false => certificate::Side::Upper,
                    };
                    if let Some(listed) = readers.get_mut(*column) {
                        listed.push((at, read));
                    }
                }
            }
            let mut hold_slots: BTreeMap<usize, usize> = BTreeMap::new();
            let mut joined_readers: Vec<Vec<(usize, usize, certificate::Side)>> =
                vec![Vec::new(); width];
            for (group, (hold_at, joins)) in groups.iter().enumerate() {
                hold_slots.insert(*hold_at, group);
                for (at, joined) in joins.iter().enumerate() {
                    for (column, _, coefficient) in joined.terms() {
                        let read = match (coefficient.is_positive(), coefficient.is_negative()) {
                            (true, _) => certificate::Side::Lower,
                            (_, true) => certificate::Side::Upper,
                            (false, false) => continue,
                        };
                        if let Some(listed) = joined_readers.get_mut(*column) {
                            listed.push((group, at, read));
                        }
                    }
                }
            }
            let dirty = vec![true; premises.len()];
            let hold_dirty = vec![true; groups.len()];
            let joined_dirty = groups
                .iter()
                .map(|(_, joins)| vec![true; joins.len()])
                .collect();

            Watching {
                readers,
                hold_slots,
                joined_readers,
                dirty,
                hold_dirty,
                joined_dirty,
            }
        }

        /// Claims single-row premise `at` if dirty, clearing its dirty flag.
        pub fn take_premise(&mut self, at: usize) -> bool {
            let Some(flag) = self.dirty.get_mut(at) else {
                return false;
            };

            std::mem::replace(flag, false)
        }

        /// Claims joined group `group` if its hold line or any join in it is dirty.
        pub fn take_group(&mut self, group: usize) -> Option<Due> {
            let all = self.hold_dirty.get(group).copied().unwrap_or(false);
            let any = self
                .joined_dirty
                .get(group)
                .is_some_and(|flags| flags.iter().any(|flag| *flag));
            if !all && !any {
                return None;
            }
            if let Some(flag) = self.hold_dirty.get_mut(group) {
                *flag = false;
            }

            Some(match all {
                true => Due::All,
                false => Due::Marked,
            })
        }

        /// Claims join `at` in `group` if `due` is [`Due::All`] or the join itself is dirty.
        pub fn take_joined(&mut self, group: usize, at: usize, due: Due) -> bool {
            let marked = self
                .joined_dirty
                .get_mut(group)
                .and_then(|flags| flags.get_mut(at))
                .map(|flag| std::mem::replace(flag, false))
                .unwrap_or(false);

            due == Due::All || marked
        }

        /// Marks every premise and join watching `column` on `side` dirty.
        pub fn mark(&mut self, column: usize, side: certificate::Side) {
            for (reader, read) in self.readers.get(column).into_iter().flatten() {
                if *read == side {
                    if let Some(flag) = self.dirty.get_mut(*reader) {
                        *flag = true;
                    }
                    if let Some(&group) = self.hold_slots.get(reader)
                        && let Some(flag) = self.hold_dirty.get_mut(group)
                    {
                        *flag = true;
                    }
                }
            }
            for (group, reader, read) in self.joined_readers.get(column).into_iter().flatten() {
                if *read == side
                    && let Some(flag) = self
                        .joined_dirty
                        .get_mut(*group)
                        .and_then(|flags| flags.get_mut(*reader))
                {
                    *flag = true;
                }
            }
        }
    }

    /// Which joins in a dirty joined-premise group must be evaluated on the current replay pass.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Due {
        /// Every join in the group (because the shared hold line moved).
        All,
        /// Only individually marked joins.
        Marked,
    }
}

pub mod proof {
    //! In-memory assembled search proof ready for serialization or relocation.

    use num_rational::BigRational;

    use milp_core::certificate;

    use crate::certificate as cert;
    use crate::certificate::manifest::lines;

    /// Completed in-memory search proof containing formatted derived lines, claim, and witness.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Proof {
        derived: lines::Lines,
        claim: cert::Claim,
        solution: Option<Vec<(usize, BigRational)>>,
        line: certificate::Line,
        bound: BigRational,
        over: Option<Vec<(usize, BigRational)>>,
    }

    impl Proof {
        /// Assembles a proof from formatted `derived` lines, `(claim, solution)`, and `(line, bound, over)`.
        pub fn new(
            derived: lines::Lines,
            (claim, solution): (cert::Claim, Option<Vec<(usize, BigRational)>>),
            (line, bound, over): (
                certificate::Line,
                BigRational,
                Option<Vec<(usize, BigRational)>>,
            ),
        ) -> Proof {
            Proof {
                derived,
                claim,
                solution,
                line,
                bound,
                over,
            }
        }

        /// Returns the formatted derived proof lines.
        pub fn derived(&self) -> &lines::Lines {
            &self.derived
        }

        /// Returns the proof's claim (`RTP`).
        pub fn claim(&self) -> &cert::Claim {
            &self.claim
        }

        /// Returns the sparse primal witness solution, if one was proved.
        pub fn solution(&self) -> Option<&[(usize, BigRational)]> {
            self.solution.as_deref()
        }

        /// Returns the line index proving the final assumption-free bound or absurdity.
        pub fn line(&self) -> certificate::Line {
            self.line
        }

        /// Returns the proved bound in the problem's sense without its constant offset.
        pub fn bound(&self) -> &BigRational {
            &self.bound
        }

        /// Returns explicit objective terms for [`Self::line`], or `None` when stated over `OBJ`.
        pub fn over(&self) -> Option<&[(usize, BigRational)]> {
            self.over.as_deref()
        }

        /// Consumes the proof and returns its formatted derived lines.
        pub fn into_derived(self) -> lines::Lines {
            self.derived
        }
    }
}

pub mod reason {
    //! Justification clauses for derived certificate lines.

    use std::fmt;

    use num_rational::BigRational;

    use milp_core::certificate;

    /// Justification explaining why a derived certificate constraint holds.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Reason {
        /// Local branching or cutoff assumption (`asm`).
        Asm,
        /// Non-negative linear combination of earlier lines (`lin`).
        Lin(Vec<(certificate::Line, BigRational)>),
        /// Linear combination followed by Chvatal-Gomory integrality rounding (`rnd`).
        Rnd(Vec<(certificate::Line, BigRational)>),
        /// Disjunction discharge combining two complementary assumptions (`uns`).
        Uns {
            /// `(derived_line, assumption_line)` for the lower branch.
            first: (certificate::Line, certificate::Line),
            /// `(derived_line, assumption_line)` for the upper branch.
            second: (certificate::Line, certificate::Line),
        },
    }

    impl fmt::Display for Reason {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            let (word, listed) = match self {
                Reason::Asm => return write!(formatter, "{{ asm }}"),
                Reason::Uns {
                    first: (i1, l1),
                    second: (i2, l2),
                } => {
                    return write!(
                        formatter,
                        "{{ uns {} {} {} {} }}",
                        i1.get(),
                        l1.get(),
                        i2.get(),
                        l2.get()
                    );
                }
                Reason::Lin(listed) => ("lin", listed),
                Reason::Rnd(listed) => ("rnd", listed),
            };
            write!(formatter, "{{ {word} {}", listed.len())?;
            for (line, multiplier) in listed {
                write!(formatter, " {} {multiplier}", line.get())?;
            }
            write!(formatter, " }}")
        }
    }
}
