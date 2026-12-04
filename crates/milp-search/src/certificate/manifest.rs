//! Lexicographic proof manifest writer chaining per-level certificates.

use std::fmt;
use std::fs;
use std::io;
use std::path::Path;

use sha2::Digest as _;

use milp_core::lp::structure::split::restriction;
use milp_core::model::{level, problem};
use milp_core::space::{self, acceptor, hold};

use crate::certificate::problem as stated;
use crate::certificate::problem::{placing, whole};
use crate::ledger;
use crate::lex::{self, component};

/// Plain-text manifest chaining per-level proof files and the problem statement digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    levels: usize,
    problem: Option<String>,
    components: Vec<Vec<usize>>,
    listings: Vec<listing::Listing>,
}

impl Manifest {
    /// File name of the manifest written inside the output directory.
    pub const FILE: &'static str = "manifest.txt";

    /// Writes per-level proof files, the problem statement, and `manifest.txt` into `dir` from a finished session.
    pub fn write<'p, A, D, L>(
        base: &problem::MipProblem,
        (components, levels): (&[component::Component<'p, A, D>], &[lex::LevelPlan<L>]),
        end: &lex::End,
        ways: &[Option<&restriction::Restriction>],
        dir: &Path,
    ) -> io::Result<Manifest>
    where
        A: acceptor::Acceptor + hold::HoldLowering + space::Space,
        D: ledger::Hook<Witness = A::Witness>,
    {
        let parts: Vec<part::Part<'_>> = components
            .iter()
            .enumerate()
            .map(|(at, component)| {
                let way = ways.get(at).copied().flatten();
                let problem = way.map_or(base, restriction::Restriction::problem);
                let state = component.case().shared();
                part::Part::new(
                    (problem, way),
                    (
                        state.domain().collected(),
                        state.held(),
                        state
                            .incumbent()
                            .map(|incumbent| incumbent.solution().point().values()),
                    ),
                )
            })
            .collect();

        let combinations: Vec<lex::Combination> = base
            .objectives()
            .levels()
            .map(|(id, _)| {
                levels
                    .iter()
                    .find(|plan| plan.level == id)
                    .map_or(lex::Combination::Sum, lex::LevelPlan::combine)
            })
            .collect();

        Manifest::of(base, (&parts, &combinations), end, dir)
    }

    /// Writes per-level proof files and `manifest.txt` into `dir` from pre-extracted component parts.
    pub fn of(
        base: &problem::MipProblem,
        (parts, combinations): (&[part::Part<'_>], &[lex::Combination]),
        end: &lex::End,
        dir: &Path,
    ) -> io::Result<Manifest> {
        let (records, opened) = match end {
            lex::End::Solved { records, .. } | lex::End::Unsolved { records, .. } => {
                (records, records.len())
            }
            lex::End::Infeasible { records } => (records, records.len().saturating_add(1)),
            lex::End::Stopped { records, at, .. } => (records, at.saturating_add(1)),
        };
        let count = base.objectives().levels().count();
        // A lazy family's rows are in no stated problem, so no level's proof would be over the
        // problem the run solved.
        let lazy = !base.families().is_empty()
            || parts
                .iter()
                .any(|part| !part.problem().families().is_empty());
        // Each finished level's limit over each component, or why a later proof cannot hold it.
        let mut limits: Vec<limit::Limit> = Vec::new();
        let mut held: Vec<Option<uncertified::Uncertified>> = Vec::new();
        for (index, (id, listed)) in base.objectives().levels().enumerate() {
            let combined = combinations.get(index).copied();
            let recorded = records.get(index).and_then(|record| record.value());
            let mut refused = None;
            for (component, part) in parts.iter().enumerate() {
                let Some(hold) = part.held().iter().find(|hold| hold.level() == id) else {
                    continue;
                };
                let limit = hold.limit();
                let value = match (combined, parts.len(), listed.rule()) {
                    (Some(lex::Combination::Max), _, _) | (_, 1, _) => recorded,
                    (_, _, level::Rule::Exact) => Some(limit),
                    _ => None,
                };
                let offset = part
                    .problem()
                    .objectives()
                    .level(id)
                    .map_or(0, level::Level::offset);
                match (value, limit.ceil().checked_sub(offset)) {
                    (Some(value), Some(side)) => limits.push(limit::Limit::new(
                        (id, component),
                        (value, limit, side),
                        listed.rule(),
                    )),
                    _ => refused = Some(uncertified::Uncertified::Loosened),
                }
            }
            held.push(refused);
        }

        fs::create_dir_all(dir)?;
        let statement = statement::Statement::of(base);
        if let Some(statement) = &statement {
            fs::write(dir.join(statement::Statement::FILE), statement.to_string())?;
        }
        let mut listings = Vec::with_capacity(count);
        for (index, (id, listed)) in base.objectives().levels().enumerate() {
            let earlier: Vec<limit::Limit> = limits
                .iter()
                .filter(|limit| limit.level() < id)
                .copied()
                .collect();
            let refused = held
                .iter()
                .take(index)
                .find_map(|refused| *refused)
                .or(lazy.then_some(uncertified::Uncertified::Lazy))
                .or((index >= opened).then_some(uncertified::Uncertified::Unread));
            let proved = match refused {
                Some(reason) => Err(reason),
                None => Manifest::level(
                    (base, parts),
                    (id, combinations.get(index).copied()),
                    &earlier,
                    dir,
                )?,
            };
            listings.push(listing::Listing::new(
                (
                    id,
                    listed.offset(),
                    records.get(index).and_then(|record| record.value()),
                ),
                combinations
                    .get(index)
                    .copied()
                    .unwrap_or(lex::Combination::Sum),
                earlier,
                proved,
            ));
        }
        let manifest = Manifest {
            levels: count,
            problem: statement.as_ref().map(statement::Statement::digest),
            components: parts
                .iter()
                .map(|part| placing::Placing::columns(base, part))
                .collect(),
            listings,
        };
        fs::write(dir.join(Manifest::FILE), manifest.to_string())?;

        Ok(manifest)
    }

    /// Returns the SHA-256 digest of the companion problem statement, if written.
    pub fn problem(&self) -> Option<&str> {
        self.problem.as_deref()
    }

    /// Returns the per-level manifest listings in level order.
    pub fn listings(&self) -> &[listing::Listing] {
        &self.listings
    }

    /// Returns each component's global column indices in the base problem.
    pub fn components(&self) -> &[Vec<usize>] {
        &self.components
    }

    // A level's file: each component's proof, combined over the whole problem where there are
    // several, written and checked against the size cap.
    fn level(
        (base, parts): (&problem::MipProblem, &[part::Part<'_>]),
        (id, combined): (level::Id, Option<lex::Combination>),
        limits: &[limit::Limit],
        dir: &Path,
    ) -> io::Result<Result<listing::Proved, uncertified::Uncertified>> {
        let cap = parts
            .iter()
            .find_map(|part| part.levelled())
            .map(levelled::Levelled::cap);
        let levelling = levelling::Levelling::new(id, limits);
        let mut proved = Vec::with_capacity(parts.len());
        let mut lower_bytes = 0_u64;
        for (component, part) in parts.iter().enumerate() {
            let done = match levelling.prove((component, part)) {
                Ok(done) => done,
                Err(reason) => return Ok(Err(reason)),
            };
            // Relocation can shrink an empty-objective `OBJ` line by at most two bytes (`OBJ` -> `0`).
            let shrink = u64::try_from(done.1.derived().len())
                .unwrap_or(u64::MAX)
                .saturating_mul(2);
            lower_bytes =
                lower_bytes.saturating_add(done.1.derived().bytes().get().saturating_sub(shrink));
            if cap.is_some_and(|cap| lower_bytes > cap.get()) {
                return Ok(Err(uncertified::Uncertified::Size));
            }
            proved.push(done);
        }
        let name = format!("level-{}.vipr", id.slot());
        let path = dir.join(&name);
        let single = parts.len() == 1 && parts.iter().all(|part| part.way().is_none());
        let (problem, derived, claim, solution, proves): (stated::Problem, lines::Lines, _, _, _) =
            match (single, proved.pop()) {
                (true, Some((problem, proof))) => {
                    let proves = vec![(0, proof.line(), proof.bound().clone())];
                    let claim = proof.claim().clone();
                    let solution = proof.solution().map(<[_]>::to_vec);
                    (problem, proof.into_derived(), claim, solution, proves)
                }
                (_, last) => {
                    proved.extend(last);
                    let combined =
                        whole::Whole::new(base, id, combined.unwrap_or(lex::Combination::Sum))
                            .combine(parts, proved, limits, cap);
                    match combined {
                        Ok((problem, derived, (claim, solution), proves)) => {
                            (problem, derived, claim, solution, proves)
                        }
                        Err(reason) => return Ok(Err(reason)),
                    }
                }
            };
        let written =
            writing::Writing::new(&problem, &derived, &claim, solution.as_deref()).write(&path);
        let cap = cap.map_or(u64::MAX, milp_core::control::memory::Bytes::get);
        match written {
            Ok(bytes) if bytes <= cap => {}
            Ok(_) => {
                fs::remove_file(&path)?;
                return Ok(Err(uncertified::Uncertified::Size));
            }
            Err(_) => return Ok(Err(uncertified::Uncertified::Written)),
        }
        let digest = sha2::Sha256::digest(fs::read(&path)?);

        Ok(Ok(listing::Proved {
            file: name,
            digest: digest.iter().map(|byte| format!("{byte:02x}")).collect(),
            claim,
            proves,
        }))
    }
}

// `VIPR-MANIFEST 1`, `LEVELS <count> COMPONENTS <count>`, `PROBLEM SHA256 <digest>` (`none`
// where there is no statement), a `COMPONENT <b> COLUMNS <n> <c>…`
// line per component, each level's listing, and `END`.
impl fmt::Display for Manifest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(formatter, "VIPR-MANIFEST 1")?;
        writeln!(
            formatter,
            "LEVELS {} COMPONENTS {}",
            self.levels,
            self.components.len()
        )?;
        writeln!(
            formatter,
            "PROBLEM SHA256 {}",
            self.problem.as_deref().unwrap_or("none")
        )?;
        for (component, columns) in self.components.iter().enumerate() {
            write!(formatter, "COMPONENT {component} COLUMNS {}", columns.len())?;
            for column in columns {
                write!(formatter, " {column}")?;
            }
            writeln!(formatter)?;
        }
        for listing in &self.listings {
            write!(formatter, "{listing}")?;
        }
        writeln!(formatter, "END")
    }
}

pub mod levelled {
    //! Per-level proof collection sink for lexicographic runs.

    use milp_core::certificate::derivation;
    use milp_core::certificate::{self, proof};
    use milp_core::control::memory;
    use milp_core::cut;
    use milp_core::model::{level, value};
    use milp_core::space::{change, node, record};

    use crate::certificate::manifest::segment;
    use crate::certificate::searching::collected;

    /// Lexicographic [`certificate::Sink`] partitioning search events into one [`segment::Segment`] per opened level.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Levelled {
        segments: Vec<segment::Segment>,
        cap: memory::Bytes,
    }

    impl Levelled {
        /// Starts collecting from `level` with a per-level certificate byte cap of `cap`.
        pub fn new(level: level::Id, cap: memory::Bytes) -> Levelled {
            Levelled {
                segments: vec![segment::Segment::new(level)],
                cap,
            }
        }

        /// Returns the maximum serialized byte budget allowed per level proof.
        pub fn cap(&self) -> memory::Bytes {
            self.cap
        }

        /// Records the incumbent point (if any) when leaving the current level.
        pub fn leave(&mut self, point: Option<Vec<i64>>) {
            if let Some(segment) = self.segments.last_mut() {
                segment.leave(point);
            }
        }

        /// Opens a fresh collection segment for `level`.
        pub fn begin(&mut self, level: level::Id) {
            self.segments.push(segment::Segment::new(level));
        }

        /// Returns the latest segment recorded for `level`, or `None` if it never opened.
        pub fn segment(&self, level: level::Id) -> Option<&segment::Segment> {
            self.segments
                .iter()
                .rev()
                .find(|segment| segment.level() == level)
        }

        /// Returns all recorded level segments in open order.
        pub fn segments(&self) -> &[segment::Segment] {
            &self.segments
        }

        /// Records an incumbent objective value discovered at `level`.
        pub fn found(&mut self, level: level::Id, value: value::Value) {
            if let Some(segment) = self.of(level) {
                segment.improved(value);
            }
        }

        /// Records an incumbent objective value inherited into `level` from an earlier level.
        pub fn inherited(&mut self, level: level::Id, value: value::Value) {
            if let Some(segment) = self.of(level) {
                segment.carried(value);
            }
        }

        /// Records a proven bound or infeasibility outcome at `level`.
        pub fn proved(&mut self, level: level::Id, bound: proof::Proven) {
            if let Some(segment) = self.of(level) {
                segment.raised(bound);
            }
        }

        fn last(&mut self) -> Option<&mut collected::Collected> {
            self.segments
                .last_mut()
                .map(segment::Segment::collected_mut)
        }

        // The latest segment of `level`, else the last: a row learned at a level is handed over once
        // the next has begun, tagged with the level it was learned at.
        fn of(&mut self, level: level::Id) -> Option<&mut segment::Segment> {
            let at = self
                .segments
                .iter()
                .rposition(|segment| segment.level() == level)
                .or_else(|| self.segments.len().checked_sub(1))?;

            self.segments.get_mut(at)
        }

        fn tagged(&mut self, level: level::Id) -> Option<&mut collected::Collected> {
            self.of(level).map(segment::Segment::collected_mut)
        }
    }

    impl certificate::Sink for Levelled {
        fn read(&mut self, reading: certificate::Reading) {
            if let Some(collected) = self.tagged(reading.level()) {
                certificate::Sink::read(collected, reading);
            }
        }

        fn branched(
            &mut self,
            parent: &[node::NodeId],
            children: [(node::NodeId, change::Change); 2],
        ) {
            if let Some(collected) = self.last() {
                certificate::Sink::branched(collected, parent, children);
            }
        }

        fn closed(
            &mut self,
            lineage: &[node::NodeId],
            own: Option<change::Change>,
            site: record::Site,
            emptied: Option<certificate::Emptied>,
        ) {
            if let Some(collected) = self.last() {
                certificate::Sink::closed(collected, lineage, own, site, emptied);
            }
        }

        fn derived(
            &mut self,
            level: level::Id,
            at: cut::RowRef,
            derivation: derivation::Derivation,
        ) {
            if let Some(collected) = self.tagged(level) {
                certificate::Sink::derived(collected, level, at, derivation);
            }
        }

        fn unstated(&mut self, level: level::Id, at: cut::RowRef, family: Option<cut::Family>) {
            if let Some(collected) = self.tagged(level) {
                certificate::Sink::unstated(collected, level, at, family);
            }
        }
    }
}

pub(crate) mod levelling {
    //! Per-component proof construction for one lexicographic level.

    use num_bigint::BigInt;
    use num_rational::BigRational;

    use milp_core::certificate;
    use milp_core::certificate::proof as core_proof;
    use milp_core::lp::objective;
    use milp_core::model::{level, value};

    use crate::certificate as cert;
    use crate::certificate::manifest::{limit, part, uncertified};
    use crate::certificate::problem::{self, mapped};
    use crate::certificate::searching::{self, collected, proof};

    /// Proves a single lexicographic level over one component with earlier-level holds attached.
    #[derive(Clone, Copy, Debug)]
    pub struct Levelling<'a> {
        level: level::Id,
        limits: &'a [limit::Limit],
    }

    impl<'a> Levelling<'a> {
        /// Creates a level prover for `level` subject to earlier-level `limits`.
        pub fn new(level: level::Id, limits: &'a [limit::Limit]) -> Levelling<'a> {
            Levelling { level, limits }
        }

        /// Builds component `at`'s held problem statement and proves its claim at this level.
        pub fn prove(
            &self,
            (at, part): (usize, &part::Part<'_>),
        ) -> Result<(problem::Problem, proof::Proof), uncertified::Uncertified> {
            let levelled = part.levelled().ok_or(uncertified::Uncertified::Off)?;
            let segment = levelled
                .segment(self.level)
                .ok_or(uncertified::Uncertified::Unread)?;
            let collected = segment.collected();
            let mip = part.problem();
            let listed = mip
                .objectives()
                .level(self.level)
                .ok_or(uncertified::Uncertified::Component)?;
            let held: Vec<(level::Id, i128)> = self
                .limits
                .iter()
                .filter(|limit| limit.component() == at && limit.level() < self.level)
                .map(|limit| (limit.level(), limit.side()))
                .collect();
            let problem = problem::Problem::of(mip, self.level, &held)
                .ok_or(uncertified::Uncertified::Component)?;
            let moved = Levelling::read(mip, &problem, collected)?;

            let mapped = mapped::Mapped::identity(mip.rows().len(), mip.columns().len());
            let grid = match objective::Integral::new(mip).holds(listed) {
                true => listed.grid(),
                false => None,
            };
            let rational = |value: value::Value| {
                BigRational::new(
                    BigInt::from(value.numerator()),
                    BigInt::from(value.denominator()),
                )
            };
            let constant = BigRational::from_integer(BigInt::from(listed.offset()));
            let point: Option<Vec<BigRational>> = part.exact_at(self.level);
            let outcome = match segment.proved() {
                Some(core_proof::Proven::Bound(bound)) => Some(rational(bound)),
                Some(core_proof::Proven::Infeasible) | None => None,
            };
            let incumbent = segment.cutoff().map(|cutoff| rational(cutoff) - &constant);
            let proved = searching::Searching::new(&problem, &mapped, cert::Rows::Read)
                .prove(
                    (collected, point.as_deref()),
                    (incumbent, grid, outcome),
                    (&moved, Some(levelled.cap())),
                )
                .map_err(|(reason, _)| reason)?;

            Ok((problem, proved.0))
        }

        // The search read the problem's own boxes as its proof states them, the first reading's
        // bounds undone, and held each earlier level only on its own row or, for a level costing one
        // column, that column's cap; a reduction, or a hold's effect on another row, is not stated.
        // A hold's effect on the boxes is handed back: each column's upper side the base holds below
        // the stated one, which the proof then states by a replay of the hold. A lower side the base
        // raised is not stated, and a reading that reads it is refused alone.
        fn read(
            mip: &milp_core::model::problem::MipProblem,
            stated: &problem::Problem,
            collected: &collected::Collected,
        ) -> Result<Vec<(usize, BigRational)>, uncertified::Uncertified> {
            let moved = match collected.base() {
                Some(base) if base.len() != stated.columns().len() => {
                    return Err(uncertified::Uncertified::Reduced);
                }
                Some(base) => base
                    .iter()
                    .filter_map(|entry| {
                        let (_, own) = stated.columns().get(entry.column.slot())?;
                        let engine = BigRational::from_integer(BigInt::from(entry.upper));
                        own.as_ref()
                            .is_some_and(|(_, own)| engine < *own)
                            .then_some((entry.column.slot(), engine))
                    })
                    .collect(),
                None => Vec::new(),
            };
            let own = |row, level| {
                mip.objectives()
                    .level(level)
                    .is_some_and(|listed| listed.row() == Some(row))
            };
            let effect = collected.readings().iter().any(|reading| {
                reading.ranges().iter().any(|(row, source)| match source {
                    certificate::Source::Held(level) => !own(*row, *level),
                    certificate::Source::Cap(_) => false,
                })
            });
            match effect {
                true => Err(uncertified::Uncertified::HoldEffect),
                false => Ok(moved),
            }
        }
    }
}

pub mod part {
    //! Read-only component handle supplied to manifest and level proof writers.

    use num_bigint::BigInt;
    use num_rational::BigRational;

    use milp_core::lp::structure::split::restriction;
    use milp_core::model::{level, problem};
    use milp_core::space::hold;

    use crate::certificate::manifest::levelled;

    /// Borrowed view of one component's problem, collected search proof data, holds, and incumbent witnesses.
    #[derive(Clone, Copy, Debug)]
    pub struct Part<'a> {
        problem: &'a problem::MipProblem,
        way: Option<&'a restriction::Restriction>,
        levelled: Option<&'a levelled::Levelled>,
        held: &'a [hold::Hold],
        point: Option<&'a [i64]>,
        exact: Option<&'a [Option<Vec<BigRational>>]>,
    }

    impl<'a> Part<'a> {
        /// Creates a component view over `(problem, way)` and `(levelled, held, point)`.
        pub fn new(
            (problem, way): (
                &'a problem::MipProblem,
                Option<&'a restriction::Restriction>,
            ),
            (levelled, held, point): (
                Option<&'a levelled::Levelled>,
                &'a [hold::Hold],
                Option<&'a [i64]>,
            ),
        ) -> Part<'a> {
            Part {
                problem,
                way,
                levelled,
                held,
                point,
                exact: None,
            }
        }

        /// Attaches exact per-level rational witnesses (indexed by level slot) for mixed models with fractional continuous columns.
        #[must_use]
        pub fn with_exact(self, exact: &'a [Option<Vec<BigRational>>]) -> Part<'a> {
            Part {
                exact: Some(exact),
                ..self
            }
        }

        /// Returns the component's MIP problem.
        pub fn problem(&self) -> &'a problem::MipProblem {
            self.problem
        }

        /// Returns the restriction mapping the base problem onto this component, or `None` for the whole problem.
        pub fn way(&self) -> Option<&'a restriction::Restriction> {
            self.way
        }

        /// Returns the collected per-level proof sink for this component, if proof collection was active.
        pub fn levelled(&self) -> Option<&'a levelled::Levelled> {
            self.levelled
        }

        /// Returns the lexicographic holds applied to this component.
        pub fn held(&self) -> &'a [hold::Hold] {
            self.held
        }

        /// Returns the final integer incumbent point in this component's columns, if any.
        pub fn point(&self) -> Option<&'a [i64]> {
            self.point
        }

        /// Returns the integer incumbent point recorded when leaving `level`, falling back to [`Self::point`].
        pub fn point_at(&self, level: level::Id) -> Option<&'a [i64]> {
            match self
                .levelled
                .and_then(|levelled| levelled.segment(level))
                .and_then(|segment| segment.left())
            {
                Some(left) => left,
                None => self.point,
            }
        }

        /// Returns an exact rational witness at `level`, preferring caller-supplied rational witnesses over [`Self::point_at`].
        pub fn exact_at(&self, level: level::Id) -> Option<Vec<BigRational>> {
            if let Some(exact) = self.exact
                && let Some(witness) = exact.get(level.slot())
            {
                return witness.clone();
            }

            self.point_at(level).map(|point| {
                point
                    .iter()
                    .map(|value| BigRational::from_integer(BigInt::from(*value)))
                    .collect()
            })
        }
    }
}

pub mod segment {
    //! Per-level proof collection segment within a lexicographic run.

    use milp_core::certificate::proof;
    use milp_core::model::{level, value};

    use crate::certificate::searching::collected;

    /// Collected search evidence, incumbent values, proved outcome, and exit witness for one level.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Segment {
        level: level::Id,
        collected: collected::Collected,
        found: Option<value::Value>,
        inherited: Option<value::Value>,
        proved: Option<proof::Proven>,
        left: Option<Option<Vec<i64>>>,
    }

    impl Segment {
        /// Creates an empty proof segment for `level`.
        pub fn new(level: level::Id) -> Segment {
            Segment {
                level,
                collected: collected::Collected::default(),
                found: None,
                inherited: None,
                proved: None,
                left: None,
            }
        }

        /// Returns the level identifier for this segment.
        pub fn level(&self) -> level::Id {
            self.level
        }

        /// Returns the search events collected during this level.
        pub fn collected(&self) -> &collected::Collected {
            &self.collected
        }

        /// Returns a mutable reference to the collected search events.
        pub fn collected_mut(&mut self) -> &mut collected::Collected {
            &mut self.collected
        }

        /// Returns the last incumbent value found during this level, if any.
        pub fn found(&self) -> Option<value::Value> {
            self.found
        }

        /// Returns the incumbent value inherited into this level from earlier levels, if any.
        pub fn inherited(&self) -> Option<value::Value> {
            self.inherited
        }

        /// Returns the tightest incumbent cutoff active at this level (minimum of found and inherited).
        pub fn cutoff(&self) -> Option<value::Value> {
            [self.found, self.inherited].into_iter().flatten().min()
        }

        /// Returns the last bound or infeasibility outcome proved at this level.
        pub fn proved(&self) -> Option<proof::Proven> {
            self.proved
        }

        /// Returns `Some(point)` once the run has left this level, or `None` while still active.
        pub fn left(&self) -> Option<Option<&[i64]>> {
            self.left.as_ref().map(Option::as_deref)
        }

        /// Records the incumbent point held when leaving this level.
        pub fn leave(&mut self, point: Option<Vec<i64>>) {
            self.left = Some(point);
        }

        /// Records a newly found incumbent value at this level.
        pub fn improved(&mut self, value: value::Value) {
            self.found = Some(value);
        }

        /// Records an incumbent value inherited into this level.
        pub fn carried(&mut self, value: value::Value) {
            self.inherited = Some(value);
        }

        /// Records a proven bound or infeasibility result at this level.
        pub fn raised(&mut self, bound: proof::Proven) {
            self.proved = Some(bound);
        }
    }
}

pub mod limit {
    //! Earlier-level hold limits recorded in lexicographic manifests.

    use std::fmt;

    use milp_core::model::{level, value};

    use crate::certificate;

    /// Hold limit constraining one earlier level over one component in subsequent level proofs.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Limit {
        level: level::Id,
        component: usize,
        value: value::Value,
        limit: value::Value,
        side: i128,
        rule: level::Rule,
    }

    impl Limit {
        /// Creates a hold limit for `(level, component)` with `(value, limit, side)` under `rule`.
        pub fn new(
            (level, component): (level::Id, usize),
            (value, limit, side): (value::Value, value::Value, i128),
            rule: level::Rule,
        ) -> Limit {
            Limit {
                level,
                component,
                value,
                limit,
                side,
                rule,
            }
        }

        /// Returns the held level identifier.
        pub fn level(&self) -> level::Id {
            self.level
        }

        /// Returns the component index to which this hold applies.
        pub fn component(&self) -> usize {
            self.component
        }

        /// Returns the base objective value at which the component was held.
        pub fn value(&self) -> value::Value {
            self.value
        }

        /// Returns the tolerated objective limit (base value plus rule tolerance).
        pub fn limit(&self) -> value::Value {
            self.limit
        }

        /// Returns the integer right-hand side used on the held row without the level constant.
        pub fn side(&self) -> i128 {
            self.side
        }

        /// Returns the tolerance added to [`Self::value`] by the level's hold rule.
        pub fn tolerance(&self) -> value::Value {
            self.limit.saturating_sub(self.value)
        }
    }

    // `HOLD <level> COMPONENT <b> VALUE <v> TOLERANCE <t> LIMIT <l> SIDE <s> RULE <rule>`, the rule
    // `exact`, `tolerance <n>/<d>` or `absolute <a>`.
    impl fmt::Display for Limit {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                formatter,
                "HOLD {} COMPONENT {} VALUE {} TOLERANCE {} LIMIT {} SIDE {} RULE ",
                self.level.slot(),
                self.component,
                self.value,
                self.tolerance(),
                self.limit,
                self.side
            )?;
            write!(formatter, "{}", certificate::Ruling(self.rule))
        }
    }
}

pub mod listing {
    //! Per-level entries in a lexicographic certificate manifest.

    use std::fmt;

    use num_rational::BigRational;

    use milp_core::certificate;
    use milp_core::model::{level, value};

    use crate::certificate as cert;
    use crate::certificate::manifest::{limit, uncertified};
    use crate::lex;

    /// Metadata for a level whose proof file was written and hashed.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Proved {
        /// File name of the level's proof inside the manifest directory.
        pub file: String,
        /// Lowercase hexadecimal SHA-256 digest of the proof file.
        pub digest: String,
        /// Claim stated in the proof file's `RTP` section.
        pub claim: cert::Claim,
        /// Per-component `(component, line, bound)` entries without the level constant.
        pub proves: Vec<(usize, certificate::Line, BigRational)>,
    }

    /// One level's entry in a lexicographic certificate manifest.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Listing {
        level: level::Id,
        constant: i128,
        value: Option<value::Value>,
        combination: lex::Combination,
        limits: Vec<limit::Limit>,
        proved: Result<Proved, uncertified::Uncertified>,
    }

    impl Listing {
        /// Creates a manifest listing for `(level, constant, value)` with its combination rule, holds, and proof outcome.
        pub fn new(
            (level, constant, value): (level::Id, i128, Option<value::Value>),
            combination: lex::Combination,
            limits: Vec<limit::Limit>,
            proved: Result<Proved, uncertified::Uncertified>,
        ) -> Listing {
            Listing {
                level,
                constant,
                value,
                combination,
                limits,
                proved,
            }
        }

        /// Returns the combined incumbent value recorded at the end of this level, if any.
        pub fn value(&self) -> Option<value::Value> {
            self.value
        }

        /// Returns the level identifier.
        pub fn level(&self) -> level::Id {
            self.level
        }

        /// Returns the level's constant objective offset.
        pub fn constant(&self) -> i128 {
            self.constant
        }

        /// Returns how component objectives combine at this level.
        pub fn combination(&self) -> lex::Combination {
            self.combination
        }

        /// Returns the earlier-level hold limits active during this level.
        pub fn limits(&self) -> &[limit::Limit] {
            &self.limits
        }

        /// Returns the written proof metadata, or why this level went uncertified.
        pub fn proved(&self) -> Result<&Proved, uncertified::Uncertified> {
            self.proved.as_ref().map_err(|reason| *reason)
        }
    }

    // `LEVEL <i> CONSTANT <k> VALUE <v> COMBINE <sum|max> FILE <name> SHA256 <digest> RTP <claim>`
    // with a `PROVES <i> COMPONENT <b> LINE <index> BOUND <bound>` line per component, or `LEVEL <i>
    // CONSTANT <k> VALUE <v> COMBINE <sum|max> UNCERTIFIED <reason>`, the value `none` where there is
    // none; then a `HOLD` line per earlier level and component.
    impl fmt::Display for Listing {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            let level = self.level.slot();
            write!(formatter, "LEVEL {level} CONSTANT {} VALUE ", self.constant)?;
            match self.value {
                Some(value) => write!(formatter, "{value} ")?,
                None => write!(formatter, "none ")?,
            }
            match self.combination {
                lex::Combination::Sum => write!(formatter, "COMBINE sum ")?,
                lex::Combination::Max => write!(formatter, "COMBINE max ")?,
            }
            match &self.proved {
                Ok(proved) => {
                    writeln!(
                        formatter,
                        "FILE {} SHA256 {} RTP {}",
                        proved.file, proved.digest, proved.claim
                    )?;
                    for (component, line, bound) in &proved.proves {
                        writeln!(
                            formatter,
                            "PROVES {level} COMPONENT {component} LINE {} BOUND {bound}",
                            line.get()
                        )?;
                    }
                }
                Err(reason) => writeln!(formatter, "UNCERTIFIED {reason}")?,
            }
            for limit in &self.limits {
                writeln!(formatter, "{limit}")?;
            }

            Ok(())
        }
    }
}

pub mod statement {
    //! Multi-level problem statement file accompanying a lexicographic manifest.

    use std::fmt;

    use num_rational::BigRational;
    use sha2::Digest as _;

    use milp_core::model::problem as model;

    use crate::certificate::{self, problem};

    /// Complete lexicographic problem statement written as `problem.txt` beside a manifest.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Statement {
        levels: Vec<(i128, certificate::Ruling, Vec<(usize, BigRational)>)>,
        base: problem::Problem,
    }

    impl Statement {
        /// File name of the problem statement written beside `manifest.txt`.
        pub const FILE: &'static str = "problem.txt";

        /// Builds a lexicographic statement from `mip`, returning `None` if `mip` defines no levels.
        pub fn of(mip: &model::MipProblem) -> Option<Statement> {
            let first = mip.objectives().levels().next()?.0;
            let base = problem::Problem::of(mip, first, &[])?;
            let levels = mip
                .objectives()
                .levels()
                .map(|(id, listed)| {
                    let stated = problem::Problem::of(mip, id, &[])?;
                    Some((
                        listed.offset(),
                        certificate::Ruling(listed.rule()),
                        stated.objective().to_vec(),
                    ))
                })
                .collect::<Option<Vec<_>>>()?;

            Some(Statement { levels, base })
        }

        /// Returns the lowercase hexadecimal SHA-256 digest of this statement's serialized text.
        pub fn digest(&self) -> String {
            sha2::Sha256::digest(self.to_string().as_bytes())
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect()
        }
    }

    // `VIPR-PROBLEM 1`, `LEVELS <count>`, a `LEVEL <i> CONSTANT <k> RULE <rule> OBJ min <n> <c> <v>…`
    // line per level, then the base problem's `VAR`, `INT` and `CON` sections as a level's file
    // states them, and `END`.
    impl fmt::Display for Statement {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            writeln!(formatter, "VIPR-PROBLEM 1")?;
            writeln!(formatter, "LEVELS {}", self.levels.len())?;
            for (index, (constant, rule, objective)) in self.levels.iter().enumerate() {
                write!(
                    formatter,
                    "LEVEL {index} CONSTANT {constant} RULE {rule} OBJ min {}",
                    objective.len()
                )?;
                for (column, cost) in objective {
                    write!(formatter, " {column} {cost}")?;
                }
                writeln!(formatter)?;
            }
            let base = &self.base;
            writeln!(formatter, "VAR {}", base.names().len())?;
            for name in base.names() {
                writeln!(formatter, "{name}")?;
            }
            writeln!(formatter, "INT {}", base.integer().len())?;
            for column in base.integer() {
                writeln!(formatter, "{column}")?;
            }
            writeln!(
                formatter,
                "CON {} {}",
                base.constraints().len(),
                base.bounds()
            )?;
            for constraint in base.constraints() {
                writeln!(formatter, "{constraint}")?;
            }
            writeln!(formatter, "END")
        }
    }
}

pub mod writing {
    //! Buffered VIPR 1.0 certificate file serializer.

    use std::fs;
    use std::io::{self, Write as _};
    use std::path::Path;

    use num_rational::BigRational;

    use crate::certificate::manifest::lines;
    use crate::certificate::{self, problem};

    /// Serializes a stated [`problem::Problem`], formatted [`lines::Lines`], claim, and witness in VIPR 1.0 format.
    #[derive(Clone, Copy, Debug)]
    pub struct Writing<'w> {
        problem: &'w problem::Problem,
        derived: &'w lines::Lines,
        claim: &'w certificate::Claim,
        solution: Option<&'w [(usize, BigRational)]>,
    }

    impl<'w> Writing<'w> {
        /// Creates a VIPR 1.0 writer for `problem`, `derived`, `claim`, and optional primal `solution`.
        pub fn new(
            problem: &'w problem::Problem,
            derived: &'w lines::Lines,
            claim: &'w certificate::Claim,
            solution: Option<&'w [(usize, BigRational)]>,
        ) -> Writing<'w> {
            Writing {
                problem,
                derived,
                claim,
                solution,
            }
        }

        /// Writes the certificate file to `path` and returns the total number of bytes written.
        pub fn write(&self, path: &Path) -> io::Result<u64> {
            let file = fs::File::create(path)?;
            let mut out = io::BufWriter::new(file);
            self.write_to(&mut out)?;
            out.flush()?;

            fs::metadata(path).map(|metadata| metadata.len())
        }

        /// Returns the exact serialized VIPR byte length without writing a file to disk.
        pub fn byte_len(&self) -> io::Result<u64> {
            let mut counter = ByteCounter(0);
            self.write_to(&mut counter)?;

            Ok(counter.0)
        }

        fn write_to(&self, out: &mut impl io::Write) -> io::Result<()> {
            let problem = self.problem;
            writeln!(out, "VER 1.0")?;
            writeln!(out, "VAR {}", problem.names().len())?;
            for name in problem.names() {
                writeln!(out, "{name}")?;
            }
            writeln!(out, "INT {}", problem.integer().len())?;
            for column in problem.integer() {
                writeln!(out, "{column}")?;
            }
            let objective = match problem.sense() {
                certificate::Direction::Minimise => "min",
                certificate::Direction::Maximise => "max",
            };
            write!(out, "OBJ {objective}\n{}", problem.objective().len())?;
            for (column, cost) in problem.objective() {
                write!(out, " {column} {cost}")?;
            }
            writeln!(out)?;
            writeln!(
                out,
                "CON {} {}",
                problem.constraints().len(),
                problem.bounds()
            )?;
            for constraint in problem.constraints() {
                writeln!(out, "{constraint}")?;
            }
            writeln!(out, "RTP {}", self.claim)?;
            match self.solution {
                Some(values) => {
                    write!(out, "SOL 1\npoint {}", values.len())?;
                    for (column, value) in values {
                        write!(out, " {column} {value}")?;
                    }
                    writeln!(out)?;
                }
                None => writeln!(out, "SOL 0")?,
            }
            writeln!(out, "DER {}", self.derived.len())?;
            self.derived.write_to(out)
        }
    }

    struct ByteCounter(u64);

    impl io::Write for ByteCounter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0 = self
                .0
                .saturating_add(u64::try_from(buf.len()).unwrap_or(u64::MAX));

            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
}

pub mod lines {
    //! Chunked UTF-8 storage for formatted proof derivation lines.

    use std::io;

    use milp_core::control::memory;

    use crate::certificate;
    use crate::certificate::manifest::{sizing, uncertified};

    /// Formatted derived proof lines stored across fixed-size UTF-8 chunks.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Lines {
        chunks: Vec<String>,
        count: usize,
        bytes: memory::Bytes,
    }

    impl Lines {
        // Target size of each text chunk once a proof grows beyond one chunk.
        const CHUNK: usize = 1 << 20;

        /// Creates an empty formatted line buffer.
        pub fn new() -> Lines {
            Lines::default()
        }

        /// Formats a slice of derivations into a new `Lines` buffer.
        pub fn from_derived(derived: &[certificate::Derivation]) -> Lines {
            let mut lines = Lines::new();
            for line in derived {
                lines.push(line);
            }

            lines
        }

        /// Returns the number of stored derivation lines.
        pub fn len(&self) -> usize {
            self.count
        }

        /// Returns `true` if no derivation lines have been stored.
        pub fn is_empty(&self) -> bool {
            self.count == 0
        }

        /// Returns the total serialized byte count across all stored lines.
        pub fn bytes(&self) -> memory::Bytes {
            self.bytes
        }

        /// Reports whether adding `added` bytes would exceed `cap`.
        pub fn exceeds(&self, added: memory::Bytes, cap: Option<memory::Bytes>) -> bool {
            cap.is_some_and(|cap| self.bytes.get().saturating_add(added.get()) > cap.get())
        }

        /// Formats and appends `line` without enforcing a byte cap.
        pub fn push(&mut self, line: &certificate::Derivation) {
            let formatted = format!("{line}");
            let _ = self.push_line(&formatted, None);
        }

        /// Formats and appends `line`, returning [`uncertified::Uncertified::Size`] if `cap` would be exceeded.
        pub fn push_capped(
            &mut self,
            line: &certificate::Derivation,
            cap: Option<memory::Bytes>,
        ) -> Result<(), uncertified::Uncertified> {
            let lower = sizing::Sizing::derivation(line);
            if cap.is_some_and(|cap| self.bytes.get().saturating_add(lower.get()) > cap.get()) {
                return Err(uncertified::Uncertified::Size);
            }
            let formatted = format!("{line}");

            self.push_line(&formatted, cap)
        }

        /// Appends one pre-formatted line (without trailing newline), enforcing optional `cap`.
        pub fn push_line(
            &mut self,
            line: &str,
            cap: Option<memory::Bytes>,
        ) -> Result<(), uncertified::Uncertified> {
            let added = u64::try_from(line.len())
                .unwrap_or(u64::MAX)
                .saturating_add(1);
            let next = self.bytes.get().saturating_add(added);
            if cap.is_some_and(|cap| next > cap.get()) {
                return Err(uncertified::Uncertified::Size);
            }
            let need = line.len().saturating_add(1);
            let start_new = match self.chunks.last() {
                None => true,
                Some(chunk) => !chunk.is_empty() && chunk.len().saturating_add(need) > Lines::CHUNK,
            };
            if start_new {
                // Reserve a full chunk only after the first chunk so small proofs stay small.
                let capacity = match self.chunks.is_empty() {
                    true => need,
                    false => Lines::CHUNK.max(need),
                };
                self.chunks.push(String::with_capacity(capacity));
            }
            if let Some(chunk) = self.chunks.last_mut() {
                chunk.push_str(line);
                chunk.push('\n');
            }
            self.count = self.count.saturating_add(1);
            self.bytes = memory::Bytes::new(next);

            Ok(())
        }

        /// Formats and appends every derivation yielded by `derived`.
        pub fn extend_derived(
            &mut self,
            derived: impl IntoIterator<Item = certificate::Derivation>,
        ) {
            for line in derived {
                self.push(&line);
            }
        }

        /// Appends all chunks from `other` onto the end of `self`.
        pub fn append(&mut self, other: Lines) {
            self.chunks.extend(other.chunks);
            self.count = self.count.saturating_add(other.count);
            self.bytes = memory::Bytes::new(self.bytes.get().saturating_add(other.bytes.get()));
        }

        /// Iterates over every stored line without its trailing newline.
        pub fn iter(&self) -> impl Iterator<Item = &str> {
            self.chunks.iter().flat_map(|chunk| chunk.lines())
        }

        /// Writes all stored chunks verbatim to `out`.
        pub fn write_to(&self, out: &mut impl io::Write) -> io::Result<()> {
            for chunk in &self.chunks {
                out.write_all(chunk.as_bytes())?;
            }

            Ok(())
        }
    }
}

pub mod sizing {
    //! Allocation-free serialized byte-size bounds for proof derivation lines.

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::Signed as _;

    use milp_core::control::memory;

    use crate::certificate;
    use crate::certificate::searching::reason;

    /// Computes exact and lower-bound serialized byte lengths matching [`super::writing::Writing`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Sizing;

    impl Sizing {
        // Fixed bytes of a `lin`/`rnd` derivation line outside its term count, terms, entry count
        // and entries: `P0 L 0` (6), space before term count (1), ` { lin ` (7), ` } -1\n` (6).
        const FIXED: u64 = 20;

        /// Returns a strict lower bound on the serialized bytes of a `lin`/`rnd` line with `terms` terms and `entries` multipliers.
        pub fn minimum(terms: usize, entries: usize) -> memory::Bytes {
            let terms = u64::try_from(terms).unwrap_or(u64::MAX);
            let entries = u64::try_from(entries).unwrap_or(u64::MAX);
            let distinct = entries.saturating_sub(2);
            let rows = entries.saturating_sub(distinct);
            let listed = Sizing::distinct(distinct)
                .saturating_add(distinct.saturating_mul(3))
                .saturating_add(rows.saturating_mul(4));

            memory::Bytes::new(
                Sizing::FIXED
                    .saturating_add(Sizing::unsigned(terms))
                    .saturating_add(terms.saturating_mul(4))
                    .saturating_add(Sizing::unsigned(entries))
                    .saturating_add(listed),
            )
        }

        /// Returns the serialized byte count (including trailing newline) of `derivation`, exact within `u64` and a strict lower bound above.
        pub fn derivation(derivation: &certificate::Derivation) -> memory::Bytes {
            let constraint = derivation.constraint();
            let name = u64::try_from(constraint.name().len()).unwrap_or(u64::MAX);
            let rhs = Sizing::rational(constraint.rhs());
            let terms = match constraint.terms() {
                None => 4,
                Some(terms) => {
                    let count = u64::try_from(terms.len()).unwrap_or(u64::MAX);
                    let body = terms.iter().fold(0_u64, |total, (column, value)| {
                        let column = u64::try_from(*column).unwrap_or(u64::MAX);
                        total
                            .saturating_add(2)
                            .saturating_add(Sizing::unsigned(column))
                            .saturating_add(Sizing::rational(value))
                    });

                    1_u64
                        .saturating_add(Sizing::unsigned(count))
                        .saturating_add(body)
                }
            };

            // `<name> <sense> <rhs><terms> <reason> -1\n`
            memory::Bytes::new(
                name.saturating_add(3)
                    .saturating_add(rhs)
                    .saturating_add(terms)
                    .saturating_add(1)
                    .saturating_add(Sizing::reason(derivation.reason()))
                    .saturating_add(4),
            )
        }

        /// Returns the summed serialized byte count of all derivations in `derived`.
        pub fn derived(derived: &[certificate::Derivation]) -> memory::Bytes {
            memory::Bytes::new(derived.iter().fold(0_u64, |total, line| {
                total.saturating_add(Sizing::derivation(line).get())
            }))
        }

        fn reason(reason: &reason::Reason) -> u64 {
            match reason {
                reason::Reason::Asm => 7,
                reason::Reason::Uns {
                    first: (i1, l1),
                    second: (i2, l2),
                } => 11_u64
                    .saturating_add(Sizing::unsigned(i1.get()))
                    .saturating_add(Sizing::unsigned(l1.get()))
                    .saturating_add(Sizing::unsigned(i2.get()))
                    .saturating_add(Sizing::unsigned(l2.get())),
                reason::Reason::Lin(listed) | reason::Reason::Rnd(listed) => {
                    let count = u64::try_from(listed.len()).unwrap_or(u64::MAX);
                    let body = listed.iter().fold(0_u64, |total, (line, multiplier)| {
                        total
                            .saturating_add(2)
                            .saturating_add(Sizing::unsigned(line.get()))
                            .saturating_add(Sizing::rational(multiplier))
                    });

                    8_u64
                        .saturating_add(Sizing::unsigned(count))
                        .saturating_add(body)
                }
            }
        }

        fn rational(value: &BigRational) -> u64 {
            let numerator = Sizing::integer(value.numer());
            match value.is_integer() {
                true => numerator,
                false => numerator
                    .saturating_add(1)
                    .saturating_add(Sizing::integer(value.denom())),
            }
        }

        fn integer(value: &BigInt) -> u64 {
            let sign = u64::from(value.is_negative());
            let magnitude = value.magnitude();
            let digits = match u64::try_from(magnitude) {
                Ok(small) => Sizing::unsigned(small),
                // log10(2) > 301/1000, so floor((bits - 1) * 301 / 1000) + 1 never exceeds the
                // decimal digit count of a positive integer of `bits` bits.
                Err(_) => magnitude
                    .bits()
                    .saturating_sub(1)
                    .saturating_mul(301)
                    .saturating_div(1_000)
                    .saturating_add(1),
            };

            sign.saturating_add(digits)
        }

        fn unsigned(value: u64) -> u64 {
            u64::from(value.checked_ilog10().map_or(1, |digits| digits + 1))
        }

        // Least sum of decimal digit counts over `left` distinct non-negative integers.
        fn distinct(mut left: u64) -> u64 {
            let mut total = 0_u64;
            let mut digits = 1_u64;
            let mut span = 10_u64;
            while left > 0 {
                let take = left.min(span);
                total = total.saturating_add(take.saturating_mul(digits));
                left = left.saturating_sub(take);
                digits = digits.saturating_add(1);
                span = match digits {
                    2 => 90,
                    _ => span.saturating_mul(10),
                };
            }

            total
        }
    }
}

pub mod uncertified {
    //! Reasons why a run or lexicographic level was left uncertified.

    use std::fmt;

    /// Reason a single-reading proof, search proof, or lexicographic level went uncertified.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Uncertified {
        /// Dual multipliers cited a cut or row not present in the stated problem.
        Cut,
        /// Dual multipliers relied on a tightened column bound with no derived proof line.
        Tightened,
        /// Required column or row bound side was missing from the stated problem.
        Side,
        /// Claim lacked a dual multiplier list.
        Unlisted,
        /// Required engine-held bound could not be mapped.
        Held,
        /// Derived combination fell short of the claimed bound or contradicted a witness.
        Short,
        /// Problem claim is unbounded and not representable in the proof format.
        Unbounded,
        /// Search proof produced no root claim.
        Unclaimed,
        /// Claim was proved before any LP reading could be certified.
        Unreachable,
        /// Supplied primal witness violated a constraint of the stated problem.
        Point,
        /// Underlying I/O or thread execution failed while writing the proof file.
        Written,
        /// Certificate collection was turned off for the run.
        Off,
        /// Lexicographic level was never opened by the run.
        Unread,
        /// Search operated on presolved or reduced column boxes not matching the stated problem.
        Reduced,
        /// Earlier-level hold modified a row beyond its own level row.
        HoldEffect,
        /// Component constraint or derived line could not be relocated into the base problem.
        Component,
        /// Relocated component bounds did not sum or match the whole-level objective.
        Combined,
        /// Earlier level was held with a loosened tolerance across multiple components.
        Loosened,
        /// Problem contained lazy constraint families absent from the static statement.
        Lazy,
        /// Proof exceeded the configured serialized byte cap.
        Size,
    }

    impl Uncertified {
        /// Returns the stable lowercase token emitted in manifests and diagnostics.
        pub fn name(self) -> &'static str {
            match self {
                Uncertified::Cut => "cut",
                Uncertified::Tightened => "tightened",
                Uncertified::Side => "side",
                Uncertified::Unlisted => "unlisted",
                Uncertified::Held => "held",
                Uncertified::Short => "short",
                Uncertified::Unbounded => "unbounded",
                Uncertified::Unclaimed => "unclaimed",
                Uncertified::Unreachable => "unreachable",
                Uncertified::Point => "point",
                Uncertified::Written => "written",
                Uncertified::Off => "off",
                Uncertified::Unread => "unread",
                Uncertified::Reduced => "reduced",
                Uncertified::HoldEffect => "hold-effect",
                Uncertified::Component => "component",
                Uncertified::Combined => "combined",
                Uncertified::Loosened => "loosened",
                Uncertified::Lazy => "lazy",
                Uncertified::Size => "size",
            }
        }
    }

    impl fmt::Display for Uncertified {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(formatter, "{}", self.name())
        }
    }
}
