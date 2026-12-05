//! Cutting-plane separation state, pass outputs (`Separated`, `Source`), and reusable root
//! separator tables (`Separators`).

pub(crate) mod state {
    //! Count separation parts apart from nonzeros, meter reads progressively, and read implied-bound records once at the root, so loop caps and budgets stay exact.

    #[cfg(debug_assertions)]
    use milp_simplex::bound;

    use crate::control::{job, tally, work};
    use crate::cut;
    use crate::cut::settings::implied;
    use crate::lp::structure::implied_bound::{self, probe, rows};
    #[cfg(debug_assertions)]
    use crate::lp::structure::vub;
    use crate::lp::structure::{class, classifier, conflict, excess, inequality};
    use crate::lp::{boxes, formulation, row};
    use crate::model::level;

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Parts {
        pub(crate) sources: u64,
        pub(crate) rebuilt: u64,
        pub(crate) detected: u64,
        pub(crate) cliques: u64,
    }

    impl Parts {
        pub(crate) fn terms(sides: &[inequality::Inequality]) -> u64 {
            sides
                .iter()
                .map(|side| side.terms().count() as u64)
                .fold(0, u64::saturating_add)
        }

        pub(crate) fn cuts(formulation: &formulation::Formulation, level: level::Id) -> u64 {
            formulation
                .active(level)
                .filter(|row| matches!(row.origin(), row::Origin::Cut))
                .map(|row| row.terms().len() as u64)
                .fold(0, u64::saturating_add)
        }

        pub(crate) fn literals(graph: &conflict::ConflictGraph) -> u64 {
            graph
                .literals()
                .map(|literal| graph.cliques(literal).count() as u64)
                .fold(0, u64::saturating_add)
        }

        pub(crate) fn total(&self) -> u64 {
            self.sources
                .saturating_add(self.rebuilt)
                .saturating_add(self.detected)
                .saturating_add(self.cliques)
        }
    }

    pub(crate) struct Progress {
        pace: job::Pace,
        counted: u64,
        separated: u64,
        structured: u64,
    }

    impl Progress {
        pub(crate) fn new(pace: job::Pace, counted: u64) -> Progress {
            Progress {
                pace,
                counted,
                separated: 0,
                structured: 0,
            }
        }

        pub(crate) fn idle() -> Progress {
            Progress::new(job::Pace::idle(), 0)
        }

        pub(crate) fn did(&mut self, separated: u64, structured: u64) -> job::Verdict {
            if !self.pace.active() {
                return job::Verdict::Go;
            }
            let before = self.metered();
            self.separated = self.separated.saturating_add(separated);
            self.structured = self.structured.saturating_add(structured);
            self.pace.meter(
                tally::Tally::separation(self.metered().saturating_sub(before))
                    .add(tally::Tally::apart(tally::Apart::structure(structured))),
            );

            self.pace.did()
        }

        pub(crate) fn step(&mut self, separated: u64) -> job::Verdict {
            if !self.pace.active() {
                return job::Verdict::Go;
            }
            let before = self.metered();
            self.separated = self.separated.saturating_add(separated);

            self.pace.step(
                tally::Tally::separation(self.metered().saturating_sub(before)),
                separated,
            )
        }

        pub(crate) fn stepped(&mut self, separated: u64) {
            self.separated = self.separated.saturating_add(separated);
        }

        pub(crate) fn lend(&mut self) -> (&mut job::Pace, u64) {
            let counted = self.counted.saturating_sub(self.separated);

            (&mut self.pace, counted)
        }

        pub(crate) fn tally(&self) -> tally::Tally {
            tally::Tally::separation(self.metered()).add(tally::Tally::apart(
                tally::Apart::structure(self.structured),
            ))
        }

        fn metered(&self) -> u64 {
            self.separated.saturating_sub(self.counted)
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Records;

    impl Records {
        pub(crate) fn read(
            formulation: &formulation::Formulation,
            boxes: &boxes::Boxes,
            classes: Option<&class::Classes>,
            (settings, lent): (implied::Implied, (&mut job::Pace, u64)),
        ) -> (implied_bound::ImpliedBounds, u64, u64) {
            let problem = formulation.problem();
            let fresh = match classes {
                Some(_) => None,
                None => Some(classifier::Classifier::new(problem, boxes, None).classes()),
            };
            let classified = fresh.as_ref().map_or(0, class::Classes::read);
            let Some(classes) = classes.or(fresh.as_ref()) else {
                return (implied_bound::ImpliedBounds::default(), 0, 0);
            };
            let pairs = usize::try_from(settings.pairs.get()).unwrap_or(usize::MAX);
            let implied_bound::Extracted {
                records,
                tightenings,
                tally,
            } = rows::Rows::new(problem, boxes, pairs).run(classes);
            let (records, tightenings, tally, stepped) = match settings.probe {
                implied::Probe::Off => (records, tightenings, tally, 0),
                implied::Probe::On => {
                    let columns = (problem.columns().len() as u64)
                        .saturating_add(u64::from(settings.offset.get()));
                    let effort = implied_bound::Effort::new(
                        u64::from(settings.effort.get()).saturating_mul(columns),
                        settings.band,
                        settings
                            .hard
                            .map(|hard| work::Units::new(u64::from(hard.get()))),
                    );
                    let implied_bound::Extracted {
                        records: found,
                        tightenings: fixed,
                        tally: probed,
                    } = probe::Probe::new(
                        problem,
                        boxes,
                        effort,
                        u64::from(settings.per_probe.get()),
                    )
                    .run(classes, lent.0, lent.1);
                    (
                        records.into_iter().chain(found).collect(),
                        tightenings.into_iter().chain(fixed).collect(),
                        tally.add(probed),
                        probed.read(),
                    )
                }
            };
            let bounds = implied_bound::ImpliedBounds::new(records, tightenings, tally);
            tracing::debug!(
                family = cut::Family::Implied.name(),
                records = bounds.len(),
                tightenings = bounds.tightenings().len(),
                rows = tally.rows(),
                probes = tally.probes(),
                probed = tally.probed(),
                rounded = tally.rounded(),
                dropped = tally.dropped(),
                read = tally.read(),
                "structure"
            );

            (bounds, tally.read().saturating_add(classified), stepped)
        }

        #[cfg(debug_assertions)]
        pub(crate) fn check(
            vubs: &vub::Vubs,
            bounds: &implied_bound::ImpliedBounds,
            classes: &class::Classes,
            boxes: &boxes::Boxes,
        ) {
            use crate::lp::literal;
            use crate::lp::structure::variable_bound;

            for bound in classes.bounds() {
                let x = bound.x();
                let stated = bound.width() == variable_bound::Width::Narrow
                    && vubs
                        .of(x)
                        .is_some_and(|vub| vub.binary() == bound.y() && vub.factor() == bound.u());
                let open = boxes
                    .column(x)
                    .is_some_and(|range| range.lower() == 0 && range.upper() > 0);
                if !stated || !open || implied_bound::ImpliedBound::binary(boxes, x) {
                    continue;
                }
                debug_assert!(
                    bounds.of(x, bound::Side::Upper).iter().any(|record| {
                        record.literal().column() == bound.y()
                            && record.literal().polarity() == literal::Polarity::Negative
                            && record.bound().numerator() == 0
                    }),
                    "the variable upper bound on {x:?} has its record"
                );
            }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Structure {
        classes: class::Classes,
        forms: Vec<excess::Form>,
        read: u64,
    }

    impl Structure {
        pub(crate) fn new(
            classes: class::Classes,
            forms: Vec<excess::Form>,
            formed: u64,
        ) -> Structure {
            Structure {
                read: classes.read().saturating_add(formed),
                classes,
                forms,
            }
        }

        pub(crate) fn read(&self) -> u64 {
            self.read
        }

        pub(crate) fn into_parts(self) -> (class::Classes, Vec<excess::Form>) {
            (self.classes, self.forms)
        }
    }
}

#[cfg(debug_assertions)]
use std::collections::BTreeMap;

#[cfg(debug_assertions)]
use milp_simplex::bound;

use crate::control::{self, job, tally, work};
use crate::cut;
use crate::cut::settings::implied as implied_settings;
use crate::cut::{
    base, cglp, clique, context, exact, families, flow, gomory, implied, knapsack, mir, scheduler,
    strong_cg, unimodular, zerohalf,
};
#[cfg(debug_assertions)]
use crate::lp::row;
use crate::lp::structure::{classifier, conflict, excess, inequality, slots, vub};
use crate::lp::{self, boxes, formulation, vertex};
use crate::model::level;
#[cfg(debug_assertions)]
use crate::model::row as core_row;

/// Cuts produced by one separator pass alongside deterministic reading and work counts.
///
/// Tracks cuts in derivation order, the nonzeros read, where they were read ([`Source`]),
/// non-nonzero work counted apart ([`tally::Apart`]), and simplex engine work charged through the
/// node LP.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Separated {
    cuts: Vec<cut::Cut>,
    touched: u64,
    apart: tally::Apart,
    source: Source,
    charged: work::Units,
    slot: Option<scheduler::Slot>,
}

impl Separated {
    /// Constructs a row-based pass result with `cuts` and `touched` nonzeros read.
    pub fn new(cuts: Vec<cut::Cut>, touched: u64) -> Separated {
        Separated {
            cuts,
            touched,
            apart: tally::Apart::default(),
            source: Source::Rows,
            charged: work::Units::new(0),
            slot: None,
        }
    }

    /// Constructs a row-based pass result with additional non-nonzero work tracked in `apart`.
    pub fn apart(cuts: Vec<cut::Cut>, touched: u64, apart: tally::Apart) -> Separated {
        Separated {
            cuts,
            touched,
            apart,
            source: Source::Rows,
            charged: work::Units::new(0),
            slot: None,
        }
    }

    /// Constructs a tableau-based pass result with engine work `charged` through the node LP.
    pub fn charging(cuts: Vec<cut::Cut>, touched: u64, charged: work::Units) -> Separated {
        Separated {
            cuts,
            touched,
            apart: tally::Apart::default(),
            source: Source::Tableau,
            charged,
            slot: None,
        }
    }

    pub(crate) fn with_slot(mut self, slot: scheduler::Slot) -> Separated {
        self.slot = Some(slot);
        self
    }

    pub(crate) fn slot(&self) -> Option<scheduler::Slot> {
        self.slot
    }

    /// Returns the number of nonzeros read during the pass.
    pub fn touched(&self) -> u64 {
        self.touched
    }

    /// Returns work walked or built apart from the nonzero count.
    pub fn counted_apart(&self) -> tally::Apart {
        self.apart
    }

    /// Returns whether this pass read from prepared rows or the simplex tableau.
    pub fn source(&self) -> Source {
        self.source
    }

    /// Returns engine work already charged through the node LP during this pass.
    pub fn charged(&self) -> work::Units {
        self.charged
    }

    /// Returns the derived cuts in derivation order.
    pub(crate) fn cuts(&self) -> &[cut::Cut] {
        &self.cuts
    }

    /// Consumes the result and returns the derived cuts in derivation order.
    pub fn into_cuts(self) -> Vec<cut::Cut> {
        self.cuts
    }
}

/// Input source a separator read its nonzeros from.
///
/// Only [`Source::Rows`] counts toward the root loop's reading cap when the tableau family stands
/// apart, keeping standard-family loop length invariant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Source {
    /// Prepared problem rows and structural tables read once at the level's root.
    Rows,
    /// The simplex engine's optimal tableau basis inverse.
    Tableau,
}

/// Prepared separation bases, structural slots, and initial level boxes retained for node rounds.
#[derive(Clone, Debug)]
pub struct Separators {
    boxes: boxes::Boxes,
    separation: Separation,
}

impl Separators {
    /// Records problem rows loaded into the LP engine since the root loop began, mapping each to
    /// its active engine row identifier in the stored boxes.
    pub fn loaded(self, loaded: &[(crate::model::row::Id, milp_simplex::row::Id)]) -> Separators {
        Separators {
            boxes: self.boxes.loaded(loaded),
            separation: self.separation,
        }
    }

    /// Returns the level-entry boxes that every node's boxes narrow.
    pub fn boxes(&self) -> &boxes::Boxes {
        &self.boxes
    }

    pub(crate) fn new(boxes: boxes::Boxes, separation: Separation) -> Separators {
        Separators { boxes, separation }
    }

    pub(crate) fn separation(&self) -> &Separation {
        &self.separation
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Violation {
    Impossible,
    Possible,
}

/// Whether a separation pass executed the once-per-round CGLP pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CglpOutcome {
    Pending,
    Ran,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CglpGate {
    Off,
    Once,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum GomoryIsolation {
    #[default]
    Apart,
    Charged,
}

pub(crate) struct Run<'a> {
    pub(crate) families: families::Families,
    pub(crate) settings: gomory::settings::Settings,
    pub(crate) boxes: &'a boxes::Boxes,
    pub(crate) tableau: &'a boxes::Boxes,
    pub(crate) point: &'a vertex::Vertex,
    pub(crate) from: cut::Family,
    pub(crate) grain: work::Grain,
    pub(crate) job: Option<&'a job::Job>,
    pub(crate) at: control::Point,
    pub(crate) weights: work::Weights,
    pub(crate) cglp: CglpGate,
    pub(crate) allocation: scheduler::RoundAllocation,
    pub(crate) gomory_isolation: GomoryIsolation,
    pub(crate) cglp_allowance: work::Units,
}

#[derive(Clone, Debug)]
pub(crate) struct Separation {
    ceilings: Vec<exact::Derivation>,
    bases: Vec<exact::Derivation>,
    flows: FlowBases,
    zerohalf: Vec<exact::Derivation>,
    slots: slots::Slots,
    boxes: boxes::Boxes,
    implied: implied_settings::Implied,
    halves: Violation,
    touched: u64,
    parts: state::Parts,
}

impl Separation {
    pub(crate) fn new(
        formulation: &formulation::Formulation,
        level: level::Id,
        boxes: &boxes::Boxes,
        source: &impl base::BaseSource,
        (context, progress): (context::Context, &mut state::Progress),
    ) -> Option<Separation> {
        let structure = match source.reading() {
            base::Reading::Classes => {
                let classes =
                    classifier::Classifier::new(formulation.problem(), boxes, None).classes();
                let (forms, read) = excess::Excess::new(formulation.problem(), boxes).forms();
                Some(state::Structure::new(classes, forms, read))
            }
            base::Reading::Own => None,
        };

        Separation::of(
            formulation,
            level,
            boxes,
            source,
            structure,
            (context, progress),
        )
    }

    pub(crate) fn of(
        formulation: &formulation::Formulation,
        level: level::Id,
        boxes: &boxes::Boxes,
        source: &impl base::BaseSource,
        structure: Option<state::Structure>,
        (context, progress): (context::Context, &mut state::Progress),
    ) -> Option<Separation> {
        #[cfg(debug_assertions)]
        let rows: BTreeMap<core_row::Id, &row::Row> = formulation
            .rows()
            .iter()
            .filter_map(|row| match row.origin() {
                row::Origin::Problem(id) => Some((id, row)),
                row::Origin::Cut => None,
            })
            .collect();
        let read = |purpose: base::BasePurpose, slots: &slots::Slots| {
            let mut recipes: Vec<base::BaseRecipe> = Vec::new();
            let mut meter = work::Meter::default();
            source.bases(
                purpose,
                formulation.problem(),
                slots,
                boxes,
                &mut recipes,
                &mut meter,
            );
            let rebuilt: Vec<exact::Derivation> = recipes
                .iter()
                .filter_map(|recipe| {
                    exact::Derivation::of_recipe(recipe, formulation.problem(), boxes)
                })
                .collect();
            #[cfg(debug_assertions)]
            for recipe in &recipes {
                let engine = recipe
                    .combination()
                    .iter()
                    .all(|(row, _)| rows.contains_key(row));
                if engine && recipe.substitutions().is_empty() && !recipe.negate() {
                    debug_assert_eq!(
                        Separation::of_rows(recipe, &rows, boxes),
                        exact::Derivation::of_recipe(recipe, formulation.problem(), boxes),
                        "a {purpose:?} base rebuilds from the problem's rows as from the node LP's"
                    );
                }
            }
            let terms = rebuilt
                .iter()
                .map(|derivation| derivation.len() as u64)
                .fold(0, u64::saturating_add);
            (rebuilt, meter.tally().separated(), terms)
        };
        let sides = |derivations: &[exact::Derivation]| -> Vec<inequality::Inequality> {
            derivations
                .iter()
                .filter_map(|derivation| {
                    inequality::Inequality::new(derivation.terms(), derivation.upper())
                })
                .collect()
        };

        let (classes, forms, prepared) = match structure {
            Some(structure) => {
                let read = structure.read();
                let (classes, forms) = structure.into_parts();
                (Some(classes), Some(forms), read)
            }
            None => (None, None, 0),
        };
        if progress.did(prepared, 0) != job::Verdict::Go {
            return None;
        }
        let (implications, implied_read, implied_stepped) =
            match context.families().runs(cut::Family::Implied) {
                true => {
                    let (bounds, read, stepped) = state::Records::read(
                        formulation,
                        boxes,
                        classes.as_ref(),
                        (context.settings().implied, progress.lend()),
                    );
                    progress.stepped(stepped);
                    (Some(bounds), read, stepped)
                }
                false => (None, 0, 0),
            };
        if progress.did(implied_read.saturating_sub(implied_stepped), 0) != job::Verdict::Go {
            return None;
        }
        let (vub_rows, vub_read, vub_rebuilt) = read(
            base::BasePurpose::VubOrder,
            &slots::Slots::new(None, None, classes.clone(), None, None),
        );
        if progress.did(0, vub_read.saturating_add(vub_rebuilt)) != job::Verdict::Go {
            return None;
        }
        let vub_sides = sides(&vub_rows);
        let vubs = vub::Detection::new(formulation, level, boxes).run(&vub_sides);
        let vub_detected =
            state::Parts::terms(&vub_sides).saturating_add(state::Parts::cuts(formulation, level));
        if progress.did(0, vub_detected) != job::Verdict::Go {
            return None;
        }
        #[cfg(debug_assertions)]
        if let (Some(bounds), Some(read)) = (implications.as_ref(), classes.as_ref()) {
            state::Records::check(&vubs, bounds, read, boxes);
        }
        let bounded = slots::Slots::new(Some(vubs.clone()), None, classes, forms, None);
        let (ceilings, reading, ceiling_rebuilt) = read(base::BasePurpose::Ceiling, &bounded);
        if progress.did(reading, ceiling_rebuilt) != job::Verdict::Go {
            return None;
        }
        let reading = reading.saturating_add(prepared);
        let (bases, aggregation_read, aggregation_rebuilt) =
            read(base::BasePurpose::Aggregation, &bounded);
        if progress.did(0, aggregation_read.saturating_add(aggregation_rebuilt)) != job::Verdict::Go
        {
            return None;
        }
        let (flows, flow_read, flow_rebuilt) = match context.families().runs(cut::Family::Flow) {
            true if source.reading() == base::Reading::Classes => {
                let indices = match vubs.is_empty() {
                    true => Vec::new(),
                    false => bases
                        .iter()
                        .enumerate()
                        .filter(|(_, base)| {
                            base.len() <= flow::Flow::MAX_BASE_LEN
                                && base.terms().any(|(id, _)| vubs.of(id).is_some())
                        })
                        .map(|(index, _)| index)
                        .collect(),
                };
                (FlowBases::Indexed(indices), 0, 0)
            }
            true => {
                let (owned, read_count, rebuilt_count) = read(base::BasePurpose::Flow, &bounded);
                (FlowBases::Owned(owned), read_count, rebuilt_count)
            }
            false => (FlowBases::Indexed(Vec::new()), 0, 0),
        };
        if progress.did(0, flow_read.saturating_add(flow_rebuilt)) != job::Verdict::Go {
            return None;
        }
        let (zerohalf, zerohalf_read, zerohalf_rebuilt) =
            read(base::BasePurpose::ZeroHalf, &bounded);
        if progress.did(0, zerohalf_read.saturating_add(zerohalf_rebuilt)) != job::Verdict::Go {
            return None;
        }
        let (conflict_rows, conflict_read, conflict_rebuilt) =
            read(base::BasePurpose::ConflictRows, &bounded);
        if progress.did(0, conflict_read.saturating_add(conflict_rebuilt)) != job::Verdict::Go {
            return None;
        }
        let mut nonzeros = 0_u64;
        for row in formulation.active(level) {
            let terms = row.terms().len() as u64;
            nonzeros = nonzeros.saturating_add(terms);
            if progress.step(terms.saturating_mul(3)) != job::Verdict::Go {
                return None;
            }
        }
        if progress.did(0, 0) != job::Verdict::Go {
            return None;
        }
        let (halves, compared) =
            unimodular::Unimodular::new(formulation.map()).violation(&zerohalf, progress)?;
        if progress.did(0, 0) != job::Verdict::Go {
            return None;
        }
        let conflict_sides = sides(&conflict_rows);
        let graph = conflict::Detection::new(boxes).run(&conflict_sides);
        let conflict_detected = state::Parts::terms(&conflict_sides);
        let cliques = state::Parts::literals(&graph);
        if progress.did(0, conflict_detected.saturating_add(cliques)) != job::Verdict::Go {
            return None;
        }
        let parts = state::Parts {
            sources: [
                vub_read,
                aggregation_read,
                flow_read,
                zerohalf_read,
                conflict_read,
            ]
            .into_iter()
            .fold(0, u64::saturating_add),
            rebuilt: [
                vub_rebuilt,
                ceiling_rebuilt,
                aggregation_rebuilt,
                flow_rebuilt,
                zerohalf_rebuilt,
                conflict_rebuilt,
            ]
            .into_iter()
            .fold(0, u64::saturating_add),
            detected: vub_detected.saturating_add(conflict_detected),
            cliques,
        };
        tracing::debug!(
            target: "structure",
            sources = parts.sources,
            rebuilt = parts.rebuilt,
            detected = parts.detected,
            cliques = parts.cliques,
            "parts"
        );
        let slots = slots::Slots::new(Some(vubs), Some(graph), None, None, implications);

        let separation = Separation {
            ceilings,
            bases,
            flows,
            zerohalf,
            slots,
            boxes: boxes.clone(),
            implied: context.settings().implied,
            halves,
            touched: reading
                .saturating_add(nonzeros.saturating_mul(3))
                .saturating_add(compared)
                .saturating_add(implied_read),
            parts,
        };
        #[cfg(feature = "testing")]
        separation.keep(formulation, &conflict_rows);
        Some(separation)
    }

    pub(crate) fn touched(&self) -> u64 {
        self.touched
    }

    pub(crate) fn parts(&self) -> state::Parts {
        self.parts
    }

    pub(crate) fn tightenings(&self) -> &[crate::lp::change::Change] {
        self.slots.implications().map_or(
            &[],
            crate::lp::structure::implied_bound::ImpliedBounds::tightenings,
        )
    }

    #[cfg(test)]
    pub(crate) fn run(
        &self,
        run: Run<'_>,
        lp: &mut lp::NodeLp,
        pass: &mut Option<gomory::pass::Pass>,
    ) -> (Vec<Separated>, Option<cut::Family>) {
        let (found, after, _) = self.run_tracked(run, lp, pass);
        (found, after)
    }

    pub(crate) fn run_tracked(
        &self,
        run: Run<'_>,
        lp: &mut lp::NodeLp,
        pass: &mut Option<gomory::pass::Pass>,
    ) -> (Vec<Separated>, Option<cut::Family>, CglpOutcome) {
        let mut pace = job::Pace::new(run.job, run.at, run.grain);
        let grain = run.grain.units();
        let no_vubs = vub::Vubs::default();
        let no_conflict = conflict::ConflictGraph::default();
        let vubs = self.slots.vubs().unwrap_or(&no_vubs);
        let conflict = self.slots.conflict().unwrap_or(&no_conflict);
        let mut found: Vec<Separated> = Vec::new();
        let mut touched: u64 = 0;
        let mut cglp_outcome = CglpOutcome::Pending;

        for family in cut::Family::ALL
            .into_iter()
            .skip_while(|family| *family < run.from)
            .filter(|family| cut::Family::STANDARD.contains(family) || run.families.runs(*family))
        {
            if !run.families.runs(family) || self.violation(family) == Violation::Impossible {
                continue;
            }
            let slot = scheduler::Slot::from_family(family);
            let remaining_ticks = run
                .allocation
                .round_budget()
                .less(run.weights.separation(touched))
                .get();
            let is_apart_gomory =
                family == cut::Family::Gomory && run.gomory_isolation == GomoryIsolation::Apart;
            let budget_ticks = if is_apart_gomory {
                run.grain.units().get()
            } else {
                run.allocation
                    .family_budget(slot)
                    .get()
                    .min(remaining_ticks)
            };
            if budget_ticks == 0 && !is_apart_gomory {
                continue;
            }
            if !found.is_empty() && run.weights.separation(touched) >= grain {
                return (found, Some(family), cglp_outcome);
            }
            let entry_budget = scheduler::RoundAllocation::ticks_to_entries(
                work::Units::new(budget_ticks),
                run.weights,
            );
            let map = lp.formulation().map();
            let mut cglp_extra: Option<Separated> = None;
            let separated = match family {
                cut::Family::Knapsack => knapsack::Cover::new(map, run.boxes, run.point)
                    .separate_budgeted(&self.ceilings, entry_budget)
                    .with_slot(slot),
                cut::Family::Mir => {
                    let mode = match !run.families.runs(cut::Family::StrongCg) {
                        true => mir::SelectiveStrongCg::On,
                        false => mir::SelectiveStrongCg::Off,
                    };
                    mir::Cmir::new(map, run.boxes, vubs, run.point)
                        .separate_budgeted(&self.bases, mode, entry_budget)
                        .with_slot(slot)
                }
                cut::Family::Clique => {
                    let walk_budget = entry_budget.saturating_mul(8);
                    clique::Clique::new(map, run.boxes, conflict, run.point)
                        .separate_budgeted(&mut pace, walk_budget)
                        .with_slot(slot)
                }
                cut::Family::ZeroHalf => zerohalf::ZeroHalf::new(map, run.boxes, run.point)
                    .separate_budgeted(&self.zerohalf, &mut pace, entry_budget)
                    .with_slot(slot),
                cut::Family::Flow => {
                    let separator = flow::Flow::new(map, run.boxes, vubs, run.point);
                    match &self.flows {
                        FlowBases::Indexed(indices) => {
                            separator.separate_indexed_budgeted(&self.bases, indices, entry_budget)
                        }
                        FlowBases::Owned(owned) => separator.separate_budgeted(owned, entry_budget),
                    }
                    .with_slot(slot)
                }
                cut::Family::StrongCg => strong_cg::StrongCg::new(map, run.boxes, vubs, run.point)
                    .separate_budgeted(&self.bases, entry_budget)
                    .with_slot(slot),
                cut::Family::Implied => match self.slots.implications() {
                    Some(bounds) => implied::Implied::new(
                        map,
                        (&self.boxes, run.boxes),
                        bounds,
                        run.point,
                        self.implied,
                    )
                    .separate_budgeted(entry_budget),
                    None => Separated::new(Vec::new(), 0),
                }
                .with_slot(slot),
                cut::Family::Gomory => {
                    let grain_room = grain.less(run.weights.separation(touched));
                    let room = match run.gomory_isolation {
                        GomoryIsolation::Apart => grain_room,
                        GomoryIsolation::Charged => grain_room.min(work::Units::new(budget_ticks)),
                    };
                    match gomory::Gomory::new(run.tableau, run.point, run.settings, run.weights)
                        .step(lp, pass, room)
                    {
                        gomory::Stepped::Done(separated) => {
                            if run.cglp == CglpGate::Once {
                                let cglp_budget = match run.gomory_isolation {
                                    GomoryIsolation::Apart => run.cglp_allowance.get(),
                                    GomoryIsolation::Charged => {
                                        let used_now = run
                                            .weights
                                            .separation(touched.saturating_add(separated.touched()))
                                            .add(separated.charged())
                                            .get();
                                        let cglp_remaining = run
                                            .allocation
                                            .round_budget()
                                            .get()
                                            .saturating_sub(used_now);
                                        run.allocation
                                            .family_budget(scheduler::Slot::Cglp)
                                            .get()
                                            .min(cglp_remaining)
                                    }
                                };
                                if cglp_budget > 0 {
                                    let cglp_out =
                                        cglp::Cglp::new(run.tableau, run.point, run.weights)
                                            .separate_budgeted(lp, separated.cuts(), cglp_budget)
                                            .with_slot(scheduler::Slot::Cglp);
                                    cglp_extra = Some(cglp_out);
                                    cglp_outcome = CglpOutcome::Ran;
                                }
                            }
                            separated.with_slot(slot)
                        }
                        gomory::Stepped::Going(separated) => {
                            found.push(separated.with_slot(slot));
                            return (found, Some(family), cglp_outcome);
                        }
                    }
                }
            };
            touched = touched.saturating_add(separated.touched());
            found.push(separated);
            if let Some(cglp_out) = cglp_extra {
                touched = touched.saturating_add(cglp_out.touched());
                found.push(cglp_out);
            }
            if pace.did() != job::Verdict::Go {
                return (found, Some(family), cglp_outcome);
            }
        }

        (found, None, cglp_outcome)
    }

    #[cfg(feature = "testing")]
    fn keep(&self, formulation: &formulation::Formulation, conflict_rows: &[exact::Derivation]) {
        use crate::cut::record;

        if !record::Bases::recording() {
            return;
        }
        let line = |derivation: &exact::Derivation| {
            let terms: Vec<String> = derivation
                .terms()
                .map(|(id, value)| format!("{}:{value}", id.slot()))
                .collect();
            format!("{} <= {}", terms.join(" "), derivation.upper())
        };
        for ceiling in &self.ceilings {
            record::Bases::keep("ceiling", line(ceiling));
        }
        for base in &self.bases {
            record::Bases::keep("aggregation", line(base));
        }
        match &self.flows {
            FlowBases::Indexed(indices) => {
                for &idx in indices {
                    if let Some(base) = self.bases.get(idx) {
                        record::Bases::keep("flow", line(base));
                    }
                }
            }
            FlowBases::Owned(owned) => {
                for base in owned {
                    record::Bases::keep("flow", line(base));
                }
            }
        }
        for base in &self.zerohalf {
            record::Bases::keep("zerohalf", line(base));
        }
        for row in conflict_rows {
            record::Bases::keep("conflict rows", line(row));
        }
        if let Some(conflict) = self.slots.conflict() {
            for literal in conflict.literals() {
                for clique in conflict.cliques(literal) {
                    record::Bases::keep("conflict cliques", format!("{literal:?} in {clique:?}"));
                }
            }
        }
        if let Some(vubs) = self.slots.vubs() {
            for row in formulation.rows() {
                for (id, _) in row.terms() {
                    if let Some(vub) = vubs.of(*id) {
                        record::Bases::keep(
                            "vubs",
                            format!("{}: {} x {}", id.slot(), vub.binary().slot(), vub.factor()),
                        );
                    }
                }
            }
        }
    }

    #[cfg(debug_assertions)]
    fn of_rows(
        recipe: &base::BaseRecipe,
        rows: &BTreeMap<core_row::Id, &row::Row>,
        boxes: &boxes::Boxes,
    ) -> Option<exact::Derivation> {
        recipe.combination().iter().try_fold(
            exact::Derivation::new([], 0)?,
            |sum, (id, multiplier)| {
                let side = match multiplier.signum() {
                    1 => bound::Side::Upper,
                    -1 => bound::Side::Lower,
                    _ => return None,
                };
                let row = rows.get(id)?;
                let base = exact::Derivation::of_row(row, side, boxes.row_sides(row.id())?)?;
                sum.plus(&base, i128::from(*multiplier).checked_abs()?)
            },
        )
    }

    fn violation(&self, family: cut::Family) -> Violation {
        match family {
            cut::Family::ZeroHalf => self.halves,
            cut::Family::Flow => match self.flows.is_empty() {
                true => Violation::Impossible,
                false => Violation::Possible,
            },
            cut::Family::Knapsack
            | cut::Family::Mir
            | cut::Family::Clique
            | cut::Family::StrongCg
            | cut::Family::Gomory
            | cut::Family::Implied => Violation::Possible,
        }
    }
}

#[derive(Clone, Debug)]
enum FlowBases {
    Indexed(Vec<usize>),
    Owned(Vec<exact::Derivation>),
}

impl FlowBases {
    fn is_empty(&self) -> bool {
        match self {
            FlowBases::Indexed(indices) => indices.is_empty(),
            FlowBases::Owned(owned) => owned.is_empty(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_simplex::{bound, row};

    use crate::control::{self, work};
    use crate::cut;
    use crate::cut::base;
    use crate::cut::fixture;
    use crate::cut::{context, exact, families, gomory, separation};
    use crate::lp::structure::{classifier, inequality, variable_bound};
    use crate::lp::vertex;
    use crate::model::row as core_row;
    use crate::model::{column, level};
    use crate::testing::rng;

    const PURPOSES: [base::BasePurpose; 6] = [
        base::BasePurpose::Ceiling,
        base::BasePurpose::Aggregation,
        base::BasePurpose::Flow,
        base::BasePurpose::ZeroHalf,
        base::BasePurpose::ConflictRows,
        base::BasePurpose::VubOrder,
    ];

    // Two or three integer columns and one or two continuous ones in [0, 1], with rows drawn around
    // a point of halves: dense rows of every range, two-term bounds x − c·y ≤ r over any pair, and
    // rows of even coefficients over an odd right side.
    fn program(rng: &mut rng::Rng) -> fixture::Mixed {
        let mut columns: Vec<(i64, i64, column::Integrality)> = (0..rng.range(2, 3))
            .map(|_| {
                let (lower, upper) = *[(0, 1), (0, 2), (-1, 1)]
                    .get(rng.range(0, 2) as usize)
                    .unwrap();
                (lower, upper, column::Integrality::Integer)
            })
            .collect();
        columns.extend((0..rng.range(1, 2)).map(|_| (0, 1, column::Integrality::Continuous)));
        let count = columns.len();
        let doubled: Vec<i64> = columns
            .iter()
            .map(|(lower, upper, integrality)| match integrality {
                column::Integrality::Integer => {
                    2 * (lower + rng.range(0, (upper - lower) as u64) as i64)
                }
                column::Integrality::Continuous => rng.range(0, 2) as i64,
            })
            .collect();

        let mut rows = Vec::new();
        for _ in 0..rng.range(2, 5) {
            let mut terms = vec![0_i64; count];
            let range = match rng.range(0, 2) {
                0 => {
                    for value in &mut terms {
                        *value = rng.range(0, 6) as i64 - 3;
                    }
                    let twice: i64 = terms.iter().zip(&doubled).map(|(a, x)| a * x).sum();
                    let (floor, ceiling) = (twice.div_euclid(2), (twice + 1).div_euclid(2));
                    let slack = rng.range(0, 1) as i64;
                    match rng.range(0, 3) {
                        0 => row::Range::AtMost(ceiling + slack),
                        1 => row::Range::AtLeast(floor - slack),
                        2 if twice % 2 == 0 => row::Range::Equal(twice / 2),
                        _ => row::Range::between(floor - slack, ceiling + slack)
                            .unwrap_or(row::Range::Equal(floor)),
                    }
                }
                1 => {
                    let x = rng.range(0, count as u64 - 1) as usize;
                    let y = rng.range(0, count as u64 - 1) as usize;
                    if x == y {
                        continue;
                    }
                    *terms.get_mut(x).unwrap() =
                        *[1, 1, 1, 2].get(rng.range(0, 3) as usize).unwrap();
                    *terms.get_mut(y).unwrap() = -(rng.range(1, 3) as i64);
                    row::Range::AtMost(*[0, 0, 0, 1].get(rng.range(0, 3) as usize).unwrap())
                }
                _ => {
                    for value in &mut terms {
                        *value = 2 * (rng.range(0, 2) as i64 - 1);
                    }
                    row::Range::AtMost(2 * rng.range(0, 1) as i64 + 1 - 2 * rng.range(0, 1) as i64)
                }
            };
            if terms.iter().any(|value| *value != 0)
                && fixture::Mixed::new(columns.clone(), Vec::new()).reaches(&terms, range)
            {
                rows.push((terms, range));
            }
        }

        fixture::Mixed::new(columns, rows)
    }

    // One to three of the rows times any multiplier, zero included, any bounds added under any
    // multiplier, and the whole negated or not.
    fn recipe(rng: &mut rng::Rng, mixed: &fixture::Mixed) -> base::BaseRecipe {
        let rows = mixed.rows().len() as u64;
        let combination = (0..rng.range(1, 3))
            .map(|_| {
                let multiplier = match rng.range(0, 9) {
                    0 => 0,
                    draw => *[-3, -2, -1, -1, 1, 1, 1, 2, 3]
                        .get(draw as usize - 1)
                        .unwrap(),
                };
                (core_row::Id::new(rng.range(0, rows - 1) as u32), multiplier)
            })
            .collect();
        let substitutions = (0..rng.range(0, 2))
            .map(|_| {
                let side = *[bound::Side::Lower, bound::Side::Upper]
                    .get(rng.range(0, 1) as usize)
                    .unwrap();
                let multiplier = rng.range(0, 3) as i64 - 1;
                let column = column::Id::new(rng.range(0, mixed.columns().len() as u64 - 1) as u32);
                base::Substitution::new(column, side, multiplier)
            })
            .collect();

        base::BaseRecipe::new(combination, substitutions, rng.range(0, 1) == 1)
    }

    // Whatever a source proposes, every base the cut layer rebuilds and every cut each family
    // derives from it holds at every point of the program, and every variable upper bound is
    // over an integer column in [0, 1].
    #[test]
    fn every_cut_from_any_proposal_holds_at_every_point() {
        let (mut checked, mut cuts, mut feasible) = (0_usize, 0_usize, 0_usize);
        for seed in 0..4000 {
            let mut rng = rng::Rng::new(seed, 0xC0DE);
            let mixed = program(&mut rng);
            if mixed.rows().is_empty() {
                continue;
            }
            let proposed = fixture::Proposed::new(
                PURPOSES
                    .into_iter()
                    .map(|purpose| {
                        let recipes = (0..rng.range(1, 4))
                            .map(|_| recipe(&mut rng, &mixed))
                            .collect();
                        (purpose, recipes)
                    })
                    .collect::<BTreeMap<_, _>>(),
            );
            let point = vertex::Vertex::new(
                mixed
                    .columns()
                    .iter()
                    .map(|(lower, upper, _)| match rng.range(0, 2) {
                        0 => *lower as f64 + (upper - lower) as f64 * rng.range(0, 4) as f64 / 4.0,
                        _ => rng.uniform(*lower as f64, *upper as f64),
                    })
                    .collect(),
            );
            let enumeration = fixture::Enumeration::new(&mixed);
            feasible += usize::from(enumeration.feasible());

            let lp = mixed.lp();
            let boxes = fixture::Mixed::boxes(&lp);
            for recipe in proposed.all() {
                if let Some(base) =
                    exact::Derivation::of_recipe(recipe, lp.formulation().problem(), &boxes)
                {
                    checked += 1;
                    if let Err(fault) = enumeration.derivation(&base) {
                        panic!("seed {seed}: {recipe:?} rebuilds as {fault} in {mixed:?}");
                    }
                }
            }
            let separation = separation::Separation::new(
                lp.formulation(),
                level::Id::new(0),
                &boxes,
                &proposed,
                (
                    context::Context::running(
                        families::Families::of(families::Mode::On),
                        crate::cut::settings::Settings::default(),
                    ),
                    &mut separation::state::Progress::idle(),
                ),
            )
            .expect("an idle progress never stops");
            if let Some(vubs) = separation.slots.vubs() {
                for slot in 0..mixed.columns().len() {
                    let column = lp
                        .formulation()
                        .column(column::Id::new(slot as u32))
                        .unwrap();
                    if let Some(vub) = vubs.of(column) {
                        let (lower, upper, integrality) =
                            *mixed.columns().get(vub.binary().slot()).unwrap();
                        assert_eq!(
                            (lower, upper, integrality),
                            (0, 1, column::Integrality::Integer),
                            "seed {seed}: {vub:?} in {mixed:?}"
                        );
                    }
                }
            }
            for cut in proposed.cuts_with(
                &mixed,
                &point,
                families::Families::of(families::Mode::On).with(cut::Family::Flow),
            ) {
                cuts += 1;
                if let Err(fault) = enumeration.cut(&cut) {
                    panic!("seed {seed}: {fault} in {mixed:?} from {proposed:?}");
                }
            }
        }

        assert!(
            checked > 8000 && cuts > 300 && feasible > 2500,
            "{checked} {cuts} {feasible}"
        );
    }

    // Every cut each family derives at the point from the bases the classes propose holds at every
    // point of the program; and every variable upper bound the separation found is a narrow
    // two-column side the classifier read.
    #[test]
    fn every_cut_from_the_classes_holds_at_every_point() {
        let (mut cuts, mut bounds) = (0_usize, 0_usize);
        for seed in 0..1500 {
            let mut rng = rng::Rng::new(seed, 0xC1A5);
            let mixed = program(&mut rng);
            if mixed.rows().is_empty() {
                continue;
            }
            let point = vertex::Vertex::new(
                mixed
                    .columns()
                    .iter()
                    .map(|(lower, upper, _)| rng.uniform(*lower as f64, *upper as f64))
                    .collect(),
            );
            let enumeration = fixture::Enumeration::new(&mixed);
            let source = base::ClassBases::new();
            let mut lp = mixed.lp();
            let boxes = fixture::Mixed::boxes(&lp);
            let separation = separation::Separation::new(
                lp.formulation(),
                level::Id::new(0),
                &boxes,
                &source,
                (
                    context::Context::running(
                        families::Families::of(families::Mode::On),
                        crate::cut::settings::Settings::default(),
                    ),
                    &mut separation::state::Progress::idle(),
                ),
            )
            .expect("an idle progress never stops");
            let read =
                classifier::Classifier::new(lp.formulation().problem(), &boxes, None).classes();
            if let Some(vubs) = separation.slots.vubs() {
                for (column, _) in lp.formulation().map().columns() {
                    if let Some(vub) = vubs.of(column) {
                        bounds += 1;
                        assert!(
                            read.bounds().iter().any(|bound| bound.width()
                                == variable_bound::Width::Narrow
                                && bound.x() == column
                                && bound.y() == vub.binary()
                                && bound.u() == vub.factor()),
                            "seed {seed}: {vub:?} in {mixed:?}"
                        );
                    }
                }
            }
            let (found, rest) = separation.run(
                separation::Run {
                    families: families::Families::of(families::Mode::On),
                    settings: gomory::settings::Settings::default(),
                    boxes: &boxes,
                    tableau: &boxes,
                    point: &point,
                    from: cut::Family::FIRST,
                    grain: work::Grain::new(work::Units::new(u64::MAX), work::Units::new(u64::MAX)),
                    job: None,
                    at: control::Point::RootRound,
                    weights: work::Weights::default(),
                    cglp: separation::CglpGate::Off,
                    allocation: crate::cut::scheduler::RoundAllocation::unlimited(),
                    gomory_isolation: separation::GomoryIsolation::Apart,
                    cglp_allowance: work::Units::new(u64::MAX),
                },
                &mut lp,
                &mut None,
            );
            assert_eq!(rest, None);
            for cut in found.into_iter().flat_map(|found| found.into_cuts()) {
                cuts += 1;
                if let Err(fault) = enumeration.cut(&cut) {
                    panic!("seed {seed}: {fault} in {mixed:?}");
                }
            }
        }

        assert!(cuts > 300 && bounds > 100, "{cuts} {bounds}");
    }

    // The structure passes' exact side of a problem row is the derivation of it, term for term.
    #[test]
    fn a_problem_rows_side_reads_as_its_derivation() {
        let mut sides = 0_usize;
        for seed in 0..500 {
            let mut rng = rng::Rng::new(seed, 0x51DE);
            let mixed = program(&mut rng);
            let lp = mixed.lp();
            let boxes = fixture::Mixed::boxes(&lp);
            let problem = lp.formulation().problem();
            for slot in 0..mixed.rows().len() {
                for side in [bound::Side::Upper, bound::Side::Lower] {
                    let id = core_row::Id::new(slot as u32);
                    let derivation = exact::Derivation::of_problem_row(problem, id, side, &boxes);
                    let read = problem.rows().get(id).and_then(|written| {
                        inequality::Inequality::of_side(
                            inequality::Inequality::problem_terms(written, &boxes)?,
                            side,
                            boxes.problem_row_sides(id)?,
                        )
                    });
                    sides += usize::from(read.is_some());
                    assert_eq!(
                        derivation.map(|derivation| (
                            derivation.terms().collect::<Vec<_>>(),
                            derivation.upper()
                        )),
                        read.map(|read| (read.terms().collect::<Vec<_>>(), read.upper())),
                        "seed {seed}"
                    );
                }
            }
        }

        assert!(sides > 1000, "{sides}");
    }

    mod built {
        use crate::control::{self, job, tally, work};
        use crate::cut::base;
        use crate::cut::fixture;
        use crate::cut::separation::state;
        use crate::cut::{context, families, separation};
        use crate::model::level;
        use crate::testing::rng;

        // The separation's build under the job lent, with what its progress metered.
        fn build(
            mixed: &fixture::Mixed,
            job: Option<&job::Job>,
        ) -> (Option<separation::Separation>, tally::Tally) {
            let lp = mixed.lp();
            let boxes = fixture::Mixed::boxes(&lp);
            let source = base::ClassBases::new();
            let pace = job::Pace::new(
                job,
                control::Point::StructurePass,
                work::Grain::new(work::Units::new(1), work::Units::new(1)),
            );
            let mut progress = state::Progress::new(pace, 0);
            let built = separation::Separation::new(
                lp.formulation(),
                level::Id::new(0),
                &boxes,
                &source,
                (
                    context::Context::running(
                        families::Families::of(families::Mode::On),
                        crate::cut::settings::Settings::default(),
                    ),
                    &mut progress,
                ),
            );

            (built, progress.tally())
        }

        // Under no limit a lent job changes nothing the build reads and meters nothing; under a limit
        // never reached the build is the same, checked at every step of a grain of one unit, and what it
        // metered is exactly what its count would count; under a limit already reached it gives nothing.
        #[test]
        fn a_build_under_a_far_limit_is_the_same_and_meters_its_count_and_a_stopped_one_gives_nothing()
         {
            let off = job::Job::new(work::Limit::Off, None);
            let far = job::Job::new(work::Limit::At(work::Units::new(u64::MAX / 4)), None);
            let reached = job::Job::new(work::Limit::At(work::Units::new(0)), None);
            reached.at(control::Point::Entry);
            let mut built = 0_usize;
            for seed in 0..200 {
                let mut rng = rng::Rng::new(seed, 0xB017);
                let mixed = super::program(&mut rng);
                if mixed.rows().is_empty() {
                    continue;
                }
                let (alone, idle) = build(&mixed, None);
                let alone = alone.expect("an idle progress never stops");
                assert_eq!(idle, tally::Tally::default(), "seed {seed}");
                let shape = |separation: &separation::Separation| {
                    (
                        separation.touched(),
                        separation.parts(),
                        format!("{separation:?}"),
                    )
                };
                let (unlimited, metered) = build(&mixed, Some(&off));
                assert_eq!(
                    unlimited.as_ref().map(shape),
                    Some(shape(&alone)),
                    "seed {seed}"
                );
                assert_eq!(metered, tally::Tally::default(), "seed {seed}");
                let (paced, metered) = build(&mixed, Some(&far));
                assert_eq!(
                    paced.as_ref().map(shape),
                    Some(shape(&alone)),
                    "seed {seed}"
                );
                let counted = tally::Tally::separation(alone.touched()).add(tally::Tally::apart(
                    tally::Apart::structure(alone.parts().total()),
                ));
                assert_eq!(metered, counted, "seed {seed}");
                let (stopped, _) = build(&mixed, Some(&reached));
                assert!(stopped.is_none(), "seed {seed}");
                built += 1;
            }
            assert_eq!(off.gap().checks(), 0);
            assert!(far.gap().checks() > 0);
            assert!(built > 150, "{built}");
        }
    }

    mod lent {
        use crate::control::{self, job, tally, work};
        use crate::cut::separation::state;

        fn grain() -> work::Grain {
            work::Grain::new(work::Units::new(64), work::Units::new(64))
        }

        fn limited() -> job::Job {
            job::Job::new(work::Limit::At(work::Units::new(u64::MAX / 4)), None)
        }

        // A later chunk's build that an earlier chunk counted part of, whose probes step their reading
        // through the lent pace and leave the rest to the build: the job reads what the build read past
        // the earlier count once, wherever the count falls against the probes' part.
        #[test]
        fn a_lent_pace_meters_a_later_chunks_reading_past_its_count_once() {
            let (prepared, probes, rows) = (300_u64, 2_000_u64, 700_u64);
            for counted in [0, 100, 300, 1_000, 2_300, 2_999, 3_000, 5_000] {
                let job = limited();
                let paced = job::Pace::new(Some(&job), control::Point::RootRound, grain());
                let mut progress = state::Progress::new(paced, counted);
                progress.did(prepared, 0);
                let (lent, skip) = progress.lend();
                let mut left = skip;
                for _ in 0..probes / 50 {
                    let metered = 50_u64.saturating_sub(left);
                    left = left.saturating_sub(50);
                    lent.step(tally::Tally::separation(metered), 50);
                }
                lent.meter(tally::Tally::default());
                progress.stepped(probes);
                progress.did(rows, 0);
                let whole = prepared + probes + rows;
                let once = limited();
                job::Pace::new(Some(&once), control::Point::RootRound, grain())
                    .meter(tally::Tally::separation(whole.saturating_sub(counted)));

                assert_eq!(job.measured_done(), once.measured_done(), "{counted}");
                assert_eq!(
                    progress.tally(),
                    tally::Tally::separation(whole.saturating_sub(counted)),
                    "{counted}"
                );
            }
        }
    }

    mod paced {
        use crate::control::{self, job, work};
        use crate::cut;
        use crate::cut::base;
        use crate::cut::fixture;
        use crate::cut::{context, families, gomory, separation};
        use crate::lp::vertex;
        use crate::model::level;
        use crate::testing::rng;

        // The separation of every family at the point, under the job lent, with the family it split at.
        fn run(
            mixed: &fixture::Mixed,
            point: &vertex::Vertex,
            job: Option<&job::Job>,
        ) -> (Vec<separation::Separated>, Option<cut::Family>) {
            let mut lp = mixed.lp();
            let boxes = fixture::Mixed::boxes(&lp);
            let source = base::ClassBases::new();
            let separation = separation::Separation::new(
                lp.formulation(),
                level::Id::new(0),
                &boxes,
                &source,
                (
                    context::Context::running(
                        families::Families::of(families::Mode::On),
                        crate::cut::settings::Settings::default(),
                    ),
                    &mut separation::state::Progress::idle(),
                ),
            )
            .expect("an idle progress never stops");

            separation.run(
                separation::Run {
                    families: families::Families::of(families::Mode::On),
                    settings: gomory::settings::Settings::default(),
                    boxes: &boxes,
                    tableau: &boxes,
                    point,
                    from: cut::Family::FIRST,
                    grain: work::Grain::new(work::Units::new(u64::MAX), work::Units::new(u64::MAX)),
                    job,
                    at: control::Point::RootRound,
                    weights: work::Weights::default(),
                    cglp: separation::CglpGate::Off,
                    allocation: crate::cut::scheduler::RoundAllocation::unlimited(),
                    gomory_isolation: separation::GomoryIsolation::Apart,
                    cglp_allowance: work::Units::new(u64::MAX),
                },
                &mut lp,
                &mut None,
            )
        }

        // Under no limit a lent job changes nothing the separation finds; under a limit already reached
        // it ends after the first family that runs, split there, so the round appends nothing.
        #[test]
        fn a_job_under_no_limit_finds_the_same_cuts_and_a_stopped_one_splits_at_once() {
            let off = job::Job::new(work::Limit::Off, None);
            let reached = job::Job::new(work::Limit::At(work::Units::new(0)), None);
            reached.at(control::Point::Entry);
            let mut split = 0_usize;
            for seed in 0..400 {
                let mut rng = rng::Rng::new(seed, 0x9ACE);
                let mixed = super::program(&mut rng);
                if mixed.rows().is_empty() {
                    continue;
                }
                let point = vertex::Vertex::new(
                    mixed
                        .columns()
                        .iter()
                        .map(|(lower, upper, _)| rng.uniform(*lower as f64, *upper as f64))
                        .collect(),
                );
                let alone = run(&mixed, &point, None);
                assert_eq!(alone.1, None, "seed {seed}");
                assert_eq!(run(&mixed, &point, Some(&off)), alone, "seed {seed}");
                let (found, at) = run(&mixed, &point, Some(&reached));
                assert_eq!(found.len(), 1, "seed {seed}");
                assert!(at.is_some(), "seed {seed}");
                split += 1;
            }
            assert_eq!(off.gap().checks(), 0);
            assert!(split > 300, "{split}");
        }
    }
}
