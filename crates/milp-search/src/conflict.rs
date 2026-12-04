//! Dual-proof conflict analysis, objective-cutoff propagation, and trail clause learning.
//!
//! # References
//!
//! - Lintao Zhang, Conor F. Madigan, Matthew H. Moskewicz, Sharad Malik (2001). Efficient conflict driven learning in a Boolean satisfiability solver. In Proc. ICCAD 2001, IEEE, pp. 279-285.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.
//! - J. Witzig, T. Berthold, S. Heinz (2017). Experiments with conflict analysis in mixed integer programming. In CPAIOR 2017, LNCS 10335, Springer, pp. 211-220.

pub(crate) mod clause;
pub(crate) mod resolve;

use milp_core::certificate::{self as core_certificate, derivation};
use milp_core::cut::conflict::{self as cut_conflict, aggregation};
use milp_core::cut::{pool, stating as cut_stating};
use milp_core::lp::{
    self, change, column, domain, map, objective, propagation, stating as lp_stating,
};
use milp_core::model::{column as core_column, level};
use milp_core::space::{record, validity};
use milp_simplex::{bound, certificate};

/// Per-level conflict analyzer extracting exact global conflict rows from LP infeasibility and
/// cutoff proofs.
///
/// Buffered rows are committed to the shared cut pool before the next node visit. Rows that
/// overflow `i128`, rely on node-local cuts, or exceed configured read/support limits are skipped.
#[derive(Debug)]
pub struct Analyzer {
    settings: Settings,
    level: level::Id,
    at_cutoff: validity::Validity,
    certified: objective::Certified,
    stating: Stating,
    buffer: Vec<cut_conflict::Learned>,
    learned_columns: Vec<column::Id>,
    analysed: u64,
}

impl Analyzer {
    /// Creates a conflict analyzer for `level` with cutoff validity `at_cutoff`, objective grid
    /// certification status `certified`, and derivation `stating` mode.
    pub fn new(
        settings: Settings,
        level: level::Id,
        at_cutoff: validity::Validity,
        certified: objective::Certified,
        stating: Stating,
    ) -> Analyzer {
        Analyzer {
            settings,
            level,
            at_cutoff,
            certified,
            stating,
            buffer: Vec::new(),
            learned_columns: Vec::new(),
            analysed: 0,
        }
    }

    /// Active conflict-learning settings.
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Whether learned rows include proof-writer derivations.
    pub fn stating(&self) -> Stating {
        self.stating
    }

    /// Objective priority level whose closing proofs this analyzer processes.
    pub fn level(&self) -> level::Id {
        self.level
    }

    /// Extracts and buffers an exact global conflict row from an LP infeasibility or cutoff proof
    /// while `lp` still stands at the closing state.
    pub fn proved(
        &mut self,
        lp: &lp::NodeLp,
        proof: Option<(
            certificate::Binding,
            Vec<(milp_simplex::row::Id, bound::Multiplier)>,
        )>,
        cutoff: Option<(milp_simplex::objective::Id, i64)>,
    ) {
        self.proved_with(lp, None, proof, cutoff);
    }

    /// Extracts and buffers an exact global conflict row from a node or strong-branch closing
    /// proof, applying bounded strong-child caps under [`Children::AnalyzeClosed`].
    pub fn proved_site(
        &mut self,
        lp: &lp::NodeLp,
        site: record::Site,
        proof: Option<(
            certificate::Binding,
            Vec<(milp_simplex::row::Id, bound::Multiplier)>,
        )>,
        cutoff: Option<(milp_simplex::objective::Id, i64)>,
    ) {
        self.proved_with(lp, Some(site), proof, cutoff);
    }

    fn proved_with(
        &mut self,
        lp: &lp::NodeLp,
        site: Option<record::Site>,
        proof: Option<(
            certificate::Binding,
            Vec<(milp_simplex::row::Id, bound::Multiplier)>,
        )>,
        cutoff: Option<(milp_simplex::objective::Id, i64)>,
    ) {
        if cutoff.is_some() && self.certified == objective::Certified::No {
            return;
        }
        let analysis = lp.analysis();
        let Some((_, proved)) = proof.filter(|(binding, _)| analysis.confirms(*binding)) else {
            return;
        };
        let is_strong = site.is_some_and(Children::is_strong_site);
        let (max_analysis, max_support) =
            if is_strong && self.settings.children == Children::AnalyzeClosed {
                (
                    self.settings.analysis.min(16_384),
                    (self.settings.support as usize).min(128),
                )
            } else {
                (self.settings.analysis, self.settings.support as usize)
            };
        let listed: Vec<cut_conflict::Multiplier> =
            proved.iter().map(cut_conflict::Multiplier::from).collect();
        let aggregation = aggregation::Aggregation::new(analysis);
        if aggregation
            .reads(&listed)
            .is_none_or(|reads| reads > max_analysis)
        {
            return;
        }
        let Some(aggregated) = aggregation.row(
            &listed,
            cutoff.map(|(objective, bound)| aggregation::Cutoff { objective, bound }),
        ) else {
            return;
        };
        self.analysed = self.analysed.saturating_add(aggregated.read());
        // The proof is of these boxes: its row leaves them no point. A sum that leaves i128
        // says nothing either way, and nothing is learned from it.
        let Some(margin) = aggregated.trailed_margin(analysis.trail()) else {
            return;
        };
        debug_assert!(
            margin > 0,
            "a proof's row is missed by the boxes it was proved over"
        );
        if margin <= 0 {
            return;
        }
        let Ok(proof) = aggregation.proof(
            &listed,
            self.level,
            self.at_cutoff,
            cutoff.map(|(_, bound)| bound),
        ) else {
            return;
        };
        let global = proof
            .validity()
            .is_some_and(|validity| validity.region() == validity::Region::Global);
        if !global {
            return;
        }
        let Some(row) = aggregated.stored(&analysis, max_support) else {
            return;
        };
        for &(col, _) in row.terms() {
            self.learned_columns.push(col);
        }
        let stated = match self.stating {
            Stating::Stated => Analyzer::stated(lp, &proved, cutoff, &row, &proof),
            Stating::Unstated => None,
        };

        self.buffer.push(match stated {
            Some(stated) => cut_conflict::Learned::stated(row, proof, stated),
            None => cut_conflict::Learned::new(row, proof),
        });
    }

    /// Drains all conflict rows buffered since the previous call, in learning order.
    pub fn take(&mut self) -> Vec<cut_conflict::Learned> {
        std::mem::take(&mut self.buffer)
    }

    /// Drains column ids appearing in recently learned global conflict rows.
    pub fn take_learned_columns(&mut self) -> Vec<column::Id> {
        std::mem::take(&mut self.learned_columns)
    }

    /// Drains the nonzero count read during conflict analysis since the previous call.
    pub fn take_analysed(&mut self) -> u64 {
        std::mem::take(&mut self.analysed)
    }

    // A learned row's derivation for a proof writer: its rows by name with their multipliers
    // and the power of two the sum was scaled by, the cutoff it read, and the row as stored.
    fn stated(
        lp: &lp::NodeLp,
        proved: &[(milp_simplex::row::Id, bound::Multiplier)],
        cutoff: Option<(milp_simplex::objective::Id, i64)>,
        stored: &cut_conflict::Row,
        proof: &pool::Proof,
    ) -> Option<derivation::Derivation> {
        let listed: Vec<&(milp_simplex::row::Id, bound::Multiplier)> = proved
            .iter()
            .filter(|(_, multiplier)| multiplier.numerator() != 0)
            .collect();
        let top = listed
            .iter()
            .map(|(_, multiplier)| i32::from(multiplier.exponent()))
            .fold(0_i32, i32::max);
        let scale = 1_i128.checked_shl(u32::try_from(top).ok()?)?;
        let rows = listed
            .into_iter()
            .map(|(id, multiplier)| {
                (
                    lp_stating::Stating::named(lp, *id),
                    core_certificate::Weight::Dyadic(*multiplier),
                )
            })
            .collect();
        let level = match proof {
            pool::Proof::Cutoff { level, .. } => Some(*level),
            _ => None,
        };
        let cutoff = match (cutoff, level) {
            (Some((_, bound)), Some(level)) => Some(derivation::Cutoff {
                level,
                value: bound,
            }),
            (None, _) => None,
            (Some(_), None) => return None,
        };
        let place = cut_stating::Stating::new(lp).place(proof.validity()?)?;
        let (lineage, steps) = (place.lineage, place.steps);
        let entered = derivation::Entered::new(
            stored
                .terms()
                .iter()
                .map(|(id, value)| (id.problem(), *value))
                .collect(),
            bound::Side::Lower,
            stored.lower(),
        );

        Some(derivation::Derivation::new(
            None,
            entered,
            lineage,
            steps,
            derivation::Way::Combined(derivation::Combined::new(rows, scale, cutoff)),
        ))
    }
}

/// Exact single-sweep propagator for the level objective cutoff inequality `c · x <= cutoff`.
#[derive(Clone, Debug)]
pub struct Bounding<'a> {
    costs: &'a [(column::Id, i64)],
    cutoff: i64,
}

impl<'a> Bounding<'a> {
    /// Creates an objective-cutoff propagator from nonzero `costs` and exact engine `cutoff`.
    pub fn new(costs: &'a [(column::Id, i64)], cutoff: i64) -> Bounding<'a> {
        Bounding { costs, cutoff }
    }

    /// Sweeps `c · x <= cutoff` over `domain` in exact `i128`.
    ///
    /// Returns `None` if no point in `domain` can meet `cutoff`, or `Some(changes)` with every
    /// bound strictly tighter than `domain` (empty on overflow or missing boxes).
    pub fn read(&self, domain: &domain::Domain, map: &map::Map) -> Option<Vec<change::Change>> {
        if domain.free() {
            return self.read_sided(domain, map);
        }
        let unread = || Some(Vec::new());
        let least = self.costs.iter().try_fold(0_i128, |sum, (id, c)| {
            let interval = domain.of(*id)?;
            let c = i128::from(*c);
            let low = c.checked_mul(i128::from(interval.lower()))?;
            let high = c.checked_mul(i128::from(interval.upper()))?;
            sum.checked_add(low.min(high))
        });
        let Some(least) = least else {
            return unread();
        };
        let cutoff = i128::from(self.cutoff);
        if least > cutoff {
            return None;
        }

        Some(
            self.costs
                .iter()
                .filter(|(_, c)| *c != 0)
                .filter_map(|(id, c)| {
                    let interval = domain.of(*id)?;
                    let kind = map.integrality(*id)?;
                    let c = i128::from(*c);
                    let low = c * i128::from(interval.lower());
                    let high = c * i128::from(interval.upper());
                    // c·x is at most the cutoff less the least the other terms take.
                    let room = cutoff - (least - low.min(high));
                    Bounding::narrowed(*id, c, room, interval, kind)
                })
                .collect(),
        )
    }

    /// Number of objective nonzero entries read per sweep.
    pub fn support(&self) -> u64 {
        self.costs.len() as u64
    }

    // The same where some side only steers: a term whose least is taken at a free side counts
    // as a free contribution, and the least of the others gives no prune when there is one and
    // narrows only that column when it is the only one.
    fn read_sided(&self, domain: &domain::Domain, map: &map::Map) -> Option<Vec<change::Change>> {
        let unread = || Some(Vec::new());
        let read = self.costs.iter().filter(|(_, c)| *c != 0).try_fold(
            (0_i128, Vec::new()),
            |(sum, mut free), (id, c)| {
                let (lower, upper) = domain.sides(*id)?;
                let least = match *c > 0 {
                    true => lower.finite(),
                    false => upper.finite(),
                };
                let Some(least) = least else {
                    free.push(*id);
                    return Some((sum, free));
                };
                let term = i128::from(*c).checked_mul(i128::from(least))?;
                Some((sum.checked_add(term)?, free))
            },
        );
        let Some((least, free)) = read else {
            return unread();
        };
        let cutoff = i128::from(self.cutoff);
        match free.as_slice() {
            [] if least > cutoff => None,
            [] => Some(
                self.costs
                    .iter()
                    .filter(|(_, c)| *c != 0)
                    .filter_map(|(id, c)| {
                        let interval = domain.of(*id)?;
                        let kind = map.integrality(*id)?;
                        let c = i128::from(*c);
                        let low = c * i128::from(interval.lower());
                        let high = c * i128::from(interval.upper());
                        let room = cutoff - (least - low.min(high));
                        Bounding::narrowed(*id, c, room, interval, kind)
                    })
                    .collect(),
            ),
            [only] => Some(
                self.costs
                    .iter()
                    .filter(|(id, c)| *c != 0 && id == only)
                    .filter_map(|(id, c)| {
                        let interval = domain.of(*id)?;
                        let kind = map.integrality(*id)?;
                        // Its least side only steers, so a bound past that value empties
                        // nothing and is not taken.
                        Bounding::narrowed(*id, i128::from(*c), cutoff - least, interval, kind)
                            .filter(|change| match change.side() {
                                bound::Side::Lower => change.value() <= interval.upper(),
                                bound::Side::Upper => change.value() >= interval.lower(),
                            })
                    })
                    .collect(),
            ),
            _ => unread(),
        }
    }

    // The bound c·x ≤ room gives the column, where it is tighter than its box.
    fn narrowed(
        id: column::Id,
        c: i128,
        room: i128,
        interval: domain::Interval,
        kind: core_column::Integrality,
    ) -> Option<change::Change> {
        match c > 0 {
            true => {
                let to = i64::try_from(propagation::Rounding::down(room, c, kind)).ok()?;
                (to < interval.upper()).then(|| change::Change::new(id, bound::Side::Upper, to))
            }
            false => {
                let from = i64::try_from(propagation::Rounding::up(room, c, kind)).ok()?;
                (from > interval.lower()).then(|| change::Change::new(id, bound::Side::Lower, from))
            }
        }
    }
}

/// Settings controlling dual-proof conflict learning, objective propagation, and clause learning.
///
/// All three learning mechanisms default to off.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    /// Whether LP infeasibility and cutoff proofs are aggregated into pooled conflict rows.
    pub proofs: Switch,
    /// Whether the level objective cutoff inequality is propagated at nodes.
    pub objective: Switch,
    /// Whether first-UIP trail conflict clause learning and watched-literal propagation run.
    pub clauses: Learning,
    /// Whether strong-branch child closing proofs are analyzed alongside node and root proofs.
    pub children: Children,
    /// Which lexicographic level positions run objective-cutoff propagation.
    pub levels: Levels,
    /// Pool retention caps for learned conflict rows.
    pub caps: cut_conflict::Caps,
    /// Support threshold past which learned conflict rows eliminate continuous columns.
    pub support: u32,
    /// Maximum nonzero entries read by a single conflict analysis call.
    pub analysis: u64,
    /// Maximum nonzero entries read per node sweep of learned conflict rows or clauses.
    pub sweep: u64,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            proofs: Switch::Off,
            objective: Switch::Off,
            clauses: Learning::Off,
            children: Children::Skipped,
            levels: Levels::Last,
            caps: cut_conflict::Caps::default(),
            support: 256,
            analysis: 262_144,
            sweep: 65_536,
        }
    }
}

/// Whether [`Analyzer`] reads strong-branch child closing proofs in addition to node/root proofs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Children {
    /// Skip strong-branch child proofs; analyze only node LP and root proofs.
    #[default]
    Skipped,
    /// Analyze strong-branch child closing proofs with bounded support (`<= 128`) and work.
    AnalyzeClosed,
    /// Analyze every closing proof, including strong-branch child probes.
    Read,
}

impl Children {
    fn is_strong_site(site: record::Site) -> bool {
        matches!(
            site,
            record::Site::StrongInfeasible
                | record::Site::StrongCutoff
                | record::Site::StrongEmpty
                | record::Site::StrongBoth
        )
    }

    /// Returns `true` when proofs closed at `site` should be analyzed.
    pub fn reads(self, site: record::Site) -> bool {
        match self {
            Children::Read | Children::AnalyzeClosed => true,
            Children::Skipped => !Children::is_strong_site(site),
        }
    }
}

/// On/off toggle for first-UIP trail conflict clause learning and watched-literal propagation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Learning {
    /// Clause learning disabled.
    #[default]
    Off,
    /// Clause learning enabled.
    On,
}

/// Which lexicographic level positions run objective-cutoff propagation ([`Bounding`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Levels {
    /// Propagate objective cutoff only on the final lexicographic level.
    #[default]
    Last,
    /// Propagate objective cutoff on every lexicographic level.
    Every,
}

impl Levels {
    /// Returns `true` when objective-cutoff propagation runs at `position`.
    pub fn reads(self, position: level::Position) -> bool {
        match self {
            Levels::Every => true,
            Levels::Last => position == level::Position::Last,
        }
    }
}

/// Whether [`Analyzer`] builds proof-writer derivations for learned conflict rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stating {
    /// Attach exact problem-row derivations for certificate sinks.
    Stated,
    /// Omit proof-writer derivations.
    Unstated,
}

/// On/off toggle for dual-proof and objective-cutoff conflict learning components.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Switch {
    /// Disabled.
    #[default]
    Off,
    /// Enabled.
    On,
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::certificate::proof;
    use milp_core::control::{net, tally, work};
    use milp_core::cut::families;
    use milp_core::invariant;
    use milp_core::model::{builder, column, level, problem, row, value};
    use milp_core::space::{self, acceptor, change, hold, method, point, record, solution};
    use milp_core::testing::{enumerator, mixed, rng, shared};
    use milp_simplex::{bound, column as engine_column, row as engine_row};

    use crate::conflict;
    use crate::conflict::clause;
    use crate::conflict::clause::literal;
    use crate::tree::{self, constants, settings};

    #[derive(Clone, Debug)]
    struct PureOracle {
        problem: Arc<problem::MipProblem>,
    }

    impl PureOracle {
        fn new(problem: Arc<problem::MipProblem>) -> PureOracle {
            PureOracle { problem }
        }

        fn level_value(&self, point: &point::Point, lvl: level::Id) -> i128 {
            let Some(level_def) = self.problem.objectives().level(lvl) else {
                return 0;
            };
            let Some(obj) = self.problem.objectives().objective(level_def.objective()) else {
                return level_def.offset();
            };
            let sum: i128 = obj
                .terms()
                .iter()
                .map(|(col, coeff)| {
                    let x = point.values().get(col.slot()).copied().unwrap_or(0);
                    i128::from(*coeff) * i128::from(x)
                })
                .sum();
            sum + level_def.offset()
        }

        fn ranked(&self, point: &point::Point, lvl: level::Id) -> solution::Rank {
            solution::Rank::new(vec![self.level_value(point, lvl)], Vec::new())
        }
    }

    impl acceptor::Acceptor for PureOracle {
        type Witness = point::Point;

        fn accept(
            &self,
            point: &point::Point,
            _meter: &mut milp_core::control::work::Meter,
        ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
            Ok(proof::Accepted::new(
                point.clone(),
                self.ranked(point, level::Id::new(0)),
            ))
        }

        fn rank(&self, witness: &point::Point) -> solution::Rank {
            self.ranked(witness, level::Id::new(0))
        }
    }

    impl hold::HoldLowering for PureOracle {
        fn hold(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
            Ok(hold::Effect::new(Vec::new(), Vec::new()))
        }

        fn cap(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
            Ok(hold::Effect::new(Vec::new(), Vec::new()))
        }

        fn support(&self, _level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
            (Vec::new(), Vec::new())
        }
    }

    impl milp_core::cut::base::BaseSource for PureOracle {}

    impl space::Space for PureOracle {}

    #[derive(Clone, Debug)]
    struct TestDomain {
        oracle: PureOracle,
        counters: record::Counters,
        tally: tally::Tally,
        closed: std::collections::BTreeMap<milp_core::space::record::Site, u64>,
    }

    impl TestDomain {
        fn new(oracle: PureOracle) -> TestDomain {
            TestDomain {
                oracle,
                counters: record::Counters::default(),
                tally: tally::Tally::default(),
                closed: std::collections::BTreeMap::new(),
            }
        }
    }

    impl record::Recorder for TestDomain {
        fn count(&mut self, tally: tally::Tally) {
            self.tally = self.tally.add(tally);
        }

        fn time(&mut self, _span: record::Span) {}
        fn event(&mut self, event: record::Event) {
            if let record::Event::Pruned(prune) = event {
                *self.closed.entry(prune.site).or_insert(0) += 1;
            }
        }
    }

    impl shared::Domain for TestDomain {
        type Witness = point::Point;
        type Rank = solution::Rank;
        type Method = ();

        fn rank(&self, witness: &point::Point, lvl: level::Id) -> Option<solution::Rank> {
            Some(self.oracle.ranked(witness, lvl))
        }

        fn value(&self, rank: &solution::Rank) -> value::Value {
            rank.value().unwrap_or(value::Value::from(i128::MAX))
        }

        fn counters(&self) -> &record::Counters {
            &self.counters
        }

        fn switched(&mut self, _level: level::View) {}
        fn found(&mut self, _by: (), _level: level::Id, _value: value::Value) {}
        fn proved(&mut self, _level: level::Id, _bound: proof::Proven) {}
        fn fixed(&mut self, _level: level::Id, _change: change::Change) {}
    }

    fn solve_problem_with(
        problem: Arc<problem::MipProblem>,
        cuts: families::Mode,
        conflict: conflict::Settings,
        lookahead: u32,
    ) -> (Option<Vec<i128>>, clause::Recorded) {
        let oracle = PureOracle::new(Arc::clone(&problem));
        let given = oracle.clone();
        let form_prob = Arc::clone(&problem);
        let form = move || {
            Ok(method::Formed::Ready(
                Arc::clone(&form_prob),
                given.clone(),
                method::Read::default(),
            ))
        };
        let slice = work::Units::new(200_000);
        let mut core = tree::Search::new(
            form,
            constants::Constants::new(
                families::Families::of(cuts),
                milp_core::cut::gomory::settings::Settings::default(),
                milp_core::cut::settings::Settings::default(),
                settings::Settings {
                    branching: settings::Branching {
                        lookahead: settings::Candidates::new(lookahead),
                        ..settings::Branching::default()
                    },
                    frontier: settings::Frontier {
                        plunging: settings::Plunging::Rule,
                        ..settings::Frontier::default()
                    },
                    propagation: settings::Propagation {
                        conflict,
                        ..settings::Propagation::default()
                    },
                    ..settings::Settings::default()
                },
                work::Weights::default(),
                work::Grain::new(slice, work::Units::new(10_000)),
                net::SafetyNet::Off,
            ),
        );
        let level_count = problem.objectives().levels().count();
        let last = level_count.saturating_sub(1);
        let first = level::Id::new(0);
        let pos = |idx| {
            if idx == last {
                level::Position::Last
            } else {
                level::Position::Earlier
            }
        };
        let mut shared = shared::State::new(
            TestDomain::new(oracle.clone()),
            level::View::new(first, pos(0)),
            (),
        );

        clause::Recorder::start();
        let mut found = true;
        for idx in 0..level_count {
            let mut finished = false;
            for _ in 0..50_000 {
                match method::Method::advance(&mut core, &mut shared, slice).unwrap() {
                    method::Progress::Working { .. } => {}
                    method::Progress::Finished { .. } => {
                        finished = true;
                        break;
                    }
                    method::Progress::Stopped { .. } => panic!("unexpected stop"),
                }
            }
            assert!(finished, "level {idx} did not finish");
            let Some(val) = shared.value().and_then(value::Value::integral) else {
                found = false;
                break;
            };
            if idx < last {
                shared.hold(hold::Hold::new(
                    level::Id::new(idx as u32),
                    value::Value::from(val),
                ));
                shared.switch(level::View::new(
                    level::Id::new((idx + 1) as u32),
                    pos(idx + 1),
                ));
            }
        }
        let recorded = clause::Recorder::take();
        let tally = shared.domain().tally;
        let visited = tally.priced_apart().visited();
        assert!(
            visited
                <= tally
                    .propagated()
                    .saturating_add(tally.conflicted())
                    .saturating_add(tally.objective_read()),
            "visited ({visited}) must not exceed propagated + conflicted + objective_read ({tally:?})"
        );
        let values = found.then(|| {
            let pt = shared.incumbent().unwrap().witness();
            (0..level_count)
                .map(|idx| oracle.level_value(pt, level::Id::new(idx as u32)))
                .collect()
        });

        (values, recorded)
    }

    fn solve_problem(
        problem: Arc<problem::MipProblem>,
        cuts: families::Mode,
        conflict: conflict::Settings,
    ) -> (Option<Vec<i128>>, clause::Recorded) {
        solve_problem_with(problem, cuts, conflict, 8)
    }

    fn clause_holds_at(literals: &[literal::Literal], point: &[i64]) -> bool {
        literals.iter().any(|lit| {
            let val = point.get(lit.column().slot()).copied().unwrap_or(0);
            match lit.side() {
                bound::Side::Lower => val >= lit.value(),
                bound::Side::Upper => val <= lit.value(),
            }
        })
    }

    // Builds the pairwise clique encoding of Pigeonhole Principle `PHP(pigeons, holes)`:
    //   for each pigeon i:           sum_j x_{i,j} >= 1
    //   for each hole k and i < j:   x_{i,k} + x_{j,k} <= 1
    // For `holes >= 2` and `pigeons > holes`, the LP relaxation is trivially feasible at `x_{i,j} = 0.5`,
    // forcing deep branch-and-bound propagation conflicts, 1-UIP clause learning, and watched-literal
    // unit propagation!
    fn pigeonhole(pigeons: usize, holes: usize) -> problem::MipProblem {
        let mut built = builder::Builder::new();
        let mut vars = Vec::with_capacity(pigeons * holes);
        for _ in 0..(pigeons * holes) {
            vars.push(
                built
                    .column(
                        engine_column::Bounds::new(0, 1).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap(),
            );
        }
        let mut tag_id = 0_u32;
        for i in 0..pigeons {
            let terms = (0..holes)
                .map(|j| (*vars.get(i * holes + j).unwrap(), 1))
                .collect();
            built
                .row(
                    terms,
                    engine_row::Range::AtLeast(1),
                    row::Origin::Model(row::Tag::new(tag_id)),
                )
                .unwrap();
            tag_id += 1;
        }
        for k in 0..holes {
            for i in 0..pigeons {
                for j in (i + 1)..pigeons {
                    let terms = vec![
                        (*vars.get(i * holes + k).unwrap(), 1),
                        (*vars.get(j * holes + k).unwrap(), 1),
                    ];
                    built
                        .row(
                            terms,
                            engine_row::Range::AtMost(1),
                            row::Origin::Model(row::Tag::new(tag_id)),
                        )
                        .unwrap();
                    tag_id += 1;
                }
            }
        }
        let obj_terms = vars.iter().map(|&v| (v, 1)).collect();
        let obj = built.objective(obj_terms).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        built.build()
    }

    // Draws a dense combinatorial knapsack + covering + implication binary MIP with `n` variables
    // that forces multi-step propagation conflicts and deep branching. Returns `(problem, feasible_points, best_obj)`.
    fn draw_combinatorial_mip(
        seed: u64,
        n: usize,
    ) -> (problem::MipProblem, Vec<Vec<i64>>, Option<i128>) {
        let mut rng = rng::Rng::new(seed, 0x0C1A_05E5);
        let mut built = builder::Builder::new();
        let mut vars = Vec::with_capacity(n);
        for _ in 0..n {
            vars.push(
                built
                    .column(
                        engine_column::Bounds::new(0, 1).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap(),
            );
        }
        let row_count = rng.range(n as u64, (n as u64) + 5) as usize;
        let mut raw_rows: Vec<(Vec<(usize, i64)>, engine_row::Range)> =
            Vec::with_capacity(row_count);
        for r_idx in 0..row_count {
            let width = rng.range(2, 4.min(n as u64)) as usize;
            let chosen = rng.shuffle((0..n).collect::<Vec<usize>>());
            let mut terms: Vec<(usize, i64)> = chosen
                .into_iter()
                .take(width)
                .map(|c| {
                    let coeff = match rng.range(0, 4) {
                        0 => -2,
                        1 => -1,
                        2 => 1,
                        3 => 2,
                        _ => 3,
                    };
                    (c, coeff)
                })
                .collect();
            terms.sort_by_key(|(c, _)| *c);
            let min_act: i64 = terms.iter().map(|&(_, a)| a.min(0)).sum();
            let max_act: i64 = terms.iter().map(|&(_, a)| a.max(0)).sum();
            let span = (max_act - min_act).max(1) as u64;
            let rhs = min_act + rng.range(0, span) as i64;
            let row_range = match rng.range(0, 2) {
                0 => engine_row::Range::AtMost(rhs),
                1 => engine_row::Range::AtLeast(rhs),
                _ => engine_row::Range::AtMost(rhs),
            };
            let mapped = terms
                .iter()
                .map(|&(c, a)| (*vars.get(c).unwrap(), a))
                .collect();
            built
                .row(
                    mapped,
                    row_range,
                    row::Origin::Model(row::Tag::new(r_idx as u32)),
                )
                .unwrap();
            raw_rows.push((terms, row_range));
        }
        let costs: Vec<i64> = (0..n).map(|_| rng.range(0, 10) as i64 - 3).collect();
        let obj_terms: Vec<(column::Id, i64)> = vars
            .iter()
            .zip(&costs)
            .filter(|(_, c)| **c != 0)
            .map(|(&v, &c)| (v, c))
            .collect();
        let obj_terms = if obj_terms.is_empty() {
            vec![(*vars.first().unwrap(), 1)]
        } else {
            obj_terms
        };
        let obj = built.objective(obj_terms).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let prob = built.build();

        // Exhaustive brute-force enumeration over all 2^n binary points.
        let mut feasible = Vec::new();
        let mut best: Option<i128> = None;
        for mask in 0_usize..(1_usize << n) {
            let pt: Vec<i64> = (0..n).map(|i| ((mask >> i) & 1) as i64).collect();
            let ok = raw_rows.iter().all(|(terms, r)| {
                let act: i64 = terms
                    .iter()
                    .map(|&(c, a)| a * pt.get(c).copied().unwrap_or(0))
                    .sum();
                match *r {
                    engine_row::Range::AtMost(hi) => act <= hi,
                    engine_row::Range::AtLeast(lo) => act >= lo,
                    engine_row::Range::Equal(eq) => act == eq,
                    engine_row::Range::Between(b) => act >= b.lower() && act <= b.upper(),
                }
            });
            if ok {
                let val: i128 = costs
                    .iter()
                    .zip(&pt)
                    .map(|(&c, &x)| i128::from(c) * i128::from(x))
                    .sum();
                best = Some(best.map_or(val, |b| b.min(val)));
                feasible.push(pt);
            }
        }

        (prob, feasible, best)
    }

    // Draws a guaranteed-feasible 3-SAT-with-slack combinatorial MIP (`n` binary vars + 1 costly
    // slack binary `s` of cost 100): clauses are active when `s = 0` (`lit_1 + lit_2 + lit_3 + s >= 1`),
    // so the LP relaxation strongly prefers `s = 0`, forcing deep propagation conflicts and heavy
    // 1-UIP clause learning & watched-literal propagation while `s = 1` guarantees a large non-empty
    // set of feasible integer points to verify every learned clause against!
    fn draw_feasible_sat_slack_mip(
        seed: u64,
        n: usize,
    ) -> (problem::MipProblem, Vec<Vec<i64>>, Option<i128>) {
        let mut rng = rng::Rng::new(seed, 0x05A7_51AC);
        let mut built = builder::Builder::new();
        let total_vars = n + 1;
        let mut vars = Vec::with_capacity(total_vars);
        for _ in 0..total_vars {
            vars.push(
                built
                    .column(
                        engine_column::Bounds::new(0, 1).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap(),
            );
        }
        let slack_idx = n;
        let slack_var = *vars.get(slack_idx).unwrap();
        // ~4.5 * n random 3-SAT clauses (at phase transition -> dense propagation conflicts!).
        let clause_count = (n * 9) / 2;
        let mut raw_clauses: Vec<Vec<(usize, bool)>> = Vec::with_capacity(clause_count);
        for c_idx in 0..clause_count {
            let chosen = rng.shuffle((0..n).collect::<Vec<usize>>());
            let mut lits: Vec<(usize, bool)> = chosen
                .into_iter()
                .take(3)
                .map(|v| (v, rng.range(0, 1) == 1))
                .collect();
            lits.sort_by_key(|(v, _)| *v);
            // Positive literal `x_v` contributes `+x_v`; negative literal `(1 - x_v)` contributes `-x_v`
            // and subtracts 1 from RHS.
            let mut terms = Vec::with_capacity(4);
            let mut rhs = 1_i64;
            for &(v, pos) in &lits {
                let var = *vars.get(v).unwrap();
                if pos {
                    terms.push((var, 1));
                } else {
                    terms.push((var, -1));
                    rhs -= 1;
                }
            }
            terms.push((slack_var, 1));
            built
                .row(
                    terms,
                    engine_row::Range::AtLeast(rhs),
                    row::Origin::Model(row::Tag::new(c_idx as u32)),
                )
                .unwrap();
            raw_clauses.push(lits);
        }
        // Costs: variable costs in 1..=3, slack cost 100.
        let mut costs: Vec<i64> = (0..n).map(|_| rng.range(1, 3) as i64).collect();
        costs.push(100);
        let obj_terms: Vec<(column::Id, i64)> =
            vars.iter().zip(&costs).map(|(&v, &c)| (v, c)).collect();
        let obj = built.objective(obj_terms).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let prob = built.build();

        // Exhaustive brute-force enumeration over all 2^(n+1) binary assignments.
        let mut feasible = Vec::new();
        let mut best: Option<i128> = None;
        for mask in 0_usize..(1_usize << total_vars) {
            let pt: Vec<i64> = (0..total_vars).map(|i| ((mask >> i) & 1) as i64).collect();
            let slack_val = pt.get(slack_idx).copied().unwrap_or(0);
            let ok = slack_val == 1
                || raw_clauses.iter().all(|lits| {
                    lits.iter().any(|&(v, pos)| {
                        let x = pt.get(v).copied().unwrap_or(0);
                        if pos { x == 1 } else { x == 0 }
                    })
                });
            if ok {
                let val: i128 = costs
                    .iter()
                    .zip(&pt)
                    .map(|(&c, &x)| i128::from(c) * i128::from(x))
                    .sum();
                best = Some(best.map_or(val, |b| b.min(val)));
                feasible.push(pt);
            }
        }

        (prob, feasible, best)
    }

    #[test]
    fn brute_force_verifies_all_learned_clauses_and_exact_optima_over_1200_drawn_mips() {
        let clauses_only = conflict::Settings {
            clauses: conflict::Learning::On,
            ..conflict::Settings::default()
        };
        let clauses_with_proofs = conflict::Settings {
            proofs: conflict::Switch::On,
            objective: conflict::Switch::On,
            clauses: conflict::Learning::On,
            children: conflict::Children::Skipped,
            levels: conflict::Levels::Last,
            ..conflict::Settings::default()
        };
        let clauses_off = conflict::Settings {
            proofs: conflict::Switch::On,
            objective: conflict::Switch::On,
            clauses: conflict::Learning::Off,
            ..conflict::Settings::default()
        };

        let mut total_instances = 0_u64;
        let mut total_clauses = 0_u64;
        let mut total_propagations = 0_u64;
        let mut total_conflicts = 0_u64;
        let mut feasible_clauses_checked = 0_u64;

        // 1. 1,000 drawn mixed-integer (1..=3 level, general integer + continuous + indicator) MIPs.
        for seed in 0_u64..1_000 {
            let drawn = if seed % 3 == 0 {
                mixed::Mixed::indicated(seed)
            } else {
                mixed::Mixed::draw(seed)
            };
            let Some(problem) = drawn.problem().map(Arc::new) else {
                continue;
            };
            let Some(completing) = enumerator::Enumerator::new(&drawn).completing() else {
                continue;
            };
            let expected_best = completing.iter().map(|(_, vals)| vals.clone()).min();

            // Run pure 1-UIP clauses (cuts Off so deep branching triggers propagation conflicts).
            let (got_vals, rec) =
                solve_problem(Arc::clone(&problem), families::Mode::Off, clauses_only);
            assert_eq!(got_vals, expected_best, "mixed seed {seed} (clauses only)");
            for (lits, scope) in &rec.clauses {
                total_clauses += 1;
                if *scope == literal::Scope::Global {
                    // On single-level problems, every Global clause MUST hold at EVERY feasible point!
                    if drawn.objectives.len() == 1 {
                        if !completing.is_empty() {
                            feasible_clauses_checked += 1;
                        }
                        for (pt, _) in &completing {
                            assert!(
                                clause_holds_at(lits, pt),
                                "INVALID learned global clause on mixed seed {seed}: {lits:?} violated by {pt:?}"
                            );
                        }
                    }
                }
            }
            total_propagations += rec.propagations;
            total_conflicts += rec.conflicts;

            // Also run full learning (proofs + objective + clauses + cuts) on a slice of seeds.
            if seed % 4 == 0 {
                let (full_vals, full_rec) = solve_problem(
                    Arc::clone(&problem),
                    families::Mode::On,
                    clauses_with_proofs,
                );
                assert_eq!(full_vals, expected_best, "mixed seed {seed} (full)");
                total_clauses += full_rec.clauses.len() as u64;
                total_propagations += full_rec.propagations;
                total_conflicts += full_rec.conflicts;

                let (off_vals, off_rec) =
                    solve_problem(Arc::clone(&problem), families::Mode::On, clauses_off);
                assert_eq!(off_vals, expected_best, "mixed seed {seed} (off)");
                assert!(
                    off_rec.clauses.is_empty(),
                    "Learning::Off must learn 0 clauses"
                );
                assert_eq!(
                    off_rec.propagations, 0,
                    "Learning::Off must fire 0 clause propagations"
                );
            }
            total_instances += 1;
        }

        // 2. 200 combinatorial binary knapsack / covering / implication MIPs (n = 8..=10) +
        //    100 guaranteed-feasible 3-SAT-with-slack MIPs (n = 9..=10, 2^(n+1) <= 2048 points),
        //    verifying EVERY single learned clause against EVERY feasible integer point!
        for seed in 0_u64..200 {
            let n = 8 + (seed as usize % 3);
            let (prob, feasible, expected_best) = draw_combinatorial_mip(seed, n);
            let problem = Arc::new(prob);
            let (got, rec) =
                solve_problem_with(Arc::clone(&problem), families::Mode::Off, clauses_only, 0);
            assert_eq!(
                got.and_then(|v| v.first().copied()),
                expected_best,
                "combinatorial seed {seed}"
            );
            for (lits, scope) in &rec.clauses {
                assert_eq!(
                    *scope,
                    literal::Scope::Global,
                    "combinatorial seed {seed} without cutoff must only learn Global clauses"
                );
                total_clauses += 1;
                if !feasible.is_empty() {
                    feasible_clauses_checked += 1;
                }
                for pt in &feasible {
                    assert!(
                        clause_holds_at(lits, pt),
                        "INVALID learned clause on combinatorial seed {seed}: {lits:?} violated by feasible point {pt:?}"
                    );
                }
            }
            total_propagations += rec.propagations;
            total_conflicts += rec.conflicts;
            total_instances += 1;
        }

        for seed in 0_u64..100 {
            let n = 9 + (seed as usize % 2);
            let (prob, feasible, expected_best) = draw_feasible_sat_slack_mip(seed, n);
            assert!(!feasible.is_empty(), "3-SAT-with-slack is always feasible");
            let problem = Arc::new(prob);
            let (got, rec) =
                solve_problem_with(Arc::clone(&problem), families::Mode::Off, clauses_only, 0);
            assert_eq!(
                got.and_then(|v| v.first().copied()),
                expected_best,
                "3-SAT-with-slack seed {seed}"
            );
            for (lits, scope) in &rec.clauses {
                assert_eq!(
                    *scope,
                    literal::Scope::Global,
                    "3-SAT-with-slack seed {seed} without cutoff must only learn Global clauses"
                );
                total_clauses += 1;
                feasible_clauses_checked += 1;
                for pt in &feasible {
                    assert!(
                        clause_holds_at(lits, pt),
                        "INVALID learned clause on 3-SAT-with-slack seed {seed}: {lits:?} violated by feasible point {pt:?}"
                    );
                }
            }
            total_propagations += rec.propagations;
            total_conflicts += rec.conflicts;
            total_instances += 1;
        }

        // 3. Hard combinatorial Pigeonhole Principle instances PHP(4, 3), PHP(5, 4), PHP(6, 5):
        // trivially feasible LP relaxation, zero integer solutions, massive 1-UIP learning & propagation!
        for (pigeons, holes) in [(4, 3), (5, 4), (6, 5)] {
            let prob = Arc::new(pigeonhole(pigeons, holes));
            let (got, rec) =
                solve_problem_with(Arc::clone(&prob), families::Mode::Off, clauses_only, 0);
            assert_eq!(got, None, "PHP({pigeons}, {holes}) must be infeasible");
            assert!(
                !rec.clauses.is_empty(),
                "PHP({pigeons}, {holes}) with lookahead=0 should learn 1-UIP clauses"
            );
            total_clauses += rec.clauses.len() as u64;
            total_propagations += rec.propagations;
            total_conflicts += rec.conflicts;
            total_instances += 1;
        }

        assert!(total_instances >= 1_000, "ran {total_instances} instances");
        assert!(
            feasible_clauses_checked > 0,
            "expected non-zero 1-UIP clauses checked on feasible instances"
        );
        assert!(
            total_clauses > 0,
            "expected non-zero 1-UIP clauses learned across sweep"
        );
        assert!(
            total_propagations > 0,
            "expected non-zero watched-literal unit propagations across sweep"
        );
        assert!(
            total_conflicts > 0,
            "expected non-zero watched-literal clause conflicts across sweep"
        );
    }
}
