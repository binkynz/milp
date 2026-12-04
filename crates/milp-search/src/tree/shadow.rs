//! Off-path shadow conflict-learning measurement and proof-row diagnostics.

pub mod scope {
    //! Level-start box snapshot and cutoff validity scoping for [`crate::tree::shadow::Shadow`].

    use std::sync::Arc;

    use milp_core::lp::{self, boxes, domain, propagation, row};
    use milp_core::model::level;
    use milp_core::space::{record, validity};
    use milp_simplex::bound;

    use crate::tree::shadow;

    /// Level-initial boxes, cutoff validity, and level position used by [`shadow::Shadow`] to
    /// determine learned-row scope.
    #[derive(Debug)]
    pub struct Scope {
        begin: Arc<boxes::Boxes>,
        at_cutoff: validity::Validity,
        position: level::Position,
    }

    impl Scope {
        /// Creates a shadow scope from the level's initial `begin` boxes, `at_cutoff` validity, and
        /// lexicographic `position`.
        pub fn new(
            begin: Arc<boxes::Boxes>,
            at_cutoff: validity::Validity,
            position: level::Position,
        ) -> Scope {
            Scope {
                begin,
                at_cutoff,
                position,
            }
        }

        /// Returns an updated scope reflecting newly loaded held problem rows.
        pub fn loaded(
            &self,
            loaded: &[(milp_core::model::row::Id, milp_simplex::row::Id)],
        ) -> Scope {
            Scope {
                begin: Arc::new(self.begin.loaded(loaded)),
                at_cutoff: self.at_cutoff,
                position: self.position,
            }
        }

        /// Boxes recorded when the level began, before level caps were installed.
        pub fn begin(&self) -> &boxes::Boxes {
            &self.begin
        }

        /// Validity scope carried by any deduction depending on the level's cutoff.
        pub fn at_cutoff(&self) -> validity::Validity {
            self.at_cutoff
        }

        /// Logs a `conflict_emptied` shadow event for a propagation-emptied node box.
        pub fn emptied(
            &self,
            lp: &lp::NodeLp,
            depth: u32,
            source: propagation::Emptied,
            start: &domain::Domain,
        ) {
            let (line, kind) = match source {
                propagation::Emptied::Line { line, .. } => (line, "line"),
                propagation::Emptied::Column { line, .. } => (line, "crossed"),
            };
            let formulation = lp.formulation();
            let read = match line {
                propagation::Line::Row(id) => formulation
                    .rows()
                    .iter()
                    .find(|row| row.id() == id)
                    .and_then(|row| {
                        let range = lp.engine().bounds(bound::Target::Row(id))?;
                        let problem = match row.origin() {
                            row::Origin::Problem(problem) => Some(problem),
                            row::Origin::Cut => None,
                        };
                        Some((
                            row.terms().to_vec(),
                            (range.lower(), range.upper()),
                            row.validity(),
                            problem,
                        ))
                    }),
                propagation::Line::Held(id) => formulation
                    .held()
                    .iter()
                    .find(|held| held.row() == id)
                    .map(|held| {
                        let interval = held.interval();
                        (
                            held.terms().to_vec(),
                            (interval.lower(), interval.upper()),
                            formulation.problem().validity(),
                            Some(id),
                        )
                    }),
            };
            let Some((terms, (lower, upper), validity, problem)) = read else {
                return;
            };
            let capped = problem
                .and_then(|id| self.begin.problem_row(id))
                .is_some_and(|wide| wide.lower() < lower || wide.upper() > upper);
            let validity = match capped {
                true => validity.join(self.at_cutoff),
                false => Some(validity),
            };
            let span = terms
                .iter()
                .try_fold((0_i128, 0_i128), |(least, most), (id, a)| {
                    let interval = start.of(*id)?;
                    let a = i128::from(*a);
                    let low = a.checked_mul(i128::from(interval.lower()))?;
                    let high = a.checked_mul(i128::from(interval.upper()))?;
                    Some((
                        least.checked_add(low.min(high))?,
                        most.checked_add(low.max(high))?,
                    ))
                });
            let side = span.and_then(|(least, most)| {
                if least > i128::from(upper) {
                    Some((-1_i128, -i128::from(upper)))
                } else if most < i128::from(lower) {
                    Some((1_i128, i128::from(lower)))
                } else {
                    None
                }
            });
            let learned = validity.map(|validity| {
                let (sign, beta) = side.unwrap_or((1, i128::from(lower)));
                shadow::Learned::new(
                    terms
                        .iter()
                        .map(|(id, a)| (*id, sign * i128::from(*a)))
                        .collect(),
                    beta,
                    validity,
                )
            });
            let violated = learned.as_ref().filter(|_| side.is_some());
            let clause = violated
                .and_then(|learned| learned.clause(start, &self.begin))
                .map_or(-1, |clause| clause as i64);
            let row = violated.map_or_else(String::new, |learned| learned.written());

            tracing::debug!(
                target: shadow::Shadow::TARGET,
                site = record::Site::PropagationEmpty.name(),
                depth,
                kind,
                pass = source.pass(),
                support = terms.len() as u64,
                integer = learned
                    .as_ref()
                    .map_or(0, |learned| learned.integer(formulation.map()))
                    as u64,
                class = shadow::Class::of(validity).name(),
                violated = u64::from(side.is_some()),
                clause,
                position = self.position_name(),
                row = row.as_str(),
                "conflict_emptied"
            );
        }

        /// Returns `true` when any nonzero multiplier weights a problem row whose engine range is
        /// strictly tighter than at the level's start (indicating level-cap narrowing).
        pub fn capped(
            &self,
            lp: &lp::NodeLp,
            listed: &[(milp_simplex::row::Id, bound::Multiplier)],
        ) -> bool {
            let rows = lp.formulation().rows();

            listed
                .iter()
                .filter(|(_, multiplier)| multiplier.numerator() != 0)
                .any(|(id, _)| {
                    let problem = rows
                        .iter()
                        .find(|row| row.id() == *id)
                        .and_then(|row| match row.origin() {
                            row::Origin::Problem(problem) => Some(problem),
                            row::Origin::Cut => None,
                        });
                    let now = lp.engine().bounds(bound::Target::Row(*id));
                    match (
                        problem.and_then(|problem| self.begin.problem_row(problem)),
                        now,
                    ) {
                        (Some(wide), Some(now)) => {
                            wide.lower() < now.lower() || wide.upper() > now.upper()
                        }
                        _ => false,
                    }
                })
        }

        /// Canonical trace label (`"earlier"` or `"last"`) for the level's lexicographic position.
        pub fn position_name(&self) -> &'static str {
            match self.position {
                level::Position::Earlier => "earlier",
                level::Position::Last => "last",
            }
        }
    }
}

use std::collections::VecDeque;
use std::sync::Arc;

use milp_core::cut::conflict::{self, aggregation};
use milp_core::lp::{self, boxes, column, domain, map, propagation};
use milp_core::model::{column as core_column, level};
use milp_core::space::{node, record, validity};
use milp_simplex::{bound, certificate};

/// Off-path conflict-learning observer for a single lexicographic level.
///
/// Reads LP infeasibility and cutoff proofs without mutating engine state or charging work,
/// emitting diagnostic trace events under [`Shadow::TARGET`].
#[derive(Debug)]
pub struct Shadow {
    scope: scope::Scope,
    store: VecDeque<Learned>,
    nonzeros: usize,
}

impl Shadow {
    /// Tracing target under which shadow conflict measurement events are emitted.
    pub const TARGET: &'static str = "conflict_shadow";
    const ROWS: usize = 256;
    const NONZEROS: usize = 65_536;

    /// Creates a shadow observer anchored at the level's initial `begin` boxes, `at_cutoff`
    /// validity, and level `position`.
    pub fn new(
        begin: Arc<boxes::Boxes>,
        at_cutoff: validity::Validity,
        position: level::Position,
    ) -> Shadow {
        Shadow {
            scope: scope::Scope::new(begin, at_cutoff, position),
            store: VecDeque::new(),
            nonzeros: 0,
        }
    }

    /// Updates the shadow's initial box table after held problem rows are loaded into the engine.
    pub fn loaded(&mut self, loaded: &[(milp_core::model::row::Id, milp_simplex::row::Id)]) {
        self.scope = self.scope.loaded(loaded);
    }

    /// Aggregates an LP infeasibility or cutoff proof, records a `conflict_proved` trace event,
    /// and retains valid learned rows in the bounded shadow queue.
    pub fn proved(
        &mut self,
        lp: &lp::NodeLp,
        site: record::Site,
        depth: u32,
        proof: Option<(
            certificate::Binding,
            Vec<(milp_simplex::row::Id, bound::Multiplier)>,
        )>,
        cutoff: Option<(milp_simplex::objective::Id, i64)>,
    ) {
        let Some((binding, listed)) =
            proof.filter(|(binding, _)| lp.engine().confirm(*binding).is_ok())
        else {
            self.report(site, depth, "missing", None);
            return;
        };
        let weighed: Vec<conflict::Multiplier> =
            listed.iter().map(conflict::Multiplier::from).collect();
        let Some((terms, beta)) = Aggregate::new(lp).row(&weighed, cutoff) else {
            self.report(site, depth, "overflow", None);
            return;
        };
        let capped = self.scope.capped(lp, &listed);
        let validity =
            lp.proved(binding, &listed)
                .ok()
                .and_then(|proved| match cutoff.is_some() || capped {
                    true => proved.join(self.scope.at_cutoff()),
                    false => Some(proved),
                });
        let Some(domain) =
            domain::Domain::read(lp.engine(), lp.formulation().map(), lp.trail().steering())
        else {
            self.report(site, depth, "missing", None);
            return;
        };

        let learned = validity.map(|validity| Learned::new(terms, beta, validity));
        let proved = learned
            .as_ref()
            .is_some_and(|learned| learned.margin(&domain).is_some_and(|margin| margin > 0));
        let state = match (&learned, proved) {
            (None, _) => "unscoped",
            (Some(_), false) => "unproved",
            (Some(_), true) => "proved",
        };
        self.report(
            site,
            depth,
            state,
            learned.as_ref().map(|learned| (learned, lp, &domain)),
        );
        if let Some(learned) = learned.filter(|_| proved) {
            self.keep(learned);
        }
    }

    /// Emits a `conflict_emptied` diagnostic event when propagation empties a node box.
    pub fn emptied(
        &self,
        lp: &lp::NodeLp,
        depth: u32,
        source: propagation::Emptied,
        start: &domain::Domain,
    ) {
        self.scope.emptied(lp, depth, source, start);
    }

    /// Evaluates retained shadow rows valid along `lineage` against `domain` and logs any prune
    /// or bound tightening they would have produced.
    pub fn visit(
        &self,
        lp: &lp::NodeLp,
        domain: &domain::Domain,
        lineage: &node::Lineage,
        depth: u32,
    ) {
        let map = lp.formulation().map();
        let mut tightened = 0_u64;

        for learned in self
            .store
            .iter()
            .filter(|learned| learned.validity().holds_along(lineage))
        {
            match learned.verdict(domain, map) {
                Verdict::Empties => {
                    tracing::debug!(
                        target: Shadow::TARGET,
                        depth,
                        prune = 1_u64,
                        class = Class::of(Some(learned.validity())).name(),
                        fixings = tightened,
                        rows = self.store.len() as u64,
                        "conflict_store"
                    );
                    return;
                }
                Verdict::Tightens(count) => tightened = tightened.saturating_add(count),
                Verdict::Unread => {}
            }
        }

        if tightened > 0 {
            tracing::debug!(
                target: Shadow::TARGET,
                depth,
                prune = 0_u64,
                class = "none",
                fixings = tightened,
                rows = self.store.len() as u64,
                "conflict_store"
            );
        }
    }

    fn keep(&mut self, learned: Learned) {
        if learned.support() > Shadow::NONZEROS {
            return;
        }
        while self.store.len() >= Shadow::ROWS
            || self.nonzeros.saturating_add(learned.support()) > Shadow::NONZEROS
        {
            let Some(oldest) = self.store.pop_front() else {
                break;
            };
            self.nonzeros = self.nonzeros.saturating_sub(oldest.support());
        }
        self.nonzeros = self.nonzeros.saturating_add(learned.support());
        self.store.push_back(learned);
    }

    fn report(
        &self,
        site: record::Site,
        depth: u32,
        state: &'static str,
        read: Option<(&Learned, &lp::NodeLp, &domain::Domain)>,
    ) {
        let (support, integer, class, clause, row) = match read {
            Some((learned, lp, domain)) => (
                learned.support() as u64,
                learned.integer(lp.formulation().map()) as u64,
                Class::of(Some(learned.validity())).name(),
                learned
                    .clause(domain, self.scope.begin())
                    .map_or(-1, |clause| clause as i64),
                learned.written(),
            ),
            None => (0, 0, Class::Unknown.name(), -1, String::new()),
        };

        tracing::debug!(
            target: Shadow::TARGET,
            site = site.name(),
            depth,
            state,
            support,
            integer,
            class,
            clause,
            position = self.scope.position_name(),
            row = row.as_str(),
            "conflict_proved"
        );
    }
}

/// Exact row aggregator mirroring conflict-pool aggregation for shadow diagnostics.
pub struct Aggregate<'a> {
    lp: &'a lp::NodeLp,
}

impl<'a> Aggregate<'a> {
    /// Creates an aggregator reading LP rows from `lp`.
    pub fn new(lp: &'a lp::NodeLp) -> Aggregate<'a> {
        Aggregate { lp }
    }

    /// Computes exact `(terms, beta)` for `g · x >= beta` from dual `listed` multipliers and an
    /// optional cutoff `objective`, returning `None` on overflow or unknown references.
    pub fn row(
        &self,
        listed: &[conflict::Multiplier],
        objective: Option<(milp_simplex::objective::Id, i64)>,
    ) -> Option<(Vec<(column::Id, i128)>, i128)> {
        aggregation::Aggregation::new(self.lp.analysis())
            .row(
                listed,
                objective.map(|(objective, bound)| aggregation::Cutoff { objective, bound }),
            )
            .map(|aggregated| aggregated.into_parts())
    }
}

/// Measurement grouping for the validity reach and region of a shadowed conflict row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Global row valid across all levels.
    AllLevels,
    /// Global row valid only at the current level.
    Level,
    /// Global row valid from a held earlier level onward.
    After,
    /// Local row valid only below a specific tree node.
    Below,
    /// Validity could not be established.
    Unknown,
}

impl Class {
    /// Classifies an optional [`validity::Validity`] into its measurement bucket.
    pub fn of(validity: Option<validity::Validity>) -> Class {
        match validity {
            None => Class::Unknown,
            Some(validity) => match (validity.region(), validity.reach()) {
                (validity::Region::Below(_), _) => Class::Below,
                (validity::Region::Global, validity::Reach::AllLevels) => Class::AllLevels,
                (validity::Region::Global, validity::Reach::Level(_)) => Class::Level,
                (validity::Region::Global, validity::Reach::After(_)) => Class::After,
            },
        }
    }

    /// Short canonical label emitted in shadow trace events.
    pub fn name(self) -> &'static str {
        match self {
            Class::AllLevels => "all",
            Class::Level => "level",
            Class::After => "after",
            Class::Below => "below",
            Class::Unknown => "unknown",
        }
    }
}

/// Exact inequality `g · x >= beta` captured from a node proof for shadow evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Learned {
    terms: Vec<(column::Id, i128)>,
    beta: i128,
    validity: validity::Validity,
}

impl Learned {
    /// Creates a shadowed inequality from sorted nonzero `terms`, lower bound `beta`, and
    /// `validity`.
    pub fn new(
        terms: Vec<(column::Id, i128)>,
        beta: i128,
        validity: validity::Validity,
    ) -> Learned {
        Learned {
            terms,
            beta,
            validity,
        }
    }

    /// Scope over which this inequality holds.
    pub fn validity(&self) -> validity::Validity {
        self.validity
    }

    /// Formats this inequality as `slot:coeff,...|beta` for trace inspection.
    pub fn written(&self) -> String {
        let terms: Vec<String> = self
            .terms
            .iter()
            .map(|(id, g)| format!("{}:{g}", id.slot()))
            .collect();

        format!("{}|{}", terms.join(","), self.beta)
    }

    /// Number of nonzero terms in this row.
    pub fn support(&self) -> usize {
        self.terms.len()
    }

    /// Number of integer columns appearing with nonzero coefficients.
    pub fn integer(&self, map: &map::Map) -> usize {
        self.terms
            .iter()
            .filter(|(id, _)| map.integrality(*id) == Some(core_column::Integrality::Integer))
            .count()
    }

    /// Exact violation margin `beta - max_{x in domain} g · x`, or `None` on overflow or missing
    /// box.
    pub fn margin(&self, domain: &domain::Domain) -> Option<i128> {
        let most = self.terms.iter().try_fold(0_i128, |sum, (id, g)| {
            let interval = domain.of(*id)?;
            let low = g.checked_mul(i128::from(interval.lower()))?;
            let high = g.checked_mul(i128::from(interval.upper()))?;
            sum.checked_add(low.max(high))
        })?;

        self.beta.checked_sub(most)
    }

    /// Minimum number of tightened node bounds (relative to `begin`) required to preserve a
    /// positive violation margin, or `None` if `domain` meets the row or arithmetic overflows.
    pub fn clause(&self, domain: &domain::Domain, begin: &boxes::Boxes) -> Option<usize> {
        let margin = self.margin(domain).filter(|margin| *margin > 0)?;
        let mut costs = self
            .terms
            .iter()
            .map(|(id, g)| {
                let node = domain.of(*id)?;
                let wide = begin.column(*id)?;
                let step = match *g > 0 {
                    true => i128::from(wide.upper()) - i128::from(node.upper()),
                    false => i128::from(node.lower()) - i128::from(wide.lower()),
                };
                Some((g.checked_abs()?.checked_mul(step.max(0))?, *id))
            })
            .collect::<Option<Vec<_>>>()?;
        costs.retain(|(cost, _)| *cost > 0);
        costs.sort();
        let literals = costs.len();

        let relaxed = costs
            .iter()
            .scan(margin, |left, (cost, _)| {
                *left -= *cost;
                Some(*left > 0)
            })
            .take_while(|kept| *kept)
            .count();

        Some(literals - relaxed)
    }

    /// Evaluates whether this row empties `domain` or how many column bounds it would tighten.
    pub fn verdict(&self, domain: &domain::Domain, map: &map::Map) -> Verdict {
        let Some(margin) = self.margin(domain) else {
            return Verdict::Unread;
        };
        if margin > 0 {
            return Verdict::Empties;
        }
        let slack = -margin;

        let tightened = self
            .terms
            .iter()
            .filter(|(id, g)| {
                let Some(interval) = domain.of(*id) else {
                    return false;
                };
                let width = i128::from(interval.upper()) - i128::from(interval.lower());
                let Some(g) = g.checked_abs() else {
                    return false;
                };
                match map.integrality(*id) {
                    Some(core_column::Integrality::Integer) => slack / g < width,
                    _ => g.checked_mul(width).is_some_and(|reach| slack < reach),
                }
            })
            .count();

        Verdict::Tightens(tightened as u64)
    }
}

/// Effect a shadowed [`Learned`] row would have on a node's boxes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// No point in the node box satisfies the row.
    Empties,
    /// Number of column bounds tightened by one propagation sweep of the row.
    Tightens(u64),
    /// Row could not be evaluated due to missing bounds or `i128` overflow.
    Unread,
}
