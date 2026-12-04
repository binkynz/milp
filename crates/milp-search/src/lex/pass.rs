//! Lightest-first level pass dispatcher over session components.

use milp_core::certificate::proof;
use milp_core::control::{net, work};
use milp_core::invariant;
use milp_core::space::{self, acceptor, hold};

use crate::ledger;
use crate::lex::{self, component, watch};
use crate::portfolio::{self, schedule};

/// Inputs for advancing one pass across components at a session level.
pub struct Advance<'a, L> {
    /// Planned level metadata.
    pub level: &'a lex::LevelPlan<L>,
    /// Weighted portfolio schedule.
    pub schedule: schedule::Weighted,
    /// Total work share distributed proportionally across participating components.
    pub share: work::Units,
    /// Optional tie-search work allowance for the level.
    pub allowance: Option<work::Units>,
    /// Remaining past-share work allowance, or `None` when unbounded.
    pub allowed: Option<work::Units>,
    /// Whether components enter the level fresh or retry for an incumbent.
    pub entry: lex::Entry,
}

/// Aggregate work accounting and termination status from one [`Pass::advance`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassOutcome {
    /// Total work spent within component shares.
    pub spent: work::Units,
    /// Portion of [`PassOutcome::spent`] set aside by members.
    pub apart: work::Units,
    /// Set-aside work charged past every share.
    pub past: work::Units,
    /// Ranked portfolio stop cause across components.
    pub ended: portfolio::Ended,
    /// Whether any component lacking an incumbent exhausted its allotted share.
    pub starved: lex::Starved,
}

/// Executes one level pass across components lightest-first under a cooperative [`net::SafetyNet`].
#[derive(Clone, Copy, Debug)]
pub struct Pass {
    net: net::SafetyNet,
}

impl Pass {
    /// Creates a pass dispatcher observing `net`.
    pub fn new(net: net::SafetyNet) -> Pass {
        Pass { net }
    }

    /// Advances active components in ascending weight order, returning aggregate work and status.
    ///
    /// On [`lex::Entry::Fresh`] every component runs; on [`lex::Entry::Again`] only components
    /// still lacking an incumbent and not proven infeasible run. Overruns from lighter components
    /// are deducted from the remaining pool so they fall on larger shares.
    pub fn advance<'p, A, D, L, W>(
        &self,
        components: &mut [component::Component<'p, A, D>],
        request: Advance<'_, L>,
        mut watch: Option<&mut W>,
    ) -> Result<PassOutcome, invariant::Error>
    where
        A: acceptor::Acceptor + hold::HoldLowering + space::Space,
        D: ledger::Hook<Witness = A::Witness>,
        W: watch::Watch<component::Component<'p, A, D>> + lex::Observer<D>,
    {
        let mut order: Vec<usize> = (0..components.len())
            .filter(|at| match request.entry {
                lex::Entry::Fresh => true,
                lex::Entry::Again => components.get(*at).is_some_and(|component| {
                    component.incumbent().is_none()
                        && component.bound() != Some(proof::Proven::Infeasible)
                }),
            })
            .collect();
        order.sort_by_key(|at| components.get(*at).map(component::Component::lines));
        let lines: u64 = order
            .iter()
            .filter_map(|at| components.get(*at).map(component::Component::lines))
            .sum();

        let (outcome, _) = order.into_iter().try_fold(
            (
                PassOutcome {
                    spent: work::Units::new(0),
                    apart: work::Units::new(0),
                    past: work::Units::new(0),
                    ended: portfolio::Ended::Budget,
                    starved: lex::Starved::Done,
                },
                lines,
            ),
            |(outcome, left), at| {
                let Some(component) = components.get_mut(at) else {
                    return Err(invariant::Error::new(&"pass::advance"));
                };
                let (before, aside, beyond) =
                    (component.spent(), component.apart(), component.past());
                if self.net.fired() {
                    return Ok((
                        PassOutcome {
                            ended: outcome.ended.or(portfolio::Ended::Clock),
                            ..outcome
                        },
                        left,
                    ));
                }
                let allotted = request
                    .share
                    .less(outcome.spent)
                    .portion(component.lines(), left);
                component.allow_past(request.allowed.map(|allowed| allowed.less(outcome.past)));
                #[cfg(feature = "testing")]
                lex::Allotted::keep(at, request.level.level, allotted);
                if let Some(watch) = watch.as_deref_mut() {
                    watch::Watch::running(watch, at);
                }
                let ran = component.run(
                    component::RunRequest {
                        level: request.level.view(),
                        schedule: request.schedule,
                        budget: allotted,
                        allowance: request.allowance,
                        entry: request.entry,
                    },
                    watch.as_deref_mut(),
                )?;
                if let Some(watch) = watch.as_deref_mut() {
                    watch::Watch::ran(watch, at, component);
                }
                let over = component.past().less(beyond);
                let spent = component.spent().less(before).less(over);
                let set = component.apart().less(aside).less(over);
                let short = match component.incumbent().is_none() && spent >= allotted {
                    true => lex::Starved::Short,
                    false => lex::Starved::Done,
                };

                Ok((
                    PassOutcome {
                        spent: outcome.spent.add(spent),
                        apart: outcome.apart.add(set),
                        past: outcome.past.add(over),
                        ended: outcome.ended.or(ran),
                        starved: outcome.starved.or(short),
                    },
                    left.saturating_sub(component.lines()),
                ))
            },
        )?;

        Ok(outcome)
    }
}
