//! Per-level summary records produced by a lexicographic session.

use milp_core::certificate::proof;
use milp_core::model::value;
use milp_core::space::{self, acceptor, hold};

use crate::lex::levels;
use crate::lex::{self, component, levels as lex_levels};
use crate::{ledger, state};

/// Proof status of a finished level across all components.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Status {
    /// Every component proved that its lower bound meets its incumbent value.
    Proven,
    /// At least one component ended with an open optimality gap or stopped before proving.
    Open,
}

/// Summary of one level across all session components in the minimized sense.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Record {
    index: usize,
    value: Option<value::Value>,
    bound: Option<value::Value>,
    status: Status,
}

impl Record {
    /// Reads the combined incumbent value, dual bound, and proof status across `components`.
    pub fn read<'p, A, D, L>(
        index: usize,
        level: &lex::LevelPlan<L>,
        components: &[component::Component<'p, A, D>],
    ) -> Record
    where
        A: acceptor::Acceptor + hold::HoldLowering + space::Space,
        D: ledger::Hook<Witness = A::Witness>,
    {
        let values: Option<Vec<(value::Value, levels::Participation)>> = components
            .iter()
            .map(|component| component.value().zip(component.participation()))
            .collect();
        let bounds: Option<Vec<(value::Value, levels::Participation)>> = components
            .iter()
            .map(|component| {
                let value = component.value();
                let taking = component
                    .participation()
                    .unwrap_or(levels::Participation::Idle);
                let bound = match (component.bound(), value) {
                    (Some(proof::Proven::Bound(bound)), Some(value)) => Some(bound.min(value)),
                    (Some(proof::Proven::Bound(bound)), None) => Some(bound),
                    _ => None,
                };
                bound.map(|bound| (bound, taking))
            })
            .collect();
        let proven = components.iter().all(|component| {
            matches!(
                component.reading().closed(),
                state::Closure::Closed | state::Closure::Tied
            )
        });

        Record {
            index,
            value: values
                .and_then(|values| lex_levels::Levels::driver(level.combine(), values).combined()),
            bound: bounds
                .and_then(|bounds| lex_levels::Levels::driver(level.combine(), bounds).combined()),
            status: match proven {
                true => Status::Proven,
                false => Status::Open,
            },
        }
    }

    /// Reads a stopped level's current incumbent and proven bound while forcing [`Status::Open`].
    pub fn open<'p, A, D, L>(
        index: usize,
        level: &lex::LevelPlan<L>,
        components: &[component::Component<'p, A, D>],
    ) -> Record
    where
        A: acceptor::Acceptor + hold::HoldLowering + space::Space,
        D: ledger::Hook<Witness = A::Witness>,
    {
        Record {
            status: Status::Open,
            ..Record::read(index, level, components)
        }
    }

    /// Creates an open record with no value or bound for a level never started after a job stop.
    pub fn unread(index: usize) -> Record {
        Record {
            index,
            value: None,
            bound: None,
            status: Status::Open,
        }
    }

    /// Returns the zero-based position of this level in the session plan.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Returns the combined incumbent objective value in the minimized sense, if every component has one.
    pub fn value(&self) -> Option<value::Value> {
        self.value
    }

    /// Returns the combined lower bound in the minimized sense, if every component proved one.
    pub fn bound(&self) -> Option<value::Value> {
        self.bound
    }

    /// Returns whether this level closed with an optimality proof.
    pub fn status(&self) -> Status {
        self.status
    }

    /// Returns `true` when this level is proven, holds no value, or its bound already meets its value.
    pub fn settled(&self) -> bool {
        self.status == Status::Proven
            || match (self.value, self.bound) {
                (None, _) => true,
                (Some(value), Some(bound)) => value <= bound,
                (Some(_), None) => false,
            }
    }

    /// Updates the first open level's value after post-schedule polish while keeping its valid bound.
    pub(crate) fn replace_open(self, value: value::Value) -> Record {
        Record {
            value: Some(value),
            status: Status::Open,
            ..self
        }
    }

    /// Invalidates a strictly later level after post-schedule polish improved an earlier open level.
    pub(crate) fn invalidate(self, value: value::Value) -> Record {
        Record {
            value: Some(value),
            bound: None,
            status: Status::Open,
            ..self
        }
    }
}
