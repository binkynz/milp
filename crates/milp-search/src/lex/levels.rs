//! Combining objective values and computing hold limits across session components.
//!
//! # References
//!
//! - M. Ehrgott (2005). Multicriteria Optimization, 2nd edition. Springer, Berlin.

use milp_core::invariant;
use milp_core::model::{level, value};
use milp_core::space::{self, acceptor, hold};

use crate::ledger;
use crate::lex::{self, component};

/// Combines component values at a level and computes per-component hold limits.
#[derive(Clone, Copy, Debug)]
pub struct Levels;

impl Levels {
    /// Computes each component's hold limit from its incumbent under the plan's rule for `index`.
    ///
    /// Fails if any component lacks a value or participation reading, if `plan.rule(index)` fails,
    /// or if an [`level::Rule::Absolute`] rule is requested across multiple components.
    pub fn hold<'p, A, D, L>(
        index: usize,
        level: &lex::LevelPlan<L>,
        plan: &dyn lex::Plan<L>,
        components: &[component::Component<'p, A, D>],
    ) -> Result<Vec<value::Value>, invariant::Error>
    where
        A: acceptor::Acceptor + hold::HoldLowering + space::Space,
        D: ledger::Hook<Witness = A::Witness>,
    {
        let readings: Vec<(value::Value, Participation)> = components
            .iter()
            .map(|component| {
                component
                    .value()
                    .zip(component.participation())
                    .ok_or_else(|| invariant::Error::new(&"session::hold"))
            })
            .collect::<Result<_, _>>()?;
        // An amount over the level is one limit over the whole level, so it needs the level whole.
        let rule = plan.rule(index)?;
        if matches!(rule, level::Rule::Absolute { .. }) && components.len() > 1 {
            return Err(invariant::Error::new(&"solve::levels"));
        }

        Levels::driver(level.combine(), readings).limits(rule)
    }

    /// Builds a [`LevelDriver`] combining component `(value, participation)` readings.
    pub fn driver(
        combine: lex::Combination,
        readings: Vec<(value::Value, Participation)>,
    ) -> LevelDriver {
        let combine = match combine {
            lex::Combination::Max => Combine::Max {
                participating: readings.iter().map(|(_, taking)| *taking).collect(),
            },
            lex::Combination::Sum => Combine::Sum,
        };

        LevelDriver::new(
            ComponentSet::new(readings.into_iter().map(|(value, _)| value).collect()),
            combine,
        )
    }
}

/// Combines per-component objective values at one level and computes each component's held limit
/// under a [`level::Rule`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LevelDriver {
    set: ComponentSet,
    combine: Combine,
}

impl LevelDriver {
    /// Creates a level driver for component values `set` combined by `combine`.
    pub fn new(set: ComponentSet, combine: Combine) -> LevelDriver {
        LevelDriver { set, combine }
    }

    /// Returns the combined level objective value, or `None` when no participating value exists.
    pub fn combined(&self) -> Option<value::Value> {
        match &self.combine {
            Combine::Sum => self
                .set
                .values()
                .iter()
                .try_fold(value::Value::from(0), |acc, &v| acc.checked_add(v)),
            Combine::Max { participating } => self
                .set
                .values()
                .iter()
                .zip(participating)
                .filter(|(_, taking)| **taking == Participation::Taking)
                .map(|(value, _)| *value)
                .max()
                .or_else(|| self.set.values().iter().copied().max()),
        }
    }

    /// Computes each component's held limit under `rule`.
    ///
    /// Returns [`invariant::Error`] if `rule` cannot hold the value (e.g., negative amount or
    /// arithmetic overflow) or if `Max` has no combined value.
    pub fn limits(&self, rule: level::Rule) -> Result<Vec<value::Value>, invariant::Error> {
        let at = || invariant::Error::new(&"levels::LevelDriver::limits");
        let combined = self.combined();

        self.set
            .values()
            .iter()
            .map(|value| {
                let value = match &self.combine {
                    Combine::Max { .. } => combined.ok_or_else(at)?,
                    Combine::Sum => *value,
                };

                rule.hold(value)
            })
            .collect()
    }
}

/// Ordered per-component objective values at one level.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ComponentSet {
    values: Vec<value::Value>,
}

impl ComponentSet {
    /// Builds a component set from an ordered list of values.
    pub fn new(values: Vec<impl Into<value::Value>>) -> ComponentSet {
        ComponentSet {
            values: values.into_iter().map(Into::into).collect(),
        }
    }

    /// Returns the component values in canonical component order.
    pub fn values(&self) -> &[value::Value] {
        &self.values
    }
}

/// Rule combining component objective values into one level value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Combine {
    /// Sum of every component's value (each component holds its own loosened value).
    Sum,
    /// Maximum over participating components (every component holds the combined loosened value).
    Max {
        /// Participation flag per component in canonical order.
        participating: Vec<Participation>,
    },
}

/// Whether a component participates in a [`Combine::Max`] objective level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Participation {
    /// Component contributes to the maximum.
    Taking,
    /// Component is ignored unless all components are idle.
    Idle,
}

#[cfg(test)]
mod tests {
    use milp_core::model::{level, value};

    use crate::lex::levels;

    fn whole(values: Vec<i128>) -> Vec<value::Value> {
        values.into_iter().map(value::Value::from).collect()
    }

    fn summed(values: Vec<i128>) -> levels::LevelDriver {
        levels::LevelDriver::new(levels::ComponentSet::new(values), levels::Combine::Sum)
    }

    #[test]
    fn an_absolute_rule_adds_its_amount_to_each_component() {
        let limits = summed(vec![-7, 0, i128::from(i64::MAX)])
            .limits(level::Rule::Absolute { amount: 5 })
            .unwrap();

        assert_eq!(limits, whole(vec![-2, 5, i128::from(i64::MAX) + 5]));
    }

    #[test]
    fn an_absolute_rule_under_max_loosens_the_combined_value() {
        let driver = levels::LevelDriver::new(
            levels::ComponentSet::new(vec![3, 9, 4]),
            levels::Combine::Max {
                participating: vec![
                    levels::Participation::Taking,
                    levels::Participation::Idle,
                    levels::Participation::Taking,
                ],
            },
        );

        assert_eq!(
            driver.limits(level::Rule::Absolute { amount: 2 }).unwrap(),
            whole(vec![6, 6, 6])
        );
    }

    #[test]
    fn a_negative_or_overflowing_absolute_amount_is_refused() {
        assert!(
            summed(vec![1])
                .limits(level::Rule::Absolute { amount: -1 })
                .is_err()
        );
        assert!(
            summed(vec![i128::MAX])
                .limits(level::Rule::Absolute { amount: 1 })
                .is_err()
        );
    }

    #[test]
    fn an_absolute_amount_of_zero_holds_exactly() {
        let values = vec![-4, 0, 11];

        assert_eq!(
            summed(values.clone())
                .limits(level::Rule::Absolute { amount: 0 })
                .unwrap(),
            summed(values).limits(level::Rule::Exact).unwrap()
        );
    }
}
