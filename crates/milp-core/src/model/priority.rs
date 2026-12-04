//! Branching priority classes and pattern-based priority inference from rows and annotations.

use std::collections::BTreeSet;

use milp_simplex::row as engine_row;

use crate::model::{annotation, column, row};

/// Per-column branching priority classes (lower class branched first) plus optional indicator
/// priority class.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Order {
    classes: Vec<Option<Class>>,
    ranked: Vec<Class>,
    indicators: Option<Class>,
}

impl Order {
    /// Creates a priority order from per-column `classes` and optional `indicators` class.
    pub fn new(classes: Vec<Option<Class>>, indicators: Option<Class>) -> Order {
        let ranked = classes
            .iter()
            .flatten()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        Order {
            classes,
            ranked,
            indicators,
        }
    }

    /// Returns the priority class of `column`, if assigned.
    pub fn class(&self, column: column::Id) -> Option<Class> {
        self.classes.get(column.slot()).copied().flatten()
    }

    /// Returns the full slice of per-column priority classes in column id order.
    pub fn classes(&self) -> &[Option<Class>] {
        &self.classes
    }

    /// Returns all distinct assigned classes in ascending priority order.
    pub fn ranked(&self) -> &[Class] {
        &self.ranked
    }

    /// Returns the class before which active indicator literals are branched, if any.
    pub fn indicators(&self) -> Option<Class> {
        self.indicators
    }
}

/// A branching priority class; lower rank values are branched on earlier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Class(u32);

impl Class {
    /// Creates a priority class with rank `rank`.
    pub fn new(rank: u32) -> Class {
        Class(rank)
    }

    /// Returns the numeric class rank.
    pub fn get(self) -> u32 {
        self.0
    }
}

/// Structural branching priority inference over columns, rows, and steering annotations.
#[derive(Clone, Copy, Debug)]
pub struct Pattern<'p> {
    columns: &'p [column::Column],
    rows: &'p [row::Row],
    annotations: &'p annotation::Annotations,
}

impl<'p> Pattern<'p> {
    const HEAD: u32 = 0;
    const COVERING: u32 = 1;
    const OWNED: u32 = 2;

    /// Creates a pattern reader over `columns`, `rows`, and `annotations`.
    pub fn new(
        columns: &'p [column::Column],
        rows: &'p [row::Row],
        annotations: &'p annotation::Annotations,
    ) -> Pattern<'p> {
        Pattern {
            columns,
            rows,
            annotations,
        }
    }

    /// Infers a branching [`Order`] from row patterns and annotations, returning an empty order
    /// when no annotations are present.
    pub fn order(&self) -> Order {
        if self.annotations.entries().is_empty() {
            return Order::default();
        }
        let covering = |slot: usize| {
            self.annotations.target(annotation::Key::COVER_SET) == Some(annotation::Target::Rows)
                && self
                    .annotations
                    .get(annotation::Key::COVER_SET, slot)
                    .is_some()
        };
        let owned = |slot: usize| {
            self.annotations.target(annotation::Key::ENTITY_OWNER)
                == Some(annotation::Target::Columns)
                && self
                    .annotations
                    .get(annotation::Key::ENTITY_OWNER, slot)
                    .is_some()
        };
        let width = self.columns.len();
        let flagged = |ids: &mut dyn Iterator<Item = column::Id>| {
            ids.fold(vec![false; width], |mut flags, id| {
                if let Some(flag) = flags.get_mut(id.slot()) {
                    *flag = true;
                }
                flags
            })
        };
        let holds = |flags: &[bool], id: &column::Id| flags.get(id.slot()).copied() == Some(true);
        let covering = flagged(
            &mut self
                .rows
                .iter()
                .enumerate()
                .filter(|(slot, _)| covering(*slot))
                .flat_map(|(_, listed)| listed.terms().iter().map(|(id, _)| *id)),
        );
        let covered = flagged(
            &mut self
                .rows
                .iter()
                .filter(|listed| self.choice(listed))
                .filter(|listed| listed.terms().iter().any(|(id, _)| holds(&covering, id)))
                .flat_map(|listed| listed.terms().iter().map(|(id, _)| *id))
                .chain(
                    (0..width)
                        .filter(|slot| covering.get(*slot).copied() == Some(true))
                        .filter_map(|slot| Some(column::Id::new(u32::try_from(slot).ok()?))),
                ),
        );
        let heads = flagged(&mut self.rows.iter().filter_map(|listed| self.head(listed)));
        let classes: Vec<Option<Class>> = self
            .columns
            .iter()
            .enumerate()
            .map(|(slot, listed)| {
                let id = column::Id::new(u32::try_from(slot).ok()?);
                let integer = listed.integrality() == column::Integrality::Integer;
                let rank = match () {
                    _ if owned(slot) => Pattern::OWNED,
                    _ if integer && holds(&covered, &id) => Pattern::COVERING,
                    _ if holds(&heads, &id) => Pattern::HEAD,
                    _ => return None,
                };
                Some(Class::new(rank))
            })
            .collect();
        let indicators = (self.annotations.target(annotation::Key::ENTITY_OWNER)
            == Some(annotation::Target::Columns))
        .then_some(Class::new(Pattern::OWNED));

        Order::new(classes, indicators)
    }

    fn choice(&self, listed: &row::Row) -> bool {
        listed.range() == engine_row::Range::Equal(1)
            && listed.terms().len() >= 2
            && listed.terms().iter().all(|(id, value)| {
                *value == 1 && self.columns.get(id.slot()).is_some_and(Pattern::binary)
            })
    }

    fn binary(listed: &column::Column) -> bool {
        listed.integrality() == column::Integrality::Integer
            && listed.bounds().lower() == 0
            && listed.bounds().upper() == 1
    }

    fn head(&self, listed: &row::Row) -> Option<column::Id> {
        let sign: i64 = match listed.range() {
            engine_row::Range::AtMost(0) => 1,
            engine_row::Range::AtLeast(0) => -1,
            _ => return None,
        };
        let terms: Vec<(column::Id, i64)> = listed
            .terms()
            .iter()
            .map(|(id, value)| (*id, value.saturating_mul(sign)))
            .collect();
        let column = |id: &column::Id| self.columns.get(id.slot());
        let integer = |id: &column::Id| {
            column(id).is_some_and(|listed| listed.integrality() == column::Integrality::Integer)
        };
        let bound = match terms.as_slice() {
            [(first, a), (second, c)] | [(second, c), (first, a)] if *a > 0 && *c < 0 => {
                Some((first, second))
            }
            _ => None,
        };
        if let Some((bounded, head)) = bound {
            let binary = column(head).is_some_and(Pattern::binary);

            return (binary && integer(bounded)).then_some(*head);
        }

        let positive: Vec<&(column::Id, i64)> =
            terms.iter().filter(|(_, value)| *value > 0).collect();
        let [(head, weight)] = positive.as_slice() else {
            return None;
        };
        let members = terms.iter().filter(|(id, _)| id != head);
        let covers = terms.len() >= 2
            && members.clone().all(|(id, value)| {
                value.saturating_neg() >= *weight
                    && integer(id)
                    && column(id).is_some_and(|listed| listed.bounds().lower() >= 0)
            });

        (covers && column(head).is_some_and(Pattern::binary)).then_some(*head)
    }
}
