//! Problem steering annotations, branching priority orders, deterministic tie-breaking orders,
//! opaque caller keys, and labelled problem wrappers.

use std::collections::BTreeMap;
use std::collections::BTreeSet;

use thiserror::Error;

use crate::domain;
use crate::problem::{self, column, constraint};

/// Collection of non-binding steering annotations attached to columns or constraints.
///
/// Annotations only steer search and structure heuristics; no validity claim rests on them.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Annotations {
    entries: Vec<AnnotationEntry>,
}

impl Annotations {
    /// Creates an annotation table from declared entries.
    pub fn new(entries: Vec<AnnotationEntry>) -> Annotations {
        Annotations { entries }
    }

    /// Returns the annotation value under `key` at column or constraint `slot`, if present.
    pub fn get(&self, key: AnnotationKey, slot: usize) -> Option<u32> {
        self.entries
            .iter()
            .find(|entry| entry.key == key)
            .and_then(|entry| entry.values.get(slot).copied().flatten())
    }

    /// Returns all entries in declaration order.
    pub fn entries(&self) -> &[AnnotationEntry] {
        &self.entries
    }

    /// Returns whether `key` targets columns or constraints, if declared.
    pub fn target(&self, key: AnnotationKey) -> Option<AnnotationTarget> {
        self.entries
            .iter()
            .find(|entry| entry.key == key)
            .map(|entry| entry.target)
    }
}

/// One declared annotation table entry: key, target kind, and per-slot optional values.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AnnotationEntry {
    key: AnnotationKey,
    target: AnnotationTarget,
    values: Vec<Option<u32>>,
}

impl AnnotationEntry {
    /// Creates an annotation entry for `key`, `target`, and slot-aligned `values`.
    pub fn new(
        key: AnnotationKey,
        target: AnnotationTarget,
        values: Vec<Option<u32>>,
    ) -> AnnotationEntry {
        AnnotationEntry {
            key,
            target,
            values,
        }
    }

    /// Returns the declared annotation key.
    pub const fn key(&self) -> AnnotationKey {
        self.key
    }

    /// Returns whether this entry attaches to columns or constraints.
    pub const fn target(&self) -> AnnotationTarget {
        self.target
    }

    /// Returns the per-slot optional annotation values.
    pub fn values(&self) -> &[Option<u32>] {
        &self.values
    }
}

/// A declared steering annotation key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AnnotationKey(&'static str);

impl AnnotationKey {
    /// Per constraint, which cover set of columns it covers.
    pub const COVER_SET: AnnotationKey = AnnotationKey("cover.set");
    /// Per column, which entity owns it.
    pub const ENTITY_OWNER: AnnotationKey = AnnotationKey("entity.owner");
    /// Per constraint, which entity group it lies inside.
    pub const ENTITY_GROUP: AnnotationKey = AnnotationKey("entity.group");

    /// All declared annotation keys in canonical order.
    pub const ALL: [AnnotationKey; 3] = [
        AnnotationKey::COVER_SET,
        AnnotationKey::ENTITY_OWNER,
        AnnotationKey::ENTITY_GROUP,
    ];

    /// Returns the canonical dot-separated key name.
    pub const fn name(self) -> &'static str {
        self.0
    }

    /// Looks up a declared key by name, returning `None` for undeclared names.
    pub fn named(name: &str) -> Option<AnnotationKey> {
        AnnotationKey::ALL.into_iter().find(|key| key.0 == name)
    }
}

/// Whether an annotation entry attaches to columns or to constraints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AnnotationTarget {
    /// Values are indexed by column slot.
    Columns,
    /// Values are indexed by constraint slot.
    Constraints,
}

/// Per-column branching priority classes (lower class branched first) plus optional indicator
/// priority class.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PriorityOrder {
    classes: Vec<Option<PriorityClass>>,
    ranked: Vec<PriorityClass>,
    indicators: Option<PriorityClass>,
}

impl PriorityOrder {
    /// Creates a priority order from per-column `classes` and optional `indicators` class.
    pub fn new(
        classes: Vec<Option<PriorityClass>>,
        indicators: Option<PriorityClass>,
    ) -> PriorityOrder {
        let ranked = classes
            .iter()
            .flatten()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        PriorityOrder {
            classes,
            ranked,
            indicators,
        }
    }

    /// Returns the priority class of `column`, if assigned.
    pub fn class(&self, column: column::Id) -> Option<PriorityClass> {
        self.classes.get(column.slot()).copied().flatten()
    }

    /// Returns the full slice of per-column priority classes in column id order.
    pub fn classes(&self) -> &[Option<PriorityClass>] {
        &self.classes
    }

    /// Returns all distinct assigned classes in ascending priority order.
    pub fn ranked(&self) -> &[PriorityClass] {
        &self.ranked
    }

    /// Returns the class before which active indicator literals are branched, if any.
    pub const fn indicators(&self) -> Option<PriorityClass> {
        self.indicators
    }
}

/// A branching priority class; lower rank values are branched on earlier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PriorityClass(u32);

impl PriorityClass {
    /// Creates a priority class with rank `rank`.
    pub const fn new(rank: u32) -> PriorityClass {
        PriorityClass(rank)
    }

    /// Returns the numeric class rank.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Structural branching priority inference over columns, constraints, and steering annotations.
#[derive(Clone, Copy, Debug)]
pub struct PriorityPattern<'p> {
    columns: &'p [column::Column],
    constraints: &'p [constraint::Constraint],
    annotations: &'p Annotations,
}

impl<'p> PriorityPattern<'p> {
    const HEAD: u32 = 0;
    const COVERING: u32 = 1;
    const OWNED: u32 = 2;

    /// Creates a pattern reader over `columns`, `constraints`, and `annotations`.
    pub fn new(
        columns: &'p [column::Column],
        constraints: &'p [constraint::Constraint],
        annotations: &'p Annotations,
    ) -> PriorityPattern<'p> {
        PriorityPattern {
            columns,
            constraints,
            annotations,
        }
    }

    /// Infers a branching [`PriorityOrder`] from linear/indicator patterns and annotations,
    /// returning an empty order when no annotations are present.
    pub fn order(&self) -> PriorityOrder {
        if self.annotations.entries().is_empty() {
            return PriorityOrder::default();
        }
        let covering = |slot: usize| {
            self.annotations.target(AnnotationKey::COVER_SET) == Some(AnnotationTarget::Constraints)
                && self
                    .annotations
                    .get(AnnotationKey::COVER_SET, slot)
                    .is_some()
        };
        let owned = |slot: usize| {
            self.annotations.target(AnnotationKey::ENTITY_OWNER) == Some(AnnotationTarget::Columns)
                && self
                    .annotations
                    .get(AnnotationKey::ENTITY_OWNER, slot)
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
        let covering_flags = flagged(
            &mut self
                .constraints
                .iter()
                .enumerate()
                .filter(|(slot, _)| covering(*slot))
                .filter_map(|(_, c)| c.as_linear())
                .flat_map(|lin| lin.terms().iter().map(|(id, _)| *id)),
        );
        let covered = flagged(
            &mut self
                .constraints
                .iter()
                .filter_map(|c| c.as_linear())
                .filter(|lin| self.choice(lin))
                .filter(|lin| lin.terms().iter().any(|(id, _)| holds(&covering_flags, id)))
                .flat_map(|lin| lin.terms().iter().map(|(id, _)| *id))
                .chain(
                    (0..width)
                        .filter(|slot| covering_flags.get(*slot).copied() == Some(true))
                        .filter_map(|slot| Some(column::Id::new(u32::try_from(slot).ok()?))),
                ),
        );
        let heads = flagged(&mut self.constraints.iter().filter_map(|c| self.head(c)));
        let classes: Vec<Option<PriorityClass>> = self
            .columns
            .iter()
            .enumerate()
            .map(|(slot, listed)| {
                let id = column::Id::new(u32::try_from(slot).ok()?);
                let integer = listed.integrality() == column::Integrality::Integer;
                let rank = match () {
                    _ if owned(slot) => PriorityPattern::OWNED,
                    _ if integer && holds(&covered, &id) => PriorityPattern::COVERING,
                    _ if holds(&heads, &id) => PriorityPattern::HEAD,
                    _ => return None,
                };
                Some(PriorityClass::new(rank))
            })
            .collect();
        let indicators = (self.annotations.target(AnnotationKey::ENTITY_OWNER)
            == Some(AnnotationTarget::Columns))
        .then_some(PriorityClass::new(PriorityPattern::OWNED));

        PriorityOrder::new(classes, indicators)
    }

    fn choice(&self, listed: &constraint::LinearConstraint) -> bool {
        listed.range() == domain::Range::Equal(1)
            && listed.terms().len() >= 2
            && listed.terms().iter().all(|(id, value)| {
                *value == 1
                    && self
                        .columns
                        .get(id.slot())
                        .is_some_and(column::Column::is_binary)
            })
    }

    fn head(&self, c: &constraint::Constraint) -> Option<column::Id> {
        if let Some(ind) = c.as_indicator() {
            return Some(ind.literal());
        }
        let listed = c.as_linear()?;
        let sign: i64 = match listed.range() {
            domain::Range::AtMost(0) => 1,
            domain::Range::AtLeast(0) => -1,
            _ => return None,
        };
        let terms: Vec<(column::Id, i64)> = listed
            .terms()
            .iter()
            .map(|(id, value)| (*id, value.saturating_mul(sign)))
            .collect();
        let col = |id: &column::Id| self.columns.get(id.slot());
        let integer = |id: &column::Id| {
            col(id).is_some_and(|listed| listed.integrality() == column::Integrality::Integer)
        };
        let bound = match terms.as_slice() {
            [(first, a), (second, c)] | [(second, c), (first, a)] if *a > 0 && *c < 0 => {
                Some((first, second))
            }
            _ => None,
        };
        if let Some((bounded, head)) = bound {
            let binary = col(head).is_some_and(column::Column::is_binary);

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
                    && col(id).is_some_and(|listed| listed.bounds().lower() >= 0)
            });

        (covers && col(head).is_some_and(column::Column::is_binary)).then_some(*head)
    }
}

/// An opaque caller-assigned identifier for a column or constraint; never read by solver
/// decisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CallerKey(u64);

impl CallerKey {
    /// Wraps a raw caller key.
    pub const fn new(key: u64) -> CallerKey {
        CallerKey(key)
    }

    /// Returns the raw `u64` key value.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Optional caller [`CallerKey`] per column and per constraint in canonical id order.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Keys {
    columns: Vec<Option<CallerKey>>,
    constraints: Vec<Option<CallerKey>>,
}

impl Keys {
    /// Creates a key table aligned with column and constraint identifiers.
    pub fn new(columns: Vec<Option<CallerKey>>, constraints: Vec<Option<CallerKey>>) -> Keys {
        Keys {
            columns,
            constraints,
        }
    }

    /// Returns the key attached to column `id`, if any.
    pub fn column(&self, id: column::Id) -> Option<CallerKey> {
        self.columns.get(id.slot()).copied().flatten()
    }

    /// Returns the key attached to constraint `id`, if any.
    pub fn constraint(&self, id: constraint::Id) -> Option<CallerKey> {
        self.constraints.get(id.slot()).copied().flatten()
    }

    /// Returns the full slice of column keys in column id order.
    pub fn columns(&self) -> &[Option<CallerKey>] {
        &self.columns
    }

    /// Returns the full slice of constraint keys in constraint id order.
    pub fn constraints(&self) -> &[Option<CallerKey>] {
        &self.constraints
    }

    /// Returns `true` when either empty or matching `columns` and `constraints` lengths exactly.
    pub fn fits(&self, columns: usize, constraints: usize) -> bool {
        self.is_empty() || (self.columns.len() == columns && self.constraints.len() == constraints)
    }

    /// Returns `true` when no column or constraint keys are stored.
    pub fn is_empty(&self) -> bool {
        self.columns.is_empty() && self.constraints.is_empty()
    }

    /// Returns a copy retaining only keys that occur exactly once among columns or among
    /// constraints.
    pub fn unique(&self) -> Keys {
        Keys {
            columns: Keys::once(&self.columns),
            constraints: Keys::once(&self.constraints),
        }
    }

    fn once(keys: &[Option<CallerKey>]) -> Vec<Option<CallerKey>> {
        let mut seen: BTreeMap<CallerKey, u32> = BTreeMap::new();
        for listed in keys.iter().flatten() {
            let count = seen.entry(*listed).or_insert(0);
            *count = count.saturating_add(1);
        }

        keys.iter()
            .map(|listed| listed.filter(|listed| seen.get(listed).copied() == Some(1)))
            .collect()
    }
}

/// A [`problem::Problem`] paired with one caller-owned label per column and per constraint.
///
/// Labels are never inspected by solver decisions or claims.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Labelled<C, R> {
    problem: problem::Problem,
    columns: Vec<C>,
    constraints: Vec<R>,
}

impl<C, R> Labelled<C, R> {
    /// Pairs `problem` with `columns` and `constraints` labels.
    ///
    /// Returns [`LabelError::Labels`] unless `columns.len() == problem.columns().len()` and
    /// `constraints.len() == problem.constraints().len()`.
    pub fn new(
        problem: problem::Problem,
        columns: Vec<C>,
        constraints: Vec<R>,
    ) -> Result<Labelled<C, R>, LabelError> {
        if columns.len() != problem.columns().len()
            || constraints.len() != problem.constraints().len()
        {
            return Err(LabelError::Labels);
        }

        Ok(Labelled {
            problem,
            columns,
            constraints,
        })
    }

    /// Returns the underlying problem.
    pub const fn problem(&self) -> &problem::Problem {
        &self.problem
    }

    /// Consumes this labelled problem, returning `(problem, columns, constraints)`.
    pub fn into_parts(self) -> (problem::Problem, Vec<C>, Vec<R>) {
        (self.problem, self.columns, self.constraints)
    }

    /// Looks up the label for column `id`.
    pub fn column(&self, id: column::Id) -> Option<&C> {
        self.columns.get(id.slot())
    }

    /// Looks up the label for constraint `id`.
    pub fn constraint(&self, id: constraint::Id) -> Option<&R> {
        self.constraints.get(id.slot())
    }

    /// Iterates over `(column::Id, &column::Column, &C)` in canonical column order.
    pub fn columns(&self) -> impl Iterator<Item = (column::Id, &column::Column, &C)> + '_ {
        self.problem
            .columns()
            .iter()
            .zip(&self.columns)
            .map(|((id, listed), label)| (id, listed, label))
    }

    /// Iterates over `(constraint::Id, &constraint::Constraint, &R)` in canonical constraint order.
    pub fn constraints(
        &self,
    ) -> impl Iterator<Item = (constraint::Id, &constraint::Constraint, &R)> + '_ {
        self.problem
            .constraints()
            .iter()
            .zip(&self.constraints)
            .map(|((id, listed), label)| (id, listed, label))
    }
}

/// Errors returned when constructing a [`Labelled`] problem.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum LabelError {
    /// Column or constraint label count did not match the problem's columns or constraints.
    #[error("the labels do not give one per column and one per constraint")]
    Labels,
}

/// Linear tie-breaking order comparing equal-objective points by ascending [`TieCoordinate`] slot
/// (larger weighted sum wins at the first differing coordinate).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TieOrder {
    entries: Vec<TieEntry>,
}

impl TieOrder {
    /// Creates a tie order from weighted coordinate entries.
    pub fn new(entries: Vec<TieEntry>) -> TieOrder {
        TieOrder { entries }
    }

    /// Returns all tie-breaking entries.
    pub fn entries(&self) -> &[TieEntry] {
        &self.entries
    }
}

/// Slot index of one coordinate in a rank's tie-breaking vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TieCoordinate(u32);

impl TieCoordinate {
    /// Creates a tie coordinate from its zero-based slot.
    pub const fn new(slot: u32) -> TieCoordinate {
        TieCoordinate(slot)
    }

    /// Returns the coordinate's slot index.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// One term `scale * x[column]` contributing to a [`TieCoordinate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TieEntry {
    coordinate: TieCoordinate,
    column: column::Id,
    scale: i64,
}

impl TieEntry {
    /// Creates a tie entry contributing `scale * x[column]` to `coordinate`.
    pub const fn new(coordinate: TieCoordinate, column: column::Id, scale: i64) -> TieEntry {
        TieEntry {
            coordinate,
            column,
            scale,
        }
    }

    /// Returns the target tie coordinate.
    pub const fn coordinate(&self) -> TieCoordinate {
        self.coordinate
    }

    /// Returns the contributing integer column.
    pub const fn column(&self) -> column::Id {
        self.column
    }

    /// Returns the integer multiplier applied to the column's value.
    pub const fn scale(&self) -> i64 {
        self.scale
    }
}
