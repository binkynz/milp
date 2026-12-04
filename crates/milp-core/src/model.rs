//! Problem representation, canonical builder, exact objective values, and structural metadata.

pub mod builder;
pub mod column;
pub mod level;
pub mod objective;
pub mod priority;
pub mod problem;
pub mod row;
pub mod value;

pub mod annotation {
    //! Non-binding steering annotations attached to columns or rows under declared keys.

    /// Collection of steering annotations attached to columns or rows.
    ///
    /// Annotations only steer search and structure heuristics; no validity claim rests on them.
    #[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Annotations {
        entries: Vec<Entry>,
    }

    impl Annotations {
        /// Creates an annotation table from declared entries.
        pub fn new(entries: Vec<Entry>) -> Annotations {
            Annotations { entries }
        }

        /// Returns the annotation value under `key` at column or row `slot`, if present.
        pub fn get(&self, key: Key, slot: usize) -> Option<u32> {
            self.entries
                .iter()
                .find(|entry| entry.key == key)
                .and_then(|entry| entry.values.get(slot).copied().flatten())
        }

        /// Returns all entries in declaration order.
        pub fn entries(&self) -> &[Entry] {
            &self.entries
        }

        /// Returns whether `key` targets columns or rows, if declared.
        pub fn target(&self, key: Key) -> Option<Target> {
            self.entries
                .iter()
                .find(|entry| entry.key == key)
                .map(|entry| entry.target)
        }
    }

    /// One declared annotation table entry: key, target kind, and per-slot optional values.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Entry {
        key: Key,
        target: Target,
        values: Vec<Option<u32>>,
    }

    impl Entry {
        /// Creates an annotation entry for `key`, `target`, and slot-aligned `values`.
        pub fn new(key: Key, target: Target, values: Vec<Option<u32>>) -> Entry {
            Entry {
                key,
                target,
                values,
            }
        }

        /// Returns the declared annotation key.
        pub fn key(&self) -> Key {
            self.key
        }

        /// Returns whether this entry attaches to columns or rows.
        pub fn target(&self) -> Target {
            self.target
        }

        /// Returns the per-slot optional annotation values.
        pub fn values(&self) -> &[Option<u32>] {
            &self.values
        }
    }

    /// A declared annotation key.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Key(&'static str);

    impl Key {
        /// Per row, which cover set of columns it covers.
        pub const COVER_SET: Key = Key("cover.set");
        /// Per column, which entity owns it.
        pub const ENTITY_OWNER: Key = Key("entity.owner");
        /// Per row, which entity group it lies inside.
        pub const ENTITY_GROUP: Key = Key("entity.group");

        /// All declared annotation keys in canonical order.
        pub const ALL: [Key; 3] = [Key::COVER_SET, Key::ENTITY_OWNER, Key::ENTITY_GROUP];

        /// Returns the canonical dot-separated key name.
        pub fn name(self) -> &'static str {
            self.0
        }

        /// Looks up a declared key by name, returning `None` for undeclared names.
        pub fn named(name: &str) -> Option<Key> {
            Key::ALL.into_iter().find(|key| key.0 == name)
        }
    }

    /// Whether an annotation entry attaches to columns or to rows.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Target {
        /// Values are indexed by column slot.
        Columns,
        /// Values are indexed by row slot.
        Rows,
    }
}

pub mod ids {
    //! Mapping from problem identifiers to LP engine identifiers recorded during lowering.

    use std::fmt;

    use crate::model::{column, objective, row};

    /// Mapping from [`column::Id`], [`row::Id`], and [`objective::Id`] to their `simplex` engine ids.
    ///
    /// Rows held out of an engine carry `None` until loaded; rebuilt engines renumber remaining rows
    /// via [`EngineIds::renumbered`].
    #[derive(Clone, Default, PartialEq, Eq, Hash)]
    pub struct EngineIds {
        columns: Vec<milp_simplex::column::Id>,
        rows: Vec<Option<milp_simplex::row::Id>>,
        objectives: Vec<milp_simplex::objective::Id>,
    }

    impl EngineIds {
        pub(crate) fn new(
            columns: Vec<milp_simplex::column::Id>,
            rows: Vec<Option<milp_simplex::row::Id>>,
            objectives: Vec<milp_simplex::objective::Id>,
        ) -> EngineIds {
            EngineIds {
                columns,
                rows,
                objectives,
            }
        }

        /// Returns a copy with each problem row's engine id replaced by `row(id, current)`.
        pub fn renumbered(
            &self,
            row: impl Fn(row::Id, Option<milp_simplex::row::Id>) -> Option<milp_simplex::row::Id>,
        ) -> EngineIds {
            EngineIds {
                columns: self.columns.clone(),
                rows: (0_u32..)
                    .zip(&self.rows)
                    .map(|(slot, id)| row(row::Id::new(slot), *id))
                    .collect(),
                objectives: self.objectives.clone(),
            }
        }

        /// Returns the engine column id for problem column `id`.
        pub fn column(&self, id: column::Id) -> Option<milp_simplex::column::Id> {
            self.columns.get(id.slot()).copied()
        }

        /// Returns the engine row id for problem row `id`, or `None` if held out.
        pub fn row(&self, id: row::Id) -> Option<milp_simplex::row::Id> {
            self.rows.get(id.slot()).copied().flatten()
        }

        /// Returns the engine objective id for problem objective `id`.
        pub fn objective(&self, id: objective::Id) -> Option<milp_simplex::objective::Id> {
            self.objectives.get(id.slot()).copied()
        }

        /// Returns all engine column ids in problem column order.
        pub fn columns(&self) -> &[milp_simplex::column::Id] {
            &self.columns
        }
    }

    // Written as it was before a row could be held out, a held row as `None` among the ids, so the
    // written form of ids with none held, which digests pin, is what it was.
    impl fmt::Debug for EngineIds {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            let rows: Vec<&dyn fmt::Debug> = self
                .rows
                .iter()
                .map(|id| match id {
                    Some(id) => id as &dyn fmt::Debug,
                    None => &None::<milp_simplex::row::Id> as &dyn fmt::Debug,
                })
                .collect();

            f.debug_struct("EngineIds")
                .field("columns", &self.columns)
                .field("rows", &rows)
                .field("objectives", &self.objectives)
                .finish()
        }
    }
}

pub mod indicator {
    //! Indicator constraints paired with the big-M linear rows that state them.
    //!
    //! # References
    //!
    //! - P. Bonami, A. Lodi, A. Tramontani, S. Wiese (2015). On mathematical programming with indicator constraints. Mathematical Programming 151(1):191-223.

    use crate::model::{column, row};

    /// Record of an indicator implication `literal == 1 => forced <= 0` paired with its big-M row
    /// `forced + U * literal <= U`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Indicator {
        literal: column::Id,
        forced: column::Id,
        row: row::Id,
    }

    impl Indicator {
        /// Creates an indicator record for `literal`, `forced`, and the stating `row`.
        pub fn new(literal: column::Id, forced: column::Id, row: row::Id) -> Indicator {
            Indicator {
                literal,
                forced,
                row,
            }
        }

        /// Returns the binary indicator column.
        pub fn literal(&self) -> column::Id {
            self.literal
        }

        /// Returns the column forced to at most zero when `literal == 1`.
        pub fn forced(&self) -> column::Id {
            self.forced
        }

        /// Returns the row stating `forced + U * literal <= U`.
        pub fn row(&self) -> row::Id {
            self.row
        }
    }

    /// Collection of a problem's indicator records in insertion order.
    #[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Indicators {
        records: Vec<Indicator>,
    }

    impl Indicators {
        /// Creates an indicator collection from records in insertion order.
        pub fn new(records: Vec<Indicator>) -> Indicators {
            Indicators { records }
        }

        /// Returns all indicator records.
        pub fn records(&self) -> &[Indicator] {
            &self.records
        }
    }
}

pub mod key {
    //! Opaque caller keys for columns and rows preserved across problem reductions.

    use std::collections::BTreeMap;

    use crate::model::{column, row};

    /// An opaque caller-assigned identifier for a column or row; never read by solver decisions.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Key(u64);

    impl Key {
        /// Wraps a raw caller key.
        pub fn new(key: u64) -> Key {
            Key(key)
        }

        /// Returns the raw `u64` key value.
        pub fn get(self) -> u64 {
            self.0
        }
    }

    /// Optional caller [`Key`] per column and per row in canonical id order.
    #[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Keys {
        columns: Vec<Option<Key>>,
        rows: Vec<Option<Key>>,
    }

    impl Keys {
        /// Creates a key table aligned with column and row identifiers.
        pub fn new(columns: Vec<Option<Key>>, rows: Vec<Option<Key>>) -> Keys {
            Keys { columns, rows }
        }

        /// Returns the key attached to column `id`, if any.
        pub fn column(&self, id: column::Id) -> Option<Key> {
            self.columns.get(id.slot()).copied().flatten()
        }

        /// Returns the key attached to row `id`, if any.
        pub fn row(&self, id: row::Id) -> Option<Key> {
            self.rows.get(id.slot()).copied().flatten()
        }

        /// Returns the full slice of column keys in column id order.
        pub fn columns(&self) -> &[Option<Key>] {
            &self.columns
        }

        /// Returns the full slice of row keys in row id order.
        pub fn rows(&self) -> &[Option<Key>] {
            &self.rows
        }

        /// Returns `true` when either empty or matching `columns` and `rows` lengths exactly.
        pub fn fits(&self, columns: usize, rows: usize) -> bool {
            self.is_empty() || (self.columns.len() == columns && self.rows.len() == rows)
        }

        /// Returns `true` when no column or row keys are stored.
        pub fn is_empty(&self) -> bool {
            self.columns.is_empty() && self.rows.is_empty()
        }

        /// Returns a copy retaining only keys that occur exactly once among columns or among rows.
        pub fn unique(&self) -> Keys {
            Keys {
                columns: Keys::once(&self.columns),
                rows: Keys::once(&self.rows),
            }
        }

        fn once(keys: &[Option<Key>]) -> Vec<Option<Key>> {
            let mut seen: BTreeMap<Key, u32> = BTreeMap::new();
            for listed in keys.iter().flatten() {
                let count = seen.entry(*listed).or_insert(0);
                *count = count.saturating_add(1);
            }

            keys.iter()
                .map(|listed| listed.filter(|listed| seen.get(listed).copied() == Some(1)))
                .collect()
        }
    }
}

pub mod labelled {
    //! A problem paired with one opaque caller label per column and per row.

    use crate::model::{column, problem, row};

    /// A [`problem::MipProblem`] paired with one caller-owned label per column and per row.
    ///
    /// Labels are never inspected by solver decisions or claims.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Labelled<C, R> {
        problem: problem::MipProblem,
        columns: Vec<C>,
        rows: Vec<R>,
    }

    impl<C, R> Labelled<C, R> {
        /// Pairs `problem` with `columns` and `rows` labels.
        ///
        /// Returns [`Error::Labels`] unless `columns.len() == problem.columns().len()` and
        /// `rows.len() == problem.rows().len()`.
        pub fn new(
            problem: problem::MipProblem,
            columns: Vec<C>,
            rows: Vec<R>,
        ) -> Result<Labelled<C, R>, Error> {
            if columns.len() != problem.columns().len() || rows.len() != problem.rows().len() {
                return Err(Error::Labels);
            }

            Ok(Labelled {
                problem,
                columns,
                rows,
            })
        }

        /// Returns the underlying MIP problem.
        pub fn problem(&self) -> &problem::MipProblem {
            &self.problem
        }

        /// Looks up the label for column `id`.
        pub fn column(&self, id: column::Id) -> Option<&C> {
            self.columns.get(id.slot())
        }

        /// Looks up the label for row `id`.
        pub fn row(&self, id: row::Id) -> Option<&R> {
            self.rows.get(id.slot())
        }

        /// Iterates over `(column::Id, &column::Column, &C)` in canonical column order.
        pub fn columns(&self) -> impl Iterator<Item = (column::Id, &column::Column, &C)> + '_ {
            self.problem
                .columns()
                .iter()
                .zip(&self.columns)
                .map(|((id, listed), label)| (id, listed, label))
        }

        /// Iterates over `(row::Id, &row::Row, &R)` in canonical row order.
        pub fn rows(&self) -> impl Iterator<Item = (row::Id, &row::Row, &R)> + '_ {
            self.problem
                .rows()
                .iter()
                .zip(&self.rows)
                .map(|((id, listed), label)| (id, listed, label))
        }
    }

    /// Errors returned when constructing a [`Labelled`] problem.
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
    pub enum Error {
        /// Column or row label count did not match the problem's columns or rows.
        #[error("the labels do not give one per column and one per row")]
        Labels,
    }
}

pub mod ratio {
    //! Reduced exact ratios in `[0, 1]` used for schedule and solver configuration.

    use std::num::NonZeroU32;

    /// An exact fraction in `[0, 1]`, reduced to lowest terms so equal ratios compare equal.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Ratio {
        numerator: u32,
        denominator: NonZeroU32,
    }

    impl Ratio {
        /// The exact ratio `0/1`.
        pub const ZERO: Ratio = Ratio {
            numerator: 0,
            denominator: NonZeroU32::MIN,
        };

        /// Constructs a reduced ratio `numerator / denominator`.
        ///
        /// Returns [`Error::ZeroDenominator`] if `denominator == 0`, or [`Error::AboveOne`] if
        /// `numerator > denominator`.
        pub fn new(numerator: u32, denominator: u32) -> Result<Ratio, Error> {
            let Some(nonzero) = NonZeroU32::new(denominator) else {
                return Err(Error::ZeroDenominator);
            };
            if numerator > denominator {
                return Err(Error::AboveOne {
                    numerator,
                    denominator,
                });
            }

            let divisor = Ratio::gcd(numerator, nonzero.get());
            let reduced = NonZeroU32::new(nonzero.get() / divisor).unwrap_or(nonzero);

            Ok(Ratio {
                numerator: numerator / divisor,
                denominator: reduced,
            })
        }

        /// Reduced numerator of the ratio.
        pub fn numerator(self) -> u32 {
            self.numerator
        }

        /// Reduced positive denominator of the ratio.
        pub fn denominator(self) -> NonZeroU32 {
            self.denominator
        }

        /// Floating-point approximation for steering only; never used for exact decisions.
        pub fn approximate(self) -> f64 {
            f64::from(self.numerator) / f64::from(self.denominator.get())
        }

        fn gcd(left: u32, right: u32) -> u32 {
            milp_exact::integer::gcd_u32(left, right).max(1)
        }
    }

    /// Errors returned when constructing a [`Ratio`].
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
    pub enum Error {
        /// The denominator was zero.
        #[error("the denominator is zero")]
        ZeroDenominator,
        /// The numerator exceeded the denominator.
        #[error("{numerator}/{denominator} is above one")]
        AboveOne {
            /// Supplied numerator.
            numerator: u32,
            /// Supplied denominator.
            denominator: u32,
        },
    }
}

pub mod tie {
    //! Deterministic tie-breaking coordinate order over bounded integer columns.

    use crate::model::column;

    /// Linear tie-breaking order comparing equal-objective points by ascending [`Coordinate`] slot
    /// (larger weighted sum wins at the first differing coordinate).
    #[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Order {
        entries: Vec<Entry>,
    }

    impl Order {
        /// Creates a tie order from weighted coordinate entries.
        pub fn new(entries: Vec<Entry>) -> Order {
            Order { entries }
        }

        /// Returns all tie-breaking entries.
        pub fn entries(&self) -> &[Entry] {
            &self.entries
        }
    }

    /// Slot index of one coordinate in a rank's tie-breaking vector.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Coordinate(u32);

    impl Coordinate {
        /// Creates a tie coordinate from its zero-based slot.
        pub fn new(slot: u32) -> Coordinate {
            Coordinate(slot)
        }

        /// Returns the coordinate's slot index.
        pub fn get(self) -> u32 {
            self.0
        }
    }

    /// One term `scale * x[column]` contributing to a tie [`Coordinate`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Entry {
        coordinate: Coordinate,
        column: column::Id,
        scale: i64,
    }

    impl Entry {
        /// Creates a tie entry contributing `scale * x[column]` to `coordinate`.
        pub fn new(coordinate: Coordinate, column: column::Id, scale: i64) -> Entry {
            Entry {
                coordinate,
                column,
                scale,
            }
        }

        /// Returns the target tie coordinate.
        pub fn coordinate(&self) -> Coordinate {
            self.coordinate
        }

        /// Returns the contributing integer column.
        pub fn column(&self) -> column::Id {
            self.column
        }

        /// Returns the integer multiplier applied to the column's value.
        pub fn scale(&self) -> i64 {
            self.scale
        }
    }
}
