//! Unscaled, exact problem statement emitted at the head of a certificate file.

use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero as _;

use milp_core::certificate;
use milp_core::model::{column, level, problem};
use milp_simplex::row as engine_row;

use crate::certificate as cert;

/// Exact unscaled problem statement with numbered column-bound, row, and hold constraints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    names: Vec<String>,
    integer: Vec<usize>,
    sense: cert::Direction,
    objective: Vec<(usize, BigRational)>,
    constant: BigRational,
    constraints: Vec<constraint::Constraint>,
    bounds: usize,
    columns: Vec<Sided>,
    rows: Vec<Option<cert::Row>>,
    holds: Vec<Hold>,
}

/// Recorded hold line: `(level, constraint_line, rhs, optional_replaced_row_index)`.
pub type Hold = (level::Id, certificate::Line, BigRational, Option<usize>);

/// Finite `(lower, upper)` bound line entries for a single column.
pub type Sided = (
    Option<(certificate::Line, BigRational)>,
    Option<(certificate::Line, BigRational)>,
);

impl Problem {
    /// Constructs a stated problem directly from pre-built metadata, constraints, and column/row tables.
    pub fn new(
        (names, integer): (Vec<String>, Vec<usize>),
        (sense, objective, constant): (cert::Direction, Vec<(usize, BigRational)>, BigRational),
        (constraints, bounds): (Vec<constraint::Constraint>, usize),
        (columns, rows): (Vec<Sided>, Vec<Option<cert::Row>>),
    ) -> Problem {
        Problem {
            names,
            integer,
            sense,
            objective,
            constant,
            constraints,
            bounds,
            columns,
            rows,
            holds: Vec::new(),
        }
    }

    /// Builds a minimised certificate problem statement for `level` of `mip` with earlier `held` limits.
    pub fn of(
        mip: &problem::MipProblem,
        level: level::Id,
        held: &[(level::Id, i128)],
    ) -> Option<Problem> {
        Problem::styled(mip, level, held, cert::Direction::Minimise, &[])
    }

    /// Builds a certificate problem statement for `level` with explicit objective `sense` and optional `custom_names`.
    pub fn styled(
        mip: &problem::MipProblem,
        level: level::Id,
        held: &[(level::Id, i128)],
        sense: cert::Direction,
        custom_names: &[Option<String>],
    ) -> Option<Problem> {
        let whole = |value: i64| BigRational::from_integer(BigInt::from(value));
        let mut used: BTreeSet<String> = custom_names
            .iter()
            .filter_map(|name| name.as_ref().cloned())
            .collect();
        let mut names = Vec::with_capacity(mip.columns().len());
        for (id, _) in mip.columns().iter() {
            let slot = id.slot();
            if let Some(Some(explicit)) = custom_names.get(slot) {
                names.push(explicit.clone());
                continue;
            }
            let mut candidate = format!("x{slot}");
            if used.contains(&candidate) {
                candidate = format!("_x{slot}");
                let mut suffix = 1_u64;
                while used.contains(&candidate) {
                    candidate = format!("_x{slot}_{suffix}");
                    suffix = suffix.saturating_add(1);
                }
            }
            used.insert(candidate.clone());
            names.push(candidate);
        }
        let integer: Vec<usize> = mip
            .columns()
            .iter()
            .filter(|(_, listed)| listed.integrality() == column::Integrality::Integer)
            .map(|(id, _)| id.slot())
            .collect();
        let mut constraints = Vec::new();
        let mut columns = Vec::with_capacity(names.len());
        for (id, listed) in mip.columns().iter() {
            let column = id.slot();
            let mut stated = |side: column::Side, sense: cert::Sense, tag: &str| {
                side.finite().map(|value| {
                    let at = certificate::Line::new(constraints.len() as u64);
                    constraints.push(constraint::Constraint::new(
                        format!("B{column}{tag}"),
                        sense,
                        whole(value),
                        Some(vec![(column, BigRational::from_integer(1.into()))]),
                    ));
                    (at, whole(value))
                })
            };
            let lower = stated(listed.lower(), cert::Sense::AtLeast, "L");
            let upper = stated(listed.upper(), cert::Sense::AtMost, "U");
            columns.push((lower, upper));
        }
        let bounds = constraints.len();
        let terms = |listed: &[(milp_core::model::column::Id, i64)]| -> Vec<(usize, BigRational)> {
            listed
                .iter()
                .filter(|(_, value)| *value != 0)
                .map(|(id, value)| (id.slot(), whole(*value)))
                .collect()
        };
        let mut rows = Vec::with_capacity(mip.rows().len());
        let mut holds = Vec::with_capacity(held.len());
        for (id, listed) in mip.rows().iter() {
            let terms = terms(listed.terms());
            let index = id.slot();
            let mut stated = |value: i64, sense: cert::Sense, tag: &str| {
                let at = certificate::Line::new(constraints.len() as u64);
                constraints.push(constraint::Constraint::new(
                    format!("R{index}{tag}"),
                    sense,
                    whole(value),
                    Some(terms.clone()),
                ));
                (at, whole(value))
            };
            let (lower, upper) = match listed.range() {
                engine_row::Range::Equal(value) => {
                    let equal = stated(value, cert::Sense::Equal, "E");
                    (Some(equal.clone()), Some(equal))
                }
                engine_row::Range::AtLeast(value) => {
                    (Some(stated(value, cert::Sense::AtLeast, "G")), None)
                }
                engine_row::Range::AtMost(value) => {
                    (None, Some(stated(value, cert::Sense::AtMost, "L")))
                }
                engine_row::Range::Between(between) => (
                    Some(stated(between.lower(), cert::Sense::AtLeast, "G")),
                    Some(stated(between.upper(), cert::Sense::AtMost, "L")),
                ),
            };
            rows.push(Some(cert::Row::new(lower, upper, terms)));
        }
        for (earlier, upper) in held {
            let listed = mip.objectives().level(*earlier)?;
            let over = match listed.row() {
                Some(row) => terms(mip.rows().get(row)?.terms()),
                None => terms(mip.objectives().objective(listed.objective())?.terms()),
            };
            let at = certificate::Line::new(constraints.len() as u64);
            let value = BigRational::from_integer(BigInt::from(*upper));
            constraints.push(constraint::Constraint::new(
                format!("HOLD{}", earlier.slot()),
                cert::Sense::AtMost,
                value.clone(),
                Some(over.clone()),
            ));
            let mut placed = None;
            match listed.row() {
                Some(row) => {
                    if let Some(Some(stated)) = rows.get_mut(row.slot()) {
                        *stated = cert::Row::new(
                            stated.lower().cloned(),
                            Some((at, value.clone())),
                            over,
                        );
                        placed = Some(row.slot());
                    }
                }
                // A level with no row costing one column alone is held as that column's cap: its
                // hold line is the column's upper side where it is the tighter.
                None => {
                    if let [(column, cost)] = over.as_slice()
                        && *cost == BigRational::from_integer(1.into())
                        && let Some((_, upper)) = columns.get_mut(*column)
                        && upper.as_ref().is_none_or(|(_, own)| value < *own)
                    {
                        *upper = Some((at, value.clone()));
                    }
                }
            }
            holds.push((*earlier, at, value, placed));
        }
        let listed = mip.objectives().level(level)?;
        let raw_objective = terms(mip.objectives().objective(listed.objective())?.terms());
        let (objective, constant) = match sense {
            cert::Direction::Minimise => (
                raw_objective,
                BigRational::from_integer(BigInt::from(listed.offset())),
            ),
            cert::Direction::Maximise => (
                raw_objective
                    .into_iter()
                    .map(|(column, cost)| (column, -cost))
                    .collect(),
                BigRational::from_integer(-BigInt::from(listed.offset())),
            ),
        };

        Some(Problem {
            names,
            integer,
            sense,
            objective,
            constant,
            constraints,
            bounds,
            columns,
            rows,
            holds,
        })
    }

    /// Appends extra at-most constraint `lines` after the existing constraints.
    pub fn appended(self, lines: Vec<(String, Vec<(usize, BigRational)>, BigRational)>) -> Problem {
        let mut constraints = self.constraints;
        constraints.extend(lines.into_iter().map(|(name, terms, rhs)| {
            constraint::Constraint::new(name, cert::Sense::AtMost, rhs, Some(terms))
        }));

        Problem {
            constraints,
            ..self
        }
    }

    /// Returns the column names in slot order.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Returns the sorted list of integer column indices.
    pub fn integer(&self) -> &[usize] {
        &self.integer
    }

    /// Reports whether `column` is an integer column.
    pub fn is_integer(&self, column: usize) -> bool {
        self.integer.binary_search(&column).is_ok()
    }

    /// Returns the problem's stated objective direction.
    pub fn sense(&self) -> cert::Direction {
        self.sense
    }

    /// Returns the objective's `(column, cost)` terms in its stated sense.
    pub fn objective(&self) -> &[(usize, BigRational)] {
        &self.objective
    }

    /// Returns the objective's `(column, cost)` terms converted to minimisation form.
    pub fn minimised(&self) -> Vec<(usize, BigRational)> {
        match self.sense {
            cert::Direction::Minimise => self.objective.clone(),
            cert::Direction::Maximise => self
                .objective
                .iter()
                .map(|(column, cost)| (*column, -cost))
                .collect(),
        }
    }

    /// Returns the objective's constant offset.
    pub fn constant(&self) -> &BigRational {
        &self.constant
    }

    /// Returns all stated constraints (column bounds, problem rows, and holds) in line-index order.
    pub fn constraints(&self) -> &[constraint::Constraint] {
        &self.constraints
    }

    /// Returns how many leading entries in [`Self::constraints`] are column-bound constraints.
    pub fn bounds(&self) -> usize {
        self.bounds
    }

    /// Returns the finite bound line entries for every column.
    pub fn columns(&self) -> &[Sided] {
        &self.columns
    }

    /// Returns the stated row at `index`, or `None` if out of range or a free row.
    pub fn row(&self, index: usize) -> Option<&cert::Row> {
        self.rows.get(index).and_then(Option::as_ref)
    }

    /// Returns all appended earlier-level hold entries in constraint order.
    pub fn held(&self) -> &[Hold] {
        &self.holds
    }

    /// Checks whether `point` satisfies every stated constraint exactly.
    pub fn holds(&self, point: &[BigRational]) -> bool {
        let zero = BigRational::zero();
        self.constraints.iter().all(|constraint| {
            let value = constraint.terms().unwrap_or(&self.objective).iter().fold(
                BigRational::zero(),
                |total, (column, coefficient)| {
                    total + coefficient * point.get(*column).unwrap_or(&zero)
                },
            );
            match constraint.sense() {
                cert::Sense::AtLeast => &value >= constraint.rhs(),
                cert::Sense::AtMost => &value <= constraint.rhs(),
                cert::Sense::Equal => &value == constraint.rhs(),
            }
        })
    }

    /// Returns indices of all non-free rows in problem order.
    pub fn listed(&self) -> Vec<usize> {
        self.rows
            .iter()
            .enumerate()
            .filter(|(_, row)| row.is_some())
            .map(|(index, _)| index)
            .collect()
    }
}

pub mod mapped {
    //! Exact translation between scaled engine coordinates and stated file coordinates.

    use num_bigint::{BigInt, BigUint};
    use num_rational::BigRational;
    use num_traits::{One as _, Zero as _};

    use milp_core::{certificate, cut};

    use crate::certificate as cert;

    /// Reading multipliers split into `(problem_rows, cut_or_learned_records)` in file units.
    pub type Weighed = (Vec<(usize, BigRational)>, Vec<(cut::RowRef, BigRational)>);

    /// Exact scaling and row-index map linking engine coordinates back to the stated problem.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Mapped {
        listed: Vec<usize>,
        multipliers: Vec<BigRational>,
        scales: Vec<BigInt>,
        sigma: BigRational,
        order: Vec<(usize, cert::Side, i64, usize)>,
    }

    impl Mapped {
        /// Creates a mapping from lowered row indices, row multipliers, `(column_scales, sigma)`, and boxing order.
        pub fn new(
            listed: Vec<usize>,
            multipliers: Vec<BigRational>,
            (scales, sigma): (Vec<BigInt>, BigRational),
            order: Vec<(usize, cert::Side, i64, usize)>,
        ) -> Mapped {
            Mapped {
                listed,
                multipliers,
                scales,
                sigma,
                order,
            }
        }

        /// Creates an identity mapping for an unscaled, unboxed problem with `rows` rows and `columns` columns.
        pub fn identity(rows: usize, columns: usize) -> Mapped {
            Mapped {
                listed: (0..rows).collect(),
                multipliers: vec![BigRational::one(); rows],
                scales: vec![BigInt::from(1); columns],
                sigma: BigRational::one(),
                order: Vec::new(),
            }
        }

        /// Returns the recorded entry boxing adoptions in derivation order.
        pub fn order(&self) -> &[(usize, cert::Side, i64, usize)] {
            &self.order
        }

        /// Returns the objective scaling factor `sigma`.
        pub fn sigma(&self) -> &BigRational {
            &self.sigma
        }

        /// Translates a reading's problem-row multipliers into file units, returning `None` if a non-problem row appears.
        pub fn rows(&self, reading: &certificate::Reading) -> Option<Vec<(usize, BigRational)>> {
            reading
                .multipliers()
                .iter()
                .map(|(named, weight)| {
                    let certificate::Named::Problem(id) = named else {
                        return None;
                    };
                    let index = *self.listed.get(id.slot())?;
                    let multiplier = self.multipliers.get(index)?;
                    Some((index, Mapped::weight(weight) * multiplier / &self.sigma))
                })
                .filter(|mapped| mapped.as_ref().is_none_or(|(_, value)| !value.is_zero()))
                .collect()
        }

        /// Translates a reading's multipliers into problem-row and recorded-cut weights, or `None` on an unrecorded cut.
        pub fn weighed(&self, reading: &certificate::Reading) -> Option<Weighed> {
            let mut rows = Vec::new();
            let mut records = Vec::new();
            for (named, weight) in reading.multipliers() {
                match named {
                    certificate::Named::Problem(id) => {
                        let index = *self.listed.get(id.slot())?;
                        let multiplier = self.multipliers.get(index)?;
                        let value = Mapped::weight(weight) * multiplier / &self.sigma;
                        if !value.is_zero() {
                            rows.push((index, value));
                        }
                    }
                    certificate::Named::Record(at) => {
                        let value = Mapped::weight(weight) / &self.sigma;
                        if !value.is_zero() {
                            records.push((*at, value));
                        }
                    }
                    certificate::Named::Cut => return None,
                }
            }

            Some((rows, records))
        }

        /// Returns the scaling multiplier of file row `index`.
        pub fn multiplier(&self, index: usize) -> Option<&BigRational> {
            self.multipliers.get(index)
        }

        /// Converts scaled-column integer terms into file-column rational terms.
        pub fn terms(
            &self,
            terms: impl IntoIterator<Item = (milp_core::model::column::Id, BigInt)>,
        ) -> Vec<(usize, BigRational)> {
            terms
                .into_iter()
                .map(|(id, value)| {
                    let column = id.slot();
                    let scaled = match self.scales.get(column) {
                        Some(scale) => value * scale,
                        None => value,
                    };
                    (column, BigRational::from_integer(scaled))
                })
                .collect()
        }

        /// Returns the scaling factor of `column` (defaulting to `1`).
        pub fn scale(&self, column: usize) -> BigRational {
            self.scales
                .get(column)
                .map_or_else(BigRational::one, |scale| {
                    BigRational::from_integer(scale.clone())
                })
        }

        /// Converts an engine multiplier weight into an exact rational.
        pub fn exact(weight: &certificate::Weight) -> BigRational {
            Mapped::weight(weight)
        }

        /// Converts a reading's column boxes into `(lower, upper)` pairs in file units.
        pub fn boxes(&self, reading: &certificate::Reading) -> Vec<(BigRational, BigRational)> {
            self.held(reading.boxes())
        }

        /// Maps a lowered engine row identifier to its file row index.
        pub fn index(&self, row: milp_core::model::row::Id) -> Option<usize> {
            self.listed.get(row.slot()).copied()
        }

        /// Converts a single engine column bound value into file units.
        pub fn side(&self, column: usize, value: i64) -> BigRational {
            match self.scales.get(column) {
                Some(scale) if !scale.is_one() => {
                    BigRational::new(BigInt::from(value), scale.clone())
                }
                Some(_) | None => BigRational::from_integer(BigInt::from(value)),
            }
        }

        /// Converts engine column boxes into `(lower, upper)` pairs in file units.
        pub fn held(&self, boxes: &[certificate::ColumnBox]) -> Vec<(BigRational, BigRational)> {
            boxes
                .iter()
                .map(|entry| {
                    let scale = self
                        .scales
                        .get(entry.column.slot())
                        .cloned()
                        .unwrap_or_else(|| BigInt::from(1));
                    let read = |value: i64| BigRational::new(BigInt::from(value), scale.clone());
                    (read(entry.lower), read(entry.upper))
                })
                .collect()
        }

        /// Unscales a primal point from engine coordinates to file coordinates.
        pub fn point(&self, scaled: &[BigRational]) -> Vec<BigRational> {
            scaled
                .iter()
                .zip(&self.scales)
                .map(|(value, scale)| value / BigRational::from_integer(scale.clone()))
                .collect()
        }

        /// Unscales an engine objective value or bound by dividing by `sigma`.
        pub fn value(&self, value: &milp_simplex::exact::Value) -> BigRational {
            cert::Rational::of(value) / &self.sigma
        }

        fn weight(weight: &certificate::Weight) -> BigRational {
            match weight {
                certificate::Weight::Dyadic(multiplier) => {
                    let numerator = BigInt::from(multiplier.numerator());
                    let exponent = multiplier.exponent();
                    let power = BigInt::from(1) << usize::from(exponent.unsigned_abs());
                    match exponent >= 0 {
                        true => BigRational::new(numerator, power),
                        false => BigRational::from_integer(numerator * power),
                    }
                }
                certificate::Weight::Exact(value) => cert::Rational::of(value),
                certificate::Weight::Wide(entry) => {
                    let whole = |limbs: &[u64]| {
                        BigInt::from(BigUint::from_bytes_le(
                            &limbs
                                .iter()
                                .flat_map(|limb| limb.to_le_bytes())
                                .collect::<Vec<u8>>(),
                        ))
                    };
                    let magnitude = whole(entry.numerator());
                    let numerator = match entry.sign() {
                        std::cmp::Ordering::Less => -magnitude,
                        std::cmp::Ordering::Equal | std::cmp::Ordering::Greater => magnitude,
                    };
                    let exponent = usize::try_from(entry.exponent()).unwrap_or(usize::MAX);
                    BigRational::new(numerator, whole(entry.denominator()) << exponent)
                }
            }
        }
    }
}

pub(crate) mod placing {
    //! Mapping component column indices, row indices, and witnesses into the whole problem.

    use std::collections::BTreeMap;

    use num_rational::BigRational;
    use num_traits::Zero as _;

    use milp_core::model::problem as model;
    use milp_core::model::{column, level, row};

    use crate::certificate::manifest::part;
    use crate::certificate::{self, problem};

    /// Helpers mapping a restricted component's columns, rows, and solutions back into the base problem.
    #[derive(Clone, Copy, Debug)]
    pub struct Placing;

    impl Placing {
        /// Returns each component column's global column slot in `base`.
        pub fn columns(base: &model::MipProblem, part: &part::Part<'_>) -> Vec<usize> {
            let Some(way) = part.way() else {
                return (0..base.columns().len()).collect();
            };
            let mut listed = vec![usize::MAX; part.problem().columns().len()];
            for slot in 0..base.columns().len() {
                let old = column::Id::new(slot as u32);
                if let Some(new) = way.column(old)
                    && let Some(place) = listed.get_mut(new.slot())
                {
                    *place = slot;
                }
            }

            listed
        }

        /// Returns each component row's global row slot in `base`, if present.
        pub fn rows(base: &model::MipProblem, part: &part::Part<'_>) -> Vec<Option<usize>> {
            let Some(way) = part.way() else {
                return (0..base.rows().len()).map(Some).collect();
            };
            let mut listed = vec![None; part.problem().rows().len()];
            for slot in 0..base.rows().len() {
                let old = row::Id::new(slot as u32);
                if let Some(new) = way.row(old)
                    && let Some(place) = listed.get_mut(new.slot())
                {
                    *place = Some(slot);
                }
            }

            listed
        }

        /// Assembles component witnesses at `level` into a feasible point of `whole`, or returns `None` if any constraint fails.
        pub fn point(
            (parts, level): (&[part::Part<'_>], level::Id),
            columns: &[Vec<usize>],
            whole: &problem::Problem,
        ) -> Option<BTreeMap<usize, BigRational>> {
            let mut point: BTreeMap<usize, BigRational> = BTreeMap::new();
            for (part, listed) in parts.iter().zip(columns) {
                for (local, value) in part.exact_at(level)?.into_iter().enumerate() {
                    let entry = point
                        .entry(*listed.get(local)?)
                        .or_insert_with(|| value.clone());
                    if value > *entry {
                        *entry = value;
                    }
                }
            }
            for (column, (lower, _)) in whole.columns().iter().enumerate() {
                point.entry(column).or_insert_with(|| {
                    lower
                        .as_ref()
                        .map_or_else(BigRational::zero, |(_, value)| value.clone())
                });
            }
            let meets = whole.constraints().iter().all(|stated| {
                let activity = stated
                    .terms()
                    .unwrap_or(&[])
                    .iter()
                    .filter_map(|(column, value)| point.get(column).map(|at| value * at))
                    .fold(BigRational::zero(), |total, term| total + term);
                match stated.sense() {
                    certificate::Sense::AtLeast => activity >= *stated.rhs(),
                    certificate::Sense::AtMost => activity <= *stated.rhs(),
                    certificate::Sense::Equal => activity == *stated.rhs(),
                }
            });

            meets.then_some(point)
        }
    }
}

pub(crate) mod relocation {
    //! Renumbering a component proof's lines and columns into the whole problem's proof.

    use std::collections::BTreeMap;
    use std::fmt::Write as _;

    use num_rational::BigRational;

    use milp_core::certificate;
    use milp_core::control::memory;

    use crate::certificate::manifest::{lines, uncertified};

    /// Line-index and column-index translation mapping a component proof into a whole-problem proof.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Relocation {
        lines: BTreeMap<u64, u64>,
        first: u64,
        offset: u64,
        columns: Vec<usize>,
        objective: Vec<(usize, BigRational)>,
        objective_terms: Option<String>,
    }

    impl Relocation {
        /// Creates a relocation map from constraint `(lines, first)`, derived-line `offset`, `columns`, and component `objective`.
        pub fn new(
            (lines, first): (BTreeMap<u64, u64>, u64),
            offset: u64,
            columns: Vec<usize>,
            objective: Vec<(usize, BigRational)>,
        ) -> Relocation {
            let objective_terms = Relocation::format_objective(&columns, &objective);

            Relocation {
                lines,
                first,
                offset,
                columns,
                objective,
                objective_terms,
            }
        }

        /// Translates component line index `at` into its line index in the whole-problem proof.
        pub fn line(&self, at: certificate::Line) -> Option<certificate::Line> {
            let at = at.get();
            match at >= self.first {
                true => Some(certificate::Line::new(
                    self.offset.checked_add(at.checked_sub(self.first)?)?,
                )),
                false => self.lines.get(&at).copied().map(certificate::Line::new),
            }
        }

        /// Translates component `terms` (or the component objective when `None`) into whole-problem column indices.
        pub fn terms(
            &self,
            terms: Option<&[(usize, BigRational)]>,
        ) -> Option<Vec<(usize, BigRational)>> {
            terms
                .unwrap_or(&self.objective)
                .iter()
                .map(|(column, value)| Some((*self.columns.get(*column)?, value.clone())))
                .collect()
        }

        /// Relocates all formatted lines of `derived` into `out` under `cap` and returns the right-hand side text of `target`.
        pub fn relocate(
            &self,
            derived: &lines::Lines,
            target: certificate::Line,
            out: &mut lines::Lines,
            cap: Option<memory::Bytes>,
        ) -> Result<String, uncertified::Uncertified> {
            let missing = uncertified::Uncertified::Component;
            let target_place = target.get().checked_sub(self.first).ok_or(missing)?;
            let mut scratch = String::new();
            let mut captured = None;
            for (place, text) in derived.iter().enumerate() {
                let place = u64::try_from(place).ok().ok_or(missing)?;
                let at = self.offset.checked_add(place).ok_or(missing)?;
                let rhs = self.relocate_line(text, at, &mut scratch).ok_or(missing)?;
                if place == target_place {
                    captured = Some(rhs.to_owned());
                }
                out.push_line(&scratch, cap)?;
            }

            captured.ok_or(missing)
        }

        fn relocate_line<'t>(&self, text: &'t str, at: u64, out: &mut String) -> Option<&'t str> {
            out.clear();
            let mut tokens = text.split_ascii_whitespace();
            let name = tokens.next()?;
            let sense = tokens.next()?;
            let rhs = tokens.next()?;
            let prefix = name.trim_end_matches(|c: char| c.is_ascii_digit());
            write!(out, "{prefix}{at} {sense} {rhs}").ok()?;

            let head = tokens.next()?;
            match head {
                "OBJ" => out.push_str(self.objective_terms.as_deref()?),
                other => {
                    let count: usize = other.parse().ok()?;
                    write!(out, " {count}").ok()?;
                    for _ in 0..count {
                        let column: usize = tokens.next()?.parse().ok()?;
                        let value = tokens.next()?;
                        let mapped = self.columns.get(column)?;
                        write!(out, " {mapped} {value}").ok()?;
                    }
                }
            }
            if tokens.next()? != "{" {
                return None;
            }
            match tokens.next()? {
                "asm" => {
                    if tokens.next()? != "}" {
                        return None;
                    }
                    out.push_str(" { asm }");
                }
                "uns" => {
                    let i1 = self.line(certificate::Line::new(tokens.next()?.parse().ok()?))?;
                    let l1 = self.line(certificate::Line::new(tokens.next()?.parse().ok()?))?;
                    let i2 = self.line(certificate::Line::new(tokens.next()?.parse().ok()?))?;
                    let l2 = self.line(certificate::Line::new(tokens.next()?.parse().ok()?))?;
                    if tokens.next()? != "}" {
                        return None;
                    }
                    write!(
                        out,
                        " {{ uns {} {} {} {} }}",
                        i1.get(),
                        l1.get(),
                        i2.get(),
                        l2.get()
                    )
                    .ok()?;
                }
                word @ ("lin" | "rnd") => {
                    let count: usize = tokens.next()?.parse().ok()?;
                    write!(out, " {{ {word} {count}").ok()?;
                    for _ in 0..count {
                        let index: u64 = tokens.next()?.parse().ok()?;
                        let multiplier = tokens.next()?;
                        let mapped = self.line(certificate::Line::new(index))?;
                        write!(out, " {} {multiplier}", mapped.get()).ok()?;
                    }
                    if tokens.next()? != "}" {
                        return None;
                    }
                    out.push_str(" }");
                }
                _ => return None,
            }
            if tokens.next()? != "-1" || tokens.next().is_some() {
                return None;
            }
            out.push_str(" -1");

            Some(rhs)
        }

        fn format_objective(
            columns: &[usize],
            objective: &[(usize, BigRational)],
        ) -> Option<String> {
            let mut out = String::new();
            write!(out, " {}", objective.len()).ok()?;
            for (column, value) in objective {
                let mapped = columns.get(*column)?;
                write!(out, " {mapped} {value}").ok()?;
            }

            Some(out)
        }
    }
}

pub(crate) mod whole {
    //! Combination of per-component proofs into one whole-problem level certificate.

    use std::collections::{BTreeMap, BTreeSet};

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::Zero as _;

    use milp_core::certificate;
    use milp_core::control::memory;
    use milp_core::model::problem as model;
    use milp_core::model::{level, row};

    use crate::certificate as cert;
    use crate::certificate::manifest::{limit, lines, part, uncertified};
    use crate::certificate::problem::{self, constraint, placing, relocation};
    use crate::certificate::searching::{proof, reason};
    use crate::lex;

    /// Combined whole-level proof tuple: `(problem, derived_lines, (claim, solution), per_component_proves)`.
    pub type Combined = (
        problem::Problem,
        lines::Lines,
        (cert::Claim, Option<Vec<(usize, BigRational)>>),
        Vec<(usize, certificate::Line, BigRational)>,
    );

    /// Relocates component proofs into the whole base problem and emits the final combined level bound line.
    #[derive(Clone, Copy, Debug)]
    pub struct Whole<'a> {
        base: &'a model::MipProblem,
        level: level::Id,
        combination: lex::Combination,
    }

    impl<'a> Whole<'a> {
        /// Creates a whole-level combiner for `level` over `base` under `combination`.
        pub fn new(
            base: &'a model::MipProblem,
            level: level::Id,
            combination: lex::Combination,
        ) -> Whole<'a> {
            Whole {
                base,
                level,
                combination,
            }
        }

        /// Relocates and combines component proofs in `proved` under `limits` and optional byte `cap`.
        pub fn combine(
            &self,
            parts: &[part::Part<'_>],
            proved: Vec<(problem::Problem, proof::Proof)>,
            limits: &[limit::Limit],
            cap: Option<memory::Bytes>,
        ) -> Result<Combined, uncertified::Uncertified> {
            let at = uncertified::Uncertified::Component;
            let whole = problem::Problem::of(self.base, self.level, &[]).ok_or(at)?;
            let columns: Vec<Vec<usize>> = parts
                .iter()
                .map(|part| placing::Placing::columns(self.base, part))
                .collect();
            let rows: Vec<Vec<Option<usize>>> = parts
                .iter()
                .map(|part| placing::Placing::rows(self.base, part))
                .collect();
            let held: Vec<&limit::Limit> = limits
                .iter()
                .filter(|limit| limit.level() < self.level)
                .collect();
            // Each hold line over its component's columns, earlier levels first, read from the
            // component's own proof's line.
            let mut lines = Vec::new();
            let mut places: BTreeMap<(usize, usize), u64> = BTreeMap::new();
            for (place, limit) in held.iter().enumerate() {
                let component = limit.component();
                let (stated, _) = proved.get(component).ok_or(at)?;
                let own = Whole::holds(&held, component);
                let index = own
                    .iter()
                    .position(|level| *level == limit.level().slot())
                    .ok_or(at)?;
                let local = stated
                    .constraints()
                    .len()
                    .checked_sub(own.len())
                    .and_then(|first| first.checked_add(index))
                    .ok_or(at)?;
                let listed = columns.get(component).ok_or(at)?;
                let terms = stated
                    .constraints()
                    .get(local)
                    .and_then(constraint::Constraint::terms)
                    .ok_or(at)?
                    .iter()
                    .map(|(column, value)| Some((*listed.get(*column)?, value.clone())))
                    .collect::<Option<Vec<_>>>()
                    .ok_or(at)?;
                let first = whole.constraints().len() as u64;
                places.insert((component, index), first.saturating_add(place as u64));
                lines.push((
                    format!("HOLD{}C{component}", limit.level().slot()),
                    terms,
                    BigRational::from_integer(BigInt::from(limit.side())),
                ));
            }
            let whole = whole.appended(lines);
            let levels: BTreeSet<row::Id> = self
                .base
                .objectives()
                .levels()
                .filter_map(|(_, listed)| listed.row())
                .collect();

            let mut derived = lines::Lines::new();
            let mut finals = Vec::new();
            let mut absurd = None;
            // Consume each component proof as it is relocated so its buffer is dropped before the
            // next component is combined.
            for (component, (stated, proof)) in proved.into_iter().enumerate() {
                let listed = columns.get(component).ok_or(at)?;
                let placed = rows.get(component).ok_or(at)?;
                let mut map: BTreeMap<u64, u64> = BTreeMap::new();
                let mut pair =
                    |local: Option<&(certificate::Line, BigRational)>,
                     whole: Option<&(certificate::Line, BigRational)>| {
                        if let (Some((local, _)), Some((whole, _))) = (local, whole) {
                            map.insert(local.get(), whole.get());
                        }
                    };
                for (local, sides) in stated.columns().iter().enumerate() {
                    let Some(old) = listed.get(local) else {
                        continue;
                    };
                    let Some(own) = whole.columns().get(*old) else {
                        continue;
                    };
                    pair(sides.0.as_ref(), own.0.as_ref());
                    pair(sides.1.as_ref(), own.1.as_ref());
                }
                for (local, old) in placed.iter().enumerate() {
                    let Some(old) = old else {
                        continue;
                    };
                    if levels.contains(&row::Id::new(*old as u32)) {
                        continue;
                    }
                    let (Some(mine), Some(theirs)) = (stated.row(local), whole.row(*old)) else {
                        continue;
                    };
                    pair(mine.lower(), theirs.lower());
                    pair(mine.upper(), theirs.upper());
                }
                let own = Whole::holds(&held, component);
                let first = stated.constraints().len().saturating_sub(own.len());
                for index in 0..own.len() {
                    if let Some(whole) = places.get(&(component, index)) {
                        map.insert(first.saturating_add(index) as u64, *whole);
                    }
                }
                let offset = (whole.constraints().len() + derived.len()) as u64;
                let relocated = relocation::Relocation::new(
                    (map, stated.constraints().len() as u64),
                    offset,
                    listed.clone(),
                    stated.objective().to_vec(),
                );
                let last = relocated.line(proof.line()).ok_or(at)?;
                let rhs = relocated.relocate(proof.derived(), proof.line(), &mut derived, cap)?;
                match proof.claim() {
                    cert::Claim::Infeasible => absurd = absurd.or(Some((component, last, rhs))),
                    cert::Claim::Range(..) => {
                        let terms = relocated.terms(proof.over()).ok_or(at)?;
                        finals.push((component, last, proof.bound().clone(), terms));
                    }
                }
            }

            let next = |derived: &lines::Lines| {
                certificate::Line::new((whole.constraints().len() + derived.len()) as u64)
            };
            if let Some((component, last, rhs)) = absurd {
                let here = next(&derived);
                let text = format!("D{} G {rhs} 0 {{ lin 1 {} 1 }} -1", here.get(), last.get());
                derived.push_line(&text, cap)?;

                return Ok((
                    whole,
                    derived,
                    (cert::Claim::Infeasible, None),
                    vec![(component, here, BigRational::zero())],
                ));
            }
            let objective = Whole::sparse(whole.objective());
            let one = BigRational::from_integer(1.into());
            let (read, bound) = match self.combination {
                lex::Combination::Sum => {
                    let summed =
                        finals
                            .iter()
                            .fold(BTreeMap::new(), |mut summed, (_, _, _, terms)| {
                                for (column, value) in terms {
                                    *summed.entry(*column).or_insert_with(BigRational::zero) +=
                                        value;
                                }
                                summed
                            });
                    if Whole::sparse(&summed.into_iter().collect::<Vec<_>>()) != objective {
                        return Err(uncertified::Uncertified::Combined);
                    }
                    (
                        finals
                            .iter()
                            .map(|(_, last, _, _)| (*last, one.clone()))
                            .collect(),
                        finals
                            .iter()
                            .fold(BigRational::zero(), |total, (_, _, bound, _)| total + bound),
                    )
                }
                lex::Combination::Max => {
                    let (_, last, bound, terms) = finals
                        .iter()
                        .max_by(|left, right| left.2.cmp(&right.2))
                        .ok_or(at)?;
                    if Whole::sparse(terms) != objective {
                        return Err(uncertified::Uncertified::Combined);
                    }
                    (vec![(*last, one.clone())], bound.clone())
                }
            };
            let here = next(&derived);
            let combined = cert::Derivation::new(
                constraint::Constraint::new(
                    format!("D{}", here.get()),
                    cert::Sense::AtLeast,
                    bound.clone(),
                    None,
                ),
                reason::Reason::Lin(read),
            );
            derived.push_capped(&combined, cap)?;
            let solution = placing::Placing::point((parts, self.level), &columns, &whole);
            let value = solution.as_ref().map(|point| {
                whole
                    .objective()
                    .iter()
                    .filter_map(|(column, cost)| point.get(column).map(|value| cost * value))
                    .fold(BigRational::zero(), |total, term| total + term)
            });
            let proves = finals
                .into_iter()
                .map(|(component, last, bound, _)| (component, last, bound))
                .collect();

            Ok((
                whole,
                derived,
                (
                    cert::Claim::Range(Some(bound), value),
                    solution.map(|point| {
                        point
                            .into_iter()
                            .filter(|(_, value)| !value.is_zero())
                            .collect()
                    }),
                ),
                proves,
            ))
        }

        // The earlier levels a component was held at, in order.
        fn holds(held: &[&limit::Limit], component: usize) -> Vec<usize> {
            held.iter()
                .filter(|limit| limit.component() == component)
                .map(|limit| limit.level().slot())
                .collect()
        }

        // Terms with no zero, by column.
        fn sparse(terms: &[(usize, BigRational)]) -> BTreeMap<usize, BigRational> {
            terms
                .iter()
                .filter(|(_, value)| !value.is_zero())
                .map(|(column, value)| (*column, value.clone()))
                .collect()
        }
    }
}

pub mod objective {
    //! Objective target, grid rounding, and cutoff assumption helpers for search proofs.

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::One as _;

    use milp_core::certificate;

    use crate::certificate::replaying::arena;
    use crate::certificate::searching::{reason, tree};
    use crate::certificate::{self as cert, problem};

    /// Minimised objective vector, optional integrality grid factor, and incumbent cutoff for a search proof.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Objective {
        target: Vec<(usize, BigRational)>,
        minimised: bool,
        on: Option<BigRational>,
        scaled: Vec<(usize, BigRational)>,
        incumbent: Option<BigRational>,
    }

    impl Objective {
        /// Builds objective proof metadata for `problem` with scaling `sigma`, optional `grid`, and `incumbent`.
        pub fn new(
            problem: &problem::Problem,
            sigma: &BigRational,
            grid: Option<i128>,
            incumbent: Option<BigRational>,
        ) -> Objective {
            let target = problem.minimised();
            let on = grid
                .filter(|grid| *grid > 0)
                .map(|grid| sigma / BigRational::from_integer(BigInt::from(grid)));
            let scaled: Vec<(usize, BigRational)> = match &on {
                Some(on) => target
                    .iter()
                    .map(|(column, cost)| (*column, cost * on))
                    .collect(),
                None => Vec::new(),
            };
            let integral = scaled.iter().all(|(column, cost)| {
                num_traits::Zero::is_zero(cost)
                    || (problem.is_integer(*column) && cost.is_integer())
            });
            let on = on.filter(|_| integral);
            let incumbent =
                incumbent.filter(|value| on.as_ref().is_none_or(|on| (value * on).is_integer()));

            Objective {
                target,
                minimised: problem.sense() == cert::Direction::Minimise,
                scaled: match on {
                    Some(_) => scaled,
                    None => Vec::new(),
                },
                on,
                incumbent,
            }
        }

        /// Returns the minimised objective coefficients in file units.
        pub fn target(&self) -> &[(usize, BigRational)] {
            &self.target
        }

        /// Returns `true` if the stated problem is already a minimisation problem.
        pub fn minimised(&self) -> bool {
            self.minimised
        }

        /// Returns explicit terms for a bound over the minimised objective, or `None` to emit `OBJ`.
        pub fn over(&self) -> Option<Vec<(usize, BigRational)>> {
            (!self.minimised).then(|| self.target.clone())
        }

        /// Returns the terms used for tree bounds (the gridded vector when gridded, else [`Self::over`]).
        pub fn vector(&self) -> Option<Vec<(usize, BigRational)>> {
            match self.on {
                Some(_) => Some(self.scaled.clone()),
                None => self.over(),
            }
        }

        /// Returns the grid-scaling factor `sigma / grid` when the objective lies on an integer grid.
        pub fn on(&self) -> Option<&BigRational> {
            self.on.as_ref()
        }

        /// Returns the incumbent objective value scaled onto the integer grid, if both exist.
        pub fn gridded(&self) -> Option<BigRational> {
            Some(self.incumbent.as_ref()? * self.on.as_ref()?)
        }

        /// Emits a rounded grid bound line when gridded, or returns the unrounded bound line directly.
        pub fn rounded(
            &self,
            arena: &mut arena::Arena,
            line: certificate::Line,
            rhs: &BigRational,
        ) -> tree::Proved {
            let Some(on) = &self.on else {
                return tree::Proved::Bound(line, rhs.clone());
            };
            let rounded = (rhs * on).ceil();
            let at = arena.push(
                (
                    cert::Sense::AtLeast,
                    rounded.clone(),
                    Some(self.scaled.clone()),
                ),
                reason::Reason::Rnd(vec![(line, on.clone())]),
            );

            tree::Proved::Bound(at, rounded)
        }

        /// Emits the cutoff assumption line `sigma/g * t <= sigma/g * U - 1` into `arena` if gridded with an incumbent.
        pub fn below(&self, arena: &mut arena::Arena) -> Option<certificate::Line> {
            let rhs = self.gridded()? - BigRational::one();

            Some(arena.push(
                (cert::Sense::AtMost, rhs, Some(self.scaled.clone())),
                reason::Reason::Asm,
            ))
        }
    }
}

pub(crate) mod boxed {
    //! Derivation of propagated column bounds as linear or rounded combinations.
    //!
    //! # References
    //!
    //! - Leon Eifler, Ambros Gleixner (2024). Safe and verified Gomory mixed-integer cuts in a rational mixed-integer program framework. SIAM Journal on Optimization 34(1):742-763.

    use std::rc::Rc;

    use num_rational::BigRational;
    use num_traits::{One as _, Zero as _};

    use milp_core::certificate;

    use crate::certificate as cert;
    use crate::certificate::deriving::combination;
    use crate::certificate::problem::{self, constraint, sides};
    use crate::certificate::searching::reason;

    /// Derives linear (`lin`) and rounded (`rnd`) proof lines for propagated column bounds.
    #[derive(Clone, Copy, Debug)]
    pub struct Boxed<'p> {
        problem: &'p problem::Problem,
    }

    impl<'p> Boxed<'p> {
        /// Creates a bound-derivation helper over `problem`.
        pub fn new(problem: &'p problem::Problem) -> Boxed<'p> {
            Boxed { problem }
        }

        /// Derives lines for every entry in `order`, numbering from `first` and recording each into `sides`.
        pub fn derive(
            &self,
            order: &[(usize, cert::Side, i64, usize)],
            sides: &mut sides::Sides,
            first: certificate::Line,
        ) -> Vec<cert::Derivation> {
            let mut derived = Vec::new();
            let mut next = first;
            for &(column, side, value, index) in order {
                let value = BigRational::from_integer(value.into());
                let Some(stated) = self.side((column, side, value.clone()), index, &*sides, next)
                else {
                    continue;
                };
                sides.adopt(column, side, (next, value));
                derived.push(stated);
                let Some(after) = next.next() else {
                    break;
                };
                next = after;
            }

            derived
        }

        /// Derives a bound line at `at` from problem row `index`, or returns `None` if unreachable.
        pub fn side(
            &self,
            (column, side, value): (usize, cert::Side, BigRational),
            index: usize,
            sides: &dyn cert::Picking,
            at: certificate::Line,
        ) -> Option<cert::Derivation> {
            self.joined(
                (column, side, value),
                (&[(index, BigRational::one())], &[]),
                sides,
                ("D", at),
            )
        }

        /// Derives a bound line at `at` from a proof-derived row, or returns `None` if unreachable.
        pub fn stated(
            &self,
            (column, side, value): (usize, cert::Side, BigRational),
            row: &Rc<cert::Row>,
            sides: &dyn cert::Picking,
            at: certificate::Line,
        ) -> Option<cert::Derivation> {
            self.joined(
                (column, side, value),
                (&[], &[(Rc::clone(row), BigRational::one())]),
                sides,
                ("D", at),
            )
        }

        /// Derives a bound line named by `prefix` and `at` from weighted problem and stated rows.
        pub fn joined(
            &self,
            (column, side, value): (usize, cert::Side, BigRational),
            (rows, stated): (&[(usize, BigRational)], &[(Rc<cert::Row>, BigRational)]),
            sides: &dyn cert::Picking,
            (prefix, at): (&str, certificate::Line),
        ) -> Option<cert::Derivation> {
            let entry = |row: &cert::Row| {
                row.terms()
                    .iter()
                    .find(|(listed, _)| *listed == column)
                    .map(|(_, coefficient)| coefficient.clone())
            };
            let mut coefficient = BigRational::zero();
            for (index, weight) in rows {
                let row = self.problem.row(*index)?;
                if let Some(entry) = entry(row) {
                    coefficient += weight * entry;
                }
            }
            for (row, weight) in stated {
                if let Some(entry) = entry(row) {
                    coefficient += weight * entry;
                }
            }
            if coefficient.is_zero() {
                return None;
            }
            let one = BigRational::one();
            let (scale, target) = match side {
                cert::Side::Lower => (one.clone() / &coefficient, one),
                cert::Side::Upper => (-(one.clone() / &coefficient), -one),
            };
            let combination = combination::Combination::over(
                rows.iter()
                    .map(|(index, weight)| (*index, weight * &scale))
                    .collect(),
                stated
                    .iter()
                    .map(|(row, weight)| (Rc::clone(row), weight * &scale))
                    .collect(),
                vec![(column, target)],
            );
            let (listed, rhs) = combination.derive(self.problem, sides, None).ok()?;
            let integer = self.problem.is_integer(column);
            // In the at-least form the combination states s·x_k ≥ rhs with s = ±1.
            let (reached, rounded, sense, listed) = match side {
                cert::Side::Lower => (
                    rhs >= value,
                    rhs.ceil() >= value,
                    cert::Sense::AtLeast,
                    listed,
                ),
                cert::Side::Upper => (
                    -rhs.clone() <= value,
                    (-rhs.clone()).floor() <= value,
                    cert::Sense::AtMost,
                    listed
                        .into_iter()
                        .map(|(line, multiplier)| (line, -multiplier))
                        .collect(),
                ),
            };
            let reason = match (reached, rounded && integer) {
                (true, _) => reason::Reason::Lin(listed),
                (false, true) => reason::Reason::Rnd(listed),
                (false, false) => return None,
            };

            Some(cert::Derivation::new(
                constraint::Constraint::new(
                    format!("{prefix}{}", at.get()),
                    sense,
                    value,
                    Some(vec![(column, BigRational::one())]),
                ),
                reason,
            ))
        }
    }
}

pub mod constraint {
    //! Formatted constraint records for written certificates.

    use std::fmt;

    use num_rational::BigRational;

    use crate::certificate;

    /// One named constraint line in a written proof.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Constraint {
        name: String,
        sense: certificate::Sense,
        rhs: BigRational,
        terms: Option<Vec<(usize, BigRational)>>,
    }

    impl Constraint {
        /// Creates a constraint line; `terms = None` abbreviates the problem's objective terms (`OBJ`).
        pub fn new(
            name: String,
            sense: certificate::Sense,
            rhs: BigRational,
            terms: Option<Vec<(usize, BigRational)>>,
        ) -> Constraint {
            Constraint {
                name,
                sense,
                rhs,
                terms,
            }
        }

        /// Returns the constraint's identifier name.
        pub fn name(&self) -> &str {
            &self.name
        }

        /// Returns the inequality or equality sense.
        pub fn sense(&self) -> certificate::Sense {
            self.sense
        }

        /// Returns the explicit `(column, coefficient)` terms, or `None` for `OBJ`.
        pub fn terms(&self) -> Option<&[(usize, BigRational)]> {
            self.terms.as_deref()
        }

        /// Returns the right-hand side value.
        pub fn rhs(&self) -> &BigRational {
            &self.rhs
        }
    }

    impl fmt::Display for Constraint {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                formatter,
                "{} {} {}",
                self.name,
                self.sense.token(),
                self.rhs
            )?;
            let Some(terms) = &self.terms else {
                return write!(formatter, " OBJ");
            };

            write!(formatter, " {}", terms.len())?;
            for (column, value) in terms {
                write!(formatter, " {column} {value}")?;
            }
            Ok(())
        }
    }
}

pub mod sides {
    //! Table of globally valid column-bound proof lines.

    use num_rational::BigRational;

    use milp_core::certificate;

    use crate::certificate::{self as cert, problem};

    /// Table recording every globally derived lower and upper bound line for each column.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Sides {
        columns: Vec<(
            Vec<(certificate::Line, BigRational)>,
            Vec<(certificate::Line, BigRational)>,
        )>,
    }

    impl Sides {
        /// Initializes the table with the finite bound lines stated in `problem`.
        pub fn of(problem: &problem::Problem) -> Sides {
            Sides {
                columns: problem
                    .columns()
                    .iter()
                    .map(|(lower, upper)| {
                        (
                            lower.iter().cloned().collect(),
                            upper.iter().cloned().collect(),
                        )
                    })
                    .collect(),
            }
        }

        /// Records a newly derived `(line, value)` bound on `side` of `column`.
        pub fn adopt(
            &mut self,
            column: usize,
            side: cert::Side,
            stated: (certificate::Line, BigRational),
        ) {
            if let Some((lower, upper)) = self.columns.get_mut(column) {
                match side {
                    cert::Side::Lower => lower.push(stated),
                    cert::Side::Upper => upper.push(stated),
                }
            }
        }

        /// Picks the bound line matching `held`, or the tightest known line when `held` is `None`.
        pub fn pick(
            &self,
            column: usize,
            side: cert::Side,
            held: Option<&BigRational>,
        ) -> Option<&(certificate::Line, BigRational)> {
            let (lower, upper) = self.columns.get(column)?;
            let listed = match side {
                cert::Side::Lower => lower,
                cert::Side::Upper => upper,
            };
            match held {
                Some(held) => listed.iter().find(|(_, value)| value == held),
                None => match side {
                    cert::Side::Lower => listed.iter().max_by(|left, right| left.1.cmp(&right.1)),
                    cert::Side::Upper => listed.iter().min_by(|left, right| left.1.cmp(&right.1)),
                },
            }
        }

        /// Returns all bound values currently recorded for `side` of `column`.
        pub fn values(&self, column: usize, side: cert::Side) -> Vec<&BigRational> {
            self.columns
                .get(column)
                .map(|(lower, upper)| match side {
                    cert::Side::Lower => lower.iter().map(|(_, value)| value).collect(),
                    cert::Side::Upper => upper.iter().map(|(_, value)| value).collect(),
                })
                .unwrap_or_default()
        }
    }

    impl cert::Picking for Sides {
        fn pick(
            &self,
            column: usize,
            side: cert::Side,
            held: Option<&BigRational>,
        ) -> Option<(certificate::Line, BigRational)> {
            Sides::pick(self, column, side, held).cloned()
        }

        fn stated(&self, column: usize, side: cert::Side) -> bool {
            !self.values(column, side).is_empty()
        }
    }
}
