//! Structural analysis over problem rows and root boxes.
//!
//! Covers row classification, variable upper bounds, conflict graphs, cliques and implications,
//! implied bounds (single-row and binary probing), excess forms, opening columns, slack-row
//! elimination, and connected-component splitting with problem restriction.
//!
//! # Modules
//!
//! - [`class`]: row-side classification vocabulary (`Class`, `Classes`, `Properties`, `Property`, `Standing`).
//! - [`classified`]: per-level memoizing cache of row classifications.
//! - [`classifier`]: exact row-side structural classifier.
//! - [`clique`]: binary literal cliques and clique propagation.
//! - [`conflict`]: binary literal conflict graph and knapsack clique extraction.
//! - [`excess`]: equality-reduced excess row forms proposed for cut generation.
//! - [`fraction`]: exact reduced `i128` rational numbers for continuous implied bounds.
//! - [`implication`]: binary-to-bound implication records and propagation.
//! - [`implied_bound`]: implied-bound tables, adaptive probing effort, single-row extraction, and binary probing.
//! - [`inequality`]: exact normalized `<=` inequalities over node LP columns.
//! - [`opening`]: detection of binary opening (gating) columns from constraint shape.
//! - [`slack`]: slack-row and loose-column elimination pass.
//! - [`slots`]: container holding optional outputs of root structural passes.
//! - [`split`]: connected-component splitting, threshold bottleneck detection, owner grouping, and subproblem restriction.
//! - [`store`]: per-level store of cliques and implications for node propagation.
//! - [`support`]: problem row-side provenance supporting stored records.
//! - [`union`]: disjoint-set union-find with path halving.
//! - [`variable_bound`]: two-column variable-bound records extracted during classification.
//! - [`vub`]: narrow variable upper bound table and detector.
//! - [`vub_row`]: stepwise detection of holdout-eligible VUB problem rows.

pub mod class {
    //! Row-side structural classification vocabulary: classes, properties, and standings.
    //!
    //! # References
    //!
    //! - A. Gleixner, G. Hendel, G. Gamrath, T. Achterberg, M. Bastubbe, T. Berthold, P. Christophel, K. Jarck, T. Koch, J. Linderoth, M. Lübbecke, H. D. Mittelmann, D. Ozyurt, T. K. Ralphs, D. Salvagnin, Y. Shinano (2021). MIPLIB 2017: data-driven compilation of the 6th mixed-integer programming library. Mathematical Programming Computation 13(3):443-490.

    use milp_simplex::bound;

    use crate::lp::structure::variable_bound;
    use crate::model::row;

    /// Structural classification of one finite side of a problem row.
    ///
    /// Records the row identifier, side, [`Standing`], bitset of [`Properties`], and counts of
    /// unfixed columns (total, binary, and all integer columns including binaries).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Class {
        row: row::Id,
        side: bound::Side,
        standing: Standing,
        properties: Properties,
        length: usize,
        binaries: usize,
        integers: usize,
    }

    impl Class {
        /// Creates a row-side classification record.
        pub fn new(
            row: row::Id,
            side: bound::Side,
            standing: Standing,
            properties: Properties,
            length: usize,
            binaries: usize,
            integers: usize,
        ) -> Class {
            Class {
                row,
                side,
                standing,
                properties,
                length,
                binaries,
                integers,
            }
        }

        /// Returns the problem row identifier.
        pub fn row(&self) -> row::Id {
            self.row
        }

        /// Returns which side of the row was classified.
        pub fn side(&self) -> bound::Side {
            self.side
        }

        /// Returns the classification [`Standing`] of this row side.
        pub fn standing(&self) -> Standing {
            self.standing
        }

        /// Returns the bitset of structural [`Properties`] exhibited by this row side.
        pub fn properties(&self) -> Properties {
            self.properties
        }

        /// Returns the number of unfixed columns remaining on this row side.
        pub fn length(&self) -> usize {
            self.length
        }

        /// Returns how many of the unfixed columns are binary (`[0, 1]` integer).
        pub fn binaries(&self) -> usize {
            self.binaries
        }

        /// Returns how many of the unfixed columns are integer (including binaries).
        pub fn integers(&self) -> usize {
            self.integers
        }

        /// Returns whether this row side is a [`Standing::Candidate`] whose columns are all integer.
        pub fn integral(&self) -> bool {
            self.standing == Standing::Candidate && self.integers == self.length
        }
    }

    /// Complete row-side classification reading across a set of problem rows.
    ///
    /// Holds all classified finite sides in row order (upper before lower), extracted two-column
    /// [`variable_bound::VariableBound`] records, and total nonzero entries scanned.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Classes {
        sides: Vec<Class>,
        bounds: Vec<variable_bound::VariableBound>,
        read: u64,
    }

    impl Classes {
        /// Creates a classification reading from `sides`, `bounds`, and nonzeros `read`.
        pub fn new(
            sides: Vec<Class>,
            bounds: Vec<variable_bound::VariableBound>,
            read: u64,
        ) -> Classes {
            Classes {
                sides,
                bounds,
                read,
            }
        }

        /// Concatenates partial classification readings in order, summing their nonzero counts.
        pub fn joined(parts: Vec<Classes>) -> Classes {
            let read = parts
                .iter()
                .fold(0_u64, |read, part| read.saturating_add(part.read));
            let (sides, bounds): (Vec<Vec<Class>>, Vec<Vec<variable_bound::VariableBound>>) = parts
                .into_iter()
                .map(|part| (part.sides, part.bounds))
                .unzip();

            Classes {
                sides: sides.into_iter().flatten().collect(),
                bounds: bounds.into_iter().flatten().collect(),
                read,
            }
        }

        /// Returns all classified finite row sides.
        pub fn sides(&self) -> &[Class] {
            &self.sides
        }

        /// Returns all two-column variable bounds extracted during classification.
        pub fn bounds(&self) -> &[variable_bound::VariableBound] {
            &self.bounds
        }

        /// Returns the number of matrix nonzeros scanned to produce this reading.
        pub fn read(&self) -> u64 {
            self.read
        }
    }

    /// Compact bitset of [`Property`] flags exhibited by a row side.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Properties {
        bits: u16,
    }

    impl Properties {
        /// Builds a property set from an iterator of [`Property`] values.
        pub fn of(properties: impl IntoIterator<Item = Property>) -> Properties {
            Properties {
                bits: properties
                    .into_iter()
                    .fold(0, |bits, property| bits | property.bit()),
            }
        }

        /// Returns whether `property` is present in this set.
        pub fn has(self, property: Property) -> bool {
            self.bits & property.bit() != 0
        }

        /// Iterates over all present properties in declaration order.
        pub fn iter(self) -> impl Iterator<Item = Property> {
            Property::ALL
                .into_iter()
                .filter(move |property| self.has(*property))
        }

        /// Returns whether no properties are set.
        pub fn is_empty(self) -> bool {
            self.bits == 0
        }
    }

    /// Structural pattern recognized on a normalized finite row side.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Property {
        /// Every unfixed column is binary (`[0, 1]` integer).
        Binary,
        /// Binary with all unit coefficients and an integral gcd-divided right-hand side.
        UnitBinary,
        /// Binary and not [`Property::UnitBinary`].
        Knapsack,
        /// Contains both binary and non-binary columns, with all non-binary columns finitely boxed.
        MixedBinary,
        /// Two-column variable bound with integral-hull box alignment.
        VariableBound,
        /// Contains a finitely boxed non-binary column carrying a known variable upper bound.
        FlowLike,
        /// All unfixed columns are finitely boxed integers, at least one non-binary.
        IntegerKnapsack,
        /// General finitely lower-bounded row outside the specialized integral/mixed-binary classes.
        General,
        /// At least one column can drive row activity to `-infinity`.
        Unbounded,
    }

    impl Property {
        /// All [`Property`] variants in canonical declaration order.
        pub const ALL: [Property; 9] = [
            Property::Binary,
            Property::UnitBinary,
            Property::Knapsack,
            Property::MixedBinary,
            Property::VariableBound,
            Property::FlowLike,
            Property::IntegerKnapsack,
            Property::General,
            Property::Unbounded,
        ];

        /// Returns a human-readable lowercase label for this property.
        pub fn name(self) -> &'static str {
            match self {
                Property::Binary => "binary",
                Property::UnitBinary => "unit binary",
                Property::Knapsack => "knapsack",
                Property::MixedBinary => "mixed binary",
                Property::VariableBound => "variable bound",
                Property::FlowLike => "flow like",
                Property::IntegerKnapsack => "integer knapsack",
                Property::General => "general",
                Property::Unbounded => "unbounded",
            }
        }

        pub(crate) fn bit(self) -> u16 {
            1 << (self as u16)
        }
    }

    /// Classification status of a finite row side.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Standing {
        /// Active multi-column row side eligible for structural passes and separation.
        Candidate,
        /// Maximum activity over the boxes already satisfies the side.
        Redundant,
        /// Fewer than two unfixed columns remain (equivalent to a bound or constant).
        Bound,
        /// Exact `i128` normalization overflowed.
        Unrepresentable,
        /// Minimum activity over the boxes already violates the side.
        Infeasible,
    }
}
pub mod classified {
    //! Per-level cache of row-side classification readings.

    use crate::lp::structure::{class, classifier};
    use crate::lp::{boxes, domain, map};
    use crate::model::{problem, row};

    /// Memoizes per-row [`class::Classes`] at a level's root across multiple readers.
    ///
    /// Automatically clears whenever the problem row count, column boxes, column map, or problem row
    /// ranges differ from the cached key.
    #[derive(Clone, Debug, Default)]
    pub struct Classified {
        key: Option<CacheKey>,
        rows: Vec<Option<class::Classes>>,
    }

    impl Classified {
        /// Opens a memoizing [`Reader`] over `problem` and `boxes`, invalidating the cache if the
        /// boxes or row layout changed.
        pub fn reader<'c>(
            &'c mut self,
            problem: &'c problem::MipProblem,
            boxes: &'c boxes::Boxes,
        ) -> Reader<'c> {
            let count = problem.rows().len();
            let same = self.key.as_ref().is_some_and(|key| {
                key.rows == count
                    && key.columns.as_slice() == boxes.columns()
                    && key.map == *boxes.map()
                    && key.ranges.as_slice() == boxes.problem_rows()
            });
            if !same {
                self.key = Some(CacheKey {
                    rows: count,
                    columns: boxes.columns().to_vec(),
                    map: boxes.map().clone(),
                    ranges: boxes.problem_rows().to_vec(),
                });
                self.rows.clear();
                self.rows.resize(count, None);
            }

            Reader::new(problem, boxes, &mut self.rows)
        }
    }

    /// Memoizing per-row classification reader backed by [`Classified`].
    ///
    /// Returns identical [`class::Classes`] (including scanned nonzero counts) whether served from
    /// the cache or freshly classified.
    pub struct Reader<'c> {
        classifier: classifier::Classifier<'c>,
        rows: &'c mut Vec<Option<class::Classes>>,
    }

    impl<'c> Reader<'c> {
        /// Returns the structural classification of problem row `id`, caching it on first read.
        pub fn row(&mut self, id: row::Id) -> class::Classes {
            match self.rows.get_mut(id.slot()) {
                Some(Some(kept)) => kept.clone(),
                Some(slot) => {
                    let classes = self.classifier.row(id);
                    *slot = Some(classes.clone());
                    classes
                }
                None => self.classifier.row(id),
            }
        }

        pub(crate) fn new(
            problem: &'c problem::MipProblem,
            boxes: &'c boxes::Boxes,
            rows: &'c mut Vec<Option<class::Classes>>,
        ) -> Reader<'c> {
            Reader {
                classifier: classifier::Classifier::new(problem, boxes, None),
                rows,
            }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct CacheKey {
        rows: usize,
        columns: Vec<domain::Interval>,
        map: map::Map,
        ranges: Vec<domain::Interval>,
    }
}
pub mod classifier {
    //! Row-side structural classifier over problem rows and root boxes.
    //!
    //! # References
    //!
    //! - A. Gleixner, G. Hendel, G. Gamrath, T. Achterberg, M. Bastubbe, T. Berthold, P. Christophel, K. Jarck, T. Koch, J. Linderoth, M. Lübbecke, H. D. Mittelmann, D. Ozyurt, T. K. Ralphs, D. Salvagnin, Y. Shinano (2021). MIPLIB 2017: data-driven compilation of the 6th mixed-integer programming library. Mathematical Programming Computation 13(3):443-490.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.
    //! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
    //! - Sanjeeb Dash, Oktay Günlük, Andrea Lodi (2010). MIR closures of polyhedral sets. Mathematical Programming 121(1):33-60.

    use milp_simplex::{bound, column as engine_column};

    use crate::lp::structure::{class, inequality, variable_bound, vub};
    use crate::lp::{boxes, column, domain};
    use crate::model::column as core_column;
    use crate::model::{problem, row};

    /// Classifies finite sides of problem rows at a level's root from coefficients, integrality,
    /// boxes, and optional variable upper bounds.
    #[derive(Clone, Copy, Debug)]
    pub struct Classifier<'a> {
        problem: &'a problem::MipProblem,
        boxes: &'a boxes::Boxes,
        vubs: Option<&'a vub::Vubs>,
    }

    impl<'a> Classifier<'a> {
        /// Creates a row classifier over `problem`, root `boxes`, and optional detected `vubs`.
        pub fn new(
            problem: &'a problem::MipProblem,
            boxes: &'a boxes::Boxes,
            vubs: Option<&'a vub::Vubs>,
        ) -> Classifier<'a> {
            Classifier {
                problem,
                boxes,
                vubs,
            }
        }

        /// Classifies every finite side of every row in the problem in canonical row order.
        pub fn classes(&self) -> class::Classes {
            let mut sides = Vec::new();
            let mut bounds = Vec::new();
            let mut read = 0_u64;
            let mut scratch = Scratch::default();
            for (id, _) in self.problem.rows().iter() {
                read = read.saturating_add(self.classify_row_into(
                    id,
                    &mut sides,
                    &mut bounds,
                    &mut scratch,
                ));
            }

            class::Classes::new(sides, bounds, read)
        }

        /// Classifies the finite sides of problem row `id` (upper before lower), extracting any
        /// two-column variable bounds and counting the row's nonzeros once.
        pub fn row(&self, id: row::Id) -> class::Classes {
            let mut sides = Vec::new();
            let mut bounds = Vec::new();
            let mut scratch = Scratch::default();
            let read = self.classify_row_into(id, &mut sides, &mut bounds, &mut scratch);

            class::Classes::new(sides, bounds, read)
        }

        fn classify_row_into(
            &self,
            id: row::Id,
            sides: &mut Vec<class::Class>,
            bounds: &mut Vec<variable_bound::VariableBound>,
            scratch: &mut Scratch,
        ) -> u64 {
            let (Some(listed), Some(range)) = (
                self.problem.rows().get(id),
                self.boxes.problem_row_sides(id),
            ) else {
                return 0;
            };
            let has_upper = !range.1.is_free();
            let has_lower = !range.0.is_free();
            if !has_upper && !has_lower {
                return 0;
            }
            scratch.terms.clear();
            let mapped = listed.terms().iter().try_for_each(|(col, value)| {
                let mapped_col = self.boxes.map().column(*col)?;
                scratch.terms.push((mapped_col, i128::from(*value)));

                Some(())
            });
            for side in [bound::Side::Upper, bound::Side::Lower] {
                let is_finite = match side {
                    bound::Side::Upper => has_upper,
                    bound::Side::Lower => has_lower,
                };
                if !is_finite {
                    continue;
                }
                let written = mapped.and_then(|()| {
                    inequality::Inequality::of_side(scratch.terms.iter().copied(), side, range)
                });

                self.classify_side_into(
                    id,
                    side,
                    written.as_ref(),
                    sides,
                    bounds,
                    &mut scratch.normal,
                );
            }

            listed.terms().len() as u64
        }

        fn classify_side_into(
            &self,
            id: row::Id,
            side: bound::Side,
            written: Option<&inequality::Inequality>,
            sides: &mut Vec<class::Class>,
            bounds: &mut Vec<variable_bound::VariableBound>,
            normal_terms: &mut Vec<(column::Id, Term)>,
        ) {
            let unrepresentable = class::Class::new(
                id,
                side,
                class::Standing::Unrepresentable,
                class::Properties::default(),
                0,
                0,
                0,
            );
            let Some(written) = written else {
                sides.push(unrepresentable);
                return;
            };
            let Some(normal) = Normal::fill_into(written, self.boxes, normal_terms) else {
                sides.push(unrepresentable);
                return;
            };
            let Some(standing) = normal.standing() else {
                sides.push(unrepresentable);
                return;
            };
            let shown = match standing {
                class::Standing::Candidate => normal.properties(self.vubs),
                _ => Some(class::Properties::default()),
            };
            let Some(shown) = shown else {
                sides.push(unrepresentable);
                return;
            };
            let start = bounds.len();
            if matches!(
                standing,
                class::Standing::Candidate | class::Standing::Bound
            ) {
                self.push_bounds(id, side, written, bounds);
            }

            let written_bound = (standing == class::Standing::Candidate
                && bounds.iter().skip(start).any(|bound| self.hull(bound)))
            .then_some(class::Property::VariableBound);
            sides.push(class::Class::new(
                id,
                side,
                standing,
                class::Properties::of(shown.iter().chain(written_bound)),
                normal.length(),
                normal.binaries(),
                normal.integers(),
            ));
        }

        fn hull(&self, bound: &variable_bound::VariableBound) -> bool {
            let Some(range) = self.boxes.finite_column(bound.x()) else {
                return false;
            };
            let integer =
                self.boxes.map().integrality(bound.x()) == Some(core_column::Integrality::Integer);
            let reaches = bound
                .a()
                .unsigned_abs()
                .saturating_mul(u128::from(range.upper().max(0).unsigned_abs()))
                >= bound.u().unsigned_abs();
            let whole = !integer || bound.u().checked_rem(bound.a()) == Some(0);

            bound.bounds() && range.lower() <= 0 && reaches && whole
        }

        fn push_bounds(
            &self,
            id: row::Id,
            side: bound::Side,
            written: &inequality::Inequality,
            out: &mut Vec<variable_bound::VariableBound>,
        ) {
            let mut terms = written.terms();
            let (Some(first), Some(second), None) = (terms.next(), terms.next(), terms.next())
            else {
                return;
            };
            let binary = |col: column::Id| {
                self.boxes
                    .finite_column(col)
                    .is_some_and(|range| range.lower() == 0 && range.upper() == 1)
                    && self.boxes.map().integrality(col) == Some(core_column::Integrality::Integer)
            };

            for ((x, a), (y, coefficient)) in [(first, second), (second, first)] {
                if !binary(y) {
                    continue;
                }
                // A free lower side of x is no bound to state the record with.
                let Some(lower) = self
                    .boxes
                    .column(x)
                    .filter(|_| !self.boxes.column_steering(x).lower)
                    .map(|interval| interval.lower())
                else {
                    continue;
                };
                let Some(negated) = coefficient.checked_neg() else {
                    continue;
                };
                out.push(variable_bound::VariableBound::new(
                    id,
                    side,
                    (x, a),
                    (y, negated),
                    written.upper(),
                    lower,
                ));
            }
        }
    }

    #[derive(Default)]
    struct Scratch {
        terms: Vec<(column::Id, i128)>,
        normal: Vec<(column::Id, Term)>,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Normal {
        terms: Vec<(column::Id, Term)>,
        upper: i128,
        dropped: i128,
    }

    impl Normal {
        pub(crate) fn of(side: &inequality::Inequality, boxes: &boxes::Boxes) -> Option<Normal> {
            let mut terms = Vec::new();
            let (upper, dropped) = {
                let view = Normal::fill_into(side, boxes, &mut terms)?;
                (view.upper, view.dropped)
            };

            Some(Normal {
                terms,
                upper,
                dropped,
            })
        }

        fn fill_into<'t>(
            side: &inequality::Inequality,
            boxes: &boxes::Boxes,
            terms: &'t mut Vec<(column::Id, Term)>,
        ) -> Option<NormalView<'t>> {
            terms.clear();
            let mut upper = side.upper();
            for (id, coefficient) in side.terms() {
                let range = boxes.column(id)?;
                let sides = boxes.column_sides(id)?;
                let integrality = boxes.map().integrality(id)?;
                let term = Term::new(coefficient, range, sides, integrality);
                let fixed =
                    sides.0.finite().is_some() && sides.1.finite().is_some() && range.fixed();
                if fixed {
                    let folded = term.coefficient().checked_mul(i128::from(range.lower()))?;
                    upper = upper.checked_sub(folded)?;
                    continue;
                }
                if term.binary() && term.coefficient() < 0 {
                    terms.push((id, term.divided(-1)?));
                    upper = upper.checked_sub(term.coefficient())?;
                } else {
                    terms.push((id, term));
                }
            }
            let divisor = match terms.iter().all(|(_, term)| term.integer()) {
                true => terms.iter().fold(0_i128, |divisor, (_, term)| {
                    Normal::gcd(divisor, term.coefficient())
                }),
                false => 1,
            };
            let (upper, dropped) = if divisor <= 1 {
                (upper, 0)
            } else {
                for (_, term) in terms.iter_mut() {
                    *term = term.divided(divisor)?;
                }

                (
                    upper.checked_div_euclid(divisor)?,
                    upper.checked_rem_euclid(divisor)?,
                )
            };

            Some(NormalView {
                terms,
                upper,
                dropped,
            })
        }

        pub(crate) fn terms(&self) -> &[(column::Id, Term)] {
            &self.terms
        }

        pub(crate) fn upper(&self) -> i128 {
            self.upper
        }

        fn gcd(left: i128, right: i128) -> i128 {
            i128::try_from(milp_exact::integer::gcd_i128(left, right)).unwrap_or(0)
        }
    }

    struct NormalView<'t> {
        terms: &'t [(column::Id, Term)],
        upper: i128,
        dropped: i128,
    }

    impl NormalView<'_> {
        fn length(&self) -> usize {
            self.terms.len()
        }

        fn binaries(&self) -> usize {
            self.terms.iter().filter(|(_, term)| term.binary()).count()
        }

        fn integers(&self) -> usize {
            self.terms.iter().filter(|(_, term)| term.integer()).count()
        }

        fn standing(&self) -> Option<class::Standing> {
            if self.terms.len() < 2 {
                return Some(class::Standing::Bound);
            }

            let (least, most) = self.activity()?;

            Some(match (least, most) {
                (_, Some(most)) if most <= self.upper => class::Standing::Redundant,
                (Some(least), _) if least > self.upper => class::Standing::Infeasible,
                _ => class::Standing::Candidate,
            })
        }

        fn properties(&self, vubs: Option<&vub::Vubs>) -> Option<class::Properties> {
            let (least, _) = self.activity()?;
            if least.is_none() {
                return Some(class::Properties::of([class::Property::Unbounded]));
            }

            let terms = || self.terms.iter().map(|(_, term)| term);
            let binary = terms().all(Term::binary);
            let some_binary = terms().any(Term::binary);
            let others_bounded = terms().filter(|term| !term.binary()).all(Term::bounded);
            let bounded = terms().all(Term::bounded);
            let unit = terms().all(|term| term.coefficient() == 1) && self.dropped == 0;
            let mixed = some_binary && !binary && others_bounded;
            let integer =
                terms().all(Term::integer) && terms().any(|term| !term.binary()) && bounded;
            let flow = bounded
                && vubs.is_some_and(|vubs| {
                    self.terms
                        .iter()
                        .any(|(id, term)| !term.binary() && vubs.of(*id).is_some())
                });
            let found = [
                (binary, class::Property::Binary),
                (binary && unit, class::Property::UnitBinary),
                (binary && !unit, class::Property::Knapsack),
                (mixed, class::Property::MixedBinary),
                (flow, class::Property::FlowLike),
                (integer, class::Property::IntegerKnapsack),
                (!binary && !mixed && !integer, class::Property::General),
            ];

            Some(class::Properties::of(
                found
                    .into_iter()
                    .filter(|(holds, _)| *holds)
                    .map(|(_, property)| property),
            ))
        }

        fn activity(&self) -> Option<(Option<i128>, Option<i128>)> {
            self.terms
                .iter()
                .try_fold((Some(0_i128), Some(0_i128)), |(least, most), (_, term)| {
                    let (low, high) = term.ends()?;
                    let add = |sum: Option<i128>, end: Option<i128>| match (sum, end) {
                        (Some(sum), Some(end)) => sum.checked_add(end).map(Some),
                        _ => Some(None),
                    };

                    Some((add(least, low)?, add(most, high)?))
                })
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Term {
        coefficient: i128,
        range: domain::Interval,
        sides: (core_column::Side, core_column::Side),
        integrality: core_column::Integrality,
    }

    impl Term {
        fn new(
            coefficient: i128,
            range: domain::Interval,
            sides: (core_column::Side, core_column::Side),
            integrality: core_column::Integrality,
        ) -> Term {
            Term {
                coefficient,
                range,
                sides,
                integrality,
            }
        }

        pub(crate) fn coefficient(&self) -> i128 {
            self.coefficient
        }

        pub(crate) fn range(&self) -> domain::Interval {
            self.range
        }

        pub(crate) fn integer(&self) -> bool {
            self.integrality == core_column::Integrality::Integer
        }

        pub(crate) fn binary(&self) -> bool {
            self.integer()
                && self.sides == (core_column::Side::Finite(0), core_column::Side::Finite(1))
        }

        fn bounded(&self) -> bool {
            !self.sides.0.is_free() && !self.sides.1.is_free()
        }

        pub(crate) fn ends(&self) -> Option<(Option<i128>, Option<i128>)> {
            let limit = engine_column::Bounds::LIMIT.unsigned_abs();
            let at = |bound: core_column::Side| match bound {
                core_column::Side::Finite(bound) if bound.unsigned_abs() < limit => {
                    self.coefficient.checked_mul(i128::from(bound)).map(Some)
                }
                core_column::Side::Finite(_) | core_column::Side::Free => Some(None),
            };
            let (lower, upper) = (at(self.sides.0)?, at(self.sides.1)?);

            Some(match self.coefficient > 0 {
                true => (lower, upper),
                false => (upper, lower),
            })
        }

        fn divided(self, divisor: i128) -> Option<Term> {
            Some(Term {
                coefficient: self.coefficient.checked_div(divisor)?,
                ..self
            })
        }
    }

    #[cfg(test)]
    mod tests {
        use std::collections::BTreeMap;
        use std::sync::Arc;

        use milp_simplex::{bound, column as engine_column, row};

        use crate::lp::structure::{class, classifier, inequality, variable_bound, vub};
        use crate::lp::{self, boxes, column, formulation};
        use crate::model::column as core_column;
        use crate::model::row as core_row;
        use crate::model::{builder, level, problem};

        mod free {
            use std::sync::Arc;

            use milp_simplex::{bound, row};

            use crate::lp::structure::{classifier, inequality};
            use crate::lp::{self, boxes, change, formulation, trail};
            use crate::model::row as core_row;
            use crate::model::{builder, column, level};

            // x integer with its lower side free and its upper at 0, two binaries, and x + y1 + y2 ≤ 1. A
            // branch puts x's upper side on the value its free lower side steers at, so the engine holds x at
            // one value while x still reaches every value below it: the side read keeps x's term, rather than
            // folding x as a constant into the right side.
            #[test]
            fn a_free_side_held_at_its_steering_value_beside_a_bound_folds_nothing() {
                let mut built = builder::Builder::new();
                for (lower, upper) in [
                    (column::Side::Free, column::Side::Finite(0)),
                    (column::Side::Finite(0), column::Side::Finite(1)),
                    (column::Side::Finite(0), column::Side::Finite(1)),
                ] {
                    built
                        .sided(
                            column::Column::sided(lower, upper, column::Integrality::Integer)
                                .unwrap(),
                        )
                        .unwrap();
                }
                let all: Vec<(column::Id, i64)> =
                    (0..3).map(|slot| (column::Id::new(slot), 1)).collect();
                built
                    .row(
                        all.clone(),
                        row::Range::AtMost(1),
                        core_row::Origin::Model(core_row::Tag::new(0)),
                    )
                    .unwrap();
                let objective = built.objective(all).unwrap();
                built
                    .level(level::Level::new(
                        objective,
                        0,
                        Some(1),
                        level::Rule::Exact,
                        None,
                        level::Position::Last,
                    ))
                    .unwrap();
                let mut lp = lp::NodeLp::new(
                    formulation::Formulation::sided(Arc::new(built.build())).unwrap(),
                );
                let columns: Vec<_> = lp.formulation().map().columns().map(|(id, _)| id).collect();
                let x = *columns.first().unwrap();
                let steering = lp
                    .engine()
                    .bounds(bound::Target::Column(x.column()))
                    .unwrap()
                    .lower();
                assert!(steering < -1);
                lp.tighten(
                    &[change::Change::new(
                        x,
                        milp_simplex::bound::Side::Upper,
                        steering,
                    )],
                    trail::Reason::Branch,
                    1,
                )
                .unwrap();
                let root = boxes::Boxes::read(&lp, &[]).unwrap();
                let at = root.at(&lp, root.validity()).unwrap();
                assert!(at.column(x).unwrap().fixed());
                assert_eq!(
                    at.column_sides(x),
                    Some((column::Side::Free, column::Side::Finite(steering)))
                );

                let written =
                    inequality::Inequality::new(columns.iter().map(|id| (*id, 1_i128)), 1).unwrap();
                let read = classifier::Normal::of(&written, &at).unwrap();
                assert!(read.terms().iter().any(|(id, _)| *id == x));
                assert_eq!(read.upper(), 1);
            }
        }

        const INTEGER: core_column::Integrality = core_column::Integrality::Integer;
        const CONTINUOUS: core_column::Integrality = core_column::Integrality::Continuous;
        const BINARY: (i64, i64, core_column::Integrality) = (0, 1, INTEGER);

        type Columns = Vec<(i64, i64, core_column::Integrality)>;
        type Rows = Vec<(Vec<i64>, row::Range)>;

        // A problem written densely, its node LP and the boxes a level's root reads. The engine clips a
        // one-sided row's open side to its activity, so that side is there and redundant.
        fn read(columns: &Columns, rows: &Rows) -> (lp::NodeLp, boxes::Boxes) {
            let mut built = builder::Builder::new();
            for (lower, upper, integrality) in columns {
                built
                    .column(
                        engine_column::Bounds::new(*lower, *upper).unwrap(),
                        *integrality,
                    )
                    .unwrap();
            }
            for (slot, (terms, range)) in rows.iter().enumerate() {
                let terms = terms
                    .iter()
                    .enumerate()
                    .filter(|(_, value)| **value != 0)
                    .map(|(slot, value)| (core_column::Id::new(slot as u32), *value))
                    .collect();
                built
                    .row(
                        terms,
                        *range,
                        core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                    )
                    .unwrap();
            }
            let objective = built
                .objective(
                    (0..columns.len())
                        .map(|slot| (core_column::Id::new(slot as u32), 1))
                        .collect(),
                )
                .unwrap();
            built
                .level(level::Level::new(
                    objective,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
            let problem: problem::MipProblem = built.build();
            let lp = lp::NodeLp::new(formulation::Formulation::new(Arc::new(problem)).unwrap());
            let boxes = boxes::Boxes::read(&lp, &[]).unwrap();

            (lp, boxes)
        }

        fn classify(columns: &Columns, rows: &Rows, vubs: Option<&vub::Vubs>) -> class::Classes {
            let (lp, boxes) = read(columns, rows);
            classifier::Classifier::new(lp.formulation().problem(), &boxes, vubs).classes()
        }

        fn shows(listed: &[class::Property]) -> class::Properties {
            class::Properties::of(listed.iter().copied())
        }

        // The standing and properties of every side, in order.
        fn sides(
            classes: &class::Classes,
        ) -> Vec<(u32, bound::Side, class::Standing, Vec<class::Property>)> {
            classes
                .sides()
                .iter()
                .map(|class| {
                    (
                        class.row().slot() as u32,
                        class.side(),
                        class.standing(),
                        class.properties().iter().collect(),
                    )
                })
                .collect()
        }

        // Packing and knapsack sides over binaries, once complemented and divided by their gcd; a side
        // the gcd's rounding tightens stays a knapsack, its LP being looser than the unit side's.
        #[test]
        fn binary_sides_are_unit_or_knapsack_after_complementing_and_the_gcd() {
            let columns = vec![BINARY; 3];
            let rows = vec![
                (vec![1, 1, 1], row::Range::AtMost(1)),
                (vec![3, 2, -4], row::Range::AtMost(4)),
                (vec![2, 2, 0], row::Range::AtMost(3)),
                (vec![1, -1, 0], row::Range::Equal(0)),
            ];

            assert_eq!(
                sides(&classify(&columns, &rows, None)),
                vec![
                    (
                        0,
                        bound::Side::Upper,
                        class::Standing::Candidate,
                        vec![class::Property::Binary, class::Property::UnitBinary],
                    ),
                    (0, bound::Side::Lower, class::Standing::Redundant, vec![],),
                    (
                        1,
                        bound::Side::Upper,
                        class::Standing::Candidate,
                        vec![class::Property::Binary, class::Property::Knapsack],
                    ),
                    (1, bound::Side::Lower, class::Standing::Redundant, vec![],),
                    (
                        2,
                        bound::Side::Upper,
                        class::Standing::Candidate,
                        vec![class::Property::Binary, class::Property::Knapsack],
                    ),
                    (2, bound::Side::Lower, class::Standing::Redundant, vec![],),
                    (
                        3,
                        bound::Side::Upper,
                        class::Standing::Candidate,
                        vec![
                            class::Property::Binary,
                            class::Property::UnitBinary,
                            class::Property::VariableBound,
                        ],
                    ),
                    (
                        3,
                        bound::Side::Lower,
                        class::Standing::Candidate,
                        vec![
                            class::Property::Binary,
                            class::Property::UnitBinary,
                            class::Property::VariableBound,
                        ],
                    ),
                ]
            );
        }

        // A fixed column folds into the right side; what is left of one column is a bound, and a side
        // the boxes already meet is redundant.
        #[test]
        fn fixed_columns_fold_and_leave_bounds_and_redundant_sides() {
            let columns = vec![BINARY, BINARY, (1, 1, INTEGER)];
            let rows = vec![
                (vec![1, 1, 1], row::Range::AtMost(2)),
                (vec![1, 0, 1], row::Range::AtMost(1)),
                (vec![1, 1, 0], row::Range::AtMost(5)),
            ];

            assert_eq!(
                sides(&classify(&columns, &rows, None)),
                vec![
                    (
                        0,
                        bound::Side::Upper,
                        class::Standing::Candidate,
                        vec![class::Property::Binary, class::Property::UnitBinary],
                    ),
                    (0, bound::Side::Lower, class::Standing::Redundant, vec![],),
                    (1, bound::Side::Upper, class::Standing::Bound, vec![]),
                    (1, bound::Side::Lower, class::Standing::Bound, vec![]),
                    (2, bound::Side::Upper, class::Standing::Redundant, vec![],),
                    (2, bound::Side::Lower, class::Standing::Redundant, vec![],),
                ]
            );
        }

        // Mixed binary, integer knapsack, general and unbounded sides, with the two-column side read
        // as a variable bound.
        #[test]
        fn mixed_integer_general_and_unbounded_sides() {
            let columns = vec![
                BINARY,
                (0, 4, INTEGER),
                (0, 5, CONTINUOUS),
                (-engine_column::Bounds::LIMIT, 3, CONTINUOUS),
            ];
            let rows = vec![
                (vec![1, 0, 1, 0], row::Range::AtMost(3)),
                (vec![-4, 1, 0, 0], row::Range::AtMost(0)),
                (vec![0, 2, 3, 0], row::Range::AtLeast(4)),
                (vec![1, 1, 0, 1], row::Range::AtMost(2)),
                (vec![0, 1, 1, 0], row::Range::AtMost(6)),
            ];

            assert_eq!(
                sides(&classify(&columns, &rows, None)),
                vec![
                    (
                        0,
                        bound::Side::Upper,
                        class::Standing::Candidate,
                        vec![class::Property::MixedBinary],
                    ),
                    (0, bound::Side::Lower, class::Standing::Redundant, vec![],),
                    (
                        1,
                        bound::Side::Upper,
                        class::Standing::Candidate,
                        vec![
                            class::Property::MixedBinary,
                            class::Property::VariableBound,
                            class::Property::IntegerKnapsack,
                        ],
                    ),
                    (1, bound::Side::Lower, class::Standing::Redundant, vec![],),
                    (2, bound::Side::Upper, class::Standing::Redundant, vec![],),
                    (
                        2,
                        bound::Side::Lower,
                        class::Standing::Candidate,
                        vec![class::Property::General],
                    ),
                    (
                        3,
                        bound::Side::Upper,
                        class::Standing::Candidate,
                        vec![class::Property::Unbounded],
                    ),
                    (
                        4,
                        bound::Side::Upper,
                        class::Standing::Candidate,
                        vec![class::Property::General],
                    ),
                    (4, bound::Side::Lower, class::Standing::Redundant, vec![],),
                ]
            );
        }

        // A side over a column with a variable upper bound is flow like once the bounds are known, and
        // not before.
        #[test]
        fn a_side_over_a_bounded_flow_is_flow_like_once_the_bounds_are_known() {
            let columns = vec![(0, 2, CONTINUOUS), (0, 2, CONTINUOUS), BINARY, BINARY];
            let rows = vec![
                (vec![1, 1, 0, 0], row::Range::AtLeast(3)),
                (vec![1, 0, -2, 0], row::Range::AtMost(0)),
                (vec![0, 1, 0, -2], row::Range::AtMost(0)),
            ];
            let (lp, boxes) = read(&columns, &rows);
            let lp_column =
                |slot: u32| lp.formulation().column(core_column::Id::new(slot)).unwrap();
            let vubs = vub::Vubs::new(BTreeMap::from([
                (lp_column(0), vub::Vub::new(lp_column(2), 2)),
                (lp_column(1), vub::Vub::new(lp_column(3), 2)),
            ]));
            let base = |classes: &class::Classes| {
                classes
                    .sides()
                    .iter()
                    .find(|class| {
                        class.row().slot() == 0 && class.standing() == class::Standing::Candidate
                    })
                    .map(|class| (class.side(), class.properties()))
            };

            assert_eq!(
                base(&classify(&columns, &rows, None)),
                Some((bound::Side::Lower, shows(&[class::Property::General])))
            );
            assert_eq!(
                base(
                    &classifier::Classifier::new(lp.formulation().problem(), &boxes, Some(&vubs))
                        .classes()
                ),
                Some((
                    bound::Side::Lower,
                    shows(&[class::Property::FlowLike, class::Property::General]),
                ))
            );
        }

        // Every two-column side over a binary is read as a variable bound, once per binary; only
        // x − u·y ≤ 0 over an x grounded at zero is narrow.
        #[test]
        fn two_column_sides_are_read_as_variable_bounds_and_only_the_unit_form_is_narrow() {
            let columns = vec![(0, 3, INTEGER), BINARY, BINARY, (-1, 3, CONTINUOUS)];
            let rows = vec![
                (vec![1, -3, 0, 0], row::Range::AtMost(0)),
                (vec![2, -3, 0, 0], row::Range::AtMost(0)),
                (vec![1, -3, 0, 0], row::Range::AtMost(1)),
                (vec![0, 1, -1, 0], row::Range::AtMost(0)),
                (vec![0, -2, 0, 1], row::Range::AtMost(0)),
            ];
            let (lp, boxes) = read(&columns, &rows);
            let lp_column =
                |slot: u32| lp.formulation().column(core_column::Id::new(slot)).unwrap();
            let classes =
                classifier::Classifier::new(lp.formulation().problem(), &boxes, None).classes();
            let read: Vec<(
                usize,
                column::Id,
                i128,
                column::Id,
                i128,
                i128,
                variable_bound::Width,
            )> = classes
                .bounds()
                .iter()
                .map(|bound: &variable_bound::VariableBound| {
                    (
                        bound.row().slot(),
                        bound.x(),
                        bound.a(),
                        bound.y(),
                        bound.u(),
                        bound.rhs(),
                        bound.width(),
                    )
                })
                .collect();

            assert_eq!(
                read,
                vec![
                    (
                        0,
                        lp_column(0),
                        1,
                        lp_column(1),
                        3,
                        0,
                        variable_bound::Width::Narrow
                    ),
                    (
                        1,
                        lp_column(0),
                        2,
                        lp_column(1),
                        3,
                        0,
                        variable_bound::Width::Wide
                    ),
                    (
                        2,
                        lp_column(0),
                        1,
                        lp_column(1),
                        3,
                        1,
                        variable_bound::Width::Wide
                    ),
                    (
                        3,
                        lp_column(1),
                        1,
                        lp_column(2),
                        1,
                        0,
                        variable_bound::Width::Narrow
                    ),
                    (
                        3,
                        lp_column(2),
                        -1,
                        lp_column(1),
                        -1,
                        0,
                        variable_bound::Width::Wide
                    ),
                    (
                        4,
                        lp_column(3),
                        1,
                        lp_column(1),
                        2,
                        0,
                        variable_bound::Width::Wide
                    ),
                ]
            );
        }

        // A two-column side over a binary shows the variable bound property only where it and the boxes
        // are their own hull: x's box holds zero and reaches the factor, whole for an integer x.
        #[test]
        fn a_variable_bound_short_of_its_box_or_factor_is_not_its_own_hull() {
            let columns = vec![
                (0, 3, CONTINUOUS),
                BINARY,
                (0, 3, INTEGER),
                (1, 3, CONTINUOUS),
                (0, 5, CONTINUOUS),
            ];
            let rows = vec![
                (vec![1, -5, 0, 0, 0], row::Range::AtMost(0)),
                (vec![0, -5, 2, 0, 0], row::Range::AtMost(0)),
                (vec![0, -3, 0, 1, 0], row::Range::AtMost(0)),
                (vec![0, -5, 0, 0, 1], row::Range::AtMost(0)),
                (vec![0, -6, 0, 0, 1], row::Range::AtLeast(0)),
                (vec![0, -2, 0, 0, 1], row::Range::AtLeast(0)),
            ];
            let candidates: Vec<(u32, bound::Side, Vec<class::Property>)> =
                sides(&classify(&columns, &rows, None))
                    .into_iter()
                    .filter(|(_, _, standing, _)| *standing == class::Standing::Candidate)
                    .map(|(row, side, _, shown)| (row, side, shown))
                    .collect();

            assert_eq!(
                candidates,
                vec![
                    (0, bound::Side::Upper, vec![class::Property::MixedBinary]),
                    (
                        1,
                        bound::Side::Upper,
                        vec![
                            class::Property::MixedBinary,
                            class::Property::IntegerKnapsack,
                        ],
                    ),
                    (2, bound::Side::Upper, vec![class::Property::MixedBinary]),
                    (
                        3,
                        bound::Side::Upper,
                        vec![class::Property::MixedBinary, class::Property::VariableBound,],
                    ),
                    (4, bound::Side::Lower, vec![class::Property::MixedBinary]),
                    (
                        5,
                        bound::Side::Lower,
                        vec![class::Property::MixedBinary, class::Property::VariableBound,],
                    ),
                ]
            );
        }

        // The exact side reads a node LP row and a problem row alike.
        #[test]
        fn a_side_of_a_node_lp_row_reads_as_its_problem_row() {
            let columns = vec![(0, 3, INTEGER), BINARY, (0, 2, CONTINUOUS)];
            let rows = vec![
                (vec![2, -1, 3], row::Range::between(-1, 4).unwrap()),
                (vec![1, 1, 0], row::Range::AtLeast(1)),
            ];
            let (lp, boxes) = read(&columns, &rows);
            let problem = lp.formulation().problem();
            for row in lp.formulation().rows() {
                let crate::lp::row::Origin::Problem(id) = row.origin() else {
                    continue;
                };
                for side in [bound::Side::Upper, bound::Side::Lower] {
                    assert_eq!(
                        inequality::Inequality::of_row(
                            row,
                            side,
                            boxes.row_sides(row.id()).unwrap()
                        ),
                        problem.rows().get(id).and_then(|written| {
                            inequality::Inequality::of_side(
                                inequality::Inequality::problem_terms(written, &boxes)?,
                                side,
                                boxes.problem_row_sides(id)?,
                            )
                        })
                    );
                }
            }
        }
    }
}
pub mod clique {
    //! Binary literal cliques and clique-based node domain propagation.
    //!
    //! # References
    //!
    //! - Alper Atamtürk, George L. Nemhauser, Martin W. P. Savelsbergh (2000). Conflict graphs in solving integer programming problems. European Journal of Operational Research 121(1):40-55.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use std::collections::BTreeSet;

    use crate::lp::structure::{store, support};
    use crate::lp::{change, column, domain, literal, trail};
    use crate::model::level;
    use crate::space::validity;

    /// A set of binary literals of which at most one (or exactly one) holds simultaneously.
    ///
    /// Members are stored in canonical literal order alongside the originating [`support::Support`]
    /// row side and [`validity::Validity`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Clique {
        members: Vec<literal::Literal>,
        kind: Kind,
        support: support::Support,
        validity: validity::Validity,
    }

    impl Clique {
        /// Creates a clique over `members` with cardinality `kind`, row `support`, and `validity`.
        pub fn new(
            members: Vec<literal::Literal>,
            kind: Kind,
            support: support::Support,
            validity: validity::Validity,
        ) -> Clique {
            Clique {
                members,
                kind,
                support,
                validity,
            }
        }

        /// Returns the clique's binary literals in canonical order.
        pub fn members(&self) -> &[literal::Literal] {
            &self.members
        }

        /// Returns whether at most one or exactly one member must be true.
        pub fn kind(&self) -> Kind {
            self.kind
        }

        /// Returns the problem row side supporting this clique.
        pub fn support(&self) -> support::Support {
            self.support
        }

        /// Returns the validity scope under which this clique holds.
        pub fn validity(&self) -> validity::Validity {
            self.validity
        }

        /// Returns whether `self` and `other` represent the same clique from the same row side,
        /// ignoring validity scope.
        pub fn same(&self, other: &Clique) -> bool {
            self.members == other.members
                && self.kind == other.kind
                && self.support == other.support
        }
    }

    /// Cardinality sense of a [`Clique`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Kind {
        /// Sum of member literals is at most 1.
        AtMostOne,
        /// Sum of member literals is exactly 1.
        ExactlyOne,
    }

    /// Propagates stored [`Clique`] records over a search node's [`domain::Domain`].
    ///
    /// Stops between cliques once `cap` member literals have been inspected.
    #[derive(Clone, Copy, Debug)]
    pub struct Propagator<'a> {
        store: &'a store::Store,
        level: level::Id,
        cap: u64,
    }

    impl<'a> Propagator<'a> {
        /// Creates a clique propagator reading `store` at `level`, capped at `cap` member reads.
        pub fn new(store: &'a store::Store, level: level::Id, cap: u64) -> Propagator<'a> {
            Propagator { store, level, cap }
        }

        /// Sweeps cliques in store order over `start`, returning tightened boxes or a conflict.
        pub fn run(&self, start: domain::Domain) -> store::Deduced {
            let (mut boxes, steering) = start.into_parts();
            let mut readings = Vec::new();
            let mut touched = 0_u64;

            for (place, record) in self.store.cliques().iter().enumerate() {
                if touched >= self.cap {
                    break;
                }
                touched = touched.saturating_add(record.members().len() as u64);
                if let Step::Empty(reason) = self.evaluate(place, record, &mut boxes, &mut readings)
                {
                    return store::Deduced::Empty {
                        reason,
                        readings,
                        touched,
                    };
                }
            }

            store::Deduced::Tightened {
                domain: domain::Domain::steered(boxes, steering),
                readings,
                touched,
            }
        }

        /// Propagates cliques to fixpoint over `start` using the store's column adjacency index.
        ///
        /// When `changed` is `Some(columns)`, seeds propagation strictly from decided binary columns
        /// in `columns`; when `changed` is `None`, seeds from all binary columns already decided in
        /// `start` (plus any unit or empty [`Kind::ExactlyOne`] cliques). Newly tightened clique
        /// members wake incident cliques in canonical record-index order until fixpoint or until `cap`
        /// member literals have been inspected.
        pub fn run_changed(
            &self,
            start: domain::Domain,
            changed: Option<&[column::Id]>,
        ) -> store::Deduced {
            if self.store.cliques().is_empty() || self.cap == 0 || matches!(changed, Some([])) {
                return store::Deduced::Tightened {
                    domain: start,
                    readings: Vec::new(),
                    touched: 0,
                };
            }

            let (mut boxes, steering) = start.into_parts();
            let mut pending = BTreeSet::new();
            match changed {
                Some(columns) => {
                    for &col in columns {
                        if boxes
                            .get(col.slot())
                            .is_some_and(|b| b.lower() >= 1 || b.upper() <= 0)
                        {
                            pending.extend(self.store.cliques_of(col).iter().copied());
                        }
                    }
                }
                None => {
                    pending.extend(self.store.unit_exactly_one().iter().copied());
                    for (slot, interval) in boxes.iter().enumerate() {
                        if interval.lower() >= 1 || interval.upper() <= 0 {
                            pending.extend(self.store.cliques_of_slot(slot).iter().copied());
                        }
                    }
                }
            }

            let mut readings = Vec::new();
            let mut touched = 0_u64;
            while let Some(place) = pending.pop_first() {
                let Some(record) = self.store.cliques().get(place) else {
                    continue;
                };
                if touched >= self.cap {
                    break;
                }
                touched = touched.saturating_add(record.members().len() as u64);
                match self.evaluate(place, record, &mut boxes, &mut readings) {
                    Step::Skipped => {}
                    Step::Tightened => {
                        if let Some(last) = readings.last() {
                            for change in last.changes() {
                                for &other in self.store.cliques_of(change.column()) {
                                    if other != place {
                                        pending.insert(other);
                                    }
                                }
                            }
                        }
                    }
                    Step::Empty(reason) => {
                        return store::Deduced::Empty {
                            reason,
                            readings,
                            touched,
                        };
                    }
                }
            }

            store::Deduced::Tightened {
                domain: domain::Domain::steered(boxes, steering),
                readings,
                touched,
            }
        }

        fn evaluate(
            &self,
            place: usize,
            record: &Clique,
            boxes: &mut [domain::Interval],
            readings: &mut Vec<store::Reading>,
        ) -> Step {
            if !record.validity().reach().holds_at(self.level) {
                return Step::Skipped;
            }
            let at = trail::Reason::Clique(trail::CliqueRef::new(place));
            let mut first_true: Option<literal::Literal> = None;
            let mut second_true = false;
            let mut first_unfixed: Option<literal::Literal> = None;
            let mut unfixed_count = 0_usize;

            for &member in record.members() {
                let interval = boxes.get(member.column().slot());
                let is_true = interval.is_some_and(|i| member.truth().met(i.lower(), i.upper()));
                if is_true {
                    if first_true.is_some() {
                        second_true = true;
                        break;
                    }
                    first_true = Some(member);
                    continue;
                }
                let is_false = interval.is_some_and(|i| member.falsity().met(i.lower(), i.upper()));
                if !is_false {
                    if first_unfixed.is_none() {
                        first_unfixed = Some(member);
                    }
                    unfixed_count = unfixed_count.saturating_add(1);
                }
            }

            if second_true
                || (first_true.is_none() && unfixed_count == 0 && record.kind() == Kind::ExactlyOne)
            {
                return Step::Empty(at);
            }

            let (changes, triggers): (Vec<change::Change>, Vec<change::Change>) =
                if let Some(truth) = first_true {
                    if unfixed_count == 0 {
                        return Step::Skipped;
                    }
                    let mut changes = Vec::with_capacity(unfixed_count);
                    for &member in record.members() {
                        let interval = boxes.get(member.column().slot());
                        let is_true =
                            interval.is_some_and(|i| member.truth().met(i.lower(), i.upper()));
                        let is_false =
                            interval.is_some_and(|i| member.falsity().met(i.lower(), i.upper()));
                        if !is_true && !is_false {
                            changes.push(member.falsity());
                        }
                    }

                    (changes, vec![truth.truth()])
                } else if unfixed_count == 1
                    && record.kind() == Kind::ExactlyOne
                    && let Some(last) = first_unfixed
                {
                    let triggers: Vec<change::Change> = record
                        .members()
                        .iter()
                        .filter(|member| **member != last)
                        .map(literal::Literal::falsity)
                        .collect();

                    (vec![last.truth()], triggers)
                } else {
                    return Step::Skipped;
                };

            for change in &changes {
                if let Some(interval) = boxes.get_mut(change.column().slot()) {
                    *interval = interval.narrowed(change);
                }
            }
            readings.push(store::Reading::new(at, changes, triggers));

            Step::Tightened
        }
    }

    enum Step {
        Skipped,
        Tightened,
        Empty(trail::Reason),
    }
}
pub mod conflict {
    //! Binary literal conflict graph and knapsack clique extraction.
    //!
    //! # References
    //!
    //! - Alper Atamtürk, George L. Nemhauser, Martin W. P. Savelsbergh (2000). Conflict graphs in solving integer programming problems. European Journal of Operational Research 121(1):40-55.
    //! - Samuel Souza Brito, Haroldo Gambini Santos (2021). Preprocessing and cutting planes with conflict graphs. Computers & Operations Research 128:105176.

    use std::collections::BTreeMap;

    use crate::cut;
    use crate::lp::structure::inequality;
    use crate::lp::{binary, boxes, literal};

    /// Clique-indexed conflict graph over binary literals.
    ///
    /// Two literals are adjacent when they appear together in at least one extracted clique,
    /// proving they cannot both equal `1` simultaneously.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct ConflictGraph {
        cliques: Vec<Vec<literal::Literal>>,
        members: BTreeMap<literal::Literal, Vec<usize>>,
    }

    impl ConflictGraph {
        /// Builds a conflict graph indexing `cliques` in the order given.
        pub fn new(cliques: Vec<Vec<literal::Literal>>) -> ConflictGraph {
            let members = cliques.iter().enumerate().fold(
                BTreeMap::new(),
                |mut members: BTreeMap<literal::Literal, Vec<usize>>, (index, clique)| {
                    for lit in clique {
                        members.entry(*lit).or_default().push(index);
                    }
                    members
                },
            );

            ConflictGraph { cliques, members }
        }

        /// Iterates over all literals belonging to at least one clique in canonical order.
        pub fn literals(&self) -> impl Iterator<Item = literal::Literal> + '_ {
            self.members.keys().copied()
        }

        /// Returns whether `left` and `right` conflict (share at least one clique).
        pub fn adjacent(&self, left: literal::Literal, right: literal::Literal) -> bool {
            self.adjacency(left, right).0
        }

        /// Tests whether `left` and `right` share a clique, also returning the number of membership
        /// list entries walked for deterministic work accounting.
        pub fn adjacency(&self, left: literal::Literal, right: literal::Literal) -> (bool, u64) {
            let (Some(left), Some(right)) = (self.membership(left), self.membership(right)) else {
                return (false, 0);
            };

            ConflictGraph::slices_adjacent(left, right)
        }

        /// Returns the sorted slice of clique indices containing `lit`, if any.
        pub fn membership(&self, lit: literal::Literal) -> Option<&[usize]> {
            self.members.get(&lit).map(Vec::as_slice)
        }

        /// Tests whether two sorted clique-index slices intersect, returning `(shared, walked)`.
        pub fn slices_adjacent(left: &[usize], right: &[usize]) -> (bool, u64) {
            let mut right = right.iter().peekable();
            let mut walked: u64 = 0;

            let shared = left.iter().any(|index| {
                walked = walked.saturating_add(1);
                while right.next_if(|other| *other < index).is_some() {
                    walked = walked.saturating_add(1);
                }
                right.peek() == Some(&index)
            });

            (shared, walked)
        }

        /// Iterates over every clique containing `lit` in discovery order.
        pub fn cliques(
            &self,
            lit: literal::Literal,
        ) -> impl Iterator<Item = &[literal::Literal]> + '_ {
            self.members
                .get(&lit)
                .into_iter()
                .flatten()
                .filter_map(|index| self.cliques.get(*index).map(Vec::as_slice))
        }
    }

    /// Extracts pairwise-conflicting cliques from binary knapsack relaxations of `<=` rows.
    #[derive(Clone, Copy, Debug)]
    pub struct Detection<'a> {
        boxes: &'a boxes::Boxes,
    }

    impl<'a> Detection<'a> {
        /// Creates a conflict-graph detector over root `boxes`.
        pub fn new(boxes: &'a boxes::Boxes) -> Detection<'a> {
            Detection { boxes }
        }

        /// Extracts all cliques implied by `rows` and assembles a [`ConflictGraph`].
        pub fn run(&self, rows: &[inequality::Inequality]) -> ConflictGraph {
            let cliques: Vec<(Vec<literal::Literal>, Implication)> =
                rows.iter().filter_map(|row| self.clique(row)).collect();
            tracing::debug!(
                family = cut::Family::Clique.name(),
                cliques = cliques.len(),
                unimplied = cliques
                    .iter()
                    .filter(|(_, implied)| *implied == Implication::Open)
                    .count(),
                "structure"
            );

            ConflictGraph::new(cliques.into_iter().map(|(clique, _)| clique).collect())
        }

        // The largest weights of the row's binary knapsack whose two smallest already exceed its
        // capacity, in literal order, and whether the row alone keeps their sum within one.
        pub(crate) fn clique(
            &self,
            row: &inequality::Inequality,
        ) -> Option<(Vec<literal::Literal>, Implication)> {
            let knapsack =
                binary::Binary::new(row.terms(), row.upper(), self.boxes.map(), self.boxes)?;
            let mut weights = knapsack.weights().to_vec();
            weights.sort_by(|left, right| right.1.cmp(&left.1).then(left.0.cmp(&right.0)));
            let size = weights
                .windows(2)
                .take_while(|pair| match pair {
                    [(_, larger), (_, smaller)] => {
                        larger.saturating_add(*smaller) > knapsack.capacity()
                    }
                    _ => false,
                })
                .count();
            if size == 0 {
                return None;
            }

            let members: Vec<(literal::Literal, i128)> =
                weights.into_iter().take(size + 1).collect();
            let implied = match members.iter().map(|(_, weight)| *weight).min() {
                Some(smallest) if smallest >= knapsack.capacity() => Implication::Implied,
                _ => Implication::Open,
            };
            let mut clique: Vec<literal::Literal> =
                members.into_iter().map(|(lit, _)| lit).collect();
            clique.sort();

            Some((clique, implied))
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Implication {
        Implied,
        Open,
    }
}
pub mod excess {
    //! Equality-reduced excess row forms proposed for cut generation.

    use std::collections::{BTreeMap, BTreeSet};

    use milp_simplex::{bound, row as engine_row};

    use crate::lp::boxes;
    use crate::model::row as core_row;
    use crate::model::{column, problem};

    /// Proposes excess forms by subtracting shared equalities from positive-coefficient ceiling sides
    /// without turning any coefficient negative.
    #[derive(Clone, Copy, Debug)]
    pub struct Excess<'a> {
        problem: &'a problem::MipProblem,
        boxes: &'a boxes::Boxes,
    }

    impl<'a> Excess<'a> {
        /// Creates an excess-form analyzer over `problem` and root `boxes`.
        pub fn new(problem: &'a problem::MipProblem, boxes: &'a boxes::Boxes) -> Excess<'a> {
            Excess { problem, boxes }
        }

        /// Computes all excess [`Form`] proposals across the problem, returning the forms in row
        /// order (upper before lower) and total nonzeros scanned.
        pub fn forms(&self) -> (Vec<Form>, u64) {
            let prelude = self.prelude();
            let found: Vec<(Vec<Form>, u64)> = self
                .problem
                .rows()
                .iter()
                .map(|(id, _)| self.row(id, &prelude))
                .collect();
            let touched = found.iter().fold(prelude.read(), |touched, (_, read)| {
                touched.saturating_add(*read)
            });

            (
                found.into_iter().flat_map(|(forms, _)| forms).collect(),
                touched,
            )
        }

        /// Indexes all problem equalities and their positive-coefficient columns for stepwise excess
        /// form generation via [`Excess::row`].
        pub fn prelude(&self) -> Prelude {
            let equalities: BTreeMap<core_row::Id, Vec<(column::Id, i64)>> = self
                .problem
                .rows()
                .iter()
                .filter(|(id, _)| {
                    self.boxes
                        .problem_row_sides(*id)
                        .is_some_and(|sides| match sides {
                            (column::Side::Finite(lower), column::Side::Finite(upper)) => {
                                lower == upper
                            }
                            _ => false,
                        })
                })
                .map(|(id, listed)| (id, listed.terms().to_vec()))
                .collect();
            let holding: BTreeMap<column::Id, Vec<core_row::Id>> =
                equalities
                    .iter()
                    .fold(BTreeMap::new(), |mut holding, (id, terms)| {
                        for (col, value) in terms {
                            if *value > 0 {
                                holding.entry(*col).or_insert_with(Vec::new).push(*id);
                            }
                        }
                        holding
                    });
            let read: u64 = equalities.values().map(|terms| terms.len() as u64).sum();

            Prelude::new(equalities, holding, read)
        }

        /// Computes excess forms for the finite sides of problem row `id` using `prelude`, returning
        /// the proposed forms and nonzeros scanned.
        pub fn row(&self, id: core_row::Id, prelude: &Prelude) -> (Vec<Form>, u64) {
            let found: Vec<(Form, u64)> = [bound::Side::Upper, bound::Side::Lower]
                .into_iter()
                .filter_map(|side| self.form(id, side, prelude))
                .collect();
            let read = found
                .iter()
                .fold(0_u64, |read, (_, count)| read.saturating_add(*count));

            (found.into_iter().map(|(form, _)| form).collect(), read)
        }

        fn start(
            &self,
            id: core_row::Id,
            side: bound::Side,
        ) -> Option<(BTreeMap<column::Id, i128>, u64)> {
            let listed = self.problem.rows().get(id)?;
            let boxed = self.boxes.problem_row_sides(id)?;
            if matches!(listed.range(), engine_row::Range::Equal(_)) {
                return None;
            }
            let (sign, upper) = match (side, boxed) {
                (bound::Side::Upper, (_, column::Side::Finite(upper))) => {
                    (1_i128, i128::from(upper))
                }
                (bound::Side::Lower, (column::Side::Finite(lower), _)) => {
                    (-1_i128, -i128::from(lower))
                }
                (bound::Side::Upper, (_, column::Side::Free))
                | (bound::Side::Lower, (column::Side::Free, _)) => return None,
            };
            let terms = listed
                .terms()
                .iter()
                .map(|(col, value)| Some((*col, i128::from(*value).checked_mul(sign)?)))
                .collect::<Option<BTreeMap<_, _>>>()?;
            if terms.is_empty() || terms.values().any(|value| *value <= 0) {
                return None;
            }

            // A free upper side leaves the greatest activity unbounded, past any right side.
            let unbounded = terms.keys().any(|col| {
                self.boxes
                    .map()
                    .column(*col)
                    .is_some_and(|id| self.boxes.column_steering(id).upper)
            });
            if unbounded {
                return Some((terms, listed.terms().len() as u64));
            }
            let most = terms.iter().try_fold(0_i128, |most, (col, value)| {
                let upper = i128::from(self.boxes.problem_column(*col)?.upper());

                most.checked_add(value.checked_mul(upper)?)
            })?;

            (most > upper).then_some((terms, listed.terms().len() as u64))
        }

        fn form(
            &self,
            id: core_row::Id,
            side: bound::Side,
            prelude: &Prelude,
        ) -> Option<(Form, u64)> {
            let (equalities, holding) = (prelude.equalities(), prelude.holding());
            let (start, length) = self.start(id, side)?;
            let partners: BTreeSet<core_row::Id> = start
                .keys()
                .flat_map(|col| holding.get(col).into_iter().flatten().copied())
                .filter(|partner| *partner != id)
                .collect();
            let shared: BTreeMap<column::Id, i128> = partners
                .iter()
                .flat_map(|partner| equalities.get(partner).into_iter().flatten())
                .filter(|(col, value)| *value > 0 && start.contains_key(col))
                .fold(BTreeMap::new(), |mut shared, (col, _)| {
                    *shared.entry(*col).or_insert(0) += 1;
                    shared
                });
            let read = partners.iter().fold(length, |read, partner| {
                read.saturating_add(
                    equalities
                        .get(partner)
                        .map_or(0, |terms| terms.len() as u64),
                )
            });
            let subtracted: Vec<(core_row::Id, i64)> = partners
                .iter()
                .filter_map(|partner| {
                    let multiplier = Excess::multiplier(&start, equalities.get(partner)?, &shared)?;

                    (multiplier > 0)
                        .then_some((*partner, i64::try_from(multiplier).ok()?.checked_neg()?))
                })
                .collect();
            if subtracted.is_empty() {
                return None;
            }

            let lead = match side {
                bound::Side::Upper => 1,
                bound::Side::Lower => -1,
            };
            let combination = std::iter::once((id, lead)).chain(subtracted).collect();

            Some((Form::new(id, side, combination), read))
        }

        fn held(start: &BTreeMap<column::Id, i128>, equality: &[(column::Id, i64)]) -> bool {
            let (inside, outside) = equality.iter().filter(|(_, value)| *value > 0).fold(
                (0_usize, 0_usize),
                |(inside, outside), (col, _)| match start.contains_key(col) {
                    true => (inside.saturating_add(1), outside),
                    false => (inside, outside.saturating_add(1)),
                },
            );

            inside >= outside
        }

        fn multiplier(
            start: &BTreeMap<column::Id, i128>,
            equality: &[(column::Id, i64)],
            shared: &BTreeMap<column::Id, i128>,
        ) -> Option<i128> {
            equality
                .iter()
                .filter(|(_, value)| *value > 0)
                .filter_map(|(col, value)| {
                    let room = start.get(col)?;
                    let count = shared.get(col).copied().unwrap_or(1).max(1);
                    let share = i128::from(*value).checked_mul(count)?;

                    Some(room.div_euclid(share))
                })
                .min()
                .filter(|_| Excess::held(start, equality))
        }
    }

    /// One proposed excess row combination derived by subtracting equalities from a ceiling row side.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Form {
        row: core_row::Id,
        side: bound::Side,
        combination: Vec<(core_row::Id, i64)>,
    }

    impl Form {
        /// Creates an excess form starting at `(row, side)` with integer row multipliers `combination`.
        pub fn new(
            row: core_row::Id,
            side: bound::Side,
            combination: Vec<(core_row::Id, i64)>,
        ) -> Form {
            Form {
                row,
                side,
                combination,
            }
        }

        /// Returns the starting ceiling problem row.
        pub fn row(&self) -> core_row::Id {
            self.row
        }

        /// Returns which side of the starting row was reduced.
        pub fn side(&self) -> bound::Side {
            self.side
        }

        /// Returns the `(row, multiplier)` linear combination defining this excess form.
        pub fn combination(&self) -> &[(core_row::Id, i64)] {
            &self.combination
        }
    }

    /// Pre-indexed equality rows and positive-coefficient column incidence used by [`Excess::row`].
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Prelude {
        equalities: BTreeMap<core_row::Id, Vec<(column::Id, i64)>>,
        holding: BTreeMap<column::Id, Vec<core_row::Id>>,
        read: u64,
    }

    impl Prelude {
        /// Creates an equality prelude from `equalities`, column index `holding`, and nonzeros `read`.
        pub fn new(
            equalities: BTreeMap<core_row::Id, Vec<(column::Id, i64)>>,
            holding: BTreeMap<column::Id, Vec<core_row::Id>>,
            read: u64,
        ) -> Prelude {
            Prelude {
                equalities,
                holding,
                read,
            }
        }

        /// Returns all equality rows keyed by problem row identifier.
        pub fn equalities(&self) -> &BTreeMap<core_row::Id, Vec<(column::Id, i64)>> {
            &self.equalities
        }

        /// Returns the equality rows holding each column with a positive coefficient.
        pub fn holding(&self) -> &BTreeMap<column::Id, Vec<core_row::Id>> {
            &self.holding
        }

        /// Returns how many nonzero entries were scanned to build this prelude.
        pub fn read(&self) -> u64 {
            self.read
        }
    }
}
pub mod fraction {
    //! Exact reduced `i128` rational numbers for continuous implied bounds.

    use std::cmp::Ordering;

    /// Exact ratio `numerator / denominator` in lowest terms with `denominator > 0`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Fraction {
        numerator: i128,
        denominator: i128,
    }

    impl Fraction {
        /// Creates a reduced fraction `numerator / denominator`.
        ///
        /// Returns `None` if `denominator == 0` or exact `i128` normalization overflows.
        pub fn new(numerator: i128, denominator: i128) -> Option<Fraction> {
            if denominator == 0 {
                return None;
            }
            let sign = denominator.signum();
            let (numerator, denominator) =
                (numerator.checked_mul(sign)?, denominator.checked_mul(sign)?);
            let divisor = Fraction::gcd(numerator, denominator);

            Some(Fraction {
                numerator: numerator.checked_div(divisor)?,
                denominator: denominator.checked_div(divisor)?,
            })
        }

        /// Creates an integral fraction `value / 1`.
        pub fn whole(value: i128) -> Fraction {
            Fraction {
                numerator: value,
                denominator: 1,
            }
        }

        /// Returns the reduced signed numerator.
        pub fn numerator(&self) -> i128 {
            self.numerator
        }

        /// Returns the reduced strictly positive denominator.
        pub fn denominator(&self) -> i128 {
            self.denominator
        }

        /// Returns the greatest integer less than or equal to this fraction.
        pub fn floor(&self) -> i128 {
            self.numerator.div_euclid(self.denominator)
        }

        /// Returns the least integer greater than or equal to this fraction.
        pub fn ceil(&self) -> i128 {
            -(-self.numerator).div_euclid(self.denominator)
        }

        /// Compares two fractions exactly; returns `None` if cross-multiplication overflows `i128`.
        pub fn compare(&self, other: &Fraction) -> Option<Ordering> {
            let left = self.numerator.checked_mul(other.denominator)?;
            let right = other.numerator.checked_mul(self.denominator)?;

            Some(left.cmp(&right))
        }

        /// Compares this fraction against an integer `value`; returns `None` on overflow.
        pub fn against(&self, value: i128) -> Option<Ordering> {
            self.compare(&Fraction::whole(value))
        }

        /// Returns a floating-point approximation for steering heuristics only.
        pub fn approximate(&self) -> f64 {
            self.numerator as f64 / self.denominator as f64
        }

        fn gcd(left: i128, right: i128) -> i128 {
            i128::try_from(milp_exact::integer::gcd_i128(left, right))
                .ok()
                .filter(|divisor| *divisor > 0)
                .unwrap_or(1)
        }
    }
}
pub mod implication {
    //! Binary-to-bound implication records and implication propagation.
    //!
    //! # References
    //!
    //! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use std::collections::BTreeSet;

    use milp_simplex::{bound, column as engine_column};

    use crate::lp::structure::{store, support, variable_bound};
    use crate::lp::{boxes, change, column, domain, propagation, trail};
    use crate::model::level;
    use crate::space::validity;

    /// Bound implication derived from a two-column variable-bound row side `a*x - u*y <= rhs`.
    ///
    /// Records any bound on `x` strictly tighter than `x`'s box when `y = 0` or `y = 1`, along with
    /// the row [`support::Support`] and [`validity::Validity`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Implication {
        bound: variable_bound::VariableBound,
        at_zero: Option<change::Change>,
        at_one: Option<change::Change>,
        support: support::Support,
        validity: validity::Validity,
    }

    impl Implication {
        /// Extracts an implication record from `bound` against `boxes`.
        ///
        /// Returns `None` if neither binary value tightens `x`'s current box or the row's range is
        /// unavailable.
        pub fn of(
            bound: variable_bound::VariableBound,
            boxes: &boxes::Boxes,
        ) -> Option<Implication> {
            let range = boxes.problem_row(bound.row())?;
            let limit = match bound.side() {
                bound::Side::Upper => range.upper(),
                bound::Side::Lower => range.lower(),
            };
            let at_zero = Implication::consequent(&bound, 0, boxes);
            let at_one = Implication::consequent(&bound, 1, boxes);
            if at_zero.is_none() && at_one.is_none() {
                return None;
            }

            Some(Implication {
                bound,
                at_zero,
                at_one,
                support: support::Support::new(bound.row(), bound.side(), limit),
                validity: boxes.validity(),
            })
        }

        /// Returns the antecedent binary column whose fixing triggers this implication.
        pub fn antecedent(&self) -> column::Id {
            self.bound.y()
        }

        /// Returns the implied bound on `x` when the antecedent binary is fixed to `value` (`0` or
        /// `1`), if stored.
        pub fn consequent_at(&self, value: i64) -> Option<change::Change> {
            match value {
                0 => self.at_zero,
                1 => self.at_one,
                _ => None,
            }
        }

        /// Returns the supporting problem row side for this implication.
        pub fn support(&self) -> support::Support {
            self.support
        }

        /// Returns the validity scope under which this implication holds.
        pub fn validity(&self) -> validity::Validity {
            self.validity
        }

        /// Returns whether `self` and `other` state the same implied bounds from the same row side,
        /// ignoring validity scope.
        pub fn same(&self, other: &Implication) -> bool {
            self.bound == other.bound
                && self.at_zero == other.at_zero
                && self.at_one == other.at_one
                && self.support == other.support
        }

        fn consequent(
            bound: &variable_bound::VariableBound,
            value: i128,
            boxes: &boxes::Boxes,
        ) -> Option<change::Change> {
            // A column with a free side is no box to state a record against.
            let range = boxes.finite_column(bound.x())?;
            let kind = boxes.map().integrality(bound.x())?;
            let room = bound.rhs().checked_add(bound.u().checked_mul(value)?)?;
            let a = bound.a();
            if a == 0 || a == i128::MIN || room == i128::MIN {
                return None;
            }

            match a > 0 {
                true => {
                    let to = i64::try_from(propagation::Rounding::down(room, a, kind)).ok()?;
                    (to < range.upper())
                        .then(|| change::Change::new(bound.x(), bound::Side::Upper, to))
                }
                false => {
                    let from = i64::try_from(propagation::Rounding::up(room, a, kind)).ok()?;
                    (from > range.lower())
                        .then(|| change::Change::new(bound.x(), bound::Side::Lower, from))
                }
            }
        }
    }

    /// Propagates stored [`Implication`] records over a search node's [`domain::Domain`].
    ///
    /// Stops between records once `cap` records have been inspected, and skips bounds that would
    /// cross a steering-only free side.
    #[derive(Clone, Copy, Debug)]
    pub struct Propagator<'a> {
        store: &'a store::Store,
        level: level::Id,
        cap: u64,
    }

    impl<'a> Propagator<'a> {
        /// Creates an implication propagator reading `store` at `level`, capped at `cap` records.
        pub fn new(store: &'a store::Store, level: level::Id, cap: u64) -> Propagator<'a> {
            Propagator { store, level, cap }
        }

        /// Sweeps implications in store order over `start`, returning tightened boxes or a conflict.
        pub fn run(&self, start: domain::Domain) -> store::Deduced {
            let (mut boxes, steering) = start.into_parts();
            let mut readings = Vec::new();
            let mut touched = 0_u64;

            for place in 0..self.store.implications().len() {
                if touched >= self.cap {
                    break;
                }
                touched = touched.saturating_add(1);
                if let Step::Empty(reason) =
                    self.evaluate(place, &mut boxes, &steering, &mut readings)
                {
                    return store::Deduced::Empty {
                        reason,
                        readings,
                        touched,
                    };
                }
            }

            store::Deduced::Tightened {
                domain: domain::Domain::steered(boxes, steering),
                readings,
                touched,
            }
        }

        /// Propagates implications to fixpoint over `start` using the store's column adjacency index.
        ///
        /// When `changed` is `Some(columns)`, seeds propagation strictly from fixed binary columns in
        /// `columns`; when `changed` is `None`, seeds from all binary columns currently fixed in
        /// `start`. Newly fixed binary consequents are enqueued in canonical record-index order until
        /// fixpoint or until `cap` records have been inspected.
        pub fn run_changed(
            &self,
            start: domain::Domain,
            changed: Option<&[column::Id]>,
        ) -> store::Deduced {
            if self.store.implications().is_empty() || self.cap == 0 || matches!(changed, Some([]))
            {
                return store::Deduced::Tightened {
                    domain: start,
                    readings: Vec::new(),
                    touched: 0,
                };
            }

            let (mut boxes, steering) = start.into_parts();
            let mut pending = BTreeSet::new();
            match changed {
                Some(columns) => {
                    for &col in columns {
                        if boxes
                            .get(col.slot())
                            .is_some_and(|b| b.fixed() && matches!(b.lower(), 0 | 1))
                        {
                            pending.extend(self.store.implications_of(col).iter().copied());
                        }
                    }
                }
                None => {
                    for (slot, interval) in boxes.iter().enumerate() {
                        if interval.fixed() && matches!(interval.lower(), 0 | 1) {
                            pending.extend(self.store.implications_of_slot(slot).iter().copied());
                        }
                    }
                }
            }

            let mut readings = Vec::new();
            let mut touched = 0_u64;
            while let Some(place) = pending.pop_first() {
                if touched >= self.cap {
                    break;
                }
                touched = touched.saturating_add(1);
                match self.evaluate(place, &mut boxes, &steering, &mut readings) {
                    Step::Skipped => {}
                    Step::Tightened(col) => {
                        if boxes
                            .get(col.slot())
                            .is_some_and(|b| b.fixed() && matches!(b.lower(), 0 | 1))
                        {
                            pending.extend(self.store.implications_of(col).iter().copied());
                        }
                    }
                    Step::Empty(reason) => {
                        return store::Deduced::Empty {
                            reason,
                            readings,
                            touched,
                        };
                    }
                }
            }

            store::Deduced::Tightened {
                domain: domain::Domain::steered(boxes, steering),
                readings,
                touched,
            }
        }

        fn evaluate(
            &self,
            place: usize,
            boxes: &mut [domain::Interval],
            steering: &[engine_column::Steering],
            readings: &mut Vec<store::Reading>,
        ) -> Step {
            let Some(record) = self.store.implications().get(place) else {
                return Step::Skipped;
            };
            if !record.validity().reach().holds_at(self.level) {
                return Step::Skipped;
            }
            let Some(fixed) = boxes
                .get(record.antecedent().slot())
                .copied()
                .filter(domain::Interval::fixed)
            else {
                return Step::Skipped;
            };
            let Some(bound_change) = record.consequent_at(fixed.lower()) else {
                return Step::Skipped;
            };
            let Some(interval) = boxes.get(bound_change.column().slot()).copied() else {
                return Step::Skipped;
            };
            if bound_change.met(interval.lower(), interval.upper()) {
                return Step::Skipped;
            }
            let at = trail::Reason::Implication(trail::ImplicationRef::new(place));
            let narrowed = interval.narrowed(&bound_change);
            // A bound past a side that only steers crosses no point: it is not taken.
            let crossed = steering
                .get(bound_change.column().slot())
                .is_some_and(|free| match bound_change.side() {
                    bound::Side::Lower => free.upper,
                    bound::Side::Upper => free.lower,
                });
            if narrowed.lower() > narrowed.upper() && crossed {
                return Step::Skipped;
            }
            if narrowed.lower() > narrowed.upper() {
                return Step::Empty(at);
            }
            let trigger = change::Change::new(
                record.antecedent(),
                match fixed.lower() {
                    0 => bound::Side::Upper,
                    _ => bound::Side::Lower,
                },
                fixed.lower(),
            );
            if let Some(slot_box) = boxes.get_mut(bound_change.column().slot()) {
                *slot_box = narrowed;
            }
            readings.push(store::Reading::new(at, vec![bound_change], vec![trigger]));

            Step::Tightened(bound_change.column())
        }
    }

    enum Step {
        Skipped,
        Tightened(column::Id),
        Empty(trail::Reason),
    }
}
pub mod implied_bound {
    //! Implied bounds keyed by column side, adaptive probing effort, and extraction passes.
    //!
    //! # References
    //!
    //! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    pub mod probe {
        //! Binary probing pass for implied bounds and unconditional bound tightenings.
        //!
        //! # References
        //!
        //! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
        //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

        use std::collections::{BTreeMap, BTreeSet};

        use milp_simplex::bound;

        use crate::control::job;
        use crate::control::tally as job_tally;
        use crate::lp::propagation::activity;
        use crate::lp::structure::{class, fraction, implied_bound, support};
        use crate::lp::{boxes, change, column, literal};
        use crate::model::column as core_column;
        use crate::model::problem;
        use crate::model::row as core_row;

        /// Probes candidate binary columns at `0` and `1` via LP-free [`activity::Activities`]
        /// propagation to derive unconditional tightenings and [`implied_bound::ImpliedBound`] records.
        #[derive(Clone, Copy, Debug)]
        pub struct Probe<'a> {
            problem: &'a problem::MipProblem,
            boxes: &'a boxes::Boxes,
            effort: implied_bound::Effort,
            per_probe: u64,
        }

        impl<'a> Probe<'a> {
            /// Creates a probing pass over `problem` and `boxes` with adaptive `effort` and a
            /// `per_probe` touched-entry cap per binary value.
            pub fn new(
                problem: &'a problem::MipProblem,
                boxes: &'a boxes::Boxes,
                effort: implied_bound::Effort,
                per_probe: u64,
            ) -> Probe<'a> {
                Probe {
                    problem,
                    boxes,
                    effort,
                    per_probe,
                }
            }

            /// Runs binary probing guided by `classes`, metering scanned entries through `pace` (skipping
            /// the first `counted` already-metered entries).
            pub fn run(
                &self,
                classes: &class::Classes,
                pace: &mut job::Pace,
                counted: u64,
            ) -> implied_bound::Extracted {
                let framed: Option<job::Held> = self
                    .effort
                    .hard()
                    .zip(pace.job())
                    .map(|(hard, job)| job::Job::push_deadline(job, hard));
                let mut activities = activity::Activities::within(self.problem, self.boxes);
                let start = activities.touched();
                let allowed = |yields: implied_bound::Yields| match framed {
                    Some(_) => u64::MAX,
                    None => start.saturating_add(self.effort.allowed(yields)),
                };
                let mut budget = allowed(implied_bound::Yields::default());
                let (mut stepped, mut counted) = (0_u64, counted);
                let mut step = |activities: &activity::Activities, pace: &mut job::Pace| {
                    let grown = activities.touched().saturating_sub(stepped);
                    stepped = stepped.max(activities.touched());
                    let metered = grown.saturating_sub(counted);
                    counted = counted.saturating_sub(grown);

                    pace.step(job_tally::Tally::separation(metered), grown) == job::Verdict::Go
                };
                let none = |activities: &activity::Activities| implied_bound::Extracted {
                    records: Vec::new(),
                    tightenings: Vec::new(),
                    tally: implied_bound::Tally::of_probes(activities.touched(), 0, 0, 0),
                };
                let stride = match framed {
                    Some(_) => pace.per_grain(
                        job_tally::Tally::separation(job::Pace::BATCH),
                        job::Pace::BATCH,
                    ),
                    None => u64::MAX,
                };
                let mark = activities.mark();
                let mut root =
                    activities.propagate(activities.touched().saturating_add(stride).min(budget));
                while root == activity::Verdict::Spent
                    && activities.touched() < budget
                    && step(&activities, pace)
                {
                    root = activities
                        .propagate(activities.touched().saturating_add(stride).min(budget));
                }
                if root != activity::Verdict::Holds {
                    step(&activities, pace);
                    pace.meter(job_tally::Tally::default());
                    return none(&activities);
                }
                let base = Branch::read(&mut activities, mark, &BTreeMap::new(), self.problem);
                let mut tightenings: Vec<change::Change> = base
                    .columns()
                    .iter()
                    .flat_map(|moved| self.global(moved.slot, moved.range))
                    .collect();
                let candidates = self.candidates(&mut activities, classes);
                let global = tightenings.len() as u64;

                let mut records: Vec<implied_bound::ImpliedBound> = Vec::new();
                let (mut probed, mut rounded, mut fixed) = (0_u64, 0_u64, 0_u64);
                let mut going = step(&activities, pace);
                for y in candidates {
                    if !going || activities.touched() >= budget {
                        break;
                    }
                    probed = probed.saturating_add(1);
                    let [zero, one] = [0_i128, 1].map(|value| {
                        let mark = activities.mark();
                        let cap = budget.min(activities.touched().saturating_add(self.per_probe));
                        let verdict = activities.fix(y, value, cap);
                        let read =
                            Branch::read(&mut activities, mark, base.supports(), self.problem);
                        activities.undo(mark);

                        (verdict, read)
                    });
                    let Some(node_y) = self.boxes.map().column(y) else {
                        continue;
                    };
                    let emptied = zero.0 == activity::Verdict::Empty;
                    match (zero, one) {
                        ((activity::Verdict::Empty, _), (activity::Verdict::Empty, _)) => {
                            tightenings.push(change::Change::new(node_y, bound::Side::Upper, 0));
                            tightenings.push(change::Change::new(node_y, bound::Side::Lower, 1));
                            break;
                        }
                        ((activity::Verdict::Empty, _), (_, kept))
                        | ((_, kept), (activity::Verdict::Empty, _)) => {
                            let value = match emptied {
                                true => 1,
                                false => 0,
                            };
                            fixed = fixed.saturating_add(1);
                            tightenings.push(change::Change::new(
                                node_y,
                                bound::Side::Lower,
                                value,
                            ));
                            tightenings.push(change::Change::new(
                                node_y,
                                bound::Side::Upper,
                                value,
                            ));
                            tightenings.extend(
                                kept.columns()
                                    .iter()
                                    .flat_map(|moved| self.global(moved.slot, moved.range)),
                            );
                        }
                        ((_, at_zero), (_, at_one)) => {
                            tightenings.extend(self.common(&at_zero, &at_one));
                            for (value, read) in [(0, &at_zero), (1, &at_one)] {
                                let found = self.records(node_y, value, read);
                                rounded = rounded.saturating_add(
                                    found
                                        .iter()
                                        .filter(|record| {
                                            self.boxes.map().integrality(record.column())
                                                == Some(core_column::Integrality::Continuous)
                                        })
                                        .count() as u64,
                                );
                                records.extend(found);
                            }
                        }
                    }
                    budget = allowed(implied_bound::Yields {
                        probed,
                        fixed,
                        found: records.len() as u64,
                        tightened: (tightenings.len() as u64)
                            .saturating_sub(global)
                            .saturating_sub(fixed.saturating_mul(2)),
                    });
                    going = step(&activities, pace);
                }
                step(&activities, pace);
                pace.meter(job_tally::Tally::default());
                drop(framed);
                let count = records.len() as u64;

                implied_bound::Extracted {
                    records,
                    tightenings,
                    tally: implied_bound::Tally::of_probes(
                        activities.touched(),
                        probed,
                        count,
                        rounded,
                    ),
                }
            }

            fn candidates(
                &self,
                activities: &mut activity::Activities,
                classes: &class::Classes,
            ) -> Vec<core_column::Id> {
                let binary = |id: core_column::Id| self.binary(id);
                let others: Vec<usize> = self
                    .problem
                    .rows()
                    .iter()
                    .map(|(_, listed)| {
                        listed
                            .terms()
                            .iter()
                            .filter(|(col, _)| !binary(*col))
                            .count()
                    })
                    .collect();
                let entries: u64 = self
                    .problem
                    .rows()
                    .iter()
                    .map(|(_, listed)| listed.terms().len() as u64)
                    .sum();
                activities.charge(entries);
                let mixed: BTreeSet<core_row::Id> = classes
                    .sides()
                    .iter()
                    .filter(|side| side.properties().has(class::Property::MixedBinary))
                    .map(class::Class::row)
                    .collect();
                let mut seen: BTreeMap<core_column::Id, CandidateStats> = BTreeMap::new();
                for (id, listed) in self.problem.rows().iter() {
                    let weight = others.get(id.slot()).copied().unwrap_or(0);
                    for (col, _) in listed.terms() {
                        if !binary(*col) {
                            continue;
                        }
                        let entry = seen.entry(*col).or_insert(CandidateStats::ZERO);
                        entry.weight = entry.weight.saturating_add(weight);
                        entry.rows = entry.rows.saturating_add(1);
                        entry.mixed |= mixed.contains(&id);
                    }
                }
                let open = |id: core_column::Id| activities.range(id) == Some((0, 1));
                let mut chosen: Vec<(usize, core_column::Id)> = seen
                    .into_iter()
                    .filter(|(id, stats)| (stats.mixed || stats.rows >= 2) && open(*id))
                    .map(|(id, stats)| (stats.weight, id))
                    .collect();
                chosen.sort_by(|(left, a), (right, b)| right.cmp(left).then(a.cmp(b)));

                chosen.into_iter().map(|(_, id)| id).collect()
            }

            fn binary(&self, id: core_column::Id) -> bool {
                self.boxes
                    .finite_problem_column(id)
                    .is_some_and(|range| range.lower() == 0 && range.upper() == 1)
                    && self.problem.columns().get(id).is_some_and(|listed| {
                        listed.integrality() == core_column::Integrality::Integer
                    })
            }

            fn global(&self, slot: usize, (lower, upper): (i128, i128)) -> Vec<change::Change> {
                let id = core_column::Id::new(u32::try_from(slot).unwrap_or(u32::MAX));
                let (Some(col), Some(held)) =
                    (self.boxes.map().column(id), self.boxes.problem_column(id))
                else {
                    return Vec::new();
                };
                let upper = (upper < i128::from(held.upper()))
                    .then(|| i64::try_from(upper).ok())
                    .flatten()
                    .map(|value| change::Change::new(col, bound::Side::Upper, value));
                let lower = (lower > i128::from(held.lower()))
                    .then(|| i64::try_from(lower).ok())
                    .flatten()
                    .map(|value| change::Change::new(col, bound::Side::Lower, value));

                upper.into_iter().chain(lower).collect()
            }

            fn common(&self, zero: &Branch, one: &Branch) -> Vec<change::Change> {
                let other: BTreeMap<usize, (i128, i128)> = one
                    .columns()
                    .iter()
                    .map(|moved| (moved.slot, moved.range))
                    .collect();

                zero.columns()
                    .iter()
                    .filter_map(|moved| {
                        let (low, high) = other.get(&moved.slot).copied()?;
                        let (lower, upper) = moved.range;

                        Some(self.global(moved.slot, (lower.min(low), upper.max(high))))
                    })
                    .flatten()
                    .collect()
            }

            fn records(
                &self,
                y: column::Id,
                value: i64,
                read: &Branch,
            ) -> Vec<implied_bound::ImpliedBound> {
                let polarity = match value {
                    1 => literal::Polarity::Positive,
                    _ => literal::Polarity::Negative,
                };
                let lit = literal::Literal::new(y, polarity);

                read.columns()
                    .iter()
                    .filter(|moved| {
                        !self.binary(core_column::Id::new(
                            u32::try_from(moved.slot).unwrap_or(u32::MAX),
                        ))
                    })
                    .flat_map(|moved| {
                        let support = self.support(&moved.rows);

                        self.global(moved.slot, moved.range)
                            .into_iter()
                            .map(move |bound_change| {
                                implied_bound::ImpliedBound::new(
                                    lit,
                                    bound_change.column(),
                                    bound_change.side(),
                                    fraction::Fraction::whole(i128::from(bound_change.value())),
                                    support.clone(),
                                    self.boxes.validity(),
                                )
                            })
                    })
                    .collect()
            }

            fn support(&self, rows: &BTreeSet<u32>) -> Vec<support::Support> {
                rows.iter()
                    .filter_map(|slot| {
                        let id = core_row::Id::new(*slot);
                        let (lower, upper) = self.boxes.problem_row_sides(id)?;

                        Some(
                            [
                                upper.finite().map(|upper| {
                                    support::Support::new(id, bound::Side::Upper, upper)
                                }),
                                lower.finite().map(|lower| {
                                    support::Support::new(id, bound::Side::Lower, lower)
                                }),
                            ]
                            .into_iter()
                            .flatten(),
                        )
                    })
                    .flatten()
                    .collect()
            }
        }

        #[derive(Clone, Copy, Debug)]
        struct CandidateStats {
            weight: usize,
            rows: usize,
            mixed: bool,
        }

        impl CandidateStats {
            const ZERO: CandidateStats = CandidateStats {
                weight: 0,
                rows: 0,
                mixed: false,
            };
        }

        #[derive(Clone, Debug)]
        struct MovedColumn {
            slot: usize,
            range: (i128, i128),
            rows: BTreeSet<u32>,
        }

        #[derive(Clone, Debug, Default)]
        struct Branch {
            columns: Vec<MovedColumn>,
            supports: BTreeMap<usize, BTreeSet<u32>>,
        }

        impl Branch {
            fn read(
                activities: &mut activity::Activities,
                mark: activity::Mark,
                before: &BTreeMap<usize, BTreeSet<u32>>,
                problem: &problem::MipProblem,
            ) -> Branch {
                let changes: Vec<(core_column::Id, Option<core_row::Id>)> =
                    activities.changes(mark).collect();
                let mut supports: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
                let mut order: Vec<usize> = Vec::new();
                let mut moved: BTreeSet<usize> = BTreeSet::new();
                let mut read = 0_u64;
                for (col, cause) in changes {
                    let slot = col.slot();
                    if moved.insert(slot) {
                        order.push(slot);
                    }
                    let Some(listed_id) = cause else {
                        supports.entry(slot).or_insert_with(|| {
                            before.get(&slot).cloned().unwrap_or_else(BTreeSet::new)
                        });
                        continue;
                    };
                    let terms = problem
                        .rows()
                        .get(listed_id)
                        .map_or(&[][..], |listed| listed.terms());
                    read = read.saturating_add(terms.len() as u64);
                    let mut behind: BTreeSet<u32> =
                        BTreeSet::from([u32::try_from(listed_id.slot()).unwrap_or(u32::MAX)]);
                    for (other, _) in terms {
                        if other.slot() == slot {
                            continue;
                        }
                        if let Some(rows) = supports
                            .get(&other.slot())
                            .or_else(|| before.get(&other.slot()))
                        {
                            behind.extend(rows.iter().copied());
                        }
                    }
                    supports
                        .entry(slot)
                        .or_insert_with(|| before.get(&slot).cloned().unwrap_or_else(BTreeSet::new))
                        .extend(behind);
                }
                activities.charge(read);
                let columns = order
                    .into_iter()
                    .filter_map(|slot| {
                        let id = core_column::Id::new(u32::try_from(slot).ok()?);

                        Some(MovedColumn {
                            slot,
                            range: activities.range(id)?,
                            rows: supports.get(&slot).cloned().unwrap_or_else(BTreeSet::new),
                        })
                    })
                    .collect();

                Branch { columns, supports }
            }

            fn columns(&self) -> &[MovedColumn] {
                &self.columns
            }

            fn supports(&self) -> &BTreeMap<usize, BTreeSet<u32>> {
                &self.supports
            }
        }
    }
    pub mod rows {
        //! Single-row implied-bound extraction over two-column and mixed-binary rows.
        //!
        //! # References
        //!
        //! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
        //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

        use std::cmp::Ordering;
        use std::collections::{BTreeMap, BTreeSet};

        use milp_simplex::bound;

        use crate::lp::structure::{
            class, classifier, fraction, implication, implied_bound, inequality, support,
        };
        use crate::lp::{boxes, change, column, literal};
        use crate::model::problem;

        /// Extracts implied bounds and unconditional binary fixings from individual problem row sides.
        #[derive(Clone, Copy, Debug)]
        pub struct Rows<'a> {
            problem: &'a problem::MipProblem,
            boxes: &'a boxes::Boxes,
            pairs: usize,
        }

        impl<'a> Rows<'a> {
            /// Creates a single-row implied-bound extractor over `problem` and `boxes`, emitting at most
            /// `pairs` implied bounds per multi-column mixed-binary side.
            pub fn new(
                problem: &'a problem::MipProblem,
                boxes: &'a boxes::Boxes,
                pairs: usize,
            ) -> Rows<'a> {
                Rows {
                    problem,
                    boxes,
                    pairs,
                }
            }

            /// Runs extraction over `classes`.
            pub fn run(&self, classes: &class::Classes) -> implied_bound::Extracted {
                let two: Vec<implied_bound::ImpliedBound> = classes
                    .bounds()
                    .iter()
                    .filter_map(|bound| implication::Implication::of(*bound, self.boxes))
                    .flat_map(|imp| implied_bound::ImpliedBound::of_implication(&imp, self.boxes))
                    .collect();
                let read = classes.bounds().len() as u64;
                let (longer, tightenings, read, dropped) = classes
                    .sides()
                    .iter()
                    .filter(|side| {
                        side.standing() == class::Standing::Candidate
                            && side.properties().has(class::Property::MixedBinary)
                    })
                    .fold(
                        (Vec::new(), Vec::new(), read, 0_u64),
                        |(mut records, mut tightenings, read, dropped), side| {
                            let Some((found, fixed, length, left)) = self.side(side) else {
                                return (records, tightenings, read, dropped);
                            };
                            records.extend(found);
                            tightenings.extend(fixed);

                            (
                                records,
                                tightenings,
                                read.saturating_add(length),
                                dropped.saturating_add(left),
                            )
                        },
                    );
                let count = (two.len() + longer.len()) as u64;

                implied_bound::Extracted {
                    records: two.into_iter().chain(longer).collect(),
                    tightenings,
                    tally: implied_bound::Tally::of_rows(read, count, dropped),
                }
            }

            fn side(
                &self,
                side: &class::Class,
            ) -> Option<(
                Vec<implied_bound::ImpliedBound>,
                Vec<change::Change>,
                u64,
                u64,
            )> {
                let listed = self.problem.rows().get(side.row())?;
                let range = self.boxes.problem_row(side.row())?;
                let terms = inequality::Inequality::problem_terms(listed, self.boxes)?;
                let written = inequality::Inequality::of_side(
                    terms,
                    side.side(),
                    self.boxes.problem_row_sides(side.row())?,
                )?;
                if written.len() <= 2 {
                    return None;
                }
                let normal = classifier::Normal::of(&written, self.boxes)?;
                let signs: BTreeMap<column::Id, i128> = written.terms().collect();
                let limit = match side.side() {
                    bound::Side::Upper => range.upper(),
                    bound::Side::Lower => range.lower(),
                };
                let row_support = support::Support::new(side.row(), side.side(), limit);
                let read = listed.terms().len() as u64;

                let (binaries, others): (Vec<_>, Vec<_>) =
                    normal.terms().iter().partition(|(_, term)| term.binary());
                let least: Vec<(column::Id, classifier::Term, Option<i128>)> = others
                    .iter()
                    .map(|(id, term)| Some((*id, *term, term.ends()?.0)))
                    .collect::<Option<Vec<_>>>()?;
                let open: Vec<column::Id> = least
                    .iter()
                    .filter(|(_, _, least)| least.is_none())
                    .map(|(id, _, _)| *id)
                    .collect();
                if open.len() > 1 {
                    return Some((Vec::new(), Vec::new(), read, 0));
                }
                let total = least
                    .iter()
                    .filter_map(|(_, _, least)| *least)
                    .try_fold(0_i128, i128::checked_add)?;
                let make_literal = |id: column::Id| {
                    let polarity = match signs.get(&id).copied().unwrap_or(0) < 0 {
                        true => literal::Polarity::Negative,
                        false => literal::Polarity::Positive,
                    };

                    literal::Literal::new(id, polarity)
                };

                let fixed: Vec<change::Change> = match open.is_empty() {
                    true => binaries
                        .iter()
                        .filter(|(_, term)| {
                            total
                                .checked_add(term.coefficient())
                                .is_some_and(|least| least > normal.upper())
                        })
                        .map(|(id, _)| make_literal(*id).falsity())
                        .collect(),
                    false => Vec::new(),
                };
                let false_at: BTreeSet<column::Id> =
                    fixed.iter().map(change::Change::column).collect();
                let mut free: Vec<&(column::Id, classifier::Term)> = binaries
                    .iter()
                    .filter(|(id, _)| !false_at.contains(id))
                    .collect();
                free.sort_by(|(a, left), (b, right)| {
                    right.coefficient().cmp(&left.coefficient()).then(a.cmp(b))
                });
                let slack = normal.upper().checked_sub(total)?;
                let mut targets: Vec<(i128, &(column::Id, classifier::Term, Option<i128>))> = least
                    .iter()
                    .filter(|(x, _, _)| open.is_empty() || open.contains(x))
                    .map(|target| {
                        let (_, term, own) = target;
                        let range = term.range();
                        let width =
                            i128::from(range.upper()).saturating_sub(i128::from(range.lower()));
                        let threshold = match own {
                            Some(_) => slack.saturating_sub(
                                term.coefficient().saturating_abs().saturating_mul(width),
                            ),
                            None => i128::MIN,
                        };

                        (threshold, target)
                    })
                    .collect();
                targets.sort_by(|(left, (a, _, _)), (right, (b, _, _))| {
                    left.cmp(right).then(a.cmp(b))
                });
                let mut records: Vec<implied_bound::ImpliedBound> = Vec::new();
                let (mut examined, mut productive) = (0_u64, 0_u64);
                for (y, binary) in free {
                    let reach =
                        targets.partition_point(|(threshold, _)| *threshold < binary.coefficient());
                    productive = productive.saturating_add(reach as u64);
                    for (_, (x, term, own)) in targets.iter().take(reach) {
                        if records.len() >= self.pairs {
                            break;
                        }
                        examined = examined.saturating_add(1);
                        if let Some(record) = self.record(
                            make_literal(*y),
                            *binary,
                            (*x, *term, *own),
                            total,
                            &normal,
                            row_support,
                        ) {
                            records.push(record);
                        }
                    }
                }
                let read = read
                    .saturating_add(examined)
                    .saturating_add(targets.len() as u64)
                    .saturating_add(binaries.len() as u64);

                Some((records, fixed, read, productive.saturating_sub(examined)))
            }

            fn record(
                &self,
                lit: literal::Literal,
                binary: classifier::Term,
                (x, term, own): (column::Id, classifier::Term, Option<i128>),
                total: i128,
                normal: &classifier::Normal,
                row_support: support::Support,
            ) -> Option<implied_bound::ImpliedBound> {
                let rest = total.checked_sub(own.unwrap_or(0))?;
                let cap = normal
                    .upper()
                    .checked_sub(rest)?
                    .checked_sub(binary.coefficient())?;
                let a = term.coefficient();
                let ratio = fraction::Fraction::new(cap, a)?;
                let range = term.range();
                let (side, bound) = match (a > 0, term.integer()) {
                    (true, true) => (bound::Side::Upper, fraction::Fraction::whole(ratio.floor())),
                    (true, false) => (bound::Side::Upper, ratio),
                    (false, true) => (bound::Side::Lower, fraction::Fraction::whole(ratio.ceil())),
                    (false, false) => (bound::Side::Lower, ratio),
                };
                let narrows = match side {
                    bound::Side::Upper => {
                        bound.against(i128::from(range.upper())) == Some(Ordering::Less)
                    }
                    bound::Side::Lower => {
                        bound.against(i128::from(range.lower())) == Some(Ordering::Greater)
                    }
                };
                if !narrows {
                    return None;
                }

                Some(implied_bound::ImpliedBound::new(
                    lit,
                    x,
                    side,
                    bound,
                    vec![row_support],
                    self.boxes.validity(),
                ))
            }
        }
    }

    use std::cmp::Ordering;
    use std::collections::BTreeMap;

    use milp_simplex::bound;

    use crate::control::work;
    use crate::lp::structure::{fraction, implication, support};
    use crate::lp::{boxes, change, column, literal};
    use crate::model::column as core_column;
    use crate::space::validity;

    /// Exact implied bound on a non-binary `column` when a binary `literal` holds.
    ///
    /// Stores the exact [`fraction::Fraction`] bound (integral for integer columns), its supporting
    /// problem row sides, and its [`validity::Validity`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct ImpliedBound {
        literal: literal::Literal,
        column: column::Id,
        side: bound::Side,
        bound: fraction::Fraction,
        support: Vec<support::Support>,
        validity: validity::Validity,
    }

    impl ImpliedBound {
        /// Creates an implied bound record for `literal => column (side) bound`.
        pub fn new(
            literal: literal::Literal,
            column: column::Id,
            side: bound::Side,
            bound: fraction::Fraction,
            support: Vec<support::Support>,
            validity: validity::Validity,
        ) -> ImpliedBound {
            ImpliedBound {
                literal,
                column,
                side,
                bound,
                support,
                validity,
            }
        }

        /// Converts a two-column [`implication::Implication`] into zero, one, or two implied-bound
        /// records for non-binary consequent columns.
        pub fn of_implication(
            implication: &implication::Implication,
            boxes: &boxes::Boxes,
        ) -> Vec<ImpliedBound> {
            let y = implication.antecedent();

            [
                (0, literal::Polarity::Negative),
                (1, literal::Polarity::Positive),
            ]
            .into_iter()
            .filter_map(|(value, polarity)| {
                let bound_change = implication.consequent_at(value)?;
                if ImpliedBound::binary(boxes, bound_change.column()) {
                    return None;
                }

                Some(ImpliedBound {
                    literal: literal::Literal::new(y, polarity),
                    column: bound_change.column(),
                    side: bound_change.side(),
                    bound: fraction::Fraction::whole(i128::from(bound_change.value())),
                    support: vec![implication.support()],
                    validity: implication.validity(),
                })
            })
            .collect()
        }

        /// Returns whether `col` is an integer column finitely boxed to `[0, 1]` in `boxes`.
        pub fn binary(boxes: &boxes::Boxes, col: column::Id) -> bool {
            boxes
                .finite_column(col)
                .is_some_and(|range| range.lower() == 0 && range.upper() == 1)
                && boxes.map().integrality(col) == Some(core_column::Integrality::Integer)
        }

        /// Returns the antecedent binary literal.
        pub fn literal(&self) -> literal::Literal {
            self.literal
        }

        /// Returns the bounded non-binary column.
        pub fn column(&self) -> column::Id {
            self.column
        }

        /// Returns which side of the column is bounded.
        pub fn side(&self) -> bound::Side {
            self.side
        }

        /// Returns the exact rational bound value.
        pub fn bound(&self) -> fraction::Fraction {
            self.bound
        }

        /// Returns the supporting problem row sides behind this implied bound.
        pub fn support(&self) -> &[support::Support] {
            &self.support
        }

        /// Returns the validity scope under which this implied bound holds.
        pub fn validity(&self) -> validity::Validity {
            self.validity
        }

        /// Returns whether `self` is strictly tighter than `other` on the same side (returns `false`
        /// on overflow).
        pub fn tighter(&self, other: &ImpliedBound) -> bool {
            match (self.side, self.bound.compare(&other.bound)) {
                (bound::Side::Upper, Some(Ordering::Less))
                | (bound::Side::Lower, Some(Ordering::Greater)) => true,
                (bound::Side::Upper | bound::Side::Lower, _) => false,
            }
        }
    }

    /// Deduplicated table of root [`ImpliedBound`] records indexed by `(column, side)`, paired with
    /// unconditional bound tightenings and extraction [`Tally`].
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct ImpliedBounds {
        records: BTreeMap<(column::Id, u8), Vec<ImpliedBound>>,
        tightenings: Vec<change::Change>,
        tally: Tally,
    }

    impl ImpliedBounds {
        /// Builds an [`ImpliedBounds`] table retaining the tightest record per `(column, side, literal)`
        /// and the tightest unconditional tightening per `(column, side)`.
        pub fn new(
            records: impl IntoIterator<Item = ImpliedBound>,
            tightenings: impl IntoIterator<Item = change::Change>,
            tally: Tally,
        ) -> ImpliedBounds {
            let mut placed: BTreeMap<(column::Id, u8, literal::Literal), usize> = BTreeMap::new();
            let mut records_by: BTreeMap<(column::Id, u8), Vec<ImpliedBound>> = BTreeMap::new();
            for record in records {
                let key = (record.column(), ImpliedBounds::rank(record.side()));
                let held = records_by.entry(key).or_default();
                let at = (key.0, key.1, record.literal());
                match placed.get(&at).and_then(|place| held.get_mut(*place)) {
                    Some(other) if record.tighter(other) => *other = record,
                    Some(_) => {}
                    None => {
                        placed.insert(at, held.len());
                        held.push(record);
                    }
                }
            }
            let mut sides: BTreeMap<(column::Id, u8), usize> = BTreeMap::new();
            let mut kept: Vec<change::Change> = Vec::new();
            for bound_change in tightenings {
                let key = (
                    bound_change.column(),
                    ImpliedBounds::rank(bound_change.side()),
                );
                match sides.get(&key).and_then(|place| kept.get_mut(*place)) {
                    Some(other) => {
                        let tighter = match bound_change.side() {
                            bound::Side::Upper => bound_change.value() < other.value(),
                            bound::Side::Lower => bound_change.value() > other.value(),
                        };
                        if tighter {
                            *other = bound_change;
                        }
                    }
                    None => {
                        sides.insert(key, kept.len());
                        kept.push(bound_change);
                    }
                }
            }

            ImpliedBounds {
                records: records_by,
                tightenings: kept,
                tally,
            }
        }

        /// Iterates over all `(column, side, records)` groups in canonical column order, upper before
        /// lower.
        pub fn sides(
            &self,
        ) -> impl Iterator<Item = (column::Id, bound::Side, &[ImpliedBound])> + '_ {
            self.records.iter().map(|((col, rank), records)| {
                let side = match rank {
                    0 => bound::Side::Upper,
                    _ => bound::Side::Lower,
                };

                (*col, side, records.as_slice())
            })
        }

        /// Returns all implied-bound records stored for `(col, side)`.
        pub fn of(&self, col: column::Id, side: bound::Side) -> &[ImpliedBound] {
            self.records
                .get(&(col, ImpliedBounds::rank(side)))
                .map_or(&[][..], Vec::as_slice)
        }

        /// Returns the total number of stored implied-bound records across all column sides.
        pub fn len(&self) -> usize {
            self.records.values().map(Vec::len).sum()
        }

        /// Returns whether neither implied bounds nor unconditional tightenings were found.
        pub fn is_empty(&self) -> bool {
            self.records.is_empty() && self.tightenings.is_empty()
        }

        /// Returns unconditional column bound tightenings proved during extraction.
        pub fn tightenings(&self) -> &[change::Change] {
            &self.tightenings
        }

        /// Returns the extraction work and yield [`Tally`].
        pub fn tally(&self) -> Tally {
            self.tally
        }

        fn rank(side: bound::Side) -> u8 {
            match side {
                bound::Side::Upper => 0,
                bound::Side::Lower => 1,
            }
        }
    }

    /// Implied bounds, unconditional tightenings, and extraction work counters returned by
    /// [`rows::Rows::run`] and [`probe::Probe::run`].
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Extracted {
        /// Implied-bound records derived by the pass.
        pub records: Vec<ImpliedBound>,
        /// Unconditional column bound tightenings proved by the pass.
        pub tightenings: Vec<change::Change>,
        /// Deterministic work and output counters for the pass.
        pub tally: Tally,
    }

    /// Clamping band (in thousandths) for probing's yield-based effort scaling factor.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Band {
        lower: u32,
        upper: u32,
    }

    impl Band {
        /// Unit scaling factor (`1.000` in thousandths).
        pub const ONE: u32 = 1_000;

        /// Default adaptive scaling band (`0.01x` to `100x` of base effort).
        pub const SUCCESS: Band = Band {
            lower: 10,
            upper: 100_000,
        };

        /// Fixed unit band disabling yield-based budget scaling.
        pub const FIXED: Band = Band {
            lower: Band::ONE,
            upper: Band::ONE,
        };

        /// Creates a band `[lower, upper]` in thousandths, returning `None` if `lower > upper`.
        pub fn new(lower: u32, upper: u32) -> Option<Band> {
            (lower <= upper).then_some(Band { lower, upper })
        }

        /// Returns the lower clamping bound in thousandths.
        pub fn lower(self) -> u32 {
            self.lower
        }

        /// Returns the upper clamping bound in thousandths.
        pub fn upper(self) -> u32 {
            self.upper
        }

        /// Clamps `factor` (in thousandths) into `[self.lower, self.upper]`.
        pub fn hold(self, factor: u64) -> u64 {
            factor.clamp(u64::from(self.lower), u64::from(self.upper))
        }
    }

    /// Probing effort policy combining a base entry count, yield scaling [`Band`], and optional hard
    /// job work frame.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Effort {
        base: u64,
        band: Band,
        hard: Option<work::Units>,
    }

    impl Effort {
        const FIXED: u64 = 20;
        const FOUND: u64 = 10;
        const TIGHTENED: u64 = 5;
        const FLOOR: u64 = 10;

        /// Creates a probing effort budget with `base` entries, scaling `band`, and optional `hard`
        /// job work frame.
        pub fn new(base: u64, band: Band, hard: Option<work::Units>) -> Effort {
            Effort { base, band, hard }
        }

        /// Returns the optional hard job work frame overriding the entry cap.
        pub fn hard(self) -> Option<work::Units> {
            self.hard
        }

        /// Computes the allowed entry budget after observing `yields`.
        pub fn allowed(self, yields: Yields) -> u64 {
            let factor = match yields.probed {
                0 => u64::from(Band::ONE),
                probed => {
                    let score = yields
                        .fixed
                        .saturating_mul(Effort::FIXED)
                        .saturating_add(yields.found.saturating_mul(Effort::FOUND))
                        .saturating_add(yields.tightened.saturating_mul(Effort::TIGHTENED))
                        .saturating_add(1);

                    (score.saturating_mul(u64::from(Band::ONE)) / probed)
                        .saturating_add(Effort::FLOOR)
                }
            };
            let held = u128::from(self.band.hold(factor));

            u64::try_from(u128::from(self.base) * held / u128::from(Band::ONE)).unwrap_or(u64::MAX)
        }
    }

    /// Deterministic work and output counters for implied-bound extraction passes.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Tally {
        read: u64,
        probed: u64,
        rows: u64,
        probes: u64,
        rounded: u64,
        dropped: u64,
    }

    impl Tally {
        /// Creates a tally for a single-row implied-bound pass.
        pub fn of_rows(read: u64, rows: u64, dropped: u64) -> Tally {
            Tally {
                read,
                rows,
                dropped,
                ..Tally::default()
            }
        }

        /// Creates a tally for a binary probing pass.
        pub fn of_probes(read: u64, probed: u64, probes: u64, rounded: u64) -> Tally {
            Tally {
                read,
                probed,
                probes,
                rounded,
                ..Tally::default()
            }
        }

        /// Returns the saturating sum of `self` and `other`.
        #[expect(
            clippy::should_implement_trait,
            reason = "it saturates, which an `Add` impl would hide"
        )]
        pub fn add(self, other: Tally) -> Tally {
            Tally {
                read: self.read.saturating_add(other.read),
                probed: self.probed.saturating_add(other.probed),
                rows: self.rows.saturating_add(other.rows),
                probes: self.probes.saturating_add(other.probes),
                rounded: self.rounded.saturating_add(other.rounded),
                dropped: self.dropped.saturating_add(other.dropped),
            }
        }

        /// Returns total matrix entries read across row and probing passes.
        pub fn read(&self) -> u64 {
            self.read
        }

        /// Returns how many binary columns were probed.
        pub fn probed(&self) -> u64 {
            self.probed
        }

        /// Returns how many implied bounds were extracted from individual rows.
        pub fn rows(&self) -> u64 {
            self.rows
        }

        /// Returns how many implied bounds were extracted from probing.
        pub fn probes(&self) -> u64 {
            self.probes
        }

        /// Returns how many probe implied bounds landed on continuous columns (rounded outwards).
        pub fn rounded(&self) -> u64 {
            self.rounded
        }

        /// Returns how many productive `(binary, target)` row pairs were skipped by per-row caps.
        pub fn dropped(&self) -> u64 {
            self.dropped
        }
    }

    /// Cumulative probing outputs used to scale [`Effort::allowed`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Yields {
        /// Binaries probed so far.
        pub probed: u64,
        /// Binaries fixed unconditionally because one value was infeasible.
        pub fixed: u64,
        /// Implied-bound records found.
        pub found: u64,
        /// Additional unconditional tightenings found.
        pub tightened: u64,
    }

    #[cfg(test)]
    mod tests {
        mod effort {
            use crate::lp::structure::implied_bound;

            // Before any probe the budget is its base; after, the yields' score per probe scales it, held in
            // the band, and a band of one value keeps the base whatever the probes yield.
            #[test]
            fn the_budget_scales_with_the_yields_per_probe_within_its_band() {
                let success =
                    implied_bound::Effort::new(1_000_000, implied_bound::Band::SUCCESS, None);
                assert_eq!(success.allowed(implied_bound::Yields::default()), 1_000_000);
                let barren = implied_bound::Yields {
                    probed: 1_000_000,
                    ..implied_bound::Yields::default()
                };
                assert_eq!(success.allowed(barren), 10_000);
                let one = implied_bound::Yields {
                    probed: 1,
                    ..implied_bound::Yields::default()
                };
                assert_eq!(success.allowed(one), 1_010_000);
                let rich = implied_bound::Yields {
                    probed: 2,
                    fixed: 1,
                    found: 3,
                    tightened: 2,
                };
                // (20 + 30 + 10 + 1) / 2 + 0.01 = 30.51.
                assert_eq!(success.allowed(rich), 30_510_000);
                let flooded = implied_bound::Yields {
                    probed: 1,
                    fixed: 1_000,
                    ..implied_bound::Yields::default()
                };
                assert_eq!(success.allowed(flooded), 100_000_000);

                let fixed = implied_bound::Effort::new(1_000_000, implied_bound::Band::FIXED, None);
                for yields in [barren, one, rich, flooded] {
                    assert_eq!(fixed.allowed(yields), 1_000_000);
                }
                assert_eq!(implied_bound::Band::new(2, 1), None);
            }
        }

        mod paced {
            use milp_simplex::{column as engine_column, row};

            use crate::control::tally as job_tally;
            use crate::control::{self, job, work};
            use crate::lp::structure::implied_bound::{self, probe};
            use crate::model::row as core_row;
            use crate::model::{builder, column, level};
            use crate::testing::mixed;

            fn grain() -> work::Grain {
                work::Grain::new(work::Units::new(64), work::Units::new(64))
            }

            fn limited() -> job::Job {
                job::Job::new(work::Limit::At(work::Units::new(u64::MAX / 4)), None)
            }

            // Under a limit the probes meter their whole reading once, less the nonzeros the caller says an
            // earlier action counted already, so the job reads the work done once, as a single meter of the
            // rest would.
            #[test]
            fn probes_under_a_limit_meter_their_reading_past_what_was_counted_once() {
                let mut probed = 0;
                for seed in 0..200 {
                    let mixed = mixed::Mixed::draw(seed);
                    let Some(problem) = mixed.problem() else {
                        continue;
                    };
                    let (lp, boxes) = super::read(problem);
                    let effort =
                        implied_bound::Effort::new(u64::MAX / 4, implied_bound::Band::FIXED, None);
                    let probe =
                        probe::Probe::new(lp.formulation().problem(), &boxes, effort, 1_000_000);
                    let classes = super::classes(&lp, &boxes);
                    let idle = probe.run(&classes, &mut job::Pace::idle(), 0).tally;
                    let whole = idle.read();
                    for counted in [0, whole / 2, whole, whole.saturating_add(1)] {
                        let job = limited();
                        let mut paced =
                            job::Pace::new(Some(&job), control::Point::RootRound, grain());
                        let tally = probe.run(&classes, &mut paced, counted).tally;
                        assert_eq!(tally.read(), whole, "seed {seed}");
                        let once = limited();
                        job::Pace::new(Some(&once), control::Point::RootRound, grain())
                            .meter(job_tally::Tally::separation(whole.saturating_sub(counted)));
                        assert_eq!(job.measured_done(), once.measured_done(), "seed {seed}");
                    }
                    probed += 1;
                }
                assert!(probed > 50, "{probed}");
            }

            // A chain of rows whose root reading alone is long, each bound moving one step a reading: with the
            // hard limit set where the job checks it, the root reads in strides that end with the frame, far
            // short of its whole reading, and probes nothing; with no frame it reads to its fixpoint.
            #[test]
            fn the_hard_limit_ends_a_long_root_reading_with_its_frame() {
                let length = 250_i64;
                let mut built = builder::Builder::new();
                let columns: Vec<column::Id> = (0..=length)
                    .map(|_| {
                        built
                            .column(
                                engine_column::Bounds::new(0, 2 * length).unwrap(),
                                column::Integrality::Integer,
                            )
                            .unwrap()
                    })
                    .collect();
                for (slot, pair) in columns.windows(2).enumerate() {
                    let [low, high] = pair else { unreachable!() };
                    built
                        .row(
                            vec![(*high, 1), (*low, -1)],
                            row::Range::AtLeast(1),
                            core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                        )
                        .unwrap();
                }
                let objective = built
                    .objective(vec![(*columns.first().unwrap(), 1)])
                    .unwrap();
                built
                    .level(level::Level::new(
                        objective,
                        0,
                        Some(1),
                        level::Rule::Exact,
                        None,
                        level::Position::Last,
                    ))
                    .unwrap();
                let (lp, boxes) = super::read(built.build());
                let classes = super::classes(&lp, &boxes);
                let run = |effort: implied_bound::Effort| {
                    let job = limited();
                    let mut paced = job::Pace::new(Some(&job), control::Point::RootRound, grain());
                    let extracted =
                        probe::Probe::new(lp.formulation().problem(), &boxes, effort, 1_000_000)
                            .run(&classes, &mut paced, 0);
                    (
                        extracted.records.len(),
                        extracted.tally.read(),
                        extracted.tally.probed(),
                    )
                };
                let free = run(implied_bound::Effort::new(
                    u64::MAX / 4,
                    implied_bound::Band::FIXED,
                    None,
                ));
                let hard = run(implied_bound::Effort::new(
                    u64::MAX / 4,
                    implied_bound::Band::FIXED,
                    Some(work::Units::new(1)),
                ));

                assert!(free.1 > 64 * length as u64, "{free:?}");
                assert!(hard.1 < free.1 / 4, "{hard:?} {free:?}");
                assert_eq!((hard.0, hard.2), (0, 0));
            }
        }

        mod probe {
            use std::collections::{BTreeMap, BTreeSet};

            use milp_simplex::{bound, row};

            use crate::control::job;
            use crate::lp::literal;
            use crate::lp::propagation::activity;
            use crate::lp::structure::implied_bound::{self, probe};
            use crate::model::row as core_row;
            use crate::model::{builder, level, problem};
            use crate::testing::mixed;

            // Whether the rows the record names, propagated alone to their own fixpoint with every reading
            // kept, reach its bound from the literal: the problem's columns with only those rows at the
            // limits the record read, the literal's column fixed, read under the thorough rule with no cap.
            // A value the rows alone rule out reaches every bound.
            // A budget no probe reaches, its factor fixed.
            fn unbounded() -> implied_bound::Effort {
                implied_bound::Effort::new(u64::MAX / 4, implied_bound::Band::FIXED, None)
            }

            fn replays(
                problem: &problem::MipProblem,
                record: &implied_bound::ImpliedBound,
            ) -> bool {
                let mut limits: BTreeMap<crate::model::row::Id, (Option<i64>, Option<i64>)> =
                    BTreeMap::new();
                for support in record.support() {
                    let entry = limits.entry(support.row()).or_insert((None, None));
                    match support.side() {
                        bound::Side::Upper => entry.1 = Some(support.limit()),
                        bound::Side::Lower => entry.0 = Some(support.limit()),
                    }
                }
                let mut built = builder::Builder::new();
                for (_, listed) in problem.columns().iter() {
                    built.column(listed.bounds(), listed.integrality()).unwrap();
                }
                for (slot, (row, (lower, upper))) in limits.iter().enumerate() {
                    let range = match (lower, upper) {
                        (Some(lower), Some(upper)) if lower == upper => row::Range::Equal(*lower),
                        (Some(lower), Some(upper)) => row::Range::between(*lower, *upper).unwrap(),
                        (Some(lower), None) => row::Range::AtLeast(*lower),
                        (None, Some(upper)) => row::Range::AtMost(*upper),
                        (None, None) => unreachable!(),
                    };
                    let terms = problem.rows().get(*row).unwrap().terms().to_vec();
                    built
                        .row(
                            terms,
                            range,
                            core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                        )
                        .unwrap();
                }
                let objective = built
                    .objective(vec![(crate::model::column::Id::new(0), 1)])
                    .unwrap();
                built
                    .level(level::Level::new(
                        objective,
                        0,
                        Some(1),
                        level::Rule::Exact,
                        None,
                        level::Position::Last,
                    ))
                    .unwrap();
                let alone = built.build();
                let mut activities = activity::Activities::new(&alone, &[], &[]).thorough();
                let y = crate::model::column::Id::new(record.literal().column().slot() as u32);
                let value = match record.literal().polarity() {
                    literal::Polarity::Positive => 1,
                    literal::Polarity::Negative => 0,
                };
                if activities.propagate(u64::MAX) == activity::Verdict::Empty
                    || activities.fix(y, value, u64::MAX) == activity::Verdict::Empty
                {
                    return true;
                }
                let x = crate::model::column::Id::new(record.column().slot() as u32);
                let (lower, upper) = activities.range(x).unwrap();
                let (p, q) = (record.bound().numerator(), record.bound().denominator());

                match record.side() {
                    bound::Side::Upper => q * upper <= p,
                    bound::Side::Lower => q * lower >= p,
                }
            }

            // On tiny mixed programs, every record a probe gives holds at every point that meets the rows
            // and replays from the rows it names alone, every bound it proves for every point holds at each,
            // and the records of several rows arise.
            #[test]
            fn every_probe_record_holds_and_replays_from_its_support() {
                let (mut records, mut chained, mut fixed) = (0_u64, 0_u64, 0_u64);
                for seed in 0..2000 {
                    let mixed = mixed::Mixed::draw(seed);
                    if mixed.problem().is_none() {
                        continue;
                    }
                    let (lp, boxes) = super::read(mixed.problem().unwrap());
                    let implied_bound::Extracted {
                        records: found,
                        tightenings,
                        tally,
                    } = probe::Probe::new(
                        lp.formulation().problem(),
                        &boxes,
                        unbounded(),
                        1_000_000,
                    )
                    .run(
                        &super::classes(&lp, &boxes),
                        &mut job::Pace::idle(),
                        0,
                    );
                    assert_eq!(tally.probes(), found.len() as u64);
                    let points = super::points(&mixed);
                    for record in &found {
                        records += 1;
                        let rows: BTreeSet<_> = record
                            .support()
                            .iter()
                            .map(|support| support.row())
                            .collect();
                        chained += u64::from(rows.len() >= 2);
                        assert_eq!(record.validity(), boxes.validity());
                        for point in &points {
                            assert!(
                                super::holds(point, record),
                                "seed {seed}: {record:?} at {point:?}"
                            );
                        }
                        assert!(
                            replays(lp.formulation().problem(), record),
                            "seed {seed}: {record:?} in {mixed:?}"
                        );
                    }
                    for change in &tightenings {
                        fixed += 1;
                        for point in &points {
                            assert!(
                                super::keeps(point, *change),
                                "seed {seed}: {change:?} at {point:?}"
                            );
                        }
                    }
                }

                assert!(
                    records > 1000 && chained > 100 && fixed > 10,
                    "{records} {chained} {fixed}"
                );
            }

            // Two variable upper bounds into a sum column into a row over the sum: with the binary at zero
            // both parts are zero, so the sum is, so the last column is; the record names all four rows.
            #[test]
            fn a_chain_of_rows_gives_its_record_with_every_row_behind_it() {
                let mixed = mixed::Mixed {
                    integers: vec![(0, 1), (0, 3), (0, 3)],
                    continuous: vec![(0, 6), (0, 6)],
                    rows: vec![
                        (vec![-3, 1, 0, 0, 0], row::Range::AtMost(0)),
                        (vec![-3, 0, 1, 0, 0], row::Range::AtMost(0)),
                        (vec![0, 1, 1, -1, 0], row::Range::Equal(0)),
                        (vec![0, 0, 0, -1, 1], row::Range::AtMost(0)),
                    ],
                    objectives: vec![vec![1, 0, 0, 0, 0]],
                    indicators: Vec::new(),
                };
                let (lp, boxes) = super::read(mixed.problem().unwrap());
                let found =
                    probe::Probe::new(lp.formulation().problem(), &boxes, unbounded(), 1_000_000)
                        .run(&super::classes(&lp, &boxes), &mut job::Pace::idle(), 0)
                        .records;
                let record = found
                    .iter()
                    .find(|record| {
                        record.column().slot() == 4
                            && record.side() == bound::Side::Upper
                            && record.literal().polarity() == literal::Polarity::Negative
                    })
                    .unwrap();
                let rows: BTreeSet<usize> = record
                    .support()
                    .iter()
                    .map(|support| support.row().slot())
                    .collect();

                assert_eq!(record.bound().numerator(), 0);
                assert_eq!(rows, BTreeSet::from([0, 1, 2, 3]));
                assert!(replays(lp.formulation().problem(), record));
            }
        }

        mod rows {
            use milp_simplex::{bound, column, row};

            use crate::lp::literal;
            use crate::lp::structure::implied_bound::rows;
            use crate::model::column as core_column;
            use crate::model::row as core_row;
            use crate::model::{builder, level};
            use crate::testing::mixed;

            const INTEGER: core_column::Integrality = core_column::Integrality::Integer;
            const CONTINUOUS: core_column::Integrality = core_column::Integrality::Continuous;

            // One level over the columns given densely, with the rows given.
            fn program(
                columns: &[(i64, i64, core_column::Integrality)],
                rows: &[(Vec<i64>, row::Range)],
            ) -> crate::model::problem::MipProblem {
                let mut built = builder::Builder::new();
                for (lower, upper, integrality) in columns {
                    built
                        .column(column::Bounds::new(*lower, *upper).unwrap(), *integrality)
                        .unwrap();
                }
                for (slot, (terms, range)) in rows.iter().enumerate() {
                    let terms = terms
                        .iter()
                        .enumerate()
                        .filter(|(_, value)| **value != 0)
                        .map(|(slot, value)| (core_column::Id::new(slot as u32), *value))
                        .collect();
                    built
                        .row(
                            terms,
                            *range,
                            core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                        )
                        .unwrap();
                }
                let objective = built.objective(vec![(core_column::Id::new(0), 1)]).unwrap();
                built
                    .level(level::Level::new(
                        objective,
                        0,
                        Some(1),
                        level::Rule::Exact,
                        None,
                        level::Position::Last,
                    ))
                    .unwrap();

                built.build()
            }

            // On tiny mixed programs, every record one row side gives holds at every point that meets the
            // rows, every bound it proves for every point holds at each, and both come from the row pass
            // alone.
            #[test]
            fn every_row_record_holds_at_every_point() {
                let (mut records, mut longer) = (0_u64, 0_u64);
                for seed in 0..2000 {
                    let mixed = mixed::Mixed::draw(seed);
                    let (lp, boxes) = super::read(mixed.problem().unwrap());
                    let classes = super::classes(&lp, &boxes);
                    let extracted =
                        rows::Rows::new(lp.formulation().problem(), &boxes, 64).run(&classes);
                    let (found, fixed, tally) =
                        (extracted.records, extracted.tightenings, extracted.tally);
                    assert_eq!(tally.rows(), found.len() as u64);
                    let points = super::points(&mixed);
                    for record in &found {
                        records += 1;
                        longer += u64::from(
                            record.support().len() == 1 && record.bound().denominator() > 1,
                        );
                        assert_eq!(record.validity(), boxes.validity());
                        for point in &points {
                            assert!(
                                super::holds(point, record),
                                "seed {seed}: {record:?} at {point:?}"
                            );
                        }
                    }
                    for change in &fixed {
                        for point in &points {
                            assert!(
                                super::keeps(point, *change),
                                "seed {seed}: {change:?} at {point:?}"
                            );
                        }
                    }
                }

                assert!(records > 2000, "{records} {longer}");
            }

            // A side of three columns, 3x + 7y + w ≤ 14 over a binary y, puts x at most 7/3 once y is one:
            // exactly for a continuous x, rounded down to 2 for an integer one.
            #[test]
            fn a_third_is_exact_on_a_continuous_column_and_rounded_on_an_integer_one() {
                for (kind, (p, q)) in [(CONTINUOUS, (7, 3)), (INTEGER, (2, 1))] {
                    let problem = program(
                        &[(0, 4, kind), (0, 1, INTEGER), (0, 5, CONTINUOUS)],
                        &[(vec![3, 7, 1], row::Range::AtMost(14))],
                    );
                    let (lp, boxes) = super::read(problem);
                    let found = rows::Rows::new(lp.formulation().problem(), &boxes, 64)
                        .run(&super::classes(&lp, &boxes))
                        .records;
                    let record = found
                        .iter()
                        .find(|record| record.column().slot() == 0)
                        .unwrap();
                    assert_eq!(record.literal().column().slot(), 1);
                    assert_eq!(record.literal().polarity(), literal::Polarity::Positive);
                    assert_eq!(record.side(), bound::Side::Upper);
                    assert_eq!(
                        (record.bound().numerator(), record.bound().denominator()),
                        (p, q)
                    );
                }
            }

            // A binary with a negative coefficient is read through its complement: −5y + x + w ≤ 0 says
            // y at zero leaves x nothing above zero.
            #[test]
            fn a_complemented_binary_gives_its_record_at_zero() {
                let problem = program(
                    &[(0, 4, INTEGER), (0, 1, INTEGER), (0, 5, CONTINUOUS)],
                    &[(vec![1, -5, 1], row::Range::AtMost(0))],
                );
                let (lp, boxes) = super::read(problem);
                let found = rows::Rows::new(lp.formulation().problem(), &boxes, 64)
                    .run(&super::classes(&lp, &boxes))
                    .records;
                let record = found
                    .iter()
                    .find(|record| record.column().slot() == 0)
                    .unwrap();

                assert_eq!(record.literal().polarity(), literal::Polarity::Negative);
                assert_eq!(record.bound().numerator(), 0);
            }

            // A continuous column boxed to [0, 1] is no antecedent.
            #[test]
            fn no_record_from_a_continuous_unit_column() {
                let problem = program(
                    &[(0, 4, INTEGER), (0, 1, CONTINUOUS)],
                    &[(vec![1, -3], row::Range::AtMost(0))],
                );
                let (lp, boxes) = super::read(problem);
                let found = rows::Rows::new(lp.formulation().problem(), &boxes, 64)
                    .run(&super::classes(&lp, &boxes))
                    .records;
                assert!(found.is_empty(), "{found:?}");
            }

            // The cap on one side's pairs keeps the first and counts the rest.
            #[test]
            fn a_sides_cap_drops_and_counts_its_pairs() {
                let problem = program(
                    &[
                        (0, 4, INTEGER),
                        (0, 4, INTEGER),
                        (0, 1, INTEGER),
                        (0, 1, INTEGER),
                    ],
                    &[(vec![1, 1, 3, 3], row::Range::AtMost(6))],
                );
                let (lp, boxes) = super::read(problem);
                let classes = super::classes(&lp, &boxes);
                let all = rows::Rows::new(lp.formulation().problem(), &boxes, 64)
                    .run(&classes)
                    .records;
                let capped = rows::Rows::new(lp.formulation().problem(), &boxes, 1).run(&classes);
                let (one, tally) = (capped.records, capped.tally);

                assert_eq!(all.len(), 4);
                assert_eq!(one.len(), 1);
                assert_eq!(tally.dropped(), 3);
            }
        }

        use std::sync::Arc;

        use milp_simplex::{bound, row};

        use crate::lp::structure::{classifier, implied_bound};
        use crate::lp::{self, boxes, change, formulation};
        use crate::testing::mixed;

        // A problem's node LP and the boxes a level's root reads.
        fn read(problem: crate::model::problem::MipProblem) -> (lp::NodeLp, boxes::Boxes) {
            let lp = lp::NodeLp::new(formulation::Formulation::new(Arc::new(problem)).unwrap());
            let boxes = boxes::Boxes::read(&lp, &[]).unwrap();

            (lp, boxes)
        }

        fn classes(lp: &lp::NodeLp, boxes: &boxes::Boxes) -> crate::lp::structure::class::Classes {
            classifier::Classifier::new(lp.formulation().problem(), boxes, None).classes()
        }

        // Every point of a mixed program's boxes that meets its rows, in halves: integer columns at
        // whole values, continuous ones at every half between their bounds.
        fn points(mixed: &mixed::Mixed) -> Vec<Vec<i64>> {
            let halves =
                mixed
                    .continuous
                    .iter()
                    .fold(vec![Vec::new()], |points, (lower, upper)| {
                        points
                            .iter()
                            .flat_map(|point: &Vec<i64>| {
                                (2 * lower..=2 * upper).map(move |value| {
                                    let mut longer = point.clone();
                                    longer.push(value);
                                    longer
                                })
                            })
                            .collect()
                    });

            mixed
                .assignments()
                .iter()
                .flat_map(|integers| {
                    halves.iter().map(move |halves| {
                        integers
                            .iter()
                            .map(|value| 2 * value)
                            .chain(halves.iter().copied())
                            .collect::<Vec<i64>>()
                    })
                })
                .filter(|point| {
                    mixed.rows.iter().all(|(terms, range)| {
                        let activity: i128 = terms
                            .iter()
                            .zip(point)
                            .map(|(a, x)| i128::from(*a) * i128::from(*x))
                            .sum();
                        match range {
                            row::Range::AtMost(upper) => activity <= 2 * i128::from(*upper),
                            row::Range::AtLeast(lower) => activity >= 2 * i128::from(*lower),
                            row::Range::Equal(value) => activity == 2 * i128::from(*value),
                            row::Range::Between(between) => {
                                2 * i128::from(between.lower()) <= activity
                                    && activity <= 2 * i128::from(between.upper())
                            }
                        }
                    })
                })
                .collect()
        }

        // Whether a point in halves keeps the record: its literal false, or its column within the bound.
        fn holds(point: &[i64], record: &implied_bound::ImpliedBound) -> bool {
            let literal = *point.get(record.literal().column().slot()).unwrap();
            let truth = match record.literal().polarity() {
                crate::lp::literal::Polarity::Positive => literal == 2,
                crate::lp::literal::Polarity::Negative => literal == 0,
            };
            let x = i128::from(*point.get(record.column().slot()).unwrap());
            let (p, q) = (record.bound().numerator(), record.bound().denominator());

            !truth
                || match record.side() {
                    bound::Side::Upper => q * x <= 2 * p,
                    bound::Side::Lower => q * x >= 2 * p,
                }
        }

        // Whether a point in halves keeps a bound.
        fn keeps(point: &[i64], change: change::Change) -> bool {
            let value = *point.get(change.column().slot()).unwrap();
            match change.side() {
                bound::Side::Lower => value >= 2 * change.value(),
                bound::Side::Upper => value <= 2 * change.value(),
            }
        }
    }
}
pub mod inequality {
    //! Normalized exact `<=` linear inequalities over node LP columns.

    use std::collections::BTreeMap;

    use milp_simplex::bound;

    use crate::lp::{boxes, column, row};
    use crate::model::column as core_column;
    use crate::model::row as core_row;

    /// Exact linear inequality `sum(a_j * x_j) <= upper` in `i128` over node LP columns.
    ///
    /// Terms are stored in canonical column order with duplicates summed and zero terms omitted.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Inequality {
        terms: BTreeMap<column::Id, i128>,
        upper: i128,
    }

    impl Inequality {
        /// Builds an inequality from `(column, coefficient)` terms and `upper`.
        ///
        /// Returns `None` if summing duplicate column coefficients overflows `i128`.
        pub fn new(
            terms: impl IntoIterator<Item = (column::Id, i128)>,
            upper: i128,
        ) -> Option<Inequality> {
            let terms = terms
                .into_iter()
                .try_fold(BTreeMap::new(), |mut merged, (id, value)| {
                    let entry: &mut i128 = merged.entry(id).or_insert(0);
                    *entry = entry.checked_add(value)?;

                    Some(merged)
                })?
                .into_iter()
                .filter(|(_, value)| *value != 0)
                .collect();

            Some(Inequality { terms, upper })
        }

        /// Normalizes one finite `side` of a node LP `row` with proof-level `sides` into `<=` form.
        ///
        /// Returns `None` if the requested side is free or overflows `i128`.
        pub fn of_row(
            listed: &row::Row,
            side: bound::Side,
            sides: (core_column::Side, core_column::Side),
        ) -> Option<Inequality> {
            Inequality::of_side(
                listed
                    .terms()
                    .iter()
                    .map(|(id, value)| (*id, i128::from(*value))),
                side,
                sides,
            )
        }

        /// Translates a problem row's terms onto node LP columns via `boxes`.
        ///
        /// Returns `None` if any column in `listed` is missing from `boxes.map()`.
        pub fn problem_terms(
            listed: &core_row::Row,
            boxes: &boxes::Boxes,
        ) -> Option<Vec<(column::Id, i128)>> {
            listed
                .terms()
                .iter()
                .map(|(col, value)| Some((boxes.map().column(*col)?, i128::from(*value))))
                .collect()
        }

        /// Normalizes `terms` at `side` given proof-level `(lower, upper)` row sides.
        ///
        /// Negates terms and bound for [`bound::Side::Lower`]; returns `None` if the side is free.
        pub fn of_side(
            terms: impl IntoIterator<Item = (column::Id, i128)>,
            side: bound::Side,
            (lower, upper): (core_column::Side, core_column::Side),
        ) -> Option<Inequality> {
            match (side, lower, upper) {
                (bound::Side::Upper, _, core_column::Side::Finite(upper)) => {
                    Inequality::new(terms, i128::from(upper))
                }
                (bound::Side::Lower, core_column::Side::Finite(lower), _) => Inequality::new(
                    terms.into_iter().map(|(id, value)| (id, -value)),
                    -i128::from(lower),
                ),
                (bound::Side::Upper, _, core_column::Side::Free)
                | (bound::Side::Lower, core_column::Side::Free, _) => None,
            }
        }

        /// Returns the exact `<=` right-hand side.
        pub fn upper(&self) -> i128 {
            self.upper
        }

        /// Iterates over nonzero `(column, coefficient)` terms in canonical column order.
        pub fn terms(&self) -> impl Iterator<Item = (column::Id, i128)> + '_ {
            self.terms.iter().map(|(id, value)| (*id, *value))
        }

        /// Returns the number of nonzero terms.
        pub fn len(&self) -> usize {
            self.terms.len()
        }

        /// Returns whether the inequality has no nonzero terms.
        pub fn is_empty(&self) -> bool {
            self.terms.is_empty()
        }
    }
}
pub mod opening {
    //! Detection of binary opening (gating) columns from constraint shape.

    use std::collections::BTreeMap;

    use milp_simplex::row as engine_row;

    use crate::model::{column, problem, row};

    /// All detected opening (gating) columns in canonical column order, with nonzeros scanned.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Openers {
        openers: Vec<Opener>,
        read: u64,
    }

    impl Openers {
        /// Creates an openers collection from `openers` and scanned entry count `read`.
        pub fn new(openers: Vec<Opener>, read: u64) -> Openers {
            Openers { openers, read }
        }

        /// Returns all detected [`Opener`] columns in canonical column order.
        pub fn openers(&self) -> &[Opener] {
            &self.openers
        }

        /// Returns the total row ranges and terms scanned to detect these openers.
        pub fn read(&self) -> u64 {
            self.read
        }
    }

    /// One binary column that gates nonnegative columns via rows `sum(a_j * x_j) - u * g <= 0`.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Opener {
        column: column::Id,
        rows: Vec<(row::Id, i64)>,
        gated: Vec<(column::Id, i128)>,
    }

    impl Opener {
        /// Creates an opener record for binary `column`, its gating `(row, u)` rows, and `gated`
        /// `(column, capacity)` pairs.
        pub fn new(
            column: column::Id,
            rows: Vec<(row::Id, i64)>,
            gated: Vec<(column::Id, i128)>,
        ) -> Opener {
            Opener {
                column,
                rows,
                gated,
            }
        }

        /// Returns the gating binary column identifier.
        pub fn column(&self) -> column::Id {
            self.column
        }

        /// Returns the gating `(row, gate_coefficient_magnitude)` rows in canonical row order.
        pub fn rows(&self) -> &[(row::Id, i64)] {
            &self.rows
        }

        /// Returns the gated `(column, min_capacity)` pairs in canonical column order.
        pub fn gated(&self) -> &[(column::Id, i128)] {
            &self.gated
        }
    }

    /// Scans a [`problem::MipProblem`] for binary opening columns purely from constraint structure.
    #[derive(Clone, Copy, Debug)]
    pub struct Detection<'p> {
        problem: &'p problem::MipProblem,
    }

    impl<'p> Detection<'p> {
        /// Creates an opener detector over `problem`.
        pub fn new(problem: &'p problem::MipProblem) -> Detection<'p> {
            Detection { problem }
        }

        /// Detects all opening columns under optional caller upper `columns` caps.
        pub fn openers(&self, columns: &[(column::Id, i128)]) -> Openers {
            let caps = columns.iter().fold(BTreeMap::new(), |mut caps, (id, cap)| {
                caps.entry(*id)
                    .and_modify(|held: &mut i128| *held = (*held).min(*cap))
                    .or_insert(*cap);
                caps
            });
            let mut read: u64 = 0;
            let mut found: Vec<(column::Id, row::Id, i64, &[(column::Id, i64)])> = Vec::new();
            for (id, listed) in self.problem.rows().iter() {
                read = read.saturating_add(1);
                if listed.range() != engine_row::Range::AtMost(0) {
                    continue;
                }
                read = read.saturating_add(u64::try_from(listed.terms().len()).unwrap_or(u64::MAX));
                if let Some((gate, u)) = self.gate(listed.terms(), &caps) {
                    found.push((gate, id, u, listed.terms()));
                }
            }
            // By gate, each gate's rows in row order: the sort is stable and the rows were met in order.
            found.sort_by_key(|(gate, _, _, _)| *gate);
            let openers = found
                .chunk_by(|(one, _, _, _), (other, _, _, _)| one == other)
                .filter_map(|rows| {
                    let (gate, _, _, _) = rows.first()?;
                    // Each gated column's least capacity over the gate's rows.
                    let mut gated: Vec<(column::Id, i128)> = rows
                        .iter()
                        .flat_map(|(_, _, u, terms)| {
                            terms
                                .iter()
                                .filter(|(col, _)| col != gate)
                                .map(|(col, a)| (*col, i128::from(*u) / i128::from(*a).max(1)))
                        })
                        .collect();
                    gated.sort_unstable();
                    gated.dedup_by_key(|(col, _)| *col);

                    Some(Opener::new(
                        *gate,
                        rows.iter().map(|(_, listed, u, _)| (*listed, *u)).collect(),
                        gated,
                    ))
                })
                .collect();

            Openers::new(openers, read)
        }

        fn gate(
            &self,
            terms: &[(column::Id, i64)],
            caps: &BTreeMap<column::Id, i128>,
        ) -> Option<(column::Id, i64)> {
            let mut negative = terms.iter().filter(|(_, a)| *a < 0);
            let (gate, a) = negative.next().copied()?;
            if negative.next().is_some() || terms.len() < 2 {
                return None;
            }
            let listed = self.problem.columns().get(gate)?;
            let upper = caps
                .get(&gate)
                .map_or(i128::from(listed.bounds().upper()), |cap| {
                    i128::from(listed.bounds().upper()).min(*cap)
                });
            let binary = listed.integrality() == column::Integrality::Integer
                && listed.bounds().lower() == 0
                && upper == 1;
            let rest = terms
                .iter()
                .filter(|(col, _)| *col != gate)
                .all(|(col, a)| {
                    *a > 0
                        && self
                            .problem
                            .columns()
                            .get(*col)
                            .is_some_and(|other| other.bounds().lower() == 0)
                });

            (binary && rest).then(|| (gate, a.saturating_neg()))
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_simplex::{column, row};

        use crate::lp::structure::opening;
        use crate::model::column as core_column;
        use crate::model::row as core_row;
        use crate::model::{builder, level, problem};

        const INTEGER: core_column::Integrality = core_column::Integrality::Integer;
        const CONTINUOUS: core_column::Integrality = core_column::Integrality::Continuous;

        fn problem(
            columns: &[(i64, i64, core_column::Integrality)],
            rows: &[(Vec<i64>, row::Range)],
        ) -> problem::MipProblem {
            let mut built = builder::Builder::new();
            for (lower, upper, integrality) in columns {
                built
                    .column(column::Bounds::new(*lower, *upper).unwrap(), *integrality)
                    .unwrap();
            }
            for (slot, (terms, range)) in rows.iter().enumerate() {
                let terms = terms
                    .iter()
                    .enumerate()
                    .filter(|(_, value)| **value != 0)
                    .map(|(slot, value)| (core_column::Id::new(slot as u32), *value))
                    .collect();
                built
                    .row(
                        terms,
                        *range,
                        core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                    )
                    .unwrap();
            }
            let objective = built.objective(vec![(core_column::Id::new(0), 1)]).unwrap();
            built
                .level(level::Level::new(
                    objective,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();

            built.build()
        }

        #[test]
        fn opening_columns_are_read_from_the_rows_shape() {
            let columns = [
                (0, 1, INTEGER),
                (0, 1, INTEGER),
                (0, 9, INTEGER),
                (0, 9, INTEGER),
                (-1, 9, CONTINUOUS),
                (0, 2, INTEGER),
            ];
            let rows = [
                (vec![-7, 0, 2, 1, 0, 0], row::Range::AtMost(0)),
                (vec![-5, 0, 1, 0, 0, 0], row::Range::AtMost(0)),
                (vec![0, -3, 1, -1, 0, 0], row::Range::AtMost(0)),
                (vec![0, -3, 0, 0, 1, 0], row::Range::AtMost(0)),
                (vec![0, -3, 1, 0, 0, 0], row::Range::AtMost(1)),
                (vec![0, 0, 1, 0, 0, -4], row::Range::AtMost(0)),
                (vec![0, -4, 0, 1, 0, 0], row::Range::AtMost(0)),
                (vec![1, 1, 0, 0, 0, 0], row::Range::AtLeast(1)),
            ];
            let built = problem(&columns, &rows);
            let openers = opening::Detection::new(&built).openers(&[]);
            let found: Vec<(u32, Vec<(u32, i64)>, Vec<(u32, i128)>)> = openers
                .openers()
                .iter()
                .map(|opener| {
                    (
                        opener.column().get(),
                        opener
                            .rows()
                            .iter()
                            .map(|(listed, u)| (listed.get(), *u))
                            .collect(),
                        opener
                            .gated()
                            .iter()
                            .map(|(col, capacity)| (col.get(), *capacity))
                            .collect(),
                    )
                })
                .collect();

            assert_eq!(
                found,
                vec![
                    (0, vec![(0, 7), (1, 5)], vec![(2, 3), (3, 7)]),
                    (1, vec![(6, 4)], vec![(3, 4)]),
                ]
            );
            assert_eq!(openers.read(), 8 + 3 + 2 + 3 + 2 + 2 + 2);

            let capped = opening::Detection::new(&built).openers(&[(core_column::Id::new(1), 0)]);
            assert_eq!(capped.openers().len(), 1);
        }
    }
}
pub mod slack {
    //! Slack-row and loose-column elimination pass prior to component splitting.

    pub(crate) mod tally {
        //! Maintain exact row activities, column degrees, and live play state incrementally during the slack pass, because eliminating one row or column only affects its incident rows and columns.

        use crate::control::job;
        use crate::lp::structure::slack;
        use crate::model::{column, problem, row};

        #[derive(Clone, Debug)]
        pub(crate) struct Tally<'p> {
            problem: &'p problem::MipProblem,
            rows: Vec<RowEntry>,
            columns: Vec<ColumnEntry>,
            adjacency: slack::Adjacency,
            read: u64,
        }

        impl<'p> Tally<'p> {
            pub(crate) fn new(
                problem: &'p problem::MipProblem,
                sides: &[(Option<i128>, Option<i128>)],
                boxes: Vec<(i128, i128)>,
                pace: &mut job::Pace,
            ) -> Result<Tally<'p>, (u64, Vec<(i128, i128)>)> {
                let width = problem.columns().len();
                let plays: Vec<slack::Play> = (0..width)
                    .map(|slot| match boxes.get(slot) {
                        Some((lower, upper)) if lower < upper => slack::Play::Live,
                        _ => slack::Play::Out,
                    })
                    .collect();
                let forces: Vec<slack::Force> = problem
                    .rows()
                    .iter()
                    .map(|(id, _)| match sides.get(id.slot()) {
                        Some((None, None)) | None => slack::Force::Open,
                        Some(_) => slack::Force::InForce,
                    })
                    .collect();
                let adjacency = slack::Adjacency::new(problem, &forces, &plays);
                let mut columns: Vec<ColumnEntry> = boxes
                    .iter()
                    .copied()
                    .zip(plays)
                    .map(|(bounds, play)| ColumnEntry {
                        bounds,
                        play,
                        count: slack::Count::default(),
                    })
                    .collect();
                let mut rows: Vec<RowEntry> = Vec::with_capacity(problem.rows().len());
                let mut read: u64 = 0;

                for (id, listed) in problem.rows().iter() {
                    let side = sides.get(id.slot()).copied().unwrap_or((None, None));
                    let force = forces.get(id.slot()).copied().unwrap_or(slack::Force::Open);
                    if force != slack::Force::InForce {
                        rows.push(RowEntry {
                            sides: side,
                            sum: None,
                            force,
                            alive: 0,
                        });
                        continue;
                    }
                    let terms = u64::try_from(listed.terms().len()).unwrap_or(0);
                    read = read.saturating_add(terms);
                    if pace.step(crate::control::tally::Tally::propagation(terms), terms)
                        != job::Verdict::Go
                    {
                        return Err((read, boxes));
                    }
                    let mut alive = 0_u32;
                    for (col, a) in listed.terms() {
                        if let Some(entry) = columns.get_mut(col.slot())
                            && entry.play == slack::Play::Live
                        {
                            alive = alive.saturating_add(1);
                            entry.count = entry.count.with(side, *a, slack::Step::Join);
                        }
                    }
                    let sum = listed.terms().iter().try_fold(
                        (0_i128, 0_i128),
                        |(least, most), (col, a)| {
                            let (low, high) =
                                slack::Quotient::term(*a, columns.get(col.slot())?.bounds)?;

                            Some((least.checked_add(low)?, most.checked_add(high)?))
                        },
                    );
                    rows.push(RowEntry {
                        sides: side,
                        sum,
                        force,
                        alive,
                    });
                }

                Ok(Tally {
                    problem,
                    rows,
                    columns,
                    adjacency,
                    read,
                })
            }

            pub(crate) fn read(&self) -> u64 {
                self.read
            }

            pub(crate) fn live(&self, col: usize) -> bool {
                self.columns
                    .get(col)
                    .is_some_and(|entry| entry.play == slack::Play::Live)
            }

            pub(crate) fn redundant(&self, row_slot: usize) -> bool {
                let Some(entry) = self.rows.get(row_slot) else {
                    return false;
                };
                let (slack::Force::InForce, Some((least, most)), (low, high)) =
                    (entry.force, entry.sum, entry.sides)
                else {
                    return false;
                };

                low.is_none_or(|low| least >= low) && high.is_none_or(|high| most <= high)
            }

            pub(crate) fn retire(
                &mut self,
                row_slot: usize,
                force: slack::Force,
                touched: &mut Vec<usize>,
            ) {
                touched.clear();
                let Some(entry) = self.rows.get_mut(row_slot) else {
                    return;
                };
                if entry.force != slack::Force::InForce {
                    return;
                }
                entry.force = force;
                let side = entry.sides;
                let terms = self
                    .problem
                    .rows()
                    .get(row::Id::new(u32::try_from(row_slot).unwrap_or(u32::MAX)))
                    .map_or(&[][..], |listed| listed.terms());
                self.read = self
                    .read
                    .saturating_add(u64::try_from(terms.len()).unwrap_or(0));
                for (col, a) in terms {
                    if let Some(col_entry) = self.columns.get_mut(col.slot())
                        && col_entry.play == slack::Play::Live
                    {
                        col_entry.count = col_entry.count.with(side, *a, slack::Step::Leave);
                        touched.push(col.slot());
                    }
                }
            }

            pub(crate) fn relaxing(&self, col: usize) -> Option<i128> {
                let entry = self.columns.get(col)?;
                let slack::Count { rows, up, down } = entry.count;
                let (lower, upper) = entry.bounds;

                match (rows, up, down) {
                    (0, _, _) => None,
                    (_, 0, _) => Some(upper),
                    (_, _, 0) => Some(lower),
                    _ => None,
                }
            }

            pub(crate) fn fix(&mut self, col: usize, value: i128, touched: &mut Vec<usize>) {
                self.narrow(col, (value, value), touched);
            }

            pub(crate) fn single(&mut self, row_slot: usize, touched: &mut Vec<usize>) -> bool {
                touched.clear();
                let Some(row_entry) = self.rows.get(row_slot).copied() else {
                    return false;
                };
                if row_entry.alive != 1 || row_entry.force != slack::Force::InForce {
                    return false;
                }
                let problem = self.problem;
                let Ok(row_id) = u32::try_from(row_slot) else {
                    return false;
                };
                let Some(listed) = problem.rows().get(row::Id::new(row_id)) else {
                    return false;
                };
                self.read = self
                    .read
                    .saturating_add(u64::try_from(listed.terms().len()).unwrap_or(0));
                let Some((id, a)) = listed
                    .terms()
                    .iter()
                    .copied()
                    .find(|(col, _)| self.live(col.slot()))
                else {
                    return false;
                };
                let integer = problem
                    .columns()
                    .get(id)
                    .is_some_and(|listed| listed.integrality() == column::Integrality::Integer);
                if !integer && a != 1 && a != -1 {
                    return false;
                }
                let col = id.slot();
                let Some(&(lower, upper)) = self.columns.get(col).map(|entry| &entry.bounds) else {
                    return false;
                };
                let Some((least, most)) = row_entry.sum else {
                    return false;
                };
                let (low, high) = row_entry.sides;
                let Some((own_low, own_high)) = slack::Quotient::term(a, (lower, upper)) else {
                    return false;
                };
                let Some(rest) = least.checked_sub(own_low) else {
                    return false;
                };
                if most.checked_sub(own_high) != Some(rest) {
                    return false;
                }
                let a = i128::from(a);
                let less = |side: Option<i128>| match side {
                    Some(side) => side.checked_sub(rest).map(Some),
                    None => Some(None),
                };
                let (Some(from_low), Some(from_high)) = (less(low), less(high)) else {
                    return false;
                };
                let (least_side, most_side) = match a > 0 {
                    true => (from_low, from_high),
                    false => (from_high, from_low),
                };
                let next_lower = match least_side {
                    Some(need) => {
                        let Some(ceil) = slack::Quotient::ceil(need, a) else {
                            return false;
                        };
                        ceil.max(lower)
                    }
                    None => lower,
                };
                let next_upper = match most_side {
                    Some(room) => {
                        let Some(floor) = slack::Quotient::floor(room, a) else {
                            return false;
                        };
                        floor.min(upper)
                    }
                    None => upper,
                };
                if next_lower > next_upper {
                    return false;
                }
                if (next_lower, next_upper) == (lower, upper) {
                    return true;
                }

                self.narrow(col, (next_lower, next_upper), touched);
                true
            }

            pub(crate) fn fills(&self, col: usize) -> Option<(usize, i64)> {
                let col_entry = self.columns.get(col)?;
                if col_entry.count.rows != 1 {
                    return None;
                }
                let (row_slot, a) =
                    self.adjacency.rows_of(col).iter().copied().find(|(r, _)| {
                        self.rows
                            .get(*r)
                            .is_some_and(|e| e.force == slack::Force::InForce)
                    })?;
                if a != 1 && a != -1 {
                    return None;
                }
                let (lower, upper) = col_entry.bounds;
                let row_entry = self.rows.get(row_slot)?;
                let (least, most) = row_entry.sum?;
                let (own_low, own_high) = slack::Quotient::term(a, (lower, upper))?;
                let (rest_low, rest_high) =
                    (least.checked_sub(own_low)?, most.checked_sub(own_high)?);
                let (low, high) = row_entry.sides;
                let holds = match a {
                    1 => {
                        low.is_none_or(|low| {
                            low.checked_sub(rest_low).is_some_and(|need| need <= upper)
                        }) && high.is_none_or(|high| {
                            high.checked_sub(rest_high)
                                .is_some_and(|room| lower <= room)
                        })
                    }
                    _ => {
                        high.is_none_or(|high| {
                            rest_high
                                .checked_sub(high)
                                .is_some_and(|need| need <= upper)
                        }) && low.is_none_or(|low| {
                            rest_low.checked_sub(low).is_some_and(|room| lower <= room)
                        })
                    }
                };

                holds.then_some((row_slot, a))
            }

            pub(crate) fn release(&mut self, col: usize) {
                if let Some(entry) = self.columns.get_mut(col) {
                    entry.play = slack::Play::Out;
                }
            }

            pub(crate) fn finish(self) -> (Vec<slack::Force>, Vec<(i128, i128)>, u64) {
                let forces = self.rows.into_iter().map(|entry| entry.force).collect();
                let boxes = self.columns.into_iter().map(|entry| entry.bounds).collect();

                (forces, boxes, self.read)
            }

            fn narrow(&mut self, col: usize, next: (i128, i128), touched: &mut Vec<usize>) {
                touched.clear();
                let before = self.columns.get(col).map_or(next, |entry| entry.bounds);
                let fixed = next.0 == next.1;
                if let Some(entry) = self.columns.get_mut(col) {
                    entry.bounds = next;
                    if fixed {
                        entry.play = slack::Play::Out;
                    }
                }
                let incident = self.adjacency.rows_of(col);
                self.read = self
                    .read
                    .saturating_add(u64::try_from(incident.len()).unwrap_or(0));
                for &(row_slot, a) in incident {
                    if let Some(entry) = self.rows.get_mut(row_slot) {
                        entry.sum = entry.sum.and_then(|(least, most)| {
                            let (old_low, old_high) = slack::Quotient::term(a, before)?;
                            let (new_low, new_high) = slack::Quotient::term(a, next)?;

                            Some((
                                least.checked_sub(old_low)?.checked_add(new_low)?,
                                most.checked_sub(old_high)?.checked_add(new_high)?,
                            ))
                        });
                        if fixed {
                            entry.alive = entry.alive.saturating_sub(1);
                        }
                        if entry.force == slack::Force::InForce {
                            touched.push(row_slot);
                        }
                    }
                }
            }
        }

        #[derive(Clone, Copy, Debug)]
        struct RowEntry {
            sides: (Option<i128>, Option<i128>),
            sum: Option<(i128, i128)>,
            force: slack::Force,
            alive: u32,
        }

        #[derive(Clone, Copy, Debug)]
        struct ColumnEntry {
            bounds: (i128, i128),
            play: slack::Play,
            count: slack::Count,
        }
    }

    use std::collections::BTreeMap;

    use milp_simplex::row as engine_row;

    use crate::control::job;
    use crate::model::{column, problem, row};
    use crate::space::hold;

    /// Output of the slack elimination pass: row force statuses, column release sequence, narrowed
    /// boxes, and entries scanned.
    ///
    /// Any point satisfying the remaining [`Force::InForce`] rows inside [`Slack::boxes`] extends to
    /// a full feasible point via [`Slack::fill`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Slack {
        forces: Vec<Force>,
        releases: Vec<Release>,
        sides: Vec<(Option<i128>, Option<i128>)>,
        boxes: Vec<(i128, i128)>,
        read: u64,
    }

    impl Slack {
        /// Runs the slack pass over `problem` with row `sides`, column `boxes`, and column `pins`.
        pub fn new(
            problem: &problem::MipProblem,
            sides: &[(Option<i128>, Option<i128>)],
            boxes: Vec<(i128, i128)>,
            pins: &[Pin],
        ) -> Slack {
            match Slack::pass(problem, sides, boxes, pins, &mut job::Pace::idle()) {
                Ok(slack) => slack,
                Err((read, boxes)) => Slack::whole(problem, sides, boxes, read),
            }
        }

        /// Runs the slack pass paced through `pace`, returning `Err(entries_read)` if `pace` stops
        /// early.
        pub fn stepped(
            problem: &problem::MipProblem,
            sides: &[(Option<i128>, Option<i128>)],
            boxes: Vec<(i128, i128)>,
            pins: &[Pin],
            pace: &mut job::Pace,
        ) -> Result<Slack, u64> {
            Slack::pass(problem, sides, boxes, pins, pace).map_err(|(read, _)| read)
        }

        /// Returns the post-pass [`Force`] status of problem row `row`.
        pub fn force(&self, row: row::Id) -> Force {
            self.forces.get(row.slot()).copied().unwrap_or(Force::Open)
        }

        /// Returns the sequence of released columns in elimination order.
        pub fn releases(&self) -> &[Release] {
            &self.releases
        }

        /// Returns the narrowed column `(lower, upper)` boxes after fixing released columns.
        pub fn boxes(&self) -> &[(i128, i128)] {
            &self.boxes
        }

        /// Returns total matrix entries scanned by the pass.
        pub fn read(&self) -> u64 {
            self.read
        }

        /// Completes a partial assignment `values` by filling released columns in reverse elimination
        /// order so every released row is satisfied.
        ///
        /// Returns `None` if arithmetic overflows or a released row cannot be satisfied within box
        /// bounds.
        pub fn fill(&self, problem: &problem::MipProblem, values: &[i128]) -> Option<Vec<i128>> {
            let mut values = values.to_vec();
            for release in self.releases.iter().rev() {
                let (col, value) = match release {
                    Release::Bound { column, value } => (*column, *value),
                    Release::Row {
                        column,
                        row,
                        coefficient,
                    } => {
                        let listed = problem.rows().get(*row)?;
                        let rest = listed
                            .terms()
                            .iter()
                            .filter(|(other, _)| other != column)
                            .try_fold(0_i128, |sum, (other, a)| {
                                sum.checked_add(
                                    i128::from(*a).checked_mul(*values.get(other.slot())?)?,
                                )
                            })?;
                        let (lower, upper) = self.boxes.get(column.slot()).copied()?;
                        let (low, high) = self.sides.get(row.slot()).copied()?;
                        let less = |side: Option<i128>, by: i128| match side {
                            Some(side) => side.checked_sub(by).map(Some),
                            None => Some(None),
                        };
                        let (wanted_low, wanted_high) = match coefficient {
                            1 => (less(low, rest)?, less(high, rest)?),
                            _ => {
                                let negated = rest.checked_neg()?;

                                (
                                    less(high.and_then(i128::checked_neg), negated)?,
                                    less(low.and_then(i128::checked_neg), negated)?,
                                )
                            }
                        };
                        let value = wanted_low.map_or(lower, |wanted| wanted.max(lower));
                        if value > upper || wanted_high.is_some_and(|wanted| value > wanted) {
                            return None;
                        }
                        (*column, value)
                    }
                };
                *values.get_mut(col.slot())? = value;
            }

            Some(values)
        }

        fn whole(
            problem: &problem::MipProblem,
            sides: &[(Option<i128>, Option<i128>)],
            boxes: Vec<(i128, i128)>,
            read: u64,
        ) -> Slack {
            Slack {
                forces: problem
                    .rows()
                    .iter()
                    .map(|(id, _)| match sides.get(id.slot()) {
                        Some((None, None)) | None => Force::Open,
                        Some(_) => Force::InForce,
                    })
                    .collect(),
                releases: Vec::new(),
                sides: sides.to_vec(),
                boxes,
                read,
            }
        }

        fn pass(
            problem: &problem::MipProblem,
            sides: &[(Option<i128>, Option<i128>)],
            boxes: Vec<(i128, i128)>,
            pins: &[Pin],
            pace: &mut job::Pace,
        ) -> Result<Slack, (u64, Vec<(i128, i128)>)> {
            let mut state = tally::Tally::new(problem, sides, boxes, pace)?;
            let mut releases = Vec::new();
            let mut queue: Vec<usize> = (0..problem.rows().len()).collect();
            let mut columns: Vec<usize> = (0..problem.columns().len()).rev().collect();
            let mut scratch: Vec<usize> = Vec::new();
            let mut stepped = state.read();
            loop {
                let read = state.read();
                if read > stepped {
                    let verdict = pace.step(
                        crate::control::tally::Tally::propagation(read.saturating_sub(stepped)),
                        read.saturating_sub(stepped),
                    );
                    stepped = read;
                    if verdict != job::Verdict::Go {
                        let (_, boxes, read) = state.finish();
                        return Err((read, boxes));
                    }
                }
                if let Some(slot) = queue.pop() {
                    if state.redundant(slot) {
                        state.retire(slot, Force::Redundant, &mut scratch);
                        columns.extend_from_slice(&scratch);
                    } else if state.single(slot, &mut scratch) {
                        queue.extend_from_slice(&scratch);
                        state.retire(slot, Force::Redundant, &mut scratch);
                        columns.extend_from_slice(&scratch);
                    }
                    continue;
                }
                let Some(slot) = columns.pop() else {
                    break;
                };
                if pins.get(slot) != Some(&Pin::Loose) || !state.live(slot) {
                    continue;
                }
                if let Some(value) = state.relaxing(slot) {
                    state.fix(slot, value, &mut scratch);
                    queue.extend_from_slice(&scratch);
                    releases.push(Release::Bound {
                        column: column::Id::new(u32::try_from(slot).unwrap_or(u32::MAX)),
                        value,
                    });
                } else if let Some((row_slot, coefficient)) = state.fills(slot) {
                    state.retire(row_slot, Force::Filled, &mut scratch);
                    columns.extend_from_slice(&scratch);
                    state.release(slot);
                    releases.push(Release::Row {
                        column: column::Id::new(u32::try_from(slot).unwrap_or(u32::MAX)),
                        row: row::Id::new(u32::try_from(row_slot).unwrap_or(u32::MAX)),
                        coefficient,
                    });
                }
            }
            let (forces, boxes, read) = state.finish();

            Ok(Slack {
                forces,
                releases,
                sides: sides.to_vec(),
                boxes,
                read,
            })
        }
    }

    /// Post-pass status of a problem row.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Force {
        /// Row remains active and couples its incident columns.
        InForce,
        /// Row is satisfied by every point in the narrowed boxes.
        Redundant,
        /// Row is satisfied by its assigned slack column regardless of other columns.
        Filled,
        /// Row had neither lower nor upper side in force initially.
        Open,
    }

    /// Whether the slack pass is permitted to eliminate a column.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Pin {
        /// Column is read by the active objective, tie order, or an external record and must stay.
        Pinned,
        /// Column is unconstrained by the objective and may be fixed or assigned to fill a row.
        Loose,
    }

    /// Record of a column eliminated by the slack pass for later reconstruction by [`Slack::fill`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Release {
        /// Column fixed at the box bound that relaxes every incident in-force row.
        Bound {
            /// Released column identifier.
            column: column::Id,
            /// Fixed bound value.
            value: i128,
        },
        /// Column left to satisfy its single incident in-force row with unit coefficient (`+-1`).
        Row {
            /// Released column identifier.
            column: column::Id,
            /// Row filled by this column.
            row: row::Id,
            /// Unit coefficient (`1` or `-1`) of `column` in `row`.
            coefficient: i64,
        },
    }

    /// Row sides in force under held lexicographic levels and caller upper row caps.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Sides {
        sides: Vec<(Option<i128>, Option<i128>)>,
        held: Vec<row::Id>,
    }

    impl Sides {
        /// Computes active row sides for `problem` given row upper `caps` and `held` levels.
        ///
        /// Level rows for unheld levels have `(None, None)` (out of force).
        pub fn of(
            problem: &problem::MipProblem,
            caps: &[(row::Id, i128)],
            held: &[hold::Hold],
        ) -> Sides {
            let held_rows: Vec<_> = held
                .iter()
                .filter_map(|hold| problem.objectives().level(hold.level())?.row())
                .collect();
            let open_rows: Vec<_> = problem
                .objectives()
                .levels()
                .filter_map(|(_, listed)| listed.row())
                .filter(|listed| !held_rows.contains(listed))
                .collect();
            let caps = caps
                .iter()
                .fold(BTreeMap::new(), |mut caps, (listed, cap)| {
                    caps.entry(*listed)
                        .and_modify(|held: &mut i128| *held = (*held).min(*cap))
                        .or_insert(*cap);
                    caps
                });
            let sides = problem
                .rows()
                .iter()
                .map(|(id, listed)| {
                    if open_rows.contains(&id) {
                        return (None, None);
                    }
                    let (low, high) = match listed.range() {
                        engine_row::Range::AtMost(upper) => (None, Some(i128::from(upper))),
                        engine_row::Range::AtLeast(lower) => (Some(i128::from(lower)), None),
                        engine_row::Range::Equal(value) => {
                            (Some(i128::from(value)), Some(i128::from(value)))
                        }
                        engine_row::Range::Between(between) => (
                            Some(i128::from(between.lower())),
                            Some(i128::from(between.upper())),
                        ),
                    };
                    let capped = caps.get(&id).copied();
                    let high = match (high, capped) {
                        (Some(high), Some(cap)) => Some(high.min(cap)),
                        (None, Some(cap)) => Some(cap),
                        (high, None) => high,
                    };

                    (low, high)
                })
                .collect();

            Sides {
                sides,
                held: held_rows,
            }
        }

        /// Returns `(lower, upper)` active sides per problem row slot.
        pub fn sides(&self) -> &[(Option<i128>, Option<i128>)] {
            &self.sides
        }

        /// Returns the level rows of held levels in hold order.
        pub fn held(&self) -> &[row::Id] {
            &self.held
        }

        /// Consumes this summary into its raw `(sides, held_rows)` parts.
        pub fn into_parts(self) -> (Vec<(Option<i128>, Option<i128>)>, Vec<row::Id>) {
            (self.sides, self.held)
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Adjacency {
        starts: Vec<usize>,
        entries: Vec<(usize, i64)>,
    }

    impl Adjacency {
        pub(crate) fn new(
            problem: &problem::MipProblem,
            forces: &[Force],
            plays: &[Play],
        ) -> Adjacency {
            let playing = |slot: usize| plays.get(slot) == Some(&Play::Live);
            let in_force = |slot: usize| forces.get(slot) == Some(&Force::InForce);
            let mut sizes = vec![0_usize; problem.columns().len()];
            for (_, listed) in problem.rows().iter().filter(|(id, _)| in_force(id.slot())) {
                for (col, _) in listed.terms() {
                    if playing(col.slot())
                        && let Some(size) = sizes.get_mut(col.slot())
                    {
                        *size = size.saturating_add(1);
                    }
                }
            }
            let starts: Vec<usize> = std::iter::once(0)
                .chain(sizes.iter().scan(0_usize, |at, size| {
                    *at = at.saturating_add(*size);
                    Some(*at)
                }))
                .collect();
            let mut next = starts.clone();
            let mut entries = vec![(0_usize, 0_i64); starts.last().copied().unwrap_or(0)];
            for (id, listed) in problem.rows().iter().filter(|(id, _)| in_force(id.slot())) {
                for (col, a) in listed.terms() {
                    if !playing(col.slot()) {
                        continue;
                    }
                    if let Some(at) = next.get_mut(col.slot()) {
                        if let Some(entry) = entries.get_mut(*at) {
                            *entry = (id.slot(), *a);
                        }
                        *at = at.saturating_add(1);
                    }
                }
            }

            Adjacency { starts, entries }
        }

        pub(crate) fn rows_of(&self, col: usize) -> &[(usize, i64)] {
            let (Some(from), Some(to)) = (
                self.starts.get(col).copied(),
                self.starts.get(col.saturating_add(1)).copied(),
            ) else {
                return &[];
            };

            self.entries.get(from..to).unwrap_or(&[])
        }
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub(crate) struct Count {
        pub(crate) rows: u32,
        pub(crate) up: u32,
        pub(crate) down: u32,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Step {
        Join,
        Leave,
    }

    impl Count {
        pub(crate) fn with(
            self,
            (low, high): (Option<i128>, Option<i128>),
            a: i64,
            step: Step,
        ) -> Count {
            let moved = |count: u32, applies: bool| match (applies, step) {
                (false, _) => count,
                (true, Step::Join) => count.saturating_add(1),
                (true, Step::Leave) => count.saturating_sub(1),
            };
            let rises = (high.is_some() && a > 0) || (low.is_some() && a < 0);
            let falls = (low.is_some() && a > 0) || (high.is_some() && a < 0);

            Count {
                rows: moved(self.rows, true),
                up: moved(self.up, rises),
                down: moved(self.down, falls),
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Play {
        Live,
        Out,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) struct Quotient;

    impl Quotient {
        pub(crate) fn ceil(n: i128, d: i128) -> Option<i128> {
            let (q, r) = (n.checked_div(d)?, n.checked_rem(d)?);

            match r != 0 && ((r > 0) == (d > 0)) {
                true => q.checked_add(1),
                false => Some(q),
            }
        }

        pub(crate) fn floor(n: i128, d: i128) -> Option<i128> {
            let (q, r) = (n.checked_div(d)?, n.checked_rem(d)?);

            match r != 0 && ((r > 0) != (d > 0)) {
                true => q.checked_sub(1),
                false => Some(q),
            }
        }

        pub(crate) fn term(a: i64, (lower, upper): (i128, i128)) -> Option<(i128, i128)> {
            let (low, high) = (
                i128::from(a).checked_mul(lower)?,
                i128::from(a).checked_mul(upper)?,
            );

            Some((low.min(high), low.max(high)))
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_simplex::{column, row};

        use crate::lp::structure::slack;
        use crate::model::column as core_column;
        use crate::model::row as core_row;
        use crate::model::{builder, level, problem};
        use crate::testing::rng;

        const SEEDS: u64 = 3000;

        // A tiny problem: a few small integer columns, rows over some of them with small coefficients,
        // a column of a row's own now and then, and random sides; with random pins.
        fn draw(seed: u64) -> (problem::MipProblem, Vec<slack::Pin>) {
            let mut rng = rng::Rng::new(seed, 0x51AC);
            let width = rng.range(2, 5) as usize;
            let mut built = builder::Builder::new();
            for _ in 0..width {
                let lower = rng.range(0, 2) as i64 - 1;
                let upper = lower + rng.range(0, 3) as i64;
                built
                    .column(
                        column::Bounds::new(lower, upper).unwrap(),
                        core_column::Integrality::Integer,
                    )
                    .unwrap();
            }
            for slot in 0..rng.range(1, 4) {
                let mut terms: Vec<(core_column::Id, i64)> = Vec::new();
                for column in 0..width {
                    if rng.range(0, 2) == 0 {
                        continue;
                    }
                    let a = match rng.range(0, 3) {
                        0 => 1,
                        1 => -1,
                        _ => rng.range(0, 4) as i64 - 2,
                    };
                    if a != 0 {
                        terms.push((core_column::Id::new(column as u32), a));
                    }
                }
                terms.sort();
                if terms.is_empty() {
                    continue;
                }
                let side = rng.range(0, 6) as i64 - 3;
                let range = match rng.range(0, 3) {
                    0 => row::Range::AtMost(side),
                    1 => row::Range::AtLeast(side),
                    2 => row::Range::Equal(side),
                    _ => row::Range::Between(
                        milp_simplex::row::Between::new(side, side + 2).unwrap(),
                    ),
                };
                // A row no point of the boxes meets is refused, and the draw goes on without it.
                let _ = built.row(
                    terms,
                    range,
                    core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                );
            }
            let pins = (0..width)
                .map(|_| match rng.range(0, 3) {
                    0 => slack::Pin::Pinned,
                    _ => slack::Pin::Loose,
                })
                .collect();

            (built.build(), pins)
        }

        fn sides(problem: &problem::MipProblem) -> Vec<(Option<i128>, Option<i128>)> {
            problem
                .rows()
                .iter()
                .map(|(_, row)| match row.range() {
                    row::Range::AtMost(upper) => (None, Some(i128::from(upper))),
                    row::Range::AtLeast(lower) => (Some(i128::from(lower)), None),
                    row::Range::Equal(value) => (Some(i128::from(value)), Some(i128::from(value))),
                    row::Range::Between(between) => (
                        Some(i128::from(between.lower())),
                        Some(i128::from(between.upper())),
                    ),
                })
                .collect()
        }

        fn boxes(problem: &problem::MipProblem) -> Vec<(i128, i128)> {
            problem
                .columns()
                .iter()
                .map(|(_, column)| {
                    (
                        i128::from(column.bounds().lower()),
                        i128::from(column.bounds().upper()),
                    )
                })
                .collect()
        }

        fn points(boxes: &[(i128, i128)]) -> Vec<Vec<i128>> {
            boxes
                .iter()
                .fold(vec![Vec::new()], |points, (lower, upper)| {
                    points
                        .into_iter()
                        .flat_map(|point| {
                            (*lower..=*upper).map(move |value| {
                                let mut next = point.clone();
                                next.push(value);
                                next
                            })
                        })
                        .collect()
                })
        }

        fn meets(
            problem: &problem::MipProblem,
            sides: &[(Option<i128>, Option<i128>)],
            point: &[i128],
            keep: impl Fn(usize) -> bool,
        ) -> bool {
            problem.rows().iter().all(|(id, row)| {
                if !keep(id.slot()) {
                    return true;
                }
                let activity: i128 = row
                    .terms()
                    .iter()
                    .map(|(column, a)| i128::from(*a) * point.get(column.slot()).copied().unwrap())
                    .sum();
                let (low, high) = sides.get(id.slot()).copied().unwrap();
                low.is_none_or(|low| activity >= low) && high.is_none_or(|high| activity <= high)
            })
        }

        // Every point inside the boxes the pass left that meets the rows it kept in force fills to a
        // point of every row inside the boxes it was given, and a problem with a point keeps one: what
        // it lets go never cuts a point off nor lets one through that breaks a row. A pinned column is
        // never let go.
        #[test]
        fn every_point_of_the_rows_kept_fills_to_a_point_of_every_row() {
            let mut released = 0;
            for seed in 0..SEEDS {
                let (problem, pins) = draw(seed);
                let sides = sides(&problem);
                let given = boxes(&problem);
                let slack = slack::Slack::new(&problem, &sides, given.clone(), &pins);
                for release in slack.releases() {
                    let column = match release {
                        slack::Release::Bound { column, .. }
                        | slack::Release::Row { column, .. } => *column,
                    };
                    assert_eq!(
                        pins.get(column.slot()),
                        Some(&slack::Pin::Loose),
                        "seed {seed}"
                    );
                    released += 1;
                }
                let kept = |row: usize| {
                    slack.force(crate::model::row::Id::new(row as u32)) == slack::Force::InForce
                };
                let feasible = points(&given)
                    .iter()
                    .any(|point| meets(&problem, &sides, point, |_| true));
                let mut relaxed = false;
                for point in points(slack.boxes()) {
                    if !meets(&problem, &sides, &point, kept) {
                        continue;
                    }
                    relaxed = true;
                    let filled = slack
                        .fill(&problem, &point)
                        .unwrap_or_else(|| panic!("seed {seed}: {point:?} did not fill"));
                    assert!(
                        filled
                            .iter()
                            .zip(&given)
                            .all(|(value, (lower, upper))| lower <= value && value <= upper),
                        "seed {seed}: {filled:?} leaves a box"
                    );
                    assert!(
                        meets(&problem, &sides, &filled, |_| true),
                        "seed {seed}: {point:?} filled to {filled:?}, which breaks a row"
                    );
                }
                assert_eq!(feasible, relaxed, "seed {seed}");
            }

            assert!(released > SEEDS / 4, "{released}");
        }

        // A row met at every point of the boxes is out of force, and nothing is let go from a row with no
        // side.
        #[test]
        fn a_row_met_everywhere_is_redundant_and_one_with_no_side_open() {
            let mut built = builder::Builder::new();
            for _ in 0..2 {
                built
                    .column(
                        column::Bounds::new(0, 1).unwrap(),
                        core_column::Integrality::Integer,
                    )
                    .unwrap();
            }
            let terms = vec![(core_column::Id::new(0), 1), (core_column::Id::new(1), 1)];
            for (slot, range) in [row::Range::AtMost(2), row::Range::AtMost(1)]
                .into_iter()
                .enumerate()
            {
                built
                    .row(
                        terms.clone(),
                        range,
                        core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                    )
                    .unwrap();
            }
            let problem = built.build();
            let pins = vec![slack::Pin::Pinned; 2];
            let slack = slack::Slack::new(
                &problem,
                &[(None, Some(2)), (None, None)],
                boxes(&problem),
                &pins,
            );

            assert_eq!(
                slack.force(crate::model::row::Id::new(0)),
                slack::Force::Redundant
            );
            assert_eq!(
                slack.force(crate::model::row::Id::new(1)),
                slack::Force::Open
            );
            assert!(slack.releases().is_empty());
        }

        #[test]
        fn a_held_levels_row_is_capped_and_an_open_ones_out_of_force() {
            let mut built = builder::Builder::new();
            let x = built
                .column(
                    column::Bounds::new(0, 5).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap();
            let rows: Vec<_> = (0..3)
                .map(|slot| {
                    built
                        .row(
                            vec![(x, 1)],
                            row::Range::AtMost(9),
                            core_row::Origin::Model(core_row::Tag::new(slot)),
                        )
                        .unwrap()
                })
                .collect();
            for (at, row) in rows.iter().take(2).enumerate() {
                let objective = built.objective(vec![(x, 1)]).unwrap();
                built
                    .level(level::Level::new(
                        objective,
                        0,
                        Some(1),
                        level::Rule::Exact,
                        Some(*row),
                        match at {
                            1 => level::Position::Last,
                            _ => level::Position::Earlier,
                        },
                    ))
                    .unwrap();
            }
            let problem = built.build();
            let held = [crate::space::hold::Hold::new(
                crate::model::level::Id::new(0),
                crate::model::value::Value::from(3_i128),
            )];
            let read = slack::Sides::of(
                &problem,
                &[(*rows.first().unwrap(), 4), (*rows.first().unwrap(), 3)],
                &held,
            );

            assert_eq!(
                read.sides(),
                &[(None, Some(3)), (None, None), (None, Some(9))]
            );
            assert_eq!(read.held(), &[*rows.first().unwrap()]);
        }
    }
}
pub mod slots {
    //! Container holding outputs of root structural analysis passes.

    use crate::lp::structure::{class, conflict, excess, implied_bound, vub};

    /// Outputs populated by root structural analysis passes.
    ///
    /// Each field remains `None` until its corresponding pass runs.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Slots {
        vubs: Option<vub::Vubs>,
        conflict: Option<conflict::ConflictGraph>,
        classes: Option<class::Classes>,
        forms: Option<Vec<excess::Form>>,
        implications: Option<implied_bound::ImpliedBounds>,
    }

    impl Slots {
        /// Assembles a [`Slots`] container from optional pass results.
        pub fn new(
            vubs: Option<vub::Vubs>,
            conflict: Option<conflict::ConflictGraph>,
            classes: Option<class::Classes>,
            forms: Option<Vec<excess::Form>>,
            implications: Option<implied_bound::ImpliedBounds>,
        ) -> Slots {
            Slots {
                vubs,
                conflict,
                classes,
                forms,
                implications,
            }
        }

        /// Returns the detected variable upper bounds, if populated.
        pub fn vubs(&self) -> Option<&vub::Vubs> {
            self.vubs.as_ref()
        }

        /// Returns the binary literal conflict graph, if populated.
        pub fn conflict(&self) -> Option<&conflict::ConflictGraph> {
            self.conflict.as_ref()
        }

        /// Returns the row-side classification results, if populated.
        pub fn classes(&self) -> Option<&class::Classes> {
            self.classes.as_ref()
        }

        /// Returns the equality-reduced excess forms, if populated.
        pub fn forms(&self) -> Option<&[excess::Form]> {
            self.forms.as_deref()
        }

        /// Returns the probed and row-derived implied bounds, if populated.
        pub fn implications(&self) -> Option<&implied_bound::ImpliedBounds> {
            self.implications.as_ref()
        }
    }
}
pub mod split {
    //! Connected-component problem splitting, threshold detection, owner grouping, and restriction.
    //!
    //! # References
    //!
    //! - R. E. Tarjan, J. van Leeuwen (1984). Worst-case analysis of set union algorithms. Journal of the ACM 31(2):245-281.
    //! - Jack Edmonds, D. R. Fulkerson (1970). Bottleneck extrema. Journal of Combinatorial Theory 8(3):299-306.

    pub mod restriction {
        //! Restriction of a problem onto a chosen subset of [`split::Split`] classes.

        mod family {
            //! Adapter projecting a whole-problem [`lazy::LazyFamily`] onto a restricted subproblem.

            use std::sync::Arc;

            use crate::control::work;
            use crate::model::{column, problem, row};
            use crate::space::{lazy, point};

            /// Wraps a whole-problem [`lazy::LazyFamily`] for execution over a [`super::Restriction`].
            ///
            /// Widens restricted points into whole-problem coordinates (zero-filling omitted columns that
            /// the family never reads) and projects returned lazy rows and completions back onto the
            /// restricted column numbering.
            pub(crate) struct Family {
                family: Arc<dyn lazy::LazyFamily + Send + Sync>,
                columns: Vec<Option<column::Id>>,
                whole: Vec<column::Id>,
                support: Vec<column::Id>,
                owned: Vec<column::Id>,
            }

            impl Family {
                pub(crate) fn carried(
                    whole: &problem::MipProblem,
                    restricted: problem::MipProblem,
                    columns: &[Option<column::Id>],
                ) -> Option<problem::MipProblem> {
                    if whole.families().is_empty() {
                        return Some(restricted);
                    }
                    let mut back = vec![column::Id::new(0); restricted.columns().len()];
                    for (slot, kept) in columns.iter().enumerate() {
                        if let Some(kept) = kept {
                            *back.get_mut(kept.slot())? =
                                column::Id::new(u32::try_from(slot).ok()?);
                        }
                    }
                    let carried: Vec<Arc<dyn lazy::LazyFamily + Send + Sync>> = whole
                        .families()
                        .iter()
                        .filter_map(|family| {
                            let map = |listed: &[column::Id]| -> Option<Vec<column::Id>> {
                                listed
                                    .iter()
                                    .map(|id| columns.get(id.slot()).copied().flatten())
                                    .collect()
                            };
                            let support = map(family.support())?;
                            let owned = map(family.owned())?;
                            let carried: Arc<dyn lazy::LazyFamily + Send + Sync> =
                                Arc::new(Family {
                                    family: Arc::clone(family),
                                    columns: columns.to_vec(),
                                    whole: back.clone(),
                                    support,
                                    owned,
                                });

                            Some(carried)
                        })
                        .collect();

                    restricted.with_families(lazy::Families::new(carried)).ok()
                }

                fn widened(&self, point: &point::Point) -> point::Point {
                    let mut values = vec![0; self.columns.len()];
                    for (slot, value) in point.values().iter().enumerate() {
                        if let Some(entry) = self
                            .whole
                            .get(slot)
                            .and_then(|whole| values.get_mut(whole.slot()))
                        {
                            *entry = *value;
                        }
                    }

                    point::Point::new(values)
                }

                fn row(&self, listed: &row::Row) -> Option<row::Row> {
                    let terms = listed
                        .terms()
                        .iter()
                        .map(|(id, value)| {
                            Some((self.columns.get(id.slot()).copied().flatten()?, *value))
                        })
                        .collect::<Option<Vec<_>>>()?;

                    Some(row::Row::new(terms, listed.range(), listed.origin()))
                }
            }

            impl lazy::LazyFamily for Family {
                fn id(&self) -> lazy::Id {
                    self.family.id()
                }

                fn capabilities(&self) -> lazy::Capabilities {
                    self.family.capabilities()
                }

                fn support(&self) -> &[column::Id] {
                    &self.support
                }

                fn owned(&self) -> &[column::Id] {
                    &self.owned
                }

                fn check(&self, point: &point::Point, meter: &mut work::Meter) -> lazy::Verdict {
                    match self.family.check(&self.widened(point), meter) {
                        lazy::Verdict::Holds => lazy::Verdict::Holds,
                        lazy::Verdict::Violated { rows } => lazy::Verdict::Violated {
                            rows: rows.iter().filter_map(|listed| self.row(listed)).collect(),
                        },
                    }
                }

                fn complete(
                    &self,
                    point: &point::Point,
                    meter: &mut work::Meter,
                ) -> Option<point::Point> {
                    let completed = self.family.complete(&self.widened(point), meter)?;
                    let values = self
                        .whole
                        .iter()
                        .map(|whole| completed.value(*whole))
                        .collect::<Option<Vec<i64>>>()?;

                    Some(point::Point::new(values))
                }

                fn separate(
                    &self,
                    point: &point::Relaxed,
                    out: &mut Vec<row::Row>,
                    meter: &mut work::Meter,
                ) {
                    let mut values = vec![0.0; self.columns.len()];
                    for (slot, whole) in self.whole.iter().enumerate() {
                        if let (Some(entry), Some(value)) = (
                            values.get_mut(whole.slot()),
                            point.value(column::Id::new(u32::try_from(slot).unwrap_or(u32::MAX))),
                        ) {
                            *entry = value;
                        }
                    }
                    let mut stated = Vec::new();
                    self.family
                        .separate(&point::Relaxed::new(values), &mut stated, meter);
                    out.extend(stated.iter().filter_map(|listed| self.row(listed)));
                }

                fn locks(&self, col: column::Id) -> Option<lazy::Locks> {
                    self.family.locks(*self.whole.get(col.slot())?)
                }
            }
        }
        pub(crate) mod grid {
            //! Compute each restricted level's objective grid from the cost gcd certified by the restricted rows alone, because the whole problem's grid holds only for the sum of parts and not for one restricted part.

            use crate::lp::objective;
            use crate::model::{level, problem};

            #[derive(Clone, Copy, Debug)]
            pub(crate) struct Grid<'a> {
                problem: &'a problem::MipProblem,
            }

            impl<'a> Grid<'a> {
                pub(crate) fn new(problem: &'a problem::MipProblem) -> Grid<'a> {
                    Grid { problem }
                }

                pub(crate) fn levels(&self) -> Option<Vec<level::Level>> {
                    let check = objective::Check::new(self.problem);

                    self.problem
                        .objectives()
                        .levels()
                        .map(|(_, listed)| {
                            let divisor = self
                                .problem
                                .objectives()
                                .objective(listed.objective())?
                                .terms()
                                .iter()
                                .map(|(_, cost)| i128::from(*cost).unsigned_abs())
                                .fold(0, Grid::gcd);
                            let grid = i128::try_from(divisor).ok()?.max(1);
                            let own = level::Level::new(
                                listed.objective(),
                                listed.offset(),
                                Some(grid),
                                listed.rule(),
                                listed.row(),
                                listed.position(),
                            );

                            Some(match check.certified(&own) {
                                objective::Certified::Yes => own,
                                objective::Certified::No => level::Level::new(
                                    listed.objective(),
                                    listed.offset(),
                                    listed.grid().map(|_| 1),
                                    listed.rule(),
                                    listed.row(),
                                    listed.position(),
                                ),
                            })
                        })
                        .collect()
                }

                fn gcd(left: u128, right: u128) -> u128 {
                    milp_exact::integer::gcd_u128(left, right)
                }
            }

            #[cfg(test)]
            mod tests {
                use milp_simplex::{column, row};

                use crate::lp::structure::split::restriction::grid;
                use crate::model::column as core_column;
                use crate::model::row as core_row;
                use crate::model::{builder, level, problem};

                fn priced(grid: Option<i128>) -> problem::MipProblem {
                    let mut built = builder::Builder::new();
                    built
                        .column(
                            column::Bounds::new(0, 1).unwrap(),
                            core_column::Integrality::Continuous,
                        )
                        .unwrap();
                    built
                        .row(
                            vec![(core_column::Id::new(0), 2)],
                            row::Range::AtLeast(1),
                            core_row::Origin::Model(core_row::Tag::new(0)),
                        )
                        .unwrap();
                    let objective = built.objective(vec![(core_column::Id::new(0), 1)]).unwrap();
                    built
                        .level(level::Level::new(
                            objective,
                            0,
                            grid,
                            level::Rule::Exact,
                            None,
                            level::Position::Last,
                        ))
                        .unwrap();

                    built.build()
                }

                #[test]
                fn an_uncertified_level_with_no_grid_keeps_none() {
                    let grids = |grid| {
                        grid::Grid::new(&priced(grid))
                            .levels()
                            .unwrap()
                            .iter()
                            .map(level::Level::grid)
                            .collect::<Vec<_>>()
                    };

                    assert_eq!(grids(None), vec![None]);
                    assert_eq!(grids(Some(1)), vec![Some(1)]);
                }
            }
        }

        use std::collections::{BTreeMap, BTreeSet};

        use crate::lp::structure::split;
        use crate::model::{
            annotation, column, indicator, key, labelled, level, objective, priority, problem, row,
            tie,
        };

        /// Restricted subproblem over a chosen subset of [`split::Split`] classes, with index maps back
        /// from the original problem's columns, rows, and tie coordinates.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct Restriction {
            problem: problem::MipProblem,
            columns: Vec<Option<column::Id>>,
            rows: Vec<Option<row::Id>>,
            coordinates: BTreeMap<tie::Coordinate, tie::Coordinate>,
            read: u64,
        }

        impl Restriction {
            /// Builds a restricted subproblem covering `classes` of `split`, plus thresholds and loose
            /// rows.
            ///
            /// Returns `None` if any class index is out of range, any level has a nonzero constant offset,
            /// a loosened level row is partially split, or a kept row, tie coordinate, or indicator
            /// references an excluded non-threshold column.
            pub fn new(
                problem: &problem::MipProblem,
                split: &split::Split,
                classes: &[usize],
            ) -> Option<Restriction> {
                let mut kept = vec![false; problem.columns().len()];
                let mut chosen: BTreeSet<row::Id> = split.loose().iter().copied().collect();
                for at in classes {
                    let class = split.classes().get(*at)?;
                    for listed in class.columns() {
                        *kept.get_mut(listed.slot())? = true;
                    }
                    chosen.extend(class.rows().iter().copied());
                }
                for listed in split.thresholds() {
                    *kept.get_mut(listed.slot())? = true;
                }
                let held: BTreeSet<row::Id> = problem
                    .objectives()
                    .levels()
                    .filter_map(|(_, listed)| listed.row())
                    .collect();
                let loosened: BTreeSet<row::Id> = problem
                    .objectives()
                    .levels()
                    .filter(|(_, listed)| listed.rule() != level::Rule::Exact)
                    .filter_map(|(_, listed)| listed.row())
                    .collect();
                if problem
                    .objectives()
                    .levels()
                    .any(|(_, listed)| listed.offset() != 0)
                {
                    return None;
                }

                let columns = Slots::new(&kept).numbered(column::Id::new);
                let map_col = |old: column::Id| columns.get(old.slot()).copied().flatten();
                let mut read: u64 = 0;
                let mut count = |terms: usize| {
                    read = read.saturating_add(u64::try_from(terms).unwrap_or(u64::MAX));
                };
                let mut listed: Vec<row::Row> = Vec::new();
                let mut placed = vec![false; problem.rows().len()];
                for (id, old) in problem.rows().iter() {
                    let is_level = held.contains(&id);
                    if !is_level && !chosen.contains(&id) {
                        continue;
                    }
                    let terms = old
                        .terms()
                        .iter()
                        .filter_map(|(at, value)| match map_col(*at) {
                            Some(new) => Some(Some((new, *value))),
                            None if is_level => None,
                            None => Some(None),
                        })
                        .collect::<Option<Vec<_>>>()?;
                    if loosened.contains(&id)
                        && !terms.is_empty()
                        && terms.len() < old.terms().len()
                    {
                        return None;
                    }
                    count(terms.len());
                    listed.push(row::Row::new(terms, old.range(), old.origin()));
                    *placed.get_mut(id.slot())? = true;
                }
                let rows = Slots::new(&placed).numbered(row::Id::new);
                let map_row = |old: row::Id| rows.get(old.slot()).copied().flatten();

                let costs = problem
                    .objectives()
                    .objectives()
                    .iter()
                    .map(|old| {
                        let terms: Vec<(column::Id, i64)> = old
                            .terms()
                            .iter()
                            .filter_map(|(at, value)| Some((map_col(*at)?, *value)))
                            .collect();
                        count(terms.len());

                        objective::Objective::new(terms)
                    })
                    .collect();
                let levels = problem
                    .objectives()
                    .levels()
                    .map(|(_, old)| {
                        let held_row = match old.row() {
                            Some(at) => Some(map_row(at)?),
                            None => None,
                        };

                        Some(level::Level::new(
                            old.objective(),
                            old.offset(),
                            old.grid(),
                            old.rule(),
                            held_row,
                            old.position(),
                        ))
                    })
                    .collect::<Option<Vec<_>>>()?;
                let records = problem
                    .indicators()
                    .records()
                    .iter()
                    .filter_map(
                        |old| match (map_col(old.literal()), map_col(old.forced())) {
                            (None, None) => None,
                            (Some(literal), Some(forced)) => Some(
                                map_row(old.row())
                                    .map(|at| indicator::Indicator::new(literal, forced, at)),
                            ),
                            (Some(_), None) | (None, Some(_)) => Some(None),
                        },
                    )
                    .collect::<Option<Vec<_>>>()?;
                count(records.len().saturating_mul(2));
                let (entries, coordinates) = Coordinates::new(problem).kept(&map_col)?;
                count(entries.len());
                count(columns.iter().flatten().count());

                let classes = Slots::new(&kept).kept(problem.priorities().classes());
                let end = classes
                    .iter()
                    .rposition(Option::is_some)
                    .map_or(0, |last| last.saturating_add(1));
                let priorities = priority::Order::new(
                    classes.into_iter().take(end).collect(),
                    problem.priorities().indicators(),
                );
                let annotations = annotation::Annotations::new(
                    problem
                        .annotations()
                        .entries()
                        .iter()
                        .map(|entry| {
                            let mask: &[bool] = match entry.target() {
                                annotation::Target::Columns => &kept,
                                annotation::Target::Rows => &placed,
                            };

                            annotation::Entry::new(
                                entry.key(),
                                entry.target(),
                                Slots::dense(&Slots::new(mask).kept(entry.values())),
                            )
                        })
                        .collect(),
                );
                let given = problem.keys();
                let keys = match given.is_empty() {
                    true => key::Keys::default(),
                    false => key::Keys::new(
                        Slots::new(&kept).kept(given.columns()),
                        Slots::new(&placed).kept(given.rows()),
                    ),
                };
                let restricted = problem::MipProblem::new(
                    column::Columns::new(
                        problem
                            .columns()
                            .iter()
                            .filter(|(id, _)| map_col(*id).is_some())
                            .map(|(_, listed)| *listed)
                            .collect(),
                    ),
                    row::Rows::new(listed),
                    indicator::Indicators::new(records),
                    objective::Objectives::new(costs, levels),
                    tie::Order::new(entries),
                    priorities,
                    annotations,
                )
                .keyed(keys)
                .ok()?;
                let levels = grid::Grid::new(&restricted).levels()?;
                let restricted = problem::MipProblem::new(
                    restricted.columns().clone(),
                    restricted.rows().clone(),
                    restricted.indicators().clone(),
                    objective::Objectives::new(
                        restricted.objectives().objectives().to_vec(),
                        levels,
                    ),
                    restricted.tie().clone(),
                    restricted.priorities().clone(),
                    restricted.annotations().clone(),
                )
                .keyed(restricted.keys().clone())
                .ok()?;
                let restricted = family::Family::carried(problem, restricted, &columns)?;

                Some(Restriction {
                    problem: restricted,
                    columns,
                    rows,
                    coordinates,
                    read,
                })
            }

            /// Returns the restricted subproblem.
            pub fn problem(&self) -> &problem::MipProblem {
                &self.problem
            }

            /// Maps a whole-problem column identifier to its restricted identifier, if kept.
            pub fn column(&self, old: column::Id) -> Option<column::Id> {
                self.columns.get(old.slot()).copied().flatten()
            }

            /// Maps a whole-problem row identifier to its restricted identifier, if kept.
            pub fn row(&self, old: row::Id) -> Option<row::Id> {
                self.rows.get(old.slot()).copied().flatten()
            }

            /// Restricts a caller-labelled problem `whole` onto this restriction's kept columns and rows.
            ///
            /// Returns `None` if `whole`'s dimensions do not match the restricted problem's origin.
            pub fn labelled<C: Clone, R: Clone>(
                &self,
                whole: &labelled::Labelled<C, R>,
            ) -> Option<labelled::Labelled<C, R>> {
                if whole.problem().columns().len() != self.columns.len()
                    || whole.problem().rows().len() != self.rows.len()
                {
                    return None;
                }
                let columns = whole
                    .columns()
                    .filter(|(old, _, _)| self.column(*old).is_some())
                    .map(|(_, _, label)| label.clone())
                    .collect();
                let rows = whole
                    .rows()
                    .filter(|(old, _, _)| self.row(*old).is_some())
                    .map(|(_, _, label)| label.clone())
                    .collect();

                labelled::Labelled::new(self.problem.clone(), columns, rows).ok()
            }

            /// Maps a whole-problem tie coordinate to its renumbered restricted coordinate, if kept.
            pub fn coordinate(&self, old: tie::Coordinate) -> Option<tie::Coordinate> {
                self.coordinates.get(&old).copied()
            }

            /// Returns total entries copied during construction for deterministic work accounting.
            pub fn read(&self) -> u64 {
                self.read
            }
        }

        /// Structural equivalence test comparing two [`Restriction`] subproblems after stripping keys.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct Same {
            holds: bool,
        }

        impl Same {
            /// Compares `ours` and `theirs` modulo opaque caller keys.
            pub fn new(ours: &Restriction, theirs: &Restriction) -> Same {
                let plain =
                    |kept: &Restriction| kept.problem().clone().keyed(key::Keys::default()).ok();

                Same {
                    holds: plain(ours).is_some_and(|ours| Some(ours) == plain(theirs)),
                }
            }

            /// Returns whether the two key-stripped restricted problems are identical.
            pub fn holds(&self) -> bool {
                self.holds
            }
        }

        #[derive(Clone, Copy, Debug)]
        struct Coordinates<'a> {
            problem: &'a problem::MipProblem,
        }

        impl<'a> Coordinates<'a> {
            fn new(problem: &'a problem::MipProblem) -> Coordinates<'a> {
                Coordinates { problem }
            }

            fn kept(
                &self,
                map_col: &dyn Fn(column::Id) -> Option<column::Id>,
            ) -> Option<(Vec<tie::Entry>, BTreeMap<tie::Coordinate, tie::Coordinate>)> {
                let mut sides: BTreeMap<tie::Coordinate, (bool, bool)> = BTreeMap::new();
                for listed in self.problem.tie().entries() {
                    let side = sides.entry(listed.coordinate()).or_insert((false, false));
                    match map_col(listed.column()) {
                        Some(_) => side.0 = true,
                        None => side.1 = true,
                    }
                }
                if sides.values().any(|(kept, out)| *kept && *out) {
                    return None;
                }
                let coordinates: BTreeMap<tie::Coordinate, tie::Coordinate> = sides
                    .iter()
                    .filter(|(_, (kept, _))| *kept)
                    .zip(0_u32..)
                    .map(|((old, _), slot)| (*old, tie::Coordinate::new(slot)))
                    .collect();
                let entries = self
                    .problem
                    .tie()
                    .entries()
                    .iter()
                    .filter_map(|listed| {
                        Some(tie::Entry::new(
                            *coordinates.get(&listed.coordinate())?,
                            map_col(listed.column())?,
                            listed.scale(),
                        ))
                    })
                    .collect();

                Some((entries, coordinates))
            }
        }

        #[derive(Clone, Copy, Debug)]
        struct Slots<'a> {
            kept: &'a [bool],
        }

        impl<'a> Slots<'a> {
            fn new(kept: &'a [bool]) -> Slots<'a> {
                Slots { kept }
            }

            fn numbered<T>(&self, id: fn(u32) -> T) -> Vec<Option<T>> {
                let mut next: u32 = 0;

                self.kept
                    .iter()
                    .map(|kept| {
                        kept.then(|| {
                            let new = id(next);
                            next = next.saturating_add(1);
                            new
                        })
                    })
                    .collect()
            }

            fn kept<T: Copy>(&self, values: &[Option<T>]) -> Vec<Option<T>> {
                self.kept
                    .iter()
                    .enumerate()
                    .filter(|(_, kept)| **kept)
                    .map(|(slot, _)| values.get(slot).copied().flatten())
                    .collect()
            }

            fn dense(values: &[Option<u32>]) -> Vec<Option<u32>> {
                let held: BTreeSet<u32> = values.iter().flatten().copied().collect();
                let places: BTreeMap<u32, u32> = held.into_iter().zip(0_u32..).collect();

                values
                    .iter()
                    .map(|value| value.and_then(|value| places.get(&value).copied()))
                    .collect()
            }
        }
    }

    use milp_simplex::row as engine_row;

    use crate::lp::structure::union;
    use crate::model::{column, level, problem, row};

    /// Connected-component decomposition of a [`problem::MipProblem`] into independent [`Class`]es.
    ///
    /// Columns coupled by rows, tie coordinates, indicator constraints, or lazy families belong to
    /// one class; threshold bottleneck columns are factored out so their level values combine via
    /// [`Combination::Max`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Split {
        classes: Vec<Class>,
        homes: Vec<Option<usize>>,
        thresholds: Vec<column::Id>,
        levels: Vec<Combination>,
        loose: Vec<row::Id>,
        joined: bool,
        read: u64,
    }

    impl Split {
        /// Computes the connected-component split of `problem` under level-row policy `leave`.
        pub fn new(problem: &problem::MipProblem, leave: Leave) -> Split {
            let width = problem.columns().len();
            let whole = leave == Leave::Exact
                && problem.objectives().levels().any(|(_, listed)| {
                    listed.position() == level::Position::Earlier
                        && listed.rule() != level::Rule::Exact
                });
            // A lazy family's columns join as one class, which a threshold column could not.
            let thresholds = match whole || !problem.families().is_empty() {
                true => Thresholds::none(problem),
                false => Thresholds::new(problem),
            };
            let out = Split::out(problem, leave);
            let left = |id: row::Id| out.get(id.slot()).copied().unwrap_or(false);
            let mut disjoint = union::Union::new(width);
            let mut read: u64 = problem
                .objectives()
                .objectives()
                .iter()
                .map(|objective| u64::try_from(objective.terms().len()).unwrap_or(u64::MAX))
                .fold(0, u64::saturating_add);
            let mut join = |columns: &mut dyn Iterator<Item = column::Id>| {
                let mut joined = columns.filter(|col| !thresholds.holds(*col));
                if let Some(first) = joined.next() {
                    for col in joined {
                        disjoint.join(first.slot(), col.slot());
                    }
                }
            };
            for (id, listed) in problem.rows().iter() {
                read = read.saturating_add(u64::try_from(listed.terms().len()).unwrap_or(u64::MAX));
                if !left(id) {
                    join(&mut listed.terms().iter().map(|(col, _)| *col));
                }
            }
            let mut entries: Vec<(u32, column::Id)> = problem
                .tie()
                .entries()
                .iter()
                .map(|entry| (entry.coordinate().get(), entry.column()))
                .collect();
            entries.sort_unstable();
            read = read.saturating_add(u64::try_from(entries.len()).unwrap_or(u64::MAX));
            for coordinate in entries.chunk_by(|one, other| one.0 == other.0) {
                join(&mut coordinate.iter().map(|(_, col)| *col));
            }
            for record in problem.indicators().records() {
                read = read.saturating_add(2);
                join(&mut [record.literal(), record.forced()].into_iter());
            }
            // A lazy family's rows are not among the problem's, so its columns are tied as one.
            for family in problem.families().iter() {
                let named = family.support().len().saturating_add(family.owned().len());
                read = read.saturating_add(u64::try_from(named).unwrap_or(u64::MAX));
                join(&mut family.support().iter().chain(family.owned()).copied());
            }
            if whole {
                join(&mut problem.columns().iter().map(|(id, _)| id));
            }

            let mut members: Vec<(usize, column::Id)> = problem
                .columns()
                .iter()
                .filter(|(id, _)| !thresholds.holds(*id))
                .map(|(id, _)| (disjoint.root(id.slot()), id))
                .collect();
            members.sort_unstable();
            let mut homes: Vec<Option<usize>> = vec![None; width];
            let mut columns: Vec<Vec<column::Id>> = Vec::new();
            for group in members.chunk_by(|one, other| one.0 == other.0) {
                for (_, col) in group {
                    if let Some(entry) = homes.get_mut(col.slot()) {
                        *entry = Some(columns.len());
                    }
                }
                columns.push(group.iter().map(|(_, col)| *col).collect());
            }
            let mut rows: Vec<Vec<row::Id>> = vec![Vec::new(); columns.len()];
            let mut loose: Vec<row::Id> = Vec::new();
            for (id, listed) in problem.rows().iter() {
                if left(id) {
                    continue;
                }
                let home = listed
                    .terms()
                    .iter()
                    .find_map(|(col, _)| homes.get(col.slot()).copied().flatten());
                match home.and_then(|at| rows.get_mut(at)) {
                    Some(list) => list.push(id),
                    None => loose.push(id),
                }
            }

            Split {
                classes: columns
                    .into_iter()
                    .zip(rows)
                    .map(|(columns, rows)| Class::new(columns, rows))
                    .collect(),
                homes,
                levels: problem
                    .objectives()
                    .levels()
                    .map(|(id, _)| match thresholds.level(id) {
                        Some(_) => Combination::Max,
                        None => Combination::Sum,
                    })
                    .collect(),
                thresholds: thresholds.columns().collect(),
                loose,
                joined: whole,
                read,
            }
        }

        /// Returns all split classes ordered by each class's minimum column identifier.
        pub fn classes(&self) -> &[Class] {
            &self.classes
        }

        /// Returns the class index containing `col`, or `None` for a threshold column.
        pub fn home(&self, col: column::Id) -> Option<usize> {
            self.homes.get(col.slot()).copied().flatten()
        }

        /// Returns threshold columns factored out of all classes, in canonical column order.
        pub fn thresholds(&self) -> &[column::Id] {
            &self.thresholds
        }

        /// Returns active rows containing only threshold columns (or no columns), in canonical row
        /// order.
        pub fn loose(&self) -> &[row::Id] {
            &self.loose
        }

        /// Returns how `level`'s objective combines across classes ([`Combination::Sum`] or
        /// [`Combination::Max`]).
        pub fn combination(&self, level: level::Id) -> Combination {
            self.levels
                .get(level.slot())
                .copied()
                .unwrap_or(Combination::Sum)
        }

        /// Returns whether a loosened earlier level forced all columns into a single class.
        pub fn joined(&self) -> bool {
            self.joined
        }

        /// Returns total matrix, objective, tie, indicator, and lazy-family entries scanned.
        pub fn read(&self) -> u64 {
            self.read
        }

        fn out(problem: &problem::MipProblem, leave: Leave) -> Vec<bool> {
            let mut named = vec![false; problem.rows().len()];
            let mut loose = vec![false; problem.rows().len()];
            for (_, listed) in problem.objectives().levels() {
                let Some(row_id) = listed.row() else {
                    continue;
                };
                if let Some(entry) = named.get_mut(row_id.slot()) {
                    *entry = true;
                }
                if listed.rule() != level::Rule::Exact
                    && let Some(entry) = loose.get_mut(row_id.slot())
                {
                    *entry = true;
                }
            }

            named
                .iter()
                .zip(&loose)
                .map(|(named, loose)| match leave {
                    Leave::Every => *named,
                    Leave::Exact => *named && !*loose,
                })
                .collect()
        }
    }

    /// One connected component of a [`Split`]: its non-threshold columns and incident rows.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Class {
        columns: Vec<column::Id>,
        rows: Vec<row::Id>,
    }

    impl Class {
        /// Creates a split class from sorted `columns` and `rows`.
        pub fn new(columns: Vec<column::Id>, rows: Vec<row::Id>) -> Class {
            Class { columns, rows }
        }

        /// Returns the columns belonging to this class in canonical id order.
        pub fn columns(&self) -> &[column::Id] {
            &self.columns
        }

        /// Returns the rows belonging to this class in canonical id order.
        pub fn rows(&self) -> &[row::Id] {
            &self.rows
        }

        /// Returns the budget weight of this class (its column count, at least `1`).
        pub fn weight(&self) -> u64 {
            u64::try_from(self.columns.len()).unwrap_or(u64::MAX).max(1)
        }
    }

    /// How a lexicographic level's value combines across independent [`Split`] classes.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Combination {
        /// Objective value is the sum of the classes' values.
        Sum,
        /// Bottleneck threshold objective: value is the maximum required across classes and loose rows.
        Max,
    }

    /// Policy controlling which level-holding rows are omitted when computing a [`Split`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Leave {
        /// Omit only exact-rule level rows; loosened earlier levels merge all columns into one class.
        Exact,
        /// Omit all level rows, inspecting pure problem constraint connectivity.
        Every,
    }

    /// Groups [`Split`] classes into caller-owned components via shared opaque owner labels.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Owners {
        roots: Vec<usize>,
        homes: Vec<Option<usize>>,
        listed: Vec<bool>,
    }

    impl Owners {
        /// Unions owner labels below `width` shared by any class in `classes`, naming each component
        /// by its smallest label.
        pub fn new(width: usize, classes: &[Vec<usize>]) -> Owners {
            let mut disjoint = union::Union::new(width);
            let mut listed = vec![false; width];
            for labels in classes {
                let mut inside = labels.iter().copied().filter(|label| *label < width);
                let first = inside.next();
                for label in first.into_iter().chain(inside) {
                    if let Some(entry) = listed.get_mut(label) {
                        *entry = true;
                    }
                    if let Some(first) = first {
                        disjoint.join(first, label);
                    }
                }
            }
            let roots: Vec<usize> = (0..width).map(|label| disjoint.root(label)).collect();

            Owners {
                homes: classes
                    .iter()
                    .map(|labels| labels.iter().find_map(|label| roots.get(*label).copied()))
                    .collect(),
                roots,
                listed,
            }
        }

        /// Returns the canonical component root for owner `label`, or `None` if `label >= width`.
        pub fn root(&self, label: usize) -> Option<usize> {
            self.roots.get(label).copied()
        }

        /// Returns the canonical component root for `class`, or `None` if it had no in-range label.
        pub fn home(&self, class: usize) -> Option<usize> {
            self.homes.get(class).copied().flatten()
        }

        /// Returns whether at least one class listed `label`.
        pub fn listed(&self, label: usize) -> bool {
            self.listed.get(label).copied().unwrap_or(false)
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Thresholds {
        columns: Vec<bool>,
        levels: Vec<Option<column::Id>>,
    }

    impl Thresholds {
        fn none(problem: &problem::MipProblem) -> Thresholds {
            Thresholds {
                columns: vec![false; problem.columns().len()],
                levels: problem.objectives().levels().map(|_| None).collect(),
            }
        }

        fn new(problem: &problem::MipProblem) -> Thresholds {
            let width = problem.columns().len();
            let sole = |listed: &level::Level| -> Option<column::Id> {
                let costs = problem.objectives().objective(listed.objective())?.terms();

                match costs {
                    [(col, weight)]
                        if *weight > 0 && listed.position() == level::Position::Earlier =>
                    {
                        Some(*col)
                    }
                    _ => None,
                }
            };
            let mut costed = vec![false; width];
            let mut refused = vec![false; width];
            for (_, listed) in problem.objectives().levels() {
                let own = sole(listed);
                let costs = problem
                    .objectives()
                    .objective(listed.objective())
                    .map_or(&[][..], |objective| objective.terms());
                for (col, _) in costs {
                    let list = match own == Some(*col) {
                        true => &mut costed,
                        false => &mut refused,
                    };
                    if let Some(entry) = list.get_mut(col.slot()) {
                        *entry = true;
                    }
                }
            }
            for entry in problem.tie().entries() {
                if let Some(slot) = refused.get_mut(entry.column().slot()) {
                    *slot = true;
                }
            }
            for record in problem.indicators().records() {
                for col in [record.literal(), record.forced()] {
                    if let Some(slot) = refused.get_mut(col.slot()) {
                        *slot = true;
                    }
                }
            }
            let candidate: Vec<bool> = costed
                .iter()
                .zip(&refused)
                .map(|(costed, refused)| *costed && !*refused)
                .collect();
            let is = |col: &column::Id| candidate.get(col.slot()).copied().unwrap_or(false);
            let mut broken = vec![false; width];
            for (_, listed) in problem.rows().iter() {
                let held: Vec<(column::Id, i64)> = listed
                    .terms()
                    .iter()
                    .copied()
                    .filter(|(col, _)| is(col))
                    .collect();
                let fits = match held.as_slice() {
                    [] => continue,
                    [(_, entry)] => matches!(
                        (*entry, listed.range()),
                        (1, engine_row::Range::AtLeast(_)) | (-1, engine_row::Range::AtMost(_))
                    ),
                    _ => false,
                };
                if !fits {
                    for (col, _) in held {
                        if let Some(slot) = broken.get_mut(col.slot()) {
                            *slot = true;
                        }
                    }
                }
            }
            let columns: Vec<bool> = candidate
                .iter()
                .zip(&broken)
                .map(|(candidate, broken)| *candidate && !*broken)
                .collect();
            let levels = problem
                .objectives()
                .levels()
                .map(|(_, listed)| {
                    sole(listed).filter(|col| columns.get(col.slot()).copied().unwrap_or(false))
                })
                .collect();

            Thresholds { columns, levels }
        }

        fn holds(&self, col: column::Id) -> bool {
            self.columns.get(col.slot()).copied().unwrap_or(false)
        }

        fn level(&self, level: level::Id) -> Option<column::Id> {
            self.levels.get(level.slot()).copied().flatten()
        }

        fn columns(&self) -> impl Iterator<Item = column::Id> + '_ {
            (0_u32..)
                .zip(&self.columns)
                .filter(|(_, held)| **held)
                .map(|(slot, _)| column::Id::new(slot))
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_simplex::row;

        use crate::lp::structure::split;
        use crate::model::{column, level, problem};

        // A problem's lexicographic best, by enumeration: each level's least value in order, each held
        // for the levels after it by its rule, and the least tie amounts in coordinate order.
        type Best = Option<(Vec<i128>, Vec<i128>)>;

        // Every point of the columns given, the others at zero.
        fn points(problem: &problem::MipProblem, columns: &[column::Id]) -> Vec<Vec<i64>> {
            let width = problem.columns().len();

            columns
                .iter()
                .fold(vec![vec![0_i64; width]], |points, column| {
                    let bounds = problem.columns().get(*column).unwrap().bounds();
                    points
                        .iter()
                        .flat_map(|point| {
                            (bounds.lower()..=bounds.upper()).map(move |value| {
                                let mut longer = point.clone();
                                *longer.get_mut(column.slot()).unwrap() = value;
                                longer
                            })
                        })
                        .collect()
                })
        }

        fn sum(terms: &[(column::Id, i64)], point: &[i64], skip: &[column::Id]) -> i128 {
            terms
                .iter()
                .filter(|(column, _)| !skip.contains(column))
                .map(|(column, entry)| {
                    i128::from(*entry) * i128::from(*point.get(column.slot()).unwrap())
                })
                .sum()
        }

        fn within(range: row::Range, activity: i128) -> bool {
            match range {
                row::Range::Equal(side) => activity == i128::from(side),
                row::Range::AtLeast(side) => activity >= i128::from(side),
                row::Range::AtMost(side) => activity <= i128::from(side),
                row::Range::Between(between) => {
                    activity >= i128::from(between.lower())
                        && activity <= i128::from(between.upper())
                }
            }
        }

        fn limit(rule: level::Rule, value: i128) -> i128 {
            match rule {
                level::Rule::Exact => value,
                level::Rule::Absolute { amount } => value + amount,
                level::Rule::Tolerance {
                    numerator,
                    denominator,
                } => value + value.abs() * i128::from(numerator) / i128::from(denominator),
            }
        }

        // The tie coordinates in order, each with its entries.
        fn coordinates(problem: &problem::MipProblem) -> Vec<Vec<(column::Id, i64)>> {
            let mut entries: Vec<(u32, column::Id, i64)> = problem
                .tie()
                .entries()
                .iter()
                .map(|entry| (entry.coordinate().get(), entry.column(), entry.scale()))
                .collect();
            entries.sort_unstable();

            entries
                .chunk_by(|one, other| one.0 == other.0)
                .map(|chunk| {
                    chunk
                        .iter()
                        .map(|(_, column, scale)| (*column, *scale))
                        .collect()
                })
                .collect()
        }

        fn held(problem: &problem::MipProblem) -> Vec<crate::model::row::Id> {
            problem
                .objectives()
                .levels()
                .filter_map(|(_, level)| level.row())
                .collect()
        }

        fn costs(problem: &problem::MipProblem, level: &level::Level) -> Vec<(column::Id, i64)> {
            problem
                .objectives()
                .objective(level.objective())
                .unwrap()
                .terms()
                .to_vec()
        }

        // The whole problem at once, every column enumerated.
        fn whole(problem: &problem::MipProblem) -> Best {
            let every: Vec<column::Id> = problem.columns().iter().map(|(id, _)| id).collect();
            let held = held(problem);
            let mut left: Vec<Vec<i64>> = points(problem, &every)
                .into_iter()
                .filter(|point| {
                    problem
                        .rows()
                        .iter()
                        .filter(|(id, _)| !held.contains(id))
                        .all(|(_, row)| within(row.range(), sum(row.terms(), point, &[])))
                })
                .collect();
            let mut values = Vec::new();
            for (_, level) in problem.objectives().levels() {
                let costs = costs(problem, level);
                let least = left.iter().map(|point| sum(&costs, point, &[])).min()?;
                let most = match level.position() {
                    level::Position::Earlier => limit(level.rule(), least),
                    level::Position::Last => least,
                };
                left.retain(|point| sum(&costs, point, &[]) <= most);
                values.push(least);
            }
            let mut ties = Vec::new();
            for entries in coordinates(problem) {
                let least = left.iter().map(|point| sum(&entries, point, &[])).min()?;
                left.retain(|point| sum(&entries, point, &[]) == least);
                ties.push(least);
            }

            Some((values, ties))
        }

        // What a row asks of the threshold it holds at a point of its other columns.
        fn asked(row: &crate::model::row::Row, point: &[i64], threshold: column::Id) -> i128 {
            let (_, entry) = row
                .terms()
                .iter()
                .find(|(column, _)| *column == threshold)
                .unwrap();
            let rest = sum(row.terms(), point, &[threshold]);

            match (*entry, row.range()) {
                (1, row::Range::AtLeast(side)) => i128::from(side) - rest,
                (-1, row::Range::AtMost(side)) => rest - i128::from(side),
                other => panic!("a threshold in a row of another shape: {other:?}"),
            }
        }

        // The problem class by class as the split reads it: each class enumerated over its own columns
        // and rows, a summed level the sum of the classes' least values with each class held at its
        // own, a threshold level the highest any class asks of the threshold with every class held to
        // ask no more, and each tie coordinate decided in the class that holds its columns.
        fn apart(problem: &problem::MipProblem, split: &split::Split) -> Best {
            let thresholds = split.thresholds();
            let asks = |class: &split::Class, point: &[i64], threshold: column::Id| {
                class
                    .rows()
                    .iter()
                    .map(|id| problem.rows().get(*id).unwrap())
                    .filter(|row| row.terms().iter().any(|(column, _)| *column == threshold))
                    .map(|row| asked(row, point, threshold))
                    .max()
            };
            // What a threshold must be at least, whatever the classes take: its box and the rows the
            // reading lists in no class.
            let base = |threshold: column::Id| {
                let lower = i128::from(problem.columns().get(threshold).unwrap().bounds().lower());

                split
                    .loose()
                    .iter()
                    .map(|id| problem.rows().get(*id).unwrap())
                    .filter(|row| row.terms().iter().any(|(column, _)| *column == threshold))
                    .map(|row| asked(row, &[], threshold))
                    .fold(lower, i128::max)
            };
            // A row of no column is met by every point or by none.
            let empty = split
                .loose()
                .iter()
                .map(|id| problem.rows().get(*id).unwrap())
                .any(|row| row.terms().is_empty() && !within(row.range(), 0));
            if empty {
                return None;
            }
            for threshold in thresholds {
                let upper = i128::from(problem.columns().get(*threshold).unwrap().bounds().upper());
                if base(*threshold) > upper {
                    return None;
                }
            }
            let mut left: Vec<Vec<Vec<i64>>> = split
                .classes()
                .iter()
                .map(|class| {
                    points(problem, class.columns())
                        .into_iter()
                        .filter(|point| {
                            class.rows().iter().all(|id| {
                                let row = problem.rows().get(*id).unwrap();
                                let holds = row
                                    .terms()
                                    .iter()
                                    .find(|(column, _)| thresholds.contains(column));

                                match holds {
                                    None => within(row.range(), sum(row.terms(), point, &[])),
                                    Some((threshold, _)) => {
                                        let upper = problem
                                            .columns()
                                            .get(*threshold)
                                            .unwrap()
                                            .bounds()
                                            .upper();
                                        asked(row, point, *threshold) <= i128::from(upper)
                                    }
                                }
                            })
                        })
                        .collect()
                })
                .collect();
            let mut values = Vec::new();
            for (id, level) in problem.objectives().levels() {
                let costs = costs(problem, level);
                match split.combination(id) {
                    split::Combination::Sum => {
                        assert!(
                            level.rule() == level::Rule::Exact
                                || level.position() == level::Position::Last
                                || split.classes().len() <= 1,
                            "a loosened level over several classes"
                        );
                        let mut total = 0;
                        for points in &mut left {
                            let least = points.iter().map(|point| sum(&costs, point, &[])).min()?;
                            let most = match level.position() {
                                level::Position::Earlier => limit(level.rule(), least),
                                level::Position::Last => least,
                            };
                            points.retain(|point| sum(&costs, point, &[]) <= most);
                            total += least;
                        }
                        values.push(total);
                    }
                    split::Combination::Max => {
                        let [(threshold, weight)] = costs.as_slice() else {
                            panic!("a threshold level of several costs");
                        };
                        assert_eq!(level.rule(), level::Rule::Exact);
                        let floor = base(*threshold);
                        let leasts = split
                            .classes()
                            .iter()
                            .zip(&left)
                            .map(|(class, points)| {
                                points
                                    .iter()
                                    .map(|point| asks(class, point, *threshold).unwrap_or(floor))
                                    .min()
                            })
                            .collect::<Option<Vec<i128>>>()?;
                        let highest = leasts.iter().copied().fold(floor, i128::max);
                        // A level a later one follows holds every class at the highest value; the last
                        // decides its ties where each class's own run ends, at its own least.
                        for ((class, points), least) in
                            split.classes().iter().zip(&mut left).zip(leasts)
                        {
                            let most = match level.position() {
                                level::Position::Earlier => highest,
                                level::Position::Last => least,
                            };
                            points.retain(|point| {
                                asks(class, point, *threshold).is_none_or(|asked| asked <= most)
                            });
                        }
                        values.push(i128::from(*weight) * highest);
                    }
                }
            }
            let mut ties = Vec::new();
            for entries in coordinates(problem) {
                let homes: Vec<usize> = entries
                    .iter()
                    .map(|(column, _)| split.home(*column).expect("a tie entry on a threshold"))
                    .collect();
                let home = *homes.first().unwrap();
                assert!(
                    homes.iter().all(|other| *other == home),
                    "a coordinate over two classes"
                );
                let points = left.get_mut(home).unwrap();
                let least = points.iter().map(|point| sum(&entries, point, &[])).min()?;
                points.retain(|point| sum(&entries, point, &[]) == least);
                ties.push(least);
            }

            Some((values, ties))
        }

        mod cases {
            mod named {
                use milp_simplex::{column, row};

                use crate::lp::structure::split;
                use crate::model::column as core_column;
                use crate::model::row as core_row;
                use crate::model::{builder, level, problem};

                // Columns 0 and 1 in one row, 2 and 3 in another, a floor column 4 over both pairs; the levels
                // given as (costs, rule, whether a row holds it), the last one last.
                pub(super) fn pairs(
                    extra: &[(Vec<(u32, i64)>, row::Range)],
                    levels: &[(Vec<(u32, i64)>, level::Rule, bool)],
                ) -> problem::MipProblem {
                    let mut built = builder::Builder::new();
                    for upper in [1, 1, 1, 1, 5] {
                        built
                            .column(
                                column::Bounds::new(0, upper).unwrap(),
                                core_column::Integrality::Integer,
                            )
                            .unwrap();
                    }
                    let terms = |listed: &[(u32, i64)]| -> Vec<(core_column::Id, i64)> {
                        listed
                            .iter()
                            .map(|(slot, entry)| (core_column::Id::new(*slot), *entry))
                            .collect()
                    };
                    let rows = [
                        (vec![(0, 1), (1, 1)], row::Range::AtLeast(1)),
                        (vec![(2, 1), (3, 1)], row::Range::AtLeast(1)),
                        (vec![(0, -2), (4, 1)], row::Range::AtLeast(0)),
                        (vec![(2, 3), (4, -1)], row::Range::AtMost(0)),
                    ];
                    for (slot, (listed, range)) in rows.iter().chain(extra).enumerate() {
                        built
                            .row(
                                terms(listed),
                                *range,
                                core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                            )
                            .unwrap();
                    }
                    let last = levels.len() - 1;
                    for (place, (costs, rule, rowed)) in levels.iter().enumerate() {
                        let objective = built.objective(terms(costs)).unwrap();
                        let id = level::Id::new(place as u32);
                        let row = rowed.then(|| {
                            built
                                .row(
                                    terms(costs),
                                    row::Range::AtMost(column::Bounds::LIMIT),
                                    core_row::Origin::Level(id),
                                )
                                .unwrap()
                        });
                        let position = match place == last {
                            true => level::Position::Last,
                            false => level::Position::Earlier,
                        };
                        built
                            .level(level::Level::new(
                                objective,
                                0,
                                Some(1),
                                *rule,
                                row,
                                position,
                            ))
                            .unwrap();
                    }

                    built.build()
                }

                fn sizes(split: &split::Split) -> Vec<usize> {
                    split
                        .classes()
                        .iter()
                        .map(|class| class.columns().len())
                        .collect()
                }

                pub(super) fn price() -> Vec<(u32, i64)> {
                    vec![(0, 3), (1, 2), (2, 1), (3, 4)]
                }

                // The row that holds a summed level at its least ties nothing; held loosened, its one limit is
                // over every column, and with every level row left out the rows alone are read.
                #[test]
                fn an_exact_level_row_is_left_out_and_a_loosened_level_keeps_one_class() {
                    let floor = vec![(4, 1)];
                    let exact = pairs(
                        &[],
                        &[
                            (price(), level::Rule::Exact, true),
                            (floor.clone(), level::Rule::Exact, false),
                            (price(), level::Rule::Exact, false),
                        ],
                    );
                    let split = split::Split::new(&exact, split::Leave::Exact);
                    assert_eq!(sizes(&split), vec![2, 2]);
                    assert_eq!(split.thresholds(), [core_column::Id::new(4)]);
                    assert_eq!(
                        (0..3)
                            .map(|level| split.combination(level::Id::new(level)))
                            .collect::<Vec<_>>(),
                        vec![
                            split::Combination::Sum,
                            split::Combination::Max,
                            split::Combination::Sum
                        ]
                    );
                    // Each class holds its own row and the row that lifts the floor over it.
                    assert_eq!(
                        split
                            .classes()
                            .iter()
                            .map(|class| class.rows().len())
                            .collect::<Vec<_>>(),
                        vec![2, 2]
                    );
                    assert!(split.read() > 0);

                    let loose = pairs(
                        &[],
                        &[
                            (price(), level::Rule::Absolute { amount: 1 }, true),
                            (floor, level::Rule::Exact, false),
                            (price(), level::Rule::Exact, false),
                        ],
                    );
                    let joined = split::Split::new(&loose, split::Leave::Exact);
                    assert_eq!(sizes(&joined), vec![5]);
                    assert!(joined.thresholds().is_empty());
                    assert!(joined.joined() && !split.joined());
                    let rows = split::Split::new(&loose, split::Leave::Every);
                    assert_eq!(sizes(&rows), vec![2, 2]);
                    assert!(!rows.joined());
                }

                // A column is a threshold only as the sole positive cost of levels a later one follows, held by
                // every row as a least value; otherwise it is a column like any other and its rows tie what
                // they hold.
                #[test]
                fn a_floor_is_a_threshold_only_in_the_shape_that_makes_its_least_the_highest_asked()
                {
                    let floor = |weight: i64| vec![(4, weight)];
                    let whole = |split: &split::Split| {
                        assert_eq!(sizes(split), vec![5]);
                        assert!(split.thresholds().is_empty());
                    };
                    // At the last level the tie order chooses among the points below the highest value.
                    let last = pairs(
                        &[],
                        &[
                            (price(), level::Rule::Exact, true),
                            (floor(1), level::Rule::Exact, false),
                        ],
                    );
                    whole(&split::Split::new(&last, split::Leave::Exact));
                    // Costed beside other columns.
                    let mixed = pairs(
                        &[],
                        &[
                            (vec![(0, 1), (4, 1)], level::Rule::Exact, true),
                            (price(), level::Rule::Exact, false),
                        ],
                    );
                    whole(&split::Split::new(&mixed, split::Leave::Exact));
                    // Pushed up.
                    let raised = pairs(
                        &[],
                        &[
                            (floor(-1), level::Rule::Exact, false),
                            (price(), level::Rule::Exact, false),
                        ],
                    );
                    whole(&split::Split::new(&raised, split::Leave::Exact));
                    // Costed alone at one level and beside others at another.
                    let twice = pairs(
                        &[],
                        &[
                            (floor(1), level::Rule::Exact, false),
                            (vec![(1, 1), (4, 2)], level::Rule::Exact, true),
                            (price(), level::Rule::Exact, false),
                        ],
                    );
                    whole(&split::Split::new(&twice, split::Leave::Exact));
                    // A row that caps it, and one that holds it at another scale.
                    for broken in [
                        (vec![(1, 1), (4, 1)], row::Range::AtMost(5)),
                        (vec![(1, -1), (4, 2)], row::Range::AtLeast(0)),
                        (vec![(1, 1), (4, -1)], row::Range::Equal(0)),
                    ] {
                        let capped = pairs(
                            &[broken],
                            &[
                                (floor(1), level::Rule::Exact, false),
                                (price(), level::Rule::Exact, false),
                            ],
                        );
                        whole(&split::Split::new(&capped, split::Leave::Exact));
                    }
                    // In the shape, at two levels: still one threshold.
                    let kept = pairs(
                        &[(vec![(4, 1)], row::Range::AtLeast(1))],
                        &[
                            (floor(1), level::Rule::Exact, false),
                            (floor(2), level::Rule::Exact, false),
                            (price(), level::Rule::Exact, false),
                        ],
                    );
                    let split = split::Split::new(&kept, split::Leave::Exact);
                    assert_eq!(sizes(&split), vec![2, 2]);
                    assert_eq!(split.home(core_column::Id::new(4)), None);
                    assert_eq!(split.home(core_column::Id::new(3)), Some(1));
                }

                // A row that holds the threshold alone is in no class, so no class's rows say what it asks: the
                // reading lists it, and the classes solved apart reach the whole's value only beside it.
                #[test]
                fn a_row_that_holds_a_threshold_alone_lies_in_no_class_and_is_listed() {
                    let levels = [
                        (vec![(4, 1)], level::Rule::Exact, false),
                        (price(), level::Rule::Exact, false),
                    ];
                    let plain = split::Split::new(&pairs(&[], &levels), split::Leave::Exact);
                    assert!(plain.loose().is_empty());

                    let asked = pairs(&[(vec![(4, 1)], row::Range::AtLeast(4))], &levels);
                    let split = split::Split::new(&asked, split::Leave::Exact);
                    assert_eq!(sizes(&split), vec![2, 2]);
                    assert_eq!(split.loose(), [crate::model::row::Id::new(4)]);
                    assert!(
                        split
                            .classes()
                            .iter()
                            .all(|class| !class.rows().contains(&crate::model::row::Id::new(4)))
                    );
                    // Each class alone asks nothing of the floor; the row asks four.
                    let best = crate::lp::structure::split::tests::whole(&asked);
                    assert_eq!(
                        best.as_ref().map(|(values, _)| values.first().copied()),
                        Some(Some(4))
                    );
                    assert_eq!(
                        crate::lp::structure::split::tests::apart(&asked, &split),
                        best
                    );
                }
            }

            mod restricted {
                use crate::lp::structure::split::{self, restriction, tests};
                use crate::model::{column, level, problem};
                use crate::testing::blocked;

                const SEEDS: u64 = 600;

                // One class realised as its restriction, enumerated over its own columns: the points that meet
                // its rows, a row that holds a threshold read for what it asks of it.
                fn feasible(
                    restricted: &problem::MipProblem,
                    thresholds: &[column::Id],
                ) -> Vec<Vec<i64>> {
                    let held = tests::held(restricted);
                    let own: Vec<column::Id> = restricted
                        .columns()
                        .iter()
                        .map(|(id, _)| id)
                        .filter(|id| !thresholds.contains(id))
                        .collect();

                    tests::points(restricted, &own)
                        .into_iter()
                        .filter(|point| {
                            restricted
                                .rows()
                                .iter()
                                .filter(|(id, _)| !held.contains(id))
                                .all(|(_, row)| {
                                    match row
                                        .terms()
                                        .iter()
                                        .find(|(column, _)| thresholds.contains(column))
                                    {
                                        None => tests::within(
                                            row.range(),
                                            tests::sum(row.terms(), point, &[]),
                                        ),
                                        Some((threshold, _)) => {
                                            let upper = restricted
                                                .columns()
                                                .get(*threshold)
                                                .unwrap()
                                                .bounds()
                                                .upper();
                                            tests::asked(row, point, *threshold)
                                                <= i128::from(upper)
                                        }
                                    }
                                })
                        })
                        .collect()
                }

                // The highest a class's rows ask of a threshold at a point, and the least its box and the rows
                // of thresholds alone ask.
                fn asks(
                    restricted: &problem::MipProblem,
                    point: &[i64],
                    threshold: column::Id,
                ) -> Option<i128> {
                    let held = tests::held(restricted);

                    restricted
                        .rows()
                        .iter()
                        .filter(|(id, _)| !held.contains(id))
                        .map(|(_, row)| row)
                        .filter(|row| row.terms().iter().any(|(column, _)| *column == threshold))
                        .filter(|row| row.terms().len() > 1)
                        .map(|row| tests::asked(row, point, threshold))
                        .max()
                }

                fn base(restricted: &problem::MipProblem, threshold: column::Id) -> i128 {
                    let lower = i128::from(
                        restricted
                            .columns()
                            .get(threshold)
                            .unwrap()
                            .bounds()
                            .lower(),
                    );

                    restricted
                        .rows()
                        .iter()
                        .map(|(_, row)| row)
                        .filter(|row| {
                            row.terms() == [(threshold, 1)] || row.terms() == [(threshold, -1)]
                        })
                        .map(|row| tests::asked(row, &[], threshold))
                        .fold(lower, i128::max)
                }

                // The problem class by class, each class its own restriction: a summed level the sum of the
                // restrictions' least values with each held at its own, a threshold level the highest any asks
                // with each held to ask no more, and each tie coordinate decided in the restriction it lies in,
                // read in the whole problem's coordinate order.
                fn restricted(problem: &problem::MipProblem, split: &split::Split) -> tests::Best {
                    let parts: Vec<restriction::Restriction> = (0..split.classes().len())
                        .map(|class| {
                            restriction::Restriction::new(problem, split, &[class]).unwrap()
                        })
                        .collect();
                    let thresholds = |part: &restriction::Restriction| -> Vec<column::Id> {
                        split
                            .thresholds()
                            .iter()
                            .map(|old| part.column(*old).unwrap())
                            .collect()
                    };
                    // A row of no column is met by every point or by none, and a threshold's box must hold what
                    // the rows of thresholds alone ask.
                    for part in &parts {
                        let restricted = part.problem();
                        if restricted.rows().iter().any(|(_, row)| {
                            row.terms().is_empty() && !tests::within(row.range(), 0)
                        }) {
                            return None;
                        }
                        for threshold in thresholds(part) {
                            let upper = restricted
                                .columns()
                                .get(threshold)
                                .unwrap()
                                .bounds()
                                .upper();
                            if base(restricted, threshold) > i128::from(upper) {
                                return None;
                            }
                        }
                    }
                    let mut left: Vec<Vec<Vec<i64>>> = parts
                        .iter()
                        .map(|part| feasible(part.problem(), &thresholds(part)))
                        .collect();
                    let mut values = Vec::new();
                    for (id, level) in problem.objectives().levels() {
                        match split.combination(id) {
                            split::Combination::Sum => {
                                let mut total = 0;
                                for (part, points) in parts.iter().zip(&mut left) {
                                    let costs = tests::costs(
                                        part.problem(),
                                        part.problem().objectives().level(id)?,
                                    );
                                    let least = points
                                        .iter()
                                        .map(|point| tests::sum(&costs, point, &[]))
                                        .min()?;
                                    let most = match level.position() {
                                        level::Position::Earlier => {
                                            tests::limit(level.rule(), least)
                                        }
                                        level::Position::Last => least,
                                    };
                                    points.retain(|point| tests::sum(&costs, point, &[]) <= most);
                                    total += least;
                                }
                                values.push(total);
                            }
                            split::Combination::Max => {
                                let listed = tests::costs(problem, level);
                                let [(old, weight)] = listed.as_slice() else {
                                    panic!("a threshold level of several costs");
                                };
                                assert_eq!(level.rule(), level::Rule::Exact);
                                let mut floor = i128::MIN;
                                let mut leasts = Vec::new();
                                for (part, points) in parts.iter().zip(&left) {
                                    let threshold = part.column(*old).unwrap();
                                    let own = base(part.problem(), threshold);
                                    floor = floor.max(own);
                                    leasts.push(
                                        points
                                            .iter()
                                            .map(|point| {
                                                asks(part.problem(), point, threshold)
                                                    .unwrap_or(own)
                                            })
                                            .min()?,
                                    );
                                }
                                if parts.is_empty() {
                                    floor = i128::from(
                                        problem.columns().get(*old).unwrap().bounds().lower(),
                                    );
                                }
                                let highest = leasts.iter().copied().fold(floor, i128::max);
                                for ((part, points), least) in
                                    parts.iter().zip(&mut left).zip(leasts)
                                {
                                    let threshold = part.column(*old).unwrap();
                                    let most = match level.position() {
                                        level::Position::Earlier => highest,
                                        level::Position::Last => least,
                                    };
                                    points.retain(|point| {
                                        asks(part.problem(), point, threshold)
                                            .is_none_or(|asked| asked <= most)
                                    });
                                }
                                values.push(i128::from(*weight) * highest);
                            }
                        }
                    }
                    let mut ties = Vec::new();
                    for entries in tests::coordinates(problem) {
                        let (first, _) = entries.first().unwrap();
                        let home = split.home(*first).expect("a tie entry on a threshold");
                        let part = parts.get(home).unwrap();
                        let own: Vec<(column::Id, i64)> = entries
                            .iter()
                            .map(|(column, scale)| (part.column(*column).unwrap(), *scale))
                            .collect();
                        let points = left.get_mut(home).unwrap();
                        let least = points
                            .iter()
                            .map(|point| tests::sum(&own, point, &[]))
                            .min()?;
                        points.retain(|point| tests::sum(&own, point, &[]) == least);
                        ties.push(least);
                    }

                    Some((values, ties))
                }

                // Over drawn programs in groups, each class realised as its restriction of the one problem
                // reaches with the others the whole program's best at every level and in every tie coordinate,
                // and the restriction to every class is the problem itself.
                #[test]
                fn the_classes_restricted_from_the_one_problem_reach_its_lexicographic_best() {
                    let (mut several, mut identical, mut raised) = (0, 0, 0);
                    for seed in 0..SEEDS {
                        let drawn = blocked::Blocked::draw(seed);
                        let Some(problem) = drawn.problem() else {
                            continue;
                        };
                        let split = split::Split::new(&problem, split::Leave::Exact);
                        assert_eq!(
                            restricted(&problem, &split),
                            tests::whole(&problem),
                            "seed {seed}: {drawn:?}\n{split:?}"
                        );
                        let every: Vec<usize> = (0..split.classes().len()).collect();
                        let all = restriction::Restriction::new(&problem, &split, &every).unwrap();
                        // The tie coordinates are numbered afresh, so the whole problem's are read through the
                        // restriction's places for them.
                        let renumbered: Vec<crate::model::tie::Entry> = problem
                            .tie()
                            .entries()
                            .iter()
                            .map(|entry| {
                                crate::model::tie::Entry::new(
                                    all.coordinate(entry.coordinate()).unwrap(),
                                    entry.column(),
                                    entry.scale(),
                                )
                            })
                            .collect();
                        let restricted = all.problem();
                        assert_eq!(restricted.tie().entries(), renumbered, "seed {seed}");
                        assert_eq!(
                            (
                                restricted.columns(),
                                restricted.rows(),
                                restricted.indicators(),
                                restricted.objectives().objectives(),
                                restricted.priorities(),
                                restricted.annotations(),
                                restricted.keys()
                            ),
                            (
                                problem.columns(),
                                problem.rows(),
                                problem.indicators(),
                                problem.objectives().objectives(),
                                problem.priorities(),
                                problem.annotations(),
                                problem.keys()
                            ),
                            "seed {seed}"
                        );
                        let levels = |problem: &problem::MipProblem| -> Vec<_> {
                            problem
                                .objectives()
                                .levels()
                                .map(|(_, level)| {
                                    (
                                        level.objective(),
                                        level.offset(),
                                        level.rule(),
                                        level.row(),
                                        level.position(),
                                    )
                                })
                                .collect()
                        };
                        assert_eq!(levels(restricted), levels(&problem), "seed {seed}");
                        identical += 1;
                        // Each class's grid holds at every point of its restriction.
                        for class in 0..split.classes().len() {
                            let part =
                                restriction::Restriction::new(&problem, &split, &[class]).unwrap();
                            let thresholds: Vec<column::Id> = split
                                .thresholds()
                                .iter()
                                .map(|old| part.column(*old).unwrap())
                                .collect();
                            let restricted = part.problem();
                            for point in feasible(restricted, &thresholds) {
                                for (_, level) in restricted.objectives().levels() {
                                    let value = tests::sum(
                                        &tests::costs(restricted, level),
                                        &point,
                                        &thresholds,
                                    );
                                    if thresholds.is_empty() {
                                        assert_eq!(
                                            value % level.grid().unwrap(),
                                            0,
                                            "seed {seed} class {class}"
                                        );
                                    }
                                    if level.grid() > Some(1) {
                                        raised += 1;
                                    }
                                }
                            }
                        }
                        if split.classes().len() > 1 {
                            several += 1;
                        }
                    }

                    assert!(several >= SEEDS / 5, "{several} programs split");
                    assert!(
                        identical >= SEEDS * 9 / 10,
                        "{identical} restrictions whole"
                    );
                    assert!(raised > 0, "no grid above one");
                }
            }

            mod restriction {
                use milp_simplex::row;

                use super::named;
                use crate::lp::structure::split;
                use crate::lp::structure::split::restriction;
                use crate::model::{column, key, labelled, level, problem};

                // The second pair's class keeps its two columns and the floor, its own row and the row that
                // lifts the floor over it, and the level row over its own columns at the row's place; the first
                // pair's rows and costs are gone. A level with a constant, a class the split does not hold, or
                // a level held loosened whose row the classes would cut has no restriction.
                #[test]
                fn a_restriction_keeps_its_classes_columns_the_thresholds_and_the_rows_in_force_over_them()
                 {
                    let levels = [
                        (named::price(), level::Rule::Exact, true),
                        (vec![(4, 1)], level::Rule::Exact, false),
                        (named::price(), level::Rule::Exact, false),
                    ];
                    let problem = named::pairs(&[(vec![(4, 1)], row::Range::AtLeast(1))], &levels);
                    let split = split::Split::new(&problem, split::Leave::Exact);
                    assert_eq!(split.classes().len(), 2);
                    let second = restriction::Restriction::new(&problem, &split, &[1]).unwrap();
                    let restricted = second.problem();
                    assert_eq!(restricted.columns().len(), 3);
                    assert_eq!(
                        (0..5)
                            .map(|slot| second.column(column::Id::new(slot)).map(column::Id::slot))
                            .collect::<Vec<_>>(),
                        vec![None, None, Some(0), Some(1), Some(2)]
                    );
                    // Rows: 0 and 2 belong to the first pair; 1, 3, the floor's own row 4 and the level row 5.
                    assert_eq!(
                        (0..6)
                            .map(|slot| second
                                .row(crate::model::row::Id::new(slot))
                                .map(crate::model::row::Id::slot))
                            .collect::<Vec<_>>(),
                        vec![None, Some(0), None, Some(1), Some(2), Some(3)]
                    );
                    let level = restricted
                        .objectives()
                        .level(crate::model::level::Id::new(0))
                        .unwrap();
                    assert_eq!(level.row(), Some(crate::model::row::Id::new(3)));
                    assert_eq!(
                        restricted
                            .rows()
                            .get(crate::model::row::Id::new(3))
                            .unwrap()
                            .terms(),
                        [(column::Id::new(0), 1), (column::Id::new(1), 4)]
                    );
                    assert_eq!(
                        restricted
                            .objectives()
                            .objective(level.objective())
                            .unwrap()
                            .terms(),
                        [(column::Id::new(0), 1), (column::Id::new(1), 4)]
                    );
                    assert!(second.read() > 0);
                    assert!(restriction::Restriction::new(&problem, &split, &[2]).is_none());

                    let built = problem::MipProblem::new(
                        problem.columns().clone(),
                        problem.rows().clone(),
                        problem.indicators().clone(),
                        crate::model::objective::Objectives::new(
                            problem.objectives().objectives().to_vec(),
                            problem
                                .objectives()
                                .levels()
                                .map(|(_, level)| {
                                    crate::model::level::Level::new(
                                        level.objective(),
                                        1,
                                        level.grid(),
                                        level.rule(),
                                        level.row(),
                                        level.position(),
                                    )
                                })
                                .collect(),
                        ),
                        problem.tie().clone(),
                        problem.priorities().clone(),
                        problem.annotations().clone(),
                    );
                    assert!(restriction::Restriction::new(&built, &split, &[1]).is_none());

                    let tolerance = level::Rule::Tolerance {
                        numerator: 1,
                        denominator: 10,
                    };
                    let loosened = named::pairs(
                        &[],
                        &[
                            (named::price(), tolerance, true),
                            (vec![(4, 1)], level::Rule::Exact, false),
                            (named::price(), level::Rule::Exact, false),
                        ],
                    );
                    // Joined, the one class is the whole problem, its loosened row whole.
                    let joined = split::Split::new(&loosened, split::Leave::Exact);
                    assert!(joined.joined());
                    assert_eq!(
                        restriction::Restriction::new(&loosened, &joined, &[0])
                            .map(|whole| whole.problem().rows().len()),
                        Some(loosened.rows().len())
                    );
                    let every = split::Split::new(&loosened, split::Leave::Every);
                    assert_eq!(every.classes().len(), 2);
                    assert!(restriction::Restriction::new(&loosened, &every, &[1]).is_none());
                    assert!(restriction::Restriction::new(&loosened, &every, &[0, 1]).is_some());
                }

                // The labels of the kept columns and rows come with the restriction in its own numbering, which
                // keeps their old order. Labels that do not give one per column and row are refused, and labels
                // of a problem of another size than the one restricted give none.
                #[test]
                fn a_restriction_keeps_the_labels_of_what_it_keeps_in_its_own_numbering() {
                    let levels = [
                        (named::price(), level::Rule::Exact, true),
                        (vec![(4, 1)], level::Rule::Exact, false),
                        (named::price(), level::Rule::Exact, false),
                    ];
                    let problem = named::pairs(&[(vec![(4, 1)], row::Range::AtLeast(1))], &levels);
                    let split = split::Split::new(&problem, split::Leave::Exact);
                    let second = restriction::Restriction::new(&problem, &split, &[1]).unwrap();
                    let named = |prefix: &str, count: usize| -> Vec<String> {
                        (0..count).map(|slot| format!("{prefix}{slot}")).collect()
                    };
                    let whole = labelled::Labelled::new(
                        problem.clone(),
                        named("c", problem.columns().len()),
                        named("r", problem.rows().len()),
                    )
                    .unwrap();

                    let kept = second.labelled(&whole).unwrap();
                    assert_eq!(kept.problem(), second.problem());
                    assert_eq!(
                        kept.columns()
                            .map(|(_, _, label)| label.as_str())
                            .collect::<Vec<_>>(),
                        ["c2", "c3", "c4"]
                    );
                    assert_eq!(
                        kept.rows()
                            .map(|(_, _, label)| label.as_str())
                            .collect::<Vec<_>>(),
                        ["r1", "r3", "r4", "r5"]
                    );
                    assert_eq!(kept.row(crate::model::row::Id::new(3)).unwrap(), "r5");
                    assert_eq!(kept.column(column::Id::new(3)), None);

                    assert_eq!(
                        labelled::Labelled::new(problem.clone(), named("c", 4), named("r", 6)),
                        Err(labelled::Error::Labels)
                    );
                    let other = labelled::Labelled::new(
                        second.problem().clone(),
                        named("c", second.problem().columns().len()),
                        named("r", second.problem().rows().len()),
                    )
                    .unwrap();
                    assert!(second.labelled(&other).is_none());
                }

                // A restriction is the same as itself and as the same classes of the problem under keys; two
                // different classes are not the same.
                #[test]
                fn restrictions_are_the_same_up_to_keys_alone() {
                    let levels = [
                        (named::price(), level::Rule::Exact, true),
                        (vec![(4, 1)], level::Rule::Exact, false),
                        (named::price(), level::Rule::Exact, false),
                    ];
                    let problem = named::pairs(&[(vec![(4, 1)], row::Range::AtLeast(1))], &levels);
                    let named = problem
                        .clone()
                        .keyed(key::Keys::new(
                            (0..problem.columns().len())
                                .map(|slot| Some(key::Key::new(slot as u64)))
                                .collect(),
                            (0..problem.rows().len())
                                .map(|slot| Some(key::Key::new(100 + slot as u64)))
                                .collect(),
                        ))
                        .unwrap();
                    let split = split::Split::new(&problem, split::Leave::Exact);
                    assert_eq!(split.classes().len(), 2);
                    let first = restriction::Restriction::new(&problem, &split, &[0]).unwrap();
                    let keyed = restriction::Restriction::new(&named, &split, &[0]).unwrap();
                    let second = restriction::Restriction::new(&problem, &split, &[1]).unwrap();
                    assert_ne!(first, keyed);
                    assert!(restriction::Same::new(&first, &first).holds());
                    assert!(restriction::Same::new(&first, &keyed).holds());
                    assert!(restriction::Same::new(&keyed, &first).holds());
                    assert!(!restriction::Same::new(&first, &second).holds());
                }
            }
        }

        mod brute {
            use crate::lp::structure::split;
            use crate::testing::blocked;

            const SEEDS: u64 = 600;

            // Over drawn programs in groups, with and without what ties groups together, the best the
            // classes reach apart is the whole program's best at every level and in every tie coordinate,
            // and none where the whole has no point. Counted so the draw is known to split, to keep whole
            // and to read thresholds.
            #[test]
            fn the_classes_apart_reach_the_whole_programs_lexicographic_best() {
                let (mut read, mut several, mut one, mut thresholds, mut empty) = (0, 0, 0, 0, 0);
                for seed in 0..SEEDS {
                    let drawn = blocked::Blocked::draw(seed);
                    let Some(problem) = drawn.problem() else {
                        continue;
                    };
                    let split = split::Split::new(&problem, split::Leave::Exact);
                    let (expected, reached) =
                        (super::whole(&problem), super::apart(&problem, &split));
                    assert_eq!(reached, expected, "seed {seed}: {drawn:?}\n{split:?}");

                    read += 1;
                    match split.classes().len() {
                        0 | 1 => one += 1,
                        _ => several += 1,
                    }
                    if problem
                        .objectives()
                        .levels()
                        .any(|(id, _)| split.combination(id) == split::Combination::Max)
                        && split.classes().len() > 1
                    {
                        thresholds += 1;
                    }
                    if expected.is_none() {
                        empty += 1;
                    }
                }

                assert!(read >= SEEDS * 9 / 10, "{read} programs read");
                assert!(several >= SEEDS / 5, "{several} programs split");
                assert!(one >= SEEDS / 5, "{one} programs kept whole");
                assert!(
                    thresholds >= SEEDS / 20,
                    "{thresholds} split under a threshold"
                );
                assert!(empty < read / 2, "{empty} programs with no point");
            }

            // With every level row left out and no rule read, the classes are those of the rows alone: each
            // lies inside one class of the reading a session splits by, which only joins more.
            #[test]
            fn leaving_every_level_row_out_only_refines_the_classes() {
                let mut finer = 0;
                for seed in 0..SEEDS {
                    let Some(problem) = blocked::Blocked::draw(seed).problem() else {
                        continue;
                    };
                    let exact = split::Split::new(&problem, split::Leave::Exact);
                    let every = split::Split::new(&problem, split::Leave::Every);
                    for class in every.classes() {
                        let homes: Vec<Option<usize>> = class
                            .columns()
                            .iter()
                            .map(|column| exact.home(*column))
                            .collect();
                        let first = homes.first().copied().flatten();
                        assert!(
                            homes.iter().all(|home| *home == first || home.is_none()),
                            "seed {seed}"
                        );
                    }
                    if every.classes().len() > exact.classes().len() {
                        finer += 1;
                    }
                }

                assert!(
                    finer >= SEEDS / 20,
                    "{finer} programs finer by their rows alone"
                );
            }
        }

        mod lazy {
            use std::sync::Arc;

            use milp_simplex::{column, row};

            use crate::control::work;
            use crate::lp::structure::split;
            use crate::lp::structure::split::restriction;
            use crate::model::column as core_column;
            use crate::model::row as core_row;
            use crate::model::{builder, problem};
            use crate::space::{lazy, point};
            use crate::testing::veto;

            // Two pairs of binaries, each pair covered by a row of its own, with a veto of both columns at
            // one over the columns given.
            fn pairs(vetoed: [u32; 2]) -> problem::MipProblem {
                let mut built = builder::Builder::new();
                for _ in 0..4 {
                    built
                        .column(
                            column::Bounds::new(0, 1).unwrap(),
                            core_column::Integrality::Integer,
                        )
                        .unwrap();
                }
                for (slot, pair) in [[0, 1], [2, 3]].iter().enumerate() {
                    built
                        .row(
                            pair.iter()
                                .map(|column| (core_column::Id::new(*column), 1))
                                .collect(),
                            row::Range::AtLeast(1),
                            core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                        )
                        .unwrap();
                }
                built
                    .objective((0..4).map(|slot| (core_column::Id::new(slot), 1)).collect())
                    .unwrap();
                let family: Arc<dyn lazy::LazyFamily + Send + Sync> = Arc::new(
                    veto::Veto::new(
                        lazy::Id::new(0),
                        vetoed
                            .iter()
                            .map(|column| core_column::Id::new(*column))
                            .collect(),
                        0b11,
                        veto::Reach::Exact,
                    )
                    .unwrap(),
                );

                built
                    .build()
                    .with_families(lazy::Families::new(vec![family]))
                    .unwrap()
            }

            // A family's columns are one class with the rows over them, and only the restriction that keeps
            // them all carries the family, over its own column ids.
            #[test]
            fn a_lazy_family_joins_its_columns_and_comes_with_the_restriction_that_keeps_them() {
                let across = pairs([1, 2]);
                assert_eq!(
                    split::Split::new(&across, split::Leave::Exact)
                        .classes()
                        .len(),
                    1
                );

                let within = pairs([2, 3]);
                let split = split::Split::new(&within, split::Leave::Exact);
                assert_eq!(split.classes().len(), 2);
                let homes: Vec<usize> = (0..2)
                    .map(|at| {
                        split
                            .classes()
                            .get(at)
                            .unwrap()
                            .columns()
                            .first()
                            .map_or(0, |column| column.slot())
                    })
                    .collect();
                let owner = homes.iter().position(|first| *first == 2).unwrap();
                let carrying = restriction::Restriction::new(&within, &split, &[owner]).unwrap();
                let other = restriction::Restriction::new(&within, &split, &[1 - owner]).unwrap();
                assert!(other.problem().families().is_empty());
                let family = carrying.problem().families().iter().next().unwrap();
                let restricted =
                    |column: u32| carrying.column(core_column::Id::new(column)).unwrap();
                assert_eq!(family.support(), [restricted(2), restricted(3)]);

                let mut meter = work::Meter::default();
                let both = point::Point::new(vec![1; carrying.problem().columns().len()]);
                let lazy::Verdict::Violated { rows } = family.check(&both, &mut meter) else {
                    panic!("the veto holds at its forbidden set");
                };
                assert!(rows.iter().all(|row| {
                    row.terms()
                        .iter()
                        .all(|(column, _)| *column == restricted(2) || *column == restricted(3))
                }));
                let one = point::Point::new(
                    (0..carrying.problem().columns().len())
                        .map(|slot| i64::from(slot as u32 == restricted(2).get()))
                        .collect(),
                );
                assert_eq!(family.check(&one, &mut meter), lazy::Verdict::Holds);
            }
        }

        mod owners {
            use std::collections::BTreeSet;

            use crate::lp::structure::split;

            // Per label, the least label it reaches through classes that share one: each class merges the
            // groups that hold one of its labels below the width.
            fn closure(width: usize, classes: &[Vec<usize>]) -> Vec<usize> {
                let mut groups: Vec<BTreeSet<usize>> =
                    (0..width).map(|label| BTreeSet::from([label])).collect();
                for labels in classes {
                    let (met, apart): (Vec<_>, Vec<_>) = groups
                        .into_iter()
                        .partition(|group| labels.iter().any(|label| group.contains(label)));
                    groups = apart;
                    if !met.is_empty() {
                        groups.push(met.into_iter().flatten().collect());
                    }
                }

                (0..width)
                    .map(|label| {
                        let group = groups.iter().find(|group| group.contains(&label)).unwrap();
                        *group.first().unwrap()
                    })
                    .collect()
            }

            // Two classes that share a label are one component named by its least label, whatever order
            // they come in; a label no class lists is its own; a label past the width joins nothing.
            #[test]
            fn classes_that_share_a_label_are_one_component_named_by_its_least_label() {
                let classes = vec![vec![4, 2], vec![7], vec![2, 6, 9], vec![], vec![12, 5]];
                let owners = split::Owners::new(10, &classes);
                assert_eq!(
                    (0..11).map(|label| owners.root(label)).collect::<Vec<_>>(),
                    vec![
                        Some(0),
                        Some(1),
                        Some(2),
                        Some(3),
                        Some(2),
                        Some(5),
                        Some(2),
                        Some(7),
                        Some(8),
                        Some(2),
                        None
                    ]
                );
                assert_eq!(
                    (0..6).map(|class| owners.home(class)).collect::<Vec<_>>(),
                    vec![Some(2), Some(7), Some(2), None, Some(5), None]
                );
                assert_eq!(
                    (0..11)
                        .filter(|label| owners.listed(*label))
                        .collect::<Vec<_>>(),
                    vec![2, 4, 5, 6, 7, 9]
                );
            }

            // Over drawn classes, every label's component is the least label the classes reach from it, and
            // every class's home its labels' component.
            #[test]
            fn drawn_classes_join_as_their_closure_does() {
                let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
                let mut draw = |bound: usize| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    (state >> 33) as usize % bound
                };
                for _ in 0..300 {
                    let width = 1 + draw(24);
                    let classes: Vec<Vec<usize>> = (0..draw(8))
                        .map(|_| (0..draw(5)).map(|_| draw(width + 3)).collect())
                        .collect();
                    let owners = split::Owners::new(width, &classes);
                    let least = closure(width, &classes);
                    for (label, root) in least.iter().enumerate() {
                        assert_eq!(owners.root(label), Some(*root));
                        assert_eq!(
                            owners.listed(label),
                            classes.iter().any(|labels| labels.contains(&label))
                        );
                    }
                    for (class, labels) in classes.iter().enumerate() {
                        let home = labels
                            .iter()
                            .find(|l| **l < width)
                            .map(|l| *least.get(*l).unwrap());
                        assert_eq!(owners.home(class), home);
                    }
                }
            }
        }
    }
}
pub mod store {
    //! Per-level store of cliques and implications for node propagation and proof expansion.

    mod index {
        //! Compact CSR column-to-record adjacency tables built once per structural store, because changed-column clique and implication propagation must avoid O(#records) linear scans per node.

        use crate::lp::column;
        use crate::lp::structure::{clique, implication};

        // Column-indexed CSR adjacency tables over a `Store`'s cliques and implications.
        #[derive(Clone, Debug, Default, PartialEq, Eq)]
        pub(super) struct Adjacency {
            implications: Csr,
            cliques: Csr,
            unit_exactly_one: Vec<usize>,
        }

        impl Adjacency {
            pub(super) fn build(
                cliques: &[clique::Clique],
                implications: &[implication::Implication],
            ) -> Adjacency {
                let unit_exactly_one: Vec<usize> = cliques
                    .iter()
                    .enumerate()
                    .filter_map(|(place, record)| {
                        (record.kind() == clique::Kind::ExactlyOne && record.members().len() <= 1)
                            .then_some(place)
                    })
                    .collect();

                Adjacency {
                    implications: Csr::from_implications(implications),
                    cliques: Csr::from_cliques(cliques),
                    unit_exactly_one,
                }
            }

            pub(super) fn implications_of(&self, col: column::Id) -> &[usize] {
                self.implications.get(col.slot())
            }

            pub(super) fn implications_of_slot(&self, slot: usize) -> &[usize] {
                self.implications.get(slot)
            }

            pub(super) fn cliques_of(&self, col: column::Id) -> &[usize] {
                self.cliques.get(col.slot())
            }

            pub(super) fn cliques_of_slot(&self, slot: usize) -> &[usize] {
                self.cliques.get(slot)
            }

            pub(super) fn unit_exactly_one(&self) -> &[usize] {
                &self.unit_exactly_one
            }
        }

        #[derive(Clone, Debug, Default, PartialEq, Eq)]
        struct Csr {
            offsets: Vec<usize>,
            records: Vec<usize>,
        }

        impl Csr {
            fn from_implications(implications: &[implication::Implication]) -> Csr {
                let Some(max_slot) = implications
                    .iter()
                    .map(|record| record.antecedent().slot())
                    .max()
                else {
                    return Csr::default();
                };
                let width = max_slot.saturating_add(1);
                let mut counts = vec![0_usize; width];
                for record in implications {
                    if let Some(count) = counts.get_mut(record.antecedent().slot()) {
                        *count = count.saturating_add(1);
                    }
                }
                let (offsets, total) = prefix_sums(&counts);
                let mut cursor = offsets.get(..width).unwrap_or(&[]).to_vec();
                let mut records = vec![0_usize; total];
                for (place, record) in implications.iter().enumerate() {
                    if let Some(pos) = cursor.get_mut(record.antecedent().slot()) {
                        if let Some(target) = records.get_mut(*pos) {
                            *target = place;
                        }
                        *pos = pos.saturating_add(1);
                    }
                }

                Csr { offsets, records }
            }

            fn from_cliques(cliques: &[clique::Clique]) -> Csr {
                let Some(max_slot) = cliques
                    .iter()
                    .flat_map(|record| record.members().iter())
                    .map(|member| member.column().slot())
                    .max()
                else {
                    return Csr::default();
                };
                let width = max_slot.saturating_add(1);
                let mut counts = vec![0_usize; width];
                let mut seen: Vec<Option<usize>> = vec![None; width];
                for (place, record) in cliques.iter().enumerate() {
                    for member in record.members() {
                        let slot = member.column().slot();
                        if seen.get(slot).copied().flatten() == Some(place) {
                            continue;
                        }
                        if let Some(mark) = seen.get_mut(slot) {
                            *mark = Some(place);
                        }
                        if let Some(count) = counts.get_mut(slot) {
                            *count = count.saturating_add(1);
                        }
                    }
                }
                let (offsets, total) = prefix_sums(&counts);
                let mut cursor = offsets.get(..width).unwrap_or(&[]).to_vec();
                let mut records = vec![0_usize; total];
                seen.fill(None);
                for (place, record) in cliques.iter().enumerate() {
                    for member in record.members() {
                        let slot = member.column().slot();
                        if seen.get(slot).copied().flatten() == Some(place) {
                            continue;
                        }
                        if let Some(mark) = seen.get_mut(slot) {
                            *mark = Some(place);
                        }
                        if let Some(pos) = cursor.get_mut(slot) {
                            if let Some(target) = records.get_mut(*pos) {
                                *target = place;
                            }
                            *pos = pos.saturating_add(1);
                        }
                    }
                }

                Csr { offsets, records }
            }

            fn get(&self, slot: usize) -> &[usize] {
                let (Some(&start), Some(&end)) = (
                    self.offsets.get(slot),
                    self.offsets.get(slot.saturating_add(1)),
                ) else {
                    return &[];
                };

                self.records.get(start..end).unwrap_or(&[])
            }
        }

        fn prefix_sums(counts: &[usize]) -> (Vec<usize>, usize) {
            let mut offsets = Vec::with_capacity(counts.len().saturating_add(1));
            let mut total = 0_usize;
            offsets.push(0);
            for &count in counts {
                total = total.saturating_add(count);
                offsets.push(total);
            }

            (offsets, total)
        }
    }

    use std::collections::BTreeMap;

    use milp_simplex::{bound, column as engine_column};

    use crate::lp::structure::{classifier, clique, conflict, implication, inequality, support};
    use crate::lp::{boxes, change, column, domain, trail};
    use crate::model::{problem, row};
    use crate::space::validity;

    /// Per-level store of [`clique::Clique`] and [`implication::Implication`] records for node
    /// propagation and conflict explanation.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Store {
        cliques: Vec<clique::Clique>,
        implications: Vec<implication::Implication>,
        adjacency: index::Adjacency,
        root: Option<boxes::Boxes>,
        read: u64,
    }

    impl Store {
        /// Creates a store from `cliques`, `implications`, and total nonzeros `read`.
        pub fn new(
            cliques: Vec<clique::Clique>,
            implications: Vec<implication::Implication>,
            read: u64,
        ) -> Store {
            let adjacency = index::Adjacency::build(&cliques, &implications);

            Store {
                cliques,
                implications,
                adjacency,
                root: None,
                read,
            }
        }

        /// Appends records from a level-root pass `level` that are not already stated in `self`,
        /// recording `root` boxes for level-scoped validity queries.
        pub fn scoped(self, level: Store, root: boxes::Boxes) -> Store {
            let by_row = |s: support::Support| s.row();
            let mut kept: BTreeMap<row::Id, Vec<&clique::Clique>> = BTreeMap::new();
            for record in &self.cliques {
                kept.entry(by_row(record.support()))
                    .or_default()
                    .push(record);
            }
            let mut stated: BTreeMap<row::Id, Vec<&implication::Implication>> = BTreeMap::new();
            for record in &self.implications {
                stated
                    .entry(by_row(record.support()))
                    .or_default()
                    .push(record);
            }
            let cliques: Vec<clique::Clique> = level
                .cliques
                .into_iter()
                .filter(|found| {
                    !kept
                        .get(&by_row(found.support()))
                        .is_some_and(|records| records.iter().any(|record| record.same(found)))
                })
                .collect();
            let implications: Vec<implication::Implication> = level
                .implications
                .into_iter()
                .filter(|found| {
                    !stated
                        .get(&by_row(found.support()))
                        .is_some_and(|records| records.iter().any(|record| record.same(found)))
                })
                .collect();

            let merged_cliques: Vec<clique::Clique> =
                self.cliques.iter().cloned().chain(cliques).collect();
            let merged_implications: Vec<implication::Implication> = self
                .implications
                .iter()
                .copied()
                .chain(implications)
                .collect();
            let adjacency = index::Adjacency::build(&merged_cliques, &merged_implications);

            Store {
                cliques: merged_cliques,
                implications: merged_implications,
                adjacency,
                root: Some(root),
                read: self.read.saturating_add(level.read),
            }
        }

        /// Returns all stored cliques in discovery order.
        pub fn cliques(&self) -> &[clique::Clique] {
            &self.cliques
        }

        /// Returns all stored implications in discovery order.
        pub fn implications(&self) -> &[implication::Implication] {
            &self.implications
        }

        /// Returns the sorted record indices of stored implications whose antecedent is `col`.
        pub fn implications_of(&self, col: column::Id) -> &[usize] {
            self.adjacency.implications_of(col)
        }

        /// Returns the sorted, deduplicated record indices of stored cliques containing `col`.
        pub fn cliques_of(&self, col: column::Id) -> &[usize] {
            self.adjacency.cliques_of(col)
        }

        pub(crate) fn implications_of_slot(&self, slot: usize) -> &[usize] {
            self.adjacency.implications_of_slot(slot)
        }

        pub(crate) fn cliques_of_slot(&self, slot: usize) -> &[usize] {
            self.adjacency.cliques_of_slot(slot)
        }

        pub(crate) fn unit_exactly_one(&self) -> &[usize] {
            self.adjacency.unit_exactly_one()
        }

        /// Returns total matrix nonzeros scanned to populate this store.
        pub fn read(&self) -> u64 {
            self.read
        }

        /// Returns whether this store holds neither cliques nor implications.
        pub fn is_empty(&self) -> bool {
            self.cliques.is_empty() && self.implications.is_empty()
        }

        /// Expands a clique or implication [`trail::Reason`] into its supporting problem row side and
        /// validity scope.
        ///
        /// Returns `None` for any non-store reason or out-of-range reference.
        pub fn expand(&self, reason: trail::Reason) -> Option<Expansion> {
            match reason {
                trail::Reason::Clique(at) => {
                    let record = self.cliques.get(at.place())?;

                    Some(Expansion::new(vec![record.support()], record.validity()))
                }
                trail::Reason::Implication(at) => {
                    let record = self.implications.get(at.place())?;

                    Some(Expansion::new(vec![record.support()], record.validity()))
                }
                trail::Reason::Branch
                | trail::Reason::Model(_)
                | trail::Reason::Pool(_)
                | trail::Reason::Appended(_)
                | trail::Reason::Cap(_)
                | trail::Reason::Fixing(_)
                | trail::Reason::ReducedCost(_)
                | trail::Reason::Objective(_)
                | trail::Reason::Clause(_) => None,
            }
        }

        /// Certifies a [`trail::GlobalReason`] for `reading` if its record is globally valid and all
        /// its triggers already hold on `base` (excluding free steering sides).
        pub fn global(
            &self,
            reading: &Reading,
            base: &[(i64, i64)],
            steering: &[engine_column::Steering],
        ) -> Option<trail::GlobalReason> {
            let expansion = self.expand(reading.reason())?;
            // A free side of the base meets no trigger, whatever value it steers at.
            let held = reading.triggers().iter().all(|trigger| {
                let slot = trigger.column().slot();
                let free = steering
                    .get(slot)
                    .is_some_and(|steering| steering.side(trigger.side()));

                !free
                    && base
                        .get(slot)
                        .is_some_and(|(lower, upper)| trigger.met(*lower, *upper))
            });
            if !held {
                return None;
            }

            trail::GlobalReason::new(reading.reason(), expansion.validity())
        }

        /// Returns the level-root validity of `reading` if all its triggers hold on the stored root
        /// boxes and their validities join.
        pub fn level(&self, reading: &Reading) -> Option<validity::Validity> {
            let root = self.root.as_ref()?;
            let expansion = self.expand(reading.reason())?;
            let held = reading.triggers().iter().all(|trigger| {
                root.column(trigger.column())
                    .is_some_and(|interval| trigger.met(interval.lower(), interval.upper()))
            });
            if !held {
                return None;
            }

            expansion.validity().join(root.validity())
        }
    }

    /// Outcome of a clique or implication propagation sweep over a node domain.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Deduced {
        /// Domain remains non-empty with tightened boxes and chronological trigger readings.
        Tightened {
            /// Tightened column domain.
            domain: domain::Domain,
            /// Individual record firings in order.
            readings: Vec<Reading>,
            /// Records or literal members inspected.
            touched: u64,
        },
        /// A record became infeasible under the active boxes.
        Empty {
            /// Conflicting clique or implication reason.
            reason: trail::Reason,
            /// Readings derived prior to the conflict.
            readings: Vec<Reading>,
            /// Records or literal members inspected.
            touched: u64,
        },
    }

    impl Deduced {
        /// Returns all record readings derived during the sweep.
        pub fn readings(&self) -> &[Reading] {
            match self {
                Deduced::Tightened { readings, .. } | Deduced::Empty { readings, .. } => readings,
            }
        }

        /// Returns how many records or literal members were inspected during the sweep.
        pub fn touched(&self) -> u64 {
            match self {
                Deduced::Tightened { touched, .. } | Deduced::Empty { touched, .. } => *touched,
            }
        }
    }

    /// Supporting problem row sides and validity scope backing a stored record reason.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Expansion {
        rows: Vec<support::Support>,
        validity: validity::Validity,
    }

    impl Expansion {
        /// Creates an expansion from supporting `rows` and `validity`.
        pub fn new(rows: Vec<support::Support>, validity: validity::Validity) -> Expansion {
            Expansion { rows, validity }
        }

        /// Returns the supporting problem row sides.
        pub fn rows(&self) -> &[support::Support] {
            &self.rows
        }

        /// Returns the validity scope under which this expansion holds.
        pub fn validity(&self) -> validity::Validity {
            self.validity
        }
    }

    /// Single-pass extractor populating a [`Store`] of cliques and implications over problem rows.
    #[derive(Clone, Copy, Debug)]
    pub struct Pass<'a> {
        problem: &'a problem::MipProblem,
        boxes: &'a boxes::Boxes,
    }

    impl<'a> Pass<'a> {
        /// Creates a store-building pass over `problem` and `boxes`.
        pub fn new(problem: &'a problem::MipProblem, boxes: &'a boxes::Boxes) -> Pass<'a> {
            Pass { problem, boxes }
        }

        /// Scans all problem rows once, returning a populated [`Store`].
        pub fn run(&self) -> Store {
            let classifier = classifier::Classifier::new(self.problem, self.boxes, None);
            let detection = conflict::Detection::new(self.boxes);
            let mut cliques = Vec::new();
            let mut implications = Vec::new();
            let mut read = 0_u64;

            for (id, listed) in self.problem.rows().iter() {
                let classes = classifier.row(id);
                read = read.saturating_add(classes.read());
                implications.extend(
                    classes
                        .bounds()
                        .iter()
                        .filter_map(|bound| implication::Implication::of(*bound, self.boxes)),
                );
                let (Some(range), Some(sides), Some(terms)) = (
                    self.boxes.problem_row(id),
                    self.boxes.problem_row_sides(id),
                    inequality::Inequality::problem_terms(listed, self.boxes),
                ) else {
                    continue;
                };
                read = read.saturating_add(listed.terms().len() as u64);
                for side in [bound::Side::Upper, bound::Side::Lower] {
                    let limit = match side {
                        bound::Side::Upper => range.upper(),
                        bound::Side::Lower => range.lower(),
                    };
                    let members =
                        inequality::Inequality::of_side(terms.iter().copied(), side, sides)
                            .and_then(|written| detection.clique(&written));
                    if let Some((members, _)) = members {
                        cliques.push(clique::Clique::new(
                            members,
                            clique::Kind::AtMostOne,
                            support::Support::new(id, side, limit),
                            self.boxes.validity(),
                        ));
                    }
                }
            }

            Store::new(cliques, implications, read)
        }
    }

    /// One record firing during clique or implication propagation, pairing derived changes with the
    /// antecedent trigger bounds that fired it.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Reading {
        reason: trail::Reason,
        changes: Vec<change::Change>,
        triggers: Vec<change::Change>,
    }

    impl Reading {
        /// Creates a record reading for `reason`, derived `changes`, and antecedent `triggers`.
        pub fn new(
            reason: trail::Reason,
            changes: Vec<change::Change>,
            triggers: Vec<change::Change>,
        ) -> Reading {
            Reading {
                reason,
                changes,
                triggers,
            }
        }

        /// Returns the trail reason naming the fired store record.
        pub fn reason(&self) -> trail::Reason {
            self.reason
        }

        /// Returns the column bound tightenings derived by this reading.
        pub fn changes(&self) -> &[change::Change] {
            &self.changes
        }

        /// Returns the active column bounds that triggered this reading.
        pub fn triggers(&self) -> &[change::Change] {
            &self.triggers
        }
    }

    #[cfg(test)]
    mod tests {
        mod differential {
            //! Randomized differential and brute-force tests comparing CSR-indexed changed-column clique and implication propagation against full fixpoint sweeps and complete integer enumeration, because incremental propagation must match full fixpoints and never exclude any feasible integer point.

            use std::collections::BTreeSet;

            use milp_simplex::{bound, column as engine_column, row};

            use crate::lp::structure::{clique, implication, store, support};
            use crate::lp::{self, boxes, change, column, domain, literal, trail};
            use crate::model::column as core_column;
            use crate::model::row as core_row;
            use crate::model::{builder, level, problem};

            struct Rng(u64);

            impl Rng {
                fn new(seed: u64) -> Rng {
                    Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9)
                }

                fn next(&mut self) -> u64 {
                    let mut x = self.0;
                    x ^= x >> 12;
                    x ^= x << 25;
                    x ^= x >> 27;
                    self.0 = x;
                    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
                }

                fn range(&mut self, upper: usize) -> usize {
                    if upper <= 1 {
                        return 0;
                    }
                    (self.next() as usize) % upper
                }

                fn bit(&mut self) -> bool {
                    (self.next() & 1) == 1
                }
            }

            struct Drawn {
                problem: problem::MipProblem,
                binaries: usize,
                integers: Vec<(i64, i64)>,
                exactly_one_rows: Vec<(usize, Vec<(usize, bool)>)>,
            }

            fn draw_problem(seed: u64, max_binaries: usize, max_integers: usize) -> Drawn {
                let mut rng = Rng::new(seed);
                let binaries = 4 + rng.range(max_binaries.saturating_sub(3).max(1));
                let int_count = rng.range(max_integers + 1);
                let mut integers = Vec::with_capacity(int_count);
                for _ in 0..int_count {
                    let upper = 2 + rng.range(5) as i64;
                    integers.push((0, upper));
                }

                let mut built = builder::Builder::new();
                for _ in 0..binaries {
                    built
                        .column(
                            engine_column::Bounds::new(0, 1).unwrap(),
                            core_column::Integrality::Integer,
                        )
                        .unwrap();
                }
                for &(lower, upper) in &integers {
                    built
                        .column(
                            engine_column::Bounds::new(lower, upper).unwrap(),
                            core_column::Integrality::Integer,
                        )
                        .unwrap();
                }

                let mut row_idx = 0_u32;
                let mut exactly_one_rows = Vec::new();

                // 1. Add random AtMostOne / knapsack clique rows (with positive and complemented literals).
                let clique_rows = 2 + rng.range(4);
                for _ in 0..clique_rows {
                    let size = (2 + rng.range(3)).min(binaries);
                    let mut chosen = BTreeSet::new();
                    while chosen.len() < size {
                        chosen.insert(rng.range(binaries));
                    }
                    let mut terms = Vec::with_capacity(size);
                    let mut shift = 0_i64;
                    let heavy = 2 + rng.range(3) as i64;
                    for col in chosen {
                        if rng.bit() {
                            terms.push((core_column::Id::new(col as u32), heavy));
                        } else {
                            terms.push((core_column::Id::new(col as u32), -heavy));
                            shift += heavy;
                        }
                    }
                    built
                        .row(
                            terms,
                            row::Range::AtMost(heavy + rng.range(heavy as usize) as i64 - shift),
                            core_row::Origin::Model(core_row::Tag::new(row_idx)),
                        )
                        .unwrap();
                    row_idx += 1;
                }

                // 2. Add 1..=2 ExactlyOne equality rows (sum of positive/complemented literals == 1).
                let eq_rows = 1 + rng.range(2);
                for _ in 0..eq_rows {
                    let size = (2 + rng.range(3)).min(binaries);
                    let mut chosen = BTreeSet::new();
                    while chosen.len() < size {
                        chosen.insert(rng.range(binaries));
                    }
                    let mut terms = Vec::with_capacity(size);
                    let mut spec = Vec::with_capacity(size);
                    let mut neg_count = 0_i64;
                    for col in chosen {
                        let positive = rng.bit();
                        spec.push((col, positive));
                        if positive {
                            terms.push((core_column::Id::new(col as u32), 1));
                        } else {
                            terms.push((core_column::Id::new(col as u32), -1));
                            neg_count += 1;
                        }
                    }
                    built
                        .row(
                            terms,
                            row::Range::Equal(1 - neg_count),
                            core_row::Origin::Model(core_row::Tag::new(row_idx)),
                        )
                        .unwrap();
                    exactly_one_rows.push((row_idx as usize, spec));
                    row_idx += 1;
                }

                // 3. Add variable-bound rows (both binary-to-binary implication chains and binary-to-integer).
                let vub_rows = 3 + rng.range(5);
                let total_cols = binaries + integers.len();
                for _ in 0..vub_rows {
                    let y = rng.range(binaries);
                    let mut x = rng.range(total_cols);
                    if x == y {
                        x = (y + 1) % total_cols;
                    }
                    let x_upper = if x < binaries {
                        1
                    } else {
                        integers.get(x - binaries).unwrap().1
                    };
                    let coeff_x = 1 + rng.range(3) as i64;
                    let bound_at_zero = rng.range((x_upper + 1) as usize) as i64;
                    let mut bound_at_one = rng.range((x_upper + 1) as usize) as i64;
                    if bound_at_one == bound_at_zero {
                        bound_at_one = if bound_at_zero == 0 { 1 } else { 0 };
                    }
                    let u = bound_at_one - bound_at_zero;
                    let mut terms = vec![
                        (core_column::Id::new(x as u32), coeff_x),
                        (core_column::Id::new(y as u32), -coeff_x * u),
                    ];
                    terms.sort_by_key(|(col, _)| col.slot());
                    let range = if rng.bit() {
                        row::Range::AtMost(coeff_x * bound_at_zero)
                    } else {
                        row::Range::AtLeast(coeff_x * bound_at_zero)
                    };
                    built
                        .row(
                            terms,
                            range,
                            core_row::Origin::Model(core_row::Tag::new(row_idx)),
                        )
                        .unwrap();
                    row_idx += 1;
                }

                let objective = built
                    .objective(
                        (0..total_cols)
                            .map(|slot| (core_column::Id::new(slot as u32), 1))
                            .collect(),
                    )
                    .unwrap();
                built
                    .level(level::Level::new(
                        objective,
                        0,
                        Some(1),
                        level::Rule::Exact,
                        None,
                        level::Position::Last,
                    ))
                    .unwrap();

                Drawn {
                    problem: built.build(),
                    binaries,
                    integers,
                    exactly_one_rows,
                }
            }

            fn build_store_with_exactly_one(
                lp: &lp::NodeLp,
                boxes: &boxes::Boxes,
                drawn: &Drawn,
            ) -> store::Store {
                let base = store::Pass::new(lp.formulation().problem(), boxes).run();
                let mut cliques = base.cliques().to_vec();
                for (row_slot, spec) in &drawn.exactly_one_rows {
                    let row_id = core_row::Id::new(*row_slot as u32);
                    let Some(range) = boxes.problem_row(row_id) else {
                        continue;
                    };
                    let members: Vec<literal::Literal> = spec
                        .iter()
                        .map(|&(col_slot, positive)| {
                            let col = lp
                                .formulation()
                                .column(core_column::Id::new(col_slot as u32))
                                .unwrap();
                            let pol = match positive {
                                true => literal::Polarity::Positive,
                                false => literal::Polarity::Negative,
                            };
                            literal::Literal::new(col, pol)
                        })
                        .collect();
                    cliques.push(clique::Clique::new(
                        members,
                        clique::Kind::ExactlyOne,
                        support::Support::new(row_id, bound::Side::Lower, range.lower()),
                        boxes.validity(),
                    ));
                }

                store::Store::new(cliques, base.implications().to_vec(), base.read())
            }

            fn full_implication_fixpoint(
                store: &store::Store,
                start: domain::Domain,
            ) -> Option<domain::Domain> {
                let prop = implication::Propagator::new(store, level::Id::new(0), u64::MAX);
                let mut current = start;
                loop {
                    match prop.run(current) {
                        store::Deduced::Empty { .. } => return None,
                        store::Deduced::Tightened {
                            domain, readings, ..
                        } => {
                            if readings.is_empty() {
                                return Some(domain);
                            }
                            current = domain;
                        }
                    }
                }
            }

            fn full_clique_fixpoint(
                store: &store::Store,
                start: domain::Domain,
            ) -> Option<domain::Domain> {
                let prop = clique::Propagator::new(store, level::Id::new(0), u64::MAX);
                let mut current = start;
                loop {
                    match prop.run(current) {
                        store::Deduced::Empty { .. } => return None,
                        store::Deduced::Tightened {
                            domain, readings, ..
                        } => {
                            if readings.is_empty() {
                                return Some(domain);
                            }
                            current = domain;
                        }
                    }
                }
            }

            fn verify_readings_replay(
                lp: &lp::NodeLp,
                store: &store::Store,
                start: &domain::Domain,
                readings: &[store::Reading],
            ) {
                let formulation = lp.formulation();
                let mut current: Vec<(i64, i64)> = start
                    .boxes()
                    .iter()
                    .map(|interval| (interval.lower(), interval.upper()))
                    .collect();
                for reading in readings {
                    let expansion = store.expand(reading.reason()).unwrap();
                    for bound_change in reading.changes() {
                        let replayed = expansion.rows().iter().any(|row_side| {
                            row_side.gives(
                                formulation.problem(),
                                formulation.map(),
                                &current,
                                *bound_change,
                            ) == Some(true)
                        });
                        assert!(
                            replayed,
                            "reading {reading:?} failed to replay over {current:?}"
                        );
                    }
                    for bound_change in reading.changes() {
                        let slot = bound_change.column().slot();
                        let (lo, hi) = *current.get(slot).unwrap();
                        let narrowed = domain::Interval::new(lo, hi).narrowed(bound_change);
                        *current.get_mut(slot).unwrap() = (narrowed.lower(), narrowed.upper());
                    }
                }
            }

            fn apply_random_fixings(
                lp: &lp::NodeLp,
                base: &domain::Domain,
                binaries: usize,
                count: usize,
                rng: &mut Rng,
            ) -> (domain::Domain, Vec<column::Id>) {
                let mut domain = base.clone();
                let mut changed = Vec::new();
                for _ in 0..count {
                    let slot = rng.range(binaries);
                    let col = lp
                        .formulation()
                        .column(core_column::Id::new(slot as u32))
                        .unwrap();
                    let interval = domain.of(col).unwrap();
                    if interval.fixed() {
                        continue;
                    }
                    let val = i64::from(rng.bit());
                    let fix = match val {
                        0 => change::Change::new(col, bound::Side::Upper, 0),
                        _ => change::Change::new(col, bound::Side::Lower, 1),
                    };
                    domain = domain.with(&[fix]);
                    changed.push(col);
                }

                (domain, changed)
            }

            #[test]
            fn csr_adjacency_matches_linear_scan_and_updates_across_scoped() {
                let drawn = draw_problem(42, 8, 2);
                let (mut lp, base_boxes) = super::read(drawn.problem.clone());
                let base_store = build_store_with_exactly_one(&lp, &base_boxes, &drawn);

                let check_store = |store: &store::Store, lp: &lp::NodeLp| {
                    let total_cols = lp.formulation().map().columns().count();
                    for slot in 0..total_cols {
                        let col = lp
                            .formulation()
                            .column(core_column::Id::new(slot as u32))
                            .unwrap();
                        let expected_imps: Vec<usize> = store
                            .implications()
                            .iter()
                            .enumerate()
                            .filter_map(|(idx, rec)| (rec.antecedent() == col).then_some(idx))
                            .collect();
                        assert_eq!(store.implications_of(col), expected_imps.as_slice());

                        let expected_clqs: Vec<usize> = store
                            .cliques()
                            .iter()
                            .enumerate()
                            .filter_map(|(idx, rec)| {
                                rec.members()
                                    .iter()
                                    .any(|m| m.column() == col)
                                    .then_some(idx)
                            })
                            .collect();
                        assert_eq!(store.cliques_of(col), expected_clqs.as_slice());
                    }
                };

                check_store(&base_store, &lp);

                // Fix one binary at level scope and build a scoped store; adjacency must stay exact.
                let col0 = lp.formulation().column(core_column::Id::new(0)).unwrap();
                lp.tighten(
                    &[change::Change::new(col0, bound::Side::Lower, 1)],
                    trail::Reason::Cap(level::Id::new(0)),
                    0,
                )
                .unwrap();
                let root_boxes = boxes::Boxes::read(&lp, &[super::at_level(0)]).unwrap();
                let level_store = store::Pass::new(lp.formulation().problem(), &root_boxes).run();
                let scoped = base_store.scoped(level_store, root_boxes);
                check_store(&scoped, &lp);
            }

            #[test]
            fn differential_1000_seeds_incremental_matches_full_fixpoint_and_replays() {
                const SEEDS: u64 = 1000;
                let mut imp_readings = 0_u64;
                let mut clq_readings = 0_u64;
                let mut imp_conflicts = 0_u64;
                let mut clq_conflicts = 0_u64;
                let mut multi_step_chains = 0_u64;

                for seed in 0..SEEDS {
                    let drawn = draw_problem(seed, 10, 3);
                    let (lp, base_boxes) = super::read(drawn.problem.clone());
                    let store = build_store_with_exactly_one(&lp, &base_boxes, &drawn);
                    let root_domain = domain::Domain::new(base_boxes.columns().to_vec());
                    let mut rng = Rng::new(seed ^ 0xA5A5_5A5A);

                    // 1. Verify `run_changed(root, None)` matches full fixpoint `run` on both propagators.
                    let (parent_seed_dom, _) = apply_random_fixings(
                        &lp,
                        &root_domain,
                        drawn.binaries,
                        1 + rng.range(2),
                        &mut rng,
                    );

                    // Implications: full vs `run_changed(_, None)` vs parent->child incremental `run_changed(_, Some(&delta))`.
                    let imp_prop =
                        implication::Propagator::new(&store, level::Id::new(0), u64::MAX);
                    let imp_full_parent =
                        full_implication_fixpoint(&store, parent_seed_dom.clone());
                    let imp_none_parent = imp_prop.run_changed(parent_seed_dom.clone(), None);
                    verify_readings_replay(
                        &lp,
                        &store,
                        &parent_seed_dom,
                        imp_none_parent.readings(),
                    );
                    match (&imp_full_parent, &imp_none_parent) {
                        (None, store::Deduced::Empty { .. }) => imp_conflicts += 1,
                        (
                            Some(exp),
                            store::Deduced::Tightened {
                                domain, readings, ..
                            },
                        ) => {
                            assert_eq!(domain, exp, "seed {seed} imp None mismatch");
                            imp_readings += readings.len() as u64;
                            if readings.len() >= 2 {
                                multi_step_chains += 1;
                            }
                        }
                        other => panic!("seed {seed} imp None verdict mismatch: {other:?}"),
                    }
                    if let Some(parent_fp) = imp_full_parent {
                        let (child, delta) = apply_random_fixings(
                            &lp,
                            &parent_fp,
                            drawn.binaries,
                            1 + rng.range(3),
                            &mut rng,
                        );
                        let exp_child = full_implication_fixpoint(&store, child.clone());
                        let inc_child = imp_prop.run_changed(child.clone(), Some(&delta));
                        verify_readings_replay(&lp, &store, &child, inc_child.readings());
                        match (&exp_child, &inc_child) {
                            (None, store::Deduced::Empty { .. }) => imp_conflicts += 1,
                            (
                                Some(exp),
                                store::Deduced::Tightened {
                                    domain, readings, ..
                                },
                            ) => {
                                assert_eq!(domain, exp, "seed {seed} imp incremental mismatch");
                                imp_readings += readings.len() as u64;
                            }
                            other => {
                                panic!("seed {seed} imp incremental verdict mismatch: {other:?}")
                            }
                        }
                    }

                    // Cliques: full vs `run_changed(_, None)` vs parent->child incremental `run_changed(_, Some(&delta))`.
                    let clq_prop = clique::Propagator::new(&store, level::Id::new(0), u64::MAX);
                    let clq_full_parent = full_clique_fixpoint(&store, parent_seed_dom.clone());
                    let clq_none_parent = clq_prop.run_changed(parent_seed_dom.clone(), None);
                    verify_readings_replay(
                        &lp,
                        &store,
                        &parent_seed_dom,
                        clq_none_parent.readings(),
                    );
                    match (&clq_full_parent, &clq_none_parent) {
                        (None, store::Deduced::Empty { .. }) => clq_conflicts += 1,
                        (
                            Some(exp),
                            store::Deduced::Tightened {
                                domain, readings, ..
                            },
                        ) => {
                            assert_eq!(domain, exp, "seed {seed} clq None mismatch");
                            clq_readings += readings.len() as u64;
                            if readings.len() >= 2 {
                                multi_step_chains += 1;
                            }
                        }
                        other => panic!("seed {seed} clq None verdict mismatch: {other:?}"),
                    }
                    if let Some(parent_fp) = clq_full_parent {
                        let (child, delta) = apply_random_fixings(
                            &lp,
                            &parent_fp,
                            drawn.binaries,
                            1 + rng.range(3),
                            &mut rng,
                        );
                        let exp_child = full_clique_fixpoint(&store, child.clone());
                        let inc_child = clq_prop.run_changed(child.clone(), Some(&delta));
                        verify_readings_replay(&lp, &store, &child, inc_child.readings());
                        match (&exp_child, &inc_child) {
                            (None, store::Deduced::Empty { .. }) => clq_conflicts += 1,
                            (
                                Some(exp),
                                store::Deduced::Tightened {
                                    domain, readings, ..
                                },
                            ) => {
                                assert_eq!(domain, exp, "seed {seed} clq incremental mismatch");
                                clq_readings += readings.len() as u64;
                            }
                            other => {
                                panic!("seed {seed} clq incremental verdict mismatch: {other:?}")
                            }
                        }
                    }
                }

                assert!(imp_readings > 200, "imp_readings={imp_readings}");
                assert!(clq_readings > 200, "clq_readings={clq_readings}");
                assert!(imp_conflicts > 10, "imp_conflicts={imp_conflicts}");
                assert!(clq_conflicts > 10, "clq_conflicts={clq_conflicts}");
                assert!(
                    multi_step_chains > 50,
                    "multi_step_chains={multi_step_chains}"
                );
            }

            #[test]
            fn brute_force_500_seeds_never_prunes_any_feasible_integer_point() {
                const SEEDS: u64 = 500;
                let mut feasible_checked = 0_u64;
                let mut pruned_empty = 0_u64;

                for seed in 0..SEEDS {
                    let drawn = draw_problem(seed + 10_000, 8, 1);
                    let (lp, base_boxes) = super::read(drawn.problem.clone());
                    let store = build_store_with_exactly_one(&lp, &base_boxes, &drawn);
                    let root_domain = domain::Domain::new(base_boxes.columns().to_vec());

                    // Enumerate all feasible integer points of `drawn.problem`.
                    let total_cols = drawn.binaries + drawn.integers.len();
                    let mut points = vec![Vec::with_capacity(total_cols)];
                    for slot in 0..total_cols {
                        let (lo, hi) = if slot < drawn.binaries {
                            (0_i64, 1_i64)
                        } else {
                            *drawn.integers.get(slot - drawn.binaries).unwrap()
                        };
                        let mut next = Vec::with_capacity(points.len() * ((hi - lo + 1) as usize));
                        for pt in &points {
                            for v in lo..=hi {
                                let mut p = pt.clone();
                                p.push(v);
                                next.push(p);
                            }
                        }
                        points = next;
                    }
                    let feasible: Vec<Vec<i64>> = points
                        .into_iter()
                        .filter(|pt| {
                            drawn.problem.rows().iter().all(|(_, listed)| {
                                let lhs: i128 = listed
                                    .terms()
                                    .iter()
                                    .map(|(c, a)| {
                                        i128::from(*a) * i128::from(*pt.get(c.slot()).unwrap())
                                    })
                                    .sum();
                                match listed.range() {
                                    row::Range::AtMost(u) => lhs <= i128::from(u),
                                    row::Range::AtLeast(l) => lhs >= i128::from(l),
                                    row::Range::Equal(e) => lhs == i128::from(e),
                                    row::Range::Between(b) => {
                                        i128::from(b.lower()) <= lhs && lhs <= i128::from(b.upper())
                                    }
                                }
                            })
                        })
                        .collect();

                    let mut rng = Rng::new(seed ^ 0x5555_AAAA);
                    for fix_count in [1_usize, 2] {
                        let (node_dom, delta) = apply_random_fixings(
                            &lp,
                            &root_domain,
                            drawn.binaries,
                            fix_count,
                            &mut rng,
                        );

                        let surviving: Vec<&Vec<i64>> = feasible
                            .iter()
                            .filter(|pt| {
                                (0..total_cols).all(|slot| {
                                    let col = lp
                                        .formulation()
                                        .column(core_column::Id::new(slot as u32))
                                        .unwrap();
                                    let interval = node_dom.of(col).unwrap();
                                    let val = *pt.get(slot).unwrap();
                                    interval.lower() <= val && val <= interval.upper()
                                })
                            })
                            .collect();

                        let imp_out =
                            implication::Propagator::new(&store, level::Id::new(0), u64::MAX)
                                .run_changed(node_dom.clone(), Some(&delta));
                        let clq_out = clique::Propagator::new(&store, level::Id::new(0), u64::MAX)
                            .run_changed(node_dom.clone(), Some(&delta));

                        for deduced in [imp_out, clq_out] {
                            match deduced {
                                store::Deduced::Empty { .. } => {
                                    assert!(
                                        surviving.is_empty(),
                                        "seed {seed}: pruned feasible point {:?}",
                                        surviving.first()
                                    );
                                    pruned_empty += 1;
                                }
                                store::Deduced::Tightened { domain, .. } => {
                                    for pt in &surviving {
                                        feasible_checked += 1;
                                        for (slot, &val) in pt.iter().enumerate() {
                                            let col = lp
                                                .formulation()
                                                .column(core_column::Id::new(slot as u32))
                                                .unwrap();
                                            let interval = domain.of(col).unwrap();
                                            assert!(
                                                interval.lower() <= val && val <= interval.upper(),
                                                "seed {seed}: feasible point {pt:?} outside col {slot} {interval:?}"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                assert!(
                    feasible_checked > 500,
                    "feasible_checked={feasible_checked}"
                );
                assert!(pruned_empty > 20, "pruned_empty={pruned_empty}");
            }
        }

        mod brute {
            use milp_simplex::{bound, row};

            use crate::lp::structure::store;
            use crate::lp::{change, domain};
            use crate::testing::mixed;
            const SEEDS: u64 = 2000;

            // Every point of a mixed program's boxes that meets its rows, in halves: integer columns at
            // whole values, continuous ones at every half between their bounds.
            fn points(mixed: &mixed::Mixed) -> Vec<Vec<i64>> {
                let integers = mixed.assignments();
                let halves =
                    mixed
                        .continuous
                        .iter()
                        .fold(vec![Vec::new()], |points, (lower, upper)| {
                            points
                                .iter()
                                .flat_map(|point: &Vec<i64>| {
                                    (2 * lower..=2 * upper).map(move |value| {
                                        let mut longer = point.clone();
                                        longer.push(value);
                                        longer
                                    })
                                })
                                .collect()
                        });

                integers
                    .iter()
                    .flat_map(|integers| {
                        halves.iter().map(move |halves| {
                            integers
                                .iter()
                                .map(|value| 2 * value)
                                .chain(halves.iter().copied())
                                .collect::<Vec<i64>>()
                        })
                    })
                    .filter(|point| {
                        mixed.rows.iter().all(|(terms, range)| {
                            let activity: i128 = terms
                                .iter()
                                .zip(point)
                                .map(|(a, x)| i128::from(*a) * i128::from(*x))
                                .sum();
                            match range {
                                row::Range::AtMost(upper) => activity <= 2 * i128::from(*upper),
                                row::Range::AtLeast(lower) => activity >= 2 * i128::from(*lower),
                                row::Range::Equal(value) => activity == 2 * i128::from(*value),
                                row::Range::Between(between) => {
                                    2 * i128::from(between.lower()) <= activity
                                        && activity <= 2 * i128::from(between.upper())
                                }
                            }
                        })
                    })
                    .collect()
            }

            // Whether a point in halves keeps a bound.
            fn keeps(point: &[i64], change: change::Change) -> bool {
                let value = *point.get(change.column().slot()).unwrap();
                match change.side() {
                    bound::Side::Lower => value >= 2 * change.value(),
                    bound::Side::Upper => value <= 2 * change.value(),
                }
            }

            // On tiny mixed programs, every record the pass stores holds at every point that meets the rows:
            // no point makes two members of a clique true, and no point with an implication's binary at a
            // value breaks the bound kept for that value. Every record re-derives from its own row side
            // read alone: a clique's member made true gives every other member false, and an implication's
            // binary fixed gives its bound. And every record holds where the boxes it read do.
            #[test]
            fn every_stored_record_holds_at_every_point_and_replays_from_its_row() {
                let (mut cliques, mut implications, mut pairs, mut bounds) =
                    (0_u64, 0_u64, 0_u64, 0_u64);
                let mut nonzeros = 0_u64;
                for seed in 0..SEEDS {
                    let mixed = mixed::Mixed::draw(seed);
                    let (lp, boxes) = super::read(mixed.problem().unwrap());
                    let formulation = lp.formulation();
                    let store = store::Pass::new(formulation.problem(), &boxes).run();
                    let points = points(&mixed);
                    let start: Vec<(i64, i64)> = boxes
                        .columns()
                        .iter()
                        .map(|interval| (interval.lower(), interval.upper()))
                        .collect();
                    let with = |change: change::Change| -> Vec<(i64, i64)> {
                        domain::Domain::new(
                            start
                                .iter()
                                .map(|(lower, upper)| domain::Interval::new(*lower, *upper))
                                .collect(),
                        )
                        .with(&[change])
                        .boxes()
                        .iter()
                        .map(|interval| (interval.lower(), interval.upper()))
                        .collect()
                    };

                    for clique in store.cliques() {
                        cliques += 1;
                        assert_eq!(clique.validity(), boxes.validity());
                        assert!(clique.members().len() >= 2, "seed {seed}: {clique:?}");
                        for point in &points {
                            let truths = clique
                                .members()
                                .iter()
                                .filter(|member| keeps(point, member.truth()))
                                .count();
                            assert!(truths <= 1, "seed {seed}: {clique:?} at {point:?}");
                        }
                        for member in clique.members() {
                            let fixed = with(member.truth());
                            for other in clique.members().iter().filter(|other| *other != member) {
                                pairs += 1;
                                assert_eq!(
                                    clique.support().gives(
                                        formulation.problem(),
                                        formulation.map(),
                                        &fixed,
                                        other.falsity()
                                    ),
                                    Some(true),
                                    "seed {seed}: {clique:?} with {member:?} true"
                                );
                            }
                        }
                    }
                    for record in store.implications() {
                        implications += 1;
                        assert_eq!(record.validity(), boxes.validity());
                        for value in [0, 1] {
                            let Some(bound) = record.consequent_at(value) else {
                                continue;
                            };
                            bounds += 1;
                            let trigger = change::Change::new(
                                record.antecedent(),
                                match value {
                                    0 => bound::Side::Upper,
                                    _ => bound::Side::Lower,
                                },
                                value,
                            );
                            for point in &points {
                                assert!(
                                    *point.get(record.antecedent().slot()).unwrap() != 2 * value
                                        || keeps(point, bound),
                                    "seed {seed}: {record:?} at {point:?}"
                                );
                            }
                            assert_eq!(
                                record.support().gives(
                                    formulation.problem(),
                                    formulation.map(),
                                    &with(trigger),
                                    bound
                                ),
                                Some(true),
                                "seed {seed}: {record:?} at {value}"
                            );
                        }
                    }
                    nonzeros += store.read();
                }

                assert!(cliques > SEEDS / 10, "{cliques} cliques");
                assert!(implications > SEEDS / 10, "{implications} implications");
                assert!(pairs > 0 && bounds > 0 && nonzeros > 0);
                println!(
                    "{cliques} cliques, {pairs} pairs, {implications} implications, {bounds} bounds"
                );
            }
        }

        mod free {
            use std::sync::Arc;

            use milp_simplex::{column as engine_column, row};

            use crate::lp::structure::{implication, store};
            use crate::lp::{self, boxes, domain, formulation};
            use crate::model::row as core_row;
            use crate::model::{builder, column, level};
            // x integer at least 0 with its upper side free, y binary, and x − 5y ≥ 0: y at one gives
            // x ≥ 5, a bound no box of x states a record against, since the engine holds x's free side at a
            // steering value. The store keeps no implication on x.
            #[test]
            fn a_column_with_a_free_side_gets_no_implication_record() {
                let mut built = builder::Builder::new();
                for (lower, upper) in [
                    (column::Side::Finite(0), column::Side::Free),
                    (column::Side::Finite(0), column::Side::Finite(1)),
                ] {
                    built
                        .sided(
                            column::Column::sided(lower, upper, column::Integrality::Integer)
                                .unwrap(),
                        )
                        .unwrap();
                }
                built
                    .row(
                        vec![(column::Id::new(0), 1), (column::Id::new(1), -5)],
                        row::Range::AtLeast(0),
                        core_row::Origin::Model(core_row::Tag::new(0)),
                    )
                    .unwrap();
                let objective = built.objective(vec![(column::Id::new(1), -1)]).unwrap();
                built
                    .level(level::Level::new(
                        objective,
                        0,
                        Some(1),
                        level::Rule::Exact,
                        None,
                        level::Position::Last,
                    ))
                    .unwrap();
                let lp = lp::NodeLp::new(
                    formulation::Formulation::sided(Arc::new(built.build())).unwrap(),
                );
                let boxes = boxes::Boxes::read(&lp, &[]).unwrap();

                let store = store::Pass::new(lp.formulation().problem(), &boxes).run();
                assert!(store.implications().is_empty());
            }

            // The same record made over a boxed x in [0, 10], read at a node whose x is held in [0, 1] with
            // its upper side only steering: y at one gives x ≥ 5, past that steering side, so the sweep skips
            // the reading and closes nothing. With the upper side a bound the same reading leaves no point.
            #[test]
            fn a_bound_past_a_steering_side_is_skipped_never_read_as_empty() {
                let (lp, boxes) = super::read(super::problem(
                    &vec![(0, 10, super::INTEGER), super::BINARY],
                    &vec![(vec![1, -5], row::Range::AtLeast(0))],
                ));
                let store = store::Pass::new(lp.formulation().problem(), &boxes).run();
                assert_eq!(store.implications().len(), 1);
                let x = super::column(&lp, 0);
                let y = super::column(&lp, 1);
                let held = vec![domain::Interval::new(0, 1), domain::Interval::new(1, 1)];
                let mut steers = vec![engine_column::Steering::NONE; 2];
                if let Some(free) = steers.get_mut(x.slot()) {
                    free.upper = true;
                }
                let run = |domain: domain::Domain| {
                    implication::Propagator::new(&store, level::Id::new(0), u64::MAX).run(domain)
                };

                let store::Deduced::Tightened {
                    domain, readings, ..
                } = run(domain::Domain::steered(held.clone(), steers))
                else {
                    panic!("a bound past a steering side closes nothing");
                };
                assert!(readings.is_empty());
                assert_eq!(domain.of(x), Some(domain::Interval::new(0, 1)));
                assert_eq!(domain.of(y), Some(domain::Interval::new(1, 1)));

                assert!(matches!(
                    run(domain::Domain::new(held)),
                    store::Deduced::Empty { .. }
                ));
            }
        }

        mod named {
            use milp_simplex::{bound, row};

            use crate::lp::structure::{clique, implication, store, support};
            use crate::lp::{self, boxes, change, domain, trail};
            use crate::model::level;
            use crate::model::row as core_row;

            fn first() -> level::Id {
                level::Id::new(0)
            }

            fn stored(
                columns: &super::Columns,
                rows: &super::Rows,
            ) -> (lp::NodeLp, boxes::Boxes, store::Store) {
                let (lp, boxes) = super::read(super::problem(columns, rows));
                let store = store::Pass::new(lp.formulation().problem(), &boxes).run();

                (lp, boxes, store)
            }

            // The boxes a level's root reads as a node's, with the bounds given on top.
            fn node(boxes: &boxes::Boxes, changes: &[change::Change]) -> domain::Domain {
                domain::Domain::new(boxes.columns().to_vec()).with(changes)
            }

            fn upper(lp: &lp::NodeLp, slot: u32, value: i64) -> change::Change {
                change::Change::new(super::column(lp, slot), bound::Side::Upper, value)
            }

            fn lower(lp: &lp::NodeLp, slot: u32, value: i64) -> change::Change {
                change::Change::new(super::column(lp, slot), bound::Side::Lower, value)
            }

            // A knapsack row's three heaviest columns conflict pairwise: one made true makes the other two
            // false with the clique as the reason and the true member as what it read; two made true leave
            // no point; with none true nothing is read off.
            #[test]
            fn a_true_member_makes_the_others_false_and_two_leave_no_point() {
                let (lp, boxes, store) = stored(
                    &vec![super::BINARY; 4],
                    &vec![(vec![3, 3, 2, 1], row::Range::AtMost(4))],
                );
                let members = vec![
                    super::positive(&lp, 0),
                    super::positive(&lp, 1),
                    super::positive(&lp, 2),
                ];
                assert_eq!(store.cliques().len(), 1);
                assert_eq!(
                    store.cliques().first().unwrap().members(),
                    members.as_slice()
                );
                assert_eq!(
                    store.cliques().first().unwrap().kind(),
                    clique::Kind::AtMostOne
                );
                assert_eq!(
                    store.cliques().first().unwrap().support(),
                    support::Support::new(core_row::Id::new(0), bound::Side::Upper, 4)
                );
                let run = |changes: &[change::Change]| {
                    clique::Propagator::new(&store, first(), u64::MAX).run(node(&boxes, changes))
                };
                let at = trail::Reason::Clique(trail::CliqueRef::new(0));

                let store::Deduced::Tightened {
                    domain,
                    readings,
                    touched,
                } = run(&[lower(&lp, 1, 1)])
                else {
                    panic!("one true member leaves a point");
                };
                assert_eq!(touched, 3);
                assert_eq!(readings.len(), 1);
                assert_eq!(readings.first().unwrap().reason(), at);
                assert_eq!(
                    readings.first().unwrap().changes(),
                    [upper(&lp, 0, 0), upper(&lp, 2, 0)]
                );
                assert_eq!(readings.first().unwrap().triggers(), [lower(&lp, 1, 1)]);
                assert_eq!(
                    domain.of(super::column(&lp, 0)),
                    Some(domain::Interval::new(0, 0))
                );
                assert_eq!(
                    domain.of(super::column(&lp, 3)),
                    Some(domain::Interval::new(0, 1))
                );

                assert!(matches!(
                    run(&[lower(&lp, 0, 1), lower(&lp, 2, 1)]),
                    store::Deduced::Empty { reason, .. } if reason == at
                ));
                assert!(matches!(
                    run(&[upper(&lp, 0, 0)]),
                    store::Deduced::Tightened { readings, .. } if readings.is_empty()
                ));
                // A member already false is not fixed again.
                let store::Deduced::Tightened { readings, .. } =
                    run(&[lower(&lp, 1, 1), upper(&lp, 0, 0)])
                else {
                    panic!("one true member leaves a point");
                };
                assert_eq!(readings.first().unwrap().changes(), [upper(&lp, 2, 0)]);
            }

            // A column with a negative coefficient enters its row's clique complemented: the complement is
            // true when the column sits at zero, and made false by a lower bound of one.
            #[test]
            fn a_complemented_member_is_true_at_zero() {
                let (lp, boxes, store) = stored(
                    &vec![super::BINARY; 2],
                    &vec![(vec![1, -1], row::Range::AtMost(0))],
                );
                assert_eq!(
                    store.cliques().first().unwrap().members(),
                    [super::positive(&lp, 0), super::negative(&lp, 1)]
                );

                let deduced = clique::Propagator::new(&store, first(), u64::MAX)
                    .run(node(&boxes, &[upper(&lp, 1, 0)]));
                assert_eq!(
                    deduced.readings().first().unwrap().changes(),
                    [upper(&lp, 0, 0)]
                );
                assert_eq!(
                    deduced.readings().first().unwrap().triggers(),
                    [upper(&lp, 1, 0)]
                );
                let deduced = clique::Propagator::new(&store, first(), u64::MAX)
                    .run(node(&boxes, &[lower(&lp, 0, 1)]));
                assert_eq!(
                    deduced.readings().first().unwrap().changes(),
                    [lower(&lp, 1, 1)]
                );
            }

            // A clique with exactly one true member: all but one false makes the last true, reading every
            // false member; none left with none true leaves no point; one true makes the others false.
            #[test]
            fn the_last_open_member_of_an_exactly_one_clique_is_true() {
                let (lp, boxes) = super::read(super::problem(
                    &vec![super::BINARY; 3],
                    &vec![(vec![1, 1, 1], row::Range::Equal(1))],
                ));
                let members = vec![
                    super::positive(&lp, 0),
                    super::positive(&lp, 1),
                    super::positive(&lp, 2),
                ];
                let store = store::Store::new(
                    vec![clique::Clique::new(
                        members,
                        clique::Kind::ExactlyOne,
                        support::Support::new(core_row::Id::new(0), bound::Side::Lower, 1),
                        boxes.validity(),
                    )],
                    Vec::new(),
                    0,
                );
                let run = |changes: &[change::Change]| {
                    clique::Propagator::new(&store, first(), u64::MAX).run(node(&boxes, changes))
                };

                let deduced = run(&[upper(&lp, 0, 0), upper(&lp, 2, 0)]);
                assert_eq!(
                    deduced.readings().first().unwrap().changes(),
                    [lower(&lp, 1, 1)]
                );
                assert_eq!(
                    deduced.readings().first().unwrap().triggers(),
                    [upper(&lp, 0, 0), upper(&lp, 2, 0)]
                );
                // The row's lower side, read alone over those boxes, gives the same bound.
                let fixed: Vec<(i64, i64)> = node(&boxes, &[upper(&lp, 0, 0), upper(&lp, 2, 0)])
                    .boxes()
                    .iter()
                    .map(|interval| (interval.lower(), interval.upper()))
                    .collect();
                assert_eq!(
                    store.cliques().first().unwrap().support().gives(
                        lp.formulation().problem(),
                        lp.formulation().map(),
                        &fixed,
                        lower(&lp, 1, 1)
                    ),
                    Some(true)
                );
                assert!(matches!(
                    run(&[upper(&lp, 0, 0), upper(&lp, 1, 0), upper(&lp, 2, 0)]),
                    store::Deduced::Empty { .. }
                ));
                let deduced = run(&[lower(&lp, 2, 1)]);
                assert_eq!(
                    deduced.readings().first().unwrap().changes(),
                    [upper(&lp, 0, 0), upper(&lp, 1, 0)]
                );
                assert!(run(&[upper(&lp, 0, 0)]).readings().is_empty());
            }

            // `y1 + y2 + x = 1` with x continuous in [0, 1], and with x an integer in [0, 2]: the two
            // binaries conflict, at most one of them is true, and nothing says one of them is; the row
            // `a + a' + b = 1` over three binaries gives the clique of all three, of every level.
            #[test]
            fn an_equality_with_another_column_gives_at_most_one() {
                for other in [(0, 1, super::CONTINUOUS), (0, 2, super::INTEGER)] {
                    let (lp, _, store) = stored(
                        &vec![super::BINARY, super::BINARY, other],
                        &vec![(vec![1, 1, 1], row::Range::Equal(1))],
                    );
                    assert_eq!(store.cliques().len(), 1, "{other:?}");
                    assert_eq!(
                        store.cliques().first().unwrap().members(),
                        [super::positive(&lp, 0), super::positive(&lp, 1)]
                    );
                    assert_eq!(
                        store.cliques().first().unwrap().kind(),
                        clique::Kind::AtMostOne
                    );
                }

                let (lp, boxes, store) = stored(
                    &vec![super::BINARY; 3],
                    &vec![(vec![1, 1, 1], row::Range::Equal(1))],
                );
                assert_eq!(store.cliques().len(), 1);
                assert_eq!(
                    store.cliques().first().unwrap().members(),
                    [
                        super::positive(&lp, 0),
                        super::positive(&lp, 1),
                        super::positive(&lp, 2),
                    ]
                );
                assert_eq!(
                    store.cliques().first().unwrap().kind(),
                    clique::Kind::AtMostOne
                );
                assert_eq!(
                    store.cliques().first().unwrap().validity(),
                    boxes.validity()
                );
            }

            // Two-column rows over a binary: `x − 5y ≤ 0` holds x at zero with y, `x − 3y ≥ 0` lifts x to
            // three with y at one, each with the implication as the reason and y's bound as what it read; a
            // bound the node's box cannot keep leaves no point. A continuous column's bound rounds outwards,
            // an integer one's inwards. A column no binary touches has no record.
            #[test]
            fn a_fixed_binary_gives_the_bounds_its_rows_state() {
                let (lp, boxes, store) = stored(
                    &vec![
                        super::BINARY,
                        (0, 5, super::INTEGER),
                        (0, 10, super::INTEGER),
                    ],
                    &vec![
                        (vec![-5, 1, 0], row::Range::AtMost(0)),
                        (vec![-3, 1, 0], row::Range::AtLeast(0)),
                    ],
                );
                assert_eq!(store.implications().len(), 2);
                assert!(
                    store
                        .implications()
                        .iter()
                        .all(|record| record.antecedent() == super::column(&lp, 0))
                );
                assert_eq!(
                    store.implications().first().unwrap().consequent_at(0),
                    Some(upper(&lp, 1, 0))
                );
                assert_eq!(store.implications().first().unwrap().consequent_at(1), None);
                assert_eq!(
                    store.implications().get(1).unwrap().consequent_at(1),
                    Some(lower(&lp, 1, 3))
                );
                assert_eq!(
                    store.implications().get(1).unwrap().support(),
                    support::Support::new(core_row::Id::new(1), bound::Side::Lower, 0)
                );
                let run = |changes: &[change::Change], cap: u64| {
                    implication::Propagator::new(&store, first(), cap).run(node(&boxes, changes))
                };

                let deduced = run(&[upper(&lp, 0, 0)], u64::MAX);
                assert_eq!(deduced.readings().len(), 1);
                assert_eq!(
                    deduced.readings().first().unwrap().reason(),
                    trail::Reason::Implication(trail::ImplicationRef::new(0))
                );
                assert_eq!(
                    deduced.readings().first().unwrap().changes(),
                    [upper(&lp, 1, 0)]
                );
                assert_eq!(
                    deduced.readings().first().unwrap().triggers(),
                    [upper(&lp, 0, 0)]
                );
                let deduced = run(&[lower(&lp, 0, 1)], u64::MAX);
                assert_eq!(
                    deduced.readings().first().unwrap().reason(),
                    trail::Reason::Implication(trail::ImplicationRef::new(1))
                );
                assert_eq!(
                    deduced.readings().first().unwrap().changes(),
                    [lower(&lp, 1, 3)]
                );
                assert_eq!(
                    deduced.readings().first().unwrap().triggers(),
                    [lower(&lp, 0, 1)]
                );
                assert!(matches!(
                    run(&[lower(&lp, 0, 1), upper(&lp, 1, 2)], u64::MAX),
                    store::Deduced::Empty { reason, .. }
                        if reason == trail::Reason::Implication(trail::ImplicationRef::new(1))
                ));
                // With the binary open nothing is read off, and a sweep capped at nothing reads nothing.
                assert!(run(&[], u64::MAX).readings().is_empty());
                assert_eq!(run(&[], u64::MAX).touched(), 2);
                assert_eq!(run(&[upper(&lp, 0, 0)], 0).touched(), 0);
                assert!(run(&[upper(&lp, 0, 0)], 0).readings().is_empty());

                for (kind, to) in [(super::CONTINUOUS, 3), (super::INTEGER, 2)] {
                    let (lp, _, store) = stored(
                        &vec![super::BINARY, (0, 9, kind)],
                        &vec![(vec![-5, 2], row::Range::AtMost(0))],
                    );
                    assert_eq!(
                        store.implications().first().unwrap().consequent_at(1),
                        Some(upper(&lp, 1, to)),
                        "{kind:?}"
                    );
                    assert_eq!(
                        store.implications().first().unwrap().consequent_at(0),
                        Some(upper(&lp, 1, 0))
                    );
                }
            }
        }

        mod scoped {
            use milp_simplex::{bound, row};

            use crate::lp::structure::store;
            use crate::lp::{boxes, change, trail};
            use crate::model::row as core_row;
            use crate::space::{node, validity};

            // A level's own pass reads its root boxes: a record the pass of every level already states is
            // not kept twice and stays of every level; a record only the level's boxes give comes after
            // them and holds at that level alone. No record of every level reads a bound of the level's.
            #[test]
            fn a_record_that_read_the_levels_boxes_is_the_levels() {
                // Fixing the fourth column at one leaves the row room for one of the first three.
                let (mut lp, boxes) = super::read(super::problem(
                    &vec![super::BINARY; 4],
                    &vec![(vec![2, 2, 1, 1], row::Range::AtMost(3))],
                ));
                let every = store::Pass::new(lp.formulation().problem(), &boxes).run();
                assert_eq!(every.cliques().len(), 1);
                assert_eq!(
                    every.cliques().first().unwrap().members(),
                    [super::positive(&lp, 0), super::positive(&lp, 1)]
                );

                let fixed = change::Change::new(super::column(&lp, 3), bound::Side::Lower, 1);
                lp.tighten(&[fixed], trail::Reason::Fixing(trail::FixingRef::new(0)), 0)
                    .unwrap();
                let root = boxes::Boxes::read(&lp, &[super::at_level(0)]).unwrap();
                let level = store::Pass::new(lp.formulation().problem(), &root).run();
                assert!(
                    level
                        .cliques()
                        .iter()
                        .all(|clique| clique.validity() == super::at_level(0))
                );
                let store = every.clone().scoped(level, root.clone());

                assert_eq!(store.cliques().len(), 2);
                assert_eq!(
                    store.cliques().first().unwrap(),
                    every.cliques().first().unwrap()
                );
                assert_eq!(
                    store.cliques().first().unwrap().validity(),
                    boxes.validity()
                );
                assert_eq!(
                    store.cliques().get(1).unwrap().members(),
                    [
                        super::positive(&lp, 0),
                        super::positive(&lp, 1),
                        super::positive(&lp, 2),
                    ]
                );
                assert_eq!(
                    store.cliques().get(1).unwrap().validity(),
                    super::at_level(0)
                );
                assert_eq!(
                    store.cliques().get(1).unwrap().validity().reach(),
                    validity::Reach::Level(crate::model::level::Id::new(0))
                );
                // The same boxes read twice add nothing.
                let again = store::Pass::new(lp.formulation().problem(), &boxes).run();
                let twice = every.clone().scoped(again, boxes.clone());
                assert_eq!(twice.cliques(), every.cliques());

                // A reason that names a record leads to its row side and where the record holds; any other
                // reason, or a record that is not there, leads nowhere.
                let first = trail::Reason::Clique(trail::CliqueRef::new(0));
                let second = trail::Reason::Clique(trail::CliqueRef::new(1));
                let expansion = store.expand(second).unwrap();
                assert_eq!(expansion.rows().len(), 1);
                assert_eq!(
                    expansion.rows().first().unwrap().row(),
                    core_row::Id::new(0)
                );
                assert_eq!(expansion.rows().first().unwrap().side(), bound::Side::Upper);
                assert_eq!(expansion.validity(), super::at_level(0));
                assert_eq!(store.expand(first).unwrap().validity(), boxes.validity());
                assert_eq!(
                    store.expand(trail::Reason::Clique(trail::CliqueRef::new(2))),
                    None
                );
                assert_eq!(
                    store.expand(trail::Reason::Implication(trail::ImplicationRef::new(0))),
                    None
                );
                assert_eq!(store.expand(trail::Reason::Branch), None);
                assert_eq!(
                    store.expand(trail::Reason::Model(core_row::Id::new(0))),
                    None
                );

                // A reading is a bound of every level only from a record of every level that read bounds of
                // every level; one that read the level's root boxes is the level's.
                let truth = |slot: u32| {
                    change::Change::new(super::column(&lp, slot), bound::Side::Lower, 1)
                };
                let falsity = |slot: u32| {
                    change::Change::new(super::column(&lp, slot), bound::Side::Upper, 0)
                };
                let open = vec![(0, 1); 4];
                let based = vec![(1, 1), (0, 1), (0, 1), (0, 1)];
                let from_first = store::Reading::new(first, vec![falsity(1)], vec![truth(0)]);
                let from_second = store::Reading::new(second, vec![falsity(1)], vec![truth(0)]);
                let on_root = store::Reading::new(first, vec![falsity(1)], vec![truth(3)]);
                assert_eq!(store.global(&from_first, &open, &[]), None);
                assert_eq!(
                    store.global(&from_first, &based, &[]),
                    trail::GlobalReason::new(first, boxes.validity())
                );
                assert!(store.global(&from_first, &based, &[]).is_some());
                assert_eq!(store.global(&from_second, &based, &[]), None);
                assert_eq!(store.level(&from_first), None);
                assert_eq!(store.level(&on_root), Some(super::at_level(0)));
                assert_eq!(every.level(&on_root), None);
                assert_eq!(
                    store.level(&store::Reading::new(
                        second,
                        vec![falsity(1)],
                        vec![truth(3)]
                    )),
                    Some(super::at_level(0))
                );
            }

            // An integer column in [0, 5] the level narrows to [0, 1] is a binary there alone: the clique it
            // then sits in is the level's, while the implication its row states over the wider box is of
            // every level.
            #[test]
            fn a_column_the_level_narrows_to_a_binary_gives_records_of_the_level() {
                let (mut lp, boxes) = super::read(super::problem(
                    &vec![super::BINARY, (0, 5, super::INTEGER)],
                    &vec![(vec![1, 1], row::Range::AtMost(1))],
                ));
                let every = store::Pass::new(lp.formulation().problem(), &boxes).run();
                assert!(every.cliques().is_empty());
                assert_eq!(every.implications().len(), 1);
                assert_eq!(
                    every.implications().first().unwrap().antecedent(),
                    super::column(&lp, 0)
                );
                assert_eq!(
                    every.implications().first().unwrap().consequent_at(1),
                    Some(change::Change::new(
                        super::column(&lp, 1),
                        bound::Side::Upper,
                        0
                    ))
                );
                assert_eq!(
                    every.implications().first().unwrap().validity(),
                    boxes.validity()
                );

                lp.tighten(
                    &[change::Change::new(
                        super::column(&lp, 1),
                        bound::Side::Upper,
                        1,
                    )],
                    trail::Reason::Cap(crate::model::level::Id::new(0)),
                    0,
                )
                .unwrap();
                let root = boxes::Boxes::read(&lp, &[super::at_level(0)]).unwrap();
                let store = every.clone().scoped(
                    store::Pass::new(lp.formulation().problem(), &root).run(),
                    root,
                );

                assert_eq!(store.cliques().len(), 1);
                assert_eq!(
                    store.cliques().first().unwrap().validity(),
                    super::at_level(0)
                );
                assert_eq!(
                    store.implications().first().unwrap(),
                    every.implications().first().unwrap()
                );
                assert!(
                    store
                        .implications()
                        .iter()
                        .skip(1)
                        .all(|record| record.validity() == super::at_level(0))
                );
                assert!(store.implications().len() > 1);
            }

            // Only a validity of every level and the whole tree makes a reason for the rest of the solve.
            #[test]
            fn a_global_reason_is_of_every_level_and_the_whole_tree() {
                let every = crate::model::problem::MipProblem::default().validity();
                let below = validity::Validity::below(node::NodeId::new(
                    node::NodeId::epoch_of(crate::model::level::Id::new(0), 0),
                    3,
                ));

                let global = trail::GlobalReason::new(trail::Reason::Branch, every).unwrap();
                assert_eq!(global.validity(), every);
                assert_eq!(global.reason(), trail::Reason::Branch);
                assert_eq!(
                    trail::GlobalReason::new(trail::Reason::Branch, super::at_level(1)),
                    None
                );
                assert_eq!(trail::GlobalReason::new(trail::Reason::Branch, below), None);
                assert_eq!(
                    trail::GlobalReason::new(
                        trail::Reason::Branch,
                        super::at_level(1).join(below).unwrap()
                    ),
                    None
                );
            }
        }

        use std::sync::Arc;

        use milp_simplex::{column as engine_column, row};

        use crate::lp::{self, boxes, column, formulation, literal};
        use crate::model::column as core_column;
        use crate::model::row as core_row;
        use crate::model::{builder, level, problem};
        use crate::space::validity;

        const INTEGER: core_column::Integrality = core_column::Integrality::Integer;
        const CONTINUOUS: core_column::Integrality = core_column::Integrality::Continuous;
        const BINARY: (i64, i64, core_column::Integrality) = (0, 1, INTEGER);

        type Columns = Vec<(i64, i64, core_column::Integrality)>;
        type Rows = Vec<(Vec<i64>, row::Range)>;

        // A problem written densely, with one level.
        fn problem(columns: &Columns, rows: &Rows) -> problem::MipProblem {
            let mut built = builder::Builder::new();
            for (lower, upper, integrality) in columns {
                built
                    .column(
                        engine_column::Bounds::new(*lower, *upper).unwrap(),
                        *integrality,
                    )
                    .unwrap();
            }
            for (slot, (terms, range)) in rows.iter().enumerate() {
                let terms = terms
                    .iter()
                    .enumerate()
                    .filter(|(_, value)| **value != 0)
                    .map(|(slot, value)| (core_column::Id::new(slot as u32), *value))
                    .collect();
                built
                    .row(
                        terms,
                        *range,
                        core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                    )
                    .unwrap();
            }
            let objective = built
                .objective(
                    (0..columns.len())
                        .map(|slot| (core_column::Id::new(slot as u32), 1))
                        .collect(),
                )
                .unwrap();
            built
                .level(level::Level::new(
                    objective,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();

            built.build()
        }

        // A problem's node LP and the boxes a level's root reads.
        fn read(problem: problem::MipProblem) -> (lp::NodeLp, boxes::Boxes) {
            let lp = lp::NodeLp::new(formulation::Formulation::new(Arc::new(problem)).unwrap());
            let boxes = boxes::Boxes::read(&lp, &[]).unwrap();

            (lp, boxes)
        }

        fn column(lp: &lp::NodeLp, slot: u32) -> column::Id {
            lp.formulation().column(core_column::Id::new(slot)).unwrap()
        }

        fn positive(lp: &lp::NodeLp, slot: u32) -> literal::Literal {
            literal::Literal::new(column(lp, slot), literal::Polarity::Positive)
        }

        fn negative(lp: &lp::NodeLp, slot: u32) -> literal::Literal {
            literal::Literal::new(column(lp, slot), literal::Polarity::Negative)
        }

        // Where a claim that read a level's cutoff holds.
        fn at_level(slot: u32) -> validity::Validity {
            level::View::new(level::Id::new(slot), level::Position::Earlier).at_cutoff()
        }
    }
}
pub mod support {
    //! Row-side provenance supporting stored structural records.

    use milp_simplex::bound;

    use crate::lp::{change, map, propagation};
    use crate::model::{problem, row};

    /// Problem row side supporting a stored clique, implication, or implied-bound record.
    ///
    /// Represents `sum(a_j * x_j) <= limit` when `side == Upper` or `>= limit` when `side == Lower`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Support {
        row: row::Id,
        side: bound::Side,
        limit: i64,
    }

    impl Support {
        /// Creates a row-side support witness for `row` on `side` at `limit`.
        pub fn new(row: row::Id, side: bound::Side, limit: i64) -> Support {
            Support { row, side, limit }
        }

        /// Returns the supporting problem row identifier.
        pub fn row(&self) -> row::Id {
            self.row
        }

        /// Returns which side of the row is referenced.
        pub fn side(&self) -> bound::Side {
            self.side
        }

        /// Returns the row limit at which the supporting inequality was read.
        pub fn limit(&self) -> i64 {
            self.limit
        }

        /// Checks whether this row side alone over `boxes` implies a bound at least as tight as
        /// `change`.
        ///
        /// Returns `None` if the row or column is missing or exact `i128` arithmetic overflows.
        pub fn gives(
            &self,
            problem: &problem::MipProblem,
            map: &map::Map,
            boxes: &[(i64, i64)],
            change: change::Change,
        ) -> Option<bool> {
            let listed = problem.rows().get(self.row)?;
            let sign = match self.side {
                bound::Side::Upper => 1_i128,
                bound::Side::Lower => -1_i128,
            };
            let upper = sign.checked_mul(i128::from(self.limit))?;
            let terms = listed
                .terms()
                .iter()
                .map(|(col, value)| {
                    let col = map.column(*col)?;
                    let (lower, higher) = boxes.get(col.slot()).copied()?;
                    let a = sign.checked_mul(i128::from(*value))?;
                    let least = a
                        .checked_mul(i128::from(lower))?
                        .min(a.checked_mul(i128::from(higher))?);

                    Some((col, a, least))
                })
                .collect::<Option<Vec<_>>>()?;
            let least = terms
                .iter()
                .try_fold(0_i128, |sum, (_, _, least)| sum.checked_add(*least))?;
            if least > upper {
                return Some(true);
            }
            // A column the row names twice is read as the row writes it, term by term, which bounds
            // no less.
            let (a, own) = terms
                .iter()
                .filter(|(col, _, _)| *col == change.column())
                .try_fold((0_i128, 0_i128), |(a, own), (_, term, least)| {
                    Some((a.checked_add(*term)?, own.checked_add(*least)?))
                })?;
            if a == 0 {
                return Some(false);
            }
            let room = upper.checked_sub(least.checked_sub(own)?)?;
            let kind = map.integrality(change.column())?;

            Some(match (a > 0, change.side()) {
                (true, bound::Side::Upper) => {
                    propagation::Rounding::down(room, a, kind) <= i128::from(change.value())
                }
                (false, bound::Side::Lower) => {
                    propagation::Rounding::up(room, a, kind) >= i128::from(change.value())
                }
                (true, bound::Side::Lower) | (false, bound::Side::Upper) => false,
            })
        }
    }
}
pub mod union {
    //! Disjoint-set union-find over dense zero-based slots.
    //!
    //! # References
    //!
    //! - R. E. Tarjan, J. van Leeuwen (1984). Worst-case analysis of set union algorithms. Journal of the ACM 31(2):245-281.

    /// Disjoint-set union-find over slots `0..width`, naming each component by its minimum slot.
    ///
    /// Applies path halving on every [`Union::root`] lookup for deterministic canonical component
    /// representatives.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Union {
        parents: Vec<usize>,
    }

    impl Union {
        /// Creates `width` singleton sets `0..width`.
        pub fn new(width: usize) -> Union {
            Union {
                parents: (0..width).collect(),
            }
        }

        /// Returns the canonical (minimum-index) root of `slot`, halving paths along the way.
        pub fn root(&mut self, slot: usize) -> usize {
            let mut at = slot;
            while let Some(parent) = self.parents.get(at).copied() {
                if parent == at {
                    return at;
                }
                let grand = self.parents.get(parent).copied().unwrap_or(parent);
                if let Some(entry) = self.parents.get_mut(at) {
                    *entry = grand;
                }
                at = grand;
            }

            at
        }

        /// Merges the sets containing `one` and `other`, keeping the smaller root as representative.
        pub fn join(&mut self, one: usize, other: usize) {
            let (one, other) = (self.root(one), self.root(other));
            let (least, most) = (one.min(other), one.max(other));
            if let Some(entry) = self.parents.get_mut(most) {
                *entry = least;
            }
        }
    }
}
pub mod variable_bound {
    //! Two-column variable-bound constraints extracted during row classification.
    //!
    //! # References
    //!
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.
    //! - Manfred W. Padberg, Tony J. Van Roy, Laurence A. Wolsey (1985). Valid linear inequalities for fixed charge problems. Operations Research 33(4):842-861.

    use milp_simplex::bound;

    use crate::lp::column;
    use crate::model::row;

    /// Two-column problem row side written as `a*x - u*y <= rhs` over a binary `y`.
    ///
    /// Classified as [`Width::Narrow`] when `a == 1`, `u > 0`, `rhs == 0`, and `x`'s lower bound is
    /// `0` (direct VUB substitution form), and [`Width::Wide`] otherwise.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct VariableBound {
        row: row::Id,
        side: bound::Side,
        x: column::Id,
        a: i128,
        y: column::Id,
        u: i128,
        rhs: i128,
        width: Width,
    }

    impl VariableBound {
        /// Creates a variable-bound record for `row` and `side` with `(x, a)`, `(y, u)`, `rhs`, and
        /// `x`'s lower bound `lower`.
        pub fn new(
            row: row::Id,
            side: bound::Side,
            x: (column::Id, i128),
            y: (column::Id, i128),
            rhs: i128,
            lower: i64,
        ) -> VariableBound {
            let (x, a) = x;
            let (y, u) = y;

            VariableBound {
                row,
                side,
                x,
                a,
                y,
                u,
                rhs,
                width: match a == 1 && u > 0 && rhs == 0 && lower == 0 {
                    true => Width::Narrow,
                    false => Width::Wide,
                },
            }
        }

        /// Returns the originating problem row identifier.
        pub fn row(&self) -> row::Id {
            self.row
        }

        /// Returns which side of the problem row produced this bound.
        pub fn side(&self) -> bound::Side {
            self.side
        }

        /// Returns the bounded column `x`.
        pub fn x(&self) -> column::Id {
            self.x
        }

        /// Returns the coefficient `a` of `x`.
        pub fn a(&self) -> i128 {
            self.a
        }

        /// Returns the controlling binary column `y`.
        pub fn y(&self) -> column::Id {
            self.y
        }

        /// Returns the coefficient `u` of `y` in `a*x - u*y <= rhs`.
        pub fn u(&self) -> i128 {
            self.u
        }

        /// Returns the right-hand side constant `rhs`.
        pub fn rhs(&self) -> i128 {
            self.rhs
        }

        /// Returns whether this constraint has zero constant and matching signs (`x <= (u/a)*y` or
        /// `x >= (u/a)*y`).
        pub fn bounds(&self) -> bool {
            self.rhs == 0 && self.a.signum() == self.u.signum()
        }

        /// Returns whether this bound has narrow VUB form or wide general form.
        pub fn width(&self) -> Width {
            self.width
        }
    }

    /// Form classification of a [`VariableBound`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Width {
        /// Narrow variable upper bound `x - u*y <= 0` with `u > 0` and `x >= 0`.
        Narrow,
        /// Any broader two-column variable-bound form.
        Wide,
    }
}
pub mod vub {
    //! Variable upper bound (`x <= factor * y`) table and detector.
    //!
    //! # References
    //!
    //! - Hugues Marchand, Laurence A. Wolsey (2001). Aggregation and mixed integer rounding to solve MIPs. Operations Research 49(3):363-371.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use std::collections::BTreeMap;

    use milp_simplex::bound;

    use crate::lp::structure::inequality;
    use crate::lp::{boxes, column, formulation, row};
    use crate::model::column as core_column;
    use crate::model::level;

    /// A single variable upper bound `x <= factor * binary`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Vub {
        binary: column::Id,
        factor: i128,
    }

    impl Vub {
        /// Creates a variable upper bound controlled by `binary` with capacity `factor`.
        pub fn new(binary: column::Id, factor: i128) -> Vub {
            Vub { binary, factor }
        }

        /// Returns the controlling binary column.
        pub fn binary(&self) -> column::Id {
            self.binary
        }

        /// Returns the positive multiplier on the binary column.
        pub fn factor(&self) -> i128 {
            self.factor
        }
    }

    /// Merged same-sign flow terms governed by one binary column, with checked total capacity.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct BinaryGroup {
        binary: column::Id,
        capacity: i128,
        terms: Vec<(column::Id, i128)>,
    }

    impl BinaryGroup {
        /// Returns the governing binary column shared by every flow term in this group.
        pub fn binary(&self) -> column::Id {
            self.binary
        }

        /// Returns the exact merged capacity `sum |a_j| * factor_j` for this binary column.
        pub fn capacity(&self) -> i128 {
            self.capacity
        }

        /// Returns the `(flow_column, positive_magnitude)` terms merged into this group.
        pub fn terms(&self) -> &[(column::Id, i128)] {
            &self.terms
        }
    }

    /// Table mapping node LP columns to their first detected variable upper bound.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Vubs {
        bounds: BTreeMap<column::Id, Vub>,
    }

    impl Vubs {
        /// Creates a VUB table from a column-to-bound map.
        pub fn new(bounds: BTreeMap<column::Id, Vub>) -> Vubs {
            Vubs { bounds }
        }

        /// Returns the detected variable upper bound for column `id`, if any.
        pub fn of(&self, id: column::Id) -> Option<Vub> {
            self.bounds.get(&id).copied()
        }

        /// Returns `true` when no variable upper bounds were detected.
        pub fn is_empty(&self) -> bool {
            self.bounds.is_empty()
        }

        /// Returns the number of columns with a detected variable upper bound.
        pub fn len(&self) -> usize {
            self.bounds.len()
        }

        /// Groups same-sign `(column, coefficient)` VUB flows sharing a binary column, summing
        /// `u_g = sum |a_j| * factor_j` in checked `i128`.
        ///
        /// Columns without an entry in `self` are ignored. Returns `None` on `i128` overflow.
        pub fn group_by_binary(
            &self,
            flows: impl IntoIterator<Item = (column::Id, i128)>,
        ) -> Option<Vec<BinaryGroup>> {
            self.group_by_binary_clamped(flows.into_iter().map(|(id, coeff)| (id, coeff, None)))
        }

        /// Groups same-sign `(column, coefficient, optional_upper)` VUB flows sharing a binary
        /// column, clamping each flow's VUB factor to its finite box upper bound when tighter and
        /// summing `u_g = sum |a_j| * cap_j` in checked `i128`.
        ///
        /// Columns without an entry in `self` or with zero coefficient are ignored. Returns `None`
        /// on negative upper bound or `i128` overflow.
        pub fn group_by_binary_clamped(
            &self,
            flows: impl IntoIterator<Item = (column::Id, i128, Option<i128>)>,
        ) -> Option<Vec<BinaryGroup>> {
            let mut grouped: BTreeMap<column::Id, BinaryGroup> = BTreeMap::new();
            for (id, coeff, upper) in flows {
                if coeff == 0 {
                    continue;
                }
                let Some(bound) = self.of(id) else {
                    continue;
                };
                let factor = match upper {
                    Some(cap) if cap < 0 => return None,
                    Some(0) => continue,
                    Some(cap) => bound.factor().min(cap),
                    None => bound.factor(),
                };
                let magnitude = coeff.checked_abs()?;
                let contribution = magnitude.checked_mul(factor)?;
                let entry = grouped
                    .entry(bound.binary())
                    .or_insert_with(|| BinaryGroup {
                        binary: bound.binary(),
                        capacity: 0,
                        terms: Vec::new(),
                    });
                entry.capacity = entry.capacity.checked_add(contribution)?;
                entry.terms.push((id, magnitude));
            }

            Some(grouped.into_values().collect())
        }
    }

    /// Detects narrow variable upper bounds `x - factor * y <= 0` (`x >= 0`, binary `y`, `factor > 0`)
    /// across proposed inequalities and active cuts in scope.
    #[derive(Clone, Copy, Debug)]
    pub struct Detection<'a> {
        formulation: &'a formulation::Formulation,
        level: level::Id,
        boxes: &'a boxes::Boxes,
    }

    impl<'a> Detection<'a> {
        /// Creates a VUB detector over `formulation` at `level` using root `boxes`.
        pub fn new(
            formulation: &'a formulation::Formulation,
            level: level::Id,
            boxes: &'a boxes::Boxes,
        ) -> Detection<'a> {
            Detection {
                formulation,
                level,
                boxes,
            }
        }

        /// Runs detection over `rows` followed by active in-scope cut rows of `formulation`.
        pub fn run(&self, rows: &[inequality::Inequality]) -> Vubs {
            let cuts = self
                .formulation
                .active(self.level)
                .filter(|listed| matches!(listed.origin(), row::Origin::Cut))
                .filter_map(|listed| {
                    // A cut row's own side, as it was appended: a deactivated row's engine box is its
                    // activity range, which would lose the bound it gives.
                    let range = listed.clipped()?;
                    let open = self.formulation.open(listed.terms(), listed.range(), range);

                    inequality::Inequality::of_row(listed, bound::Side::Upper, range.sides(open))
                });
            let bounds = rows
                .iter()
                .cloned()
                .chain(cuts)
                .filter(|listed| listed.upper() == 0)
                .filter_map(|listed| {
                    let terms: Vec<(column::Id, i128)> = listed.terms().collect();
                    let (x, y, factor) = match terms.as_slice() {
                        [(x, 1), (y, factor)] | [(y, factor), (x, 1)] if *factor < 0 => {
                            (*x, *y, -*factor)
                        }
                        _ => return None,
                    };
                    let binary = self
                        .boxes
                        .finite_column(y)
                        .is_some_and(|range| range.lower() == 0 && range.upper() == 1)
                        && self.formulation.map().integrality(y)
                            == Some(core_column::Integrality::Integer);
                    let grounded = self.boxes.column(x).is_some_and(|range| range.lower() == 0);

                    (binary && grounded).then(|| (x, Vub::new(y, factor)))
                })
                .fold(BTreeMap::new(), |mut bounds, (x, bound)| {
                    bounds.entry(x).or_insert(bound);
                    bounds
                });

            Vubs::new(bounds)
        }
    }

    #[cfg(test)]
    mod tests {
        use std::sync::Arc;

        use milp_simplex::{column as engine_column, row as engine_row};

        use crate::cut;
        use crate::lp::structure::vub;
        use crate::lp::{self, boxes, column, formulation};
        use crate::model::column as core_column;
        use crate::model::row as core_row;
        use crate::model::{builder, level};

        // A continuous column x in [0, 10] and a binary y, with one covering row.
        fn node() -> lp::NodeLp {
            let mut built = builder::Builder::new();
            let x = built
                .column(
                    engine_column::Bounds::new(0, 10).unwrap(),
                    core_column::Integrality::Continuous,
                )
                .unwrap();
            let y = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(x, 1), (y, 1)],
                    engine_row::Range::AtLeast(1),
                    core_row::Origin::Model(core_row::Tag::new(0)),
                )
                .unwrap();
            let objective = built.objective(vec![(core_column::Id::new(0), 1)]).unwrap();
            built
                .level(level::Level::new(
                    objective,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();

            lp::NodeLp::new(formulation::Formulation::new(Arc::new(built.build())).unwrap())
        }

        // A cut row x − 10·y ≤ 0 feeds x's variable upper bound, and still does once it is deactivated,
        // though the engine's box for it is then its activity range, whose upper side is not 0.
        #[test]
        fn a_deactivated_cut_row_still_feeds_its_bound() {
            let mut lp = node();
            let ids: Vec<column::Id> = lp.formulation().map().columns().map(|(id, _)| id).collect();
            let (x, y) = (*ids.first().unwrap(), *ids.get(1).unwrap());
            let record = cut::RowRef::Pool(cut::PoolRef::new(0));
            let validity = lp.formulation().problem().validity();
            let _ = lp
                .append(&[(x, 1), (y, -10)], 0, validity, Some(record))
                .unwrap();
            let found = |lp: &lp::NodeLp| {
                let boxes = boxes::Boxes::read(lp, &[]).unwrap();
                vub::Detection::new(lp.formulation(), level::Id::new(0), &boxes)
                    .run(&[])
                    .of(x)
                    .map(|found| (found.binary(), found.factor()))
            };

            assert_eq!(found(&lp), Some((y, 10)));
            lp.deactivate(&[record]).unwrap();
            let boxes = boxes::Boxes::read(&lp, &[]).unwrap();
            let id = lp.row(record).unwrap().id();
            assert_eq!(boxes.row(id).map(|interval| interval.upper()), Some(10));
            assert_eq!(found(&lp), Some((y, 10)));
        }

        #[test]
        fn group_by_binary_merges_shared_flows_and_checks_overflow() {
            let mut built = builder::Builder::new();
            let x1 = built
                .column(
                    engine_column::Bounds::new(0, 10).unwrap(),
                    core_column::Integrality::Continuous,
                )
                .unwrap();
            let x2 = built
                .column(
                    engine_column::Bounds::new(0, 5).unwrap(),
                    core_column::Integrality::Continuous,
                )
                .unwrap();
            let y = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap();
            let obj = built.objective(vec![(x1, 1), (x2, 1), (y, 1)]).unwrap();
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
            let lp =
                lp::NodeLp::new(formulation::Formulation::new(Arc::new(built.build())).unwrap());
            let ids: Vec<column::Id> = lp.formulation().map().columns().map(|(id, _)| id).collect();
            let (c1, c2, cy) = (
                *ids.first().unwrap(),
                *ids.get(1).unwrap(),
                *ids.get(2).unwrap(),
            );

            let vubs = vub::Vubs::new(std::collections::BTreeMap::from([
                (c1, vub::Vub::new(cy, 10)),
                (c2, vub::Vub::new(cy, 8)),
            ]));
            assert!(!vubs.is_empty());
            assert_eq!(vubs.len(), 2);

            let merged = vubs
                .group_by_binary_clamped([(c1, 3, Some(10)), (c2, 2, Some(5))])
                .unwrap();
            assert_eq!(merged.len(), 1);
            let group = merged.first().unwrap();
            assert_eq!(group.binary(), cy);
            assert_eq!(group.capacity(), 3 * 10 + 2 * 5);
            assert_eq!(group.terms(), &[(c1, 3), (c2, 2)]);

            assert!(vubs.group_by_binary([(c1, i128::MAX)]).is_none());
        }
    }
}
pub mod vub_row {
    //! Stepwise detection of variable-upper-bound rows eligible for LP holdout.

    use milp_simplex::{bound, row as engine_row};

    use crate::control::work;
    use crate::lp::structure::{class, classified};
    use crate::lp::{boxes, column};
    use crate::model::problem;
    use crate::model::row as core_row;

    /// Detected variable-upper-bound problem rows eligible for holdout, grouped by controlling binary.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct VubRows {
        records: Vec<Record>,
        groups: Vec<(column::Id, Vec<core_row::Id>)>,
        skipped: Skipped,
        rows: u64,
    }

    impl VubRows {
        /// Assembles a [`VubRows`] summary from `records`, `skipped` counts, and total problem `rows`.
        pub fn new(records: Vec<Record>, skipped: Skipped, rows: u64) -> VubRows {
            let mut keyed: Vec<(column::Id, core_row::Id)> = records
                .iter()
                .map(|record| (record.y(), record.row()))
                .collect();
            keyed.sort();
            let groups = keyed.chunk_by(|left, right| left.0 == right.0).fold(
                Vec::new(),
                |mut groups: Vec<(column::Id, Vec<core_row::Id>)>, group| {
                    if let Some((y, _)) = group.first() {
                        groups.push((*y, group.iter().map(|(_, listed)| *listed).collect()));
                    }
                    groups
                },
            );

            VubRows {
                records,
                groups,
                skipped,
                rows,
            }
        }

        /// Returns all eligible VUB row records in canonical row order.
        pub fn records(&self) -> &[Record] {
            &self.records
        }

        /// Returns `(binary_column, row_ids)` groups in canonical column order.
        pub fn groups(&self) -> &[(column::Id, Vec<core_row::Id>)] {
            &self.groups
        }

        /// Returns counts of two-column variable-bound rows excluded from holdout by reason.
        pub fn skipped(&self) -> Skipped {
            self.skipped
        }

        /// Returns the total number of rows in the problem.
        pub fn rows(&self) -> u64 {
            self.rows
        }

        /// Returns the number of eligible VUB rows detected.
        pub fn count(&self) -> u64 {
            self.records.len() as u64
        }

        /// Returns `(box_implied_rows, box_implied_groups)` where `x`'s box already implies `a*x <= u`
        /// when `y = 1`.
        pub fn implied(&self) -> (u64, u64) {
            let rows = self
                .records
                .iter()
                .filter(|record| record.box_implied())
                .count() as u64;
            let groups = self
                .groups
                .iter()
                .filter(|(_, rows)| {
                    rows.iter().all(|listed| {
                        self.records
                            .binary_search_by_key(listed, Record::row)
                            .ok()
                            .and_then(|at| self.records.get(at))
                            .is_some_and(Record::box_implied)
                    })
                })
                .count() as u64;

            (rows, groups)
        }
    }

    /// Progress state returned by [`Detection::advance`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Detected {
        /// Additional rows remain to be scanned in subsequent steps.
        Going(Detection),
        /// All problem rows have been scanned.
        Done(VubRows),
    }

    /// Incremental, grain-paced detector identifying holdout-eligible VUB problem rows.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Detection {
        next: u32,
        records: Vec<Record>,
        skipped: Skipped,
    }

    impl Detection {
        /// Advances detection by at least one row and up to `grain` work under `weights`, reusing
        /// `classified` and returning the updated [`Detected`] state and nonzeros scanned.
        pub fn advance(
            self,
            problem: &problem::MipProblem,
            boxes: &boxes::Boxes,
            weights: work::Weights,
            grain: work::Units,
            classified: &mut classified::Classified,
        ) -> (Detected, u64) {
            let mut classifier = classified.reader(problem, boxes);
            let Detection {
                next,
                mut records,
                mut skipped,
            } = self;
            let total = problem.rows().len();
            let mut read: u64 = 0;
            let mut at = next;

            while (at as usize) < total && (read == 0 || weights.separation(read) < grain) {
                let row_id = core_row::Id::new(at);
                let classes = classifier.row(row_id);
                read = read.saturating_add(classes.read());
                match Detection::record(problem, boxes, row_id, &classes) {
                    Some(Ok(record)) => records.push(record),
                    Some(Err(why)) => skipped = skipped.with(why),
                    None => {}
                }
                at = at.saturating_add(1);
            }

            let detected = match (at as usize) < total {
                true => Detected::Going(Detection {
                    next: at,
                    records,
                    skipped,
                }),
                false => Detected::Done(VubRows::new(records, skipped, total as u64)),
            };

            (detected, read)
        }

        fn record(
            problem: &problem::MipProblem,
            boxes: &boxes::Boxes,
            row_id: core_row::Id,
            classes: &class::Classes,
        ) -> Option<Result<Record, Why>> {
            let listed = problem.rows().get(row_id)?;
            if listed.terms().len() != 2 || classes.bounds().is_empty() {
                return None;
            }
            let side = match listed.range() {
                engine_row::Range::AtMost(_) => bound::Side::Upper,
                engine_row::Range::AtLeast(_) => bound::Side::Lower,
                engine_row::Range::Equal(_) | engine_row::Range::Between(_) => {
                    return Some(Err(Why::Sided));
                }
            };
            if !matches!(listed.origin(), core_row::Origin::Model(_)) {
                return Some(Err(Why::Level));
            }
            let Some(bound) = classes
                .bounds()
                .iter()
                .find(|bound| bound.side() == side && bound.a() > 0 && bound.u() > 0)
            else {
                return Some(Err(Why::Complemented));
            };
            if bound.rhs() != 0 {
                return Some(Err(Why::Offset));
            }
            let x = boxes.finite_column(bound.x())?;
            if x.lower() != 0 {
                return Some(Err(Why::Lower));
            }

            Some(Ok(Record::new(
                row_id,
                (bound.x(), bound.a()),
                (bound.y(), bound.u()),
                x.upper(),
            )))
        }
    }

    /// One holdout-eligible VUB problem row `a*x - u*y <= 0` (`a, u > 0`, `x >= 0`, binary `y`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Record {
        row: core_row::Id,
        x: column::Id,
        a: i128,
        y: column::Id,
        u: i128,
        upper: i64,
    }

    impl Record {
        /// Creates a VUB row record for `row` with `(x, a)`, `(y, u)`, and `x`'s finite upper bound
        /// `upper`.
        pub fn new(
            row: core_row::Id,
            x: (column::Id, i128),
            y: (column::Id, i128),
            upper: i64,
        ) -> Record {
            Record {
                row,
                x: x.0,
                a: x.1,
                y: y.0,
                u: y.1,
                upper,
            }
        }

        /// Returns the problem row identifier.
        pub fn row(&self) -> core_row::Id {
            self.row
        }

        /// Returns the gated column `x`.
        pub fn x(&self) -> column::Id {
            self.x
        }

        /// Returns the positive coefficient `a` on `x`.
        pub fn a(&self) -> i128 {
            self.a
        }

        /// Returns the controlling binary column `y`.
        pub fn y(&self) -> column::Id {
            self.y
        }

        /// Returns the positive capacity coefficient `u` on `y`.
        pub fn u(&self) -> i128 {
            self.u
        }

        /// Returns whether `x`'s box upper bound already satisfies `a * upper <= u` when `y = 1`.
        pub fn box_implied(&self) -> bool {
            i128::from(self.upper)
                .checked_mul(self.a)
                .is_some_and(|most| most <= self.u)
        }
    }

    /// Breakdown of two-column variable-bound rows skipped by holdout detection.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Skipped {
        sided: u64,
        offset: u64,
        lower: u64,
        complemented: u64,
        level: u64,
    }

    impl Skipped {
        /// Creates a skipped-row counter breakdown.
        pub fn new(sided: u64, offset: u64, lower: u64, complemented: u64, level: u64) -> Skipped {
            Skipped {
                sided,
                offset,
                lower,
                complemented,
                level,
            }
        }

        /// Returns how many rows were skipped because they are equalities or two-sided ranges.
        pub fn sided(&self) -> u64 {
            self.sided
        }

        /// Returns how many rows were skipped due to a nonzero right-hand side constant.
        pub fn offset(&self) -> u64 {
            self.offset
        }

        /// Returns how many rows were skipped because `x`'s lower bound is not zero.
        pub fn lower(&self) -> u64 {
            self.lower
        }

        /// Returns how many rows were skipped because signs were complemented.
        pub fn complemented(&self) -> u64 {
            self.complemented
        }

        /// Returns how many rows were skipped because they are level-holding rows.
        pub fn level(&self) -> u64 {
            self.level
        }

        /// Returns the total number of skipped rows across all reasons.
        pub fn total(&self) -> u64 {
            [
                self.sided,
                self.offset,
                self.lower,
                self.complemented,
                self.level,
            ]
            .into_iter()
            .fold(0, u64::saturating_add)
        }

        fn with(self, why: Why) -> Skipped {
            let one = |count: u64| count.saturating_add(1);

            match why {
                Why::Sided => Skipped {
                    sided: one(self.sided),
                    ..self
                },
                Why::Offset => Skipped {
                    offset: one(self.offset),
                    ..self
                },
                Why::Lower => Skipped {
                    lower: one(self.lower),
                    ..self
                },
                Why::Complemented => Skipped {
                    complemented: one(self.complemented),
                    ..self
                },
                Why::Level => Skipped {
                    level: one(self.level),
                    ..self
                },
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Why {
        Sided,
        Offset,
        Lower,
        Complemented,
        Level,
    }
}
