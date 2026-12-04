//! Immutable MIP problem representation and LP engine lowering.

use std::collections::BTreeSet;

use milp_simplex::column as engine_column;
use milp_simplex::model::builder;
use milp_simplex::term;

use crate::model::{annotation, column, ids, indicator, key, objective, priority, row, tie};
use crate::space::{lazy, validity};

/// Immutable mixed-integer linear program shared by all solver layers.
///
/// Holds columns, linear rows, indicator records, objectives/levels, tie-breaking order, branching
/// priorities, non-binding annotations, optional caller keys, and optional lazy constraint
/// families.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MipProblem {
    columns: column::Columns,
    rows: row::Rows,
    indicators: indicator::Indicators,
    objectives: objective::Objectives,
    tie: tie::Order,
    priorities: priority::Order,
    annotations: annotation::Annotations,
    keys: key::Keys,
    families: lazy::Families,
}

impl MipProblem {
    /// Constructs a problem with empty keys and no lazy families.
    pub fn new(
        columns: column::Columns,
        rows: row::Rows,
        indicators: indicator::Indicators,
        objectives: objective::Objectives,
        tie: tie::Order,
        priorities: priority::Order,
        annotations: annotation::Annotations,
    ) -> MipProblem {
        MipProblem {
            columns,
            rows,
            indicators,
            objectives,
            tie,
            priorities,
            annotations,
            keys: key::Keys::default(),
            families: lazy::Families::default(),
        }
    }

    /// Attaches opaque caller [`key::Keys`] to the problem, returning [`Error::Keys`] unless they
    /// are empty or have one entry per column and per row.
    pub fn keyed(self, keys: key::Keys) -> Result<MipProblem, Error> {
        if !keys.fits(self.columns.len(), self.rows.len()) {
            return Err(Error::Keys);
        }

        Ok(MipProblem { keys, ..self })
    }

    /// Attaches [`lazy::Families`] in strictly increasing id order over known columns with
    /// disjoint support and owned sets, returning [`Error::Families`] otherwise.
    #[must_use = "returns the updated problem or a family-validation error"]
    pub fn with_families(self, families: lazy::Families) -> Result<MipProblem, Error> {
        let held = |id: &column::Id| self.columns.get(*id).is_some();
        let named = families.iter().all(|family| {
            family.support().iter().all(held)
                && family.owned().iter().all(held)
                && family
                    .owned()
                    .iter()
                    .all(|owned| !family.support().contains(owned))
        });
        if !families.ordered() || !named {
            return Err(Error::Families);
        }

        Ok(MipProblem { families, ..self })
    }

    /// Returns the problem's registered lazy constraint families.
    pub fn families(&self) -> &lazy::Families {
        &self.families
    }

    /// Returns `true` if the lazy family `id` exists and both its support and owned columns are
    /// all integer.
    pub fn family_integral(&self, id: lazy::Id) -> bool {
        let integer = |col: &column::Id| {
            self.columns
                .get(*col)
                .is_some_and(|col| col.integrality() == column::Integrality::Integer)
        };
        self.family(id).is_some_and(|family| {
            family.support().iter().all(integer) && family.owned().iter().all(integer)
        })
    }

    /// Looks up a registered lazy family by its [`lazy::Id`].
    pub fn family(&self, id: lazy::Id) -> Option<&dyn lazy::LazyFamily> {
        self.families
            .iter()
            .find(|family| family.id() == id)
            .map(|family| {
                let family: &dyn lazy::LazyFamily = family.as_ref();
                family
            })
    }

    /// Returns the problem's column table.
    pub fn columns(&self) -> &column::Columns {
        &self.columns
    }

    /// Returns the problem's row table.
    pub fn rows(&self) -> &row::Rows {
        &self.rows
    }

    /// Returns the problem's indicator records.
    pub fn indicators(&self) -> &indicator::Indicators {
        &self.indicators
    }

    /// Returns the problem's objectives and lexicographic levels.
    pub fn objectives(&self) -> &objective::Objectives {
        &self.objectives
    }

    /// Returns the problem's tie-breaking order.
    pub fn tie(&self) -> &tie::Order {
        &self.tie
    }

    /// Returns the problem's branching priority order.
    pub fn priorities(&self) -> &priority::Order {
        &self.priorities
    }

    /// Returns the problem's steering annotations.
    pub fn annotations(&self) -> &annotation::Annotations {
        &self.annotations
    }

    /// Returns the problem's opaque caller keys.
    pub fn keys(&self) -> &key::Keys {
        &self.keys
    }

    /// Returns `true` iff every column has finite lower and upper bounds.
    pub fn boxed(&self) -> bool {
        self.columns.free() == 0
    }

    /// Computes steering engine bounds for each column (finite bounds preserved; free sides given
    /// power-of-two steering bounds).
    pub fn steering_bounds(
        &self,
    ) -> Vec<Result<milp_simplex::column::Bounds, milp_simplex::column::BoundsError>> {
        let steering = Steering::of(self);

        self.columns
            .iter()
            .map(|(id, listed)| steering.bounds(id, listed))
            .collect()
    }

    /// Returns global all-levels validity derived from this problem's rows and column bounds.
    pub fn validity(&self) -> validity::Validity {
        validity::Validity::new(validity::Reach::AllLevels)
    }

    /// Lowers the entire problem into a `simplex` LP model and its [`ids::EngineIds`] mapping.
    pub fn engine(&self) -> Result<(milp_simplex::model::Model, ids::EngineIds), Error> {
        self.engine_without(&[])
    }

    /// Lowers the problem into a `simplex` LP model while holding out the rows listed in `out`.
    pub fn engine_without(
        &self,
        out: &[row::Id],
    ) -> Result<(milp_simplex::model::Model, ids::EngineIds), Error> {
        let out: BTreeSet<row::Id> = out.iter().copied().collect();
        let mut built = builder::Builder::new();
        let steering = match self.boxed() {
            true => None,
            false => Some(Steering::of(self)),
        };
        let col_ids = self
            .columns
            .iter()
            .map(|(id, listed)| {
                let pushed = match &steering {
                    None => built.column(listed.bounds()),
                    Some(_) if listed.finite().is_some() => built.column(listed.bounds()),
                    Some(steering) => built.steered(
                        steering.bounds(id, listed).map_err(|_| Error::Engine)?,
                        milp_simplex::column::Steering {
                            lower: listed.lower().is_free(),
                            upper: listed.upper().is_free(),
                        },
                    ),
                };

                pushed.map_err(|_| Error::Engine)
            })
            .collect::<Result<Vec<milp_simplex::column::Id>, _>>()?;
        let terms = |listed: &[(column::Id, i64)]| {
            let resolved = term::Terms::from_values(
                listed
                    .iter()
                    .filter_map(|(id, value)| col_ids.get(id.slot()).map(|col| (*col, *value))),
            )
            .map_err(|_| Error::Engine)?;

            match resolved.len() == listed.len() {
                true => Ok(resolved),
                false => Err(Error::Engine),
            }
        };

        let mut rows = Vec::with_capacity(self.rows.len());
        for (id, listed) in self.rows.iter() {
            let terms = terms(listed.terms())?;
            if out.contains(&id) {
                rows.push(None);
                continue;
            }
            match built.row(terms, listed.range()) {
                Ok(id) => rows.push(Some(id)),
                Err(builder::Error::UnreachableRange { .. }) if steering.is_none() => {
                    return Err(Error::Unreachable);
                }
                Err(_) => return Err(Error::Engine),
            }
        }
        let single_level =
            self.objectives.levels().count() <= 1 && self.objectives.objectives().len() == 1;
        let objectives = self
            .objectives
            .objectives()
            .iter()
            .map(|obj| terms(obj.terms()))
            .collect::<Result<Vec<_>, _>>()?;
        let (built, engine) = match built.objectives(objectives) {
            Ok(pair) => pair,
            Err(rejected)
                if single_level
                    && matches!(
                        rejected.error(),
                        builder::Error::ObjectiveNotRepresentable { .. }
                    ) =>
            {
                let first = self.objectives.objectives().first().ok_or(Error::Engine)?;
                let first_terms = terms(first.terms())?;
                let (built, id) = rejected
                    .into_builder()
                    .lp_objective(first_terms)
                    .map_err(|_| Error::Engine)?;
                (built, vec![id])
            }
            Err(_) => return Err(Error::Engine),
        };

        Ok((built.build(), ids::EngineIds::new(col_ids, rows, engine)))
    }
}

/// Errors returned when validating, decorating, or lowering a [`MipProblem`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// A row's range is unreachable over the columns' finite boxes.
    #[error("a row's range is out of reach of its columns' boxes")]
    Unreachable,
    /// The LP engine rejected the lowered model.
    #[error("the engine refused the problem")]
    Engine,
    /// A tie entry referenced an unknown or non-integer column.
    #[error("a tie entry names a column the problem does not hold or one that is not integer")]
    Tie,
    /// Keys did not match the problem's column and row counts.
    #[error("the keys do not give one per column and one per row")]
    Keys,
    /// A column had a free side that the requested operation does not accept.
    #[error("a column has a free side, which this reader does not take")]
    Free,
    /// Lazy families had non-increasing ids or referenced invalid/overlapping columns.
    #[error(
        "a lazy family repeats or breaks the id order, or names a column the problem does not hold"
    )]
    Families,
    /// The enclosing job stopped while building or lowering the problem.
    #[error("the job stopped while it was built")]
    Stopped,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Steering {
    limits: Vec<i64>,
}

impl Steering {
    fn of(problem: &MipProblem) -> Steering {
        let limit = i128::from(engine_column::Bounds::LIMIT);
        let columns: Vec<&column::Column> =
            problem.columns().iter().map(|(_, listed)| listed).collect();
        let free = |id: column::Id| {
            columns
                .get(id.slot())
                .is_some_and(|listed| listed.finite().is_none())
        };
        let room = |terms: &[(column::Id, i64)]| {
            let (fixed, weight) =
                terms
                    .iter()
                    .fold((0_i128, 0_i128), |(fixed, weight), (id, value)| {
                        let value = i128::from(*value).abs();
                        let (magnitude, free) =
                            columns.get(id.slot()).map_or((0, false), |listed| {
                                let reach = |side: column::Side| {
                                    side.finite().map_or(0, |side| i128::from(side).abs())
                                };
                                (
                                    reach(listed.lower()).max(reach(listed.upper())),
                                    listed.finite().is_none(),
                                )
                            });
                        (
                            fixed.saturating_add(value.saturating_mul(magnitude)),
                            weight.saturating_add(if free { value } else { 0 }),
                        )
                    });

            match weight {
                0 => limit,
                weight => limit.saturating_sub(fixed).max(0) / weight,
            }
        };
        let mut caps = vec![limit; columns.len()];
        let rows = problem.rows().iter().map(|(_, row)| row.terms());
        let objectives = problem
            .objectives()
            .objectives()
            .iter()
            .map(|obj| obj.terms());
        for terms in rows.chain(objectives) {
            if !terms.iter().any(|(id, _)| free(*id)) {
                continue;
            }
            let room = room(terms);
            for (id, _) in terms {
                if let Some(cap) = caps.get_mut(id.slot()) {
                    *cap = (*cap).min(room);
                }
            }
        }
        let limits = caps
            .into_iter()
            .map(|cap| {
                let cap = u64::try_from(cap.clamp(1, limit)).unwrap_or(1);
                i64::try_from(1_u64 << (63 - cap.leading_zeros())).unwrap_or(1)
            })
            .collect();

        Steering { limits }
    }

    fn bounds(
        &self,
        id: column::Id,
        listed: &column::Column,
    ) -> Result<engine_column::Bounds, engine_column::BoundsError> {
        if let Some(finite) = listed.finite() {
            return Ok(finite);
        }
        let most = engine_column::Bounds::LIMIT;
        let limit = self.limits.get(id.slot()).copied().unwrap_or(most);
        let lower = match (listed.lower().finite(), listed.upper().finite()) {
            (Some(lower), _) => lower,
            (None, Some(upper)) if upper < -limit => upper.saturating_sub(limit).max(-most),
            (None, _) => -limit,
        };
        let upper = match listed.upper().finite() {
            Some(upper) => upper,
            None if lower > limit => lower.saturating_add(limit).min(most),
            None => limit,
        };

        engine_column::Bounds::new(lower, upper)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::control::work;
    use crate::model::{builder, column, key, level, problem, row};
    use crate::space::{lazy, point};

    // Three columns on [0, 4] and the rows given, each `x_i + x_j <= 5` by its pair of column slots,
    // minimising the first column.
    fn paired(pairs: &[(u32, u32)]) -> problem::MipProblem {
        let mut built = builder::Builder::new();
        for _ in 0..3 {
            built
                .column(
                    engine_column::Bounds::new(0, 4).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
        }
        let column = column::Id::new;
        for (slot, (first, second)) in pairs.iter().enumerate() {
            built
                .row(
                    vec![(column(*first), 1), (column(*second), 1)],
                    engine_row::Range::AtMost(5),
                    row::Origin::Model(row::Tag::new(slot as u32)),
                )
                .unwrap();
        }
        let objective = built.objective(vec![(column(0), 1)]).unwrap();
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

    // A row left out gets no id and no row of the model; every other row gets the id it has in the
    // model of the problem that never held the row, whose ids, the row's aside, are the same. With
    // none left out the model and the ids are `engine`'s.
    #[test]
    fn the_engine_model_without_a_row_is_the_model_of_the_problem_less_it() {
        let whole = paired(&[(0, 1), (1, 2), (0, 2)]);
        let less = paired(&[(0, 1), (0, 2)]);
        let out = row::Id::new(1);

        let (model, ids) = whole.engine_without(&[out]).unwrap();
        let (expected, least) = less.engine().unwrap();
        assert_eq!(model.rows(), expected.rows());
        assert_eq!(model.columns(), expected.columns());
        assert_eq!(ids.row(out), None);
        assert_eq!(ids.row(row::Id::new(0)), least.row(row::Id::new(0)));
        assert_eq!(ids.row(row::Id::new(2)), least.row(row::Id::new(1)));
        assert_eq!(ids.columns(), least.columns());
        assert_eq!(
            format!("{ids:?}").replace(", None", ""),
            format!("{least:?}")
        );

        let (model, ids) = whole.engine_without(&[]).unwrap();
        let (expected, all) = whole.engine().unwrap();
        assert_eq!(model.rows(), expected.rows());
        assert_eq!(ids, all);
        assert_eq!(format!("{ids:?}"), format!("{all:?}"));
    }

    // The caller's keys are taken one per column and one per row, or none at all, and refused at any
    // other count; a key two columns hold is left out of the unique keys, and the engine model does not
    // read them.
    #[test]
    fn keys_are_taken_one_per_column_and_row_or_none_and_a_shared_one_is_not_unique() {
        let problem = paired(&[(0, 1), (1, 2)]);
        let keys = |listed: &[u64]| {
            listed
                .iter()
                .map(|listed| Some(key::Key::new(*listed)))
                .collect::<Vec<_>>()
        };
        let given = key::Keys::new(keys(&[7, 8, 7]), keys(&[1, 2]));
        let keyed = problem.clone().keyed(given.clone()).unwrap();

        assert_eq!(keyed.keys(), &given);
        assert_eq!(
            keyed.keys().unique(),
            key::Keys::new(vec![None, Some(key::Key::new(8)), None], keys(&[1, 2]))
        );
        assert_eq!(
            problem.clone().keyed(key::Keys::default()).unwrap(),
            problem
        );
        for wrong in [
            key::Keys::new(keys(&[7, 8]), keys(&[1, 2])),
            key::Keys::new(keys(&[7, 8, 9]), keys(&[1])),
            key::Keys::new(Vec::new(), keys(&[1, 2])),
        ] {
            assert_eq!(problem.clone().keyed(wrong), Err(problem::Error::Keys));
        }
        assert_eq!(
            format!("{:?}", keyed.engine().unwrap().1),
            format!("{:?}", problem.engine().unwrap().1)
        );
    }

    // A family that reads and owns the columns given and holds everywhere.
    struct Named {
        id: lazy::Id,
        support: Vec<column::Id>,
        owned: Vec<column::Id>,
    }

    impl lazy::LazyFamily for Named {
        fn id(&self) -> lazy::Id {
            self.id
        }

        fn capabilities(&self) -> lazy::Capabilities {
            lazy::Capabilities::IntegralOnly
        }

        fn support(&self) -> &[column::Id] {
            &self.support
        }

        fn owned(&self) -> &[column::Id] {
            &self.owned
        }

        fn check(&self, _: &point::Point, _: &mut work::Meter) -> lazy::Verdict {
            lazy::Verdict::Holds
        }

        fn complete(&self, point: &point::Point, _: &mut work::Meter) -> Option<point::Point> {
            Some(point.clone())
        }

        fn separate(&self, _: &point::Relaxed, _: &mut Vec<row::Row>, _: &mut work::Meter) {}

        fn locks(&self, _: column::Id) -> Option<lazy::Locks> {
            None
        }
    }

    fn families(listed: &[(u32, &[u32], &[u32])]) -> lazy::Families {
        lazy::Families::new(
            listed
                .iter()
                .map(|(id, support, owned)| {
                    let family: Arc<dyn lazy::LazyFamily + Send + Sync> = Arc::new(Named {
                        id: lazy::Id::new(*id),
                        support: support.iter().map(|slot| column::Id::new(*slot)).collect(),
                        owned: owned.iter().map(|slot| column::Id::new(*slot)).collect(),
                    });
                    family
                })
                .collect(),
        )
    }

    // A problem takes families in strictly rising id order over its own columns, none owning a
    // column it reads; one with none is the problem `new` built, and the same handles compare equal.
    #[test]
    fn a_problem_takes_families_by_rising_id_over_its_own_columns() {
        let plain = paired(&[(0, 1)]);
        let taken = plain
            .clone()
            .with_families(families(&[(0, &[0], &[1]), (2, &[1], &[])]))
            .unwrap();
        assert_eq!(taken.families().len(), 2);
        assert_ne!(taken, plain);
        assert_eq!(taken.clone(), taken);
        assert_eq!(plain.clone().with_families(families(&[])).unwrap(), plain);
        for refused in [
            families(&[(1, &[0], &[]), (1, &[1], &[])]),
            families(&[(2, &[0], &[]), (1, &[1], &[])]),
            families(&[(0, &[3], &[])]),
            families(&[(0, &[0], &[3])]),
            families(&[(0, &[0], &[0])]),
        ] {
            assert_eq!(
                plain.clone().with_families(refused),
                Err(problem::Error::Families)
            );
        }
    }

    mod steering_tests {
        use milp_simplex::{column as engine_column, row as engine_row};

        use super::super::Steering;
        use crate::model::{builder, column, level, problem, row};

        // A free column and one on [0, 4], with the rows given over them and the free column's cost.
        fn free(rows: &[(i64, i64, engine_row::Range)]) -> problem::MipProblem {
            let mut built = builder::Builder::new();
            let free = column::Column::sided(
                column::Side::Free,
                column::Side::Free,
                column::Integrality::Continuous,
            )
            .unwrap();
            let x = built.sided(free).unwrap();
            let y = built
                .column(
                    engine_column::Bounds::new(0, 4).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            for (slot, (on_x, on_y, range)) in rows.iter().enumerate() {
                built
                    .row(
                        [(x, *on_x), (y, *on_y)]
                            .into_iter()
                            .filter(|(_, value)| *value != 0)
                            .collect(),
                        *range,
                        row::Origin::Model(row::Tag::new(slot as u32)),
                    )
                    .unwrap();
            }
            let objective = built.objective(vec![(x, 1)]).unwrap();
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
        fn a_problem_with_a_free_side_is_not_boxed() {
            let problem = free(&[(1, 1, engine_row::Range::AtMost(5))]);

            assert!(!problem.boxed());
            assert_eq!(problem.columns().free(), 2);
        }

        #[test]
        fn a_free_side_steers_at_the_largest_power_of_two_its_rows_leave() {
            let limit = engine_column::Bounds::LIMIT;
            // The finite term takes 2^32 of the limit, so the free column's box is 2^52.
            let wide = free(&[(1, 1 << 30, engine_row::Range::AtMost(5))]);
            let steering = Steering::of(&wide);
            let (x, listed) = wide.columns().iter().next().unwrap();

            assert_eq!(
                steering.bounds(x, listed),
                engine_column::Bounds::new(-(limit >> 1), limit >> 1)
            );

            // A coefficient of a million leaves 2^53 / 10^6, whose power of two is 2^33.
            let narrow = free(&[(1_000_000, 0, engine_row::Range::AtMost(5))]);
            let steering = Steering::of(&narrow);
            let (x, listed) = narrow.columns().iter().next().unwrap();
            assert_eq!(
                steering.bounds(x, listed),
                engine_column::Bounds::new(-(1 << 33), 1 << 33)
            );
            assert!(narrow.engine().is_ok());
        }

        #[test]
        fn a_finite_column_keeps_its_box_beside_a_free_one() {
            let problem = free(&[(1, 1, engine_row::Range::AtMost(5))]);
            let steering = Steering::of(&problem);
            let (y, listed) = problem.columns().iter().nth(1).unwrap();

            assert_eq!(steering.bounds(y, listed), Ok(listed.bounds()));
        }

        // A column with the sides given in one row at 2^40 every box meets, which leaves 2^13 per unit
        // less the column's finite side.
        fn half(lower: column::Side, upper: column::Side) -> (problem::MipProblem, Steering) {
            let mut built = builder::Builder::new();
            let column =
                column::Column::sided(lower, upper, column::Integrality::Continuous).unwrap();
            let x = built.sided(column).unwrap();
            built
                .row(
                    vec![(x, 1 << 40)],
                    engine_row::Range::AtLeast(-engine_column::Bounds::LIMIT),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            let objective = built.objective(vec![(x, 1)]).unwrap();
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
            let problem = built.build();
            let steering = Steering::of(&problem);

            (problem, steering)
        }

        #[test]
        fn a_free_side_beside_a_finite_side_past_its_limit_keeps_a_width_its_way() {
            // A finite side of 8,000 leaves 192, so the limit is 128, and the box runs 128 past that side.
            let (problem, steering) = half(column::Side::Free, column::Side::Finite(-8000));
            let (x, listed) = problem.columns().iter().next().unwrap();
            assert_eq!(
                steering.bounds(x, listed),
                engine_column::Bounds::new(-8128, -8000)
            );
            assert!(problem.engine().is_ok());

            let (problem, steering) = half(column::Side::Finite(8000), column::Side::Free);
            let (x, listed) = problem.columns().iter().next().unwrap();
            assert_eq!(
                steering.bounds(x, listed),
                engine_column::Bounds::new(8000, 8128)
            );
            assert!(problem.engine().is_ok());

            // A finite side of 3 leaves 8,189, so the limit is 4,096, inside which the side lies.
            let (problem, steering) = half(column::Side::Free, column::Side::Finite(3));
            let (x, listed) = problem.columns().iter().next().unwrap();
            assert_eq!(
                steering.bounds(x, listed),
                engine_column::Bounds::new(-4096, 3)
            );
        }

        #[test]
        fn a_free_side_past_its_steering_box_is_not_reported_out_of_reach() {
            // x at or below -2^20 meets both rows; the first holds x's steering box to 2^14. The engine,
            // told the box only steers, meets the second row past it instead of refusing it.
            let problem = free(&[
                (1 << 39, 0, engine_row::Range::AtMost(0)),
                (1, 0, engine_row::Range::AtMost(-(1 << 20))),
            ]);

            assert!(problem.engine().is_ok());
        }

        #[test]
        fn the_engine_is_told_which_sides_only_steer() {
            let problem = free(&[(1, 1, engine_row::Range::AtMost(5))]);
            let (model, ids) = problem.engine().unwrap();
            let mut columns = problem
                .columns()
                .iter()
                .map(|(id, _)| ids.column(id).unwrap());
            let (x, y) = (columns.next().unwrap(), columns.next().unwrap());

            assert_eq!(
                model.steering(milp_simplex::bound::Target::Column(x)),
                Some(milp_simplex::column::Steering {
                    lower: true,
                    upper: true
                })
            );
            assert_eq!(
                model.steering(milp_simplex::bound::Target::Column(y)),
                Some(milp_simplex::column::Steering::NONE)
            );

            // A problem with every side finite builds the model it always did, which prints no steering.
            let (boxed, _) = half(column::Side::Finite(-2), column::Side::Finite(3));
            let (model, _) = boxed.engine().unwrap();
            assert!(!format!("{model:?}").contains("steering"));
        }
    }
}
