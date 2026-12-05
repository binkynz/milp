//! Exact primal/dual proofs, Farkas certificates, and unbounded recession rays.
//!
//! # References
//!
//! - J. Farkas (1902). Theorie der einfachen Ungleichungen. Journal für die reine und angewandte Mathematik 124:1-27.
//! - K. K. H. Cheung, A. Gleixner, D. E. Steffy (2017). Verifying integer programming results. In IPCO 2017, Lecture Notes in Computer Science 10328, Springer, pp. 148-160.
//! - R. R. Meyer (1974). On the existence of optimal solutions to integer and mixed-integer programming problems. Mathematical Programming 7(1):223-235.

use milp_simplex::{certificate, row as engine_row};

use crate::model::{column, level, problem, row, value};
use crate::space::{hold, lazy, solution, validity};

/// Whether an accepted point's continuous completion is proved optimal or primal-feasible only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Optimality {
    /// Continuous variables are proved dual-optimal for the fixed integer assignment.
    #[default]
    Proved,
    /// Primal feasibility holds, but continuous dual optimality was not certified.
    Unproved,
}

/// A feasible point accepted by the caller's domain, paired with its caller witness and rank.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Accepted<W> {
    witness: W,
    rank: solution::Rank,
    optimality: Optimality,
}

impl<W> Accepted<W> {
    /// Creates an acceptance proof from `witness` and `rank` with proved continuous optimality.
    pub fn new(witness: W, rank: solution::Rank) -> Accepted<W> {
        Accepted {
            witness,
            rank,
            optimality: Optimality::Proved,
        }
    }

    /// Creates an acceptance proof whose primal point holds, without proved continuous optimality.
    pub fn unproved(witness: W, rank: solution::Rank) -> Accepted<W> {
        Accepted {
            witness,
            rank,
            optimality: Optimality::Unproved,
        }
    }

    /// Borrows the caller's solution witness.
    pub fn witness(&self) -> &W {
        &self.witness
    }

    /// Consumes this proof and returns the caller's witness.
    pub fn into_witness(self) -> W {
        self.witness
    }

    /// Returns the solution's comparison rank.
    pub fn rank(&self) -> &solution::Rank {
        &self.rank
    }

    /// Returns whether continuous optimality was certified alongside primal feasibility.
    pub fn optimality(&self) -> Optimality {
        self.optimality
    }
}

/// Exact Farkas proof that no point meets the named rows and bounds, paired with its validity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Farkas {
    certificate: certificate::Farkas,
    validity: validity::Validity,
}

impl Farkas {
    /// Creates a scoped Farkas infeasibility proof.
    pub fn new(certificate: certificate::Farkas, validity: validity::Validity) -> Farkas {
        Farkas {
            certificate,
            validity,
        }
    }

    /// Returns the underlying LP engine Farkas certificate.
    pub fn certificate(&self) -> &certificate::Farkas {
        &self.certificate
    }

    /// Returns where this infeasibility proof holds.
    pub fn validity(&self) -> validity::Validity {
        self.validity
    }
}

/// Verified recession ray at a level where no feasible point has yet been established.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct InfeasibleOrUnbounded {
    ray: Ray,
    level: level::Id,
}

impl InfeasibleOrUnbounded {
    /// Creates an infeasible-or-unbounded certificate at `level` with verified `ray`.
    pub fn new(ray: Ray, level: level::Id) -> InfeasibleOrUnbounded {
        InfeasibleOrUnbounded { ray, level }
    }

    /// Returns the verified recession ray.
    pub fn ray(&self) -> &Ray {
        &self.ray
    }

    /// Returns the lexicographic level at which `ray` improves the objective.
    pub fn level(&self) -> level::Id {
        self.level
    }
}

/// Exact dual lower bound on a minimized level, or proof that no feasible point exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Proven {
    /// Exact lower bound on the minimized level value.
    Bound(value::Value),
    /// Proven infeasible (strictly stronger than any finite bound).
    Infeasible,
}

impl Proven {
    /// Returns the weakest (minimum) bound across `bounds`, or `None` if empty.
    pub fn least(bounds: impl IntoIterator<Item = Proven>) -> Option<Proven> {
        bounds.into_iter().min()
    }
}

/// An exact integral recession ray over problem columns in strictly increasing [`column::Id`] order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ray {
    entries: Vec<(column::Id, i128)>,
}

impl Ray {
    /// Wraps `(column::Id, step)` entries (validated by [`Ray::check`]).
    pub fn new(entries: Vec<(column::Id, i128)>) -> Ray {
        Ray { entries }
    }

    /// Returns the ray's `(column::Id, step)` entries.
    pub fn entries(&self) -> &[(column::Id, i128)] {
        &self.entries
    }

    /// Returns the number of columns moved by this ray.
    pub fn support(&self) -> usize {
        self.entries.len()
    }

    /// Exactly verifies in `i128` that this ray is a valid improving recession direction at `level`.
    ///
    /// Checks strict column ordering, free-side movement, row recession, earlier-level preservation,
    /// strict objective descent at `level`, held-effect caps, and lazy-family column locks.
    /// Returns a typed [`Refusal`] on any violation or `i128` overflow.
    pub fn check(
        &self,
        problem: &problem::MipProblem,
        level: level::Id,
        effects: &[hold::Effect],
        families: &[&dyn lazy::LazyFamily],
    ) -> Result<(), Refusal> {
        if self.entries.is_empty() {
            return Err(Refusal::Empty);
        }
        if problem.objectives().level(level).is_none() {
            return Err(Refusal::Level(level));
        }
        if self.entries.windows(2).any(|pair| match pair {
            [(first, _), (second, _)] => first >= second,
            _ => false,
        }) {
            return Err(Refusal::Order);
        }
        for &(id, entry) in &self.entries {
            let listed = problem.columns().get(id).ok_or(Refusal::Unknown(id))?;
            let free = match entry > 0 {
                true => listed.upper().is_free(),
                false => listed.lower().is_free(),
            };
            if entry == 0 || !free {
                return Err(Refusal::Column(id));
            }
        }

        for (id, row) in problem.rows().iter() {
            let moved = self.along(row.terms()).ok_or(Refusal::Overflow)?;
            let kept = match row.range() {
                engine_row::Range::Equal(_) | engine_row::Range::Between(_) => moved == 0,
                engine_row::Range::AtLeast(_) => moved >= 0,
                engine_row::Range::AtMost(_) => moved <= 0,
            };
            if !kept {
                return Err(Refusal::Row(id));
            }
        }

        for (id, listed) in problem.objectives().levels() {
            if id > level {
                break;
            }
            let objective = problem
                .objectives()
                .objective(listed.objective())
                .ok_or(Refusal::Level(id))?;
            let moved = self.along(objective.terms()).ok_or(Refusal::Overflow)?;
            let kept = match id == level {
                true => moved < 0,
                false => moved == 0,
            };
            if !kept {
                return Err(Refusal::Level(id));
            }
        }

        for effect in effects {
            for &(id, _) in effect.boxes() {
                if self.entry(id) > 0 {
                    return Err(Refusal::Held(id));
                }
            }
            for &(id, _) in effect.ranges() {
                let row = problem.rows().get(id).ok_or(Refusal::Row(id))?;
                if self.along(row.terms()).ok_or(Refusal::Overflow)? > 0 {
                    return Err(Refusal::Row(id));
                }
            }
        }

        for family in families {
            for &id in family.support().iter().chain(family.owned()) {
                let entry = self.entry(id);
                if entry == 0 {
                    continue;
                }
                let free = family.locks(id).is_some_and(|locks| match entry > 0 {
                    true => locks.up() == 0,
                    false => locks.down() == 0,
                });
                if !free {
                    return Err(Refusal::Lazy(id));
                }
            }
        }

        Ok(())
    }

    fn entry(&self, id: column::Id) -> i128 {
        self.entries
            .binary_search_by_key(&id, |&(column, _)| column)
            .ok()
            .and_then(|at| self.entries.get(at))
            .map_or(0, |&(_, entry)| entry)
    }

    fn along(&self, terms: &[(column::Id, i64)]) -> Option<i128> {
        terms.iter().try_fold(0_i128, |sum, &(id, value)| {
            sum.checked_add(i128::from(value).checked_mul(self.entry(id))?)
        })
    }
}

/// Reason [`Ray::check`] rejected a candidate direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum Refusal {
    /// The ray had no entries.
    #[error("the direction moves no column")]
    Empty,
    /// Entries were not in strictly increasing [`column::Id`] order.
    #[error("the direction's entries are not in column order")]
    Order,
    /// An entry named a column outside the problem.
    #[error("the direction names a column the problem does not have: {0:?}")]
    Unknown(column::Id),
    /// An entry was zero or moved toward a finite column bound.
    #[error("the direction moves a column toward a finite side: {0:?}")]
    Column(column::Id),
    /// The direction violated a row's recession condition.
    #[error("the direction moves a row away from a side it holds: {0:?}")]
    Row(row::Id),
    /// The direction altered an earlier level or failed to decrease the target level.
    #[error("the direction moves an earlier level or does not lower the level: {0:?}")]
    Level(level::Id),
    /// The direction raised a column capped by an earlier hold effect.
    #[error("the direction raises a column an earlier level's hold capped: {0:?}")]
    Held(column::Id),
    /// The direction moved a lazy family's column along a locked direction.
    #[error("the direction moves a lazy family's column in a direction the family locks: {0:?}")]
    Lazy(column::Id),
    /// An exact `i128` dot product overflowed.
    #[error("a sum along the direction leaves i128")]
    Overflow,
}

/// Exact proof that a level is unbounded: an accepted feasible point plus a verified [`Ray`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Unbounded<W> {
    point: Accepted<W>,
    ray: Ray,
    level: level::Id,
}

impl<W> Unbounded<W> {
    /// Creates an unboundedness certificate from feasible `point`, verified `ray`, and `level`.
    pub fn new(point: Accepted<W>, ray: Ray, level: level::Id) -> Unbounded<W> {
        Unbounded { point, ray, level }
    }

    /// Returns the feasible starting point proof.
    pub fn point(&self) -> &Accepted<W> {
        &self.point
    }

    /// Returns the verified improving recession ray.
    pub fn ray(&self) -> &Ray {
        &self.ray
    }

    /// Returns the unbounded lexicographic level.
    pub fn level(&self) -> level::Id {
        self.level
    }
}

#[cfg(test)]
mod tests {
    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::certificate::proof;
    use crate::control::work;
    use crate::model::{builder, column, level, problem, row};
    use crate::space::{hold, lazy, point};

    fn id(slot: u32) -> column::Id {
        column::Id::new(slot)
    }

    fn ray(entries: &[(u32, i128)]) -> proof::Ray {
        proof::Ray::new(
            entries
                .iter()
                .map(|&(slot, entry)| (id(slot), entry))
                .collect(),
        )
    }

    // x >= 0 integer with its upper side free, y in [0, 5]; x - 2y >= -4; the levels' objectives in
    // order, each over (x, y).
    fn problem(levels: &[[i64; 2]]) -> problem::MipProblem {
        let mut built = builder::Builder::new();
        let x = built
            .sided(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let y = built
            .column(
                engine_column::Bounds::new(0, 5).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        built
            .row(
                vec![(x, 1), (y, -2)],
                engine_row::Range::AtLeast(-4),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        for (at, costs) in levels.iter().enumerate() {
            let terms = [(x, costs[0]), (y, costs[1])]
                .into_iter()
                .filter(|&(_, cost)| cost != 0)
                .collect();
            let objective = built.objective(terms).unwrap();
            let position = match at + 1 == levels.len() {
                true => level::Position::Last,
                false => level::Position::Earlier,
            };
            built
                .level(level::Level::new(
                    objective,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    position,
                ))
                .unwrap();
        }
        built.build()
    }

    fn first() -> level::Id {
        level::Id::new(0)
    }

    // A family over support and owned columns that declares the locks given.
    struct Family {
        support: Vec<column::Id>,
        owned: Vec<column::Id>,
        locks: Option<lazy::Locks>,
    }

    impl lazy::LazyFamily for Family {
        fn id(&self) -> lazy::Id {
            lazy::Id::new(0)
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
            self.locks
        }
    }

    // min -x: x up without end keeps its row and lowers the level.
    #[test]
    fn a_ray_toward_a_free_side_that_lowers_the_level_is_accepted() {
        let problem = problem(&[[-1, 0]]);

        assert_eq!(ray(&[(0, 1)]).check(&problem, first(), &[], &[]), Ok(()));
        assert_eq!(ray(&[(0, 3)]).check(&problem, first(), &[], &[]), Ok(()));
    }

    // Each corruption of the accepted ray is refused for what it breaks.
    #[test]
    fn a_corrupted_ray_is_rejected() {
        let unbounded = problem(&[[-1, 0]]);
        let check = |entries: &[(u32, i128)]| ray(entries).check(&unbounded, first(), &[], &[]);

        assert_eq!(check(&[]), Err(proof::Refusal::Empty));
        // Toward x's finite lower side, and with the level then rising.
        assert_eq!(check(&[(0, -1)]), Err(proof::Refusal::Column(id(0))));
        // y has both sides finite.
        assert_eq!(check(&[(0, 1), (1, 1)]), Err(proof::Refusal::Column(id(1))));
        assert_eq!(check(&[(0, 0)]), Err(proof::Refusal::Column(id(0))));
        assert_eq!(check(&[(1, 1), (0, 1)]), Err(proof::Refusal::Order));
        assert_eq!(check(&[(0, 1), (0, 1)]), Err(proof::Refusal::Order));
        assert_eq!(check(&[(2, 1)]), Err(proof::Refusal::Unknown(id(2))));
        // Its own multiple, as far as a level of cost -2 can read it.
        assert_eq!(check(&[(0, i128::MAX)]), Ok(()));
        assert_eq!(
            ray(&[(0, i128::MAX)]).check(&problem(&[[-2, 0]]), first(), &[], &[]),
            Err(proof::Refusal::Overflow)
        );
        // A level the problem does not have.
        assert_eq!(
            ray(&[(0, 1)]).check(&unbounded, level::Id::new(1), &[], &[]),
            Err(proof::Refusal::Level(level::Id::new(1)))
        );
    }

    // min y, then min -x: the first level is bounded, so no direction lowers it, and x's ray
    // lowers the second while keeping the first.
    #[test]
    fn a_ray_at_a_later_level_keeps_every_earlier_one() {
        let bounded = problem(&[[0, 1], [-1, 0]]);
        let second = level::Id::new(1);

        assert_eq!(
            ray(&[(0, 1)]).check(&bounded, first(), &[], &[]),
            Err(proof::Refusal::Level(first()))
        );
        assert_eq!(ray(&[(0, 1)]).check(&bounded, second, &[], &[]), Ok(()));

        // min -x, then min -x - y: the first level is unbounded already, so a ray at the second
        // moves it and is refused there.
        let earlier = problem(&[[-1, 0], [-1, -1]]);
        assert_eq!(
            ray(&[(0, 1)]).check(&earlier, second, &[], &[]),
            Err(proof::Refusal::Level(first()))
        );
    }

    // A column an earlier hold capped may not rise, nor a row whose upper side it lowered.
    #[test]
    fn a_ray_against_an_earlier_hold_effect_is_refused() {
        let problem = problem(&[[-1, 0]]);
        let capped = hold::Effect::new(vec![(id(0), 7)], Vec::new());
        let lowered = hold::Effect::new(Vec::new(), vec![(row::Id::new(0), 3)]);
        let elsewhere = hold::Effect::new(vec![(id(1), 7)], Vec::new());

        assert_eq!(
            ray(&[(0, 1)]).check(&problem, first(), &[capped], &[]),
            Err(proof::Refusal::Held(id(0)))
        );
        assert_eq!(
            ray(&[(0, 1)]).check(&problem, first(), &[lowered], &[]),
            Err(proof::Refusal::Row(row::Id::new(0)))
        );
        assert_eq!(
            ray(&[(0, 1)]).check(&problem, first(), &[elsewhere], &[]),
            Ok(())
        );
    }

    // A lazy family's rows cannot be read: a ray through its support stands only where the family
    // declares no lock in the ray's direction.
    #[test]
    fn a_ray_through_a_lazy_support_is_refused_unless_unlocked_that_way() {
        let problem = problem(&[[-1, 0]]);
        let check = |support: Vec<column::Id>, locks: Option<lazy::Locks>| {
            let family = Family {
                support,
                owned: Vec::new(),
                locks,
            };
            ray(&[(0, 1)]).check(&problem, first(), &[], &[&family])
        };

        assert_eq!(
            check(vec![id(0)], Some(lazy::Locks::new(0, 1))),
            Err(proof::Refusal::Lazy(id(0)))
        );
        assert_eq!(check(vec![id(0)], None), Err(proof::Refusal::Lazy(id(0))));
        assert_eq!(check(vec![id(0)], Some(lazy::Locks::new(1, 0))), Ok(()));
        // A support the ray does not move.
        assert_eq!(check(vec![id(1)], None), Ok(()));
    }

    #[test]
    fn a_ray_through_a_lazy_owned_column_is_refused_unless_unlocked_that_way() {
        let problem = problem(&[[-1, 0]]);
        let check = |owned: Vec<column::Id>, locks: Option<lazy::Locks>| {
            let family = Family {
                support: vec![id(1)],
                owned,
                locks,
            };
            ray(&[(0, 1)]).check(&problem, first(), &[], &[&family])
        };

        assert_eq!(
            check(vec![id(0)], Some(lazy::Locks::new(0, 1))),
            Err(proof::Refusal::Lazy(id(0)))
        );
        assert_eq!(check(vec![id(0)], None), Err(proof::Refusal::Lazy(id(0))));
        assert_eq!(check(vec![id(0)], Some(lazy::Locks::new(1, 0))), Ok(()));
    }

    // 2x - 2y = 1 over x and y free on both sides: (1, 1) keeps the row and lowers min -x, so it is
    // a ray of the rows; that the row has no integer point is not the check's to say.
    #[test]
    fn a_ray_of_rows_without_an_integer_point_is_still_a_ray_of_the_rows() {
        let mut built = builder::Builder::new();
        let free = || {
            column::Column::sided(
                column::Side::Free,
                column::Side::Free,
                column::Integrality::Integer,
            )
            .unwrap()
        };
        let x = built.sided(free()).unwrap();
        let y = built.sided(free()).unwrap();
        built
            .row(
                vec![(x, 2), (y, -2)],
                engine_row::Range::Equal(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let objective = built.objective(vec![(x, -1)]).unwrap();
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

        assert_eq!(
            ray(&[(0, 1), (1, 1)]).check(&problem, first(), &[], &[]),
            Ok(())
        );
        assert_eq!(
            ray(&[(0, 1)]).check(&problem, first(), &[], &[]),
            Err(proof::Refusal::Row(row::Id::new(0)))
        );
    }
}
