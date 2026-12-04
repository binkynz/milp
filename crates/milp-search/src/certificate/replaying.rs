//! Stateful held-level replay driver (`Replaying`).

use std::collections::BTreeMap;
use std::rc::Rc;

use num_rational::BigRational;
use num_traits::One as _;

use milp_core::certificate;
use milp_core::control::memory;

use crate::certificate as cert;
use crate::certificate::deriving::substitution;
use crate::certificate::manifest::{lines, sizing, uncertified};
use crate::certificate::problem::{self, boxed, constraint, sides};
use crate::certificate::searching::{reason, tracking, watching};

/// Working state of one replay of held levels over a stated VIPR problem.
pub struct Replaying<'p, 's> {
    spec: ReplaySpec<'p>,
    sides: &'s mut sides::Sides,
    cursor: ReplayCursor,
    output: ReplayOutput,
}

impl<'p, 's> Replaying<'p, 's> {
    const PASSES: usize = 24;
    const PREFIX: &'static str = "P";

    /// Creates a replay run targeting `moved` upper bounds over `problem`, emitting lines from
    /// `first` under optional byte `cap`.
    pub fn new(
        problem: &'p problem::Problem,
        moved: &[(usize, BigRational)],
        sides: &'s mut sides::Sides,
        first: certificate::Line,
        cap: Option<memory::Bytes>,
    ) -> Replaying<'p, 's> {
        let width = problem.names().len();
        let (premises, groups) = premises::Premises::new(problem).read();
        let watching = watching::Watching::new(width, &premises, &groups);
        let tracking = tracking::Tracking::new(width, moved, sides);

        Replaying {
            spec: ReplaySpec {
                problem,
                cap,
                premises,
                groups,
            },
            sides,
            cursor: ReplayCursor {
                next: Some(first),
                tracking,
                watching,
            },
            output: ReplayOutput {
                derived: lines::Lines::new(),
                tally: BTreeMap::new(),
            },
        }
    }

    /// Runs replay propagation passes until every target bound is derived, propagation stalls,
    /// or the proof byte cap is exceeded.
    pub fn run(mut self) -> Result<replayed::Replayed, uncertified::Uncertified> {
        let mut passes = 0;
        'passes: while self.cursor.tracking.left() > 0 && passes < Replaying::PASSES {
            passes += 1;
            let before = self.output.derived.len();
            for at in 0..self.spec.premises.len() {
                if !self.cursor.watching.take_premise(at) {
                    continue;
                }
                let Some(premise) = self.spec.premises.get(at) else {
                    continue;
                };
                let bounds =
                    premise.bounds(&|column, side| self.cursor.tracking.value(column, side));
                if bounds.is_empty() {
                    continue;
                }
                let meta = PremiseMeta {
                    entries: premise.entries(),
                    whole: None,
                    premised: premise.premised(),
                };
                let (rows, stated) = (premise.rows().to_vec(), premise.stated().to_vec());
                self.adopt(
                    bounds,
                    meta,
                    RowSlice {
                        rows: &rows,
                        stated: &stated,
                    },
                    None,
                )?;
                if self.cursor.tracking.left() == 0 {
                    break 'passes;
                }
            }
            for group in 0..self.spec.groups.len() {
                let Some(due) = self.cursor.watching.take_group(group) else {
                    continue;
                };
                let Some((hold_at, count)) = self
                    .spec
                    .groups
                    .get(group)
                    .map(|(hold_at, joins)| (*hold_at, joins.len()))
                else {
                    continue;
                };
                let Some(mut activity) = self.spec.premises.get(hold_at).map(|hold| {
                    hold.activity(&|column, side| self.cursor.tracking.value(column, side))
                }) else {
                    continue;
                };
                for at in 0..count {
                    if !self.cursor.watching.take_joined(group, at, due) {
                        continue;
                    }
                    let Some(join) = self
                        .spec
                        .groups
                        .get(group)
                        .and_then(|(_, joins)| joins.get(at))
                        .and_then(|joined| {
                            let bounds = joined
                                .bounds((&activity.0, activity.1), &|column, side| {
                                    self.cursor.tracking.value(column, side)
                                });
                            if bounds.is_empty() {
                                return None;
                            }
                            let hold = self.spec.premises.get(hold_at)?;
                            let (rows, stated) = joined.weighed(hold);

                            Some(JoinedBatch {
                                bounds,
                                meta: PremiseMeta {
                                    entries: joined.entries(),
                                    whole: joined.whole(),
                                    premised: premise::Premised::Joined,
                                },
                                rows,
                                stated,
                            })
                        })
                    else {
                        continue;
                    };
                    self.adopt(
                        join.bounds,
                        join.meta,
                        RowSlice {
                            rows: &join.rows,
                            stated: &join.stated,
                        },
                        Some(ActiveHold {
                            hold_at,
                            activity: &mut activity,
                        }),
                    )?;
                    if self.cursor.tracking.left() == 0 {
                        break 'passes;
                    }
                }
            }
            if self.output.derived.len() == before {
                break;
            }
        }
        let unreached = self.finish()?;

        Ok(replayed::Replayed::new(
            self.output.derived,
            (unreached, passes),
            self.output.tally,
        ))
    }

    fn finish(&mut self) -> Result<usize, uncertified::Uncertified> {
        let mut unreached = 0;
        let targets: Vec<(usize, BigRational)> = self
            .cursor
            .tracking
            .targets()
            .iter()
            .map(|(column, target)| (*column, target.clone()))
            .collect();
        for (column, target) in targets {
            if self
                .sides
                .pick(column, cert::Side::Upper, Some(&target))
                .is_some()
            {
                continue;
            }
            let tightest = self
                .sides
                .pick(column, cert::Side::Upper, None)
                .filter(|(_, value)| *value <= target)
                .map(|(at, _)| *at);
            let (Some(from), Some(here)) = (tightest, self.cursor.next) else {
                unreached += 1;
                continue;
            };
            if self
                .output
                .derived
                .exceeds(sizing::Sizing::minimum(1, 1), self.spec.cap)
            {
                return Err(uncertified::Uncertified::Size);
            }
            let line = cert::Derivation::new(
                constraint::Constraint::new(
                    format!("{}{}", Replaying::PREFIX, here.get()),
                    cert::Sense::AtMost,
                    target.clone(),
                    Some(vec![(column, BigRational::one())]),
                ),
                reason::Reason::Lin(vec![(from, BigRational::one())]),
            );
            self.output.derived.push_capped(&line, self.spec.cap)?;
            self.sides.adopt(column, cert::Side::Upper, (here, target));
            self.cursor.next = here.next();
        }

        Ok(unreached)
    }

    fn adopt(
        &mut self,
        bounds: Vec<(usize, cert::Side, BigRational)>,
        meta: PremiseMeta,
        slice: RowSlice<'_>,
        mut active: Option<ActiveHold<'_>>,
    ) -> Result<(), uncertified::Uncertified> {
        let minimum = sizing::Sizing::minimum(1, meta.entries);
        if self.batch_exceeds(&bounds, minimum, meta.whole) {
            return Err(uncertified::Uncertified::Size);
        }
        let boxed = boxed::Boxed::new(self.spec.problem);
        let substitution = substitution::Substitution::new(self.spec.problem);

        for (column, side, q) in bounds {
            let Some((value, matched)) =
                self.cursor
                    .tracking
                    .kept_bound(self.spec.problem, (column, side, &q), meta.whole)
            else {
                continue;
            };
            let Some(here) = self.cursor.next else {
                continue;
            };
            if self.output.derived.exceeds(minimum, self.spec.cap) {
                return Err(uncertified::Uncertified::Size);
            }
            let emitted = match matched {
                // A whole continuous column with non-integer `q` cannot round directly via `rnd`;
                // derive `q` first and follow with substitution.
                Some((_, index)) if !q.is_integer() => {
                    let Some(lifted) = boxed.joined(
                        (column, side, q.clone()),
                        (slice.rows, slice.stated),
                        &*self.sides,
                        (Replaying::PREFIX, here),
                    ) else {
                        continue;
                    };
                    let Some(after) = here.next() else {
                        continue;
                    };
                    let Some(rest) = substitution.derive(
                        (column, &q),
                        (index, here),
                        (Replaying::PREFIX, after),
                    ) else {
                        continue;
                    };
                    *self.output.tally.entry("whole").or_default() += 1;
                    std::iter::once(lifted).chain(rest).collect()
                }
                _ => match boxed.joined(
                    (column, side, value.clone()),
                    (slice.rows, slice.stated),
                    &*self.sides,
                    (Replaying::PREFIX, here),
                ) {
                    Some(line) => vec![line],
                    None => continue,
                },
            };
            let Some(last) = u64::try_from(emitted.len().saturating_sub(1))
                .ok()
                .and_then(|step| here.get().checked_add(step))
                .map(certificate::Line::new)
            else {
                continue;
            };
            for line in emitted {
                self.output.derived.push_capped(&line, self.spec.cap)?;
            }
            self.cursor.next = last.next();
            self.sides.adopt(column, side, (last, value.clone()));
            let previous = self.cursor.tracking.record(column, side, value.clone());
            if let Some(active) = active.as_mut()
                && let Some(hold) = self.spec.premises.get(active.hold_at)
            {
                let (least, free) = &mut *active.activity;
                hold.advance((least, free), (column, side), previous.as_ref(), &value);
            }
            let name = match side {
                cert::Side::Upper => meta.premised.name(),
                cert::Side::Lower => "raised",
            };
            *self.output.tally.entry(name).or_default() += 1;
            self.cursor.watching.mark(column, side);
            if self.cursor.tracking.left() == 0 {
                break;
            }
        }

        Ok(())
    }

    fn batch_exceeds(
        &self,
        bounds: &[(usize, cert::Side, BigRational)],
        minimum: memory::Bytes,
        whole: Option<(usize, usize)>,
    ) -> bool {
        let count = self
            .cursor
            .tracking
            .batch_count(self.spec.problem, bounds, whole);
        let added = memory::Bytes::new(
            u64::try_from(count)
                .unwrap_or(u64::MAX)
                .saturating_mul(minimum.get()),
        );

        self.output.derived.exceeds(added, self.spec.cap)
    }
}

struct ReplaySpec<'p> {
    problem: &'p problem::Problem,
    cap: Option<memory::Bytes>,
    premises: Vec<premise::Premise>,
    groups: Vec<(usize, Vec<joined::Joined>)>,
}

struct ReplayCursor {
    next: Option<certificate::Line>,
    tracking: tracking::Tracking,
    watching: watching::Watching,
}

struct ReplayOutput {
    derived: lines::Lines,
    tally: BTreeMap<&'static str, usize>,
}

#[derive(Clone, Copy)]
struct PremiseMeta {
    entries: usize,
    whole: Option<(usize, usize)>,
    premised: premise::Premised,
}

struct RowSlice<'a> {
    rows: &'a [(usize, BigRational)],
    stated: &'a [(Rc<cert::Row>, BigRational)],
}

struct ActiveHold<'a> {
    hold_at: usize,
    activity: &'a mut (BigRational, usize),
}

struct JoinedBatch {
    bounds: Vec<(usize, cert::Side, BigRational)>,
    meta: PremiseMeta,
    rows: Vec<(usize, BigRational)>,
    stated: Vec<(Rc<cert::Row>, BigRational)>,
}

pub mod replay {
    //! Exact replay of earlier-level holds to derive tightened base column bounds.

    use num_rational::BigRational;

    use milp_core::certificate;
    use milp_core::control::memory;

    use crate::certificate::manifest::uncertified;
    use crate::certificate::problem::{self, sides};
    use crate::certificate::replaying::{self, replayed};

    /// Replays earlier-level hold propagation in exact rationals to prove tightened column upper bounds.
    #[derive(Clone, Copy, Debug)]
    pub struct Replay<'p> {
        problem: &'p problem::Problem,
    }

    impl<'p> Replay<'p> {
        /// Creates a hold-replay prover over `problem`.
        pub fn new(problem: &'p problem::Problem) -> Replay<'p> {
            Replay { problem }
        }

        /// Derives lines for `moved` upper bounds starting at `first`, adopting them into `sides` under optional `cap`.
        pub fn derive(
            &self,
            moved: &[(usize, BigRational)],
            sides: &mut sides::Sides,
            first: certificate::Line,
            cap: Option<memory::Bytes>,
        ) -> Result<replayed::Replayed, uncertified::Uncertified> {
            replaying::Replaying::new(self.problem, moved, sides, first, cap).run()
        }
    }
}

pub(crate) mod replayed {
    //! Output summary of a hold-replay derivation run.

    use std::collections::BTreeMap;

    use crate::certificate::manifest::lines;

    /// Formatted proof lines and diagnostic counts produced by [`super::replay::Replay`].
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Replayed {
        derived: lines::Lines,
        unreached: usize,
        passes: usize,
        tally: BTreeMap<&'static str, usize>,
    }

    impl Replayed {
        /// Creates a replay summary from `derived` lines, `(unreached, passes)` counts, and per-kind `tally`.
        pub fn new(
            derived: lines::Lines,
            (unreached, passes): (usize, usize),
            tally: BTreeMap<&'static str, usize>,
        ) -> Replayed {
            Replayed {
                derived,
                unreached,
                passes,
                tally,
            }
        }

        /// Returns the formatted derived lines emitted by the replay.
        pub fn derived(&self) -> &lines::Lines {
            &self.derived
        }

        /// Consumes the summary and returns its formatted derived lines.
        pub fn into_derived(self) -> lines::Lines {
            self.derived
        }

        /// Returns how many requested moved bounds the replay failed to reach.
        pub fn unreached(&self) -> usize {
            self.unreached
        }

        /// Returns how many propagation passes the replay executed.
        pub fn passes(&self) -> usize {
            self.passes
        }

        /// Returns adoption counts keyed by premise or derivation kind.
        pub fn tally(&self) -> &BTreeMap<&'static str, usize> {
            &self.tally
        }
    }
}

pub mod certifying {
    //! Proof writer for single-reading LP and root claims.

    use std::path::Path;

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One as _, Signed as _, Zero as _};

    use milp_core::certificate;

    use crate::certificate as cert;
    use crate::certificate::deriving::combination;
    use crate::certificate::manifest::{lines, uncertified, writing};
    use crate::certificate::problem::{self, boxed, constraint, mapped, sides};
    use crate::certificate::searching::reason;

    /// Writes an exact proof of a single LP or root reading over a stated [`problem::Problem`].
    #[derive(Clone, Copy, Debug)]
    pub struct Certifying<'p> {
        problem: &'p problem::Problem,
        mapped: &'p mapped::Mapped,
    }

    impl<'p> Certifying<'p> {
        /// Creates a writer pairing `problem` with its engine-to-file mapping `mapped`.
        pub fn new(problem: &'p problem::Problem, mapped: &'p mapped::Mapped) -> Certifying<'p> {
            Certifying { problem, mapped }
        }

        /// Writes the proof for `reading` (with optional primal `point` and objective `grid`) to `path`.
        pub fn write(
            &self,
            reading: &certificate::Reading,
            point: Option<&[BigRational]>,
            grid: Option<i128>,
            path: &Path,
        ) -> cert::Written {
            let (problem, mapped) = (self.problem, self.mapped);
            let mut sides = sides::Sides::of(problem);
            let first = certificate::Line::new(problem.constraints().len() as u64);
            let mut derived = Certifying::rounded(problem, &mut sides, first);
            let next = certificate::Line::new(first.get().saturating_add(derived.len() as u64));
            derived.extend(boxed::Boxed::new(problem).derive(mapped.order(), &mut sides, next));

            let Some(rows) = mapped.rows(reading) else {
                return cert::Written::Uncertified(uncertified::Uncertified::Cut);
            };
            let held = mapped.boxes(reading);
            let ended = match reading.kind() {
                certificate::Kind::Infeasible => {
                    self.infeasible(problem, &sides, (rows, &held), &mut derived)
                }
                certificate::Kind::Bound => self.bound(
                    (problem, mapped, &sides),
                    reading,
                    (rows, &held),
                    grid,
                    &mut derived,
                ),
            };
            let (claimed, solution, reported) = match ended {
                Ok(ended) => ended,
                Err(reason) => return cert::Written::Uncertified(reason),
            };
            let point = point.map(|point| mapped.point(point));
            let (claimed, solution, reported) = match (&claimed, point) {
                (cert::Claim::Range(lower, upper), Some(point)) => {
                    let value = Certifying::valued(problem, &point);
                    let point: Vec<(usize, BigRational)> = point
                        .into_iter()
                        .enumerate()
                        .filter(|(_, value)| !value.is_zero())
                        .collect();
                    let reach = match problem.sense() {
                        cert::Direction::Minimise => {
                            cert::Claim::Range(lower.clone(), Some(value.clone()))
                        }
                        cert::Direction::Maximise => {
                            cert::Claim::Range(Some(value.clone()), upper.clone())
                        }
                    };
                    let written = match reported {
                        cert::Written::Bound { path, bound, .. } => cert::Written::Bound {
                            path,
                            bound,
                            value: Some(value + problem.constant()),
                        },
                        other => other,
                    };
                    (reach, Some(point), written)
                }
                _ => (claimed, solution, reported),
            };
            let formatted = lines::Lines::from_derived(&derived);
            let bytes = writing::Writing::new(problem, &formatted, &claimed, solution.as_deref())
                .write(path);

            match bytes {
                Ok(_) => match reported {
                    cert::Written::Infeasible(_) => cert::Written::Infeasible(path.to_owned()),
                    cert::Written::Bound { bound, value, .. } => cert::Written::Bound {
                        path: path.to_owned(),
                        bound,
                        value,
                    },
                    other => other,
                },
                Err(_) => cert::Written::Uncertified(uncertified::Uncertified::Written),
            }
        }

        /// Rounds every non-integral bound of an integer column inward and adopts it into `sides`.
        pub fn rounded(
            problem: &problem::Problem,
            sides: &mut sides::Sides,
            first: certificate::Line,
        ) -> Vec<cert::Derivation> {
            let mut derived = Vec::new();
            for &column in problem.integer() {
                let Some((lower, upper)) = problem.columns().get(column) else {
                    continue;
                };
                let stated = [
                    lower.as_ref().map(|stated| (stated, cert::Side::Lower)),
                    upper.as_ref().map(|stated| (stated, cert::Side::Upper)),
                ];
                for ((at, value), side) in stated.into_iter().flatten() {
                    if value.is_integer() {
                        continue;
                    }
                    let (rounded, sense) = match side {
                        cert::Side::Lower => (value.ceil(), cert::Sense::AtLeast),
                        cert::Side::Upper => (value.floor(), cert::Sense::AtMost),
                    };
                    let here =
                        certificate::Line::new(first.get().saturating_add(derived.len() as u64));
                    sides.adopt(column, side, (here, rounded.clone()));
                    derived.push(cert::Derivation::new(
                        constraint::Constraint::new(
                            format!("D{}", here.get()),
                            sense,
                            rounded,
                            Some(vec![(column, BigRational::one())]),
                        ),
                        reason::Reason::Rnd(vec![(*at, BigRational::one())]),
                    ));
                }
            }

            derived
        }

        /// Evaluates `point`'s objective value in `problem`'s sense without the constant offset.
        pub fn valued(problem: &problem::Problem, point: &[BigRational]) -> BigRational {
            problem
                .objective()
                .iter()
                .filter_map(|(column, cost)| point.get(*column).map(|value| cost * value))
                .fold(BigRational::zero(), |total, term| total + term)
        }

        // 0 ≥ β > 0 from the ray's rows, in whichever orientation gives β > 0.
        fn infeasible(
            &self,
            problem: &problem::Problem,
            sides: &sides::Sides,
            (rows, held): (Vec<(usize, BigRational)>, &Vec<(BigRational, BigRational)>),
            derived: &mut Vec<cert::Derivation>,
        ) -> Result<
            (
                cert::Claim,
                Option<Vec<(usize, BigRational)>>,
                cert::Written,
            ),
            uncertified::Uncertified,
        > {
            let negated: Vec<(usize, BigRational)> =
                rows.iter().map(|(index, value)| (*index, -value)).collect();
            let mut refused = uncertified::Uncertified::Short;
            for rows in [rows, negated] {
                match combination::Combination::new(rows, Vec::new()).derive(
                    problem,
                    sides,
                    Some(held as &dyn cert::Holding),
                ) {
                    Ok((listed, rhs)) if rhs.is_positive() => {
                        let at = Certifying::at(problem, derived);
                        derived.push(cert::Derivation::new(
                            constraint::Constraint::new(
                                format!("D{}", at.get()),
                                cert::Sense::AtLeast,
                                rhs,
                                Some(Vec::new()),
                            ),
                            reason::Reason::Lin(listed),
                        ));
                        return Ok((
                            cert::Claim::Infeasible,
                            None,
                            cert::Written::Infeasible(std::path::PathBuf::new()),
                        ));
                    }
                    Ok(_) => {}
                    Err(reason) => refused = reason,
                }
            }

            Err(refused)
        }

        // t·x ≥ S over the minimised costs, rounded on the grid where one is given, then the bound
        // over the objective in the file's sense.
        fn bound(
            &self,
            (problem, mapped, sides): (&problem::Problem, &mapped::Mapped, &sides::Sides),
            reading: &certificate::Reading,
            (rows, held): (Vec<(usize, BigRational)>, &Vec<(BigRational, BigRational)>),
            grid: Option<i128>,
            derived: &mut Vec<cert::Derivation>,
        ) -> Result<
            (
                cert::Claim,
                Option<Vec<(usize, BigRational)>>,
                cert::Written,
            ),
            uncertified::Uncertified,
        > {
            let target = problem.minimised();
            let claimed = mapped.value(&reading.value());
            let (listed, rhs) = combination::Combination::new(rows, target.clone()).derive(
                problem,
                sides,
                Some(held as &dyn cert::Holding),
            )?;
            if rhs < claimed {
                return Err(uncertified::Uncertified::Short);
            }
            // A minimised file's costs are the objective's own, so its lines are stated over it;
            // a maximised file's bound is stated over the negated costs and turned last.
            let minimised = problem.sense() == cert::Direction::Minimise;
            let over = |terms: &Vec<(usize, BigRational)>| (!minimised).then(|| terms.clone());
            let mut at = Certifying::at(problem, derived);
            derived.push(cert::Derivation::new(
                constraint::Constraint::new(
                    format!("D{}", at.get()),
                    cert::Sense::AtLeast,
                    claimed.clone(),
                    over(&target),
                ),
                reason::Reason::Lin(listed),
            ));
            // On the grid g of the scaled costs σ·t the line over σ/g is integral on integer columns
            // and zero on the rest, so its right side rounds up; g/σ times that is the rounded bound.
            if let Some(grid) = grid.filter(|grid| *grid > 0) {
                let on = mapped.sigma() / BigRational::from_integer(BigInt::from(grid));
                let scaled: Vec<(usize, BigRational)> = target
                    .iter()
                    .map(|(column, cost)| (*column, cost * &on))
                    .collect();
                let integral = scaled.iter().all(|(column, cost)| {
                    cost.is_zero() || (problem.is_integer(*column) && cost.is_integer())
                });
                if integral {
                    let rounded = (&claimed * &on).ceil();
                    let first = at;
                    at = Certifying::at(problem, derived);
                    derived.push(cert::Derivation::new(
                        constraint::Constraint::new(
                            format!("D{}", at.get()),
                            cert::Sense::AtLeast,
                            rounded.clone(),
                            Some(scaled),
                        ),
                        reason::Reason::Rnd(vec![(first, on.clone())]),
                    ));
                    let back = BigRational::one() / &on;
                    let second = at;
                    at = Certifying::at(problem, derived);
                    derived.push(cert::Derivation::new(
                        constraint::Constraint::new(
                            format!("D{}", at.get()),
                            cert::Sense::AtLeast,
                            &rounded * &back,
                            over(&target),
                        ),
                        reason::Reason::Lin(vec![(second, back)]),
                    ));
                }
            }
            let (rhs, range) = match minimised {
                true => (
                    claimed.clone(),
                    cert::Claim::Range(Some(claimed.clone()), None),
                ),
                false => {
                    let last = at;
                    let at = Certifying::at(problem, derived);
                    derived.push(cert::Derivation::new(
                        constraint::Constraint::new(
                            format!("D{}", at.get()),
                            cert::Sense::AtMost,
                            -claimed.clone(),
                            None,
                        ),
                        reason::Reason::Lin(vec![(last, -BigRational::one())]),
                    ));
                    (
                        -claimed.clone(),
                        cert::Claim::Range(None, Some(-claimed.clone())),
                    )
                }
            };

            Ok((
                range,
                None,
                cert::Written::Bound {
                    path: std::path::PathBuf::new(),
                    bound: rhs + problem.constant(),
                    value: None,
                },
            ))
        }

        // The index the next derived line takes.
        fn at(problem: &problem::Problem, derived: &[cert::Derivation]) -> certificate::Line {
            certificate::Line::new(
                (problem.constraints().len() as u64).saturating_add(derived.len() as u64),
            )
        }
    }
}

pub(crate) mod joined {
    //! Lazy join of a hold inequality with an equality row for hold replay.

    use std::collections::BTreeMap;
    use std::rc::Rc;

    use num_rational::BigRational;
    use num_traits::{One as _, Signed as _, Zero as _};

    use crate::certificate::replaying::premise;
    use crate::certificate::{self, problem};

    /// Compact representation of a hold inequality combined with an equality row to cancel a shared column.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Joined {
        hold: usize,
        equality: usize,
        scale: BigRational,
        times: BigRational,
        rhs: BigRational,
        entries: usize,
        terms: Vec<(usize, BigRational, BigRational)>,
        whole: Option<(usize, usize)>,
    }

    impl Joined {
        /// Joins `premise` (at `hold`) with equality row `index`, or returns `None` if inapplicable.
        pub fn new(
            problem: &problem::Problem,
            (hold, premise): (usize, &premise::Premise),
            index: usize,
        ) -> Option<Joined> {
            let equality = problem.row(index)?;
            let ((_, lower), (_, upper)) = (equality.lower()?, equality.upper()?);
            if lower != upper {
                return None;
            }
            let mut combined: BTreeMap<usize, BigRational> = BTreeMap::new();
            for (column, entry) in equality.terms() {
                *combined.entry(*column).or_insert_with(BigRational::zero) += entry;
            }
            combined.retain(|_, entry| !entry.is_zero());
            let (shared, entry) = equality.terms().iter().find_map(|(column, _)| {
                let cost = premise.coefficient(*column)?;
                let entry = combined.get(column)?;

                Some((cost.clone(), entry.clone()))
            })?;
            let (scale, times) = match entry.is_positive() {
                true => (entry, -shared),
                false => (-entry, shared),
            };
            let integral =
                upper.is_integer() && equality.terms().iter().all(|(_, entry)| entry.is_integer());
            let mut continuous = combined
                .iter()
                .filter(|(column, _)| !problem.is_integer(**column));
            let whole = match (integral, continuous.next(), continuous.next()) {
                (true, Some((column, entry)), None) if entry.abs() == BigRational::one() => {
                    Some((*column, index))
                }
                _ => None,
            };
            let mut nonzero = premise.terms().len();
            let mut terms = Vec::with_capacity(combined.len());
            for (column, entry) in combined {
                let own = premise.coefficient(column);
                let joined = match own {
                    Some(own) => &scale * own + &times * &entry,
                    None => &times * &entry,
                };
                match (own.is_some(), joined.is_zero()) {
                    (true, true) => nonzero = nonzero.saturating_sub(1),
                    (false, false) => nonzero = nonzero.saturating_add(1),
                    _ => {}
                }
                let hold_entry = own.cloned().unwrap_or_else(BigRational::zero);
                terms.push((column, hold_entry, joined));
            }
            if nonzero == 0 {
                return None;
            }
            let rhs = &scale * premise.rhs() + &times * upper;
            let entries = nonzero.saturating_add(1);

            Some(Joined {
                hold,
                equality: index,
                scale,
                times,
                rhs,
                entries,
                terms,
                whole,
            })
        }

        /// Returns the exact count of multiplier entries in a bound derived from this join.
        pub fn entries(&self) -> usize {
            self.entries
        }

        /// Returns `(column, equality_row)` if the equality forces a continuous column to be integral.
        pub fn whole(&self) -> Option<(usize, usize)> {
            self.whole
        }

        /// Returns the equality's columns as `(column, hold_coefficient, joined_coefficient)`.
        pub fn terms(&self) -> &[(usize, BigRational, BigRational)] {
            &self.terms
        }

        /// Builds the weighted problem and stated rows needed to emit a bound from this join.
        pub fn weighed(
            &self,
            hold: &premise::Premise,
        ) -> (
            Vec<(usize, BigRational)>,
            Vec<(Rc<certificate::Row>, BigRational)>,
        ) {
            let rows = hold
                .rows()
                .iter()
                .map(|(own, weight)| (*own, weight * &self.scale))
                .chain([(self.equality, self.times.clone())])
                .collect();
            let stated = hold
                .stated()
                .iter()
                .map(|(row, weight)| (Rc::clone(row), weight * &self.scale))
                .collect();

            (rows, stated)
        }

        /// Computes implied bounds on the equality's columns from the hold's precomputed activity.
        pub fn bounds(
            &self,
            (least_hold, free_hold): (&BigRational, usize),
            tight: &dyn Fn(usize, certificate::Side) -> Option<BigRational>,
        ) -> Vec<(usize, certificate::Side, BigRational)> {
            let reads = |coefficient: &BigRational| match coefficient.is_positive() {
                true => certificate::Side::Lower,
                false => certificate::Side::Upper,
            };
            let mut least = &self.scale * least_hold;
            let mut free = free_hold;
            let mut lows: Vec<Option<BigRational>> = Vec::with_capacity(self.terms.len());
            for (column, hold_entry, joined_entry) in &self.terms {
                if !hold_entry.is_zero() {
                    match tight(*column, reads(hold_entry)) {
                        Some(value) => least -= &self.scale * (hold_entry * value),
                        None => free = free.saturating_sub(1),
                    }
                }
                let low = match joined_entry.is_zero() {
                    true => None,
                    false => {
                        let value =
                            tight(*column, reads(joined_entry)).map(|value| joined_entry * value);
                        match &value {
                            Some(low) => least += low,
                            None => free = free.saturating_add(1),
                        }
                        value
                    }
                };
                lows.push(low);
            }

            self.terms
                .iter()
                .zip(&lows)
                .filter_map(|((column, _, coefficient), low)| {
                    if coefficient.is_zero() {
                        return None;
                    }
                    let rest = match (low, free) {
                        (Some(low), 0) => &least - low,
                        (None, 1) => least.clone(),
                        _ => return None,
                    };
                    let side = reads(coefficient).other();

                    Some((*column, side, (&self.rhs - rest) / coefficient))
                })
                .collect()
        }
    }
}

pub(crate) mod lazy {
    //! Demand-driven bound line lookup scoped to a node trail prefix.

    use num_rational::BigRational;

    use milp_core::certificate;
    use milp_core::space::node;

    use crate::certificate as cert;
    use crate::certificate::deriving::{self, stepped};

    /// Scoped [`cert::Picking`] view that lazily derives active trail steps before `before`.
    #[derive(Clone, Copy)]
    pub struct Lazy<'l, 'd> {
        deriving: &'l deriving::Deriving<'d>,
        lineage: &'l [node::NodeId],
        steps: &'l [certificate::Step],
        stepped: &'l stepped::Stepped,
        before: usize,
    }

    impl<'l, 'd> Lazy<'l, 'd> {
        /// Creates a lazy bound picker over `lineage`, `steps`, and `stepped` restricted before `before`.
        pub fn new(
            deriving: &'l deriving::Deriving<'d>,
            (lineage, steps, stepped): (
                &'l [node::NodeId],
                &'l [certificate::Step],
                &'l stepped::Stepped,
            ),
            before: usize,
        ) -> Lazy<'l, 'd> {
            Lazy {
                deriving,
                lineage,
                steps,
                stepped,
                before,
            }
        }

        /// Returns a narrower view restricted to trail entries before `before`.
        pub fn at(&self, before: usize) -> Lazy<'l, 'd> {
            Lazy { before, ..*self }
        }

        fn line_at(&self, place: usize) -> Option<(certificate::Line, BigRational)> {
            let step = self.steps.get(place)?;

            self.deriving.step(self.lineage, step, &self.at(place))
        }
    }

    impl cert::Picking for Lazy<'_, '_> {
        fn pick(
            &self,
            column: usize,
            side: cert::Side,
            held: Option<&BigRational>,
        ) -> Option<(certificate::Line, BigRational)> {
            let shared = self.deriving.shared().pick(column, side, held).cloned();
            match held {
                Some(held) => {
                    let own = self
                        .stepped
                        .before(column, side, self.before)
                        .iter()
                        .rev()
                        .filter(|(_, value)| value == held)
                        .find_map(|(place, _)| self.line_at(*place));
                    own.or(shared)
                }
                None => {
                    let tighter = |value: &BigRational, than: &BigRational| match side {
                        cert::Side::Lower => value > than,
                        cert::Side::Upper => value < than,
                    };
                    let mut own: Vec<&(usize, BigRational)> = self
                        .stepped
                        .before(column, side, self.before)
                        .iter()
                        .collect();
                    own.retain(|(_, value)| {
                        shared
                            .as_ref()
                            .is_none_or(|(_, bound)| tighter(value, bound))
                    });
                    // The tightest first, the latest among equals.
                    own.sort_by(|left, right| match side {
                        cert::Side::Lower => right.1.cmp(&left.1).then(right.0.cmp(&left.0)),
                        cert::Side::Upper => left.1.cmp(&right.1).then(right.0.cmp(&left.0)),
                    });
                    own.into_iter()
                        .find_map(|(place, _)| self.line_at(*place))
                        .or(shared)
                }
            }
        }

        fn stated(&self, column: usize, side: cert::Side) -> bool {
            !self.stepped.before(column, side, self.before).is_empty()
                || cert::Picking::stated(self.deriving.shared(), column, side)
        }
    }
}

pub(crate) mod premise {
    //! Single-row replay premises and incremental activity tracking.

    use std::collections::BTreeMap;
    use std::rc::Rc;

    use num_rational::BigRational;
    use num_traits::{Signed as _, Zero as _};

    use crate::certificate::{self, problem};

    /// Single-row premise in at-most form (`Σ a_j x_j ≤ β`) used while replaying held levels.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Premise {
        rows: Vec<(usize, BigRational)>,
        stated: Vec<(Rc<certificate::Row>, BigRational)>,
        terms: Vec<(usize, BigRational)>,
        rhs: BigRational,
        premised: Premised,
    }

    impl Premise {
        /// Builds a single-row premise from weighed problem and stated rows.
        ///
        /// Returns `None` when a weighed row lacks the side selected by its weight sign or when all
        /// linear terms cancel.
        pub fn new(
            problem: &problem::Problem,
            (rows, stated): (
                Vec<(usize, BigRational)>,
                Vec<(Rc<certificate::Row>, BigRational)>,
            ),
            premised: Premised,
        ) -> Option<Premise> {
            let mut terms: BTreeMap<usize, BigRational> = BTreeMap::new();
            let mut rhs = BigRational::zero();
            let weighed = rows
                .iter()
                .map(|(index, weight)| problem.row(*index).map(|row| (row, weight)))
                .chain(
                    stated
                        .iter()
                        .map(|(row, weight)| Some((row.as_ref(), weight))),
                );
            for read in weighed {
                let (row, weight) = read?;
                let (_, value) = match weight.is_positive() {
                    true => row.upper()?,
                    false => row.lower()?,
                };
                rhs += weight * value;
                for (column, coefficient) in row.terms() {
                    *terms.entry(*column).or_insert_with(BigRational::zero) += weight * coefficient;
                }
            }
            let terms: Vec<(usize, BigRational)> = terms
                .into_iter()
                .filter(|(_, coefficient)| !coefficient.is_zero())
                .collect();
            if terms.is_empty() {
                return None;
            }

            Some(Premise {
                rows,
                stated,
                terms,
                rhs,
                premised,
            })
        }

        /// Returns the weighed problem rows forming this premise.
        pub fn rows(&self) -> &[(usize, BigRational)] {
            &self.rows
        }

        /// Returns the weighed stated rows forming this premise.
        pub fn stated(&self) -> &[(Rc<certificate::Row>, BigRational)] {
            &self.stated
        }

        /// Returns the sorted non-zero `(column, coefficient)` terms.
        pub fn terms(&self) -> &[(usize, BigRational)] {
            &self.terms
        }

        /// Returns the at-most right-hand side `β`.
        pub fn rhs(&self) -> &BigRational {
            &self.rhs
        }

        /// Returns the premise kind tag for tally reporting.
        pub fn premised(&self) -> Premised {
            self.premised
        }

        /// Returns the exact multiplier entry count in a bound derived from this premise.
        pub fn entries(&self) -> usize {
            self.terms.len()
        }

        /// Returns the non-zero coefficient on `column`, or `None` if absent.
        pub fn coefficient(&self, column: usize) -> Option<&BigRational> {
            let at = self
                .terms
                .binary_search_by_key(&column, |(listed, _)| *listed)
                .ok()?;

            self.terms.get(at).map(|(_, coefficient)| coefficient)
        }

        /// Returns `(least_finite_activity, missing_side_count)` over `tight`.
        pub fn activity(
            &self,
            tight: &dyn Fn(usize, certificate::Side) -> Option<BigRational>,
        ) -> (BigRational, usize) {
            let mut least = BigRational::zero();
            let mut free = 0_usize;
            for (column, coefficient) in &self.terms {
                let side = match coefficient.is_positive() {
                    true => certificate::Side::Lower,
                    false => certificate::Side::Upper,
                };
                match tight(*column, side) {
                    Some(value) => least += coefficient * value,
                    None => free = free.saturating_add(1),
                }
            }

            (least, free)
        }

        /// Incrementally updates a precomputed `(least, free)` activity after `column`'s `side`
        /// tightened from `previous` to `value`.
        pub fn advance(
            &self,
            (least, free): (&mut BigRational, &mut usize),
            (column, side): (usize, certificate::Side),
            previous: Option<&BigRational>,
            value: &BigRational,
        ) {
            let Some(coefficient) = self.coefficient(column) else {
                return;
            };
            let reads = match coefficient.is_positive() {
                true => certificate::Side::Lower,
                false => certificate::Side::Upper,
            };
            if reads != side {
                return;
            }
            match previous {
                Some(old) => *least -= coefficient * old,
                None => *free = free.saturating_sub(1),
            }
            *least += coefficient * value;
        }

        /// Computes every tightened column bound implied by this premise over `tight`.
        pub fn bounds(
            &self,
            tight: &dyn Fn(usize, certificate::Side) -> Option<BigRational>,
        ) -> Vec<(usize, certificate::Side, BigRational)> {
            let reads = |coefficient: &BigRational| match coefficient.is_positive() {
                true => certificate::Side::Lower,
                false => certificate::Side::Upper,
            };
            let lows: Vec<Option<BigRational>> = self
                .terms
                .iter()
                .map(|(column, coefficient)| {
                    tight(*column, reads(coefficient)).map(|value| coefficient * value)
                })
                .collect();
            let free = lows.iter().filter(|low| low.is_none()).count();
            let least = lows
                .iter()
                .flatten()
                .fold(BigRational::zero(), |least, low| least + low);

            self.terms
                .iter()
                .zip(&lows)
                .filter_map(|((column, coefficient), low)| {
                    let rest = match (low, free) {
                        (Some(low), 0) => &least - low,
                        (None, 1) => least.clone(),
                        _ => return None,
                    };
                    let side = reads(coefficient).other();

                    Some((*column, side, (&self.rhs - rest) / coefficient))
                })
                .collect()
        }
    }

    /// Source kind of a held-level replay premise.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Premised {
        /// Hold line alone.
        Line,
        /// Hold line joined with an equality row.
        Joined,
        /// Problem row read on its upper side.
        Upper,
        /// Problem row read on its lower side.
        Lower,
    }

    impl Premised {
        /// Returns the short tally label for this premise kind.
        pub fn name(self) -> &'static str {
            match self {
                Premised::Line => "line",
                Premised::Joined => "joined",
                Premised::Upper => "upper",
                Premised::Lower => "lower",
            }
        }
    }
}

pub(crate) mod premises {
    //! Deterministic premise and hold-equality join extraction for hold replay.

    use std::collections::{BTreeMap, BTreeSet};
    use std::rc::Rc;

    use num_rational::BigRational;
    use num_traits::One as _;

    use crate::certificate::replaying::{joined, premise};
    use crate::certificate::{self, problem};

    /// Extracts single-row replay premises and grouped hold-equality joins from a stated [`problem::Problem`].
    #[derive(Clone, Copy, Debug)]
    pub struct Premises<'p> {
        problem: &'p problem::Problem,
    }

    impl<'p> Premises<'p> {
        /// Creates a premise extractor over `problem`.
        pub fn new(problem: &'p problem::Problem) -> Premises<'p> {
            Premises { problem }
        }

        /// Returns `(single_row_premises, grouped_hold_joins)` in deterministic pass order.
        pub fn read(&self) -> (Vec<premise::Premise>, Vec<(usize, Vec<joined::Joined>)>) {
            let problem = self.problem;
            let one = BigRational::one();
            let placed: BTreeSet<usize> = problem
                .held()
                .iter()
                .filter_map(|(_, _, _, placed)| *placed)
                .collect();
            let listed = problem.listed();
            let mut premises = Vec::new();
            let mut placed_at: BTreeMap<usize, usize> = BTreeMap::new();
            for &index in &listed {
                let upper = match placed.contains(&index) {
                    true => premise::Premised::Line,
                    false => premise::Premised::Upper,
                };
                if let Some(read) =
                    premise::Premise::new(problem, (vec![(index, one.clone())], Vec::new()), upper)
                {
                    if upper == premise::Premised::Line {
                        placed_at.insert(index, premises.len());
                    }
                    premises.push(read);
                }
                premises.extend(premise::Premise::new(
                    problem,
                    (vec![(index, -one.clone())], Vec::new()),
                    premise::Premised::Lower,
                ));
            }
            let mut unplaced_at: BTreeMap<usize, usize> = BTreeMap::new();
            for (slot, (_, at, value, placed)) in problem.held().iter().enumerate() {
                if placed.is_some() {
                    continue;
                }
                let Some(terms) = usize::try_from(at.get())
                    .ok()
                    .and_then(|place| problem.constraints().get(place))
                    .and_then(|constraint| constraint.terms())
                else {
                    continue;
                };
                let line = certificate::Row::new(None, Some((*at, value.clone())), terms.to_vec());
                if let Some(read) = premise::Premise::new(
                    problem,
                    (Vec::new(), vec![(Rc::new(line), one.clone())]),
                    premise::Premised::Line,
                ) {
                    unplaced_at.insert(slot, premises.len());
                    premises.push(read);
                }
            }
            let mut seen: BTreeSet<usize> = BTreeSet::new();
            let mut groups = Vec::new();
            for (slot, (_, _, _, placed)) in problem.held().iter().enumerate() {
                let hold_at = match placed {
                    Some(index) => placed_at.get(index).copied(),
                    None => unplaced_at.get(&slot).copied(),
                };
                let Some(hold_at) = hold_at.filter(|at| seen.insert(*at)) else {
                    continue;
                };
                let Some(hold) = premises.get(hold_at) else {
                    continue;
                };
                let joins: Vec<joined::Joined> = listed
                    .iter()
                    .copied()
                    .filter(|index| !hold.rows().iter().any(|(own, _)| own == index))
                    .filter_map(|index| joined::Joined::new(problem, (hold_at, hold), index))
                    .collect();
                if !joins.is_empty() {
                    groups.push((hold_at, joins));
                }
            }

            (premises, groups)
        }
    }
}

pub(crate) mod arena {
    //! Sequential arena for numbering and storing derived proof lines.

    use num_rational::BigRational;

    use milp_core::certificate;
    use milp_core::control::memory;

    use crate::certificate as cert;
    use crate::certificate::manifest::lines;
    use crate::certificate::problem::constraint;
    use crate::certificate::searching::reason;

    /// Derived lines of a written proof in index order, numbered after the problem's constraints.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Arena {
        first: u64,
        derived: lines::Lines,
        cap: Option<memory::Bytes>,
        exceeded: bool,
    }

    impl Arena {
        /// Creates an arena starting after `first` problem constraints and any `derived` lines.
        pub fn new(first: u64, derived: lines::Lines) -> Arena {
            Arena {
                first,
                derived,
                cap: None,
                exceeded: false,
            }
        }

        /// Creates a byte-capped arena starting after `first` problem constraints and `derived` lines.
        pub fn capped(first: u64, derived: lines::Lines, cap: Option<memory::Bytes>) -> Arena {
            let exceeded = cap.is_some_and(|limit| derived.bytes() > limit);

            Arena {
                first,
                derived,
                cap,
                exceeded,
            }
        }

        /// Returns `true` if pushing into this arena exceeded its configured byte cap.
        pub fn exceeded(&self) -> bool {
            self.exceeded
        }

        /// Returns the index that the next pushed line will receive.
        pub fn next(&self) -> certificate::Line {
            certificate::Line::new(self.first.saturating_add(self.derived.len() as u64))
        }

        /// Pushes a derived line with the default `"D"` prefix and returns its assigned index.
        pub fn push(
            &mut self,
            constraint: (cert::Sense, BigRational, Option<Vec<(usize, BigRational)>>),
            reason: reason::Reason,
        ) -> certificate::Line {
            self.named("D", constraint, reason)
        }

        /// Pushes a derived line whose name begins with `prefix` and returns its assigned index.
        pub fn named(
            &mut self,
            prefix: &str,
            (sense, rhs, terms): (cert::Sense, BigRational, Option<Vec<(usize, BigRational)>>),
            reason: reason::Reason,
        ) -> certificate::Line {
            let at = self.next();
            if self.exceeded {
                return at;
            }
            let line = cert::Derivation::new(
                constraint::Constraint::new(format!("{prefix}{}", at.get()), sense, rhs, terms),
                reason,
            );
            if self.derived.push_capped(&line, self.cap).is_err() {
                self.exceeded = true;
            }

            at
        }

        /// Returns the formatted derived lines collected so far.
        pub fn derived(&self) -> &lines::Lines {
            &self.derived
        }

        /// Consumes the arena and returns its formatted derived lines.
        pub fn into_derived(self) -> lines::Lines {
            self.derived
        }
    }
}
