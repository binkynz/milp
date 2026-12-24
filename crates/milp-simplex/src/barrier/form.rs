//! Equality standard form of a [`problem::Problem`], posed as the primal or as its dual.
//!
//! Every solve runs on `min cᵀx, A x = b` with each column nonnegative or boxed in `[0, u]`; an open
//! one becomes the difference of two nonnegative ones.
//! The primal pose has one equality per constrained row; the dual pose has one per unfixed column.
//! The normal equations have the dimension of the pose, so the shorter side is the default.
//!
//! # References
//!
//! - Robert J. Vanderbei (2020). Linear Programming: Foundations and Extensions, 5th ed. Springer.

use milp_core::index::Key as _;

use super::{kernel, problem, scaling};
use crate::{session, slot, sparse};

const SITE: &&str = &"barrier::form";

/// Which linear program the standard form poses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pose {
    /// The model itself: one equality per constrained row.
    Primal,
    /// The model's dual: one equality per unfixed column.
    Dual,
}

/// Domain of one standard-form column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Domain {
    Nonnegative,
    /// `[0, upper]`.
    Boxed(f64),
}

/// What a standard-form column stands for in the problem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Column(u32),
    // A slack in the primal pose, a multiplier in the dual one.
    Row(u32),
    // The multiplier of a column bound, in the dual pose only.
    Bound,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Origin {
    source: Source,
    // The problem's quantity is `shift + sign · x`.
    sign: f64,
    shift: f64,
}

/// Standard-form data, scaled for the iterations.
#[derive(Clone, Debug)]
pub(super) struct Form {
    pub(super) by_column: sparse::Lines<slot::Row, f64>,
    pub(super) by_row: sparse::Lines<slot::Var, f64>,
    pub(super) cost: Vec<f64>,
    pub(super) rhs: Vec<f64>,
    pub(super) domains: Vec<Domain>,
    scale: scaling::Scale,
    layout: Layout,
}

/// The map from standard-form quantities back to the problem's.
#[derive(Clone, Debug)]
struct Layout {
    pose: Pose,
    origins: Vec<Origin>,
    // The problem row (primal pose) or column (dual pose) each equality came from.
    equalities: Vec<u32>,
    anchors: Vec<f64>,
    rows: usize,
}

/// Values for the problem's columns and rows.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Pair {
    pub(super) x: Vec<f64>,
    pub(super) y: Vec<f64>,
}

// Columns collected before scaling.
#[derive(Default)]
struct Draft {
    lines: Vec<Vec<(slot::Row, f64)>>,
    cost: Vec<f64>,
    domains: Vec<Domain>,
    origins: Vec<Origin>,
    rhs: Vec<f64>,
}

impl Draft {
    // Adds a column over any interval, shifted, mirrored or split so its domain starts at zero.
    fn push(
        &mut self,
        source: Source,
        entries: impl IntoIterator<Item = (slot::Row, f64)>,
        cost: f64,
        side: problem::Interval,
    ) -> Result<(), session::InvariantError> {
        if side.open() {
            let entries: Vec<(slot::Row, f64)> = entries.into_iter().collect();
            self.push(source, entries.iter().copied(), cost, NONNEGATIVE)?;
            return self.push(source, entries, cost, NONPOSITIVE);
        }
        let mirrored = side.lower.is_infinite() && side.upper.is_finite();
        let sign = if mirrored { -1.0 } else { 1.0 };
        let shift = side.anchor();
        let domain = if side.lower.is_finite() && side.upper.is_finite() {
            Domain::Boxed(side.upper - side.lower)
        } else {
            Domain::Nonnegative
        };

        let mut line = Vec::new();
        for (row, value) in entries {
            if shift != 0.0 {
                *kernel::at_mut(&mut self.rhs, row.slot(), SITE)? -= value * shift;
            }
            line.push((row, sign * value));
        }
        self.lines.push(line);
        self.cost.push(sign * cost);
        self.domains.push(domain);
        self.origins.push(Origin {
            source,
            sign,
            shift,
        });
        Ok(())
    }
}

const NONNEGATIVE: problem::Interval = problem::Interval {
    lower: 0.0,
    upper: f64::INFINITY,
};

const NONPOSITIVE: problem::Interval = problem::Interval {
    lower: f64::NEG_INFINITY,
    upper: 0.0,
};

/// The pose with fewer equalities; the primal one on a tie.
pub(super) fn shorter(problem: &problem::Problem) -> Pose {
    let rows = problem.rows.iter().filter(|side| !side.open()).count();
    let columns = problem.columns.iter().filter(|side| !side.fixed()).count();

    if columns < rows {
        Pose::Dual
    } else {
        Pose::Primal
    }
}

impl Form {
    pub(super) fn new(
        problem: &problem::Problem,
        pose: Pose,
    ) -> Result<Form, session::InvariantError> {
        // Measuring every column from its anchor drops fixed columns and keeps costs and
        // right-hand sides small in both poses.
        let anchors: Vec<f64> = problem.columns.iter().map(|side| side.anchor()).collect();
        let rows: Vec<problem::Interval> = problem
            .rows
            .iter()
            .zip(problem.activity(&anchors)?)
            .map(|(side, base)| side.shifted(base))
            .collect();
        let columns: Vec<problem::Interval> = problem
            .columns
            .iter()
            .zip(&anchors)
            .map(|(side, &anchor)| side.shifted(anchor))
            .collect();
        let (draft, equalities) = match pose {
            Pose::Primal => primal(problem, &columns, &rows)?,
            Pose::Dual => dual(problem, &columns, &rows)?,
        };

        let equations = kernel::narrow(draft.rhs.len(), SITE)?;
        let mut form = Form {
            by_column: sparse::Lines::from_lines(draft.lines),
            by_row: sparse::Lines::from_lines(Vec::<Vec<(slot::Var, f64)>>::new()),
            cost: draft.cost,
            rhs: draft.rhs,
            domains: draft.domains,
            scale: scaling::Scale::default(),
            layout: Layout {
                pose,
                origins: draft.origins,
                equalities,
                anchors,
                rows: rows.len(),
            },
        };
        form.scale = scaling::Scale::equilibrate(&form.by_column, equations)?;
        form.scale.normalise(&form.cost, &form.rhs);
        form.by_column = form.scale.matrix(&form.by_column)?;
        form.by_row = form.by_column.transposed(equations);
        form.scale
            .vectors(&mut form.cost, &mut form.rhs, &mut form.domains);
        Ok(form)
    }

    pub(super) fn equations(&self) -> usize {
        self.rhs.len()
    }

    /// Maps standard-form primal `x` and multipliers `y`, both divided by `tau`, to the problem.
    pub(super) fn recover(
        &self,
        x: impl Iterator<Item = f64>,
        y: &[f64],
        tau: f64,
    ) -> Result<Pair, session::InvariantError> {
        self.translate(x, y, tau, Offsets::Point)
    }

    /// Maps a direction rather than a point: no shift or anchor applies.
    pub(super) fn recover_ray(
        &self,
        x: impl Iterator<Item = f64>,
        y: &[f64],
    ) -> Result<Pair, session::InvariantError> {
        self.translate(x, y, 1.0, Offsets::Ray)
    }

    fn translate(
        &self,
        x: impl Iterator<Item = f64>,
        y: &[f64],
        tau: f64,
        offsets: Offsets,
    ) -> Result<Pair, session::InvariantError> {
        let layout = &self.layout;
        let mut columns = match offsets {
            Offsets::Point => layout.anchors.clone(),
            Offsets::Ray => vec![0.0; layout.anchors.len()],
        };
        let mut rows = vec![0.0; layout.rows];

        for ((origin, value), scale) in layout.origins.iter().zip(x).zip(self.scale.primal()) {
            let shift = match offsets {
                Offsets::Point => origin.shift,
                Offsets::Ray => 0.0,
            };
            let value = shift + origin.sign * value * scale / tau;
            match (origin.source, layout.pose) {
                (Source::Column(column), _) => {
                    *kernel::at_mut(&mut columns, column as usize, SITE)? += value;
                }
                (Source::Row(row), Pose::Dual) => {
                    *kernel::at_mut(&mut rows, row as usize, SITE)? += value;
                }
                (Source::Row(_), Pose::Primal) | (Source::Bound, _) => {}
            }
        }
        for ((&at, value), scale) in layout.equalities.iter().zip(y).zip(self.scale.dual()) {
            let value = value * scale / tau;
            match layout.pose {
                Pose::Primal => *kernel::at_mut(&mut rows, at as usize, SITE)? = value,
                Pose::Dual => *kernel::at_mut(&mut columns, at as usize, SITE)? -= value,
            }
        }
        Ok(Pair {
            x: columns,
            y: rows,
        })
    }
}

#[derive(Clone, Copy)]
enum Offsets {
    Point,
    Ray,
}

// `A x - s = 0` with a slack `s` in the row's interval, or `A x = b` where that is one point.
fn primal(
    problem: &problem::Problem,
    columns: &[problem::Interval],
    rows: &[problem::Interval],
) -> Result<(Draft, Vec<u32>), session::InvariantError> {
    let mut draft = Draft::default();
    let mut equalities = Vec::new();
    let mut renumbered = vec![None; rows.len()];
    for ((row, side), slot) in (0_u32..).zip(rows).zip(&mut renumbered) {
        if !side.open() {
            *slot = Some(slot::Row::from_slot(kernel::narrow(
                equalities.len(),
                SITE,
            )?));
            equalities.push(row);
            draft.rhs.push(if side.fixed() { side.lower } else { 0.0 });
        }
    }

    for ((column, &side), &cost) in (0_u32..).zip(columns).zip(&problem.cost) {
        if side.fixed() {
            continue;
        }
        let mut entries = Vec::new();
        for (row, value) in problem.by_column.line(column).into_iter().flatten() {
            if let Some(at) = kernel::at(&renumbered, row.slot(), SITE)? {
                entries.push((at, value));
            }
        }
        draft.push(Source::Column(column), entries, cost, side)?;
    }
    for ((row, &side), at) in (0_u32..).zip(rows).zip(renumbered) {
        if let Some(at) = at.filter(|_| !side.fixed()) {
            draft.push(Source::Row(row), [(at, -1.0)], 0.0, side)?;
        }
    }
    Ok((draft, equalities))
}

// `Aᵀy + z = c` with one multiplier per finite side, negated into a minimisation. The columns are
// already measured from a finite side, so that side's multiplier costs nothing.
fn dual(
    problem: &problem::Problem,
    columns: &[problem::Interval],
    rows: &[problem::Interval],
) -> Result<(Draft, Vec<u32>), session::InvariantError> {
    let mut draft = Draft::default();
    let mut equalities = Vec::new();
    let mut renumbered = vec![None; columns.len()];
    for (((column, side), &cost), slot) in (0_u32..)
        .zip(columns)
        .zip(&problem.cost)
        .zip(&mut renumbered)
    {
        if !side.fixed() {
            *slot = Some(slot::Row::from_slot(kernel::narrow(
                equalities.len(),
                SITE,
            )?));
            equalities.push(column);
            draft.rhs.push(cost);
        }
    }

    for (row, &side) in (0_u32..).zip(rows) {
        let mut entries = Vec::new();
        for (var, value) in problem.by_row.line(row).into_iter().flatten() {
            if let Some(at) = kernel::at(&renumbered, var.slot(), SITE)? {
                entries.push((at, value));
            }
        }
        if side.open() {
            continue;
        }
        if side.fixed() {
            let free = problem::Interval::of(None, None);
            draft.push(Source::Row(row), entries, -side.lower, free)?;
            continue;
        }
        if side.lower.is_finite() {
            draft.push(
                Source::Row(row),
                entries.iter().copied(),
                -side.lower,
                NONNEGATIVE,
            )?;
        }
        if side.upper.is_finite() {
            draft.push(Source::Row(row), entries, -side.upper, NONPOSITIVE)?;
        }
    }
    for (&side, at) in columns.iter().zip(renumbered) {
        let Some(at) = at else { continue };
        if side.lower.is_finite() {
            draft.push(Source::Bound, [(at, 1.0)], -side.lower, NONNEGATIVE)?;
        }
        if side.upper.is_finite() {
            draft.push(Source::Bound, [(at, -1.0)], side.upper, NONNEGATIVE)?;
        }
    }
    Ok((draft, equalities))
}

#[cfg(test)]
mod tests {
    use crate::barrier::{fixture, form, problem};

    // One column of every kind, an equality, a one-sided row, a range and a redundant row.
    fn mixed() -> problem::Problem {
        let program = fixture::program(
            &[
                (Some(1), None),
                (None, Some(6)),
                (Some(-2), Some(3)),
                (None, None),
                (Some(4), Some(4)),
            ],
            &[
                (vec![(0, 1), (3, 2)], (Some(3), Some(3))),
                (vec![(1, 1), (2, -1), (4, 1)], (Some(1), None)),
                (vec![(0, 1), (1, 1), (2, 1)], (Some(-9), Some(9))),
                (vec![(2, 1)], (Some(-2), Some(3))),
            ],
            &[1, -1, 2, 0, 5],
            0,
        );

        problem::Problem::read(&program.model, program.objective).unwrap()
    }

    #[test]
    fn each_pose_has_one_equality_per_row_or_column_that_can_move() {
        let problem = mixed();
        let primal = form::Form::new(&problem, form::Pose::Primal).unwrap();
        let dual = form::Form::new(&problem, form::Pose::Dual).unwrap();
        let boxed = |form: &form::Form| {
            form.domains
                .iter()
                .filter(|domain| matches!(domain, form::Domain::Boxed(_)))
                .count()
        };

        // Primal: the free column twice, three others, and slacks for the last two rows.
        assert_eq!((primal.equations(), primal.cost.len()), (3, 7));
        assert_eq!(boxed(&primal), 2);
        // Dual: two for the equality, one, two for the range, and four finite column sides.
        assert_eq!((dual.equations(), dual.cost.len()), (4, 9));
        assert_eq!(boxed(&dual), 0);
        assert_eq!(form::shorter(&problem), form::Pose::Primal);
    }

    // Any standard-form `x` with `A x = b` must map to a model point whose row activities match
    // its slacks, and a ray must map without the offsets.
    #[test]
    fn the_primal_pose_maps_back_to_the_model_with_its_offsets() {
        let problem = mixed();
        let form = form::Form::new(&problem, form::Pose::Primal).unwrap();
        let zero = vec![0.0; form.equations()];
        let still = vec![0.0; form.cost.len()];
        let at_anchor = form.recover(still.iter().copied(), &zero, 1.0).unwrap();

        assert_eq!(at_anchor.x, [1.0, 6.0, -2.0, 0.0, 4.0]);

        let ones = vec![1.0; form.cost.len()];
        let point = form.recover(ones.iter().copied(), &zero, 1.0).unwrap();
        let ray = form.recover_ray(ones.iter().copied(), &zero).unwrap();
        for ((point, ray), anchor) in point.x.iter().zip(&ray.x).zip(&at_anchor.x) {
            assert_eq!(point - anchor, *ray);
        }
        let signs: Vec<f64> = ray
            .x
            .iter()
            .map(|&step| f64::from(step.total_cmp(&0.0) as i8))
            .collect();
        assert_eq!(signs, [1.0, -1.0, 1.0, 0.0, 0.0]);
    }

    // The dual pose reads the model's primal off its multipliers, divided by `tau`.
    #[test]
    fn the_dual_pose_maps_multipliers_to_columns_and_columns_to_rows() {
        let problem = mixed();
        let form = form::Form::new(&problem, form::Pose::Dual).unwrap();
        let x = vec![0.0; form.cost.len()];
        let y = vec![1.0; form.equations()];
        let near = form.recover(x.iter().copied(), &y, 2.0).unwrap();
        let far = form.recover(x.iter().copied(), &y, 1.0).unwrap();
        let anchors = [1.0, 6.0, -2.0, 0.0, 4.0];

        assert_eq!(near.y, [0.0; 4]);
        for ((near, far), anchor) in near.x.iter().zip(&far.x).zip(anchors) {
            assert_eq!(2.0 * (near - anchor), far - anchor);
        }
        assert_eq!(far.x.last(), Some(&4.0));
    }
}
