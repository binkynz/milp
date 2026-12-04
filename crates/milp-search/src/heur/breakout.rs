//! Weighted-violation breakout feasibility repair over cover and side constraints.
//!
//! # References
//!
//! - P. Morris (1993). The breakout method for escaping from local minima. In Proc. AAAI-93, AAAI Press, pp. 40-45.
//! - Bjørnar Luteberget, Giorgio Sartor (2023). Feasibility Jump: an LP-free Lagrangian MIP heuristic. Mathematical Programming Computation 15(2):365-388.

pub mod frame {
    //! Reusable structural frame shared across breakout repair runs on a level.

    use std::sync::Arc;

    use milp_core::lp::structure::opening;
    use milp_core::space::point;

    use crate::heur::improvement;

    /// Immutable problem layout, detected openers, and row/column role shape shared by breakout
    /// repairs over one problem and hold set.
    #[derive(Clone, Debug)]
    pub struct Frame {
        layout: Arc<improvement::Layout>,
        openers: opening::Openers,
        shape: shape::Shape,
    }

    impl Frame {
        /// Builds a reusable breakout frame from `layout` and detected `openers`.
        pub fn new(layout: Arc<improvement::Layout>, openers: opening::Openers) -> Frame {
            let shape = shape::Shape::new(&layout, &openers);

            Frame {
                layout,
                openers,
                shape,
            }
        }

        /// Returns total entries read to detect openers and classify the row/column shape.
        pub fn read(&self) -> u64 {
            self.shape.read().saturating_add(self.openers.read())
        }

        /// Returns `true` when the problem contains side rows outside cover, gating, defining, and
        /// level rows that a cover move can violate.
        pub fn sided(&self) -> bool {
            self.shape.sided()
        }

        /// Returns the shared problem layout.
        pub fn layout(&self) -> &Arc<improvement::Layout> {
            &self.layout
        }

        // The start put into its boxes and its indicator records: each value clamped into its box,
        // and each column a literal at one or more forces set to zero where its box allows; none when
        // a value leaves i64.
        pub(crate) fn kept(&self, start: &point::Point) -> Option<point::Point> {
            let width = self.layout.width();
            let clamped: Vec<i128> = (0..width)
                .map(|column| {
                    let (lower, upper) = self.layout.range(column);
                    start.values().get(column).map_or(lower, |value| {
                        i128::from(*value).clamp(lower, upper.max(lower))
                    })
                })
                .collect();
            let values: Vec<i64> = (0..width)
                .map(|column| {
                    let value = clamped.get(column).copied().unwrap_or(0);
                    let forced = self
                        .layout
                        .forced_by(column)
                        .iter()
                        .any(|literal| clamped.get(*literal).is_some_and(|value| *value >= 1));
                    let zeroed = match forced && self.layout.range(column).0 <= 0 {
                        true => 0,
                        false => value,
                    };
                    i64::try_from(zeroed).ok()
                })
                .collect::<Option<Vec<i64>>>()?;

            Some(point::Point::new(values))
        }

        // A steering point's value per column, zero where it has none; none for a point of another
        // width than the problem's.
        pub(crate) fn steered(&self, steer: Option<&point::Relaxed>) -> Option<Vec<f64>> {
            steer
                .filter(|point| point.width() == self.layout.width())
                .map(|point| {
                    self.layout
                        .problem()
                        .columns()
                        .iter()
                        .map(|(column, _)| point.value(column).unwrap_or(0.0))
                        .collect()
                })
        }

        // Every column at the bottom of its box.
        pub(crate) fn lowest(&self) -> Option<point::Point> {
            (0..self.layout.width())
                .map(|column| i64::try_from(self.layout.range(column).0).ok())
                .collect::<Option<Vec<i64>>>()
                .map(point::Point::new)
        }

        pub(crate) fn openers(&self) -> &opening::Openers {
            &self.openers
        }

        pub(crate) fn shape(&self) -> &shape::Shape {
            &self.shape
        }
    }

    pub(crate) mod shape {
        use milp_core::lp::propagation::activity::lists;
        use milp_core::lp::structure::opening;
        use milp_core::model::column;

        use crate::heur::breakout::frame::{class, role};
        use crate::heur::improvement;

        // The problem's rows and columns as the repair reads them: each row's class (an opening column's
        // rows gate; a row with a positive lower side, every term positive over integer columns whose
        // lower bound is zero and fewer than half of them opening columns, is a cover row unless half or more of its columns lie in a shorter such
        // row already taken); each column's role, the opening columns gating each column,
        // each row's terms on columns of no cover row (the ones completion may move), and for each
        // column of no cover row the equality defining it from the cover rows' columns and columns
        // defined before it. The entries read are counted.
        #[derive(Clone, Debug)]
        pub(crate) struct Shape {
            classes: Vec<class::Class>,
            roles: Vec<role::Role>,
            gates: lists::Lists<usize>,
            free: lists::Lists<(usize, i64)>,
            covers: lists::Lists<(usize, i64)>,
            defined: Vec<Option<(usize, i64)>>,
            defining: Vec<Option<(usize, i64)>>,
            order: Vec<usize>,
            sided: bool,
            read: u64,
        }

        impl Shape {
            pub(crate) fn new(layout: &improvement::Layout, openers: &opening::Openers) -> Shape {
                let (width, height) = (layout.width(), layout.height());
                let problem = layout.problem();
                let gating = openers
                    .openers()
                    .iter()
                    .flat_map(|opener| opener.rows().iter().map(|(row, _)| row.slot()))
                    .fold(vec![false; height], |mut gating, row| {
                        if let Some(entry) = gating.get_mut(row) {
                            *entry = true;
                        }
                        gating
                    });
                let kinds: Vec<bool> = problem
                    .columns()
                    .iter()
                    .map(|(_, listed)| listed.integrality() == column::Integrality::Integer)
                    .collect();
                let opening =
                    openers
                        .openers()
                        .iter()
                        .fold(vec![false; width], |mut opening, opener| {
                            if let Some(entry) = opening.get_mut(opener.column().slot()) {
                                *entry = true;
                            }
                            opening
                        });
                let shaped: Vec<bool> = (0..height)
                    .map(|row| {
                        let (lower, _) = layout.side(row);
                        let terms = layout.terms(row);
                        !gating.get(row).copied().unwrap_or(false)
                            && lower > 0
                            && lower < improvement::Layout::OPEN
                            && !terms.is_empty()
                            && terms
                                .iter()
                                .filter(|(column, _)| {
                                    opening.get(column.slot()).copied().unwrap_or(false)
                                })
                                .count()
                                .saturating_mul(2)
                                < terms.len()
                            && terms.iter().all(|(column, a)| {
                                *a > 0
                                    && kinds.get(column.slot()).copied().unwrap_or(false)
                                    && layout.range(column.slot()).0 == 0
                            })
                    })
                    .collect();
                // Of the rows of cover shape, the shortest first claim their columns, and a row whose
                // columns are half or more claimed already (a requirement summed over the cover rows'
                // columns) is a side row.
                let mut order: Vec<(usize, usize)> = (0..height)
                    .filter(|row| shaped.get(*row).copied().unwrap_or(false))
                    .map(|row| (layout.terms(row).len(), row))
                    .collect();
                order.sort_unstable();
                let mut claimed = vec![false; width];
                let mut cover = vec![false; height];
                for (length, row) in order {
                    let taken = layout
                        .terms(row)
                        .iter()
                        .filter(|(column, _)| claimed.get(column.slot()).copied().unwrap_or(false))
                        .count();
                    if taken.saturating_mul(2) >= length {
                        continue;
                    }
                    for (column, _) in layout.terms(row) {
                        if let Some(entry) = claimed.get_mut(column.slot()) {
                            *entry = true;
                        }
                    }
                    if let Some(entry) = cover.get_mut(row) {
                        *entry = true;
                    }
                }
                let classes: Vec<class::Class> = (0..height)
                    .map(|row| {
                        match (
                            gating.get(row).copied().unwrap_or(false),
                            cover.get(row).copied().unwrap_or(false),
                        ) {
                            (true, _) => class::Class::Gate,
                            (false, true) => class::Class::Cover,
                            (false, false) => class::Class::Side,
                        }
                    })
                    .collect();
                let mut roles = vec![role::Role::Other; width];
                for opener in openers.openers() {
                    if let Some(entry) = roles.get_mut(opener.column().slot()) {
                        *entry = role::Role::Opener;
                    }
                }
                // A column of a cover row is the cover's, even where it also opens others.
                for (row, class) in classes.iter().enumerate() {
                    if *class == class::Class::Cover {
                        for (column, _) in layout.terms(row) {
                            if let Some(entry) = roles.get_mut(column.slot()) {
                                *entry = role::Role::Cover;
                            }
                        }
                    }
                }
                let gates = lists::Lists::of(width, || {
                    openers.openers().iter().flat_map(|opener| {
                        opener
                            .gated()
                            .iter()
                            .map(move |(column, _)| (column.slot(), opener.column().slot()))
                    })
                });
                let free = lists::Lists::of(height, || {
                    (0..height).flat_map(|row| {
                        layout
                            .terms(row)
                            .iter()
                            .filter(|(column, _)| {
                                roles.get(column.slot()) != Some(&role::Role::Cover)
                            })
                            .map(move |(column, a)| (row, (column.slot(), *a)))
                    })
                });
                let covers = lists::Lists::of(width, || {
                    (0..height)
                        .filter(|row| classes.get(*row) == Some(&class::Class::Cover))
                        .flat_map(|row| {
                            layout
                                .terms(row)
                                .iter()
                                .map(move |(column, a)| (column.slot(), (row, *a)))
                        })
                });
                // An equality defines the one column it holds, of neither a cover row nor an opening
                // column, that no other equality defines yet; read again until no more are found, so a total of columns that are
                // themselves defined is defined too.
                let mut defined: Vec<Option<(usize, i64)>> = vec![None; width];
                let mut order: Vec<usize> = Vec::new();
                let mut used = vec![false; height];
                let mut passes = 0_usize;
                loop {
                    let mut found = false;
                    for row in 0..height {
                        let (lower, upper) = layout.side(row);
                        if used.get(row).copied().unwrap_or(true)
                            || lower != upper
                            || classes.get(row) != Some(&class::Class::Side)
                        {
                            continue;
                        }
                        let open: Vec<(usize, i64)> = free
                            .get(row)
                            .iter()
                            .copied()
                            .filter(|(column, _)| {
                                roles.get(*column) == Some(&role::Role::Other)
                                    && defined.get(*column).copied().flatten().is_none()
                            })
                            .collect();
                        if let [(column, a)] = open.as_slice()
                            && let Some(entry) = defined.get_mut(*column)
                        {
                            *entry = Some((row, *a));
                            order.push(*column);
                            if let Some(entry) = used.get_mut(row) {
                                *entry = true;
                            }
                            found = true;
                        }
                    }
                    passes = passes.saturating_add(1);
                    if !found {
                        break;
                    }
                }
                let defining = defined.iter().enumerate().fold(
                    vec![None; height],
                    |mut defining, (column, definition)| {
                        if let Some((row, a)) = definition
                            && let Some(entry) = defining.get_mut(*row)
                        {
                            *entry = Some((column, *a));
                        }
                        defining
                    },
                );
                let levels: Vec<usize> = problem
                    .objectives()
                    .levels()
                    .filter_map(|(_, level)| level.row())
                    .map(|row| row.slot())
                    .collect();
                let sided = (0..height).any(|row| {
                    classes.get(row) == Some(&class::Class::Side)
                        && defining.get(row).copied().flatten().is_none()
                        && !levels.contains(&row)
                });
                // The terms are read to class the rows, once more to list the free terms, once for the
                // cover rows' columns, and the free terms once per pass of the definitions.
                let read = u64::try_from(
                    layout
                        .entries()
                        .saturating_mul(3)
                        .saturating_add(free.len().saturating_mul(passes))
                        .saturating_add(height),
                )
                .unwrap_or(u64::MAX);

                Shape {
                    classes,
                    roles,
                    gates,
                    free,
                    covers,
                    defined,
                    defining,
                    order,
                    sided,
                    read,
                }
            }

            pub(crate) fn read(&self) -> u64 {
                self.read
            }

            pub(crate) fn class(&self, row: usize) -> class::Class {
                self.classes.get(row).copied().unwrap_or_default()
            }

            pub(crate) fn role(&self, column: usize) -> role::Role {
                self.roles.get(column).copied().unwrap_or_default()
            }

            // The opening columns gating the column.
            pub(crate) fn gates(&self, column: usize) -> &[usize] {
                self.gates.get(column)
            }

            // The row's terms on columns of no cover row.
            pub(crate) fn free(&self, row: usize) -> &[(usize, i64)] {
                self.free.get(row)
            }

            // The cover rows the column lies in, with its coefficient there.
            pub(crate) fn covers(&self, column: usize) -> &[(usize, i64)] {
                self.covers.get(column)
            }

            // The equality defining the column and the column's coefficient there: an equality whose only
            // term off the cover rows' columns is this column.
            pub(crate) fn definition(&self, column: usize) -> Option<(usize, i64)> {
                self.defined.get(column).copied().flatten()
            }

            // The defined columns, each after the columns its equality reads.
            pub(crate) fn order(&self) -> &[usize] {
                &self.order
            }

            // The column the row defines and its coefficient there.
            pub(crate) fn defines(&self, row: usize) -> Option<(usize, i64)> {
                self.defining.get(row).copied().flatten()
            }

            // Whether some row is none of a cover row, a gating row, an equality defining a column and a
            // level's row: a row a cover can break.
            pub(crate) fn sided(&self) -> bool {
                self.sided
            }

            pub(crate) fn rows(&self) -> usize {
                self.classes.len()
            }
        }
    }

    pub(crate) mod class {
        // A cover row (at least a positive amount of nonnegative integer columns), a row gating columns
        // on an opening column, or any other row.
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        pub(crate) enum Class {
            Cover,
            Gate,
            #[default]
            Side,
        }
    }

    pub(crate) mod role {
        // A column of a cover row, an opening column, or any other, which only completion moves.
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        pub(crate) enum Role {
            Cover,
            Opener,
            #[default]
            Other,
        }
    }
}

pub(crate) mod completion {
    //! Settle the columns no move chooses (totals, slacks, opening columns) row by row after each move, on the exact activities, because each such column follows from the moved ones through a row it alone can mend, and reading a long defining row again for each move would cost its length every time.

    use std::collections::BTreeSet;

    use milp_core::lp::propagation::activity;

    use crate::heur::breakout::field;
    use crate::heur::breakout::frame::{class, shape};
    use crate::heur::improvement::place;

    // After the columns given moved: each row of theirs left outside its range, but a cover row, is
    // mended by one of its terms off the cover rows' columns, moved by the least that brings the row
    // into its range, within its box, keeping the indicator records (a literal raised to one first
    // zeroes the columns it forces); among those terms the one whose move breaks the fewest of its
    // other rows, then the cheapest, then the first. Each column moves at most once, and the rows
    // of every column it moved are read again, up to `STEPS` mends. A row no term can mend is left
    // broken, for the weights.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Completion<'c> {
        shape: &'c shape::Shape,
        costs: &'c [i64],
    }

    impl<'c> Completion<'c> {
        const STEPS: usize = 65_536;
        // A column in more rows than this is not read for the rows its move would break.
        const DENSE: usize = 256;

        pub(crate) fn new(shape: &'c shape::Shape, costs: &'c [i64]) -> Completion<'c> {
            Completion { shape, costs }
        }

        // The opening columns gating the columns given that now gate nothing above zero closed, where
        // closing costs nothing at the level and breaks no row; the columns closed.
        pub(crate) fn release(&self, field: &mut field::Field, moved: &[usize]) -> Vec<usize> {
            let mut gates: Vec<usize> = moved
                .iter()
                .filter(|column| field.value(**column) == 0)
                .flat_map(|column| self.shape.gates(*column).iter().copied())
                .collect();
            gates.sort_unstable();
            gates.dedup();
            let mut closed = Vec::new();
            for gate in gates {
                if field.value(gate) < 1
                    || field.range(gate).0 > 0
                    || self.costs.get(gate).is_some_and(|cost| *cost < 0)
                {
                    continue;
                }
                let rows = field.rows_of(gate).to_vec();
                field.charge(rows.len());
                let change = field.value(gate).saturating_neg();
                let breaks = rows.iter().any(|(row, a)| {
                    field.shortfall(*row) == 0
                        && place::Place::short(
                            field
                                .activity(*row)
                                .saturating_add(i128::from(*a).saturating_mul(change)),
                            field.side(*row),
                        ) != 0
                });
                if !breaks && field.set(gate, 0) {
                    closed.push(gate);
                }
            }

            closed
        }

        pub(crate) fn run(&self, field: &mut field::Field, moved: &[usize]) {
            self.settle(field, moved, None);
        }

        // As `run`, with each side row that is no equality defining a column set aside in `later`
        // for `rows` to mend once, so a total that moves with every refill does not have every row
        // reading it mended each time.
        pub(crate) fn deferring(
            &self,
            field: &mut field::Field,
            moved: &[usize],
            later: &mut BTreeSet<usize>,
        ) {
            self.settle(field, moved, Some(later));
        }

        // The rows given mended, as `run` mends the rows of the columns it is given.
        pub(crate) fn rows(&self, field: &mut field::Field, rows: BTreeSet<usize>) {
            let queue = activity::Queue::of(field.height(), rows);
            let mut mending = mending::Mending::new(queue, BTreeSet::new());
            self.mend(field, &mut mending, None, usize::MAX);
        }

        fn settle(
            &self,
            field: &mut field::Field,
            moved: &[usize],
            later: Option<&mut BTreeSet<usize>>,
        ) {
            let mut mending = self.begin(field, moved);
            self.mend(field, &mut mending, later, usize::MAX);
        }

        // The completion `run` makes after the columns given moved, before it reads a row.
        pub(crate) fn begin(&self, field: &field::Field, moved: &[usize]) -> mending::Mending {
            let queue = activity::Queue::of(
                field.height(),
                moved
                    .iter()
                    .flat_map(|column| field.rows_of(*column).iter().map(|(row, _)| *row)),
            );
            let done: BTreeSet<usize> = moved.iter().copied().collect();

            mending::Mending::new(queue, done)
        }

        // The completion carried on for up to `rows` rows read; whether it has ended. Run to its end a
        // slice at a time, it makes the moves `run` makes in one call.
        pub(crate) fn resume(
            &self,
            field: &mut field::Field,
            mending: &mut mending::Mending,
            rows: usize,
        ) -> bool {
            self.mend(field, mending, None, rows);

            mending.finished()
        }

        fn mend(
            &self,
            field: &mut field::Field,
            mending: &mut mending::Mending,
            mut later: Option<&mut BTreeSet<usize>>,
            rows: usize,
        ) {
            let mut read = 0_usize;
            while read < rows
                && let Some(row) = mending.take()
            {
                read = read.saturating_add(1);
                if mending.steps() >= Completion::STEPS {
                    mending.stop();
                    break;
                }
                if field.shortfall(row) == 0 || self.shape.class(row) == class::Class::Cover {
                    continue;
                }
                if self.shape.class(row) == class::Class::Side
                    && self.shape.defines(row).is_none()
                    && let Some(later) = later.as_mut()
                {
                    later.insert(row);
                    continue;
                }
                let Some((column, value)) = self.best(field, row, mending.done()) else {
                    continue;
                };
                mending.step();
                let forced: Vec<usize> = match value >= 1 && !field.allowed(column, value) {
                    true => self.forced(field, column),
                    false => Vec::new(),
                };
                for other in &forced {
                    if field.set(*other, 0) {
                        mending.moved(*other);
                        mending.queue(field.rows_of(*other).iter().map(|(row, _)| *row));
                    }
                }
                if field.allowed(column, value) && field.set(column, value) {
                    mending.moved(column);
                    mending.queue(field.rows_of(column).iter().map(|(row, _)| *row));
                }
            }
        }

        // The columns the literal forces to zero that stand away from zero.
        fn forced(&self, field: &field::Field, literal: usize) -> Vec<usize> {
            field
                .forces(literal)
                .iter()
                .copied()
                .filter(|column| field.value(*column) != 0 && field.range(*column).0 <= 0)
                .collect()
        }

        // The term of the row to move and its value, as the type says; none when no term can mend it.
        fn best(
            &self,
            field: &mut field::Field,
            row: usize,
            done: &BTreeSet<usize>,
        ) -> Option<(usize, i128)> {
            let short = field.shortfall(row);
            let activity = field.activity(row);
            let side = field.side(row);
            // An equality defining a column is mended by that column alone, and a defined column
            // moves only to follow its equality.
            let free: Vec<(usize, i64)> = match self.shape.defines(row) {
                Some((column, b)) => vec![(column, b)],
                None => self
                    .shape
                    .free(row)
                    .iter()
                    .copied()
                    .filter(|(column, _)| self.shape.definition(*column).is_none())
                    .collect(),
            };
            field.charge(free.len());
            let mut best: Option<((usize, u128, usize), (usize, i128))> = None;
            for (column, a) in free {
                if done.contains(&column) || a == 0 {
                    continue;
                }
                let a = i128::from(a);
                let change = match (short > 0) == (a > 0) {
                    true => Completion::ceiling(short, a),
                    false => Completion::floor(short, a),
                };
                let after = activity.saturating_add(a.saturating_mul(change));
                let now = field.value(column);
                let value = now.saturating_add(change);
                let (lower, upper) = field.range(column);
                if change == 0
                    || place::Place::short(after, side) != 0
                    || value < lower
                    || value > upper
                {
                    continue;
                }
                // A literal the records keep below one may still rise once the columns it forces
                // are at zero.
                if !field.allowed(column, value) && !self.lifts(field, column, value) {
                    continue;
                }
                let harm = self.harm(field, column, change, row);
                // A side row is mended only by a move that breaks nothing else, so the weights, not a
                // cascade, settle which rows give; a gating row and an equality defining a column are
                // always kept.
                let kept = self.shape.class(row) == class::Class::Gate
                    || self.shape.defines(row).is_some();
                if harm > 0 && !kept {
                    continue;
                }
                let cost = self.costs.get(column).map_or(0, |cost| {
                    i128::from(*cost).saturating_mul(change).unsigned_abs()
                });
                let key = (harm, cost, column);
                if best.as_ref().is_none_or(|(current, _)| key < *current) {
                    best = Some((key, (column, value)));
                }
            }

            best.map(|(_, chosen)| chosen)
        }

        // Whether the literal could rise to the value once the columns it forces are at zero: no
        // literal forces it in turn.
        fn lifts(&self, field: &field::Field, column: usize, value: i128) -> bool {
            field
                .forced_by(column)
                .iter()
                .all(|literal| field.value(*literal) < 1)
                && value >= 1
        }

        // How many of the column's other rows, now in their range, the change would put out of it.
        fn harm(&self, field: &mut field::Field, column: usize, change: i128, row: usize) -> usize {
            let rows = field.rows_of(column);
            if rows.len() > Completion::DENSE {
                return 0;
            }
            let read = rows.len();
            let harm = rows
                .iter()
                .filter(|(other, a)| {
                    *other != row
                        && field.shortfall(*other) == 0
                        && place::Place::short(
                            field
                                .activity(*other)
                                .saturating_add(i128::from(*a).saturating_mul(change)),
                            field.side(*other),
                        ) != 0
                })
                .count();
            field.charge(read);

            harm
        }

        // The least integer t with a·t at least n, for a positive a, or at most n, for a negative a.
        fn ceiling(n: i128, a: i128) -> i128 {
            match a > 0 {
                true => n.saturating_neg().div_euclid(a).saturating_neg(),
                false => n.div_euclid(a),
            }
        }

        // The greatest integer t with a·t at most n, for a positive a, or at least n, for a negative
        // a.
        fn floor(n: i128, a: i128) -> i128 {
            match a > 0 {
                true => n.div_euclid(a),
                false => n.saturating_neg().div_euclid(a.saturating_neg()),
            }
        }
    }

    pub(crate) mod mending {
        use std::collections::BTreeSet;

        use milp_core::lp::propagation::activity;

        // The rows still to read (the lowest first), the columns moved, which no mend moves again, and the
        // mends made so far.
        #[derive(Clone, Debug)]
        pub(crate) struct Mending {
            queue: activity::Queue,
            done: BTreeSet<usize>,
            steps: usize,
        }

        impl Mending {
            pub(crate) fn new(queue: activity::Queue, done: BTreeSet<usize>) -> Mending {
                Mending {
                    queue,
                    done,
                    steps: 0,
                }
            }

            // The lowest row still to read, taken off the queue.
            pub(crate) fn take(&mut self) -> Option<usize> {
                self.queue.pop_first()
            }

            // The rows given read later.
            pub(crate) fn queue(&mut self, rows: impl IntoIterator<Item = usize>) {
                for row in rows {
                    self.queue.insert(row);
                }
            }

            // Whether no row is left to read.
            pub(crate) fn finished(&self) -> bool {
                self.queue.is_empty()
            }

            // Every row left unread: the completion has made all its mends.
            pub(crate) fn stop(&mut self) {
                self.queue.clear();
            }

            pub(crate) fn done(&self) -> &BTreeSet<usize> {
                &self.done
            }

            pub(crate) fn moved(&mut self, column: usize) {
                self.done.insert(column);
            }

            pub(crate) fn steps(&self) -> usize {
                self.steps
            }

            pub(crate) fn step(&mut self) {
                self.steps = self.steps.saturating_add(1);
            }
        }
    }
}
pub(crate) mod covering {
    //! Greedy set cover by lazy evaluation.
    //!
    //! # References
    //!
    //! - V. Chvátal (1979). A greedy heuristic for the set-covering problem. Mathematics of Operations Research 4(3):233-235.
    //! - Michel Minoux (1978). Accelerated greedy algorithms for maximizing submodular set functions. In Optimization Techniques, Lecture Notes in Control and Information Sciences 7, Springer, pp. 234-243.

    use std::collections::{BTreeMap, BinaryHeap};

    use crate::heur::breakout::frame::{class, shape};
    use crate::heur::breakout::{completion, field};
    use crate::heur::steered::shortfall::ranked;

    // The cover the rounds start from, on the exact activities: while a cover row still lacks some of
    // its lower side, the closed opening column whose gated columns could supply the most of what the
    // short rows lack, at most each column's capacity, per unit of its cost plus one, is opened
    // (scores read lazily: the best by its last reading is read again and opened only while it still
    // ranks first), and what it could supply is taken off what those rows lack. Nothing is filled
    // here: once no row lacks anything, or no opening column helps, the short rows are refilled. A
    // steering point, when the caller has one, breaks ties between equal scores only: the opening
    // column it puts higher first.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Covering<'c> {
        shape: &'c shape::Shape,
        openers: &'c milp_core::lp::structure::opening::Openers,
        steer: Option<&'c [f64]>,
    }

    impl<'c> Covering<'c> {
        pub(crate) fn new(
            shape: &'c shape::Shape,
            openers: &'c milp_core::lp::structure::opening::Openers,
            steer: Option<&'c [f64]>,
        ) -> Covering<'c> {
            Covering {
                shape,
                openers,
                steer,
            }
        }

        // The steering point's value at the opener's column, zero with no point.
        fn tie(&self, index: usize) -> f64 {
            self.steer
                .zip(self.openers.openers().get(index))
                .and_then(|(steer, opener)| steer.get(opener.column().slot()).copied())
                .filter(|value| value.is_finite())
                .unwrap_or(0.0)
        }

        // What each short cover row lacks.
        pub(crate) fn lacking(&self, field: &mut field::Field) -> BTreeMap<usize, i128> {
            field.charge(self.shape.rows());
            (0..self.shape.rows())
                .filter(|row| self.shape.class(*row) == class::Class::Cover)
                .filter_map(|row| {
                    let short = field.shortfall(row);
                    (short > 0).then_some((row, short))
                })
                .collect()
        }

        // The scored openers.
        pub(crate) fn heap(
            &self,
            field: &mut field::Field,
            lacking: &BTreeMap<usize, i128>,
        ) -> BinaryHeap<ranked::Ranked> {
            (0..self.openers.openers().len())
                .filter_map(|index| {
                    self.score(field, lacking, index)
                        .map(|score| ranked::Ranked::tied(score, self.tie(index), index))
                })
                .collect()
        }

        // One opening, with what it could supply taken off what the rows lack; false when no opener
        // helps.
        pub(crate) fn open(
            &self,
            field: &mut field::Field,
            heap: &mut BinaryHeap<ranked::Ranked>,
            lacking: &mut BTreeMap<usize, i128>,
            completion: &completion::Completion<'_>,
        ) -> bool {
            loop {
                let Some(top) = heap.pop() else {
                    return false;
                };
                let Some(score) = self.score(field, lacking, top.index()) else {
                    continue;
                };
                if heap.peek().is_some_and(|next| next.score() > score) {
                    heap.push(ranked::Ranked::tied(
                        score,
                        self.tie(top.index()),
                        top.index(),
                    ));
                    continue;
                }
                let Some(opener) = self.openers.openers().get(top.index()) else {
                    continue;
                };
                let column = opener.column().slot();
                let forced: Vec<usize> = field.forces(column).to_vec();
                for other in &forced {
                    if field.value(*other) != 0 && field.range(*other).0 <= 0 {
                        field.set(*other, 0);
                    }
                }
                if !field.allowed(column, 1) || !field.set(column, 1) {
                    continue;
                }
                completion.run(field, &[[column].as_slice(), &forced].concat());
                for (gated, capacity) in opener.gated() {
                    for (row, a) in self.shape.covers(gated.slot()) {
                        if let Some(need) = lacking.get_mut(row) {
                            *need = need
                                .saturating_sub(capacity.saturating_mul(i128::from(*a)).min(*need));
                        }
                    }
                }
                lacking.retain(|_, need| *need > 0);
                return true;
            }
        }

        // What the opener's gated columns could supply of what the rows lack, over its cost plus one;
        // none when closed for good, already open or of no help.
        fn score(
            &self,
            field: &mut field::Field,
            lacking: &BTreeMap<usize, i128>,
            index: usize,
        ) -> Option<f64> {
            let opener = self.openers.openers().get(index)?;
            let column = opener.column().slot();
            if field.value(column) >= 1 || field.range(column).1 < 1 {
                return None;
            }
            let mut covered = 0_i128;
            let mut read = 0_usize;
            for (gated, capacity) in opener.gated() {
                let rows = self.shape.covers(gated.slot());
                read = read.saturating_add(rows.len());
                for (row, a) in rows {
                    if let Some(need) = lacking.get(row) {
                        covered = covered
                            .saturating_add(capacity.saturating_mul(i128::from(*a)).min(*need));
                    }
                }
            }
            field.charge(read);
            if covered <= 0 {
                return None;
            }

            Some(covered as f64 / (field.cost(column).max(0) as f64 + 1.0))
        }
    }

    pub(crate) mod opening {
        use std::collections::{BTreeMap, BTreeSet};

        use milp_core::lp::structure::opening;

        use crate::heur::breakout::field::pressure;
        use crate::heur::breakout::frame::{class, shape};
        use crate::heur::breakout::{completion, field, refill};

        // The closed opening columns that can open, each scored by how much its gated columns in the cover
        // rows a round reached would ease the weighted rows (the pull against them, and how far each
        // undercuts the dearest pull its cover row now uses, summed) less its own pull, the best first, only those that score above zero: at least `count` of them, and more
        // while what their gated columns could move the broken rows by, each at most what its cover rows
        // ask of it, falls short of what those rows lack; the entries read are counted.
        #[derive(Clone, Copy, Debug)]
        pub(crate) struct Opening<'c> {
            shape: &'c shape::Shape,
            openers: &'c opening::Openers,
            pressure: &'c pressure::Pressure,
        }

        impl<'c> Opening<'c> {
            // What the rows lack opens at most this many times the count.
            const WIDEST: usize = 4;

            pub(crate) fn new(
                shape: &'c shape::Shape,
                openers: &'c opening::Openers,
                pressure: &'c pressure::Pressure,
            ) -> Opening<'c> {
                Opening {
                    shape,
                    openers,
                    pressure,
                }
            }

            pub(crate) fn chosen(
                &self,
                field: &mut field::Field,
                touched: &BTreeSet<usize>,
                count: usize,
            ) -> Vec<usize> {
                // What the side rows short of their lower side lack; a row above its upper side asks for
                // no more opening columns than the count, since opening adds no supply that lowers it.
                let lacking: i128 = field
                    .broken()
                    .iter()
                    .filter(|row| self.shape.class(**row) == class::Class::Side)
                    .map(|row| field.shortfall(*row).max(0))
                    .fold(0, i128::saturating_add);
                // Each reached cover row's dearest pull per unit of the row among the columns it uses,
                // which a column of a closed opening column undercuts by what it pulls less.
                let mut dearest: BTreeMap<usize, f64> = BTreeMap::new();
                for row in touched {
                    let terms: Vec<(usize, i64)> = field
                        .terms(*row)
                        .iter()
                        .map(|(column, a)| (column.slot(), *a))
                        .collect();
                    field.charge(terms.len());
                    let used: Vec<(usize, i64)> = terms
                        .into_iter()
                        .filter(|(column, a)| field.value(*column) > 0 && *a > 0)
                        .collect();
                    let worst = used
                        .iter()
                        .map(|(column, a)| self.pressure.of(field, self.shape, *column) / *a as f64)
                        .fold(f64::NEG_INFINITY, f64::max);
                    if worst.is_finite() {
                        dearest.insert(*row, worst);
                    }
                }
                let mut scored: Vec<(f64, usize, i128)> = Vec::new();
                for opener in self.openers.openers() {
                    let column = opener.column().slot();
                    let (_, upper) = field.range(column);
                    if field.value(column) >= 1 || upper < 1 {
                        continue;
                    }
                    field.charge(opener.gated().len());
                    let mut score = 0.0_f64;
                    let mut reach = 0_i128;
                    for (gated, capacity) in opener.gated() {
                        let slot = gated.slot();
                        let covers = self.shape.covers(slot);
                        if !covers.iter().any(|(row, _)| touched.contains(row)) {
                            continue;
                        }
                        let asked = covers
                            .iter()
                            .map(|(row, a)| {
                                let lower = field.side(*row).0;
                                lower.saturating_add(i128::from(*a).saturating_sub(1))
                                    / i128::from(*a).max(1)
                            })
                            .max()
                            .unwrap_or(0)
                            .min(*capacity);
                        let rows = field.rows_of(slot);
                        let moved = rows
                            .iter()
                            .filter(|(row, a)| {
                                self.shape.class(*row) == class::Class::Side
                                    && (field.shortfall(*row) > 0) == (*a > 0)
                                    && field.shortfall(*row) != 0
                            })
                            .map(|(_, a)| i128::from(*a).saturating_abs().saturating_mul(asked))
                            .fold(0_i128, i128::saturating_add);
                        let read = rows.len();
                        field.charge(read);
                        reach = reach.saturating_add(moved);
                        let pull = self.pressure.of(field, self.shape, slot);
                        let undercut = covers
                            .iter()
                            .filter_map(|(row, a)| {
                                let worst = dearest.get(row)?;
                                Some((worst - pull / (*a).max(1) as f64).max(0.0))
                            })
                            .fold(0.0_f64, f64::max);
                        // A column the weights do not pull either way still counts a little, so that
                        // with every pull zero the opening column reaching most rows comes first.
                        score += (-pull).max(0.0) + undercut + 1.0e-9;
                    }
                    // The opening column's own pull: rows that count it, such as a held count of open
                    // columns, weigh against opening it.
                    let own = self.pressure.of(field, self.shape, column).max(0.0);
                    let score = score - own;
                    if score > 0.0 {
                        scored.push((score, column, reach));
                    }
                }
                scored.sort_by(|left, right| right.0.total_cmp(&left.0).then(left.1.cmp(&right.1)));
                let mut reached = 0_i128;

                scored
                    .into_iter()
                    .enumerate()
                    .take_while(|(at, (_, _, reach))| {
                        let more = *at < count
                            || (reached < lacking && *at < count.saturating_mul(Opening::WIDEST));
                        reached = reached.saturating_add(*reach);
                        more
                    })
                    .map(|(_, (_, column, _))| column)
                    .collect()
            }

            // The chosen opening columns opened, each literal clearing the columns it forces first, and
            // the reached cover rows their gated columns lie in refilled; how many opened.
            pub(crate) fn open(
                &self,
                field: &mut field::Field,
                chosen: &[usize],
                reached: &BTreeSet<usize>,
                refill: &refill::Refill<'_>,
                scratch: &mut refill::scratch::Scratch,
                completion: &completion::Completion<'_>,
            ) -> usize {
                let mut opened = 0_usize;
                let mut rows: BTreeSet<usize> = BTreeSet::new();
                for column in chosen.iter().copied() {
                    let forced: Vec<usize> = field.forces(column).to_vec();
                    for other in &forced {
                        if field.value(*other) != 0 && field.range(*other).0 <= 0 {
                            field.set(*other, 0);
                        }
                    }
                    if !field.allowed(column, 1) || !field.set(column, 1) {
                        continue;
                    }
                    completion.run(field, &[[column].as_slice(), &forced].concat());
                    opened = opened.saturating_add(1);
                    for opener in self.openers.openers() {
                        if opener.column().slot() != column {
                            continue;
                        }
                        for (gated, _) in opener.gated() {
                            rows.extend(
                                self.shape
                                    .covers(gated.slot())
                                    .iter()
                                    .map(|(row, _)| *row)
                                    .filter(|row| reached.contains(row)),
                            );
                        }
                    }
                }
                for row in rows {
                    let moved = refill.run(field, scratch, row);
                    completion.run(field, &moved);
                }

                opened
            }
        }
    }

    pub(crate) mod closing {
        use std::collections::BTreeSet;

        use milp_core::lp::structure::opening;

        use crate::heur::breakout::frame::shape;
        use crate::heur::breakout::{completion, field, refill};

        // The close-down's order and its move. The order: the open opening columns whose box lets them
        // close, the lowest in the caller's steering point first when there is one, then the least
        // supplied through their gated columns, then the costliest, then by column. The move: the column
        // and its gated columns at zero, each cover row they supplied refilled and every column settled by
        // completion; kept when every row holds and the level's objective has not risen, else taken back.
        #[derive(Clone, Copy, Debug)]
        pub(crate) struct Closing<'c> {
            shape: &'c shape::Shape,
            openers: &'c opening::Openers,
            steer: Option<&'c [f64]>,
        }

        impl<'c> Closing<'c> {
            pub(crate) fn new(
                shape: &'c shape::Shape,
                openers: &'c opening::Openers,
                steer: Option<&'c [f64]>,
            ) -> Closing<'c> {
                Closing {
                    shape,
                    openers,
                    steer,
                }
            }

            // The openers to try, the first last, so the caller pops them in order.
            pub(crate) fn order(&self, field: &mut field::Field) -> Vec<usize> {
                let mut ranked: Vec<(f64, i128, i64, usize, usize)> = Vec::new();
                for (index, opener) in self.openers.openers().iter().enumerate() {
                    let column = opener.column().slot();
                    if field.value(column) < 1 || field.range(column).0 > 0 {
                        continue;
                    }
                    field.charge(opener.gated().len());
                    let used = opener
                        .gated()
                        .iter()
                        .map(|(gated, _)| field.value(gated.slot()))
                        .fold(0_i128, i128::saturating_add);
                    let steered = self
                        .steer
                        .and_then(|steer| steer.get(column).copied())
                        .filter(|value| value.is_finite())
                        .unwrap_or(0.0);
                    ranked.push((
                        steered,
                        used,
                        field.cost(column).saturating_neg(),
                        column,
                        index,
                    ));
                }
                ranked.sort_by(|left, right| {
                    left.0.total_cmp(&right.0).then_with(|| {
                        (left.1, left.2, left.3, left.4).cmp(&(right.1, right.2, right.3, right.4))
                    })
                });

                ranked
                    .into_iter()
                    .rev()
                    .map(|(_, _, _, _, index)| index)
                    .collect()
            }

            // The opener at the index closed, kept or taken back as the type says; whether it closed.
            pub(crate) fn close(
                &self,
                field: &mut field::Field,
                refill: &refill::Refill<'_>,
                scratch: &mut refill::scratch::Scratch,
                completion: &completion::Completion<'_>,
                index: usize,
            ) -> bool {
                let Some(opener) = self.openers.openers().get(index) else {
                    return false;
                };
                let column = opener.column().slot();
                if field.value(column) < 1 {
                    return false;
                }
                let before = field.objective();
                let mark = field.mark();
                let mut moved: Vec<usize> = Vec::new();
                let mut rows: BTreeSet<usize> = BTreeSet::new();
                field.charge(opener.gated().len());
                for (gated, _) in opener.gated() {
                    let slot = gated.slot();
                    if field.value(slot) == 0 {
                        continue;
                    }
                    rows.extend(self.shape.covers(slot).iter().map(|(row, _)| *row));
                    if field.range(slot).0 > 0 || !field.set(slot, 0) {
                        field.undo(mark);
                        return false;
                    }
                    moved.push(slot);
                }
                if !field.set(column, 0) {
                    field.undo(mark);
                    return false;
                }
                moved.push(column);
                completion.run(field, &moved);
                for row in rows {
                    let refilled = refill.run(field, scratch, row);
                    completion.run(field, &refilled);
                }
                let kept = field.broken().is_empty() && field.objective() <= before;
                match kept {
                    true => field.settle(),
                    false => field.undo(mark),
                }

                kept
            }
        }
    }
}
pub(crate) mod field {
    //! Weighted-violation repair field state, row weights, pacing, and reachability.
    //!
    //! # References
    //!
    //! - P. Morris (1993). The breakout method for escaping from local minima. In Proc. AAAI-93, AAAI Press, pp. 40-45.
    //! - Bjørnar Luteberget, Giorgio Sartor (2023). Feasibility Jump: an LP-free Lagrangian MIP heuristic. Mathematical Programming Computation 15(2):365-388.

    use std::sync::Arc;

    use milp_core::model::column;
    use milp_core::space::point;
    use milp_simplex::bound;

    use crate::heur::improvement::{self, place};

    // A point of the problem under the caller's limits, every value in its box and every indicator
    // record kept, with each row's activity (`place::Place`); the rows outside their range, in the
    // order they broke; and for each row the weight its distance from its range is counted at, the
    // side it last broke on and the scale that distance is read in.
    // Every entry it reads is counted.
    #[derive(Clone, Debug)]
    pub(crate) struct Field {
        place: place::Place,
        broken: Vec<usize>,
        at: Vec<Option<usize>>,
        penalties: Vec<RowPenalty>,
        costs: Vec<i64>,
        objective: i128,
    }

    #[derive(Clone, Copy, Debug)]
    struct RowPenalty {
        weight: u64,
        side: bound::Side,
        scale: f64,
    }

    impl Default for RowPenalty {
        fn default() -> RowPenalty {
            RowPenalty {
                weight: 0,
                side: bound::Side::Lower,
                scale: 1.0,
            }
        }
    }

    impl Field {
        // The start point; none when it leaves a box or an indicator record, is not of the problem's
        // width, or an activity leaves i128.
        pub(crate) fn new(
            layout: Arc<improvement::Layout>,
            start: &point::Point,
            costs: Vec<i64>,
        ) -> Option<Field> {
            let height = layout.height();
            let place = place::Place::broken(layout, start)?;
            let objective = costs
                .iter()
                .enumerate()
                .map(|(column, cost)| i128::from(*cost).saturating_mul(place.value(column)))
                .fold(0_i128, i128::saturating_add);
            let broken: Vec<usize> = (0..height)
                .filter(|row| place.shortfall(*row) != 0)
                .collect();
            let at = broken.iter().enumerate().fold(
                vec![None; height],
                |mut at: Vec<Option<usize>>, (position, row)| {
                    if let Some(entry) = at.get_mut(*row) {
                        *entry = Some(position);
                    }
                    at
                },
            );

            Some(Field {
                place,
                broken,
                at,
                penalties: vec![RowPenalty::default(); height],
                costs,
                objective,
            })
        }

        pub(crate) fn touched(&self) -> u64 {
            self.place.touched()
        }

        pub(crate) fn charge(&mut self, entries: usize) {
            self.place.charge(entries);
        }

        pub(crate) fn value(&self, column: usize) -> i128 {
            self.place.value(column)
        }

        pub(crate) fn range(&self, column: usize) -> (i128, i128) {
            self.place.range(column)
        }

        pub(crate) fn activity(&self, row: usize) -> i128 {
            self.place.activity(row)
        }

        pub(crate) fn side(&self, row: usize) -> (i128, i128) {
            self.place.side(row)
        }

        pub(crate) fn shortfall(&self, row: usize) -> i128 {
            self.place.shortfall(row)
        }

        // How many rows the problem has.
        pub(crate) fn height(&self) -> usize {
            self.penalties.len()
        }

        pub(crate) fn rows_of(&self, column: usize) -> &[(usize, i64)] {
            self.place.rows_of(column)
        }

        pub(crate) fn terms(&self, row: usize) -> &[(column::Id, i64)] {
            self.place.terms(row)
        }

        pub(crate) fn forces(&self, literal: usize) -> &[usize] {
            self.place.forces(literal)
        }

        pub(crate) fn forced_by(&self, column: usize) -> &[usize] {
            self.place.forced_by(column)
        }

        // Whether the column at the value keeps every indicator record, a literal that forces itself
        // included, which the others' counts do not see.
        pub(crate) fn allowed(&self, column: usize, value: i128) -> bool {
            self.place.allowed(column, value)
                && (value < 1 || !self.place.forces(column).contains(&column))
        }

        // The rows outside their range, in the order they broke.
        pub(crate) fn broken(&self) -> &[usize] {
            &self.broken
        }

        // The row's weight, signed: positive when it last broke above its upper side, so that a term
        // raising it pushes it further out.
        pub(crate) fn pull(&self, row: usize) -> f64 {
            let penalty = self.penalties.get(row).copied().unwrap_or_default();
            let weight = penalty.weight as f64;
            match penalty.side {
                bound::Side::Upper => weight / penalty.scale,
                bound::Side::Lower => -weight / penalty.scale,
            }
        }

        pub(crate) fn weighted(&self, row: usize) -> bool {
            self.penalties.get(row).is_some_and(|p| p.weight > 0)
        }

        // Each row given raised by one, the side it broke on noted and its scale read again: the
        // largest of its finite sides and the magnitude given, at least one.
        pub(crate) fn raise(&mut self, rows: &[(usize, f64)]) {
            for (row, magnitude) in rows.iter().copied() {
                let short = self.place.shortfall(row);
                let (lower, upper) = self.place.side(row);
                let sides = [lower, upper]
                    .into_iter()
                    .filter(|side| side.abs() < place::Place::OPEN)
                    .map(|side| side.unsigned_abs() as f64)
                    .fold(1.0_f64, f64::max);
                if let Some(penalty) = self.penalties.get_mut(row) {
                    penalty.weight = penalty.weight.saturating_add(1);
                    penalty.side = match short < 0 {
                        true => bound::Side::Upper,
                        false => bound::Side::Lower,
                    };
                    penalty.scale = sides.max(magnitude);
                }
            }
            self.place.charge(rows.len());
        }

        // The distance of every broken row from its range in its scale, the weights left out.
        // The level's objective at the point.
        pub(crate) fn objective(&self) -> i128 {
            self.objective
        }

        pub(crate) fn cost(&self, column: usize) -> i64 {
            self.costs.get(column).copied().unwrap_or(0)
        }

        pub(crate) fn excess(&self) -> f64 {
            self.broken
                .iter()
                .map(|row| {
                    let short = self.place.shortfall(*row).unsigned_abs() as f64;
                    short / self.penalties.get(*row).map_or(1.0, |p| p.scale)
                })
                .sum()
        }

        // The column at the value, its rows' activities and the broken list moved with it; false,
        // with nothing moved, when an activity would leave i128.
        pub(crate) fn set(&mut self, column: usize, value: i128) -> bool {
            let before = self.place.value(column);
            if !self.place.set(column, value) {
                return false;
            }
            self.objective = self.objective.saturating_add(
                i128::from(self.cost(column)).saturating_mul(value.saturating_sub(before)),
            );
            self.relist(column);

            true
        }

        pub(crate) fn mark(&self) -> usize {
            self.place.mark()
        }

        // Every value as it stood at the mark, with the broken list and the objective.
        pub(crate) fn undo(&mut self, mark: usize) {
            for (column, before) in self.place.since(mark) {
                // Going back to values the point held never leaves i128.
                self.set(column, before);
            }
            self.place.truncate(mark);
        }

        // The moves so far kept: nothing before this can be taken back.
        pub(crate) fn settle(&mut self) {
            self.place.settle();
        }

        pub(crate) fn point(&self) -> Option<point::Point> {
            self.place.point()
        }

        // The column's rows on the broken list or off it, as they stand.
        fn relist(&mut self, column: usize) {
            let rows: Vec<usize> = self
                .place
                .rows_of(column)
                .iter()
                .map(|(row, _)| *row)
                .collect();
            for row in rows {
                let short = self.place.shortfall(row) != 0;
                let position = self.at.get(row).copied().flatten();
                match (short, position) {
                    (true, None) => {
                        if let Some(entry) = self.at.get_mut(row) {
                            *entry = Some(self.broken.len());
                        }
                        self.broken.push(row);
                    }
                    (false, Some(position)) => {
                        self.broken.swap_remove(position);
                        if let Some(moved) = self.broken.get(position).copied()
                            && let Some(entry) = self.at.get_mut(moved)
                        {
                            *entry = Some(position);
                        }
                        if let Some(entry) = self.at.get_mut(row) {
                            *entry = None;
                        }
                    }
                    (true, Some(_)) | (false, None) => {}
                }
            }
        }
    }

    pub(crate) mod pressure {
        use crate::heur::breakout::field;
        use crate::heur::breakout::frame::{class, shape};

        // What raising a column by one costs under the weights of the rows that broke: each weighted row
        // it lies in pulls by its signed weight over its scale times the column's coefficient, and each
        // equality defining a column off the cover rows' columns passes on that column's own pull, through
        // totals of totals too, so a cover row's column feels the rows it reaches only through a total it
        // adds to. The pull of
        // every such defined column is read once after each raise of the weights. It only orders moves.
        #[derive(Clone, Debug)]
        pub(crate) struct Pressure {
            passed: Vec<f64>,
        }

        impl Pressure {
            pub(crate) fn new(width: usize) -> Pressure {
                Pressure {
                    passed: vec![0.0; width],
                }
            }

            // Each column's pull from the weighted rows it lies in off the cover rows' columns, read
            // again; the entries read are counted.
            pub(crate) fn refresh(&mut self, field: &mut field::Field, shape: &shape::Shape) {
                self.passed.iter_mut().for_each(|pull| *pull = 0.0);
                let mut read = 0_usize;
                for row in 0..shape.rows() {
                    if !field.weighted(row) || shape.class(row) != class::Class::Side {
                        continue;
                    }
                    let pull = field.pull(row);
                    let free = shape.free(row);
                    read = read.saturating_add(free.len());
                    for (column, a) in free {
                        if let Some(entry) = self.passed.get_mut(*column) {
                            *entry += pull * *a as f64;
                        }
                    }
                }
                // Each defined column's pull passed on to the defined columns its equality reads, the
                // outermost first.
                for column in shape.order().iter().rev() {
                    let Some((row, b)) = shape.definition(*column) else {
                        continue;
                    };
                    let through = self.passed.get(*column).copied().unwrap_or(0.0);
                    if through == 0.0 {
                        continue;
                    }
                    let free = shape.free(row);
                    read = read.saturating_add(free.len());
                    for (other, a) in free {
                        if other != column
                            && let Some(entry) = self.passed.get_mut(*other)
                        {
                            *entry -= *a as f64 / b as f64 * through;
                        }
                    }
                }
                field.charge(read.saturating_add(shape.rows()));
            }

            // The pull on the column; reading its rows is counted.
            pub(crate) fn of(
                &self,
                field: &mut field::Field,
                shape: &shape::Shape,
                column: usize,
            ) -> f64 {
                let rows = field.rows_of(column);
                let read = rows.len();
                let pull = rows
                    .iter()
                    .map(|(row, a)| {
                        let direct =
                            match field.weighted(*row) && shape.class(*row) == class::Class::Side {
                                true => field.pull(*row) * *a as f64,
                                false => 0.0,
                            };
                        let passed = shape.defines(*row).map_or(0.0, |(defined, b)| {
                            let through = self.passed.get(defined).copied().unwrap_or(0.0);
                            // The defined column moves by −a/b per unit of this one.
                            -(*a as f64) / (b as f64) * through
                        });
                        direct + passed
                    })
                    .sum();
                field.charge(read);

                pull
            }
        }
    }

    pub(crate) mod pace {
        // The least excess so far, the rounds since it last fell by at least a hundredth, and the entries
        // read when it did. The repair ends after `IDLE` rounds without such a fall, or once it has read a
        // `WINDOW`th of its cap since the last one: a few rounds over a large problem read more than many
        // over a small one, so a count of rounds alone never ends a repair whose rounds each read a large
        // share of its cap. A fall smaller than a hundredth does not count, so rounds that trade a few
        // rows' excess back and forth end too.
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub(crate) struct Pace {
            least: f64,
            idle: u32,
            since: u64,
            window: u64,
        }

        impl Pace {
            const IDLE: u32 = 16;
            const FALL: f64 = 0.99;
            const WINDOW: u64 = 5;

            // From the entries read so far, under the repair's cap.
            pub(crate) fn new(touched: u64, cap: u64) -> Pace {
                Pace {
                    least: f64::INFINITY,
                    idle: 0,
                    since: touched,
                    window: cap / Pace::WINDOW,
                }
            }

            pub(crate) fn idle(&self, touched: u64) -> bool {
                self.idle >= Pace::IDLE
                    || (self.idle > 0 && touched.saturating_sub(self.since) >= self.window)
            }

            // After a round: a fall by a hundredth of the least starts the count again; openings do not,
            // so rounds that open and release the same columns in turn end.
            pub(crate) fn settled(&mut self, after: f64, touched: u64) {
                match after < self.least * Pace::FALL {
                    true => {
                        self.least = after;
                        self.idle = 0;
                        self.since = touched;
                    }
                    false => self.idle = self.idle.saturating_add(1),
                }
            }
        }
    }

    pub(crate) mod reach {
        use std::collections::BTreeSet;

        use crate::heur::breakout::field;
        use crate::heur::breakout::frame::{class, shape};

        // The cover rows the broken rows reach: themselves when cover rows, the cover rows of their own
        // columns, and those of the columns of the equalities defining their other columns, and of the
        // equalities those read in turn; the entries read are counted.
        #[derive(Clone, Copy, Debug)]
        pub(crate) struct Reach<'c> {
            shape: &'c shape::Shape,
        }

        impl<'c> Reach<'c> {
            pub(crate) fn new(shape: &'c shape::Shape) -> Reach<'c> {
                Reach { shape }
            }

            pub(crate) fn rows(
                &self,
                field: &mut field::Field,
                broken: &[usize],
            ) -> BTreeSet<usize> {
                let mut rows: BTreeSet<usize> = BTreeSet::new();
                let mut seen: BTreeSet<usize> = BTreeSet::new();
                let mut read = 0_usize;
                for row in broken {
                    if self.shape.class(*row) == class::Class::Cover {
                        rows.insert(*row);
                        continue;
                    }
                    let mut stack: Vec<usize> = vec![*row];
                    while let Some(at) = stack.pop() {
                        let terms = field.terms(at);
                        read = read.saturating_add(terms.len());
                        for (column, _) in terms {
                            let slot = column.slot();
                            rows.extend(self.shape.covers(slot).iter().map(|(row, _)| *row));
                            if let Some((defining, _)) = self.shape.definition(slot)
                                && defining != at
                                && seen.insert(defining)
                            {
                                stack.push(defining);
                            }
                        }
                    }
                }
                field.charge(read);

                rows
            }
        }
    }
}
pub(crate) mod refill {
    //! Fill a cover row afresh from the columns its opening columns leave open, the least pulled first and then the cheapest, because a row the weights pull against is mended by moving its supply to columns that ease it.

    use crate::heur::breakout::field;
    use crate::heur::breakout::field::pressure;
    use crate::heur::breakout::frame::{class, shape};

    // A cover row's columns set again: every column at the bottom of its box, then, in order of its
    // pull per unit of the row it supplies (in steps of `1 / UNIT`), then its cost per unit, then the
    // column, each column whose opening columns stand open, kept by no indicator record and with room
    // in its gating rows raised by what the row still lacks, at most its box and its gating rows'
    // room and never past the row's upper side. A row no open column can fill is left short.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Refill<'c> {
        shape: &'c shape::Shape,
        costs: &'c [i64],
        pressure: &'c pressure::Pressure,
    }

    impl<'c> Refill<'c> {
        const UNIT: f64 = 16_777_216.0;
        const MOST: f64 = 1.0e30;

        pub(crate) fn new(
            shape: &'c shape::Shape,
            costs: &'c [i64],
            pressure: &'c pressure::Pressure,
        ) -> Refill<'c> {
            Refill {
                shape,
                costs,
                pressure,
            }
        }

        // The row refilled; returns the columns whose value moved.
        pub(crate) fn run(
            &self,
            field: &mut field::Field,
            scratch: &mut scratch::Scratch,
            row: usize,
        ) -> Vec<usize> {
            self.reaching(field, scratch, row, gating::Gating::Open)
        }

        // The row refilled from the columns the gating lets it reach.
        pub(crate) fn reaching(
            &self,
            field: &mut field::Field,
            scratch: &mut scratch::Scratch,
            row: usize,
            reach: gating::Gating,
        ) -> Vec<usize> {
            let scratch::Scratch {
                terms,
                held,
                used,
                ranked,
                credited,
                closed,
                forced,
                listed,
                next,
                changes,
            } = scratch;
            terms.clear();
            terms.extend(
                field
                    .terms(row)
                    .iter()
                    .map(|(column, a)| (column.slot(), i128::from(*a))),
            );
            field.charge(terms.len());
            let (lower, upper) = field.side(row);
            // What the gating rows hold apart from this row's columns, sorted by row: each one's
            // activity less this row's columns' terms there, taken in the order read, as the stable
            // sort keeps them.
            held.clear();
            for (column, _) in terms.iter() {
                if self.shape.covers(*column).len() > 1 {
                    continue;
                }
                let value = field.value(*column);
                for (gate, a) in field.rows_of(*column) {
                    if self.shape.class(*gate) == class::Class::Gate {
                        held.push((*gate, i128::from(*a).saturating_mul(value)));
                    }
                }
            }
            held.sort_by_key(|(gate, _)| *gate);
            used.clear();
            used.extend(
                held.chunk_by(|(one, _), (other, _)| one == other)
                    .filter_map(|run| {
                        let (gate, _) = run.first()?;
                        let left = run.iter().fold(field.activity(*gate), |left, (_, term)| {
                            left.saturating_sub(*term)
                        });
                        Some((*gate, left))
                    }),
            );
            ranked.clear();
            // The opening columns credited so far, sorted.
            credited.clear();
            for (column, a) in terms.iter() {
                // A column of several cover rows keeps its value: moving it for this row would break
                // the others.
                if self.shape.covers(*column).len() > 1 {
                    continue;
                }
                closed.clear();
                closed.extend(
                    self.shape
                        .gates(*column)
                        .iter()
                        .copied()
                        .filter(|gate| field.value(*gate) < 1),
                );
                let reachable = match reach {
                    gating::Gating::Open => closed.is_empty(),
                    gating::Gating::Any => closed
                        .iter()
                        .all(|gate| field.range(*gate).1 >= 1 && field.forced_by(*gate).is_empty()),
                };
                let (bottom, top) = field.range(*column);
                if !reachable || top <= bottom || !field.allowed(*column, top) || *a <= 0 {
                    continue;
                }
                // A closed opening column's capacity counts as if it were open.
                for gate in closed.iter() {
                    let Err(at) = credited.binary_search(gate) else {
                        continue;
                    };
                    credited.insert(at, *gate);
                    for (row, g) in field.rows_of(*gate) {
                        if self.shape.class(*row) == class::Class::Gate
                            && let Ok(at) = used.binary_search_by_key(row, |(gate, _)| *gate)
                            && let Some((_, entry)) = used.get_mut(at)
                        {
                            *entry = entry.saturating_add(i128::from(*g));
                        }
                    }
                }
                let pull = self.pressure.of(field, self.shape, *column) / *a as f64;
                let opening: i64 = closed
                    .iter()
                    .map(|gate| self.costs.get(*gate).copied().unwrap_or(0))
                    .fold(0, i64::saturating_add);
                let cost = self
                    .costs
                    .get(*column)
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(opening) as f64
                    / *a as f64;
                ranked.push((
                    (pull * Refill::UNIT).clamp(-Refill::MOST, Refill::MOST) as i128,
                    cost,
                    *column,
                    *a,
                ));
            }
            ranked.sort_by(|left, right| {
                left.0
                    .cmp(&right.0)
                    .then(left.1.total_cmp(&right.1))
                    .then(left.2.cmp(&right.2))
            });
            let kept = |column: usize| match self.shape.covers(column).len() > 1 {
                true => field.value(column),
                false => field.range(column).0,
            };
            // Each column's value to set, sorted by column, the last listed of a column kept. A row
            // lists its columns in order, so the stable sort is skipped when it would leave the list
            // as it is.
            listed.clear();
            listed.extend(terms.iter().map(|(column, _)| (*column, kept(*column))));
            let mut covered: i128 = terms
                .iter()
                .zip(listed.iter())
                .map(|((_, a), (_, value))| a.saturating_mul(*value))
                .fold(0, i128::saturating_add);
            if !listed.is_sorted_by_key(|(column, _)| *column) {
                listed.sort_by_key(|(column, _)| *column);
            }
            next.clear();
            for (column, value) in listed.iter() {
                match next.last_mut() {
                    Some((last, last_value)) if *last == *column => *last_value = *value,
                    _ => next.push((*column, *value)),
                }
            }
            for (_, _, column, a) in ranked.iter() {
                let (column, a) = (*column, *a);
                if covered >= lower {
                    break;
                }
                let (bottom, top) = field.range(column);
                let room = field
                    .rows_of(column)
                    .iter()
                    .filter(|(gate, _)| self.shape.class(*gate) == class::Class::Gate)
                    .map(|(gate, g)| {
                        let held = used
                            .binary_search_by_key(gate, |(row, _)| *row)
                            .ok()
                            .and_then(|at| used.get(at))
                            .map_or(0, |(_, held)| *held);
                        let upper = field.side(*gate).1;
                        upper.saturating_sub(held).max(0) / i128::from(*g).max(1)
                    })
                    .fold(top.saturating_sub(bottom), i128::min);
                let lacking = lower.saturating_sub(covered);
                let wanted = lacking.saturating_add(a.saturating_sub(1)) / a;
                let fits = upper.saturating_sub(covered) / a;
                let units = wanted.min(room).min(fits).max(0);
                if units == 0 {
                    continue;
                }
                for (gate, g) in field.rows_of(column) {
                    if self.shape.class(*gate) == class::Class::Gate {
                        let more = i128::from(*g).saturating_mul(units);
                        match used.binary_search_by_key(gate, |(row, _)| *row) {
                            Ok(at) => {
                                if let Some((_, entry)) = used.get_mut(at) {
                                    *entry = entry.saturating_add(more);
                                }
                            }
                            Err(at) => used.insert(at, (*gate, more)),
                        }
                    }
                }
                if let Ok(at) = next.binary_search_by_key(&column, |(listed, _)| *listed)
                    && let Some((_, entry)) = next.get_mut(at)
                {
                    *entry = bottom.saturating_add(units);
                }
                covered = covered.saturating_add(a.saturating_mul(units));
            }

            changes.clear();
            changes.extend(next.iter().copied().filter(|(column, value)| {
                field.value(*column) != *value && field.allowed(*column, *value)
            }));

            let mut moved = Vec::new();
            for (column, value) in changes.iter() {
                let (column, value) = (*column, *value);
                // The closed opening columns of a column raised open first, each literal clearing
                // the columns it forces.
                if value > 0 {
                    closed.clear();
                    closed.extend(
                        self.shape
                            .gates(column)
                            .iter()
                            .copied()
                            .filter(|gate| field.value(*gate) < 1),
                    );
                    for gate in closed.iter() {
                        let gate = *gate;
                        forced.clear();
                        forced.extend_from_slice(field.forces(gate));
                        for other in forced.iter() {
                            let other = *other;
                            if field.value(other) != 0
                                && field.range(other).0 <= 0
                                && field.set(other, 0)
                            {
                                moved.push(other);
                            }
                        }
                        if field.allowed(gate, 1) && field.set(gate, 1) {
                            moved.push(gate);
                        }
                    }
                }
                if field.allowed(column, value) && field.set(column, value) {
                    moved.push(column);
                }
            }

            moved
        }
    }

    pub(crate) mod gating {
        // Whether a refill takes only the columns whose opening columns stand open, or any column, the
        // closed opening columns' costs added to its own and their capacity counted as if open; the
        // completion then opens them.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub(crate) enum Gating {
            Open,
            Any,
        }
    }

    pub(crate) mod scratch {
        // The lists one refill fills and reads: the row's terms, the gating rows' held and used amounts,
        // the ranked columns, the opening columns already credited, a column's closed opening columns and
        // the columns they force, and each column's value to set before and after the duplicates are
        // merged and once filtered to the changes. Each is cleared and refilled before it is read, so
        // nothing carries from one refill to the next but the room.
        #[derive(Clone, Debug, Default)]
        pub(crate) struct Scratch {
            pub(crate) terms: Vec<(usize, i128)>,
            pub(crate) held: Vec<(usize, i128)>,
            pub(crate) used: Vec<(usize, i128)>,
            pub(crate) ranked: Vec<(i128, f64, usize, i128)>,
            pub(crate) credited: Vec<usize>,
            pub(crate) closed: Vec<usize>,
            pub(crate) forced: Vec<usize>,
            pub(crate) listed: Vec<(usize, i128)>,
            pub(crate) next: Vec<(usize, i128)>,
            pub(crate) changes: Vec<(usize, i128)>,
        }
    }
}

use std::collections::BTreeSet;
use std::sync::Arc;

use milp_core::model::level;
use milp_core::space::point;

use crate::heur::breakout::covering::{closing, opening};
use crate::heur::breakout::field::{pace, pressure, reach};
use crate::heur::breakout::frame::role;
use crate::heur::breakout::refill::gating;
use crate::heur::{candidate, improvement};

/// Resumable weighted-violation repair turning an infeasible starting point into a feasible
/// candidate without solving an LP.
///
/// Completes broken non-cover rows, covers deficient cover rows, runs weighted-violation refill
/// rounds until every row holds (yielding [`Ended::Found`]), and closes redundant opening columns
/// in steering order (yielding [`Ended::Built`]). Every activity check is exact in `i128`;
/// floating-point weights and steering values only order moves.
#[derive(Clone, Debug)]
pub struct Breakout {
    spec: BreakoutSpec,
    state: BreakoutState,
    scratch: refill::scratch::Scratch,
}

/// Progress outcome returned by [`Breakout::advance`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ended {
    /// Reached the caller's entry-read limit with remaining moves.
    Paused,
    /// Found a first feasible point before the close-down phase runs.
    Found(candidate::Candidate),
    /// Finished the close-down phase and produced the final candidate.
    Built(candidate::Candidate),
    /// Terminated without a feasible point (or called again after finishing).
    Exhausted,
}

#[derive(Clone, Debug)]
struct BreakoutSpec {
    frame: Arc<frame::Frame>,
    costs: Vec<i64>,
    cap: u64,
    steer: Option<Vec<f64>>,
}

#[derive(Clone, Debug)]
struct BreakoutState {
    field: field::Field,
    pressure: pressure::Pressure,
    stage: stage::Stage,
    pace: pace::Pace,
    opened: usize,
    rounds: u64,
    later: BTreeSet<usize>,
}

impl Breakout {
    const SPREAD: usize = 8;
    const STALL: f64 = 0.999;
    const CLOSING: u64 = 4;
    // Rows the start's completion reads in one action.
    const MENDS: usize = 16;

    /// Creates a breakout repair from `start` over `frame` priced at `level`, capping repair
    /// rounds at `cap` entry reads and optionally ordering ties and close-down with `steer`;
    /// returns `None` if `start` violates bounds/indicators, has wrong width, or overflows `i128`.
    pub fn new(
        frame: Arc<frame::Frame>,
        level: level::Id,
        start: &point::Point,
        cap: u64,
        steer: Option<&point::Relaxed>,
    ) -> Option<Breakout> {
        let layout = Arc::clone(frame.layout());
        let steer = frame.steered(steer);
        let costs = improvement::Improvement::costs(layout.problem(), level);
        let width = layout.width();
        let field = field::Field::new(layout, &frame.kept(start)?, costs.clone())?;
        // The columns of the rows the start breaks, those of cover rows aside, are taken as moved,
        // and the rows they reach are mended through other columns by one completion over all of
        // them, `MENDS` rows read an action, so the start reads no more in one action than the
        // field's own reading.
        let shape = frame.shape();
        let broken: Vec<usize> = field
            .broken()
            .iter()
            .flat_map(|row| field.terms(*row).iter().map(|(column, _)| column.slot()))
            .filter(|column| shape.role(*column) != role::Role::Cover)
            .collect();
        let mending = completion::Completion::new(shape, &costs).begin(&field, &broken);
        let pace = pace::Pace::new(field.touched(), cap);

        Some(Breakout {
            spec: BreakoutSpec {
                frame,
                costs,
                cap,
                steer,
            },
            state: BreakoutState {
                field,
                pressure: pressure::Pressure::new(width),
                stage: stage::Stage::Completing(mending),
                pace,
                opened: 0,
                rounds: 0,
                later: BTreeSet::new(),
            },
            scratch: refill::scratch::Scratch::default(),
        })
    }

    /// Creates a breakout repair starting from every column at its lower bound.
    pub fn lowest(frame: Arc<frame::Frame>, level: level::Id, cap: u64) -> Option<Breakout> {
        let start = frame.lowest()?;

        Breakout::new(frame, level, &start, cap, None)
    }

    /// Returns total entries read so far.
    pub fn touched(&self) -> u64 {
        self.state.field.touched()
    }

    /// Returns `true` while at least one row remains violated.
    pub fn broken(&self) -> bool {
        !self.state.field.broken().is_empty()
    }

    /// Returns `true` once at least one weighted-violation round has run.
    pub fn weighed(&self) -> bool {
        self.state.rounds > 0
    }

    /// Returns `true` when the underlying frame contains side rows outside cover, gating,
    /// defining, and level rows.
    pub fn sided(&self) -> bool {
        self.spec.frame.sided()
    }

    /// Advances until cumulative reads reach `limit`, a candidate is ready, or repair ends.
    pub fn advance(&mut self, limit: u64) -> Ended {
        loop {
            if matches!(self.state.stage, stage::Stage::Done) {
                return Ended::Exhausted;
            }
            if self.state.field.touched() >= limit {
                return Ended::Paused;
            }
            if let Some(ended) = self.act() {
                return ended;
            }
        }
    }

    fn act(&mut self) -> Option<Ended> {
        let shape = self.spec.frame.shape();
        let openers = self.spec.frame.openers();
        let steer = self.spec.steer.as_deref();
        match std::mem::replace(&mut self.state.stage, stage::Stage::Done) {
            stage::Stage::Completing(mut mending) => {
                let ended = completion::Completion::new(shape, &self.spec.costs).resume(
                    &mut self.state.field,
                    &mut mending,
                    Breakout::MENDS,
                );
                self.state.stage = match ended {
                    true => {
                        self.state.field.settle();
                        stage::Stage::Lacking
                    }
                    false => stage::Stage::Completing(mending),
                };
                None
            }
            stage::Stage::Lacking => {
                let lacking =
                    covering::Covering::new(shape, openers, steer).lacking(&mut self.state.field);
                // Where no opening column costs anything at the level, the short rows are filled
                // from their cheapest columns and completion opens what they need, with no cover
                // first.
                let priced = openers
                    .openers()
                    .iter()
                    .any(|opener| self.state.field.cost(opener.column().slot()) > 0);
                self.state.stage = match (lacking.is_empty(), priced) {
                    (true, _) => stage::Stage::Rounding,
                    (false, true) => stage::Stage::Scoring(lacking),
                    (false, false) => stage::Stage::Filling(
                        lacking.into_keys().rev().collect(),
                        gating::Gating::Any,
                    ),
                };
                None
            }
            stage::Stage::Scoring(lacking) => {
                let heap = covering::Covering::new(shape, openers, steer)
                    .heap(&mut self.state.field, &lacking);
                self.state.stage = stage::Stage::Covering(heap, lacking);
                None
            }
            stage::Stage::Covering(mut heap, mut lacking) => {
                let covering = covering::Covering::new(shape, openers, steer);
                let opened = !lacking.is_empty()
                    && covering.open(
                        &mut self.state.field,
                        &mut heap,
                        &mut lacking,
                        &completion::Completion::new(shape, &self.spec.costs),
                    );
                self.state.field.settle();
                self.state.stage = match opened {
                    true => stage::Stage::Covering(heap, lacking),
                    false => stage::Stage::Filling(
                        covering
                            .lacking(&mut self.state.field)
                            .into_keys()
                            .rev()
                            .collect(),
                        gating::Gating::Open,
                    ),
                };
                None
            }
            stage::Stage::Filling(mut rows, reach) => {
                match rows.pop() {
                    Some(row) => {
                        let completion = completion::Completion::new(shape, &self.spec.costs);
                        let moved =
                            refill::Refill::new(shape, &self.spec.costs, &self.state.pressure)
                                .reaching(&mut self.state.field, &mut self.scratch, row, reach);
                        completion.deferring(&mut self.state.field, &moved, &mut self.state.later);
                        self.state.field.settle();
                        self.state.stage = stage::Stage::Filling(rows, reach);
                    }
                    None => {
                        completion::Completion::new(shape, &self.spec.costs)
                            .rows(&mut self.state.field, std::mem::take(&mut self.state.later));
                        self.state.field.settle();
                        let short: Vec<usize> = covering::Covering::new(shape, openers, steer)
                            .lacking(&mut self.state.field)
                            .into_keys()
                            .rev()
                            .collect();
                        self.state.stage = match (reach, short.is_empty()) {
                            (gating::Gating::Open, false) => {
                                stage::Stage::Filling(short, gating::Gating::Any)
                            }
                            (gating::Gating::Open | gating::Gating::Any, _) => {
                                stage::Stage::Rounding
                            }
                        };
                    }
                }
                None
            }
            stage::Stage::Rounding => self.round(),
            stage::Stage::Refilling {
                mut queue,
                touched,
                before,
            } => {
                match queue.pop() {
                    Some(row) => {
                        let moved = refill::Refill::new(
                            shape,
                            &self.spec.costs,
                            &self.state.pressure,
                        )
                        .run(&mut self.state.field, &mut self.scratch, row);
                        let completion = completion::Completion::new(shape, &self.spec.costs);
                        completion.deferring(&mut self.state.field, &moved, &mut self.state.later);
                        let closed = completion.release(&mut self.state.field, &moved);
                        completion.deferring(&mut self.state.field, &closed, &mut self.state.later);
                        self.state.field.settle();
                        self.state.stage = stage::Stage::Refilling {
                            queue,
                            touched,
                            before,
                        };
                    }
                    None => self.settle(&touched, before),
                }
                None
            }
            stage::Stage::Closing(mut order) => {
                let over =
                    self.state.field.touched() >= self.spec.cap.saturating_mul(Breakout::CLOSING);
                match (order.pop(), over) {
                    (Some(index), false) => {
                        closing::Closing::new(shape, openers, steer).close(
                            &mut self.state.field,
                            &refill::Refill::new(shape, &self.spec.costs, &self.state.pressure),
                            &mut self.scratch,
                            &completion::Completion::new(shape, &self.spec.costs),
                            index,
                        );
                        self.state.stage = stage::Stage::Closing(order);
                        None
                    }
                    (Some(_) | None, _) => self
                        .state
                        .field
                        .point()
                        .map(|point| Ended::Built(candidate::Candidate::Complete(point))),
                }
            }
            stage::Stage::Done => Some(Ended::Exhausted),
        }
    }

    // A round: with nothing broken, the point handed out and the close-down next; past the cap or
    // idle too long, ended; else the broken rows weighed and the cover rows they reach queued.
    fn round(&mut self) -> Option<Ended> {
        if self.state.field.broken().is_empty() {
            let order = closing::Closing::new(
                self.spec.frame.shape(),
                self.spec.frame.openers(),
                self.spec.steer.as_deref(),
            )
            .order(&mut self.state.field);
            self.state.stage = stage::Stage::Closing(order);
            return self
                .state
                .field
                .point()
                .map(|point| Ended::Found(candidate::Candidate::Complete(point)));
        }
        if self.state.field.touched() >= self.spec.cap
            || self.state.pace.idle(self.state.field.touched())
        {
            return Some(Ended::Exhausted);
        }
        self.state.rounds = self.state.rounds.saturating_add(1);
        let before = self.state.field.excess();
        let broken = self.state.field.broken().to_vec();
        let magnitudes: Vec<(usize, f64)> = broken
            .iter()
            .map(|row| {
                let magnitude = self
                    .spec
                    .frame
                    .shape()
                    .free(*row)
                    .iter()
                    .map(|(column, a)| (*a as f64 * self.state.field.value(*column) as f64).abs())
                    .fold(0.0_f64, f64::max);
                (*row, magnitude)
            })
            .collect();
        self.state.field.raise(&magnitudes);
        self.state
            .pressure
            .refresh(&mut self.state.field, self.spec.frame.shape());
        let touched =
            reach::Reach::new(self.spec.frame.shape()).rows(&mut self.state.field, &broken);
        self.state.stage = stage::Stage::Refilling {
            queue: touched.iter().rev().copied().collect(),
            touched: touched.into_iter().collect(),
            before,
        };

        None
    }

    // After a round's refills: when the excess fell by less than the stall rule asks, the
    // opening columns the pull favours opened and the cover rows they reach refilled.
    fn settle(&mut self, touched: &[usize], before: f64) {
        let shape = self.spec.frame.shape();
        let openers = self.spec.frame.openers();
        completion::Completion::new(shape, &self.spec.costs)
            .rows(&mut self.state.field, std::mem::take(&mut self.state.later));
        let after = self.state.field.excess();
        let mut opened = 0_usize;
        if after > 0.0 && after >= before * Breakout::STALL {
            let reached: BTreeSet<usize> = touched.iter().copied().collect();
            let count = 1_usize.saturating_add(self.state.opened / Breakout::SPREAD);
            let chosen = opening::Opening::new(shape, openers, &self.state.pressure).chosen(
                &mut self.state.field,
                &reached,
                count,
            );
            opened = opening::Opening::new(shape, openers, &self.state.pressure).open(
                &mut self.state.field,
                &chosen,
                &reached,
                &refill::Refill::new(shape, &self.spec.costs, &self.state.pressure),
                &mut self.scratch,
                &completion::Completion::new(shape, &self.spec.costs),
            );
            self.state.field.settle();
        }
        self.state.opened = self.state.opened.saturating_add(opened);
        self.state.pace.settled(after, self.state.field.touched());
        self.state.stage = stage::Stage::Rounding;
    }
}

pub(crate) mod stage {
    use std::collections::{BTreeMap, BinaryHeap};

    use crate::heur::breakout::completion::mending;
    use crate::heur::breakout::refill::gating;
    use crate::heur::steered::shortfall::ranked;

    #[derive(Clone, Debug)]
    pub(crate) enum Stage {
        Completing(mending::Mending),
        Lacking,
        Scoring(BTreeMap<usize, i128>),
        Covering(BinaryHeap<ranked::Ranked>, BTreeMap<usize, i128>),
        Filling(Vec<usize>, gating::Gating),
        Rounding,
        Refilling {
            queue: Vec<usize>,
            touched: Vec<usize>,
            before: f64,
        },
        Closing(Vec<usize>),
        Done,
    }
}
