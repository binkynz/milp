//! Block-decomposition exact solver and bound pass for independent column blocks.

pub mod bests {
    //! Exact per-class lexicographic optima over independent structural split classes.

    use milp_core::control::job;
    use milp_core::invariant;
    use milp_core::lp::structure::split;
    use milp_core::model::{column, level, problem};
    use milp_core::space::hold;

    use crate::member::blocks::{self, bound, enumeration, frame, partition, pass};

    /// Lexicographic optimal values for one independent class across the requested levels.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Value {
        /// Exact optimal objective sums for each listed level in order.
        Best(Vec<i128>),
        /// Class could not be solved within enumeration limits or contained continuous columns.
        Unsolved,
    }

    /// Overall verdict from [`Bests::new`] over all independent structural classes.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Verdict {
        /// Each class's result in [`split::Split::classes`] order.
        Solved(Vec<Value>),
        /// Problem rows and column caps admit no feasible integer point.
        Infeasible,
        /// Problem has a threshold column or unbounded side preventing block enumeration.
        Unsolved,
    }

    /// Exact lexicographic best values per independent class solved block by block with level rows
    /// relaxed.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Bests {
        verdict: Verdict,
        split: split::Split,
        read: u64,
        searched: u64,
    }

    impl Bests {
        /// Computes each structural class's lexicographic optimum across `levels` under upper column
        /// `caps` bounded by `settings`.
        ///
        /// Fails if `levels` is empty, names an unknown level, or `caps` names an unknown column.
        pub fn new(
            problem: &problem::MipProblem,
            levels: &[level::Id],
            caps: &[(column::Id, i128)],
            settings: &blocks::Settings,
        ) -> Result<Bests, invariant::Error> {
            let known = |id: &level::Id| problem.objectives().level(*id).is_some();
            if levels.is_empty() || !levels.iter().all(known) {
                return Err(invariant::Error::new(&"blocks::bests"));
            }
            let mut below = false;
            for (column, cap) in caps {
                let listed = problem
                    .columns()
                    .get(*column)
                    .ok_or_else(|| invariant::Error::new(&"blocks::bests"))?;
                below |= *cap < i128::from(listed.bounds().lower());
            }
            let split = split::Split::new(problem, split::Leave::Every);
            let answered = |verdict, split: split::Split, read| Bests {
                verdict,
                split,
                read,
                searched: 0,
            };
            if below {
                let read = split.read();
                return Ok(answered(Verdict::Infeasible, split, read));
            }
            if !split.thresholds().is_empty() || !problem.boxed() {
                let read = split.read();
                return Ok(answered(Verdict::Unsolved, split, read));
            }

            let views: Vec<level::View> = levels
                .iter()
                .map(|id| level::View::new(*id, level::Position::Earlier))
                .collect();
            let mut idle = job::Pace::idle();
            let hold_caps = hold::Caps::new(Vec::new(), caps.to_vec());
            let Ok((frame, formed)) = frame::Frame::form(
                frame::FormRequest {
                    problem,
                    records: problem.indicators().records(),
                    caps: &hold_caps,
                    held: &[],
                    levels: &views,
                    shaping: partition::Shaping::Additive,
                    settings,
                },
                &mut idle,
            )?
            else {
                let read = split.read();
                return Ok(answered(Verdict::Unsolved, split, read));
            };
            let read = split.read().saturating_add(formed);
            let Some(reduced) = frame.reduced() else {
                return Ok(answered(Verdict::Unsolved, split, read));
            };
            let (root, rooted) = frame::Frame::root(&reduced);
            let read = read.saturating_add(rooted);
            let Some(mut activities) = root else {
                return Ok(answered(Verdict::Infeasible, split, read));
            };
            let mut pass = pass::Pass::new(
                pass::PassContext {
                    problem,
                    bound: bound::Bound::new(problem, &frame.rows.sides),
                    partition: &frame.partition,
                    settings,
                    limit: pass::Limit::Whole,
                },
                &mut idle,
            );
            let width = frame.objective.goals.len();
            let mut values: Vec<ClassSums> =
                vec![ClassSums::Open(vec![0; width]); split.classes().len()];
            let mut add = |class: Option<usize>, at: usize, amount: Option<i128>| {
                let Some(slot) = class.and_then(|class| values.get_mut(class)) else {
                    return false;
                };
                let next = match std::mem::replace(slot, ClassSums::Unsolved) {
                    ClassSums::Open(mut sums) => {
                        match amount.and_then(|amt| {
                            let sum = sums.get_mut(at)?;
                            *sum = sum.checked_add(amt)?;
                            Some(())
                        }) {
                            Some(()) => ClassSums::Open(sums),
                            None => ClassSums::Unsolved,
                        }
                    }
                    ClassSums::Unsolved => ClassSums::Unsolved,
                };
                *slot = next;
                true
            };
            for (at, block) in frame.partition.blocks.iter().enumerate() {
                let class = block.columns.first().and_then(|column| split.home(*column));
                if block
                    .columns
                    .iter()
                    .any(|column| split.home(*column) != class)
                {
                    return Err(invariant::Error::new(&"blocks::bests"));
                }
                let mut held: Vec<pass::Cap> = Vec::new();
                for (level, costs) in frame.objective.goals.iter().enumerate() {
                    let own: Vec<(column::Id, i64)> = costs
                        .iter()
                        .copied()
                        .filter(|(column, _)| {
                            frame.partition.homes.get(column.slot()).copied().flatten() == Some(at)
                        })
                        .collect();
                    let goal = frame::Goal::Linear(own.clone());
                    let spent = pass.nodes_left() < 2 || pass.entries_left() == 0;
                    let found = (!spent).then(|| {
                        pass.solve(
                            at,
                            &goal,
                            &held,
                            partition::Ranking::Unranked,
                            &mut activities,
                        )
                    });
                    let best = match found {
                        None => None,
                        Some(enumeration::Found::Best { value, .. }) => Some(value),
                        Some(enumeration::Found::Infeasible) if level == 0 => {
                            return Ok(Bests {
                                verdict: Verdict::Infeasible,
                                split,
                                read: read.saturating_add(pass.counts.read),
                                searched: pass.counts.searched,
                            });
                        }
                        Some(enumeration::Found::Infeasible | enumeration::Found::Over { .. }) => {
                            None
                        }
                    };
                    if !add(class, level, best) {
                        return Err(invariant::Error::new(&"blocks::bests"));
                    }
                    let Some(most) = best else {
                        break;
                    };
                    if !own.is_empty() {
                        held.push(pass::Cap { terms: own, most });
                    }
                }
            }
            for (level, costs) in frame.objective.goals.iter().enumerate() {
                for (column, c) in costs {
                    if frame
                        .partition
                        .homes
                        .get(column.slot())
                        .copied()
                        .flatten()
                        .is_some()
                    {
                        continue;
                    }
                    let fixed = activities
                        .range(*column)
                        .and_then(|(lo, hi)| (lo == hi).then_some(lo))
                        .and_then(|value| i128::from(*c).checked_mul(value));
                    if !add(split.home(*column), level, fixed) {
                        return Err(invariant::Error::new(&"blocks::bests"));
                    }
                }
            }

            Ok(Bests {
                verdict: Verdict::Solved(
                    values
                        .into_iter()
                        .map(|sums| match sums {
                            ClassSums::Open(sums) => Value::Best(sums),
                            ClassSums::Unsolved => Value::Unsolved,
                        })
                        .collect(),
                ),
                split,
                read: read.saturating_add(pass.counts.read),
                searched: pass.counts.searched,
            })
        }

        /// Returns the aggregate [`Verdict`] across all structural classes.
        pub fn verdict(&self) -> &Verdict {
            &self.verdict
        }

        /// Returns the structural [`split::Split`] defining the class ordering.
        pub fn split(&self) -> &split::Split {
            &self.split
        }

        /// Returns entries read during splitting, slack analysis, partitioning, root propagation, and bounding.
        pub fn read(&self) -> u64 {
            self.read
        }

        /// Returns entries read during block enumerations below block roots.
        pub fn searched(&self) -> u64 {
            self.searched
        }
    }

    #[derive(Clone)]
    enum ClassSums {
        Open(Vec<i128>),
        Unsolved,
    }
}
pub(crate) mod bound {
    //! The linear relaxation of a single row with box constraints, solved by a greedy fill in order of cost per unit of activity.
    //!
    //! # References
    //!
    //! - George B. Dantzig (1957). Discrete-variable extremum problems. Operations Research 5(2):266-288.

    pub(crate) mod share {
        //! Bound a block's objective by splitting each column's cost over the rows it helps meet and chaining through the rows a column forces when it rises, because a block too wide to enumerate needs a bound that reads past what one row asks on its own.

        pub(crate) mod pricing {
            //! Represent block row inequalities, binary-count limits, and chained share pricing for a block's share bound, because each row's fill chains through the rows a column's rise breaks.

            use milp_core::lp::propagation::activity;
            use milp_core::model::{column, problem};

            use crate::member::blocks::bound;
            use crate::member::blocks::bound::share;

            // One side of a row in force read over each column's rise above its box lower bound.
            #[derive(Clone, Debug, PartialEq, Eq)]
            pub(crate) struct Inequality {
                pub(crate) need: i128,
                terms: Vec<share::Term>,
                helping: usize,
            }

            impl Inequality {
                pub(crate) fn of(
                    problem: &problem::MipProblem,
                    terms: &[(column::Id, i64)],
                    low: Option<i128>,
                    high: Option<i128>,
                    activities: &activity::Activities<'_>,
                ) -> [Option<Inequality>; 2] {
                    let read = || -> Option<(i128, usize, usize)> {
                        let mut at = 0_i128;
                        let (mut positive, mut negative) = (0_usize, 0_usize);
                        for (column, a) in terms {
                            let (lower, upper) = activities.range(*column)?;
                            let wide = i128::from(*a);
                            at = at.checked_add(wide.checked_mul(lower)?)?;
                            let room = upper.checked_sub(lower)?;
                            if room > 0 && *a != 0 {
                                problem.columns().get(*column)?;
                                match *a > 0 {
                                    true => positive = positive.saturating_add(1),
                                    false => negative = negative.saturating_add(1),
                                }
                            }
                        }
                        Some((at, positive, negative))
                    };
                    let Some((at, positive, negative)) = read() else {
                        return [None, None];
                    };
                    let side = |need: Option<i128>, helps_positive: bool| {
                        let need = need?;
                        let (helping, hurting) = match helps_positive {
                            true => (positive, negative),
                            false => (negative, positive),
                        };
                        if need < 0 || (need == 0 && hurting == 0) {
                            return None;
                        }
                        let moving = |helper: bool| {
                            terms.iter().filter_map(move |(column, a)| {
                                let (lower, upper) = activities.range(*column)?;
                                let room = upper.checked_sub(lower)?;
                                let helps = (*a > 0) == helps_positive;
                                if room <= 0 || *a == 0 || helps != helper {
                                    return None;
                                }

                                Some(share::Term {
                                    column: *column,
                                    gain: i128::from(*a).checked_abs()?,
                                    room,
                                    integrality: problem.columns().get(*column)?.integrality(),
                                })
                            })
                        };
                        let mut held = Vec::with_capacity(helping.saturating_add(hurting));
                        held.extend(moving(true));
                        held.extend(moving(false));

                        Some(Inequality {
                            need,
                            terms: held,
                            helping,
                        })
                    };

                    [
                        side(low.and_then(|low| low.checked_sub(at)), true),
                        side(high.and_then(|high| at.checked_sub(high)), false),
                    ]
                }

                pub(crate) fn helpers(&self) -> &[share::Term] {
                    self.terms.get(..self.helping).unwrap_or(&[])
                }

                pub(crate) fn hurters(&self) -> &[share::Term] {
                    self.terms.get(self.helping..).unwrap_or(&[])
                }
            }

            // Binary cardinality upper-bound row letting at most `room` open columns sit at one.
            #[derive(Clone, Debug, PartialEq, Eq)]
            pub(crate) struct Limit {
                open: Vec<column::Id>,
                room: i128,
            }

            impl Limit {
                pub(crate) fn of(
                    problem: &problem::MipProblem,
                    terms: &[(column::Id, i64)],
                    high: Option<i128>,
                    activities: &activity::Activities<'_>,
                ) -> Option<Limit> {
                    let high = high?;
                    let mut ones = 0_i128;
                    let mut open = Vec::new();
                    for (column, a) in terms {
                        let whole = problem.columns().get(*column).is_some_and(|listed| {
                            listed.integrality() == column::Integrality::Integer
                        });
                        if *a != 1 || !whole {
                            return None;
                        }
                        match activities.range(*column)? {
                            (0, 0) => {}
                            (1, 1) => ones = ones.checked_add(1)?,
                            (0, 1) => open.push(*column),
                            _ => return None,
                        }
                    }
                    open.sort_unstable();
                    let room = high.checked_sub(ones)?;
                    let count = i128::try_from(open.len()).ok()?;

                    (room >= 0 && count > room).then_some(Limit { open, room })
                }

                pub(crate) fn gain(
                    &self,
                    inequalities: &[Inequality],
                    asked: &[(i128, Vec<column::Id>)],
                    helped: &[(column::Id, usize)],
                    filled: &[Option<share::Filled>],
                ) -> (i128, u64) {
                    let mut read: u64 = 0;
                    let mut owned: Vec<usize> = self
                        .open
                        .iter()
                        .flat_map(|column| Limit::helping(helped, *column))
                        .collect();
                    let listed = owned.len();
                    owned.sort_unstable();
                    owned.dedup();
                    if owned.len() != listed {
                        return (0, read);
                    }
                    let mut increments: Vec<i128> = self
                        .open
                        .iter()
                        .map(|column| {
                            Limit::helping(helped, *column)
                                .filter_map(|at| {
                                    Some((
                                        inequalities.get(at)?,
                                        asked.get(at)?,
                                        filled.get(at)?.as_ref()?,
                                    ))
                                })
                                .filter(|(_, (_, taken), _)| taken.binary_search(column).is_ok())
                                .map(|(inequality, (free, _), filled)| {
                                    read = read.saturating_add(Priced::count(inequality));
                                    filled
                                        .asked(inequality, Some(*column))
                                        .saturating_sub(*free)
                                        .max(0)
                                })
                                .fold(0_i128, i128::saturating_add)
                        })
                        .collect();
                    increments.sort_unstable();
                    let zeros = i128::try_from(increments.len())
                        .unwrap_or(i128::MAX)
                        .saturating_sub(self.room);
                    let taken = usize::try_from(zeros).unwrap_or(0);

                    (
                        increments
                            .into_iter()
                            .take(taken)
                            .fold(0_i128, i128::saturating_add),
                        read,
                    )
                }

                fn helping(
                    helped: &[(column::Id, usize)],
                    column: column::Id,
                ) -> impl Iterator<Item = usize> + '_ {
                    let from = helped.partition_point(|(other, _)| *other < column);

                    helped
                        .get(from..)
                        .unwrap_or(&[])
                        .iter()
                        .take_while(move |(other, _)| *other == column)
                        .map(|(_, at)| *at)
                }
            }

            // Two-round equal cost-share pricing across a block's inequalities.
            #[derive(Clone, Debug, PartialEq, Eq)]
            pub(crate) struct Priced {
                first: Vec<(column::Id, i128)>,
                second: Vec<(column::Id, i128)>,
            }

            impl Priced {
                pub(crate) fn new(
                    costs: &[(column::Id, i64)],
                    inequalities: &[Inequality],
                    steps: &mut bound::Steps<'_>,
                ) -> (Priced, u64) {
                    let mut cost = bound::Cursor::new(costs);
                    let first = Priced::equal(inequalities.iter(), |column| {
                        cost.get(column).map_or(0, i128::from)
                    });

                    Priced::carried(first, inequalities, steps)
                }

                pub(crate) fn filled(&self, inequality: &Inequality) -> share::Filled {
                    share::Filled {
                        first: Priced::fill(&self.first, inequality),
                        second: Priced::fill(&self.second, inequality),
                    }
                }

                pub(crate) fn count(inequality: &Inequality) -> u64 {
                    u64::try_from(inequality.helpers().len()).unwrap_or(u64::MAX)
                }

                fn carried(
                    first: Vec<(column::Id, i128)>,
                    inequalities: &[Inequality],
                    steps: &mut bound::Steps<'_>,
                ) -> (Priced, u64) {
                    let mut read: u64 = 0;
                    let mut carried: Vec<(column::Id, i128)> = Vec::new();
                    for inequality in inequalities {
                        let whole: Vec<_> = inequality
                            .hurters()
                            .iter()
                            .filter(|term| term.integrality == column::Integrality::Integer)
                            .collect();
                        if whole.is_empty() {
                            continue;
                        }
                        let fill = Priced::fill(&first, inequality);
                        let entries = Priced::count(inequality);
                        read = read.saturating_add(entries);
                        for hurter in whole {
                            if let Some((down, _)) = fill.least(hurter.gain, None) {
                                carried.push((hurter.column, down));
                            }
                        }
                        if !steps.step(entries) {
                            break;
                        }
                    }
                    carried.sort_by_key(|(column, _)| *column);
                    let mut summed: Vec<(column::Id, i128)> = Vec::new();
                    for (column, down) in carried {
                        match summed.last_mut() {
                            Some((last, sum)) if *last == column => *sum = sum.saturating_add(down),
                            _ => summed.push((column, down)),
                        }
                    }
                    let mut share = bound::Cursor::new(&summed);
                    let second = Priced::equal(
                        inequalities.iter().filter(|inequality| inequality.need > 0),
                        |column| share.get(column).unwrap_or(0),
                    );

                    (Priced { first, second }, read)
                }

                fn equal<'i>(
                    inequalities: impl Iterator<Item = &'i Inequality>,
                    mut worth: impl FnMut(column::Id) -> i128,
                ) -> Vec<(column::Id, i128)> {
                    let mut helping: Vec<column::Id> = inequalities
                        .flat_map(|inequality| {
                            inequality.helpers().iter().map(|helper| helper.column)
                        })
                        .collect();
                    helping.sort_unstable();
                    let mut counts: Vec<(column::Id, i128)> = Vec::new();
                    for column in helping {
                        match counts.last_mut() {
                            Some((last, count)) if *last == column => {
                                *count = count.saturating_add(1)
                            }
                            _ => counts.push((column, 1)),
                        }
                    }

                    counts
                        .into_iter()
                        .filter_map(|(column, count)| {
                            let worth = worth(column);
                            (worth > 0).then(|| (column, worth.checked_div(count).unwrap_or(0)))
                        })
                        .collect()
                }

                fn fill(shares: &[(column::Id, i128)], inequality: &Inequality) -> share::Fill {
                    let mut share = bound::Cursor::new(shares);

                    share::Fill::new(
                        inequality
                            .helpers()
                            .iter()
                            .map(|term| {
                                let unit = share.get(term.column).unwrap_or(0);
                                share::FillMove {
                                    gain: term.gain,
                                    unit,
                                    room: term.room,
                                    column: term.column,
                                }
                            })
                            .collect(),
                    )
                }
            }
        }

        use milp_core::lp::propagation::activity;
        use milp_core::model::{column, problem, row};

        use crate::member::blocks::bound;

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) struct Term {
            pub(crate) column: column::Id,
            pub(crate) gain: i128,
            pub(crate) room: i128,
            pub(crate) integrality: column::Integrality,
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) struct FillMove {
            pub(crate) gain: i128,
            pub(crate) unit: i128,
            pub(crate) room: i128,
            pub(crate) column: column::Id,
        }

        #[derive(Clone, Debug, PartialEq, Eq)]
        pub(crate) struct Fill {
            moves: Vec<FillMove>,
        }

        impl Fill {
            pub(crate) fn new(mut moves: Vec<FillMove>) -> Fill {
                // u1 / g1 < u2 / g2 as u1 · g2 < u2 · g1; gains are positive.
                moves.sort_by(|left, right| {
                    left.unit
                        .saturating_mul(right.gain)
                        .cmp(&right.unit.saturating_mul(left.gain))
                        .then(right.gain.cmp(&left.gain))
                        .then(right.room.cmp(&left.room))
                        .then(left.column.cmp(&right.column))
                });

                Fill { moves }
            }

            pub(crate) fn taken(&self, need: i128) -> Vec<column::Id> {
                let mut left = need;
                let mut taken = Vec::new();
                for m in &self.moves {
                    if left <= 0 {
                        break;
                    }
                    taken.push(m.column);
                    left = left.saturating_sub(m.gain.saturating_mul(m.room));
                }
                taken.sort_unstable();

                taken
            }

            pub(crate) fn least(
                &self,
                need: i128,
                without: Option<column::Id>,
            ) -> Option<(i128, i128)> {
                if need <= 0 {
                    return Some((0, 0));
                }
                let mut left = need;
                let mut cost = 0_i128;
                let kept = self.moves.iter().filter(|m| Some(m.column) != without);
                for m in kept {
                    let most = m.gain.checked_mul(m.room)?;
                    if most >= left {
                        let part = m.unit.checked_mul(left)?;
                        let down = part.checked_div(m.gain)?;
                        let up = part
                            .checked_add(m.gain.checked_sub(1)?)?
                            .checked_div(m.gain)?;

                        return Some((cost.checked_add(down)?, cost.checked_add(up)?));
                    }
                    left = left.checked_sub(most)?;
                    cost = cost.checked_add(m.unit.checked_mul(m.room)?)?;
                }

                None
            }
        }

        #[derive(Clone, Debug, PartialEq, Eq)]
        pub(crate) struct Filled {
            pub(crate) first: Fill,
            pub(crate) second: Fill,
        }

        impl Filled {
            pub(crate) fn asked(
                &self,
                inequality: &pricing::Inequality,
                without: Option<column::Id>,
            ) -> i128 {
                if inequality.need <= 0 {
                    return 0;
                }
                let whole = inequality
                    .helpers()
                    .iter()
                    .filter(|term| Some(term.column) != without)
                    .all(|term| term.integrality == column::Integrality::Integer);
                let first = self
                    .first
                    .least(inequality.need, without)
                    .map_or(0, |(down, up)| {
                        match whole && inequality.hurters().is_empty() {
                            true => up,
                            false => down,
                        }
                    });
                let second = self
                    .second
                    .least(inequality.need, without)
                    .map_or(0, |(down, up)| match whole {
                        true => up,
                        false => down,
                    });

                first.saturating_add(second)
            }

            pub(crate) fn taken(&self, inequality: &pricing::Inequality) -> Vec<column::Id> {
                if inequality.need <= 0 {
                    return Vec::new();
                }
                let mut taken = self.first.taken(inequality.need);
                taken.extend(self.second.taken(inequality.need));
                taken.sort_unstable();
                taken.dedup();

                taken
            }
        }

        #[derive(Clone, Copy, Debug)]
        pub(crate) struct Share<'a> {
            problem: &'a problem::MipProblem,
            bound: bound::Bound<'a>,
        }

        impl<'a> Share<'a> {
            pub(crate) fn new(
                problem: &'a problem::MipProblem,
                bound: bound::Bound<'a>,
            ) -> Share<'a> {
                Share { problem, bound }
            }

            pub(crate) fn lower(
                &self,
                costs: &[(column::Id, i64)],
                rows: &[row::Id],
                activities: &activity::Activities<'_>,
                steps: &mut bound::Steps<'_>,
            ) -> (Option<i128>, u64) {
                let mut read = u64::try_from(costs.len()).unwrap_or(u64::MAX);
                if costs.iter().any(|(_, c)| *c < 0) {
                    return (None, read);
                }
                let base = costs.iter().try_fold(0_i128, |sum, (column, c)| {
                    let (lower, _) = activities.range(*column)?;
                    sum.checked_add(i128::from(*c).checked_mul(lower)?)
                });
                let Some(base) = base else {
                    return (None, read);
                };
                let mut inequalities = Vec::new();
                let mut limits = Vec::new();
                for row in rows {
                    let Some(listed) = self.problem.rows().get(*row) else {
                        continue;
                    };
                    let terms = u64::try_from(listed.terms().len()).unwrap_or(u64::MAX);
                    read = read.saturating_add(terms);
                    if !steps.step(terms) {
                        return (None, read);
                    }
                    let (low, high) = self.bound.sides(*row);
                    inequalities.extend(
                        pricing::Inequality::of(
                            self.problem,
                            listed.terms(),
                            low,
                            high,
                            activities,
                        )
                        .into_iter()
                        .flatten(),
                    );
                    limits.extend(pricing::Limit::of(
                        self.problem,
                        listed.terms(),
                        high,
                        activities,
                    ));
                }
                let (priced, filled) = pricing::Priced::new(costs, &inequalities, steps);
                read = read.saturating_add(filled);
                if steps.stop().is_some() {
                    return (None, read);
                }
                let (total, reading) = Share::asked(&priced, &inequalities, &limits, steps);
                read = read.saturating_add(reading);
                if steps.stop().is_some() {
                    return (None, read);
                }

                (base.checked_add(total), read)
            }

            fn asked(
                priced: &pricing::Priced,
                inequalities: &[pricing::Inequality],
                limits: &[pricing::Limit],
                steps: &mut bound::Steps<'_>,
            ) -> (i128, u64) {
                let mut read: u64 = 0;
                if limits.is_empty() {
                    let mut total = 0_i128;
                    for inequality in inequalities.iter().filter(|inequality| inequality.need > 0) {
                        let entries = pricing::Priced::count(inequality).saturating_mul(2);
                        read = read.saturating_add(entries);
                        total =
                            total.saturating_add(priced.filled(inequality).asked(inequality, None));
                        if !steps.step(entries) {
                            break;
                        }
                    }

                    return (total, read);
                }
                let mut helped: Vec<(column::Id, usize)> = Vec::new();
                let mut filled: Vec<Option<Filled>> = Vec::with_capacity(inequalities.len());
                for (at, inequality) in inequalities.iter().enumerate() {
                    if inequality.need <= 0 {
                        filled.push(None);
                        continue;
                    }
                    let entries = pricing::Priced::count(inequality).saturating_mul(2);
                    read = read.saturating_add(entries);
                    helped.extend(
                        inequality
                            .helpers()
                            .iter()
                            .map(|helper| (helper.column, at)),
                    );
                    filled.push(Some(priced.filled(inequality)));
                    if !steps.step(entries) {
                        return (0, read);
                    }
                }
                helped.sort_unstable();
                let asked: Vec<(i128, Vec<column::Id>)> = inequalities
                    .iter()
                    .zip(&filled)
                    .map(|(inequality, filled)| match filled {
                        Some(filled) => (filled.asked(inequality, None), filled.taken(inequality)),
                        None => (0, Vec::new()),
                    })
                    .collect();
                let mut gain = 0_i128;
                for limit in limits {
                    let (more, reading) = limit.gain(inequalities, &asked, &helped, &filled);
                    read = read.saturating_add(reading);
                    gain = gain.max(more);
                    if !steps.step(reading) {
                        break;
                    }
                }
                let total = asked
                    .iter()
                    .fold(0_i128, |sum, (one, _)| sum.saturating_add(*one));

                (total.saturating_add(gain), read)
            }
        }
    }

    use std::cmp::Ordering;

    use milp_core::control::{job, stop, tally};
    use milp_core::lp::propagation::activity;
    use milp_core::model::{column, problem, row};

    use crate::member::blocks::enumeration;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct BranchHint {
        pub(crate) column: column::Id,
        pub(crate) lean: enumeration::Lean,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum Asked {
        Met,
        Short {
            extra: i128,
            first: Option<BranchHint>,
            fill: Option<Vec<(column::Id, i128)>>,
        },
        Empty,
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Cursor<'t, V> {
        table: &'t [(column::Id, V)],
        from: usize,
    }

    impl<'t, V: Copy> Cursor<'t, V> {
        pub(crate) fn new(table: &'t [(column::Id, V)]) -> Cursor<'t, V> {
            Cursor { table, from: 0 }
        }

        pub(crate) fn get(&mut self, column: column::Id) -> Option<V> {
            let behind = self
                .table
                .get(self.from.saturating_sub(1))
                .is_some_and(|(at, _)| *at >= column);
            if behind {
                self.from = 0;
            }
            let rest = self.table.get(self.from..).unwrap_or(&[]);
            let mut step = 1_usize;
            while rest.get(step).is_some_and(|(at, _)| *at < column) {
                step = step.saturating_mul(2);
            }
            let window = rest.get(..step.saturating_add(1)).unwrap_or(rest);
            let place = window.partition_point(|(at, _)| *at < column);
            self.from = self.from.saturating_add(place);

            match self.table.get(self.from) {
                Some((at, value)) if *at == column => Some(*value),
                _ => None,
            }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Reading {
        pub(crate) lower: Option<i128>,
        pub(crate) met: enumeration::Met,
        pub(crate) hint: Option<BranchHint>,
        pub(crate) fill: Option<Vec<(column::Id, i128)>>,
        pub(crate) read: u64,
    }

    #[derive(Debug)]
    pub(crate) struct Steps<'p> {
        pace: &'p mut job::Pace,
        stepped: u64,
        stop: Option<stop::Cause>,
    }

    impl<'p> Steps<'p> {
        pub(crate) fn new(pace: &'p mut job::Pace) -> Steps<'p> {
            Steps {
                pace,
                stepped: 0,
                stop: None,
            }
        }

        pub(crate) fn step(&mut self, entries: u64) -> bool {
            if self.stop.is_some() {
                return false;
            }
            self.stepped = self.stepped.saturating_add(entries);
            if let job::Verdict::Stop(cause) =
                self.pace.step(tally::Tally::propagation(entries), entries)
            {
                self.stop = Some(cause);
            }

            self.stop.is_none()
        }

        pub(crate) fn checked(&mut self, read: u64) -> bool {
            self.pace.meter(tally::Tally::propagation(read));
            if self.stop.is_none()
                && let job::Verdict::Stop(cause) = self.pace.did()
            {
                self.stop = Some(cause);
            }

            self.stop.is_none()
        }

        pub(crate) fn stepped(&self) -> u64 {
            self.stepped
        }

        pub(crate) fn stop(&self) -> Option<stop::Cause> {
            self.stop
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Taken {
        least: usize,
        words: Vec<u64>,
    }

    impl Taken {
        const BITS: usize = 64;

        pub(crate) fn over<'c>(columns: impl Iterator<Item = &'c column::Id>) -> Taken {
            let (least, most) = columns.fold((usize::MAX, 0_usize), |(least, most), column| {
                (least.min(column.slot()), most.max(column.slot()))
            });
            let width = match most >= least {
                true => most.saturating_sub(least).saturating_add(1),
                false => 0,
            };

            Taken {
                least: least.min(most),
                words: vec![0; width.div_ceil(Taken::BITS)],
            }
        }

        pub(crate) fn contains(&self, column: column::Id) -> bool {
            let Some(at) = column.slot().checked_sub(self.least) else {
                return false;
            };

            self.words
                .get(at / Taken::BITS)
                .is_some_and(|word| word & (1 << (at % Taken::BITS)) != 0)
        }

        pub(crate) fn insert(&mut self, column: column::Id) {
            let Some(at) = column.slot().checked_sub(self.least) else {
                return;
            };
            if let Some(word) = self.words.get_mut(at / Taken::BITS) {
                *word |= 1 << (at % Taken::BITS);
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Bound<'a> {
        problem: &'a problem::MipProblem,
        sides: &'a [(Option<i128>, Option<i128>)],
    }

    impl<'a> Bound<'a> {
        pub(crate) fn new(
            problem: &'a problem::MipProblem,
            sides: &'a [(Option<i128>, Option<i128>)],
        ) -> Bound<'a> {
            Bound { problem, sides }
        }

        pub(crate) fn sides(&self, row: row::Id) -> (Option<i128>, Option<i128>) {
            self.sides.get(row.slot()).copied().unwrap_or((None, None))
        }

        pub(crate) fn preferred(
            column: column::Id,
            costs: &[(column::Id, i64)],
            activities: &activity::Activities<'_>,
        ) -> i128 {
            let (lower, upper) = activities.range(column).unwrap_or((0, 0));

            match Bound::cost(column, costs) < 0 {
                true => upper,
                false => lower,
            }
        }

        pub(crate) fn linear(
            &self,
            costs: &[(column::Id, i64)],
            rows: &[row::Id],
            activities: &activity::Activities<'_>,
            steps: &mut Steps<'_>,
        ) -> Reading {
            let mut read = u64::try_from(costs.len()).unwrap_or(u64::MAX);
            let base = costs.iter().try_fold(0_i128, |sum, (column, c)| {
                let (lower, upper) = activities.range(*column)?;
                let c = i128::from(*c);
                sum.checked_add(c.checked_mul(lower)?.min(c.checked_mul(upper)?))
            });
            let mut met = enumeration::Met::Met;
            let mut hint = None;
            let mut fill = None;
            let mut most = -1_i128;
            let mut asked: Vec<(i128, row::Id)> = Vec::new();
            for row in rows {
                let Some(listed) = self.problem.rows().get(*row) else {
                    continue;
                };
                let terms = u64::try_from(listed.terms().len()).unwrap_or(u64::MAX);
                read = read.saturating_add(terms);
                let (low, high) = self.sides(*row);
                let row_asked = Bound::row(listed.terms(), costs, low, high, activities);
                if !steps.step(terms) {
                    met = enumeration::Met::Unmet;
                    fill = None;
                    break;
                }
                match row_asked {
                    Some(Asked::Met) => {}
                    Some(Asked::Empty) => {
                        return Reading {
                            lower: None,
                            met: enumeration::Met::Unmet,
                            hint: None,
                            fill: None,
                            read,
                        };
                    }
                    Some(Asked::Short {
                        extra,
                        first,
                        fill: filled,
                    }) => {
                        met = enumeration::Met::Unmet;
                        if rows.len() == 1 {
                            fill = filled;
                        }
                        if extra > most {
                            most = extra;
                            hint = first;
                        }
                        if extra > 0 {
                            asked.push((extra, *row));
                        }
                    }
                    None => met = enumeration::Met::Unmet,
                }
            }
            asked.sort_by(|(one, at), (other, then)| other.cmp(one).then(at.cmp(then)));
            let moving: Vec<(i128, Vec<column::Id>)> = asked
                .into_iter()
                .filter_map(|(more, row)| {
                    let listed = self.problem.rows().get(row)?;
                    let open = listed
                        .terms()
                        .iter()
                        .map(|(column, _)| *column)
                        .filter(|column| activities.range(*column).is_some_and(|(lo, hi)| lo < hi))
                        .collect();
                    Some((more, open))
                })
                .collect();
            let mut taken = Taken::over(moving.iter().flat_map(|(_, open)| open.iter()));
            let mut extra = 0_i128;
            for (more, open) in moving {
                if open.iter().any(|column| taken.contains(*column)) {
                    continue;
                }
                for column in open {
                    taken.insert(column);
                }
                extra = extra.saturating_add(more);
            }

            Reading {
                lower: Some(base.map_or(i128::MIN, |base| base.saturating_add(extra))),
                met,
                hint,
                fill,
                read,
            }
        }

        fn cost(column: column::Id, costs: &[(column::Id, i64)]) -> i128 {
            costs
                .binary_search_by_key(&column, |(id, _)| *id)
                .ok()
                .and_then(|slot| costs.get(slot))
                .map_or(0, |(_, c)| i128::from(*c))
        }

        fn row(
            terms: &[(column::Id, i64)],
            costs: &[(column::Id, i64)],
            low: Option<i128>,
            high: Option<i128>,
            activities: &activity::Activities<'_>,
        ) -> Option<Asked> {
            let scan = |kept: Option<bool>| -> Option<(i128, Vec<ActivityMove>)> {
                let mut at = 0_i128;
                let mut moves: Vec<ActivityMove> = Vec::new();
                let mut cost = Cursor::new(costs);
                for (column, a) in terms {
                    let (lower, upper) = activities.range(*column)?;
                    let c = cost.get(*column).map_or(0, i128::from);
                    let a = i128::from(*a);
                    let room = upper.checked_sub(lower)?;
                    let (start, cost, lean, step) = match c < 0 {
                        true => (
                            upper,
                            c.checked_neg()?,
                            enumeration::Lean::Down,
                            a.checked_neg()?,
                        ),
                        false => (lower, c, enumeration::Lean::Up, a),
                    };
                    at = at.checked_add(a.checked_mul(start)?)?;
                    if room == 0 {
                        continue;
                    }
                    match (step.cmp(&0), kept) {
                        (Ordering::Greater, Some(true)) => {
                            moves.push(ActivityMove {
                                step,
                                cost,
                                room,
                                column: *column,
                                lean,
                                start,
                            });
                        }
                        (Ordering::Less, kept) => {
                            let gain = step.checked_neg()?;
                            if kept == Some(false) {
                                moves.push(ActivityMove {
                                    step: gain,
                                    cost,
                                    room,
                                    column: *column,
                                    lean,
                                    start,
                                });
                            }
                        }
                        _ => {}
                    }
                }
                Some((at, moves))
            };
            let (at, _) = scan(None)?;
            let need_up = low.map_or(Some(0), |low| low.checked_sub(at).map(|need| need.max(0)))?;
            let need_down =
                high.map_or(Some(0), |high| at.checked_sub(high).map(|need| need.max(0)))?;

            match (need_up > 0, need_down > 0) {
                (true, _) => Bound::fill(scan(Some(true))?.1, need_up),
                (_, true) => Bound::fill(scan(Some(false))?.1, need_down),
                _ => Some(Asked::Met),
            }
        }

        fn fill(mut moves: Vec<ActivityMove>, need: i128) -> Option<Asked> {
            moves.sort_by(|left, right| {
                left.cost
                    .saturating_mul(right.step)
                    .cmp(&right.cost.saturating_mul(left.step))
                    .then(left.column.cmp(&right.column))
            });
            let first = moves.first().map(|m| BranchHint {
                column: m.column,
                lean: m.lean,
            });
            let mut left = need;
            let mut cost = 0_i128;
            let mut moved: Vec<(column::Id, i128)> = Vec::new();
            let shifted = |start: i128, way: enumeration::Lean, units: i128| match way {
                enumeration::Lean::Up => start.checked_add(units),
                enumeration::Lean::Down => start.checked_sub(units),
            };
            for m in moves {
                let most = m.step.checked_mul(m.room)?;
                if most >= left {
                    let part = m.cost.checked_mul(left)?;
                    let rounded = part
                        .checked_add(m.step.checked_sub(1)?)?
                        .checked_div(m.step)?;
                    let whole = left.checked_rem(m.step)? == 0;
                    let fill = match whole {
                        true => {
                            moved.push((
                                m.column,
                                shifted(m.start, m.lean, left.checked_div(m.step)?)?,
                            ));
                            moved.sort();
                            Some(moved)
                        }
                        false => None,
                    };
                    return Some(Asked::Short {
                        extra: cost.checked_add(rounded)?,
                        first,
                        fill,
                    });
                }
                left = left.checked_sub(most)?;
                cost = cost.checked_add(m.cost.checked_mul(m.room)?)?;
                moved.push((m.column, shifted(m.start, m.lean, m.room)?));
            }

            Some(Asked::Empty)
        }
    }

    struct ActivityMove {
        step: i128,
        cost: i128,
        room: i128,
        column: column::Id,
        lean: enumeration::Lean,
        start: i128,
    }
}
pub(crate) mod enumeration {
    //! Depth-first branch and bound with bound propagation at each node.
    //!
    //! # References
    //!
    //! - A. H. Land, A. G. Doig (1960). An automatic method of solving discrete programming problems. Econometrica 28(3):497-520.
    //! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.

    use milp_core::lp::propagation::activity;
    use milp_core::model::{column, problem};
    use milp_simplex::bound as engine_bound;

    use crate::member::blocks::{bound, frame, partition, pass};

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Lean {
        Up,
        Down,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Met {
        Met,
        Unmet,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Settled {
        Settled,
        Open,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Solved {
        All,
        Partial,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum Found {
        Best {
            value: i128,
            values: Vec<(column::Id, i128)>,
            amounts: Vec<i128>,
        },
        Infeasible,
        Over {
            lower: i128,
        },
    }

    impl Found {
        pub(crate) fn place(&self, values: &mut [i128]) {
            if let Found::Best { values: best, .. } = self {
                for (column, value) in best {
                    if let Some(entry) = values.get_mut(column.slot()) {
                        *entry = *value;
                    }
                }
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct BoxRange {
        pub(crate) lo: i128,
        pub(crate) hi: i128,
    }

    pub(crate) struct Node {
        pub(crate) mark: activity::Mark,
        pub(crate) column: column::Id,
        pub(crate) children: Vec<BoxRange>,
        pub(crate) next: usize,
    }

    impl Node {
        const VALUES: i128 = 4;

        pub(crate) fn new(
            mark: activity::Mark,
            column: column::Id,
            children: Vec<BoxRange>,
        ) -> Node {
            Node {
                mark,
                column,
                children,
                next: 0,
            }
        }

        pub(crate) fn children(range: BoxRange, lean: Lean) -> Vec<BoxRange> {
            match range.hi.saturating_sub(range.lo) < Node::VALUES {
                true => {
                    let values = (range.lo..=range.hi).map(|value| BoxRange {
                        lo: value,
                        hi: value,
                    });
                    match lean {
                        Lean::Down => values.collect(),
                        Lean::Up => values.rev().collect(),
                    }
                }
                false => {
                    let middle = range
                        .lo
                        .saturating_add(range.hi.saturating_sub(range.lo) / 2);
                    let halves = [
                        BoxRange {
                            lo: range.lo,
                            hi: middle,
                        },
                        BoxRange {
                            lo: middle.saturating_add(1),
                            hi: range.hi,
                        },
                    ];
                    match lean {
                        Lean::Down => halves.to_vec(),
                        Lean::Up => halves.into_iter().rev().collect(),
                    }
                }
            }
        }
    }

    pub(crate) enum Visit {
        Pruned,
        Leaf(Found),
        Branch(column::Id, Vec<BoxRange>),
    }

    pub(crate) struct Leaf;

    impl Leaf {
        pub(crate) fn preferred(
            block: &partition::Block,
            costs: &[(column::Id, i64)],
            caps: &[pass::Cap],
            reading: &bound::Reading,
            lower: i128,
            activities: &activity::Activities<'_>,
        ) -> Option<Found> {
            let fill = match (reading.met, &reading.fill) {
                (Met::Met, _) => &[][..],
                (Met::Unmet, Some(fill)) => fill.as_slice(),
                (Met::Unmet, None) => return None,
            };
            let values: Vec<(column::Id, i128)> = block
                .columns
                .iter()
                .map(|column| {
                    let value = fill
                        .binary_search_by_key(column, |(id, _)| *id)
                        .ok()
                        .and_then(|slot| fill.get(slot))
                        .map_or_else(
                            || bound::Bound::preferred(*column, costs, activities),
                            |(_, value)| *value,
                        );
                    (*column, value)
                })
                .collect();
            let capped = caps.iter().all(|cap| {
                let at = cap.terms.iter().try_fold(0_i128, |sum, (column, a)| {
                    let value = values
                        .binary_search_by_key(column, |(id, _)| *id)
                        .ok()
                        .and_then(|slot| values.get(slot))
                        .map_or_else(
                            || activities.range(*column).map(|(lo, _)| lo),
                            |(_, value)| Some(*value),
                        )?;
                    sum.checked_add(i128::from(*a).checked_mul(value)?)
                });
                at.is_some_and(|at| at <= cap.most)
            });

            capped.then_some(Found::Best {
                value: lower,
                values,
                amounts: Vec::new(),
            })
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Target<'a> {
        pub(crate) block: &'a partition::Block,
        pub(crate) goal: &'a frame::Goal,
        pub(crate) caps: &'a [pass::Cap],
        pub(crate) ranking: partition::Ranking,
        pub(crate) ceiling: Option<i128>,
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Limits {
        pub(crate) nodes: u64,
        pub(crate) entries: u64,
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Enumeration<'a> {
        pub(crate) problem: &'a problem::MipProblem,
        pub(crate) bound: bound::Bound<'a>,
        pub(crate) target: Target<'a>,
        pub(crate) limits: Limits,
    }

    impl Enumeration<'_> {
        pub(crate) fn run(
            &self,
            activities: &mut activity::Activities<'_>,
            steps: &mut bound::Steps<'_>,
        ) -> (Found, u64, u64) {
            let start = activities.mark();
            let touched = activities.touched();
            let limit = touched.saturating_add(self.limits.entries);
            let order =
                partition::Order::of(self.target.block, self.target.goal, self.target.ranking);
            let mut read: u64 = 0;
            let mut nodes: u64 = 1;
            let mut best: Option<Found> = None;
            let mut stack: Vec<Node> = Vec::new();
            let (root, lower) = self.visit(activities, &order, best.as_ref(), &mut read, steps);
            let Some(lower) = lower else {
                activities.undo(start);
                return (Found::Infeasible, nodes, read);
            };
            let mut over = steps.stop().is_some();
            let mut stepped = touched;
            match root {
                Visit::Pruned => {}
                Visit::Leaf(leaf) => best = Some(leaf),
                Visit::Branch(column, children) => {
                    stack.push(Node::new(activities.mark(), column, children));
                }
            }
            while !over && let Some(frame) = stack.last_mut() {
                activities.undo(frame.mark);
                let child = frame.children.get(frame.next).copied();
                frame.next = frame.next.saturating_add(1);
                let column = frame.column;
                let Some(range) = child else {
                    stack.pop();
                    continue;
                };
                let spent = activities
                    .touched()
                    .saturating_sub(touched)
                    .saturating_add(read);
                if nodes >= self.limits.nodes || spent >= self.limits.entries {
                    over = true;
                    break;
                }
                let narrowed = Enumeration::narrow(activities, column, range, limit);
                let at = activities.touched();
                let going = steps.step(at.saturating_sub(stepped));
                stepped = stepped.max(at);
                if !going {
                    over = true;
                    break;
                }
                match narrowed {
                    activity::Verdict::Holds => {}
                    activity::Verdict::Empty => continue,
                    activity::Verdict::Spent => {
                        over = true;
                        break;
                    }
                }
                nodes = nodes.saturating_add(1);
                let visited = self
                    .visit(activities, &order, best.as_ref(), &mut read, steps)
                    .0;
                if steps.stop().is_some() {
                    over = true;
                    break;
                }
                match visited {
                    Visit::Pruned => {}
                    Visit::Leaf(leaf) => best = Some(leaf),
                    Visit::Branch(column, children) => {
                        stack.push(Node::new(activities.mark(), column, children));
                    }
                }
            }
            activities.undo(start);
            let read = read.saturating_add(activities.touched().saturating_sub(touched));
            let found = match (over, best) {
                (true, _) => Found::Over { lower },
                (false, Some(best)) => best,
                (false, None) => Found::Infeasible,
            };

            (found, nodes, read)
        }

        fn visit(
            &self,
            activities: &activity::Activities<'_>,
            order: &[bound::BranchHint],
            best: Option<&Found>,
            read: &mut u64,
            steps: &mut bound::Steps<'_>,
        ) -> (Visit, Option<i128>) {
            let reading = self.target.goal.lower(
                self.problem,
                &self.bound,
                &self.target.block.rows,
                activities,
                steps,
            );
            *read = read.saturating_add(reading.read);
            let Some(lower) = reading.lower else {
                return (Visit::Pruned, None);
            };
            if self.target.ceiling.is_some_and(|ceiling| lower > ceiling) {
                return (Visit::Pruned, Some(lower));
            }
            for cap in self.target.caps {
                let least =
                    self.bound
                        .linear(&cap.terms, &self.target.block.rows, activities, steps);
                *read = read.saturating_add(least.read);
                if least.lower.is_none_or(|least| least > cap.most) {
                    return (Visit::Pruned, None);
                }
            }
            let amounts = frame::Amounts::of(self.target.block, self.target.ranking, activities);
            if let Some(Found::Best {
                value,
                amounts: held,
                ..
            }) = best
            {
                let beaten = match self.target.ranking {
                    partition::Ranking::Unranked => lower >= *value,
                    partition::Ranking::Ranked => {
                        lower > *value
                            || (lower == *value && frame::Amounts::outranked(&amounts, held))
                    }
                };
                if beaten {
                    return (Visit::Pruned, Some(lower));
                }
            }
            if let frame::Goal::Linear(costs) = self.target.goal
                && (self.target.ranking == partition::Ranking::Unranked
                    || self.target.block.ties.is_empty())
                && let Some(leaf) = Leaf::preferred(
                    self.target.block,
                    costs,
                    self.target.caps,
                    &reading,
                    lower,
                    activities,
                )
            {
                return (Visit::Leaf(leaf), Some(lower));
            }
            let hinted = reading.hint.and_then(|hint| {
                let (lo, hi) = activities.range(hint.column)?;
                (lo < hi).then_some((hint, BoxRange { lo, hi }))
            });
            let open = hinted.or_else(|| {
                order.iter().find_map(|hint| {
                    let (lo, hi) = activities.range(hint.column)?;
                    (lo < hi).then_some((*hint, BoxRange { lo, hi }))
                })
            });
            let Some((hint, range)) = open else {
                let values = self
                    .target
                    .block
                    .columns
                    .iter()
                    .map(|column| {
                        let value = activities.range(*column).map_or(0, |(lo, _)| lo);
                        (*column, value)
                    })
                    .collect();
                let leaf = Found::Best {
                    value: lower,
                    values,
                    amounts: amounts.iter().map(|(lo, _)| *lo).collect(),
                };
                return (Visit::Leaf(leaf), Some(lower));
            };
            let children = Node::children(range, hint.lean);

            (Visit::Branch(hint.column, children), Some(lower))
        }

        fn narrow(
            activities: &mut activity::Activities<'_>,
            column: column::Id,
            range: BoxRange,
            limit: u64,
        ) -> activity::Verdict {
            if range.lo == range.hi {
                return activities.fix(column, range.lo, limit);
            }
            let (now_lo, now_hi) = activities.range(column).unwrap_or((range.lo, range.hi));
            let raised = match range.lo > now_lo {
                true => activities.bound(column, engine_bound::Side::Lower, range.lo, limit),
                false => activity::Verdict::Holds,
            };

            match (raised, range.hi < now_hi) {
                (activity::Verdict::Holds, true) => {
                    activities.bound(column, engine_bound::Side::Upper, range.hi, limit)
                }
                (verdict, _) => verdict,
            }
        }
    }
}
pub(crate) mod frame {
    //! Prepare a block frame, tie amounts, and objective goal from a level's partition and holds, because enumeration and bounding read the same block-local view.

    use std::collections::BTreeMap;

    use milp_core::control::job;
    use milp_core::invariant;
    use milp_core::lp::propagation::activity;
    use milp_core::lp::structure::slack;
    use milp_core::model::{
        annotation, column, indicator, level, objective, priority, problem, row, tie,
    };
    use milp_core::space::hold;
    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::member::blocks::{self, bound, enumeration, partition};

    pub(crate) struct FormRequest<'p, 'a> {
        pub(crate) problem: &'p problem::MipProblem,
        pub(crate) records: &'a [indicator::Indicator],
        pub(crate) caps: &'a hold::Caps,
        pub(crate) held: &'a [hold::Hold],
        pub(crate) levels: &'a [level::View],
        pub(crate) shaping: partition::Shaping,
        pub(crate) settings: &'a blocks::Settings,
    }

    pub(crate) struct RowView {
        pub(crate) sides: Vec<(Option<i128>, Option<i128>)>,
        pub(crate) slack: slack::Slack,
    }

    pub(crate) struct ObjectiveView {
        pub(crate) costs: Vec<(column::Id, i64)>,
        pub(crate) goals: Vec<Vec<(column::Id, i64)>>,
        pub(crate) offset: i128,
        pub(crate) shape: partition::Shape,
        pub(crate) ranking: partition::Ranking,
    }

    pub(crate) struct Frame<'p> {
        pub(crate) problem: &'p problem::MipProblem,
        pub(crate) rows: RowView,
        pub(crate) objective: ObjectiveView,
        pub(crate) partition: partition::Partition,
    }

    impl<'p> Frame<'p> {
        const READINGS: u64 = 2;

        pub(crate) fn form(
            request: FormRequest<'p, '_>,
            pace: &mut job::Pace,
        ) -> Result<Result<(Frame<'p>, u64), u64>, invariant::Error> {
            let problem = request.problem;
            let (row_caps, column_caps) = (request.caps.rows(), request.caps.columns());
            let Some(level) = request.levels.last().copied() else {
                return Err(invariant::Error::new(&"blocks::frame"));
            };
            let (sides, held_rows) = slack::Sides::of(problem, row_caps, request.held).into_parts();
            let Some(listed) = problem.objectives().level(level.id()) else {
                return Err(invariant::Error::new(&"blocks::frame"));
            };
            let goals = request
                .levels
                .iter()
                .map(|view| {
                    let listed = problem
                        .objectives()
                        .level(view.id())
                        .ok_or_else(|| invariant::Error::new(&"blocks::frame"))?;
                    let mut costs: Vec<(column::Id, i64)> = problem
                        .objectives()
                        .objective(listed.objective())
                        .map(|objective| objective.terms().to_vec())
                        .unwrap_or_default()
                        .into_iter()
                        .filter(|(_, c)| *c != 0)
                        .collect();
                    costs.sort();
                    Ok(costs)
                })
                .collect::<Result<Vec<_>, invariant::Error>>()?;
            let costs = goals.last().cloned().unwrap_or_default();
            let mut costed: Vec<(column::Id, i64)> = goals.iter().flatten().copied().collect();
            costed.sort();
            costed.dedup_by_key(|(column, _)| *column);
            let ranking = match level.position() {
                level::Position::Last => partition::Ranking::Ranked,
                level::Position::Earlier => partition::Ranking::Unranked,
            };
            let pins = Frame::pins(problem, request.records, &costed, ranking);
            let caps = column_caps
                .iter()
                .fold(BTreeMap::new(), |mut caps, (column, cap)| {
                    caps.entry(*column)
                        .and_modify(|held: &mut i128| *held = (*held).min(*cap))
                        .or_insert(*cap);
                    caps
                });
            let boxes = problem
                .columns()
                .iter()
                .map(|(id, listed)| {
                    let lower = i128::from(listed.bounds().lower());
                    let upper = i128::from(listed.bounds().upper());
                    let capped = caps.get(&id).map_or(upper, |cap| upper.min(*cap));

                    (lower, capped.max(lower))
                })
                .collect();
            let slack = match slack::Slack::stepped(problem, &sides, boxes, &pins, pace) {
                Ok(slack) => slack,
                Err(read) => return Ok(Err(read)),
            };
            let shape = match request.shaping {
                partition::Shaping::Read => {
                    partition::Shape::of(problem, &costs, &sides, &slack, slack.boxes())
                }
                partition::Shaping::Additive => partition::Shape::Additive,
            };
            let box_ranges: Vec<partition::BoxRange> = slack
                .boxes()
                .iter()
                .map(|&(lower, upper)| partition::BoxRange { lower, upper })
                .collect();
            let cost_terms: Vec<partition::CostTerm> = costed
                .iter()
                .map(|&(column, cost)| partition::CostTerm { column, cost })
                .collect();
            let partition = match partition::Partition::new(
                partition::PartitionInput {
                    view: partition::ProblemView {
                        problem,
                        records: request.records,
                        slack: &slack,
                        boxes: &box_ranges,
                        held: &held_rows,
                        costs: &cost_terms,
                    },
                    options: partition::PartitionOptions {
                        shape: &shape,
                        ranking,
                        widest: request.settings.columns,
                    },
                },
                pace,
            ) {
                Ok(partition) => partition,
                Err(read) => return Ok(Err(slack.read().saturating_add(read))),
            };
            let read = slack.read().saturating_add(partition.read);

            Ok(Ok((
                Frame {
                    problem,
                    rows: RowView { sides, slack },
                    objective: ObjectiveView {
                        costs,
                        goals,
                        offset: listed.offset(),
                        shape,
                        ranking,
                    },
                    partition,
                },
                read,
            )))
        }

        pub(crate) fn reduced(&self) -> Option<problem::MipProblem> {
            let columns = self
                .problem
                .columns()
                .iter()
                .map(|(id, listed)| {
                    let (lo, hi) = self.rows.slack.boxes().get(id.slot()).copied()?;
                    let bounds = engine_column::Bounds::new(
                        i64::try_from(lo).ok()?,
                        i64::try_from(hi).ok()?,
                    )
                    .ok()?;
                    Some(column::Column::new(bounds, listed.integrality()))
                })
                .collect::<Option<Vec<_>>>()?;
            let rows = self
                .problem
                .rows()
                .iter()
                .filter(|(id, listed)| {
                    self.rows.slack.force(*id) == slack::Force::InForce
                        && !self.partition.held.contains(id)
                        && self.enumerated(listed.terms())
                })
                .map(|(id, listed)| {
                    let side = |value: i128| i64::try_from(value).ok();
                    let range = match self.rows.sides.get(id.slot()).copied()? {
                        (Some(low), Some(high)) if low == high => {
                            engine_row::Range::Equal(side(low)?)
                        }
                        (Some(low), Some(high)) => {
                            engine_row::Range::between(side(low)?, side(high)?).ok()?
                        }
                        (Some(low), None) => engine_row::Range::AtLeast(side(low)?),
                        (None, Some(high)) => engine_row::Range::AtMost(side(high)?),
                        (None, None) => return None,
                    };
                    Some(row::Row::new(
                        listed.terms().to_vec(),
                        range,
                        listed.origin(),
                    ))
                })
                .collect::<Option<Vec<_>>>()?;

            Some(problem::MipProblem::new(
                column::Columns::new(columns),
                row::Rows::new(rows),
                indicator::Indicators::default(),
                objective::Objectives::default(),
                tie::Order::default(),
                priority::Order::default(),
                annotation::Annotations::default(),
            ))
        }

        pub(crate) fn root<'r>(
            reduced: &'r problem::MipProblem,
        ) -> (Option<activity::Activities<'r>>, u64) {
            let entries: usize = reduced
                .rows()
                .iter()
                .map(|(_, listed)| listed.terms().len())
                .sum();
            let mut activities = activity::Activities::new(reduced, &[], &[]);
            let limit = activities.touched().saturating_add(
                u64::try_from(entries)
                    .unwrap_or(u64::MAX)
                    .saturating_mul(Frame::READINGS),
            );
            let verdict = activities.propagate(limit);
            let read = activities
                .touched()
                .saturating_add(u64::try_from(entries).unwrap_or(0));

            match verdict {
                activity::Verdict::Empty => (None, read),
                activity::Verdict::Holds | activity::Verdict::Spent => (Some(activities), read),
            }
        }

        fn enumerated(&self, terms: &[(column::Id, i64)]) -> bool {
            terms.iter().all(|(column, _)| {
                self.partition
                    .homes
                    .get(column.slot())
                    .copied()
                    .flatten()
                    .is_none_or(|at| self.partition.blocks.get(at).is_some_and(|b| b.narrow))
            })
        }

        fn pins(
            problem: &problem::MipProblem,
            records: &[indicator::Indicator],
            costs: &[(column::Id, i64)],
            ranking: partition::Ranking,
        ) -> Vec<slack::Pin> {
            let mut pins = vec![slack::Pin::Loose; problem.columns().len()];
            let mut pin = |column: column::Id| {
                if let Some(entry) = pins.get_mut(column.slot()) {
                    *entry = slack::Pin::Pinned;
                }
            };
            costs.iter().for_each(|(column, _)| pin(*column));
            if ranking == partition::Ranking::Ranked {
                problem
                    .tie()
                    .entries()
                    .iter()
                    .for_each(|entry| pin(entry.column()));
            }
            for record in records {
                pin(record.literal());
                pin(record.forced());
            }

            pins
        }
    }

    pub(crate) struct Amounts;

    impl Amounts {
        pub(crate) fn outranked(amounts: &[(i128, i128)], best: &[i128]) -> bool {
            for ((lo, hi), held) in amounts.iter().zip(best) {
                if hi < held {
                    return true;
                }
                if !(lo == hi && hi == held) {
                    return false;
                }
            }

            true
        }

        pub(crate) fn of(
            block: &partition::Block,
            ranking: partition::Ranking,
            activities: &activity::Activities<'_>,
        ) -> Vec<(i128, i128)> {
            if ranking == partition::Ranking::Unranked {
                return Vec::new();
            }

            block
                .ties
                .iter()
                .map(|entries| {
                    entries
                        .iter()
                        .fold((0_i128, 0_i128), |(least, most), (column, scale)| {
                            let (lo, hi) = activities.range(*column).unwrap_or((0, 0));
                            let (one, two) = (
                                i128::from(*scale).saturating_mul(lo),
                                i128::from(*scale).saturating_mul(hi),
                            );
                            (
                                least.saturating_add(one.min(two)),
                                most.saturating_add(one.max(two)),
                            )
                        })
                })
                .collect()
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum Goal {
        Linear(Vec<(column::Id, i64)>),
        Bottleneck {
            column: column::Id,
            rows: Vec<(row::Id, i64)>,
            floor: i128,
        },
    }

    impl Goal {
        pub(crate) fn lower(
            &self,
            problem: &problem::MipProblem,
            bound: &bound::Bound<'_>,
            rows: &[row::Id],
            activities: &activity::Activities<'_>,
            steps: &mut bound::Steps<'_>,
        ) -> bound::Reading {
            match self {
                Goal::Linear(costs) => bound.linear(costs, rows, activities, steps),
                Goal::Bottleneck {
                    column,
                    rows: held,
                    floor,
                } => {
                    let mut read: u64 = 0;
                    let mut most = *floor;
                    for (row, e) in held {
                        let Some(listed) = problem.rows().get(*row) else {
                            continue;
                        };
                        let terms = u64::try_from(listed.terms().len()).unwrap_or(0);
                        read = read.saturating_add(terms);
                        let (low, high) = bound.sides(*row);
                        let rest = listed
                            .terms()
                            .iter()
                            .filter(|(other, _)| other != column)
                            .try_fold((0_i128, 0_i128), |(least, top), (other, a)| {
                                let (lower, upper) = activities.range(*other)?;
                                let (one, two) = (
                                    i128::from(*a).checked_mul(lower)?,
                                    i128::from(*a).checked_mul(upper)?,
                                );
                                Some((
                                    least.checked_add(one.min(two))?,
                                    top.checked_add(one.max(two))?,
                                ))
                            });
                        let asked = match (*e, rest, low, high) {
                            (1, Some((_, top)), Some(low), None) => low.checked_sub(top),
                            (-1, Some((least, _)), None, Some(high)) => least.checked_sub(high),
                            _ => None,
                        };
                        if let Some(asked) = asked {
                            most = most.max(asked);
                        }
                        if !steps.step(terms) {
                            break;
                        }
                    }

                    bound::Reading {
                        lower: Some(most),
                        met: enumeration::Met::Unmet,
                        hint: None,
                        fill: None,
                        read,
                    }
                }
            }
        }
    }
}
pub(crate) mod partition {
    //! Partition a level's rows in force into independent column blocks and order their branching columns, because blocks sharing no row in force can be solved independently.

    use std::sync::Arc;

    use milp_core::control::{job, tally};
    use milp_core::lp::structure::{slack, union};
    use milp_core::model::{column, indicator, problem, row};

    use crate::member::blocks::{bound, enumeration, frame};

    pub(crate) struct Own<A> {
        pub(crate) mip: Arc<problem::MipProblem>,
        pub(crate) acceptor: A,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Coupling {
        Split,
        Coupled,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Ranking {
        Ranked,
        Unranked,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Shaping {
        Read,
        Additive,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum Shape {
        Additive,
        Bottleneck {
            column: column::Id,
            weight: i64,
            rows: Vec<(row::Id, i64)>,
        },
    }

    impl Shape {
        pub(crate) fn of(
            problem: &problem::MipProblem,
            costs: &[(column::Id, i64)],
            sides: &[(Option<i128>, Option<i128>)],
            slack: &slack::Slack,
            boxes: &[(i128, i128)],
        ) -> Shape {
            let [(column, weight)] = costs else {
                return Shape::Additive;
            };
            let integer = problem
                .columns()
                .get(*column)
                .is_some_and(|listed| listed.integrality() == column::Integrality::Integer);
            let open = boxes
                .get(column.slot())
                .is_some_and(|(lower, upper)| lower < upper);
            if *weight <= 0 || !integer || !open {
                return Shape::Additive;
            }
            let mut rows = Vec::new();
            for (id, listed) in problem.rows().iter() {
                if slack.force(id) != slack::Force::InForce {
                    continue;
                }
                let Some((_, e)) = listed.terms().iter().find(|(other, _)| other == column) else {
                    continue;
                };
                let fits = matches!(
                    (*e, sides.get(id.slot()).copied()),
                    (1, Some((Some(_), None))) | (-1, Some((None, Some(_))))
                );
                if !fits {
                    return Shape::Additive;
                }
                rows.push((id, *e));
            }

            Shape::Bottleneck {
                column: *column,
                weight: *weight,
                rows,
            }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Block {
        pub(crate) columns: Vec<column::Id>,
        pub(crate) rows: Vec<row::Id>,
        pub(crate) entries: u64,
        pub(crate) ties: Vec<Vec<(column::Id, i64)>>,
        pub(crate) integrality: column::Integrality,
        pub(crate) narrow: bool,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct BoxRange {
        pub(crate) lower: i128,
        pub(crate) upper: i128,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct CostTerm {
        pub(crate) column: column::Id,
        pub(crate) cost: i64,
    }

    pub(crate) struct ProblemView<'a> {
        pub(crate) problem: &'a problem::MipProblem,
        pub(crate) records: &'a [indicator::Indicator],
        pub(crate) slack: &'a slack::Slack,
        pub(crate) boxes: &'a [BoxRange],
        pub(crate) held: &'a [row::Id],
        pub(crate) costs: &'a [CostTerm],
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct PartitionOptions<'a> {
        pub(crate) shape: &'a Shape,
        pub(crate) ranking: Ranking,
        pub(crate) widest: u64,
    }

    pub(crate) struct PartitionInput<'a> {
        pub(crate) view: ProblemView<'a>,
        pub(crate) options: PartitionOptions<'a>,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Partition {
        pub(crate) blocks: Vec<Block>,
        pub(crate) held: Vec<row::Id>,
        pub(crate) homes: Vec<Option<usize>>,
        pub(crate) read: u64,
    }

    impl Partition {
        pub(crate) fn new(
            input: PartitionInput<'_>,
            pace: &mut job::Pace,
        ) -> Result<Partition, u64> {
            let view = input.view;
            let options = input.options;
            let problem = view.problem;
            let width = problem.columns().len();
            let mut left: Vec<column::Id> = view
                .slack
                .releases()
                .iter()
                .filter_map(|release| match release {
                    slack::Release::Row { column, .. } => Some(*column),
                    slack::Release::Bound { .. } => None,
                })
                .collect();
            left.sort_unstable();
            let threshold = match options.shape {
                Shape::Bottleneck { column, .. } => Some(*column),
                Shape::Additive => None,
            };
            let play: Vec<bool> = problem
                .columns()
                .iter()
                .map(|(id, _)| {
                    view.boxes
                        .get(id.slot())
                        .is_some_and(|range| range.lower < range.upper)
                        && left.binary_search(&id).is_err()
                        && Some(id) != threshold
                })
                .collect();
            let in_play = |column: &column::Id| play.get(column.slot()).copied().unwrap_or(false);
            let mut union = union::Union::new(width);
            let mut read: u64 = 0;
            let mut read_by = vec![false; width];
            let mark = |column: column::Id, read_by: &mut Vec<bool>| {
                if let Some(entry) = read_by.get_mut(column.slot()) {
                    *entry = true;
                }
            };
            let coordinates = Partition::coordinates(problem, options.ranking);
            for (id, listed) in problem.rows().iter() {
                if view.slack.force(id) != slack::Force::InForce {
                    continue;
                }
                let terms = u64::try_from(listed.terms().len()).unwrap_or(0);
                read = read.saturating_add(terms);
                if pace.step(tally::Tally::propagation(terms), terms) != job::Verdict::Go {
                    return Err(read);
                }
                let mut playing = listed
                    .terms()
                    .iter()
                    .map(|(column, _)| *column)
                    .filter(in_play);
                let Some(first) = playing.next() else {
                    continue;
                };
                mark(first, &mut read_by);
                for column in playing {
                    mark(column, &mut read_by);
                    if !view.held.contains(&id) {
                        union.join(first.slot(), column.slot());
                    }
                }
            }
            for entries in &coordinates {
                let mut playing = entries.iter().map(|(column, _)| *column).filter(in_play);
                if let Some(first) = playing.next() {
                    mark(first, &mut read_by);
                    for column in playing {
                        mark(column, &mut read_by);
                        union.join(first.slot(), column.slot());
                    }
                }
            }
            for record in view.records {
                let (literal, forced) = (record.literal(), record.forced());
                for column in [literal, forced]
                    .into_iter()
                    .filter(|column| in_play(column))
                {
                    mark(column, &mut read_by);
                }
                if in_play(&literal) && in_play(&forced) {
                    union.join(literal.slot(), forced.slot());
                }
            }
            for term in view.costs.iter().filter(|term| in_play(&term.column)) {
                mark(term.column, &mut read_by);
            }
            let mut members: Vec<(usize, column::Id)> = problem
                .columns()
                .iter()
                .filter(|(id, _)| read_by.get(id.slot()).copied().unwrap_or(false))
                .map(|(id, _)| (union.root(id.slot()), id))
                .collect();
            members.sort_unstable();
            let mut classes: Vec<Vec<column::Id>> = Vec::new();
            let mut homes: Vec<Option<usize>> = vec![None; width];
            let mut last = None;
            for (root, column) in members {
                if last != Some(root) {
                    classes.push(Vec::new());
                    last = Some(root);
                }
                let at = classes.len().saturating_sub(1);
                if let Some(class) = classes.last_mut() {
                    class.push(column);
                }
                if let Some(entry) = homes.get_mut(column.slot()) {
                    *entry = Some(at);
                }
            }
            let home = |column: &column::Id| homes.get(column.slot()).copied().flatten();
            let mut rows: Vec<Vec<row::Id>> = vec![Vec::new(); classes.len()];
            let mut entries: Vec<u64> = vec![0; classes.len()];
            let mut across = Vec::new();
            for (id, listed) in problem.rows().iter() {
                if view.slack.force(id) != slack::Force::InForce {
                    continue;
                }
                let mut places: Vec<usize> =
                    listed.terms().iter().filter_map(|(c, _)| home(c)).collect();
                places.sort_unstable();
                places.dedup();
                match places.as_slice() {
                    [] => {}
                    [only] => {
                        if let Some(list) = rows.get_mut(*only) {
                            list.push(id);
                        }
                        if let Some(count) = entries.get_mut(*only) {
                            *count = count
                                .saturating_add(u64::try_from(listed.terms().len()).unwrap_or(0));
                        }
                    }
                    _ => across.push(id),
                }
            }
            let mut ties: Vec<Vec<Vec<(column::Id, i64)>>> = vec![Vec::new(); classes.len()];
            for entries in &coordinates {
                let playing: Vec<(column::Id, i64)> = entries
                    .iter()
                    .copied()
                    .filter(|(column, _)| in_play(column))
                    .collect();
                if let Some(list) = playing
                    .first()
                    .and_then(|(column, _)| home(column))
                    .and_then(|at| ties.get_mut(at))
                {
                    list.push(playing);
                }
            }
            let held: Vec<row::Id> = view
                .held
                .iter()
                .copied()
                .filter(|row| across.contains(row))
                .collect();
            let blocks = classes
                .into_iter()
                .zip(rows)
                .zip(ties)
                .zip(entries)
                .map(|(((columns, rows), ties), entries)| {
                    let integrality = match columns.iter().all(|column| {
                        problem.columns().get(*column).is_some_and(|listed| {
                            listed.integrality() == column::Integrality::Integer
                        })
                    }) {
                        true => column::Integrality::Integer,
                        false => column::Integrality::Continuous,
                    };
                    let narrow = integrality == column::Integrality::Integer
                        && (u64::try_from(columns.len()).unwrap_or(u64::MAX) <= options.widest
                            || rows.len() <= 1);

                    Block {
                        columns,
                        rows,
                        entries,
                        ties,
                        integrality,
                        narrow,
                    }
                })
                .collect();

            Ok(Partition {
                blocks,
                held,
                homes,
                read,
            })
        }

        fn coordinates(
            problem: &problem::MipProblem,
            ranking: Ranking,
        ) -> Vec<Vec<(column::Id, i64)>> {
            if ranking == Ranking::Unranked {
                return Vec::new();
            }
            let mut entries: Vec<(u32, column::Id, i64)> = problem
                .tie()
                .entries()
                .iter()
                .map(|entry| (entry.coordinate().get(), entry.column(), entry.scale()))
                .collect();
            entries.sort_unstable();
            let mut coordinates: Vec<Vec<(column::Id, i64)>> = Vec::new();
            let mut last = None;
            for (coordinate, column, scale) in entries {
                if last != Some(coordinate) {
                    coordinates.push(Vec::new());
                    last = Some(coordinate);
                }
                if let Some(list) = coordinates.last_mut() {
                    list.push((column, scale));
                }
            }

            coordinates
        }
    }

    pub(crate) struct Order;

    impl Order {
        pub(crate) fn of(
            block: &Block,
            goal: &frame::Goal,
            ranking: Ranking,
        ) -> Vec<bound::BranchHint> {
            let mut order: Vec<bound::BranchHint> = Vec::new();
            if ranking == Ranking::Ranked {
                for entries in &block.ties {
                    for (column, scale) in entries {
                        let lean = match *scale > 0 {
                            true => enumeration::Lean::Up,
                            false => enumeration::Lean::Down,
                        };
                        order.push(bound::BranchHint {
                            column: *column,
                            lean,
                        });
                    }
                }
            }
            if let frame::Goal::Linear(costs) = goal {
                let mut costed: Vec<(column::Id, i64)> =
                    costs.iter().copied().filter(|(_, c)| *c != 0).collect();
                costed.sort_by_key(|(column, c)| {
                    (*c < 0, std::cmp::Reverse(c.unsigned_abs()), *column)
                });
                for (column, c) in costed {
                    let lean = match c > 0 {
                        true => enumeration::Lean::Down,
                        false => enumeration::Lean::Up,
                    };
                    order.push(bound::BranchHint { column, lean });
                }
            }
            order.extend(block.columns.iter().map(|column| bound::BranchHint {
                column: *column,
                lean: enumeration::Lean::Down,
            }));
            let mut places: Vec<(column::Id, usize)> = order
                .iter()
                .enumerate()
                .map(|(at, hint)| (hint.column, at))
                .collect();
            places.sort_unstable();
            places.dedup_by_key(|(column, _)| *column);
            let mut kept: Vec<usize> = places.into_iter().map(|(_, at)| at).collect();
            kept.sort_unstable();

            kept.into_iter()
                .filter_map(|at| order.get(at).copied())
                .collect()
        }
    }
}
pub(crate) mod pass {
    //! Solve a level's blocks one by one and combine them, because blocks that share no row in force take their best values apart.

    use milp_core::certificate::proof;
    use milp_core::control::{job, stop};
    use milp_core::lp::propagation::activity;
    use milp_core::model::{column, problem, value};
    use milp_core::space::method;

    use crate::member::blocks::{self, bound, enumeration, frame, partition, threshold};

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Answer {
        pub(crate) bound: Option<proof::Proven>,
        pub(crate) point: Option<Vec<i128>>,
        pub(crate) applicability: method::Applicability,
        pub(crate) settled: enumeration::Settled,
        pub(crate) nodes: u64,
        pub(crate) read: u64,
        pub(crate) searched: u64,
    }

    impl Answer {
        pub(crate) fn unsolved() -> Answer {
            Answer {
                bound: None,
                point: None,
                applicability: method::Applicability::BoundOnly,
                settled: enumeration::Settled::Open,
                nodes: 0,
                read: 0,
                searched: 0,
            }
        }

        pub(crate) fn infeasible(nodes: u64, read: u64) -> Answer {
            Answer {
                bound: Some(proof::Proven::Infeasible),
                point: None,
                applicability: method::Applicability::Exact,
                settled: enumeration::Settled::Open,
                nodes,
                read,
                searched: 0,
            }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Cap {
        pub(crate) terms: Vec<(column::Id, i64)>,
        pub(crate) most: i128,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Combined {
        pub(crate) total: Option<i128>,
        pub(crate) solved: enumeration::Solved,
        pub(crate) settled: enumeration::Settled,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Limit {
        Scaled,
        Whole,
    }

    pub(crate) struct PassContext<'a> {
        pub(crate) problem: &'a problem::MipProblem,
        pub(crate) bound: bound::Bound<'a>,
        pub(crate) partition: &'a partition::Partition,
        pub(crate) settings: &'a blocks::Settings,
        pub(crate) limit: Limit,
    }

    #[derive(Clone, Copy, Debug, Default)]
    pub(crate) struct PassCounts {
        pub(crate) nodes: u64,
        pub(crate) read: u64,
        pub(crate) searched: u64,
    }

    pub(crate) struct Pass<'a> {
        pub(crate) context: PassContext<'a>,
        pub(crate) counts: PassCounts,
        pub(crate) steps: bound::Steps<'a>,
    }

    impl<'a> Pass<'a> {
        const READINGS: u64 = 16;
        const FLOOR: u64 = 4_096;

        pub(crate) fn new(context: PassContext<'a>, pace: &'a mut job::Pace) -> Pass<'a> {
            Pass {
                context,
                counts: PassCounts::default(),
                steps: bound::Steps::new(pace),
            }
        }

        pub(crate) fn run(
            frame: &frame::Frame<'_>,
            activities: &mut activity::Activities<'_>,
            settings: &blocks::Settings,
            pace: &mut job::Pace,
        ) -> (Answer, Option<stop::Cause>) {
            let problem = frame.problem;
            let sides = &frame.rows.sides;
            let slack = &frame.rows.slack;
            let objective = &frame.objective;
            let partition = &frame.partition;
            let mut pass = Pass::new(
                PassContext {
                    problem,
                    bound: bound::Bound::new(problem, sides),
                    partition,
                    settings,
                    limit: Limit::Scaled,
                },
                pace,
            );
            let Some((caps, coupling, short)) =
                threshold::Held::split(&mut pass, sides, activities)
            else {
                return (pass.infeasible(), pass.steps.stop());
            };
            let limits: Vec<threshold::Limited> = short
                .iter()
                .filter_map(|row| threshold::Limited::of(&pass, sides, *row, activities))
                .collect();
            let mut values: Vec<i128> = problem
                .columns()
                .iter()
                .map(|(id, listed)| {
                    activities
                        .range(id)
                        .map_or(i128::from(listed.bounds().lower()), |(lo, _)| lo)
                })
                .collect();
            let combined = match &objective.shape {
                partition::Shape::Additive => pass.additive(
                    AdditiveInput {
                        costs: &objective.costs,
                        offset: objective.offset,
                        caps: &caps,
                        limits: &limits,
                        ranking: objective.ranking,
                    },
                    &mut values,
                    activities,
                ),
                partition::Shape::Bottleneck {
                    column,
                    weight,
                    rows,
                } => threshold::Threshold::combine(
                    &mut pass,
                    threshold::BottleneckSpec {
                        column: *column,
                        weight: *weight,
                        rows,
                        offset: objective.offset,
                        ranking: objective.ranking,
                    },
                    &caps,
                    &mut values,
                    activities,
                ),
            };
            let Some(combined) = combined else {
                return (pass.infeasible(), pass.steps.stop());
            };
            if pass.steps.stop().is_some() {
                return (pass.infeasible(), pass.steps.stop());
            }
            let exact = combined.solved == enumeration::Solved::All
                && coupling == partition::Coupling::Split;
            let point = match combined.solved {
                enumeration::Solved::All => slack.fill(problem, &values),
                enumeration::Solved::Partial => None,
            };

            let answer = Answer {
                bound: combined
                    .total
                    .map(|total| proof::Proven::Bound(value::Value::from(total))),
                point,
                applicability: match exact {
                    true => method::Applicability::Exact,
                    false => method::Applicability::BoundOnly,
                },
                settled: match exact {
                    true => combined.settled,
                    false => enumeration::Settled::Open,
                },
                nodes: pass.counts.nodes,
                read: pass.counts.read,
                searched: pass.counts.searched,
            };

            (answer, None)
        }

        pub(crate) fn infeasible(&self) -> Answer {
            let answer = match self.steps.stop() {
                Some(_) => Answer {
                    nodes: self.counts.nodes,
                    read: self.counts.read,
                    ..Answer::unsolved()
                },
                None => Answer::infeasible(self.counts.nodes, self.counts.read),
            };

            Answer {
                searched: self.counts.searched,
                ..answer
            }
        }

        pub(crate) fn solve(
            &mut self,
            at: usize,
            goal: &frame::Goal,
            caps: &[Cap],
            ranking: partition::Ranking,
            activities: &mut activity::Activities<'_>,
        ) -> enumeration::Found {
            if self.steps.stop().is_some() {
                return enumeration::Found::Infeasible;
            }
            let before = self.counts.read.saturating_add(self.counts.searched);
            let stepped = self.steps.stepped();
            let found = self.solved(at, goal, caps, ranking, activities);
            let read = self
                .counts
                .read
                .saturating_add(self.counts.searched)
                .saturating_sub(before)
                .saturating_sub(self.steps.stepped().saturating_sub(stepped));
            if !self.steps.checked(read) {
                return enumeration::Found::Infeasible;
            }

            found
        }

        pub(crate) fn nodes_left(&self) -> u64 {
            match self.context.limit {
                Limit::Scaled => self.context.settings.nodes,
                Limit::Whole => self
                    .context
                    .settings
                    .nodes
                    .saturating_sub(self.counts.nodes),
            }
        }

        pub(crate) fn entries_left(&self) -> u64 {
            self.context
                .settings
                .entries
                .saturating_sub(self.counts.searched)
        }

        fn additive(
            &mut self,
            input: AdditiveInput<'_>,
            values: &mut [i128],
            activities: &mut activity::Activities<'_>,
        ) -> Option<Combined> {
            let partition = self.context.partition;
            let home = |column: &column::Id| partition.homes.get(column.slot()).copied().flatten();
            let mut sum = input
                .costs
                .iter()
                .try_fold(input.offset, |sum, (column, c)| match home(column) {
                    Some(_) => Some(sum),
                    None => {
                        let (lo, hi) = activities.range(*column)?;
                        (lo == hi).then_some(())?;
                        sum.checked_add(i128::from(*c).checked_mul(lo)?)
                    }
                });
            let mut solved = enumeration::Solved::All;
            let mut goals = Vec::new();
            for at in 0..partition.blocks.len() {
                let own: Vec<(column::Id, i64)> = input
                    .costs
                    .iter()
                    .copied()
                    .filter(|(column, _)| home(column) == Some(at))
                    .collect();
                let held = input.caps.get(at).cloned().unwrap_or_default();
                let goal = frame::Goal::Linear(own);
                let found = self.solve(at, &goal, &held, input.ranking, activities);
                let part = match &found {
                    enumeration::Found::Best { value, .. } => *value,
                    enumeration::Found::Over { lower } => {
                        solved = enumeration::Solved::Partial;
                        *lower
                    }
                    enumeration::Found::Infeasible => return None,
                };
                found.place(values);
                sum = sum.and_then(|sum| sum.checked_add(part));
                if !input.limits.is_empty() {
                    goals.push((at, goal, part));
                }
            }
            let mut gain = 0_i128;
            for limit in input.limits {
                if let Some(more) = limit.gain(self, &goals, input.caps, activities) {
                    gain = gain.max(more);
                }
            }
            let sum = sum.and_then(|sum| sum.checked_add(gain));

            Some(Combined {
                total: sum,
                solved,
                settled: match input.ranking {
                    partition::Ranking::Ranked => enumeration::Settled::Settled,
                    partition::Ranking::Unranked => enumeration::Settled::Open,
                },
            })
        }

        fn solved(
            &mut self,
            at: usize,
            goal: &frame::Goal,
            caps: &[Cap],
            ranking: partition::Ranking,
            activities: &mut activity::Activities<'_>,
        ) -> enumeration::Found {
            let Some(block) = self.context.partition.blocks.get(at) else {
                return enumeration::Found::Infeasible;
            };
            if block.integrality != column::Integrality::Integer {
                return threshold::Rooted::root(self, block, goal, caps, activities);
            }
            if !block.narrow {
                return match self.enumerate(
                    EnumerateInput {
                        block,
                        goal,
                        caps,
                        ranking,
                        ceiling: None,
                        nodes: 1,
                    },
                    activities,
                ) {
                    enumeration::Found::Over { lower } => {
                        threshold::Rooted::raised(self, block, goal, caps, lower, activities)
                    }
                    found => found,
                };
            }
            let ceiling = match (ranking, block.ties.is_empty()) {
                (partition::Ranking::Ranked, false) => {
                    match self.enumerate(
                        EnumerateInput {
                            block,
                            goal,
                            caps,
                            ranking: partition::Ranking::Unranked,
                            ceiling: None,
                            nodes: self.nodes_left(),
                        },
                        activities,
                    ) {
                        enumeration::Found::Best { value, .. } => Some(value),
                        enumeration::Found::Over { lower } => {
                            return threshold::Rooted::raised(
                                self, block, goal, caps, lower, activities,
                            );
                        }
                        enumeration::Found::Infeasible => return enumeration::Found::Infeasible,
                    }
                }
                _ => None,
            };

            match self.enumerate(
                EnumerateInput {
                    block,
                    goal,
                    caps,
                    ranking,
                    ceiling,
                    nodes: self.nodes_left(),
                },
                activities,
            ) {
                enumeration::Found::Over { lower } => {
                    threshold::Rooted::raised(self, block, goal, caps, lower, activities)
                }
                enumeration::Found::Infeasible if let Some(lower) = ceiling => {
                    threshold::Rooted::raised(self, block, goal, caps, lower, activities)
                }
                found => found,
            }
        }

        fn enumerate(
            &mut self,
            input: EnumerateInput<'_>,
            activities: &mut activity::Activities<'_>,
        ) -> enumeration::Found {
            let (found, visited, entries) = enumeration::Enumeration {
                problem: self.context.problem,
                bound: self.context.bound,
                target: enumeration::Target {
                    block: input.block,
                    goal: input.goal,
                    caps: input.caps,
                    ranking: input.ranking,
                    ceiling: input.ceiling,
                },
                limits: enumeration::Limits {
                    nodes: input.nodes,
                    entries: match self.context.limit {
                        Limit::Scaled => self.context.settings.entries.min(
                            input
                                .block
                                .entries
                                .saturating_mul(Pass::READINGS)
                                .max(Pass::FLOOR),
                        ),
                        Limit::Whole => self.entries_left(),
                    },
                },
            }
            .run(activities, &mut self.steps);
            self.counts.nodes = self.counts.nodes.saturating_add(visited);
            match input.nodes {
                1 => self.counts.read = self.counts.read.saturating_add(entries),
                _ => self.counts.searched = self.counts.searched.saturating_add(entries),
            }

            found
        }
    }

    struct AdditiveInput<'a> {
        costs: &'a [(column::Id, i64)],
        offset: i128,
        caps: &'a [Vec<Cap>],
        limits: &'a [threshold::Limited],
        ranking: partition::Ranking,
    }

    struct EnumerateInput<'a> {
        block: &'a partition::Block,
        goal: &'a frame::Goal,
        caps: &'a [Cap],
        ranking: partition::Ranking,
        ceiling: Option<i128>,
        nodes: u64,
    }
}
pub(crate) mod threshold {
    //! The threshold combination of a bottleneck objective.
    //!
    //! # References
    //!
    //! - Jack Edmonds, D. R. Fulkerson (1970). Bottleneck extrema. Journal of Combinatorial Theory 8(3):299-306.

    use std::collections::BTreeMap;

    use milp_core::lp::propagation::activity;
    use milp_core::model::{column, row};

    use crate::member::blocks::bound::share;
    use crate::member::blocks::{enumeration, frame, partition, pass};

    pub(crate) struct BottleneckSpec<'a> {
        pub(crate) column: column::Id,
        pub(crate) weight: i64,
        pub(crate) rows: &'a [(row::Id, i64)],
        pub(crate) offset: i128,
        pub(crate) ranking: partition::Ranking,
    }

    pub(crate) struct Threshold;

    impl Threshold {
        pub(crate) fn combine(
            pass: &mut pass::Pass<'_>,
            spec: BottleneckSpec<'_>,
            caps: &[Vec<pass::Cap>],
            values: &mut [i128],
            activities: &mut activity::Activities<'_>,
        ) -> Option<pass::Combined> {
            let partition = pass.context.partition;
            let (z_lo, z_hi) = activities.range(spec.column).unwrap_or((0, 0));
            let inside = |at: usize, row: &row::Id| {
                partition
                    .blocks
                    .get(at)
                    .is_some_and(|block| block.rows.contains(row))
            };
            let loose: Vec<_> = spec
                .rows
                .iter()
                .copied()
                .filter(|(row, _)| (0..partition.blocks.len()).all(|at| !inside(at, row)))
                .collect();
            let asked = frame::Goal::Bottleneck {
                column: spec.column,
                rows: loose,
                floor: z_lo,
            }
            .lower(
                pass.context.problem,
                &pass.context.bound,
                &[],
                activities,
                &mut pass.steps,
            );
            pass.counts.read = pass.counts.read.saturating_add(asked.read);
            let mut height = asked.lower.unwrap_or(z_lo);
            let mut solved = enumeration::Solved::All;
            for at in 0..partition.blocks.len() {
                let own: Vec<_> = spec
                    .rows
                    .iter()
                    .copied()
                    .filter(|(row, _)| inside(at, row))
                    .collect();
                let held = caps.get(at).cloned().unwrap_or_default();
                let goal = frame::Goal::Bottleneck {
                    column: spec.column,
                    rows: own,
                    floor: z_lo,
                };
                let found = pass.solve(at, &goal, &held, partition::Ranking::Unranked, activities);
                let part = match &found {
                    enumeration::Found::Best { value, .. } => *value,
                    enumeration::Found::Over { lower } => {
                        solved = enumeration::Solved::Partial;
                        *lower
                    }
                    enumeration::Found::Infeasible => return None,
                };
                found.place(values);
                height = height.max(part);
            }
            if height > z_hi {
                return None;
            }
            if let Some(entry) = values.get_mut(spec.column.slot()) {
                *entry = height;
            }
            let settled = match (solved, spec.ranking) {
                (enumeration::Solved::All, partition::Ranking::Ranked) => {
                    Threshold::ranked(pass, spec.column, height, caps, values, activities)
                }
                _ => enumeration::Settled::Open,
            };

            Some(pass::Combined {
                total: i128::from(spec.weight)
                    .checked_mul(height)
                    .and_then(|value| value.checked_add(spec.offset)),
                solved,
                settled,
            })
        }

        fn ranked(
            pass: &mut pass::Pass<'_>,
            column: column::Id,
            height: i128,
            caps: &[Vec<pass::Cap>],
            values: &mut [i128],
            activities: &mut activity::Activities<'_>,
        ) -> enumeration::Settled {
            let mark = activities.mark();
            let limit = activities
                .touched()
                .saturating_add(pass.context.settings.entries);
            let mut settled = enumeration::Settled::Settled;
            match activities.fix(column, height, limit) {
                activity::Verdict::Holds => {
                    for at in 0..pass.context.partition.blocks.len() {
                        let held = caps.get(at).cloned().unwrap_or_default();
                        let goal = frame::Goal::Linear(Vec::new());
                        let found =
                            pass.solve(at, &goal, &held, partition::Ranking::Ranked, activities);
                        match &found {
                            enumeration::Found::Best { .. } => found.place(values),
                            enumeration::Found::Over { .. } | enumeration::Found::Infeasible => {
                                settled = enumeration::Settled::Open;
                            }
                        }
                    }
                }
                activity::Verdict::Empty | activity::Verdict::Spent => {
                    settled = enumeration::Settled::Open;
                }
            }
            activities.undo(mark);

            settled
        }
    }

    pub(crate) struct Held;

    impl Held {
        pub(crate) fn split(
            pass: &mut pass::Pass<'_>,
            sides: &[(Option<i128>, Option<i128>)],
            activities: &mut activity::Activities<'_>,
        ) -> Option<(Vec<Vec<pass::Cap>>, partition::Coupling, Vec<row::Id>)> {
            let partition = pass.context.partition;
            let problem = pass.context.problem;
            let mut caps: Vec<Vec<pass::Cap>> = vec![Vec::new(); partition.blocks.len()];
            let mut coupling = partition::Coupling::Split;
            let mut short = Vec::new();
            for row in &partition.held {
                let Some(listed) = problem.rows().get(*row) else {
                    continue;
                };
                let Some((None, Some(high))) = sides.get(row.slot()).copied() else {
                    coupling = partition::Coupling::Coupled;
                    continue;
                };
                let mut shares: BTreeMap<usize, Vec<(column::Id, i64)>> = BTreeMap::new();
                let mut total = Some(0_i128);
                for (column, a) in listed.terms() {
                    let home = partition.homes.get(column.slot()).copied().flatten();
                    let fixed = activities
                        .range(*column)
                        .and_then(|(lo, hi)| (lo == hi).then_some(lo));
                    match (home, fixed) {
                        (Some(at), _) => shares.entry(at).or_default().push((*column, *a)),
                        (None, Some(value)) => {
                            total = total.and_then(|sum| {
                                sum.checked_add(i128::from(*a).checked_mul(value)?)
                            });
                        }
                        (None, None) => total = None,
                    }
                }
                let mut least = Vec::new();
                for (at, terms) in shares {
                    let held = caps.get(at).cloned().unwrap_or_default();
                    let goal = frame::Goal::Linear(terms.clone());
                    match pass.solve(at, &goal, &held, partition::Ranking::Unranked, activities) {
                        enumeration::Found::Best { value, .. } => {
                            total = total.and_then(|sum| sum.checked_add(value));
                            least.push((at, terms, value));
                        }
                        enumeration::Found::Infeasible => return None,
                        enumeration::Found::Over { .. } => total = None,
                    }
                }
                match total {
                    Some(total) if total > high => return None,
                    Some(total) if total == high => {
                        for (at, terms, most) in least {
                            if let Some(list) = caps.get_mut(at) {
                                list.push(pass::Cap { terms, most });
                            }
                        }
                    }
                    Some(_) => {
                        coupling = partition::Coupling::Coupled;
                        short.push(*row);
                    }
                    None => coupling = partition::Coupling::Coupled,
                }
            }

            Some((caps, coupling, short))
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Limited {
        open: Vec<(usize, column::Id)>,
        room: i128,
    }

    impl Limited {
        pub(crate) fn of(
            pass: &pass::Pass<'_>,
            sides: &[(Option<i128>, Option<i128>)],
            row: row::Id,
            activities: &activity::Activities<'_>,
        ) -> Option<Limited> {
            let (_, Some(high)) = sides.get(row.slot()).copied()? else {
                return None;
            };
            let mut ones = 0_i128;
            let mut open: Vec<(usize, column::Id)> = Vec::new();
            for (column, a) in pass.context.problem.rows().get(row)?.terms() {
                let whole = pass
                    .context
                    .problem
                    .columns()
                    .get(*column)
                    .is_some_and(|listed| listed.integrality() == column::Integrality::Integer);
                if *a != 1 || !whole {
                    return None;
                }
                let home = pass
                    .context
                    .partition
                    .homes
                    .get(column.slot())
                    .copied()
                    .flatten();
                match (activities.range(*column)?, home) {
                    ((0, 0), _) => {}
                    ((1, 1), _) => ones = ones.checked_add(1)?,
                    ((0, 1), Some(at)) => open.push((at, *column)),
                    _ => return None,
                }
            }
            open.sort_unstable();
            if open.windows(2).any(|pair| match pair {
                [(one, _), (other, _)] => one == other,
                _ => false,
            }) {
                return None;
            }
            let room = high.checked_sub(ones)?;
            let count = i128::try_from(open.len()).ok()?;

            (room >= 0 && count > room).then_some(Limited { open, room })
        }

        pub(crate) fn gain(
            &self,
            pass: &mut pass::Pass<'_>,
            goals: &[(usize, frame::Goal, i128)],
            caps: &[Vec<pass::Cap>],
            activities: &mut activity::Activities<'_>,
        ) -> Option<i128> {
            let mut room = self.room;
            let mut increments: Vec<i128> = Vec::new();
            for (at, column) in &self.open {
                let (goal, part) = goals
                    .iter()
                    .find(|(block, _, _)| block == at)
                    .map(|(_, goal, part)| (goal, *part))?;
                let mut held = caps.get(*at).cloned().unwrap_or_default();
                held.push(pass::Cap {
                    terms: vec![(*column, 1)],
                    most: 0,
                });
                match pass.solve(*at, goal, &held, partition::Ranking::Unranked, activities) {
                    enumeration::Found::Best { value, .. }
                    | enumeration::Found::Over { lower: value } => {
                        increments.push(value.saturating_sub(part).max(0));
                    }
                    enumeration::Found::Infeasible => room = room.checked_sub(1)?,
                }
            }
            if room < 0 {
                return None;
            }
            increments.sort_unstable();
            let zeros = i128::try_from(increments.len()).ok()?.saturating_sub(room);
            let taken = usize::try_from(zeros).unwrap_or(0);

            Some(
                increments
                    .into_iter()
                    .take(taken)
                    .fold(0_i128, i128::saturating_add),
            )
        }
    }

    pub(crate) struct Rooted;

    impl Rooted {
        pub(crate) fn root(
            pass: &mut pass::Pass<'_>,
            block: &partition::Block,
            goal: &frame::Goal,
            caps: &[pass::Cap],
            activities: &mut activity::Activities<'_>,
        ) -> enumeration::Found {
            let reading = goal.lower(
                pass.context.problem,
                &pass.context.bound,
                &block.rows,
                activities,
                &mut pass.steps,
            );
            pass.counts.read = pass.counts.read.saturating_add(reading.read);

            match reading.lower {
                Some(lower) => Rooted::raised(pass, block, goal, caps, lower, activities),
                None => enumeration::Found::Infeasible,
            }
        }

        pub(crate) fn raised(
            pass: &mut pass::Pass<'_>,
            block: &partition::Block,
            goal: &frame::Goal,
            caps: &[pass::Cap],
            lower: i128,
            activities: &mut activity::Activities<'_>,
        ) -> enumeration::Found {
            let frame::Goal::Linear(costs) = goal else {
                return enumeration::Found::Over { lower };
            };
            if pass.steps.stop().is_some() {
                return enumeration::Found::Over { lower };
            }
            let mark = activities.mark();
            let start = activities.touched();
            let limit = start.saturating_add(pass.context.settings.entries);
            let pinned: Vec<(column::Id, i128)> =
                caps.iter()
                    .filter_map(|cap| {
                        let ends: Vec<(column::Id, i128)> = cap
                            .terms
                            .iter()
                            .map(|(column, a)| {
                                let (lo, _) = activities.range(*column)?;
                                (*a > 0).then_some((*column, lo))
                            })
                            .collect::<Option<Vec<_>>>()?;
                        let least = cap.terms.iter().zip(&ends).try_fold(
                            0_i128,
                            |sum, ((_, a), (_, lo))| {
                                sum.checked_add(i128::from(*a).checked_mul(*lo)?)
                            },
                        )?;
                        (least == cap.most).then_some(ends)
                    })
                    .flatten()
                    .collect();
            let mut stepped = start;
            let held = pinned.iter().all(|(column, lo)| {
                let fixed = activities.fix(*column, *lo, limit);
                let touched = activities.touched();
                let going = pass.steps.step(touched.saturating_sub(stepped));
                stepped = touched;
                fixed == activity::Verdict::Holds && going
            });
            let (shared, read) = match held {
                true => share::Share::new(pass.context.problem, pass.context.bound).lower(
                    costs,
                    &block.rows,
                    activities,
                    &mut pass.steps,
                ),
                false => (None, 0),
            };
            let touched = activities.touched();
            activities.undo(mark);
            pass.counts.read = pass
                .counts
                .read
                .saturating_add(read)
                .saturating_add(touched.saturating_sub(start));

            enumeration::Found::Over {
                lower: shared.map_or(lower, |shared| lower.max(shared)),
            }
        }
    }
}

use std::time::Instant;

use milp_core::certificate::proof;
use milp_core::control::{self, clock, job, stop, tally, work};
use milp_core::invariant;
use milp_core::model::level;
use milp_core::space::method as core_method;
use milp_core::space::{self, acceptor, hold, lazy, point, record};

use crate::heur::{candidate, evaluator};
use crate::member;
use crate::portfolio::method;
use crate::state;

/// Whether the blocks pre-search exact/bound pass is enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Switch {
    /// Blocks pre-search pass runs before portfolio members open.
    On,
    /// Blocks pre-search pass is disabled.
    Off,
}

/// Configuration for the [`Blocks`] exact/bound decomposition pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    /// Whether the blocks pass is enabled.
    pub switch: Switch,
    /// Maximum column width for enumerating a block beyond single-row blocks.
    pub columns: u64,
    /// Maximum branch-and-bound nodes per block enumeration (or whole pass in [`bests::Bests`]).
    pub nodes: u64,
    /// Maximum entries read during enumeration.
    pub entries: u64,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            switch: Switch::Off,
            columns: 256,
            nodes: 4_096,
            entries: 1 << 18,
        }
    }
}

impl Settings {
    /// Returns `true` when the blocks pass is enabled.
    pub fn on(&self) -> bool {
        self.switch == Switch::On
    }
}

/// Exact/bound block-decomposition pass solving independent column blocks without LP solves.
pub struct Blocks<'p, A> {
    build: member::Build<'p, A>,
    settings: Settings,
    weights: work::Weights,
    grain: work::Grain,
    formed: Option<Option<partition::Own<A>>>,
    classified: Option<Classified>,
}

impl<'p, A: acceptor::Acceptor + hold::HoldLowering + space::Space> Blocks<'p, A> {
    /// Creates a blocks pass from its lazy problem builder, settings, pricing weights, and grain.
    pub fn new(
        build: member::Build<'p, A>,
        settings: Settings,
        weights: work::Weights,
        grain: work::Grain,
    ) -> Blocks<'p, A> {
        Blocks {
            build,
            settings,
            weights,
            grain,
            formed: None,
            classified: None,
        }
    }

    pub(crate) fn run_pass<D>(
        &mut self,
        state: &mut state::MipState<D>,
    ) -> Result<core_method::Progress, invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        member::Member::advance(self, state, work::Units::new(0))
    }

    fn form<D>(&mut self, state: &mut state::MipState<D>) -> Result<work::Units, invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        if self.formed.is_some() {
            return Ok(work::Units::new(0));
        }
        let built = (self.build)()?;
        let read = built.as_ref().map_or(0, |(_, _, read)| *read);
        self.formed = Some(built.map(|(mip, acceptor, _)| partition::Own { mip, acceptor }));
        let spent = self.weights.read(read);
        milp_core::space::shared::Shared::count(
            state,
            tally::Tally::read(read).add(tally::Tally::charged(spent)),
        );

        Ok(spent)
    }

    fn solve(
        frame: &frame::Frame<'_>,
        settings: &Settings,
        pace: &mut job::Pace,
    ) -> (pass::Answer, u64, Option<stop::Cause>) {
        let Some(reduced) = frame.reduced() else {
            return (pass::Answer::unsolved(), 0, None);
        };
        let (root, read) = frame::Frame::root(&reduced);
        pace.meter(tally::Tally::propagation(read));
        if let job::Verdict::Stop(cause) = pace.did() {
            return (pass::Answer::unsolved(), read, Some(cause));
        }
        let (answer, ended) = match root {
            Some(mut activities) => pass::Pass::run(frame, &mut activities, settings, pace),
            None => (pass::Answer::infeasible(0, 0), None),
        };

        (answer, read, ended.or_else(|| pace.stopped()))
    }

    fn stopped<D>(
        &self,
        state: &mut state::MipState<D>,
        reading: StoppedReading,
        cause: stop::Cause,
    ) -> core_method::Progress
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let units = self.weights.propagation(reading.entries);
        milp_core::space::shared::Shared::count(
            state,
            tally::Tally::propagation(reading.entries).add(tally::Tally::charged(units)),
        );
        let spent = reading.spent.add(units);
        tracing::debug!(
            entries = reading.entries,
            lowered = reading.lowered,
            ?cause,
            "blocks stopped"
        );

        core_method::Progress::Stopped {
            spent,
            apart: spent,
            cause,
        }
    }

    fn checked<D>(state: &state::MipState<D>) -> Option<stop::Cause>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let job = milp_core::space::shared::Shared::job(state)
            .filter(|job| job.measured_done().is_some())?;

        match job.at(control::Point::Setup) {
            job::Verdict::Go => None,
            job::Verdict::Stop(cause) => Some(cause),
        }
    }
}

impl<'p, A, D> member::Member<D> for Blocks<'p, A>
where
    A: acceptor::Acceptor + hold::HoldLowering + space::Space,
    D: state::Domain<Method = method::Kind, Witness = A::Witness>,
{
    fn name(&self) -> method::Kind {
        method::Kind::Blocks
    }

    fn setup(&self) -> member::Setup {
        member::Setup::Charged
    }

    fn applicability(&self, level: level::Id) -> core_method::Applicability {
        if let Some(Some(formed)) = &self.formed
            && !formed.mip.boxed()
        {
            return core_method::Applicability::Unsuited;
        }

        match &self.classified {
            Some(classified) if classified.level == level => classified.applicability,
            _ => core_method::Applicability::Exact,
        }
    }

    fn advance(
        &mut self,
        state: &mut state::MipState<D>,
        _slice: work::Units,
    ) -> Result<core_method::Progress, invariant::Error> {
        let started = Instant::now();
        state.advancing(method::Kind::Blocks);
        let span = tracing::trace_span!("action", work = tracing::field::Empty);
        let _entered = span.enter();
        let mut spent = self.form(state)?;
        if let Some(cause) = Self::checked(state) {
            return Ok(core_method::Progress::Stopped {
                spent,
                apart: spent,
                cause,
            });
        }
        let level = milp_core::space::shared::Shared::level(state);
        let held = state.held().to_vec();
        if self
            .classified
            .as_ref()
            .is_some_and(|c| c.level == level.id() && c.held == held)
        {
            return Ok(core_method::Progress::Finished {
                spent,
                apart: spent,
            });
        }
        let Some(Some(formed)) = self.formed.as_ref() else {
            self.classified = Some(Classified {
                level: level.id(),
                held,
                applicability: core_method::Applicability::BoundOnly,
            });
            return Ok(core_method::Progress::Finished {
                spent,
                apart: work::Units::new(0),
            });
        };
        let (mip, acceptor) = (&formed.mip, &formed.acceptor);
        if !mip.boxed() {
            self.classified = Some(Classified {
                level: level.id(),
                held,
                applicability: core_method::Applicability::Unsuited,
            });
            return Ok(core_method::Progress::Finished {
                spent,
                apart: work::Units::new(0),
            });
        }
        let hold::Lowered {
            caps,
            read: lowered,
        } = hold::Limits::of(mip, acceptor, &held)?;
        if let Some(job) = milp_core::space::shared::Shared::job(state) {
            job.meter(clock::TickClock::units_of_tally(
                clock::Rates::default(),
                &tally::Tally::propagation(lowered),
            ));
        }
        if let Some(cause) = Self::checked(state) {
            return Ok(self.stopped(
                state,
                StoppedReading {
                    spent,
                    entries: lowered,
                    lowered,
                },
                cause,
            ));
        }
        let mut pace = job::Pace::new(
            milp_core::space::shared::Shared::job(state),
            control::Point::Level,
            self.grain,
        );
        let levels = [level];
        let (frame, read) = match frame::Frame::form(
            frame::FormRequest {
                problem: mip,
                records: mip.indicators().records(),
                caps: &caps,
                held: &held,
                levels: &levels,
                shaping: partition::Shaping::Read,
                settings: &self.settings,
            },
            &mut pace,
        )? {
            Ok(formed) => formed,
            Err(read) => {
                let cause = pace.ended().unwrap_or(stop::Cause::Limit);
                let entries = read.saturating_add(lowered);
                return Ok(self.stopped(
                    state,
                    StoppedReading {
                        spent,
                        entries,
                        lowered,
                    },
                    cause,
                ));
            }
        };
        let (answer, root, stopped) = Self::solve(&frame, &self.settings, &mut pace);
        let reading = read.saturating_add(root).saturating_add(answer.read);
        let entries = reading
            .saturating_add(answer.searched)
            .saturating_add(lowered);
        if let Some(cause) = stopped {
            return Ok(self.stopped(
                state,
                StoppedReading {
                    spent,
                    entries,
                    lowered,
                },
                cause,
            ));
        }
        let mut meter = work::Meter::default();
        let mut judged = candidate::Judged::Held;
        let solution = answer.point.as_ref().and_then(|values| {
            let values = values
                .iter()
                .map(|value| i64::try_from(*value).ok())
                .collect::<Option<Vec<i64>>>()?;
            let checked = evaluator::Evaluator.evaluate_checked(
                candidate::Candidate::Complete(point::Point::new(values)),
                lazy::Source::Heuristic,
                mip,
                (&space::Identity, acceptor),
                None,
                (&mut meter, &mut job::Pace::idle()),
            );
            let (result, _, by, families) = checked.into_parts();
            judged = by;
            if !mip.families().is_empty() {
                meter.charge(families.spent(), families.tally());
            }
            result.ok().and_then(|solution| solution.outward(acceptor))
        });
        let units = self.weights.propagation(entries);
        let lowering = self.weights.propagation(lowered).min(units);
        spent = spent.add(units).add(meter.spent());
        milp_core::space::shared::Shared::count(
            state,
            meter
                .tally()
                .add(tally::Tally::propagation(entries))
                .add(tally::Tally::action(units.less(lowering)))
                .add(tally::Tally::charged(lowering)),
        );
        tracing::debug!(
            level = level.id().get(),
            blocks = ?answer.applicability,
            nodes = answer.nodes,
            entries,
            kept = solution.is_some(),
            "blocks"
        );
        let accepted = solution.is_some() && judged == candidate::Judged::Held;
        if let Some(solution) = solution {
            milp_core::space::shared::Shared::offer(state, solution);
        }
        if let Some(bound) = answer.bound {
            state.raise(bound);
        }
        if accepted
            && answer.applicability == core_method::Applicability::Exact
            && answer.settled == enumeration::Settled::Settled
        {
            state.resolve();
        }
        let found = match (answer.applicability, accepted, answer.bound) {
            (core_method::Applicability::Exact, false, Some(proof::Proven::Bound(_))) => {
                core_method::Applicability::BoundOnly
            }
            (found, _, _) => found,
        };
        let searched = self.weights.propagation(answer.searched);
        let apart = match found {
            core_method::Applicability::Exact => work::Units::new(0),
            _ => {
                milp_core::space::shared::Shared::count(
                    state,
                    tally::Tally::charged(units.less(searched).less(lowering)),
                );
                spent.less(searched)
            }
        };
        self.classified = Some(Classified {
            level: level.id(),
            held,
            applicability: found,
        });
        span.record("work", spent.get());
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(started.elapsed()),
        );

        Ok(core_method::Progress::Finished { spent, apart })
    }
}

struct Classified {
    level: level::Id,
    held: Vec<hold::Hold>,
    applicability: core_method::Applicability,
}

struct StoppedReading {
    spent: work::Units,
    entries: u64,
    lowered: u64,
}
