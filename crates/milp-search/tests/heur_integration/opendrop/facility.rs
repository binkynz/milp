use milp_core::model::column as core_column;
use milp_core::model::row as core_row;
use milp_core::model::{builder, level, problem};
use milp_core::space::point;
use milp_core::testing::rng;
use milp_simplex::{column, row};

// A small covering program with opening columns drawn from a seed, of two levels: up to six
// openers, each with a capacity, gating a column per demand row it serves; each demand row (a
// cover row) asks for a few units from the gated columns that serve it; a row of mixed signs
// keeps one gated column within a slack of another; an indicator record, with the row that
// states it, forbids a gated column while some opener, now and then its own, is open. The first level counts the openers open, with now
// and then a cost on a gated column, the second prices the gated columns. A start opens every
// opener and serves each demand from the first openers with room, so it meets the cover rows when
// the capacities allow.
#[derive(Clone, Debug)]
pub struct Facility {
    capacities: Vec<i64>,
    demands: Vec<i64>,
    // Per opener, the demand rows it serves.
    serves: Vec<Vec<usize>>,
    costs: Vec<i64>,
    prices: Vec<i64>,
    // Two gated columns by their order among the gated ones, and the slack the first may exceed
    // the second by.
    mixed: (usize, usize, i64),
    // A column, which names the opener of its slot modulo the openers, and a gated column by its
    // order among the gated ones.
    record: (usize, usize),
}

impl Facility {
    pub fn draw(seed: u64) -> Facility {
        let mut rng = rng::Rng::new(seed, 0xD209);
        let openers = rng.range(2, 6) as usize;
        let demands: Vec<i64> = (0..rng.range(1, 4))
            .map(|_| rng.range(1, 4) as i64)
            .collect();
        let capacities: Vec<i64> = (0..openers).map(|_| rng.range(1, 6) as i64).collect();
        let serves: Vec<Vec<usize>> = (0..openers)
            .map(|_| (0..demands.len()).filter(|_| rng.range(0, 3) > 0).collect())
            .collect();
        let gated = serves.iter().map(Vec::len).sum::<usize>().max(1);
        let width = openers + gated;
        let costs: Vec<i64> = (0..width)
            .map(|slot| match slot < openers {
                true => 1,
                false => i64::from(rng.range(0, 5) == 0),
            })
            .collect();
        let prices: Vec<i64> = (0..width)
            .map(|slot| match slot < openers {
                true => 0,
                false => rng.range(0, 4) as i64,
            })
            .collect();
        let mixed = (
            rng.range(0, gated as u64 - 1) as usize,
            rng.range(0, gated as u64 - 1) as usize,
            rng.range(0, 2) as i64,
        );
        let record = (
            rng.range(0, width as u64 - 1) as usize,
            rng.range(0, gated as u64 - 1) as usize,
        );

        Facility {
            capacities,
            demands,
            serves,
            costs,
            prices,
            mixed,
            record,
        }
    }

    // The gated columns in order, as (opener, demand row), after the openers.
    fn gated(&self) -> Vec<(usize, usize)> {
        self.serves
            .iter()
            .enumerate()
            .flat_map(|(opener, rows)| rows.iter().map(move |row| (opener, *row)))
            .collect()
    }

    fn column(slot: usize) -> core_column::Id {
        core_column::Id::new(slot as u32)
    }

    // None when a demand nothing serves is out of reach, which the builder refuses, or the mixed
    // row would name one column twice or a column there is not.
    pub fn problem(&self) -> Option<problem::MipProblem> {
        let openers = self.capacities.len();
        let gated = self.gated();
        let (first, second, slack) = self.mixed;
        let (literal, forced) = self.record;
        let distinct = first != second && second < gated.len() && forced < gated.len();
        if !distinct {
            return None;
        }
        let mut built = builder::Builder::new();
        for _ in 0..openers {
            built
                .column(
                    column::Bounds::new(0, 1).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap();
        }
        for (opener, _) in &gated {
            built
                .column(
                    column::Bounds::new(0, *self.capacities.get(*opener).unwrap()).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap();
        }
        let mut tags = 0..;
        let mut row = |built: &mut builder::Builder, terms: Vec<(core_column::Id, i64)>, range| {
            built.row(
                terms,
                range,
                core_row::Origin::Model(core_row::Tag::new(tags.next().unwrap())),
            )
        };
        for (opener, capacity) in self.capacities.iter().enumerate() {
            let mut terms: Vec<(core_column::Id, i64)> = (0..gated.len())
                .filter(|slot| gated.get(*slot).is_some_and(|(by, _)| *by == opener))
                .map(|slot| (Facility::column(openers + slot), 1))
                .collect();
            if terms.is_empty() {
                continue;
            }
            terms.push((Facility::column(opener), -capacity));
            row(&mut built, terms, row::Range::AtMost(0)).unwrap();
        }
        for (served, demand) in self.demands.iter().enumerate() {
            let terms: Vec<(core_column::Id, i64)> = (0..gated.len())
                .filter(|slot| gated.get(*slot).is_some_and(|(_, by)| *by == served))
                .map(|slot| (Facility::column(openers + slot), 1))
                .collect();
            row(&mut built, terms, row::Range::AtLeast(*demand)).ok()?;
        }
        row(
            &mut built,
            vec![
                (Facility::column(openers + first), 1),
                (Facility::column(openers + second), -1),
            ],
            row::Range::AtMost(slack),
        )
        .unwrap();
        let capacity = *self.capacities.get(gated.get(forced).unwrap().0).unwrap();
        let (literal, forced) = (
            Facility::column(literal % openers),
            Facility::column(openers + forced),
        );
        let stated = row(
            &mut built,
            vec![(forced, 1), (literal, capacity)],
            row::Range::AtMost(capacity),
        )
        .unwrap();
        built.indicator(literal, forced, stated).unwrap();
        for (costs, position) in [
            (&self.costs, level::Position::Earlier),
            (&self.prices, level::Position::Last),
        ] {
            let objective = built
                .objective(
                    costs
                        .iter()
                        .enumerate()
                        .filter(|(_, cost)| **cost != 0)
                        .map(|(slot, cost)| (Facility::column(slot), *cost))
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
                    position,
                ))
                .unwrap();
        }

        Some(built.build())
    }

    // Every opener open, each demand served from the first openers with room, in the order given
    // by the rotation; none when some demand is left short.
    pub fn start(&self, rotation: usize) -> Option<point::Point> {
        let openers = self.capacities.len();
        let gated = self.gated();
        let mut room = self.capacities.clone();
        let mut values: Vec<i64> = vec![1; openers];
        values.extend(std::iter::repeat_n(0, gated.len()));
        for (row, demand) in self.demands.iter().enumerate() {
            let mut left = *demand;
            for turn in 0..gated.len() {
                let slot = (turn + rotation) % gated.len();
                let (opener, served) = *gated.get(slot).unwrap();
                if served != row || left == 0 {
                    continue;
                }
                let spare = room.get_mut(opener).unwrap();
                let take = left.min(*spare);
                *spare -= take;
                *values.get_mut(openers + slot).unwrap() += take;
                left -= take;
            }
            if left > 0 {
                return None;
            }
        }

        Some(point::Point::new(values))
    }
}
