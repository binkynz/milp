use milp_core::model::column as core_column;
use milp_core::model::row as core_row;
use milp_core::model::{builder, level, problem};
use milp_core::space::point;
use milp_core::testing::rng;
use milp_simplex::{column, row};

// A small covering program with opening columns drawn from a seed: up to six openers, each with a
// capacity, gating a column per demand row it serves; each demand row asks for a few units from
// the gated columns that serve it; the objective counts the openers open, with now and then a
// cost on a gated column too. A start opens every opener and serves each demand from the first
// openers with room, so it meets every row when the capacities allow.
#[derive(Clone, Debug)]
pub struct Facility {
    capacities: Vec<i64>,
    demands: Vec<i64>,
    // Per opener, the demand rows it serves.
    serves: Vec<Vec<usize>>,
    costs: Vec<i64>,
}

impl Facility {
    pub fn draw(seed: u64) -> Facility {
        let mut rng = rng::Rng::new(seed, 0xFAC1);
        let openers = rng.range(2, 6) as usize;
        let demands: Vec<i64> = (0..rng.range(1, 4))
            .map(|_| rng.range(1, 4) as i64)
            .collect();
        let capacities: Vec<i64> = (0..openers).map(|_| rng.range(1, 6) as i64).collect();
        let serves: Vec<Vec<usize>> = (0..openers)
            .map(|_| (0..demands.len()).filter(|_| rng.range(0, 3) > 0).collect())
            .collect();
        let width = openers + serves.iter().map(Vec::len).sum::<usize>();
        let costs: Vec<i64> = (0..width)
            .map(|slot| match slot < openers {
                true => 1,
                false => i64::from(rng.range(0, 5) == 0),
            })
            .collect();

        Facility {
            capacities,
            demands,
            serves,
            costs,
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

    pub fn width(&self) -> usize {
        self.capacities.len() + self.gated().len()
    }

    pub fn problem(&self) -> Option<problem::MipProblem> {
        let openers = self.capacities.len();
        let gated = self.gated();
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
        for (opener, capacity) in self.capacities.iter().enumerate() {
            let mut terms: Vec<(core_column::Id, i64)> = gated
                .iter()
                .enumerate()
                .filter(|(_, (by, _))| *by == opener)
                .map(|(slot, _)| (core_column::Id::new((openers + slot) as u32), 1))
                .collect();
            if terms.is_empty() {
                continue;
            }
            terms.push((core_column::Id::new(opener as u32), -capacity));
            built
                .row(
                    terms,
                    row::Range::AtMost(0),
                    core_row::Origin::Model(core_row::Tag::new(tags.next().unwrap())),
                )
                .unwrap();
        }
        for (row, demand) in self.demands.iter().enumerate() {
            let terms: Vec<(core_column::Id, i64)> = gated
                .iter()
                .enumerate()
                .filter(|(_, (_, served))| *served == row)
                .map(|(slot, _)| (core_column::Id::new((openers + slot) as u32), 1))
                .collect();
            // A demand nothing serves is out of reach, which the builder refuses.
            built
                .row(
                    terms,
                    row::Range::AtLeast(*demand),
                    core_row::Origin::Model(core_row::Tag::new(tags.next().unwrap())),
                )
                .ok()?;
        }
        let objective = built
            .objective(
                self.costs
                    .iter()
                    .enumerate()
                    .filter(|(_, cost)| **cost != 0)
                    .map(|(slot, cost)| (core_column::Id::new(slot as u32), *cost))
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

    // The point meets every box and row.
    pub fn meets(&self, point: &point::Point) -> bool {
        let openers = self.capacities.len();
        let gated = self.gated();
        let values = point.values();
        let value = |slot: usize| *values.get(slot).unwrap();
        let capacity = |opener: usize| *self.capacities.get(opener).unwrap();
        let boxed = values.len() == self.width()
            && (0..openers).all(|opener| (0..=1).contains(&value(opener)))
            && gated.iter().enumerate().all(|(slot, (opener, _))| {
                (0..=capacity(*opener)).contains(&value(openers + slot))
            });
        let gates = (0..openers).all(|opener| {
            let used: i64 = gated
                .iter()
                .enumerate()
                .filter(|(_, (by, _))| *by == opener)
                .map(|(slot, _)| value(openers + slot))
                .sum();
            used <= capacity(opener) * value(opener)
        });
        let served = self.demands.iter().enumerate().all(|(row, demand)| {
            let got: i64 = gated
                .iter()
                .enumerate()
                .filter(|(_, (_, by))| *by == row)
                .map(|(slot, _)| value(openers + slot))
                .sum();
            got >= *demand
        });

        boxed && gates && served
    }

    pub fn value(&self, point: &point::Point) -> i128 {
        self.costs
            .iter()
            .zip(point.values())
            .map(|(cost, value)| i128::from(*cost) * i128::from(*value))
            .sum()
    }
}
