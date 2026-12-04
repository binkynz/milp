//! Draw covering programs with opening columns, owned columns and shared stocks, annotated as a caller annotates its rows, so the methods that read row families are tested on generic programs of every size.

use milp_simplex::{column, row};

use crate::model::column as core_column;
use crate::model::row as core_row;
use crate::model::{annotation, builder, level, problem};
use crate::testing::rng;

// A covering program: rows each asking a quantity, met exactly by the columns of the lots that
// offer them, `Σ x = q`; every column bounded by its cap and gated on its site's opening column,
// `x − cap·g ≤ 0`; a lot of several columns held to its stock, `Σ x ≤ s`. Its levels are the
// aim's: the count of open sites, or the cost, the count and the cost again, each but the last
// held by a row, or one level of the cost alone or of the weighted count plus the cost. The rows asked are annotated as cover sets, each lot's columns as one owner's,
// and the gating rows as one group. The opening columns come first, then each lot's columns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Covering {
    pub sites: usize,
    pub asked: Vec<i64>,
    pub lots: Vec<Lot>,
    pub aim: Aim,
}

impl Covering {
    // The tags the program's rows carry.
    pub const COVER: u32 = 0;
    pub const GATE: u32 = 1;
    pub const STOCK: u32 = 2;

    // A program of this many rows asked and sites, drawn from the seed under the mix.
    pub fn draw(seed: u64, rows: usize, sites: usize, mix: Mix, aim: Aim) -> Covering {
        let mut rng = rng::Rng::new(seed, 0xC0FE);
        let levels: Vec<i64> = (0..sites)
            .map(|_| i64::try_from(rng.range(800, 1_250)).unwrap_or(1_000))
            .collect();
        let asked: Vec<i64> = (0..rows)
            .map(|_| match rng.range(0, 9) {
                0 => 3,
                1 | 2 => 2,
                _ => 1,
            })
            .collect();
        let bases: Vec<i64> = (0..rows)
            .map(|_| i64::try_from(rng.range(20, 230)).unwrap_or(20))
            .collect();
        let mut lots = Vec::new();
        for (row, quantity) in asked.iter().enumerate() {
            let offers = mix.offers(&mut rng, sites);
            let chosen = rng.shuffle((0..sites).collect::<Vec<usize>>());
            for (at, site) in chosen.into_iter().take(offers).enumerate() {
                let cap = match at {
                    0 => *quantity,
                    _ => i64::try_from(rng.range(1, u64::try_from(*quantity).unwrap_or(1)))
                        .unwrap_or(1),
                };
                let base = bases.get(row).copied().unwrap_or(20);
                let level = levels.get(site).copied().unwrap_or(1_000);
                lots.push(Lot {
                    site,
                    price: mix.price(&mut rng, base, level).max(1),
                    columns: vec![(row, cap)],
                    stock: None,
                });
            }
        }
        for site in 0..sites {
            if rows < 2 || !mix.bundled(&mut rng) {
                continue;
            }
            let count = usize::try_from(rng.range(2, 3)).unwrap_or(2).min(rows);
            let mut covered: Vec<usize> = rng
                .shuffle((0..rows).collect::<Vec<usize>>())
                .into_iter()
                .take(count)
                .collect();
            covered.sort_unstable();
            let columns: Vec<(usize, i64)> = covered
                .iter()
                .map(|row| (*row, asked.get(*row).copied().unwrap_or(1)))
                .collect();
            let level = levels.get(site).copied().unwrap_or(1_000);
            let base = covered
                .iter()
                .map(|row| bases.get(*row).copied().unwrap_or(20))
                .min()
                .unwrap_or(20);
            lots.push(Lot {
                site,
                price: (base.saturating_mul(level) / 1_100).max(1),
                columns,
                stock: None,
            });
        }

        Covering {
            sites,
            asked,
            lots,
            aim,
        }
    }

    // A tiny program: two to four rows asking one or two, two to four sites, one to three offers
    // a row at prices up to nine, now and then a site offering two rows from one stock.
    pub fn tiny(seed: u64, aim: Aim) -> Covering {
        let mut rng = rng::Rng::new(seed, 0x7171);
        let rows = usize::try_from(rng.range(2, 4)).unwrap_or(2);
        let sites = usize::try_from(rng.range(2, 4)).unwrap_or(2);
        let asked: Vec<i64> = (0..rows)
            .map(|_| i64::try_from(rng.range(1, 2)).unwrap_or(1))
            .collect();
        let mut lots = Vec::new();
        for (row, quantity) in asked.iter().enumerate() {
            let offers = usize::try_from(rng.range(1, 3)).unwrap_or(1).min(sites);
            let chosen = rng.shuffle((0..sites).collect::<Vec<usize>>());
            for (at, site) in chosen.into_iter().take(offers).enumerate() {
                let cap = match at {
                    0 => *quantity,
                    _ => i64::try_from(rng.range(1, 2)).unwrap_or(1).min(*quantity),
                };
                lots.push(Lot {
                    site,
                    price: i64::try_from(rng.range(1, 9)).unwrap_or(1),
                    columns: vec![(row, cap)],
                    stock: None,
                });
            }
        }
        if rng.range(0, 2) == 0 {
            let site =
                usize::try_from(rng.range(0, u64::try_from(sites - 1).unwrap_or(0))).unwrap_or(0);
            let columns: Vec<(usize, i64)> = asked
                .iter()
                .enumerate()
                .take(2)
                .map(|(row, quantity)| (row, *quantity))
                .collect();
            let total: i64 = columns.iter().map(|(_, cap)| *cap).sum();
            lots.push(Lot {
                site,
                price: i64::try_from(rng.range(1, 9)).unwrap_or(1),
                columns,
                stock: Some((total - 1).max(1)),
            });
        }

        Covering {
            sites,
            asked,
            lots,
            aim,
        }
    }

    // One lot covering every row from one stock at a price of 3, beside two single-row lots a row
    // from three other sites at prices 2 to 4: the lot's columns share the stock row, so its block
    // is enumerated when the boxes are small and searched when they are not.
    pub fn stocked(rows: usize, asked: i64, stock: i64) -> Covering {
        let shared = Lot {
            site: 0,
            price: 3,
            columns: (0..rows).map(|row| (row, 1)).collect(),
            stock: Some(stock),
        };
        let singles = (0..2 * rows).map(|at| Lot {
            site: 1 + at % 3,
            price: 2 + i64::try_from(at % 3).unwrap_or(0),
            columns: vec![(at % rows, asked)],
            stock: None,
        });

        Covering {
            sites: 4,
            asked: vec![asked; rows],
            lots: std::iter::once(shared).chain(singles).collect(),
            aim: Aim::CostThenCount,
        }
    }

    // The program as the builder takes it; none when a row nothing meets is asked.
    pub fn problem(&self) -> Option<problem::MipProblem> {
        let mut built = builder::Builder::new();
        let binary = column::Bounds::new(0, 1).ok()?;
        let gates: Vec<core_column::Id> = (0..self.sites)
            .map(|_| built.column(binary, core_column::Integrality::Integer))
            .collect::<Result<_, _>>()
            .ok()?;
        let mut owners = vec![None; self.sites];
        let mut columns: Vec<(usize, usize, i64, core_column::Id)> = Vec::new();
        for (at, lot) in self.lots.iter().enumerate() {
            for (row, cap) in &lot.columns {
                let column = built
                    .column(
                        column::Bounds::new(0, *cap).ok()?,
                        core_column::Integrality::Integer,
                    )
                    .ok()?;
                owners.push(u32::try_from(at).ok());
                columns.push((at, *row, *cap, column));
            }
        }
        let model = |tag: u32| core_row::Origin::Model(core_row::Tag::new(tag));
        let mut covers = Vec::new();
        let mut groups = Vec::new();
        for (row, quantity) in self.asked.iter().enumerate() {
            let terms: Vec<(core_column::Id, i64)> = columns
                .iter()
                .filter(|(_, asked, _, _)| *asked == row)
                .map(|(_, _, _, column)| (*column, 1))
                .collect();
            built
                .row(terms, row::Range::Equal(*quantity), model(Covering::COVER))
                .ok()?;
            covers.push(u32::try_from(row).ok());
            groups.push(None);
        }
        for (at, _, cap, column) in &columns {
            let gate = *gates.get(self.lots.get(*at)?.site)?;
            built
                .row(
                    vec![(gate, -*cap), (*column, 1)],
                    row::Range::AtMost(0),
                    model(Covering::GATE),
                )
                .ok()?;
            covers.push(None);
            groups.push(Some(0));
        }
        for (at, lot) in self.lots.iter().enumerate() {
            let Some(stock) = lot.stock.filter(|_| lot.columns.len() > 1) else {
                continue;
            };
            let terms = columns
                .iter()
                .filter(|(owner, _, _, _)| *owner == at)
                .map(|(_, _, _, column)| (*column, 1))
                .collect();
            built
                .row(terms, row::Range::AtMost(stock), model(Covering::STOCK))
                .ok()?;
            covers.push(None);
            groups.push(None);
        }
        let cost: Vec<(core_column::Id, i64)> = columns
            .iter()
            .filter_map(|(at, _, _, column)| Some((*column, self.lots.get(*at)?.price)))
            .collect();
        let count: Vec<(core_column::Id, i64)> = gates.iter().map(|gate| (*gate, 1)).collect();
        let levels = match self.aim {
            Aim::Count => vec![(count, level::Rule::Exact)],
            Aim::CostThenCount => vec![
                (
                    cost.clone(),
                    level::Rule::Tolerance {
                        numerator: 1,
                        denominator: 50,
                    },
                ),
                (count, level::Rule::Exact),
                (cost, level::Rule::Exact),
            ],
            Aim::Cost => vec![(cost, level::Rule::Exact)],
            Aim::Blend(weight) => vec![(
                count
                    .iter()
                    .map(|(gate, _)| (*gate, weight))
                    .chain(cost)
                    .filter(|(_, coefficient)| *coefficient != 0)
                    .collect(),
                level::Rule::Exact,
            )],
        };
        let last = levels.len().saturating_sub(1);
        for (at, (terms, held)) in levels.into_iter().enumerate() {
            let objective = built.objective(terms.clone()).ok()?;
            let (row, position) = match at == last {
                true => (None, level::Position::Last),
                false => {
                    let row = built
                        .row(
                            terms,
                            row::Range::AtMost(column::Bounds::LIMIT),
                            core_row::Origin::Level(level::Id::new(u32::try_from(at).ok()?)),
                        )
                        .ok()?;
                    covers.push(None);
                    groups.push(None);
                    (Some(row), level::Position::Earlier)
                }
            };
            built
                .level(level::Level::new(
                    objective,
                    0,
                    Some(1),
                    held,
                    row,
                    position,
                ))
                .ok()?;
        }
        built
            .annotate(
                annotation::Key::ENTITY_OWNER,
                annotation::Target::Columns,
                owners,
            )
            .ok()?;
        built
            .annotate(annotation::Key::COVER_SET, annotation::Target::Rows, covers)
            .ok()?;
        built
            .annotate(
                annotation::Key::ENTITY_GROUP,
                annotation::Target::Rows,
                groups,
            )
            .ok()?;

        Some(built.build())
    }
}

// What a covering program's levels minimise: the count of open sites alone, or the cost held
// within a fiftieth of its least, then the count of open sites, then the cost exactly; or, for
// hand-built programs, the cost alone, or the count weighted by a factor plus the cost, as one
// level each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Aim {
    Count,
    CostThenCount,
    Cost,
    Blend(i64),
}

impl Aim {
    // The aims drawn programs take.
    pub const ALL: [Aim; 2] = [Aim::Count, Aim::CostThenCount];

    pub fn label(self) -> &'static str {
        match self {
            Aim::Count => "A",
            Aim::CostThenCount => "B",
            Aim::Cost => "C",
            Aim::Blend(_) => "W",
        }
    }
}

// One site's offer: a column for each row it covers, each bounded by its cap, and, when it covers
// several, a stock its columns share.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lot {
    pub site: usize,
    pub price: i64,
    pub columns: Vec<(usize, i64)>,
    pub stock: Option<i64>,
}

// How a drawn covering program offers its rows: a few sites each at independent prices, many
// sites each, or a middling number at prices that follow each site's level, with some sites
// offering several rows as one lot at a discount.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mix {
    Few,
    Many,
    Spread,
}

impl Mix {
    pub const ALL: [Mix; 3] = [Mix::Few, Mix::Many, Mix::Spread];

    pub fn label(self) -> &'static str {
        match self {
            Mix::Few => "few",
            Mix::Many => "many",
            Mix::Spread => "spread",
        }
    }

    // The sites offering one row, at least one.
    pub fn offers(self, rng: &mut rng::Rng, sites: usize) -> usize {
        let drawn = match self {
            Mix::Few => rng.range(2, 4),
            Mix::Many => rng.range(6, 12),
            Mix::Spread => rng.range(3, 8),
        };

        usize::try_from(drawn).unwrap_or(1).clamp(1, sites.max(1))
    }

    // A unit's price at a site, from the row's base price and the site's level in per mille.
    pub fn price(self, rng: &mut rng::Rng, base: i64, level: i64) -> i64 {
        match self {
            Mix::Few | Mix::Many => i64::try_from(rng.range(20, 230)).unwrap_or(20),
            Mix::Spread => base.saturating_mul(level) / 1_000,
        }
    }

    // Whether a site also offers several rows as one lot.
    pub fn bundled(self, rng: &mut rng::Rng) -> bool {
        match self {
            Mix::Few | Mix::Many => false,
            Mix::Spread => rng.range(0, 9) < 3,
        }
    }
}
