//! Deterministic LP instance generators used by internal engine and factorization unit tests.
//!
//! Includes a McCormick envelope formulation for product share rows.
//!
//! # References
//!
//! - Garth P. McCormick (1976). Computability of global solutions to factorable nonconvex programs: Part I - Convex underestimating problems. Mathematical Programming 10(1):147-175.

use rand::{Rng as _, SeedableRng as _};
use rand_chacha::ChaCha8Rng;

use crate::model::fixture;

// Generates the fixed suite of committed test instances.
pub(crate) fn committed() -> Vec<fixture::Instance> {
    let shapes = [(15, 25), (50, 100)];
    let partitions = shapes.iter().map(|&(items, sources)| Partition {
        items,
        sources,
        candidates_per_item: 4,
        seed: 1,
    });
    let scenarios = shapes.iter().flat_map(|&(items, sources)| {
        [Prices::Tied, Prices::Distinct].map(|prices| Scenario {
            items,
            sources,
            prices,
        })
    });
    let jobs = shapes.iter().map(|&(items, sources)| Job {
        items,
        sources,
        stocked_percent: 30,
    });
    let chains = [Extreme::NearZero, Extreme::NearOne].map(|share| Chain {
        items: 20,
        seed: 1,
        share,
        spend: 1_000_000,
    });
    let shares = shapes.iter().map(|&(items, sources)| Share {
        items,
        sources,
        stocked_percent: 20,
        seed: 1,
        floor: Floor::Reachable,
    });
    let stresses = shapes.iter().map(|&(items, sources)| Stress {
        items,
        sources,
        stocked_percent: 10,
        seed: 1,
    });
    let infeasibles = [
        Infeasible::SharedStock,
        Infeasible::ContradictoryStock,
        Infeasible::ShareFloor,
    ];

    partitions
        .map(|generator| generator.instance())
        .chain(scenarios.map(|generator| generator.instance()))
        .chain(jobs.map(|generator| generator.instance()))
        .chain(chains.iter().map(Chain::instance))
        .chain(shares.map(|generator| generator.instance()))
        .chain(stresses.map(|generator| generator.instance()))
        .chain(infeasibles.iter().map(Infeasible::instance))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Chain {
    pub(crate) items: u32,
    pub(crate) seed: u64,
    pub(crate) share: Extreme,
    pub(crate) spend: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Extreme {
    NearZero,
    NearOne,
}

impl Chain {
    const SOURCES: u32 = 3;

    pub(crate) fn instance(&self) -> fixture::Instance {
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        let (numerator, denominator, extreme) = match self.share {
            Extreme::NearZero => (1, 1_000, "near-zero"),
            Extreme::NearOne => (999, 1_000, "near-one"),
        };
        let mut instance = fixture::Instance::new(format!(
            "chain-{}-s{}-{extreme}-spend{}",
            self.items, self.seed, self.spend
        ));
        let items = i64::from(self.items.max(1));
        let cheapest = (self.spend / (4 * items)).max(2);
        let singles: Vec<(u32, i64)> = (0..self.items)
            .map(|item| {
                let column = instance.column(format!("single{item}"), 0, 1, fixture::Kind::Integer);
                (column, rng.gen_range(cheapest..=2 * cheapest))
            })
            .collect();
        let routes: Vec<(u32, i64)> = singles
            .windows(2)
            .zip(0..)
            .filter_map(|(pair, item)| {
                let [(_, left), (_, right)] = pair else {
                    return None;
                };
                let column = instance.column(format!("route{item}"), 0, 1, fixture::Kind::Integer);
                Some((column, left + right - 1))
            })
            .collect();

        for (item, &(single, _)) in singles.iter().enumerate() {
            let before = item.checked_sub(1).and_then(|before| routes.get(before));
            let after = routes.get(item);
            let terms = [
                Some(single),
                before.map(|&(route, _)| route),
                after.map(|&(route, _)| route),
            ]
            .into_iter()
            .flatten()
            .map(|column| fixture::Term { column, value: 1 });
            instance.row(format!("cover{item}"), terms, fixture::Range::AtLeast(1));
        }

        let candidates: Vec<(u32, i64, u32)> = singles
            .iter()
            .zip(0..)
            .map(|(&(column, price), item)| (column, price, item % Chain::SOURCES))
            .chain(
                routes
                    .iter()
                    .zip(1..)
                    .map(|(&(column, price), item)| (column, price, item % Chain::SOURCES)),
            )
            .collect();
        let most: i64 = candidates.iter().map(|&(_, price, _)| price).sum();
        let total = instance.column("total", 0, most, fixture::Kind::Continuous);
        let mut theirs_terms = Vec::new();

        for source in 0..Chain::SOURCES {
            let lines: Vec<&(u32, i64, u32)> = candidates
                .iter()
                .filter(|candidate| candidate.2 == source)
                .collect();
            let used = instance.column(format!("used{source}"), 0, 1, fixture::Kind::Integer);
            let theirs_most = lines.iter().map(|candidate| candidate.1).sum();
            let theirs = instance.column(
                format!("theirs{source}"),
                0,
                theirs_most,
                fixture::Kind::Continuous,
            );

            for &&(column, _, _) in &lines {
                instance.row(
                    format!("link{column}"),
                    [
                        fixture::Term { column, value: 1 },
                        fixture::Term {
                            column: used,
                            value: -1,
                        },
                    ],
                    fixture::Range::AtMost(0),
                );
            }
            instance.row(
                format!("spend{source}"),
                lines
                    .iter()
                    .map(|&&(column, price, _)| fixture::Term {
                        column,
                        value: -price,
                    })
                    .chain([fixture::Term {
                        column: theirs,
                        value: 1,
                    }]),
                fixture::Range::Equal(0),
            );
            instance.row(
                format!("share{source}"),
                [
                    fixture::Term {
                        column: theirs,
                        value: denominator,
                    },
                    fixture::Term {
                        column: total,
                        value: -numerator,
                    },
                    fixture::Term {
                        column: used,
                        value: -numerator * self.spend,
                    },
                ],
                fixture::Range::AtLeast(-numerator * self.spend),
            );
            theirs_terms.push(fixture::Term {
                column: theirs,
                value: -1,
            });
        }

        instance.row(
            "total",
            theirs_terms.into_iter().chain([fixture::Term {
                column: total,
                value: 1,
            }]),
            fixture::Range::Equal(0),
        );
        instance.row(
            "budget",
            [fixture::Term {
                column: total,
                value: 1,
            }],
            fixture::Range::AtMost(self.spend),
        );
        instance.objective(
            "price",
            candidates.iter().map(|&(column, price, _)| fixture::Term {
                column,
                value: price,
            }),
        );
        instance
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Infeasible {
    SharedStock,
    ContradictoryStock,
    ShareFloor,
}

impl Infeasible {
    pub(crate) fn instance(&self) -> fixture::Instance {
        match self {
            Infeasible::SharedStock => Infeasible::shared_stock(),
            Infeasible::ContradictoryStock => Infeasible::contradictory_stock(),
            Infeasible::ShareFloor => {
                let mut instance = Share {
                    items: 15,
                    sources: 25,
                    stocked_percent: 20,
                    seed: 1,
                    floor: Floor::Unreachable,
                }
                .instance();
                instance.name = "infeasible-share-floor".to_owned();
                instance
            }
        }
    }

    fn shared_stock() -> fixture::Instance {
        let mut instance = fixture::Instance::new("infeasible-shared-stock");
        let first = instance.column("x0_a", 0, 1, fixture::Kind::Integer);
        let second = instance.column("x0_b", 0, 1, fixture::Kind::Integer);
        let other = instance.column("x1_c", 0, 2, fixture::Kind::Integer);
        let term = |column| fixture::Term { column, value: 1 };

        instance.row("cover_a", [term(first)], fixture::Range::AtLeast(1));
        instance.row("cover_b", [term(second)], fixture::Range::AtLeast(1));
        instance.row("cover_c", [term(other)], fixture::Range::AtLeast(1));
        instance.row(
            "stock0",
            [term(first), term(second)],
            fixture::Range::AtMost(1),
        );
        instance.objective(
            "price",
            [
                fixture::Term {
                    column: first,
                    value: 30,
                },
                fixture::Term {
                    column: second,
                    value: 40,
                },
                fixture::Term {
                    column: other,
                    value: 25,
                },
            ],
        );
        instance
    }

    fn contradictory_stock() -> fixture::Instance {
        let mut instance = fixture::Instance::new("infeasible-contradictory-stock");
        let north = instance.column("x0_north", 0, 2, fixture::Kind::Integer);
        let south = instance.column("x0_south", 0, 2, fixture::Kind::Integer);
        let other = instance.column("x1", 0, 3, fixture::Kind::Integer);
        let term = |column| fixture::Term { column, value: 1 };

        instance.row(
            "cover",
            [term(north), term(south), term(other)],
            fixture::Range::AtLeast(2),
        );
        instance.row("store_north", [term(north)], fixture::Range::AtLeast(1));
        instance.row("store_south", [term(south)], fixture::Range::AtLeast(1));
        instance.row(
            "stock0",
            [term(north), term(south)],
            fixture::Range::AtMost(1),
        );
        instance.objective(
            "price",
            [
                fixture::Term {
                    column: north,
                    value: 12,
                },
                fixture::Term {
                    column: south,
                    value: 11,
                },
                fixture::Term {
                    column: other,
                    value: 15,
                },
            ],
        );
        instance
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Job {
    pub(crate) items: u32,
    pub(crate) sources: u32,
    pub(crate) stocked_percent: u64,
}

impl Job {
    pub(crate) fn instance(&self) -> fixture::Instance {
        let mut instance = fixture::Instance::new(format!(
            "job-{}x{}-p{}",
            self.items, self.sources, self.stocked_percent
        ));
        let indicators: Vec<u32> = (0..self.sources)
            .map(|source| instance.column(format!("u{source}"), 0, 1, fixture::Kind::Integer))
            .collect();
        let mut covers: Vec<Vec<fixture::Term>> = (0..self.items).map(|_| Vec::new()).collect();
        let mut prices = Vec::new();
        let mut links = Vec::new();

        for (source, &indicator) in (0..self.sources).zip(&indicators) {
            for item in (0..self.items)
                .filter(|&item| Job::spread(source, item, 1) % 100 < self.stocked_percent)
            {
                let column =
                    instance.column(format!("x{source}_{item}"), 0, 1, fixture::Kind::Integer);

                if let Some(cover) = covers.get_mut(item as usize) {
                    cover.push(fixture::Term { column, value: 1 });
                }
                prices.push(fixture::Term {
                    column,
                    value: 20 + Job::price(Job::spread(source, item, 2) % 200),
                });
                links.push((column, indicator));
            }
        }

        for (source, &indicator) in (0..self.sources)
            .zip(&indicators)
            .step_by(5)
            .filter(|_| self.items >= 3)
        {
            let first = Job::spread(source, 0, 5) % u64::from(self.items - 2);
            let column = instance.column(format!("a{source}"), 0, 1, fixture::Kind::Integer);

            for cover in covers.iter_mut().skip(first as usize).take(3) {
                cover.push(fixture::Term { column, value: 1 });
            }
            prices.push(fixture::Term {
                column,
                value: 200 + Job::price(Job::spread(source, 0, 6) % 300),
            });
            links.push((column, indicator));
        }

        for (item, terms) in covers
            .into_iter()
            .enumerate()
            .filter(|(_, terms)| !terms.is_empty())
        {
            instance.row(format!("cover{item}"), terms, fixture::Range::AtLeast(1));
        }
        for (column, indicator) in links {
            instance.row(
                format!("link{column}"),
                [
                    fixture::Term { column, value: 1 },
                    fixture::Term {
                        column: indicator,
                        value: -1,
                    },
                ],
                fixture::Range::AtMost(0),
            );
        }
        instance.objective("price", prices);
        instance.objective(
            "suppliers",
            indicators
                .iter()
                .map(|&column| fixture::Term { column, value: 1 }),
        );
        instance
    }

    // kept bit for bit: every committed job instance and its expected results depend on it
    pub(crate) fn spread(a: u32, b: u32, salt: u64) -> u64 {
        let mut x = u64::from(a).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ u64::from(b).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ salt;
        x ^= x >> 33;
        x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        x ^= x >> 33;
        x
    }

    fn price(value: u64) -> i64 {
        i64::try_from(value).unwrap_or(i64::MAX)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Partition {
    pub(crate) items: u32,
    pub(crate) sources: u32,
    pub(crate) candidates_per_item: u32,
    pub(crate) seed: u64,
}

impl Partition {
    pub(crate) fn instance(&self) -> fixture::Instance {
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        let mut instance = fixture::Instance::new(format!(
            "partition-{}x{}-k{}-s{}",
            self.items, self.sources, self.candidates_per_item, self.seed
        ));
        let sources: Vec<u32> = (0..self.sources)
            .map(|source| instance.column(format!("u{source}"), 0, 1, fixture::Kind::Integer))
            .collect();
        let mut covers: Vec<Vec<fixture::Term>> = (0..self.items).map(|_| Vec::new()).collect();
        let mut prices = Vec::new();

        for item in 0..self.items {
            for slot in 0..self.candidates_per_item {
                let width = if slot == 0 {
                    1
                } else {
                    rng.gen_range(1..=3).min(self.items - item)
                };
                let source = rng.gen_range(0..self.sources.max(1));
                let candidate =
                    instance.column(format!("x{item}_{slot}"), 0, 1, fixture::Kind::Integer);

                prices.push(fixture::Term {
                    column: candidate,
                    value: 10 * i64::from(width) + rng.gen_range(0..3),
                });
                for covered in covers.iter_mut().skip(item as usize).take(width as usize) {
                    covered.push(fixture::Term {
                        column: candidate,
                        value: 1,
                    });
                }
                if let Some(&indicator) = sources.get(source as usize) {
                    instance.row(
                        format!("link{item}_{slot}"),
                        [
                            fixture::Term {
                                column: candidate,
                                value: 1,
                            },
                            fixture::Term {
                                column: indicator,
                                value: -1,
                            },
                        ],
                        fixture::Range::AtMost(0),
                    );
                }
            }
        }

        for (item, terms) in covers.into_iter().enumerate() {
            instance.row(format!("cover{item}"), terms, fixture::Range::Equal(1));
        }
        instance.objective("price", prices);
        instance.objective(
            "suppliers",
            sources
                .iter()
                .map(|&column| fixture::Term { column, value: 1 }),
        );
        instance
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Scenario {
    pub(crate) items: u32,
    pub(crate) sources: u32,
    pub(crate) prices: Prices,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Prices {
    Tied,
    Distinct,
}

impl Scenario {
    pub(crate) fn instance(&self) -> fixture::Instance {
        let prices = match self.prices {
            Prices::Tied => "tied",
            Prices::Distinct => "distinct",
        };
        let mut instance =
            fixture::Instance::new(format!("scenario-{}x{}-{prices}", self.items, self.sources));
        let candidates = self.sources.saturating_mul(5);
        let coverage = (self.items / 4).max(1);
        let mut covers: Vec<Vec<fixture::Term>> = (0..self.items).map(|_| Vec::new()).collect();
        let mut costs = Vec::new();

        for candidate in 0..candidates {
            let column = instance.column(format!("x{candidate}"), 0, 1, fixture::Kind::Integer);
            let start = candidate % self.items.max(1);

            for step in 0..coverage {
                let item = (start + step) % self.items.max(1);
                if let Some(cover) = covers.get_mut(item as usize) {
                    cover.push(fixture::Term { column, value: 1 });
                }
            }
            costs.push(fixture::Term {
                column,
                value: match self.prices {
                    Prices::Tied => 10,
                    Prices::Distinct => 10 + i64::from(candidate % 50),
                },
            });
        }

        for (item, terms) in covers
            .into_iter()
            .enumerate()
            .filter(|(_, terms)| !terms.is_empty())
        {
            instance.row(format!("cover{item}"), terms, fixture::Range::AtLeast(1));
        }
        instance.objective("price", costs);
        instance
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Share {
    pub(crate) items: u32,
    pub(crate) sources: u32,
    pub(crate) stocked_percent: u32,
    pub(crate) seed: u64,
    pub(crate) floor: Floor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Floor {
    Reachable,
    Unreachable,
}

impl Share {
    const CHEAPEST: i64 = 1_000;
    const DEAREST: i64 = 10_000_000;

    pub(crate) fn instance(&self) -> fixture::Instance {
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        let floor = match self.floor {
            Floor::Reachable => "reachable",
            Floor::Unreachable => "unreachable",
        };
        let mut instance = fixture::Instance::new(format!(
            "share-{}x{}-p{}-s{}-{floor}",
            self.items, self.sources, self.stocked_percent, self.seed
        ));
        let unreachable = self.floor == Floor::Unreachable;
        let demands: Vec<i64> = (0..self.items).map(|_| rng.gen_range(1..=3)).collect();
        let mut candidates: Vec<Candidate> = Vec::new();

        for source in 0..self.sources {
            for item in 0..self.items {
                let stocked = rng.gen_range(0..100) < self.stocked_percent;
                let pinned = unreachable && source == 0;
                let listed = if pinned {
                    item == 0
                } else {
                    stocked || source == self.fallback(item)
                };
                if !listed {
                    continue;
                }

                let (stock, price) = if pinned {
                    (1, Share::CHEAPEST)
                } else {
                    (
                        rng.gen_range(1..=53),
                        rng.gen_range(Share::CHEAPEST..=Share::DEAREST),
                    )
                };
                let column = instance.column(
                    format!("x{source}_{item}"),
                    0,
                    stock,
                    fixture::Kind::Integer,
                );
                candidates.push(Candidate {
                    column,
                    source,
                    item,
                    stock,
                    price,
                });
            }
        }

        let spend = demands
            .iter()
            .zip(0..)
            .map(|(demand, item)| {
                let dearest = candidates
                    .iter()
                    .filter(|candidate| candidate.item == item)
                    .map(|candidate| candidate.price)
                    .max();
                demand * dearest.unwrap_or(0)
            })
            .sum::<i64>();

        for (item, demand) in (0..self.items).zip(&demands) {
            let terms = candidates
                .iter()
                .filter(|candidate| candidate.item == item)
                .map(|candidate| fixture::Term {
                    column: candidate.column,
                    value: 1,
                });
            instance.row(
                format!("cover{item}"),
                terms,
                fixture::Range::AtLeast(*demand),
            );
        }

        let mut spends = Vec::new();
        for source in 0..self.sources {
            let lines: Vec<&Candidate> = candidates
                .iter()
                .filter(|candidate| candidate.source == source)
                .collect();
            let fixed = if unreachable && source == 0 { 1 } else { 0 };
            let used = instance.column(format!("used{source}"), fixed, 1, fixture::Kind::Integer);
            let most = lines
                .iter()
                .map(|candidate| candidate.price * candidate.stock)
                .sum();
            let theirs = instance.column(
                format!("theirs{source}"),
                0,
                most,
                fixture::Kind::Continuous,
            );

            for candidate in &lines {
                instance.row(
                    format!("link{}", candidate.column),
                    [
                        fixture::Term {
                            column: candidate.column,
                            value: 1,
                        },
                        fixture::Term {
                            column: used,
                            value: -candidate.stock,
                        },
                    ],
                    fixture::Range::AtMost(0),
                );
            }
            let purchases = lines.iter().map(|candidate| fixture::Term {
                column: candidate.column,
                value: -candidate.price,
            });
            instance.row(
                format!("spend{source}"),
                purchases.chain([fixture::Term {
                    column: theirs,
                    value: 1,
                }]),
                fixture::Range::Equal(0),
            );
            spends.push((source, used, theirs, most));
        }

        let most: i64 = spends.iter().map(|&(_, _, _, most)| most).sum();
        let total = instance.column("total", 0, most, fixture::Kind::Continuous);
        instance.row(
            "total",
            spends
                .iter()
                .map(|&(_, _, theirs, _)| fixture::Term {
                    column: theirs,
                    value: -1,
                })
                .chain([fixture::Term {
                    column: total,
                    value: 1,
                }]),
            fixture::Range::Equal(0),
        );

        // S·(1 − used) is linearised by its McCormick upper envelope, w ≤ S and w ≤ S̄·(1 − used),
        // so the search tightens the share rows by tightening S's upper bound alone.
        let limit = instance.column("spend", 0, spend, fixture::Kind::Continuous);
        for &(source, used, theirs, _) in spends.iter().filter(|(source, ..)| source % 10 == 0) {
            let (numerator, denominator) = if unreachable && source == 0 {
                (9, 10)
            } else {
                (1, 4)
            };
            let relief = instance.column(
                format!("relief{source}"),
                0,
                spend,
                fixture::Kind::Continuous,
            );
            instance.row(
                format!("relief{source}_spend"),
                [
                    fixture::Term {
                        column: relief,
                        value: 1,
                    },
                    fixture::Term {
                        column: limit,
                        value: -1,
                    },
                ],
                fixture::Range::AtMost(0),
            );
            instance.row(
                format!("relief{source}_used"),
                [
                    fixture::Term {
                        column: relief,
                        value: 1,
                    },
                    fixture::Term {
                        column: used,
                        value: spend,
                    },
                ],
                fixture::Range::AtMost(spend),
            );
            instance.row(
                format!("share{source}"),
                [
                    fixture::Term {
                        column: theirs,
                        value: denominator,
                    },
                    fixture::Term {
                        column: total,
                        value: -numerator,
                    },
                    fixture::Term {
                        column: relief,
                        value: numerator,
                    },
                ],
                fixture::Range::AtLeast(0),
            );
        }

        instance.objective(
            "price",
            candidates.iter().map(|candidate| fixture::Term {
                column: candidate.column,
                value: candidate.price,
            }),
        );
        instance.objective(
            "suppliers",
            spends.iter().map(|&(_, used, _, _)| fixture::Term {
                column: used,
                value: 1,
            }),
        );
        instance
    }

    fn fallback(&self, item: u32) -> u32 {
        let source = item % self.sources.max(1);

        if self.floor == Floor::Unreachable && source == 0 && item != 0 {
            1 % self.sources.max(1)
        } else {
            source
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    column: u32,
    source: u32,
    item: u32,
    stock: i64,
    price: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stress {
    pub(crate) items: u32,
    pub(crate) sources: u32,
    pub(crate) stocked_percent: u32,
    pub(crate) seed: u64,
}

impl Stress {
    pub(crate) fn instance(&self) -> fixture::Instance {
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        let mut instance = fixture::Instance::new(format!(
            "stress-{}x{}-p{}-s{}",
            self.items, self.sources, self.stocked_percent, self.seed
        ));
        let demands: Vec<i64> = (0..self.items).map(|_| rng.gen_range(1..=3)).collect();
        let indicators: Vec<u32> = (0..self.sources)
            .map(|source| instance.column(format!("u{source}"), 0, 1, fixture::Kind::Integer))
            .collect();
        let mut covers: Vec<Vec<fixture::Term>> = (0..self.items).map(|_| Vec::new()).collect();
        let mut prices = Vec::new();
        let mut hours = Vec::new();

        for (source, &indicator) in (0..self.sources).zip(&indicators) {
            for (item, cover) in (0..self.items).zip(covers.iter_mut()) {
                let stocked = rng.gen_range(0..100) < self.stocked_percent;
                if !stocked && source != item % self.sources.max(1) {
                    continue;
                }

                let stores = if rng.gen_range(0..4) == 0 { 2 } else { 1 };
                let mut lines = Vec::new();
                for store in 0..stores {
                    let stock = rng.gen_range(1..=53);
                    let column = instance.column(
                        format!("x{source}_{item}_{store}"),
                        0,
                        stock,
                        fixture::Kind::Integer,
                    );

                    cover.push(fixture::Term { column, value: 1 });
                    prices.push(fixture::Term {
                        column,
                        value: rng.gen_range(1_000..=10_000_000),
                    });
                    hours.push(fixture::Term {
                        column,
                        value: rng.gen_range(4..=120),
                    });
                    instance.row(
                        format!("link{column}"),
                        [
                            fixture::Term { column, value: 1 },
                            fixture::Term {
                                column: indicator,
                                value: -stock,
                            },
                        ],
                        fixture::Range::AtMost(0),
                    );
                    lines.push((column, stock));
                }

                if lines.len() > 1 {
                    let pooled: i64 = lines.iter().map(|&(_, stock)| stock).sum();
                    let shared = rng.gen_range(1..=pooled);
                    instance.row(
                        format!("stock{source}_{item}"),
                        lines
                            .iter()
                            .map(|&(column, _)| fixture::Term { column, value: 1 }),
                        fixture::Range::AtMost(shared),
                    );
                }
            }
        }

        for ((item, terms), demand) in covers.into_iter().enumerate().zip(&demands) {
            instance.row(
                format!("cover{item}"),
                terms,
                fixture::Range::AtLeast(*demand),
            );
        }
        instance.objective("price", prices);
        instance.objective(
            "suppliers",
            indicators
                .iter()
                .map(|&column| fixture::Term { column, value: 1 }),
        );
        instance.objective("hours", hours);
        instance
    }
}
