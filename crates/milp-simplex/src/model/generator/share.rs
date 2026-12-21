//! Deterministic multi-source share fixture generator with reachable or unreachable floors.

use rand::{Rng as _, SeedableRng as _};
use rand_chacha::ChaCha8Rng;

use crate::model::fixture;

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
