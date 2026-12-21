//! Deterministic chain-covering fixture generator with extreme source-share targets.

use rand::{Rng as _, SeedableRng as _};
use rand_chacha::ChaCha8Rng;

use crate::model::fixture;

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
