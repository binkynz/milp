use milp_core::testing::rng;
use milp_simplex::row;

use super::instance;

// A small covering program of parts and routes: each part covered by one of its routes or left
// uncovered, `Σ r + u = 1`, each route's item by its lines, `Σ x − r = 0`, a part of one route
// by its lines directly, `Σ x + u = 1`, now and then one purchase over an item of each of the
// first two parts. Either every part must be covered (each uncovered column fixed at zero), or
// the first level counts the parts left uncovered and is held at its least, so at most that many
// stay uncovered, now and then with a third part none of whose lines may be bought; the price
// level after it sums the lines' and the purchase's costs. Small enough
// to enumerate every point.
pub struct Routed;

impl Routed {
    pub fn draw(seed: u64) -> instance::Instance {
        let mut rng = rng::Rng::new(seed, 0x5EA7);
        let any = rng.range(0, 1) == 1;
        let parts = 2 + rng.range(0, 1) as usize;
        // Now and then, under the count, a part none of whose lines may be bought, so the count
        // holds the others to be covered.
        let barred = any && parts == 3 && rng.range(0, 1) == 1;
        let mut boxes: Vec<(i64, i64)> = Vec::new();
        let mut rows: Vec<(Vec<(usize, i64)>, row::Range)> = Vec::new();
        let mut lines: Vec<usize> = Vec::new();
        let mut uncovered: Vec<usize> = Vec::new();
        let mut first: Vec<usize> = Vec::new();
        for part in 0..parts {
            let routes = match part {
                2 => 1,
                _ => rng.range(1, 2) as usize,
            };
            let left = boxes.len();
            boxes.push((0, i64::from(any)));
            uncovered.push(left);
            let mut fill = |boxes: &mut Vec<(i64, i64)>, rng: &mut rng::Rng| {
                let count = match boxes.len() < 12 {
                    true => rng.range(1, 2) as usize,
                    false => 1,
                };
                (0..count)
                    .map(|_| {
                        boxes.push((0, 1));
                        lines.push(boxes.len() - 1);
                        (boxes.len() - 1, 1)
                    })
                    .collect::<Vec<(usize, i64)>>()
            };
            match routes {
                1 => {
                    let mut terms = fill(&mut boxes, &mut rng);
                    if barred {
                        for (line, _) in &terms {
                            if let Some(entry) = boxes.get_mut(*line) {
                                *entry = (0, 0);
                            }
                        }
                    }
                    terms.push((left, 1));
                    first.push(rows.len());
                    rows.push((terms, row::Range::Equal(1)));
                }
                _ => {
                    let chosen: Vec<usize> = (0..routes)
                        .map(|_| {
                            boxes.push((0, 1));
                            boxes.len() - 1
                        })
                        .collect();
                    for (at, route) in chosen.iter().enumerate() {
                        let mut terms = fill(&mut boxes, &mut rng);
                        terms.push((*route, -1));
                        if at == 0 {
                            first.push(rows.len());
                        }
                        rows.push((terms, row::Range::Equal(0)));
                    }
                    let mut terms: Vec<(usize, i64)> =
                        chosen.iter().map(|route| (*route, 1)).collect();
                    terms.push((left, 1));
                    rows.push((terms, row::Range::Equal(1)));
                }
            }
        }
        let purchase = (rng.range(0, 1) == 1).then(|| {
            boxes.push((0, 1));
            boxes.len() - 1
        });
        if let Some(purchase) = purchase {
            for at in first.iter().take(2) {
                if let Some((terms, _)) = rows.get_mut(*at) {
                    terms.push((purchase, 1));
                }
            }
        }
        let mut price: Vec<(usize, i64)> = lines
            .iter()
            .map(|line| (*line, rng.range(1, 6) as i64))
            .collect();
        if let Some(column) = purchase {
            price.push((column, rng.range(2, 8) as i64));
        }
        let levels = match any {
            true => vec![uncovered.iter().map(|column| (*column, 1)).collect(), price],
            false => vec![price],
        };
        let ties = lines
            .iter()
            .enumerate()
            .map(|(at, line)| (at as u32, *line, 1))
            .collect();

        instance::Instance {
            boxes,
            rows,
            levels,
            ties,
            records: Vec::new(),
        }
    }
}
