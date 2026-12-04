use milp_core::model::problem;
use milp_core::testing::covering;

// The small covering programs the search's parts are driven on by hand. Columns are the sites'
// opening columns in site order, then each lot's column in the order listed.
pub struct Hand;

impl Hand {
    // Two rows each asking one, each from one of two sites: 7 or 9 for the first, 4 or 3 for the
    // second, at the least cost. The root's optimum is 10, the cheaper column of each row (columns
    // 2 and 5), and the dearer ones (3 and 4) cost 2 and 1 more.
    pub fn two_rows() -> problem::MipProblem {
        Hand::program(
            2,
            vec![1, 1],
            &[(0, 7, 0), (1, 9, 0), (0, 4, 1), (1, 3, 1)],
            covering::Aim::Cost,
        )
    }

    // One row asking three: up to two at 1 each from site 0 (column 2) and up to three at 5 from
    // site 1 (column 3), at the least cost. The root's optimum is 7, both cheap units and one dear
    // one, so the cheap column sits at its cap with a reduced cost of -4: each unit fewer of it
    // costs 4 more.
    pub fn capped() -> problem::MipProblem {
        covering::Covering {
            sites: 2,
            asked: vec![3],
            lots: vec![Hand::lot(0, 1, 0, 2), Hand::lot(1, 5, 0, 3)],
            aim: covering::Aim::Cost,
        }
        .problem()
        .unwrap()
    }

    // Three rows and three sites, each site offering two of the rows in a cycle, at the fewest
    // open sites: the root opens every site at one half, and two are needed.
    pub fn cycle() -> problem::MipProblem {
        Hand::program(
            3,
            vec![1, 1, 1],
            &Hand::around([10; 6]),
            covering::Aim::Count,
        )
    }

    // The same cycle at ten per open site plus the cost, three a row from site 0 and nothing from
    // the others: the root opens every site at one half. With site 0 the best point costs 23, and
    // without it 20, from sites 1 and 2.
    pub fn weighted() -> problem::MipProblem {
        Hand::program(
            3,
            vec![1, 1, 1],
            &Hand::around([3, 3, 0, 0, 0, 0]),
            covering::Aim::Blend(10),
        )
    }

    // The cycle's lots at these prices: site 0 offers rows 0 and 1, site 1 rows 1 and 2, site 2
    // rows 0 and 2.
    fn around(prices: [i64; 6]) -> Vec<(usize, i64, usize)> {
        [(0, 0), (0, 1), (1, 1), (1, 2), (2, 0), (2, 2)]
            .into_iter()
            .zip(prices)
            .map(|((site, row), price)| (site, price, row))
            .collect()
    }

    // Lots of one column each, by site, price and row, with a cap of what the row asks.
    fn program(
        sites: usize,
        asked: Vec<i64>,
        lots: &[(usize, i64, usize)],
        aim: covering::Aim,
    ) -> problem::MipProblem {
        let lots = lots
            .iter()
            .map(|(site, price, row)| {
                Hand::lot(*site, *price, *row, asked.get(*row).copied().unwrap())
            })
            .collect();

        covering::Covering {
            sites,
            asked,
            lots,
            aim,
        }
        .problem()
        .unwrap()
    }

    fn lot(site: usize, price: i64, row: usize, cap: i64) -> covering::Lot {
        covering::Lot {
            site,
            price,
            columns: vec![(row, cap)],
            stock: None,
        }
    }
}
