//! Demonstrates deterministic lazy constraint callbacks (`LazyCallback`) for subtour elimination.

use milp::{check, lazy, model, options, outcome};

const N: usize = 4;

struct SubtourEliminator {
    edges: Vec<model::Var>,
}

impl SubtourEliminator {
    fn var_at(&self, i: usize, j: usize) -> Option<model::Var> {
        self.edges.get(i * N + j).copied()
    }
}

impl lazy::LazyCallback for SubtourEliminator {
    fn capabilities(&self) -> lazy::Capabilities {
        lazy::Capabilities::IntegralOnly
    }

    fn support(&self) -> &[model::Var] {
        &self.edges
    }

    fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
        // Find all short 2-cycles {i, j}: x_{i,j} + x_{j,i} <= 1 prevents length-2 subtours on N=4.
        let mut cuts = Vec::new();
        for i in 0..N {
            for j in (i + 1)..N {
                if let (Some(xij), Some(xji)) = (self.var_at(i, j), self.var_at(j, i)) {
                    let active = point.get(xij).unwrap_or(0) + point.get(xji).unwrap_or(0);
                    if active > 1 {
                        cuts.push(lazy::LazyCut::le(xij + xji, 1));
                    }
                }
            }
        }
        if cuts.is_empty() {
            lazy::LazyVerdict::accept()
        } else {
            lazy::LazyVerdict::reject(cuts)
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut m = model::Model::new();
    let cost = [[0, 2, 9, 10], [1, 0, 6, 4], [15, 7, 0, 8], [6, 3, 12, 0]];

    let mut edges = Vec::with_capacity(N * N);
    for (i, row) in cost.iter().enumerate() {
        for (j, _) in row.iter().enumerate() {
            let var = if i == j {
                m.int_var(0..=0)?
            } else {
                m.bin_var_named(format!("x_{i}_{j}"))?
            };
            edges.push(var);
        }
    }

    let get_var = |i: usize, j: usize| -> Result<model::Var, Box<dyn std::error::Error>> {
        edges
            .get(i * N + j)
            .copied()
            .ok_or_else(|| "missing edge variable".into())
    };

    // Degree constraints: exactly 1 outgoing and 1 incoming arc per node.
    for i in 0..N {
        let mut out_vars = Vec::with_capacity(N - 1);
        let mut in_vars = Vec::with_capacity(N - 1);
        for j in 0..N {
            if i != j {
                out_vars.push(get_var(i, j)?);
                in_vars.push(get_var(j, i)?);
            }
        }
        m.cardinality(out_vars, model::CardinalitySense::Equal, 1)?;
        m.cardinality(in_vars, model::CardinalitySense::Equal, 1)?;
    }

    let mut obj = model::LinearExpr::zero();
    for (i, row) in cost.iter().enumerate() {
        for (j, &c) in row.iter().enumerate() {
            if i != j {
                obj += c * get_var(i, j)?;
            }
        }
    }
    m.minimize(obj)?;
    m.lazy_callback(SubtourEliminator {
        edges: edges.clone(),
    })?;

    let built = m.build()?;
    let out = built.solve(&options::Options::default())?;
    check::check_outcome(&built, &out)?;

    let outcome::Outcome::Optimal(opt) = out else {
        return Err("expected optimal Hamiltonian tour".into());
    };

    println!("Optimal tour cost = {}", opt.objective());
    for i in 0..N {
        for j in 0..N {
            if i != j && opt.get(get_var(i, j)?).is_some_and(|v| !v.is_zero()) {
                println!("  arc {i} -> {j}");
            }
        }
    }

    Ok(())
}
