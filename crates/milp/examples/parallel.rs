//! Demonstrates prefix-deterministic parallel solving on a caller-owned bounded `ThreadPool`.

use milp::{check, exec, model, options};

fn build_knapsack() -> Result<model::BuiltModel, model::BuildError> {
    let mut m = model::Model::new();
    let weights = [4, 7, 5, 3, 6, 8, 2, 9];
    let profits = [12, 19, 14, 9, 15, 22, 7, 25];
    let mut vars = Vec::with_capacity(weights.len());
    for i in 0..weights.len() {
        vars.push(m.bin_var_named(format!("item_{i}"))?);
    }

    let weight_expr: model::LinearExpr = vars.iter().zip(weights).map(|(&v, w)| w * v).sum();
    let profit_expr: model::LinearExpr = vars.iter().zip(profits).map(|(&v, p)| p * v).sum();

    m.constrain(weight_expr.le(21))?;
    m.maximize(profit_expr)?;

    m.build()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let built = build_knapsack()?;

    let seq_opts = options::Options::new()
        .with_parallelism(options::Parallelism::Sequential)
        .with_seed(options::Seed::new(7));
    let seq_out = built.solve(&seq_opts)?;
    check::check_outcome(&built, &seq_out)?;

    let workers = exec::WorkerCount::new(2)?;
    let pool = exec::ThreadPool::new(workers)?;
    let par_opts = options::Options::new()
        .with_parallelism(options::Parallelism::pool(pool, workers))
        .with_seed(options::Seed::new(7));

    let par_out_1 = built.solve(&par_opts)?;
    let par_out_2 = built.solve(&par_opts)?;
    check::check_outcome(&built, &par_out_1)?;

    if par_out_1 != par_out_2 {
        return Err("parallel solve was not bit-deterministic across identical runs".into());
    }
    if seq_out.objective() != par_out_1.objective() {
        return Err("parallel solve disagreed with sequential optimum".into());
    }

    println!(
        "Deterministic sequential/parallel objective = {:?} (nodes={}, work={})",
        par_out_1.objective(),
        par_out_1.stats().nodes,
        par_out_1.stats().work_units,
    );

    Ok(())
}
