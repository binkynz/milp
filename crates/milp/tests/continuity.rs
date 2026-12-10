#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Parametric continuity and scaling ladders across row counts (`500, 1500, 3000`), switch counts
//! (`10, 25, 60`) x cardinality (`K = 1, 2, 3`), and wide-gap carried incumbents.

use milp::{check, exact, lp, model, options, outcome};

mod support;

#[test]
fn row_count_ladder_500_1500_3000_solves_and_verifies_smoothly() {
    let mut prev_work = 0_u64;

    for &rows in &[500_usize, 1_500, 3_000] {
        // 1. Incremental sparse LP ladder (exact rational primal-dual witness via LpSolver)
        let num_vars = 24_usize;
        let mut lm = lp::LpModel::new();
        let lvars: Vec<lp::Var> = (0..num_vars)
            .map(|_| lm.real_var(0.0..=10.0).unwrap())
            .collect();
        for r in 0..rows {
            let v0 = *lvars.get(r % num_vars).unwrap();
            let v1 = *lvars.get((r * 7 + 3) % num_vars).unwrap();
            let v2 = *lvars.get((r * 13 + 5) % num_vars).unwrap();
            let mut expr = lp::LpExpr::zero();
            expr = expr + 2 * v0 + v1;
            if v2 != v0 && v2 != v1 {
                expr = expr + v2;
            }
            lm.constrain(expr.le(12 + i64::try_from(r % 5).unwrap()))
                .unwrap();
        }
        let mut lobj = lp::LpExpr::zero();
        for (i, &v) in lvars.iter().enumerate() {
            lobj = lobj + i64::try_from(3 + (i % 7)).unwrap() * v;
        }
        lm.maximize(lobj).unwrap();

        let mut lp_solver = lm.build().unwrap();
        assert_eq!(lp_solver.num_rows(), rows);
        let lsol = lp_solver.solve().unwrap();
        assert_eq!(
            lsol.status(),
            lp::Status::Optimal,
            "LP failed at rows={rows}"
        );
        assert!(lsol.objective().is_some());

        // 2. Dyadic-vertex MILP row ladder via BuiltModel with mixed binaries + continuous vars
        let mut mm = model::Model::new();
        let bs: Vec<model::Var> = (0..8).map(|_| mm.bin_var().unwrap()).collect();
        let cs: Vec<model::Var> = (0..8).map(|_| mm.real_var(0.0..=4.0).unwrap()).collect();
        for r in 0..rows {
            let b = *bs.get(r % bs.len()).unwrap();
            let c = *cs.get((r * 3) % cs.len()).unwrap();
            let rhs = 6 + i64::try_from(r % 4).unwrap();
            mm.constrain((2 * b + c).le(rhs)).unwrap();
        }
        let m_obj: model::LinearExpr = bs
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(4 + (i % 5)).unwrap()))
            .chain(
                cs.iter()
                    .enumerate()
                    .map(|(i, &v)| (v, i64::try_from(2 + i).unwrap())),
            )
            .collect();
        mm.maximize(m_obj).unwrap();

        let built = mm.build().unwrap();
        assert_eq!(built.num_rows(), rows);
        let out = built.solve(&options::Options::new()).unwrap();
        support::assert_outcome_valid(&format!("row_ladder_{rows}"), &built, &out);
        assert!(
            out.is_optimal(),
            "MILP failed to reach Optimal at rows={rows}: {out:?}"
        );
        prev_work = prev_work.max(out.stats().work_units);
    }

    assert!(prev_work > 0);
}

#[test]
fn switch_count_10_25_60_by_cardinality_k_1_2_3_handles_feasible_and_infeasible_covers() {
    for &switches in &[10_usize, 25, 60] {
        for k in [1_u32, 2, 3] {
            // 1. Feasible indicator + exact cardinality ladder
            let mut m = model::Model::new();
            let zs: Vec<model::Var> = (0..switches).map(|_| m.bin_var().unwrap()).collect();
            let ys: Vec<model::Var> = (0..switches)
                .map(|_| m.real_var(0.0..=10.0).unwrap())
                .collect();

            m.cardinality(zs.clone(), model::CardinalitySense::Equal, k)
                .unwrap();
            for i in 0..switches {
                let z = *zs.get(i).unwrap();
                let y = *ys.get(i).unwrap();
                m.constrain(z.is_one().implies(y.ge(3))).unwrap();
            }
            let total_y: model::LinearExpr = ys.iter().map(|&v| (v, 1_i64)).collect();
            m.constrain(total_y.ge(i64::from(k) * 3)).unwrap();

            let obj: model::LinearExpr = zs
                .iter()
                .enumerate()
                .map(|(i, &z)| (z, i64::try_from(10 + (i % 11)).unwrap()))
                .chain(ys.iter().map(|&y| (y, 1_i64)))
                .collect();
            m.minimize(obj).unwrap();

            let built = m.build().unwrap();
            let out = built.solve(&options::Options::new()).unwrap();
            support::assert_outcome_valid(&format!("switch_feas_{switches}_k{k}"), &built, &out);
            assert!(
                out.is_optimal(),
                "expected Optimal on feasible switch ladder S={switches}, K={k}, got {out:?}"
            );

            // 2. Conditional infeasible cover ladder: sum y_i >= 10*(K+1), z_i==0 => y_i==0, y_i<=10,
            // while AtMost K switches may turn on!
            let mut m_inf = model::Model::new();
            let z_inf: Vec<model::Var> = (0..switches).map(|_| m_inf.bin_var().unwrap()).collect();
            let y_inf: Vec<model::Var> = (0..switches)
                .map(|_| m_inf.real_var(0.0..=10.0).unwrap())
                .collect();
            m_inf
                .cardinality(z_inf.clone(), model::CardinalitySense::AtMost, k)
                .unwrap();
            for i in 0..switches {
                let z = *z_inf.get(i).unwrap();
                let y = *y_inf.get(i).unwrap();
                m_inf.constrain(z.is_zero().implies(y.le(0))).unwrap();
            }
            let y_sum: model::LinearExpr = y_inf.iter().map(|&y| (y, 1_i64)).collect();
            m_inf.constrain(y_sum.ge(i64::from(k) * 10 + 1)).unwrap();
            m_inf.feasibility().unwrap();

            let built_inf = m_inf.build().unwrap();
            let out_inf = built_inf.solve(&options::Options::new()).unwrap();
            support::assert_outcome_valid(
                &format!("switch_inf_{switches}_k{k}"),
                &built_inf,
                &out_inf,
            );
            assert!(
                out_inf.is_infeasible(),
                "expected Infeasible cover at S={switches}, K={k}, got {out_inf:?}"
            );
        }
    }
}

#[test]
fn wide_gap_carried_incumbent_preserves_validity_across_scales() {
    for &gap_scale in &[10_i64, 1_000, 1_000_000] {
        let mut m = model::Model::new();
        let x = m.int_var(0..=10).unwrap();
        let y = m.int_var(0..=10).unwrap();
        let z = m.bin_var().unwrap();

        m.constrain((x + y).ge(4)).unwrap();
        m.constrain(z.is_one().implies(x.ge(3))).unwrap();

        // Coprime integer weights (`sigma == 1`) with wide magnitude gap `gap_scale` and warm start.
        let abs_tol =
            options::AbsoluteTolerance::new(exact::Rational::from(gap_scale * 2)).unwrap();
        m.minimize_held(gap_scale * x + z, model::HoldRule::Absolute(abs_tol))
            .unwrap();
        m.add_level(
            model::Sense::Maximize,
            3 * x + 2 * y - 5 * z,
            model::HoldRule::Exact,
        )
        .unwrap();

        let built = m.build().unwrap();
        let high_ws =
            outcome::WarmStart::from_assignments(&built, [(x, 10), (y, 10), (z, 1)]).unwrap();
        let out = built
            .solve_with(&options::Options::default(), &[high_ws], None, None)
            .unwrap();
        check::check_outcome(&built, &out).unwrap();
        let outcome::Outcome::Optimal(opt) = out else {
            panic!("expected Optimal at gap_scale={gap_scale}, got {out:?}");
        };
        // Primary min x=0, z=0 -> 0; tolerance +2*gap_scale allows x <= 2 -> z=0, y=10, x=2 => max secondary = 26.
        assert_eq!(
            opt.objectives(),
            &[
                exact::Rational::from(2 * gap_scale),
                exact::Rational::from(26),
            ]
        );
    }
}
