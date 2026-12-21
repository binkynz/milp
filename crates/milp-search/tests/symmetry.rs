//! Integration test for end-to-end mixed `S_2`/`S_3` orbitope and non-orbitope symmetry search.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use milp_core::{check, domain, exec, problem};
use milp_model::policy;
use milp_search as search;
use milp_search::SolveDriver as _;

fn model_origin(tag: u32) -> problem::constraint::Origin {
    problem::constraint::Origin::Model(problem::constraint::Tag::new(tag))
}

#[test]
fn end_to_end_mixed_s2_and_s3_orbitope_plus_non_orbitope_soundness() {
    #[derive(Default)]
    struct NoopObserver;
    impl search::SearchObserver for NoopObserver {
        fn on_event(&mut self, _event: &search::SearchEvent) {}
    }

    for k in [2_usize, 3] {
        // Mixed problem:
        // - 3xK orbitope (general row + negated packing row + partitioning row)
        // - Asymmetric cost inside column coupling (different rows cost differently) so optimum
        //   is nontrivial and symmetric across all K columns!
        // - Plus an extra C_3 non-orbitope component coupled weakly via a global linking row.
        let mut b = problem::builder::Builder::new();
        let mut mat: Vec<Vec<problem::column::Id>> = Vec::with_capacity(3);
        for _ in 0..3 {
            let mut row = Vec::with_capacity(k);
            for _ in 0..k {
                row.push(b.add_binary().unwrap());
            }
            mat.push(row);
        }
        let mut tag = 0_u32;
        let r_gen = mat.first().unwrap();
        let r_neg_pack = mat.get(1).unwrap();
        let r_part = mat.get(2).unwrap();

        // General row: at least k - 1 selected across columns (not packing!).
        b.add_linear_domain(
            r_gen.iter().map(|&c| (c, 1)).collect(),
            domain::Range::AtLeast(i64::try_from(k.saturating_sub(1)).unwrap()),
            model_origin(tag),
        )
        .unwrap();
        tag += 1;
        // Negated packing row: -sum <= 0, -sum >= -1.
        b.add_linear_domain(
            r_neg_pack.iter().map(|&c| (c, -1)).collect(),
            domain::Range::between(-1, 0).unwrap(),
            model_origin(tag),
        )
        .unwrap();
        tag += 1;
        // Partitioning row: sum == 1.
        b.add_linear_domain(
            r_part.iter().map(|&c| (c, 1)).collect(),
            domain::Range::Equal(1),
            model_origin(tag),
        )
        .unwrap();
        tag += 1;

        // Column coupling: in each column c, r_gen[c] + r_neg_pack[c] + r_part[c] <= 2,
        // and r_gen[c] + 2*r_neg_pack[c] >= 1 (forces either r_gen[c]=1 or r_neg_pack[c]=1).
        for c in 0..k {
            let cg = *r_gen.get(c).unwrap();
            let cp = *r_neg_pack.get(c).unwrap();
            let cq = *r_part.get(c).unwrap();
            b.add_linear_domain(
                vec![(cg, 1), (cp, 1), (cq, 1)],
                domain::Range::AtMost(2),
                model_origin(tag),
            )
            .unwrap();
            tag += 1;
            b.add_linear_domain(
                vec![(cg, 1), (cp, 2)],
                domain::Range::AtLeast(1),
                model_origin(tag),
            )
            .unwrap();
            tag += 1;
        }

        // Cyclic C_3 component z0, z1, z2 with asymmetric cycle constraints and z0 + z1 + z2 >= 1.
        let z0 = b.add_binary().unwrap();
        let z1 = b.add_binary().unwrap();
        let z2 = b.add_binary().unwrap();
        b.add_linear_domain(
            vec![(z0, 1), (z1, 1), (z2, 1)],
            domain::Range::AtLeast(1),
            model_origin(tag),
        )
        .unwrap();
        tag += 1;
        b.add_linear_domain(
            vec![(z0, 2), (z1, 1)],
            domain::Range::AtMost(2),
            model_origin(tag),
        )
        .unwrap();
        tag += 1;
        b.add_linear_domain(
            vec![(z1, 2), (z2, 1)],
            domain::Range::AtMost(2),
            model_origin(tag),
        )
        .unwrap();
        tag += 1;
        b.add_linear_domain(
            vec![(z2, 2), (z0, 1)],
            domain::Range::AtMost(2),
            model_origin(tag),
        )
        .unwrap();

        let mut obj = Vec::new();
        for &c in r_gen {
            obj.push((c, 5));
        }
        for &c in r_neg_pack {
            obj.push((c, 3));
        }
        for &c in r_part {
            obj.push((c, 7));
        }
        obj.push((z0, 4));
        obj.push((z1, 4));
        obj.push((z2, 4));
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        let prob = b.build().unwrap();

        let mut pol_sym = policy::MipPolicy::default();
        pol_sym.symmetry.trigger = policy::SymmetryTrigger::Root;
        pol_sym.symmetry.orbital_gate = policy::SymmetryGate::Always;
        let mut pol_off = pol_sym;
        pol_off.symmetry.enabled = policy::Switch::Off;

        let mut d_sym = search::KernelSearchDriver::new();
        let mut obs_sym = NoopObserver;
        let out_sym = d_sym
            .solve(
                search::SearchRequest::new(&prob, &pol_sym, exec::Execution::Inline),
                &mut obs_sym,
            )
            .unwrap();

        let mut d_off = search::KernelSearchDriver::new();
        let mut obs_off = NoopObserver;
        let out_off = d_off
            .solve(
                search::SearchRequest::new(&prob, &pol_off, exec::Execution::Inline),
                &mut obs_off,
            )
            .unwrap();

        assert_eq!(out_sym.status, search::SolveStatus::Optimal);
        assert_eq!(out_off.status, search::SolveStatus::Optimal);
        let inc_sym = out_sym.incumbent.unwrap();
        let inc_off = out_off.incumbent.unwrap();
        assert_eq!(inc_sym.point.objective, inc_off.point.objective);
        assert!(
            check::check_problem(&prob, &inc_sym.point.values, check::CheckMode::Integral).is_ok(),
            "symmetry solution must be primal feasible"
        );
    }
}
