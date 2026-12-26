//! Multilevel OR generator families 1–3 (`block_assign_part`, `fac_cap_minmax`,
//! `sparse_bundle_setpack`).

use std::collections::BTreeSet;

struct BapVariant {
    name: &'static str,
    blocks: usize,
    tasks: usize,
    resources: usize,
    levels: usize,
    with_setup: bool,
    coupled: bool,
}

struct BapBlocks {
    x: Vec<Vec<Vec<usize>>>,
    y: Vec<Vec<usize>>,
    planted_assign: Vec<Vec<usize>>,
    w: Vec<Vec<Vec<i64>>>,
}

pub(super) fn gen_block_assign_part(
    rng: &mut super::SplitMix64,
    variant: usize,
) -> super::MultilevelInstance {
    let cfg = match variant {
        0 => BapVariant {
            name: "bap_01_disjoint_4l",
            blocks: 14,
            tasks: 8,
            resources: 5,
            levels: 4,
            with_setup: false,
            coupled: false,
        },
        1 => BapVariant {
            name: "bap_02_setup_6l",
            blocks: 16,
            tasks: 9,
            resources: 6,
            levels: 6,
            with_setup: true,
            coupled: false,
        },
        2 => BapVariant {
            name: "bap_03_coupled_5l",
            blocks: 24,
            tasks: 10,
            resources: 6,
            levels: 5,
            with_setup: true,
            coupled: true,
        },
        _ => BapVariant {
            name: "bap_04_balance_8l",
            blocks: 36,
            tasks: 10,
            resources: 7,
            levels: 8,
            with_setup: false,
            coupled: true,
        },
    };

    let mut spec = super::SpecModel::new();
    let blocks = add_bap_blocks(rng, &mut spec, &cfg);
    if cfg.coupled {
        add_bap_coupling_rows(rng, &mut spec, &cfg, &blocks);
    }
    add_bap_levels(rng, &mut spec, &cfg, &blocks);

    if let Some(first_block) = blocks.x.first() {
        for (pos, &cid) in first_block.iter().flatten().take(4).enumerate() {
            let sign = if pos.is_multiple_of(2) { 1 } else { -1 };
            spec.ties.push((cid, sign));
        }
    }

    super::MultilevelInstance {
        name: cfg.name.to_owned(),
        family: "block_assign_part",
        spec,
    }
}

fn add_bap_blocks(
    rng: &mut super::SplitMix64,
    spec: &mut super::SpecModel,
    cfg: &BapVariant,
) -> BapBlocks {
    let mut x = Vec::with_capacity(cfg.blocks);
    let mut y = Vec::with_capacity(cfg.blocks);
    let mut planted_assign = Vec::with_capacity(cfg.blocks);
    let mut w = Vec::with_capacity(cfg.blocks);

    for _b in 0..cfg.blocks {
        let mut tasks_cols = Vec::with_capacity(cfg.tasks);
        let mut tasks_w = Vec::with_capacity(cfg.tasks);
        let mut ref_res = Vec::with_capacity(cfg.tasks);
        let mut used_cap = vec![0_i64; cfg.resources];

        for _i in 0..cfg.tasks {
            let mut r_cols = Vec::with_capacity(cfg.resources);
            let mut r_w = Vec::with_capacity(cfg.resources);
            for _j in 0..cfg.resources {
                r_cols.push(spec.push_bin());
                r_w.push(rng.range_i64(4, 15));
            }
            let chosen = rng.range_usize(0, cfg.resources - 1);
            if let Some(u) = used_cap.get_mut(chosen) {
                *u += r_w.get(chosen).copied().unwrap_or(5);
            }
            ref_res.push(chosen);
            tasks_cols.push(r_cols);
            tasks_w.push(r_w);
        }

        for r_cols in &tasks_cols {
            let terms = r_cols.iter().map(|&c| (c, 1)).collect();
            spec.push_row(terms, super::SpecRange::Equal(1));
        }

        for j in 0..cfg.resources {
            let mut cap_terms = Vec::with_capacity(cfg.tasks);
            for i in 0..cfg.tasks {
                if let (Some(c), Some(wt)) = (
                    tasks_cols.get(i).and_then(|v| v.get(j)).copied(),
                    tasks_w.get(i).and_then(|v| v.get(j)).copied(),
                ) {
                    cap_terms.push((c, wt));
                }
            }
            let base = used_cap.get(j).copied().unwrap_or(0);
            let slack = rng.range_i64(0, 3);
            spec.push_row(cap_terms, super::SpecRange::AtMost(base.max(4) + slack));
        }

        let mut setup_cols = Vec::new();
        if cfg.with_setup {
            for j in 0..cfg.resources {
                let y_col = spec.push_bin();
                setup_cols.push(y_col);
                for row_cols in &tasks_cols {
                    if let Some(&x_col) = row_cols.get(j) {
                        spec.push_row(vec![(x_col, 1), (y_col, -1)], super::SpecRange::AtMost(0));
                    }
                }
            }
        }

        x.push(tasks_cols);
        y.push(setup_cols);
        planted_assign.push(ref_res);
        w.push(tasks_w);
    }

    BapBlocks {
        x,
        y,
        planted_assign,
        w,
    }
}

fn add_bap_coupling_rows(
    rng: &mut super::SplitMix64,
    spec: &mut super::SpecModel,
    cfg: &BapVariant,
    blocks: &BapBlocks,
) {
    for pair in (0..cfg.blocks).collect::<Vec<_>>().chunks(2) {
        let [b0, b1] = pair else { continue };
        let mut terms = Vec::new();
        let mut rhs = 0_i64;
        for &b in &[b0, b1] {
            let (Some(cols_b), Some(ref_b), Some(w_b)) = (
                blocks.x.get(*b),
                blocks.planted_assign.get(*b),
                blocks.w.get(*b),
            ) else {
                continue;
            };
            for i in 0..cfg.tasks.min(4) {
                let j = i % cfg.resources;
                if let Some(&c) = cols_b.get(i).and_then(|v| v.get(j)) {
                    let wt = w_b.get(i).and_then(|v| v.get(j)).copied().unwrap_or(3);
                    terms.push((c, wt));
                    if ref_b.get(i).copied() == Some(j) {
                        rhs += wt;
                    }
                }
            }
        }
        let slack = rng.range_i64(0, 4);
        spec.push_row(terms, super::SpecRange::AtMost(rhs + slack));
    }
}

fn add_bap_levels(
    rng: &mut super::SplitMix64,
    spec: &mut super::SpecModel,
    cfg: &BapVariant,
    blocks: &BapBlocks,
) {
    for lvl_slot in 0..cfg.levels {
        let mut obj_terms = Vec::new();
        for b in 0..cfg.blocks {
            let Some(cols_b) = blocks.x.get(b) else {
                continue;
            };
            for (i, row_cols) in cols_b.iter().enumerate() {
                for (j, &cid) in row_cols.iter().enumerate() {
                    let coeff = match lvl_slot {
                        0 => i64::try_from(((b * 3 + i * 5 + j * 7) % 4) + 1).unwrap_or(1),
                        1 if cfg.with_setup => {
                            if (i + j).is_multiple_of(2) {
                                2
                            } else {
                                5
                            }
                        }
                        _ => rng.range_i64(1, 12),
                    };
                    obj_terms.push((cid, coeff));
                }
            }
            if let Some(y_b) = blocks.y.get(b) {
                for (j, &yid) in y_b.iter().enumerate() {
                    let w = match lvl_slot {
                        0 => 4,
                        1 => i64::try_from(3 + (j % 4)).unwrap_or(3),
                        _ => rng.range_i64(0, 6),
                    };
                    if w != 0 {
                        obj_terms.push((yid, w));
                    }
                }
            }
        }
        spec.push_level(super::SpecLevel {
            terms: obj_terms,
            hold: super::SpecHold::Exact,
            work_limit: None,
            drop_hold_unsettled: false,
        });
    }
}

struct FcmVariant {
    name: &'static str,
    sites: usize,
    customers: usize,
    degree: usize,
    capacitated: bool,
    cont_flow: bool,
    tol_epigraph: bool,
}

pub(super) fn gen_fac_cap_minmax(
    rng: &mut super::SplitMix64,
    variant: usize,
) -> super::MultilevelInstance {
    let cfg = match variant {
        0 => FcmVariant {
            name: "fcm_01_binary_3l",
            sites: 20,
            customers: 110,
            degree: 5,
            capacitated: false,
            cont_flow: false,
            tol_epigraph: false,
        },
        1 => FcmVariant {
            name: "fcm_02_cap_3l",
            sites: 28,
            customers: 180,
            degree: 6,
            capacitated: true,
            cont_flow: true,
            tol_epigraph: false,
        },
        2 => FcmVariant {
            name: "fcm_03_epigraph_3l",
            sites: 36,
            customers: 300,
            degree: 6,
            capacitated: true,
            cont_flow: false,
            tol_epigraph: true,
        },
        _ => FcmVariant {
            name: "fcm_04_large_3l",
            sites: 44,
            customers: 450,
            degree: 7,
            capacitated: true,
            cont_flow: true,
            tol_epigraph: false,
        },
    };

    let mut spec = super::SpecModel::new();
    let open_vars: Vec<usize> = (0..cfg.sites).map(|_| spec.push_bin()).collect();
    let k_max = (cfg.sites * 45 / 100).max(3);
    let mut site_perm: Vec<usize> = (0..cfg.sites).collect();
    rng.shuffle(&mut site_perm);
    let open_set: BTreeSet<usize> = site_perm.iter().take(k_max).copied().collect();
    let open_list: Vec<usize> = open_set.iter().copied().collect();

    let card_terms = open_vars.iter().map(|&u| (u, 1)).collect();
    spec.push_row(
        card_terms,
        super::SpecRange::AtMost(i64::try_from(k_max).unwrap_or(1)),
    );

    let z_col = if cfg.cont_flow || cfg.tol_epigraph {
        spec.push_real(0, 10_000)
    } else {
        spec.push_int(0, 10_000)
    };
    let routing_terms = add_fcm_customer_rows(rng, &mut spec, &cfg, &open_vars, &open_list, z_col);

    let open_cost_terms = open_vars
        .iter()
        .map(|&u| (u, rng.range_i64(20, 90)))
        .collect();
    spec.push_level(super::SpecLevel {
        terms: open_cost_terms,
        hold: super::SpecHold::Exact,
        work_limit: None,
        drop_hold_unsettled: false,
    });
    spec.push_level(super::SpecLevel {
        terms: vec![(z_col, 1)],
        hold: if cfg.tol_epigraph {
            super::SpecHold::Relative(1, 10)
        } else {
            super::SpecHold::Exact
        },
        work_limit: None,
        drop_hold_unsettled: false,
    });
    spec.push_level(super::SpecLevel {
        terms: routing_terms,
        hold: super::SpecHold::Exact,
        work_limit: None,
        drop_hold_unsettled: false,
    });

    super::MultilevelInstance {
        name: cfg.name.to_owned(),
        family: "fac_cap_minmax",
        spec,
    }
}

fn add_fcm_customer_rows(
    rng: &mut super::SplitMix64,
    spec: &mut super::SpecModel,
    cfg: &FcmVariant,
    open_vars: &[usize],
    open_list: &[usize],
    z_col: usize,
) -> Vec<(usize, i64)> {
    let mut site_demands = vec![0_i64; cfg.sites];
    let mut site_arcs: Vec<Vec<(usize, i64)>> = vec![Vec::new(); cfg.sites];
    let mut routing_terms: Vec<(usize, i64)> = Vec::new();

    for i in 0..cfg.customers {
        let demand = rng.range_i64(2, 9);
        let home_site = open_list
            .get(i % open_list.len().max(1))
            .copied()
            .unwrap_or(0);
        if let Some(d_slot) = site_demands.get_mut(home_site) {
            *d_slot += demand;
        }

        let mut nbrs = BTreeSet::new();
        nbrs.insert(home_site);
        while nbrs.len() < cfg.degree.min(cfg.sites) {
            nbrs.insert(rng.range_usize(0, cfg.sites - 1));
        }

        let mut assign_terms = Vec::with_capacity(nbrs.len());
        let mut epi_terms = Vec::with_capacity(nbrs.len() + 1);
        epi_terms.push((z_col, 1));

        for site_idx in nbrs {
            let x = if cfg.cont_flow {
                spec.push_real(0, 1)
            } else {
                spec.push_int(0, 1)
            };
            let cost = rng.range_i64(8, 85);
            assign_terms.push((x, 1));
            epi_terms.push((x, -cost));
            routing_terms.push((x, cost));

            if let Some(&u) = open_vars.get(site_idx) {
                spec.push_row(vec![(x, 1), (u, -1)], super::SpecRange::AtMost(0));
            }
            if let Some(arcs) = site_arcs.get_mut(site_idx) {
                arcs.push((x, demand));
            }
        }

        spec.push_row(assign_terms, super::SpecRange::Equal(1));
        spec.push_row(epi_terms, super::SpecRange::AtLeast(0));
    }

    if cfg.capacitated {
        for (site_idx, arcs) in site_arcs.into_iter().enumerate() {
            if arcs.is_empty() {
                continue;
            }
            let Some(&u) = open_vars.get(site_idx) else {
                continue;
            };
            let min_cap = site_demands.get(site_idx).copied().unwrap_or(0);
            let total_possible: i64 = arcs.iter().map(|(_, d)| *d).sum();
            let cap = (min_cap + rng.range_i64(2, 16))
                .max(12)
                .min(total_possible.max(12));
            let mut cap_terms = arcs;
            cap_terms.push((u, -cap));
            spec.push_row(cap_terms, super::SpecRange::AtMost(0));
        }
    }

    routing_terms
}

struct SbsVariant {
    name: &'static str,
    vars: usize,
    levels: usize,
    zero_pct: u64,
    cliques: usize,
    knapsacks: usize,
    covers: usize,
}

pub(super) fn gen_sparse_bundle_setpack(
    rng: &mut super::SplitMix64,
    variant: usize,
) -> super::MultilevelInstance {
    let cfg = match variant {
        0 => SbsVariant {
            name: "sbs_01_pack_2l",
            vars: 560,
            levels: 2,
            zero_pct: 80,
            cliques: 180,
            knapsacks: 28,
            covers: 65,
        },
        1 => SbsVariant {
            name: "sbs_02_cover_3l",
            vars: 1_100,
            levels: 3,
            zero_pct: 85,
            cliques: 340,
            knapsacks: 48,
            covers: 130,
        },
        2 => SbsVariant {
            name: "sbs_03_bundle_2l",
            vars: 2_000,
            levels: 2,
            zero_pct: 88,
            cliques: 620,
            knapsacks: 72,
            covers: 220,
        },
        _ => SbsVariant {
            name: "sbs_04_dense_3l",
            vars: 3_600,
            levels: 3,
            zero_pct: 90,
            cliques: 1_100,
            knapsacks: 110,
            covers: 380,
        },
    };

    let mut spec = super::SpecModel::new();
    let cols: Vec<usize> = (0..cfg.vars).map(|_| spec.push_bin()).collect();
    let (planted, ones, zeros) = sample_sbs_planted(rng, cfg.vars);
    add_sbs_rows(rng, &mut spec, &cfg, &cols, &planted, &ones, &zeros);
    add_sbs_levels(rng, &mut spec, &cfg, &cols);

    super::MultilevelInstance {
        name: cfg.name.to_owned(),
        family: "sparse_bundle_setpack",
        spec,
    }
}

fn sample_sbs_planted(
    rng: &mut super::SplitMix64,
    vars: usize,
) -> (Vec<bool>, Vec<usize>, Vec<usize>) {
    let mut ones = Vec::new();
    let mut zeros = Vec::new();
    let mut planted = vec![false; vars];
    for (idx, flag) in planted.iter_mut().enumerate() {
        if rng.coin(3, 10) {
            *flag = true;
            ones.push(idx);
        } else {
            zeros.push(idx);
        }
    }
    if ones.is_empty() {
        if let Some(f) = planted.first_mut() {
            *f = true;
        }
        ones.push(0);
    }

    (planted, ones, zeros)
}

fn add_sbs_rows(
    rng: &mut super::SplitMix64,
    spec: &mut super::SpecModel,
    cfg: &SbsVariant,
    cols: &[usize],
    planted: &[bool],
    ones: &[usize],
    zeros: &[usize],
) {
    for r in 0..cfg.cliques {
        let sz = rng.range_usize(4, 8);
        let mut chosen = BTreeSet::new();
        if rng.coin(1, 2)
            && let Some(&one_idx) = ones.get((r * 7) % ones.len())
        {
            chosen.insert(one_idx);
        }
        while chosen.len() < sz && !zeros.is_empty() {
            let z_pos = rng.range_usize(0, zeros.len() - 1);
            if let Some(&z_idx) = zeros.get(z_pos) {
                chosen.insert(z_idx);
            }
        }
        if chosen.len() >= 2 {
            let terms = chosen
                .into_iter()
                .filter_map(|idx| cols.get(idx).map(|&cid| (cid, 1)))
                .collect();
            spec.push_row(terms, super::SpecRange::AtMost(1));
        }
    }

    for _ in 0..cfg.knapsacks {
        let sz = rng.range_usize(10, 20);
        let mut used = BTreeSet::new();
        while used.len() < sz {
            used.insert(rng.range_usize(0, cfg.vars - 1));
        }
        let mut terms = Vec::with_capacity(used.len());
        let mut rhs = 0_i64;
        for idx in used {
            let w = rng.range_i64(2, 15);
            if let Some(&cid) = cols.get(idx) {
                terms.push((cid, w));
                if planted.get(idx).copied() == Some(true) {
                    rhs += w;
                }
            }
        }
        let slack = rng.range_i64(0, 6);
        spec.push_row(terms, super::SpecRange::AtMost(rhs + slack));
    }

    for r in 0..cfg.covers {
        let sz = rng.range_usize(6, 14);
        let mut chosen = BTreeSet::new();
        if let Some(&one_idx) = ones.get((r * 11 + 3) % ones.len()) {
            chosen.insert(one_idx);
        }
        while chosen.len() < sz {
            chosen.insert(rng.range_usize(0, cfg.vars - 1));
        }
        let mut terms = Vec::with_capacity(chosen.len());
        let mut rhs_max = 0_i64;
        for idx in chosen {
            let a = rng.range_i64(1, 4);
            if let Some(&cid) = cols.get(idx) {
                terms.push((cid, a));
                if planted.get(idx).copied() == Some(true) {
                    rhs_max += a;
                }
            }
        }
        spec.push_row(terms, super::SpecRange::AtLeast(rhs_max.clamp(1, 3)));
    }
}

fn add_sbs_levels(
    rng: &mut super::SplitMix64,
    spec: &mut super::SpecModel,
    cfg: &SbsVariant,
    cols: &[usize],
) {
    let mut lvl0_terms = Vec::new();
    for (idx, &cid) in cols.iter().enumerate() {
        if !rng.coin(cfg.zero_pct, 100) || idx < 8 {
            let w = rng.range_i64(-9, 9);
            if w != 0 {
                lvl0_terms.push((cid, w));
            }
        }
    }
    if lvl0_terms.is_empty()
        && let Some(&c0) = cols.first()
    {
        lvl0_terms.push((c0, 1));
    }
    spec.push_level(super::SpecLevel {
        terms: lvl0_terms,
        hold: super::SpecHold::Exact,
        work_limit: None,
        drop_hold_unsettled: false,
    });

    for _lvl_slot in 1..cfg.levels {
        let mut terms = Vec::with_capacity(cfg.vars);
        for &cid in cols {
            let w = rng.range_i64(-15, 15);
            if w != 0 {
                terms.push((cid, w));
            }
        }
        spec.push_level(super::SpecLevel {
            terms,
            hold: super::SpecHold::Exact,
            work_limit: None,
            drop_hold_unsettled: false,
        });
    }
}
