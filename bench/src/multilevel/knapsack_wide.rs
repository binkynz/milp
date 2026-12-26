//! Multilevel OR generator families 4–6 (`multi_knap_fixed`, `cond_card_cover`,
//! `wide_sparse_assign`).

use std::collections::BTreeSet;

struct MkfVariant {
    name: &'static str,
    items: usize,
    knapsacks: usize,
    levels: usize,
    use_indicators: bool,
    cap_lvl0: Option<u64>,
}

struct MkfItems {
    x_cols: Vec<usize>,
    y_cols: Vec<usize>,
    planted_x: Vec<i64>,
    planted_y: Vec<i64>,
}

pub(super) fn gen_multi_knap_fixed(
    rng: &mut super::SplitMix64,
    variant: usize,
) -> super::MultilevelInstance {
    let cfg = match variant {
        0 => MkfVariant {
            name: "mkf_01_ind_tol_3l",
            items: 200,
            knapsacks: 6,
            levels: 3,
            use_indicators: true,
            cap_lvl0: None,
        },
        1 => MkfVariant {
            name: "mkf_02_vub_abs_4l",
            items: 450,
            knapsacks: 8,
            levels: 4,
            use_indicators: false,
            cap_lvl0: None,
        },
        2 => MkfVariant {
            name: "mkf_03_mix_tol_4l",
            items: 500,
            knapsacks: 10,
            levels: 4,
            use_indicators: true,
            cap_lvl0: Some(150_000),
        },
        _ => MkfVariant {
            name: "mkf_04_cap_5l",
            items: 1_200,
            knapsacks: 12,
            levels: 5,
            use_indicators: false,
            cap_lvl0: None,
        },
    };

    let mut spec = super::SpecModel::new();
    let items = add_mkf_items(rng, &mut spec, &cfg);
    add_mkf_rows(rng, &mut spec, &cfg, &items);
    add_mkf_levels(rng, &mut spec, &cfg, variant, &items);

    super::MultilevelInstance {
        name: cfg.name.to_owned(),
        family: "multi_knap_fixed",
        spec,
    }
}

fn add_mkf_items(
    rng: &mut super::SplitMix64,
    spec: &mut super::SpecModel,
    cfg: &MkfVariant,
) -> MkfItems {
    let mut x_cols = Vec::with_capacity(cfg.items);
    let mut y_cols = Vec::with_capacity(cfg.items);
    let mut planted_x = Vec::with_capacity(cfg.items);
    let mut planted_y = Vec::with_capacity(cfg.items);

    for k in 0..cfg.items {
        let cap_u = rng.range_i64(8, 24);
        let x = if k.is_multiple_of(3) {
            spec.push_real(0, cap_u)
        } else {
            spec.push_int(0, cap_u)
        };
        let y = spec.push_bin();

        let active = rng.coin(45, 100);
        let px = if active { rng.range_i64(1, cap_u) } else { 0 };
        let py = i64::from(active);

        if cfg.use_indicators {
            let y_off = spec.push_bin();
            spec.push_row(vec![(y, 1), (y_off, 1)], super::SpecRange::Equal(1));
            spec.push_indicator(
                y_off,
                super::SpecActiveOn::One,
                vec![(x, 1)],
                super::SpecRange::AtMost(0),
            );
        } else {
            spec.push_row(vec![(x, 1), (y, -cap_u)], super::SpecRange::AtMost(0));
        }

        x_cols.push(x);
        y_cols.push(y);
        planted_x.push(px);
        planted_y.push(py);
    }

    MkfItems {
        x_cols,
        y_cols,
        planted_x,
        planted_y,
    }
}

fn add_mkf_rows(
    rng: &mut super::SplitMix64,
    spec: &mut super::SpecModel,
    cfg: &MkfVariant,
    items: &MkfItems,
) {
    for _d in 0..cfg.knapsacks {
        let mut terms = Vec::with_capacity(cfg.items * 2);
        let mut used = 0_i64;
        for k in 0..cfg.items {
            if !rng.coin(1, 3) {
                continue;
            }
            let wx = rng.range_i64(1, 6);
            let sy = rng.range_i64(2, 12);
            if let (Some(&xk), Some(&yk)) = (items.x_cols.get(k), items.y_cols.get(k)) {
                terms.push((xk, wx));
                terms.push((yk, sy));
                used += wx * items.planted_x.get(k).copied().unwrap_or(0)
                    + sy * items.planted_y.get(k).copied().unwrap_or(0);
            }
        }
        if !terms.is_empty() {
            let slack = rng.range_i64(2, 24);
            spec.push_row(terms, super::SpecRange::AtMost(used + slack));
        }
    }

    let num_demands = (cfg.items / 25).max(4);
    for g in 0..num_demands {
        let mut terms = Vec::new();
        let mut used = 0_i64;
        for k in (g..cfg.items).step_by(num_demands) {
            if let Some(&xk) = items.x_cols.get(k) {
                terms.push((xk, 1));
                used += items.planted_x.get(k).copied().unwrap_or(0);
            }
        }
        if !terms.is_empty() && used > 0 {
            let target = (used * 3 / 4).max(1);
            spec.push_row(terms, super::SpecRange::AtLeast(target));
        }
    }
}

fn add_mkf_levels(
    rng: &mut super::SplitMix64,
    spec: &mut super::SpecModel,
    cfg: &MkfVariant,
    variant: usize,
    items: &MkfItems,
) {
    for lvl_slot in 0..cfg.levels {
        let mut terms = Vec::with_capacity(cfg.items * 2);
        for k in 0..cfg.items {
            let (Some(&xk), Some(&yk)) = (items.x_cols.get(k), items.y_cols.get(k)) else {
                continue;
            };
            match lvl_slot {
                0 => {
                    terms.push((yk, rng.range_i64(5, 25)));
                    if k.is_multiple_of(2) {
                        terms.push((xk, rng.range_i64(-3, 2)));
                    }
                }
                1 => {
                    terms.push((xk, rng.range_i64(-8, 4)));
                    terms.push((yk, rng.range_i64(-2, 6)));
                }
                _ => {
                    if rng.coin(2, 3) {
                        let cx = rng.range_i64(-5, 5);
                        if cx != 0 {
                            terms.push((xk, cx));
                        }
                    }
                    if rng.coin(1, 2) {
                        let cy = rng.range_i64(-6, 6);
                        if cy != 0 {
                            terms.push((yk, cy));
                        }
                    }
                }
            }
        }
        if terms.is_empty()
            && let Some(&y0) = items.y_cols.first()
        {
            terms.push((y0, 1));
        }

        let hold = if lvl_slot + 1 == cfg.levels {
            super::SpecHold::Exact
        } else {
            match (variant + lvl_slot) % 4 {
                0 => super::SpecHold::Relative(1, 20),
                1 => super::SpecHold::Exact,
                2 => super::SpecHold::Absolute(12, 1),
                _ => super::SpecHold::Absolute(7, 2),
            }
        };
        let (work_limit, drop_hold_unsettled) = if lvl_slot == 0
            && let Some(cap) = cfg.cap_lvl0
        {
            (Some(cap), true)
        } else if lvl_slot == 1 {
            (None, true)
        } else {
            (None, false)
        };
        spec.push_level(super::SpecLevel {
            terms,
            hold,
            work_limit,
            drop_hold_unsettled,
        });
    }
}

struct CccVariant {
    name: &'static str,
    items: usize,
    groups: usize,
    k_cap: usize,
}

pub(super) fn gen_cond_card_cover(
    rng: &mut super::SplitMix64,
    variant: usize,
) -> super::MultilevelInstance {
    let cfg = match variant {
        0 => CccVariant {
            name: "cond_card_cover_30x15",
            items: 30,
            groups: 15,
            k_cap: 2,
        },
        1 => CccVariant {
            name: "cond_card_cover_60x25",
            items: 60,
            groups: 25,
            k_cap: 2,
        },
        _ => CccVariant {
            name: "cond_card_cover_100x30",
            items: 100,
            groups: 30,
            k_cap: 3,
        },
    };

    let mut spec = super::SpecModel::new();
    let group_covers = sample_ccc_covers(rng, &cfg);
    let u_cols: Vec<usize> = (0..cfg.groups).map(|_| spec.push_bin()).collect();
    let v_col = spec.push_bin();
    let v_off_col = spec.push_bin();
    let max_excess = i64::try_from(cfg.groups.saturating_sub(1)).unwrap_or(1);
    let excess_col = spec.push_int(0, max_excess);
    let max_t = i64::try_from(cfg.items).unwrap_or(1).saturating_mul(24);
    let t_max_col = spec.push_int(0, max_t);

    spec.push_row(vec![(v_col, 1), (v_off_col, 1)], super::SpecRange::Equal(1));
    let mut excess_terms: Vec<(usize, i64)> = u_cols.iter().map(|&u| (u, 1)).collect();
    excess_terms.push((excess_col, -1));
    spec.push_row(excess_terms, super::SpecRange::AtMost(1));
    spec.push_indicator(
        v_off_col,
        super::SpecActiveOn::One,
        vec![(excess_col, 1)],
        super::SpecRange::AtMost(0),
    );
    let cap_terms = u_cols.iter().map(|&u| (u, 1)).collect();
    spec.push_row(
        cap_terms,
        super::SpecRange::AtMost(i64::try_from(cfg.k_cap).unwrap_or(2)),
    );

    let cost_terms = add_ccc_arc_rows(rng, &mut spec, cfg.items, &u_cols, &group_covers, t_max_col);

    for terms in [vec![(v_col, 1)], cost_terms, vec![(t_max_col, 1)]] {
        spec.push_level(super::SpecLevel {
            terms,
            hold: super::SpecHold::Exact,
            work_limit: None,
            drop_hold_unsettled: false,
        });
    }

    super::MultilevelInstance {
        name: cfg.name.to_owned(),
        family: "cond_card_cover",
        spec,
    }
}

fn sample_ccc_covers(rng: &mut super::SplitMix64, cfg: &CccVariant) -> Vec<Vec<usize>> {
    let mut group_order: Vec<usize> = (0..cfg.groups).collect();
    rng.shuffle(&mut group_order);
    let planted_groups: Vec<usize> = group_order.iter().take(cfg.k_cap).copied().collect();
    let mut planted_slot = vec![None; cfg.groups];
    for (slot, &g) in planted_groups.iter().enumerate() {
        if let Some(dst) = planted_slot.get_mut(g) {
            *dst = Some(slot);
        }
    }

    let miss_lo = (cfg.items * 10 / 100).max(2);
    let miss_hi = (cfg.items * 15 / 100).max(miss_lo);
    let mut group_covers: Vec<Vec<usize>> = Vec::with_capacity(cfg.groups);

    for slot_opt in planted_slot.iter().copied() {
        let miss_count = rng.range_usize(miss_lo, miss_hi);
        let mut missed = BTreeSet::new();
        let mut candidates: Vec<usize> = match slot_opt {
            Some(slot) => {
                if cfg.k_cap == 3 {
                    for other_slot in 0..cfg.k_cap {
                        if other_slot != slot {
                            missed.insert(other_slot);
                        }
                    }
                }
                (0..cfg.items)
                    .filter(|&p| p % cfg.k_cap != slot && !missed.contains(&p))
                    .collect()
            }
            None => (0..cfg.items).collect(),
        };
        rng.shuffle(&mut candidates);
        for p in candidates {
            if missed.len() >= miss_count {
                break;
            }
            missed.insert(p);
        }
        group_covers.push((0..cfg.items).filter(|p| !missed.contains(p)).collect());
    }

    group_covers
}

fn add_ccc_arc_rows(
    rng: &mut super::SplitMix64,
    spec: &mut super::SpecModel,
    items: usize,
    u_cols: &[usize],
    group_covers: &[Vec<usize>],
    t_max_col: usize,
) -> Vec<(usize, i64)> {
    let mut item_arc_terms: Vec<Vec<(usize, i64)>> = vec![Vec::new(); items];
    let mut cost_terms: Vec<(usize, i64)> = Vec::new();

    for (g, covered_items) in group_covers.iter().enumerate() {
        let Some(&u_g) = u_cols.get(g) else {
            continue;
        };
        let mut epi_terms = Vec::with_capacity(covered_items.len() + 1);
        epi_terms.push((t_max_col, -1));
        for &p in covered_items {
            let x = spec.push_bin();
            let cost = rng.range_i64(1, 6);
            let dur = rng.range_i64(4, 24);
            cost_terms.push((x, cost));
            epi_terms.push((x, dur));
            if let Some(row_terms) = item_arc_terms.get_mut(p) {
                row_terms.push((x, 1));
            }
            spec.push_row(vec![(x, 1), (u_g, -1)], super::SpecRange::AtMost(0));
        }
        spec.push_row(epi_terms, super::SpecRange::AtMost(0));
    }

    for row_terms in item_arc_terms {
        spec.push_row(row_terms, super::SpecRange::Equal(1));
    }

    cost_terms
}

struct WsaVariant {
    name: &'static str,
    blocks: usize,
    options: usize,
    groups: usize,
}

pub(super) fn gen_wide_sparse_assign(
    rng: &mut super::SplitMix64,
    variant: usize,
) -> super::MultilevelInstance {
    let cfg = match variant {
        0 => WsaVariant {
            name: "wide_sparse_assign_200",
            blocks: 200,
            options: 9,
            groups: 10,
        },
        1 => WsaVariant {
            name: "wide_sparse_assign_500",
            blocks: 500,
            options: 9,
            groups: 10,
        },
        _ => WsaVariant {
            name: "wide_sparse_assign_1000",
            blocks: 1_000,
            options: 9,
            groups: 10,
        },
    };

    let mut spec = super::SpecModel::new();
    let mut group_order: Vec<usize> = (0..cfg.groups).collect();
    rng.shuffle(&mut group_order);
    let active_count = (cfg.groups * 7 / 10).max(2);
    let active_groups: Vec<usize> = group_order.iter().take(active_count).copied().collect();

    let mut group_load_terms: Vec<Vec<(usize, i64)>> = vec![Vec::new(); cfg.groups];
    let mut max_possible_t = vec![0_i64; cfg.groups];
    let mut planted_t = vec![0_i64; cfg.groups];
    let mut lvl0_terms: Vec<(usize, i64)> =
        Vec::with_capacity(cfg.blocks * cfg.options + cfg.groups);
    let mut lvl1_terms: Vec<(usize, i64)> =
        Vec::with_capacity(cfg.blocks * cfg.options + cfg.groups);

    for b in 0..cfg.blocks {
        let planted_opt = rng.range_usize(0, cfg.options.saturating_sub(1));
        let planted_grp = active_groups
            .get(b % active_groups.len().max(1))
            .copied()
            .unwrap_or(0);
        let mut other_groups: Vec<usize> = (0..cfg.groups).filter(|&g| g != planted_grp).collect();
        rng.shuffle(&mut other_groups);

        let mut block_row = Vec::with_capacity(cfg.options);
        let mut other_cursor = 0_usize;

        for j in 0..cfg.options {
            let x = spec.push_bin();
            let grp = if j == planted_opt {
                planted_grp
            } else {
                let g = other_groups.get(other_cursor).copied().unwrap_or(0);
                other_cursor = other_cursor.saturating_add(1);
                g
            };
            let w = rng.range_i64(2, 12);
            let c0 = rng.range_i64(1, 5);
            let c1 = rng.range_i64(1, 16);

            block_row.push((x, 1));
            lvl0_terms.push((x, c0));
            lvl1_terms.push((x, c1));
            if let Some(g_terms) = group_load_terms.get_mut(grp) {
                g_terms.push((x, w));
            }
            if let Some(m) = max_possible_t.get_mut(grp) {
                *m = m.saturating_add(w);
            }
            if j == planted_opt
                && let Some(pt) = planted_t.get_mut(grp)
            {
                *pt = pt.saturating_add(w);
            }
        }

        spec.push_row(block_row, super::SpecRange::Equal(1));
    }

    add_wsa_group_caps(
        rng,
        &mut spec,
        &cfg,
        group_load_terms,
        &planted_t,
        &max_possible_t,
        WsaObjectives {
            lvl0: &mut lvl0_terms,
            lvl1: &mut lvl1_terms,
        },
    );
    for terms in [lvl0_terms, lvl1_terms] {
        spec.push_level(super::SpecLevel {
            terms,
            hold: super::SpecHold::Exact,
            work_limit: None,
            drop_hold_unsettled: false,
        });
    }

    super::MultilevelInstance {
        name: cfg.name.to_owned(),
        family: "wide_sparse_assign",
        spec,
    }
}

struct WsaObjectives<'a> {
    lvl0: &'a mut Vec<(usize, i64)>,
    lvl1: &'a mut Vec<(usize, i64)>,
}

fn add_wsa_group_caps(
    rng: &mut super::SplitMix64,
    spec: &mut super::SpecModel,
    cfg: &WsaVariant,
    group_load_terms: Vec<Vec<(usize, i64)>>,
    planted_t: &[i64],
    max_possible_t: &[i64],
    objectives: WsaObjectives<'_>,
) {
    let avg_planted = (i64::try_from(cfg.blocks).unwrap_or(200) * 7
        / i64::try_from(cfg.groups).unwrap_or(10))
    .max(20);
    for (g, mut load_terms) in group_load_terms.into_iter().enumerate() {
        let p_t = planted_t.get(g).copied().unwrap_or(0);
        let m_t = max_possible_t.get(g).copied().unwrap_or(1);
        let cap_g = if p_t > 0 {
            (p_t + rng.range_i64(15, 60)).min(m_t).max(p_t)
        } else {
            avg_planted.min(m_t).max(1)
        };
        let y_g = spec.push_bin();
        let t_g = spec.push_int(0, cap_g);
        load_terms.push((t_g, -1));
        spec.push_row(load_terms, super::SpecRange::Equal(0));
        spec.push_row(vec![(t_g, 1), (y_g, -cap_g)], super::SpecRange::AtMost(0));
        objectives.lvl0.push((y_g, rng.range_i64(40, 120)));
        objectives.lvl1.push((t_g, rng.range_i64(1, 4)));
    }
}
