//! Pure-Rust port of Netlib `lp/data/truss` (`truss.f`).

use std::fmt::Write as _;

use super::NetlibGen;

const OFFSET: usize = 10_000;
const RSMAX: f32 = 510.0;
const EPS: f32 = 1.0e-4;

struct Bar {
    cost: f32,
    entries: Vec<(usize, f32)>,
}

/// Extracts `numfrnds.dat`, `nodepos.dat`, and `loads.dat` from the `truss` shar bundle and emits
/// the resulting MPS problem matching `truss.f`.
pub(super) fn expand(shar: &str) -> String {
    let mm_text = NetlibGen::extract_shar_member(shar, "numfrnds.dat");
    let node_text = NetlibGen::extract_shar_member(shar, "nodepos.dat");
    let load_text = NetlibGen::extract_shar_member(shar, "loads.dat");

    let mm: usize = mm_text
        .split_whitespace()
        .next()
        .expect("truss: missing node count in numfrnds.dat")
        .parse()
        .expect("truss: invalid node count in numfrnds.dat");
    let m = 2 * mm;
    let total_nodes = mm + 2;

    let coords = parse_nodes(&node_text, total_nodes);
    let rhs = parse_loads(&load_text, m);
    let bars = build_bars(mm, &coords);

    let mut out = String::new();
    writeln_fmt(&mut out, format_args!("NAME          TRUSS"));
    writeln_fmt(&mut out, format_args!("ROWS"));
    for i in 1..=m {
        writeln_fmt(&mut out, format_args!(" E  ROW{:5}", i + OFFSET));
    }
    writeln_fmt(&mut out, format_args!(" N  OBJ"));
    writeln_fmt(&mut out, format_args!("COLUMNS"));
    for (idx, bar) in bars.iter().enumerate() {
        let j = idx + 1;
        let l = 2 * j - 1 + OFFSET;
        let lp1 = 2 * j + OFFSET;
        write_bar_column(&mut out, l, bar.cost, &bar.entries, 1.0_f32);
        write_bar_column(&mut out, lp1, bar.cost, &bar.entries, -1.0_f32);
    }
    writeln_fmt(&mut out, format_args!("RHS"));
    for (idx, &val) in rhs.iter().enumerate() {
        if val.abs() > 0.0_f32 {
            writeln_fmt(
                &mut out,
                format_args!("    RHS       ROW{:5}     {val:12.4}", idx + 1 + OFFSET),
            );
        }
    }
    writeln_fmt(&mut out, format_args!("ENDATA"));
    out
}

fn parse_fortran_f32(raw: &str) -> f32 {
    let normalized = raw.trim().replace(['D', 'd'], "E");
    normalized
        .parse::<f32>()
        .unwrap_or_else(|err| panic!("truss: invalid number `{raw}`: {err}"))
}

fn parse_nodes(text: &str, count: usize) -> Vec<(f32, f32)> {
    let mut coords = Vec::with_capacity(count);
    for (line_idx, line) in text.lines().enumerate().take(count) {
        let (x_str, y_str) = if let (Some(a), Some(b)) = (line.get(0..10), line.get(10..20)) {
            (a, b)
        } else {
            let mut parts = line.split_whitespace();
            let a = parts
                .next()
                .unwrap_or_else(|| panic!("truss: missing x on node line {}", line_idx + 1));
            let b = parts
                .next()
                .unwrap_or_else(|| panic!("truss: missing y on node line {}", line_idx + 1));
            (a, b)
        };
        coords.push((parse_fortran_f32(x_str), parse_fortran_f32(y_str)));
    }
    assert_eq!(
        coords.len(),
        count,
        "truss: expected {count} node lines, found {}",
        coords.len()
    );
    coords
}

fn parse_loads(text: &str, count: usize) -> Vec<f32> {
    let vals: Vec<f32> = text
        .split_whitespace()
        .take(count)
        .map(parse_fortran_f32)
        .collect();
    assert_eq!(
        vals.len(),
        count,
        "truss: expected {count} load values, found {}",
        vals.len()
    );
    vals
}

fn build_bars(mm: usize, coords: &[(f32, f32)]) -> Vec<Bar> {
    let mut bars = Vec::new();
    for i2 in 1..=coords.len() {
        let (xi, yi) = coords
            .get(i2 - 1)
            .copied()
            .expect("truss: node index out of bounds");
        let i = i2.saturating_sub(2);
        let i_free = i2 > 2;
        for j2 in (i2 + 1)..=coords.len() {
            let (xj, yj) = coords
                .get(j2 - 1)
                .copied()
                .expect("truss: node index out of bounds");
            let j = j2.saturating_sub(2);
            let j_free = j2 > 2;
            let dx = xj - xi;
            let dy = yj - yi;
            let rs = dx * dx + dy * dy;
            if rs >= RSMAX || (!i_free && !j_free) {
                continue;
            }
            let srs = rs.sqrt();
            let mut entries = Vec::with_capacity(4);
            if i_free {
                push_if_sig(&mut entries, i, (xi - xj) / srs);
                push_if_sig(&mut entries, i + mm, (yi - yj) / srs);
            }
            if j_free {
                push_if_sig(&mut entries, j, dx / srs);
                push_if_sig(&mut entries, j + mm, dy / srs);
            }
            bars.push(Bar { cost: srs, entries });
        }
    }
    bars
}

fn push_if_sig(entries: &mut Vec<(usize, f32)>, row: usize, val: f32) {
    if val.abs() > EPS {
        entries.push((row, val));
    }
}

fn write_bar_column(
    out: &mut String,
    col_id: usize,
    cost: f32,
    entries: &[(usize, f32)],
    sign: f32,
) {
    let mut rest = entries;
    if entries.len() % 2 == 1
        && let Some((first, tail)) = entries.split_first()
    {
        writeln_fmt(
            out,
            format_args!(
                "    X{col_id:5}    OBJ       {cost:12.4}   ROW{:5}  {:12.4}",
                first.0 + OFFSET,
                sign * first.1
            ),
        );
        rest = tail;
    } else {
        writeln_fmt(
            out,
            format_args!("    X{col_id:5}    OBJ       {cost:12.4}"),
        );
    }
    for pair in rest.chunks_exact(2) {
        if let [a, b] = pair {
            writeln_fmt(
                out,
                format_args!(
                    "    X{col_id:5}    ROW{:5}  {:12.4}   ROW{:5}  {:12.4}",
                    a.0 + OFFSET,
                    sign * a.1,
                    b.0 + OFFSET,
                    sign * b.1,
                ),
            );
        }
    }
}

fn writeln_fmt(out: &mut String, args: std::fmt::Arguments<'_>) {
    out.write_fmt(args)
        .expect("truss: formatting MPS line failed");
    out.push('\n');
}
