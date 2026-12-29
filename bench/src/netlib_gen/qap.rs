//! Pure-Rust port of Netlib `lp/generators/qap/newlp.f` for `qap8`, `qap12`, and `qap15`.

use std::fmt::Write as _;

/// Parses a `data.<m>` QAP matrix and emits the linearized LP in standard MPS format.
pub(super) fn expand(data: &str) -> String {
    let (m, dist, flow) = parse_data(data);
    let mm = m * m;
    let mtm = 2 * (m - 1);
    let mut out = String::new();
    writeln_fmt(&mut out, format_args!("NAME          NEWLP{m:02}"));
    writeln_fmt(&mut out, format_args!("ROWS"));
    writeln_fmt(&mut out, format_args!(" N  NOBJ"));
    for i in 1..=(2 * m) {
        writeln_fmt(&mut out, format_args!(" E  NX{i:02}"));
    }
    for j in 1..=mm {
        for i in 1..=mtm {
            writeln_fmt(&mut out, format_args!(" E  C{i:02}A{j:03}"));
        }
    }
    writeln_fmt(&mut out, format_args!("COLUMNS"));
    write_x_columns(&mut out, m, mtm);
    write_y_columns(&mut out, m, &dist, &flow);
    writeln_fmt(&mut out, format_args!("RHS"));
    for i in 1..=(2 * m) {
        writeln_fmt(&mut out, format_args!("    RHS       NX{i:02}      1.0"));
    }
    writeln_fmt(&mut out, format_args!("ENDATA"));
    out
}

fn parse_data(data: &str) -> (usize, Vec<Vec<i64>>, Vec<Vec<i64>>) {
    let mut lines = data.lines().map(str::trim).filter(|l| !l.is_empty());
    let first = lines.next().expect("qap: missing dimension line");
    let m: usize = first.parse().expect("qap: invalid problem dimension");
    assert!(m >= 2, "qap: dimension must be at least 2, got {m}");

    let mut ia = Vec::with_capacity(m);
    for row_idx in 0..m {
        let line = lines
            .next()
            .unwrap_or_else(|| panic!("qap: missing matrix row {}", row_idx + 1));
        let vals: Vec<i64> = line
            .split([',', ' ', '\t'])
            .filter(|t| !t.is_empty())
            .map(|t| {
                t.parse::<i64>()
                    .unwrap_or_else(|err| panic!("qap: invalid integer `{t}`: {err}"))
            })
            .collect();
        assert_eq!(
            vals.len(),
            m,
            "qap: row {} has {} entries, expected {m}",
            row_idx + 1,
            vals.len()
        );
        ia.push(vals);
    }

    let mut dist = vec![vec![0_i64; m]; m];
    let mut flow = vec![vec![0_i64; m]; m];
    for i in 0..m {
        for j in (i + 1)..m {
            let d = cell(&ia, i, j);
            set_cell(&mut dist, i, j, d);
            set_cell(&mut dist, j, i, d);
            let f = cell(&ia, j, i);
            set_cell(&mut flow, i, j, f);
            set_cell(&mut flow, j, i, f);
        }
    }
    (m, dist, flow)
}

fn write_x_columns(out: &mut String, m: usize, mtm: usize) {
    let mut k = 0_usize;
    for i in 1..=m {
        for j in 1..=m {
            k += 1;
            let mpj = m + j;
            writeln_fmt(out, format_args!("    X{k:03}      NX{i:02}      1.0"));
            writeln_fmt(out, format_args!("    X{k:03}      NX{mpj:02}      1.0"));
            for l in 1..=mtm {
                writeln_fmt(out, format_args!("    X{k:03}      C{l:02}A{k:03}  -1.0"));
            }
        }
    }
}

fn write_y_columns(out: &mut String, m: usize, dist: &[Vec<i64>], flow: &[Vec<i64>]) {
    for k in 1..=m {
        let ira = k;
        let mut ica = 0_usize;
        for l in 1..=m {
            let kl = (k - 1) * m + l;
            ica += 1;
            for i in (k + 1)..=m {
                let ihold = i - 1;
                let mut ic = 0_usize;
                for j in 1..=m {
                    if j == l {
                        continue;
                    }
                    ic += 1;
                    let it = ic + m - 1;
                    let (ij, ita) = if j < l {
                        ((i - 2) * (m - 1) + j, ica + m - 2)
                    } else {
                        ((i - 2) * (m - 1) + j - 1, ica + m - 1)
                    };
                    let kla = (i - 1) * m + j;
                    let cost = cell(flow, k - 1, i - 1) * cell(dist, l - 1, j - 1);
                    let ocoef = cost + cost;
                    writeln_fmt(
                        out,
                        format_args!("    Y{ij:03}A{kl:03}  NOBJ      {ocoef}.0"),
                    );
                    writeln_fmt(
                        out,
                        format_args!("    Y{ij:03}A{kl:03}  C{ihold:02}A{kl:03}  1.0"),
                    );
                    writeln_fmt(
                        out,
                        format_args!("    Y{ij:03}A{kl:03}  C{it:02}A{kl:03}  1.0"),
                    );
                    writeln_fmt(
                        out,
                        format_args!("    Y{ij:03}A{kl:03}  C{ira:02}A{kla:03}  1.0"),
                    );
                    writeln_fmt(
                        out,
                        format_args!("    Y{ij:03}A{kl:03}  C{ita:02}A{kla:03}  1.0"),
                    );
                }
            }
        }
    }
}

fn cell(mat: &[Vec<i64>], r: usize, c: usize) -> i64 {
    mat.get(r)
        .and_then(|row| row.get(c))
        .copied()
        .expect("qap: matrix index out of bounds")
}

fn set_cell(mat: &mut [Vec<i64>], r: usize, c: usize, val: i64) {
    let slot = mat
        .get_mut(r)
        .and_then(|row| row.get_mut(c))
        .expect("qap: matrix index out of bounds");
    *slot = val;
}

fn writeln_fmt(out: &mut String, args: std::fmt::Arguments<'_>) {
    out.write_fmt(args)
        .expect("qap: formatting MPS line failed");
    out.push('\n');
}
