//! Pure-Rust port of Netlib `lp/data/stocfor3`'s `std2mps.f` (`NECHO = 1`, deterministic
//! equivalent).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::NetlibGen;
use crate::emps::Emps;

const ENCODE_ALPHABET: &[u8; 42] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ@#$%&*";
const ZERO_TOL: f64 = 1.0e-12;

struct CoreRow {
    kind: char,
    name: String,
    period: usize,
}

struct CoreCol {
    name: String,
    period: usize,
    entries: Vec<(usize, f64)>,
}

struct CoreLp {
    obj_row: usize,
    rows: Vec<CoreRow>,
    cols: Vec<CoreCol>,
    rhs: Vec<(usize, f64)>,
}

struct Realization {
    prob: f64,
    overrides: BTreeMap<(String, String), f64>,
}

struct Node {
    id: usize,
    period: usize,
    prob: f64,
    realization: Option<usize>,
    children: Vec<usize>,
}

/// Expands the `stocfor3` shar bundle (`core.mpc`, `time7.frs`, `stoch3.frs`) into the
/// deterministic equivalent MPS file matching `std2mps.f` with `NECHO = 1`.
pub(super) fn expand(shar: &str) -> String {
    let core_mpc = NetlibGen::extract_shar_member(shar, "core.mpc");
    let time_text = NetlibGen::extract_shar_member(shar, "time7.frs");
    let stoch_text = NetlibGen::extract_shar_member(shar, "stoch3.frs");

    let expanded_core = Emps::expand(&core_mpc);
    let periods = parse_time(&time_text);
    let core = parse_core_mps(&expanded_core, &periods);
    let blocks = parse_stoch(&stoch_text, periods.len());
    let tree = build_tree(periods.len(), &blocks);

    emit_mps(&core, &blocks, &tree)
}

fn parse_time(text: &str) -> Vec<(String, String)> {
    let mut in_periods = false;
    let mut starts = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('*') {
            continue;
        }
        if !line.starts_with(' ') && !line.starts_with('\t') {
            let head = trimmed.split_whitespace().next().unwrap_or("");
            in_periods = head == "PERIODS";
            continue;
        }
        if in_periods {
            let mut parts = trimmed.split_whitespace();
            let col = parts.next().expect("stocfor3: missing period column name");
            let row = parts.next().expect("stocfor3: missing period row name");
            starts.push((col.to_owned(), row.to_owned()));
        }
    }
    assert!(!starts.is_empty(), "stocfor3: no periods in time file");
    starts
}

fn parse_core_mps(mps: &str, periods: &[(String, String)]) -> CoreLp {
    let (raw_rows, raw_cols, raw_rhs) = read_mps_sections(mps);
    let row_starts: Vec<usize> = periods
        .iter()
        .map(|(_, rname)| {
            raw_rows
                .iter()
                .position(|(_, name)| name == rname)
                .unwrap_or_else(|| panic!("stocfor3: period row `{rname}` missing from core"))
        })
        .collect();
    let col_starts: Vec<usize> = periods
        .iter()
        .map(|(cname, _)| {
            raw_cols
                .iter()
                .position(|(name, _)| name == cname)
                .unwrap_or_else(|| panic!("stocfor3: period column `{cname}` missing from core"))
        })
        .collect();

    let obj_row = raw_rows
        .iter()
        .position(|(kind, _)| *kind == 'N')
        .expect("stocfor3: core MPS has no objective row");

    let rows: Vec<CoreRow> = raw_rows
        .into_iter()
        .enumerate()
        .map(|(idx, (kind, name))| CoreRow {
            kind,
            name,
            period: period_of(idx, &row_starts),
        })
        .collect();

    let row_index: BTreeMap<String, usize> = rows
        .iter()
        .enumerate()
        .map(|(idx, r)| (r.name.clone(), idx))
        .collect();

    let cols: Vec<CoreCol> = raw_cols
        .into_iter()
        .enumerate()
        .map(|(idx, (name, raw_entries))| {
            let entries = raw_entries
                .into_iter()
                .map(|(rname, val)| {
                    let ridx = *row_index
                        .get(&rname)
                        .unwrap_or_else(|| panic!("stocfor3: unknown row `{rname}` in core"));
                    (ridx, val)
                })
                .collect();
            CoreCol {
                name,
                period: period_of(idx, &col_starts),
                entries,
            }
        })
        .collect();

    let rhs = raw_rhs
        .into_iter()
        .map(|(rname, val)| {
            let ridx = *row_index
                .get(&rname)
                .unwrap_or_else(|| panic!("stocfor3: unknown RHS row `{rname}` in core"));
            (ridx, val)
        })
        .collect();

    CoreLp {
        obj_row,
        rows,
        cols,
        rhs,
    }
}

fn period_of(idx: usize, starts: &[usize]) -> usize {
    let mut period = 0_usize;
    for (p, &start) in starts.iter().enumerate() {
        if idx >= start {
            period = p;
        }
    }
    period
}

type RawRows = Vec<(char, String)>;
type RawCols = Vec<(String, Vec<(String, f64)>)>;
type RawRhs = Vec<(String, f64)>;

fn read_mps_sections(mps: &str) -> (RawRows, RawCols, RawRhs) {
    let mut section = "";
    let mut rows = Vec::new();
    let mut cols: RawCols = Vec::new();
    let mut col_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut rhs = Vec::new();
    for line in mps.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('*') {
            continue;
        }
        if !line.starts_with(' ') && !line.starts_with('\t') {
            section = trimmed.split_whitespace().next().unwrap_or("");
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        match section {
            "ROWS" => {
                if let [kind, name, ..] = tokens.as_slice() {
                    let ch = kind.chars().next().expect("stocfor3: empty row type");
                    rows.push((ch, (*name).to_owned()));
                }
            }
            "COLUMNS" => push_col_tokens(&tokens, &mut cols, &mut col_map),
            "RHS" => push_rhs_tokens(&tokens, &mut rhs),
            _ => {}
        }
    }
    (rows, cols, rhs)
}

fn push_col_tokens(tokens: &[&str], cols: &mut RawCols, col_map: &mut BTreeMap<String, usize>) {
    let Some((&col_name, rest)) = tokens.split_first() else {
        return;
    };
    let idx = if let Some(&existing) = col_map.get(col_name) {
        existing
    } else {
        let next = cols.len();
        cols.push((col_name.to_owned(), Vec::new()));
        let _ = col_map.insert(col_name.to_owned(), next);
        next
    };
    let target = cols.get_mut(idx).expect("stocfor3: valid column index");
    for pair in rest.chunks_exact(2) {
        if let [rname, val_str] = pair {
            let val: f64 = val_str
                .parse()
                .unwrap_or_else(|err| panic!("stocfor3: bad float `{val_str}`: {err}"));
            target.1.push(((*rname).to_owned(), val));
        }
    }
}

fn push_rhs_tokens(tokens: &[&str], rhs: &mut RawRhs) {
    let Some((_, rest)) = tokens.split_first() else {
        return;
    };
    for pair in rest.chunks_exact(2) {
        if let [rname, val_str] = pair {
            let val: f64 = val_str
                .parse()
                .unwrap_or_else(|err| panic!("stocfor3: bad RHS float `{val_str}`: {err}"));
            rhs.push(((*rname).to_owned(), val));
        }
    }
}

fn parse_stoch(text: &str, num_periods: usize) -> Vec<Vec<Realization>> {
    let mut blocks: Vec<Vec<Realization>> = (0..num_periods).map(|_| Vec::new()).collect();
    let mut current: Option<(usize, Realization)> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('*') {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        let Some(&head) = tokens.first() else {
            continue;
        };
        if matches!(head, "STOCH" | "BLOCKS" | "ENDATA") {
            continue;
        }
        if head == "BL" {
            if let Some((period, real)) = current.take() {
                blocks
                    .get_mut(period)
                    .expect("stocfor3: valid stoch period")
                    .push(real);
            }
            let period_tok = tokens
                .get(2)
                .copied()
                .expect("stocfor3: missing BL period token");
            let prob_tok = tokens
                .get(3)
                .copied()
                .expect("stocfor3: missing BL probability token");
            let period_num: usize = period_tok
                .strip_prefix("PERIOD")
                .expect("stocfor3: expected PERIOD<n> token")
                .parse()
                .expect("stocfor3: invalid period number");
            let prob: f64 = prob_tok
                .parse()
                .unwrap_or_else(|err| panic!("stocfor3: invalid probability `{prob_tok}`: {err}"));
            current = Some((
                period_num - 1,
                Realization {
                    prob,
                    overrides: BTreeMap::new(),
                },
            ));
        } else if let Some((_, real)) = current.as_mut()
            && let Some((&cname, rest)) = tokens.split_first()
        {
            for pair in rest.chunks_exact(2) {
                if let [rname, val_str] = pair {
                    let val: f64 = val_str.parse().unwrap_or_else(|err| {
                        panic!("stocfor3: bad stoch float `{val_str}`: {err}")
                    });
                    let _ = real
                        .overrides
                        .insert((cname.to_owned(), (*rname).to_owned()), val);
                }
            }
        }
    }
    if let Some((period, real)) = current {
        blocks
            .get_mut(period)
            .expect("stocfor3: valid stoch period")
            .push(real);
    }
    blocks
}

fn build_tree(num_periods: usize, blocks: &[Vec<Realization>]) -> Vec<Node> {
    let mut nodes = vec![Node {
        id: 1,
        period: 0,
        prob: 1.0,
        realization: None,
        children: Vec::new(),
    }];
    let mut frontier = vec![0_usize];
    for (period, reals) in blocks.iter().enumerate().take(num_periods).skip(1) {
        let mut next_frontier = Vec::new();
        for parent_idx in frontier {
            let parent_prob = nodes
                .get(parent_idx)
                .expect("stocfor3: valid parent node")
                .prob;
            let mut child_ids = Vec::with_capacity(reals.len());
            for (r_idx, real) in reals.iter().enumerate() {
                let idx = nodes.len();
                nodes.push(Node {
                    id: idx + 1,
                    period,
                    prob: parent_prob * real.prob,
                    realization: Some(r_idx),
                    children: Vec::new(),
                });
                child_ids.push(idx);
                next_frontier.push(idx);
            }
            nodes
                .get_mut(parent_idx)
                .expect("stocfor3: valid parent node")
                .children = child_ids;
        }
        frontier = next_frontier;
    }
    nodes
}

fn encode_node(id: usize) -> [char; 2] {
    let zero_based = id.checked_sub(1).expect("stocfor3: node id is 1-based");
    let hi = zero_based / ENCODE_ALPHABET.len();
    let lo = zero_based % ENCODE_ALPHABET.len();
    let c1 = ENCODE_ALPHABET
        .get(hi)
        .copied()
        .expect("stocfor3: node id exceeds two-char encoding");
    let c2 = ENCODE_ALPHABET
        .get(lo)
        .copied()
        .expect("stocfor3: node id remainder in range");
    [char::from(c1), char::from(c2)]
}

fn prefix6(name: &str) -> String {
    let mut out: String = name.chars().take(6).collect();
    while out.len() < 6 {
        out.push(' ');
    }
    out
}

fn emit_mps(core: &CoreLp, blocks: &[Vec<Realization>], tree: &[Node]) -> String {
    let mut out = String::new();
    let obj_name = &core
        .rows
        .get(core.obj_row)
        .expect("stocfor3: valid objective row")
        .name;
    let row_prefixes: Vec<String> = core.rows.iter().map(|r| prefix6(&r.name)).collect();
    let col_prefixes: Vec<String> = core.cols.iter().map(|c| prefix6(&c.name)).collect();

    writeln_fmt(&mut out, format_args!("NAME          STOCFOR3"));
    writeln_fmt(&mut out, format_args!("ROWS"));
    writeln_fmt(&mut out, format_args!(" N  {obj_name:<8}"));
    for node in tree {
        let [c1, c2] = encode_node(node.id);
        for (ridx, row) in core.rows.iter().enumerate() {
            if ridx != core.obj_row && row.period == node.period {
                let rp = row_prefixes.get(ridx).expect("stocfor3: row prefix");
                writeln_fmt(&mut out, format_args!(" {}  {rp}{c1}{c2}", row.kind));
            }
        }
    }

    writeln_fmt(&mut out, format_args!("COLUMNS"));
    for node in tree {
        emit_node_columns(
            &mut out,
            core,
            blocks,
            tree,
            node,
            obj_name,
            &row_prefixes,
            &col_prefixes,
        );
    }

    writeln_fmt(&mut out, format_args!("RHS"));
    for node in tree {
        let [c1, c2] = encode_node(node.id);
        for &(ridx, val) in &core.rhs {
            let row = core.rows.get(ridx).expect("stocfor3: rhs row");
            if row.period == node.period && val.abs() >= ZERO_TOL {
                let rp = row_prefixes.get(ridx).expect("stocfor3: rhs row prefix");
                let num = fmt_obj_or_rhs(val);
                writeln_fmt(&mut out, format_args!("    RHS       {rp}{c1}{c2}  {num}"));
            }
        }
    }
    writeln_fmt(&mut out, format_args!("ENDATA"));
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "direct immutable emission context without allocating a temporary wrapper struct"
)]
fn emit_node_columns(
    out: &mut String,
    core: &CoreLp,
    blocks: &[Vec<Realization>],
    tree: &[Node],
    node: &Node,
    obj_name: &str,
    row_prefixes: &[String],
    col_prefixes: &[String],
) {
    let [nc1, nc2] = encode_node(node.id);
    for (cidx, col) in core.cols.iter().enumerate() {
        if col.period != node.period {
            continue;
        }
        let cp = col_prefixes.get(cidx).expect("stocfor3: col prefix");
        for &(ridx, val) in &col.entries {
            let row = core.rows.get(ridx).expect("stocfor3: entry row");
            if ridx == core.obj_row {
                let yt = val * node.prob;
                if yt.abs() >= ZERO_TOL {
                    let num = fmt_obj_or_rhs(yt);
                    writeln_fmt(
                        out,
                        format_args!("    {cp}{nc1}{nc2}  {obj_name:<8}  {num}"),
                    );
                }
            } else if row.period == node.period && val.abs() >= ZERO_TOL {
                let rp = row_prefixes.get(ridx).expect("stocfor3: row prefix");
                writeln_fmt(
                    out,
                    format_args!("    {cp}{nc1}{nc2}  {rp}{nc1}{nc2}  {val:.7}"),
                );
            }
        }
        for &child_idx in &node.children {
            let child = tree.get(child_idx).expect("stocfor3: child node");
            let [cc1, cc2] = encode_node(child.id);
            let overrides = child.realization.and_then(|ri| {
                blocks
                    .get(child.period)
                    .and_then(|list| list.get(ri))
                    .map(|r| &r.overrides)
            });
            for &(ridx, base_val) in &col.entries {
                let row = core.rows.get(ridx).expect("stocfor3: child entry row");
                if ridx == core.obj_row || row.period != child.period {
                    continue;
                }
                let val = overrides
                    .and_then(|map| map.get(&(col.name.clone(), row.name.clone())))
                    .copied()
                    .unwrap_or(base_val);
                if val.abs() >= ZERO_TOL {
                    let rp = row_prefixes.get(ridx).expect("stocfor3: child row prefix");
                    writeln_fmt(
                        out,
                        format_args!("    {cp}{nc1}{nc2}  {rp}{cc1}{cc2}  {val:.7}"),
                    );
                }
            }
        }
    }
}

fn fmt_obj_or_rhs(val: f64) -> String {
    let abs = val.abs();
    if !(1.0e-8..1.0e10).contains(&abs) {
        format!("{val:.5e}")
    } else if abs < 1.0e-4 {
        format!("{val:.6e}")
    } else if abs < 1.0e-1 {
        format!("{val:.10}")
    } else {
        // Match Fortran G16.10: 10 significant digits.
        let exp = abs.log10().floor();
        let frac_digits = if exp < 0.0 {
            10_usize
        } else {
            let int_digits = format!("{:.0}", abs.trunc()).len();
            10_usize.saturating_sub(int_digits)
        };
        format!("{val:.frac_digits$}")
    }
}

fn writeln_fmt(out: &mut String, args: std::fmt::Arguments<'_>) {
    out.write_fmt(args)
        .expect("stocfor3: formatting MPS line failed");
    out.push('\n');
}
