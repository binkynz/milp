use proptest::prelude::*;
use proptest::sample;

use crate::generate;

const TOKENS: [&str; 38] = [
    "NAME", "OBJSENSE", "ROWS", "COLUMNS", "RHS", "RANGES", "BOUNDS", "ENDATA", "MAX", "MIN", "N",
    "E", "L", "G", "UP", "LO", "FX", "FR", "MI", "PL", "BV", "LI", "UI", "SC", "BND", "MARKER",
    "'MARKER'", "'INTORG'", "'INTEND'", "X", "R", "1", "-0.5", "1e999", "2.", "1e20", "SOS",
    "QUADOBJ",
];

fn line() -> BoxedStrategy<String> {
    (
        any::<bool>(),
        prop::collection::vec(sample::select(&TOKENS[..]), 0..=5),
    )
        .prop_map(|(data, tokens)| format!("{}{}", if data { " " } else { "" }, tokens.join(" ")))
        .boxed()
}

pub fn lines() -> BoxedStrategy<String> {
    (prop::collection::vec(line(), 0..24), any::<bool>())
        .prop_map(|(lines, end)| {
            let end = if end { "ENDATA\n" } else { "" };
            format!("{}\n{end}", lines.join("\n"))
        })
        .boxed()
}

#[derive(Clone, Debug)]
enum Edit {
    Insert(sample::Index, String),
    Overwrite(sample::Index, sample::Index, &'static str),
    Remove(sample::Index),
}

fn edit() -> BoxedStrategy<Edit> {
    prop_oneof![
        (any::<sample::Index>(), line()).prop_map(|(at, line)| Edit::Insert(at, line)),
        (
            any::<sample::Index>(),
            any::<sample::Index>(),
            sample::select(&TOKENS[..])
        )
            .prop_map(|(at, token, with)| Edit::Overwrite(at, token, with)),
        any::<sample::Index>().prop_map(Edit::Remove),
    ]
    .boxed()
}

// A written file with a few lines inserted or removed, or a token overwritten.
pub fn edited() -> BoxedStrategy<String> {
    (generate::mps(), prop::collection::vec(edit(), 1..=5))
        .prop_filter_map("the model is unwritable", |(model, edits)| {
            let mut lines: Vec<String> = model.text().ok()?.lines().map(str::to_owned).collect();
            for edit in edits {
                match edit {
                    Edit::Insert(at, line) => lines.insert(at.index(lines.len() + 1), line),
                    Edit::Overwrite(at, token, with) if !lines.is_empty() => {
                        let at = at.index(lines.len());
                        let line = lines.get(at).unwrap();
                        let mut tokens: Vec<&str> = line.split_whitespace().collect();
                        let count = tokens.len();
                        if let Some(slot) = tokens.get_mut(token.index(count.max(1))) {
                            *slot = with;
                        }
                        let lead = if line.starts_with(' ') { " " } else { "" };
                        let edited = format!("{lead}{}", tokens.join(" "));
                        *lines.get_mut(at).unwrap() = edited;
                    }
                    Edit::Remove(at) if !lines.is_empty() => {
                        lines.remove(at.index(lines.len()));
                    }
                    Edit::Overwrite(..) | Edit::Remove(_) => {}
                }
            }
            Some(lines.into_iter().map(|line| line + "\n").collect())
        })
        .boxed()
}
