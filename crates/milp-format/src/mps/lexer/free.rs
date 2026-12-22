//! Free-format token lexers for MPS `BOUNDS`, `INDICATORS`, and `SOS` sections.

use crate::mps;

pub fn free_bound<'a>(
    number: usize,
    tokens: &[&'a str],
    columns: &super::name_map::NameMap<'a>,
) -> Result<(Option<&'a str>, mps::Bound), mps::Error> {
    let [kind, rest @ ..] = tokens else {
        return Err(mps::Error::Malformed {
            line: number,
            reason: "empty bound line",
        });
    };
    if mps::Limit::refused(kind) {
        return Err(mps::Error::Unsupported {
            line: number,
            section: format!("BOUNDS {kind}"),
        });
    }
    let kind = mps::Limit::parse(kind).ok_or(mps::Error::Malformed {
        line: number,
        reason: "unknown bound type",
    })?;
    let (set_name, column, value) = match (kind.valued(), rest) {
        (true, [set_name, column, value]) => (Some(*set_name), *column, Some(*value)),
        (true, [column, value]) => (None, *column, Some(*value)),
        (false, [set_name, column]) if kind != mps::Limit::Binary => {
            (Some(*set_name), *column, None)
        }
        (false, [column]) if kind != mps::Limit::Binary => (None, *column, None),
        // The format ignores a value field on FR, MI and PL. It must still be a number, and it
        // is dropped, so the model keeps no value on those kinds and writes back without it.
        (false, [set_name, column, value]) if kind != mps::Limit::Binary => {
            super::parse_decimal(value)?;
            (Some(*set_name), *column, None)
        }
        (false, [set_name, column, value]) if kind == mps::Limit::Binary => {
            (Some(*set_name), *column, Some(*value))
        }
        (false, [first, second]) if kind == mps::Limit::Binary => {
            if columns.contains_key(first) && super::parse_decimal(second).is_ok() {
                (None, *first, Some(*second))
            } else {
                (Some(*first), *second, None)
            }
        }
        (false, [column]) => (None, *column, None),
        _ => {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "wrong number of fields in a bound",
            });
        }
    };
    let column = *columns.get(column).ok_or_else(|| mps::Error::UnknownName {
        line: number,
        name: column.to_owned(),
    })?;

    Ok((
        set_name,
        mps::Bound {
            column,
            kind,
            value: value.map(super::parse_decimal).transpose()?,
        },
    ))
}

pub fn free_indicator<'a>(
    number: usize,
    tokens: &[&'a str],
    rows: &super::name_map::NameMap<'a>,
    columns: &super::name_map::NameMap<'a>,
) -> Result<mps::Indicator, mps::Error> {
    let [kind, row_name, col_name, trigger_tok] = tokens else {
        return Err(mps::Error::Malformed {
            line: number,
            reason: "wrong number of fields in an indicator",
        });
    };
    if *kind != "IF" {
        return Err(mps::Error::Malformed {
            line: number,
            reason: "unknown indicator type",
        });
    }
    let row = *rows.get(row_name).ok_or_else(|| mps::Error::UnknownName {
        line: number,
        name: (*row_name).to_owned(),
    })?;
    let column = *columns
        .get(col_name)
        .ok_or_else(|| mps::Error::UnknownName {
            line: number,
            name: (*col_name).to_owned(),
        })?;
    let val = super::parse_decimal(trigger_tok)?;
    let active_on = super::parse_trigger(number, &val)?;

    Ok(mps::Indicator {
        row,
        column,
        active_on,
    })
}

pub fn free_sos<'a>(
    number: usize,
    line: &'a str,
    tokens: &[&'a str],
    has_active_sos: bool,
    columns: &super::name_map::NameMap<'a>,
) -> Result<super::ResolvedSosCard<'a>, mps::Error> {
    let bytes = line.as_bytes();
    let starts_col1 =
        bytes.first() == Some(&b' ') && bytes.get(1).is_some_and(|&b| !b.is_ascii_whitespace());
    let head = tokens.first().copied().unwrap_or("");
    let is_header = (head == "S1" || head == "S2")
        && (starts_col1
            || !has_active_sos
            || !columns.contains_key(head)
            || (tokens.len() >= 2
                && !(tokens.len() == 2
                    && tokens
                        .get(1)
                        .is_some_and(|w| super::parse_decimal(w).is_ok()))));

    if is_header {
        let kind = mps::SosKind::parse(head).ok_or(mps::Error::Malformed {
            line: number,
            reason: "unknown SOS type",
        })?;
        let rest = tokens.get(1..).unwrap_or_default();
        return match rest {
            [] => Ok(super::ResolvedSosCard::Set {
                kind,
                name: "",
                priority: None,
            }),
            [field] => {
                if super::is_blank(bytes, 0, 1)
                    && super::is_blank(bytes, 3, 14)
                    && let Ok(priority) = super::parse_decimal(field)
                {
                    return Ok(super::ResolvedSosCard::Set {
                        kind,
                        name: "",
                        priority: Some(priority),
                    });
                }
                Ok(super::ResolvedSosCard::Set {
                    kind,
                    name: field,
                    priority: None,
                })
            }
            [name, priority] => Ok(super::ResolvedSosCard::Set {
                kind,
                name,
                priority: Some(super::parse_decimal(priority)?),
            }),
            _ => Err(mps::Error::Malformed {
                line: number,
                reason: "wrong number of fields in SOS header",
            }),
        };
    }

    if !has_active_sos {
        return Err(mps::Error::Malformed {
            line: number,
            reason: "SOS member before S1/S2 header",
        });
    }

    let (col_name, weight) = match tokens {
        [col] => (*col, None),
        [col, weight] => (*col, Some(super::parse_decimal(weight)?)),
        _ => {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "wrong number of fields in SOS member",
            });
        }
    };
    let column = *columns
        .get(col_name)
        .ok_or_else(|| mps::Error::UnknownName {
            line: number,
            name: col_name.to_owned(),
        })?;

    Ok(super::ResolvedSosCard::Member { column, weight })
}
