//! Fixed-column card lexers for MPS `ROWS`, `COLUMNS`, `RHS`, `RANGES`, `BOUNDS`,
//! `INDICATORS`, and `SOS` sections.

use milp_exact::decimal;

use crate::mps;

pub fn fixed_row(number: usize, line: &str) -> Result<(mps::Kind, &str), mps::Error> {
    let malformed = |reason| mps::Error::Malformed {
        line: number,
        reason,
    };
    let bytes = line.as_bytes();
    if !super::is_blank(bytes, 0, 1)
        || !super::is_blank(bytes, 3, 4)
        || !super::is_blank(bytes, 12, bytes.len())
        || !bytes.is_ascii()
    {
        return Err(malformed("a row needs a type and a name"));
    }

    let kind_token = super::fixed_field(line, bytes, 1, 3);
    if kind_token.is_empty() {
        return Err(malformed("a row needs a type and a name"));
    }
    let kind = mps::Kind::parse(kind_token).ok_or_else(|| malformed("unknown row type"))?;
    let name = super::fixed_field(line, bytes, 4, 12);
    if name.is_empty() {
        return Err(malformed("a row needs a type and a name"));
    }

    Ok((kind, name))
}

pub fn fixed_column<'a>(
    number: usize,
    line: &'a str,
    rows: &super::name_map::NameMap<'a>,
    out: &mut Vec<mps::Entry>,
) -> Result<super::ColumnCard<'a>, mps::Error> {
    let malformed = |reason| mps::Error::Malformed {
        line: number,
        reason,
    };
    let bytes = line.as_bytes();
    if !super::has_card_separators(bytes) || !bytes.is_ascii() {
        return Err(malformed("a column line needs row and value pairs"));
    }

    let name = super::fixed_field(line, bytes, 4, 12);
    if name.is_empty() {
        return Err(malformed("empty column line"));
    }
    let row1 = super::fixed_field(line, bytes, 14, 22);
    let val1 = super::fixed_field(line, bytes, 24, 36);
    let row2 = super::fixed_field(line, bytes, 39, 47);
    let val2 = super::fixed_field(line, bytes, 49, 61);

    if row1 == "'MARKER'" {
        if val1.is_empty() && !row2.is_empty() && val2.is_empty() {
            return super::marker(number, row2).map(super::ColumnCard::Marker);
        }
        if !val1.is_empty() && row2.is_empty() && val2.is_empty() {
            if let Ok(kind) = super::marker(number, val1) {
                return Ok(super::ColumnCard::Marker(kind));
            }
            if val1.starts_with('\'') {
                return Err(malformed("unknown marker"));
            }
        }
    }

    super::pairs(number, rows, (row1, val1), (row2, val2), out, || {
        malformed("a column line needs row and value pairs")
    })?;
    Ok(super::ColumnCard::Entries { column: name })
}

pub fn fixed_entries<'a>(
    number: usize,
    line: &'a str,
    rows: &super::name_map::NameMap<'a>,
    out: &mut Vec<mps::Entry>,
) -> Result<&'a str, mps::Error> {
    let malformed = || mps::Error::Malformed {
        line: number,
        reason: "a value is missing its row",
    };
    let bytes = line.as_bytes();
    if !super::has_card_separators(bytes) || !bytes.is_ascii() {
        return Err(malformed());
    }

    let name = super::fixed_field(line, bytes, 4, 12);
    let row1 = super::fixed_field(line, bytes, 14, 22);
    let val1 = super::fixed_field(line, bytes, 24, 36);
    let row2 = super::fixed_field(line, bytes, 39, 47);
    let val2 = super::fixed_field(line, bytes, 49, 61);
    super::pairs(number, rows, (row1, val1), (row2, val2), out, malformed)?;
    Ok(name)
}

pub fn fixed_bound<'a>(
    number: usize,
    line: &'a str,
    columns: &super::name_map::NameMap<'a>,
) -> Result<(Option<&'a str>, mps::Bound), mps::Error> {
    let malformed = |reason| mps::Error::Malformed {
        line: number,
        reason,
    };
    let bytes = line.as_bytes();
    if !super::is_blank(bytes, 0, 1)
        || !super::is_blank(bytes, 3, 4)
        || !super::is_blank(bytes, 12, 14)
        || !super::is_blank(bytes, 22, 24)
        || !super::is_blank(bytes, 36, bytes.len())
        || !bytes.is_ascii()
    {
        return Err(malformed("wrong number of fields in a bound"));
    }

    let kind_token = super::fixed_field(line, bytes, 1, 3);
    if kind_token.is_empty() {
        return Err(malformed("empty bound line"));
    }
    if mps::Limit::refused(kind_token) {
        return Err(mps::Error::Unsupported {
            line: number,
            section: format!("BOUNDS {kind_token}"),
        });
    }
    let kind = mps::Limit::parse(kind_token).ok_or_else(|| malformed("unknown bound type"))?;
    let set_name = super::fixed_field(line, bytes, 4, 12);
    let col_field = super::fixed_field(line, bytes, 14, 22);
    let val_field = super::fixed_field(line, bytes, 24, 36);

    let (bound_set_name, column_name, value) = if col_field.is_empty() {
        if kind == mps::Limit::Binary && !set_name.is_empty() && val_field.is_empty() {
            (None, set_name, None)
        } else {
            return Err(malformed("wrong number of fields in a bound"));
        }
    } else {
        match (kind.valued(), val_field.is_empty()) {
            (true, true) => return Err(malformed("wrong number of fields in a bound")),
            (true, false) => (Some(set_name), col_field, Some(val_field)),
            (false, true) => (Some(set_name), col_field, None),
            (false, false) if kind == mps::Limit::Binary => {
                (Some(set_name), col_field, Some(val_field))
            }
            (false, false) => {
                super::parse_decimal(val_field)?;
                (Some(set_name), col_field, None)
            }
        }
    };

    let column = *columns
        .get(column_name)
        .ok_or_else(|| mps::Error::UnknownName {
            line: number,
            name: column_name.to_owned(),
        })?;

    Ok((
        bound_set_name,
        mps::Bound {
            column,
            kind,
            value: value.map(super::parse_decimal).transpose()?,
        },
    ))
}

pub fn fixed_indicator<'a>(
    number: usize,
    line: &'a str,
    rows: &super::name_map::NameMap<'a>,
    columns: &super::name_map::NameMap<'a>,
) -> Result<mps::Indicator, mps::Error> {
    let malformed = |reason| mps::Error::Malformed {
        line: number,
        reason,
    };
    let bytes = line.as_bytes();
    if !super::is_blank(bytes, 0, 1)
        || !super::is_blank(bytes, 3, 4)
        || !super::is_blank(bytes, 12, 14)
        || !super::is_blank(bytes, 22, 24)
        || !super::is_blank(bytes, 36, bytes.len())
        || !bytes.is_ascii()
    {
        return Err(malformed("wrong number of fields in an indicator"));
    }

    let kind_token = super::fixed_field(line, bytes, 1, 3);
    if kind_token.is_empty() {
        return Err(malformed("empty indicator line"));
    }
    if kind_token != "IF" {
        return Err(malformed("unknown indicator type"));
    }

    let row_name = super::fixed_field(line, bytes, 4, 12);
    let col_name = super::fixed_field(line, bytes, 14, 22);
    let val_field = super::fixed_field(line, bytes, 24, 36);
    if row_name.is_empty() || col_name.is_empty() || val_field.is_empty() {
        return Err(malformed("wrong number of fields in an indicator"));
    }

    let row = *rows.get(row_name).ok_or_else(|| mps::Error::UnknownName {
        line: number,
        name: row_name.to_owned(),
    })?;
    let column = *columns
        .get(col_name)
        .ok_or_else(|| mps::Error::UnknownName {
            line: number,
            name: col_name.to_owned(),
        })?;
    let val = super::parse_decimal(val_field)?;
    let active_on = super::parse_trigger(number, &val)?;

    Ok(mps::Indicator {
        row,
        column,
        active_on,
    })
}

pub fn fixed_sos_resolved<'a>(
    number: usize,
    line: &'a str,
    columns: &super::name_map::NameMap<'a>,
) -> Result<super::ResolvedSosCard<'a>, mps::Error> {
    match fixed_sos(number, line)? {
        super::SosCard::Set {
            kind,
            name,
            priority,
        } => Ok(super::ResolvedSosCard::Set {
            kind,
            name,
            priority,
        }),
        super::SosCard::Member { column, weight } => {
            let col_idx = *columns.get(column).ok_or_else(|| mps::Error::UnknownName {
                line: number,
                name: column.to_owned(),
            })?;
            Ok(super::ResolvedSosCard::Member {
                column: col_idx,
                weight,
            })
        }
    }
}

fn fixed_sos<'a>(number: usize, line: &'a str) -> Result<super::SosCard<'a>, mps::Error> {
    let malformed = |reason| mps::Error::Malformed {
        line: number,
        reason,
    };
    let bytes = line.as_bytes();
    if !super::is_blank(bytes, 0, 1) || !super::is_blank(bytes, 3, 4) || !bytes.is_ascii() {
        return Err(malformed("wrong field layout in SOS line"));
    }

    let kind_token = super::fixed_field(line, bytes, 1, 3);
    if !kind_token.is_empty() {
        let kind = mps::SosKind::parse(kind_token).ok_or_else(|| malformed("unknown SOS type"))?;
        if !super::is_blank(bytes, 12, 14) {
            return Err(malformed("wrong field layout in SOS header"));
        }
        let name = super::fixed_field(line, bytes, 4, 12);
        let priority = fixed_optional_decimal(number, line, bytes)?;

        return Ok(super::SosCard::Set {
            kind,
            name,
            priority,
        });
    }

    if !super::is_blank(bytes, 0, 4) || !super::is_blank(bytes, 12, 14) {
        return Err(malformed("wrong field layout in SOS member"));
    }
    let column = super::fixed_field(line, bytes, 4, 12);
    if column.is_empty() {
        return Err(malformed("empty SOS member line"));
    }
    let weight = fixed_optional_decimal(number, line, bytes)?;

    Ok(super::SosCard::Member { column, weight })
}

fn fixed_optional_decimal(
    number: usize,
    line: &str,
    bytes: &[u8],
) -> Result<Option<decimal::Decimal>, mps::Error> {
    let malformed = || mps::Error::Malformed {
        line: number,
        reason: "unexpected fields in SOS line",
    };
    if !super::is_blank(bytes, 14, 22) {
        if !super::is_blank(bytes, 22, bytes.len()) {
            return Err(malformed());
        }
        return Ok(Some(super::parse_decimal(super::fixed_field(
            line, bytes, 14, 22,
        ))?));
    }
    if !super::is_blank(bytes, 24, 36) {
        if !super::is_blank(bytes, 22, 24) || !super::is_blank(bytes, 36, bytes.len()) {
            return Err(malformed());
        }
        return Ok(Some(super::parse_decimal(super::fixed_field(
            line, bytes, 24, 36,
        ))?));
    }
    if !super::is_blank(bytes, 14, bytes.len()) {
        return Err(malformed());
    }

    Ok(None)
}
