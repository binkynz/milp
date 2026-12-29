//! Exact fixed-field MPS numeric formatting and faithfulness verification for `emps`.

use milp_core::util::usize_to_u64;
use milp_exact::decimal::Decimal;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum NumberSign {
    Positive,
    Negative,
}

impl NumberSign {
    const fn prefix(self) -> &'static str {
        match self {
            Self::Positive => "",
            Self::Negative => "-",
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Number {
    text: String,
    exact: String,
}

impl Number {
    const WIDTH: usize = 12;

    pub(super) fn integer(sign: NumberSign, value: u64) -> Self {
        let prefix = sign.prefix();
        Self {
            text: Self::aligned(&format!("{prefix}{value}.")),
            exact: format!("{prefix}{value}"),
        }
    }

    pub(super) fn float(sign: NumberSign, high: u64, low: u64, exponent: i64) -> Self {
        let prefix = sign.prefix();
        let mut digits = Vec::new();
        if high != 0 {
            let mut rem = low;
            while rem > 1 {
                digits.push(Self::digit(rem));
                rem /= 10;
            }
            Self::push(&mut digits, high);
        } else if low != 0 {
            Self::push(&mut digits, low);
        } else {
            digits.push(b'0');
        }
        let mantissa: String = digits.iter().rev().map(|&d| char::from(d)).collect();
        let limit = if sign == NumberSign::Negative { 11 } else { 12 };

        Self {
            text: Self::aligned(&format!(
                "{prefix}{}",
                Self::printed(digits, exponent, limit)
            )),
            exact: format!("{prefix}{mantissa}e{exponent}"),
        }
    }

    pub(super) fn text(&self) -> &str {
        &self.text
    }

    pub(super) fn faithful(&self) -> bool {
        let printed: String = self.text.chars().take(15).collect();
        matches!(
            (printed.trim().parse::<Decimal>(), self.exact.parse::<Decimal>()),
            (Ok(a), Ok(b)) if a == b
        )
    }

    fn printed(mut digits: Vec<u8>, exponent: i64, limit: i128) -> String {
        let mut text = String::new();
        let length = i128::from(usize_to_u64(digits.len()));
        let exp = i128::from(exponent);
        let mut placed = length + exp;

        if exp > 0 && (placed < limit || exp < 3) {
            Self::drain(&mut digits, &mut text, u64::MAX);
            for _ in 0..exponent {
                text.push('0');
            }
            text.push('.');
            return text;
        }
        if exp <= 0 && placed >= 0 {
            let mut rem = placed;
            while rem > 0 {
                let Some(d) = digits.pop() else {
                    break;
                };
                text.push(char::from(d));
                rem -= 1;
            }
            text.push('.');
            Self::drain(&mut digits, &mut text, u64::MAX);
            return text;
        }
        if exp <= 0 && exp > -limit {
            text.push('.');
            while placed < 0 {
                text.push('0');
                placed += 1;
            }
            Self::drain(&mut digits, &mut text, u64::MAX);
            return text;
        }

        Self::printed_scientific(&mut digits, &mut text, exp, length);
        text
    }

    fn printed_scientific(digits: &mut Vec<u8>, text: &mut String, exp: i128, length: i128) {
        let mut shown = exp + length - 1;
        if shown == -10 {
            shown = -9;
        } else {
            if shown > 9 && shown <= length + 8 {
                loop {
                    Self::drain(digits, text, 1);
                    shown -= 1;
                    if shown <= 9 {
                        break;
                    }
                }
            }
            Self::drain(digits, text, 1);
        }
        text.push('.');
        Self::drain(digits, text, u64::MAX);
        text.push('E');
        if shown < 0 {
            text.push('-');
        }
        if shown != 0 {
            text.push_str(&shown.unsigned_abs().to_string());
        }
    }

    fn drain(digits: &mut Vec<u8>, text: &mut String, count: u64) {
        for _ in 0..count {
            let Some(d) = digits.pop() else {
                return;
            };
            text.push(char::from(d));
        }
    }

    fn push(digits: &mut Vec<u8>, mut value: u64) {
        loop {
            digits.push(Self::digit(value));
            if value < 10 {
                return;
            }
            value /= 10;
        }
    }

    const fn digit(value: u64) -> u8 {
        let [rem, ..] = (value % 10).to_le_bytes();
        b'0' + rem
    }

    fn aligned(text: &str) -> String {
        format!("{text:>width$}", width = Self::WIDTH)
    }
}
