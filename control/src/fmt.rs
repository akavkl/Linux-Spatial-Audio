//! Python's number and string formatting, as the Python command used them:
//! `"%g" % x` for numbers written to settings.ini and printed, and `repr(s)`
//! for inputs quoted in messages. Byte-identical files and output need both.

/// Python's `"%g" % x`: 6 significant digits, trailing zeros removed, the
/// exponent form (`1e-05`, `1.23457e+06`) below 1e-4 or from 1e6.
pub fn g(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    // Round to 6 significant digits first: the exponent after rounding picks the form.
    let sci = format!("{x:.5e}");
    let (mantissa, exp) = sci.split_once('e').expect("exponent");
    let exp: i32 = exp.parse().expect("exponent digits");
    if !(-4..6).contains(&exp) {
        let m = strip_zeros(mantissa);
        format!("{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        strip_zeros(&format!("{x:.*}", (5 - exp) as usize)).to_string()
    }
}

/// "1.50000" -> "1.5", "2.00000" -> "2", "100000" -> "100000".
fn strip_zeros(s: &str) -> &str {
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.') } else { s }
}

/// Python's `repr()` of a string.
pub fn repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g_matches_python() {
        // From Python 3: "%g" % x.
        let cases: &[(f64, &str)] = &[
            (0.0, "0"),
            (-0.0, "-0"),
            (1.0, "1"),
            (2.5, "2.5"),
            (29.7, "29.7"),
            (-30.0, "-30"),
            (110.0, "110"),
            (1e-05, "1e-05"),
            (0.0001, "0.0001"),
            (0.00012345678, "0.000123457"),
            (123456.0, "123456"),
            (1234567.0, "1.23457e+06"),
            (0.1 + 0.2, "0.3"),
            (1e16, "1e+16"),
            (99999.95, "99999.9"),
            (2.4000000000000004, "2.4"),
            (175.6, "175.6"),
            (1e21, "1e+21"),
            (-1e-300, "-1e-300"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
            (f64::NAN, "nan"),
            (5e-324, "4.94066e-324"),
            (100000.0, "100000"),
            (999999.5, "1e+06"),
            (9.9999e-05, "9.9999e-05"),
        ];
        for &(x, want) in cases {
            assert_eq!(g(x), want, "g({x:?})");
        }
    }

    #[test]
    fn repr_matches_python() {
        // From Python 3: repr(s).
        let cases: &[(&str, &str)] = &[
            ("XX", "'XX'"),
            ("it's", "\"it's\""),
            ("a\"b", "'a\"b'"),
            ("a\\b", "'a\\\\b'"),
            ("\n", "'\\n'"),
            ("tab\there", "'tab\\there'"),
            ("both'\"", "'both\\'\"'"),
            ("", "''"),
            ("\x01é", "'\\x01é'"),
        ];
        for &(s, want) in cases {
            assert_eq!(repr(s), want, "repr({s:?})");
        }
    }
}
