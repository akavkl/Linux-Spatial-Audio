//! Per-speaker EQ curves (v3 item 9, user 2026-12-10): EqualizerAPO's and
//! AutoEQ's text formats, the filters' formulas and a curve's response.
//! Shared by the plugin, the `spatial-audio` command and the GUI (compiled in
//! from here, as `config.rs` is), so what the GUI plots is what plays.
//!
//! - GraphicEQ: `GraphicEQ: f1 g1; f2 g2; ...` (Hz, dB); between points the
//!   gain is linear in dB over log frequency, beyond them the end gain holds
//!   (EqualizerAPO's documented behaviour).
//! - ParametricEQ: `Filter[ n]: ON <type> Fc <f> Hz [Gain <g> dB] [Q <q> |
//!   BW Oct <bw>]` lines with EqualizerAPO's documented types; each filter a
//!   biquad by the RBJ Audio EQ Cookbook (public), with AutoEQ's conventions
//!   for the types it writes. No EqualizerAPO code was read (clean room).
//! - Lines that are not curve lines are ignored, as EqualizerAPO's
//!   documentation says it does, each with a warning; `Preamp:` is read and
//!   not applied (the user chose "as written": no preamp, 2026-12-10).

use std::f64::consts::{LN_2, PI, SQRT_2};

/// Filters per ParametricEQ curve at most (the kernelizer's variants).
pub const MAX_FILTERS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Graphic,
    Parametric,
}

impl Kind {
    #[allow(dead_code)] // the status line and the command
    pub fn name(self) -> &'static str {
        match self {
            Kind::Graphic => "graphic",
            Kind::Parametric => "parametric",
        }
    }
}

/// EqualizerAPO's filter types.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Type {
    Pk,
    Lp,
    Hp,
    Lpq,
    Hpq,
    Bp,
    No,
    Ap,
    /// Shelves at their centre frequency (RBJ), slope S or Q.
    Ls,
    Hs,
    /// Shelves with Q (AutoEQ's), or with a slope in dB per octave (`LSC x dB`).
    Lsc,
    Hsc,
    /// First- and second-order shelves at their corner frequency.
    Ls6,
    Ls12,
    Hs6,
    Hs12,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Filter {
    pub ty: Type,
    pub fc: f64,
    pub gain_db: f64,
    pub q: Option<f64>,
    pub bw_oct: Option<f64>,
    /// `LSC x dB` / `HSC x dB`, or the slope of `LS` / `HS`: dB per octave.
    pub slope_db: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    pub kind: Kind,
    /// GraphicEQ: (Hz, dB), sorted by frequency.
    pub points: Vec<(f64, f64)>,
    /// ParametricEQ, at most MAX_FILTERS.
    pub filters: Vec<Filter>,
    /// Ignored lines and notes, for the status, the command and the GUI.
    pub warnings: Vec<String>,
}

impl Curve {
    /// Nothing that plays.
    #[allow(dead_code)] // the command and the GUI
    pub fn is_empty(&self) -> bool {
        match self.kind {
            Kind::Graphic => self.points.is_empty(),
            Kind::Parametric => self.filters.is_empty(),
        }
    }
}

/// The curve of `kind` that `text` holds.
pub fn parse(kind: Kind, text: &str) -> Curve {
    let mut c = Curve { kind, points: Vec::new(), filters: Vec::new(), warnings: Vec::new() };
    let (mut graphic_seen, mut over) = (false, false);
    // A file saved with a UTF-8 byte-order mark (it is not whitespace to `trim`).
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("preamp:") {
            c.warnings.push(format!("Preamp {} is not applied (the EQ plays as written)", line["preamp:".len()..].trim()));
        } else if lower.starts_with("graphiceq:") {
            if kind != Kind::Graphic {
                c.warnings.push(format!("ignored (a GraphicEQ line in a ParametricEQ curve): {}", short(line)));
            } else if graphic_seen {
                c.warnings.push(format!("ignored (a second GraphicEQ line): {}", short(line)));
            } else {
                graphic_seen = true;
                for item in line["graphiceq:".len()..].split(';').map(str::trim).filter(|x| !x.is_empty()) {
                    let mut it = item.split_whitespace();
                    match (it.next().map(number), it.next().map(number), it.next()) {
                        (Some(Ok(f)), Some(Ok(g)), None) if f > 0.0 => c.points.push((f, g)),
                        _ => c.warnings.push(format!("ignored GraphicEQ point {item:?}")),
                    }
                }
            }
        } else if let Some(rest) = filter_line(line) {
            if kind != Kind::Parametric {
                c.warnings.push(format!("ignored (a ParametricEQ line in a GraphicEQ curve): {}", short(line)));
                continue;
            }
            match parse_filter(rest) {
                Ok(Some(f)) if c.filters.len() < MAX_FILTERS => c.filters.push(f),
                Ok(Some(_)) => {
                    if !over {
                        over = true;
                        c.warnings.push(format!("ignored the filters after the first {MAX_FILTERS}"));
                    }
                }
                Ok(None) => {} // OFF, or ON None: an unused slot
                Err(why) => c.warnings.push(format!("ignored ({why}): {}", short(line))),
            }
        } else {
            c.warnings.push(format!("ignored: {}", short(line)));
        }
    }
    c.points.sort_by(|a, b| a.0.total_cmp(&b.0));
    c
}

fn short(line: &str) -> String {
    if line.chars().count() <= 72 { line.to_string() } else { format!("{}...", line.chars().take(69).collect::<String>()) }
}

/// A number that is finite (`inf` and `nan` parse but do not count).
fn number(s: &str) -> Result<f64, String> {
    match s.parse::<f64>() {
        Ok(x) if x.is_finite() => Ok(x),
        _ => Err(format!("{s:?} is not a finite number")),
    }
}

/// `Filter[ n]:` -> the rest of the line.
fn filter_line(line: &str) -> Option<&str> {
    if !line.to_ascii_lowercase().starts_with("filter") {
        return None;
    }
    let rest = &line["filter".len()..];
    let colon = rest.find(':')?;
    let n = rest[..colon].trim();
    if !n.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(rest[colon + 1..].trim())
}

/// `ON <type> Fc <f> Hz [Gain <g> dB] [Q <q> | BW Oct <bw>]`; None for OFF or `ON None`.
fn parse_filter(rest: &str) -> Result<Option<Filter>, String> {
    let tok: Vec<&str> = rest.split_whitespace().collect();
    let up = |k: usize| tok.get(k).map(|t| t.to_ascii_uppercase()).unwrap_or_default();
    match up(0).as_str() {
        "ON" => {}
        "OFF" => return Ok(None),
        _ => return Err("not ON or OFF".into()),
    }
    let mut ty = match up(1).as_str() {
        "NONE" => return Ok(None),
        // EqualizerAPO's reference lists PK, Modal and PEQ as one type,
        // "Peaking filter (Parametric EQ)".
        "PK" | "PEQ" | "MODAL" => Type::Pk,
        "LP" => Type::Lp,
        "HP" => Type::Hp,
        "LPQ" => Type::Lpq,
        "HPQ" => Type::Hpq,
        "BP" => Type::Bp,
        "NO" => Type::No,
        "AP" => Type::Ap,
        "LS" => Type::Ls,
        "HS" => Type::Hs,
        "LSC" => Type::Lsc,
        "HSC" => Type::Hsc,
        t => return Err(format!("unknown filter type {t:?}")),
    };
    let mut k = 2;
    let mut slope_db = None;
    // `LS 6dB` / `HS 12dB`: corner-frequency shelves; `LSC x dB` / `LSC xdB`: a slope.
    let t = up(k);
    if let Some(x) = t.strip_suffix("DB").filter(|x| !x.is_empty()) {
        match (ty, x) {
            (Type::Ls, "6") => ty = Type::Ls6,
            (Type::Ls, "12") => ty = Type::Ls12,
            (Type::Hs, "6") => ty = Type::Hs6,
            (Type::Hs, "12") => ty = Type::Hs12,
            (Type::Ls | Type::Hs | Type::Lsc | Type::Hsc, _) => slope_db = Some(number(x)?),
            _ => return Err(format!("{:?} takes no slope", tok[k])),
        }
        k += 1;
    } else if matches!(ty, Type::Ls | Type::Hs | Type::Lsc | Type::Hsc) && up(k + 1) == "DB" && number(&t).is_ok() {
        slope_db = Some(number(&t)?);
        k += 2;
    }
    let (mut fc, mut gain_db, mut q, mut bw_oct) = (None, 0.0, None, None);
    while k < tok.len() {
        let value = |k: usize| tok.get(k).ok_or_else(|| format!("no value after {:?}", tok[k - 1])).and_then(|v| number(v));
        match up(k).as_str() {
            "FC" => {
                fc = Some(value(k + 1)?);
                k += 2;
                if up(k) == "HZ" {
                    k += 1;
                }
            }
            "GAIN" => {
                gain_db = value(k + 1)?;
                k += 2;
                if up(k) == "DB" {
                    k += 1;
                }
            }
            "Q" => {
                q = Some(value(k + 1)?);
                k += 2;
            }
            "BW" => {
                k += if up(k + 1) == "OCT" { 2 } else { 1 };
                bw_oct = Some(value(k)?);
                k += 1;
            }
            // Modal's `T60 target <x> ms` (REW's room-mode filters): the decay
            // time its Q was fitted to; the peaking filter that Q gives plays.
            "T60" if ty == Type::Pk => {
                k += if up(k + 1) == "TARGET" { 2 } else { 1 };
                value(k)?;
                k += 1;
                if up(k) == "MS" {
                    k += 1;
                }
            }
            t => return Err(format!("unknown parameter {t:?}")),
        }
    }
    let fc = fc.ok_or("no Fc")?;
    if fc <= 0.0 {
        return Err("Fc at or below 0".into());
    }
    if q.is_some_and(|q| q <= 0.0) || bw_oct.is_some_and(|b| b <= 0.0) || slope_db.is_some_and(|s| s <= 0.0) {
        return Err("Q, bandwidth or slope at or below 0".into());
    }
    // A slope S = x / 12 has the cookbook's alpha only while
    // (A + 1/A)(1/S - 1) + 2 > 0 (without a Q, which takes precedence):
    // beyond, the poles sit on the unit circle and the filter never decays.
    if let (Some(x), None, Type::Ls | Type::Hs | Type::Lsc | Type::Hsc) = (slope_db, q, ty) {
        let a = 10f64.powf(gain_db / 40.0);
        if (a + 1.0 / a) * (12.0 / x - 1.0) + 2.0 <= 0.0 {
            return Err(format!("a slope of {x} dB per octave is steeper than a shelf of {gain_db} dB can be"));
        }
    }
    Ok(Some(Filter { ty, fc, gain_db, q, bw_oct, slope_db }))
}

/// The filter's biquad `[b0, b1, b2, a1, a2]` (a0 = 1) at `rate`, or None
/// when its frequency is at or above rate / 2 (it is dropped at that rate).
pub fn biquad(f: &Filter, rate: f64) -> Option<[f64; 5]> {
    if !(f.fc > 0.0 && f.fc < 0.5 * rate) {
        return None;
    }
    let w0 = 2.0 * PI * f.fc / rate;
    let (sn, cs) = w0.sin_cos();
    // RBJ: alpha from Q, from a bandwidth in octaves, else Q = 1/sqrt(2).
    let alpha = match (f.q, f.bw_oct) {
        (Some(q), _) => sn / (2.0 * q),
        (None, Some(bw)) => sn * (LN_2 / 2.0 * bw * w0 / sn).sinh(),
        _ => sn / SQRT_2,
    };
    let a = 10f64.powf(f.gain_db / 40.0);
    let [b0, b1, b2, a0, a1, a2] = match f.ty {
        Type::Pk => [1.0 + alpha * a, -2.0 * cs, 1.0 - alpha * a, 1.0 + alpha / a, -2.0 * cs, 1.0 - alpha / a],
        Type::Lp | Type::Lpq => [(1.0 - cs) / 2.0, 1.0 - cs, (1.0 - cs) / 2.0, 1.0 + alpha, -2.0 * cs, 1.0 - alpha],
        Type::Hp | Type::Hpq => [(1.0 + cs) / 2.0, -(1.0 + cs), (1.0 + cs) / 2.0, 1.0 + alpha, -2.0 * cs, 1.0 - alpha],
        Type::Bp => [alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * cs, 1.0 - alpha],
        Type::No => [1.0, -2.0 * cs, 1.0, 1.0 + alpha, -2.0 * cs, 1.0 - alpha],
        Type::Ap => [1.0 - alpha, -2.0 * cs, 1.0 + alpha, 1.0 + alpha, -2.0 * cs, 1.0 - alpha],
        Type::Ls | Type::Hs | Type::Lsc | Type::Hsc => {
            // RBJ shelves at their centre frequency: Q, else a slope S (dB per
            // octave / 12; S = 1 when none is given).
            let al = match (f.q, f.slope_db) {
                (Some(q), _) => sn / (2.0 * q),
                (None, sd) => {
                    let s = sd.unwrap_or(12.0) / 12.0;
                    sn / 2.0 * ((a + 1.0 / a) * (1.0 / s - 1.0) + 2.0).max(0.0).sqrt()
                }
            };
            let sq = 2.0 * a.sqrt() * al;
            if matches!(f.ty, Type::Ls | Type::Lsc) {
                [
                    a * ((a + 1.0) - (a - 1.0) * cs + sq),
                    2.0 * a * ((a - 1.0) - (a + 1.0) * cs),
                    a * ((a + 1.0) - (a - 1.0) * cs - sq),
                    (a + 1.0) + (a - 1.0) * cs + sq,
                    -2.0 * ((a - 1.0) + (a + 1.0) * cs),
                    (a + 1.0) + (a - 1.0) * cs - sq,
                ]
            } else {
                [
                    a * ((a + 1.0) + (a - 1.0) * cs + sq),
                    -2.0 * a * ((a - 1.0) + (a + 1.0) * cs),
                    a * ((a + 1.0) + (a - 1.0) * cs - sq),
                    (a + 1.0) - (a - 1.0) * cs + sq,
                    2.0 * ((a - 1.0) - (a + 1.0) * cs),
                    (a + 1.0) - (a - 1.0) * cs - sq,
                ]
            }
        }
        Type::Ls6 | Type::Hs6 | Type::Ls12 | Type::Hs12 => {
            // Shelves at their corner frequency: the analog prototypes (the
            // corner at the poles, plateau amplitude G) by the bilinear
            // transform prewarped at fc. Low, first order (s + G) / (s + 1);
            // second order (s^2 + sqrt(2G) s + G) / (s^2 + sqrt(2) s + 1); the
            // high shelves mirror them.
            let g = 10f64.powf(f.gain_db / 20.0);
            let k = (w0 / 2.0).tan();
            let (r2, r2g) = (SQRT_2 * k, (2.0 * g).sqrt() * k);
            match f.ty {
                Type::Ls6 => [1.0 + g * k, g * k - 1.0, 0.0, 1.0 + k, k - 1.0, 0.0],
                Type::Hs6 => [g + k, k - g, 0.0, 1.0 + k, k - 1.0, 0.0],
                Type::Ls12 => [1.0 + r2g + g * k * k, 2.0 * g * k * k - 2.0, 1.0 - r2g + g * k * k, 1.0 + r2 + k * k, 2.0 * k * k - 2.0, 1.0 - r2 + k * k],
                _ => [g + r2g + k * k, 2.0 * k * k - 2.0 * g, g - r2g + k * k, 1.0 + r2 + k * k, 2.0 * k * k - 2.0, 1.0 - r2 + k * k],
            }
        }
    };
    Some([b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0])
}

/// A GraphicEQ's gain at `f`.
pub fn graphic_db(points: &[(f64, f64)], f: f64) -> f64 {
    let (Some(first), Some(last)) = (points.first(), points.last()) else { return 0.0 };
    if f <= first.0 {
        return first.1;
    }
    if f >= last.0 {
        return last.1;
    }
    let i = points.partition_point(|p| p.0 <= f) - 1;
    let (p, q) = (points[i], points[i + 1]);
    if q.0 <= p.0 {
        return q.1;
    }
    p.1 + (f / p.0).ln() / (q.0 / p.0).ln() * (q.1 - p.1)
}

/// The gain of a biquad at `f`.
#[allow(dead_code)] // the GUI's plot (control) and the tests
pub fn biquad_db(c: &[f64; 5], f: f64, rate: f64) -> f64 {
    let w = 2.0 * PI * f / rate;
    let (s1, c1) = w.sin_cos();
    let (s2, c2) = (2.0 * w).sin_cos();
    let (nr, ni) = (c[0] + c[1] * c1 + c[2] * c2, -(c[1] * s1 + c[2] * s2));
    let (dr, di) = (1.0 + c[3] * c1 + c[4] * c2, -(c[3] * s1 + c[4] * s2));
    10.0 * ((nr * nr + ni * ni) / (dr * dr + di * di)).log10()
}

/// The curve's gain at `f` (a GraphicEQ's interpolation; a ParametricEQ's
/// filters at `rate`, those at or above rate / 2 left out).
#[allow(dead_code)] // the GUI's plot (control) and the tests
pub fn response_db(c: &Curve, f: f64, rate: f64) -> f64 {
    match c.kind {
        Kind::Graphic => graphic_db(&c.points, f),
        Kind::Parametric => c.filters.iter().filter_map(|x| biquad(x, rate)).map(|b| biquad_db(&b, f, rate)).sum(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATES: [f64; 4] = [44100.0, 48000.0, 96000.0, 192000.0];

    fn filter(ty: Type, fc: f64, gain_db: f64, q: Option<f64>) -> Filter {
        Filter { ty, fc, gain_db, q, bw_oct: None, slope_db: None }
    }

    /// AutoEQ's GraphicEQ.txt: one line of 127 points, 20 Hz to 19871 Hz.
    fn autoeq_graphic() -> String {
        let pts: Vec<String> = (0..127).map(|k| {
            let f = 20.0 * 1.0563f64.powi(k);
            format!("{} {:.1}", f.round(), -6.0 + 0.1 * k as f64 % 9.0)
        }).collect();
        format!("GraphicEQ: {}\n", pts.join("; "))
    }

    #[test]
    fn parses_autoeq_graphic_eq() {
        let c = parse(Kind::Graphic, &autoeq_graphic());
        assert_eq!((c.points.len(), c.warnings.len()), (127, 0), "{:?}", c.warnings);
        assert!(c.points.windows(2).all(|w| w[0].0 <= w[1].0), "sorted by frequency");
        assert_eq!(c.points[0], (20.0, -6.0));
    }

    #[test]
    fn parses_autoeq_parametric_eq() {
        let text = "Preamp: -6.2 dB\nFilter 1: ON LSC Fc 105 Hz Gain 5.8 dB Q 0.70\nFilter 2: ON PK Fc 160 Hz Gain -3.2 dB Q 0.53\n\
                    Filter 3: ON PK Fc 910 Hz Gain 2.4 dB Q 1.42\nFilter 4: ON PK Fc 2100 Hz Gain -4.1 dB Q 2.09\nFilter 5: ON PK Fc 3700 Hz Gain 3.0 dB Q 3.11\n\
                    Filter 6: ON PK Fc 5500 Hz Gain -2.2 dB Q 4.20\nFilter 7: ON PK Fc 7200 Hz Gain 1.9 dB Q 5.00\nFilter 8: ON PK Fc 8800 Hz Gain -1.1 dB Q 2.50\n\
                    Filter 9: ON PK Fc 12000 Hz Gain 0.7 dB Q 0.80\nFilter 10: ON HSC Fc 10000 Hz Gain 2.8 dB Q 0.70\n";
        let c = parse(Kind::Parametric, text);
        assert_eq!(c.filters.len(), 10);
        assert_eq!(c.filters[0], filter(Type::Lsc, 105.0, 5.8, Some(0.7)));
        assert_eq!(c.filters[9], filter(Type::Hsc, 10000.0, 2.8, Some(0.7)));
        assert_eq!(c.warnings.len(), 1, "the Preamp note: {:?}", c.warnings);
        assert!(c.warnings[0].contains("Preamp") && c.warnings[0].contains("not applied"), "{:?}", c.warnings);
    }

    #[test]
    fn parses_rew_export() {
        let text = "Filter Settings file\n\nRoom EQ V5.20.13\nDated: 11-Dec-2026 10:00:00\n\nNotes:\n\nEqualiser: Generic\nRMS Average 1\n\
                    Target level: 75.0 dB\nFilter  1: ON  PK       Fc   25.10 Hz  Gain  -9.00 dB  Q  4.300\n\
                    Filter  2: ON  PK       Fc   42.30 Hz  Gain  -5.20 dB  Q  6.100\nFilter  3: ON  None\nFilter  4: OFF PK       Fc   80.00 Hz  Gain  -2.00 dB  Q  1.000\n";
        let c = parse(Kind::Parametric, text);
        assert_eq!(c.filters, vec![filter(Type::Pk, 25.1, -9.0, Some(4.3)), filter(Type::Pk, 42.3, -5.2, Some(6.1))]);
        assert_eq!(c.warnings.len(), 7, "seven header lines ignored, None and OFF skipped quietly: {:?}", c.warnings);
        assert!(c.warnings.iter().all(|w| w.starts_with("ignored")), "{:?}", c.warnings);
    }

    #[test]
    fn ignored_lines_are_warned() {
        let text = "Filtr 3: ON PK Fc 100 Hz Gain 3 dB Q 1\nFilter: ON PK Fc 200 Hz Gain 3 dB Q 0\nFilter: ON PK Fc 300 Hz Gain inf dB Q 1\n\
                    Filter: ON PK Fc 400 Hz Gain 3 dB Q 1\n# a comment\nFilter: ON XX Fc 500 Hz Gain 3 dB\nGraphicEQ: 20 1; 30 2\n";
        let c = parse(Kind::Parametric, text);
        assert_eq!(c.filters, vec![filter(Type::Pk, 400.0, 3.0, Some(1.0))]);
        assert_eq!(c.warnings.len(), 5, "{:?}", c.warnings);
        let g = parse(Kind::Graphic, "GraphicEQ: 20 1; 30 x; 40; 50 -2\nFilter: ON PK Fc 400 Hz Gain 3 dB Q 1\n");
        assert_eq!(g.points, vec![(20.0, 1.0), (50.0, -2.0)]);
        assert_eq!(g.warnings.len(), 3, "two unreadable points and a ParametricEQ line: {:?}", g.warnings);
    }

    #[test]
    fn at_most_32_filters() {
        let text: String = (1..=40).map(|k| format!("Filter {k}: ON PK Fc {} Hz Gain 1 dB Q 1\n", 100 * k)).collect();
        let c = parse(Kind::Parametric, &text);
        assert_eq!(c.filters.len(), MAX_FILTERS);
        assert_eq!(c.warnings.len(), 1, "{:?}", c.warnings);
    }

    #[test]
    fn options_are_read() {
        let c = parse(Kind::Parametric, "Filter: ON PK Fc 1000 Hz Gain 2 dB BW Oct 1.5\nFilter: ON LSC 6 dB Fc 100 Hz Gain 4 dB\nFilter: ON LS 12dB Fc 80 Hz Gain -3 dB\nFilter: ON HP Fc 30 Hz\n");
        assert_eq!(c.filters[0], Filter { ty: Type::Pk, fc: 1000.0, gain_db: 2.0, q: None, bw_oct: Some(1.5), slope_db: None });
        assert_eq!(c.filters[1], Filter { ty: Type::Lsc, fc: 100.0, gain_db: 4.0, q: None, bw_oct: None, slope_db: Some(6.0) });
        assert_eq!(c.filters[2], filter(Type::Ls12, 80.0, -3.0, None));
        assert_eq!(c.filters[3], filter(Type::Hp, 30.0, 0.0, None));
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
    }

    fn db_at(f: &Filter, at: f64, rate: f64) -> f64 {
        biquad_db(&biquad(f, rate).expect("below rate / 2"), at, rate)
    }

    #[test]
    fn peaking_reaches_its_gain_at_fc() {
        for rate in RATES {
            for (fc, g, q) in [(25.0, -9.0, 4.3), (1000.0, 6.0, 0.7), (12000.0, -3.0, 2.0)] {
                let f = filter(Type::Pk, fc, g, Some(q));
                assert!((db_at(&f, fc, rate) - g).abs() < 1e-9, "{fc} Hz at {rate}: {}", db_at(&f, fc, rate));
                assert!(db_at(&f, fc / 64.0, rate).abs() < 0.1, "unity far below");
                if fc * 8.0 < 0.2 * rate {
                    assert!(db_at(&f, fc * 8.0, rate).abs() < 0.5, "unity far above");
                }
            }
            let bw = Filter { ty: Type::Pk, fc: 1000.0, gain_db: 4.0, q: None, bw_oct: Some(1.0), slope_db: None };
            assert!((db_at(&bw, 1000.0, rate) - 4.0).abs() < 1e-9, "BW keeps the centre gain");
        }
    }

    #[test]
    fn shelves_reach_their_gain_and_unity() {
        for rate in RATES {
            let nyq = 0.5 * rate * 0.999;
            for ty in [Type::Ls, Type::Lsc, Type::Ls6, Type::Ls12] {
                let f = filter(ty, 200.0, 6.0, if ty == Type::Lsc { Some(0.7) } else { None });
                assert!((db_at(&f, 1.0, rate) - 6.0).abs() < 0.01, "{ty:?} at DC: {}", db_at(&f, 1.0, rate));
                assert!(db_at(&f, nyq, rate).abs() < 0.01, "{ty:?} near Nyquist: {}", db_at(&f, nyq, rate));
            }
            for ty in [Type::Hs, Type::Hsc, Type::Hs6, Type::Hs12] {
                let f = filter(ty, 2000.0, -6.0, if ty == Type::Hsc { Some(0.7) } else { None });
                assert!(db_at(&f, 1.0, rate).abs() < 0.01, "{ty:?} at DC: {}", db_at(&f, 1.0, rate));
                assert!((db_at(&f, nyq, rate) + 6.0).abs() < 0.01, "{ty:?} near Nyquist: {}", db_at(&f, nyq, rate));
            }
            // A centre-frequency shelf is at half its gain at fc.
            assert!((db_at(&filter(Type::Ls, 200.0, 6.0, None), 200.0, rate) - 3.0).abs() < 1e-9);
            assert!((db_at(&filter(Type::Hsc, 2000.0, -6.0, Some(0.7)), 2000.0, rate) + 3.0).abs() < 1e-9);
            // A corner-frequency shelf: at fc, |H| = sqrt(G^2 + 1) / sqrt(2) (G its
            // plateau's amplitude): 3 dB from the plateau for a large boost.
            let gl = 10f64.powf(12.0 / 20.0);
            let want = 20.0 * ((gl * gl + 1.0).sqrt() / SQRT_2).log10();
            for ty in [Type::Ls6, Type::Ls12] {
                let g = db_at(&filter(ty, 200.0, 12.0, None), 200.0, rate);
                assert!((g - want).abs() < 1e-9, "{ty:?} at its corner: {g} against {want}");
            }
        }
    }

    #[test]
    fn pass_filters_are_3db_at_fc() {
        for rate in RATES {
            for ty in [Type::Lp, Type::Hp, Type::Lpq, Type::Hpq] {
                let f = filter(ty, 1000.0, 0.0, None);
                assert!((db_at(&f, 1000.0, rate) + 3.0103).abs() < 1e-3, "{ty:?}: {}", db_at(&f, 1000.0, rate));
            }
            assert!(db_at(&filter(Type::Lp, 1000.0, 0.0, None), 1.0, rate).abs() < 1e-6, "LP passes DC");
            assert!(db_at(&filter(Type::Hp, 1000.0, 0.0, None), 0.499 * rate, rate).abs() < 0.01, "HP passes the top");
        }
    }

    #[test]
    fn notch_allpass_bandpass() {
        for rate in RATES {
            assert!(db_at(&filter(Type::No, 1000.0, 0.0, Some(2.0)), 1000.0, rate) < -100.0, "the notch's zero");
            for at in [10.0, 1000.0, 9000.0] {
                assert!(db_at(&filter(Type::Ap, 1000.0, 0.0, Some(0.7)), at, rate).abs() < 1e-9, "the allpass is flat");
            }
            assert!(db_at(&filter(Type::Bp, 1000.0, 0.0, Some(2.0)), 1000.0, rate).abs() < 1e-9, "the band-pass peaks at unity");
        }
    }

    /// (re, im) for the reference responses (this module is also compiled
    /// into the control crate, which has no complex type).
    #[derive(Clone, Copy)]
    struct Cx(f64, f64);

    impl Cx {
        fn add(self, o: Cx) -> Cx {
            Cx(self.0 + o.0, self.1 + o.1)
        }
        fn mul(self, o: Cx) -> Cx {
            Cx(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
        }
        fn div(self, o: Cx) -> Cx {
            let d = o.0 * o.0 + o.1 * o.1;
            Cx((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
        }
        fn scale(self, k: f64) -> Cx {
            Cx(self.0 * k, self.1 * k)
        }
        fn abs(self) -> f64 {
            self.0.hypot(self.1)
        }
    }

    /// The biquad's complex response at `f`.
    fn digital(c: &[f64; 5], f: f64, rate: f64) -> Cx {
        let w = 2.0 * PI * f / rate;
        let z1 = Cx(w.cos(), -w.sin());
        let z2 = z1.mul(z1);
        Cx(c[0], 0.0).add(z1.scale(c[1])).add(z2.scale(c[2])).div(Cx(1.0, 0.0).add(z1.scale(c[3])).add(z2.scale(c[4])))
    }

    /// The analog prototype each type is the bilinear transform of, prewarped
    /// at fc (the cookbook's derivation; the corner shelves' as Task 1 defined
    /// them): (numerator, denominator) coefficients of s^2, s and 1, with the
    /// cookbook's Q from a bandwidth or a shelf slope.
    fn prototype(f: &Filter, rate: f64) -> ([f64; 3], [f64; 3]) {
        let w0 = 2.0 * PI * f.fc / rate;
        let q = match (f.q, f.bw_oct) {
            (Some(q), _) => q,
            (None, Some(bw)) => 1.0 / (2.0 * (LN_2 / 2.0 * bw * w0 / w0.sin()).sinh()),
            _ => 1.0 / SQRT_2,
        };
        let (a, g) = (10f64.powf(f.gain_db / 40.0), 10f64.powf(f.gain_db / 20.0));
        match f.ty {
            Type::Pk => ([1.0, a / q, 1.0], [1.0, 1.0 / (a * q), 1.0]),
            Type::Lp | Type::Lpq => ([0.0, 0.0, 1.0], [1.0, 1.0 / q, 1.0]),
            Type::Hp | Type::Hpq => ([1.0, 0.0, 0.0], [1.0, 1.0 / q, 1.0]),
            Type::Bp => ([0.0, 1.0 / q, 0.0], [1.0, 1.0 / q, 1.0]),
            Type::No => ([1.0, 0.0, 1.0], [1.0, 1.0 / q, 1.0]),
            Type::Ap => ([1.0, -1.0 / q, 1.0], [1.0, 1.0 / q, 1.0]),
            Type::Ls | Type::Lsc | Type::Hs | Type::Hsc => {
                let inv_q = match f.q {
                    Some(q) => 1.0 / q,
                    None => ((a + 1.0 / a) * (12.0 / f.slope_db.unwrap_or(12.0) - 1.0) + 2.0).sqrt(),
                };
                let m = a.sqrt() * inv_q;
                if matches!(f.ty, Type::Ls | Type::Lsc) { ([a, a * m, a * a], [a, m, 1.0]) } else { ([a * a, a * m, a], [1.0, m, a]) }
            }
            Type::Ls6 => ([0.0, 1.0, g], [0.0, 1.0, 1.0]),
            Type::Hs6 => ([0.0, g, 1.0], [0.0, 1.0, 1.0]),
            Type::Ls12 => ([1.0, (2.0 * g).sqrt(), g], [1.0, SQRT_2, 1.0]),
            Type::Hs12 => ([g, (2.0 * g).sqrt(), 1.0], [1.0, SQRT_2, 1.0]),
        }
    }

    #[test]
    fn every_type_matches_its_analog_prototype_in_magnitude_and_phase() {
        let f = |ty, fc, gain_db, q, bw_oct, slope_db| Filter { ty, fc, gain_db, q, bw_oct, slope_db };
        let filters = [
            f(Type::Pk, 1000.0, 6.0, Some(1.0), None, None),
            f(Type::Pk, 25.0, -9.0, Some(4.3), None, None),
            f(Type::Pk, 12000.0, -3.0, None, Some(1.0), None),
            f(Type::Lp, 1000.0, 0.0, None, None, None),
            f(Type::Lpq, 3000.0, 0.0, Some(2.0), None, None),
            f(Type::Hp, 80.0, 0.0, None, None, None),
            f(Type::Hpq, 500.0, 0.0, Some(0.5), None, None),
            f(Type::Bp, 1000.0, 0.0, Some(2.0), None, None),
            f(Type::Bp, 2000.0, 0.0, None, Some(0.5), None),
            f(Type::No, 1000.0, 0.0, Some(2.0), None, None),
            f(Type::Ap, 700.0, 0.0, Some(0.7), None, None),
            f(Type::Ls, 200.0, 6.0, None, None, None),
            f(Type::Hs, 4000.0, -6.0, None, None, Some(9.0)),
            f(Type::Lsc, 105.0, 5.8, Some(0.7), None, None),
            f(Type::Lsc, 300.0, -4.0, None, None, Some(6.0)),
            f(Type::Hsc, 10000.0, 3.0, Some(1.2), None, None),
            f(Type::Ls6, 200.0, 12.0, None, None, None),
            f(Type::Hs6, 3000.0, -12.0, None, None, None),
            f(Type::Ls12, 150.0, -10.0, None, None, None),
            f(Type::Hs12, 8000.0, 9.0, None, None, None),
        ];
        for rate in RATES {
            for x in &filters {
                let c = biquad(x, rate).unwrap();
                let (n, d) = prototype(x, rate);
                let k = (PI * x.fc / rate).tan();
                for at in [20.0, 100.0, x.fc / 2.0, x.fc, 2.0 * x.fc, 5000.0, 0.45 * rate].into_iter().filter(|&v| v < 0.5 * rate) {
                    let s = Cx(0.0, (PI * at / rate).tan() / k);
                    let s2 = s.mul(s);
                    let want = s2.scale(n[0]).add(s.scale(n[1])).add(Cx(n[2], 0.0)).div(s2.scale(d[0]).add(s.scale(d[1])).add(Cx(d[2], 0.0)));
                    let got = digital(&c, at, rate);
                    let err = got.add(want.scale(-1.0)).abs();
                    assert!(err < 1e-8 * (1.0 + want.abs()), "{:?} {} Hz at {at} Hz, {rate}: off by {err}", x.ty, x.fc);
                }
            }
        }
    }

    #[test]
    fn peq_and_modal_are_peaking_filters() {
        // EqualizerAPO's configuration reference lists PK, Modal and PEQ as one
        // type, "Peaking filter (Parametric EQ)"; its examples, verbatim.
        let c = parse(Kind::Parametric, "Filter  2: ON  PEQ      Fc     100 Hz  Gain   1.0 dB  BW Oct 0.167\nFilter: ON Modal Fc 100 Hz Gain 3.0 dB Q 5.41 T60 target 100 ms\n");
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        assert_eq!(c.filters, vec![
            Filter { ty: Type::Pk, fc: 100.0, gain_db: 1.0, q: None, bw_oct: Some(0.167), slope_db: None },
            Filter { ty: Type::Pk, fc: 100.0, gain_db: 3.0, q: Some(5.41), bw_oct: None, slope_db: None },
        ]);
    }

    #[test]
    fn a_shelf_slope_steeper_than_its_gain_allows_is_refused() {
        // The cookbook's slope S = x / 12 has a real alpha only while
        // (A + 1/A)(1/S - 1) + 2 > 0; beyond, the poles sit on the unit circle
        // and the filter never decays.
        for line in ["Filter: ON LSC 24 dB Fc 100 Hz Gain 30 dB", "Filter: ON HSC 18 dB Fc 5000 Hz Gain -31 dB", "Filter: ON LS 24dB Fc 100 Hz Gain 23 dB"] {
            let c = parse(Kind::Parametric, line);
            assert!(c.filters.is_empty(), "{line}: {:?}", c.filters);
            assert!(c.warnings.len() == 1 && c.warnings[0].contains("steeper than"), "{line}: {:?}", c.warnings);
        }
        for line in ["Filter: ON LSC 24 dB Fc 100 Hz Gain 20 dB", "Filter: ON HSC 18 dB Fc 5000 Hz Gain -30 dB", "Filter: ON LSC 12 dB Fc 100 Hz Gain 40 dB"] {
            let c = parse(Kind::Parametric, line);
            assert!(c.filters.len() == 1 && c.warnings.is_empty(), "{line}: {:?}", c.warnings);
        }
    }

    #[test]
    fn a_byte_order_mark_is_not_part_of_the_first_line() {
        let c = parse(Kind::Graphic, "\u{FEFF}GraphicEQ: 20 1; 20000 -1\n");
        assert_eq!((c.points.len(), c.warnings.len()), (2, 0), "{:?}", c.warnings);
        let c = parse(Kind::Parametric, "\u{FEFF}Filter 1: ON PK Fc 100 Hz Gain 3 dB Q 1\n");
        assert_eq!((c.filters.len(), c.warnings.len()), (1, 0), "{:?}", c.warnings);
    }

    #[test]
    fn above_nyquist_is_none() {
        assert!(biquad(&filter(Type::Pk, 25000.0, 3.0, Some(1.0)), 48000.0).is_none());
        assert!(biquad(&filter(Type::Pk, 25000.0, 3.0, Some(1.0)), 96000.0).is_some());
    }

    #[test]
    fn graphic_interpolates_in_log_frequency() {
        let p = [(100.0, 0.0), (400.0, 6.0)];
        assert!((graphic_db(&p, 200.0) - 3.0).abs() < 1e-12, "the octave midpoint");
        assert_eq!((graphic_db(&p, 50.0), graphic_db(&p, 1000.0)), (0.0, 6.0), "held beyond the points");
        let c = parse(Kind::Graphic, "GraphicEQ: 100 0; 400 6\n");
        assert!((response_db(&c, 200.0, 48000.0) - 3.0).abs() < 1e-12);
    }
}
