//! Value type for DataFrame cells.

use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

/// A value that can be stored in a DataFrame cell.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub enum Value {
    /// Null/missing value.
    #[default]
    Null,
    /// Boolean value.
    Bool(bool),
    /// 64-bit signed integer.
    Int(i64),
    /// 64-bit floating point.
    Float(f64),
    /// String value.
    String(String),
}

impl Value {
    /// Check if the value is null.
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    /// Try to get as i64.
    ///
    /// A float loses its fraction. NaN, an infinity and a float outside the `i64` range
    /// have no integer value and give `None`.
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(v) => Some(*v),
            // 2^63 is exact in f64, so the range test is exact.
            Value::Float(v) => (-9223372036854775808.0..9223372036854775808.0)
                .contains(v)
                .then_some(*v as i64),
            Value::Bool(v) => Some(if *v { 1 } else { 0 }),
            _ => None,
        }
    }

    /// Try to get as f64.
    pub fn as_float(&self) -> Option<f64> {
        match self {
            Value::Float(v) => Some(*v),
            Value::Int(v) => Some(*v as f64),
            Value::Bool(v) => Some(if *v { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    /// Try to get as string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    /// True for a `Float` that is NaN.
    pub(crate) fn is_nan(&self) -> bool {
        matches!(self, Value::Float(f) if f.is_nan())
    }

    /// Try to get as bool.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(v) => Some(*v),
            Value::Int(v) => Some(*v != 0),
            _ => None,
        }
    }
}

/// `-0.0` as `0.0` and each NaN as one NaN; every other value is unchanged. `-0.0 == 0.0` in
/// IEEE 754 and in pandas, so both must be one key. A NaN has a sign that no one sees: `0.0 / 0.0`
/// gives a negative one on x86. pandas has one key for each NaN too.
fn canonical(f: f64) -> f64 {
    if f == 0.0 {
        0.0
    } else if f.is_nan() {
        f64::NAN
    } else {
        f
    }
}

/// The order of two numbers. Both zeros are equal, and a NaN is above each number.
pub(crate) fn cmp_f64(a: &f64, b: &f64) -> Ordering {
    canonical(*a).total_cmp(&canonical(*b))
}

/// The smallest of `vals`. A NaN in `vals` gives NaN, as for the largest and the mean.
pub(crate) fn min_f64(vals: &[f64]) -> Option<f64> {
    let nan_first = |a: &f64, b: &f64| b.is_nan().cmp(&a.is_nan()).then_with(|| cmp_f64(a, b));
    vals.iter().copied().min_by(nan_first)
}

/// The smallest of `vals` without the nulls, with the rule of [`min_f64`].
pub(crate) fn min_value<'a>(vals: impl Iterator<Item = &'a Value>) -> Option<&'a Value> {
    vals.filter(|v| !v.is_null())
        .min_by(|a, b| b.is_nan().cmp(&a.is_nan()).then_with(|| a.cmp(b)))
}

/// Sorts `vals` for a median or a quantile. Returns `false`, and does not sort, when a NaN is in
/// `vals`: the result is then NaN, as the mean is.
pub(crate) fn sort_f64(vals: &mut [f64]) -> bool {
    if vals.iter().any(|v| v.is_nan()) {
        return false;
    }
    vals.sort_unstable_by(f64::total_cmp);
    true
}

/// The median of `vals`, NaN for no values and for a NaN in `vals`.
pub(crate) fn median_f64(mut vals: Vec<f64>) -> f64 {
    if vals.is_empty() || !sort_f64(&mut vals) {
        return f64::NAN;
    }
    let mid = vals.len() / 2;
    if vals.len().is_multiple_of(2) {
        (vals[mid - 1] + vals[mid]) / 2.0
    } else {
        vals[mid]
    }
}

/// Bits of `f` for equality and hashing, with one bit pattern for both zeros and one for NaN.
fn key_bits(f: f64) -> u64 {
    canonical(f).to_bits()
}

/// The `i64` that equals `f` exactly, when there is one: `f` is whole and in
/// the `i64` range. `-0.0` gives 0.
fn float_as_int(f: f64) -> Option<i64> {
    // 2^63 is exact in f64, so the range test is exact.
    if f.fract() == 0.0 && (-9223372036854775808.0..9223372036854775808.0).contains(&f) {
        Some(f as i64)
    } else {
        None
    }
}

/// Exact order of `a` against `b`. A NaN is above every number.
fn cmp_int_float(a: i64, b: f64) -> Ordering {
    let b = canonical(b);
    if b.is_nan() {
        return Ordering::Less;
    }
    if b >= 9223372036854775808.0 {
        return Ordering::Less;
    }
    if b < -9223372036854775808.0 {
        return Ordering::Greater;
    }
    // `b` is in the i64 range, so `trunc` fits in an i64.
    match a.cmp(&(b.trunc() as i64)) {
        // `fract` is `-0.0` for a whole negative `b`, so do not use `total_cmp`.
        Ordering::Equal => 0.0f64.partial_cmp(&b.fract()).unwrap_or(Ordering::Equal),
        order => order,
    }
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Value::Null, Value::Null) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => key_bits(*a) == key_bits(*b),
            (Value::String(a), Value::String(b)) => a == b,
            (Value::Int(a), Value::Float(b)) | (Value::Float(b), Value::Int(a)) => {
                float_as_int(*b) == Some(*a)
            }
            _ => false,
        }
    }
}

impl Eq for Value {}

impl Hash for Value {
    fn hash<H: Hasher>(&self, state: &mut H) {
        // Must agree with `PartialEq`: `Int(a) == Float(b)` when `b` is whole,
        // in the `i64` range and `b as i64 == a`. Such a float hashes as the
        // `Int`; every other float hashes its bits.
        match self {
            Value::Null => 0u8.hash(state),
            Value::Bool(v) => {
                1u8.hash(state);
                v.hash(state);
            }
            Value::Int(v) => {
                2u8.hash(state);
                v.hash(state);
            }
            Value::Float(v) => match float_as_int(*v) {
                Some(i) => {
                    2u8.hash(state);
                    i.hash(state);
                }
                None => {
                    4u8.hash(state);
                    key_bits(*v).hash(state);
                }
            },
            Value::String(v) => {
                3u8.hash(state);
                v.hash(state);
            }
        }
    }
}

impl PartialOrd for Value {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Value {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Value::Null, Value::Null) => Ordering::Equal,
            (Value::Null, _) => Ordering::Less,
            (_, Value::Null) => Ordering::Greater,
            (Value::Bool(a), Value::Bool(b)) => a.cmp(b),
            (Value::Int(a), Value::Int(b)) => a.cmp(b),
            (Value::Float(a), Value::Float(b)) => cmp_f64(a, b),
            (Value::String(a), Value::String(b)) => a.cmp(b),
            (Value::Int(a), Value::Float(b)) => cmp_int_float(*a, *b),
            (Value::Float(a), Value::Int(b)) => cmp_int_float(*b, *a).reverse(),
            // Type ordering: Null < Bool < Int < Float < String
            (Value::Bool(_), _) => Ordering::Less,
            (_, Value::Bool(_)) => Ordering::Greater,
            (Value::Int(_), _) => Ordering::Less,
            (_, Value::Int(_)) => Ordering::Greater,
            (Value::Float(_), _) => Ordering::Less,
            (_, Value::Float(_)) => Ordering::Greater,
        }
    }
}

/// `a + b`, or `None` when one of them is not a number. The sum of two integers is
/// exact before it becomes an `f64`: an `f64` cannot hold each integer above 2^53.
pub(crate) fn add_values(a: &Value, b: &Value) -> Option<f64> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Some((i128::from(*x) + i128::from(*y)) as f64),
        _ => Some(a.as_float()? + b.as_float()?),
    }
}

/// `a - b`, with the rules of [`add_values`].
pub(crate) fn sub_values(a: &Value, b: &Value) -> Option<f64> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Some((i128::from(*x) - i128::from(*y)) as f64),
        _ => Some(a.as_float()? - b.as_float()?),
    }
}

/// Sum of `vals`; the sum of no values is `0.0`. `Iterator::sum` for `f64`
/// gives `-0.0` for no values, and `Value::Float(-0.0)` is not equal to
/// `Value::Float(0.0)` (issue #522).
pub(crate) fn sum_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        0.0
    } else {
        vals.iter().sum()
    }
}

/// Adds `x` to a sum and to the part that the additions before it rounded away.
pub(crate) fn add_exact((sum, lost): (f64, f64), x: f64) -> (f64, f64) {
    let next = sum + x;
    let added = next - sum;
    (next, lost + ((sum - (next - added)) + (x - added)))
}

/// The mean of `n` values with this sum and this lost part.
pub(crate) fn mean_of_sum((sum, lost): (f64, f64), n: usize) -> f64 {
    // The lost part of an infinite sum is NaN.
    let exact = Some(sum + lost).filter(|s| s.is_finite());
    exact.unwrap_or(sum) / n as f64
}

/// The mean of `vals`, NaN for no values.
///
/// The mean of equal values is that value. Their sum has a rounding error, so without this rule
/// a window or a group without variance would get a small one.
///
/// The sum keeps the part that each addition rounds away. The error is at most about
/// `eps * |mean| + eps^2 * sum(|x|)`. So it is small also when large values cancel (#1690) and for
/// values far from 0, such as Unix times. It is not small when values more than about 1e30 times
/// the mean cancel.
pub(crate) fn mean_f64(vals: &[f64]) -> f64 {
    match vals {
        [first, rest @ ..] if rest.iter().all(|x| x == first) => *first,
        _ => mean_of_sum(vals.iter().copied().fold((0.0, 0.0), add_exact), vals.len()),
    }
}

/// The value at the part `t` (above 0, below 1) of the way from `a` to `b`, as NumPy computes it.
/// It is never outside of `a` and `b`, and the value of two equal numbers is that number.
pub(crate) fn between(a: f64, b: f64, t: f64) -> f64 {
    let step = b - a;
    if a == b {
        a
    } else if !step.is_finite() {
        a * (1.0 - t) + b * t
    } else if t < 0.5 {
        a + step * t
    } else {
        b - step * (1.0 - t)
    }
}

/// The sample variance (ddof = 1) of `vals`, NaN for fewer than 2 values.
pub(crate) fn var_f64(vals: &[f64]) -> f64 {
    if vals.len() < 2 {
        return f64::NAN;
    }
    let mean = mean_f64(vals);
    vals.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (vals.len() - 1) as f64
}

/// Compare two values for sorting. In both directions, a Float NaN is after each other value, and
/// a null is after the NaN. The others use `Ord` (ascending) or its reverse (descending).
pub(crate) fn cmp_nulls_last(a: &Value, b: &Value, ascending: bool) -> Ordering {
    match (a.is_null(), b.is_null()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) if ascending => a.cmp(b),
        (false, false) => a.is_nan().cmp(&b.is_nan()).then_with(|| b.cmp(a)),
    }
}

impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Value::Bool(v)
    }
}

impl From<i64> for Value {
    fn from(v: i64) -> Self {
        Value::Int(v)
    }
}

impl From<i32> for Value {
    fn from(v: i32) -> Self {
        Value::Int(v as i64)
    }
}

impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Value::Float(v)
    }
}

impl From<f32> for Value {
    fn from(v: f32) -> Self {
        Value::Float(v as f64)
    }
}

impl From<String> for Value {
    fn from(v: String) -> Self {
        Value::String(v)
    }
}

impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Value::String(v.to_string())
    }
}

impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(opt: Option<T>) -> Self {
        match opt {
            Some(v) => v.into(),
            None => Value::Null,
        }
    }
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Value::Null => write!(f, "null"),
            Value::Bool(v) => write!(f, "{}", v),
            Value::Int(v) => write!(f, "{}", v),
            Value::Float(v) => write!(f, "{}", v),
            Value::String(v) => write!(f, "{}", v),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_value_conversions() {
        assert_eq!(Value::from(42i32).as_int(), Some(42));
        assert_eq!(Value::from(2.5f64).as_float(), Some(2.5));
        assert_eq!(Value::from("hello").as_str(), Some("hello"));
        assert_eq!(Value::from(true).as_bool(), Some(true));
    }

    #[test]
    fn test_value_ordering() {
        let null = Value::Null;
        let int = Value::Int(10);
        let float = Value::Float(10.5);
        let string = Value::String("hello".to_string());

        assert!(null < int);
        assert!(int < float);
        assert!(float < string);
    }
}

#[cfg(test)]
mod hash_tests {
    use super::*;
    use std::collections::hash_map::DefaultHasher;

    fn h(v: &Value) -> u64 {
        let mut s = DefaultHasher::new();
        v.hash(&mut s);
        s.finish()
    }

    #[test]
    fn int_and_float_hash_equal() {
        assert_eq!(Value::Int(2), Value::Float(2.0));
        assert_eq!(h(&Value::Int(2)), h(&Value::Float(2.0)));
    }

    #[test]
    fn different_values_hash_differently_in_practice() {
        assert_ne!(h(&Value::Int(2)), h(&Value::Int(3)));
        assert_ne!(h(&Value::String("a".into())), h(&Value::String("b".into())));
    }

    /// The value between two equal numbers was one step above them (#1692).
    #[test]
    fn a_value_between_two_numbers_is_not_outside_of_them() {
        assert_eq!(between(0.1, 0.1, 0.18), 0.1);
        assert_eq!(between(1.0, 2.0, 0.25), 1.25);
        assert_eq!(between(1.0, 2.0, 0.75), 1.75);
        // The distance of the two numbers is above the largest f64.
        assert_eq!(between(-f64::MAX, f64::MAX, 0.5), 0.0);
        assert_eq!(between(f64::INFINITY, f64::INFINITY, 0.5), f64::INFINITY);
        for i in 1..1000 {
            let (b, t) = (0.1 + f64::from(i) * 1e-17, f64::from(i) / 1000.0);
            assert!((0.1..=b).contains(&between(0.1, b, t)), "{i}");
        }
    }

    /// The sum of a part of the window is infinite, and the sum of the window is not (#1692).
    #[test]
    fn the_rolling_mean_does_not_overflow_before_the_window_does() {
        let series = crate::Series::new(vec![0.0, 0.0, -1.7e308, 0.0, 1.7e308, 1.7e308, 0.0, 0.0]);
        let got = series.rolling(4).min_periods(1).mean();
        assert_eq!(got.values()[5], Value::Float(4.25e307));
        assert_eq!(got.values()[6], Value::Float(f64::INFINITY));
        let equal = crate::Series::new(vec![0.1, 0.1]);
        assert_eq!(equal.quantile(0.18).unwrap(), 0.1);
    }

    /// Large values that cancel gave 0.125 (#1692).
    #[test]
    fn the_expanding_mean_is_exact_when_large_values_cancel() {
        let got = crate::Series::new(vec![1.0, 1e16, -1e16, 0.5])
            .expanding()
            .mean();
        assert_eq!(got.values()[3], Value::Float(0.375));
    }

    /// The rolling mean does not go over each window, but it gives the mean of the window.
    #[test]
    fn the_rolling_mean_is_the_mean_of_each_window() {
        let mut state = 9_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1_u64 << 31) as f64
        };
        for case in 0..300 {
            let values: Vec<Value> = (0..40)
                .map(|_| match (next() * 12.0) as u32 {
                    0 => Value::Null,
                    1 => Value::Float(f64::NAN),
                    2 => Value::Float((next() - 0.5) * 1e20),
                    3 if case % 5 == 0 => Value::Float(f64::INFINITY),
                    4..=7 => Value::Float(0.1),
                    _ => Value::Float(next()),
                })
                .collect();
            let window = 1 + (next() * 45.0) as usize;
            let least = (next() * (window + 1) as f64) as usize;
            let series = crate::Series::new(values.clone());
            let got = series.rolling(window).min_periods(least).mean();
            for (i, got) in got.values().iter().enumerate() {
                let cut = &values[(i + 1).saturating_sub(window)..=i];
                let vals: Vec<f64> = cut.iter().filter_map(|v| v.as_float()).collect();
                let vals: Vec<f64> = vals.into_iter().filter(|x| !x.is_nan()).collect();
                if vals.is_empty() || vals.len() < least {
                    assert_eq!(got, &Value::Null, "{case} {i}");
                    continue;
                }
                let (got, want) = (got.as_float().unwrap(), mean_f64(&vals));
                let near = (got - want).abs() <= 4.0 * f64::EPSILON * want.abs();
                assert!(got == want || near, "{case} {i}: {got} {want}");
            }
        }
    }

    #[test]
    fn float_nan_is_unchanged() {
        assert_eq!(Value::Float(f64::NAN), Value::Float(f64::NAN));
        assert_eq!(h(&Value::Float(f64::NAN)), h(&Value::Float(f64::NAN)));
    }

    /// The sum of many Unix times has a rounding error, and the mean must not get it (#1688).
    #[test]
    fn the_mean_of_large_values_has_no_error_of_the_sum() {
        let base = 1.7e9;
        let data: Vec<f64> = (0..20_000).map(|i| base + (i % 7) as f64 * 0.1).collect();
        let offsets: Vec<f64> = data.iter().map(|x| x - base).collect();
        let want = base + offsets.iter().sum::<f64>() / 20_000.0;
        assert!((mean_f64(&data) - want).abs() <= 2.4e-7);
        // Large values that cancel (#1690).
        assert_eq!(mean_f64(&[1e16, -1e16, 1.0, 0.5]), 0.375);
        // An infinite mean stays infinite.
        assert_eq!(mean_f64(&[1.0, f64::INFINITY]), f64::INFINITY);
    }
}
