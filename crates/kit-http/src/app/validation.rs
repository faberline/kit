use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use regex::Regex;
use serde_json::{Number, Value};

/// The most errors that one validation call reports (#601). When it stops
/// early, the list ends with one "stopped after" line.
pub(super) const MAX_SCHEMA_ERRORS: usize = 100;

/// Checks `value` against `schema` and appends the errors to `errors`.
pub(super) fn validate_json_schema_value(
    value: &Value,
    schema: &Value,
    path: &str,
    errors: &mut Vec<String>,
) {
    let mut regexes = HashMap::new();
    let mut validator = Validator::new(&mut regexes);
    validator.value(value, schema, path);
    errors.extend(validator.finish(path));
}

/// State of one validation call: the errors so far and the compiled patterns.
struct Validator<'r> {
    regexes: &'r mut HashMap<String, Result<Regex, String>>,
    errors: Vec<String>,
    truncated: bool,
}

impl<'r> Validator<'r> {
    fn new(regexes: &'r mut HashMap<String, Result<Regex, String>>) -> Self {
        Self {
            regexes,
            errors: Vec::new(),
            truncated: false,
        }
    }

    fn is_full(&self) -> bool {
        self.errors.len() >= MAX_SCHEMA_ERRORS
    }

    /// True when the error list is full. The caller then skips the rest of
    /// its work, and `finish` adds the "stopped" line.
    fn stop_if_full(&mut self) -> bool {
        if self.is_full() {
            self.truncated = true;
        }
        self.truncated
    }

    fn push(&mut self, message: String) {
        if self.is_full() {
            self.truncated = true;
        } else {
            self.errors.push(message);
        }
    }

    /// The errors, with a last line when some were dropped.
    fn finish(mut self, path: &str) -> Vec<String> {
        if self.truncated {
            self.errors
                .push(format!("{path}: stopped after {MAX_SCHEMA_ERRORS} errors"));
        }
        self.errors
    }

    fn value(&mut self, value: &Value, schema: &Value, path: &str) {
        // The keywords next to `anyOf` apply too (#1284).
        self.validate_any_of_schema(value, schema, path);

        match schema_type(schema) {
            Some("object") => self.validate_object_schema(value, schema, path),
            Some("array") => self.validate_array_schema(value, schema, path),
            Some("string") => self.validate_string_schema(value, schema, path),
            Some("integer") => self.validate_integer_schema(value, schema, path),
            Some("number") => self.validate_number_schema(value, schema, path),
            Some("boolean") if !value.is_boolean() => {
                self.push(format!(
                    "{path}: expected boolean, got {}",
                    json_type(value)
                ));
            }
            Some("null") if !value.is_null() => {
                self.push(format!("{path}: expected null, got {}", json_type(value)));
            }
            _ => {}
        }
    }

    /// A size keyword such as `minLength`. JSON Schema 2020-12: `2.0` is the
    /// integer 2. A value that is not a size is an error of the schema, as a
    /// pattern that is not valid is (#1686).
    fn schema_size(&mut self, schema: &Value, key: &str, path: &str) -> Option<i128> {
        let value = schema.get(key)?;
        let size = value.as_number().and_then(|number| {
            let is_huge = number.as_f64().is_some_and(|v| v >= 2f64.powi(127));
            exact_int(number).or(is_huge.then_some(i128::MAX))
        });
        let size = size.filter(|size| *size >= 0);
        if size.is_none() {
            let message = format!("{path}: invalid {key} {value}: expected an integer >= 0");
            self.push(message);
        }
        size
    }

    fn validate_any_of_schema(&mut self, value: &Value, schema: &Value, path: &str) {
        let Some(any_of) = schema.get("anyOf").and_then(Value::as_array) else {
            return;
        };

        if any_of.is_empty() {
            self.push(format!("{path}: anyOf requires at least one schema"));
            return;
        }

        let mut branch_messages = Vec::new();
        for branch in any_of {
            let mut sub = Validator::new(&mut *self.regexes);
            sub.value(value, branch, path);
            if sub.errors.is_empty() {
                return;
            }
            branch_messages.extend(sub.finish(path));
        }

        self.push(format!(
            "{path}: did not match anyOf ({})",
            branch_messages.join("; ")
        ));
    }

    fn validate_object_schema(&mut self, value: &Value, schema: &Value, path: &str) {
        let Some(object) = value.as_object() else {
            self.push(format!("{path}: expected object, got {}", json_type(value)));
            return;
        };

        if let Some(required) = schema.get("required").and_then(Value::as_array) {
            for field in required.iter().filter_map(Value::as_str) {
                if !object.contains_key(field) {
                    self.push(format!("{path}.{field}: missing required field"));
                }
            }
        }

        let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
            return;
        };
        for (field, field_schema) in properties {
            if self.stop_if_full() {
                return;
            }
            if let Some(field_value) = object.get(field) {
                self.value(field_value, field_schema, &format!("{path}.{field}"));
            }
        }
    }

    fn validate_array_schema(&mut self, value: &Value, schema: &Value, path: &str) {
        let Some(items) = value.as_array() else {
            self.push(format!("{path}: expected array, got {}", json_type(value)));
            return;
        };
        if let Some(min) = self.schema_size(schema, "minItems", path) {
            if (items.len() as i128) < min {
                self.push(format!("{path}: expected at least {min} items"));
            }
        }
        if let Some(max) = self.schema_size(schema, "maxItems", path) {
            if (items.len() as i128) > max {
                self.push(format!("{path}: expected at most {max} items"));
            }
        }
        if schema
            .get("uniqueItems")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            // One canonical text for each item, in a hash set: linear, not
            // quadratic, in the number of items (#601).
            let mut seen = HashSet::with_capacity(items.len());
            if !items.iter().all(|item| seen.insert(canonical(item))) {
                self.push(format!("{path}: expected unique items"));
            }
        }
        if let Some(item_schema) = schema.get("items") {
            for (idx, item) in items.iter().enumerate() {
                if self.stop_if_full() {
                    return;
                }
                self.value(item, item_schema, &format!("{path}[{idx}]"));
            }
        }
    }

    fn validate_string_schema(&mut self, value: &Value, schema: &Value, path: &str) {
        let Some(text) = value.as_str() else {
            self.push(format!("{path}: expected string, got {}", json_type(value)));
            return;
        };
        if let Some(min) = self.schema_size(schema, "minLength", path) {
            if (text.chars().count() as i128) < min {
                self.push(format!("{path}: expected at least {min} characters"));
            }
        }
        if let Some(max) = self.schema_size(schema, "maxLength", path) {
            if (text.chars().count() as i128) > max {
                self.push(format!("{path}: expected at most {max} characters"));
            }
        }
        if let Some(pattern) = schema.get("pattern").and_then(Value::as_str) {
            // Each pattern is compiled once for each validation call (#601).
            let compiled = self
                .regexes
                .entry(pattern.to_string())
                .or_insert_with(|| regex::Regex::new(pattern).map_err(|err| err.to_string()));
            match compiled {
                Ok(regex) => {
                    if !regex.is_match(text) {
                        self.push(format!("{path}: expected to match pattern {pattern:?}"));
                    }
                }
                Err(err) => {
                    let message = format!("{path}: invalid pattern {pattern:?}: {err}");
                    self.push(message);
                }
            }
        }
    }

    fn validate_integer_schema(&mut self, value: &Value, schema: &Value, path: &str) {
        let Some(number) = value.as_number().filter(|n| {
            n.is_i64()
                || n.is_u64()
                // JSON Schema 2020-12: a number with a zero fraction is an integer.
                || n.as_f64().is_some_and(|v| v.is_finite() && v.fract() == 0.0)
        }) else {
            self.push(format!(
                "{path}: expected integer, got {}",
                json_type(value)
            ));
            return;
        };
        self.validate_numeric_schema(number, schema, path);
    }

    fn validate_number_schema(&mut self, value: &Value, schema: &Value, path: &str) {
        let Some(number) = value.as_number() else {
            self.push(format!("{path}: expected number, got {}", json_type(value)));
            return;
        };
        self.validate_numeric_schema(number, schema, path);
    }

    fn validate_numeric_schema(&mut self, number: &Number, schema: &Value, path: &str) {
        let min = schema_number(schema, "minimum");
        let max = schema_number(schema, "maximum");
        if let Some(min) = min {
            if compare(number, min) == Some(Ordering::Less) {
                self.push(format!("{path}: expected >= {}", show(min)));
            }
        }
        if let Some(max) = max {
            if compare(number, max) == Some(Ordering::Greater) {
                self.push(format!("{path}: expected <= {}", show(max)));
            }
        }
        if let Some(min) = schema_number(schema, "exclusiveMinimum") {
            if compare(number, min) != Some(Ordering::Greater) {
                self.push(format!("{path}: expected > {}", show(min)));
            }
        } else if schema_bool(schema, "exclusiveMinimum") {
            if let Some(min) = min {
                if compare(number, min) != Some(Ordering::Greater) {
                    self.push(format!("{path}: expected > {}", show(min)));
                }
            }
        }
        if let Some(max) = schema_number(schema, "exclusiveMaximum") {
            if compare(number, max) != Some(Ordering::Less) {
                self.push(format!("{path}: expected < {}", show(max)));
            }
        } else if schema_bool(schema, "exclusiveMaximum") {
            if let Some(max) = max {
                if compare(number, max) != Some(Ordering::Less) {
                    self.push(format!("{path}: expected < {}", show(max)));
                }
            }
        }
        if let Some(multiple) = schema_number(schema, "multipleOf") {
            if !is_multiple_of(number, multiple) {
                self.push(format!("{path}: expected multiple of {}", show(multiple)));
            }
        }
    }
}

/// A text form of `value` that is equal for two values exactly when they are
/// equal by JSON Schema 2020-12: object keys are sorted, and a number with a
/// zero fraction is written as an integer (`1.0` as `1`, `-0.0` as `0`).
fn canonical(value: &Value) -> String {
    let mut out = String::new();
    write_canonical(value, &mut out);
    out
}

fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Null | Value::Bool(_) | Value::String(_) => out.push_str(&value.to_string()),
        Value::Number(number) => match number.as_f64() {
            // JSON Schema 2020-12 compares numbers by value: a float with a
            // zero fraction is written like the integer that equals it (#1285).
            Some(float)
                if number.is_f64()
                    && float.fract() == 0.0
                    && float >= -(2f64.powi(63))
                    && float < 2f64.powi(63) =>
            {
                out.push_str(&(float as i64).to_string());
            }
            Some(float)
                if number.is_f64()
                    && float.fract() == 0.0
                    && float > 0.0
                    && float < 2f64.powi(64) =>
            {
                out.push_str(&(float as u64).to_string());
            }
            _ => out.push_str(&number.to_string()),
        },
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<_> = map.iter().collect();
            entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
            out.push('{');
            for (idx, (key, item)) in entries.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String(key.clone()).to_string());
                out.push(':');
                write_canonical(item, out);
            }
            out.push('}');
        }
    }
}

fn schema_number<'a>(schema: &'a Value, key: &str) -> Option<&'a Number> {
    schema.get(key).and_then(Value::as_number)
}

fn schema_bool(schema: &Value, key: &str) -> bool {
    schema.get(key).and_then(Value::as_bool).unwrap_or(false)
}

/// The value as an exact integer, when the JSON number is an integer. A float
/// with a zero fraction is an integer too, as in JSON Schema 2020-12.
fn exact_int(number: &Number) -> Option<i128> {
    number
        .as_i64()
        .map(i128::from)
        .or_else(|| number.as_u64().map(i128::from))
        .or_else(|| {
            let float = number.as_f64()?;
            // Below 2^127 the cast is exact. A larger bound or body compares as `f64`.
            (float.fract() == 0.0 && float.abs() < 2f64.powi(127)).then_some(float as i128)
        })
}

/// Compares two JSON numbers. Two integers compare exactly: an `f64` holds
/// an integer above 2^53 only in part. Other pairs compare as `f64`.
fn compare(number: &Number, bound: &Number) -> Option<Ordering> {
    match (exact_int(number), exact_int(bound)) {
        (Some(a), Some(b)) => Some(a.cmp(&b)),
        _ => number.as_f64()?.partial_cmp(&bound.as_f64()?),
    }
}

/// A bound as text: an integer in full, any other number as `f64`.
fn show(bound: &Number) -> String {
    match exact_int(bound) {
        Some(int) => int.to_string(),
        None => bound.as_f64().unwrap_or(f64::NAN).to_string(),
    }
}

fn is_multiple_of(number: &Number, multiple: &Number) -> bool {
    if let (Some(a), Some(b)) = (exact_int(number), exact_int(multiple)) {
        return b > 0 && a % b == 0;
    }
    let number = number.as_f64().unwrap_or(f64::NAN);
    let multiple = multiple.as_f64().unwrap_or(f64::NAN);
    if multiple <= 0.0 {
        return false;
    }
    let quotient = number / multiple;
    (quotient - quotient.round()).abs() <= f64::EPSILON * quotient.abs().max(1.0) * 16.0
}

fn schema_type(schema: &Value) -> Option<&str> {
    schema.get("type").and_then(Value::as_str)
}

fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(number) if number.is_i64() || number.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}
