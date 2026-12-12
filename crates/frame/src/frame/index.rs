//! Index types for DataFrame rows and columns.

use super::error::{FrameError, Result};
use super::value::Value;
use std::collections::HashMap;
use std::fmt::Display;
use std::hash::Hash;

/// Index type - can be integer-based or label-based.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Index {
    /// Range-based integer index (0..n).
    Range(usize),
    /// Explicit integer labels.
    Int(Vec<i64>),
    /// String labels.
    String(Vec<String>),
}

impl Index {
    /// Create a range index from 0 to n.
    pub fn range(n: usize) -> Self {
        Index::Range(n)
    }

    /// Create an integer index.
    pub fn int(labels: Vec<i64>) -> Self {
        Index::Int(labels)
    }

    /// Create a string index.
    pub fn string(labels: Vec<String>) -> Self {
        Index::String(labels)
    }

    /// Get the length of the index.
    pub fn len(&self) -> usize {
        match self {
            Index::Range(n) => *n,
            Index::Int(v) => v.len(),
            Index::String(v) => v.len(),
        }
    }

    /// Check if index is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get position of a label in the index.
    ///
    /// # Errors
    ///
    /// Returns an error if the index does not have the label, if the label has the wrong
    /// type, and [`FrameError::InvalidOperation`] if more than one position has the label.
    /// [`DataFrame::loc`](super::DataFrame::loc) gives all rows of a repeated label.
    pub fn get_loc(&self, label: &Value) -> Result<usize> {
        match self.positions(std::slice::from_ref(label))?[..] {
            [pos] => Ok(pos),
            _ => Err(FrameError::InvalidOperation(format!(
                "more than one row has the label {label}"
            ))),
        }
    }

    /// All positions of each label, in the order of `labels`. A label that the index does
    /// not have is an error.
    pub(crate) fn positions(&self, labels: &[Value]) -> Result<Vec<usize>> {
        let mismatch = |label: &Value| {
            FrameError::TypeMismatch(format!("index type mismatch: {self:?} vs {label:?}"))
        };
        match self {
            Index::Range(n) => labels
                .iter()
                .map(|label| match label {
                    Value::Int(i) if (*i as usize) < *n => Ok(*i as usize),
                    Value::Int(i) => Err(FrameError::IndexOutOfBounds {
                        index: *i as usize,
                        length: *n,
                    }),
                    _ => Err(mismatch(label)),
                })
                .collect(),
            Index::Int(all) => {
                let wanted: Result<Vec<i64>> = labels
                    .iter()
                    .map(|label| match label {
                        Value::Int(i) => Ok(*i),
                        _ => Err(mismatch(label)),
                    })
                    .collect();
                find_all(all.iter().copied(), &wanted?)
            }
            Index::String(all) => {
                let wanted: Result<Vec<&str>> = labels
                    .iter()
                    .map(|label| match label {
                        Value::String(s) => Ok(s.as_str()),
                        _ => Err(mismatch(label)),
                    })
                    .collect();
                find_all(all.iter().map(String::as_str), &wanted?)
            }
        }
    }

    /// Get label at position.
    pub fn get_label(&self, pos: usize) -> Result<Value> {
        if pos >= self.len() {
            return Err(FrameError::IndexOutOfBounds {
                index: pos,
                length: self.len(),
            });
        }

        Ok(match self {
            Index::Range(_) => Value::Int(pos as i64),
            Index::Int(v) => Value::Int(v[pos]),
            Index::String(v) => Value::String(v[pos].clone()),
        })
    }

    /// Get all labels as Values.
    pub fn to_values(&self) -> Vec<Value> {
        match self {
            Index::Range(n) => (0..*n).map(|i| Value::Int(i as i64)).collect(),
            Index::Int(v) => v.iter().map(|&i| Value::Int(i)).collect(),
            Index::String(v) => v.iter().map(|s| Value::String(s.clone())).collect(),
        }
    }

    /// Create a mapping from labels to positions.
    ///
    /// A repeated label has its last position.
    pub fn to_map(&self) -> HashMap<Value, usize> {
        self.to_values()
            .into_iter()
            .enumerate()
            .map(|(i, v)| (v, i))
            .collect()
    }

    /// Slice the index by positions.
    pub fn slice(&self, positions: &[usize]) -> Result<Self> {
        for &pos in positions {
            if pos >= self.len() {
                return Err(FrameError::IndexOutOfBounds {
                    index: pos,
                    length: self.len(),
                });
            }
        }

        Ok(self.take(positions))
    }

    /// Slice the index by positions that are below the length.
    pub(crate) fn take(&self, positions: &[usize]) -> Self {
        match self {
            Index::Range(_) => {
                // Convert to explicit int index
                Index::Int(positions.iter().map(|&i| i as i64).collect())
            }
            Index::Int(v) => Index::Int(positions.iter().map(|&i| v[i]).collect()),
            Index::String(v) => Index::String(positions.iter().map(|&i| v[i].clone()).collect()),
        }
    }

    /// Reset to a range index.
    pub fn reset(&self) -> Self {
        Index::Range(self.len())
    }
}

/// The positions in `all` of each label of `wanted`. This reads `all` one time.
fn find_all<L: Copy + Eq + Hash + Display>(
    all: impl Iterator<Item = L>,
    wanted: &[L],
) -> Result<Vec<usize>> {
    let mut found: HashMap<L, Vec<usize>> = wanted.iter().map(|l| (*l, Vec::new())).collect();
    if let [label] = wanted {
        // One label needs no hash of each row.
        let rows = all.enumerate().filter(|(_, l)| l == label);
        found.insert(*label, rows.map(|(i, _)| i).collect());
    } else {
        for (i, label) in all.enumerate() {
            if let Some(rows) = found.get_mut(&label) {
                rows.push(i);
            }
        }
    }
    let mut positions = Vec::new();
    for label in wanted {
        if found[label].is_empty() {
            return Err(FrameError::LabelNotFound(label.to_string()));
        }
        positions.extend(&found[label]);
    }
    Ok(positions)
}

impl Default for Index {
    fn default() -> Self {
        Index::Range(0)
    }
}

impl From<usize> for Index {
    fn from(n: usize) -> Self {
        Index::Range(n)
    }
}

impl From<Vec<i64>> for Index {
    fn from(v: Vec<i64>) -> Self {
        Index::Int(v)
    }
}

impl From<Vec<String>> for Index {
    fn from(v: Vec<String>) -> Self {
        Index::String(v)
    }
}

impl From<Vec<&str>> for Index {
    fn from(v: Vec<&str>) -> Self {
        Index::String(v.into_iter().map(String::from).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repeated_label_has_all_its_positions() {
        let text = |s: &str| Value::String(s.into());
        let idx = Index::from(vec!["a", "b", "a", "c"]);
        assert_eq!(idx.positions(&[text("a")]).unwrap(), [0, 2]);
        let wanted = [text("c"), text("a"), text("c")];
        assert_eq!(idx.positions(&wanted).unwrap(), [3, 0, 2, 3]);
        assert_eq!(idx.get_loc(&text("b")).unwrap(), 1);
        let error = idx.get_loc(&text("a")).unwrap_err().to_string();
        assert!(
            error.contains("more than one row has the label a"),
            "{error}"
        );
        assert!(idx.positions(&[text("a"), text("z")]).is_err());
        assert!(idx.positions(&[text("a"), Value::Int(1)]).is_err());

        let idx = Index::int(vec![7, 7, 8]);
        assert_eq!(idx.positions(&[7.into(), 8.into()]).unwrap(), [0, 1, 2]);
        assert!(idx.get_loc(&Value::Int(7)).is_err());
        assert!(idx.positions(&[]).unwrap().is_empty());
        assert!(idx.positions(&[7.into(), "a".into()]).is_err());
        assert!(Index::range(3).positions(&["a".into()]).is_err());
    }

    #[test]
    fn test_range_index() {
        let idx = Index::range(5);
        assert_eq!(idx.len(), 5);
        assert_eq!(idx.get_loc(&Value::Int(2)).unwrap(), 2);
        assert!(idx.get_loc(&Value::Int(10)).is_err());
    }

    #[test]
    fn test_int_index() {
        let idx = Index::int(vec![10, 20, 30]);
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.get_loc(&Value::Int(20)).unwrap(), 1);
        assert!(idx.get_loc(&Value::Int(25)).is_err());
    }

    #[test]
    fn test_string_index() {
        let idx = Index::string(vec!["a".into(), "b".into(), "c".into()]);
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.get_loc(&Value::String("b".into())).unwrap(), 1);
        assert!(idx.get_loc(&Value::String("d".into())).is_err());
    }

    #[test]
    fn test_slice_index() {
        let idx = Index::string(vec!["a".into(), "b".into(), "c".into(), "d".into()]);
        let sliced = idx.slice(&[0, 2]).unwrap();
        assert_eq!(sliced.len(), 2);
        assert_eq!(sliced.get_label(0).unwrap(), Value::String("a".into()));
        assert_eq!(sliced.get_label(1).unwrap(), Value::String("c".into()));
    }
}
